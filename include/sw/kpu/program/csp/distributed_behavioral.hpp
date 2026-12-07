#pragma once
// ============================================================================
// include/sw/kpu/program/csp/distributed_behavioral.hpp
// L-B for the program bound to a mesh (#606; docs/plans/distributed-csp-programs.md §3.3, §4 step 3): every
// process runs its own actions, each atomic, through channels bounded by their credits, and the
// tiles carry real values. It checks two of the distributed program's rules:
//   D5 liveness  a program that cannot finish is reported, with every stuck process, the action it
//                is at (and its line), and what that action waits for
//   D6 values    compare_values(): the program's result against a reference, bit for bit
//
// THE INTERLEAVING. Round robin over the processes, at most one action each per round, so no
// process starves (a fair interleaving). An action that cannot run yet waits; it is not an error:
// in a dataflow machine a mover waits for its tile to arrive and for its destination's credit.
//   load, push, feed, drain, call (to)   wait for the destination slot to be free: its credit
//   push, feed, drain, call              wait for every source slot to hold a tile (a call: any)
//   push to a DMA engine                 waits for a store-buffer credit
//   store                                waits for the tile at the front of its channel's buffer
//   call (acc)                           waits for its result slot to be live and expecting merges
//   any read of a result                 waits until every merge it expects has landed
// When a round runs nothing and some process has actions left, the program has deadlocked (D5).
//
// RESIDENCIES. A write that fills a slot opens a residency with the reads it states. Each read (a
// push, feed or drain from the slot, or a call's operand) counts one; the last frees the slot and
// so returns its credit. `reads 0` holds the tile: any number of reads, never freed. A program that
// ends with a residency still expecting reads is refused, naming the slot: its credit would never
// return, and the program said it would.
//
// VALUES. DRAM starts with the operands' values (distributed_inputs() makes deterministic ones). A
// load copies a tile out of DRAM, a store writes it back, and result() is DRAM at the end. Calls
// run the shared L0 kernels (tile_kernels.hpp) in the operands' number systems, as the flat machine's L-B
// does: `call gemm(a, b) to C[i,j]` is C := A.B (a fresh accumulator), `acc` is C := C + A.B.
// `call add(x, y) to Z[i,j]` is Z := X + Y, element by element in Z's number system (the Combiner's
// merge, merge_tile; #610), and `acc` is Z := Z + X + Y. For P3's reductions (#611): `call rowsum(x)
// to s[i]` is s := the sums of X's rows (a vector tile as long as X's tile is tall), `acc` adds them
// in; `call sum(x) to Z` copies X, `acc` adds it in (a partial merged from a neighbour). Element by
// element in the result's number system, as add. For P2's sliding window (#612), a 3-wide box filter
// in two separable passes: `box3h[_w][_e](...)` sums each element with its left and right neighbours,
// `box3v[_n][_s](...)` with those above and below. The suffix names the halo tiles given, in order
// (w, c, e) or (n, c, s): a neighbour past the edge of the halo, or with no halo given, is zero. Each
// sum is (before + centre) + after, every addition rounded in the result's number system. For P7's
// layout transform (#613): `call transpose(x) to Y[j,i]` is Y := X's tile with its rows and columns
// exchanged (the words moved, nothing computed). For LU (docs/analysis/domain-flow-program-models/06-binding-lu.md),
// the flat machine's kernels, right-looking with the pivot search confined to the diagonal tile:
//   call getrf(x) to A[k,k] at s reads n, P[k] at s2 reads n2 via ch
//                                    factors x in place (L below the diagonal, U on and above), and writes its
//                                    row swaps, the PIVOT, as a second result: an int32 vector tile of the
//                                    diagonal tile's height, P[d] the row swapped with row d (d: none), in the
//                                    tile's own rows. It is a tile like any other, moved with credit
//                                    (docs/plans/lu-at-lca.md §3.3, step 3)
//   call laswp(p, x) to ...          x with pivot p's row swaps applied
//   feed X from l3:a to l2:b permute P[k] from l3:p as Y
//                                    the same swaps on the BlockMover's write into L2, the program's way to
//                                    state laswp (docs/plans/lu-at-lca.md, step 4): Y is X's rows in P[k]'s order
//   call trsm_ll(d, x) to ...        unit-lower(d)^-1 . x, x already swapped by a permuted feed: U's row panel
//   call trsm_ur(d, x) to ...        x . upper(d)^-1: L's column panel
//   call gemm_sub(c, l, u) to ...    c - l . u: the trailing update
// Each writes a finished result: no `acc`, and no merges (a merge would leave getrf's pivot describing values
// it no longer holds). Only getrf writes a second result, and it always does. They compute in fp32, the kernels' number system. A program bound to a mesh
// that runs these in each tile's order of the flat machine's LU reproduces its result bit for bit. Other
// tile functions arrive with the generators that need them (#614-#616); an unknown one is refused.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/csp/behavioral.hpp>
#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/tile_kernels.hpp>

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::program::csp {

// D5: the program cannot finish. `stuck` names each process with actions left, and why it waits.
class DistributedDeadlock : public BehavioralError {
public:
    DistributedDeadlock(const std::string& what, std::vector<std::string> stuck)
        : BehavioralError(what), stuck_(std::move(stuck)) {}
    const std::vector<std::string>& stuck() const { return stuck_; }
private:
    std::vector<std::string> stuck_;
};

// Deterministic values for the program's operands: every `in` and `inout` operand's elements are
// small integers (exact in every number system the kernels take), varied by position, by `seed` and
// by the operand, so no two inputs hold the same values (an X + X would not pass for X + Y); `out`
// operands start at zero. An index vector a gather or scatter reads (#616) holds rows of every
// operand it indexes, in the same varied pattern, so the program runs as generated.
// The operands a per-channel scale reads (`scale(qm[j], qs[j])`, #759), whose values have a domain: its
// multipliers (1) and its shifts (2), found by the stage's named tiles or else by the operands fed into the slots
// it reads. A vector that is a shift anywhere is a shift: [22, 28] is a valid multiplier too. (The flat form's
// operand roles, csp_inputs, carried into csp 2 by the one-format migration's M5-2a.)
inline std::map<std::string, int> scale_roles(const DistributedProgram& p) {
    std::map<std::string, std::set<std::string>> fed;   // an L2 slot -> the operands fed into it
    for (const MeshAction& a : p.actions)
        if (a.kind == MeshAction::Kind::Feed && a.to) fed[a.to->to_string()].insert(a.written().operand);
    std::map<std::string, int> role;
    for (const MeshAction& a : p.actions) {
        std::size_t i = a.args.size() - std::min<std::size_t>(a.epilogue_operands(), a.args.size());
        for (const EpilogueStage& st : a.epilogue) {
            if (st.op == "scale" && st.operands == 2 && i + 1 < a.args.size())
                for (std::size_t q = 0; q < 2; ++q) {
                    std::set<std::string> names;
                    if (const TileCoord* named = a.arg_tile(i + q)) names.insert(named->operand);
                    else if (const auto f = fed.find(a.args[i + q].to_string()); f != fed.end()) names = f->second;
                    for (const std::string& n : names) {
                        if (q == 1) role[n] = 2;
                        else role.emplace(n, 1);
                    }
                }
            i += st.operands;
        }
    }
    return role;
}

inline TileProgram distributed_inputs(const DistributedProgram& p, std::uint64_t seed = 1) {
    TileProgram t(p.name);
    const std::map<std::string, int> roles = scale_roles(p);
    // The operands a getrf factors in place (LU's A): their diagonal is made strictly dominant below.
    std::set<std::string> factored;
    for (const MeshAction& a : p.actions)
        if (a.kind == MeshAction::Kind::Call && a.op == "getrf" && !a.tile.operand.empty()) factored.insert(a.tile.operand);
    std::map<std::string, Dim> bound;                          // index vector -> the fewest rows it indexes
    for (const MeshAction& a : p.actions)
        if (!a.rows.empty())
            if (const MeshOperand* r = p.operand(a.rows)) {
                const auto [it, fresh] = bound.emplace(a.index, r->rows);
                if (!fresh) it->second = std::min(it->second, r->rows);
            }
    std::uint64_t which = 0;
    for (const MeshOperand& o : p.operands) {
        const std::uint64_t salt = 1 + 4 * which++;           // per operand: a different phase of the pattern
        TensorOperand op(o.name, o.rows, o.cols, o.tile_rows, o.tile_cols);
        op.type = o.type;
        op.acc = o.acc;   // computed in another number system until an epilogue's scale (#759)
        // An index vector that is also a per-channel scale's shift keeps to both domains: rows it indexes, and 0..62.
        const auto role = roles.find(o.name);
        const bool shift = role != roles.end() && role->second == 2;
        if (const auto b = bound.find(o.name); b != bound.end() && o.io != "out" && o.io != "temp" && b->second > 0) {
            const Dim n = shift ? std::min<Dim>(b->second, 63) : b->second;
            for (Dim r = 0; r < o.rows; ++r) op.set_value(r, 0, static_cast<double>((r * 7 + seed * 5 + salt) % n));
        }
        else if (o.io != "out" && o.io != "temp")
            for (Dim r = 0; r < o.rows; ++r)
                for (Dim c = 0; c < o.cols; ++c)
                    op.set_value(r, c, static_cast<double>(static_cast<long long>((r * 7 + c * 3 * salt + seed * 5 + salt) % 9) - 4));
        else if (!op.fp32())
            for (Dim r = 0; r < o.rows; ++r)
                for (Dim c = 0; c < o.cols; ++c) op.set_value(r, c, 0.0);
        // A per-channel scale's multipliers keep to [2^14, 2^15) and its shifts to [22, 28] (requantize takes
        // (-2^31, 2^31) and 0..62): together they map an int8 accumulator (|x| up to about 2^20) across an int8
        // result, with some saturation, so rounding and clamping are both exercised. An index vector keeps its rows
        // (above), which are in a multiplier's domain, and in a shift's once kept below 63.
        if (role != roles.end() && !bound.count(o.name) && o.io != "out" && o.io != "temp") {
            const std::uint64_t lo = role->second == 1 ? (1u << 14) : 22, span = role->second == 1 ? (1u << 14) : 7;
            for (Dim r = 0; r < o.rows; ++r)
                for (Dim c = 0; c < o.cols; ++c) {
                    std::uint32_t k = static_cast<std::uint32_t>((r + seed) * 2654435761u) ^ static_cast<std::uint32_t>(c * 3266489917u);
                    k ^= k >> 15;
                    k *= 2246822519u;
                    k ^= k >> 13;
                    op.set_value(r, c, static_cast<double>(lo + k % span));
                }
        }
        // A square fp32 operand the program factors in place (LU's A) is made STRICTLY diagonally dominant, as the
        // flat form's csp_inputs did: every |off-diagonal| here is at most 4, so adding 9 x cols + 8 to the diagonal
        // puts it above any row's off-diagonal sum, and no pivot is ever a near-tie a host's code generation could
        // tip (carried into csp 2 by the one-format migration's M5-2g). An integer, so still exact.
        if (factored.count(o.name) && o.io == "inout" && o.rows == o.cols && op.fp32())
            for (Dim i = 0; i < o.rows; ++i) op.at(i, i) += 9.0f * static_cast<float>(o.cols) + 8.0f;
        t.add_operand(op);
    }
    return t;
}

// D6: empty when every operand `got` and `want` share has the same words, element for element;
// otherwise the first difference. Bit equality is the bar: a distributed program repeats its
// flat-machine form's computation (CLAUDE.md: bit equality where the same computation is repeated).
inline std::string compare_values(const TileProgram& got, const TileProgram& want) {
    for (const auto& name : want.operand_order()) {
        if (!got.has_operand(name)) return "operand " + name + " is missing from the result";
        const TensorOperand& g = got.operand(name);
        const TensorOperand& w = want.operand(name);
        if (g.rows != w.rows || g.cols != w.cols) return "operand " + name + " has another shape";
        for (Dim r = 0; r < w.rows; ++r)
            for (Dim c = 0; c < w.cols; ++c)
                if (std::memcmp(&g.values[static_cast<std::size_t>(r) * g.cols + c],
                                &w.values[static_cast<std::size_t>(r) * w.cols + c], sizeof(float)) != 0)
                    return name + "(" + std::to_string(r) + ", " + std::to_string(c) + ") is " +
                           std::to_string(g.value(r, c)) + ", want " + std::to_string(w.value(r, c));
    }
    return {};
}

class DistributedBehavioral {
public:
    struct Summary {
        std::size_t actions = 0, calls = 0, rounds = 0;
        std::size_t peak_live = 0;          // slots holding a residency at once, as executed
    };

    // Run `p` from `values` (an operand per declared operand). On return, result() holds DRAM:
    // what the program stored. Throws DistributedDeadlock (D5), or BehavioralError for a program
    // the run cannot execute (an unknown tile function, a residency left expecting reads).
    Summary run(const DistributedProgram& p, const TileProgram& values) {
        if (const std::string bad = validate_structure(p); !bad.empty())
            throw BehavioralError("dcsp " + p.name + ": " + bad);
        refuse_unrunnable_calls(p);
        p_ = &p;
        dram_ = values;
        for (const MeshOperand& o : p.operands) {
            if (!dram_.has_operand(o.name)) throw BehavioralError("dcsp " + p.name + ": no values for operand " + o.name);
            // The values are the declaration's: the tile functions read the number system and the shape from them.
            const TensorOperand& v = dram_.operand(o.name);
            if (v.type != o.type)
                throw BehavioralError("dcsp " + p.name + ": operand " + o.name + " is declared " + o.type + ", and its values are " + v.type);
            // Its accumulator too (#759): a gemm accumulates in it, and an epilogue's scale requantizes from it.
            if (v.acc_type() != (o.acc.empty() ? o.type : o.acc))
                throw BehavioralError("dcsp " + p.name + ": operand " + o.name + " accumulates in " +
                                      (o.acc.empty() ? o.type : o.acc) + " as declared, and its values in " + v.acc_type());
            if (v.rows != o.rows || v.cols != o.cols || v.tile_rows != o.tile_rows || v.tile_cols != o.tile_cols)
                throw BehavioralError("dcsp " + p.name + ": operand " + o.name + "'s values do not have its declared shape and tiling");
        }
        slots_.clear();
        buffers_.assign(p.channels.size(), {});
        pc_.assign(p.processes.size(), 0);
        sum_ = Summary{};
        executed_.clear();
        for (;;) {
            bool ran = false, left = false;
            ++sum_.rounds;
            for (std::size_t i = 0; i < p.processes.size(); ++i) {
                const MeshProcess& pr = p.processes[i];
                if (pc_[i] == pr.actions.size()) continue;
                left = true;
                const MeshAction& a = p.actions.at(pr.actions[pc_[i]]);
                if (wait_reason(a).empty()) {
                    execute(a, where(pr, a));
                    executed_.push_back(pr.actions[pc_[i]]);
                    if (observer_) observer_(pr.actions[pc_[i]], leaves(a));
                    ++pc_[i];
                    ++sum_.actions;
                    ran = true;
                }
            }
            if (!left) break;
            if (!ran) deadlock();
        }
        for (const auto& [at, s] : slots_) {
            if (s.merges_left > 0)
                throw BehavioralError("dcsp " + p.name + ": the program ends with " + s.tile + " in " + at.to_string() +
                                      " still expecting " + std::to_string(s.merges_left) + " merge(s)");
            if (s.reads_left > 0)
                throw BehavioralError("dcsp " + p.name + ": the program ends with " + s.tile + " in " + at.to_string() +
                                      " still expecting " + std::to_string(s.reads_left) +
                                      " read(s), so its credit never returns");
        }
        return sum_;
    }

    const TileProgram& result() const { return dram_; }
    // The actions in the order this run executed them: one valid interleaving of the processes, which
    // a level that needs a single order where the program has none (a node's L2 program at L-CA, whose
    // movers share it) takes from here.
    const std::vector<std::size_t>& executed() const { return executed_; }

    // Where an action leaves its tiles, for an observer that records the run (distributed_record.hpp): each
    // tile, its layer ("l3", "l2" or "dram"), its node and slot (none for DRAM), and its values. One for most
    // actions; two for a call with a second result (getrf's factors, then its pivot); none for a push into a
    // DMA engine's store buffer (its store leaves it in DRAM) and for a scatter (its rows land across the
    // table, not as a tile).
    struct Left {
        TileCoord tile;
        std::string layer;
        std::uint32_t node = 0xFFFFFFFFu, slot = 0xFFFFFFFFu;
        std::vector<float> value;
    };
    using Leaves = std::vector<Left>;
    // Called after each action run() executes, with the action's index and where it left its tiles.
    void observe(std::function<void(std::size_t, const Leaves&)> f) { observer_ = std::move(f); }

    // What a slot holds at the end: its tile's name and words, or nullopt when it is free.
    std::optional<std::pair<std::string, std::vector<float>>> slot(const SlotRef& at) const {
        const auto it = slots_.find(at);
        if (it == slots_.end()) return std::nullopt;
        return std::make_pair(it->second.tile, it->second.value);
    }

private:
    std::function<void(std::size_t, const Leaves&)> observer_;
    Leaves leaves(const MeshAction& a) const {
        Leaves out;
        const auto in = [&](const SlotRef& s) {
            const auto it = slots_.find(s);
            if (it == slots_.end()) return;
            out.push_back(Left{it->second.coord, s.pool == SlotRef::Pool::L3 ? "l3" : "l2", static_cast<std::uint32_t>(s.node),
                               s.slot, it->second.value});
        };
        if (a.kind == MeshAction::Kind::Store) {
            if (!a.rows.empty()) return out;   // a scatter
            const TensorOperand& op = dram_.operand(a.tile.operand);
            out.push_back(Left{a.tile, "dram", 0xFFFFFFFFu, 0xFFFFFFFFu, BehavioralInterpreter::extract_tile(op, a.tile.ti, a.tile.tj)});
            return out;
        }
        if (a.to) in(*a.to);     // a load, feed, push or drain's slot; a call's result (fresh or accumulated)
        if (a.to2) in(*a.to2);   // a call's second result: getrf's pivot
        return out;              // empty: a push into a DMA engine's store buffer
    }
    std::vector<std::size_t> executed_;   // the actions, in the order run() executed them
    struct Packet {
        TileCoord coord;
        std::vector<float> value;
    };
    struct Live {
        std::string tile;
        TileCoord coord;
        std::vector<float> value;
        std::uint32_t reads_left = 0;       // 0 with `held`: any number of reads
        bool held = false;
        std::uint32_t merges_left = 0;      // a result: the merges still to land before any read
        // A result whose epilogue waits for its last merge (#759): the stages, and their operands as read.
        std::shared_ptr<const std::pair<std::vector<EpilogueStage>, std::vector<Packet>>> epilogue;
    };

    const DistributedProgram* p_ = nullptr;
    TileProgram dram_;
    std::map<SlotRef, Live> slots_;
    std::vector<std::deque<Packet>> buffers_;   // per channel into a DMA engine: its store buffer
    std::vector<std::size_t> pc_;
    Summary sum_;

    // Calls whose form L-B refuses, found before the run: otherwise an `acc` form would wait for a result
    // that expects merges, and be reported as a deadlock rather than for what it is.
    //   - a tile function that writes a fresh result, in its `acc` form (transpose, box3*, LU's five);
    //   - an LU call whose result expects merges: getrf's pivot describes the values it factored, and a merge
    //     would change them; the other four write finished tiles too.
    static void refuse_unrunnable_calls(const DistributedProgram& p) {
        const auto lu = [](const std::string& op) {
            return op == "getrf" || op == "laswp" || op == "trsm_ll" || op == "trsm_ur" || op == "gemm_sub";
        };
        for (const MeshProcess& pr : p.processes)
            for (std::size_t ai : pr.actions) {
                const MeshAction& a = p.actions.at(ai);
                if (a.kind != MeshAction::Kind::Call) continue;
                const bool fresh_only = lu(a.op) || a.op == "transpose" || a.op.rfind("box3", 0) == 0;
                if (a.accumulate && fresh_only)
                    throw BehavioralError(where(pr, a) + ": " + a.op + " writes a fresh result; it does not accumulate");
                if (lu(a.op) && a.merges)
                    throw BehavioralError(where(pr, a) + ": " + a.op + "'s result is complete, so it expects no merges");
                if (a.op == "getrf" && !a.to2)
                    throw BehavioralError(where(pr, a) + ": getrf writes two results, the factors and the pivot: " +
                                          "to LU[k,k] at s reads n, P[k] at s2 reads n2");
                if (a.op != "getrf" && a.to2)
                    throw BehavioralError(where(pr, a) + ": " + a.op + " writes one result; only getrf writes a second");
            }
    }

    static std::string where(const MeshProcess& pr, const MeshAction& a) {
        return pr.id.to_string() + (a.line ? ", line " + std::to_string(a.line) : std::string());
    }

    // Empty when `a` can run now; otherwise what it waits for.
    std::string wait_reason(const MeshAction& a) const {
        const auto holds = [&](const SlotRef& s, const TileCoord* t) -> std::string {
            const auto it = slots_.find(s);
            if (it == slots_.end()) return "its source " + s.to_string() + " holds nothing yet";
            if (t && it->second.tile != t->to_string())
                return "its source " + s.to_string() + " holds " + it->second.tile + ", not " + t->to_string();
            if (it->second.merges_left)
                return "its source " + s.to_string() + " still expects " + std::to_string(it->second.merges_left) + " merge(s)";
            return {};
        };
        if (a.from)
            if (std::string w = holds(*a.from, &a.tile); !w.empty()) return w;
        if (a.permute_from)   // a permuted feed: its pivot too
            if (std::string w = holds(*a.permute_from, &*a.permute); !w.empty()) return w;
        for (std::size_t i = 0; i < a.args.size(); ++i)   // a named operand waits for its own tile
            if (std::string w = holds(a.args[i], a.arg_tile(i)); !w.empty()) return w;
        if (a.kind == MeshAction::Kind::Call && a.accumulate) {
            const auto it = slots_.find(*a.to);
            if (it == slots_.end()) return "its result " + a.to->to_string() + " is not live yet";
            if (it->second.merges_left == 0) return "its result " + a.to->to_string() + " expects no more merges";
            return {};
        }
        if (a.to) {
            for (const SlotRef* to : {&*a.to, a.to2 ? &*a.to2 : nullptr}) {   // a call's second result too
                if (!to) continue;
                const auto it = slots_.find(*to);
                if (it != slots_.end())
                    return "its destination " + to->to_string() + " still holds " + it->second.tile +
                           (it->second.held ? " (held)" : " (" + std::to_string(it->second.reads_left) + " read(s) left)");
            }
            return {};
        }
        const MeshChannel& c = p_->channels.at(a.channel);
        if (a.kind == MeshAction::Kind::Push) {                       // to a DMA engine's store buffer
            if (buffers_.at(a.channel).size() >= c.credits)
                return "channel " + c.name + "'s store buffer is full (" + std::to_string(c.credits) + ")";
            return {};
        }
        // A store: the tile at the front of its channel's buffer.
        const auto& q = buffers_.at(a.channel);
        if (q.empty()) return "channel " + c.name + " has delivered nothing yet";
        if (q.front().coord.to_string() != a.tile.to_string())
            return "channel " + c.name + " delivers " + q.front().coord.to_string() + " first, not " + a.tile.to_string();
        return {};
    }

    void read(const SlotRef& s, const std::string& w) {
        auto it = slots_.find(s);
        if (it == slots_.end())                                  // run() checks a call's reads first; a guard
            throw BehavioralError(w + ": reads " + s.to_string() + ", which no longer holds a tile");
        if (it->second.held) return;
        if (--it->second.reads_left == 0) slots_.erase(it);     // the last read frees it: its credit returns
    }

    void fill(const SlotRef& s, const TileCoord& t, std::vector<float> v, std::uint32_t reads) {
        Live l;
        l.tile = t.to_string();
        l.coord = t;
        l.value = std::move(v);
        l.reads_left = reads;
        l.held = reads == 0;
        slots_[s] = std::move(l);
        sum_.peak_live = std::max(sum_.peak_live, slots_.size());
    }

    void execute(const MeshAction& a, const std::string& w) {
        switch (a.kind) {
            case MeshAction::Kind::Load: {
                const TensorOperand& op = dram_.operand(a.tile.operand);
                if (!a.rows.empty()) {                              // a gather: the index chooses the rows
                    const TensorOperand& src = dram_.operand(a.rows);
                    const Dim r0 = op.row_begin(a.tile.ti), c0 = op.col_begin(a.tile.tj), c1 = op.col_end(a.tile.tj);
                    std::vector<float> v;
                    for (Dim r = r0; r < op.row_end(a.tile.ti); ++r) {
                        const Dim at = indexed_row(a, r, src, w);
                        for (Dim c = c0; c < c1; ++c) v.push_back(src.values[static_cast<std::size_t>(at) * src.cols + c]);
                    }
                    fill(*a.to, a.tile, std::move(v), a.reads);
                    return;
                }
                fill(*a.to, a.tile, BehavioralInterpreter::extract_tile(op, a.tile.ti, a.tile.tj), a.reads);
                return;
            }
            case MeshAction::Kind::Push:
            case MeshAction::Kind::Feed:
            case MeshAction::Kind::Drain: {
                std::vector<float> v = slots_.at(*a.from).value;
                if (a.permute) v = permuted(a, std::move(v), w);
                if (!a.epilogue.empty()) {   // the BlockMover's write to L3 (#759)
                    v = apply_epilogue(a.epilogue, epilogue_operands(a), a.tile, std::move(v), w);
                    for (const SlotRef& s : a.args) read(s, w);
                }
                read(*a.from, w);
                if (a.permute_from) read(*a.permute_from, w);
                if (a.to) fill(*a.to, a.written(), std::move(v), a.reads);
                else buffers_.at(a.channel).push_back(Packet{a.tile, std::move(v)});
                return;
            }
            case MeshAction::Kind::Store: {
                Packet pk = std::move(buffers_.at(a.channel).front());
                buffers_.at(a.channel).pop_front();                 // its credit returns
                if (!a.rows.empty()) {                              // a scatter: the index chooses the rows
                    const TensorOperand& op = dram_.operand(pk.coord.operand);
                    TensorOperand& dst = dram_.operand(a.rows);
                    const Dim r0 = op.row_begin(pk.coord.ti), c0 = op.col_begin(pk.coord.tj), c1 = op.col_end(pk.coord.tj);
                    std::size_t k = 0;
                    for (Dim r = r0; r < op.row_end(pk.coord.ti); ++r) {
                        const Dim at = indexed_row(a, r, dst, w);
                        for (Dim c = c0; c < c1; ++c) dst.values[static_cast<std::size_t>(at) * dst.cols + c] = pk.value[k++];
                    }
                    return;
                }
                BehavioralInterpreter::insert_tile(dram_.operand(pk.coord.operand), pk.coord.ti, pk.coord.tj, pk.value);
                return;
            }
            case MeshAction::Kind::Call:
                call(a, w);
                return;
        }
    }

    // The row of `rows` that row r of a gathered or scattered tile's operand maps to: index[r], which
    // DRAM holds; one outside the operand is refused, naming it.
    Dim indexed_row(const MeshAction& a, Dim r, const TensorOperand& rows, const std::string& w) const {
        const double v = dram_.operand(a.index).value(r, 0);
        if (!(v >= 0) || v >= static_cast<double>(rows.rows) || v != static_cast<double>(static_cast<Dim>(v)))
            throw BehavioralError(w + ": " + a.index + "[" + std::to_string(r) + "] is " + std::to_string(static_cast<long long>(v)) +
                                  ", not a row of " + rows.name + " (it has " + std::to_string(rows.rows) + ")");
        return static_cast<Dim>(v);
    }

    // A tile as its own one-tile operand, so a call's inputs and result never share storage: an
    // input and the result may name one tile coordinate, and two inputs may hold two versions of it.
    TensorOperand scratch(const std::string& name, const TileCoord& t, const std::vector<float>* v) const {
        const TensorOperand& src = dram_.operand(t.operand);
        const Dim rows = src.row_end(t.ti) - src.row_begin(t.ti), cols = src.col_end(t.tj) - src.col_begin(t.tj);
        TensorOperand o(name, rows, cols, rows, cols);
        o.type = src.type;
        o.acc = src.acc;
        if (v) o.values = *v;
        else if (!o.fp32())
            for (Dim r = 0; r < rows; ++r)
                for (Dim c = 0; c < cols; ++c) o.set_value(r, c, 0.0);
        return o;
    }

    void call(const MeshAction& a, const std::string& w) {
        static const std::map<std::string, std::size_t> kArity = {
            {"gemm", 2}, {"add", 2}, {"rowsum", 1}, {"sum", 1},
            {"box3h", 1}, {"box3h_w", 2}, {"box3h_e", 2}, {"box3h_we", 3},
            {"box3v", 1}, {"box3v_n", 2}, {"box3v_s", 2}, {"box3v_ns", 3}, {"transpose", 1},
            {"getrf", 1}, {"laswp", 2}, {"trsm_ll", 2}, {"trsm_ur", 2}, {"gemm_sub", 3}};
        const auto ar = kArity.find(a.op);
        if (ar == kArity.end())
            throw BehavioralError(w + ": tile function '" + a.op +
                                  "' is not one L-B runs on a mesh yet (gemm, add, rowsum, sum, box3h[_w][_e], box3v[_n][_s], "
                                  "transpose, getrf, laswp, trsm_ll, trsm_ur, gemm_sub)");
        // A gemm's init is one operand more, and an epilogue's operands come last (#759).
        if (!a.epilogue.empty() && a.op != "gemm") throw BehavioralError(w + ": only a gemm's call carries an epilogue");
        const std::size_t want = ar->second + (a.init ? 1 : 0) + a.epilogue_operands();
        if (a.init && a.op != "gemm") throw BehavioralError(w + ": only a gemm starts from an init");
        if (a.args.size() != want)
            throw BehavioralError(w + ": " + a.op + (a.init ? " with an init" : "") + " takes " + std::to_string(want) +
                                  " operand(s)");
        // A vector op into an `acc` result (#759): its words are the accumulator's, which no vector op's arithmetic
        // is defined on. An accumulating call names no tile: the slot's live result says which.
        if (a.op != "gemm" && a.op != "gemm_sub") {
            const auto live = a.accumulate ? slots_.find(*a.to) : slots_.end();
            const TileCoord* y = a.accumulate ? (live != slots_.end() ? &live->second.coord : nullptr) : &a.tile;
            if (y && !y->operand.empty() && dram_.has_operand(y->operand) &&
                dram_.operand(y->operand).acc_type() != dram_.operand(y->operand).type)
                throw BehavioralError(w + ": a " + a.op + " into " + y->to_string() + ", which accumulates in " +
                                      dram_.operand(y->operand).acc_type() +
                                      ": only a gemm accumulates in an `acc` number system, until its epilogue's scale");
        }
        // A call reads each operand slot once per mention: the residency must have the reads.
        std::map<SlotRef, std::uint32_t> demand;
        for (const SlotRef& s : a.args) ++demand[s];
        for (const auto& [s, n] : demand) {
            const Live& l = slots_.at(s);
            if (!l.held && l.reads_left < n)
                throw BehavioralError(w + ": the call reads " + s.to_string() + " " + std::to_string(n) + " times, but its residency (" +
                                      l.tile + ") has " + std::to_string(l.reads_left) + " read(s) left");
        }
        const TileCoord out = a.accumulate ? slots_.at(*a.to).coord : a.tile;
        if (a.op == "getrf" || a.op == "laswp" || a.op == "trsm_ll" || a.op == "trsm_ur" || a.op == "gemm_sub") {
            lu_call(a, out, w);
            return;
        }
        if (a.op == "transpose") {
            if (a.accumulate) throw BehavioralError(w + ": transpose writes a fresh result; it does not accumulate");
            const Live& x = slots_.at(a.args[0]);
            const TensorOperand& xo = dram_.operand(x.coord.operand);
            const TensorOperand& zo = dram_.operand(out.operand);
            if (xo.type != zo.type) throw BehavioralError(w + ": transpose's operand and result share one number system");
            const Dim xr = xo.row_end(x.coord.ti) - xo.row_begin(x.coord.ti), xc = xo.col_end(x.coord.tj) - xo.col_begin(x.coord.tj);
            const Dim zr = zo.row_end(out.ti) - zo.row_begin(out.ti), zc = zo.col_end(out.tj) - zo.col_begin(out.tj);
            if (zr != xc || zc != xr)
                throw BehavioralError(w + ": transpose's result is its operand's shape exchanged: " + x.coord.to_string() + " is " +
                                      std::to_string(xr) + "x" + std::to_string(xc) + ", " + out.to_string() + " is " +
                                      std::to_string(zr) + "x" + std::to_string(zc));
            std::vector<float> v(static_cast<std::size_t>(zr) * zc);
            for (Dim i = 0; i < zr; ++i)
                for (Dim j = 0; j < zc; ++j) v[static_cast<std::size_t>(i) * zc + j] = x.value[static_cast<std::size_t>(j) * xc + i];
            for (const SlotRef& sr : a.args) read(sr, w);
            fill(*a.to, out, std::move(v), a.reads);
            slots_.at(*a.to).merges_left = a.merges;
            ++sum_.calls;
            return;
        }
        if (a.op.rfind("box3", 0) == 0) {
            if (a.accumulate) throw BehavioralError(w + ": " + a.op + " writes a fresh result; it does not accumulate");
            const bool horizontal = a.op[4] == 'h';
            const std::string flags = a.op.size() > 6 ? a.op.substr(6) : "";
            const bool before = flags.find(horizontal ? 'w' : 'n') != std::string::npos;
            const bool after = flags.find(horizontal ? 'e' : 's') != std::string::npos;
            const TensorOperand& zo = dram_.operand(out.operand);
            const Dim zr = zo.row_end(out.ti) - zo.row_begin(out.ti), zc = zo.col_end(out.tj) - zo.col_begin(out.tj);
            std::vector<const Live*> in;
            for (const SlotRef& sr : a.args) in.push_back(&slots_.at(sr));
            for (const Live* l : in) {
                const TensorOperand& o = dram_.operand(l->coord.operand);
                const Dim r = o.row_end(l->coord.ti) - o.row_begin(l->coord.ti), c = o.col_end(l->coord.tj) - o.col_begin(l->coord.tj);
                if (o.type != zo.type) throw BehavioralError(w + ": " + a.op + "'s operands and result share one number system");
                if (r != zr || c != zc)
                    throw BehavioralError(w + ": " + a.op + "'s tiles are its result's shape: " + l->coord.to_string() + " is " +
                                          std::to_string(r) + "x" + std::to_string(c) + ", " + out.to_string() + " is " +
                                          std::to_string(zr) + "x" + std::to_string(zc));
            }
            const Live* B = before ? in[0] : nullptr;
            const Live* Cn = in[before ? 1 : 0];
            const Live* A = after ? in.back() : nullptr;
            // An element's word, decoded in the result's number system.
            TensorOperand one("e", 1, 1, 1, 1);
            one.type = zo.type;
            const auto val = [&](const Live* l, Dim r, Dim c) {
                one.values[0] = l->value[static_cast<std::size_t>(r) * zc + c];
                return one.value(0, 0);
            };
            std::vector<float> v(static_cast<std::size_t>(zr) * zc);
            TensorOperand acc("a", 1, 1, 1, 1);
            acc.type = zo.type;
            for (Dim r = 0; r < zr; ++r)
                for (Dim c = 0; c < zc; ++c) {
                    double lo = 0, hi = 0;
                    if (horizontal) {
                        lo = c > 0 ? val(Cn, r, c - 1) : B ? val(B, r, zc - 1) : 0.0;
                        hi = c + 1 < zc ? val(Cn, r, c + 1) : A ? val(A, r, 0) : 0.0;
                    } else {
                        lo = r > 0 ? val(Cn, r - 1, c) : B ? val(B, zr - 1, c) : 0.0;
                        hi = r + 1 < zr ? val(Cn, r + 1, c) : A ? val(A, 0, c) : 0.0;
                    }
                    acc.set_value(0, 0, lo);
                    acc.set_value(0, 0, acc.value(0, 0) + val(Cn, r, c));
                    acc.set_value(0, 0, acc.value(0, 0) + hi);
                    v[static_cast<std::size_t>(r) * zc + c] = acc.values[0];
                }
            for (const SlotRef& sr : a.args) read(sr, w);
            fill(*a.to, out, std::move(v), a.reads);
            slots_.at(*a.to).merges_left = a.merges;
            ++sum_.calls;
            return;
        }
        if (a.op == "rowsum" || a.op == "sum") {
            const Live& x = slots_.at(a.args[0]);
            const TensorOperand& xo = dram_.operand(x.coord.operand);
            const TensorOperand& zo = dram_.operand(out.operand);
            if (xo.type != zo.type) throw BehavioralError(w + ": " + a.op + "'s operand and result share one number system");
            const Dim xr = xo.row_end(x.coord.ti) - xo.row_begin(x.coord.ti), xc = xo.col_end(x.coord.tj) - xo.col_begin(x.coord.tj);
            const Dim zr = zo.row_end(out.ti) - zo.row_begin(out.ti), zc = zo.col_end(out.tj) - zo.col_begin(out.tj);
            std::vector<float> v;
            if (a.op == "sum") {
                if (xr != zr || xc != zc)
                    throw BehavioralError(w + ": sum is element by element, so its operand is its result's shape: " + x.coord.to_string() +
                                          " is " + std::to_string(xr) + "x" + std::to_string(xc) + ", " + out.to_string() + " is " +
                                          std::to_string(zr) + "x" + std::to_string(zc));
                v = x.value;
            } else {
                if (zr != xr || zc != 1)
                    throw BehavioralError(w + ": rowsum's result is a column as tall as its operand: " + x.coord.to_string() + " is " +
                                          std::to_string(xr) + "x" + std::to_string(xc) + ", " + out.to_string() + " is " +
                                          std::to_string(zr) + "x" + std::to_string(zc));
                // Each row summed left to right, in the result's number system.
                v.assign(xr, 0.0f);
                TensorOperand row("r", 1, xc, 1, xc), acc("a", 1, 1, 1, 1);
                row.type = acc.type = zo.type;
                for (Dim r = 0; r < xr; ++r) {
                    std::copy(x.value.begin() + static_cast<std::ptrdiff_t>(r * xc), x.value.begin() + static_cast<std::ptrdiff_t>((r + 1) * xc),
                              row.values.begin());
                    // Each addition rounded in the result's number system, left to right: a wider
                    // accumulator would not be that system's arithmetic (fp32's [2^24, 1, -2^24] is 0).
                    acc.set_value(0, 0, 0.0);
                    for (Dim c = 0; c < xc; ++c) acc.set_value(0, 0, acc.value(0, 0) + row.value(0, c));
                    v[r] = acc.values[0];
                }
            }
            std::vector<float> result = v;
            if (a.accumulate) {
                result = slots_.at(*a.to).value;
                try {
                    merge_tile(zo.type, result, v);
                } catch (const std::exception& e) {
                    throw BehavioralError(w + ": " + e.what());
                }
            }
            for (const SlotRef& s : a.args) read(s, w);
            if (a.accumulate) {
                Live& r = slots_.at(*a.to);
                r.value = std::move(result);
                --r.merges_left;
                finish(r, w);
            } else {
                fill(*a.to, out, std::move(result), a.reads);
                slots_.at(*a.to).merges_left = a.merges;
            }
            ++sum_.calls;
            return;
        }
        const Live& x = slots_.at(a.args[0]);
        const Live& y = slots_.at(a.args[1]);
        if (a.op == "add") {
            // Element by element, in the result's number system: the operands are its tiles' shape.
            const std::string& type = dram_.operand(out.operand).type;
            if (dram_.operand(x.coord.operand).type != type || dram_.operand(y.coord.operand).type != type)
                throw BehavioralError(w + ": add's operands and result share one number system");
            const auto shape = [&](const TileCoord& t) {
                const TensorOperand& o = dram_.operand(t.operand);
                return std::make_pair(o.row_end(t.ti) - o.row_begin(t.ti), o.col_end(t.tj) - o.col_begin(t.tj));
            };
            const auto zs = shape(out);
            for (const TileCoord* t : {&x.coord, &y.coord})
                if (shape(*t) != zs)
                    throw BehavioralError(w + ": add is element by element, so its operands are its result's shape: " +
                                          t->to_string() + " is " + std::to_string(shape(*t).first) + "x" +
                                          std::to_string(shape(*t).second) + ", " + out.to_string() + " is " +
                                          std::to_string(zs.first) + "x" + std::to_string(zs.second));
            std::vector<float> v = a.accumulate ? slots_.at(*a.to).value : x.value;
            try {
                if (a.accumulate) merge_tile(type, v, x.value);
                merge_tile(type, v, y.value);
            } catch (const std::exception& e) {
                throw BehavioralError(w + ": " + e.what());
            }
            for (const SlotRef& s : a.args) read(s, w);
            if (a.accumulate) {
                Live& r = slots_.at(*a.to);
                r.value = std::move(v);
                --r.merges_left;
                finish(r, w);
            } else {
                fill(*a.to, out, std::move(v), a.reads);
                slots_.at(*a.to).merges_left = a.merges;
            }
            ++sum_.calls;
            return;
        }
        TileProgram k("call");
        k.add_operand(scratch("x", x.coord, &x.value));
        k.add_operand(scratch("y", y.coord, &y.value));
        k.add_operand(scratch("z", out, a.accumulate ? &slots_.at(*a.to).value : nullptr));   // fresh: zero
        TileKernelState st;
        try {
            // A gemm from an init (#759): the accumulators start from it, a tile or a bias row broadcast down the
            // result's rows, as the flat machine's AccInit does; then every product is fused onto them.
            if (a.init) {
                const Live& d = slots_.at(a.args[2]);
                k.add_operand(scratch("d", d.coord, &d.value));
                TileOp init;
                init.kind = TileOpKind::AccInit;
                init.inputs = {TileCoord{"d", 0, 0}};
                init.outputs = {TileCoord{"z", 0, 0}};
                apply(k, init, st);
            }
            TileOp op;
            op.kind = TileOpKind::MatMulAccum;
            op.inputs = {TileCoord{"x", 0, 0}, TileCoord{"y", 0, 0}};
            op.outputs = {TileCoord{"z", 0, 0}};
            apply(k, op, st);
        } catch (const std::exception& e) {
            throw BehavioralError(w + ": " + e.what());
        }
        std::vector<float> v = k.operand("z").values;
        std::vector<Packet> ep = epilogue_operands(a);   // as read now, before the reads below free them
        for (const SlotRef& s : a.args) read(s, w);
        if (a.accumulate) {
            Live& r = slots_.at(*a.to);
            r.value = std::move(v);
            --r.merges_left;
            finish(r, w);
        } else {
            // The Combiner applies the epilogue to the whole result: now, or once its last merge lands.
            if (!a.epilogue.empty() && a.merges == 0) v = apply_epilogue(a.epilogue, ep, out, std::move(v), w);
            fill(*a.to, out, std::move(v), a.reads);
            Live& r = slots_.at(*a.to);
            r.merges_left = a.merges;
            if (!a.epilogue.empty() && a.merges > 0)
                r.epilogue = std::make_shared<const std::pair<std::vector<EpilogueStage>, std::vector<Packet>>>(a.epilogue, std::move(ep));
        }
        ++sum_.calls;
    }

    // An epilogue's operands, the action's last, as their slots hold them now.
    std::vector<Packet> epilogue_operands(const MeshAction& a) const {
        std::vector<Packet> v;
        for (std::size_t i = a.args.size() - std::min<std::size_t>(a.epilogue_operands(), a.args.size()); i < a.args.size(); ++i) {
            const Live& l = slots_.at(a.args[i]);
            v.push_back(Packet{l.coord, l.value});
        }
        return v;
    }

    // A result's last merge has landed: the epilogue that waited for it applies (#759).
    void finish(Live& r, const std::string& w) {
        if (r.merges_left != 0 || !r.epilogue) return;
        r.value = apply_epilogue(r.epilogue->first, r.epilogue->second, r.coord, std::move(r.value), w);
        r.epilogue.reset();
    }

    // The epilogue's stages on tile `y`, in order, on the flat machine's kernels (its BiasAdd, Activation, Requant,
    // RequantChannels and BlockConvert), so the bits are the flat machine's.
    std::vector<float> apply_epilogue(const std::vector<EpilogueStage>& stages, const std::vector<Packet>& operands,
                                      const TileCoord& y, std::vector<float> v, const std::string& w) const {
        TileProgram k("epilogue");
        k.add_operand(scratch("y", y, &v));
        for (std::size_t i = 0; i < operands.size(); ++i) k.add_operand(scratch("e" + std::to_string(i), operands[i].coord, &operands[i].value));
        std::size_t next = 0;
        TileKernelState st;
        try {
            for (const EpilogueStage& s : stages) {
                TileOp op;
                op.outputs = {TileCoord{"y", 0, 0}};
                if (s.op == "add") {
                    op.kind = TileOpKind::BiasAdd;
                    op.inputs = {TileCoord{"e" + std::to_string(next++), 0, 0}};
                } else if (s.op == "mxint8" || s.op == "mxfp8") {
                    op.kind = TileOpKind::BlockConvert;
                    op.format = s.op;
                } else if (s.op == "scale" && s.operands == 2) {
                    op.kind = TileOpKind::RequantChannels;
                    op.inputs = {TileCoord{"e" + std::to_string(next), 0, 0}, TileCoord{"e" + std::to_string(next + 1), 0, 0}};
                    next += 2;
                } else if (s.op == "scale") {
                    op.kind = TileOpKind::Requant;
                    op.scale_m = s.m;
                    op.scale_shift = s.shift;
                } else {
                    op.kind = TileOpKind::Activation;
                    op.act = s.op == "gelu" ? ActivationFn::Gelu : s.op == "silu" ? ActivationFn::Silu
                           : s.op == "atan" ? ActivationFn::Atan : ActivationFn::Relu;
                }
                apply(k, op, st);
            }
        } catch (const std::exception& e) {
            throw BehavioralError(w + ": its epilogue: " + e.what());
        }
        return k.operand("y").values;
    }

    // LU's five tile functions, on the flat machine's kernels (tile_kernels.hpp), each tile its own one-tile
    // operand: a pivot's rows are the tile's own, 0 to its height.
    void lu_call(const MeshAction& a, const TileCoord& out, const std::string& w) {
        if (a.accumulate) throw BehavioralError(w + ": " + a.op + " writes a fresh result; it does not accumulate");
        std::vector<const Live*> in;
        for (const SlotRef& s : a.args) in.push_back(&slots_.at(s));
        const auto shape = [&](const TileCoord& t) {
            const TensorOperand& o = dram_.operand(t.operand);
            return std::make_pair(o.row_end(t.ti) - o.row_begin(t.ti), o.col_end(t.tj) - o.col_begin(t.tj));
        };
        const auto dims = [&](const TileCoord& t) {
            const auto [r, c] = shape(t);
            return t.to_string() + " is " + std::to_string(r) + "x" + std::to_string(c);
        };
        const std::string& type = dram_.operand(out.operand).type;
        // laswp(p, x) reads a pivot tile, an int32 vector; every other operand is the result's.
        const std::size_t piv = a.op == "laswp" ? 0 : in.size();
        const auto zs = shape(out);
        for (std::size_t i = 0; i < in.size(); ++i) {
            if (i == piv) check_pivot_tile(in[i]->coord, zs.first, w);
            else if (dram_.operand(in[i]->coord.operand).type != type)
                throw BehavioralError(w + ": " + a.op + "'s operands and result share one number system");
        }
        if (!dram_.operand(out.operand).fp32())                // gemm's kernel would take an integer tile
            throw BehavioralError(w + ": " + a.op + " computes in fp32, and " + out.to_string() + " is " + type);
        const Live& x = *in.back();                     // the tile the call transforms (gemm_sub: c is first)
        const bool sub = a.op == "gemm_sub";
        const Live& c = sub ? *in[0] : x;
        if (shape(c.coord) != zs)
            throw BehavioralError(w + ": " + a.op + "'s result is its operand's shape: " + dims(c.coord) + ", " + dims(out));

        TileProgram k("call");
        k.add_operand(scratch("z", out, &c.value));     // the result starts as the operand it transforms
        TileOp op;
        op.outputs = {TileCoord{"z", 0, 0}};
        op.pivot_slot = 0;
        TileKernelState st;
        std::vector<TileOp> ops;
        if (a.op == "getrf") {
            if (zs.first != zs.second) throw BehavioralError(w + ": getrf factors a square tile: " + dims(out));
            op.kind = TileOpKind::LuDiagFactor;
            ops.push_back(op);
        } else if (sub) {
            const Live& l = *in[1];
            const Live& u = *in[2];
            const auto ls = shape(l.coord), us = shape(u.coord);
            if (ls.first != zs.first || us.second != zs.second || ls.second != us.first)
                throw BehavioralError(w + ": gemm_sub(c, l, u) is c - l . u: " + dims(c.coord) + ", " + dims(l.coord) + ", " +
                                      dims(u.coord));
            k.add_operand(scratch("l", l.coord, &l.value));
            k.add_operand(scratch("u", u.coord, &u.value));
            op.kind = TileOpKind::MatMulAccum;
            op.alpha = -1.0f;
            op.inputs = {TileCoord{"l", 0, 0}, TileCoord{"u", 0, 0}};
            ops.push_back(op);
        } else {
            if (a.op == "laswp") {                      // the pivot's row swaps (trsm_ll's come from a permuted feed)
                st.pivots[0] = pivot_swaps(*in[piv], zs.first, w);
                op.kind = TileOpKind::PivotApply;
                ops.push_back(op);
            }
            if (a.op != "laswp") {
                const Live& d = *in[0];
                const auto ds = shape(d.coord);
                if (ds.first != ds.second)
                    throw BehavioralError(w + ": " + a.op + "'s first operand is a diagonal tile, square: " + dims(d.coord));
                if (a.op == "trsm_ur" ? zs.second != ds.first : zs.first != ds.first)
                    throw BehavioralError(w + ": " + a.op + "'s tile does not fit its diagonal tile: " + dims(d.coord) + ", " +
                                          dims(x.coord));
                k.add_operand(scratch("d", d.coord, &d.value));
                op.kind = a.op == "trsm_ur" ? TileOpKind::TrsmUpperRight : TileOpKind::TrsmLowerLeft;
                op.inputs = {TileCoord{"d", 0, 0}};
                ops.push_back(op);
            }
        }
        try {
            for (const TileOp& o : ops) apply(k, o, st);
        } catch (const std::exception& e) {
            throw BehavioralError(w + ": " + e.what());
        }
        std::vector<float> v = k.operand("z").values;
        std::vector<float> pv;
        if (a.op == "getrf") pv = pivot_tile(*a.tile2, zs.first, st.pivots[0], w);
        for (const SlotRef& s : a.args) read(s, w);
        fill(*a.to, out, std::move(v), a.reads);
        slots_.at(*a.to).merges_left = a.merges;
        if (a.op == "getrf") fill(*a.to2, *a.tile2, std::move(pv), a.reads2);
        ++sum_.calls;
    }

    // A permuted feed's tile: x's rows in pivot p's order, written as `as`, a tile of x's shape.
    std::vector<float> permuted(const MeshAction& a, std::vector<float> v, const std::string& w) const {
        const auto shape = [&](const TileCoord& t) {
            const TensorOperand& o = dram_.operand(t.operand);
            return std::make_pair(o.row_end(t.ti) - o.row_begin(t.ti), o.col_end(t.tj) - o.col_begin(t.tj));
        };
        if (shape(a.tile) != shape(*a.as) || dram_.operand(a.tile.operand).type != dram_.operand(a.as->operand).type)
            throw BehavioralError(w + ": a permuted feed writes " + a.as->to_string() + " with " + a.tile.to_string() +
                                  "'s shape and number system");
        // The words move whole, in the kernel's order of swaps, so any number system permutes alike.
        const auto [rows, cols] = shape(a.tile);
        for (const auto& [r, with] : pivot_swaps(slots_.at(*a.permute_from), rows, w))
            std::swap_ranges(v.begin() + std::ptrdiff_t(r) * cols, v.begin() + std::ptrdiff_t(r + 1) * cols,
                             v.begin() + std::ptrdiff_t(with) * cols);
        return v;
    }

    // A pivot tile is an int32 vector tile as tall as the diagonal tile it pivots: entry d is the row swapped
    // with row d, in the tile's own rows (d: none). getrf's kernel records a swap only where the rows differ,
    // in increasing d, so the two forms convert exactly.
    void check_pivot_tile(const TileCoord& t, Dim height, const std::string& w) const {
        const TensorOperand& o = dram_.operand(t.operand);
        const Dim rows = o.row_end(t.ti) - o.row_begin(t.ti), cols = o.col_end(t.tj) - o.col_begin(t.tj);
        if (o.type != "int32" || cols != 1 || rows != height)
            throw BehavioralError(w + ": a pivot tile is an int32 vector tile of " + std::to_string(height) + " entries, and " +
                                  t.to_string() + " is " + o.type + " " + std::to_string(rows) + "x" + std::to_string(cols));
    }
    std::vector<float> pivot_tile(const TileCoord& t, Dim height, const std::vector<std::pair<Dim, Dim>>& swaps,
                                  const std::string& w) const {
        check_pivot_tile(t, height, w);
        TensorOperand o = scratch("p", t, nullptr);
        for (Dim d = 0; d < height; ++d) o.set_value(d, 0, static_cast<double>(d));
        for (const auto& [r, with] : swaps) o.set_value(r, 0, static_cast<double>(with));
        return o.values;
    }
    std::vector<std::pair<Dim, Dim>> pivot_swaps(const Live& p, Dim height, const std::string& w) const {
        check_pivot_tile(p.coord, height, w);
        const TensorOperand o = scratch("p", p.coord, &p.value);
        std::vector<std::pair<Dim, Dim>> swaps;
        for (Dim d = 0; d < height; ++d) {
            const double v = o.value(d, 0);
            if (!(v >= static_cast<double>(d)) || v >= static_cast<double>(height) || v != static_cast<double>(static_cast<Dim>(v)))
                throw BehavioralError(w + ": pivot " + p.tile + "'s entry " + std::to_string(d) + " is " +
                                      std::to_string(static_cast<long long>(v)) + ": each is a row from " + std::to_string(d) +
                                      " to " + std::to_string(height - 1));
            if (static_cast<Dim>(v) != d) swaps.emplace_back(d, static_cast<Dim>(v));
        }
        return swaps;
    }

    [[noreturn]] void deadlock() const {
        std::vector<std::string> stuck;
        std::string msg = "dcsp " + p_->name + ": deadlock (D5), no process can run:";
        for (std::size_t i = 0; i < p_->processes.size(); ++i) {
            const MeshProcess& pr = p_->processes[i];
            if (pc_[i] == pr.actions.size()) continue;
            const MeshAction& a = p_->actions.at(pr.actions[pc_[i]]);
            stuck.push_back(where(pr, a) + ": " + wait_reason(a));
            msg += "\n  " + stuck.back();
        }
        throw DistributedDeadlock(msg, stuck);
    }
};

} // namespace sw::kpu::program::csp
