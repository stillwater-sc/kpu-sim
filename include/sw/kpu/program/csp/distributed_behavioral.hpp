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
// run the shared tile-op kernels (tile_kernels.hpp) in the operands' number systems, as the flat machine's L-B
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

#include <sw/kpu/program/csp/action_values.hpp>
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
        v_.reset(p, values);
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
                if (v_.wait_reason(a).empty()) {
                    v_.execute(a, where(pr, a));
                    executed_.push_back(pr.actions[pc_[i]]);
                    if (observer_) observer_(pr.actions[pc_[i]], v_.leaves(a));
                    ++pc_[i];
                    ++sum_.actions;
                    ran = true;
                }
            }
            if (!left) break;
            if (!ran) deadlock();
        }
        v_.check_end();
        sum_.calls = v_.calls();
        sum_.peak_live = v_.peak_live();
        return sum_;
    }

    const TileProgram& result() const { return v_.dram(); }

    // The actions in the order this run executed them: one valid interleaving of the processes, which
    // a level that needs a single order where the program has none (a node's L2 program at L-CA, whose
    // movers share it) takes from here.
    const std::vector<std::size_t>& executed() const { return executed_; }

    // Where an action leaves its tiles, for an observer that records the run (distributed_record.hpp): see
    // ActionValues::Left.
    using Left = ActionValues::Left;
    using Leaves = ActionValues::Leaves;
    // Called after each action run() executes, with the action's index and where it left its tiles.
    void observe(std::function<void(std::size_t, const Leaves&)> f) { observer_ = std::move(f); }

    // What a slot holds at the end: its tile's name and words, or nullopt when it is free.
    std::optional<std::pair<std::string, std::vector<float>>> slot(const SlotRef& at) const { return v_.slot(at); }

private:
    std::function<void(std::size_t, const Leaves&)> observer_;
    std::vector<std::size_t> executed_;   // the actions, in the order run() executed them
    const DistributedProgram* p_ = nullptr;
    ActionValues v_;                      // what the actions compute: DRAM, the slots, the store buffers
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

    [[noreturn]] void deadlock() const {
        std::vector<std::string> stuck;
        std::string msg = "dcsp " + p_->name + ": deadlock (D5), no process can run:";
        for (std::size_t i = 0; i < p_->processes.size(); ++i) {
            const MeshProcess& pr = p_->processes[i];
            if (pc_[i] == pr.actions.size()) continue;
            const MeshAction& a = p_->actions.at(pr.actions[pc_[i]]);
            stuck.push_back(where(pr, a) + ": " + v_.wait_reason(a));
            msg += "\n  " + stuck.back();
        }
        throw DistributedDeadlock(msg, stuck);
    }
};

} // namespace sw::kpu::program::csp
