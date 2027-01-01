#pragma once
// ============================================================================
// include/sw/kpu/program/csp/action_values.hpp
// The VALUES of a csp 2 program's actions, one action at a time (#795): the tiles in DRAM, in every live slot and in
// every DMA engine's store buffer, and what each action does to them. L-B (distributed_behavioral.hpp) decides WHEN
// an action runs, in a fair interleaving of the processes; this decides WHAT it computes. L-T1 (#795) applies the
// same actions in its own timed order, so a level never carries a second copy of the tile functions.
//
//   reset(p, values)   DRAM starts as `values`, every slot free, every store buffer empty
//   wait_reason(a)     empty when `a` can run on this state; otherwise what it waits for
//   execute(a, w)      runs `a`: a load, push, feed, drain, store or call (`w` names it in an error)
//   check_end()        a program that ends with a residency still expecting reads or merges is refused
//
// The tile functions and their semantics are documented with L-B, in distributed_behavioral.hpp.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/csp/tile_values.hpp>
#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/tile_kernels.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::program::csp {

class ActionValues {
public:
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

    // DRAM starts as `values` (an operand per declared operand, of its declared type, accumulator, shape and
    // tiling); every slot is free, but the preloaded ones (#1057), and every store buffer empty.
    // The program's structure (validate_structure) and its call forms are checked first, as L-B always has.
    // Nothing of `p` is kept: it need not outlive this state (CodeRabbit, local review of #795 PR 1).
    void reset(const DistributedProgram& p, const TileProgram& values) {
        if (const std::string bad = validate_structure(p); !bad.empty())
            throw BehavioralError("dcsp " + p.name + ": " + bad);
        refuse_unrunnable_calls(p);
        name_ = p.name;
        channels_ = p.channels;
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
        calls_ = 0;
        peak_live_ = 0;
        // The preloads (#1057): each tile in its L3 slot before the first action, with the values its Load would have
        // read from DRAM.
        for (const MeshPreload& pl : p.preloads)
            fill(pl.to, pl.tile, extract_tile(dram_.operand(pl.tile.operand), pl.tile.ti, pl.tile.tj), pl.reads);
    }

    // At the end: a residency still expecting merges, or reads (its credit would never return), is refused, and so is
    // a tile pushed into a DMA engine's store buffer that no store took (CodeRabbit, local review of #795 PR 1).
    void check_end() const {
        for (std::size_t c = 0; c < buffers_.size(); ++c)
            if (!buffers_[c].empty())
                throw BehavioralError("dcsp " + name_ + ": the program ends with " + std::to_string(buffers_[c].size()) +
                                      " tile(s) in channel " + channels_.at(c).name + "'s store buffer (" +
                                      buffers_[c].front().coord.to_string() + " first), which no store took");
        for (const auto& [at, s] : slots_) {
            if (s.merges_left > 0)
                throw BehavioralError("dcsp " + name_ + ": the program ends with " + s.tile + " in " + at.to_string() +
                                      " still expecting " + std::to_string(s.merges_left) + " merge(s)");
            if (s.reads_left > 0)
                throw BehavioralError("dcsp " + name_ + ": the program ends with " + s.tile + " in " + at.to_string() +
                                      " still expecting " + std::to_string(s.reads_left) +
                                      " read(s), so its credit never returns");
        }
    }

    const TileProgram& dram() const { return dram_; }
    const std::map<SlotRef, Live>& slots() const { return slots_; }   // every live residency, the L1 stations' too
    std::size_t calls() const { return calls_; }
    std::size_t peak_live() const { return peak_live_; }   // slots holding a residency at once
    // What a slot holds now: its tile's name and words, or nullopt when it is free. An L1 station is no slot of the
    // program's to read: the harness reads one through the backdoor, its own interface (csp/backdoor.hpp, #284).
    std::optional<std::pair<std::string, std::vector<float>>> slot(const SlotRef& at) const {
        if (at.pool == SlotRef::Pool::L1)
            throw std::invalid_argument(at.to_string() + " is an L1 station: the harness reads it through the backdoor "
                                        "(csp::backdoor::l1, #284), never as a slot");
        const auto it = slots_.find(at);
        if (it == slots_.end()) return std::nullopt;
        return std::make_pair(it->second.tile, it->second.value);
    }

    // Where action `a` left its tiles, once it has run (see Left).
    Leaves leaves(const MeshAction& a) const {
        Leaves out;
        const auto in = [&](const SlotRef& s) {
            // An L1 station takes no snapshot (#962): a lane holds one vector, not a tile, and a receiver is a station a
            // .dflow v7 snapshot cannot name. The harness reads them through the backdoor (backdoor.hpp).
            if (s.pool == SlotRef::Pool::L1) return;
            const auto it = slots_.find(s);
            if (it == slots_.end()) return;
            out.push_back(Left{it->second.coord, s.pool == SlotRef::Pool::L3 ? "l3" : "l2", static_cast<std::uint32_t>(s.node),
                               s.slot, it->second.value});
        };
        if (a.kind == MeshAction::Kind::Store) {
            if (!a.rows.empty()) return out;   // a scatter
            const TensorOperand& op = dram_.operand(a.tile.operand);
            out.push_back(Left{a.tile, "dram", 0xFFFFFFFFu, 0xFFFFFFFFu, extract_tile(op, a.tile.ti, a.tile.tj)});
            return out;
        }
        if (a.to) in(*a.to);     // a load, feed, push or drain's slot; a call's result (fresh or accumulated)
        if (a.to2) in(*a.to2);   // a call's second result: getrf's pivot
        return out;              // empty: a push into a DMA engine's store buffer
    }

    // Calls whose form no level runs (L-B, L-T1), found before the run: otherwise an `acc` form would wait for a result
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
        const MeshChannel& c = channels_.at(a.channel);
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

    // Run `a` on this state; `w` names it in an error. wait_reason(a) must be empty.
    void execute(const MeshAction& a, const std::string& w) {
        switch (a.kind) {
            case MeshAction::Kind::Stream: {   // #962: one vector of the tile, one L2 row, into a lane
                const Live& src = slots_.at(*a.from);
                const TensorOperand& op = dram_.operand(src.coord.operand);
                const Dim rows = op.row_end(src.coord.ti) - op.row_begin(src.coord.ti);
                const Dim cols = op.col_end(src.coord.tj) - op.col_begin(src.coord.tj);
                const Dim k = a.vector->index;
                if (k >= (a.vector->column ? cols : rows))   // validate_structure checks it against the declaration
                    throw BehavioralError(w + ": a stream of " + src.tile + "'s " + (a.vector->column ? "column " : "row ") +
                                          std::to_string(k) + ", which it does not have");
                std::vector<float> v;
                if (a.vector->column)
                    for (Dim r = 0; r < rows; ++r) v.push_back(src.value[static_cast<std::size_t>(r) * cols + k]);
                else
                    v.assign(src.value.begin() + static_cast<std::ptrdiff_t>(std::size_t(k) * cols),
                             src.value.begin() + static_cast<std::ptrdiff_t>(std::size_t(k + 1) * cols));
                const TileCoord coord = src.coord;
                const std::string name = src.tile + (a.vector->column ? " col " : " row ") + std::to_string(k);
                read(*a.from, w);
                fill(*a.to, coord, std::move(v), a.reads);
                slots_.at(*a.to).tile = name;   // a lane holds one vector of its tile: "A[0,0] row 3"
                return;
            }
            case MeshAction::Kind::Collect: {   // #962: the receiver's tile, through the Combiner's stages, into L2
                std::vector<float> v = slots_.at(*a.from).value;
                if (!a.epilogue.empty()) {   // as a gemm's epilogue: the same stages on the same whole result
                    v = apply_epilogue(a.epilogue, epilogue_operands(a), a.tile, std::move(v), w);
                    for (const SlotRef& s : a.args) read(s, w);
                }
                read(*a.from, w);
                fill(*a.to, a.tile, std::move(v), a.reads);
                return;
            }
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
                fill(*a.to, a.tile, extract_tile(op, a.tile.ti, a.tile.tj), a.reads);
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
                insert_tile(dram_.operand(pk.coord.operand), pk.coord.ti, pk.coord.tj, pk.value);
                return;
            }
            case MeshAction::Kind::Call:
                call(a, w);
                return;
        }
    }

private:
    std::string name_;                          // the program's, for its errors
    std::vector<MeshChannel> channels_;         // its channels: a store buffer's name and credits
    TileProgram dram_;
    std::map<SlotRef, Live> slots_;
    std::vector<std::deque<Packet>> buffers_;   // per channel into a DMA engine: its store buffer
    std::size_t calls_ = 0, peak_live_ = 0;

    void read(const SlotRef& s, const std::string& w) {
        auto it = slots_.find(s);
        if (it == slots_.end())                                  // run() checks a call's reads first; a guard
            throw BehavioralError(w + ": reads " + s.to_string() + ", which no longer holds a tile");
        // An L1 station held to the end (reads 0) is the harness's, read only through the backdoor (#962; D4 refuses
        // it before a run): a lane streams its vector once.
        if (it->second.held && s.pool == SlotRef::Pool::L1)
            throw BehavioralError(w + ": reads " + s.to_string() + ", which is held to the end (reads 0): an L1 station held "
                                  "so is read only through the harness's backdoor");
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
        peak_live_ = std::max(peak_live_, slots_.size());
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
        if (a.op == "pass") {   // #962: the identity; lane i's vector is the result's row i, unchanged
            const TensorOperand& yo = dram_.operand(a.tile.operand);
            const Dim cols = yo.col_end(a.tile.tj) - yo.col_begin(a.tile.tj);
            std::vector<float> v;
            for (const SlotRef& lane : a.args) {
                const Live& l = slots_.at(lane);
                const TensorOperand& xo = dram_.operand(l.coord.operand);
                if (xo.type != yo.type || xo.acc_type() != yo.acc_type())
                    throw BehavioralError(w + ": a pass carries its lanes' words unchanged, so " + a.tile.operand + " is in " +
                                          l.tile + "'s number system, " + xo.type + ", not " + yo.type);
                if (l.value.size() != cols)
                    throw BehavioralError(w + ": lane " + lane.to_string() + " holds " + l.tile + ", " +
                                          std::to_string(l.value.size()) + " element(s), and a row of " + a.tile.to_string() +
                                          " has " + std::to_string(cols));
                v.insert(v.end(), l.value.begin(), l.value.end());
            }
            for (const SlotRef& lane : a.args) read(lane, w);
            fill(*a.to, a.tile, std::move(v), a.reads);
            ++calls_;
            return;
        }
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
            ++calls_;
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
            ++calls_;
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
            ++calls_;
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
            ++calls_;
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
        ++calls_;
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
        ++calls_;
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
};

} // namespace sw::kpu::program::csp
