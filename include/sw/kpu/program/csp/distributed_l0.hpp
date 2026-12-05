#pragma once
// ============================================================================
// include/sw/kpu/program/csp/distributed_l0.hpp
// The L0 trace of a csp 2 program, as its L-B executed it (the one-format migration's M3a; the user's decision of
// 2026-12-04, docs/plans/parametric-domain-flow-program.md §4.1). L-B stays the one place a CSP program becomes an
// L0 trace: the trace follows the order DistributedBehavioral ran the actions in (executed()), and
// TileProgramReference replays it to validate it, as it does a flat program's.
//
// Each action becomes the L0 ops a flat program's walker records for the same work:
//
//   load X to l3[n]:s                L3_LOAD X @ l3[n]:s
//   feed X from l3[n]:s to l2[n]:t   L3_MOVE X @ l3[n]:s, L2_STAGE X @ l2[n]:t
//   push X from l3[a]:s to l3[b]:t   L3_MOVE X @ l3[a]:s, L3_WRITEBACK X @ l3[b]:t   (a BlockMover's write into L3)
//   push X from l3[n]:s to dma       L3_STORE X @ l3[n]:s
//   drain X from l2[n]:r to l3[n]:s  its epilogue's ops on X, then L3_WRITEBACK X @ l3[n]:s
//   call gemm(a, b) to C at l2[n]:r  [ACC_INIT C from its init] MATMUL_ACCUM C += A . B, L2_STAGE C @ l2[n]:r;
//                                    each `acc` call one more MATMUL_ACCUM; the epilogue's ops after the last
//   call getrf / laswp / trsm_ll / trsm_ur / gemm_sub
//                                    LU_DIAG_FACTOR (a pivot slot of each pivot tile's own) / PIVOT_APPLY / TRSM_LOWER_LEFT /
//                                    TRSM_UPPER_RIGHT / MATMUL_ACCUM alpha -1, each in place on its result tile
//   a residency's last read          L3_RELEASE or L2_RELEASE, after the op that read it
//   a `reads 0` residency            released at the program's end
//
// An epilogue's stages are the walker's: add is BIAS_ADD, scale REQUANT (or REQUANT_CHANNELS), an activation
// ACTIVATION, mxint8 and mxfp8 BLOCK_CONVERT. Addresses carry the node as the L3 module and the compute tile, and
// bank 0 (banks are untimed, #417).
//
// ONE VALUE PER TILE. L0's replay holds one value per tile coordinate (its operand buffers), which each op updates
// in place; a csp 2 slot holds the copy it was filled with. The two agree while no slot is read after its tile has
// been recomputed. So each tile has a version, which every op that writes it advances; each slot keeps the version it
// copied; and a read of a copy whose tile has moved on (an operand, an epilogue's operand at the last merge, a store)
// is refused, naming both. A getrf's pivot tile has no values in L0 (the replay keeps the swaps in its own state), so
// a store of one is refused too (CodeRabbit, local review of M3a).
//
// NOT IN L0 (refused, by name): the calls with no L0 op (P2's box filters, P3's reductions, P7's transpose, `add`),
// a gather or a scatter, a renaming feed (LU's permuted feed `as`), an LU call whose result names another tile than
// the one it updates, and a second fresh gemm onto a tile the trace has computed (L0's MATMUL_ACCUM adds; a fresh
// result would need its buffer zeroed). The flat L0 never had these either.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/csp/csp_program.hpp>
#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/tile_program.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::program::csp {

class L0TraceError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

namespace l0_detail {

inline L3Address l3_of(const SlotRef& s) { return L3Address{static_cast<std::uint32_t>(s.node), s.slot, 0}; }
inline L2Address l2_of(const SlotRef& s) { return L2Address{static_cast<std::uint32_t>(s.node), s.slot}; }

}  // namespace l0_detail

// The L0 trace of `p` run from `inputs` in the order `executed` (DistributedBehavioral::executed() of that run): the
// inputs' operands, then the ops. TileProgramReference over it computes what the L-B run left in DRAM.
inline TileProgram distributed_l0(const DistributedProgram& p, const TileProgram& inputs, const std::vector<std::size_t>& executed) {
    using namespace l0_detail;
    const std::string who = "l0 trace of " + p.name + ": ";
    TileProgram t(p.name);
    for (const MeshOperand& o : p.operands) {
        if (!inputs.has_operand(o.name)) throw L0TraceError(who + "no values for operand " + o.name);
        t.add_operand(inputs.operand(o.name));
    }

    // Each live slot's tile and the reads it has left (0 and held: released at the end).
    struct Live {
        TileCoord tile;
        std::uint32_t reads_left = 0;
        bool held = false;
        std::uint64_t version = 0;              // its tile's version when it was filled
        bool pivot = false;                     // a getrf's pivot tile, or a copy of one: no values in L0
        std::uint32_t merges_left = 0;          // a result: the accumulating calls still to land
        const MeshAction* opener = nullptr;     // a result: the call that opened it (its epilogue)
        std::vector<TileCoord> epilogue_tiles;  //   and its epilogue's operands, as that call read them
        std::vector<std::uint64_t> epilogue_versions;
    };
    std::map<SlotRef, Live> live;
    std::set<std::string> computed;             // result tiles a fresh call has written
    // Each pivot tile's slot in the replay's pivot state: its own, so two factored operands' pivots (P[0], Q[0])
    // never share one (CodeRabbit, local review of M3a).
    std::map<std::string, int> pivot_slots;
    std::map<std::string, std::uint64_t> ver;   // each tile's version: advanced by every op that writes it
    const auto wrote = [&](const TileCoord& y) { ++ver[y.to_string()]; };
    const auto stale = [&](const TileCoord& tile, std::uint64_t v, const std::string& what) {
        if (ver[tile.to_string()] != v)
            throw L0TraceError(who + what + " reads a copy of " + tile.to_string() + " made before " + tile.to_string() +
                               " was recomputed: L0 holds one value per tile");
    };

    const auto release = [&](const SlotRef& s) {
        const Live& l = live.at(s);
        TileOp op;
        op.kind = s.pool == SlotRef::Pool::L3 ? TileOpKind::L3Release : TileOpKind::L2Release;
        op.outputs = {l.tile};
        if (s.pool == SlotRef::Pool::L3) op.l3 = l3_of(s);
        else op.l2 = l2_of(s);
        t.push(op);
        live.erase(s);
    };
    // A read of `s`: the last frees its slot, after the op that read it (the caller pushes that op first).
    std::vector<SlotRef> to_free;
    const auto read = [&](const SlotRef& s) {
        auto it = live.find(s);
        if (it == live.end()) throw L0TraceError(who + "a read of " + s.to_string() + ", which holds no tile");
        if (it->second.held) return;
        if (--it->second.reads_left == 0) to_free.push_back(s);
    };
    const auto flush = [&]() {
        for (const SlotRef& s : to_free) release(s);
        to_free.clear();
    };
    const auto open = [&](const SlotRef& s, const TileCoord& tile, std::uint32_t reads, bool pivot = false) {
        if (live.count(s)) throw L0TraceError(who + s.to_string() + " is written while it holds " + live.at(s).tile.to_string());
        Live l;
        l.tile = tile;
        l.reads_left = reads;
        l.held = reads == 0;
        l.version = ver[tile.to_string()];
        l.pivot = pivot;
        live[s] = l;
        TileOp op;
        if (s.pool == SlotRef::Pool::L2) {
            op.kind = TileOpKind::L2Stage;
            op.l2 = l2_of(s);
        } else {
            op.kind = TileOpKind::L3Writeback;
            op.l3 = l3_of(s);
        }
        op.outputs = {tile};
        return op;
    };
    // The tile a slot holds, for a read of its value: refused if the tile has been recomputed since the copy.
    const auto tile_at = [&](const SlotRef& s) -> const TileCoord& {
        const auto it = live.find(s);
        if (it == live.end()) throw L0TraceError(who + s.to_string() + " holds no tile");
        stale(it->second.tile, it->second.version, s.to_string());
        return it->second.tile;
    };
    // An epilogue's operands' tiles: the action's args from `first` on, as it reads them. A gemm's are read by the
    // call that opens its result, as L-B reads them, though its stages apply after the last merge: by then their
    // slots may hold other tiles.
    const auto operand_tiles = [&](const MeshAction& a, std::size_t first) {
        std::vector<TileCoord> v;
        for (std::size_t k = first; k < a.args.size(); ++k) v.push_back(tile_at(a.args[k]));
        return v;
    };
    // An epilogue's stages on `y`, reading `tiles` (operand_tiles) in its stages' order.
    const auto epilogue = [&](const MeshAction& a, const TileCoord& y, const std::vector<TileCoord>& tiles) {
        std::size_t k = 0;
        for (const EpilogueStage& st : a.epilogue) {
            VeOp v{};
            if (!parse_veop(st.op, v)) throw L0TraceError(who + "an epilogue stage '" + st.op + "' with no L0 op");
            TileOp op;
            op.outputs = {y};
            if (v == VeOp::Add) {
                op.kind = TileOpKind::BiasAdd;
                op.inputs = {tiles.at(k)};
            } else if (is_block_format(v)) {
                op.kind = TileOpKind::BlockConvert;
                op.format = block_format_of(v);
            } else if (v == VeOp::Scale && st.operands == 2) {
                op.kind = TileOpKind::RequantChannels;
                op.inputs = {tiles.at(k), tiles.at(k + 1)};
            } else if (v == VeOp::Scale) {
                op.kind = TileOpKind::Requant;
                op.scale_m = st.m;
                op.scale_shift = st.shift;
            } else {
                op.kind = TileOpKind::Activation;
                op.act = activation_of(v);
            }
            k += st.operands;
            t.push(op);
            wrote(y);
        }
    };

    for (const std::size_t ai : executed) {
        const MeshAction& a = p.actions.at(ai);
        const std::string w = "action " + std::to_string(ai) + " (" + a.tile.to_string() + "): ";
        if (!a.rows.empty()) throw L0TraceError(who + w + "a gather or a scatter has no L0 op");
        switch (a.kind) {
            case MeshAction::Kind::Load: {
                Live l;
                l.tile = a.tile;
                l.reads_left = a.reads;
                l.held = a.reads == 0;
                l.version = ver[a.tile.to_string()];
                if (live.count(*a.to)) throw L0TraceError(who + w + a.to->to_string() + " is loaded while it holds a tile");
                live[*a.to] = l;
                TileOp op;
                op.kind = TileOpKind::L3Load;
                op.outputs = {a.tile};
                op.l3 = l3_of(*a.to);
                t.push(op);
                break;
            }
            case MeshAction::Kind::Feed:
            case MeshAction::Kind::Push:
            case MeshAction::Kind::Drain: {
                if (a.permute || a.as) throw L0TraceError(who + w + "a renaming feed (LU's permuted feed) has no L0 op");
                const SlotRef& from = *a.from;
                const TileCoord src = tile_at(from);
                const bool pivot = live.at(from).pivot;
                if (pivot && !a.to)
                    throw L0TraceError(who + w + "a store of the pivot tile " + src.to_string() +
                                       ": L0 has no values for it (the replay keeps the swaps in its own state)");
                if (from.pool == SlotRef::Pool::L3) {
                    TileOp rd;
                    rd.kind = a.to ? TileOpKind::L3Move : TileOpKind::L3Store;   // into L2 or L3; or out to DRAM
                    rd.outputs = {src};
                    rd.l3 = l3_of(from);
                    t.push(rd);
                }
                if (!a.epilogue.empty()) epilogue(a, a.tile, operand_tiles(a, 0));
                read(from);
                for (const SlotRef& s : a.args) read(s);
                flush();   // the source frees before the destination opens, as L-B moves a tile
                if (a.to) t.push(open(*a.to, a.tile, a.reads, pivot));
                break;
            }
            case MeshAction::Kind::Store:
                break;   // its push read the slot (L3_STORE); DRAM is the trace's operand buffers
            case MeshAction::Kind::Call: {
                const bool lu = a.op == "getrf" || a.op == "laswp" || a.op == "trsm_ll" || a.op == "trsm_ur" ||
                                a.op == "gemm_sub";
                if (a.op != "gemm" && !lu) throw L0TraceError(who + w + "call " + a.op + " has no L0 op");
                if (a.accumulate) {
                    auto r = live.find(*a.to);
                    if (r == live.end()) throw L0TraceError(who + w + "an accumulating call into " + a.to->to_string() + ", which holds no result");
                    stale(r->second.tile, r->second.version, a.to->to_string());
                    TileOp mm;
                    mm.kind = TileOpKind::MatMulAccum;
                    mm.inputs = {tile_at(a.args.at(0)), tile_at(a.args.at(1))};
                    mm.outputs = {r->second.tile};
                    t.push(mm);
                    wrote(r->second.tile);
                    read(a.args.at(0));
                    read(a.args.at(1));
                    if (r->second.merges_left > 0 && --r->second.merges_left == 0 && r->second.opener) {
                        for (std::size_t k = 0; k < r->second.epilogue_tiles.size(); ++k)
                            stale(r->second.epilogue_tiles[k], r->second.epilogue_versions[k], "the epilogue of " + r->second.tile.to_string());
                        epilogue(*r->second.opener, r->second.tile, r->second.epilogue_tiles);
                    }
                    r->second.version = ver[r->second.tile.to_string()];
                    flush();
                    break;
                }
                const TileCoord& y = a.tile;
                if (a.op == "gemm") {
                    const bool fresh = !a.init;
                    if (fresh && computed.count(y.to_string()))
                        throw L0TraceError(who + w + "a second fresh gemm onto " + y.to_string() +
                                           ": L0's MATMUL_ACCUM adds, and has no op to zero its tile first");
                    // A fresh gemm starts from zero; L0's adds onto the tile's buffer, so the buffer must be zero: a
                    // tile loaded with values (C, inout) cannot be a fresh result (CodeRabbit, local review of M3a).
                    if (fresh && !computed.count(y.to_string())) {
                        const TensorOperand& yo = t.operand(y.operand);
                        for (Dim r = yo.row_begin(y.ti); r < yo.row_end(y.ti); ++r)
                            for (Dim c = yo.col_begin(y.tj); c < yo.col_end(y.tj); ++c)
                                if (yo.value(r, c) != 0.0)
                                    throw L0TraceError(who + w + "a fresh gemm onto " + y.to_string() + ", whose values are "
                                                       "not zero: L0's MATMUL_ACCUM adds onto them; start it with `init`");
                    }
                    if (a.init) {
                        TileOp in;
                        in.kind = TileOpKind::AccInit;
                        in.inputs = {tile_at(a.args.at(2))};
                        in.outputs = {y};
                        t.push(in);
                        wrote(y);
                    }
                    TileOp mm;
                    mm.kind = TileOpKind::MatMulAccum;
                    mm.inputs = {tile_at(a.args.at(0)), tile_at(a.args.at(1))};
                    mm.outputs = {y};
                    t.push(mm);
                    wrote(y);
                    computed.insert(y.to_string());
                    const std::vector<TileCoord> epi = operand_tiles(a, 2 + (a.init ? 1 : 0));
                    for (const SlotRef& s : a.args) read(s);   // every operand, its epilogue's too, as L-B reads them
                    if (a.merges == 0) epilogue(a, y, epi);
                    // L-B reads a call's operands, freeing their slots, before it fills the result's: an init or an
                    // in-place update stages the result under the name its input copy held.
                    flush();
                    t.push(open(*a.to, y, a.reads));
                    if (a.merges > 0) {
                        live.at(*a.to).merges_left = a.merges;
                        live.at(*a.to).opener = &a;
                        live.at(*a.to).epilogue_tiles = epi;
                        for (const TileCoord& e : epi) live.at(*a.to).epilogue_versions.push_back(ver[e.to_string()]);
                    }
                    break;
                }
                // LU: each updates its tile in place, so its result names the tile it reads as `x`.
                const SlotRef& x = a.op == "getrf" ? a.args.at(0) : a.op == "gemm_sub" ? a.args.at(0) : a.args.at(1);
                if (tile_at(x).to_string() != y.to_string())
                    throw L0TraceError(who + w + a.op + " writes " + y.to_string() + " from " + tile_at(x).to_string() +
                                       ": a renaming call has no L0 op (an L0 LU op updates its tile in place)");
                TileOp op;
                op.outputs = {y};
                if (a.op == "getrf") {
                    op.kind = TileOpKind::LuDiagFactor;
                    if (!a.tile2) throw L0TraceError(who + w + "getrf with no pivot result");
                    if (pivot_slots.count(a.tile2->to_string()))
                        throw L0TraceError(who + w + "a second getrf writes the pivot " + a.tile2->to_string());
                    op.pivot_slot = static_cast<int>(pivot_slots.size());
                    pivot_slots[a.tile2->to_string()] = op.pivot_slot;
                } else if (a.op == "laswp") {
                    op.kind = TileOpKind::PivotApply;
                    const auto ps = pivot_slots.find(tile_at(a.args.at(0)).to_string());
                    if (ps == pivot_slots.end())
                        throw L0TraceError(who + w + "laswp reads " + tile_at(a.args.at(0)).to_string() + ", which no getrf wrote");
                    op.pivot_slot = ps->second;
                } else if (a.op == "trsm_ll" || a.op == "trsm_ur") {
                    op.kind = a.op == "trsm_ll" ? TileOpKind::TrsmLowerLeft : TileOpKind::TrsmUpperRight;
                    op.inputs = {tile_at(a.args.at(0))};
                } else {
                    op.kind = TileOpKind::MatMulAccum;
                    op.alpha = -1.0f;
                    op.inputs = {tile_at(a.args.at(1)), tile_at(a.args.at(2))};
                }
                t.push(op);
                wrote(y);
                for (const SlotRef& s : a.args) read(s);
                flush();   // the operands' slots free before the result's opens, as L-B runs a call
                t.push(open(*a.to, y, a.reads));
                if (a.to2) t.push(open(*a.to2, *a.tile2, a.reads2, true));
                break;
            }
        }
    }
    // What the program holds to its end (`reads 0`) is released there, so the replay ends with every slot free.
    std::vector<SlotRef> held;
    for (const auto& [s, l] : live) held.push_back(s);
    for (const SlotRef& s : held) release(s);
    return t;
}

}  // namespace sw::kpu::program::csp
