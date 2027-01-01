#pragma once
// ============================================================================
// include/sw/kpu/program/csp/distributed_tileops.hpp
// The tile-op trace of a csp 2 program, as its L-B executed it (the one-format migration's M3a; the user's decision of
// 2026-12-04, docs/plans/parametric-domain-flow-program.md §4.1). L-B stays the one place a CSP program becomes an
// tile-op trace: the trace follows the order DistributedBehavioral ran the actions in (executed()), and
// TileProgramReference replays it to validate it, as it does a flat program's.
//
// Each action becomes the trace ops a flat program's walker records for the same work:
//
//   load X to l3[n]:s                L3_LOAD X @ l3[n]:s
//   feed X from l3[n]:s to l2[n]:t   L3_MOVE X @ l3[n]:s, L2_STAGE X @ l2[n]:t
//   push X from l3[a]:s to l3[b]:t   L3_MOVE X @ l3[a]:s, L3_WRITEBACK X @ l3[b]:t   (a BlockMover's write into L3)
//   push X from l3[n]:s to dma       L3_STORE X @ l3[n]:s
//   drain X from l2[n]:r to l3[n]:s  its epilogue's ops on X, then L3_WRITEBACK X @ l3[n]:s
//   call gemm(a, b) to C at l2[n]:r  [FEED init (South), ACC_INIT C from its init] FEED A (West), FEED B (North),
//                                    MATMUL_ACCUM C += A . B, L2_STAGE C @ l2[n]:r; each `acc` call its two FEEDs and
//                                    one more MATMUL_ACCUM; after the last, the epilogue's ops and DRAIN C (North)
//   call getrf / laswp / trsm_ll / trsm_ur / gemm_sub
//                                    LU_DIAG_FACTOR (a pivot slot of each pivot tile's own) / PIVOT_APPLY / TRSM_LOWER_LEFT /
//                                    TRSM_UPPER_RIGHT / MATMUL_ACCUM alpha -1, each in place on its result tile
//   a residency's last read          L3_RELEASE or L2_RELEASE, after the op that read it
//   a `reads 0` residency            released at the program's end
//
// Each op carries `line N`, the line its action was written on (a generated program's actions have none).
// An epilogue's stages are the walker's: add is BIAS_ADD, scale REQUANT (or REQUANT_CHANNELS), an activation
// ACTIVATION, mxint8 and mxfp8 BLOCK_CONVERT. Addresses carry the node as the L3 module and the compute tile, and
// bank 0 (banks are untimed, #417).
//
// ONE VALUE PER TILE. the tile-op trace's replay holds one value per tile coordinate, in operand buffers that are also its DRAM,
// and each op updates them in place. L-B holds a copy in each slot, and changes DRAM only at a store. The two agree
// while no read can tell them apart, and the trace refuses, by name, every program where one could (CodeRabbit on
// M3a's local reviews and on #784):
//   - VERSIONS. Each tile has a version, which every op that writes it advances. Each slot keeps the version it
//     copied, and a read of a stale copy is refused. DRAM's version advances only at a store, with the version its
//     push carried. A load is refused while DRAM's version is behind the tile's (a recomputed tile not yet stored).
//     So is a program that ends with a computed tile of a non-temp operand unstored (L-B's DRAM keeps the old one).
//   - ONE COPY A MODULE. Two live copies of one tile in one L3 module, or in one compute tile's L2, are refused.
//   - PIVOTS. A getrf's pivot tile holds no values in the tile-op trace: the replay keeps the swaps in its own state, under the
//     pivot's slot. Each slot that holds a pivot carries its getrf's id, through every copy. laswp takes the swaps
//     its pivot slot names. It is refused when the swaps would land in another row block, since the replay applies
//     them by absolute row. A numeric read of a pivot (an operand, a bias, an init) is refused, and so is a store.
//   - FRESH RESULTS. A fresh gemm starts from zero, and the tile-op trace's MATMUL_ACCUM adds. So a fresh gemm is refused onto a
//     tile already written, or whose values are not zero.
//   - INITS. An init is a one-column operand, broadcast down the rows, or a tile the shape of its result.
//   - ALIASES. An epilogue operand that is its call's own result is refused: the op that writes the result comes
//     before it.
//
// NOT IN THE TILE-OP TRACE (refused, by name): the calls with no trace op (P2's box filters, P3's reductions, P7's transpose, `add`),
// a gather or a scatter, a renaming feed (LU's permuted feed `as`), an LU call whose result names another tile than
// the one it updates, and a second fresh gemm onto a tile the trace has computed (the tile-op trace's MATMUL_ACCUM adds; a fresh
// result would need its buffer zeroed). The flat program's trace never had these either.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/csp/vocabulary.hpp>
#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/tile_program.hpp>
#include <sw/kpu/program/tile_program_reference.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::program::csp {

class TileOpsTraceError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

namespace tileops_detail {

inline L3Address l3_of(const SlotRef& s) { return L3Address{static_cast<std::uint32_t>(s.node), s.slot, 0}; }
inline L2Address l2_of(const SlotRef& s) { return L2Address{static_cast<std::uint32_t>(s.node), s.slot}; }

}  // namespace tileops_detail

// The tile-op trace of `p` run from `inputs` in the order `executed` (DistributedBehavioral::executed() of that run): the
// inputs' operands, then the ops. TileProgramReference over it computes what the L-B run left in DRAM.
inline TileProgram distributed_tileops(const DistributedProgram& p, const TileProgram& inputs, const std::vector<std::size_t>& executed) {
    using namespace tileops_detail;
    const std::string who = "tile-op trace of " + p.name + ": ";
    TileProgram t(p.name);
    for (const MeshOperand& o : p.operands) {
        if (!inputs.has_operand(o.name)) throw TileOpsTraceError(who + "no values for operand " + o.name);
        t.add_operand(inputs.operand(o.name));
    }

    // Each live slot's tile and the reads it has left (0 and held: released at the end).
    struct Live {
        TileCoord tile;
        std::uint32_t reads_left = 0;
        bool held = false;
        std::uint64_t version = 0;              // its tile's version when it was filled
        int pivot = -1;                         // a getrf's pivot tile, or a copy of one: that getrf's pivot slot
        std::uint32_t merges_left = 0;          // a result: the accumulating calls still to land
        const MeshAction* opener = nullptr;     // a result: the call that opened it (its epilogue)
        std::vector<TileCoord> epilogue_tiles;  //   and its epilogue's operands, as that call read them
        std::vector<std::uint64_t> epilogue_versions;
    };
    std::map<SlotRef, Live> live;
    // Each L1 receiver a gemm filled (#962), and the version of its tile then: not a slot of the trace's (L1 is not in
    // it), so its collect finds the tile here.
    std::map<SlotRef, std::pair<TileCoord, std::uint64_t>> receivers;
    // Each getrf's pivot slot in the replay's pivot state: its own, so two factored operands' pivots (P[0], Q[0])
    // never share one. With it, the first row of the tile it factored, where its swaps apply.
    std::vector<Dim> pivot_rows;
    std::map<std::string, std::uint64_t> ver;   // each tile's version: advanced by every op that writes it
    std::map<std::string, std::uint64_t> dram;  // the version DRAM holds: advanced by a store
    std::map<std::size_t, std::deque<std::pair<TileCoord, std::uint64_t>>> packets;   // a store buffer's, per channel
    const auto wrote = [&](const TileCoord& y) { ++ver[y.to_string()]; };
    const auto stale = [&](const TileCoord& tile, std::uint64_t v, const std::string& what) {
        if (ver[tile.to_string()] != v)
            throw TileOpsTraceError(who + what + " reads a copy of " + tile.to_string() + " made before " + tile.to_string() +
                               " was recomputed: the tile-op trace holds one value per tile");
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
        if (it == live.end()) throw TileOpsTraceError(who + "a read of " + s.to_string() + ", which holds no tile");
        if (it->second.held) return;
        if (--it->second.reads_left == 0) to_free.push_back(s);
    };
    const auto flush = [&]() {
        for (const SlotRef& s : to_free) release(s);
        to_free.clear();
    };
    // A second live copy of a tile in one L3 module or one L2: the replay holds a tile once in each.
    const auto one_copy = [&](const SlotRef& s, const TileCoord& tile) {
        for (const auto& [at, l] : live)
            if (at.pool == s.pool && at.node == s.node && l.tile.to_string() == tile.to_string())
                throw TileOpsTraceError(who + "two live copies of " + tile.to_string() + " in " +
                                   (s.pool == SlotRef::Pool::L3 ? "l3[" : "l2[") + std::to_string(s.node) + "] (" +
                                   at.to_string() + ", " + s.to_string() + "): the tile-op trace holds a tile once in each");
    };
    const auto open = [&](const SlotRef& s, const TileCoord& tile, std::uint32_t reads, int pivot = -1) {
        if (live.count(s)) throw TileOpsTraceError(who + s.to_string() + " is written while it holds " + live.at(s).tile.to_string());
        one_copy(s, tile);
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
    // The tile a slot holds, for a read of its value: refused if the tile has been recomputed since the copy, and,
    // for a numeric read, if it is a pivot.
    const auto held_at = [&](const SlotRef& s) -> const Live& {
        const auto it = live.find(s);
        if (it == live.end()) throw TileOpsTraceError(who + s.to_string() + " holds no tile");
        stale(it->second.tile, it->second.version, s.to_string());
        return it->second;
    };
    const auto tile_at = [&](const SlotRef& s) -> const TileCoord& {
        const Live& l = held_at(s);
        if (l.pivot >= 0)
            throw TileOpsTraceError(who + s.to_string() + " holds the pivot tile " + l.tile.to_string() +
                               ", read as numbers: the tile-op trace has no values for a pivot");
        return l.tile;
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
            if (!parse_veop(st.op, v)) throw TileOpsTraceError(who + "an epilogue stage '" + st.op + "' with no trace op");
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
            // An epilogue's ops name the line that declared them, the action carrying it (a deferred epilogue's opener,
            // not the call that completes the chain; CodeRabbit, local review of M5-2g).
            if (a.line > 0) op.label = "line " + std::to_string(a.line);
            t.push(op);
            wrote(y);
        }
    };

    // The Streamer's legs, as the walker records them (M5-2g): a FEED for each operand a gemm streams from L2 into
    // the array (A on the West port, B on the North, an init on the South), and a DRAIN as its result leaves the
    // array (North), once its chain is whole and its epilogue applied. Structural: neither changes a value. The ports
    // are the PE array's edges (cycle/compute/pe_array.hpp): A enters west, B north, an init south and climbs north,
    // and results leave north (#835). A DRAIN on North and B's FEED share the name; their port_kind tells them apart.
    const auto feed = [&](const TileCoord& x, const char* port) {
        TileOp f;
        f.kind = TileOpKind::Feed;
        f.port_kind = PortKind::Input;
        f.port = port;
        f.inputs = {x};
        t.push(f);
    };
    const auto drain = [&](const TileCoord& y) {
        TileOp d;
        d.kind = TileOpKind::Drain;
        d.port_kind = PortKind::Output;
        d.port = "North";
        d.outputs = {y};
        t.push(d);
    };
    // The preloads (#1057): each an L3_LOAD before the first action, as if its Load had run first, so the replay holds
    // the tile where L-B does. Its value is DRAM's first version: nothing has been stored before the run.
    for (const MeshPreload& pl : p.preloads) {
        Live l;
        l.tile = pl.tile;
        l.reads_left = pl.reads;
        l.held = pl.reads == 0;
        l.version = ver[pl.tile.to_string()];
        if (live.count(pl.to)) throw TileOpsTraceError(who + "preload " + pl.tile.to_string() + ": " + pl.to.to_string() + " is preloaded twice");
        one_copy(pl.to, pl.tile);
        live[pl.to] = l;
        TileOp op;
        op.kind = TileOpKind::L3Load;
        op.outputs = {pl.tile};
        op.l3 = l3_of(pl.to);
        if (pl.line > 0) op.label = "line " + std::to_string(pl.line);
        t.push(op);
    }
    for (const std::size_t ai : executed) {
        const MeshAction& a = p.actions.at(ai);
        const std::string w = "action " + std::to_string(ai) + " (" + a.tile.to_string() + "): ";
        // Every op this action records carries its line, when it was written (a generated program's has none): the
        // walker's labels, for a trace read beside its program.
        const std::size_t first_op = t.ops().size();
        struct Label {
            TileProgram& t;
            std::size_t from;
            int line;
            ~Label() {
                if (line > 0)
                    for (std::size_t k = from; k < t.ops().size(); ++k)
                        if (t.ops()[k].label.empty()) t.ops()[k].label = "line " + std::to_string(line);
            }
        } label{t, first_op, a.line};
        if (!a.rows.empty()) throw TileOpsTraceError(who + w + "a gather or a scatter has no trace op");
        switch (a.kind) {
            case MeshAction::Kind::Stream:   // #962: one vector of a tile into a lane
                throw TileOpsTraceError(who + w + "a stream moves one vector of " + a.tile.to_string() + " into " +
                                        a.to->to_string() + ": the tile-op trace moves whole tiles, and has no op for it");
            case MeshAction::Kind::Collect: {   // #962: the receiver's result, through the Combiner, into L2
                // The trace's form of `call gemm(...) to Y at l2[t]:s ... then stages`, split in two: the gemm recorded the
                // FEEDs and the product; the collect records its stages, the DRAIN as the result leaves the array, and the
                // L2_STAGE of its slot.
                const auto r = receivers.find(*a.from);
                if (r == receivers.end())
                    throw TileOpsTraceError(who + w + "a collect from " + a.from->to_string() + ", which no gemm filled: the " +
                                            "tile-op trace has no op for a pass's result");
                stale(r->second.first, r->second.second, a.from->to_string());
                const TileCoord y = r->second.first;
                const std::vector<TileCoord> epi = operand_tiles(a, 0);
                for (const TileCoord& e : epi)
                    if (e.to_string() == y.to_string())
                        throw TileOpsTraceError(who + w + "an epilogue operand that is the collect's own tile, " + y.to_string() +
                                                ": the tile-op trace writes the result before the epilogue reads it");
                receivers.erase(r);
                epilogue(a, y, epi);
                drain(y);
                for (const SlotRef& s2 : a.args) read(s2);
                flush();
                t.push(open(*a.to, y, a.reads));
                break;
            }
            case MeshAction::Kind::Load: {
                // L-B loads what DRAM holds; the replay, the tile's buffer. They agree when the tile's last version
                // has been stored.
                if (dram[a.tile.to_string()] != ver[a.tile.to_string()])
                    throw TileOpsTraceError(who + w + "a load of " + a.tile.to_string() + " before its recomputed value is "
                                       "stored: L-B loads DRAM's, and the tile-op trace holds one value per tile");
                Live l;
                l.tile = a.tile;
                l.reads_left = a.reads;
                l.held = a.reads == 0;
                l.version = ver[a.tile.to_string()];
                if (live.count(*a.to)) throw TileOpsTraceError(who + w + a.to->to_string() + " is loaded while it holds a tile");
                one_copy(*a.to, a.tile);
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
                if (a.permute || a.as) throw TileOpsTraceError(who + w + "a renaming feed (LU's permuted feed) has no trace op");
                const SlotRef& from = *a.from;
                const TileCoord src = held_at(from).tile;   // a move copies a pivot as it is; only a store reads it
                const int pivot = live.at(from).pivot;
                const std::uint64_t carried = live.at(from).version;
                if (pivot >= 0 && !a.to)
                    throw TileOpsTraceError(who + w + "a store of the pivot tile " + src.to_string() +
                                       ": the tile-op trace has no values for it (the replay keeps the swaps in its own state)");
                if (pivot >= 0 && !a.epilogue.empty())
                    throw TileOpsTraceError(who + w + "an epilogue on the pivot tile " + src.to_string() + ": the tile-op trace has no values for it");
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
                else packets[a.channel].push_back({a.tile, a.epilogue.empty() ? carried : ver[a.tile.to_string()]});
                break;
            }
            case MeshAction::Kind::Store: {
                // Its push read the slot (L3_STORE). DRAM now holds the version the push carried.
                auto& q = packets[a.channel];
                if (q.empty()) throw TileOpsTraceError(who + w + "a store with nothing pushed to it");
                dram[q.front().first.to_string()] = q.front().second;
                q.pop_front();
                break;
            }
            case MeshAction::Kind::Call: {
                const bool lu = a.op == "getrf" || a.op == "laswp" || a.op == "trsm_ll" || a.op == "trsm_ur" ||
                                a.op == "gemm_sub";
                if (a.op != "gemm" && !lu) throw TileOpsTraceError(who + w + "call " + a.op + " has no trace op");
                if (a.accumulate) {
                    auto r = live.find(*a.to);
                    if (r == live.end()) throw TileOpsTraceError(who + w + "an accumulating call into " + a.to->to_string() + ", which holds no result");
                    stale(r->second.tile, r->second.version, a.to->to_string());
                    feed(tile_at(a.args.at(0)), "West");
                    feed(tile_at(a.args.at(1)), "North");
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
                        drain(r->second.tile);   // the chain is whole: its result leaves the array
                    }
                    r->second.version = ver[r->second.tile.to_string()];
                    flush();
                    break;
                }
                const TileCoord& y = a.tile;
                if (a.op == "gemm") {
                    // Its operands as it reads them, before anything is written: an epilogue operand that is the
                    // result itself would read the product, not the copy L-B read.
                    const std::vector<TileCoord> epi = operand_tiles(a, 2 + (a.init ? 1 : 0));
                    for (const TileCoord& e : epi)
                        if (e.to_string() == y.to_string())
                            throw TileOpsTraceError(who + w + "an epilogue operand that is the call's own result, " +
                                               y.to_string() + ": the tile-op trace writes the result before the epilogue reads it");
                    const bool fresh = !a.init;
                    if (fresh && ver[y.to_string()] > 0)
                        throw TileOpsTraceError(who + w + "a fresh gemm onto " + y.to_string() + ", which the trace has written: "
                                           "the tile-op trace's MATMUL_ACCUM adds, and has no op to zero its tile first");
                    // A fresh gemm starts from zero; the tile-op trace's MATMUL_ACCUM adds onto the tile's buffer, so the buffer must be zero: a
                    // tile loaded with values (C, inout) cannot be a fresh result.
                    if (fresh) {
                        const TensorOperand& yo = t.operand(y.operand);
                        for (Dim r = yo.row_begin(y.ti); r < yo.row_end(y.ti); ++r)
                            for (Dim c = yo.col_begin(y.tj); c < yo.col_end(y.tj); ++c)
                                if (yo.value(r, c) != 0.0)
                                    throw TileOpsTraceError(who + w + "a fresh gemm onto " + y.to_string() + ", whose values are "
                                                       "not zero: the tile-op trace's MATMUL_ACCUM adds onto them; start it with `init`");
                    }
                    if (a.init) {
                        // The replay's ACC_INIT (the shared kernel) takes a one-column operand as a bias row, broadcast
                        // down the result's rows, and otherwise a tile the result's shape. L-B runs the kernel on the
                        // tile alone, so an edge tile one column wide of a wider operand is a bias row there, and not in
                        // the replay, which sees the whole operand.
                        const TileCoord& x = tile_at(a.args.at(2));
                        const TensorOperand& xb = t.operand(x.operand);
                        if (xb.cols != 1) {
                            const TensorOperand& yb = t.operand(y.operand);
                            if (xb.row_end(x.ti) - xb.row_begin(x.ti) != yb.row_end(y.ti) - yb.row_begin(y.ti) ||
                                xb.col_end(x.tj) - xb.col_begin(x.tj) != yb.col_end(y.tj) - yb.col_begin(y.tj))
                                throw TileOpsTraceError(who + w + "an init " + x.to_string() + " shaped unlike its result " +
                                                   y.to_string() + ": the tile-op trace's ACC_INIT takes a one-column operand or a tile of its shape");
                        }
                        feed(x, "South");   // the init's edge: it enters south and climbs to its PE
                        TileOp in;
                        in.kind = TileOpKind::AccInit;
                        in.inputs = {x};
                        in.outputs = {y};
                        t.push(in);
                        wrote(y);
                    }
                    feed(tile_at(a.args.at(0)), "West");
                    feed(tile_at(a.args.at(1)), "North");
                    TileOp mm;
                    mm.kind = TileOpKind::MatMulAccum;
                    mm.inputs = {tile_at(a.args.at(0)), tile_at(a.args.at(1))};
                    mm.outputs = {y};
                    t.push(mm);
                    wrote(y);
                    for (const SlotRef& s : a.args) read(s);   // every operand, its epilogue's too, as L-B reads them
                    if (a.to->pool == SlotRef::Pool::L1) {   // into the north receiver (#962): its collect goes on
                        receivers[*a.to] = {y, ver[y.to_string()]};
                        flush();
                        break;
                    }
                    if (a.merges == 0) {
                        epilogue(a, y, epi);
                        drain(y);   // a one-call chain: its result leaves the array now
                    }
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
                const TensorOperand& yb = t.operand(y.operand);
                if (tile_at(x).to_string() != y.to_string())
                    throw TileOpsTraceError(who + w + a.op + " writes " + y.to_string() + " from " + tile_at(x).to_string() +
                                       ": a renaming call has no trace op (an LU op of the trace updates its tile in place)");
                // Its other inputs must be other tiles: L-B gives each input a copy of its own, and the replay's kernel
                // reads them from the one buffer it is overwriting (CodeRabbit on #784).
                for (const SlotRef& in : a.args)
                    if (&in != &x && held_at(in).pivot < 0 && tile_at(in).to_string() == y.to_string())
                        throw TileOpsTraceError(who + w + a.op + " reads its result tile " + y.to_string() +
                                           " as another input too: the tile-op trace's kernel overwrites it in place as it reads it");
                TileOp op;
                op.outputs = {y};
                if (a.op == "getrf") {
                    op.kind = TileOpKind::LuDiagFactor;
                    if (!a.tile2) throw TileOpsTraceError(who + w + "getrf with no pivot result");
                    op.pivot_slot = static_cast<int>(pivot_rows.size());
                    pivot_rows.push_back(yb.row_begin(y.ti));
                } else if (a.op == "laswp") {
                    op.kind = TileOpKind::PivotApply;
                    // The swaps of the getrf whose pivot this slot holds, by its id (not by name: another copy of P
                    // loaded from DRAM carries none). They are absolute rows, so they apply to the same row block.
                    const Live& pv = held_at(a.args.at(0));
                    if (pv.pivot < 0)
                        throw TileOpsTraceError(who + w + "laswp reads " + pv.tile.to_string() + ", which no getrf in this run wrote");
                    if (yb.row_begin(y.ti) != pivot_rows.at(static_cast<std::size_t>(pv.pivot)))
                        throw TileOpsTraceError(who + w + "laswp applies " + pv.tile.to_string() + "'s swaps to " + y.to_string() +
                                           ", in another row block: trace replays swaps by absolute row");
                    op.pivot_slot = pv.pivot;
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
                if (a.to2) t.push(open(*a.to2, *a.tile2, a.reads2, op.pivot_slot));
                break;
            }
        }
    }
    // The replay's buffers are its DRAM: each computed tile of an operand that is not a temp must have been stored, as
    // L-B leaves the old value in DRAM otherwise.
    for (const auto& [tile, v] : ver) {
        if (v == 0 || dram[tile] == v) continue;
        const std::string op = tile.substr(0, tile.find('['));
        const MeshOperand* o = p.operand(op);
        if (o && o->io != "temp")
            throw TileOpsTraceError(who + tile + " ends computed but not stored: L-B's DRAM keeps its old value, and the tile-op trace's "
                               "buffers are its DRAM");
    }
    // What the program holds to its end (`reads 0`) is released there, so the replay ends with every slot free.
    std::vector<SlotRef> held;
    for (const auto& [s, l] : live) held.push_back(s);
    for (const SlotRef& s : held) release(s);
    return t;
}

// Does the replay of a trace agree with L-B's run? `replayed` is the trace's operands after TileProgramReference ran
// it; `lb` is L-B's DRAM. Bit for bit, every operand but the temps: a temp lives only in the nodes, so L-B's DRAM
// keeps its input value, while the replay's buffer holds what it computed (as the trace exempts an unstored temp).
// Empty when they agree; else the first operand that differs.
inline std::string compare_trace(const DistributedProgram& p, const TileProgram& replayed, const TileProgram& lb) {
    for (const MeshOperand& o : p.operands) {
        if (o.io == "temp") continue;
        if (!replayed.has_operand(o.name) || !lb.has_operand(o.name)) return "operand " + o.name + " is missing";
        const auto& a = replayed.operand(o.name).values;
        const auto& b = lb.operand(o.name).values;
        if (a.size() != b.size() || (!a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0))
            return "operand " + o.name + " differs";
    }
    return {};
}

// A run's tile-op trace check (kpu-run's, M3d-2a): L-B runs `p` from `inputs`, its trace is made, and the trace is replayed. A
// program with no tile-op trace form (TileOpsTraceError: a renaming call, a gather's rows) has no trace, and says so in `no_trace`,
// which is not a failure. Anything else is: an L-B that throws, a replay that throws (PlacementError: a slot left
// held), or a replay unlike L-B (`bad`; CodeRabbit, local review of M3d-2a: a throwing replay read as "no trace").
// `replay` is TileProgramReference's run, by default.
struct TileOpsCheck {
    std::optional<TileProgram> trace, lb_result;
    std::string no_trace;   // why there is no trace (none: empty)
    std::string bad;        // why the check failed (none: empty)
};
inline TileOpsCheck check_tileops(const DistributedProgram& p, const TileProgram& inputs,
                        const std::function<void(TileProgram&)>& replay = [](TileProgram& t) {
                            TileProgramReference ref;
                            ref.run(t);
                        }) {
    TileOpsCheck c;
    DistributedBehavioral lb;
    try {
        lb.run(p, inputs);
    } catch (const std::exception& e) {
        c.bad = std::string("L-B: ") + e.what();
        return c;
    }
    c.lb_result = lb.result();
    try {
        c.trace = distributed_tileops(p, inputs, lb.executed());
    } catch (const TileOpsTraceError& e) {
        c.no_trace = e.what();
        return c;
    } catch (const std::exception& e) {
        c.bad = std::string("the tile-op trace: ") + e.what();
        return c;
    }
    try {
        TileProgram replayed = *c.trace;
        replay(replayed);
        c.bad = compare_trace(p, replayed, *c.lb_result);
    } catch (const std::exception& e) {
        c.bad = std::string("the tile-op trace's replay: ") + e.what();
    }
    return c;
}

}  // namespace sw::kpu::program::csp
