#pragma once
// ============================================================================
// include/sw/kpu/program/csp/translate_flat.hpp
// The one-format migration's translator (the user's decision D5, 2026-12-04; docs/plans/parametric-domain-flow-
// program.md §4.1, M1): a structured flat-machine program (`csp 1.x`) into the one bound format, `csp 2`, on a
// 1x1 mesh. It runs the old walker, which expands the program into explicit actions with their L3 and L2 slots
// placed, and gives each action to the resource process that performs it on the node:
//
//   Load X @ l3 s                  dma[0, 0]   load X to l3[0]:s' reads n
//   Move X @ l3 s -> l2 t, Feed X  bm.a | bm.b | bm.x  feed X from l3[0]:s' to l2[0]:t' reads 1
//                                  (by the role of the call that reads it: its A, its B, or its init)
//   Call C (gemm)                  cf[0]       call gemm(a, b) [init d] to C at l2[0]:r reads 1 [then ...]
//   Drain C (fabric / combiner)    the chain's epilogue: its stages on the call that opened the chain
//   Writeback C @ l3 s             bm.c[0]     drain C from l2[0]:r to l3[0]:s' reads n [then ...bm.egress...]
//   Store C @ l3 s                 bm.N[0]     push C from l3[0]:s' to dma[0, 0]; dma: store C
//   Release, L2Release             (implicit: each residency's `reads n` counts its consumers)
//
// SLOTS. csp 2 gives each slot one writer: its channel's sender (D4). The walker reuses a slot across writers (an L3
// slot for a Load and later a Writeback; an L2 slot for an A copy and later a B copy), and its placement policy
// spreads a program over more slot ids than it ever holds at once. So each writer's slots are allocated afresh from
// the walker's lifetimes: a residency or copy holds its slot from the action that opens it to the walker's Release
// (L2Release) of it, and takes the lowest slot of its writer's that is free then. Each writer then needs exactly its
// peak of live residencies, and since the walker's order is a sequential schedule in which every slot is free when
// it is taken, the program's credits cannot deadlock.
//
// AN EPILOGUE'S OPERANDS (a bias row, per-channel scales) are read from L3 by the flat form's stages, and from L2
// by csp 2's: the translator feeds each into an L2 slot of bm.x's. A chain's stages go on the call that opens it,
// which waits for them, when every operand was loaded before that call; otherwise on the result's drain.
//
// A STAGED copy (`stage X in l2 { ... }`) is one Move and a Feed per call that reads it: csp 2's one feed, whose
// `reads` counts those calls, held until the last of them.
//
// NOT CARRIED (the user, M2): unfused vector calls (bias add, an activation, a format conversion as a call of its
// own), which csp 2 states as an epilogue; the unfused variant retires with the old IR.
// DEFERRED to v0.11.0 (the user, 2026-12-04): ws and is, whose partials the Combiner merges into L2 (C := C + P),
// which csp 2 does not express until dataflow selection (#395).
// Each is refused, by name.
// NOT AT ALL in v0.10.0: retain and inherit (the user's D2, #773), refused.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/csp/lang/parse.hpp>
#include <sw/kpu/program/csp/lang/walk.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::program::csp {

class TranslateError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

namespace translate_detail {

inline constexpr std::size_t kOpen = static_cast<std::size_t>(-1);   // never released: held to the program's end

// What holds a writer's slot: from the walker index that opens it to the one that releases it.
struct Life {
    std::size_t open = 0, close = kOpen;
    std::uint32_t slot = 0;             // the writer's slot, once allocated
    std::string tile{};                 // an L3 life: the tile it holds, by name (empty: none to keep apart)
};

// One writer's slots, allocated over its lives: each takes the lowest slot free at its opening, preferring one that
// has never held its tile (an L3 life names it).
// - `versions` (the writebacks: each an in-place update, a new value under the tile's name): a slot never receives
//   one tile twice. Two versions of one name in one slot, read by name by several processes, are ambiguous: D4
//   refuses it (the translated LU, M3d-2a, rewrote A[2,3] in place into the slot it had just freed). So a tile updated
//   in place k times can need k of these slots, which the deployment's L3 capacity check bounds.
// - otherwise (the DMA's loads: a reload brings the same value back) the preference never adds a slot: when every free
//   slot has held the tile, the lowest free one is taken, so the writer needs no more slots than it holds at once
//   (CodeRabbit, local review of M3d-2a: a tile loaded and released 129 times needed 129 slots).
// An L2 slot's copies are read by one process (the compute tile; a result, its drain), so they need no names kept
// apart. A life opened and closed at one index holds its slot through that action. Returns how many slots it needs.
inline std::uint32_t allocate(std::vector<Life*> lives, bool versions = false) {
    struct Ev { std::size_t at; bool close; Life* life; };
    std::vector<Ev> ev;
    for (Life* l : lives) {
        ev.push_back({l->open, false, l});
        if (l->close != kOpen) ev.push_back({l->close, true, l});
    }
    // In index order; at one index, opens before closes, so no slot passes between lives within one action.
    std::stable_sort(ev.begin(), ev.end(), [](const Ev& x, const Ev& y) { return x.at != y.at ? x.at < y.at : !x.close && y.close; });
    std::vector<bool> busy;
    std::vector<std::set<std::string>> held;   // each slot's tiles so far
    for (const Ev& v : ev) {
        if (v.close) {
            busy[v.life->slot] = false;
            continue;
        }
        const std::string& t = v.life->tile;
        std::uint32_t k = 0;
        while (k < busy.size() && (busy[k] || (!t.empty() && held[k].count(t)))) ++k;
        if (k == busy.size() && !versions) {   // every free slot has held it: the lowest free one, if any
            k = 0;
            while (k < busy.size() && busy[k]) ++k;
        }
        if (k == busy.size()) {
            busy.push_back(false);
            held.emplace_back();
        }
        busy[k] = true;
        if (!t.empty()) held[k].insert(t);
        v.life->slot = k;
    }
    return static_cast<std::uint32_t>(busy.size());
}

}  // namespace translate_detail

// The flat program `ast` as csp 2 on a 1x1 mesh. Raises TranslateError for what is not translated yet.
inline DistributedProgram translate_flat(const lang::Program& ast) {
    using namespace translate_detail;
    using K = Action::Kind;
    const std::string who = "translate " + ast.name + ": ";
    lang::ActionStream stream(ast);
    std::vector<lang::Emission> e;
    while (auto x = stream.next()) e.push_back(std::move(*x));

    DistributedProgram p;
    p.name = ast.name;
    p.rows = p.cols = 1;
    for (const lang::Decl& d : ast.decls) {
        MeshOperand o;
        o.name = d.name;
        o.is_vector = d.is_vector;
        o.rows = static_cast<Dim>(d.rows);
        o.cols = d.is_vector ? 1 : static_cast<Dim>(d.cols);
        o.tile_rows = static_cast<Dim>(d.tile_rows);
        o.tile_cols = d.is_vector ? 1 : static_cast<Dim>(d.tile_cols);
        o.type = d.type;
        o.io = d.io;
        o.acc = d.acc == d.type ? std::string() : d.acc;
        p.operands.push_back(o);
    }

    // ---- Pass 1: what each action is in csp 2, and who reads what. ----------------------------------------------
    struct L3Res {                              // an L3 residency
        TileCoord tile;
        bool by_dma = true;                     // opened by a Load (else by a result's Writeback)
        std::uint32_t reads = 0;                // its consumers: feeds, epilogue copies, a store
        Life life;                              // its L3 slot's
    };
    std::map<std::size_t, L3Res> l3;           // by the translator's residency id
    // The walker's residency -> the translator's live one. They differ after an in-place Writeback (LU's: a tile
    // updated where it was loaded), which in csp 2 is a new residency of bm.c's, since each slot has one writer.
    std::map<std::size_t, std::size_t> cur;
    std::size_t next_res = 0;
    // LU's pivots, an operand csp 2 names (the flat form keeps them in the machine): for each factored operand, an
    // int32 vector as tall as it, tiled as its rows, which lives only in the node. P for the first, P_<name> for any
    // other, so each holds its own operand's tile rows (CodeRabbit, local review of M1b).
    std::map<std::string, std::string> pivot_names;   // a factored operand -> its pivots' operand
    const auto pivot_operand = [&](const TileCoord& factored) -> std::string {
        if (const auto n = pivot_names.find(factored.operand); n != pivot_names.end()) return n->second;
        const MeshOperand* f = p.operand(factored.operand);
        if (!f) throw TranslateError(who + "getrf on an undeclared " + factored.to_string());
        std::string pivot_name = pivot_names.empty() ? "P" : "P_" + factored.operand;
        while (p.operand(pivot_name)) pivot_name += "_";
        pivot_names[factored.operand] = pivot_name;
        MeshOperand o;
        o.name = pivot_name;
        o.is_vector = true;
        o.rows = f->rows;
        o.cols = 1;
        o.tile_rows = f->tile_rows;
        o.tile_cols = 1;
        o.type = "int32";
        o.io = "temp";
        p.operands.push_back(o);
        return pivot_name;
    };
    const auto res_of = [&](const Action& a) -> std::size_t {
        const auto r = cur.find(a.residency);
        if (r == cur.end()) throw TranslateError(who + "an action on " + a.tile.to_string() + " reads a residency never opened");
        return r->second;
    };
    std::map<std::string, std::size_t> live_l3;   // a tile -> its live residency
    enum class Use : std::uint8_t { A, B, X };  // the BlockMover that feeds a copy: bm.a, bm.b or bm.x
    struct Copy {                               // an L2 copy: one feed, read by one call (or, staged, by several)
        TileCoord tile;
        std::size_t residency = 0;
        Use use = Use::X;
        std::size_t order = 0;                  // the walker index of the (last) action that reads it
        bool epilogue = false;                  // an epilogue operand (the walker reads it from L3)
        Life life;                              // its L2 slot's
        bool staged = false;                    // a staging (`stage X in l2 { ... }`): one Move, a Feed per call
        std::uint32_t reads = 1;                // the calls that read it: its feed's `reads`
        bool assigned = false;                  // a call has read it, as `use`
    };
    std::vector<Copy> copies;
    struct Call {
        std::size_t at = 0;
        std::string op = "gemm";                // its csp 2 tile function
        TileCoord result;
        bool accumulate = false;
        std::size_t opener = 0;                 // its chain's opening call (itself, when it opens one)
        std::vector<std::size_t> operands;      // copies: A, B, then the init's
        std::size_t merges = 0;                 // the opener: its chain's accumulating calls
        std::vector<EpilogueStage> epilogue;    // the opener: its chain's drain stages
        std::vector<std::size_t> epilogue_copies;
        Life life;                              // the opener: its result's L2 slot's
        // LU (M1b): getrf's second result, its pivot P[k], in a slot of its own, read by `pivot_reads` laswps; a
        // laswp's pivot, the getrf that wrote it, read before its operand copies.
        bool writes_pivot = false;
        TileCoord pivot;
        Life pivot_life;
        std::uint32_t pivot_reads = 0;
        std::optional<std::size_t> reads_pivot;
    };
    std::vector<Call> calls;
    std::map<int, std::size_t> pivots;          // a pivot slot (TileOp::pivot_slot) -> the getrf that writes it
    struct Writeback {
        std::size_t at = 0;
        TileCoord tile;
        std::size_t opener = 0;                 // the call whose result it reads
        std::size_t residency = 0;              // the L3 residency it opens
        std::vector<EpilogueStage> epilogue;
        std::vector<std::size_t> epilogue_copies;
    };
    std::vector<Writeback> writebacks;
    struct Store {
        std::size_t at = 0;
        TileCoord tile;
        std::size_t residency = 0;
    };
    std::vector<Store> stores;
    std::vector<std::size_t> loads;             // residency ids, in the walker's order
    std::vector<std::pair<std::size_t, bool>> dma_order;   // (index, is a store), dma's order
    std::map<std::string, std::size_t> pending_move;      // a tile -> its copy, moved and not yet fed
    std::map<std::string, std::size_t> staged_live;       // a tile -> its staged copy, until its L2Release
    std::vector<std::size_t> fed;               // operand copies fed since the last call
    std::map<std::string, std::size_t> inits;   // an accumulator -> the init copy fed to seed it (Action::seeds)
    std::map<std::string, std::size_t> drained;   // a result tile -> its last drained chain's opener
    std::map<std::string, std::vector<Stage>> deferred;   // a result tile -> its drain's stages, for its Writeback
    // What holds each of the walker's L2 slots now, so its L2Release can close it: a copy, or a call's result.
    struct Occupant { bool result = false; std::size_t index = 0; };
    std::map<std::uint32_t, Occupant> l2_held;
    std::map<std::string, std::size_t> chains;  // a result tile -> its open chain's opener (an index into calls);
                                                // chains overlap when a store is late

    // An epilogue's stages (those at `egress` or not), and copies of their operands, read by the action at `at`.
    // Each operand's copy is fed for the action at `at` and held until `closes`, where the stage applies.
    const auto stages = [&](const std::vector<Stage>& ctx, bool egress, std::size_t at, std::size_t closes,
                            std::vector<EpilogueStage>& out, std::vector<std::size_t>& out_copies) {
        for (const Stage& st : ctx) {
            if (st.place == Place::BmIngress)
                throw TranslateError(who + "a stage at bm.ingress (on a feed's write): not in csp 2 yet");
            if ((st.place == Place::BmEgress) != egress) continue;
            EpilogueStage s;
            s.op = to_string(st.op);
            const auto operand = [&](const TileCoord& t) {
                const auto r = live_l3.find(t.to_string());
                if (r == live_l3.end()) throw TranslateError(who + "an epilogue reads " + t.to_string() + ", which L3 does not hold");
                ++l3.at(r->second).reads;
                copies.push_back(Copy{t, r->second, Use::X, at, true, Life{at, closes, 0}});
                out_copies.push_back(copies.size() - 1);
            };
            if (st.op == VeOp::Init) throw TranslateError(who + "an L2 accumulator's init (a merge's): M1b");
            if (st.op == VeOp::Add) {
                operand(st.arg);
                s.operands = 1;
            } else if (st.op == VeOp::Scale && st.channels) {
                operand(st.arg);
                operand(st.arg2);
                s.operands = 2;
            } else if (st.op == VeOp::Scale) {
                s.m = st.m;
                s.shift = st.shift;
            }
            out.push_back(s);
        }
    };

    for (std::size_t i = 0; i < e.size(); ++i) {
        const Action& a = e[i].action;
        switch (a.kind) {
            case K::Load: {
                if (!a.place) throw TranslateError(who + "a Load with no L3 slot");
                const std::size_t r = next_res++;
                cur[a.residency] = r;
                l3[r] = L3Res{a.tile, true, 0, Life{i}};
                live_l3[a.tile.to_string()] = r;
                loads.push_back(r);
                dma_order.push_back({loads.size() - 1, false});
                break;
            }
            case K::Move: {
                if (!a.l2) throw TranslateError(who + "a Move of " + a.tile.to_string() + " with no L2 slot");
                ++l3.at(res_of(a)).reads;
                copies.push_back(Copy{a.tile, res_of(a), Use::X, 0, false, Life{i}});
                // The walker's copies are stagings of one feed each (a.copy); a real staging is read by a Feed per
                // call until its L2Release: csp 2's one feed, `reads` the calls'.
                if (!a.copy) {
                    copies.back().staged = true;
                    copies.back().reads = 0;
                    staged_live[a.tile.to_string()] = copies.size() - 1;
                } else {
                    pending_move[a.tile.to_string()] = copies.size() - 1;
                }
                l2_held[a.l2->slot] = Occupant{false, copies.size() - 1};
                break;
            }
            case K::Feed: {
                const auto m = pending_move.find(a.tile.to_string());
                if (m == pending_move.end()) {
                    const auto st = staged_live.find(a.tile.to_string());
                    if (st == staged_live.end()) throw TranslateError(who + "a Feed of " + a.tile.to_string() + " with no Move before it");
                    if (a.seeds) throw TranslateError(who + "an init fed from the staged " + a.tile.to_string() + ": not translated");
                    ++copies[st->second].reads;
                    fed.push_back(st->second);
                    break;
                }
                // An init's feed names the accumulator it seeds; chains may nest, so it is bound by that name.
                if (a.seeds) {
                    if (!inits.emplace(a.seeds->to_string(), m->second).second)
                        throw TranslateError(who + "two inits fed for " + a.seeds->to_string());
                } else {
                    fed.push_back(m->second);
                }
                pending_move.erase(m);
                break;
            }
            case K::Call: {
                if (a.dataflow == Dataflow::WS || a.dataflow == Dataflow::IS ||
                    (e[i].op && e[i].op->kind == TileOpKind::MatMulMerge))
                    throw TranslateError(who + "a weight- or input-stationary call on " + a.tile.to_string() +
                                         ", whose partial the Combiner merges into L2: deferred to v0.11.0 with dataflow "
                                         "selection (#395)");
                if (!e[i].op) throw TranslateError(who + "a call on " + a.tile.to_string() + " with no tile function");
                const TileOp& op = *e[i].op;
                // Every call of a fabric chain accumulates (the first onto zero, or onto its init); the one that opens the
                // chain is the one that takes its result's L2 slot.
                Call c;
                c.at = i;
                c.result = a.tile;
                c.accumulate = !a.result_l2.has_value();
                const auto take = [&](const TileCoord& t, Use use) -> std::size_t {
                    for (std::size_t k = 0; k < fed.size(); ++k)
                        if (copies[fed[k]].tile.to_string() == t.to_string()) {
                            const std::size_t at = fed[k];
                            fed.erase(fed.begin() + static_cast<std::ptrdiff_t>(k));
                            // A staged copy is fed by one BlockMover, so every call reads it in one role.
                            if (copies[at].assigned && copies[at].use != use)
                                throw TranslateError(who + "the staged " + t.to_string() + " is read as both A and B");
                            copies[at].use = use;
                            copies[at].assigned = true;
                            copies[at].order = i;
                            return at;
                        }
                    throw TranslateError(who + "the call on " + a.tile.to_string() + " reads " + t.to_string() + ", not fed before it");
                };
                // Its tile function, and its operands in csp 2's order. LU's functions (the flat machine's, which csp 2's
                // reproduce bit for bit) update their tile in place: the walker feeds the tile as their last operand.
                const bool lu = !(op.kind == TileOpKind::MatMulAccum && op.alpha == 1.0f);
                if (op.kind == TileOpKind::MatMulAccum && op.alpha == 1.0f) {
                    c.operands.push_back(take(op.inputs.at(0), Use::A));
                    c.operands.push_back(take(op.inputs.at(1), Use::B));
                } else if (op.kind == TileOpKind::MatMulAccum && op.alpha == -1.0f) {
                    c.op = "gemm_sub";                     // c - l . u: LU's trailing update
                    c.operands.push_back(take(a.tile, Use::X));
                    c.operands.push_back(take(op.inputs.at(0), Use::A));
                    c.operands.push_back(take(op.inputs.at(1), Use::B));
                } else if (op.kind == TileOpKind::LuDiagFactor) {
                    c.op = "getrf";                        // factors in place; writes its pivot as a second result
                    c.operands.push_back(take(a.tile, Use::A));
                    if (op.pivot_slot < 0) throw TranslateError(who + "getrf on " + a.tile.to_string() + " with no pivot slot");
                    c.writes_pivot = true;
                    c.pivot = TileCoord{pivot_operand(a.tile), a.tile.ti, 0};
                    c.pivot_life = Life{i};
                    if (!pivots.emplace(op.pivot_slot, calls.size()).second)
                        throw TranslateError(who + "two getrfs write pivot slot " + std::to_string(op.pivot_slot));
                } else if (op.kind == TileOpKind::PivotApply) {
                    c.op = "laswp";                        // the pivot's row swaps, applied to the tile
                    const auto pv = pivots.find(op.pivot_slot);
                    if (pv == pivots.end()) throw TranslateError(who + "a laswp on " + a.tile.to_string() + " before its getrf");
                    c.reads_pivot = pv->second;
                    ++calls[pv->second].pivot_reads;
                    calls[pv->second].pivot_life.close = i;   // held through its last laswp
                    c.operands.push_back(take(a.tile, Use::A));
                } else if (op.kind == TileOpKind::TrsmLowerLeft || op.kind == TileOpKind::TrsmUpperRight) {
                    c.op = op.kind == TileOpKind::TrsmLowerLeft ? "trsm_ll" : "trsm_ur";
                    c.operands.push_back(take(op.inputs.at(0), Use::A));
                    c.operands.push_back(take(a.tile, Use::B));
                } else {
                    throw TranslateError(who + "a call of " + std::string(to_string(op.kind)) + " on " + a.tile.to_string() +
                                         ": an unfused vector call, which csp 2 states as an epilogue; the unfused "
                                         "variant retires with the old IR (the user, M2)");
                }
                if (lu && c.accumulate)
                    throw TranslateError(who + "an LU call on " + a.tile.to_string() + " in a fabric chain: not translated");
                if (!fed.empty()) throw TranslateError(who + "the call on " + a.tile.to_string() + " was fed " +
                                                       copies[fed.front()].tile.to_string() + ", which it does not read");
                if (!c.accumulate) {
                    if (chains.count(a.tile.to_string()))
                        throw TranslateError(who + "a chain opened on " + a.tile.to_string() + " while its last is open");
                    // Its init (`acc C in fabric init X`), fed to seed this accumulator, is its last operand.
                    if (const auto in = inits.find(a.tile.to_string()); in != inits.end()) {
                        copies[in->second].use = Use::X;
                        copies[in->second].order = i;
                        c.operands.push_back(in->second);
                        inits.erase(in);
                    }
                    c.opener = calls.size();
                    c.life = Life{i};
                    calls.push_back(c);
                    chains[a.tile.to_string()] = c.opener;
                    l2_held[a.result_l2->slot] = Occupant{true, c.opener};
                } else {
                    const auto ch = chains.find(a.tile.to_string());
                    if (ch == chains.end()) throw TranslateError(who + "an accumulating call on " + a.tile.to_string() + " with no chain open");
                    c.opener = ch->second;
                    ++calls[ch->second].merges;
                    calls.push_back(c);
                }
                break;
            }
            case K::Drain: {
                if (a.merge != Merge::None)
                    throw TranslateError(who + "a drain that merges into an L2 accumulator (ws, is): deferred to v0.11.0 "
                                               "with dataflow selection (#395)");
                const auto ch = chains.find(a.tile.to_string());
                if (ch == chains.end()) throw TranslateError(who + "a drain of " + a.tile.to_string() + " with no chain");
                Call& opener = calls[ch->second];
                // csp 2's opening call waits for its epilogue's operands. One loaded after the chain opened may wait
                // on a later result (a store the dma makes first), so the stages then go on the result's drain,
                // which comes after them in the walker's order (CodeRabbit on #776).
                const auto loaded_after = [&](const TileCoord& t) {
                    const auto r = live_l3.find(t.to_string());
                    return r != live_l3.end() && l3.at(r->second).life.open > opener.at;
                };
                bool late = false;
                for (const Stage& st : a.context) {
                    if (st.place == Place::BmEgress) continue;
                    if (st.op == VeOp::Add) late = late || loaded_after(st.arg);
                    else if (st.op == VeOp::Scale && st.channels) late = late || loaded_after(st.arg) || loaded_after(st.arg2);
                }
                if (late) {
                    const MeshOperand* o = p.operand(a.tile.operand);
                    if (o && !o->acc.empty())
                        throw TranslateError(who + "the epilogue of " + a.tile.to_string() + " reads an operand loaded after its "
                                             "chain opened, and its acc result must be scaled by its gemm: not translatable");
                    for (const Stage& st : a.context)
                        if (st.place != Place::BmEgress) deferred[a.tile.to_string()].push_back(st);
                } else {
                    stages(a.context, false, opener.at, i, opener.epilogue, opener.epilogue_copies);
                }
                drained[a.tile.to_string()] = ch->second;
                chains.erase(ch);
                break;
            }
            case K::Writeback: {
                if (!a.place || !a.l2) throw TranslateError(who + "a Writeback of " + a.tile.to_string() + " with no slots");
                const auto d = drained.find(a.tile.to_string());
                if (d == drained.end()) throw TranslateError(who + "a Writeback of " + a.tile.to_string() + " before its drain");
                Writeback w{i, a.tile, d->second, a.residency, {}, {}};
                if (const auto df = deferred.find(a.tile.to_string()); df != deferred.end()) {
                    stages(df->second, false, i, i, w.epilogue, w.epilogue_copies);   // the drain's, first
                    deferred.erase(df);
                }
                stages(a.context, true, i, i, w.epilogue, w.epilogue_copies);
                // In place (into the residency it was loaded in): that residency ends here, its reads all made
                // before this in the walker's order, and bm.c's new one holds the result.
                if (const auto old = cur.find(a.residency); old != cur.end()) l3.at(old->second).life.close = i;
                const std::size_t r = next_res++;
                cur[a.residency] = r;
                w.residency = r;
                l3[r] = L3Res{a.tile, false, 0, Life{i}};
                live_l3[a.tile.to_string()] = r;
                writebacks.push_back(std::move(w));
                break;
            }
            case K::Store: {
                ++l3.at(res_of(a)).reads;
                stores.push_back(Store{i, a.tile, res_of(a)});
                dma_order.push_back({stores.size() - 1, true});
                break;
            }
            // Implicit in csp 2, where each residency's reads count its consumers; here, where each slot frees.
            case K::Release: {
                l3.at(res_of(a)).life.close = i;
                break;
            }
            case K::L2Release: {
                if (!a.l2) throw TranslateError(who + "an L2Release of " + a.tile.to_string() + " with no slot");
                const auto h = l2_held.find(a.l2->slot);
                if (h == l2_held.end()) throw TranslateError(who + "an L2Release of " + a.tile.to_string() + ", which holds no slot");
                (h->second.result ? calls[h->second.index].life : copies[h->second.index].life).close = i;
                if (!h->second.result && copies[h->second.index].staged) {
                    if (copies[h->second.index].reads == 0)
                        throw TranslateError(who + "the staged " + a.tile.to_string() + " is released unread");
                    staged_live.erase(copies[h->second.index].tile.to_string());
                }
                l2_held.erase(h);
                break;
            }
            case K::Inherit:
            case K::Retain:
                throw TranslateError(who + "retain and inherit are deferred to v0.13.0 (the user's D2, #773)");
        }
    }
    if (!inits.empty()) throw TranslateError(who + "an init fed for " + inits.begin()->first + ", which no call opened");
    if (!chains.empty()) throw TranslateError(who + "a chain left open at the program's end: " + chains.begin()->first);

    // ---- Pass 2: slots, each writer's from its lives. ----------------------------------------------------------
    std::vector<Life*> dma_l3, bmc_l3, l2a, l2b, l2x, l2c;
    for (auto& [id, r] : l3) {
        // A residency nobody reads is written `reads 0`, which every level holds to the program's end: its slot is
        // never free for a later writer, whatever the walker's Release says.
        if (r.reads == 0) r.life.close = kOpen;
        r.life.tile = r.tile.to_string();
        (r.by_dma ? dma_l3 : bmc_l3).push_back(&r.life);
    }
    for (Copy& c : copies) {
        // The walker frees a copy's L2 slot as it streams it (its L2Release comes before the call); csp 2's call
        // holds the copy until it runs. So a copy's slot is held through the action that reads it (CodeRabbit on #776).
        if (!c.epilogue && c.life.close != kOpen) c.life.close = std::max(c.life.close, c.order);
        (c.epilogue || c.use == Use::X ? l2x : c.use == Use::A ? l2a : l2b).push_back(&c.life);
    }
    for (Call& c : calls) {
        if (!c.accumulate) l2c.push_back(&c.life);
        if (c.writes_pivot) {
            if (c.pivot_reads == 0) c.pivot_life.close = kOpen;   // `reads 0`: held to the end
            l2c.push_back(&c.pivot_life);
        }
    }
    const std::uint32_t n_dma = allocate(dma_l3), n_bmc = allocate(bmc_l3, /*versions=*/true);
    const std::uint32_t n_a = allocate(l2a), n_b = allocate(l2b), n_x = allocate(l2x), n_c = allocate(l2c);
    const std::uint32_t b_base = n_a, x_base = b_base + n_b, c_base = x_base + n_x;
    const auto range = [](std::uint32_t base, std::uint32_t count) {
        std::vector<std::uint32_t> v;
        for (std::uint32_t k = 0; k < count; ++k) v.push_back(base + k);
        return v;
    };
    std::vector<std::uint32_t> copy_slot(copies.size());
    for (std::size_t k = 0; k < copies.size(); ++k) {
        const Copy& c = copies[k];
        copy_slot[k] = (c.epilogue || c.use == Use::X ? x_base : c.use == Use::A ? 0 : b_base) + c.life.slot;
    }
    const auto l3_slot = [&](std::size_t r) {
        const L3Res& x = l3.at(r);
        return (x.by_dma ? 0 : n_dma) + x.life.slot;
    };
    const auto result_slot = [&](std::size_t opener) { return c_base + calls.at(opener).life.slot; };
    const auto L3 = [](std::uint32_t s) { return SlotRef{SlotRef::Pool::L3, 0, s}; };
    const auto L2 = [](std::uint32_t s) { return SlotRef{SlotRef::Pool::L2, 0, s}; };

    // ---- Channels: each writer's, over its range. --------------------------------------------------------------
    const ProcessId dma{Role::Dma, 0, 0, 0}, bma{Role::FeedA, 0, 0, 0}, bmb{Role::FeedB, 0, 0, 0},
        bmx{Role::FeedX, 0, 0, 0}, cf{Role::Compute, 0, 0, 0}, bmc{Role::Drain, 0, 0, 0}, bmn{Role::SendN, 0, 0, 0};
    const auto channel = [&](const std::string& name, const ProcessId& from, MeshChannel::To to,
                             std::vector<std::uint32_t> slots, std::uint32_t credits) {
        p.channels.push_back(MeshChannel{name, from, to, 0, 0, 0, std::move(slots), credits});
        return p.channels.size() - 1;
    };
    const std::size_t ld = n_dma ? channel("ld", dma, MeshChannel::To::L3, range(0, n_dma), 0) : kNoChannel;
    const std::size_t fa = n_a ? channel("fa", bma, MeshChannel::To::L2, range(0, n_a), 0) : kNoChannel;
    const std::size_t fb = n_b ? channel("fb", bmb, MeshChannel::To::L2, range(b_base, n_b), 0) : kNoChannel;
    const std::size_t fx = n_x ? channel("fx", bmx, MeshChannel::To::L2, range(x_base, n_x), 0) : kNoChannel;
    const std::size_t cc = n_c ? channel("cc", cf, MeshChannel::To::L2, range(c_base, n_c), 0) : kNoChannel;
    const std::size_t dc = n_bmc ? channel("dc", bmc, MeshChannel::To::L3, range(n_dma, n_bmc), 0) : kNoChannel;
    const std::size_t st = stores.empty() ? kNoChannel : channel("st", bmn, MeshChannel::To::Dma, {}, 2);

    // ---- Processes, each in the walker's order of its own actions. ---------------------------------------------
    std::map<std::string, std::size_t> proc;
    const auto act = [&](const ProcessId& id, MeshAction x) {
        const auto [it, fresh] = proc.emplace(id.to_string(), p.processes.size());
        if (fresh) p.processes.push_back(MeshProcess{id, {}});
        p.processes[it->second].actions.push_back(p.actions.size());
        p.actions.push_back(std::move(x));
    };
    for (const auto& [k, is_store] : dma_order) {
        MeshAction x;
        if (!is_store) {
            const L3Res& r = l3.at(loads[k]);
            x.kind = MeshAction::Kind::Load;
            x.tile = r.tile;
            x.to = L3(l3_slot(loads[k]));
            x.reads = r.reads;
            x.channel = ld;
        } else {
            x.kind = MeshAction::Kind::Store;
            x.tile = stores[k].tile;
            x.channel = st;
        }
        act(dma, x);
    }
    // The feeds, each where its copy opens in the walker's order: the order its slots were allocated in.
    std::vector<std::size_t> feed_order(copies.size());
    for (std::size_t k = 0; k < copies.size(); ++k) feed_order[k] = k;
    std::stable_sort(feed_order.begin(), feed_order.end(),
                     [&](std::size_t x, std::size_t y) { return copies[x].life.open < copies[y].life.open; });
    for (std::size_t k : feed_order) {
        const Copy& c = copies[k];
        const bool x_feed = c.epilogue || c.use == Use::X;
        MeshAction x;
        x.kind = MeshAction::Kind::Feed;
        x.tile = c.tile;
        x.from = L3(l3_slot(c.residency));
        x.to = L2(copy_slot[k]);
        x.reads = c.reads;
        x.channel = x_feed ? fx : c.use == Use::A ? fa : fb;
        act(x_feed ? bmx : c.use == Use::A ? bma : bmb, x);
    }
    const auto operand = [&](MeshAction& x, std::size_t k) {
        x.args.push_back(L2(copy_slot[k]));
        x.arg_tiles.push_back(copies[k].tile);
    };
    for (const Call& c : calls) {
        MeshAction x;
        x.kind = MeshAction::Kind::Call;
        x.op = c.op;
        if (c.reads_pivot) {                      // a laswp reads its getrf's pivot first
            const Call& g = calls.at(*c.reads_pivot);
            x.args.push_back(L2(c_base + g.pivot_life.slot));
            x.arg_tiles.push_back(g.pivot);
        }
        for (std::size_t k : c.operands) operand(x, k);
        x.to = L2(result_slot(c.opener));
        if (c.accumulate) {
            x.accumulate = true;
        } else {
            x.init = c.op == "gemm" && c.operands.size() == 3;
            if (c.writes_pivot) {
                x.tile2 = c.pivot;
                x.to2 = L2(c_base + c.pivot_life.slot);
                x.reads2 = c.pivot_reads;
            }
            x.tile = c.result;
            x.merges = static_cast<std::uint32_t>(c.merges);
            x.reads = 1;   // its Writeback
            x.channel = cc;
            x.epilogue = c.epilogue;
            for (std::size_t k : c.epilogue_copies) operand(x, k);
        }
        act(cf, x);
    }
    for (const Writeback& w : writebacks) {
        MeshAction x;
        x.kind = MeshAction::Kind::Drain;
        x.tile = w.tile;
        x.from = L2(result_slot(w.opener));
        x.to = L3(l3_slot(w.residency));
        x.reads = l3.at(w.residency).reads;
        x.channel = dc;
        x.epilogue = w.epilogue;
        for (std::size_t k : w.epilogue_copies) operand(x, k);
        act(bmc, x);
    }
    for (const Store& s : stores) {
        MeshAction x;
        x.kind = MeshAction::Kind::Push;
        x.tile = s.tile;
        x.from = L3(l3_slot(s.residency));
        x.channel = st;
        act(bmn, x);
    }
    if (const std::string bad = validate_structure(p); !bad.empty())
        throw TranslateError(who + "the result is not a valid program: " + bad);
    return p;
}

}  // namespace sw::kpu::program::csp
