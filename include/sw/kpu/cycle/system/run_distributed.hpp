#pragma once
// ============================================================================
// include/sw/kpu/cycle/system/run_distributed.hpp
// A program bound to a mesh at L-CA (#618, steps 5a and 5b; docs/plans/noc-rework-mesh-periphery.md §3.5): the
// program's processes run as the DMM machine's components, on the cycle core, and every tile they
// leave in the machine is checked against L-B's.
//
// PLANNING (plan_distributed). Each process becomes its component's program, in its own order:
//   dma[m, e]      its engine's L3 program: a Load per `load`, a Store per `store`; its flow: the node
//                  its Loads go to, and each Load's tile and reads (one flow per engine, check D1)
//   bm.N .. bm.W   its node's send mover: a send per `push`, to a neighbour's slot or (out of an edge
//                  port) to a DMA engine; its credits: the slots of the channel it sends on
//   bm.a, b, x     its node's feed mover: an L2 Move per `feed`, and its port's Read of the L3 slot
//   bm.c           its node's drain: an L2 Writeback per `drain` into the L3 slot, and its port's Write
//   cf[t]          its node's compute tile (5b): a Streamer command per `call gemm`. A chain is a
//                  call that opens its result (`to ... at`) and the `acc` calls after it, on the same
//                  slot: its first command is `first`, its last `last`, and names the result tile,
//                  which the Combiner writes into the result's L2 slot (the array accumulates over K).
//                  An acc into another result than the open chain's starts a chain of its own, whose
//                  result the Combiner MERGES into the partial in that slot (an L2 accumulator)
// A node's L2 program is one list its four movers and its Streamer share: the Moves, a Feed per
// operand a call reads, each chain's Result (an overwrite, or a merge) as the chain ends, the Writebacks,
// and a Release after a residency's last read. A program bound to a mesh has no order across processes, so
// the list takes the order L-B executed them in (DistributedBehavioral::executed()).
//
// THE LAYOUT, the runner's own: a tile is its elements row-major at their width (int8: 1 byte; int32
// and fp32: 4), little-endian, padded with zeros to whole 64-byte beats. In DRAM each operand's tiles
// are tile-major from a base of its own; every engine's channel starts with every input's tiles; a Store
// writes to a second image. In L3 a slot's tile starts at the slot. In L2 a tile is one row a lane: a
// tile row a lane, but a residency a GEMM reads as its B, whose lanes are its columns (the BlockMover's
// transpose on its write into L2, docs/01-architecture/memory-hierarchy-roles.md). The orientation is
// the residency's, not the operand's: gemm(X, X) reads one copy of X by rows and the other by columns.
//
// THE CHECK (run_distributed). The machine runs to idle, or to the simulator's deadlock report. Then
// every slot L-B leaves holding a tile, L3 or L2, holds that tile in the machine, word for word (no
// slot the machine holds is one L-B left free); and every stored tile is in its engine's channel, word
// for word with L-B's DRAM; and every L1 lane L-B leaves holding a vector holds it in the machine, read through the
// harness's backdoor (#962). Bit equality is the bar: L-CA repeats L-B's computation (CLAUDE.md).
//
// WHAT L-CA RUNS, and refuses before anything runs (unsupported()): the moves; the PE array's own tile
// function, the GEMM (output-stationary, its chain over K in the array), in the deck's MAC
// (cluster.compute_tile.fabric.mac): int8 x int8 -> int32, or fp32 -> fp32, fused (docs/plans/lu-at-lca.md,
// Q5), where a chain's result may not merge into an L2 partial; the Combiner's vector ops (add, sum, rowsum,
// the box filters); transpose, the BlockMover's; and getrf, the panel unit's, with its two results, the factors
// and the pivot (docs/plans/lu-at-lca.md §3.4, step 5c). Other tile functions are refused. Of the L1 stations
// (#962), a gemm into the north receiver and the collect that reads it, as one command (lower_l1_stations); a stream,
// the Streamer's stream command, whose lane the check reads through the backdoor when it is held to the end; and a
// pass of A lanes into the east receiver with its collect, the identity recurrence, as one pass command.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/system/dmm_machine.hpp>
#include <sw/kpu/program/csp/tile_values.hpp>
#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_check.hpp>
#include <sw/kpu/program/csp/backdoor.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

namespace sw::kpu::cycle {

namespace dist = sw::kpu::program::csp;
using sw::kpu::program::Dim;
using sw::kpu::program::TileCoord;
using sw::kpu::program::TileProgram;

// Where the runner put each tile, and what each L-B tile is called in the machine.
struct DistributedLayout {
    std::map<std::string, std::uint64_t> in_base, out_base;   // operand -> its tiles' first byte in DRAM
    // Where a Store of the operand writes: its own image for an `out`, the input image for an `inout`,
    // which a later Load reads back (P9's cache: the step stores a position, the next re-reads it).
    [[nodiscard]] std::uint64_t store_base(const dist::MeshOperand& o) const {
        return o.io == "inout" ? in_base.at(o.name) : out_base.at(o.name);
    }
    std::map<std::string, std::uint32_t> stride;              // operand -> a tile's padded bytes
    // P4's tables (a gather's or scatter's `rows`) and indices are laid out by rows, not tiles: row r
    // of a table at its base + r * row_stride (its row padded to a burst), index r at base + 4r. The
    // DMA engine reads the indices and moves rows (docs/plans/dma-gather-scatter.md).
    std::map<std::string, std::uint32_t> row_stride;          // a table's or index's operand -> its row's bytes
    [[nodiscard]] bool by_rows(const std::string& o) const { return row_stride.count(o) != 0; }
    std::map<std::string, std::uint64_t> key;                 // a tile's name -> the machine's tile tag
    std::map<std::string, TileCoord> coord;                   // a tile's name -> the tile
    std::set<std::size_t> columns;                            // Feeds whose residency a GEMM reads as B: by columns
    std::set<std::size_t> vectors;                            // Feeds cut into vectors, one an L2 row: only the array
                                                              // reads them (block-algebra step 1b)
    std::map<std::pair<Dim, std::uint32_t>, bool> l2_columns; // (node, L2 slot) -> its last residency by columns
    std::map<std::pair<Dim, std::uint32_t>, std::uint32_t> l2_depth;   // (node, L2 slot) -> its last residency's vector
                                                                       // depth D (cut into vectors), or 0
    std::uint32_t slot_bytes = 4096;

    struct Shape {
        Dim rows = 0, cols = 0;   // the tile's own, at the operand's edge too
    };
    static Shape shape(const dist::MeshOperand& o, const TileCoord& t) {
        const Dim r0 = t.ti * o.tile_rows, c0 = o.is_vector ? 0 : t.tj * o.tile_cols;
        return {std::min(o.rows, r0 + o.tile_rows) - r0, o.is_vector ? 1 : std::min(o.cols, c0 + o.tile_cols) - c0};
    }
    // An element's bytes: 0 for a number system L-CA does not lay out.
    static std::uint32_t width(const std::string& type) {
        if (type == "int8" || type == "uint8") return 1;
        if (type == "int32" || type == "uint32" || type == "fp32") return 4;
        return 0;
    }
    static std::uint32_t padded(std::uint64_t bytes) { return static_cast<std::uint32_t>((bytes + 63) / 64 * 64); }
    static std::uint32_t tile_bytes(const dist::MeshOperand& o, const TileCoord& t) {
        const auto s = shape(o, t);
        return padded(std::uint64_t(s.rows) * s.cols * width(o.type));
    }
    // A tile's values (L-B's words, row-major), as its elements' bytes: each word's low `w` bytes.
    static std::vector<std::uint8_t> bytes(const std::vector<float>& v, std::uint32_t w) {
        std::vector<std::uint8_t> b;
        b.reserve(v.size() * w);
        for (const float f : v) {
            std::uint32_t word = 0;
            std::memcpy(&word, &f, sizeof word);
            for (std::uint32_t k = 0; k < w; ++k) b.push_back(static_cast<std::uint8_t>(word >> (8 * k)));
        }
        return b;
    }
    std::uint64_t tile_key(const TileCoord& t) {
        const auto [it, fresh] = key.emplace(t.to_string(), key.size() + 1);
        if (fresh) coord[t.to_string()] = t;
        return it->second;
    }
    [[nodiscard]] std::uint64_t index(const dist::MeshOperand& o, const TileCoord& t) const {
        return std::uint64_t(t.ti) * o.tile_grid_cols() + t.tj;
    }
};

struct DistributedPlan {
    DmmProgram program;
    DistributedLayout layout;
    std::vector<std::uint32_t> store_engine;   // per action: the engine of a Store (else unused)
    // The program's preloads (#1057), each a tile placed in its node's L3 slot before the run, with no producer.
    struct Preloaded {
        TileCoord tile;
        Dim node = 0;
        std::uint32_t slot = 0, reads = 0;
        std::uint64_t key = 0;        // the machine's tile tag, the one its feeds name
        std::uint32_t bytes = 0;      // padded to whole beats, as a DMA load of it would have written the slot
    };
    std::vector<Preloaded> preloads;
};

class DistributedUnsupported : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

// The L1 stations L-CA runs (#962, docs/plans/streamer-combiner-instructions.md steps 5 and 6). A call into one of its
// node's receivers and the collect that reads it are one Streamer command, the call's, whose result slot, reads and
// stages are the collect's (the Combiner applies the stages as it writes the result into L2, as a call's epilogue): a
// gemm into north (M7a, step 5), and a pass of A lanes into east (step 6b), the identity recurrence through the array.
// So a program is planned as it is lowered: each such call writes the collect's L2 slot, through the collect's
// channel, with its stages; each collect leaves its process, and the plan's order (lower_order). The actions keep
// their indices, so the machine's records still name the program's steps. A stream is left as it is: the Streamer's
// stream command (step 6a), which a pass starts, or which the harness reads through the backdoor, held to the end.
// `why` is what is not run yet: a pass of B lanes into the south receiver, and a receiver held to the end.
struct L1Lowering {
    dist::DistributedProgram program;
    std::map<std::size_t, std::size_t> collect_of;   // a call into a receiver -> the collect that reads it
    std::string why;
};

inline L1Lowering lower_l1_stations(const dist::DistributedProgram& p) {
    using dist::MeshAction;
    using dist::SlotRef;
    L1Lowering out{p, {}, {}};
    const auto at = [&](const dist::MeshProcess& pr, const MeshAction& a) {
        return pr.id.to_string() + ": " + (a.line ? "line " + std::to_string(a.line) + ": " : "");
    };
    const auto later = [](const std::string& what) { return what + ": L-CA does not run it yet (#962)"; };
    // Each node's calls into a receiver and collects from it, each in its own process's order: a receiver holds one
    // residency, read once (validate_structure: reads at most 1), so the k-th collect reads the k-th call's.
    using Key = std::pair<Dim, SlotRef::Station>;
    std::map<Key, std::vector<std::size_t>> into, from;
    std::map<std::size_t, const dist::MeshProcess*> owner;
    for (const dist::MeshProcess& pr : p.processes)
        for (std::size_t ai : pr.actions) {
            const MeshAction& a = p.actions[ai];
            owner[ai] = &pr;
            if (a.kind == MeshAction::Kind::Stream) continue;   // the Streamer's stream command (step 6a)
            const bool in = a.kind == MeshAction::Kind::Call && a.to && a.to->is_receiver();
            const bool out_of = a.kind == MeshAction::Kind::Collect;
            if (!in && !out_of) continue;
            const SlotRef::Station st = in ? a.to->station : a.from->station;
            if (st == SlotRef::Station::South) {
                out.why = at(pr, a) + later("the south receiver (a pass of B lanes)");
                return out;
            }
            if (in && a.reads == 0) {
                out.why = at(pr, a) + later("a " + a.op + " into " + a.to->to_string() +
                                            " held to the end (reads 0), which the harness reads through the backdoor");
                return out;
            }
            if (out_of && a.epilogue_operands() > 0) {
                out.why = at(pr, a) + "a collect whose stages read operands: the cycle Combiner applies ReLU so far";
                return out;
            }
            (in ? into : from)[{in ? a.to->node : a.from->node, st}].push_back(ai);
        }
    std::set<std::size_t> collects;
    for (const auto& [key, calls] : into) {
        const auto& reads = from[key];
        for (std::size_t k = 0; k < calls.size(); ++k) {
            const MeshAction& g = p.actions[calls[k]];
            if (k >= reads.size() || p.actions[reads[k]].tile.to_string() != g.tile.to_string()) {
                out.why = at(*owner[calls[k]], g) + "a " + g.op + " into " + g.to->to_string() + " that no collect reads: " +
                          "L-CA runs a receiver's tile only into L2, through the collect that reads it";
                return out;
            }
            const MeshAction& c = p.actions[reads[k]];
            MeshAction& lowered = out.program.actions[calls[k]];
            lowered.to = c.to;
            lowered.reads = c.reads;
            lowered.channel = c.channel;
            lowered.epilogue = c.epilogue;
            out.collect_of[calls[k]] = reads[k];
            collects.insert(reads[k]);
        }
    }
    for (const auto& [key, reads] : from) {
        const auto it = into.find(key);
        const std::size_t filled = it == into.end() ? 0 : it->second.size();
        if (reads.size() > filled) {
            const std::size_t ci = reads[filled];
            out.why = at(*owner[ci], p.actions[ci]) + "a collect from " + p.actions[ci].from->to_string() +
                      " that no call fills";
            return out;
        }
    }
    for (dist::MeshProcess& pr : out.program.processes)
        pr.actions.erase(std::remove_if(pr.actions.begin(), pr.actions.end(), [&](std::size_t ai) { return collects.count(ai); }),
                         pr.actions.end());
    out.program.processes.erase(std::remove_if(out.program.processes.begin(), out.program.processes.end(),
                                               [](const dist::MeshProcess& pr) { return pr.actions.empty(); }),
                                out.program.processes.end());
    return out;
}

// L-B's order for a lowered program: without the collects, which their calls now are. Refused (an exception's text,
// else empty) when a node's action between a call into a receiver and its collect uses the collect's L2 slot: the
// lowered call opens that slot's residency where it runs, so nothing may still read or fill the slot until the collect.
inline std::string lower_order(const dist::DistributedProgram& p, const L1Lowering& low, const std::vector<std::size_t>& order,
                               std::vector<std::size_t>& lowered) {
    std::map<std::size_t, std::size_t> pos;
    for (std::size_t i = 0; i < order.size(); ++i) pos[order[i]] = i;
    std::set<std::size_t> collects;
    for (const auto& [g, c] : low.collect_of) {
        collects.insert(c);
        const auto pg = pos.find(g), pc = pos.find(c);
        if (pg == pos.end() || pc == pos.end() || pc->second < pg->second) continue;   // L-B ran neither, or not in turn
        const dist::SlotRef& slot = *p.actions[c].to;
        for (std::size_t i = pg->second + 1; i < pc->second; ++i) {
            const dist::MeshAction& b = p.actions[order[i]];
            std::vector<dist::SlotRef> uses(b.args.begin(), b.args.end());
            for (const auto* r : {&b.from, &b.to, &b.to2, &b.permute_from})
                if (*r) uses.push_back(**r);
            if (std::find(uses.begin(), uses.end(), slot) != uses.end())
                return "line " + std::to_string(b.line) + " uses " + slot.to_string() + " between the " + p.actions[g].op +
                       " into " + p.actions[g].to->to_string() + " (line " + std::to_string(p.actions[g].line) +
                       ") and the collect into it (line " + std::to_string(p.actions[c].line) + "): L-CA writes the " +
                       p.actions[g].op + "'s result into the slot as one command, so the slot waits for nothing between them";
        }
    }
    lowered.clear();
    for (std::size_t ai : order)
        if (!collects.count(ai)) lowered.push_back(ai);
    return {};
}

// What L-CA cannot run yet, checked before anything runs (L-B included, which would run a program's
// calls and gathers in full before the plan refused them): empty when it can run the program.
inline std::string unsupported(const dist::DistributedProgram& source, const program::platform::DeviceSpecification& d) {
    using dist::MeshAction;
    // A deck whose array is not output-stationary (#913): a refusal, before NodeConfig::from would throw it.
    if (std::string why = non_os_refusal(d); !why.empty()) return why;
    // The L1 stations (#962): a gemm into north and its collect are one command (lower_l1_stations); the rest is
    // step 6's. What follows is checked on the program as lowered.
    const L1Lowering low = lower_l1_stations(source);
    if (!low.why.empty()) return low.why;
    const dist::DistributedProgram& p = low.program;
    const NodeConfig node = NodeConfig::from(d, 0);
    for (const dist::MeshOperand& o : p.operands) {
        if (DistributedLayout::width(o.type) == 0)
            return "operand " + o.name + " is " + o.type + "; L-CA lays out int8 and 32-bit words so far";
        if (!o.acc.empty())   // #759: its words change width at the epilogue's scale
            return "operand " + o.name + " is " + o.type + " computed in " + o.acc +
                   "; L-CA lays out an operand in one number system so far (an epilogue's scale)";
    }
    // P4's tables and indices are laid out by rows (DistributedLayout::row_stride), so no action moves
    // them as tiles.
    std::set<std::string> by_rows;
    for (const MeshAction& a : p.actions)
        if (!a.rows.empty()) {
            by_rows.insert(a.rows);
            by_rows.insert(a.index);
        }
    for (const dist::MeshProcess& pr : p.processes)
        for (std::size_t ai : pr.actions) {
            const MeshAction& a = p.actions[ai];
            const std::string at = pr.id.to_string() + ": " + (a.line ? "line " + std::to_string(a.line) + ": " : "");
            if (by_rows.count(a.tile.operand))
                return at + a.tile.to_string() + " moves as a tile an operand a gather or scatter reads or writes by rows";
            if (!a.rows.empty()) {   // the DMA engine's rows: whole 64-byte bursts on burst boundaries, so far
                const dist::MeshOperand& o = *p.operand(a.tile.operand);
                const dist::MeshOperand& t = *p.operand(a.rows);
                const std::uint64_t w = DistributedLayout::width(o.type);
                const std::uint64_t row = std::uint64_t(DistributedLayout::shape(o, a.tile).cols) * w;
                const std::uint64_t column = std::uint64_t(a.tile.tj) * o.tile_cols * w;
                if (row % 64 != 0 || column % 64 != 0)
                    return at + "a " + (a.kind == MeshAction::Kind::Load ? "gather" : "scatter") + " of " + a.tile.to_string() +
                           "'s rows of " + std::to_string(row) + " bytes at column byte " + std::to_string(column) + " of " +
                           t.name + ": the DMA engine moves rows of whole 64-byte bursts on burst boundaries so far";
            }
            if (!a.epilogue.empty()) {   // #759: what the cycle Combiner models: ReLU on an int32 gemm result
                std::string stages;
                for (const dist::EpilogueStage& st : a.epilogue) stages += (stages.empty() ? "" : ", ") + st.op;
                if (a.kind != MeshAction::Kind::Call)
                    return at + "an epilogue (" + stages + ") on a drain: the BlockMover's egress vector unit is not modelled at L-CA yet";
                const dist::MeshOperand* c = p.operand(a.tile.operand);
                // A pass's rows (#962): ReLU on the array's operands, as the Combiner writes them.
                const bool pass = a.kind == MeshAction::Kind::Call && a.op == "pass";
                if (a.epilogue.size() != 1 || a.epilogue[0].op != "relu" || !c || (c->type != "int32" && !pass))
                    return at + "an epilogue (" + stages + ") on " + a.tile.to_string() +
                           ": the cycle Combiner applies ReLU to an int32 result so far";
            }
            if (a.kind == MeshAction::Kind::Call && a.op == "pass") {   // #962, step 6b: the identity recurrence
                const dist::MeshOperand* y = p.operand(a.tile.operand);
                if (!y) continue;   // validate_structure names it
                const auto sh = DistributedLayout::shape(*y, a.tile);
                const std::uint32_t w = DistributedLayout::width(y->type);
                // What validate_structure checks as the program is read, checked here too for a direct call
                // (CodeRabbit on #971): lanes, all of one side and node, and the collect from that node's east
                // receiver it was lowered with (lower_l1_stations), which gives it its L2 slot.
                if (a.args.empty() || !a.to)
                    return at + "a pass with no lanes, or no receiver";
                for (const dist::SlotRef& l : a.args)
                    if (!l.is_lane() || l.station != a.args.front().station || l.node != a.args.front().node)
                        return at + "a pass of " + l.to_string() + ": its lanes are one side's of one node";
                if (a.args.front().station != dist::SlotRef::Station::A)
                    return at + "a pass of B lanes into the south receiver: L-CA passes A lanes east so far (#962)";
                if (!low.collect_of.count(ai) || a.to->pool != dist::SlotRef::Pool::L2 || a.to->node != a.args.front().node)
                    return at + "a pass into " + a.to->to_string() + ": L-CA passes A lanes into their node's east " +
                           "receiver, collected from it into L2";
                for (std::size_t m = 1; m < a.args.size(); ++m)
                    if (a.args[m].slot != a.args[0].slot + m)
                        return at + "a pass of lanes that are not consecutive: the east receiver's row m is lane first + m";
                if (w != node.element_bytes || std::uint64_t(sh.cols) * w > node.l2.row_bytes ||
                    a.args[0].slot + a.args.size() > node.fabric_rows ||
                    // The east receiver's ReLU reads each element signed (combiner.hpp's east_row): int8's only, never
                    // a uint8 one (CodeRabbit's local review of #962's step 6b).
                    (!a.epilogue.empty() && (node.fp32_mac || y->type != "int8")))
                    return at + "a pass into " + a.tile.to_string() + " (" + y->type + ", " + std::to_string(sh.rows) + " x " +
                           std::to_string(sh.cols) + "): the array passes its own operands (" +
                           std::to_string(node.element_bytes) + " bytes), a row an L2 row, on its " +
                           std::to_string(node.fabric_rows) + " rows, with ReLU on int8 at most";
                continue;
            }
            if (a.kind == MeshAction::Kind::Call) {
                // The PE array's own function (int8 x int8 -> int32), and the Combiner's vector ones (add,
                // sum: 32-bit words, int32 or fp32).
                if (a.to2 && a.op != "getrf")   // only getrf writes two: its factors and pivot (validate_structure)
                    return at + "a call (" + a.op + ") with two results: only getrf writes two, on the panel unit";
                if (a.op == "getrf") {   // the panel unit's: one square fp32 tile, at most its lanes, a row an L2 row
                    if (a.args.size() != 1) return at + "a getrf of " + std::to_string(a.args.size()) + " tiles: it factors one";
                    // Both results, checked here too: plan_distributed can be called without validate_structure.
                    if (!a.to2 || !a.tile2) return at + "a getrf writes two results, the factors and the pivot";
                    // The panel unit fires holding its result slots' credits, so a result in its input's slot would
                    // wait for a Release that waits for the unit's own read.
                    if (a.args[0] == *a.to || a.args[0] == *a.to2 || *a.to == *a.to2)
                        return at + "a getrf in place: the panel unit writes its factors and pivot into slots of their own";
                    const dist::MeshOperand* z = p.operand(a.tile.operand);
                    if (!z) continue;   // validate_structure names it
                    const auto sh = DistributedLayout::shape(*z, a.tile);
                    if (z->type != "fp32" || sh.rows != sh.cols || sh.rows > node.panel_lanes ||
                        std::uint64_t(sh.cols) * 4 > node.l2.row_bytes)
                        return at + "a getrf of " + a.tile.to_string() + " (" + z->type + ", " + std::to_string(sh.rows) +
                               " x " + std::to_string(sh.cols) + "): the panel unit factors a square fp32 tile of up to " +
                               std::to_string(node.panel_lanes) + " rows, a row an L2 row";
                    continue;
                }
                const bool box = a.op.rfind("box3", 0) == 0;
                if (box && a.accumulate)
                    return at + "a call (" + a.op + ") with acc: a box filter writes a fresh result; it does not accumulate";
                if (box) {   // one operand, and one a named halo: w / n before the centre, e / s after
                    const std::string flags = a.op.size() > 6 ? a.op.substr(6) : "";
                    const bool h = a.op.size() > 4 && a.op[4] == 'h';
                    const std::size_t want = 1 + (flags.find(h ? 'w' : 'n') != std::string::npos) +
                                             (flags.find(h ? 'e' : 's') != std::string::npos);
                    if (a.args.size() != want)
                        return at + "a call (" + a.op + ") of " + std::to_string(a.args.size()) + " tiles: its halos make " +
                               std::to_string(want);
                }
                if (a.op != "gemm" && a.op != "gemm_sub" && a.op != "add" && a.op != "sum" && a.op != "rowsum" &&
                    a.op != "transpose" && !box)
                    return at + "a call (" + a.op + "): L-CA's compute tile runs the PE array's GEMM (and gemm_sub, from "
                                "an init), the Combiner's add, sum, rowsum and box filters, transpose (the BlockMover's) and "
                                "getrf (the panel unit's) so far";
                const bool fp32_mac = d.cluster && d.cluster->compute_tile.fabric.mac == "fp32";
                if (a.op == "gemm_sub" && (!fp32_mac || a.accumulate))
                    return at + "a gemm_sub " + (a.accumulate ? "in its acc form: it writes a fresh result, c - l . u"
                                                              : "on the int8 MAC: it is fp32, from its init (cluster.compute_tile.fabric.mac)");
                if (a.init && (a.op != "gemm" || a.accumulate))
                    return at + "only a gemm that opens its result starts from an init";
                // A gemm's init (#759) is one operand more: streamed into the array's accumulators, as gemm_sub's c is.
                const std::size_t args = box ? a.args.size()
                                         : a.op == "gemm"     ? 2 + (a.init ? 1 : 0)
                                         : a.op == "add"      ? 2
                                         : a.op == "gemm_sub" ? 3
                                                              : 1;
                // An add of a tile with itself streams it once (b_is_a); a GEMM's A and B are two residencies, and
                // a gemm_sub's init, A and B three.
                const auto wrong = [&] {
                    return at + "a " + a.op + " whose operands are not " + std::to_string(args) +
                           " L2 slot(s): the Streamer reads each from its own";
                };
                if (a.args.size() != args) return wrong();   // the count first: the check below reads them
                const bool distinct = args < 2 || (a.args[0] != a.args[1] && (args < 3 || (a.args[0] != a.args[2] &&
                                                                                          a.args[1] != a.args[2])));
                if (!distinct && a.op != "add") return wrong();
                if (!a.accumulate) {
                    const dist::MeshOperand* c = p.operand(a.tile.operand);
                    const bool fp32 = d.cluster && d.cluster->compute_tile.fabric.mac == "fp32";
                    const std::string want = fp32 ? "fp32" : "int32";
                    if (c && (a.op == "gemm" || a.op == "gemm_sub") && c->type != want)
                        return at + "a gemm into " + c->type + " operand " + c->name + "; the PE array's MAC (" +
                               (fp32 ? "fp32" : "int8") + ") gives " + want + " results";
                    if (c && a.op != "gemm" && a.op != "gemm_sub" && c->type != "int32" && c->type != "fp32")
                        return at + "a " + a.op + " into " + c->type + " operand " + c->name +
                               "; the Combiner's vector ops are int32 or fp32";
                }
            }
            // A feed or drain moves its tile dense, in whole beats of the mover's bus.
            if (a.kind == MeshAction::Kind::Feed || a.kind == MeshAction::Kind::Drain) {
                const dist::MeshOperand* o = p.operand(a.tile.operand);
                if (!o) continue;   // validate_structure names it
                const std::uint32_t bytes = DistributedLayout::tile_bytes(*o, a.tile);
                if (bytes % node.mover_bytes != 0)
                    return at + a.tile.to_string() + "'s " + std::to_string(bytes) +
                           " bytes are not whole beats of the movers' " + std::to_string(node.mover_bytes) + "-byte bus";
                // A permuted feed reads its pivot first, in whole beats too (block_mover.hpp).
                if (a.permute) {
                    const std::uint64_t pivot = (std::uint64_t(DistributedLayout::shape(*o, a.tile).rows) * 4 + 63) / 64 * 64;
                    if (pivot % node.mover_bytes != 0)
                        return at + "the pivot of " + a.tile.to_string() + " is " + std::to_string(pivot) +
                               " bytes, not whole beats of the movers' " + std::to_string(node.mover_bytes) + "-byte bus";
                }
            }
        }
    return {};
}

inline DistributedPlan plan_distributed(const dist::DistributedProgram& source, const program::platform::DeviceSpecification& d,
                                        const std::vector<std::size_t>& source_order) {
    using dist::MeshAction;
    using dist::Role;
    const auto refuse = [&](const std::string& why) -> DistributedPlan {
        throw DistributedUnsupported("run_distributed: dcsp " + source.name + ": " + why);
    };
    if (std::string why = unsupported(source, d); !why.empty()) return refuse(why);
    // The program as L-CA runs it (#962): each gemm into north with its collect's slot and stages, the collects out of
    // the order.
    const L1Lowering low = lower_l1_stations(source);
    std::vector<std::size_t> order;
    if (std::string why = lower_order(source, low, source_order, order); !why.empty()) return refuse(why);
    const dist::DistributedProgram& p = low.program;
    DistributedPlan out;
    DistributedLayout& L = out.layout;
    const std::uint32_t engines = static_cast<std::uint32_t>(d.dma.engines);
    const std::uint32_t mcs = static_cast<std::uint32_t>(d.memory.controllers.value_or(1));
    const std::uint32_t per = mcs ? engines / mcs : 0;
    const NodeConfig node_cfg = NodeConfig::from(d, 0);
    L.slot_bytes = node_cfg.l3_slot_bytes;

    // What each L2 residency is to the GEMMs that read it, in L-B's order: a residency is the Feed that
    // opened it (or a result, which a call opened). A GEMM reads its A by rows and its B by columns, so a
    // residency read as B is moved in by its columns; one read both ways, or a result read at all, is
    // refused (the array's operands are int8, its results int32), and so is a drain of one by columns
    // (its writeback would need the transpose undone).
    {
        struct Res {
            std::optional<std::size_t> feed;   // the Feed that opened it; none: a result
            char role = 0;                     // 'A', 'B', or 0: no GEMM reads it
        };
        std::map<std::pair<Dim, std::uint32_t>, Res> res;
        std::vector<std::pair<std::size_t, std::size_t>> drains;   // (a drain, the Feed of what it drains)
        // Feeds the array reads (a gemm's A or B), and those read a lane a row (a vector op, the panel unit, an
        // init, a drain, or a merge into it, an acc): only a Feed the array alone reads is cut into vectors, one an
        // L2 row.
        std::set<std::size_t> array_read, lane_read;
        for (std::size_t ai : order) {
            const MeshAction& a = p.actions.at(ai);
            if (a.kind == MeshAction::Kind::Feed) res[{a.to->node, a.to->slot}] = Res{ai, 0};
            if (a.kind == MeshAction::Kind::Call && a.accumulate) {   // a merge writes the residency a lane a row
                const auto it = res.find({a.to->node, a.to->slot});
                if (it != res.end() && it->second.feed) lane_read.insert(*it->second.feed);
            }
            if (a.kind == MeshAction::Kind::Call && !a.accumulate) res[{a.to->node, a.to->slot}] = Res{std::nullopt, 0};
            if (a.kind == MeshAction::Kind::Call && a.to2) res[{a.to2->node, a.to2->slot}] = Res{std::nullopt, 0};
            const bool array_call = a.op == "gemm" || a.op == "gemm_sub";
            if (a.kind == MeshAction::Kind::Call && a.op == "gemm" && a.init) {   // its init (#759): a tile by rows,
                const auto it = res.find({a.args[2].node, a.args[2].slot});         // or a bias row by its column
                if (it == res.end()) return refuse("a gemm's init reads " + a.args[2].to_string() + ", which holds no tile");
                const bool row = it->second.feed && p.operand(p.actions.at(*it->second.feed).tile.operand)->is_vector;
                if (row && !it->second.feed) return refuse("a gemm's bias row " + a.args[2].to_string() + " is a result");
                const char role = row ? 'T' : 'V';
                const bool was_column = it->second.role == 'B' || it->second.role == 'T';
                if (it->second.role && was_column != row)
                    return refuse(a.args[2].to_string() + " is a gemm's init and read the other way too: one residency is "
                                  "laid out one way");
                it->second.role = role;
                if (it->second.feed) lane_read.insert(*it->second.feed);
                if (row) L.columns.insert(*it->second.feed);   // its one column becomes one L2 row
            }
            if (a.kind == MeshAction::Kind::Call && a.op == "gemm_sub") {   // its init, by rows: c's words
                const auto it = res.find({a.args[0].node, a.args[0].slot});
                if (it == res.end()) return refuse("a gemm_sub's init reads " + a.args[0].to_string() + ", which holds no tile");
                if (it->second.role == 'B' || it->second.role == 'T')
                    return refuse(a.args[0].to_string() + " is a gemm_sub's init, by its rows, and read by its columns too");
                if (it->second.feed && p.operand(p.actions.at(*it->second.feed).tile.operand)->type != "fp32")
                    return refuse("a gemm_sub's init " + p.actions.at(*it->second.feed).tile.to_string() + " is not fp32");
                it->second.role = 'V';
                if (it->second.feed) lane_read.insert(*it->second.feed);
            }
            if (a.kind == MeshAction::Kind::Call && !array_call && a.op != "pass") {   // a vector op: its operands by rows
                // ... but a transpose's operand by columns: the BlockMover transposes it on its way into L2
                // (as a gemm's B), so the slot's lanes are its transpose's rows, and the call copies them.
                const bool by_column = a.op == "transpose";
                for (const dist::SlotRef& arg : a.args) {
                    const auto it = res.find({arg.node, arg.slot});
                    if (it == res.end()) return refuse("a " + a.op + " reads " + arg.to_string() + ", which holds no tile");
                    const bool was_column = it->second.role == 'B' || it->second.role == 'T';
                    if (it->second.role && was_column != by_column)
                        return refuse(arg.to_string() + " is read by its rows and by its columns (a " + a.op +
                                      "'s operand): one residency is laid out one way");
                    if (by_column && !it->second.feed)
                        return refuse("a transpose of " + arg.to_string() + ", a result: the BlockMover transposes a "
                                      "tile on its way into L2, from L3");
                    it->second.role = by_column ? 'T' : 'V';
                    if (it->second.feed) lane_read.insert(*it->second.feed);
                    if (by_column) L.columns.insert(*it->second.feed);
                }
            }
            if (a.kind == MeshAction::Kind::Call && array_call) {
                const std::size_t first_operand = a.op == "gemm_sub" ? 1 : 0;   // a gemm_sub's args: c, then A and B
                for (std::size_t k = 0; k < 2; ++k) {
                    const dist::SlotRef& arg = a.args[first_operand + k];
                    const auto it = res.find({arg.node, arg.slot});
                    if (it == res.end()) return refuse("a gemm reads " + arg.to_string() + ", which holds no tile");
                    const std::string mac = d.cluster ? d.cluster->compute_tile.fabric.mac : "int8";
                    if (!it->second.feed)
                        return refuse("a gemm reads " + arg.to_string() + ", a gemm's result: the PE array's "
                                      "operands are fed from L3 (its MAC: " + mac + ")");
                    const dist::MeshAction& f = p.actions.at(*it->second.feed);
                    if (p.operand(f.tile.operand)->type != mac)
                        return refuse("a gemm reads " + f.tile.to_string() + ", " + p.operand(f.tile.operand)->type +
                                      ": the PE array's operands are " + mac + " (cluster.compute_tile.fabric.mac)");
                    const char role = k == 0 ? 'A' : 'B';
                    const bool same_layout = it->second.role == role || (role == 'A' && it->second.role == 'V') ||
                                             (role == 'B' && it->second.role == 'T');
                    if (it->second.role && !same_layout)
                        return refuse(f.tile.to_string() + " in " + arg.to_string() +
                                      " is read as a gemm's A and as its B: one residency is laid out one way");
                    it->second.role = role;
                    array_read.insert(*it->second.feed);
                    if (role == 'B') L.columns.insert(*it->second.feed);
                }
            }
            if (a.kind == MeshAction::Kind::Stream) {   // #962: one lane of its residency, a lane a row
                const auto it = res.find({a.from->node, a.from->slot});
                if (it == res.end()) return refuse("a stream reads " + a.from->to_string() + ", which holds no tile");
                const bool by_column = a.vector->column;
                const bool was_column = it->second.role == 'B' || it->second.role == 'T';
                if (it->second.role && was_column != by_column)
                    return refuse(a.from->to_string() + " is streamed by its " + (by_column ? "columns" : "rows") +
                                  " and read by its " + (by_column ? "rows" : "columns") +
                                  " too: one residency is laid out one way");
                if (by_column && !it->second.feed)
                    return refuse("a stream of a column of " + a.from->to_string() + ", a result: the BlockMover arranges "
                                  "a tile by its columns on its way into L2, from L3");
                if (!it->second.role) it->second.role = by_column ? 'T' : 'V';
                if (it->second.feed) lane_read.insert(*it->second.feed);
                if (by_column) L.columns.insert(*it->second.feed);
            }
            if (a.kind == MeshAction::Kind::Drain) {
                const auto it = res.find({a.from->node, a.from->slot});
                if (it != res.end() && it->second.feed) {
                    drains.push_back({ai, *it->second.feed});
                    lane_read.insert(*it->second.feed);
                }
            }
        }
        // Once every GEMM has said how it reads each residency: a drain of one laid out by columns, even
        // one L-B ran before the GEMM read it, would write the columns back as rows.
        for (const auto& [ai, feed] : drains)
            if (L.columns.count(feed))
                return refuse("a drain of " + p.actions[ai].from->to_string() + ", a gemm's B by its columns: the "
                              "writeback would need the transpose undone, which L-CA does not do yet");
        // The array's Feeds are cut into vectors of its side's lane depth (R by rows, C by columns). One also read a
        // lane a row is not, so its lanes must be one vector each: the array and the other reader see one layout.
        for (const std::size_t f : array_read) {
            if (!lane_read.count(f)) {
                L.vectors.insert(f);
                continue;
            }
            const MeshAction& a = p.actions.at(f);
            const auto sh = DistributedLayout::shape(*p.operand(a.tile.operand), a.tile);
            const bool col = L.columns.count(f) != 0;
            const auto n = static_cast<std::uint32_t>(col ? sh.rows : sh.cols);
            const std::uint32_t depth = col ? node_cfg.fabric_cols : node_cfg.fabric_rows;
            if (L2Action::dense_vectors(n, depth) > 1)
                return refuse(a.tile.to_string() + " is read by the array, cut into vectors of " + std::to_string(depth) +
                              " an L2 row, and a lane a row too (a vector op, an init or a drain): its lanes of " +
                              std::to_string(n) + " elements are more than one vector");
        }
    }
    // The orientations each operand's L2 residencies use: by rows (a feed read as A or not by a GEMM, a
    // result, a drain's source), by columns (a feed a GEMM reads as B); each with its vector length, the side's
    // lane depth for a Feed cut into vectors, 0 for a lane a row.
    std::set<std::pair<std::string, std::uint32_t>> by_rows, by_columns;
    for (std::size_t ai = 0; ai < p.actions.size(); ++ai) {
        const MeshAction& a = p.actions[ai];
        const bool cut = L.vectors.count(ai) != 0;
        if (a.kind == MeshAction::Kind::Feed) {
            if (L.columns.count(ai)) by_columns.insert({a.tile.operand, cut ? node_cfg.fabric_cols : 0});
            else by_rows.insert({a.tile.operand, cut ? node_cfg.fabric_rows : 0});
        }
        if (a.kind == MeshAction::Kind::Call && !a.accumulate) by_rows.insert({a.tile.operand, 0});
    }

    // The operands: tiles that fit an L2 slot (a lane a row, or a column for a B), a base in DRAM each.
    std::uint64_t next = 0;
    std::set<std::string> tables, indices;   // P4's, laid out by rows
    for (const MeshAction& a : p.actions)
        if (!a.rows.empty()) {
            tables.insert(a.rows);
            indices.insert(a.index);
        }
    for (const dist::MeshOperand& o : p.operands) {
        const std::uint32_t w = DistributedLayout::width(o.type);
        const Dim cols = o.is_vector ? 1 : o.tile_cols;
        // Each orientation its residencies use: by rows (rows lanes of cols elements, the array's A side, vectors of
        // R) or by columns (B's, vectors of C). One vector an L2 row (l2_program.hpp): the vector fits a row, and the
        // lanes' vectors, tile-major, fit the slot. A lane no reader cuts takes N consecutive rows when it is wider
        // than a row (#941: an int8 array's int32 results), and the lanes' rows fit the slot.
        const auto fits = [&](Dim lanes, Dim lane_elems, std::uint32_t d) {
            const auto n = static_cast<std::uint32_t>(lane_elems), l = static_cast<std::uint32_t>(lanes);
            const bool split = L2Action::dense_vectors(n, d) > 1;
            if (!split)
                return w <= node_cfg.l2.row_bytes &&
                       std::uint64_t(l) * L2Action::lane_rows_of(n, w, node_cfg.l2.row_bytes) <= node_cfg.l2.rows_per_slot;
            return l <= d && L2Action::dense_l2_rows(l, n, d) <= node_cfg.l2.rows_per_slot &&
                   std::uint64_t(d) * w <= node_cfg.l2.row_bytes;
        };
        const auto too_big = [&](const std::string& how) {
            return refuse("operand " + o.name + "'s " + std::to_string(o.tile_rows) + " x " + std::to_string(cols) +
                          " tile does not fit an L2 slot of " + std::to_string(node_cfg.l2.rows_per_slot) + " rows of " +
                          std::to_string(node_cfg.l2.row_bytes) + " bytes, " + how);
        };
        const auto how = [&](const char* lane, std::uint32_t d, Dim lane_elems) {
            const std::uint32_t N = L2Action::lane_rows_of(static_cast<std::uint32_t>(lane_elems), w, node_cfg.l2.row_bytes);
            return std::string(lane) + (d ? ", a vector of " + std::to_string(d) + " an L2 row"
                                        : N > 1 ? " of " + std::to_string(N) + " L2 rows" : std::string());
        };
        for (const std::uint32_t d : {0u, node_cfg.fabric_rows})
            if (by_rows.count({o.name, d}) && !fits(o.tile_rows, cols, d)) return too_big(how("a lane a row", d, cols));
        for (const std::uint32_t d : {0u, node_cfg.fabric_cols})
            if (by_columns.count({o.name, d}) && !fits(cols, o.tile_rows, d))
                return too_big(how("a lane a column", d, o.tile_rows));
        const std::uint32_t stride = DistributedLayout::padded(std::uint64_t(o.tile_rows) * cols * w);
        if (stride > L.slot_bytes) return refuse("operand " + o.name + "'s tile is larger than an L3 slot");
        std::uint64_t span = std::uint64_t(stride) * o.tile_grid_rows() * o.tile_grid_cols();
        if (tables.count(o.name) || indices.count(o.name)) {   // by rows (P4)
            const std::uint32_t rs = indices.count(o.name) ? 4 : DistributedLayout::padded(std::uint64_t(o.cols) * w);
            L.row_stride[o.name] = rs;
            span = std::uint64_t(rs) * o.rows;
        }
        L.stride[o.name] = stride;
        L.in_base[o.name] = next;
        next += (span + 0xFFF) / 0x1000 * 0x1000;
        L.out_base[o.name] = next;
        next += (span + 0xFFF) / 0x1000 * 0x1000;
    }
    const auto bytes_of = [&](const TileCoord& t) { return DistributedLayout::tile_bytes(*p.operand(t.operand), t); };
    // A gather's or scatter's rows: its tile's row k at its table's row index[r0 + k], in its columns.
    const auto row_map = [&](const MeshAction& a, bool scatter) {
        const dist::MeshOperand& o = *p.operand(a.tile.operand);
        const dist::MeshOperand& t = *p.operand(a.rows);
        const std::uint32_t w = DistributedLayout::width(o.type);
        const auto sh = DistributedLayout::shape(o, a.tile);
        L3RowMap m;
        m.index_address = L.in_base.at(a.index) + std::uint64_t(a.tile.ti) * o.tile_rows * 4;
        m.table = scatter ? L.store_base(t) : L.in_base.at(t.name);
        m.table_rows = static_cast<std::uint32_t>(t.rows);
        m.row_stride = L.row_stride.at(t.name);
        m.column_offset = static_cast<std::uint32_t>(std::uint64_t(a.tile.tj) * o.tile_cols * w);
        m.row_bytes = static_cast<std::uint32_t>(std::uint64_t(sh.cols) * w);
        m.rows = static_cast<std::uint32_t>(sh.rows);
        return m;
    };

    // The preloads (#1057): interned before any process names their tiles, so a feed names the tag the slot holds.
    for (const dist::MeshPreload& pl : p.preloads) {
        // A caller may plan without validate_structure (P1 refuses this): refused here, not a null operand's bytes.
        if (!p.operand(pl.tile.operand))
            return refuse("preload " + pl.tile.to_string() + " names " + pl.tile.operand + ", which is not a declared operand");
        out.preloads.push_back({pl.tile, pl.to.node, pl.to.slot, pl.reads, L.tile_key(pl.tile), bytes_of(pl.tile)});
    }

    out.program.nodes.resize(p.node_count());
    out.program.engines.resize(engines);
    for (std::uint32_t e = 0; e < engines; ++e) out.program.engines[e].flow.engine = e;
    // An engine's node is its Loads' (one, D1); an engine that only Stores takes its Stores' edge node.
    std::vector<std::optional<std::uint32_t>> load_node(engines), store_node(engines);
    out.store_engine.assign(p.actions.size(), 0);

    const auto engine_of = [&](Dim mc, Dim e) -> std::uint32_t {
        const std::uint64_t g = std::uint64_t(mc) * per + e;
        if (e >= per || g >= engines) refuse("dma[" + std::to_string(mc) + ", " + std::to_string(e) + "] is not one of the deck's engines");
        return static_cast<std::uint32_t>(g);
    };
    const auto feed_port = [](Role r) -> std::uint32_t {
        return r == Role::FeedA ? 0 : r == Role::FeedB ? 1 : 2;
    };
    std::vector<const dist::ProcessId*> process_of(p.actions.size(), nullptr);
    for (const dist::MeshProcess& pr : p.processes)
        for (std::size_t ai : pr.actions) process_of[ai] = &pr.id;

    // Each process's own program, in its own order (the compute tiles' below, with the L2 lists).
    for (const dist::MeshProcess& pr : p.processes) {
        const dist::ProcessId& id = pr.id;
        for (std::size_t ai : pr.actions) {
            const MeshAction& a = p.actions[ai];
            const std::string at = id.to_string() + ": " + (a.line ? "line " + std::to_string(a.line) + ": " : "");
            switch (a.kind) {
                case MeshAction::Kind::Load: {
                    const std::uint32_t g = engine_of(id.mc, id.engine);
                    DmmProgram::Engine& eng = out.program.engines[g];
                    if (load_node[g] && *load_node[g] != a.to->node) return refuse(at + "an engine's Loads go to one node (D1)");
                    load_node[g] = static_cast<std::uint32_t>(a.to->node);
                    const dist::MeshOperand& o = *p.operand(a.tile.operand);
                    if (!a.rows.empty()) eng.program.push_back(l3_gather(a.to->slot, row_map(a, false)));
                    else eng.program.push_back(l3_load(a.to->slot, L.in_base[o.name] + L.index(o, a.tile) * L.stride[o.name],
                                                       bytes_of(a.tile)));
                    eng.flow.loads.push_back({L.tile_key(a.tile), a.reads});
                    break;
                }
                case MeshAction::Kind::Store: {
                    const std::uint32_t g = engine_of(id.mc, id.engine);
                    const dist::MeshOperand& o = *p.operand(a.tile.operand);
                    if (!a.rows.empty())
                        out.program.engines[g].program.push_back(l3_scatter(0, row_map(a, true)));
                    else
                        out.program.engines[g].program.push_back(
                            l3_store(0, L.store_base(o) + L.index(o, a.tile) * L.stride[o.name], bytes_of(a.tile)));
                    // Its channel's sender, whose beats the engine's port gives this Store.
                    const dist::ProcessId& from = p.channels.at(a.channel).from;
                    out.program.engines[g].flow.store_sources.push_back(
                        sender_id(static_cast<std::uint32_t>(from.node), static_cast<std::uint32_t>(from.role)));
                    out.store_engine[ai] = g;
                    break;
                }
                case MeshAction::Kind::Push: {
                    NodeProgram& np = out.program.nodes.at(id.node);
                    const std::uint32_t side = static_cast<std::uint32_t>(id.role);
                    SendMover::Send s{a.from->slot, L.tile_key(a.tile), 0, 0, a.reads};
                    if (a.to) {
                        s.to_node = static_cast<std::uint32_t>(a.to->node);
                        s.to_slot = a.to->slot;
                    } else {
                        const dist::MeshChannel& c = p.channels.at(a.channel);
                        const std::uint32_t g = engine_of(c.mc, c.engine);
                        s.to_engine = g;
                        if (!store_node[g]) store_node[g] = static_cast<std::uint32_t>(id.node);
                    }
                    np.sends[side].push_back(s);
                    break;
                }
                case MeshAction::Kind::Feed: {
                    auto& reads = out.program.nodes.at(id.node).l3_reads[feed_port(id.role)];
                    if (a.permute)   // a permuted feed reads its pivot first (block_mover.hpp)
                        reads.push_back({a.permute_from->slot, L.tile_key(*a.permute), bytes_of(*a.permute)});
                    reads.push_back({a.from->slot, L.tile_key(a.tile), bytes_of(a.tile)});
                    break;
                }
                case MeshAction::Kind::Drain:
                    out.program.nodes.at(id.node).l3_writes[3].push_back(
                        {a.to->slot, L.tile_key(a.tile), bytes_of(a.tile), a.reads});
                    break;
                case MeshAction::Kind::Call:
                case MeshAction::Kind::Stream:   // the Streamer's (#962, step 6a): with the L2 lists, below
                    break;   // the compute tile's: with the L2 lists, below
                case MeshAction::Kind::Collect:   // lowered: a collect's is its gemm's command (lower_l1_stations)
                    return refuse(at + "a collect not lowered into its gemm (#962): refused before the plan");
            }
        }
    }
    for (std::uint32_t g = 0; g < engines; ++g)
        out.program.engines[g].flow.node = load_node[g] ? *load_node[g] : store_node[g] ? *store_node[g] : 0;
    // One tile stored by two senders through one engine: their order the engine's port cannot keep.
    {
        std::map<std::pair<std::uint32_t, std::string>, std::set<std::uint32_t>> senders;   // (engine, tile)
        for (std::size_t ai = 0; ai < p.actions.size(); ++ai) {
            const MeshAction& a = p.actions[ai];
            if (a.kind != MeshAction::Kind::Store) continue;
            const dist::ProcessId& from = p.channels.at(a.channel).from;
            auto& by = senders[{out.store_engine[ai], a.tile.to_string()}];
            by.insert(sender_id(static_cast<std::uint32_t>(from.node), static_cast<std::uint32_t>(from.role)));
            if (by.size() > 1)
                return refuse(a.tile.to_string() + " is stored through one DMA engine by two senders, whose order the "
                              "engine's port cannot keep");
        }
    }
    // Each engine has its own DRAM channel (dmm_machine.hpp): a stored inout tile one engine writes and
    // another reads back would be read from the other's channel, as it was before the store.
    {
        std::map<std::string, std::set<std::uint32_t>> stored_by, loaded_by, scattered_by;
        for (const dist::MeshProcess& pr : p.processes)
            for (std::size_t ai : pr.actions) {
                const MeshAction& a = p.actions[ai];
                if (a.kind != MeshAction::Kind::Load && a.kind != MeshAction::Kind::Store) continue;
                if (a.kind == MeshAction::Kind::Store && !a.rows.empty())
                    scattered_by[a.rows].insert(engine_of(pr.id.mc, pr.id.engine));   // any table, inout or out
                // A gather or scatter moves its table's rows: the table is what the DRAM holds, keyed whole
                // (its rows are run-time data, so any two of them may be the same).
                const std::string key = a.rows.empty() ? a.tile.to_string() : a.rows;
                if (p.operand(a.rows.empty() ? a.tile.operand : a.rows)->io != "inout") continue;
                const std::uint32_t g = engine_of(pr.id.mc, pr.id.engine);
                (a.kind == MeshAction::Kind::Store ? stored_by : loaded_by)[key].insert(g);
            }
        // Two engines scattering into one table: their rows are run-time data, so they may overlap, and
        // each writes its own channel, so a shared row would not be the one L-B wrote last.
        for (const auto& [t, by] : scattered_by)
            if (by.size() > 1)
                return refuse(t + " is scattered into by " + std::to_string(by.size()) + " DMA engines: each has a DRAM "
                              "channel of its own, and the rows they write may overlap, so no one channel holds the table");
        for (const auto& [t, by] : stored_by) {
            const auto l = loaded_by.find(t);
            if (l == loaded_by.end()) continue;
            for (std::uint32_t g : l->second)
                if (!by.count(g) || by.size() > 1)
                    return refuse(t + " is stored by one DMA engine and loaded by another: each engine has a DRAM "
                                  "channel of its own in the DMM machine, so the load would not see the store");
        }
    }
    // Each send mover's credits: the slots of the channel it sends on to a neighbour.
    for (const dist::MeshChannel& c : p.channels)
        if (dist::is_send(c.from.role) && c.to == dist::MeshChannel::To::L3) {
            auto& credits = out.program.nodes.at(c.from.node).send_credits[static_cast<std::uint32_t>(c.from.role)];
            credits.insert(credits.end(), c.slots.begin(), c.slots.end());
        }

    // Each node's L2 list and Streamer program, in the order L-B ran its actions.
    struct L2Residency {
        TileID id;
        TileCoord tile;
        std::uint32_t reads_left = 0;
        bool held = false;
        bool by_column = false;   // its lanes are the tile's columns (a GEMM's B)
    };
    struct Chain {
        TileCoord tile;
        std::uint32_t slot = 0;
        std::size_t last = 0;   // its last command so far
        bool merge = false;     // its result merges into the partial the slot holds (an acc's chain)
        bool relu = false;      // its epilogue (#759): the Combiner's ReLU as it writes the whole result
    };
    std::set<std::pair<Dim, std::uint32_t>> epilogued;   // results whose epilogue waits for the whole result
    std::vector<std::map<std::uint32_t, L2Residency>> live(p.node_count());
    std::vector<std::optional<Chain>> chain(p.node_count());
    const auto tid_of = [&](const TileCoord& t) {
        return TileID{sw::kpu::isa::MatrixID::A, static_cast<std::uint32_t>(L.tile_key(t)), 0, 0};
    };
    const auto lanes_of = [&](const TileCoord& t, bool by_column) -> std::uint32_t {
        const auto sh = DistributedLayout::shape(*p.operand(t.operand), t);
        return static_cast<std::uint32_t>(by_column ? sh.cols : sh.rows);
    };
    // The L2 rows a lane of `elems` 32-bit words takes: more than one when it is wider than the row (#941). The
    // Streamer reads a vector op's or an init's lane whole, over its N rows; the array reads its operands in vectors.
    const auto rows_a_lane = [&](Dim elems) {
        return L2Action::lane_rows_of(static_cast<std::uint32_t>(elems), 4, node_cfg.l2.row_bytes);
    };
    // (A residency the array reads in vectors and another reader reads a lane whole is refused by the layout pass;
    // a gemm reads only Feeds from L3, laid for it. So a lane read whole is always laid whole.)
    // A chain ends at its last command: the Combiner then writes its result into its slot, an
    // overwrite (the chain that opened the result) or a merge into the partial there (an acc's).
    const auto close = [&](Dim n) {
        if (!chain[n]) return;
        StreamerCommand& c = out.program.nodes[n].commands[chain[n]->last];
        c.last = true;
        c.result = StreamerCommand::Result{chain[n]->slot, tid_of(chain[n]->tile), {{}, chain[n]->relu}, chain[n]->merge};
        // A result row of w words (int32 or fp32) wider than the L2's row is N consecutive rows (#941).
        const std::uint32_t rows =
            lanes_of(chain[n]->tile, false) *
            L2Action::lane_rows_of(lanes_of(chain[n]->tile, true), 4, node_cfg.l2.row_bytes);
        out.program.nodes[n].l2.push_back(chain[n]->merge ? l2_merge(chain[n]->slot, tid_of(chain[n]->tile), rows)
                                                          : l2_result(chain[n]->slot, tid_of(chain[n]->tile), rows));
        chain[n].reset();
    };
    const auto read = [&](Dim n, std::uint32_t slot) -> bool {   // one read of an L2 residency; true: refused
        auto it = live[n].find(slot);
        if (it == live[n].end()) return true;
        if (!it->second.held && --it->second.reads_left == 0) {
            out.program.nodes[n].l2.push_back(l2_release(slot, it->second.id));
            live[n].erase(it);
        }
        return false;
    };
    // (node, stream command) -> its action's line and reads (0: held to the end; 1: until a pass starts it)
    std::map<std::pair<Dim, std::size_t>, std::pair<std::size_t, std::uint32_t>> stream_line;
    for (std::size_t ai : order) {
        const MeshAction& a = p.actions.at(ai);
        if (a.kind == MeshAction::Kind::Feed) {
            const Dim t = a.to->node;
            const auto sh = DistributedLayout::shape(*p.operand(a.tile.operand), a.tile);
            const bool by_column = L.columns.count(ai) != 0;
            // A permuted feed's tile is new values under a new name (`as`): the slot holds that tile.
            const TileCoord& written = a.written();
            // One vector an L2 row (step 1b): the array's lanes cut into vectors of the side's lane depth, R by rows,
            // C by columns; any other reader's a lane a row.
            const std::uint32_t depth = !L.vectors.count(ai) ? 0 : by_column ? node_cfg.fabric_cols : node_cfg.fabric_rows;
            // A lane no reader cuts, wider than a row: N consecutive rows (#941).
            const std::uint32_t we = DistributedLayout::width(p.operand(a.tile.operand)->type);
            const std::uint32_t span =
                depth ? 0 : L2Action::lane_span(static_cast<std::uint32_t>(by_column ? sh.rows : sh.cols), we, node_cfg.l2.row_bytes);
            L2Action m = l2_move_dense(a.to->slot, tid_of(written), std::uint64_t(a.from->slot) * L.slot_bytes, sh.rows,
                                       sh.cols, we, by_column, depth, span);
            if (a.permute) {
                if (by_column)
                    return refuse("a permuted feed of " + a.tile.to_string() +
                                  ", which a gemm streams by columns: the BlockMover permutes rows only");
                m.pivot_address = std::uint64_t(a.permute_from->slot) * L.slot_bytes;
            }
            m.mover = feed_port(process_of[ai]->role);
            out.program.nodes[t].l2.push_back(m);
            epilogued.erase({t, a.to->slot});   // a fresh residency in the slot
            live[t][a.to->slot] = L2Residency{tid_of(written), written, a.reads, a.reads == 0, by_column};
            L.l2_columns[{t, a.to->slot}] = by_column;
            L.l2_depth[{t, a.to->slot}] = depth;
        } else if (a.kind == MeshAction::Kind::Call && a.op == "pass") {
            // #962, step 6b: the identity recurrence. It starts the vectors its A lanes hold (the streams before it),
            // the array hands them east, and the Combiner writes row m from the east receiver's row first + m into the
            // collect's slot (lower_l1_stations), with its ReLU. It ends the array's open chain: one command queue.
            const Dim t = a.to->node;
            NodeProgram& np = out.program.nodes[t];
            close(t);
            const auto sh = DistributedLayout::shape(*p.operand(a.tile.operand), a.tile);
            const std::uint32_t lanes = static_cast<std::uint32_t>(a.args.size());
            StreamerCommand cmd{{0, tid_of(a.tile), 0, lanes}, {}, static_cast<std::uint32_t>(sh.cols), true, true,
                                StreamerCommand::Result{a.to->slot, tid_of(a.tile), {{}, !a.epilogue.empty()}, false}};
            cmd.pass = StreamerCommand::Pass{a.args.front().slot, lanes};
            np.commands.push_back(cmd);
            live[t][a.to->slot] = L2Residency{tid_of(a.tile), a.tile, a.reads, a.reads == 0, false};
            L.l2_columns[{t, a.to->slot}] = false;
            L.l2_depth[{t, a.to->slot}] = 0;
            // A fresh, whole result: an earlier result's pending epilogue no longer applies to the slot; its own ReLU,
            // applied as it is written, finishes it (CodeRabbit on #971).
            if (a.epilogue.empty()) epilogued.erase({t, a.to->slot});
            else epilogued.insert({t, a.to->slot});
            np.l2.push_back(l2_result(a.to->slot, tid_of(a.tile), lanes));   // a row an L2 row
        } else if (a.kind == MeshAction::Kind::Call && a.op == "getrf") {
            // The panel unit's (docs/plans/lu-at-lca.md §3.4, step 5c): it reads the tile by its rows and writes
            // the factors and the pivot, an n x 1 int32 tile, as two fresh results. The array's open chain goes
            // on: the panel unit is a unit of its own.
            const Dim t = a.to->node;
            NodeProgram& np = out.program.nodes[t];
            const auto r = live[t].find(a.args[0].slot);
            if (r == live[t].end()) return refuse("a getrf reads " + a.args[0].to_string() + ", which holds no tile");
            if (r->second.by_column)
                return refuse("a getrf of " + r->second.tile.to_string() + ", which a gemm streams by its columns: the "
                              "panel unit reads a tile by its rows");
            // The tile it reads is the shape of its factors (L-B refuses otherwise; a direct plan must too).
            const auto in_shape = DistributedLayout::shape(*p.operand(r->second.tile.operand), r->second.tile);
            const auto out_shape = DistributedLayout::shape(*p.operand(a.tile.operand), a.tile);
            if (in_shape.rows != out_shape.rows || in_shape.cols != out_shape.cols)
                return refuse("a getrf of " + r->second.tile.to_string() + " into " + a.tile.to_string() +
                              ": the factors are the shape of the tile it factors");
            if (p.operand(r->second.tile.operand)->type != "fp32")   // L-B's contract: fp32 in, fp32 out
                return refuse("a getrf of " + r->second.tile.to_string() + ", " + p.operand(r->second.tile.operand)->type +
                              ": the panel unit factors fp32");
            // A tile the array's open chain is still computing lands before the panel unit reads it (a gemm_sub's
            // update of the diagonal tile, then its getrf: LU's own order), as before a drain.
            if (chain[t] && chain[t]->slot == a.args[0].slot) close(t);
            const std::uint32_t n = lanes_of(a.tile, false);
            np.l2.push_back(l2_panel_feed(a.args[0].slot, r->second.id, n));
            np.panel.push_back(PanelCommand{PanelCommand::Op::Getrf, n, {a.args[0].slot, r->second.id},
                                            {a.to->slot, tid_of(a.tile)}, PanelCommand::Tile{a.to2->slot, tid_of(*a.tile2)}});
            read(t, a.args[0].slot);   // its input read, then its results filled: L-B's order
            np.l2.push_back(l2_panel_result(a.to->slot, tid_of(a.tile), n));
            np.l2.push_back(l2_panel_result(a.to2->slot, tid_of(*a.tile2), n));
            live[t][a.to->slot] = L2Residency{tid_of(a.tile), a.tile, a.reads, a.reads == 0, false};
            live[t][a.to2->slot] = L2Residency{tid_of(*a.tile2), *a.tile2, a.reads2, a.reads2 == 0, false};
            L.l2_columns[{t, a.to->slot}] = false;
            L.l2_columns[{t, a.to2->slot}] = false;
            L.l2_depth[{t, a.to->slot}] = L.l2_depth[{t, a.to2->slot}] = 0;
        } else if (a.kind == MeshAction::Kind::Call && a.op != "gemm" && a.op != "gemm_sub") {
            // A vector op on the Combiner: its own command and chain, its result an overwrite (`to ... at`)
            // or a merge into the partial there (`acc`).
            const Dim t = a.to->node;
            NodeProgram& np = out.program.nodes[t];
            // A merge into a result whose epilogue the Combiner applies as its chain ends would add to a finished tile.
            if (a.accumulate && epilogued.count({t, a.to->slot}))
                return refuse("a " + a.op + " acc into l2[" + std::to_string(t) + "]:" + std::to_string(a.to->slot) +
                              ", whose result has an epilogue: the Combiner applies it as the array's chain ends, so the "
                              "merge would add to a finished tile");
            close(t);   // the array's open chain ended at the call before
            if (!a.accumulate) epilogued.erase({t, a.to->slot});   // a fresh result here: no epilogue of its own
            TileCoord result = a.tile;
            if (a.accumulate) {
                const auto r = live[t].find(a.to->slot);
                if (r == live[t].end()) return refuse("an acc into l2[" + std::to_string(t) + "]:" +
                                                      std::to_string(a.to->slot) + ", which holds no result");
                result = r->second.tile;
                if (r->second.by_column)
                    return refuse("an acc into l2[" + std::to_string(t) + "]:" + std::to_string(a.to->slot) +
                                  ", which holds " + result.to_string() + " by its columns: the merge adds rows");
            }
            std::vector<std::pair<std::uint32_t, L2Residency>> ops;
            for (const dist::SlotRef& arg : a.args) {
                const auto r = live[t].find(arg.slot);
                if (r == live[t].end()) return refuse("a " + a.op + " reads " + arg.to_string() + ", which holds no tile");
                ops.push_back({arg.slot, r->second});
            }
            const dist::MeshOperand& zo = *p.operand(result.operand);
            for (const auto& [slot, r] : ops) {
                const dist::MeshOperand& xo = *p.operand(r.tile.operand);
                if (xo.type != zo.type || DistributedLayout::width(xo.type) != 4)
                    return refuse("a " + a.op + " of " + xo.type + " " + r.tile.to_string() + " into " + zo.type + " " +
                                  result.to_string() + ": the Combiner's vector ops are in one number system, 32-bit words");
                // The operand's lanes and their elements (a transpose's: its columns) are the result's rows.
                const auto sx = DistributedLayout::shape(xo, r.tile);
                const Dim lanes = r.by_column ? sx.cols : sx.rows, along = r.by_column ? sx.rows : sx.cols;
                const bool rowsum = a.op == "rowsum";   // a row into one word: a column as tall
                // (a box filter's halo is the centre's shape too: element by element, as add)
                if (lanes != DistributedLayout::shape(zo, result).rows ||
                    (rowsum ? DistributedLayout::shape(zo, result).cols != 1 : along != DistributedLayout::shape(zo, result).cols))
                    return refuse("a " + a.op + " of " + r.tile.to_string() + " into " + result.to_string() +
                                  (rowsum ? ": a column as tall as its operand" : ": element by element, so of one shape"));
            }
            const auto sz = DistributedLayout::shape(zo, result);
            // A vector command fires only with room in the L1 vector buffer for all its rows (streamer.hpp), so one
            // of more rows than a lane holds would never fire: the machine would deadlock (#910). The buffer is the
            // array's side deep (NodeConfig::from, #941), and a lane is an L2 row, so only a tile taller than the side
            // reaches this. Refused, by name, until the planner decomposes the operator (#941).
            if (sz.rows > node_cfg.vector_rows)
                return refuse("the " + a.op + " into " + result.to_string() + " has " + std::to_string(sz.rows) +
                              " rows, and the L1 vector buffer holds " + std::to_string(node_cfg.vector_rows) +
                              " a lane: a vector command takes room for all its rows before it fires");
            StreamerCommand c{{ops[0].first, ops[0].second.id, 0, static_cast<std::uint32_t>(sz.rows)},
                              {}, static_cast<std::uint32_t>(sz.cols), true, true,
                              StreamerCommand::Result{a.to->slot, tid_of(result), {}, a.accumulate}};
            if (ops.size() == 2) c.b = {ops[1].first, ops[1].second.id, 0, static_cast<std::uint32_t>(sz.rows)};
            using VOp = StreamerCommand::Vector::Op;
            const bool box = a.op.rfind("box3", 0) == 0;
            const VOp vop = box ? (a.op[4] == 'h' ? VOp::BoxH : VOp::BoxV)
                                : a.op == "add" ? VOp::Add : a.op == "rowsum" ? VOp::Rowsum : VOp::Sum;
            bool before = false, after = false;
            if (box) {   // the suffix names the halo: w / n before the centre, e / s after
                const std::string flags = a.op.size() > 6 ? a.op.substr(6) : "";
                before = flags.find(vop == VOp::BoxH ? 'w' : 'n') != std::string::npos;
                after = flags.find(vop == VOp::BoxH ? 'e' : 's') != std::string::npos;
                // L-B's order: the halo before, the centre, the halo after. A is the centre; B a lone halo,
                // or the one before when there are two, with the one after as halo2 (lane C).
                if (before) std::swap(ops[0], ops[1]);   // A is the centre, B the halo before
                const std::uint32_t rows = static_cast<std::uint32_t>(sz.rows);
                const auto halo = [&](const std::pair<std::uint32_t, L2Residency>& h, bool is_before) {
                    if (vop == VOp::BoxH) return StreamerCommand::Operand{h.first, h.second.id, 0, rows};
                    // a vertical halo: its edge row only, the last above the centre, the first below
                    return StreamerCommand::Operand{h.first, h.second.id, is_before ? rows - 1 : 0, 1};
                };
                if (ops.size() >= 2) {
                    c.a = {ops[0].first, ops[0].second.id, 0, rows};
                    c.b = halo(ops[1], before);
                }
                if (ops.size() == 3) c.halo2 = halo(ops[2], false);
            }
            std::uint32_t in_cols = 0;
            if (vop == VOp::Rowsum) {
                const auto sx = DistributedLayout::shape(*p.operand(ops[0].second.tile.operand), ops[0].second.tile);
                in_cols = static_cast<std::uint32_t>(ops[0].second.by_column ? sx.rows : sx.cols);
            }
            c.vector = StreamerCommand::Vector{vop, zo.type == "fp32", in_cols, before, after};
            if (vop == VOp::Add && ops[0].first == ops[1].first) {   // add(x, x): x streamed once, as A
                c.b = {};
                c.vector->b_is_a = true;
            }
            // A lane wider than the L2's row is N consecutive rows (#941): each operand's lanes read whole, its rows
            // (a vertical halo's one lane: its edge) N a lane.
            const std::uint32_t N = rows_a_lane(in_cols ? in_cols : sz.cols);
            for (StreamerCommand::Operand* o : {&c.a, &c.b, &c.halo2}) {
                o->span = o->lanes > 0 ? N : 1;
                o->row *= o->span;
            }
            // A Feed per operand the command reads, as many rows as it reads (a vertical halo: one lane's).
            np.l2.push_back(l2_feed(c.a.slot, c.a.tile, c.a.rows_read()));
            if (c.b.lanes > 0) np.l2.push_back(l2_feed(c.b.slot, c.b.tile, c.b.rows_read()));
            if (c.halo2.lanes > 0) np.l2.push_back(l2_feed(c.halo2.slot, c.halo2.tile, c.halo2.rows_read()));
            np.commands.push_back(c);
            if (!a.accumulate) {
                live[t][a.to->slot] = L2Residency{tid_of(result), result, a.reads, a.reads == 0, false};
                L.l2_columns[{t, a.to->slot}] = false;
                L.l2_depth[{t, a.to->slot}] = 0;
            }
            // Its result rows over N L2 rows each when wider than one (#941), as the Combiner writes them.
            const std::uint32_t rows = static_cast<std::uint32_t>(sz.rows) * rows_a_lane(sz.cols);
            np.l2.push_back(a.accumulate ? l2_merge(a.to->slot, tid_of(result), rows) : l2_result(a.to->slot, tid_of(result), rows));
            for (const auto& [slot, r] : ops) read(t, slot);
        } else if (a.kind == MeshAction::Kind::Call) {
            const Dim t = a.to->node;
            NodeProgram& np = out.program.nodes[t];
            bool opens = false;   // this call starts a chain: a fresh accumulator in the array
            if (!a.accumulate) {
                opens = true;
                close(t);   // the open chain's last call was the one before
                chain[t] = Chain{a.tile, a.to->slot, 0, false, !a.epilogue.empty()};
                if (!a.epilogue.empty()) epilogued.insert({t, a.to->slot});
                else epilogued.erase({t, a.to->slot});
                live[t][a.to->slot] = L2Residency{tid_of(a.tile), a.tile, a.reads, a.reads == 0, false};
                L.l2_columns[{t, a.to->slot}] = false;
                L.l2_depth[{t, a.to->slot}] = 0;
            } else if (!chain[t] || chain[t]->slot != a.to->slot) {
                // The array accumulates one chain at a time, over K: an acc into another result starts a
                // chain of its own, whose result the Combiner merges into the partial in that slot.
                const auto res = live[t].find(a.to->slot);
                if (res == live[t].end()) return refuse("an acc into l2[" + std::to_string(t) + "]:" +
                                                        std::to_string(a.to->slot) + ", which holds no result");
                if (epilogued.count({t, a.to->slot}))   // the Combiner's merge would add to a tile already finished
                    return refuse("an acc into l2[" + std::to_string(t) + "]:" + std::to_string(a.to->slot) +
                                  " outside the array's open chain, whose result has an epilogue: the Combiner applies it as "
                                  "the chain ends, so a merge would add to a finished tile");
                if (d.cluster && d.cluster->compute_tile.fabric.mac == "fp32")
                    return refuse("an acc into l2[" + std::to_string(t) + "]:" + std::to_string(a.to->slot) +
                                  " outside the array's open chain would merge into an L2 partial; with the fp32 MAC "
                                  "a reduction stays in the array's chain, each product fused, as L-B computes it");
                close(t);
                chain[t] = Chain{res->second.tile, a.to->slot, 0, true};
                opens = true;
            }
            // A gemm_sub (docs/plans/lu-at-lca.md, step 2): c - l . u, its accumulators starting from c (the init
            // stream) and each product subtracted (the MAC's sign bit), so the array fuses every product onto c,
            // as L-B computes it. Its args: c, then A (l) and B (u).
            const bool sub = a.op == "gemm_sub";
            const dist::SlotRef& sa_ref = a.args[sub ? 1 : 0];
            const dist::SlotRef& sb_ref = a.args[sub ? 2 : 1];
            const auto ra = live[t].find(sa_ref.slot), rb = live[t].find(sb_ref.slot);
            if (ra == live[t].end() || rb == live[t].end()) return refuse("a gemm reads an L2 slot that holds no tile");
            const TileCoord ta = ra->second.tile, tb = rb->second.tile;
            const std::uint32_t la = lanes_of(ta, ra->second.by_column), lb = lanes_of(tb, rb->second.by_column);
            StreamerCommand::Operand init{};
            if (sub) {
                const auto rc = live[t].find(a.args[0].slot);
                if (rc == live[t].end()) return refuse("a gemm_sub's init reads an L2 slot that holds no tile");
                const std::uint32_t lc = lanes_of(rc->second.tile, false);
                const Dim w = lanes_of(rc->second.tile, true);
                init = StreamerCommand::Operand{a.args[0].slot, rc->second.id, 0, lc, false, rows_a_lane(w)};
                np.l2.push_back(l2_feed(a.args[0].slot, rc->second.id, init.rows_read()));
            }
            if (a.init) {   // a gemm from an init (#759): a tile shaped as the result, or a bias row repeated down it
                const auto rc = live[t].find(a.args[2].slot);
                if (rc == live[t].end()) return refuse("a gemm's init reads an L2 slot that holds no tile");
                const dist::MeshOperand& io = *p.operand(rc->second.tile.operand);
                const dist::MeshOperand& co = *p.operand(a.tile.operand);
                if (io.type != co.type)
                    return refuse("a gemm's init " + rc->second.tile.to_string() + " is " + io.type + "; its result " +
                                  a.tile.to_string() + " is " + co.type + ": an init is in the result's number system");
                const auto cs = DistributedLayout::shape(co, a.tile), is = DistributedLayout::shape(io, rc->second.tile);
                const std::uint32_t h = static_cast<std::uint32_t>(cs.rows);
                const std::uint32_t N = rows_a_lane(cs.cols);   // an init row over N L2 rows (#941)
                if (rc->second.by_column) {   // a bias row: one L2 row of the result's width, read for every row
                    if (is.rows != cs.cols)
                        return refuse("a gemm's bias row " + rc->second.tile.to_string() + " is " + std::to_string(is.rows) +
                                      " wide; its result " + a.tile.to_string() + " is " + std::to_string(cs.cols));
                    init = StreamerCommand::Operand{a.args[2].slot, rc->second.id, 0, h, true, N};
                    np.l2.push_back(l2_feed(a.args[2].slot, rc->second.id, init.rows_read()));
                } else {
                    if (is.rows != cs.rows || is.cols != cs.cols)
                        return refuse("a gemm's init " + rc->second.tile.to_string() + " is not shaped as its result " +
                                      a.tile.to_string() + ", nor a vector as wide as it");
                    init = StreamerCommand::Operand{a.args[2].slot, rc->second.id, 0, h, false, N};
                    np.l2.push_back(l2_feed(a.args[2].slot, rc->second.id, init.rows_read()));
                }
            }
            const auto sa = DistributedLayout::shape(*p.operand(ta.operand), ta);
            // Each operand's rows: its lanes' vectors, one a tile (the Streamer's feed_rows).
            const auto ka = static_cast<std::uint32_t>(sa.cols);
            np.l2.push_back(l2_feed(sa_ref.slot, ra->second.id, static_cast<std::uint32_t>(L2Action::dense_l2_rows(la, ka, node_cfg.fabric_rows))));
            np.l2.push_back(l2_feed(sb_ref.slot, rb->second.id, static_cast<std::uint32_t>(L2Action::dense_l2_rows(lb, ka, node_cfg.fabric_cols))));
            StreamerCommand cmd{{sa_ref.slot, ra->second.id, 0, la},
                                {sb_ref.slot, rb->second.id, 0, lb},
                                static_cast<std::uint32_t>(sa.cols),
                                opens,
                                false,
                                std::nullopt};
            cmd.init = init;
            cmd.negate = sub;
            np.commands.push_back(cmd);
            chain[t]->last = np.commands.size() - 1;
            if (sub) read(t, a.args[0].slot);
            if (a.init) read(t, a.args[2].slot);
            read(t, sa_ref.slot);
            read(t, sb_ref.slot);
        } else if (a.kind == MeshAction::Kind::Stream) {
            // #962, step 6a: one L2 row, the tile's row (or column) as its residency holds it a lane a row, into one
            // lane, which holds it. It ends the array's open chain, as a pass does at L-T1: the Streamer's commands are
            // one queue.
            const Dim t = a.from->node;
            NodeProgram& np = out.program.nodes[t];
            const auto res = live[t].find(a.from->slot);
            if (res == live[t].end()) return refuse("a stream reads an L2 slot that holds no tile");
            const dist::MeshOperand& o = *p.operand(res->second.tile.operand);
            const std::uint32_t w = DistributedLayout::width(o.type);
            if (w != node_cfg.element_bytes)
                return refuse("a stream of " + res->second.tile.to_string() + " (" + o.type + "): the Streamer's lanes " +
                              "carry the array's " + std::to_string(node_cfg.element_bytes) + "-byte operands");
            if (res->second.by_column != a.vector->column)
                return refuse("a stream of " + res->second.tile.to_string() + "'s " + (a.vector->column ? "column" : "row") +
                              ", which L2 holds by its " + (res->second.by_column ? "columns" : "rows"));
            const auto sh = DistributedLayout::shape(o, res->second.tile);
            const Dim along = a.vector->column ? sh.rows : sh.cols;
            if (L2Action::lane_rows_of(static_cast<std::uint32_t>(along), w, node_cfg.l2.row_bytes) != 1)
                return refuse("a stream of " + res->second.tile.to_string() + "'s " + (a.vector->column ? "column" : "row") +
                              " of " + std::to_string(along) + " elements, wider than an L2 row: a stream reads one");
            close(t);
            StreamerCommand cmd{{a.from->slot, res->second.id, a.vector->index, 1}, {}, static_cast<std::uint32_t>(along),
                                true, true, std::nullopt};
            cmd.stream = StreamerCommand::Stream{a.to->station == dist::SlotRef::Station::A ? 'A' : 'B', a.to->slot};
            np.commands.push_back(cmd);
            stream_line[{t, np.commands.size() - 1}] = {a.line, a.reads};
            np.l2.push_back(l2_feed(a.from->slot, res->second.id, 1));
            if (read(t, a.from->slot)) return refuse("a stream of an L2 slot that holds no tile");
        } else if (a.kind == MeshAction::Kind::Drain) {
            const Dim t = a.from->node;
            NodeProgram& np = out.program.nodes[t];
            if (chain[t] && chain[t]->slot == a.from->slot) close(t);   // its result lands before the writeback
            const auto sh = DistributedLayout::shape(*p.operand(a.tile.operand), a.tile);
            const std::uint32_t we = DistributedLayout::width(p.operand(a.tile.operand)->type);
            // A lane wider than the L2's row comes back from its N consecutive rows (#941).
            L2Action w = l2_writeback_dense(a.from->slot, tid_of(a.tile), std::uint64_t(a.to->slot) * L.slot_bytes, sh.rows,
                                            sh.cols, we,
                                            L2Action::lane_span(static_cast<std::uint32_t>(sh.cols), we, node_cfg.l2.row_bytes));
            w.mover = l2_port(NodeMover::C);
            w.l3_slot = a.to->slot;
            np.l2.push_back(w);
            if (read(t, a.from->slot)) return refuse("a drain of an L2 slot that holds no tile");
        }
    }
    // A chain still open at the end: its result still lands in L2.
    for (Dim t = 0; t < p.node_count(); ++t) close(t);
    // A lane a stream holds takes no other vector (l1_lanes.hpp's hold) until a pass starts it, or ever when it is
    // held to the end: a command that loads it before then, an array call's lanes 0.. on its side, would fault on the
    // machine without its credit, so the plan refuses it (CodeRabbit's local review of #962's step 6a). A pass frees
    // the lanes it starts.
    for (Dim t = 0; t < p.node_count(); ++t) {
        std::map<std::pair<char, std::uint32_t>, std::pair<std::size_t, std::uint32_t>> held;   // lane -> line, reads
        const auto& cmds = out.program.nodes[t].commands;
        for (std::size_t c = 0; c < cmds.size(); ++c) {
            const StreamerCommand& k = cmds[c];
            if (k.stream) {
                const auto [it, fresh] = held.emplace(std::make_pair(k.stream->side, k.stream->lane), stream_line.at({t, c}));
                if (!fresh)
                    return refuse("the stream at line " + std::to_string(stream_line.at({t, c}).first) + " into l1[" +
                                  std::to_string(t) + "]." + (k.stream->side == 'A' ? "a:" : "b:") +
                                  std::to_string(k.stream->lane) + ", which the stream at line " +
                                  std::to_string(it->second.first) + " holds " +
                                  (it->second.second == 0 ? "to the end (reads 0)" : "until a pass starts it") +
                                  ": a held lane takes no other vector");
                continue;
            }
            if (k.pass) {   // it starts vectors streams hold: a lane none loaded is refused here (CodeRabbit on #971)
                for (std::uint32_t m = 0; m < k.pass->lanes; ++m)
                    if (held.erase({'A', k.pass->first + m}) == 0)
                        return refuse("a pass of l1[" + std::to_string(t) + "].a:" + std::to_string(k.pass->first + m) +
                                      " that no stream before it loads");
                continue;
            }
            if (k.vector) continue;   // its rows go into the L1 vector buffer, not the array's lanes (CodeRabbit on #970)
            for (const auto& [lane, from] : held)
                if (lane.second < (lane.first == 'A' ? k.a.lanes : k.b.lanes))
                    return refuse("a command after the stream at line " + std::to_string(from.first) + " loads l1[" +
                                  std::to_string(t) + "]." + (lane.first == 'A' ? "a:" : "b:") + std::to_string(lane.second) +
                                  ", which the stream holds " +
                                  (from.second == 0 ? "to the end (reads 0)" : "until a pass starts it") +
                                  ": a held lane takes no other vector");
        }
    }
    return out;
}

// A node's result drain, as the machine builds it (#1018): its north FIFOs are the array's C deep, its crossing into
// the L2 is the node's result_link, and its L2 takes banks x write ports rows a clock of its own.
inline ResultDrain result_drain(const program::platform::DeviceSpecification& d, std::uint32_t node, const DmmOptions& o) {
    const NodeConfig c = NodeConfig::from(d, node);
    ResultDrain r{c.fabric_cols, c.l2.row_bytes,      c.result_link,       c.l2.banks,
                  c.l2.write_ports, c.l2.rows_per_slot, o.l2_ghz / o.kpu_ghz, o.l2_bank_skew,
                  c.l2.read_ports};
    r.group = c.l2.group;   // the deck's bank map (l2.hpp's BANK GROUPS), when it has one
    r.slot_groups = c.l2.slot_groups;
    return r;
}

// Each command's earliest fire, from its operands' fills (#1018): a command reads its A, B and init residencies, and
// each came into the L2 by a Move, which can finish no sooner than its mover's Moves before it, and every mover's, at
// the fastest the node fills the L2. The fastest a mover fills is the least of its one L2 write a clock, the L2's
// write ports, and its crossing into the L2, whose entries turn over in no less than 7 array clocks
// at the default clocks (seen at the L2's second edge after the push, at least 5 clocks; the credit back 2 clocks
// later): faster than schedule_rates' 8, so this stays a lower bound. Only a mover's own Moves before it count: the
// program's order is not the order the movers run in, so another mover's rows bound nothing (CodeRabbit on #1020),
// and `fill` already holds the write ports. A slot's credit, the L3's and DRAM's delays only make a Move later.
inline std::vector<std::int64_t> operand_ready(const NodeProgram& prog, const NodeConfig& c, const DmmOptions& o,
                                               std::size_t sync = 2, std::size_t credit_sync = 2) {
    const double per_l2 = o.l2_ghz / o.kpu_ghz;
    const double edge = 1.0 / per_l2;   // array clocks an L2 clock
    const double turnover = (double(sync) - 1) * edge + 1 + double(credit_sync);
    // Not the bus's beats a row: a dense Move's row can need fewer source bytes than the L2's row holds, so the bound
    // takes the mover's ceiling, a row a clock (CodeRabbit on #1020). A dense column Move's wait for its whole tile and
    // the L3's latency only make it later.
    // Every bank's ports, with bank groups too: a slot's group has fewer, so this stays the faster, a lower bound.
    const double ports = double(c.l2.banks) * c.l2.write_ports * per_l2;
    const double fill = std::min({1.0, ports, double(c.mover_l2_link) / turnover});
    // Each Move's earliest end, by slot, in program order.
    std::map<std::uint32_t, std::vector<std::pair<TileID, std::int64_t>>> moves;
    std::map<std::uint32_t, double> per_mover;
    for (const L2Action& a : prog.l2) {
        if (a.kind != L2Action::Kind::Move) continue;
        per_mover[a.mover] += a.rows;
        moves[a.slot].emplace_back(a.tile, std::int64_t(std::ceil(per_mover[a.mover] / fill)));
    }
    std::map<std::uint32_t, std::size_t> at;   // each slot's Move the commands have reached
    const auto arrival = [&](std::uint32_t slot, const TileID& tile) -> std::int64_t {
        const auto it = moves.find(slot);
        if (it == moves.end()) return 0;   // a Result's residency, or none moved: no fill to wait for
        std::size_t& i = at[slot];
        for (std::size_t j = i; j < it->second.size(); ++j)
            if (it->second[j].first == tile) {
                i = j;
                return it->second[j].second;
            }
        return 0;
    };
    std::vector<std::int64_t> ready(prog.commands.size(), 0);
    for (std::size_t m = 0; m < prog.commands.size(); ++m) {
        const StreamerCommand& k = prog.commands[m];
        std::int64_t r = 0;
        for (const StreamerCommand::Operand* op : {&k.a, &k.b, &k.init})
            if (op->lanes > 0) r = std::max(r, arrival(op->slot, op->tile));
        ready[m] = r;
    }
    return ready;
}

// Whether a Streamer program reads its two operands from one bank group (docs/plans/l2-bank-architecture.md §3.2,
// Design B: A's tiles in one group, B's in another): empty when it does not, or the L2 has no groups, else why. The
// Streamer reads a vector of each operand every array clock, and its reads cannot wait (its read delay is fixed:
// streamer.hpp). In one group, A's row r and B's row r are in one bank, and the L2 serves each reader's requests in
// order, so the second waits at its bank whatever the group's ports add up to (CodeRabbit's local review): refused
// before anything runs, rather than a Streamer fault mid-run. A short command that would have kept its read delay is
// refused too, which is allowed. A pass reads no operand rows.
inline std::string l2_bank_refusal(const StreamerProgram& cmds, const L2::Config& l2) {
    if (l2.group == 0) return {};
    for (std::size_t i = 0; i < cmds.size(); ++i) {
        const StreamerCommand& c = cmds[i];
        if (c.pass || c.a.lanes == 0 || c.b.lanes == 0) continue;
        // A slot the L2 does not have: refused, not an exception (CodeRabbit on #1068; receiver_refusal's program
        // overload does not run check_distributed, which bounds the slots first).
        if (c.a.slot >= l2.slot_groups.size() || c.b.slot >= l2.slot_groups.size())
            return "command " + std::to_string(i) + " reads L2 slots " + std::to_string(c.a.slot) + " and " +
                   std::to_string(c.b.slot) + ", outside the L2's " + std::to_string(l2.slot_groups.size()) + " slots";
        const std::uint32_t ga = l2.slot_groups[c.a.slot], gb = l2.slot_groups[c.b.slot];
        if (ga != gb) continue;
        std::ostringstream why;
        why << "command " << i << " reads A from L2 slot " << c.a.slot << " and B from slot " << c.b.slot
            << ", both in bank group " << ga << ": the two operands' rows meet in its " << l2.group
            << " banks every clock, and the Streamer's reads cannot wait (Design B: A and B in different groups)";
        return why.str();
    }
    return {};
}

// Whether a plan's Streamer programs can put more results in a node's receiving buffer than it holds: more tiles of
// one phase than it holds (#891), or more results in a north FIFO than its depth while the L2 takes the rows ahead of
// them (#1018). Empty when none can, else the node and why (combiner.hpp's receiver_refusal and
// receiver_drain_refusal), or (l2_bank_refusal, above) read its two operands from one bank group.
// run_distributed refuses such a program before the machine runs, and csp-gen (below) before it writes one.
inline std::string receiver_refusal(const DistributedPlan& plan, const program::platform::DeviceSpecification& d,
                                    const DmmOptions& o = DmmOptions{}) {
    for (std::size_t t = 0; t < plan.program.nodes.size(); ++t) {
        const StreamerProgram& cmds = plan.program.nodes[t].commands;
        if (std::string why = receiver_refusal(cmds); !why.empty()) return "node " + std::to_string(t) + "'s " + why;
        NodeConfig c = NodeConfig::from(d, std::uint32_t(t));
        if (std::string why = l2_bank_refusal(cmds, c.l2); !why.empty())
            return "node " + std::to_string(t) + "'s " + why;
        c.mover_l2_link = mover_crossing_entries(o.kpu_ghz, o.l2_ghz);   // as the machine sizes it (dmm_machine.hpp)
        const std::vector<std::int64_t> ready = operand_ready(plan.program.nodes[t], c, o);
        const std::vector<Streamer::Timing> timing = Streamer::timings(cmds, c.streamer_config());   // the machine's intervals
        if (std::string why = receiver_drain_refusal(cmds, result_drain(d, std::uint32_t(t), o), ready, timing); !why.empty())
            return "node " + std::to_string(t) + "'s " + why;
    }
    return {};
}

// The same for a program, as L-CA would plan it: L-B runs it on synthesized inputs for its order, and the plan is
// built from that. Empty also when L-CA cannot plan the program at all (DistributedUnsupported): what is refused
// here is only what the receiver cannot hold.
inline std::string receiver_refusal(const dist::DistributedProgram& p, const program::platform::DeviceSpecification& d,
                                    const DmmOptions& o = DmmOptions{}) {
    if (!dist::validate_structure(p).empty() || !unsupported(p, d).empty()) return {};
    dist::DistributedBehavioral lb;
    lb.run(p, dist::distributed_inputs(p, 1));
    try {
        return receiver_refusal(plan_distributed(p, d, lb.executed()), d, o);
    } catch (const DistributedUnsupported&) {
        return {};
    }
}

// Callbacks around the machine's run, for a caller that records it (machine_run.hpp): `before` once
// the machine is built and its channels loaded, `after` once it has run, finished or not, so a run
// that deadlocks is recorded too.
struct DistributedHooks {
    std::function<void(DmmMachine&)> before;
    std::function<void(DmmMachine&, const DistributedPlan&, const std::vector<std::size_t>& executed)> after;
};

struct DistributedRun {
    bool ok = false;
    std::string failure;                    // the first problem: a refusal, a deadlock, a violation
    std::vector<std::string> mismatches;    // tiles the machine left unlike L-B's
    bool finished = false;                  // the machine ran to idle (not timed out, not thrown)
    Picoseconds time = 0;                   // the run's simulated time, finished or not
    Cycle kpu_cycles = 0;
    // The harness's reads of the L1 lanes (#962, csp/backdoor.hpp), L-B's and the machine's, in order: a lane a
    // stream holds to the end is checked only this way, not by a path of the machine's.
    std::vector<std::string> backdoor;
    // Each node's Combiner, as the run left it, finished or not (#1025): the clocks a result row waited in the north
    // FIFOs for the L2, and the most results each column's FIFO of each phase held at once, against the FIFO's depth.
    // Empty for a node without a Combiner.
    struct Receiver {
        std::uint32_t node = 0;
        std::uint64_t write_waits = 0;
        std::size_t fifo_depth = 0;
        std::vector<std::array<std::size_t, 2>> fifo_max;   // per column, per phase
        [[nodiscard]] std::size_t max_fill() const {
            std::size_t most = 0;
            for (const auto& c : fifo_max) most = std::max({most, c[0], c[1]});
            return most;
        }
    };
    std::vector<Receiver> receivers;
};

inline DistributedRun run_distributed(const dist::DistributedProgram& p, const program::platform::DeviceSpecification& d,
                                      const TileProgram& inputs, const DmmOptions& o = DmmOptions{},
                                      Picoseconds limit = 10'000'000'000, const DistributedHooks* hooks = nullptr) {
    DistributedRun r;
    if (std::string bad = dist::validate_structure(p); !bad.empty()) {
        r.failure = bad;
        return r;
    }
    if (const auto v = dist::check_distributed(p, d); !v.empty()) {
        r.failure = v.front().rule + " " + v.front().message;
        return r;
    }
    if (std::string why = unsupported(p, d); !why.empty())   // before L-B, which would run it in full
        throw DistributedUnsupported("run_distributed: dcsp " + p.name + ": " + why);
    dist::DistributedBehavioral lb;   // the oracle, and the order the L2 programs take
    lb.run(p, inputs);
    const DistributedPlan plan = plan_distributed(p, d, lb.executed());
    if (std::string why = o.refuse_receiver ? receiver_refusal(plan, d, o) : std::string{}; !why.empty())
        throw DistributedUnsupported("run_distributed: dcsp " + p.name + ": " + why);
    const DistributedLayout& L = plan.layout;
    DmmMachine m(d, plan.program, o);

    // Every engine's channel starts with every input's tiles.
    for (const dist::MeshOperand& op : p.operands) {
        if (op.io == "out" || op.io == "temp") continue;
        const auto& values = inputs.operand(op.name);
        const std::uint32_t w = DistributedLayout::width(op.type);
        if (L.by_rows(op.name)) {   // P4's tables and indices: row by row
            const Dim cols = op.is_vector ? 1 : op.cols;
            for (Dim r = 0; r < op.rows; ++r) {
                const std::vector<float> row(values.values.begin() + std::ptrdiff_t(r * cols),
                                             values.values.begin() + std::ptrdiff_t((r + 1) * cols));
                for (std::uint32_t e = 0; e < d.dma.engines; ++e)
                    m.channel(e).preload(L.in_base.at(op.name) + std::uint64_t(r) * L.row_stride.at(op.name),
                                         DistributedLayout::bytes(row, w));
            }
            continue;
        }
        for (Dim ti = 0; ti < op.tile_grid_rows(); ++ti)
            for (Dim tj = 0; tj < op.tile_grid_cols(); ++tj) {
                const auto b = DistributedLayout::bytes(program::csp::extract_tile(values, ti, tj), w);
                const TileCoord t{op.name, ti, tj};
                for (std::uint32_t e = 0; e < d.dma.engines; ++e)
                    m.channel(e).preload(L.in_base.at(op.name) + L.index(op, t) * L.stride.at(op.name), b);
            }
    }

    // Every preload in its L3 slot (#1057), before the recorders attach: READY at time 0, written by no item, its last
    // read freeing the slot with no credit to return. Its bytes are what a DMA load would have left there: the tile's
    // elements, then zeros to the beat.
    for (const DistributedPlan::Preloaded& pl : plan.preloads) {
        const dist::MeshOperand& op = *p.operand(pl.tile.operand);
        std::vector<std::uint8_t> b = DistributedLayout::bytes(
            program::csp::extract_tile(inputs.operand(op.name), pl.tile.ti, pl.tile.tj), DistributedLayout::width(op.type));
        b.resize(pl.bytes, 0);
        m.node(static_cast<std::uint32_t>(pl.node)).l3().place(pl.slot, pl.key, std::move(b), pl.reads);
    }

    if (hooks && hooks->before) hooks->before(m);
    try {
        r.finished = m.sim().run_until_idle(limit);
        if (!r.finished) r.failure = "the run did not finish within " + std::to_string(limit) + " ps";
    } catch (const std::exception& e) {
        r.failure = e.what();
    }
    // How far it got, finished or not (#704: an unfinished run reported none).
    r.time = m.sim().now();
    r.kpu_cycles = m.kpu().cycle();
    for (std::uint32_t t = 0; t < plan.program.nodes.size(); ++t)
        if (const Combiner* c = m.node(t).combiner()) {
            DistributedRun::Receiver v{t, c->write_waits(), c->config().fifo_depth, {}};
            for (std::uint32_t j = 0; j < c->config().cols; ++j)
                v.fifo_max.push_back({c->fifo_max(j, 0), c->fifo_max(j, 1)});
            r.receivers.push_back(std::move(v));
        }
    if (hooks && hooks->after) hooks->after(m, plan, lb.executed());
    if (!r.failure.empty()) return r;

    // Every slot, L3 and L2, against L-B's.
    const auto name_of = [&](std::uint64_t key) {
        for (const auto& [n, k] : L.key)
            if (k == key) return n;
        return std::string("tile ") + std::to_string(key);
    };
    for (Dim t = 0; t < p.node_count(); ++t) {
        const L3Node& n = m.node(static_cast<std::uint32_t>(t));
        for (std::uint32_t s = 0; s < n.config().l3_slots; ++s) {
            const auto want = lb.slot(dist::SlotRef{dist::SlotRef::Pool::L3, t, s});
            const std::string where = "l3[" + std::to_string(t) + "]:" + std::to_string(s);
            if (!want) {
                if (n.l3().state(s) != MeshSlots::SlotState::Free)
                    r.mismatches.push_back(where + " holds a tile; L-B leaves it free");
                continue;
            }
            const auto k = L.key.find(want->first);
            if (k == L.key.end() || !n.l3().holds(s, k->second)) {
                r.mismatches.push_back(where + " should hold " + want->first);
                continue;
            }
            const TileCoord& tc = L.coord.at(want->first);
            const auto b = DistributedLayout::bytes(want->second, DistributedLayout::width(p.operand(tc.operand)->type));
            if (!std::equal(b.begin(), b.end(), n.l3().bytes(s).begin()))
                r.mismatches.push_back(where + ": " + want->first + "'s words differ from L-B's");
        }
        for (std::uint32_t s = 0; s < n.config().l2.slots; ++s) {
            const auto want = lb.slot(dist::SlotRef{dist::SlotRef::Pool::L2, t, s});
            const std::string where = "l2[" + std::to_string(t) + "]:" + std::to_string(s);
            const L2& l2 = n.l2();
            if (!want) {
                if (l2.live(s)) r.mismatches.push_back(where + " holds " + name_of(l2.tile(s).ti) + "; L-B leaves it free");
                continue;
            }
            const auto k = L.key.find(want->first);
            if (!l2.live(s) || k == L.key.end() || l2.tile(s).ti != k->second) {
                r.mismatches.push_back(where + " should hold " + want->first);
                continue;
            }
            // A lane a row: the slot's row m holds the tile's row m, or (a B) its column m.
            const TileCoord& tc = L.coord.at(want->first);
            const dist::MeshOperand& op = *p.operand(tc.operand);
            const auto sh = DistributedLayout::shape(op, tc);
            const std::uint32_t w = DistributedLayout::width(op.type);
            const auto b = DistributedLayout::bytes(want->second, w);
            const auto bc = L.l2_columns.find({t, s});
            const bool by_column = bc != L.l2_columns.end() && bc->second;
            const Dim lanes = by_column ? sh.cols : sh.rows, along = by_column ? sh.rows : sh.cols;
            // A lane wider than the row is over N consecutive rows (#941): element e in row lane·N + e·w / row, at its
            // offset in it. A lane cut into vectors of D (the array's) has its vector v in row v·D + lane.
            const std::uint32_t rb = n.config().l2.row_bytes;
            const auto dd = L.l2_depth.find({t, s});
            const std::uint32_t D = dd != L.l2_depth.end() ? dd->second : 0;
            const bool cut = L2Action::dense_vectors(static_cast<std::uint32_t>(along), D) > 1;
            const std::uint32_t N = cut ? 1 : L2Action::lane_rows_of(static_cast<std::uint32_t>(along), w, rb);
            for (Dim lane = 0; lane < lanes; ++lane) {
                bool same = true;
                std::vector<std::uint8_t> got;
                std::uint32_t got_row = std::numeric_limits<std::uint32_t>::max();
                for (Dim e = 0; e < along && same; ++e) {
                    const std::size_t off = cut ? std::size_t(e % D) * w : std::size_t(e) * w;
                    const auto row = static_cast<std::uint32_t>(cut ? (e / D) * D + lane : lane * N + (N > 1 ? off / rb : 0));
                    if (row != got_row) {
                        got = l2.bank_row(l2.bank(s, row), l2.index(s, row));
                        got_row = row;
                    }
                    const std::size_t at = (by_column ? std::size_t(e) * sh.cols + lane : std::size_t(lane) * sh.cols + e) * w;
                    same = std::equal(b.begin() + at, b.begin() + at + w, got.begin() + (N > 1 ? off % rb : off));
                }
                if (!same) {
                    r.mismatches.push_back(where + ": " + want->first + "'s lane " + std::to_string(lane) + " differs from L-B's");
                    break;
                }
            }
        }
        // Every L1 lane, through the backdoor (#962, step 6a): the vector L-B leaves in it, word for word in the lane
        // the machine's stream holds, and no lane held that L-B leaves empty.
        const Streamer* st = n.streamer();
        if (!st) continue;
        program::csp::backdoor::Log log;
        for (const auto side : {dist::SlotRef::Station::A, dist::SlotRef::Station::B}) {
            const L1LaneBuffers& lanes = side == dist::SlotRef::Station::A ? st->a_lanes() : st->b_lanes();
            for (std::uint32_t m = 0; m < lanes.lanes(); ++m) {
                const dist::SlotRef ref{dist::SlotRef::Pool::L1, t, m, side};
                const auto want = program::csp::backdoor::l1(lb.values(), ref, log);
                const auto got = lanes.backdoor_vector(m);
                if (want || got) {   // the lanes either holds: the rest are empty at both
                    r.backdoor.push_back(log.uses.back());
                    r.backdoor.push_back("L-CA: read " + ref.to_string() + ": " +
                                         (got ? std::to_string(got->size()) + " elements" : std::string("empty")));
                }
                const std::string where = ref.to_string();
                if (!want) {
                    if (got) r.mismatches.push_back(where + " holds a vector; L-B leaves it empty");
                    continue;
                }
                if (!got) {
                    r.mismatches.push_back(where + " should hold " + want->name);
                    continue;
                }
                const std::uint32_t w = DistributedLayout::width(p.operand(want->tile.operand)->type);
                const auto b = DistributedLayout::bytes(want->value, w);
                std::vector<std::uint8_t> g;
                for (const std::uint32_t e : *got)
                    for (std::uint32_t k = 0; k < w; ++k) g.push_back(static_cast<std::uint8_t>(e >> (8 * k)));
                if (g != b) r.mismatches.push_back(where + ": " + want->name + "'s words differ from L-B's");
            }
        }
    }
    // Every stored tile, in its engine's channel, against L-B's DRAM.
    for (std::size_t ai = 0; ai < p.actions.size(); ++ai) {
        const dist::MeshAction& a = p.actions[ai];
        if (a.kind != dist::MeshAction::Kind::Store) continue;
        if (!a.rows.empty()) {   // a scatter: each of its rows, at the table row its index names, against L-B's
            const dist::MeshOperand& op = *p.operand(a.tile.operand);
            const dist::MeshOperand& t = *p.operand(a.rows);
            const auto& want_t = lb.result().operand(t.name);
            const auto& index = inputs.operand(a.index);
            const std::uint32_t w = DistributedLayout::width(t.type);
            const Dim r0 = a.tile.ti * op.tile_rows, c0 = a.tile.tj * op.tile_cols;
            const auto sh = DistributedLayout::shape(op, a.tile);
            for (Dim k = 0; k < sh.rows; ++k) {
                const Dim row = static_cast<Dim>(index.value(r0 + k, 0));   // the int32, decoded
                const std::vector<float> v(want_t.values.begin() + std::ptrdiff_t(row * t.cols + c0),
                                           want_t.values.begin() + std::ptrdiff_t(row * t.cols + c0 + sh.cols));
                const auto want = DistributedLayout::bytes(v, w);
                const auto got = m.channel(plan.store_engine[ai])
                                     .peek(L.store_base(t) + std::uint64_t(row) * L.row_stride.at(t.name) + std::uint64_t(c0) * w,
                                           want.size());
                if (got != want)
                    r.mismatches.push_back("DRAM: " + t.name + "'s row " + std::to_string(row) + ", scattered from " +
                                           a.tile.to_string() + "'s row " + std::to_string(k) + ", differs from L-B's");
            }
            continue;
        }
        const dist::MeshOperand& op = *p.operand(a.tile.operand);
        const auto want = DistributedLayout::bytes(
            program::csp::extract_tile(lb.result().operand(op.name), a.tile.ti, a.tile.tj),
            DistributedLayout::width(op.type));
        const auto got = m.channel(plan.store_engine[ai]).peek(L.store_base(op) + L.index(op, a.tile) * L.stride.at(op.name),
                                                           want.size());
        if (got != want) r.mismatches.push_back("DRAM: stored " + a.tile.to_string() + " differs from L-B's");
    }
    r.ok = r.mismatches.empty();
    if (!r.ok) r.failure = r.mismatches.front();
    return r;
}

}  // namespace sw::kpu::cycle
