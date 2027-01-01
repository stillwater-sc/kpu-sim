#pragma once
// ============================================================================
// include/sw/kpu/program/csp/distributed_check.hpp
// The distributed checker (#607; docs/plans/distributed-csp-programs.md §3.3, §4 step 4): a program
// bound to a mesh, against the machine it is written for, before any simulation.
//
//   D0 machine     the program's mesh is the deployment's (a dmm_mesh, rows x cols)
//   D1 resources   every process exists on the deployment (a node's movers, its compute tile, a
//                  controller's DMA engine); a mover or a DMA engine sends on at most one channel:
//                  one CSP per packet flow, so no flow waits behind another's credit
//   D2 one hop     a send mover reaches only the neighbour on its side, or, where it has none, a DMA
//                  engine through its edge port onto the periphery; a feed mover and the compute
//                  tile fill their own compute tile's L2, the drain mover its own L3; a DMA engine
//                  reaches the mesh only at an edge node. Edge to edge over the periphery is refused
//                  (it carries DMA flows only, decided 2026-11-27).
//   D3 credits     every channel is used: a channel nothing sends on holds credits no one returns
//   D4 placement   the slots fit the deployment (L3 slots per tile, the compute tile's L2 slots when
//                  declared); per slot, the reads its residencies declare are the reads the program
//                  makes, across every process, a call's operand counted once per mention; so are
//                  the merges; a held residency (reads 0) is its slot's last; every tile read from
//                  a slot is one some write placed there; and every read has one residency to take.
//                  A read names a tile (a call, only a slot), so:
//                    - a tile received twice into a slot is read by one process only, counting every
//                      process whose calls read the slot by slot alone (they take any residency, the
//                      writer's own calls included);
//                    - a slot that a call in another process than its writer reads by slot alone, and
//                      that another process also reads, receives one residency only.
//                  Otherwise the interleaving decides which residency each read takes, and the program
//                  may deadlock or compute another result, passing D5 or failing it by chance
//                  (docs/analysis/domain-flow-program-models/06-binding-lu.md §6.4). A slot has one
//                  writer, its channel's sender. With one reader, each read takes the residency that
//                  process's own order gives it. A writer's call reads the residency it last wrote,
//                  which it could write only once the one before was freed, unless another process can
//                  take that residency first: only a copy of the same tile lets a named read do that.
//
// D5 (liveness) and D6 (values) are L-B's: distributed_behavioral.hpp. Structure (names, roles,
// a channel's own slots) is validate_structure's, run first.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/program/csp/distributed.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>
#include <sw/kpu/program/platform/mesh_layout.hpp>

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace sw::kpu::program::csp {

struct DistributedViolation {
    std::string rule;                   // "D0" .. "D4"
    std::string message;
};

namespace detail {

inline std::optional<platform::Edge> send_edge(Role r) {
    switch (r) {
        case Role::SendN: return platform::Edge::N;
        case Role::SendE: return platform::Edge::E;
        case Role::SendS: return platform::Edge::S;
        case Role::SendW: return platform::Edge::W;
        default:          return std::nullopt;
    }
}

} // namespace detail

// Every violation, in rule order and then program order; empty when the program passes D0-D4.
inline std::vector<DistributedViolation> check_distributed(const DistributedProgram& p,
                                                           const platform::DeviceSpecification& d) {
    std::vector<DistributedViolation> out;
    const auto fail = [&](const char* rule, std::string m) { out.push_back({rule, std::move(m)}); };
    if (const std::string bad = validate_structure(p); !bad.empty()) {
        fail("D0", "the program's structure: " + bad);
        return out;
    }
    std::string why;
    const auto L = platform::MeshLayout::of(d, &why);
    if (!L) {
        fail("D0", "device \"" + d.name + "\" is not a mesh the program can run on: " + why);
        return out;
    }
    if (L->rows() != p.rows || L->cols() != p.cols) {
        fail("D0", "the program is written for a " + std::to_string(p.rows) + "x" + std::to_string(p.cols) + " mesh; device \"" +
                       d.name + "\" is " + std::to_string(L->rows()) + "x" + std::to_string(L->cols()));
        return out;
    }
    const Dim mcs = d.memory.controllers.value_or(1);
    const Dim per_mc = d.dma.engines / mcs;

    // ---- D1 resources
    std::map<std::string, std::vector<std::string>> sends;   // process -> the channels it sends on
    for (const MeshChannel& c : p.channels) sends[c.from.to_string()].push_back(c.name);
    const auto exists = [&](const ProcessId& id) {
        return id.role == Role::Dma ? id.mc < mcs && id.engine < per_mc : id.node < L->node_count();
    };
    for (const MeshProcess& pr : p.processes)
        if (!exists(pr.id))
            fail("D1", pr.id.to_string() + " does not exist on device \"" + d.name + "\" (" + std::to_string(mcs) +
                           " memory controller(s), " + std::to_string(per_mc) + " DMA engine(s) each)");
    for (const MeshChannel& c : p.channels) {
        if (!exists(c.from)) fail("D1", "channel " + c.name + ": its sender " + c.from.to_string() + " does not exist on the device");
        if (c.to == MeshChannel::To::Dma && (c.mc >= mcs || c.engine >= per_mc))
            fail("D1", "channel " + c.name + ": " + c.destination() + " does not exist on the device");
    }
    for (const auto& [proc, chans] : sends) {
        if ((proc.rfind("bm.", 0) != 0 && proc.rfind("dma[", 0) != 0) || chans.size() <= 1) continue;
        std::string list;
        for (const std::string& c : chans) list += (list.empty() ? "" : ", ") + c;
        fail("D1", proc + " sends on " + std::to_string(chans.size()) + " channels (" + list +
                       "): one CSP carries one flow, so neither waits behind the other's credit");
    }

    // ---- D2 one hop
    for (const MeshChannel& c : p.channels) {
        const std::string w = "channel " + c.name + " (" + c.from.to_string() + " -> " + c.destination() + ")";
        const Role r = c.from.role;
        const Dim t = c.from.node;
        if (const auto e = detail::send_edge(r)) {
            const auto nb = L->neighbour(t, *e);
            if (nb) {
                if (c.to != MeshChannel::To::L3 || c.node != *nb)
                    fail("D2", w + ": node " + std::to_string(t) + "'s " + platform::to_string(*e) + " link goes one hop, to l3[" +
                                   std::to_string(*nb) + "]");
            } else if (c.to != MeshChannel::To::Dma) {
                fail("D2", w + ": node " + std::to_string(t) + "'s " + platform::to_string(*e) +
                               " side is an edge port, onto the periphery, which carries DMA flows only");
            }
        } else if (is_feed(r) || r == Role::Compute || r == Role::Combiner) {
            if (c.to != MeshChannel::To::L2 || c.node != t)
                fail("D2", w + ": a " + std::string(role_name(r)) + " fills its own compute tile's L2, l2[" + std::to_string(t) + "]");
        } else if (r == Role::Streamer) {   // #962: it fills its own L1 lanes, whose credits are their own
            fail("D2", w + ": a Streamer fills its own compute tile's L1 lanes, l1[" + std::to_string(t) +
                           "].a:m and .b:m, which name no channel");
        } else if (r == Role::Drain) {
            if (c.to != MeshChannel::To::L3 || c.node != t)
                fail("D2", w + ": a drain fills its own node's L3, l3[" + std::to_string(t) + "]");
        } else {                                                  // a DMA engine
            if (c.to != MeshChannel::To::L3)
                fail("D2", w + ": a DMA engine pushes into an edge node's L3 over the periphery");
            else if (c.node < L->node_count()) {
                bool edge = false;
                for (platform::Edge e : {platform::Edge::N, platform::Edge::E, platform::Edge::S, platform::Edge::W})
                    edge |= L->edge_port(c.node, e).has_value();
                if (!edge)
                    fail("D2", w + ": node " + std::to_string(c.node) +
                                   " has no edge port; a DMA engine reaches the mesh only at an edge node");
            }
        }
    }

    // An epilogue's stages run where the device has them (M5-2c; the flat language's placement check): a gemm's on
    // the Combiner, a drain's on the BlockMover's vector unit. A unit the device does not declare is not checked,
    // as L-T1 times an undeclared unit by default; one it declares runs the operations it lists.
    for (const MeshProcess& pr : p.processes)
        for (std::size_t i : pr.actions) {
            const MeshAction& a = p.actions.at(i);
            if (a.epilogue.empty()) continue;
            const bool drain = a.kind == MeshAction::Kind::Drain;
            const auto& unit = drain ? d.movers.bm_vector : d.combiner;
            if (!unit) continue;
            for (const EpilogueStage& st : a.epilogue)
                if (std::find(unit->ops.begin(), unit->ops.end(), st.op) == unit->ops.end()) {
                    std::string runs;
                    for (const std::string& o : unit->ops) runs += (runs.empty() ? "" : ", ") + o;
                    fail("D2", pr.id.to_string() + " " + a.tile.to_string() + ": its epilogue's " + st.op + " runs on the " +
                                   (drain ? "BlockMover's vector unit" : "Combiner") + ", which on device \"" + d.name +
                                   "\" runs " + (runs.empty() ? "nothing" : runs) + ", not " + st.op);
                }
        }

    // ---- D3 credits
    // A channel is used by its sender's actions; a Store receives from its channel and does not count.
    std::set<std::size_t> used;
    std::map<std::size_t, std::size_t> delivered, stored;     // a channel into a DMA engine: pushes, stores
    for (const MeshProcess& pr : p.processes)                       // as executed: each process's own list
        for (std::size_t ai : pr.actions) {
            const MeshAction& a = p.actions[ai];
            if (a.channel == kNoChannel) continue;
            if (a.kind == MeshAction::Kind::Store) {
                ++stored[a.channel];
                continue;
            }
            used.insert(a.channel);
            if (!a.to) ++delivered[a.channel];
        }
    for (std::size_t i = 0; i < p.channels.size(); ++i) {
        const MeshChannel& c = p.channels[i];
        if (!used.count(i))
            fail("D3", "channel " + c.name + " is never used: its " + std::to_string(c.credit_count()) +
                           " credit(s) would be held by a flow that never sends");
        else if (c.to == MeshChannel::To::Dma && delivered[i] != stored[i])
            fail("D3", "channel " + c.name + " delivers " + std::to_string(delivered[i]) + " tile(s) to " + c.destination() +
                           ", which stores " + std::to_string(stored[i]) +
                           ": an unmatched store waits forever, an unmatched push holds a store-buffer credit");
    }

    // ---- D4 placement
    // Bounded when declared: capacity_tiles 0 is unbounded, and a declared capacity that gives a
    // tile no slot bounds it at zero (every slot is outside), not at "unbounded".
    // A dmm_mesh's cluster states each tile's slots (#635); otherwise the flat total, divided.
    const bool l3_bounded = d.cluster.has_value() || (d.l3.capacity_tiles != 0 && d.l3.tiles.has_value());
    const Dim l3_per_tile = d.cluster ? d.cluster->l3_tile.capacity_tiles
                                      : l3_bounded ? d.l3.capacity_tiles / *d.l3.tiles : 0;
    const bool l2_bounded = d.cluster.has_value() || d.systolic.has_value();
    const Dim l2_slots = d.cluster ? d.cluster->compute_tile.l2.slots : l2_bounded ? d.systolic->l2_slots : 0;
    for (const MeshChannel& c : p.channels) {
        if (c.to == MeshChannel::To::Dma) continue;
        const bool bounded = c.to == MeshChannel::To::L3 ? l3_bounded : l2_bounded;
        const Dim cap = c.to == MeshChannel::To::L3 ? l3_per_tile : l2_slots;
        if (!bounded) continue;                                   // undeclared: unbounded
        for (std::uint32_t s : c.slots)
            if (s >= cap)
                fail("D4", "channel " + c.name + ": slot " + std::to_string(s) + " of " + c.destination() + " is outside its " +
                               std::to_string(cap) + " slot(s)");
    }
    if (l3_bounded)   // a preloaded slot is one of its node's L3 slots too (#1057)
        for (const MeshPreload& pl : p.preloads)
            if (pl.to.slot >= l3_per_tile)
                fail("D4", "preload " + pl.tile.to_string() + ": slot " + pl.to.to_string() + " is outside its " +
                               std::to_string(l3_per_tile) + " slot(s)");
    // An L1 lane is one of the array's (#962): an A lane per row, a B lane per column, each one vector deep (R elements
    // for an A lane, C for a B lane: cycle/compute/l1_lanes.hpp), so a stream's vector is one L2 row. Unbounded when the
    // device does not declare its array.
    for (const MeshProcess& pr : p.processes)
        for (std::size_t ai : pr.actions) {
            const MeshAction& a = p.actions[ai];
            const std::string w = pr.id.to_string() + (a.line ? ", line " + std::to_string(a.line) : std::string());
            std::vector<SlotRef> lanes = a.args;
            if (a.to) lanes.push_back(*a.to);
            for (const SlotRef& l : lanes) {
                if (!l.is_lane()) continue;
                const std::optional<Dim>& side = l.station == SlotRef::Station::A ? d.fabric.pe_rows : d.fabric.pe_cols;
                if (side && l.slot >= *side)
                    fail("D4", w + ": lane " + l.to_string() + " is outside the array's " + std::to_string(*side) + " " +
                                   (l.station == SlotRef::Station::A ? "A lanes (one a row)" : "B lanes (one a column)"));
            }
            if (a.kind != MeshAction::Kind::Stream || !a.vector || !a.to || !a.to->is_lane()) continue;
            const MeshOperand* o = p.operand(a.tile.operand);
            const std::optional<Dim>& depth = a.to->station == SlotRef::Station::A ? d.fabric.pe_rows : d.fabric.pe_cols;
            if (!o || !depth) continue;
            const Dim r0 = a.tile.ti * o->tile_rows, c0 = a.tile.tj * o->tile_cols;
            const Dim tr = r0 < o->rows ? std::min(o->tile_rows, o->rows - r0) : 0;
            const Dim tc = o->is_vector ? 1 : c0 < o->cols ? std::min(o->tile_cols, o->cols - c0) : 0;
            const Dim n = a.vector->column ? tr : tc;   // a row's elements are the tile's columns, a column's its rows
            if (n > *depth)
                fail("D4", w + ": a stream of " + a.tile.to_string() + "'s " + (a.vector->column ? "column " : "row ") +
                               std::to_string(a.vector->index) + " moves " + std::to_string(n) + " elements into " +
                               a.to->to_string() + ", which holds one vector of " + std::to_string(*depth));
        }
    struct Demand {
        std::uint64_t declared = 0, made = 0, merges_declared = 0, merges_made = 0;
        bool held = false, written_after_held = false;
        std::set<std::string> placed, read;
        std::size_t writes = 0;
        std::map<std::string, std::size_t> copies;   // per tile: the residencies that place it here
        std::set<std::string> readers;               // the processes that read the slot
        std::map<std::string, std::set<std::string>> tile_readers;   // per tile: the processes that read it by name
        std::set<std::string> slot_only;             // the processes whose calls read it by its slot alone
        std::string writer;                          // its channel's sender
        // Per tile: how its writes lay it out in L2 (l2_program.hpp): by columns from bm.b (B, pre-arranged), by rows
        // from every other writer (#962: a stream reads one of those L2 rows, so it must name the vector it holds).
        std::map<std::string, std::set<bool>> by_columns;
        // An L1 station's residencies, one by one (#962): per tile, the reads its residencies declare and the reads that
        // name it; the tiles held to the end; the reads that name no tile (a pass reads its lanes by slot).
        std::map<std::string, std::uint64_t> declared_by_tile, made_by_tile;
        std::set<std::string> held_tiles;
        std::uint64_t made_unnamed = 0;
    };
    std::map<SlotRef, Demand> slots;
    std::vector<std::pair<std::string, std::size_t>> streams;   // every stream, by its process: its arrangement (below)
    // A preload is its slot's one write, before the program's first action (#1057): the harness's, not a process's.
    for (const MeshPreload& pl : p.preloads) {
        Demand& s = slots[pl.to];
        ++s.writes;
        s.placed.insert(pl.tile.to_string());
        ++s.copies[pl.tile.to_string()];
        s.writer = "preload";
        s.by_columns[pl.tile.to_string()].insert(false);
        if (pl.reads == 0) {
            s.held = true;
            s.held_tiles.insert(pl.tile.to_string());
        } else {
            s.declared += pl.reads;
            s.declared_by_tile[pl.tile.to_string()] += pl.reads;
        }
    }
    // Writes, in each writing process's own order (a slot has one writer: its channel's sender).
    for (const MeshProcess& pr : p.processes)
        for (std::size_t ai : pr.actions) {
            const MeshAction& a = p.actions[ai];
            const auto write = [&](const SlotRef& to, const TileCoord& tile, std::uint32_t reads, std::uint32_t merges) {
                Demand& s = slots[to];
                if (s.held) s.written_after_held = true;
                ++s.writes;
                s.placed.insert(tile.to_string());
                ++s.copies[tile.to_string()];
                s.writer = pr.id.to_string();
                s.by_columns[tile.to_string()].insert(pr.id.role == Role::FeedB);
                if (reads == 0) {
                    s.held = true;
                    s.held_tiles.insert(tile.to_string());
                } else {
                    s.declared += reads;
                    s.declared_by_tile[tile.to_string()] += reads;
                }
                s.merges_declared += merges;
            };
            if (a.to && a.opens()) write(*a.to, a.written(), a.reads, a.merges);
            if (a.to2 && a.tile2) write(*a.to2, *a.tile2, a.reads2, 0);   // a call's second result
            if (a.kind == MeshAction::Kind::Call && a.accumulate) ++slots[*a.to].merges_made;
            if (a.kind == MeshAction::Kind::Stream && a.from && a.vector) streams.emplace_back(pr.id.to_string(), ai);
            if (a.from) {
                Demand& s = slots[*a.from];
                ++s.made;
                ++s.made_by_tile[a.tile.to_string()];
                s.read.insert(a.tile.to_string());
                s.readers.insert(pr.id.to_string());
                s.tile_readers[a.tile.to_string()].insert(pr.id.to_string());
            }
            if (a.permute_from) {   // a permuted feed reads its pivot by name, as a feed reads its tile
                Demand& s = slots[*a.permute_from];
                ++s.made;
                s.read.insert(a.permute->to_string());
                s.readers.insert(pr.id.to_string());
                s.tile_readers[a.permute->to_string()].insert(pr.id.to_string());
            }
            for (std::size_t i = 0; i < a.args.size(); ++i) {
                Demand& s = slots[a.args[i]];
                ++s.made;
                s.readers.insert(pr.id.to_string());
                if (const TileCoord* t = a.arg_tile(i)) {   // named: a read by name, as a feed's
                    ++s.made_by_tile[t->to_string()];
                    s.read.insert(t->to_string());
                    s.tile_readers[t->to_string()].insert(pr.id.to_string());
                } else {
                    ++s.made_unnamed;
                    s.slot_only.insert(pr.id.to_string());
                }
            }
        }
    // A stream reads one L2 row: its tile's row where the BlockMover laid the tile out by rows, its column where by
    // columns (#962). A stream naming the other is the wrong row of L2.
    for (const auto& [proc, ai] : streams) {
        const MeshAction& a = p.actions[ai];
        const auto it = slots.find(*a.from);
        if (it == slots.end()) continue;
        const auto lay = it->second.by_columns.find(a.tile.to_string());
        if (lay == it->second.by_columns.end()) continue;   // nothing places it there: named below
        const bool col = a.vector->column;
        if (!lay->second.count(col))
            fail("D4", proc + (a.line ? ", line " + std::to_string(a.line) : std::string()) + ": a stream of " +
                           a.tile.to_string() + "'s " + (col ? "column " : "row ") + std::to_string(a.vector->index) +
                           " from " + a.from->to_string() + ", where its BlockMover lays it out by " +
                           (col ? "rows" : "columns") + ": an L2 row there holds the tile's " + (col ? "row" : "column") +
                           ", so the stream names `" + (col ? "row" : "col") + " " + std::to_string(a.vector->index) + "`");
    }
    for (const auto& [at, s] : slots) {
        const std::string w = "slot " + at.to_string();
        if (!s.writes && (s.made || s.merges_made)) {
            fail("D4", w + " is read but nothing writes it");
            continue;
        }
        if (s.written_after_held)
            fail("D4", w + ": a residency held to the end (reads 0) is followed by another write, which would wait forever");
        if (!s.held && s.made != s.declared)
            fail("D4", w + ": its residencies declare " + std::to_string(s.declared) + " read(s), and the program makes " +
                           std::to_string(s.made));
        // A held residency is the slot's last: the ones before it must have all their reads, or its
        // write never gets the credit (the held one may take any number of reads after them).
        // An L1 station streams its contents once (#962): one held to the end (reads 0) is the harness's, read only
        // through the backdoor, so no program action reads it after it opens.
        // Checked residency by residency (CodeRabbit on #964): totals over the station would let a read of the held
        // residency stand in for an earlier one's, which is then never read and never returns its credit.
        if (at.pool == SlotRef::Pool::L1 && s.held) {
            std::uint64_t named_short = 0;   // reads the residencies not held declare and no read names
            for (const auto& [t, d] : s.declared_by_tile) {
                const auto m = s.made_by_tile.find(t);
                const std::uint64_t made = m == s.made_by_tile.end() ? 0 : m->second;
                if (made > d)
                    fail("D4", w + ": " + t + " is read " + std::to_string(made) + " time(s) from it, and its residencies "
                                   "declare " + std::to_string(d));
                else named_short += d - made;
            }
            for (const std::string& t : s.held_tiles) {
                const auto m = s.made_by_tile.find(t);
                if (s.declared_by_tile.count(t))
                    fail("D4", w + ": " + t + " is placed there held to the end (reads 0) and again to be read, so a read "
                                   "cannot tell the residencies apart");
                else if (m != s.made_by_tile.end() && m->second > 0)
                    fail("D4", w + ": an L1 station held to the end (reads 0) is read only through the harness's "
                                   "backdoor, and the program reads " + t + " there " + std::to_string(m->second) + " time(s)");
            }
            if (s.made_unnamed > named_short)
                fail("D4", w + ": an L1 station held to the end (reads 0) is read only through the harness's backdoor, and "
                               "the program reads it " + std::to_string(s.made_unnamed - named_short) + " time(s) by slot");
        }
        if (s.held && s.made < s.declared)
            fail("D4", w + ": its residencies before the held one declare " + std::to_string(s.declared) +
                           " read(s), and the program makes " + std::to_string(s.made) + ", so the held write never gets its credit");
        if (s.merges_made != s.merges_declared)
            fail("D4", w + ": its results expect " + std::to_string(s.merges_declared) + " merge(s), and the program makes " +
                           std::to_string(s.merges_made));
        for (const std::string& t : s.read)
            if (!s.placed.count(t)) fail("D4", w + ": " + t + " is read from it, but no write places " + t + " there");
        const auto list = [](const std::set<std::string>& ps) {
            std::string who;
            for (const std::string& r : ps) who += (who.empty() ? "" : ", ") + r;
            return who;
        };
        for (const auto& [t, n] : s.copies) {
            if (n < 2) continue;
            // Its readers: by name, and every call that reads the slot by slot alone, which takes any residency.
            std::set<std::string> by = s.slot_only;
            if (const auto it = s.tile_readers.find(t); it != s.tile_readers.end()) by.insert(it->second.begin(), it->second.end());
            if (by.size() > 1)
                fail("D4", w + " receives " + t + " " + std::to_string(n) + " times, and " + std::to_string(by.size()) +
                               " processes read it (" + list(by) + "): which copy each read takes depends on the interleaving");
        }
        if (s.readers.size() > 1) {
            const std::string who = list(s.readers);
            const bool foreign = std::any_of(s.slot_only.begin(), s.slot_only.end(),
                                             [&](const std::string& r) { return r != s.writer; });
            if (foreign && s.writes > 1)
                fail("D4", w + " receives " + std::to_string(s.writes) + " residencies, is read by a call by its slot alone, and by " +
                               std::to_string(s.readers.size()) + " processes (" + who +
                               "): which residency the call takes depends on the interleaving");
        }
    }
    return out;
}

} // namespace sw::kpu::program::csp
