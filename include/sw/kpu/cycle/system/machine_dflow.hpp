#pragma once
// ============================================================================
// include/sw/kpu/cycle/system/machine_dflow.hpp
// A DMM machine's run as a .dflow version 7 record of its level-2 program (docs/plans/dflow-v7-level2.md,
// step 2): the program's actions in L-B's executed order as the steps, and the machine's transactions
// (machine_transactions.hpp) as the events, each joined to the step it carries out, on lanes named by the
// run's structure record blocks, in picoseconds.
//
// THE JOIN. The planner makes each component's work from the program's actions in their process's order,
// so an event joins to the first step not yet joined of its kind, at its place, of its tile:
//   DMA_LOAD    a load of its tile, by a DMA process          DMA_STORE   its engine's next store
//   MESH_PUSH   a push of its tile, by its node's mover on its side, to its neighbour
//   BLOCK_MOVE  a feed of its tile at its node, by its mover   WRITEBACK   a drain of its tile at its node
//   STREAM, VECTOR, RESULT   its node's c-th call, for its command c (one command a call, in order)
// A push and the receive that lands it are one MESH event, the push's start to the receive's end (one
// data step, E2), paired by its flow (the tile, and the node and slot it lands in), from node * 2^32 +
// slot to node * 2^32 + slot (dflow-v7-level2.md §2.2). A result is a COMBINE (a vector command's) or a DRAIN (the array's). A DMA Load's
// receive at its edge node is the DMA's; a Store's push to its engine is the engine's DMA.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/system/machine_transactions.hpp>
#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/record/dflow_level2.hpp>

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace sw::kpu::cycle {

// Each MESH_PUSH's hop end: the end of the receive that lands it, paired by its flow (the tile, and the
// node and slot it lands in), the earliest receive not yet paired that starts no earlier than the push.
// Two pushes of one tile into one node land in different slots, and the bank waits can reorder their
// receives against the pushes' starts (#680). Indexed as `tx`; a push that no receive lands keeps its own end.
inline std::vector<Picoseconds> mesh_hop_ends(const std::vector<MachineTransaction>& tx) {
    std::map<std::tuple<std::uint64_t, std::uint32_t, std::uint32_t>, std::vector<const MachineTransaction*>> recv;
    for (const auto& t : tx)
        if (t.kind == "MESH_RECV") recv[{*t.tile, *t.node, *t.to_slot}].push_back(&t);
    for (auto& [k, v] : recv)
        std::sort(v.begin(), v.end(), [](auto* a, auto* b) { return a->from < b->from; });
    std::vector<Picoseconds> end(tx.size(), 0);
    for (std::size_t i = 0; i < tx.size(); ++i) {
        const MachineTransaction& t = tx[i];
        end[i] = t.to;
        if (t.kind != "MESH_PUSH") continue;
        auto& landed = recv[{*t.tile, *t.to_node, *t.to_slot}];
        for (auto it = landed.begin(); it != landed.end(); ++it)
            if ((*it)->from >= t.from) {
                end[i] = std::max(end[i], (*it)->to);
                landed.erase(it);
                break;
            }
    }
    return end;
}

inline program::record::DflowLevel2Record machine_dflow(const program::csp::DistributedProgram& p,
                                                        const std::vector<std::size_t>& executed,
                                                        const DistributedPlan& plan,
                                                        const program::platform::DeviceSpecification& d,
                                                        DmmMachine& m, const std::string& producer,
                                                        const std::string& structure_digest = {}) {
    namespace dist = program::csp;
    using R = program::record::DflowLevel2Record;
    using A = dist::Action2;
    R r;
    r.level = "L-CA";
    r.producer = producer;
    r.run_id = p.name;
    r.program_name = p.name;
    r.program_text = dist::lang::print_distributed(p);
    // Each action's line in THAT text, the record's own (a generated program's actions name none, and a
    // parsed one's name its source file's lines): the printed text, parsed again, lists each process's
    // actions in the process's order, so an action is found by its process and its place in it.
    std::map<std::size_t, std::uint32_t> line_of;
    {
        const dist::DistributedProgram printed = dist::lang::parse_distributed(r.program_text);
        for (std::size_t i = 0; i < p.processes.size() && i < printed.processes.size(); ++i)
            for (std::size_t j = 0; j < p.processes[i].actions.size() && j < printed.processes[i].actions.size(); ++j)
                line_of[p.processes[i].actions[j]] = static_cast<std::uint32_t>(printed.actions[printed.processes[i].actions[j]].line);
    }
    r.structure_digest = structure_digest;
    m.sim().for_each_domain([&](const std::string& name, double period_ps, Cycle) { r.clocks.push_back({name, period_ps}); });
    r.end_ps = m.sim().now();

    // Operands and tiles, interned by name.
    std::map<std::string, std::uint32_t> op_at, tile_at;
    for (const dist::Operand2& o : p.operands) {
        op_at[o.name] = static_cast<std::uint32_t>(r.operands.size());
        r.operands.push_back({o.name, o.type, o.io, static_cast<std::uint32_t>(o.rows), static_cast<std::uint32_t>(o.cols),
                              static_cast<std::uint32_t>(o.tile_rows), static_cast<std::uint32_t>(o.tile_cols)});
    }
    const auto tile = [&](const program::TileCoord& t) {
        const auto [it, fresh] = tile_at.emplace(t.to_string(), static_cast<std::uint32_t>(r.tiles.size()));
        if (fresh) r.tiles.push_back({op_at.at(t.operand), static_cast<std::uint32_t>(t.ti), static_cast<std::uint32_t>(t.tj)});
        return it->second;
    };
    std::map<std::uint64_t, std::string> key_name;   // the machine's tile tag -> the tile
    for (const auto& [name, key] : plan.layout.key) key_name[key] = name;
    const auto tile_of_key = [&](std::uint64_t key) -> std::uint32_t {
        const auto n = key_name.find(key);
        return n == key_name.end() ? R::kNone32 : tile(plan.layout.coord.at(n->second));
    };

    // The steps: the program's actions in L-B's executed order, each with its process.
    std::map<std::size_t, const dist::Process2*> owner;
    for (const dist::Process2& pr : p.processes)
        for (std::size_t ai : pr.actions) owner[ai] = &pr;
    std::map<std::size_t, std::uint64_t> step_of;   // action -> step
    const auto proc_of = [](A::Kind k) -> std::uint8_t {
        return k == A::Kind::Load || k == A::Kind::Store ? 0 : k == A::Kind::Call ? 3 : 1;   // dma, bm, cf
    };
    for (std::size_t ai : executed) {
        const A& a = p.actions.at(ai);
        step_of[ai] = r.steps.size();
        const dist::ProcessId& id = owner.at(ai)->id;
        r.steps.push_back({static_cast<std::uint8_t>(a.kind), proc_of(a.kind), static_cast<std::uint32_t>(id.node),
                           a.tile.operand.empty() ? R::kNone32 : tile(a.tile), line_of.count(ai) ? line_of.at(ai) : 0u});
    }

    // The join: each event to the first step not yet joined that its kind, place and tile name.
    std::set<std::size_t> joined;
    const std::uint32_t per = d.memory.controllers ? static_cast<std::uint32_t>(d.dma.engines / *d.memory.controllers)
                                                   : static_cast<std::uint32_t>(d.dma.engines);
    const auto join = [&](auto&& matches) -> std::uint64_t {
        for (std::size_t ai : executed)
            if (!joined.count(ai) && matches(p.actions[ai], owner.at(ai)->id)) {
                joined.insert(ai);
                return step_of.at(ai);
            }
        return R::kNone64;
    };
    const auto key_of = [&](const program::TileCoord& t) {
        const auto k = plan.layout.key.find(t.to_string());
        return k == plan.layout.key.end() ? ~std::uint64_t{0} : k->second;
    };
    const auto feed_port = [](dist::Role r) -> std::uint32_t {   // run_distributed.hpp's: a feed's mover's port
        return r == dist::Role::FeedA ? 0 : r == dist::Role::FeedB ? 1 : 2;
    };
    const auto engine_of = [&](const dist::ProcessId& id) { return static_cast<std::uint32_t>(id.mc * per + id.engine); };
    std::map<std::uint32_t, std::vector<std::size_t>> calls_at;   // node -> its calls, in executed order
    for (std::size_t ai : executed)
        if (p.actions[ai].kind == A::Kind::Call) calls_at[static_cast<std::uint32_t>(owner.at(ai)->id.node)].push_back(ai);

    std::map<std::string, std::uint32_t> lane_at;
    const auto lane = [&](const std::string& block) {
        const auto [it, fresh] = lane_at.emplace(block, static_cast<std::uint32_t>(r.lanes.size()));
        if (fresh) r.lanes.push_back({block});
        return it->second;
    };
    const auto layer = [](const char* l) {
        const auto& v = program::record::dflow7_layers();
        for (std::size_t i = 0; i < v.size(); ++i)
            if (v[i] == l) return static_cast<std::uint8_t>(i);
        throw std::logic_error(l);
    };
    const auto kind_of = [](const char* k) {
        const auto& v = program::record::dflow7_event_kinds();
        for (std::size_t i = 0; i < v.size(); ++i)
            if (v[i] == k) return static_cast<std::uint8_t>(i);
        throw std::logic_error(k);
    };
    const auto event = [&](const char* kind, const MachineTransaction& t, std::uint64_t action, const char* src,
                           const char* dst, std::uint8_t process, Picoseconds to) {
        R::Event e;
        e.kind = kind_of(kind);
        e.lane = lane(t.block);
        e.tile = t.tile ? tile_of_key(*t.tile) : R::kNone32;
        e.action = action;
        e.process = process;
        e.src = layer(src);
        e.dst = layer(dst);
        e.cycle = t.from;
        e.end = to;
        r.events.push_back(e);
    };

    const std::vector<MachineTransaction> tx = machine_transactions(m, plan.program);
    const std::vector<Picoseconds> hop_end = mesh_hop_ends(tx);
    for (std::size_t ti = 0; ti < tx.size(); ++ti) {
        const MachineTransaction& t = tx[ti];
        if (t.kind == "DMA_LOAD") {
            event("DMA", t, join([&](const A& a, const dist::ProcessId& id) {
                      return a.kind == A::Kind::Load && engine_of(id) == *t.engine && key_of(a.tile) == *t.tile;
                  }), "dram", "l3", 0, t.to);
        } else if (t.kind == "DMA_STORE") {
            event("DMA", t, join([&](const A& a, const dist::ProcessId& id) {
                      return a.kind == A::Kind::Store && engine_of(id) == *t.engine;
                  }), "l3", "dram", 0, t.to);
        } else if (t.kind == "MESH_PUSH") {
            const std::uint64_t s = join([&](const A& a, const dist::ProcessId& id) {
                return a.kind == A::Kind::Push && a.to && a.to->node == *t.to_node && id.node == *t.node &&
                       static_cast<std::uint32_t>(id.role) == *t.side && key_of(a.tile) == *t.tile;
            });
            event("MESH", t, s, "l3", "l3", 1, hop_end[ti]);   // to its receive's end, the hop's
            r.events.back().src_addr = (std::uint64_t(*t.node) << 32) + *t.from_slot;
            r.events.back().dst_addr = (std::uint64_t(*t.to_node) << 32) + *t.to_slot;
        } else if (t.kind == "BLOCK_MOVE" || t.kind == "WRITEBACK") {
            const bool wb = t.kind == "WRITEBACK";
            event("BLOCK_MOVE", t, join([&](const A& a, const dist::ProcessId& id) {
                      // A feed by its own mover (#680): two feeds of one tile can run in either order.
                      return a.kind == (wb ? A::Kind::Drain : A::Kind::Feed) && id.node == *t.node && key_of(a.tile) == *t.tile &&
                             (wb || feed_port(id.role) == *t.mover);
                  }), wb ? "l2" : "l3", wb ? "l3" : "l2", 1, t.to);
        } else if (t.kind == "STREAM" || t.kind == "VECTOR" || t.kind == "RESULT") {
            const auto& calls = calls_at[*t.node];
            const std::uint64_t s = *t.command < calls.size() ? step_of.at(calls[*t.command]) : R::kNone64;
            const bool vector = plan.program.nodes.at(*t.node).commands.at(*t.command).vector.has_value();
            if (t.kind == "STREAM") event("STREAM", t, s, "l2", "l1", 2, t.to);
            else if (t.kind == "VECTOR") event("VECTOR", t, s, "l2", "vec", 2, t.to);
            else event(vector ? "COMBINE" : "DRAIN", t, s, vector ? "vec" : "acc", "l2", 3, t.to);
        }
        // DMA_FILL has no program action at level 2; MESH_RECV is its push's MESH (or its Load's DMA);
        // STORE_PUSH is its engine's DMA.
    }
    // The run ends with its last cycle: the edge after it, which can be past the last edge taken.
    for (const R::Event& e : r.events) r.end_ps = std::max<std::uint64_t>(r.end_ps, e.end);
    return r;
}

}  // namespace sw::kpu::cycle
