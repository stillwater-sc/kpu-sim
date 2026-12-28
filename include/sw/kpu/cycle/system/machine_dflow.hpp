#pragma once
// ============================================================================
// include/sw/kpu/cycle/system/machine_dflow.hpp
// A DMM machine's run as a .dflow version 8 record of the mesh program it ran (docs/plans/dflow-v7-level2.md,
// step 2): the program's actions in L-B's executed order as the steps, and the machine's transactions
// (machine_transactions.hpp) as the events, each joined to the step it carries out, on lanes named by the
// run's structure record blocks, in picoseconds.
//
// THE JOIN. The planner makes each component's work from the program's actions in their process's order,
// so an event joins to the first step not yet joined of its kind, at its place, of its tile:
//   DMA_LOAD    a load of its tile, by a DMA process          DMA_STORE   its engine's next store
//   MESH_PUSH   a push of its tile, by its node's mover on its side, to its neighbour
//   BLOCK_MOVE  a feed of its tile at its node, by its mover   WRITEBACK   a drain of its tile at its node
//   STREAM, VECTOR, RESULT   its node's c-th Streamer command's step, for its command c: one command a call or a stream
//                            (#962), in order; a getrf is the panel unit's, and makes none
// THE L1 STATIONS (#962). A stream's command is the stream's step (a STREAM, L2 -> L1). A pass's is the call's: its
// STREAM starts the held lanes, L1 -> L1, through the array into its receiver. A call into a receiver and its collect
// are one command (lower_l1_stations), and its RESULT is the Combiner's write: the collect's step, a DRAIN L1 -> L2 on
// the Combiner's process, not the call's.
// A push and the receive that lands it are one MESH event, the push's start to the receive's end (one
// data step, E2), paired by its flow (the tile, and the node and slot it lands in), from node * 2^32 +
// slot to node * 2^32 + slot (dflow-v7-level2.md §2.2). A result is a COMBINE (a vector command's) or a DRAIN (the array's). A DMA Load's
// receive at its edge node is the DMA's; a Store's push to its engine is the engine's DMA.
//
// THE SLOTS (the one-format migration's M3d-1). An event's L3 and L2 addresses are its step's slots, node * 2^32 +
// slot, as a MESH's are: a load's landing slot, a feed's source and landing, a drain's, a call's result slot (its
// DRAIN or COMBINE). A store's DMA reads the slot its engine's push to it read from, and names the store's tile. A
// stream's and a vector command's operands are several slots, so they keep none. The occupancy view rebuilds each
// slot's holdings from them (placement is behavior, ADR 0004 §5).
//
// THE CAUSES (version 8; #1023 steps 3b and 3c; cycle/cause.hpp). Each transaction carries its identity and what opened
// its gates, as its component recorded them while it ran. An event's cause names the event of the same node and
// identity (a DMA engine's span, a send, a BlockMover's span, a Streamer command, a Combiner result): the node its
// reference names, or the waiter's when it names none. A Store's push to its engine makes no event (its engine's DMA is
// the Store's): a Store's data cause, which names it, is the push's own, the item that put the tile in the edge node's
// slot. A credit or order cause that names a push (its slot's last reader, or a send's previous item) has no edge: the
// engine can start its Store after the push has finished, so the Store's event is not the push's.
// A gate no item opened, or one whose item made no event (a panel unit's), has no edge. A gate is `last` when it opened
// in the clock its event started: it held the event until then. Nothing is inferred from tile identity or order.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/system/machine_transactions.hpp>
#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/distributed_record.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/record/dflow_mesh.hpp>

#include <algorithm>
#include <map>
#include <optional>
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

// Each node's Streamer commands' program steps (#836): node n's command c is its c-th call or stream (#962) the
// Streamer runs, in L-B's executed order, and a step is an action's place in that order (MeshRecordBuilder's steps).
// A collect makes no command of its own: it is its call's (lower_l1_stations). A getrf is the panel
// unit's (run_distributed.hpp): it makes a panel command, not a Streamer one, so it is not counted (CodeRabbit, #853). The join below gives a STREAM, VECTOR or
// RESULT event its step by it, and the aflow record's manifest names each command's step by it, so the PE-array view
// and the domain-flow debugger link to each other.
inline std::map<std::uint32_t, std::vector<std::uint64_t>> machine_command_steps(const program::csp::DistributedProgram& p,
                                                                                const std::vector<std::size_t>& executed) {
    std::map<std::size_t, std::uint32_t> node_of;   // a call -> the node of the process that runs it
    for (const auto& pr : p.processes)
        for (std::size_t ai : pr.actions) node_of[ai] = static_cast<std::uint32_t>(pr.id.node);
    std::map<std::uint32_t, std::vector<std::uint64_t>> out;
    for (std::size_t step = 0; step < executed.size(); ++step) {
        const std::size_t ai = executed[step];
        const auto& a = p.actions.at(ai);
        const bool command = a.kind == program::csp::MeshAction::Kind::Stream ||
                             (a.kind == program::csp::MeshAction::Kind::Call && a.op != "getrf");
        if (!command) continue;
        const auto n = node_of.find(ai);
        if (n != node_of.end()) out[n->second].push_back(step);
    }
    return out;
}

inline program::record::DflowMeshRecord machine_dflow(const program::csp::DistributedProgram& p,
                                                        const std::vector<std::size_t>& executed,
                                                        const DistributedPlan& plan,
                                                        const program::platform::DeviceSpecification& d,
                                                        DmmMachine& m, const std::string& producer,
                                                        const std::string& structure_digest = {}) {
    namespace dist = program::csp;
    using R = program::record::DflowMeshRecord;
    using A = dist::MeshAction;
    // The program, its operands and tiles, and the steps, as every level writes them (distributed_record.hpp).
    dist::MeshRecordBuilder b(p, executed, "L-CA", producer);
    R& r = b.record();
    r.structure_digest = structure_digest;
    m.sim().for_each_domain([&](const std::string& name, double period_ps, Cycle) { r.clocks.push_back({name, period_ps}); });
    r.end_ps = m.sim().now();
    const auto tile = [&](const program::TileCoord& t) { return b.tile(t); };
    std::map<std::uint64_t, std::string> key_name;   // the machine's tile tag -> the tile
    for (const auto& [name, key] : plan.layout.key) key_name[key] = name;
    const auto tile_of_key = [&](std::uint64_t key) -> std::uint32_t {
        const auto n = key_name.find(key);
        return n == key_name.end() ? R::kNone32 : tile(plan.layout.coord.at(n->second));
    };

    // The join: each event to the first step not yet joined that its kind, place and tile name.
    std::set<std::size_t> joined;
    const std::uint32_t per = d.memory.controllers ? static_cast<std::uint32_t>(d.dma.engines / *d.memory.controllers)
                                                   : static_cast<std::uint32_t>(d.dma.engines);
    const auto join = [&](auto&& matches) -> std::uint64_t {
        for (std::size_t ai : executed)
            if (!joined.count(ai) && matches(p.actions[ai], b.owner(ai).id)) {
                joined.insert(ai);
                return b.step_of(ai);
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
    const auto command_steps = machine_command_steps(p, executed);   // node -> its commands' steps
    // A call into a receiver -> its collect's step (#962): the Combiner's write of the call's result is the collect.
    std::map<std::uint64_t, std::uint64_t> collect_step;
    for (const auto& [call, collect] : lower_l1_stations(p).collect_of) {
        const auto c = std::find(executed.begin(), executed.end(), call), k = std::find(executed.begin(), executed.end(), collect);
        if (c != executed.end() && k != executed.end())
            collect_step[b.step_of(call)] = b.step_of(collect);
    }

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

    // The L3 slot each Store's tile was pushed to its engine from: the push sends on the channel the Store receives
    // from, so they pair by channel and tile, in executed order.
    std::map<std::pair<std::size_t, std::string>, std::vector<dist::SlotRef>> store_from;
    for (std::size_t ai : executed) {
        const A& a = p.actions[ai];
        if (a.kind == A::Kind::Push && !a.to && a.from)   // a push to a DMA engine
            store_from[{a.channel, a.tile.to_string()}].push_back(*a.from);
    }
    std::map<std::pair<std::size_t, std::string>, std::size_t> store_next;
    const auto addr = [](const dist::SlotRef& s) { return (std::uint64_t(s.node) << 32) + s.slot; };
    // The event just written, placed by its step's slots: `src` and `dst` when its layers are the slots' pools.
    const auto place = [&](std::uint64_t step) {
        R::Event& e = r.events.back();
        if (step == R::kNone64) return;
        const A& a = p.actions.at(executed.at(step));
        const auto put = [&](std::uint8_t lay, std::uint64_t& at, const std::optional<dist::SlotRef>& s) {
            if (!s || at != R::kNone64) return;
            if ((s->pool == dist::SlotRef::Pool::L3 && lay == layer("l3")) || (s->pool == dist::SlotRef::Pool::L2 && lay == layer("l2")))
                at = addr(*s);
        };
        put(e.src, e.src_addr, a.from);
        put(e.dst, e.dst_addr, a.to);
        if (a.kind == A::Kind::Store) {
            if (e.tile == R::kNone32) e.tile = tile(a.tile);
            const auto k = std::make_pair(a.channel, a.tile.to_string());
            const auto f = store_from.find(k);
            std::size_t& i = store_next[k];
            if (f != store_from.end() && i < f->second.size()) put(e.src, e.src_addr, f->second[i++]);
        }
    };

    const std::vector<MachineTransaction> tx = machine_transactions(m, plan.program);
    const std::vector<Picoseconds> hop_end = mesh_hop_ends(tx);
    // Each transaction's event (none: it made no event), the event of each identity, and the push of each identity that
    // made none (a Store's push to its engine).
    using Key = std::tuple<std::uint32_t, std::uint8_t, std::uint32_t, std::uint32_t>;
    const auto key = [](const EventRef& ref, std::optional<std::uint32_t> here) -> std::optional<Key> {
        const std::uint32_t n = ref.node != EventRef::kHere ? ref.node : here ? *here : EventRef::kHere;
        if (!ref || n == EventRef::kHere) return std::nullopt;
        return Key{n, static_cast<std::uint8_t>(ref.unit), ref.port, ref.index};
    };
    std::vector<std::uint64_t> event_of(tx.size(), R::kNone64);
    std::map<Key, std::uint64_t> by_ref;
    std::map<Key, std::size_t> pushes;
    for (std::size_t ti = 0; ti < tx.size(); ++ti) {
        const MachineTransaction& t = tx[ti];
        const std::size_t made = r.events.size();   // the event this transaction makes, if its kind makes one
        if (t.kind == "DMA_LOAD") {
            const std::uint64_t s = join([&](const A& a, const dist::ProcessId& id) {
                return a.kind == A::Kind::Load && engine_of(id) == *t.engine && key_of(a.tile) == *t.tile;
            });
            event("DMA", t, s, "dram", "l3", 0, t.to);
            place(s);
        } else if (t.kind == "DMA_STORE") {
            const std::uint64_t s = join([&](const A& a, const dist::ProcessId& id) {
                return a.kind == A::Kind::Store && engine_of(id) == *t.engine;
            });
            event("DMA", t, s, "l3", "dram", 0, t.to);
            place(s);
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
            const std::uint64_t s = join([&](const A& a, const dist::ProcessId& id) {
                // A feed by its own mover (#680): two feeds of one tile can run in either order.
                return a.kind == (wb ? A::Kind::Drain : A::Kind::Feed) && id.node == *t.node && key_of(a.tile) == *t.tile &&
                       (wb || feed_port(id.role) == *t.mover);
            });
            event("BLOCK_MOVE", t, s, wb ? "l2" : "l3", wb ? "l3" : "l2", 1, t.to);
            place(s);
        } else if (t.kind == "STREAM" || t.kind == "VECTOR" || t.kind == "RESULT") {
            const auto at = command_steps.find(*t.node);
            const std::uint64_t s =
                at != command_steps.end() && *t.command < at->second.size() ? at->second[*t.command] : R::kNone64;
            const StreamerCommand& cmd = plan.program.nodes.at(*t.node).commands.at(*t.command);
            const bool vector = cmd.vector.has_value();
            const auto collected = collect_step.find(s);
            if (t.kind == "STREAM") event("STREAM", t, s, cmd.pass ? "l1" : "l2", "l1", 2, t.to);   // a pass: its lanes
            else if (t.kind == "VECTOR") event("VECTOR", t, s, "l2", "vec", 2, t.to);
            else if (collected != collect_step.end()) {   // the Combiner's write of a receiver's tile: the collect
                event("DRAIN", t, collected->second, "l1", "l2", 4, t.to);
                place(collected->second);   // the collect's L2 slot
            } else {
                event(vector ? "COMBINE" : "DRAIN", t, s, vector ? "vec" : "acc", "l2", 3, t.to);
                place(s);   // the call's result slot
            }
        }
        // DMA_FILL has no program action on a mesh; MESH_RECV is its push's MESH (or its Load's DMA);
        // STORE_PUSH is its engine's DMA.
        const auto k = key(t.ref, t.node);
        if (r.events.size() == made) {
            if (k && t.kind == "STORE_PUSH") pushes.emplace(*k, ti);
            continue;
        }
        event_of[ti] = made;
        if (k) by_ref.emplace(*k, made);   // an identity's first event is its own (the Combiner writes a command's result once)
    }
    // The causes: each event's gates, joined to the events that opened them.
    r.causes_recorded = true;
    // The event an item made, or (a data cause naming a Store's push) the event that filled the slot it pushed from.
    const auto opener = [&](const Cause& c, std::optional<std::uint32_t> here) -> std::optional<std::uint64_t> {
        const auto k = key(c.by, here);
        if (!k) return std::nullopt;
        if (const auto f = by_ref.find(*k); f != by_ref.end()) return f->second;
        const auto p = pushes.find(*k);
        if (p == pushes.end() || c.kind != CauseKind::Data) return std::nullopt;
        const MachineTransaction& push = tx[p->second];
        for (const Cause& d : push.causes)
            if (d.gate == Gate::Data && d.by)
                if (const auto f = by_ref.find(key(d.by, push.node).value_or(Key{})); f != by_ref.end()) return f->second;
        return std::nullopt;
    };
    for (std::size_t ti = 0; ti < tx.size(); ++ti) {
        const MachineTransaction& t = tx[ti];
        if (event_of[ti] == R::kNone64) continue;
        const R::Event& to = r.events[event_of[ti]];
        for (const Cause& c : t.causes) {
            const auto f = opener(c, t.node);
            if (!f || *f == event_of[ti]) continue;   // no item opened it, or its item made no event
            r.causes.push_back({*f, event_of[ti], static_cast<std::uint8_t>(c.kind), static_cast<std::uint8_t>(c.gate),
                                static_cast<std::uint8_t>(c.at == to.cycle ? 1 : 0), c.at});
        }
    }
    // The residencies (#1023 step 4b): each L3 and L2 slot's tiles, as the pools kept them (residency.hpp), their writer
    // and reader joined to their events as the causes' are. A reader that made no event (a Store's push to its engine)
    // is the DMA Store its push fed.
    r.residencies_recorded = true;
    std::map<Key, std::uint64_t> store_of;   // a Store push -> the DMA Store its data fed, the first in tx's order
    for (std::size_t ti = 0; ti < tx.size(); ++ti)
        if (tx[ti].kind == "DMA_STORE" && event_of[ti] != R::kNone64)
            for (const Cause& c : tx[ti].causes)
                if (c.kind == CauseKind::Data)
                    if (const auto k = key(c.by, tx[ti].node); k && pushes.count(*k)) store_of.emplace(*k, event_of[ti]);
    const auto event_by = [&](const EventRef& ref, std::uint32_t here) -> std::uint64_t {
        const auto k = key(ref, here);
        if (!k) return R::kNone64;
        if (const auto f = by_ref.find(*k); f != by_ref.end()) return f->second;
        if (const auto f = store_of.find(*k); f != store_of.end()) return f->second;
        return R::kNone64;
    };
    for (std::uint32_t n = 0; n < plan.program.nodes.size(); ++n) {
        const L3Node& node = m.node(n);
        const auto pool = [&](const Component& c, const std::vector<Residency>& log, const char* lay) {
            if (c.block().empty()) return;   // a machine built without a device names no blocks: no station to name
            const Domain& d = c.domain();
            for (const Residency& x : log) {
                R::Residency y;
                y.lane = lane(c.block());
                y.slot = x.slot;
                y.tile = tile_of_key(x.tile);
                y.layer = layer(lay);
                y.arrive = d.edge(x.arrived);
                if (x.ready) y.ready = d.edge(*x.ready);
                if (x.released) y.release = d.edge(*x.released);
                y.writer = event_by(x.writer, n);
                y.reader = event_by(x.reader, n);
                r.residencies.push_back(y);
            }
        };
        pool(node.l3(), node.l3().residencies(), "l3");
        pool(node.l2(), node.l2().residencies(), "l2");
    }
    // The run ends with its last cycle: the edge after it, which can be past the last edge taken.
    for (const R::Event& e : r.events) r.end_ps = std::max<std::uint64_t>(r.end_ps, e.end);
    return r;
}

}  // namespace sw::kpu::cycle
