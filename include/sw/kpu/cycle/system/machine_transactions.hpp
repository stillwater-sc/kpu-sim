#pragma once
// ============================================================================
// include/sw/kpu/cycle/system/machine_transactions.hpp
// A DMM machine's transactions at L-CA (docs/plans/debug-server-hierarchy-views.md §3.3, step 3b-1):
// every work item a component ran, as a span on the block that ran it, with its tile.
//
// It reads the components' own records after the run (no sink, so no cost while it runs):
//   DMA engine    DMA_LOAD, DMA_STORE, DMA_FILL   its spans, each its program's action; a Load's tile
//                                                  from its flow
//   send mover    MESH_PUSH (to a neighbour's slot), STORE_PUSH (to a DMA engine)   its sends
//   receive port  MESH_RECV                      each tile it received, first beat to last
//   BlockMover    BLOCK_MOVE (L3 -> L2), WRITEBACK (L2 -> L3)   its L2 program's actions
//   Streamer      STREAM (to the array), VECTOR (to the L1 vector buffer)   its commands
//   Combiner      RESULT                         a command's result tile, first row to last
// Each carries its identity and what opened its gates (cause.hpp, #1023): a DMA engine's span (on the periphery), a
// send, a BlockMover's span, a Streamer command and a Combiner result as their components recorded them, a result's
// cause its command (the Combiner writes the command's results: its own count of them is the command's). A receive has
// none: its tile is its send's, or its Load's. machine_dflow.hpp joins them to events.
// A tile is its key (run_distributed.hpp keeps it in an L2 TileID's ti). A span is [from, to) in picoseconds: from its first cycle's edge to the edge after its last. One
// left open by a run that did not finish ends at the run's last edge.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/system/dmm_machine.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sw::kpu::cycle {

struct MachineTransaction {
    std::string block;                  // the structure record's block that ran it
    std::string kind;                   // DMA_LOAD, MESH_PUSH, ... (above)
    std::optional<std::uint64_t> tile;  // the tile it moved or made (a DMA Store's: not named; none)
    std::optional<std::uint32_t> node;  // the mesh node it ran at, when it ran at one
    Picoseconds from = 0, to = 0;
    // What a join to the program needs (dflow_mesh_from_run): a DMA's engine; a send's side, and its
    // neighbour (none: to an engine); a Streamer's or Combiner's command.
    std::optional<std::uint32_t> engine, side, to_node, command;
    // Its flow (#680): a block mover's L2 port (l2_port: a feed's 0..2, the drain's 3); a send's source
    // slot, and the slot it lands in (none: to an engine); a receive's slot.
    std::optional<std::uint32_t> mover, from_slot, to_slot;
    // Its identity (none: a receive, or a unit that records no causes), and its gates' causes.
    EventRef ref{};
    std::vector<Cause> causes;
};

inline std::vector<MachineTransaction> machine_transactions(DmmMachine& m, const DmmProgram& p) {
    std::vector<MachineTransaction> out;
    const Picoseconds end = m.sim().now();
    const auto span = [&](const Component& x, Cycle started, std::optional<Cycle> completed) {
        const Domain& d = x.domain();
        return std::pair<Picoseconds, Picoseconds>{d.edge(started), completed ? d.edge(*completed + 1) : end};
    };
    const auto add = [&](const Component& x, std::string kind, std::optional<std::uint64_t> tile,
                         std::optional<std::uint32_t> node, Cycle started, std::optional<Cycle> completed) -> MachineTransaction& {
        const auto [from, to] = span(x, started, completed);
        MachineTransaction t;
        t.block = x.block();
        t.kind = std::move(kind);
        t.tile = tile;
        t.node = node;
        t.from = from;
        t.to = to;
        out.push_back(std::move(t));
        return out.back();
    };
    for (std::uint32_t e = 0; e < p.engines.size(); ++e) {
        const DmaEngine& dma = m.engine(e);
        const DmmProgram::Engine& eng = p.engines[e];
        std::vector<std::size_t> load_of(eng.program.size(), 0);   // a Load's action -> its place among the Loads
        for (std::size_t i = 0, k = 0; i < eng.program.size(); ++i)
            if (eng.program[i].kind == L3Action::Kind::Load) load_of[i] = k++;
        for (const DmaEngine::Span& s : dma.spans()) {
            const L3Action& a = eng.program.at(s.ticket);
            const bool load = a.kind == L3Action::Kind::Load;
            const std::optional<std::uint64_t> tile =
                load ? std::optional<std::uint64_t>(eng.flow.loads.at(load_of[s.ticket]).tile) : std::nullopt;
            MachineTransaction& t = add(dma, load ? "DMA_LOAD" : a.kind == L3Action::Kind::Store ? "DMA_STORE" : "DMA_FILL",
                                        tile, load ? std::optional<std::uint32_t>(eng.flow.node) : std::nullopt, s.started,
                                        s.completed);
            t.engine = e;
            t.ref = {EventRef::Unit::Dma, e, static_cast<std::uint32_t>(&s - dma.spans().data()), EventRef::kPeriphery};
            t.causes = s.causes;
        }
    }
    for (std::uint32_t n = 0; n < p.nodes.size(); ++n) {
        const L3Node& node = m.node(n);
        for (std::uint32_t side = 0; side < kSends; ++side) {
            if (!node.config().sides[side]) continue;
            const SendMover& tx = node.tx(side);
            for (std::size_t i = 0; i < tx.spans().size(); ++i) {
                const SendMover::Span& s = tx.spans()[i];
                const SendMover::Send& send = tx.program().at(s.send);
                MachineTransaction& t = add(tx, send.to_engine ? "STORE_PUSH" : "MESH_PUSH", send.tile, n, s.started, s.completed);
                t.side = side;
                t.ref = tx.self(i);
                t.causes = s.causes;
                t.from_slot = send.from_slot;
                if (!send.to_engine) {
                    t.to_node = send.to_node;
                    t.to_slot = send.to_slot;
                }
            }
            for (const ReceivePort::Span& s : node.rx(side).spans())
                add(node.rx(side), "MESH_RECV", s.tile, n, s.started, s.completed).to_slot = s.slot;
        }
        for (const NodeMover mv : {NodeMover::A, NodeMover::B, NodeMover::X, NodeMover::C}) {
            const auto& spans = node.mover(mv).spans();
            for (std::size_t i = 0; i < spans.size(); ++i) {
                const BlockMover::Span& s = spans[i];
                MachineTransaction& t = add(node.mover(mv), s.kind == L2Action::Kind::Writeback ? "WRITEBACK" : "BLOCK_MOVE",
                                            std::uint64_t(s.tile.ti), n, s.started, s.completed);
                t.mover = l2_port(mv);
                t.ref = {EventRef::Unit::Mover, l2_port(mv), static_cast<std::uint32_t>(i)};
                t.causes = s.causes;
            }
        }
        const NodeProgram& np = p.nodes[n];
        if (const Streamer* st = node.streamer())
            for (std::size_t c = 0; c < st->records().size() && c < np.commands.size(); ++c) {
                const auto& r = st->records()[c];
                if (!r.completed && r.accepted == 0) continue;   // never fired
                MachineTransaction& t = add(*st, np.commands[c].vector ? "VECTOR" : "STREAM",
                                            std::uint64_t(np.commands[c].a.tile.ti), n, r.accepted, r.completed);
                t.command = static_cast<std::uint32_t>(c);
                t.ref = {EventRef::Unit::Streamer, 0, static_cast<std::uint32_t>(c)};
                t.causes = r.causes;
            }
        if (const Combiner* cb = node.combiner())
            for (const Combiner::Record& r : cb->records()) {
                if (r.rows.empty() || r.command >= np.commands.size() || !np.commands[r.command].result) continue;
                MachineTransaction& t =
                    add(*cb, "RESULT", std::uint64_t(np.commands[r.command].result->tile.ti), n, r.rows.front(), r.result);
                t.command = r.command;
                t.ref = {EventRef::Unit::Combiner, 0, static_cast<std::uint32_t>(r.command)};
                // Its data gate: the command whose results it writes, from its first row (its start).
                t.causes.push_back({CauseKind::Data, Gate::Data, {EventRef::Unit::Streamer, 0, static_cast<std::uint32_t>(r.command)},
                                    t.from});
            }
    }
    return out;
}

}  // namespace sw::kpu::cycle
