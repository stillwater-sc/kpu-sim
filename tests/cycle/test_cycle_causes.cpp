// ============================================================================
// tests/cycle/test_cycle_causes.cpp
// What opened each gate, as the components record it (#1023, step 3a of
// docs/plans/station-view-and-dependency-flows.md; cause.hpp): every Streamer command's and BlockMover item's gates,
// each with the item that opened it. A cause is checked against the item it names, never against a guess from tile
// identity or order: a STREAM's operand names a Move or a result write of that operand's tile, finished before the
// token arrived; a Move's credit names the consumer that released the slot; the gates that set an item's start open
// at its start.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <nlohmann/json.hpp>

#include <sw/kpu/cycle/residency.hpp>
#include <sw/kpu/cycle/system/machine_dflow.hpp>
#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/gen/distributed_elementwise.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <sstream>
#include <string>
#include <vector>

using namespace sw::kpu::cycle;
namespace dist = sw::kpu::program::csp;
namespace pf = sw::kpu::program::platform;

namespace {

struct Tally {
    std::size_t operands = 0;       // operand gates checked, each naming its writer
    std::size_t credits = 0;        // Move credits from a Release, checked
    std::size_t result_slots = 0;   // Streamer result-slot credits from a Release, checked
    std::size_t drains = 0;         // Writeback data gates, checked
    std::size_t merges = 0;         // merges' slot gates, naming their partial's writer
    std::size_t lanes = 0;          // passes' lane gates, each naming the stream whose vector the lane holds
    std::size_t read_ahead = 0;     // Moves read ahead (the second tile buffer), their credit after their start
};

// Every recorded cause on node `n`, against the item it names.
void check_node(const DmmMachine& m, const DmmProgram& prog, std::uint32_t n, Tally& tally) {
    const L3Node& node = m.node(n);
    std::map<std::uint32_t, const BlockMover*> port;
    for (const NodeMover mv : {NodeMover::A, NodeMover::B, NodeMover::X, NodeMover::C}) port[l2_port(mv)] = &node.mover(mv);
    const Streamer* st = node.streamer();
    REQUIRE(st != nullptr);
    const std::vector<StreamerCommand>& cmds = prog.nodes.at(n).commands;
    const auto& recs = st->records();

    // The item a cause names, as the start of its span and its tile, or none when it names nothing on this node.
    const auto mover_span = [&](const EventRef& r) -> const BlockMover::Span& {
        REQUIRE(r.unit == EventRef::Unit::Mover);
        REQUIRE(port.count(r.port));
        REQUIRE(r.index < port.at(r.port)->spans().size());
        return port.at(r.port)->spans()[r.index];
    };
    const auto started_at = [&](const EventRef& r) -> Picoseconds {
        if (r.unit == EventRef::Unit::Mover) return port.at(r.port)->domain().edge(mover_span(r).started);
        REQUIRE(r.unit == EventRef::Unit::Streamer);
        REQUIRE(r.index < recs.size());
        return st->domain().edge(recs[r.index].accepted);
    };
    // A consumer of L2 slot `slot`, whose release freed it: a Writeback of the slot, or a command that read it. Never
    // its writer: a Release waits for the tile's consumers, so the one done last opened the credit.
    const auto consumer_of = [&](const EventRef& by, std::uint32_t slot) {
        if (by.unit == EventRef::Unit::Mover) {
            const BlockMover::Span& s = mover_span(by);
            CHECK(s.kind == L2Action::Kind::Writeback);
            CHECK(prog.nodes.at(n).l2.at(s.ticket).slot == slot);
        } else {
            REQUIRE(by.unit == EventRef::Unit::Streamer);
            REQUIRE(by.index < cmds.size());
            const StreamerCommand& k = cmds[by.index];
            const auto reads = [&](const StreamerCommand::Operand& o) { return o.lanes > 0 && o.slot == slot; };
            CHECK((reads(k.a) || reads(k.b) || reads(k.init) || reads(k.halo2)));
        }
    };
    // A writer of `tile`: a Move of it, finished before `at`, or a command (before `before`) whose result it is.
    const auto writer_of = [&](const EventRef& by, const TileID& tile, Picoseconds at, std::uint32_t before) {
        if (by.unit == EventRef::Unit::Mover) {
            const BlockMover::Span& s = mover_span(by);
            CHECK(s.kind == L2Action::Kind::Move);
            CHECK(s.tile == tile);
            REQUIRE(s.completed);
            CHECK(port.at(by.port)->domain().edge(*s.completed) <= at);
        } else {
            REQUIRE(by.unit == EventRef::Unit::Combiner);
            REQUIRE(by.index < before);
            REQUIRE(cmds.at(by.index).result);
            CHECK(cmds.at(by.index).result->tile == tile);
        }
    };

    // Which credits came from a Release (CodeRabbit on #1028): a slot's credit is held at the start by its first
    // producer, for its first use only. Every other use of it, a Move's or a result's, waited for a Release, so its
    // cause must name the consumer; a cause that names none there is a lost cause, not a credit held from the start.
    const L2Program& l2 = prog.nodes.at(n).l2;
    std::map<std::uint32_t, Picoseconds> first_use;   // by L2 slot: the earliest credit taken
    const auto use = [&](std::uint32_t slot, Picoseconds t) {
        const auto [it, fresh] = first_use.emplace(slot, t);
        if (!fresh) it->second = std::min(it->second, t);
    };
    for (std::uint32_t c = 0; c < recs.size() && c < cmds.size(); ++c)
        if ((recs[c].completed || recs[c].accepted != 0) && cmds[c].result && !cmds[c].result->merge)
            use(cmds[c].result->slot, st->domain().edge(recs[c].accepted));
    for (const auto& [p, bm] : port)
        for (const BlockMover::Span& s : bm->spans())
            if (s.kind == L2Action::Kind::Move) use(l2.at(s.ticket).slot, bm->domain().edge(s.started));
    const auto released = [&](std::uint32_t slot, Picoseconds t, bool held_at_start) {
        return !(held_at_start && t == first_use.at(slot));
    };

    for (std::uint32_t c = 0; c < recs.size() && c < cmds.size(); ++c) {
        const Streamer::Record& r = recs[c];
        if (!r.completed && r.accepted == 0) continue;   // never fired
        const StreamerCommand& cmd = cmds[c];
        CAPTURE(n, c);
        REQUIRE(!r.causes.empty());
        Picoseconds latest = 0;
        for (const Cause& k : r.causes) latest = std::max(latest, k.at);
        CHECK(latest == st->domain().edge(r.accepted));   // it fired in the clock its last gate opened
        std::map<Gate, const Cause*> gate;
        std::vector<const Cause*> lane;   // a pass's: one a lane (step 5)
        for (const Cause& k : r.causes) {
            if (k.gate == Gate::Lane) lane.push_back(&k);
            else CHECK(gate.emplace(k.gate, &k).second);   // a gate once
            CHECK(k.at <= st->domain().edge(r.accepted));
        }
        // A pass names, for each of its lanes in order, the stream command whose vector the lane holds: an earlier
        // stream into that A lane, its read landed when the gate opened. No other command has a lane gate.
        if (cmd.pass) {
            REQUIRE(lane.size() == cmd.pass->lanes);
            for (std::uint32_t m2 = 0; m2 < cmd.pass->lanes; ++m2) {
                const Cause& k = *lane[m2];
                CHECK(k.kind == CauseKind::Data);
                REQUIRE(k.by.unit == EventRef::Unit::Streamer);
                REQUIRE(k.by.index < c);
                const StreamerCommand& s = cmds.at(k.by.index);
                REQUIRE(s.stream);
                CHECK(s.stream->side == 'A');
                CHECK(s.stream->lane == cmd.pass->first + m2);
                REQUIRE(recs.at(k.by.index).completed);
                CHECK(k.at == st->domain().edge(*recs.at(k.by.index).completed));
                ++tally.lanes;
            }
        } else {
            CHECK(lane.empty());
        }
        REQUIRE(gate.count(Gate::Order));
        CHECK(gate.at(Gate::Order)->kind == CauseKind::Order);
        CHECK(gate.at(Gate::Order)->by == (c > 0 ? EventRef{EventRef::Unit::Streamer, 0, c - 1} : EventRef{}));
        // Every operand it reads from L2 names the writer that made its slot READY with that operand's tile.
        const auto operand = [&](Gate g, const StreamerCommand::Operand& o) {
            if (o.lanes == 0 || cmd.pass) return;
            REQUIRE(gate.count(g));
            const Cause& k = *gate.at(g);
            CHECK(k.kind == CauseKind::Data);
            REQUIRE(k.by);
            writer_of(k.by, o.tile, k.at, c);
            ++tally.operands;
        };
        operand(Gate::A, cmd.a);
        operand(Gate::B, cmd.b);
        operand(Gate::Init, cmd.init);
        operand(Gate::Halo, cmd.halo2);
        if (cmd.result && cmd.result->merge) {   // a merge's slot gate is its staged partial: the partial's writer
            REQUIRE(gate.count(Gate::Slot));
            const Cause& k = *gate.at(Gate::Slot);
            CHECK(k.kind == CauseKind::Data);
            REQUIRE(k.by);
            writer_of(k.by, cmd.result->tile, k.at, c);
            ++tally.merges;
        } else if (cmd.result) {
            REQUIRE(gate.count(Gate::Slot));
            const Cause& k = *gate.at(Gate::Slot);
            CHECK(k.kind == CauseKind::Credit);
            const std::uint32_t slot = cmd.result->slot;
            if (released(slot, st->domain().edge(r.accepted), streamer_holds_at_start(l2, slot))) {
                REQUIRE(k.by);   // freed by a Release: the consumer done last
                CHECK(started_at(k.by) <= k.at);
                consumer_of(k.by, slot);
                ++tally.result_slots;
            } else {
                CHECK(!k.by);   // held from the start: no item opened it
            }
        }
    }

    for (const auto& [p, bm] : port) {
        const auto& spans = bm->spans();
        for (std::size_t i = 0; i < spans.size(); ++i) {
            const BlockMover::Span& s = spans[i];
            CAPTURE(n, p, i);
            std::map<Gate, const Cause*> gate;
            for (const Cause& k : s.causes) CHECK(gate.emplace(k.gate, &k).second);
            REQUIRE(gate.count(Gate::Order));
            CHECK(gate.at(Gate::Order)->by ==
                  (i > 0 ? EventRef{EventRef::Unit::Mover, p, static_cast<std::uint32_t>(i - 1)} : EventRef{}));
            // It started in the clock the later of its order and credit gates opened. A Move read ahead (the second tile
            // buffer, block_mover.hpp) starts at its order gate, with its L3 request, and its slot's credit, a gate of
            // its L2 writes, comes by its end.
            const Picoseconds start = bm->domain().edge(s.started);
            const bool ahead = s.kind == L2Action::Kind::Move && gate.count(Gate::Credit) && gate.at(Gate::Credit)->at > start;
            if (ahead) {
                CHECK(gate.at(Gate::Order)->at == start);
                REQUIRE(s.completed);
                CHECK(gate.at(Gate::Credit)->at <= bm->domain().edge(*s.completed));
                ++tally.read_ahead;
            } else {
                Picoseconds latest = gate.at(Gate::Order)->at;
                if (gate.count(Gate::Credit)) latest = std::max(latest, gate.at(Gate::Credit)->at);
                CHECK(latest == start);
            }
            if (s.kind == L2Action::Kind::Move) {
                REQUIRE(gate.count(Gate::Credit));
                const Cause& k = *gate.at(Gate::Credit);
                CHECK(k.kind == CauseKind::Credit);
                const std::uint32_t slot = l2.at(s.ticket).slot;
                if (released(slot, std::max(start, k.at), mover_holds_at_start(l2, slot, p))) {
                    REQUIRE(k.by);   // freed by a Release: its consumer done last started before the credit came
                    CHECK(started_at(k.by) <= k.at);
                    consumer_of(k.by, slot);
                    ++tally.credits;
                } else {
                    CHECK(!k.by);   // held from the start
                }
            } else {
                // A Writeback drains the tile its slot holds: its first row names that tile's writer.
                REQUIRE(gate.count(Gate::Data));
                const Cause& k = *gate.at(Gate::Data);
                CHECK(k.kind == CauseKind::Data);
                REQUIRE(k.by);
                writer_of(k.by, s.tile, k.at, static_cast<std::uint32_t>(cmds.size()));
                CHECK(k.at >= bm->domain().edge(s.started));
                ++tally.drains;
            }
        }
    }
}

std::string text_of(const std::string& path) {
    std::ifstream in(path);
    REQUIRE(in);
    std::ostringstream o;
    o << in.rdbuf();
    return o.str();
}

// `deck`: a deployment under tests/program/deploy, its file name.
// The run's .dflow v8 record (steps 3b, 3c): every cause the components recorded is an edge, none lost and none
// invented, and a STREAM's or VECTOR's operand edge leads to the event that wrote that operand's tile. Step 3c: the
// chains reach DRAM. Every command that reads L2 has a chain of data edges back to a DMA Load, through the Move that
// fed it and the hops that carried its tile; every DMA Store has a data edge (the item that put its tile in the edge
// node's slot); and a Load into a slot used before waits for that slot's credit, from the slot's last reader.
sw::kpu::program::record::DflowMeshRecord check_record(const dist::DistributedProgram& p,
                                                       const std::vector<std::size_t>& executed, const DistributedPlan& plan,
                                                       const pf::DeviceSpecification& d, DmmMachine& m, bool commands = true) {
    namespace rec = sw::kpu::program::record;
    const rec::DflowMeshRecord r = machine_dflow(p, executed, plan, d, m, "kpu-sim test");
    REQUIRE(r.causes_recorded);
    // The components' causes that name an item, of the transactions that make events (a receive is its send's MESH or
    // its Load's DMA, a Store's push its engine's DMA; a mesh program has no Fill). A data cause naming a Store's push
    // is that push's own data cause, when it has one; a credit or order cause naming one has no edge.
    const std::vector<MachineTransaction> tx = machine_transactions(m, plan.program);
    using Key = std::tuple<std::uint32_t, std::uint8_t, std::uint32_t, std::uint32_t>;
    const auto key = [](const EventRef& e, std::optional<std::uint32_t> here) {
        return Key{e.node != EventRef::kHere ? e.node : here.value_or(EventRef::kHere), static_cast<std::uint8_t>(e.unit),
                   e.port, e.index};
    };
    std::map<Key, const MachineTransaction*> push_of;
    for (const MachineTransaction& t : tx)
        if (t.kind == "STORE_PUSH") push_of[key(t.ref, t.node)] = &t;
    std::size_t named = 0;
    for (const MachineTransaction& t : tx) {
        if (t.kind == "STORE_PUSH" || t.kind == "MESH_RECV" || t.kind == "DMA_FILL") continue;
        for (const Cause& c : t.causes) {
            if (!c.by) continue;
            const auto push = push_of.find(key(c.by, t.node));
            if (push == push_of.end()) ++named;
            else if (c.kind == CauseKind::Data)
                named += std::any_of(push->second->causes.begin(), push->second->causes.end(),
                                      [](const Cause& d) { return d.gate == Gate::Data && d.by; }) ? 1 : 0;
        }
    }
    CHECK(r.causes.size() == named);
    const auto& kinds = rec::dflow7_event_kinds();
    const auto kind = [&](std::uint64_t e) { return kinds.at(r.events.at(e).kind); };
    const auto& layers = rec::dflow7_layers();
    const auto layer = [&](std::uint8_t l) { return l < layers.size() ? std::string(layers[l]) : std::string("-"); };
    // Each event's data edges in, and its credit edges in.
    std::vector<std::vector<std::uint64_t>> data_in(r.events.size());
    std::vector<std::size_t> credits_in(r.events.size(), 0);
    std::vector<std::vector<std::uint64_t>> credit_from(r.events.size());   // each event's credit openers
    for (const auto& c : r.causes) {
        const std::string k = rec::dflow8_cause_kinds().at(c.kind);
        if (k == "data") data_in[c.to].push_back(c.from);
        else if (k == "credit") {
            ++credits_in[c.to];
            credit_from[c.to].push_back(c.from);
        }
    }
    // From a command that reads L2, back along data edges, to a DMA Load (dram -> l3).
    const auto reaches_dram = [&](std::uint64_t e) {
        std::vector<std::uint64_t> todo{e};
        std::set<std::uint64_t> seen;
        while (!todo.empty()) {
            const std::uint64_t x = todo.back();
            todo.pop_back();
            if (!seen.insert(x).second) continue;
            if (kind(x) == "DMA" && layer(r.events[x].src) == "dram") return true;
            for (const std::uint64_t f : data_in[x]) todo.push_back(f);
        }
        return false;
    };
    std::size_t chains = 0, moves = 0, stores = 0, reloads = 0, reload_credits = 0, reload_moves = 0;
    std::set<std::uint64_t> used_slots;   // the L3 slots a DMA Load filled before
    for (std::uint64_t e = 0; e < r.events.size(); ++e) {
        const auto& ev = r.events[e];
        if ((kind(e) == "STREAM" || kind(e) == "VECTOR") && layer(ev.src) == "l2") {
            ++chains;
            CHECK(reaches_dram(e));
        }
        // Each feed Move on its own (CodeRabbit on #1030: one operand's intact chain must not hide another's loss): its
        // data edge, from the event that landed in the L3 slot it reads, and a chain of its own back to a DMA Load.
        if (kind(e) == "BLOCK_MOVE" && layer(ev.src) == "l3") {
            ++moves;
            REQUIRE(data_in[e].size() == 1);
            if (ev.src_addr != rec::DflowMeshRecord::kNone64) CHECK(r.events[data_in[e][0]].dst_addr == ev.src_addr);
            CHECK(reaches_dram(e));
        }
        if (kind(e) == "DMA" && layer(ev.dst) == "dram") {
            ++stores;
            CHECK(data_in[e].size() == 1);
        }
        if (kind(e) == "DMA" && layer(ev.src) == "dram") {
            if (!used_slots.insert(ev.dst_addr).second) {   // its credit came back from the slot's last reader
                ++reloads;
                CHECK(credits_in[e] <= 1);
                reload_credits += credits_in[e];
                // From the slot's last reader: a Move out of that L3 slot (one read ahead names itself, not the Move
                // writing L2 while it reads).
                for (const std::uint64_t f : credit_from[e])
                    if (kind(f) == "BLOCK_MOVE") {
                        CHECK(layer(r.events[f].src) == "l3");
                        if (r.events[f].src_addr != rec::DflowMeshRecord::kNone64) CHECK(r.events[f].src_addr == ev.dst_addr);
                        ++reload_moves;
                    }
            }
        }
    }
    CHECK((chains > 0) == commands);
    CHECK(moves > 0);
    // Every Store the program ran is a DMA event with its data edge (the ladder's first rungs store nothing).
    std::size_t program_stores = 0;
    for (const std::size_t ai : executed) program_stores += p.actions.at(ai).kind == dist::MeshAction::Kind::Store ? 1 : 0;
    CHECK(stores == program_stores);
    CHECK(reload_credits == reloads);   // no Load's slot was last read by a Store's push, on these programs
    UNSCOPED_INFO("chains " << chains << ", stores " << stores << ", reloads " << reloads << ", of them after a Move "
                            << reload_moves);
    std::size_t streams = 0;
    for (const auto& c : r.causes) {
        const auto& to = r.events.at(c.to);
        CHECK(r.events.at(c.from).cycle <= c.at);
        CHECK(c.at <= to.end);
        CHECK((c.last == 1) == (c.at == to.cycle));
        if ((kind(c.to) == "STREAM" || kind(c.to) == "VECTOR") && rec::dflow8_gates().at(c.gate) == "a" &&
            to.src == 2) {   // a command reading L2
            ++streams;
            CHECK(rec::dflow8_cause_kinds().at(c.kind) == "data");
            const std::string k = kind(c.from);
            CHECK((k == "BLOCK_MOVE" || k == "DRAIN" || k == "COMBINE"));
            CHECK(r.events.at(c.from).tile == to.tile);   // a command's tile is its A operand's
        }
    }
    CHECK((streams > 0) == commands);
    return r;
}

Tally run_and_check(const dist::DistributedProgram& p, const std::string& deck) {
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/" + deck);
    const pf::DeviceSpecification& d = s.device(0);
    dist::DistributedBehavioral lb;
    lb.run(p, dist::distributed_inputs(p, 1));
    const DistributedPlan plan = plan_distributed(p, d, lb.executed());
    DmmMachine m(d, plan.program, {});
    REQUIRE(m.sim().run_until_idle(100'000'000));
    Tally t;
    for (std::uint32_t n = 0; n < plan.program.nodes.size(); ++n)
        if (m.node(n).streamer()) check_node(m, plan.program, n, t);
    check_record(p, lb.executed(), plan, d, m);
    return t;
}

}  // namespace

TEST_CASE("Causes: every gate names the item that opened it (#1023)", "[cycle][dmm][causes]") {
    const std::string deck = GENERATE(std::string("kpu_dmm_1x1"), std::string("kpu_dmm_2x2"));
    const std::string which = GENERATE(std::string("gemm"), std::string("add"));
    CAPTURE(deck, which);
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/" + deck + ".json");
    // Each node runs several tiles, so it reuses its L2 slots and its Moves wait for Releases: a gemm whose K is two
    // tiles, and an add of four tiles a node on 2x2.
    const dist::DistributedProgram p = which == "gemm" ? dist::gen::generate_distributed_gemm({32, 32, 32, 16}, s.device(0))
                                                       : dist::gen::generate_distributed_add({64, 64, 16}, s.device(0));
    const Tally t = run_and_check(p, deck + ".json");
    // Not vacuous: operands, drains and credits from a Release were all checked.
    CHECK(t.operands > 0);
    CHECK(t.drains > 0);
    CHECK(t.credits > 0);   // each counted on its own: neither kind of Release can stand in for the other
    if (which == "add") CHECK(t.result_slots > 0);   // its result slots are reused, each freed by its Writeback
    // On 1x1, K's two tiles: each C tile's second call merges into its first, in L2 (2x2 reduces each in the array).
    if (which == "gemm" && deck == "kpu_dmm_1x1") CHECK(t.merges > 0);
    // On 1x1 the gemm's Moves reuse slots, so a Move read ahead can wait for its credit after it starts.
    if (which == "gemm" && deck == "kpu_dmm_1x1") CHECK(t.read_ahead > 0);
}

TEST_CASE("Causes: the movement ladder's streams, passes and collects name their operands' writers (#1023)",
          "[cycle][dmm][causes][ladder]") {
    // The rungs with the L1 stations (#962): a stream's operand from L2, a pass's held lanes (each naming the stream
    // whose vector it holds, step 5), and a collect's result write, drained by a Writeback that names it.
    const std::string rung =
        GENERATE(std::string("m6_stream"), std::string("m6_stream_pass"), std::string("m7_pass_collect"),
                 std::string("m7a_collect"), std::string("m7b_collect_relu"));
    CAPTURE(rung);
    const std::string dir = std::string(KPU_SOURCE_DIR) + "/tests/program/ladder/";
    const nlohmann::json e = nlohmann::json::parse(text_of(dir + rung + ".expect.json"));
    const dist::DistributedProgram p = dist::lang::parse_distributed(text_of(dir + rung + ".dcsp"));
    const Tally t = run_and_check(p, e.at("deck").get<std::string>());
    CHECK(t.operands > 0);
    const bool passes = rung == "m6_stream_pass" || rung == "m7_pass_collect";
    CHECK(t.lanes == (rung == "m6_stream_pass" ? 1u : rung == "m7_pass_collect" ? 2u : 0u));
    CHECK(passes == (t.lanes > 0));
}

TEST_CASE("Causes: the record's lists name cause.hpp's kinds and gates, in their order (#1023)", "[cycle][causes]") {
    namespace rec = sw::kpu::program::record;
    const std::vector<std::pair<Gate, const char*>> gates = {
        {Gate::Order, "order"}, {Gate::Interval, "interval"}, {Gate::A, "a"},          {Gate::B, "b"},
        {Gate::Init, "init"},   {Gate::Halo, "halo"},         {Gate::Slot, "slot"},    {Gate::Drain, "drain"},
        {Gate::Buffer, "buffer"}, {Gate::Credit, "credit"},   {Gate::Data, "data"},    {Gate::Lane, "lane"}};
    REQUIRE(rec::dflow8_gates().size() == gates.size());
    for (const auto& [g, name] : gates) CHECK(rec::dflow8_gates().at(static_cast<std::size_t>(g)) == name);
    CHECK(rec::dflow8_cause_kinds().at(static_cast<std::size_t>(CauseKind::Data)) == "data");
    CHECK(rec::dflow8_cause_kinds().at(static_cast<std::size_t>(CauseKind::Credit)) == "credit");
    CHECK(rec::dflow8_cause_kinds().at(static_cast<std::size_t>(CauseKind::Order)) == "order");
    CHECK(rec::dflow8_cause_kinds().size() == 3);
}

namespace {
// One node: X and its pivot P from DRAM, X fed into L2 in P's row order (test_cycle_run_distributed.cpp's, LU's laswp).
// The pivot is loaded after X, into a slot of its own, and the Move reads it first.
const char* kPermutedFeed = R"(csp 2
program permuted machine mesh(1x1) {
  tensor X[16,16] fp32 tile 16x16 in;
  vector P[16] int32 tile 16 in;
  tensor Y[16,16] fp32 tile 16x16 out;
  channel in0 : dma[0, 0] -> l3[0] slots 0, 1;
  channel fx : bm.x[0] -> l2[0] slots 0;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 1;
  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    load P[0] to l3[0]:1 reads 1 via in0;
    store Y[0,0] via st;
  }
  process bm.x[0] { feed X[0,0] from l3[0]:0 to l2[0]:0 permute P[0] from l3[0]:1 as Y[0,0] reads 1 via fx; }
  process bm.c[0] { drain Y[0,0] from l2[0]:0 to l3[0]:2 reads 1 via dc; }
  process bm.N[0] { push Y[0,0] from l3[0]:2 to dma[0, 0] via st; }
}
)";
}  // namespace

TEST_CASE("Causes: a permuted Move's data gate is its tile's producer, not its pivot's (#1023, CodeRabbit on #1030)",
          "[cycle][dmm][causes]") {
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1.json");
    const pf::DeviceSpecification& d = s.device(0);
    const dist::DistributedProgram p = dist::lang::parse_distributed(kPermutedFeed);
    sw::kpu::program::TileProgram in = dist::distributed_inputs(p, 3);
    for (Dim r = 0; r < 16; ++r) in.operand("P").set_value(r, 0, double(r));   // the identity: every row its own
    bool checked = false;
    DistributedHooks hooks;
    hooks.after = [&](DmmMachine& m, const DistributedPlan& plan, const std::vector<std::size_t>& executed) {
        // A feed, a drain and a store: no Streamer commands. The record leaves a permuted Move's L3 source unplaced, so
        // its data edge is checked here: it names X's Load, into slot 0, not P's, into slot 1, which the Move reads first.
        namespace rec = sw::kpu::program::record;
        const rec::DflowMeshRecord rr = check_record(p, executed, plan, d, m, false);
        const auto& kinds = rec::dflow7_event_kinds();
        std::size_t moves = 0;
        for (const auto& c : rr.causes) {
            const auto& to = rr.events[c.to];
            if (kinds.at(to.kind) != "BLOCK_MOVE" || to.src != 1 || rec::dflow8_gates().at(c.gate) != "data") continue;
            ++moves;
            CHECK(kinds.at(rr.events[c.from].kind) == "DMA");
            CHECK(rr.events[c.from].dst_addr == 0);   // node 0, slot 0: X's
        }
        CHECK(moves == 1);
        checked = true;
    };
    const DistributedRun r = run_distributed(p, d, in, DmmOptions{}, 10'000'000'000, &hooks);
    CHECK(r.ok);
    CHECK(checked);
}

TEST_CASE("Residency log: a slot holds one tile at a time, opened, made ready and released (#1023 step 4b)",
          "[cycle][causes]") {
    ResidencyLog log;
    const EventRef writer{EventRef::Unit::Mover, 0, 3}, reader{EventRef::Unit::Streamer, 0, 1};
    const EventRef merger{EventRef::Unit::Mover, 1, 4};
    log.open(2, 7, 10);
    log.ready(2, 12, merger);   // a merge's first writer: READY again at the second, by it
    log.ready(2, 14, writer);
    log.close(2, 20, reader);
    log.open(2, 8, 20);   // freed at 20, it takes its next tile at 20
    log.open(0, 9, 21);   // another slot, at once
    REQUIRE(log.all().size() == 3);   // the second READY continues the residency: no new one
    const Residency& a = log.all()[0];
    CHECK((a.slot == 2 && a.tile == 7 && a.arrived == 10 && a.ready == Cycle{14} && a.released == Cycle{20}));
    CHECK((a.writer == writer && a.reader == reader));
    CHECK((!log.all()[1].ready && !log.all()[1].released));   // held: never READY, never freed
    // A slot opened while it holds a tile, or made ready or released while it holds none, is a fault.
    CHECK_THROWS_WITH(log.open(2, 9, 30), Catch::Matchers::ContainsSubstring("slot 2 opened while it holds a tile"));
    CHECK_THROWS_WITH(log.ready(5, 30, writer), Catch::Matchers::ContainsSubstring("slot 5 made ready holding no tile"));
    log.close(0, 40, {});
    CHECK_THROWS_WITH(log.close(0, 41, {}), Catch::Matchers::ContainsSubstring("slot 0 released holding no tile"));
    log.clear();
    CHECK(log.all().empty());
    log.open(2, 9, 0);   // cleared: every slot free
}
