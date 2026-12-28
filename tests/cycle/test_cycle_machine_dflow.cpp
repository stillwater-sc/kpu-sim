// ============================================================================
// tests/cycle/test_cycle_machine_dflow.cpp
// A DMM machine's run as a .dflow version 7 record (docs/plans/dflow-v7-level2.md, step 2): every event
// joined to the step it carries out, of a kind that kind can, on a block of the run's structure record.
// Each run is written as a run directory (run.json naming structure.json, the .xue series with its state
// runs, and the .dflow record): the fixtures dflow_check.py checks (machine_dflow_check*, with
// --structure for E6) and the debug server's windowed API serves (debug-server-hierarchy-views.md step 4).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <sw/kpu/cycle/record/xue_recorder.hpp>
#include <sw/kpu/cycle/system/machine_dflow.hpp>
#include <sw/kpu/cycle/system/machine_run.hpp>
#include <sw/kpu/cycle/system/machine_structure.hpp>
#include <sw/kpu/program/csp/gen/distributed_elementwise.hpp>
#include <sw/kpu/program/csp/gen/distributed_gather.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>

using namespace sw::kpu::cycle;
namespace dist = sw::kpu::program::csp;
namespace pf = sw::kpu::program::platform;
namespace rec = sw::kpu::program::record;

namespace {

// The flow each event carries (#680): a MESH event's addresses are its push's (node, slot) at both ends,
// as node * 2^32 + slot, and a feed's BLOCK_MOVE runs on its process's own mover (bm.a on bm[4], bm.b
// on bm[5], bm.x on bm[6]: NodeMover's A, B, X).
void check_flow(const dist::DistributedProgram& p, const std::vector<std::size_t>& executed, const rec::DflowMeshRecord& r) {
    std::map<std::size_t, dist::ProcessId> owner;
    for (const dist::MeshProcess& pr : p.processes)
        for (std::size_t ai : pr.actions) owner[ai] = pr.id;
    const auto& kinds = rec::dflow7_event_kinds();
    std::size_t meshes = 0, feeds = 0;
    for (const auto& e : r.events) {
        if (e.action == rec::DflowMeshRecord::kNone64) continue;
        const std::size_t ai = executed.at(e.action);
        const dist::MeshAction& a = p.actions.at(ai);
        const std::string k = kinds.at(e.kind);
        CAPTURE(k, a.line, r.lanes.at(e.lane).block);
        if (k == "MESH" && a.to) {
            ++meshes;
            CHECK(e.src_addr == (std::uint64_t(a.from->node) << 32) + a.from->slot);
            CHECK(e.dst_addr == (std::uint64_t(a.to->node) << 32) + a.to->slot);
        } else if (k == "BLOCK_MOVE" && a.kind == dist::MeshAction::Kind::Feed) {
            ++feeds;
            const dist::Role role = owner.at(ai).role;
            const int port = role == dist::Role::FeedA ? 4 : role == dist::Role::FeedB ? 5 : 6;
            const std::string& block = r.lanes.at(e.lane).block;
            CHECK(block.substr(block.rfind('/')) == "/bm[" + std::to_string(port) + "]");
        }
    }
    CHECK(meshes + feeds > 0);
}

// A run as a run directory under the build tree, machine_run_<name>: the fixtures the checker and the
// debug server's tests read, written as kpu-run --run-dir writes a machine run (write_machine_records).
void write_run(const std::string& name, const MachineRecords& m) {
    const rec::DflowMeshRecord& r = m.dflow;
    const rec::XueRecord& xr = m.xue;
    const std::string dir = std::string(KPU_BINARY_DIR) + "/machine_run_" + name;
    std::filesystem::remove_all(dir);
    write_machine_records(m, dir);
    CHECK(m.lb_recorded);
    CHECK(std::filesystem::is_directory(dir + "/lb.dflow"));   // #714's review: the bundle the viewers read
    {
        std::ofstream(dir + "/run.json")
            << R"({"format": "kpu-run", "version": 1, "kind": "dmm", "status": "ok", "device": "kpu_dmm_2x2", )"
            << R"("started": "2026-11-30T00:00:00Z", "seconds": null, "build": null, "git": null, "program": ")" << name
            << R"(", "artifacts": {"structure": "structure.json", "xue": "xue", "dflow": "dflow", "lb_dflow": "lb.dflow"}})" << "\n";
    }   // closed before the reads below, and before a later run's remove_all (Windows)
    const rec::DflowMeshRecord b = rec::read_dflow_mesh(dir + "/dflow");
    CHECK(b.events.size() == r.events.size());
    CHECK(rec::read_xue(dir + "/xue").states.size() == xr.states.size());
}

}  // namespace

TEST_CASE("Machine dflow: every event joins its step, on a block of the run", "[cycle][dmm][dflow7]") {
    const std::string which = GENERATE(std::string("add"), std::string("gemm"), std::string("gather"));
    CAPTURE(which);
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_2x2.json");
    const pf::DeviceSpecification& d = s.device(0);
    const dist::DistributedProgram p = which == "add"    ? dist::gen::generate_distributed_add({32, 32, 16}, d)
                                       : which == "gemm" ? dist::gen::generate_distributed_gemm({32, 32, 32, 16}, d)
                                                         : dist::gen::generate_distributed_gather({32, 16, 64, 32, 16}, d);
    dist::DistributedBehavioral lb;
    lb.run(p, dist::distributed_inputs(p, 1));
    // The machine run, as kpu-run runs one (machine_run.hpp): the inputs loaded, every tile checked
    // against L-B's, and recorded with 1 ns bins and the state runs.
    MachineRunOptions mo;
    mo.producer = "kpu-sim test";
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1), mo);
    CAPTURE(mr.run.failure);
    REQUIRE(mr.run.ok);
    REQUIRE(mr.records.recorded);
    const rec::DflowMeshRecord& r = mr.records.dflow;
    const std::string& structure = mr.records.structure;

    REQUIRE(r.steps.size() == lb.executed().size());
    REQUIRE(!r.events.empty());
    // Every step's line is in the record's own program text, and is its action: the line's first word
    // is the step's kind (a generated program's actions name no line; the record numbers its text's).
    {
        std::vector<std::string> lines;
        std::istringstream in(r.program_text);
        for (std::string l; std::getline(in, l);) lines.push_back(l);
        for (const auto& st : r.steps) {
            REQUIRE(st.line >= 1);
            REQUIRE(st.line <= lines.size());
            std::istringstream words(lines[st.line - 1]);
            std::string verb;
            words >> verb;
            CHECK(verb == rec::dflow7_step_kinds().at(st.kind));
        }
    }
    std::set<std::string> blocks;
    for (const auto& b : pf::structure_blocks(structure)) blocks.insert(b.id);
    for (const auto& l : r.lanes) CHECK(blocks.count(l.block) == 1);
    // Every event joined, to a step it carries out.
    const auto& kinds = rec::dflow7_event_kinds();
    const auto& steps = rec::dflow7_step_kinds();
    std::map<std::string, std::set<std::string>> carries = {
        {"DMA", {"load", "store"}}, {"MESH", {"push"}}, {"BLOCK_MOVE", {"feed", "drain"}},
        {"STREAM", {"call"}},       {"VECTOR", {"call"}}, {"COMBINE", {"call"}}, {"DRAIN", {"call"}}};
    std::map<std::string, std::size_t> n;
    for (const auto& e : r.events) {
        const std::string k = kinds.at(e.kind);
        CAPTURE(k, r.lanes.at(e.lane).block);
        ++n[k];
        REQUIRE(e.action != rec::DflowMeshRecord::kNone64);
        CHECK(carries.at(k).count(steps.at(r.steps.at(e.action).kind)) == 1);
        CHECK(e.cycle <= e.end);
        CHECK(e.end <= r.end_ps);
    }
    // One event a step the machine carries out (a store's push is its engine's DMA, a load's receive the
    // load's): no step joined twice.
    std::set<std::uint64_t> actions;
    for (const auto& e : r.events)
        if (kinds.at(e.kind) != "STREAM" && kinds.at(e.kind) != "VECTOR") CHECK(actions.insert(e.action).second);
    CHECK(n["DMA"] > 0);
    CHECK(n["BLOCK_MOVE"] > 0);
    check_flow(p, lb.executed(), r);

    // Each run as a run directory: P4's gathers and scatters, and the add's and GEMM's mesh pushes.
    const std::string name = which == "gather" ? "p4" : which;
    write_run(name, mr.records);

    // P4 again, with the L2 at 500 MHz rather than 250: the same program, timed differently. The two runs
    // are the calibration view's test pair (debug-server-hierarchy-views.md §3.6, step 7): their
    // transactions join one for one, and only the times differ.
    if (which == "gather") {
        MachineRunOptions fast = mo;
        fast.machine.l2_ghz = 0.5;
        const MachineRun m2 = run_machine(p, s, 0, dist::distributed_inputs(p, 1), fast);
        REQUIRE(m2.run.ok);
        REQUIRE(m2.records.dflow.events.size() == r.events.size());
        CHECK(m2.records.dflow.end_ps != r.end_ps);   // timed differently, or the pair tests nothing
        write_run("p4_l2fast", m2.records);
    }
}

TEST_CASE("Machine run: a run without L-B's record writes the rest, and no lb.dflow", "[cycle][dmm][dflow7]") {
    // #714's review: L-B's record is built after the run, and a failure there must not discard the
    // finished run. No program reaches it today (the numeric registry admits only fp32, int8 and int32,
    // which the record carries), so this checks the path such a run takes: the records are written
    // without lb.dflow, and run.json's artifacts do not name it.
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_2x2.json");
    const dist::DistributedProgram p = dist::gen::generate_distributed_add({32, 32, 16}, s.device(0));
    MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1));
    REQUIRE(mr.records.recorded);
    REQUIRE(mr.records.lb_recorded);
    mr.records.lb_recorded = false;
    mr.records.lb_error = "the record cannot carry it";
    const std::string dir = std::string(KPU_BINARY_DIR) + "/machine_run_no_lb";
    std::filesystem::remove_all(dir);
    // First the run with its L-B record, then without, into the same directory: the earlier lb.dflow
    // must not be left beside a run that has none (#714's review).
    mr.records.lb_recorded = true;
    write_machine_records(mr.records, dir);
    REQUIRE(std::filesystem::is_directory(dir + "/lb.dflow"));
    mr.records.lb_recorded = false;
    const auto arts = write_machine_records(mr.records, dir);
    CHECK(arts.count("lb_dflow") == 0);
    CHECK(arts.count("dflow") == 1);
    CHECK_FALSE(std::filesystem::exists(dir + "/lb.dflow"));
    CHECK(std::filesystem::is_directory(dir + "/dflow"));
}

TEST_CASE("Machine run: a run that does not finish is recorded, with how far it got", "[cycle][dmm][dflow7]") {
    // #704: run_distributed returned before setting the time on a run that timed out, so kpu-run
    // reported end_ps 0 and 0 kpu cycles beside records of a nonzero interval, and called it unfinished
    // only because its time was 0.
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_2x2.json");
    const dist::DistributedProgram p = dist::gen::generate_distributed_add({32, 32, 16}, s.device(0));
    MachineRunOptions o;
    o.limit = 20'000;   // 20 ns: the add takes far longer
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1), o);
    CHECK_FALSE(mr.run.ok);
    CHECK_FALSE(mr.run.finished);
    CHECK(mr.run.failure.find("did not finish") != std::string::npos);
    CHECK(mr.run.time >= 20'000);
    CHECK(mr.run.kpu_cycles > 0);
    REQUIRE(mr.records.recorded);   // recorded to debug it
    CHECK(mr.records.xue.end_ps > 0);
    // And a run that finishes says so.
    const MachineRun done = run_machine(p, s, 0, dist::distributed_inputs(p, 1));
    CHECK(done.run.ok);
    CHECK(done.run.finished);
}

TEST_CASE("Machine dflow: two feeds of one tile join their own movers' steps, in either order", "[cycle][dmm][dflow7]") {
    // CodeRabbit on #677 (#680): X fed twice, by bm.b into L2 slot 1 and by bm.a into slot 0, with bm.b's
    // process first, so L-B executes its feed first. The join matched a feed by its tile and node alone,
    // so mover A's span (exported first) took bm.b's step and mover B's took bm.a's.
    const char* text = R"(csp 2
program feeds machine mesh(1x1) {
  tensor X[16,16] int8 tile 16x16 in;
  tensor C[16,16] int32 tile 16x16 out;
  channel in0 : dma[0, 0] -> l3[0] slots 0;
  channel fa0 : bm.a[0] -> l2[0] slots 0;
  channel fb0 : bm.b[0] -> l2[0] slots 1;
  channel cc0 : cf[0] -> l2[0] slots 2;
  channel dc0 : bm.c[0] -> l3[0] slots 4;
  channel st0 : bm.N[0] -> dma[0, 0] credits 2;
  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 2 via in0;
    store C[0,0] via st0;
  }
  process bm.b[0] {
    feed X[0,0] from l3[0]:0 to l2[0]:1 reads 1 via fb0;
  }
  process bm.a[0] {
    feed X[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa0;
  }
  process cf[0] {
    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc0;
  }
  process bm.c[0] {
    drain C[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc0;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:4 to dma[0, 0] via st0;
  }
}
)";
    const dist::DistributedProgram p = dist::lang::parse_distributed(text);
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1.json");
    const pf::DeviceSpecification& d = s.device(0);
    dist::DistributedBehavioral lb;
    lb.run(p, dist::distributed_inputs(p, 4));
    // The case needs bm.b's feed executed first; without that the test proves nothing.
    std::vector<dist::Role> feed_order;
    std::map<std::size_t, dist::Role> role_of;
    for (const dist::MeshProcess& pr : p.processes)
        for (std::size_t ai : pr.actions) role_of[ai] = pr.id.role;
    for (std::size_t ai : lb.executed())
        if (p.actions[ai].kind == dist::MeshAction::Kind::Feed) feed_order.push_back(role_of.at(ai));
    REQUIRE(feed_order == std::vector<dist::Role>{dist::Role::FeedB, dist::Role::FeedA});
    const DistributedPlan plan = plan_distributed(p, d, lb.executed());
    DmmMachine m(d, plan.program, {});
    REQUIRE(m.sim().run_until_idle(100'000'000));
    const rec::DflowMeshRecord r = machine_dflow(p, lb.executed(), plan, d, m, "kpu-sim test");
    check_flow(p, lb.executed(), r);
}

TEST_CASE("Machine dflow: a push pairs with the receive of its own slot, whatever their order", "[cycle][dmm][dflow7]") {
    // CodeRabbit on #677 (#680): two pushes of tile 7 into node 1, slots 0 and 1, the slot-0 push starting
    // first but its receive, delayed by bank waits, landing second. Paired by (tile, node) and time, the
    // slot-0 push took the slot-1 receive.
    const auto push = [](std::uint32_t slot, Picoseconds from) {
        MachineTransaction t;
        t.kind = "MESH_PUSH";
        t.tile = 7;
        t.node = slot == 0 ? 0 : 3;
        t.to_node = 1;
        t.from_slot = 0;
        t.to_slot = slot;
        t.from = from;
        t.to = from + 5;
        return t;
    };
    const auto recv = [](std::uint32_t slot, Picoseconds from, Picoseconds to) {
        MachineTransaction t;
        t.kind = "MESH_RECV";
        t.tile = 7;
        t.node = 1;
        t.to_slot = slot;
        t.from = from;
        t.to = to;
        return t;
    };
    const std::vector<MachineTransaction> tx = {push(0, 10), push(1, 20), recv(1, 25, 40), recv(0, 30, 60)};
    const std::vector<Picoseconds> end = mesh_hop_ends(tx);
    CHECK(end[0] == 60);   // slot 0's receive
    CHECK(end[1] == 40);   // slot 1's
    CHECK(end[2] == 40);   // a receive keeps its own end
}

TEST_CASE("Machine run: its counters hold the laws, and each DMA engine has its memory-flow record (M3c)",
          "[cycle][dmm][mflow]") {
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_2x2.json");
    const pf::DeviceSpecification& d = s.device(0);
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm({32, 32, 32, 16}, d);
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1));
    REQUIRE(mr.run.ok);
    REQUIRE(mr.records.recorded);
    CHECK(mr.records.counters.find("\"rows\":[") != std::string::npos);
    CHECK_FALSE(mr.records.rows.empty());
    CHECK(mr.records.law_errors.empty());
    REQUIRE(mr.records.mflow.size() == 4);   // 2 controllers x 2 engines, one LPDDR5 channel each
    const double ghz = pf::controller_ghz(d);
    std::size_t bursts = 0;
    for (std::size_t e = 0; e < mr.records.mflow.size(); ++e) {
        CAPTURE(e, mr.records.mflow[e].error);
        REQUIRE(mr.records.mflow[e].record);
        const rec::MemoryFlowRecord& r = *mr.records.mflow[e].record;
        CHECK(r.source == "cycle-core");
        bursts += r.bursts.size();   // an engine the program gives nothing to has none (engine 3 here)
        // Its cycles are its engine's, the controller's clock: the makespan is the run's time in them. Recorded in
        // the KPU's clock, two of the engine's reports fell in one cycle and one cause's waits overlapped (M7).
        const double want = static_cast<double>(mr.run.time) * ghz / 1000.0;
        CHECK(std::abs(static_cast<double>(r.makespan) - want) <= 1.0);
        std::map<int, std::vector<std::pair<sw::kpu::cycle::Cycle, sw::kpu::cycle::Cycle>>> by;
        for (const auto& w : r.waits) by[static_cast<int>(w.reason)].push_back({w.from, w.to});
        for (auto& [why, iv] : by) {
            std::sort(iv.begin(), iv.end());
            for (std::size_t i = 1; i < iv.size(); ++i) CHECK(iv[i - 1].second <= iv[i].first);
        }
    }
    CHECK(bursts > 0);
    // This gemm's engines never wait; the generated matmul's do, and mflow_check's M7 checks them there
    // (mflow_check_dcsp_p1_*, which failed with the KPU's clock).
}

TEST_CASE("Machine run: an engine whose actions the record has no form for has none, and the run stands (M3c)",
          "[cycle][dmm][mflow]") {
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_2x2.json");
    const dist::DistributedProgram p = dist::gen::generate_distributed_gather({32, 16, 64, 32, 16}, s.device(0));
    MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1));
    REQUIRE(mr.run.ok);
    REQUIRE(mr.records.mflow.size() == 4);
    std::size_t refused = 0;
    for (const auto& f : mr.records.mflow)
        if (!f.record) {
            ++refused;
            CHECK(f.error.find("gathers or scatters") != std::string::npos);
        }
    REQUIRE(refused >= 1);
    REQUIRE(refused < 4);
    // Written: the engines that have a record, under their names; an engine without one leaves no bundle, not even
    // an earlier run's.
    const std::string dir = std::string(KPU_BINARY_DIR) + "/machine_run_mflow";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    for (std::size_t e = 0; e < 4; ++e) std::filesystem::create_directories(dir + "/" + mflow_artifact(e).second);
    const auto arts = write_machine_records(mr.records, dir);
    CHECK(arts.at("counters") == "counters.json");
    CHECK(std::filesystem::is_regular_file(dir + "/counters.json"));
    for (std::size_t e = 0; e < 4; ++e) {
        const auto [key, name] = mflow_artifact(e);
        CAPTURE(e, key, name);
        if (mr.records.mflow[e].record) {
            CHECK(arts.at(key) == name);
            CHECK(rec::read_mflow(dir + "/" + name).bursts.size() == mr.records.mflow[e].record->bursts.size());
        } else {
            CHECK(arts.count(key) == 0);
            CHECK_FALSE(std::filesystem::exists(dir + "/" + name));
        }
    }
    // A stale engine bundle is removed only when it is one (local review of M3d-2b-2): a directory of the same name
    // that holds something else is refused, and kept.
    for (std::size_t e = 0; e < 4; ++e)
        if (!mr.records.mflow[e].record) {
            const std::string foreign = dir + "/" + mflow_artifact(e).second;
            std::filesystem::create_directories(foreign);
            std::ofstream(foreign + "/notes.txt") << "keep\n";
            CHECK_THROWS_WITH(write_machine_records(mr.records, dir), Catch::Matchers::ContainsSubstring("is not a kpu-mflow bundle"));
            CHECK(std::filesystem::exists(foreign + "/notes.txt"));
            std::filesystem::remove_all(foreign);
        }
    CHECK(mflow_artifact(0) == std::pair<std::string, std::string>{"mflow", "mem.mflow"});
    CHECK(mflow_artifact(2) == std::pair<std::string, std::string>{"mflow_dma2", "mem.dma2.mflow"});
}

TEST_CASE("Machine run: a run cut at its limit records no wait past its makespan (M3c)", "[cycle][dmm][mflow]") {
    // CodeRabbit on #789: a wait reported in the cycle the run stopped in ended one cycle after the makespan, and,
    // clipped, the record fell a cycle short of the engine's count (M8). The
    // generated 64x64 matmul (csp-gen's P1) waits on slot credits; cut at every 25 ns, some cut lands on a wait.
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_2x2.json");
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm({64, 64, 64, 16}, s.device(0));
    std::size_t waits = 0;
    for (Picoseconds limit = 25'000; limit <= 2'400'000; limit += 25'000) {
        MachineRunOptions o;
        o.limit = limit;
        o.states = false;
        const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1), o);
        if (!mr.records.recorded) continue;
        for (const auto& f : mr.records.mflow) {
            if (!f.record) continue;
            std::array<std::uint64_t, kDmaWaits> cycles{};
            for (const auto& w : f.record->waits) {
                ++waits;
                CAPTURE(limit, w.from, w.to, f.record->makespan);
                CHECK(w.to <= f.record->makespan);   // M7: inside the run
                CHECK(w.from < w.to);
                cycles[static_cast<std::size_t>(w.reason)] += w.to - w.from;
            }
            // M8: every cycle the engine counted, the one it stopped in too (CodeRabbit on #789: clipped, it was short).
            for (std::size_t k = 0; k < kDmaWaits; ++k) {
                CAPTURE(limit, k);
                CHECK(cycles[k] == f.counts.waits[k]);
            }
        }
    }
    CHECK(waits > 0);
}

TEST_CASE("Machine dflow: each event carries its step's slots, and a store its tile (M3d-1)", "[cycle][dmm][dflow7]") {
    // The occupancy view rebuilds each slot's holdings from the events' addresses; only MESH carried any, and a
    // store's DMA named no tile.
    const std::string which = GENERATE(std::string("add"), std::string("gemm"), std::string("gather"));
    CAPTURE(which);
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_2x2.json");
    const pf::DeviceSpecification& d = s.device(0);
    const dist::DistributedProgram p = which == "add"    ? dist::gen::generate_distributed_add({32, 32, 16}, d)
                                       : which == "gemm" ? dist::gen::generate_distributed_gemm({64, 64, 64, 16}, d)
                                                         : dist::gen::generate_distributed_gather({32, 16, 64, 32, 16}, d);
    dist::DistributedBehavioral lb;
    lb.run(p, dist::distributed_inputs(p, 1));
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1));
    REQUIRE(mr.run.ok);
    const rec::DflowMeshRecord& r = mr.records.dflow;
    const auto& kinds = rec::dflow7_event_kinds();
    const auto& layers = rec::dflow7_layers();
    const auto at = [](const dist::SlotRef& x) { return (std::uint64_t(x.node) << 32) + x.slot; };
    std::map<std::size_t, std::vector<dist::SlotRef>> pushed;   // a push to an engine's source, by channel
    for (std::size_t ai : lb.executed())
        if (p.actions[ai].kind == dist::MeshAction::Kind::Push && !p.actions[ai].to) pushed[p.actions[ai].channel].push_back(*p.actions[ai].from);
    std::size_t stores = 0, placed = 0;
    for (const auto& e : r.events) {
        if (e.action == rec::DflowMeshRecord::kNone64) continue;
        const dist::MeshAction& a = p.actions.at(lb.executed().at(e.action));
        const std::string k = kinds.at(e.kind), src = e.src < layers.size() ? layers[e.src] : "-",
                          dst = e.dst < layers.size() ? layers[e.dst] : "-";
        CAPTURE(k, src, dst, a.line);
        if (k == "DMA" && a.kind == dist::MeshAction::Kind::Load) {
            CHECK(e.dst_addr == at(*a.to));
            ++placed;
        } else if (k == "DMA" && a.kind == dist::MeshAction::Kind::Store) {
            ++stores;
            CHECK(e.tile != rec::DflowMeshRecord::kNone32);
            REQUIRE(r.tiles.at(e.tile).operand < r.operands.size());
            CHECK(r.operands[r.tiles[e.tile].operand].name == a.tile.operand);
            const auto& from = pushed.at(a.channel);
            CHECK(std::any_of(from.begin(), from.end(), [&](const dist::SlotRef& x) { return at(x) == e.src_addr; }));
        } else if (k == "BLOCK_MOVE") {
            CHECK(e.src_addr == at(*a.from));
            CHECK(e.dst_addr == at(*a.to));
            ++placed;
        } else if ((k == "DRAIN" || k == "COMBINE") && a.to) {
            CHECK(e.dst_addr == at(*a.to));
            ++placed;
        }
    }
    CHECK(stores > 0);
    CHECK(placed > 0);
}

TEST_CASE("Machine run: a bundle's kind is its manifest's own top-level format (M3d-2b-2)", "[cycle][dmm][mflow]") {
    // The local review of M3d-2b-2: a "format" nested inside a foreign manifest read as the bundle's, and authorized
    // removing the directory.
    namespace fs = std::filesystem;
    const std::string d = std::string(KPU_BINARY_DIR) + "/bundle_kind";
    fs::remove_all(d);
    const auto make = [&](const std::string& name, const std::string& manifest) {
        fs::create_directories(d + "/" + name);
        std::ofstream(d + "/" + name + "/manifest.json") << manifest;
        return d + "/" + name;
    };
    CHECK(bundle_kind(make("nested", R"({"format":"user-data","metadata":{"format":"kpu-mflow"}})")) == "other");
    CHECK(bundle_kind(make("malformed", R"({"format":"kpu-mflow")")) == "other");
    CHECK(bundle_kind(make("foreign", R"({"format":"user-data"})")) == "other");
    CHECK(bundle_kind(make("mflow", R"({"format":"kpu-mflow","version":4})")) == "kpu-mflow");
    fs::create_directories(d + "/empty");
    CHECK(bundle_kind(d + "/empty") == "empty");
    CHECK(bundle_kind(d + "/absent") == "absent");
    CHECK_THROWS(remove_own_bundle(d + "/nested", "kpu-mflow"));
    CHECK(fs::exists(d + "/nested/manifest.json"));
    remove_own_bundle(d + "/mflow", "kpu-mflow");
    CHECK_FALSE(fs::exists(d + "/mflow"));
}

TEST_CASE("Machine dflow: the L1 stations' steps carry their own transactions (#962)", "[cycle][dmm][dflow7][l1]") {
    // A stream is a Streamer command of its own, so node n's command c is its c-th call OR stream. Counting calls alone
    // gave the first stream's command to the call and no step to the rest; and the Combiner's write of a receiver's
    // tile is the collect's, not the call's. Each stream's STREAM moves l2 -> l1 on the Streamer; a pass's STREAM
    // starts its lanes, l1 -> l1; a collect's DRAIN is the Combiner's, l1 -> l2, on its own process, into its slot.
    const std::string rung = GENERATE("m6_stream", "m6_stream_pass", "m7a_collect", "m7b_collect_relu", "m7_pass_collect");
    CAPTURE(rung);
    std::ifstream in(std::string(KPU_SOURCE_DIR) + "/tests/program/ladder/" + rung + ".dcsp");
    REQUIRE(in.good());
    std::stringstream text;
    text << in.rdbuf();
    const dist::DistributedProgram p = dist::lang::parse_distributed(text.str());
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_1x1.json");
    const pf::DeviceSpecification& d = s.device(0);
    dist::DistributedBehavioral lb;
    lb.run(p, dist::distributed_inputs(p, 4));
    const DistributedPlan plan = plan_distributed(p, d, lb.executed());
    DmmMachine m(d, plan.program, {});
    REQUIRE(m.sim().run_until_idle(100'000'000));
    const rec::DflowMeshRecord r = machine_dflow(p, lb.executed(), plan, d, m, "kpu-sim test");
    const auto& kinds = rec::dflow7_event_kinds();
    const auto& layers = rec::dflow7_layers();
    std::map<std::uint64_t, std::vector<const rec::DflowMeshRecord::Event*>> by_step;
    for (const auto& e : r.events)
        if (e.action != rec::DflowMeshRecord::kNone64) by_step[e.action].push_back(&e);
    std::size_t streams = 0, collects = 0;
    for (std::size_t step = 0; step < lb.executed().size(); ++step) {
        const dist::MeshAction& a = p.actions.at(lb.executed()[step]);
        CAPTURE(step, a.line);
        const auto& es = by_step[step];
        const auto edge = [&](const rec::DflowMeshRecord::Event* e) {
            return kinds.at(e->kind) + " " + layers.at(e->src) + "->" + layers.at(e->dst);
        };
        if (a.kind == dist::MeshAction::Kind::Stream) {
            ++streams;
            REQUIRE(es.size() == 1);
            CHECK(edge(es[0]) == "STREAM l2->l1");
            CHECK(r.lanes.at(es[0]->lane).block.ends_with("/streamer"));
        } else if (a.kind == dist::MeshAction::Kind::Collect) {
            ++collects;
            REQUIRE(es.size() == 1);
            CHECK(edge(es[0]) == "DRAIN l1->l2");
            CHECK(es[0]->process == 4);   // cmb
            CHECK(r.lanes.at(es[0]->lane).block.ends_with("/combiner"));
            CHECK(es[0]->dst_addr == (std::uint64_t(a.to->node) << 32) + a.to->slot);
        } else if (a.kind == dist::MeshAction::Kind::Call) {
            REQUIRE(es.size() == 1);   // its stream into the array; its result is the collect's
            CHECK(edge(es[0]) == (a.op == "pass" ? "STREAM l1->l1" : "STREAM l2->l1"));
        }
    }
    CHECK(streams + collects > 0);
}

TEST_CASE("Machine dflow: each L3 and L2 slot's residencies, as its pool kept them, are xue's occupancy (#1023 step 4b)",
          "[cycle][dmm][dflow7]") {
    const std::string which = GENERATE(std::string("add"), std::string("gemm"), std::string("gather"));
    CAPTURE(which);
    const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_2x2.json");
    const pf::DeviceSpecification& d = s.device(0);
    const dist::DistributedProgram p = which == "add"    ? dist::gen::generate_distributed_add({32, 32, 16}, d)
                                       : which == "gemm" ? dist::gen::generate_distributed_gemm({32, 32, 32, 16}, d)
                                                         : dist::gen::generate_distributed_gather({32, 16, 64, 32, 16}, d);
    MachineRunOptions mo;
    mo.producer = "kpu-sim test";
    const MachineRun mr = run_machine(p, s, 0, dist::distributed_inputs(p, 1), mo);
    REQUIRE(mr.run.ok);
    const rec::DflowMeshRecord& r = mr.records.dflow;
    const rec::XueRecord& x = mr.records.xue;
    REQUIRE(r.residencies_recorded);
    REQUIRE(!r.residencies.empty());
    using R = rec::DflowMeshRecord;
    const auto& layers = rec::dflow7_layers();
    // Each residency is in its pool's block, written by an event into its layer with its tile, and freed by an event
    // reading from its layer: the gemm's, the add's and P4's tiles all have both.
    std::map<std::uint32_t, std::vector<const R::Residency*>> by_lane;
    for (const R::Residency& y : r.residencies) {
        const std::string& block = r.lanes.at(y.lane).block;
        const std::string lay = layers.at(y.layer);
        CAPTURE(block, lay, y.slot, y.arrive);
        if (lay == "l2") CHECK(block.substr(block.rfind('/')) == "/l2");
        else CHECK((lay == "l3" && block.substr(block.rfind('/'), 4) == "/l3["));
        REQUIRE(y.tile != R::kNone32);
        REQUIRE(y.writer != R::kNone64);
        REQUIRE(y.reader != R::kNone64);
        REQUIRE(y.ready != R::kNone64);
        REQUIRE(y.release != R::kNone64);
        CHECK(r.events.at(y.writer).dst == y.layer);
        CHECK(r.events.at(y.writer).tile == y.tile);
        CHECK(r.events.at(y.reader).src == y.layer);
        CHECK(y.arrive <= y.ready);
        CHECK(y.ready <= y.release);
        by_lane[y.lane].push_back(&y);
    }
    // The residencies live at the end of each bin are the pool's occupancy there, as xue/ records it: a tile is live in
    // the clocks [arrive, release), so at a bin's end t when arrive < t <= release.
    // Every pool xue/ names is checked, from xue's resources (node<n>.l3, node<n>.l2), not from the residencies: a pool
    // whose residencies were all left out shows as a pool with none against xue's occupancy.
    std::map<std::string, std::uint32_t> lane_of;
    for (std::uint32_t i = 0; i < r.lanes.size(); ++i) lane_of.emplace(r.lanes[i].block, i);
    const std::vector<const R::Residency*> none;
    std::size_t pools = 0, used = 0, bins = 0;
    for (std::uint32_t res = 0; res < x.resources.size(); ++res) {
        const auto& xr = x.resources[res];
        const auto dot = xr.name.rfind('.');
        if (xr.link || dot == std::string::npos || (xr.name.substr(dot) != ".l3" && xr.name.substr(dot) != ".l2"))
            continue;
        const std::string& block = xr.block;
        const auto l = lane_of.find(block);
        const auto g = l == lane_of.end() ? by_lane.end() : by_lane.find(l->second);
        const auto& ys = g == by_lane.end() ? none : g->second;
        ++pools;
        used += !ys.empty();
        std::map<std::uint64_t, std::uint64_t> held;   // bin -> occupancy_end, for the bins the resource has a row in
        for (const auto& row : x.levels.at(0))
            if (row.resource == res) held[row.bin] = row.occupancy_end;
        std::uint64_t last = 0;
        for (std::uint64_t b = 0; b <= x.end_ps / x.bin_ps; ++b) {
            if (const auto f = held.find(b); f != held.end()) last = f->second;
            const std::uint64_t t = (b + 1) * x.bin_ps;
            const auto live = std::count_if(ys.begin(), ys.end(), [&](const R::Residency* y) {
                return y->arrive < t && (y->release == R::kNone64 || y->release >= t);
            });
            CAPTURE(block, b);
            CHECK(std::uint64_t(live) == last);
            ++bins;
        }
    }
    CHECK(pools == 8);   // the 2x2 deck's four nodes, each one's L3 and L2
    CHECK(used >= 4);   // at least one node's L3 and L2 held tiles, and another's
    CHECK(bins > 1000);
}
