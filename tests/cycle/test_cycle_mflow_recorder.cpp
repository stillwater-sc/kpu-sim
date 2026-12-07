// ============================================================================
// tests/cycle/test_cycle_mflow_recorder.cpp
// The cycle core's memory-flow recorder (docs/plans/cycle-mflow-and-debug-server.md), on the mesh machine's runs:
// a one-tile run's rows, the DMA engine's waits as intervals that add up to its counts, recording that changes
// nothing (I2), and each engine's record against its own counts (I3), on one node and over a 2x2 mesh's NoC. The
// bundles it writes are checked by tools/trace/mflow_check.py and drawn by the memory-side views (CTest
// cycle_mflow_*). The flat memory subsystem these cases first ran on retired with the flat machinery (the
// one-format migration's M5-2f); the recorder's own unit cases are as they were.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/memory/l3_program.hpp>
#include <sw/kpu/cycle/memory/lpddr5_channel.hpp>
#include <sw/kpu/cycle/record/mflow_recorder.hpp>
#include <sw/kpu/cycle/system/machine_run.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/record/memory_flow_record.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

using namespace sw::kpu::cycle;
namespace dist = sw::kpu::program::csp;
namespace platform = sw::kpu::program::platform;
namespace rec = sw::kpu::program::record;
using MFR = rec::MemoryFlowRecord;

namespace {

platform::DeploymentSpec deck(const std::string& file) {
    return platform::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/" + file);
}

// int8 C = A . B, size^3 in 16 x 16 tiles, on the deck's mesh, run and recorded with the DMA window `window`.
struct Recorded {
    dist::DistributedProgram program;
    MachineRun run;
    std::size_t window = 0;
};
Recorded record(const std::string& file, sw::kpu::program::Dim size, std::size_t window = DmmOptions{}.window) {
    const platform::DeploymentSpec s = deck(file);
    dist::gen::DistributedGemm g;
    g.m = g.n = g.k = size;
    g.tile = 16;
    Recorded out;
    out.program = dist::gen::generate_distributed_gemm(g, s.device(0));
    MachineRunOptions o;
    o.machine.window = window;
    out.window = window;
    out.run = run_machine(out.program, s, 0, dist::distributed_inputs(out.program, 1), o);
    return out;
}

std::size_t count(const MFR& r, MFR::CommandKind k) {
    return static_cast<std::size_t>(std::count_if(r.commands.begin(), r.commands.end(),
                                                  [&](const MFR::Command& c) { return c.kind == k; }));
}

// What every engine's record of a finished run must satisfy, and agree on with the engine's own counts (I3).
void check_engine(const MachineRecords::EngineFlow& f, std::size_t window) {
    INFO(f.error);
    REQUIRE(f.record);
    const MFR& r = *f.record;
    const DmaCounts& n = f.counts;
    // Bursts: as many as the engine sent, each served by exactly one CAS, its times in order.
    std::size_t loads = 0, stores = 0;
    for (const auto& b : r.bursts) (b.is_load ? loads : stores)++;
    CHECK(loads == n.read_bursts);
    CHECK(stores == n.write_bursts);
    std::vector<int> served(r.bursts.size(), 0);
    for (const auto& c : r.commands)
        if ((c.kind == MFR::CommandKind::Read || c.kind == MFR::CommandKind::Write) && c.burst != rec::kNone)
            ++served.at(c.burst);
    CHECK(std::all_of(served.begin(), served.end(), [](int k) { return k == 1; }));
    for (const auto& b : r.bursts) {
        CHECK(b.posted <= b.submitted);
        CHECK(b.submitted <= b.first_command);
        CHECK(b.first_command <= b.data_start);
        CHECK(b.data_start <= b.data_end);
        CHECK(b.data_end <= b.done);
        CHECK(b.done <= r.makespan);
        CHECK(b.request != rec::kNone);
        CHECK(b.outcome != MFR::Outcome::Unknown);
    }
    CHECK(count(r, MFR::CommandKind::Read) + count(r, MFR::CommandKind::Write) == r.bursts.size());
    // Requests: one per Load and Store (the mesh machine fills nothing from L-B), each with exactly the bursts its
    // bytes span, its times in order.
    CHECK(r.requests.size() == n.loads + n.stores + n.fills);
    CHECK(n.fills == 0);
    std::vector<std::uint32_t> of(r.requests.size(), 0);
    for (const auto& b : r.bursts) ++of.at(b.request);
    for (std::size_t q = 0; q < r.requests.size(); ++q) {
        const auto& rq = r.requests[q];
        CHECK(of[q] == rq.bytes / kL3BeatBytes);
        CHECK(rq.is_load == (rq.kind != MFR::RequestKind::Store));
        CHECK(rq.offered <= rq.credit);
        CHECK(rq.credit <= rq.first_burst);
        CHECK(rq.first_burst <= rq.last_burst);
        CHECK(rq.last_burst <= rq.retired);
        CHECK(rq.retired <= r.makespan);
    }
    // Reads within the window, from the engine's post to the burst's retirement (half-open, mflow_check's M1).
    std::vector<std::pair<std::uint64_t, int>> ev;
    for (const auto& b : r.bursts)
        if (b.is_load && b.done > b.posted) {
            ev.emplace_back(b.posted, 1);
            ev.emplace_back(b.done, -1);
        }
    std::sort(ev.begin(), ev.end());
    int level = 0, most = 0;
    for (const auto& e : ev) most = std::max(most, level += e.second);
    CHECK(static_cast<std::size_t>(most) <= window);
    // The store buffer within its depth.
    const auto buf = std::find_if(r.stations.begin(), r.stations.end(), [](const auto& s) { return s.kind == "dmabuf"; });
    REQUIRE(buf != r.stations.end());
    for (const auto& s : r.buffers) CHECK(s.held <= buf->capacity);
    // The waits: one cause's intervals never overlap, and add up to the engine's counts.
    std::array<std::uint64_t, kDmaWaits> total{};
    std::array<std::uint64_t, kDmaWaits> last_end{};
    for (const auto& w : r.waits) {
        const auto k = static_cast<std::size_t>(w.reason);
        REQUIRE(k < kDmaWaits);
        CHECK(w.from < w.to);
        CHECK(w.from >= last_end[k]);
        last_end[k] = w.to;
        total[k] += w.to - w.from;
    }
    for (std::size_t k = 0; k < kDmaWaits; ++k) CHECK(total[k] == n.waits[k]);
    CHECK(r.source == "cycle-core");
    CHECK(r.window == window);
    CHECK(std::any_of(r.dram_timing.begin(), r.dram_timing.end(), [](const auto& t) { return t.first == "tFAW"; }));
}

}  // namespace

TEST_CASE("A one-tile run's record: A's and B's loads, then C's store", "[cycle][mflow]") {
    const Recorded x = record("kpu_dmm_1x1_s1.json", 16);
    REQUIRE(x.run.run.ok);
    REQUIRE(x.run.records.mflow.size() >= 1);
    const auto& f = x.run.records.mflow[0];
    check_engine(f, x.window);
    const MFR& r = *f.record;
    // A and B: 16 x 16 int8, 256 bytes, 4 bursts each; C: 16 x 16 int32, 1024 bytes, 16 bursts.
    REQUIRE(r.requests.size() == 3);
    CHECK(r.requests[0].is_load);
    CHECK(r.requests[1].is_load);
    CHECK(!r.requests[2].is_load);
    CHECK(r.bursts.size() == 4 + 4 + 16);
    // The Store starts after the Loads: in the program's order.
    CHECK(r.requests[2].credit >= r.requests[1].credit);
    // The first read opens its row: an empty page, after an ACTIVATE that names its burst.
    CHECK(r.bursts[0].outcome == MFR::Outcome::Empty);
    const auto act = std::find_if(r.commands.begin(), r.commands.end(),
                                  [](const auto& c) { return c.kind == MFR::CommandKind::Activate; });
    REQUIRE(act != r.commands.end());
    CHECK(act->burst == 0);
    CHECK(r.bursts[0].first_command == act->issue);
    // The Store's beats pass through the store buffer, which empties.
    CHECK(std::any_of(r.buffers.begin(), r.buffers.end(), [](const auto& s) { return s.held > 0; }));
    CHECK(r.buffers.back().held == 0);
    // Stations: the banks, the bus, the engine (both windows), its store buffer, its waits.
    const auto kind = [&](const char* k) {
        return std::count_if(r.stations.begin(), r.stations.end(), [&](const auto& s) { return s.kind == k; });
    };
    CHECK(kind("dram_bus") == 1);
    CHECK(kind("dma") == 1);
    CHECK(kind("dmabuf") == 1);
    CHECK(kind("dmawait") == 1);
    const auto dma = std::find_if(r.stations.begin(), r.stations.end(), [](const auto& s) { return s.kind == "dma"; });
    CHECK(dma->capacity == 2 * x.window);   // reads and writes in flight
    // A CAS's exact data window is one burst of the controller's ticks.
    for (const auto& c : r.commands)
        if (c.kind == MFR::CommandKind::Read || c.kind == MFR::CommandKind::Write) {
            CHECK(c.tick_data_end > c.tick_data_start);
            CHECK(c.tick_data_start >= c.tick);
        }
}

TEST_CASE("The DMA engine's waits are intervals that add up to its counts", "[cycle][mflow]") {
    const Recorded x = record("kpu_dmm_1x1_s1.json", 64, 1);   // one read in flight: the window holds the engine up
    REQUIRE(x.run.run.ok);
    for (const auto& f : x.run.records.mflow) check_engine(f, x.window);   // every engine has its record
    const MFR& r = *x.run.records.mflow[0].record;
    CHECK(x.run.records.mflow[0].counts.waited(DmaWait::Window) > 0);
    CHECK(std::any_of(r.waits.begin(), r.waits.end(), [](const auto& w) { return w.reason == MFR::WaitReason::Window; }));
    // An interval spans several cycles when a cause holds on: a run of cycles is one row.
    CHECK(std::any_of(r.waits.begin(), r.waits.end(), [](const auto& w) { return w.to - w.from > 1; }));
}

TEST_CASE("Recording changes nothing (I2)", "[cycle][mflow]") {
    const platform::DeploymentSpec s = deck("kpu_dmm_1x1_s1.json");
    const Recorded x = record("kpu_dmm_1x1_s1.json", 64);
    const DistributedRun bare = run_distributed(x.program, s.device(0), dist::distributed_inputs(x.program, 1));
    REQUIRE(bare.ok);
    REQUIRE(x.run.run.ok);
    CHECK(x.run.run.time == bare.time);
    CHECK(x.run.run.kpu_cycles == bare.kpu_cycles);
}

TEST_CASE("kpu_dmm_1x1_s1's record agrees with its counts, and is written and read back", "[cycle][mflow]") {
    const Recorded x = record("kpu_dmm_1x1_s1.json", 64, 2);   // a narrow window: the engine waits (the views' --expect-waits)
    REQUIRE(x.run.run.ok);
    const auto& f = x.run.records.mflow[0];
    check_engine(f, x.window);
    const MFR& r = *f.record;
    CHECK(!r.waits.empty());
    // The bundle mflow_check.py checks and the memory-side views draw (CTest cycle_mflow_*_s1).
    const std::string dir = std::string(KPU_BINARY_DIR) + "/cycle_mflow_s1.mflow";
    std::filesystem::remove_all(dir);
    rec::write_mflow(r, dir);
    const MFR back = rec::read_mflow(dir);
    CHECK(back.bursts.size() == r.bursts.size());
    CHECK(back.commands.size() == r.commands.size());
    CHECK(back.requests.size() == r.requests.size());
    CHECK(back.makespan == r.makespan);
    CHECK(back.source == "cycle-core");
    CHECK(back.write_window == r.write_window);
    REQUIRE(back.waits.size() == r.waits.size());
    for (std::size_t i = 0; i < back.waits.size(); ++i) {
        CHECK(back.waits[i].reason == r.waits[i].reason);
        CHECK(back.waits[i].from == r.waits[i].from);
        CHECK(back.waits[i].to == r.waits[i].to);
    }
    for (std::size_t q = 0; q < back.requests.size(); ++q) {
        CHECK(back.requests[q].kind == r.requests[q].kind);
        CHECK(back.requests[q].ticket == r.requests[q].ticket);
        CHECK(back.requests[q].slot == r.requests[q].slot);
    }
}

TEST_CASE("Version 4 reads version 3, and refuses a request whose kind and direction disagree", "[cycle][mflow]") {
    const Recorded x = record("kpu_dmm_1x1_s1.json", 16);
    REQUIRE(x.run.run.ok);
    REQUIRE(x.run.records.mflow[0].record);
    const MFR& r = *x.run.records.mflow[0].record;
    const std::string dir = std::string(KPU_BINARY_DIR) + "/cycle_mflow_v3.mflow";
    std::filesystem::remove_all(dir);
    rec::write_mflow(r, dir);
    // The same bundle declared version 3: the reader ignores v4's columns and its waits table, and takes each
    // request's kind from is_load.
    const std::string manifest = dir + "/manifest.json";
    std::string text;
    {
        std::ifstream in(manifest);
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    const std::string v4 = "\"version\": 4";
    REQUIRE(text.find(v4) != std::string::npos);
    {
        std::string v3 = text;
        v3.replace(v3.find(v4), v4.size(), "\"version\": 3");
        std::ofstream(manifest) << v3;
    }
    const MFR old = rec::read_mflow(dir);
    CHECK(old.source == "memory-side-harness");
    CHECK(old.write_window == 0);
    CHECK(old.waits.empty());
    REQUIRE(old.requests.size() == 3);
    CHECK(old.requests[0].kind == MFR::RequestKind::Load);
    CHECK(old.requests[2].kind == MFR::RequestKind::Store);
    CHECK(old.requests[2].ticket == rec::kNone);
    // Versions outside 3..4 are refused.
    {
        std::string v2 = text;
        v2.replace(v2.find(v4), v4.size(), "\"version\": 2");
        std::ofstream(manifest) << v2;
    }
    CHECK_THROWS_WITH(rec::read_mflow(dir), Catch::Matchers::ContainsSubstring("versions 3 to 4"));
    // The writer refuses a Store that says it is a load, and a Fill that says it is not.
    MFR bad = r;
    bad.requests[2].is_load = true;
    CHECK_THROWS_WITH(rec::write_mflow(bad, dir), Catch::Matchers::ContainsSubstring("of kind store"));
    bad = r;
    bad.requests[0].kind = MFR::RequestKind::Fill;
    bad.requests[0].is_load = false;
    CHECK_THROWS_WITH(rec::write_mflow(bad, dir), Catch::Matchers::ContainsSubstring("of kind fill"));
}

TEST_CASE("A 2x2 mesh's records, its tiles over the NoC, agree with each engine's counts", "[cycle][mflow][noc]") {
    const Recorded x = record("kpu_dmm_2x2.json", 64);
    REQUIRE(x.run.run.ok);
    REQUIRE(x.run.records.mflow.size() == 4);   // 2 controllers x 2 engines
    std::size_t with = 0;
    for (const auto& f : x.run.records.mflow) {
        check_engine(f, x.window);   // every engine has its record, an idle one's empty (CodeRabbit, local review)
        if (f.record->bursts.empty()) continue;
        if (with++ == 0) {   // the first engine with bursts: the bundle mflow_check.py checks (cycle_mflow_check_2x2)
            const std::string dir = std::string(KPU_BINARY_DIR) + "/cycle_mflow_2x2.mflow";
            std::filesystem::remove_all(dir);
            rec::write_mflow(*f.record, dir);
        }
    }
    CHECK(with > 0);
}

TEST_CASE("The recorder keeps its own clocks: the run's domains are gone when it records", "[cycle][mflow]") {
    // A run's domains belong to its Simulator, which may be gone before record() is called. The recorder must
    // not refer to them: free them, put other domains in their place (the allocator reuses the blocks), and the
    // record still has the run's clocks.
    MflowRecorder r(MflowSetup{"x", 8, 0, 4, lpddr5_one_channel()});
    auto kpu = std::make_unique<Domain>(Domain::from_ghz("kpu", 1.0));
    auto dram = std::make_unique<Domain>(Domain::from_ghz("dram", 3.2));
    r.clocks(*kpu, *dram);
    kpu.reset();
    dram.reset();
    auto other_a = std::make_unique<Domain>("other a", 7);
    auto other_b = std::make_unique<Domain>("other b", 11);
    const MFR rec = r.record(5000);   // 5 ns at 1 GHz
    CHECK(rec.ticks_per_cycle == 3.2);
    CHECK(rec.makespan == 5);
}

TEST_CASE("A run with no bursts names its engine's stations after the engine", "[cycle][mflow]") {
    // Engine 7 runs only a Fill, and waits: no burst ever names it. Its stations are still
    // dma[7], dmabuf[7] and dmawait[7], the ones its request and its wait refer to.
    MflowRecorder r(MflowSetup{"x", 8, 0, 4, lpddr5_one_channel()});
    const Domain kpu = Domain::from_ghz("kpu", 1.0);
    const Domain dram = Domain::from_ghz("dram", 3.2);
    r.clocks(kpu, dram);
    r.action_started(7, 0, 0, l3_fill(0, std::vector<std::uint8_t>(64, 1)));
    r.dma_waits(7, 1000, 1u << static_cast<unsigned>(DmaWait::L3Credit));
    r.action_completed(7, 3000, 0);
    const MFR rec = r.record(4000);
    REQUIRE(rec.requests.size() == 1);
    CHECK(rec.requests[0].engine == 7);
    REQUIRE(rec.waits.size() == 1);
    CHECK(rec.waits[0].engine == 7);
    CHECK(rec.station("x/dma[7]") != rec::kNone);
    CHECK(rec.station("x/dmabuf[7]") != rec::kNone);
    CHECK(rec.station("x/dmawait[7]") != rec::kNone);
    CHECK(rec.station("x/dmawait[0]") == rec::kNone);
}

TEST_CASE("The recorder refuses events it cannot place", "[cycle][mflow]") {
    MflowRecorder r(MflowSetup{"x", 8, 0, 4, lpddr5_one_channel()});
    CHECK_THROWS(r.record(0));   // no clocks
    Domain kpu = Domain::from_ghz("kpu", 1.0);
    Domain dram = Domain::from_ghz("dram", 3.2);
    r.clocks(kpu, dram);
    CHECK_THROWS(r.dram_accepted(0, 0, 1, 99, false, 0));   // a request no engine posted
    CHECK_THROWS(r.burst_retired(0, 0, 99));
    r.action_started(0, 0, 0, l3_load(0, 0, 64));
    r.burst_posted(0, 1000, 0, 1, 0, false);
    CHECK_THROWS(r.burst_posted(0, 2000, 0, 1, 0, false));  // posted twice
    CHECK_THROWS(r.burst_posted(1, 2000, 0, 2, 64, false)); // a second engine
}

TEST_CASE("The recorder refuses a gather or scatter, which the record has no form for yet", "[cycle][mflow]") {
    // A gather's index reads and scattered rows are not one request's contiguous bursts (M4), so the
    // recorder says so rather than write a record mflow_check would fail.
    MflowRecorder r(MflowSetup{"x", 8, 0, 4, lpddr5_one_channel()});
    Domain kpu = Domain::from_ghz("kpu", 1.0);
    Domain dram = Domain::from_ghz("dram", 3.2);
    r.clocks(kpu, dram);
    const L3RowMap m{0x1000, 0x2000, 4, 64, 0, 64, 2};
    CHECK_THROWS_WITH(r.action_started(0, 0, 0, l3_gather(0, m)), Catch::Matchers::ContainsSubstring("no form for a gather's or scatter's"));
    CHECK_THROWS_WITH(r.action_started(0, 0, 1, l3_scatter(0, m)), Catch::Matchers::ContainsSubstring("no form for a gather's or scatter's"));
}
