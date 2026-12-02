// ============================================================================
// tests/cycle/test_cycle_xue_series.cpp
// The cycle core's XUE series (docs/plans/debug-server-hierarchy-views.md §3.2, step 2): recording
// changes nothing (I2), each resource's bins sum to its run's counters exactly (I3), each bin's flow
// balances, the pyramid's every level sums to the same, and the record round-trips.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/record/xue_recorder.hpp>
#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/gen/distributed_elementwise.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/record/columnar.hpp>
#include <sw/kpu/program/record/tile_flow_record.hpp>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace sw::kpu::cycle;
namespace dist = sw::kpu::program::csp;
namespace pf = sw::kpu::program::platform;
namespace rec = sw::kpu::program::record;
using Catch::Matchers::ContainsSubstring;

namespace {

constexpr Picoseconds kLimit = 100'000'000;

pf::DeviceSpecification deck(const std::string& name) {
    return pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/" + name).device(0);
}
DmmProgram add_program(const pf::DeviceSpecification& d, Dim n) {
    const dist::DistributedProgram p = dist::gen::generate_distributed_add({n, n, 16}, d);
    dist::DistributedBehavioral lb;
    lb.run(p, dist::distributed_inputs(p, 1));
    return plan_distributed(p, d, lb.executed()).program;
}
std::vector<Counters> counts_of(const Simulator& sim) {
    std::vector<Counters> v;
    sim.for_each_counted([&](const std::string&, const std::string&, bool, const Counters& c) { v.push_back(c); });
    return v;
}
bool same(const Counters& a, const Counters& b) {
    return a.cycles == b.cycles && a.arrivals == b.arrivals && a.completions == b.completions && a.busy == b.busy &&
           a.idle == b.idle && a.stalls == b.stalls && a.occupancy == b.occupancy &&
           a.occupancy_integral == b.occupancy_integral && a.max_occupancy == b.max_occupancy;
}

}  // namespace

TEST_CASE("XUE series: recording changes nothing, and each resource's bins sum to its counters",
          "[cycle][dmm][xue]") {
    const auto [name, n] = GENERATE(std::make_pair(std::string("kpu_dmm_1x1.json"), Dim{16}),
                                    std::make_pair(std::string("kpu_dmm_2x2.json"), Dim{32}));
    const Picoseconds bin = GENERATE(Picoseconds{1000}, Picoseconds{7919});   // 1 ns; and a prime, off every clock
    CAPTURE(name, bin);
    const pf::DeviceSpecification d = deck(name);
    const DmmProgram prog = add_program(d, n);

    DmmMachine bare(d, prog, {});
    REQUIRE(bare.sim().run_until_idle(kLimit));
    DmmMachine m(d, prog, {});
    XueRecorder x(m.sim(), bin);
    REQUIRE(m.sim().run_until_idle(kLimit));
    const rec::XueRecord r = x.finish();

    // I2: the same run.
    CHECK(m.sim().now() == bare.sim().now());
    const std::vector<Counters> with = counts_of(m.sim()), without = counts_of(bare.sim());
    REQUIRE(with.size() == without.size());
    for (std::size_t i = 0; i < with.size(); ++i) CHECK(same(with[i], without[i]));

    // I3: every resource's bins sum to its counters; its flow balances bin by bin.
    REQUIRE(r.resources.size() == with.size());
    REQUIRE(!r.levels.empty());
    std::vector<Counters> sum(with.size());
    std::vector<std::uint64_t> held(with.size(), 0);
    std::vector<std::uint64_t> last_bin(with.size(), 0);
    std::size_t binned = 0;
    for (const rec::XueRecord::Row& row : r.levels[0]) {
        Counters& s = sum[row.resource];
        CHECK((s.cycles == 0 || row.bin > last_bin[row.resource]));   // sorted, one row a bin
        last_bin[row.resource] = row.bin;
        // A row's T is its domain's cycles in the bin: what an absent row's idle cycles are taken from.
        CHECK(row.cycles == r.domain_cycles(0, r.resources[row.resource].domain, row.bin, row.bin + 1));
        s.cycles += row.cycles;
        s.arrivals += row.arrivals;
        s.completions += row.completions;
        s.busy += row.busy;
        s.idle += row.idle;
        for (std::size_t k = 0; k < kStallCauses; ++k) s.stalls[k] += row.stalls[k];
        s.occupancy_integral += row.occupancy;
        if (!r.resources[row.resource].link)   // a component: one state a cycle
            CHECK(row.busy + row.idle + std::accumulate(row.stalls.begin(), row.stalls.end(), std::uint64_t{0}) == row.cycles);
        // A component's flow balances bin by bin. A link's level is sampled as its sender's cycles close,
        // and a crossing's receiver may pop after that within the bin, so a link balances at quiescence
        // (below), as report.hpp's flow balance does.
        CAPTURE(r.resources[row.resource].name);
        if (!r.resources[row.resource].link) CHECK(held[row.resource] + row.arrivals - row.completions == row.occupancy_end);
        held[row.resource] = row.occupancy_end;
        ++binned;
    }
    constexpr std::uint64_t kAll = ~std::uint64_t{0};
    for (std::size_t i = 0; i < with.size(); ++i) {
        CAPTURE(r.resources[i].name);
        // T and idle: the rows' own, and the absent bins' idle cycles from the clock (#715).
        const rec::XueRecord::Row all = r.counts(0, static_cast<std::uint32_t>(i), 0, kAll);
        CHECK(all.cycles == with[i].cycles);
        CHECK(all.idle == with[i].idle);
        CHECK(all.occupancy_end == with[i].occupancy);
        CHECK(sum[i].cycles <= with[i].cycles);
        CHECK(with[i].cycles - sum[i].cycles == with[i].idle - sum[i].idle);   // the absent bins: idle only
        CHECK(sum[i].arrivals == with[i].arrivals);
        CHECK(sum[i].completions == with[i].completions);
        CHECK(sum[i].busy == with[i].busy);
        CHECK(sum[i].stalls == with[i].stalls);
        CHECK(sum[i].occupancy_integral == with[i].occupancy_integral);
        CHECK(held[i] == with[i].occupancy);
        CHECK(sum[i].arrivals - sum[i].completions == with[i].occupancy);   // at quiescence, a link too
    }
    CHECK(binned > r.resources.size());   // more than one bin each: the run spans many
    // Sparse (#715): most resources idle through most bins, and those get no row.
    CHECK(binned < r.resources.size() * (r.end_ps / r.bin_ps + 1) / 2);

    // The pyramid: every level sums to the same, its rows' T the clock's; the top has one bin.
    for (std::size_t k = 1; k < r.levels.size(); ++k) {
        CAPTURE(k);
        std::vector<std::uint64_t> busy(with.size(), 0), comp(with.size(), 0);
        for (const auto& row : r.levels[k]) {
            busy[row.resource] += row.busy;
            comp[row.resource] += row.completions;
            const std::uint64_t stalled = std::accumulate(row.stalls.begin(), row.stalls.end(), std::uint64_t{0});
            CHECK(row.cycles == r.domain_cycles(k, r.resources[row.resource].domain, row.bin, row.bin + 1));
            CHECK(row.busy + row.idle + stalled == row.cycles);
        }
        for (std::size_t i = 0; i < with.size(); ++i) {
            CHECK(busy[i] == with[i].busy);
            CHECK(comp[i] == with[i].completions);
            const rec::XueRecord::Row all = r.counts(k, static_cast<std::uint32_t>(i), 0, kAll);
            CHECK(all.cycles == with[i].cycles);
            CHECK(all.idle == with[i].idle);
            CHECK(all.stalls == with[i].stalls);
            CHECK(all.occupancy == with[i].occupancy_integral);
            CHECK(all.occupancy_end == with[i].occupancy);
        }
    }
    for (const auto& row : r.levels.back()) CHECK(row.bin == 0);
    CHECK((std::uint64_t{1} << (r.levels.size() - 1)) >= r.end_ps / r.bin_ps + 1);

    // The blocks: every resource names its structure record block (step 1).
    for (const auto& res : r.resources) CHECK(!res.block.empty());
}

TEST_CASE("XUE series: the record round-trips, and a zero bin is refused", "[cycle][dmm][xue]") {
    const pf::DeviceSpecification d = deck("kpu_dmm_1x1.json");
    DmmMachine m(d, add_program(d, 16), {});
    XueRecorder x(m.sim(), 2000);
    REQUIRE(m.sim().run_until_idle(kLimit));
    const rec::XueRecord r = x.finish();
    const std::string dir = (std::filesystem::temp_directory_path() / "kpu_xue_roundtrip").string();
    std::filesystem::remove_all(dir);
    rec::write_xue(r, dir);
    const rec::XueRecord b = rec::read_xue(dir);
    CHECK(b.bin_ps == r.bin_ps);
    CHECK(b.end_ps == r.end_ps);
    CHECK(b.stall_names == r.stall_names);
    REQUIRE(b.resources.size() == r.resources.size());
    for (std::size_t i = 0; i < r.resources.size(); ++i) {
        CHECK(b.resources[i].block == r.resources[i].block);
        CHECK(b.resources[i].link == r.resources[i].link);
    }
    REQUIRE(b.levels.size() == r.levels.size());
    for (std::size_t k = 0; k < r.levels.size(); ++k) {
        REQUIRE(b.levels[k].size() == r.levels[k].size());
        for (std::size_t i = 0; i < r.levels[k].size(); ++i) {
            const auto &p = r.levels[k][i], &q = b.levels[k][i];
            CHECK((p.resource == q.resource && p.bin == q.bin && p.cycles == q.cycles && p.busy == q.busy &&
                   p.stalls == q.stalls && p.occupancy == q.occupancy && p.occupancy_end == q.occupancy_end));
        }
    }
    REQUIRE(b.clocks.size() == r.clocks.size());
    for (std::size_t k = 0; k < r.clocks.size(); ++k) {
        REQUIRE(b.clocks[k].size() == r.clocks[k].size());
        for (std::size_t i = 0; i < r.clocks[k].size(); ++i) {
            const auto &p = r.clocks[k][i], &q = b.clocks[k][i];
            CHECK((p.domain == q.domain && p.bin == q.bin && p.cycles == q.cycles));
        }
    }

    // Version 4 (#715): only level 0 is stored, its rows without T or idle and each column at its narrowest
    // width; the reader built the coarser levels compared above.
    REQUIRE(r.levels.size() > 1);
    nlohmann::json manifest;
    {
        std::ifstream in(dir + "/manifest.json");   // closed before the directory is removed (Windows)
        manifest = nlohmann::json::parse(in);
    }
    CHECK(manifest.at("version") == 4);
    CHECK_FALSE(manifest.contains("levels"));
    CHECK(manifest.at("rows").at("rows") == r.levels[0].size());
    CHECK(manifest.at("clocks").at("rows") == r.clocks[0].size());
    std::set<std::string> files;
    for (const auto& e : std::filesystem::directory_iterator(dir)) files.insert(e.path().filename().string());
    CHECK(files == std::set<std::string>{"manifest.json", "rows.bin", "clocks.bin"});
    std::map<std::string, std::string> dtype;
    for (const auto& c : manifest.at("rows").at("columns")) dtype[c.at("name")] = c.at("dtype");
    CHECK(dtype.count("cycles") == 0);
    CHECK(dtype.count("idle") == 0);
    CHECK(dtype.at("busy") == "u8");      // a 2 ns bin holds a few cycles
    CHECK(dtype.at("stall4") == "u8");
    CHECK(dtype.at("bin") != "u64");
    std::filesystem::remove_all(dir);

    Simulator sim;
    CHECK_THROWS_WITH(XueRecorder(sim, 0), ContainsSubstring("bins must be at least 1 ps"));
}

TEST_CASE("XUE record: an unsigned column takes the narrowest width that holds it, and reads back whole (#715)",
          "[cycle][xue]") {
    namespace col = rec::columnar;
    const std::vector<std::pair<std::vector<std::uint64_t>, std::string>> cases = {
        {{}, "u8"}, {{0, 255}, "u8"}, {{256}, "u16"}, {{0xFFFF}, "u16"}, {{0x10000, 3}, "u32"},
        {{0xFFFFFFFFull}, "u32"}, {{0x100000000ull, 0}, "u64"}, {{~std::uint64_t{0}}, "u64"}};
    const std::string dir = (std::filesystem::temp_directory_path() / "kpu_xue_uint").string();
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    for (const auto& [values, want] : cases) {
        CAPTURE(want, values.size());
        col::Table t;
        t.file = "t.bin";
        t.rows = values.size();
        col::put_uint(t, "x", values);
        CHECK(t.cols.at(0).dtype == want);
        const auto entry = col::write_table(t, dir);
        CHECK(col::read_uint(entry, col::slurp(dir + "/t.bin"), "x", values.size()) == values);
    }
    // A column of another type is refused, not reinterpreted.
    col::Table t;
    t.file = "f.bin";
    t.rows = 1;
    t.put("x", "f64", std::vector<double>{1.0});
    const auto entry = col::write_table(t, dir);
    CHECK_THROWS_WITH(col::read_uint(entry, col::slurp(dir + "/f.bin"), "x", 1), ContainsSubstring("not an unsigned integer"));
    std::filesystem::remove_all(dir);
}

namespace {
// Busy on every third cycle, idle otherwise: something to count.
struct Ticker : Component {
    using Component::Component;
    void evaluate(Cycle now) override {
        if (now % 3 == 0) counters().busy();
    }
    bool idle() const override { return true; }
};
}  // namespace

TEST_CASE("XUE series: each bin holds exactly the edges of its time, in every clock domain", "[cycle][xue]") {
    // An edge at time t counts in bin t / bin_ps: a bin's cycles are its domain's edges in
    // [b * bin_ps, (b + 1) * bin_ps), for a 1 GHz domain and a 3.2 GHz one (312.5 ps edges).
    Simulator sim;
    Domain& a = sim.add_domain(Domain::from_ghz("a", 1.0));
    Domain& b = sim.add_domain(Domain::from_ghz("b", 3.2));
    sim.add<Ticker>("ta", a);
    sim.add<Ticker>("tb", b);
    sim.set_deadlock_window(0);
    const Picoseconds bin = 2500;
    XueRecorder x(sim, bin);
    while (sim.now() < 40'000) sim.step();
    const rec::XueRecord r = x.finish();
    const Domain* dom[] = {&a, &b};
    std::map<std::pair<std::uint32_t, std::uint64_t>, std::uint64_t> want;
    for (std::uint32_t i = 0; i < 2; ++i)
        for (Cycle n = 0; n < dom[i]->cycle(); ++n) ++want[{i, dom[i]->edge(n) / bin}];
    // The clocks hold each domain's edges per bin (resource i is in domain i here); a resource's T in a
    // bin is its domain's, with a row or without one.
    std::map<std::pair<std::uint32_t, std::uint64_t>, std::uint64_t> clk, got;
    for (const auto& c : r.clocks[0]) clk[{c.domain, c.bin}] = c.cycles;
    CHECK(clk == want);
    for (const auto& [key, n] : want) got[key] = r.counts(0, key.first, key.second, key.second + 1).cycles;
    CHECK(got == want);
    // And the busy cycles: every third edge of each domain.
    std::uint64_t busy = 0;
    for (const auto& row : r.levels[0]) busy += row.busy;
    CHECK(busy == (a.cycle() + 2) / 3 + (b.cycle() + 2) / 3);
    // Sparse (#715): a row only where its ticker was busy; a bin of idle edges has none.
    for (const auto& row : r.levels[0]) CHECK(row.busy > 0);
}

namespace {
// Never busy, never holding: idle every cycle.
struct Sleeper : Component {
    using Component::Component;
    void evaluate(Cycle) override {}
    bool idle() const override { return true; }
};
}  // namespace

TEST_CASE("XUE series: a resource idle through a bin has no row, and its idle cycles are the clock's (#715)",
          "[cycle][xue]") {
    Simulator sim;
    Domain& a = sim.add_domain(Domain::from_ghz("a", 1.0));
    sim.add<Sleeper>("idle", a);
    sim.add<Ticker>("ticks", a);
    sim.set_deadlock_window(0);
    XueRecorder x(sim, 1000);   // one edge a bin
    while (sim.now() < 30'000) sim.step();
    const rec::XueRecord r = x.finish();
    REQUIRE(r.resources.size() == 2);
    // The sleeper: no row at any level, yet its counts are its domain's every cycle, all idle.
    for (const auto& level : r.levels)
        for (const auto& row : level) CHECK(row.resource != 0);
    for (std::size_t k = 0; k < r.levels.size(); ++k) {
        const rec::XueRecord::Row s = r.counts(k, 0, 0, ~std::uint64_t{0});
        CHECK(s.cycles == a.cycle());
        CHECK(s.idle == a.cycle());
        CHECK(s.busy == 0);
    }
    // The ticker: a row only in its busy bins, every third; the window between them counts idle.
    std::size_t rows = 0;
    for (const auto& row : r.levels[0]) rows += row.resource == 1;
    CHECK(rows == (a.cycle() + 2) / 3);
    const rec::XueRecord::Row w = r.counts(0, 1, 0, 9);   // edges 0..8: busy at 0, 3, 6
    CHECK(w.cycles == 9);
    CHECK(w.busy == 3);
    CHECK(w.idle == 6);
    // And the record keeps it through a write and a read.
    const std::string dir = (std::filesystem::temp_directory_path() / "kpu_xue_sparse").string();
    std::filesystem::remove_all(dir);
    rec::write_xue(r, dir);
    const rec::XueRecord b = rec::read_xue(dir);
    CHECK(b.counts(0, 0, 0, ~std::uint64_t{0}).idle == a.cycle());
    CHECK(b.counts(0, 1, 0, 9).idle == 6);
    std::filesystem::remove_all(dir);
}

TEST_CASE("XUE state runs: each component's runs tile its cycles, by state and cause, exactly", "[cycle][dmm][xue]") {
    // Step 3a (debug-server-hierarchy-views.md §3.3): a component's one state a cycle, as runs.
    const pf::DeviceSpecification d = deck("kpu_dmm_2x2.json");
    const DmmProgram prog = add_program(d, 32);
    DmmMachine bare(d, prog, {});
    REQUIRE(bare.sim().run_until_idle(kLimit));
    DmmMachine m(d, prog, {});
    XueRecorder x(m.sim(), 5000, XueRecorder::Options{true});
    REQUIRE(m.sim().run_until_idle(kLimit));
    const rec::XueRecord r = x.finish();
    REQUIRE(r.has_states);
    CHECK(m.sim().now() == bare.sim().now());   // I2, with the cycle hook too

    const std::vector<Counters> c = counts_of(m.sim());
    std::vector<Counters> sum(c.size());
    std::vector<const rec::XueRecord::StateRun*> last(c.size(), nullptr);
    for (const auto& run : r.states) {
        CAPTURE(r.resources[run.resource].name);
        REQUIRE(!r.resources[run.resource].link);   // links have no state
        CHECK(run.cycles > 0);
        CHECK(run.to_ps > run.from_ps);
        if (const auto* p = last[run.resource]) {
            CHECK(p->to_ps == run.from_ps);   // contiguous
            CHECK((p->state != run.state || p->cause != run.cause));   // maximal: a run ends where the state changes
        }
        last[run.resource] = &run;
        Counters& s = sum[run.resource];
        s.cycles += run.cycles;
        if (run.state == static_cast<std::uint8_t>(State::Busy)) s.busy += run.cycles;
        else if (run.state == static_cast<std::uint8_t>(State::Idle)) s.idle += run.cycles;
        else s.stalls[run.cause] += run.cycles;
    }
    std::size_t components = 0;
    for (std::size_t i = 0; i < c.size(); ++i) {
        if (r.resources[i].link) continue;
        ++components;
        CAPTURE(r.resources[i].name);
        CHECK(sum[i].cycles == c[i].cycles);
        CHECK(sum[i].busy == c[i].busy);
        CHECK(sum[i].idle == c[i].idle);
        CHECK(sum[i].stalls == c[i].stalls);
    }
    CHECK(components > 0);
    CHECK(r.states.size() > components);   // states change: more than one run each

    // And the runs round-trip.
    const std::string dir = (std::filesystem::temp_directory_path() / "kpu_xue_states").string();
    std::filesystem::remove_all(dir);
    rec::write_xue(r, dir);
    const rec::XueRecord b = rec::read_xue(dir);
    REQUIRE(b.has_states);
    REQUIRE(b.states.size() == r.states.size());
    for (std::size_t i = 0; i < r.states.size(); ++i) {
        const auto &p = r.states[i], &q = b.states[i];
        CHECK((p.resource == q.resource && p.from_ps == q.from_ps && p.to_ps == q.to_ps && p.cycles == q.cycles &&
               p.state == q.state && p.cause == q.cause));
    }
    std::filesystem::remove_all(dir);
}

TEST_CASE("XUE state runs: a recorder without states leaves another's cycle hook; a malformed run is refused",
          "[cycle][xue]") {
    // CodeRabbit on #672.
    Simulator sim;
    Domain& a = sim.add_domain(Domain::from_ghz("a", 1.0));
    sim.add<Ticker>("ta", a);
    sim.set_deadlock_window(0);
    std::size_t seen = 0;
    sim.set_cycle_hook([&](const Component&, State, Stall, Picoseconds, Picoseconds) { ++seen; });
    {
        XueRecorder x(sim, 1000);   // no states: the cycle hook is not its own
        while (sim.now() < 5000) sim.step();
        (void)x.finish();
    }
    REQUIRE(sim.has_cycle_hook());
    const std::size_t before = seen;
    sim.step();
    CHECK(seen > before);   // the observer still gets its cycles

    // A state run the reader must refuse: a state outside idle, busy and stalled.
    Simulator s2;
    Domain& b = s2.add_domain(Domain::from_ghz("b", 1.0));
    s2.add<Ticker>("tb", b);
    s2.set_deadlock_window(0);
    XueRecorder y(s2, 1000, XueRecorder::Options{true});
    while (s2.now() < 5000) s2.step();
    const rec::XueRecord r = y.finish();
    const std::string dir = (std::filesystem::temp_directory_path() / "kpu_xue_badstate").string();
    std::filesystem::remove_all(dir);
    rec::write_xue(r, dir);
    std::string m;
    {   // closed before the files are removed: Windows will not delete an open file
        std::ifstream in(dir + "/manifest.json");
        m.assign(std::istreambuf_iterator<char>(in), {});
    }
    const auto t = m.find("\"name\": \"state\"");
    REQUIRE(t != std::string::npos);
    const auto off = m.find("\"offset\": ", t);
    const std::size_t at = std::stoull(m.substr(off + 10));
    std::fstream f(dir + "/states.bin", std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(static_cast<std::streamoff>(at));
    f.put(static_cast<char>(255));
    f.close();
    CHECK_THROWS_WITH(rec::read_xue(dir), ContainsSubstring("is malformed (state 255"));
    std::filesystem::remove_all(dir);
}

TEST_CASE("XUE series: a component added after recording starts is refused, naming it", "[cycle][xue]") {
    // CodeRabbit on #672: the cycle hook met a component the recorder never indexed and threw out_of_range.
    Simulator sim;
    Domain& a = sim.add_domain(Domain::from_ghz("a", 1.0));
    sim.add<Ticker>("ta", a);
    sim.set_deadlock_window(0);
    {
        XueRecorder x(sim, 1000, XueRecorder::Options{true});
        sim.step();
        sim.add<Ticker>("late", a);
        CHECK_THROWS_WITH(sim.step(), ContainsSubstring("component late was added after recording started"));
    }
    Simulator s2;
    Domain& b = s2.add_domain(Domain::from_ghz("b", 1.0));
    s2.add<Ticker>("tb", b);
    s2.set_deadlock_window(0);
    XueRecorder y(s2, 1000);   // no states: the bins would miss its counts
    s2.step();
    s2.add<Ticker>("late", b);
    s2.step();
    CHECK_THROWS_WITH(y.finish(), ContainsSubstring("1 components or links were added after recording started"));
}

TEST_CASE("XUE state runs: a window keeps exactly the cycles that start in it", "[cycle][xue]") {
    Simulator sim;
    Domain& a = sim.add_domain(Domain::from_ghz("a", 1.0));
    Domain& b = sim.add_domain(Domain::from_ghz("b", 3.2));
    sim.add<Ticker>("ta", a);
    sim.add<Ticker>("tb", b);
    sim.set_deadlock_window(0);
    const Picoseconds from = 7000, to = 19'000;
    XueRecorder x(sim, 2500, XueRecorder::Options{true, from, to});
    while (sim.now() < 40'000) sim.step();
    const rec::XueRecord r = x.finish();
    const Domain* dom[] = {&a, &b};
    for (std::uint32_t i = 0; i < 2; ++i) {
        std::uint64_t want = 0, busy = 0;
        for (Cycle n = 0; n < dom[i]->cycle(); ++n)
            if (dom[i]->edge(n) >= from && dom[i]->edge(n) < to) {
                ++want;
                if (n % 3 == 0) ++busy;
            }
        std::uint64_t got = 0, got_busy = 0;
        for (const auto& run : r.states)
            if (run.resource == i) {
                CHECK(run.from_ps >= from);
                CHECK(run.from_ps < to);
                got += run.cycles;
                if (run.state == static_cast<std::uint8_t>(State::Busy)) got_busy += run.cycles;
            }
        CAPTURE(i);
        CHECK(got == want);
        CHECK(got_busy == busy);
    }
    CHECK(r.states_from_ps == from);
    CHECK(r.states_to_ps == to);
    Simulator s2;
    CHECK_THROWS_WITH(XueRecorder(s2, 1000, XueRecorder::Options{true, 5000, 5000}), ContainsSubstring("an empty state window"));
}

TEST_CASE("XUE series: a second recorder, a reset, and duplicate domain names are refused", "[cycle][xue]") {
    // CodeRabbit on #673.
    {   // one step hook: a second recorder would silently take it
        Simulator sim;
        Domain& a = sim.add_domain(Domain::from_ghz("a", 1.0));
        sim.add<Ticker>("ta", a);
        XueRecorder x(sim, 1000);
        CHECK_THROWS_WITH(XueRecorder(sim, 1000), ContainsSubstring("step hook is taken"));
    }
    {   // a reset while recording would subtract the old baselines from the new counts
        Simulator sim;
        Domain& a = sim.add_domain(Domain::from_ghz("a", 1.0));
        sim.add<Ticker>("ta", a);
        sim.set_deadlock_window(0);
        XueRecorder x(sim, 1000);
        while (sim.now() < 5000) sim.step();
        sim.reset();
        CHECK_THROWS_WITH(sim.step(), ContainsSubstring("reset while it recorded"));
    }
    {   // the record keys domains by name
        Simulator sim;
        Domain& a = sim.add_domain(Domain::from_ghz("clk", 1.0));
        Domain& b = sim.add_domain(Domain::from_ghz("clk", 2.0));
        sim.add<Ticker>("ta", a);
        sim.add<Ticker>("tb", b);
        XueRecorder x(sim, 1000);
        CHECK_THROWS_WITH(sim.step(), ContainsSubstring("two clock domains named clk"));
    }
}

TEST_CASE("XUE record: a huge run's pyramid ends, and malformed bundles are refused", "[cycle][xue]") {
    rec::XueRecord r;
    r.bin_ps = 1;
    r.end_ps = std::uint64_t{1} << 63;   // 2^63 + 1 bins: a span counter would wrap
    r.levels.assign(1, {});
    r.build_pyramid();
    CHECK(r.levels.size() == 65);   // 2^63 + 1 bins: 64 halvings to one

    // A valid bundle, then each malformation the reader must refuse.
    rec::XueRecord ok;
    ok.bin_ps = 1000;
    ok.end_ps = 5000;
    for (std::size_t s = 0; s < kStallCauses; ++s) ok.stall_names.push_back(to_string(static_cast<Stall>(s)));
    ok.domains.push_back({"kpu", 1000.0});
    ok.resources.push_back({"d/x", "x", 0, false});
    ok.levels.assign(1, {});
    ok.build_pyramid();
    const std::string dir = (std::filesystem::temp_directory_path() / "kpu_xue_bad").string();
    const auto with = [&](const std::string& from, const std::string& to) {
        std::filesystem::remove_all(dir);
        rec::write_xue(ok, dir);
        std::ifstream in(dir + "/manifest.json");
        std::string m((std::istreambuf_iterator<char>(in)), {});
        const auto at = m.find(from);
        REQUIRE(at != std::string::npos);
        m.replace(at, from.size(), to);
        std::ofstream(dir + "/manifest.json") << m;
    };
    with("\"bin_ps\": 1000", "\"bin_ps\": 0");
    CHECK_THROWS_WITH(rec::read_xue(dir), ContainsSubstring("bin_ps is 0"));
    with("\"stalls\": [", "\"stalls\": [], \"x\": [");
    CHECK_THROWS_WITH(rec::read_xue(dir), ContainsSubstring("0 stall names, not 5"));
    with("\"domain\": 0", "\"domain\": 1");
    CHECK_THROWS_WITH(rec::read_xue(dir), ContainsSubstring("of domain 1, past the 1 domains"));
    // A domain past 32 bits is refused, not wrapped to 0 (CodeRabbit on #673).
    with("\"domain\": 0", "\"domain\": 4294967296");
    CHECK_THROWS_WITH(rec::read_xue(dir), ContainsSubstring("of domain 4294967296, past the 1 domains"));
    // A clock of a domain the record lacks, or a record without level 0's rows or clocks (#715).
    ok.clocks[0].push_back({0, 0, 1});
    with("\"clocks\": {", "\"clockz\": {");
    CHECK_THROWS_WITH(rec::read_xue(dir), ContainsSubstring("clocks"));
    with("\"rows\": {", "\"rowz\": {");
    CHECK_THROWS_WITH(rec::read_xue(dir), ContainsSubstring("rows"));
    with("\"version\": 4", "\"version\": 3");   // version 3 stored every level: run it again
    CHECK_THROWS_WITH(rec::read_xue(dir), ContainsSubstring("is .xue version 3"));
    rec::XueRecord badc = ok;
    badc.clocks[0][0].domain = 2;
    CHECK_THROWS_WITH(rec::write_xue(badc, dir + "_w"), ContainsSubstring("clock of domain 2, past the 1 domains"));
    badc = ok;
    badc.clocks.clear();
    CHECK_THROWS_WITH(rec::write_xue(badc, dir + "_w"), ContainsSubstring("has no level 0"));
    badc = ok;
    badc.levels.clear();
    CHECK_THROWS_WITH(rec::write_xue(badc, dir + "_w"), ContainsSubstring("has no level 0"));
    // A row or clock past the run's last bin: the top level would not be one bin (#715, fix 3). The writer
    // refuses it, and so does the reader of a bundle whose end_ps was cut short.
    badc = ok;
    badc.clocks[0][0].bin = 6;   // end_ps 5000, bins of 1000: the last is 5
    CHECK_THROWS_WITH(rec::write_xue(badc, dir + "_w"), ContainsSubstring("clock in bin 6, past the run's last, 5"));
    badc = ok;
    badc.levels[0].push_back({});
    badc.levels[0][0].bin = 6;
    CHECK_THROWS_WITH(rec::write_xue(badc, dir + "_w"), ContainsSubstring("row in bin 6, past the run's last, 5"));
    {
        rec::XueRecord late = ok;
        late.clocks[0] = {{0, 5, 1}};
        rec::XueRecord::Row row;
        row.bin = 5;
        row.busy = 1;
        late.levels[0] = {row};
        std::filesystem::remove_all(dir);
        rec::write_xue(late, dir);
        const rec::XueRecord b = rec::read_xue(dir);
        REQUIRE(b.levels.size() == 4);   // bins 0..5: 5, 2, 1, 0
        REQUIRE(b.levels.back().size() == 1);
        CHECK(b.levels.back()[0].busy == 1);
        CHECK(b.levels.back()[0].cycles == 1);
        std::string m;
        {
            std::ifstream in(dir + "/manifest.json");
            m.assign(std::istreambuf_iterator<char>(in), {});
        }
        m.replace(m.find("\"end_ps\": 5000"), 14, "\"end_ps\": 4999");   // the last bin is 4
        std::ofstream(dir + "/manifest.json") << m;
        CHECK_THROWS_WITH(rec::read_xue(dir), ContainsSubstring("clock in bin 5, past the run's last, 4"));
    }
    ok.clocks[0].clear();
    // A row busy or stalled past its domain's clock is refused, its counts checked one by one so a sum
    // that wraps past 2^64 cannot pass (#715's review).
    {
        rec::XueRecord over = ok;
        over.clocks[0].push_back({0, 0, 10});
        rec::XueRecord::Row row;
        row.resource = 0;
        row.bin = 0;
        row.stalls[0] = ~std::uint64_t{0};
        row.stalls[1] = 2;
        over.levels[0].push_back(row);
        std::filesystem::remove_all(dir + "_o");
        rec::write_xue(over, dir + "_o");
        CHECK_THROWS_WITH(rec::read_xue(dir + "_o"), ContainsSubstring("stall0 cycles, past the 10"));
        over.levels[0][0].stalls = {};
        over.levels[0][0].busy = 11;
        rec::write_xue(over, dir + "_o");
        CHECK_THROWS_WITH(rec::read_xue(dir + "_o"), ContainsSubstring("11 busy cycles, past the 10"));
        std::filesystem::remove_all(dir + "_o");
    }
    // The last bin, 2^64 - 1: its clock is looked up exactly, not as [b, b + 1), which wraps (#719's review).
    {
        rec::XueRecord last = ok;
        last.bin_ps = 1;
        last.end_ps = ~std::uint64_t{0};   // the bin is the run's last
        last.levels.assign(1, {});
        last.clocks.assign(1, {{0, ~std::uint64_t{0}, 1}});
        rec::XueRecord::Row row;
        row.bin = ~std::uint64_t{0};
        row.busy = 1;
        last.levels[0].push_back(row);
        std::filesystem::remove_all(dir + "_l");
        rec::write_xue(last, dir + "_l");
        const rec::XueRecord b = rec::read_xue(dir + "_l");
        REQUIRE(b.levels.at(0).size() == 1);
        CHECK(b.levels[0][0].cycles == 1);
        CHECK(b.levels[0][0].idle == 0);
        CHECK(b.clock_at(0, 0, ~std::uint64_t{0}) == 1);
        CHECK(b.clock_at(0, 0, 0) == 0);
        std::filesystem::remove_all(dir + "_l");
    }
    // A run's totals past 2^64: a coarser level's sum would wrap, so the reader refuses them (#722's review).
    {
        rec::XueRecord wrap = ok;
        wrap.bin_ps = 1;
        wrap.end_ps = 1;
        wrap.clocks.assign(1, {{0, 0, ~std::uint64_t{0}}, {0, 1, 1}});
        wrap.levels.assign(1, {});
        std::filesystem::remove_all(dir + "_v");
        rec::write_xue(wrap, dir + "_v");
        CHECK_THROWS_WITH(rec::read_xue(dir + "_v"), ContainsSubstring("domain 0's clocks sum past 2^64"));
        wrap.clocks.assign(1, {{0, 0, 1}, {0, 1, 1}});
        rec::XueRecord::Row a, b;
        a.occupancy = ~std::uint64_t{0};
        b.bin = 1;
        b.occupancy = 1;
        wrap.levels[0] = {a, b};
        rec::write_xue(wrap, dir + "_v");
        CHECK_THROWS_WITH(rec::read_xue(dir + "_v"), ContainsSubstring("resource 0's occupancy sum past 2^64"));
        wrap.levels[0][1].occupancy = 0;   // the largest that fits reads, and its top level holds it whole
        rec::write_xue(wrap, dir + "_v");
        const rec::XueRecord got = rec::read_xue(dir + "_v");
        CHECK(got.levels.back().at(0).occupancy == ~std::uint64_t{0});
        CHECK(got.levels.back()[0].cycles == 2);
        std::filesystem::remove_all(dir + "_v");
    }
    // A manifest that is not an object, or whose format is not a string, is a RecordError too.
    std::filesystem::remove_all(dir);
    rec::write_xue(ok, dir);
    std::ofstream(dir + "/manifest.json") << "[]";
    CHECK_THROWS_AS(rec::read_xue(dir), rec::RecordError);
    std::ofstream(dir + "/manifest.json") << R"({"format": 7})";
    CHECK_THROWS_AS(rec::read_xue(dir), rec::RecordError);
    // The writer refuses a resource past the domains too.
    rec::XueRecord bad = ok;
    bad.resources[0].domain = 3;
    CHECK_THROWS_WITH(rec::write_xue(bad, dir + "_w"), ContainsSubstring("of domain 3, past the 1 domains"));
    // And reports a manifest it could not write (here a directory stands where the file goes).
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir + "/manifest.json");
    CHECK_THROWS_WITH(rec::write_xue(ok, dir), ContainsSubstring("manifest.json"));
    std::filesystem::remove_all(dir);
    std::filesystem::remove_all(dir + "_w");
}

namespace {
// Throws on cycle `at` of its domain, in evaluate() or in check(): a run that fails mid-step (#734).
struct Bomb : Component {
    Bomb(std::string n, Domain& d, Cycle at, bool in_check) : Component(std::move(n), d), at_(at), in_check_(in_check) {}
    void evaluate(Cycle now) override {
        if (!in_check_ && now == at_) throw std::runtime_error("boom in evaluate");
    }
    void check(Cycle now) const override {
        if (in_check_ && now == at_) throw std::runtime_error("boom in check");
    }
    bool idle() const override { return true; }
    Cycle at_;
    bool in_check_;
};
}  // namespace

TEST_CASE("A run that fails mid-step keeps every count its domain's clock, so its XUE series closes (#734)",
          "[cycle][xue]") {
    // Domain a, with a link, is clocked first at every edge; the bomb is in domain b, at the same edges. When
    // b fails, a has advanced: its link must close the cycle too, or the recorder's last bin finds the link a
    // cycle short of its clock, and that error, not the run's, is what a run reports.
    for (const bool in_check : {false, true}) {
        CAPTURE(in_check);
        Simulator sim;
        Domain& a = sim.add_domain(Domain::from_ghz("a", 1.0));
        Domain& b = sim.add_domain(Domain::from_ghz("b", 1.0));
        Ticker& x = sim.add<Ticker>("x", a);
        Ticker& y = sim.add<Ticker>("y", a);
        LinkBase& l = sim.link<int>("x->y", x, y, 2);
        sim.add<Bomb>("bomb", b, Cycle{7}, in_check);
        sim.set_deadlock_window(0);
        XueRecorder rec(sim, 1000);
        CHECK_THROWS_WITH([&] { while (sim.step()) {} }(), ContainsSubstring("boom"));
        CHECK(l.counts().cycles == a.cycle());
        CHECK(x.counts().cycles == a.cycle());
        sim.for_each_component([&](const Component& c) { CHECK(c.counts().cycles == c.domain().cycle()); });
        const rec::XueRecord r = rec.finish();   // threw before the fix: "x->y closed 0 cycles in bin 7"
        std::uint32_t link = 0;
        while (link < r.resources.size() && r.resources[link].name != "x->y") ++link;
        REQUIRE(link < r.resources.size());
        CHECK(r.counts(0, link, 0, ~std::uint64_t{0}).cycles == a.cycle());   // the link's bins sum to its clock
    }
}

TEST_CASE("A domain that fails in its checks still traces the cycle it counted (#734's review)", "[cycle][xue]") {
    // The bomb's check fails on cycle 7, after its domain counted it: the domain advances to 8, so its clock
    // track must hold cycles 0..7, one counter event each, or the trace ends a cycle short of the counts.
    Tracer t;
    Simulator sim;
    sim.attach(t);
    sim.add_domain(Domain::from_ghz("a", 1.0));
    Domain& b = sim.add_domain(Domain::from_ghz("b", 1.0));
    sim.add<Bomb>("bomb", b, Cycle{7}, true);
    sim.set_deadlock_window(0);
    CHECK_THROWS_WITH([&] { while (sim.step()) {} }(), ContainsSubstring("boom in check"));
    REQUIRE(b.cycle() == 8);
    const std::string path = (std::filesystem::temp_directory_path() / "kpu_bomb_trace.json").string();
    t.write(path);
    std::ifstream in(path);
    const std::string json((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    std::filesystem::remove(path);
    std::size_t n = 0;
    for (auto at = json.find(R"("name":"b","ts":)"); at != std::string::npos; at = json.find(R"("name":"b","ts":)", at + 1)) ++n;
    CHECK(n == b.cycle());
    CHECK_THAT(json, ContainsSubstring(R"("args":{"cycle":7}})"));
}
