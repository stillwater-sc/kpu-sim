// ============================================================================
// tests/program/test_dflow_mesh.cpp
// The shared tile-flow record's version 7 for programs bound to a mesh (docs/plans/dflow-v7-level2.md, step 1):
// a hand-built record round-trips; the writer refuses a broken reference; and the record it writes is
// the fixture dflow_check.py checks (CTest dflow_mesh_check) and breaks (dflow_mesh_selftest).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <nlohmann/json.hpp>

#include <sw/kpu/program/csp/distributed_record.hpp>
#include <sw/kpu/program/csp/gen/distributed_elementwise.hpp>
#include <sw/kpu/program/csp/gen/distributed_gather.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/record/dflow_mesh.hpp>
#include <sw/kpu/program/record/tile_flow_record.hpp>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>

using namespace sw::kpu::program::record;
using Catch::Matchers::ContainsSubstring;
using R = DflowMeshRecord;

namespace {

std::uint8_t kind(const char* k) {
    const auto& v = dflow7_event_kinds();
    for (std::size_t i = 0; i < v.size(); ++i)
        if (v[i] == k) return static_cast<std::uint8_t>(i);
    throw std::logic_error(k);
}
std::uint8_t layer(const char* l) {
    const auto& v = dflow7_layers();
    for (std::size_t i = 0; i < v.size(); ++i)
        if (v[i] == l) return static_cast<std::uint8_t>(i);
    throw std::logic_error(l);
}

// A gather of G[0,0] from DRAM (its index read and two row bursts under it), a hop east, a vector add on
// the Combiner, and its result.
R sample() {
    R r;
    r.producer = "kpu-sim test";
    r.run_id = "v7-sample";
    r.program_name = "sample";
    r.program_text = "csp 2\nprogram sample machine mesh(1x2) { }\n";
    r.clocks = {{"kpu", 1000.0}, {"dram", 312.5}};
    r.end_ps = 100'000;
    r.operands = {{"G", "fp32", "temp", 16, 16, 16, 16}, {"Z", "fp32", "out", 16, 16, 16, 16}};
    r.tiles = {{0, 0, 0}, {1, 0, 0}};
    // load G (dma), push G east (bm), feed G (bm), call add (cf)
    r.steps = {{0, 0, 0, 0, 1}, {1, 1, 0, 0, 2}, {2, 1, 1, 0, 3}, {5, 3, 1, 1, 4}};
    r.lanes = {{"d/mc[0]/dma[0]"}, {"d/l3[0]/bm[1]"}, {"d/l3[1]/bm[4]"}, {"d/cf[1]/streamer"}, {"d/cf[1]/combiner"},
               {"d/l3[0]"},        {"d/l3[1]"},       {"d/cf[1]/l2"}};
    const auto ev = [&](const char* k, std::uint32_t lane, std::uint32_t tile, std::uint64_t action, const char* src,
                        const char* dst, std::uint64_t from, std::uint64_t to) {
        R::Event e;
        e.kind = kind(k);
        e.lane = lane;
        e.tile = tile;
        e.action = action;
        e.src = src ? layer(src) : R::kNone8;
        e.dst = dst ? layer(dst) : R::kNone8;
        e.cycle = from;
        e.end = to;
        return e;
    };
    r.events.push_back(ev("DMA", 0, 0, 0, "dram", "l3", 1000, 20'000));
    R::Event idx = ev("INDEX", 0, 0, R::kNone64, "dram", nullptr, 1000, 4000);
    idx.parent = 0;
    r.events.push_back(idx);
    for (std::uint32_t k = 0; k < 2; ++k) {
        R::Event row = ev("DMA_ROW", 0, 0, R::kNone64, "dram", "l3", 5000 + k * 1000, 6000 + k * 1000);
        row.parent = 0;
        row.row = k;
        row.beat = 0;
        r.events.push_back(row);
    }
    R::Event hop = ev("MESH", 1, 0, 1, "l3", "l3", 21'000, 40'000);
    hop.src_addr = (std::uint64_t{0} << 32) | 0;
    hop.dst_addr = (std::uint64_t{1} << 32) | 0;
    r.events.push_back(hop);
    r.events.push_back(ev("BLOCK_MOVE", 2, 0, 2, "l3", "l2", 41'000, 50'000));
    r.events.push_back(ev("VECTOR", 3, 0, 3, "l2", "vec", 51'000, 60'000));
    r.events.push_back(ev("COMBINE", 4, 1, 3, "vec", "l2", 55'000, 70'000));
    // Version 8's causes (#1023): the tile down the chain, each gate opening as its waiter starts. Kinds and gates are
    // into dflow8_cause_kinds() (0 data) and dflow8_gates() (2 a, 10 data).
    r.causes_recorded = true;
    r.causes = {{0, 4, 0, 10, 1, 21'000}, {4, 5, 0, 10, 1, 41'000}, {5, 6, 0, 2, 1, 51'000}, {6, 7, 0, 10, 1, 55'000}};
    // Step 4b's residencies (#1023): G in node 0's L3 slot 0 from its first beat to the hop's read, in node 1's L3 slot 0,
    // then its L2 slot 0; Z in L2 slot 1, held to the end. Lanes 5..7 are the pools' blocks.
    r.residencies_recorded = true;
    r.residencies = {{5, 0, 0, layer("l3"), 5000, 20'000, 40'000, 0, 4},
                     {6, 0, 0, layer("l3"), 22'000, 40'000, 50'000, 4, 5},
                     {7, 0, 0, layer("l2"), 42'000, 50'000, 60'000, 5, 6},
                     {7, 1, 1, layer("l2"), 56'000, 70'000, R::kNone64, 7, R::kNone64}};
    return r;
}

}  // namespace

TEST_CASE(".dflow v7 mesh: a record round-trips, and is the fixture the checker reads", "[program][record][dflow7]") {
    const R r = sample();
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v7_sample";
    std::filesystem::remove_all(dir);
    write_dflow_mesh(r, dir);
    const R b = read_dflow_mesh(dir);
    CHECK(b.program_text == r.program_text);
    CHECK(b.end_ps == r.end_ps);
    REQUIRE(b.lanes.size() == r.lanes.size());
    CHECK(b.lanes[2].block == "d/l3[1]/bm[4]");
    REQUIRE(b.steps.size() == r.steps.size());
    CHECK(b.steps[3].kind == r.steps[3].kind);
    REQUIRE(b.events.size() == r.events.size());
    for (std::size_t i = 0; i < r.events.size(); ++i) {
        const auto &p = r.events[i], &q = b.events[i];
        CHECK((p.kind == q.kind && p.lane == q.lane && p.tile == q.tile && p.action == q.action && p.parent == q.parent &&
               p.src == q.src && p.dst == q.dst && p.cycle == q.cycle && p.end == q.end && p.row == q.row &&
               p.src_addr == q.src_addr && p.dst_addr == q.dst_addr));
    }
    CHECK(b.version == kDflowMeshVersion);
    CHECK(b.causes_recorded);
    REQUIRE(b.causes.size() == r.causes.size());
    for (std::size_t i = 0; i < r.causes.size(); ++i) {
        const auto &p = r.causes[i], &q = b.causes[i];
        CHECK((p.from == q.from && p.to == q.to && p.kind == q.kind && p.gate == q.gate && p.last == q.last && p.at == q.at));
    }
    CHECK(b.residencies_recorded);
    REQUIRE(b.residencies.size() == r.residencies.size());
    for (std::size_t i = 0; i < r.residencies.size(); ++i) {
        const auto &p = r.residencies[i], &q = b.residencies[i];
        CHECK((p.lane == q.lane && p.slot == q.slot && p.tile == q.tile && p.layer == q.layer && p.arrive == q.arrive &&
               p.ready == q.ready && p.release == q.release && p.writer == q.writer && p.reader == q.reader));
    }
}

TEST_CASE(".dflow v8 mesh: a record without residencies has none, and a malformed flag is refused (#1023 step 4b)",
          "[program][record][dflow7]") {
    // A version 8 record written before step 4b: no `residencies` key, no table.
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v8_no_residencies";
    std::filesystem::remove_all(dir);
    R r = sample();
    r.residencies_recorded = false;
    r.residencies.clear();
    write_dflow_mesh(r, dir);
    nlohmann::json m = nlohmann::json::parse(std::ifstream(dir + "/manifest.json"));
    CHECK(!m.contains("residencies"));
    CHECK(!m.at("tables").contains("residencies"));
    const R b = read_dflow_mesh(dir);
    CHECK(!b.residencies_recorded);
    CHECK(b.residencies.empty());
    m["residencies"] = "yes";
    std::ofstream(dir + "/manifest.json") << m.dump(2);
    CHECK_THROWS_WITH(read_dflow_mesh(dir), ContainsSubstring("`residencies` is not a boolean"));
    m["residencies"] = true;   // recorded, and no table
    std::ofstream(dir + "/manifest.json") << m.dump(2);
    CHECK_THROWS_AS(read_dflow_mesh(dir), RecordError);
    std::filesystem::remove_all(dir);
}

TEST_CASE(".dflow v8 mesh: a record from before the lane gate is still read (#1023 step 5)", "[program][record][dflow7]") {
    // Its gates are this list less `lane`, numbered alike; a cause on a gate past its own list is refused.
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v8_before_lane";
    std::filesystem::remove_all(dir);
    write_dflow_mesh(sample(), dir);
    nlohmann::json m = nlohmann::json::parse(std::ifstream(dir + "/manifest.json"));
    REQUIRE(m.at("gates").back() == "lane");
    m["gates"].erase(m["gates"].size() - 1);
    std::ofstream(dir + "/manifest.json") << m.dump(2);
    const R b = read_dflow_mesh(dir);
    CHECK(b.causes.size() == sample().causes.size());
    m["gates"].erase(m["gates"].size() - 1);   // two short: no list of version 8's
    std::ofstream(dir + "/manifest.json") << m.dump(2);
    CHECK_THROWS_WITH(read_dflow_mesh(dir), ContainsSubstring("gates are not version 8's"));
    std::filesystem::remove_all(dir);
    R r = sample();   // a lane cause, read under the list from before it
    r.causes[0].gate = 11;   // lane (cycle/cause.hpp)
    r.causes[0].kind = 0;    // data
    write_dflow_mesh(r, dir);
    m = nlohmann::json::parse(std::ifstream(dir + "/manifest.json"));
    m["gates"].erase(m["gates"].size() - 1);
    std::ofstream(dir + "/manifest.json") << m.dump(2);
    CHECK_THROWS_WITH(read_dflow_mesh(dir), ContainsSubstring("cause 0's gate 11 is past its 11 gates"));
    std::filesystem::remove_all(dir);
}

TEST_CASE(".dflow v8 mesh: a version 7 record is still read, with no causes (#1023)", "[program][record][dflow7]") {
    // A version 7 bundle: the sample as version 8 writes it, less what version 8 adds.
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v7_as_written";
    std::filesystem::remove_all(dir);
    write_dflow_mesh(sample(), dir);
    nlohmann::json m = nlohmann::json::parse(std::ifstream(dir + "/manifest.json"));
    m["version"] = 7;
    for (const char* k : {"causes", "cause_kinds", "gates"}) m.erase(k);
    m["tables"].erase("causes");
    std::filesystem::remove(dir + "/causes.bin");
    std::ofstream(dir + "/manifest.json") << m.dump(2);
    const R b = read_dflow_mesh(dir);
    CHECK(b.version == 7);
    CHECK(!b.causes_recorded);
    CHECK(b.causes.empty());
    CHECK(b.events.size() == sample().events.size());
    // A version 8 manifest without its causes is refused, as a version 7 one with them is not read for them.
    m["version"] = 8;
    std::ofstream(dir + "/manifest.json") << m.dump(2);
    CHECK_THROWS_AS(read_dflow_mesh(dir), RecordError);
    std::filesystem::remove_all(dir);
}

TEST_CASE(".dflow v7 mesh: the writer refuses a broken reference", "[program][record][dflow7]") {
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v7_bad";
    R r = sample();
    r.events[0].lane = 9;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("event 0's lane 9, past the lanes"));
    r = sample();
    r.events[2].end = r.events[2].cycle - 1;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("event 2 ends before it starts"));
    r = sample();
    r.steps[0].tile = 7;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("a step of tile 7"));
    // A record that declares more step kinds or processes than the writer emits is bounded by what it emits (CodeRabbit
    // on #968): a step of kind 8 or process 5, and an event of process 5, are refused.
    r = sample();
    r.declared_step_kinds = 9;
    r.steps[0].kind = 8;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("a step's kind or process"));
    r = sample();
    r.declared_processes = 6;
    r.steps[0].process = 5;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("a step's kind or process"));
    r = sample();
    r.declared_processes = 6;
    r.events[0].process = 5;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("event 0's process"));
    // Version 8's causes (#1023): each names two events, not one, of a kind and gate in its lists, and only a level
    // that records causes has any.
    r = sample();
    r.causes[0].from = 99;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("cause 0 names an event past the events"));
    r = sample();
    r.causes[1].from = r.causes[1].to;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("cause 1 is an event's own cause"));
    r = sample();
    r.causes[2].gate = 12;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("cause 2's gate 12"));
    r = sample();
    r.causes[2].kind = 3;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("cause 2's kind 3"));
    r = sample();
    r.causes[3].last = 0;   // it opened in the clock COMBINE 7 started (CodeRabbit on #1029)
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("cause 3's last is 0"));
    r = sample();
    r.causes_recorded = false;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("causes from a level that says it records none"));
    // Step 4b's residencies (#1023): each in a pool's lane, an L3 or L2 slot, naming events that exist, in time order,
    // and a slot holds one tile at a time.
    r = sample();
    r.residencies[0].lane = 9;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("residency 0's lane 9, past the lanes"));
    r = sample();
    r.residencies[1].layer = layer("dram");
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("residency 1's layer is not l3 or l2"));
    r = sample();
    r.residencies[1].tile = 5;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("residency 1's tile"));
    r = sample();
    r.residencies[2].writer = 99;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("residency 2's writer is past the events"));
    r = sample();
    r.residencies[2].reader = 99;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("residency 2's reader is past the events"));
    r = sample();
    r.residencies[0].release = 4000;   // before it arrived
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("residency 0 is ready or released before it arrived"));
    r = sample();
    r.residencies[0].ready = 4000;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("residency 0 is ready or released before it arrived"));
    r = sample();
    r.residencies[0].ready = 45'000;   // released before it was ready
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("residency 0 is ready or released before it arrived"));
    r = sample();
    r.residencies[3].slot = 0;   // Z into L2 slot 0 at 56'000, while G holds it to 60'000
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("residency 3 arrives in slot 0 of lane 7 while residency 2 holds it"));
    r = sample();
    r.residencies.push_back({7, 1, 1, layer("l2"), 80'000, 90'000, 95'000, 7, R::kNone64});   // after one held to the end
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("residency 4 arrives in slot 1 of lane 7 while residency 3 holds it"));
    r = sample();
    r.residencies[3].arrive = 60'000;   // a slot freed at 60'000 takes its next tile at 60'000
    r.residencies[3].slot = 0;
    CHECK_NOTHROW(write_dflow_mesh(r, dir));
    r = sample();
    r.residencies_recorded = false;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("residencies from a level that says it records none"));
    std::filesystem::remove_all(dir);
}

// ---- L-B's record of a level-2 run, with its tile values (domain-flow-level2-and-machine-runs.md step 3)

namespace {

namespace dist = sw::kpu::program::csp;
namespace pf = sw::kpu::program::platform;

const pf::DeploymentSpec& deck() {
    static const pf::DeploymentSpec s = pf::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/kpu_dmm_2x2.json");
    return s;
}

dist::DistributedProgram program(const std::string& which) {
    const pf::DeviceSpecification& d = deck().device(0);
    return which == "add"    ? dist::gen::generate_distributed_add({32, 32, 16}, d)
           : which == "gemm" ? dist::gen::generate_distributed_gemm({32, 32, 32, 16}, d)
                             : dist::gen::generate_distributed_gather({32, 16, 64, 32, 16}, d);
}

// A snapshot's elements as their 32-bit words (numeric.hpp): an integer type's bit pattern is no float
// value, and a NaN-shaped word never compares equal as a float.
std::vector<std::uint32_t> words(const std::vector<float>& v) {
    std::vector<std::uint32_t> out(v.size());
    if (!v.empty()) std::memcpy(out.data(), v.data(), v.size() * sizeof(float));
    return out;
}
std::vector<std::uint32_t> values(const R& r, const R::Snapshot& s) {
    return words({r.elements.begin() + std::ptrdiff_t(s.first), r.elements.begin() + std::ptrdiff_t(s.first + std::uint64_t(s.rows) * s.cols)});
}

}  // namespace

TEST_CASE(".dflow v7 mesh: L-B's record holds every tile's final and each step's value", "[program][record][dflow7]") {
    const std::string which = GENERATE(std::string("add"), std::string("gemm"), std::string("gather"));
    CAPTURE(which);
    const dist::DistributedProgram p = program(which);
    const auto inputs = dist::distributed_inputs(p, 1);
    const R r = dist::behavioral_dflow(p, inputs, "kpu-sim test");
    dist::DistributedBehavioral lb;
    lb.run(p, inputs);
    REQUIRE(r.values);
    CHECK(r.level == "L-B");
    CHECK(r.events.empty());   // L-B's steps are its events
    REQUIRE(r.steps.size() == lb.executed().size());
    CHECK_FALSE(r.values_cut_at.has_value());

    // Every operand tile's final, in DRAM, equal to L-B's DRAM at the end (a temp operand has none).
    std::map<std::string, std::vector<std::uint32_t>> finals;
    for (const auto& s : r.snapshots)
        if (s.step == R::kNone64) {
            const auto& t = r.tiles.at(s.tile);
            const std::string name = r.operands.at(t.operand).name + "[" + std::to_string(t.ti) + "," + std::to_string(t.tj) + "]";
            CHECK(finals.count(name) == 0);
            CHECK(s.layer == 0);   // dram
            finals[name] = values(r, s);
        }
    for (const auto& o : p.operands) {
        if (o.io == "temp") continue;
        for (sw::kpu::program::Dim ti = 0; ti < o.tile_grid_rows(); ++ti)
            for (sw::kpu::program::Dim tj = 0; tj < o.tile_grid_cols(); ++tj) {
                const std::string name = o.name + "[" + std::to_string(ti) + "," + std::to_string(tj) + "]";
                CAPTURE(name);
                REQUIRE(finals.count(name) == 1);
                CHECK(finals[name] == words(dist::extract_tile(lb.result().operand(o.name), ti, tj)));
            }
    }
    // A snapshot after every step that leaves a tile somewhere: a load, feed, drain or call into its slot,
    // a push into a neighbour's, a store (not a scatter) into DRAM.
    std::set<std::uint64_t> stepped;
    for (const auto& s : r.snapshots)
        if (s.step != R::kNone64) CHECK(stepped.insert(s.step).second);
    for (std::size_t k = 0; k < lb.executed().size(); ++k) {
        const dist::MeshAction& a = p.actions[lb.executed()[k]];
        const bool leaves = a.to.has_value() || (a.kind == dist::MeshAction::Kind::Store && a.rows.empty());
        CAPTURE(k);
        CHECK(stepped.count(k) == (leaves ? 1u : 0u));
    }

    // Written and read back exactly, each element in its operand's number system.
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v7_lb_" + which;
    std::filesystem::remove_all(dir);
    write_dflow_mesh(r, dir);
    const R b = read_dflow_mesh(dir);
    REQUIRE(b.values);
    REQUIRE(b.snapshots.size() == r.snapshots.size());
    for (std::size_t i = 0; i < r.snapshots.size(); ++i) {
        const auto &x = r.snapshots[i], &y = b.snapshots[i];
        CHECK((x.step == y.step && x.tile == y.tile && x.rows == y.rows && x.cols == y.cols && x.layer == y.layer &&
               x.node == y.node && x.slot == y.slot));
        CHECK(values(r, x) == values(b, y));
    }
}

TEST_CASE(".dflow v7 mesh: L-B's byte cap keeps the finals and says where it cut", "[program][record][dflow7]") {
    const dist::DistributedProgram p = program("add");
    const auto inputs = dist::distributed_inputs(p, 1);
    const R all = dist::behavioral_dflow(p, inputs, "t");
    std::size_t finals = 0, finals_bytes = 0;
    for (const auto& s : all.snapshots)
        if (s.step == R::kNone64) {
            ++finals;
            finals_bytes += std::size_t(s.rows) * s.cols * 4;   // the add's operands are fp32
        }
    const R cut = dist::behavioral_dflow(p, inputs, "t", finals_bytes + 1);
    REQUIRE(cut.values_cut_at.has_value());
    std::size_t kept_finals = 0;
    for (const auto& s : cut.snapshots) kept_finals += s.step == R::kNone64;
    CHECK(kept_finals == finals);
    CHECK(cut.snapshots.size() == finals);   // no step's snapshot fits in the one byte left
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v7_lb_cut";
    std::filesystem::remove_all(dir);
    write_dflow_mesh(cut, dir);
    CHECK(read_dflow_mesh(dir).values_cut_at == cut.values_cut_at);
}

TEST_CASE(".dflow v7 mesh: a cap below the finals keeps every final and no step's value", "[program][record][dflow7]") {
    // The local review: the cap was applied after the run, so every step's tile was held until then. The
    // finals' budget is reserved first, and a step's value past the cap is never kept.
    const dist::DistributedProgram p = program("add");
    const R r = dist::behavioral_dflow(p, dist::distributed_inputs(p, 1), "t", 0);
    REQUIRE(r.values_cut_at.has_value());
    CHECK(*r.values_cut_at == 0);   // the first step, a load, leaves a tile
    for (const auto& s : r.snapshots) CHECK(s.step == R::kNone64);
    std::size_t finals = 0;
    for (const auto& o : p.operands)
        if (o.io != "temp") finals += o.tile_grid_rows() * o.tile_grid_cols();
    CHECK(r.snapshots.size() == finals);
}

TEST_CASE(".dflow v7 mesh: a snapshot is its whole tile", "[program][record][dflow7]") {
    // #713's local review: a 1x1 snapshot of a 2x2 tile is refused; an edge tile's reduced shape is not.
    R r;
    r.level = "L-B";
    r.program_name = "shape";
    r.program_text = "csp 2\n";
    r.operands = {{"A", "fp32", "in", 3, 2, 2, 2}};   // tiles A[0,0] 2x2 and A[1,0] 1x2
    r.tiles = {{0, 0, 0}, {0, 1, 0}};
    r.values = true;
    r.elements = {1, 2, 3, 4, 5, 6};
    r.snapshots = {{R::kNone64, 0, 0, 2, 2, 0, R::kNone32, R::kNone32}, {R::kNone64, 4, 1, 1, 2, 0, R::kNone32, R::kNone32}};
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v7_shape";
    std::filesystem::remove_all(dir);
    REQUIRE_NOTHROW(write_dflow_mesh(r, dir));
    r.snapshots[0].rows = r.snapshots[0].cols = 1;
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("snapshot 0 is 1x1, its tile 2x2"));
}

TEST_CASE(".dflow v7 mesh: a snapshot of a tile with no operand is a RecordError", "[program][record][dflow7]") {
    // #713's local review: the decoder read operands.at() of a tile's operand before validate ran, so a
    // bad index escaped as std::out_of_range.
    R r;
    r.level = "L-B";
    r.program_name = "operand";
    r.program_text = "csp 2\n";
    r.operands = {{"A", "fp32", "in", 1, 1, 1, 1}};
    r.tiles = {{0, 0, 0}};
    r.values = true;
    r.elements = {1.0f};
    r.snapshots = {{R::kNone64, 0, 0, 1, 1, 0, R::kNone32, R::kNone32}};
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v7_operand";
    std::filesystem::remove_all(dir);
    write_dflow_mesh(r, dir);
    // tiles.bin's operand column is first (offset 0): one u32.
    std::fstream tb(dir + "/tiles.bin", std::ios::in | std::ios::out | std::ios::binary);
    const std::uint32_t bad = 99;
    tb.seekp(0);
    tb.write(reinterpret_cast<const char*>(&bad), sizeof bad);
    tb.close();
    CHECK_THROWS_AS(read_dflow_mesh(dir), RecordError);
    CHECK_THROWS_WITH(read_dflow_mesh(dir), ContainsSubstring("has no operand"));
}

TEST_CASE(".dflow v7 mesh: a snapshot whose shape wraps past the payload is refused", "[program][record][dflow7]") {
    // The local review: count * width could wrap to a small number and pass the bound, then read past
    // elements.bin. Height and width of 2^31 each, an fp32 snapshot: count * 4 wraps to 0.
    R r;
    r.level = "L-B";
    r.program_name = "wrap";
    r.program_text = "csp 2\n";
    r.operands = {{"A", "fp32", "in", 1, 1, 1, 1}};
    r.tiles = {{0, 0, 0}};
    r.values = true;
    r.elements = {1.0f};
    r.snapshots = {{R::kNone64, 0, 0, 1, 1, 0, R::kNone32, R::kNone32}};
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v7_wrap";
    std::filesystem::remove_all(dir);
    write_dflow_mesh(r, dir);
    // Patch the one snapshot's height and width, columns found by their offsets in the manifest.
    std::ifstream mf(dir + "/manifest.json");
    const std::string m((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    // A column object's keys are written sorted (dtype, name, offset): its offset follows its name.
    const auto offset = [&](const std::string& col) {
        const std::size_t at = m.find("\"name\": \"" + col + "\"", m.find("\"snapshots\": {"));
        REQUIRE(at != std::string::npos);
        const std::size_t o = m.find("\"offset\":", at);
        return std::stoul(m.substr(m.find(':', o) + 1));
    };
    std::fstream sb(dir + "/snapshots.bin", std::ios::in | std::ios::out | std::ios::binary);
    const std::uint32_t big = 0x80000000u;
    for (const char* col : {"height", "width"}) {
        sb.seekp(static_cast<std::streamoff>(offset(col)));
        sb.write(reinterpret_cast<const char*>(&big), sizeof big);
    }
    sb.close();
    CHECK_THROWS_WITH(read_dflow_mesh(dir), ContainsSubstring("runs past elements.bin"));
}

TEST_CASE(".dflow v7 mesh: a record whose values say expected is refused", "[program][record][dflow7]") {
    // #713's review: values.expected true contradicts L-B's values; the reader refuses it, not drops it.
    R r;
    r.level = "L-B";
    r.program_name = "expected";
    r.program_text = "csp 2\n";
    r.operands = {{"A", "fp32", "in", 1, 1, 1, 1}};
    r.tiles = {{0, 0, 0}};
    r.values = true;
    r.elements = {1.0f};
    r.snapshots = {{R::kNone64, 0, 0, 1, 1, 0, R::kNone32, R::kNone32}};
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v7_expected";
    std::filesystem::remove_all(dir);
    write_dflow_mesh(r, dir);
    REQUIRE_NOTHROW(read_dflow_mesh(dir));
    std::ifstream in(dir + "/manifest.json");
    std::string m((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    const std::size_t at = m.find("\"expected\": false");
    REQUIRE(at != std::string::npos);
    m.replace(at, std::string("\"expected\": false").size(), "\"expected\": true");
    std::ofstream(dir + "/manifest.json") << m;
    CHECK_THROWS_WITH(read_dflow_mesh(dir), ContainsSubstring("values.expected is not false"));
}

TEST_CASE(".dflow v7 mesh: an integer element keeps its sign and width on disk", "[program][record][dflow7]") {
    R r;
    r.level = "L-B";
    r.program_name = "ints";
    r.program_text = "csp 2\n";
    r.operands = {{"A", "int8", "in", 1, 4, 1, 4}, {"C", "int32", "out", 1, 2, 1, 2}};
    r.tiles = {{0, 0, 0}, {1, 0, 0}};
    r.values = true;
    // The words a TileProgram holds: int8's bit patterns zero-extended (-128, -1, 0, 127), int32's own.
    const auto word = [](std::uint32_t b) { float f; std::memcpy(&f, &b, sizeof f); return f; };
    r.elements = {word(0x80), word(0xFF), word(0x00), word(0x7F), word(0x80000000u), word(0x7FFFFFFFu)};
    r.snapshots = {{R::kNone64, 0, 0, 1, 4, 0, R::kNone32, R::kNone32}, {R::kNone64, 4, 1, 1, 2, 0, R::kNone32, R::kNone32}};
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v7_ints";
    std::filesystem::remove_all(dir);
    write_dflow_mesh(r, dir);
    CHECK(std::filesystem::file_size(dir + "/elements.bin") >= 4 * 1 + 2 * 4);   // int8 one byte each, int32 four
    const R b = read_dflow_mesh(dir);
    CHECK(words(b.elements) == words(r.elements));
    CHECK(std::filesystem::file_size(dir + "/elements.bin") >= 12);
    // A number system the mesh record's writer does not carry is refused, naming it.
    r.operands[0].type = "fp16";
    CHECK_THROWS_WITH(write_dflow_mesh(r, dir), ContainsSubstring("fp16"));
}

TEST_CASE(".dflow v7 mesh: L-B's record holds both of a getrf's results, the factors and the pivot (lu-at-lca step 3)",
          "[program][record][dflow7]") {
    std::ifstream f(std::string(KPU_SOURCE_DIR) + "/tests/program/csp/distributed/lu_2x2_64_cyclic.dcsp");
    REQUIRE(f.good());
    const dist::DistributedProgram p = dist::lang::parse_distributed(std::string(std::istreambuf_iterator<char>(f), {}));
    const auto inputs = dist::distributed_inputs(p, 1);
    const R r = dist::behavioral_dflow(p, inputs, "kpu-sim test");
    dist::DistributedBehavioral lb;
    lb.run(p, inputs);
    REQUIRE_FALSE(r.values_cut_at.has_value());
    std::map<std::uint64_t, std::set<std::string>> at;   // step -> the tiles snapshotted there
    for (const auto& s : r.snapshots)
        if (s.step != R::kNone64) {
            const auto& t = r.tiles.at(s.tile);
            at[s.step].insert(r.operands.at(t.operand).name + "[" + std::to_string(t.ti) + "]");
        }
    std::size_t getrfs = 0;
    for (std::size_t k = 0; k < lb.executed().size(); ++k) {
        const dist::MeshAction& a = p.actions[lb.executed()[k]];
        if (a.op != "getrf") continue;
        ++getrfs;
        CAPTURE(k);
        const std::string kk = std::to_string(a.tile.ti);
        CHECK(at[k] == std::set<std::string>{"LU[" + kk + "]", "P[" + kk + "]"});
    }
    CHECK(getrfs == 4);
    // A permuted feed's snapshot is of the tile it writes, its `as` (lu-at-lca step 4), not the tile it reads.
    std::size_t permuted = 0;
    for (std::size_t k = 0; k < lb.executed().size(); ++k) {
        const dist::MeshAction& a = p.actions[lb.executed()[k]];
        if (!a.permute) continue;
        ++permuted;
        CAPTURE(k);
        CHECK(at[k] == std::set<std::string>{a.as->operand + "[" + std::to_string(a.as->ti) + "]"});
    }
    CHECK(permuted == 12);
}
