// ============================================================================
// tests/program/test_csp_preload.cpp
// csp 2's preload (#1057, docs/plans/csp-preload.md step 1): an input tile in an L3 slot at time 0, as
// if its Load had finished before the run. It reads and prints back, the structure and the checker
// refuse a preload that a level could not run as written (P1-P4, D4), L-B computes the values the
// loaded program computes, and the tile-op trace replays them (step 1). L-T1 and L-T2 time it from
// 0, with no leg, their residencies Seeded (step 2). L-CA places it in its slot before the run (step 3).
// kpu-csp-gen --preload writes a matmul whose every input tile is preloaded where it is fed (step 4).
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_check.hpp>
#include <sw/kpu/program/csp/distributed_resource.hpp>
#include <sw/kpu/program/csp/distributed_tileops.hpp>
#include <sw/kpu/program/csp/distributed_transactional.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/csp/distributed_record.hpp>
#include <sw/kpu/program/record/dflow_mesh.hpp>
#include <sw/kpu/program/record/tile_flow_record.hpp>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

using namespace sw::kpu::program;
namespace csp = sw::kpu::program::csp;
using Catch::Matchers::ContainsSubstring;

namespace {

const char* kDeck = "tests/program/deploy/kpu_dmm_1x1.json";   // 16 L3 slots a node

// A 4 x 4 int8 matmul on one node: the operands loaded by a DMA engine (tests/program/csp2/matmul_int8_4.csp).
const std::string kHead = R"(csp 2
program mm4 machine mesh(1x1) {
  tensor A[4,4] int8 tile 4x4 in;
  tensor B[4,4] int8 tile 4x4 in;
  tensor C[4,4] int32 tile 4x4 out;
)";
const std::string kTail = R"(
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
  }
  process cf[0] {
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc;
  }
  process bm.c[0] {
    drain C[0,0] from l2[0]:2 to l3[0]:2 reads 1 via dc;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:2 to dma[0, 0] via st;
  }
}
)";
const std::string kChannels = R"(
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 2;
)";

std::string loaded() {
    return kHead + "  channel ld : dma[0, 0] -> l3[0] slots 0, 1;" + kChannels + R"(
  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
    store C[0,0] via st;
  }
)" + kTail;
}

// The same program with A and B preloaded: no load channel and no loads; the engine only stores. `b` is B's preload.
std::string preloaded(const std::string& b = "preload B[0,0] to l3[0]:1 reads 1;", const std::string& more = "") {
    return kHead + kChannels + "\n  preload A[0,0] to l3[0]:0 reads 1;\n  " + b + "\n" + more + R"(
  process dma[0, 0] {
    store C[0,0] via st;
  }
)" + kTail;
}

std::string structure_error(const std::string& text) {
    try {
        (void)csp::lang::parse_distributed(text);
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

std::string violations(const csp::DistributedProgram& p) {
    const platform::DeviceSpecification d = platform::read_spec_file(kDeck).device(0);
    std::string v;
    for (const auto& x : csp::check_distributed(p, d)) v += x.rule + " " + x.message + "\n";
    return v;
}

// C's words: the values are 32-bit words (an int32 result's bits read as a float can be a NaN), so compared as bits.
std::vector<std::uint32_t> result(const csp::DistributedProgram& p, const TileProgram& in) {
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    const std::vector<float>& v = lb.values().dram().operand("C").values;
    std::vector<std::uint32_t> w(v.size());
    std::memcpy(w.data(), v.data(), v.size() * sizeof(float));
    return w;
}

}  // namespace

TEST_CASE("#1057: a preload reads, prints back and passes the checker", "[program][csp][preload]") {
    const csp::DistributedProgram p = csp::lang::parse_distributed(preloaded());
    REQUIRE(p.preloads.size() == 2);
    CHECK(p.preloads[0].tile.to_string() == "A[0,0]");
    CHECK(p.preloads[0].to.to_string() == "l3[0]:0");
    CHECK(p.preloads[0].reads == 1);
    CHECK(p.preloads[0].line > 0);
    const std::string printed = csp::lang::print_distributed(p);
    CHECK_THAT(printed, ContainsSubstring("  preload A[0,0] to l3[0]:0 reads 1;\n"));
    CHECK(csp::lang::print_distributed(csp::lang::parse_distributed(printed)) == printed);
    const std::string v = violations(p);
    INFO(v);
    CHECK(v.empty());
}

TEST_CASE("#1057: L-B computes the preloaded program's values as the loaded program's, and the trace replays them",
          "[program][csp][preload]") {
    const csp::DistributedProgram ld = csp::lang::parse_distributed(loaded());
    const csp::DistributedProgram pl = csp::lang::parse_distributed(preloaded());
    const TileProgram in = csp::distributed_inputs(ld, 11);
    const std::vector<std::uint32_t> want = result(ld, in);
    CHECK(want != std::vector<std::uint32_t>(want.size(), 0u));   // a product, not an unwritten C
    CHECK(result(pl, in) == want);   // the same computation, so bit for bit
    // The preloaded tiles are in L3 before the first action, with their DRAM values.
    csp::ActionValues v;
    v.reset(pl, in);
    REQUIRE(v.slots().count(pl.preloads[0].to));
    CHECK(v.slots().at(pl.preloads[0].to).tile == "A[0,0]");
    CHECK(v.slots().at(pl.preloads[0].to).value == csp::extract_tile(in.operand("A"), 0, 0));
    CHECK(v.slots().at(pl.preloads[0].to).reads_left == 1);
    // A held preload (reads 0) is read and stays to the end, as a held Load's tile does.
    const csp::DistributedProgram held = csp::lang::parse_distributed(preloaded("preload B[0,0] to l3[0]:1 reads 0;"));
    CHECK(result(held, in) == want);
    // The trace: an L3_LOAD per preload, before the first action's ops, and its replay agrees with L-B.
    const csp::TileOpsCheck tc = csp::check_tileops(pl, in);
    INFO(tc.bad << tc.no_trace);
    CHECK(tc.bad.empty());
    REQUIRE(tc.trace.has_value());
    REQUIRE(tc.trace->ops().size() >= 2);
    CHECK(tc.trace->ops()[0].kind == TileOpKind::L3Load);
    CHECK(tc.trace->ops()[0].outputs.at(0).to_string() == "A[0,0]");
    CHECK(tc.trace->ops()[1].kind == TileOpKind::L3Load);
    const csp::TileOpsCheck th = csp::check_tileops(held, in);
    INFO(th.bad << th.no_trace);
    REQUIRE(th.trace.has_value());   // replayed, not skipped as a program with no trace
    CHECK(th.bad.empty());
}

TEST_CASE("#1057: the structure refuses a preload no level could run as written (P1-P4)", "[program][csp][preload]") {
    // P1: an input's tile, inside the operand.
    CHECK_THAT(structure_error(preloaded("preload C[0,0] to l3[0]:1 reads 1;")),
               ContainsSubstring("C is out, and only an input (in or inout) has values before the run"));
    CHECK_THAT(structure_error(preloaded("preload B[1,0] to l3[0]:1 reads 1;")), ContainsSubstring("outside B's tiles"));
    CHECK_THAT(structure_error(preloaded("preload Z[0,0] to l3[0]:1 reads 1;")), ContainsSubstring("Z is not a declared operand"));
    // P2: an L3 slot on the mesh.
    CHECK_THAT(structure_error(preloaded("preload B[0,0] to l2[0]:1 reads 1;")),
               ContainsSubstring("a preload fills an L3 slot, not l2[0]:1"));
    CHECK_THAT(structure_error(preloaded("preload B[0,0] to l3[1]:1 reads 1;")), ContainsSubstring("l3[1]:1 is off the mesh"));
    // P3: no channel owns it (its sender would hold its credit from the start), and no other preload names it.
    CHECK_THAT(structure_error(preloaded("preload B[0,0] to l3[0]:2 reads 1;")),
               ContainsSubstring("slot l3[0]:2 belongs to channel dc"));
    CHECK_THAT(structure_error(preloaded("preload B[0,0] to l3[0]:0 reads 1;")), ContainsSubstring("l3[0]:0 is preloaded twice"));
    // P4 follows: a load into a preloaded slot goes through a channel, which either owns the slot (P3) or does not.
    const std::string load_into = kHead + "  channel ld : dma[0, 0] -> l3[0] slots 3;" + kChannels +
                                  "\n  preload A[0,0] to l3[0]:0 reads 1;\n  preload B[0,0] to l3[0]:1 reads 1;\n" + R"(
  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    store C[0,0] via st;
  }
)" + kTail;
    CHECK_THAT(structure_error(load_into), ContainsSubstring("slot l3[0]:0 is not one of channel ld's"));
    // A preload built in code, not read: an L3 slot with an L1 station is refused, not taken for another slot.
    csp::DistributedProgram built = csp::lang::parse_distributed(preloaded());
    built.preloads[1].to = csp::SlotRef{csp::SlotRef::Pool::L3, 0, 2, csp::SlotRef::Station::A};
    CHECK_THAT(csp::validate_structure(built), ContainsSubstring("an L3 slot names no L1 station"));
    // The statement's own syntax: its reads are stated.
    CHECK_THAT(structure_error(preloaded("preload B[0,0] to l3[0]:1;")), ContainsSubstring("reads"));
}

TEST_CASE("#1057: the checker counts a preload as its slot's write (D4)", "[program][csp][preload]") {
    // Within its node's 16 slots.
    const csp::DistributedProgram far = csp::lang::parse_distributed(preloaded("preload B[0,0] to l3[0]:16 reads 1;"));
    CHECK_THAT(violations(far), ContainsSubstring("D4 preload B[0,0]: slot l3[0]:16 is outside its 16 slot(s)"));
    // Its reads are the reads the program makes: two declared and one made is refused, as a Load's would be.
    const csp::DistributedProgram two = csp::lang::parse_distributed(preloaded("preload B[0,0] to l3[0]:1 reads 2;"));
    CHECK_THAT(violations(two), ContainsSubstring("declare 2 read(s), and the program makes 1"));
    // A preload no feed reads: one declared read, none made.
    const csp::DistributedProgram unread =
        csp::lang::parse_distributed(preloaded("preload B[0,0] to l3[0]:1 reads 1;", "  preload A[0,0] to l3[0]:5 reads 1;\n"));
    CHECK_THAT(violations(unread), ContainsSubstring("l3[0]:5"));
    // Without the preload, the feed reads a slot nothing writes.
    std::string none = preloaded();
    none.erase(none.find("  preload B[0,0] to l3[0]:1 reads 1;"), std::string("  preload B[0,0] to l3[0]:1 reads 1;").size());
    CHECK_THAT(violations(csp::lang::parse_distributed(none)), ContainsSubstring("D4 slot l3[0]:1 is read but nothing writes it"));
}

namespace {
std::vector<std::uint32_t> words(const std::vector<float>& v) {
    std::vector<std::uint32_t> w(v.size());
    std::memcpy(w.data(), v.data(), v.size() * sizeof(float));
    return w;
}
// The L3 slots' holds, by slot: each residency of a preloaded slot is seeded and taken at 0; a loaded one is not.
void check_holds(const csp::DistributedTransactional& lt, bool preloaded) {
    std::size_t l3 = 0;
    for (const auto& h : lt.holds()) {
        if (h.slot.pool != csp::SlotRef::Pool::L3 || h.slot.slot > 1) continue;   // A's and B's slots
        ++l3;
        CAPTURE(h.slot.to_string());
        CHECK(h.seeded == preloaded);
        if (preloaded) CHECK(h.t0 == 0);
    }
    CHECK(l3 == 2);
}
}  // namespace

TEST_CASE("#1057: L-T1 and L-T2 time a preload from 0, with no leg, and keep L-B's values", "[program][csp][preload][lt1]") {
    const csp::DistributedProgram p = csp::lang::parse_distributed(preloaded());
    const csp::DistributedProgram ld = csp::lang::parse_distributed(loaded());
    const TileProgram in = csp::distributed_inputs(p, 11);
    const platform::DeploymentSpec spec = platform::read_spec_file(kDeck);
    csp::DistributedBehavioral lb, lb_ld;
    lb.run(p, in);
    lb_ld.run(ld, in);
    const std::vector<std::uint32_t> want = words(lb.values().dram().operand("C").values);
    csp::DistributedTransactional lt(spec.device_view(0)), lt_ld(spec.device_view(0));
    const auto s = lt.run(p, in, lb.executed());
    const auto s_ld = lt_ld.run(ld, in, lb_ld.executed());
    INFO(lt.value_failure());
    CHECK(lt.value_failure().empty());
    CHECK(words(lt.values().dram().operand("C").values) == want);
    // No load leg, and each feed of a preloaded tile may start at 0: its data is there and its slot's credit was never
    // needed. The loaded program's feeds wait for their loads.
    std::size_t feeds = 0;
    for (const auto& r : lt.records()) {
        CHECK(r.leg != csp::DistributedTransactional::Leg::Load);
        if (r.leg == csp::DistributedTransactional::Leg::Feed) {
            ++feeds;
            CHECK(r.ready == 0);
        }
    }
    CHECK(feeds == 2);
    for (const auto& r : lt_ld.records())
        if (r.leg == csp::DistributedTransactional::Leg::Feed) CHECK(r.ready > 0);
    CHECK(s.makespan < s_ld.makespan);
    check_holds(lt, true);
    check_holds(lt_ld, false);
    // The record: each preloaded slot's residency is Seeded (TF9 accepts it as filled by no DMA), and only those.
    const record::TileFlowRecord rec = record::build_csp2_record(p, lt, in, spec, 0);
    std::size_t seeded = 0;
    for (const record::Residency& r : rec.residency)
        if (r.flags & record::Residency::Seeded) {
            ++seeded;
            CHECK(r.t0 == 0);
            CHECK(r.slot <= 1);
        }
    CHECK(seeded == 2);
    for (const record::Residency& r : record::build_csp2_record(ld, lt_ld, in, spec, 0).residency)
        CHECK((r.flags & record::Residency::Seeded) == 0);
    // Preloads above every channel's slot (CodeRabbit on #1060): the record's L3 holds their slots, so it reads back.
    {
        std::string high = preloaded("preload B[0,0] to l3[0]:15 reads 1;");
        high.replace(high.find("preload A[0,0] to l3[0]:0"), std::string("preload A[0,0] to l3[0]:0").size(), "preload A[0,0] to l3[0]:14");
        high.replace(high.find("from l3[0]:0 to l2"), std::string("from l3[0]:0 to l2").size(), "from l3[0]:14 to l2");
        high.replace(high.find("from l3[0]:1 to l2"), std::string("from l3[0]:1 to l2").size(), "from l3[0]:15 to l2");
        const csp::DistributedProgram ph = csp::lang::parse_distributed(high);
        csp::DistributedBehavioral lbh;
        lbh.run(ph, in);
        csp::DistributedTransactional lth(spec.device_view(0));
        lth.run(ph, in, lbh.executed());
        const record::TileFlowRecord rh = record::build_csp2_record(ph, lth, in, spec, 0);
        const std::string dir = (std::filesystem::temp_directory_path() / "kpu_preload_high_slots_tflow").string();
        std::filesystem::remove_all(dir);
        REQUIRE_NOTHROW(record::write_tflow(rh, dir));
        const record::TileFlowRecord back = record::read_tflow(dir);
        std::size_t high_slots = 0;
        for (const record::Residency& r : back.residency) high_slots += r.slot >= 14 && (r.flags & record::Residency::Seeded);
        CHECK(high_slots == 2);
        std::filesystem::remove_all(dir);
    }
    // L-T2: the same, on its resources.
    csp::DistributedResource lt2(spec.device(0));
    lt2.run(p, in, lb.executed());
    INFO(lt2.value_failure());
    CHECK(lt2.value_failure().empty());
    CHECK(words(lt2.values().dram().operand("C").values) == want);
    for (const auto& r : lt2.records()) CHECK(r.leg != csp::DistributedTransactional::Leg::Load);
    check_holds(lt2, true);
    std::size_t seeded2 = 0;
    for (const record::Residency& r : record::build_csp2_lt2_record(p, lt2, in, spec, 0).residency)
        seeded2 += (r.flags & record::Residency::Seeded) != 0;
    CHECK(seeded2 == 2);
}

TEST_CASE("#1057: the .dflow record declares each preload, and refuses one of a tile it does not hold",
          "[program][csp][preload][record]") {
    const csp::DistributedProgram p = csp::lang::parse_distributed(preloaded());
    const TileProgram in = csp::distributed_inputs(p, 11);
    record::DflowMeshRecord r = csp::behavioral_dflow(p, in, "test");
    REQUIRE(r.preloads.size() == 2);
    CHECK(r.preloads[0].node == 0);
    CHECK(r.preloads[0].slot == 0);
    CHECK(r.preloads[1].slot == 1);
    CHECK(r.preloads[0].reads == 1);
    CHECK(r.preloads[0].tile < r.tiles.size());
    const std::string dir = (std::filesystem::temp_directory_path() / "kpu_preload_dflow").string();
    std::filesystem::remove_all(dir);
    record::write_dflow_mesh(r, dir);
    const record::DflowMeshRecord back = record::read_dflow_mesh(dir);
    REQUIRE(back.preloads.size() == 2);
    CHECK(back.preloads[1].tile == r.preloads[1].tile);
    CHECK(back.preloads[1].slot == 1);
    // A record without preloads writes no key, as before (#1057: optional).
    const record::DflowMeshRecord none = csp::behavioral_dflow(csp::lang::parse_distributed(loaded()), in, "test");
    CHECK(none.preloads.empty());
    r.preloads[0].tile = static_cast<std::uint32_t>(r.tiles.size());   // past the record's tiles
    std::filesystem::remove_all(dir);
    CHECK_THROWS_WITH(record::write_dflow_mesh(r, dir), ContainsSubstring("a preload of tile"));
    std::filesystem::remove_all(dir);
}

TEST_CASE("#1057: L-CA places a preload before the run, and its values are L-B's", "[program][csp][preload][lca]") {
    const platform::DeviceSpecification d = platform::read_spec_file(kDeck).device(0);
    const csp::DistributedProgram p = csp::lang::parse_distributed(preloaded());
    const csp::DistributedProgram ld = csp::lang::parse_distributed(loaded());
    CHECK(sw::kpu::cycle::unsupported(p, d).empty());
    const TileProgram in = csp::distributed_inputs(p, 11);
    // The plan lists each preload with the tag its feed names and a DMA load's padded bytes: 4 x 4 int8, one 64-byte beat.
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    const sw::kpu::cycle::DistributedPlan plan = sw::kpu::cycle::plan_distributed(p, d, lb.executed());
    REQUIRE(plan.preloads.size() == 2);
    CHECK(plan.preloads[0].tile.to_string() == "A[0,0]");
    CHECK(plan.preloads[0].slot == 0);
    CHECK(plan.preloads[0].bytes == 64);
    CHECK(plan.layout.key.at("A[0,0]") == plan.preloads[0].key);
    // Planned directly, without validate_structure: a preload of an operand the program does not declare is refused,
    // not read as a null operand's bytes (CodeRabbit on #1061).
    csp::DistributedProgram undeclared = p;
    undeclared.preloads[0].tile.operand = "Z";
    CHECK_THROWS_AS(sw::kpu::cycle::plan_distributed(undeclared, d, lb.executed()), sw::kpu::cycle::DistributedUnsupported);
    // Every tile the machine left in L3, L2 and DRAM is L-B's, bit for bit, and the run is shorter than the loaded one's.
    const sw::kpu::cycle::DistributedRun r = sw::kpu::cycle::run_distributed(p, d, in);
    INFO(r.failure);
    CHECK(r.ok);
    CHECK(r.finished);
    CHECK(r.mismatches.empty());
    const sw::kpu::cycle::DistributedRun rl = sw::kpu::cycle::run_distributed(ld, d, in);
    REQUIRE(rl.ok);
    CHECK(r.time < rl.time);
    // Each preloaded slot holds what a DMA load of the tile would have written: its 16 bytes padded to a 64-byte beat,
    // the size the loaded program's slot holds (a beat shorter would move in one beat too, so only this sees it).
    std::vector<std::uint32_t> placed;
    sw::kpu::cycle::DistributedHooks at_start;
    at_start.before = [&](sw::kpu::cycle::DmmMachine& m) {
        for (std::uint32_t s : {0u, 1u}) placed.push_back(m.node(0).l3().tile_bytes(s));
    };
    (void)sw::kpu::cycle::run_distributed(p, d, in, {}, 10'000'000'000, &at_start);
    CHECK(placed == std::vector<std::uint32_t>{64, 64});
    CHECK(sw::kpu::cycle::DistributedLayout::tile_bytes(*ld.operand("A"), {"A", 0, 0}) == 64);   // a load's size
    // A held preload (reads 0) stays in its slot to the end, as L-B leaves it.
    const csp::DistributedProgram held = csp::lang::parse_distributed(preloaded("preload B[0,0] to l3[0]:1 reads 0;"));
    const sw::kpu::cycle::DistributedRun rh = sw::kpu::cycle::run_distributed(held, d, in);
    INFO(rh.failure);
    CHECK(rh.ok);
}

TEST_CASE("#1057: the generator's --preload puts every input tile where it is fed, and computes the loaded C",
          "[program][csp][preload][gen]") {
    namespace gen = csp::gen;
    struct Case {
        const char* name;
        const char* deck;
        std::function<void(gen::DistributedGemm&)> set;
    };
    const Case c = GENERATE(
        Case{"2x2, 128 cubed in 64 x 64 tiles (the demo)", "tests/program/deploy/kpu_dmm_2x2.json",
             [](gen::DistributedGemm& g) { g = {128, 128, 128, 64}; }},
        Case{"2x2, sub-blocks", "tests/program/deploy/kpu_dmm_2x2.json",
             [](gen::DistributedGemm& g) { g = {32, 64, 48, 16}; g.sub_rows = 1; g.sub_cols = 1; }},
        Case{"2x2, a tile init", "tests/program/deploy/kpu_dmm_2x2.json",
             [](gen::DistributedGemm& g) { g = {32, 32, 32, 16}; g.init = "bias"; }},
        Case{"2x2, an fp32 linear: a bias and a relu (an epilogue vector)", "tests/program/deploy/kpu_dmm_2x2.json",
             [](gen::DistributedGemm& g) {
                 g = {32, 32, 32, 16};
                 g.ab_type = g.c_type = "fp32";
                 g.bias = true;
                 g.act = "relu";
             }},
        // Each node's 2 x 2 C tiles in 1 x 2 sub-blocks: a column's chains are not consecutive, so its bias tile
        // opens two runs of chains, and is fed twice from its preloaded slot.
        Case{"2x2, a bias row fed twice a node", "tests/program/deploy/kpu_dmm_2x2.json",
             [](gen::DistributedGemm& g) {
                 g = {64, 64, 32, 16};
                 g.init = "bias-row";
                 g.sub_rows = 1;
                 g.sub_cols = 2;
             }},
        Case{"4x4, a ragged bias row", "tests/program/deploy/kpu_dmm_4x4.json",
             [](gen::DistributedGemm& g) { g = {30, 29, 7, 8}; g.init = "bias-row"; }},
        Case{"1x1 s1, a bias and a per-channel requantization (three epilogue vectors)", "tests/program/deploy/kpu_dmm_1x1_s1.json",
             [](gen::DistributedGemm& g) {
                 g = {16, 32, 16, 16};
                 g.c_type = "int8";
                 g.acc_type = "int32";
                 g.requant = "channels";
                 g.bias = true;
             }});
    CAPTURE(c.name);
    const platform::DeviceSpecification d = platform::read_spec_file(c.deck).device(0);
    gen::DistributedGemm g;
    c.set(g);
    const csp::DistributedProgram ld = gen::generate_distributed_gemm(g, d);
    g.preload = true;
    const csp::DistributedProgram p = gen::generate_distributed_gemm(g, d);
    {
        std::string v;
        for (const auto& x : csp::check_distributed(p, d)) v += x.rule + " " + x.message + "\n";
        INFO(v);
        CHECK(v.empty());
    }
    // Nothing is loaded or pushed but C: no DMA read, no hop east or south, no channel into an L3 but the
    // drains' and C's north.
    std::size_t feeds = 0;
    for (const csp::MeshAction& a : p.actions) {
        CHECK(a.kind != csp::MeshAction::Kind::Load);
        if (a.kind == csp::MeshAction::Kind::Push) CHECK(a.tile.operand == "C");
        feeds += a.kind == csp::MeshAction::Kind::Feed;
    }
    for (const csp::MeshChannel& ch : p.channels)
        if (ch.to == csp::MeshChannel::To::L3)
            CHECK((ch.from.role == csp::Role::Drain || ch.from.role == csp::Role::SendN));
    // Every preload is a fed tile, read exactly as often as it is fed from its slot (the checker's D4 holds).
    REQUIRE_FALSE(p.preloads.empty());
    std::uint32_t reads = 0;
    for (const csp::MeshPreload& pl : p.preloads) {
        std::uint32_t fed = 0;
        for (const csp::MeshAction& a : p.actions)
            fed += a.kind == csp::MeshAction::Kind::Feed && a.from == pl.to && a.tile.to_string() == pl.tile.to_string();
        CHECK(fed == pl.reads);
        reads += pl.reads;
    }
    if (g.init == "bias-row" && g.m == 64)   // the case is the one it means to be: a bias tile fed twice
        for (const csp::MeshPreload& pl : p.preloads)
            if (pl.tile.operand == "b") CHECK(pl.reads == 2);
    CHECK(reads == feeds);
    // The same C as the loaded program's, bit for bit: the same gemms in the same order.
    const TileProgram in = csp::distributed_inputs(ld, 5);
    const std::vector<std::uint32_t> want = result(ld, in);
    if (g.requant == "none") CHECK(want != std::vector<std::uint32_t>(want.size(), 0u));   // a requantized C can round to 0
    CHECK(result(p, in) == want);
    // L-CA, where it runs the loaded program: the preloaded one too, with L-B's values, and sooner.
    if (sw::kpu::cycle::unsupported(ld, d).empty()) {
        REQUIRE(sw::kpu::cycle::unsupported(p, d).empty());
        const auto rl = sw::kpu::cycle::run_distributed(ld, d, in);
        const auto rp = sw::kpu::cycle::run_distributed(p, d, in);
        INFO(rp.failure);
        REQUIRE(rp.ok);
        CHECK(rp.mismatches.empty());
        REQUIRE(rl.ok);
        CHECK(rp.time < rl.time);
    }
}

TEST_CASE("#1057: the generator's --preload refuses a node whose L3 cannot hold every tile it is fed",
          "[program][csp][preload][gen]") {
    // A 16 x 16 C with K 128 on one node: 8 A and 8 B tiles, with C's 2 slots, is 18 of its 16 slots. Loaded, two A
    // and two B slots take turns; preloaded, a freed slot is never refilled, so each tile needs its own.
    const platform::DeviceSpecification d = platform::read_spec_file(kDeck).device(0);
    csp::gen::DistributedGemm g{16, 16, 128, 16};
    REQUIRE_NOTHROW(csp::gen::generate_distributed_gemm(g, d));
    g.preload = true;
    CHECK_THROWS_WITH(csp::gen::generate_distributed_gemm(g, d), ContainsSubstring("a node needs 18 L3 slots, and the tile has 16"));
}
