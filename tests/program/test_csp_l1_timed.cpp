// ============================================================================
// tests/program/test_csp_l1_timed.cpp
// The L1 stations at L-T1 (#962; docs/plans/streamer-combiner-instructions.md, step 4a): a stated stream is one
// vector's move on its Streamer, under its lane's credit; a pass crosses the array, its lanes skewed one a cycle; a gemm
// into the north receiver has no drain-out, and its collect, on the Combiner, waits for the chain's last row. L-T1's
// values, applied in its own timed order, match L-B's bit for bit, and its tile-flow record passes its checker.
// L-T2 does not time them yet (step 4b).
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_resource.hpp>
#include <sw/kpu/program/csp/distributed_transactional.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/hop.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/record/tile_flow_record.hpp>

#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace sw::kpu::program;
using namespace sw::kpu::program::csp;
using sw::kpu::program::csp::lang::parse_distributed;
using Catch::Matchers::ContainsSubstring;
using Leg = DistributedTransactional::Leg;
using Record = DistributedTransactional::Record;

namespace {

std::string sample(const char* f) {
    std::ifstream in(std::string("tests/program/csp/distributed/") + f, std::ios::binary);
    REQUIRE(in.good());
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}
const char* kPass = "l1_stream_pass_collect.dcsp";
const char* kGemm = "l1_gemm_collect.dcsp";
const char* kDeck = "tests/program/deploy/kpu_dmm_1x1.json";

characterize::DeviceDescriptor descriptor() {
    const platform::DeploymentSpec spec = platform::read_spec_file(kDeck);
    return spec.device_view(0);
}

struct Run {
    DistributedProgram p;
    TileProgram in;
    DistributedBehavioral lb;
    DistributedTransactional lt;
    explicit Run(const char* f, characterize::DeviceDescriptor d = descriptor())
        : p(parse_distributed(sample(f))), in(distributed_inputs(p, 7)), lt(d) {
        lb.run(p, in);
        lt.run(p, in, lb.executed());
    }
    std::vector<const Record*> legs(Leg leg) const {
        std::vector<const Record*> out;
        for (const Record& r : lt.records())
            if (r.leg == leg) out.push_back(&r);
        return out;
    }
};

} // namespace

TEST_CASE("L-T1: two stated streams, the pass across the array, and the collect, in order, with L-B's values",
          "[program][csp][distributed][l1][lt1]") {
    const Run r(kPass);
    INFO(r.lt.value_failure());
    CHECK(r.lt.value_failure().empty());
    CHECK(value_differences(r.lt.values(), r.lb.values()).empty());
    const characterize::DeviceDescriptor d = descriptor();
    // Each stream: one 16-element int8 row, one 64-byte beat, on the stated Streamer, into its own lane.
    const auto lanes = r.legs(Leg::Lane);
    REQUIRE(lanes.size() == 2);
    for (const Record* l : lanes) {
        CHECK(l->process == "str[0]");
        CHECK(l->finish - l->start == quantize_cycles(64.0 / std::max(1.0, d.str_bytes_per_cycle), true));
        CHECK(l->slot->pool == SlotRef::Pool::L1);
    }
    CHECK(lanes[0]->slot->slot == 5);
    CHECK(lanes[1]->slot->slot == 6);
    CHECK(lanes[1]->start >= lanes[0]->finish);   // one Streamer issues in order
    // The pass: no Streamer leg; its two lanes enter one a cycle and cross the array's 64 columns to the east.
    CHECK(r.legs(Leg::Stream).empty());
    const auto computes = r.legs(Leg::Compute);
    REQUIRE(computes.size() == 1);
    CHECK(computes[0]->process == "cf[0]");
    CHECK(computes[0]->start >= lanes[1]->finish);
    CHECK(computes[0]->finish - computes[0]->start == 1 + d.pe_cols);
    // No drain-out: the Combiner's collect writes the result into L2, after the pass.
    CHECK(r.legs(Leg::DrainOut).empty());
    const auto collects = r.legs(Leg::Collect);
    REQUIRE(collects.size() == 1);
    CHECK(collects[0]->process == "cmb[0]");
    CHECK(collects[0]->start >= computes[0]->finish);
    CHECK(collects[0]->slot == std::optional<SlotRef>(SlotRef{SlotRef::Pool::L2, 0, 1}));
    // The drain after it reads what the collect wrote.
    const auto drains = r.legs(Leg::Drain);
    REQUIRE(drains.size() == 1);
    CHECK(drains[0]->start >= collects[0]->finish);
}

TEST_CASE("L-T1: a gemm into the north receiver has no drain-out, and its collect waits for the chain's last row",
          "[program][csp][distributed][l1][lt1]") {
    const Run r(kGemm);
    INFO(r.lt.value_failure());
    CHECK(r.lt.value_failure().empty());
    CHECK(value_differences(r.lt.values(), r.lb.values()).empty());
    REQUIRE(r.lt.chains().size() == 1);
    const auto& ch = r.lt.chains().front();
    CHECK(ch.closed);
    CHECK(r.legs(Leg::DrainOut).empty());
    CHECK(r.legs(Leg::Stream).size() == 2);   // the gemm's operands still stream from L2 on the implicit Streamer
    const auto collects = r.legs(Leg::Collect);
    REQUIRE(collects.size() == 1);
    CHECK(collects[0]->process == "cmb[0]");
    CHECK(collects[0]->start >= ch.out1);
    CHECK(collects[0]->finish > collects[0]->start);
    // The receiver holds the result from the gemm's start (its credit) to the collect's read.
    bool held = false;
    for (const auto& h : r.lt.holds())
        if (h.slot == SlotRef{SlotRef::Pool::L1, 0, 0, SlotRef::Station::North}) {
            held = true;
            CHECK(h.t1 == collects[0]->finish);
            CHECK(h.result);
        }
    CHECK(held);
}

TEST_CASE("L-T1: a stated stream and a call's implicit operand streams share the node's one Streamer lane",
          "[program][csp][distributed][l1][lt1]") {
    // The gemm sample with a stated stream of A[0,0]'s row 0, held in lane a:0 for the backdoor, on the same node: on a
    // deck with one Streamer, no two of its transfers overlap (CodeRabbit, local review of 4a).
    std::string t = sample(kGemm);
    const auto edit = [&](const std::string& from, const std::string& to) {
        const auto at = t.find(from);
        REQUIRE(at != std::string::npos);
        t.replace(at, from.size(), to);
    };
    edit("feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;", "feed A[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa;");
    edit("  process cf[0] {", "  process str[0] {\n    stream A[0,0] row 0 from l2[0]:0 to l1[0].a:0 reads 0;\n  }\n  process cf[0] {");
    const DistributedProgram p = parse_distributed(t);
    const TileProgram in = distributed_inputs(p, 7);
    DistributedBehavioral lb;
    lb.run(p, in);
    const characterize::DeviceDescriptor d = descriptor();
    REQUIRE(d.streamers == 1);
    DistributedTransactional lt(d);
    lt.run(p, in, lb.executed());
    INFO(lt.value_failure());
    CHECK(lt.value_failure().empty());
    std::vector<const Record*> on;
    for (const Record& r : lt.records())
        if (r.process == "str[0]" && (r.leg == Leg::Lane || r.leg == Leg::Stream)) on.push_back(&r);
    REQUIRE(on.size() == 3);
    for (std::size_t i = 0; i < on.size(); ++i)
        for (std::size_t j = i + 1; j < on.size(); ++j) {
            INFO(DistributedTransactional::name(on[i]->leg) << " [" << on[i]->start << ", " << on[i]->finish << ") and "
                 << DistributedTransactional::name(on[j]->leg) << " [" << on[j]->start << ", " << on[j]->finish << ")");
            CHECK((on[i]->finish <= on[j]->start || on[j]->finish <= on[i]->start));
        }
}

TEST_CASE("L-T1: a pass takes the array, so it closes the gemm chain open there", "[program][csp][distributed][l1][lt1]") {
    // C[0,0]'s two calls, with a pass between them on the same array: the second call is one leg, not the chain's
    // continuation (CodeRabbit on #966).
    const DistributedProgram p = parse_distributed(R"(csp 2
program pass_mid_chain machine mesh(1x1) {
  tensor A[16,16] int8 tile 16x16 in;
  tensor B[16,16] int8 tile 16x16 in;
  tensor C[16,16] int32 tile 16x16 out;
  tensor Y[1,16] int8 tile 1x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2;
  channel cy : cmb[0] -> l2[0] slots 3;
  channel dc : bm.c[0] -> l3[0] slots 2, 3;
  channel st : bm.N[0] -> dma[0, 0] credits 1;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
    store Y[0,0] via st;
    store C[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 3 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 2 via fb;
  }
  process str[0] {
    stream A[0,0] row 0 from l2[0]:0 to l1[0].a:0 reads 1;
  }
  process cf[0] {
    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 merges 1 reads 1 via cc;
    call pass(l1[0].a:0) to Y[0,0] at l1[0].east reads 1;
    call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2;
  }
  process cmb[0] {
    collect Y[0,0] from l1[0].east to l2[0]:3 reads 1 via cy;
  }
  process bm.c[0] {
    drain Y[0,0] from l2[0]:3 to l3[0]:3 reads 1 via dc;
    drain C[0,0] from l2[0]:2 to l3[0]:2 reads 1 via dc;
  }
  process bm.N[0] {
    push Y[0,0] from l3[0]:3 to dma[0, 0] via st;
    push C[0,0] from l3[0]:2 to dma[0, 0] via st;
  }
}
)");
    const TileProgram in = distributed_inputs(p, 7);
    DistributedBehavioral lb;
    lb.run(p, in);
    DistributedTransactional lt(descriptor());
    lt.run(p, in, lb.executed());
    INFO(lt.value_failure());
    CHECK(lt.value_failure().empty());
    CHECK(value_differences(lt.values(), lb.values()).empty());
    REQUIRE(lt.chains().size() == 1);
    CHECK(lt.chains().front().calls == 1);   // the pass ended it
    std::vector<const Record*> gemms;
    for (const Record& r : lt.records())
        if (r.leg == Leg::Compute && r.tile.to_string() == "C[0,0]") gemms.push_back(&r);
    REQUIRE(gemms.size() == 2);
    CHECK(gemms[1]->chain == DistributedTransactional::kNoChain);
}

TEST_CASE("L-T1: a stream into a lane waits for its credit: the lane's previous vector's last read",
          "[program][csp][distributed][l1][lt1]") {
    // One lane, a:5, carries both rows: row 3 is passed into Y's first tile row, then row 9 into the second. Each pass
    // takes one lane; the second stream waits for the first pass's read of lane 5.
    std::string t = sample(kPass);
    const auto edit = [&](const std::string& from, const std::string& to) {
        const auto at = t.find(from);
        REQUIRE(at != std::string::npos);
        t.replace(at, from.size(), to);
    };
    edit("tensor Y[2,16] int8 tile 2x16 out;", "tensor Y[2,16] int8 tile 1x16 out;");
    edit("to l1[0].a:6 reads 1;", "to l1[0].a:5 reads 1;");
    edit("    call pass(l1[0].a:5..7) to Y[0,0] at l1[0].east reads 1;\n",
         "    call pass(l1[0].a:5) to Y[0,0] at l1[0].east reads 1;\n    call pass(l1[0].a:5) to Y[1,0] at l1[0].east reads 1;\n");
    edit("    collect Y[0,0] from l1[0].east to l2[0]:1 reads 1 via cy;\n",
         "    collect Y[0,0] from l1[0].east to l2[0]:1 reads 1 via cy;\n    collect Y[1,0] from l1[0].east to l2[0]:1 reads 1 via cy;\n");
    edit("    drain Y[0,0] from l2[0]:1 to l3[0]:2 reads 1 via dc;\n",
         "    drain Y[0,0] from l2[0]:1 to l3[0]:2 reads 1 via dc;\n    drain Y[1,0] from l2[0]:1 to l3[0]:2 reads 1 via dc;\n");
    edit("    push Y[0,0] from l3[0]:2 to dma[0, 0] via st;\n",
         "    push Y[0,0] from l3[0]:2 to dma[0, 0] via st;\n    push Y[1,0] from l3[0]:2 to dma[0, 0] via st;\n");
    edit("    store Y[0,0] via st;\n", "    store Y[0,0] via st;\n    store Y[1,0] via st;\n");
    const DistributedProgram p = parse_distributed(t);
    const TileProgram in = distributed_inputs(p, 7);
    DistributedBehavioral lb;
    lb.run(p, in);
    DistributedTransactional lt(descriptor());
    lt.run(p, in, lb.executed());
    INFO(lt.value_failure());
    CHECK(lt.value_failure().empty());
    CHECK(value_differences(lt.values(), lb.values()).empty());
    std::vector<const Record*> lanes, passes;
    for (const Record& r : lt.records()) {
        if (r.leg == Leg::Lane) lanes.push_back(&r);
        if (r.leg == Leg::Compute) passes.push_back(&r);
    }
    REQUIRE(lanes.size() == 2);
    REQUIRE(passes.size() == 2);
    CHECK(lanes[1]->start >= passes[0]->finish);   // lane 5's credit returns with the first pass's read
    CHECK(passes[1]->start >= lanes[1]->finish);
}

TEST_CASE("L-T1: the L1 stations' tile-flow record: the stated legs on the Streamer's hops, no L1 residencies",
          "[program][csp][distributed][l1][lt1][record]") {
    const platform::DeploymentSpec spec = platform::read_spec_file(kDeck);
    for (const char* f : {kPass, kGemm}) {
        INFO(f);
        const Run r(f);
        const record::TileFlowRecord rec = record::build_csp2_record(r.p, r.lt, r.in, spec, 0);
        std::size_t down = 0, up = 0;
        for (const record::Transit& t : rec.transits) {
            const MeshAction& a = r.p.actions.at(t.op);
            if (a.kind == MeshAction::Kind::Stream) {
                ++down;
                CHECK(t.hop == static_cast<std::uint8_t>(sw::kpu::program::Hop::StreamerL2ToL1));
            }
            if (a.kind == MeshAction::Kind::Collect) {
                ++up;
                CHECK(t.hop == static_cast<std::uint8_t>(sw::kpu::program::Hop::StreamerL1ToL2));
            }
        }
        CHECK(down == (std::string(f) == kPass ? 2u : 0u));
        CHECK(up == 1);
        // Every L2 residency is an L2 slot's: the L1 stations are not in .tflow version 5.
        for (const auto& l2 : rec.l2_residency) CHECK(l2.slot < 8);
        // The collect's L2 tile is a result, as a drain-out's is (CodeRabbit, local review of 4a).
        const std::uint32_t into = std::string(f) == kPass ? 1u : 2u;
        bool found = false;
        for (const auto& l2 : rec.l2_residency)
            if (l2.slot == into) {
                found = true;
                CHECK(l2.copy == record::L2Residency::kResult);
            }
        CHECK(found);
    }
}

TEST_CASE("L-T1: a pass on a device with no fabric is not timed; L-T2 does not time the L1 stations yet",
          "[program][csp][distributed][l1][lt1][lt2]") {
    characterize::DeviceDescriptor bare = descriptor();
    bare.pe_rows = 0;
    bare.pe_cols = 0;
    const DistributedProgram p = parse_distributed(sample(kPass));
    const TileProgram in = distributed_inputs(p);
    DistributedBehavioral lb;
    lb.run(p, in);
    DistributedTransactional lt(bare);
    CHECK_THROWS_AS(lt.run(p, in, lb.executed()), NotTimed);
    CHECK_THROWS_WITH(lt.run(p, in, lb.executed()), ContainsSubstring("L-T1: a pass crosses the array, and the device declares no fabric"));
    const platform::DeviceSpecification d = platform::read_spec_file(kDeck).device(0);
    for (const char* f : {kPass, kGemm}) {
        const DistributedProgram q = parse_distributed(sample(f));
        const TileProgram qi = distributed_inputs(q);
        DistributedBehavioral qb;
        qb.run(q, qi);
        DistributedResource t2(d);
        CHECK_THROWS_AS(t2.run(q, qi, qb.executed()), NotTimed);
    }
}
