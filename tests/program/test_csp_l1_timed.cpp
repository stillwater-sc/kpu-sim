// ============================================================================
// tests/program/test_csp_l1_timed.cpp
// The L1 stations at L-T1 (#962; docs/plans/streamer-combiner-instructions.md, step 4a): a stated stream is one
// vector's move on its Streamer, under its lane's credit; a pass crosses the array, its lanes skewed one a cycle; a gemm
// into the north receiver has no drain-out, and its collect, on the Combiner, waits for the chain's last row. L-T1's
// values, applied in its own timed order, match L-B's bit for bit, and its tile-flow record passes its checker.
// L-T2 (step 4b) decomposes the same legs into their resources' transactions: a stream is an L2 row's read, the
// Streamer's write and an L1 write; a collect an L1 read, the Combiner's write and an L2 write, its stages' operands
// read into the Combiner beside it. Its values and its record pass as L-T1's do.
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
#include <sw/kpu/program/record/tile_flow_lod.hpp>
#include <sw/kpu/program/record/tile_flow_record.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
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

TEST_CASE("L-T1: the L1 stations' tile-flow record: a stream on the Streamer, a collect on the Combiner, each station's holds",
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
                CHECK(t.hop == static_cast<std::uint8_t>(sw::kpu::program::Hop::CombinerL1ToL2));
                CHECK(t.mover == static_cast<std::uint8_t>(sw::kpu::program::Mover::Combiner));
            }
        }
        CHECK(down == (std::string(f) == kPass ? 2u : 0u));
        CHECK(up == 1);
        // Every L2 residency is an L2 slot's; the L1 stations' holds are their own table (#962's viewer).
        for (const auto& l2 : rec.l2_residency) CHECK(l2.slot < 8);
        const bool pass = std::string(f) == kPass;
        std::set<std::string> held;
        for (const auto& h : rec.l1_residency) {
            CHECK(h.node == 0);
            CHECK(h.t0 <= h.t1);
            CHECK(h.reads == 1);
            held.insert(record::l1_station_name(h.station, h.lane));
        }
        CHECK(held == (pass ? std::set<std::string>{"a:5", "a:6", "east"} : std::set<std::string>{"north"}));
        // Its node's L1 station is modelled, its capacity the stations the program names (a pass names lane 5 and 6).
        bool l1 = false;
        for (const auto& st : rec.stations)
            if (st.kind == "l1") {
                l1 = true;
                CHECK(st.modelled);
                CHECK(st.capacity == (pass ? 3u : 1u));
            }
        CHECK(l1);
        CHECK(std::find(rec.unmodelled.begin(), rec.unmodelled.end(), "l1") == rec.unmodelled.end());
        // The pyramid has a row per station, and the record reads back whole.
        const auto lod = record::build_lod(rec);
        std::set<std::string> rows;
        for (const auto& row : lod.rows)
            if (row.kind == "l1_lane" || row.kind == "l1_receiver") rows.insert(row.name.substr(row.name.rfind('/') + 1));
        CHECK(rows == held);
        const std::string dir = (std::filesystem::temp_directory_path() / (std::string("kpu_l1_tflow_") + (pass ? "pass" : "gemm"))).string();
        std::filesystem::remove_all(dir);
        record::write_tflow(rec, dir);
        const record::TileFlowRecord back = record::read_tflow(dir);
        REQUIRE(back.l1_residency.size() == rec.l1_residency.size());
        for (std::size_t i = 0; i < rec.l1_residency.size(); ++i) {
            CHECK(back.l1_residency[i].station == rec.l1_residency[i].station);
            CHECK(back.l1_residency[i].lane == rec.l1_residency[i].lane);
            CHECK(back.l1_residency[i].t1 == rec.l1_residency[i].t1);
        }
        // The trust boundary (CodeRabbit, local review of #976): the writer refuses a time f64 cannot hold exactly,
        // and the reader a hold of no tile, an inverted one, or one on a node with no L1 station.
        const auto refused = [&](auto edit) {
            record::TileFlowRecord bad = rec;
            edit(bad.l1_residency.front());
            std::filesystem::remove_all(dir);
            try {
                record::write_tflow(bad, dir);
                (void)record::read_tflow(dir);
            } catch (const record::RecordError&) {
                return true;
            }
            return false;
        };
        CHECK(refused([](record::L1Residency& h) { h.t1 = (std::uint64_t{1} << 53) + 1; }));
        CHECK(refused([&](record::L1Residency& h) { h.tile = static_cast<std::uint32_t>(rec.tiles.size()); }));
        CHECK(refused([](record::L1Residency& h) { h.t0 = h.t1 + 1; }));
        CHECK(refused([](record::L1Residency& h) { h.node = 1; }));
        CHECK_FALSE(refused([](record::L1Residency&) {}));
        std::filesystem::remove_all(dir);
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

TEST_CASE("L-T1: a pass on a device with no fabric is not timed", "[program][csp][distributed][l1][lt1]") {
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
}

namespace {

struct Lt2Run {
    DistributedProgram p;
    TileProgram in;
    DistributedBehavioral lb;
    DistributedResource lt;
    explicit Lt2Run(const std::string& text)
        : p(parse_distributed(text)), in(distributed_inputs(p, 7)), lt(platform::read_spec_file(kDeck).device(0)) {
        lb.run(p, in);
        lt.run(p, in, lb.executed());
    }
    // Each transaction of action `i`'s `leg` that is not a side operand's, as "resource verb", block 0's path.
    std::vector<std::string> path(Leg leg, bool side = false) const {
        std::vector<std::string> out;
        for (const auto& t : lt.transactions())
            if (t.txn.leg == leg && t.txn.side == side && t.txn.block == 0)
                out.push_back(t.txn.resource.to_string() + " " + name(t.txn.verb));
        return out;
    }
};

} // namespace

TEST_CASE("L-T2: a stream and a collect cross their resources, and the values match L-B's",
          "[program][csp][distributed][l1][lt2]") {
    const Lt2Run r(sample(kPass));
    INFO(r.lt.value_failure());
    CHECK(r.lt.value_failure().empty());
    CHECK(value_differences(r.lt.values(), r.lb.values()).empty());
    // Two streams, each one 64-byte block from L2 bank 0 (A[0,0]'s slot) to the lane.
    CHECK(r.path(Leg::Lane) == std::vector<std::string>{"l2[0].bank[0] read", "str[0] write", "l1[0].a:5 write",
                                                         "l2[0].bank[0] read", "str[0] write", "l1[0].a:6 write"});
    // The pass: the fabric's one push; no drain-out.
    CHECK(r.path(Leg::Compute) == std::vector<std::string>{"cf[0] push"});
    CHECK(r.path(Leg::DrainOut).empty());
    // The collect: out of the east receiver, through the Combiner, into l2[0]:1.
    CHECK(r.path(Leg::Collect) == std::vector<std::string>{"l1[0].east read", "cmb[0] write", "l2[0].bank[1] write"});
    // A stream's L2 hop serves one row: a quarter of the row's bytes for an int8 lane of 16, timed as the whole row.
    for (const auto& t : r.lt.transactions())
        if (t.txn.leg == Leg::Lane && t.txn.resource.kind == ResourceKind::L2Bank) {
            const double row = double(r.lt.resources().l2_row_bytes()) / r.lt.resources().rate(ResourceKind::L2Bank);
            CHECK(t.finish - t.start == row);
        }
    // Its resources: the L1 stations and the Combiner, which the program states. Each L1 stream buffer is its own
    // resource, with one port: the pass's lanes (a:5..7, half-open: 5 and 6) and its receiver (east), and no other.
    const Resources& res = r.lt.resources();
    for (std::uint32_t m : {5u, 6u}) {
        const ResourceId lane{ResourceKind::L1Lane, 0, m};
        CHECK(lane.to_string() == "l1[0].a:" + std::to_string(m));
        REQUIRE(res.has(lane));
        CHECK(res.ports(lane) == 1);
    }
    const ResourceId east{ResourceKind::L1Receiver, 0, 1};
    CHECK(east.to_string() == "l1[0].east");
    REQUIRE(res.has(east));
    CHECK(res.ports(east) == 1);
    CHECK_FALSE(res.has({ResourceKind::L1Receiver, 0, 0}));   // north: nothing writes it
    CHECK_FALSE(res.has({ResourceKind::L1Lane, 0, 4}));
    CHECK_FALSE(res.has({ResourceKind::L1Lane, 0, 7}));
    CHECK(res.has({ResourceKind::Combiner, 0, 0}));
    // One-way: every transaction on a lane is a write, every one on a receiver a read.
    for (const auto& t : r.lt.transactions()) {
        if (t.txn.resource.kind == ResourceKind::L1Lane) CHECK(t.txn.verb == Verb::Write);
        if (t.txn.resource.kind == ResourceKind::L1Receiver) CHECK(t.txn.verb == Verb::Read);
    }
}

TEST_CASE("L-T2: a wide vector's stream reads as many L2 rows as it takes", "[program][csp][distributed][l1][lt2]") {
    // An fp32 row of 32 elements, 128 bytes, held in lane a:5: two 64-byte L2 rows (CodeRabbit, local review of 4b).
    const Lt2Run r(R"(csp 2
program wide machine mesh(1x1) {
  tensor A[16,32] fp32 tile 16x32 in;
  channel ld : dma[0, 0] -> l3[0] slots 0;
  channel fa : bm.a[0] -> l2[0] slots 0;
  process dma[0, 0] { load A[0,0] to l3[0]:0 reads 1 via ld; }
  process bm.a[0] { feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa; }
  process str[0] { stream A[0,0] row 3 from l2[0]:0 to l1[0].a:5 reads 0; }
}
)");
    INFO(r.lt.value_failure());
    CHECK(r.lt.value_failure().empty());
    const Resources& res = r.lt.resources();
    REQUIRE(res.l2_row_bytes() == 64);
    double l2 = 0.0;
    for (const auto& t : r.lt.transactions())
        if (t.txn.leg == Leg::Lane && t.txn.resource.kind == ResourceKind::L2Bank) l2 += t.finish - t.start;
    CHECK(l2 == 2.0 * double(res.l2_row_bytes()) / res.rate(ResourceKind::L2Bank));
}

TEST_CASE("L-T2: a gemm into the north receiver has no drain-out; a collect's stage operand is read into the Combiner",
          "[program][csp][distributed][l1][lt2]") {
    const Lt2Run g(sample(kGemm));
    CHECK(g.lt.value_failure().empty());
    CHECK(value_differences(g.lt.values(), g.lb.values()).empty());
    CHECK(g.path(Leg::DrainOut).empty());
    CHECK(g.path(Leg::Collect) == std::vector<std::string>{"l1[0].north read", "cmb[0] write", "l2[0].bank[2] write"});
    // A bias, added by the Combiner: its read is a side leg, L2 -> the Combiner, and it is in before the result moves.
    std::string t = sample(kGemm);
    const auto edit = [&](const std::string& from, const std::string& to) {
        const auto at = t.find(from);
        REQUIRE(at != std::string::npos);
        t.replace(at, from.size(), to);
    };
    edit("tensor A[16,16] int8", "tensor A[16,16] fp32");
    edit("tensor B[16,16] int8", "tensor B[16,16] fp32");
    edit("tensor C[16,16] int32", "vector b[16] fp32 tile 16 in;\n  tensor C[16,16] fp32");
    edit("channel ld : dma[0, 0] -> l3[0] slots 0, 1;", "channel ld : dma[0, 0] -> l3[0] slots 0, 1, 3;\n  channel fx : bm.x[0] -> l2[0] slots 3;");
    edit("    store C[0,0] via st;", "    load b[0] to l3[0]:3 reads 1 via ld;\n    store C[0,0] via st;");
    edit("  process bm.b[0] {", "  process bm.x[0] {\n    feed b[0] from l3[0]:3 to l2[0]:3 reads 1 via fx;\n  }\n  process bm.b[0] {");
    edit("via cc then relu;", "via cc then add(b[0] at l2[0]:3), relu;");
    const Lt2Run b(t);
    INFO(b.lt.value_failure());
    CHECK(b.lt.value_failure().empty());
    CHECK(value_differences(b.lt.values(), b.lb.values()).empty());
    CHECK(b.path(Leg::Collect, true) == std::vector<std::string>{"l2[0].bank[3] read", "cmb[0] read"});
    double side_done = 0.0, first_move = 1e300;
    for (const auto& x : b.lt.transactions()) {
        if (x.txn.leg != Leg::Collect) continue;
        if (x.txn.side) side_done = std::max(side_done, x.finish);
        else first_move = std::min(first_move, x.start);
    }
    CHECK(first_move >= side_done);
}

TEST_CASE("L-T2: a program with no L1 stations has no L1 or Combiner resource", "[program][csp][distributed][l1][lt2]") {
    const Lt2Run r(R"(csp 2
program plain machine mesh(1x1) {
  tensor A[16,16] int8 tile 16x16 in;
  tensor B[16,16] int8 tile 16x16 in;
  tensor C[16,16] int32 tile 16x16 out;
  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 1;
  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
    store C[0,0] via st;
  }
  process bm.a[0] { feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa; }
  process bm.b[0] { feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb; }
  process cf[0] { call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc; }
  process bm.c[0] { drain C[0,0] from l2[0]:2 to l3[0]:2 reads 1 via dc; }
  process bm.N[0] { push C[0,0] from l3[0]:2 to dma[0, 0] via st; }
}
)");
    CHECK(r.lt.value_failure().empty());
    for (const auto& [id, ports] : r.lt.resources().all()) {
        CHECK(id.kind != ResourceKind::L1Lane);
        CHECK(id.kind != ResourceKind::L1Receiver);
        CHECK(id.kind != ResourceKind::Combiner);
    }
}

TEST_CASE("L-T2's record of the L1 stations: their resources are rows, every transaction on one",
          "[program][csp][distributed][l1][lt2][record]") {
    const platform::DeploymentSpec spec = platform::read_spec_file(kDeck);
    for (const char* f : {kPass, kGemm}) {
        INFO(f);
        const Lt2Run r(sample(f));
        const record::TileFlowRecord rec = record::build_csp2_lt2_record(r.p, r.lt, r.in, spec, 0);
        std::set<std::string> kinds;
        for (const auto& x : rec.resources) kinds.insert(x.kind);
        // The stations, one-way and one port each: a pass's lanes and its receiver; a gemm's receiver alone.
        CHECK(kinds.count("l1lane") == (std::string(f) == kPass ? 1u : 0u));
        CHECK(kinds.count("l1receiver") == 1);
        CHECK(kinds.count("l1") == 0);
        CHECK(kinds.count("combiner") == 1);
        for (const auto& x : rec.resources)
            if (x.kind == "l1lane" || x.kind == "l1receiver") CHECK(x.ports == 1);
        CHECK(rec.transactions.size() == r.lt.transactions().size());
    }
}

TEST_CASE("L-T2: an L1 stream buffer is one-way: a lane only written, a receiver only read",
          "[program][csp][distributed][l1][lt2]") {
    // Each is tied to one one-directional link of the array's, so it is not double-ported (the user's rule,
    // 2026-12-22): the Streamer writes a lane, the Combiner reads a receiver, and no hop does the other.
    const ResourceId a5{ResourceKind::L1Lane, 0, 5}, b3{ResourceKind::L1Lane, 0, kL1LaneB + 3};
    const ResourceId north{ResourceKind::L1Receiver, 0, 0}, south{ResourceKind::L1Receiver, 0, 2};
    CHECK(b3.to_string() == "l1[0].b:3");
    CHECK(south.to_string() == "l1[0].south");
    CHECK(make_hop(a5, Verb::Write).verb == Verb::Write);
    CHECK(make_hop(north, Verb::Read).verb == Verb::Read);
    CHECK_THROWS_WITH(make_hop(a5, Verb::Read), ContainsSubstring("l1[0].a:5 cannot read: an L1 lane is one-way"));
    CHECK_THROWS_WITH(make_hop(b3, Verb::Push), ContainsSubstring("l1[0].b:3 cannot push: an L1 lane is one-way"));
    CHECK_THROWS_WITH(make_hop(north, Verb::Write),
                      ContainsSubstring("l1[0].north cannot write: an L1 receiver is one-way"));
    CHECK_THROWS_WITH(make_hop(south, Verb::Push), ContainsSubstring("l1[0].south cannot push"));
    // A wide side's lanes keep their own resources: A lane 65536 is not B lane 0 (CodeRabbit on #975), and an index
    // that would reach the B lanes' is refused.
    Resources res(platform::read_spec_file(kDeck).device(0), 1);
    SlotRef a{};
    a.pool = SlotRef::Pool::L1;
    a.station = SlotRef::Station::A;
    a.slot = 65536;
    SlotRef b0 = a;
    b0.station = SlotRef::Station::B;
    b0.slot = 0;
    const ResourceId ra = res.add_lane(a), rb = res.add_lane(b0);
    CHECK_FALSE(ra == rb);
    CHECK(ra.to_string() == "l1[0].a:65536");
    CHECK(rb.to_string() == "l1[0].b:0");
    a.slot = kL1LaneB;
    CHECK_THROWS_WITH(res.add_lane(a), ContainsSubstring("past the lanes L-T2 can name"));
}

TEST_CASE("L-T2: a gemm into north and a pass into east use their own receivers, each with its own port",
          "[program][csp][distributed][l1][lt2]") {
    const Lt2Run g(sample(kGemm));
    const Resources& res = g.lt.resources();
    REQUIRE(res.has({ResourceKind::L1Receiver, 0, 0}));
    CHECK(res.ports({ResourceKind::L1Receiver, 0, 0}) == 1);
    CHECK_FALSE(res.has({ResourceKind::L1Receiver, 0, 1}));
    // The gemm's lanes are its implicit Streamer's: L-T2 times its operand streams on str[0] and cf[0], not on a lane.
    for (const auto& [id, ports] : res.all()) CHECK(id.kind != ResourceKind::L1Lane);
}
