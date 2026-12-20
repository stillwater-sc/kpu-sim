// ============================================================================
// tests/program/test_csp2_lt2.cpp
// L-T2 on csp 2 (#283; docs/plans/lt2-resource-transactional.md): the resources a deployment names, and each leg
// decomposed into ADR 0002 §3.3's transactions (step 1); the schedule and its values (step 2); and the ordering
// contract with L-T1 (step 4, ADR 0002 §2.3.3); and stepping, L-T2 a transaction a step and L-B an action a step
// (step 5, csp/distributed_step.hpp); and its record, lt2.tflow (#286's first slice).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/mesh/mesh_beat.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_resource.hpp>
#include <sw/kpu/program/csp/distributed_step.hpp>
#include <sw/kpu/program/csp/distributed_transactional.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/record/tile_flow_record.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace sw::kpu::program;
namespace csp = sw::kpu::program::csp;
using Catch::Matchers::ContainsSubstring;
using csp::ResourceKind;
using csp::Verb;
using Leg = csp::DistributedTransactional::Leg;

namespace {

platform::DeviceSpecification deck(const std::string& name) {
    return platform::read_spec_file("tests/program/deploy/" + name).device(0);
}

characterize::DeviceDescriptor descriptor(const platform::DeviceSpecification& d) {
    platform::DeploymentSpec one;
    one.devices = {d};
    return one.device_view(0);
}

csp::DistributedProgram csp2_file(const std::string& name) {
    std::ifstream in("tests/program/csp2/" + name, std::ios::binary);
    REQUIRE(in.good());
    std::ostringstream ss;
    ss << in.rdbuf();
    return csp::lang::parse_distributed(ss.str());
}

csp::DistributedProgram gemm_on(const platform::DeviceSpecification& d, Dim n, Dim k) {
    csp::gen::DistributedGemm g;
    g.m = g.n = n;
    g.k = k;
    g.tile = 16;
    g.ab_type = "int8";
    g.c_type = "int32";
    return csp::gen::generate_distributed_gemm(g, d);
}

struct Decomposed {
    std::vector<csp::LegPath> legs;
    std::vector<std::tuple<std::size_t, Leg, std::string>> lt1;   // L-T1's legs: (action, leg, tile)
    std::size_t results = 0;                                       // the calls that open a result
};

// L-B's order, then the decomposition, with L-T1's legs on the same order beside it.
Decomposed decompose(const csp::DistributedProgram& p, const platform::DeviceSpecification& d) {
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    csp::Resources res(d, p.node_count());
    Decomposed out;
    out.legs = csp::decompose(p, in, lb.executed(), res);
    csp::DistributedTransactional lt(descriptor(d));
    lt.run(p, in, lb.executed());
    for (const auto& r : lt.records()) out.lt1.emplace_back(r.action, r.leg, r.tile.to_string());
    for (const csp::MeshAction& a : p.actions)
        if (a.kind == csp::MeshAction::Kind::Call && !a.accumulate) ++out.results;
    return out;
}

// What every decomposition must satisfy (the plan's §6, invariants 1 and 2).
void check_invariants(const Decomposed& dc) {
    std::size_t drain_outs = 0;
    std::vector<std::tuple<std::size_t, Leg, std::string>> own;
    for (const csp::LegPath& l : dc.legs) {
        CAPTURE(l.action, csp::DistributedTransactional::name(l.leg), l.tile.to_string());
        REQUIRE_FALSE(l.path.empty());
        for (const csp::Hop& h : l.path) {
            CHECK(csp::allowed(h.resource.kind, h.verb));
            if (h.resource.kind == ResourceKind::Fabric) CHECK(h.verb == Verb::Push);   // never a read of the fabric
        }
        if (!l.side) own.emplace_back(l.action, l.leg, l.tile.to_string());
        if (l.leg == Leg::Compute && !l.side) {
            CHECK(l.bytes == 0);
            CHECK(l.path.size() == 1);
            continue;
        }
        // The blocks cover the tile's bytes, each block once per hop.
        CHECK(l.bytes > 0);
        CHECK(std::uint64_t(l.blocks) * csp::kLt2BlockBytes >= l.bytes);
        CHECK(std::uint64_t(l.blocks - 1) * csp::kLt2BlockBytes < l.bytes);
        const std::vector<csp::ResourceTxn> tx = csp::expand(l);
        CHECK(tx.size() == std::size_t(l.blocks) * l.path.size());
        std::map<std::uint32_t, std::uint64_t> per_hop;
        for (const csp::ResourceTxn& t : tx) per_hop[t.hop] += t.bytes;
        for (const auto& [h, b] : per_hop) CHECK(b == l.bytes);
        if (l.leg == Leg::DrainOut) {
            // A drain is a push out of the compute tile, then writes (ADR 0002 §3.3).
            ++drain_outs;
            CHECK(l.path.front().resource.kind == ResourceKind::Fabric);
            CHECK(l.path.front().verb == Verb::Push);
            for (std::size_t k = 1; k < l.path.size(); ++k) CHECK(l.path[k].verb == Verb::Write);
        }
        if (l.leg == Leg::Hop) {
            bool link = false;
            for (const csp::Hop& h : l.path) link = link || h.resource.kind == ResourceKind::NocLink;
            CHECK(link);
        }
    }
    CHECK(drain_outs == dc.results);
    // Its own legs are L-T1's, one for one: L-T2 refines L-T1's legs, and drops or adds none.
    std::sort(own.begin(), own.end());
    std::vector<std::tuple<std::size_t, Leg, std::string>> lt1 = dc.lt1;
    std::sort(lt1.begin(), lt1.end());
    CHECK(own == lt1);
}

}  // namespace

TEST_CASE("L-T2: the vocabulary is ADR 0002 §3.3's: the compute tile only pushes", "[program][csp][lt2]") {
    for (ResourceKind k : {ResourceKind::Memory, ResourceKind::DmaEngine, ResourceKind::L3Bank, ResourceKind::BlockMover,
                           ResourceKind::NocLink, ResourceKind::L2Bank, ResourceKind::Streamer}) {
        CHECK(csp::allowed(k, Verb::Read));
        CHECK(csp::allowed(k, Verb::Write));
        CHECK_FALSE(csp::allowed(k, Verb::Push));
    }
    CHECK(csp::allowed(ResourceKind::Fabric, Verb::Push));
    CHECK_FALSE(csp::allowed(ResourceKind::Fabric, Verb::Read));
    CHECK_FALSE(csp::allowed(ResourceKind::Fabric, Verb::Write));
    CHECK_THROWS_WITH(csp::make_hop({ResourceKind::Fabric, 0, 0}, Verb::Read), ContainsSubstring("only pushes"));
    CHECK_THROWS_WITH(csp::make_hop({ResourceKind::L3Bank, 0, 1}, Verb::Push), ContainsSubstring("l3[0].bank[1] cannot push"));
    // A block is the mesh's beat, the unit L-CA's banks arbitrate.
    STATIC_REQUIRE(csp::kLt2BlockBytes == sw::kpu::cycle::kMeshBeatBytes);
}

TEST_CASE("L-T2: the resources come from the deployment, with their ports", "[program][csp][lt2]") {
    const platform::DeviceSpecification d = deck("kpu_dmm_2x2.json");
    const csp::Resources res(d, 4);
    const auto& c = d.cluster.value_or(platform::DeviceSpecification::Cluster{});
    CHECK(res.ports({ResourceKind::Memory, 0, 0}) == d.memory.dram->channels);
    CHECK(res.ports({ResourceKind::DmaEngine, 0, 0}) == 1);
    CHECK(res.ports({ResourceKind::L3Bank, 3, c.l3_tile.banks - 1}) == c.l3_tile.bank_ports);
    CHECK(res.ports({ResourceKind::Streamer, 2, 0}) == c.compute_tile.streamers.count);
    CHECK(res.has({ResourceKind::BlockMover, 1, static_cast<std::uint32_t>(csp::Role::Drain)}));
    CHECK_FALSE(res.has({ResourceKind::L3Bank, 0, c.l3_tile.banks}));
    CHECK_FALSE(res.has({ResourceKind::Fabric, 4, 0}));
    // A slot's bank is slot mod banks, as at L-CA (mesh_slots.hpp).
    CHECK(res.bank(csp::SlotRef{csp::SlotRef::Pool::L3, 1, c.l3_tile.banks + 1}) ==
          csp::ResourceId{ResourceKind::L3Bank, 1, 1});
    CHECK(res.bank(csp::SlotRef{csp::SlotRef::Pool::L2, 2, c.compute_tile.l2.banks + 2}) ==
          csp::ResourceId{ResourceKind::L2Bank, 2, 2});
    CHECK_THROWS_WITH(res.ports({ResourceKind::Fabric, 9, 0}), ContainsSubstring("has no cf[9]"));
    CHECK_THROWS_WITH(csp::Resources(deck("kpu_t16.json"), 1), ContainsSubstring("dmm_mesh"));
}

TEST_CASE("L-T2: a load's tile crosses memory, its DMA engine and its L3 bank in 64-byte blocks", "[program][csp][lt2]") {
    const platform::DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const csp::DistributedProgram p = gemm_on(d, 16, 16);
    const Decomposed dc = decompose(p, d);
    const csp::LegPath* load = nullptr;
    for (const csp::LegPath& l : dc.legs)
        if (l.leg == Leg::Load && !load) load = &l;
    REQUIRE(load);
    const TileProgram in = csp::distributed_inputs(p, 3);
    const TensorOperand& o = in.operand(load->tile.operand);
    // Its operand's width, padded to whole beats, as L-T1 and L-CA size it (#786, #415): an int8 16x16 tile is 256 B.
    const std::uint64_t bytes = csp::tile_bytes(o, load->tile);
    CHECK(bytes == (o.type == "int8" ? 256u : 1024u));
    CHECK(load->bytes == bytes);
    CHECK(load->blocks == (bytes + 63) / 64);
    REQUIRE(load->path.size() == 3);
    CHECK(load->path[0].resource.kind == ResourceKind::Memory);
    CHECK(load->path[0].verb == Verb::Read);
    CHECK(load->path[1].resource.kind == ResourceKind::DmaEngine);
    CHECK(load->path[2].resource.kind == ResourceKind::L3Bank);
    CHECK(load->path[2].verb == Verb::Write);
    CHECK(csp::expand(*load).size() == std::size_t(load->blocks) * 3);
}

TEST_CASE("L-T2: every leg decomposes into §3.3's transactions, and its own legs are L-T1's", "[program][csp][lt2]") {
    SECTION("gemm on 1x1, 2x2 and 4x4 meshes: the hops cross NoC links") {
        for (const char* mesh : {"1x1", "2x2", "4x4"}) {
            CAPTURE(mesh);
            const platform::DeviceSpecification d = deck(std::string("kpu_dmm_") + mesh + ".json");
            const csp::DistributedProgram p = gemm_on(d, std::string(mesh) == "4x4" ? 64 : 32, 64);
            const Decomposed dc = decompose(p, d);
            check_invariants(dc);
            std::size_t hops = 0;
            for (const csp::LegPath& l : dc.legs) hops += l.leg == Leg::Hop;
            if (std::string(mesh) != "1x1") CHECK(hops > 0);
        }
    }
    SECTION("the checked-in csp 2 programs: LU (its pivots), fp32 matmul, epilogues, int8 with a bias row") {
        for (const char* f : {"lu_32_t16.csp", "lu_64_t16.csp", "matmul_48x48x48_t16.csp", "matmul_7x5x6_t3x2x4.csp",
                              "linear_64_t16_relu.csp", "matmul_int8_16_t4_bias_row.csp", "matmul_int8_nested_acc.csp",
                              "matmul_48_stage_a.csp"}) {
            CAPTURE(f);
            check_invariants(decompose(csp2_file(f), deck("kpu_dmm_1x1.json")));
        }
    }
}

TEST_CASE("L-T2: a side operand is read into its mover, beside the leg's tile", "[program][csp][lt2]") {
    // linear_64_t16_relu's gemms apply add(b), relu on the result path: the bias is read into the Streamer.
    // The bound LU's laswp is a permuted feed: its pivot is read into the BlockMover.
    struct Case {
        csp::DistributedProgram p;
        const char* deck;
        ResourceKind into;
    };
    std::ifstream f("tests/program/csp/distributed/lu_2x2_64_cyclic.dcsp");
    REQUIRE(f.good());
    std::stringstream ss;
    ss << f.rdbuf();
    const std::vector<Case> cases{{csp2_file("linear_64_t16_relu.csp"), "kpu_dmm_1x1.json", ResourceKind::Streamer},
                                  {csp::lang::parse_distributed(ss.str()), "kpu_dmm_2x2.json", ResourceKind::BlockMover}};
    for (const Case& c : cases) {
        CAPTURE(c.p.name);
        const Decomposed dc = decompose(c.p, deck(c.deck));
        check_invariants(dc);
        std::size_t sides = 0;
        for (const csp::LegPath& l : dc.legs) {
            if (!l.side) continue;
            REQUIRE(l.path.size() == 2);
            CHECK((l.path[0].resource.kind == ResourceKind::L3Bank || l.path[0].resource.kind == ResourceKind::L2Bank));
            CHECK(l.path[0].verb == Verb::Read);
            CHECK(l.path[1].verb == Verb::Read);
            sides += l.path[1].resource.kind == c.into;
        }
        CHECK(sides > 0);
    }
}

// ---- step 2: the schedule and the values ----

namespace {

struct Lt2Run {
    std::string failure;
    std::vector<std::string> diffs;
    csp::DistributedTransactional::Cycle makespan = 0, lt1_makespan = 0;
    std::map<csp::ResourceId, csp::DistributedResource::Use> use;
    std::size_t transactions = 0;
};

// L-B, then L-T1 and L-T2 on its order: L-T2's values, applied in its timed order, against L-B's.
Lt2Run lt2_of(const csp::DistributedProgram& p, const platform::DeviceSpecification& d) {
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    csp::DistributedResource lt(d);
    Lt2Run out;
    out.makespan = lt.run(p, in, lb.executed()).makespan;
    out.failure = lt.value_failure();
    if (out.failure.empty()) out.diffs = csp::value_differences(lt.values(), lb.values());
    out.use = lt.use();
    out.transactions = lt.transactions().size();
    for (const auto& r : lt.records()) {
        CHECK(r.start >= r.ready);
        CHECK(r.finish >= r.start);
    }
    for (const auto& t : lt.transactions()) CHECK(t.finish >= t.start);
    csp::DistributedTransactional l1(descriptor(d));
    out.lt1_makespan = l1.run(p, in, lb.executed()).makespan;
    return out;
}

// Two tiles loaded into L3 slots 0 and `b_slot`, fed to L2 by two movers, multiplied, drained and stored. The
// feed of A runs while B is loaded, so the two share a bank when `b_slot` is in A's.
std::string two_feeds(std::uint32_t b_slot) {
    const std::string b = std::to_string(b_slot);
    return R"(csp 2
program two_feeds machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor C[16,16] fp32 tile 16x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, )" + b + R"(;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 5;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 1;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:)" + b + R"( reads 1 via ld;
    store C[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:)" + b + R"( to l2[0]:1 reads 1 via fb;
  }
  process cf[0] {
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) to C[0,0] at l2[0]:5 reads 1 via cc;
  }
  process bm.c[0] {
    drain C[0,0] from l2[0]:5 to l3[0]:2 reads 1 via dc;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:2 to dma[0, 0] via st;
  }
}
)";
}

// The time L3 banks' transactions waited behind another leg's.
double l3_contended(const Lt2Run& r) {
    double w = 0.0;
    for (const auto& [id, u] : r.use)
        if (id.kind == ResourceKind::L3Bank) w += u.contended;
    return w;
}

}  // namespace

TEST_CASE("L-T2: a port's rate comes from the deployment, in KPU cycles", "[program][csp][lt2]") {
    const platform::DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const csp::Resources res(d, 1);
    // A DRAM channel: 8533 MT/s across 16 bits, at L-CA's 1 GHz KPU clock.
    CHECK(res.rate(ResourceKind::Memory) == 8533.0 * 16.0 / 8.0 / 1000.0);
    CHECK(res.rate(ResourceKind::L3Bank) == 64.0);                         // a beat a cycle
    CHECK(res.rate(ResourceKind::L2Bank) == 64.0 * 0.25);                  // a 64-byte row (one vector) a 250 MHz cycle
    CHECK(res.rate(ResourceKind::DmaEngine) == d.dma.bytes_per_cycle);
    CHECK(res.rate(ResourceKind::Streamer) == d.cluster->compute_tile.streamers.bytes_per_cycle);
    CHECK_THROWS_WITH(res.rate(ResourceKind::Fabric), ContainsSubstring("no rate"));
    // A faster L2 clock moves its rows faster.
    CHECK(csp::Resources(d, 1, csp::Lt2Clocks{1.0, 0.5}).rate(ResourceKind::L2Bank) == 32.0);
    CHECK_THROWS_WITH(csp::Resources(d, 1, csp::Lt2Clocks{0.0, 0.25}), ContainsSubstring("positive"));
}

TEST_CASE("L-T2's values, applied in its timed order, are L-B's in every slot and in DRAM", "[program][csp][lt2]") {
    SECTION("gemm on 1x1, 2x2 and 4x4 meshes, K split") {
        for (const char* mesh : {"1x1", "2x2", "4x4"}) {
            CAPTURE(mesh);
            const platform::DeviceSpecification d = deck(std::string("kpu_dmm_") + mesh + ".json");
            const Lt2Run r = lt2_of(gemm_on(d, std::string(mesh) == "4x4" ? 64 : 32, 64), d);
            INFO(r.failure);
            CHECK(r.failure.empty());
            CHECK(r.diffs.empty());
            CHECK(r.makespan > 0);
            CHECK(r.transactions > 0);
        }
    }
    SECTION("the checked-in csp 2 programs: LU (its pivots and swaps), fp32 and int8 matmuls, epilogues") {
        for (const char* f : {"lu_32_t16.csp", "lu_64_t16.csp", "matmul_48x48x48_t16.csp", "matmul_7x5x6_t3x2x4.csp",
                              "linear_64_t16_relu.csp", "matmul_int8_16_t4_bias_row.csp", "matmul_int8_nested_acc.csp",
                              "matmul_48_stage_a.csp"}) {
            CAPTURE(f);
            const Lt2Run r = lt2_of(csp2_file(f), deck("kpu_dmm_1x1.json"));
            INFO(r.failure);
            CHECK(r.failure.empty());
            CAPTURE(r.diffs);
            CHECK(r.diffs.empty());
        }
    }
}

TEST_CASE("L-T2: a feed and a load on one L3 bank wait for each other; on two banks they do not", "[program][csp][lt2]") {
    const platform::DeviceSpecification d = deck("kpu_dmm_1x1.json");
    REQUIRE(d.cluster);
    const std::uint32_t banks = d.cluster->l3_tile.banks;
    REQUIRE(banks > 1);
    // B in slot `banks` shares A's bank 0; in slot 1 it has its own.
    const Lt2Run same = lt2_of(csp::lang::parse_distributed(two_feeds(banks)), d);
    const Lt2Run apart = lt2_of(csp::lang::parse_distributed(two_feeds(1)), d);
    INFO(same.failure << apart.failure);
    REQUIRE(same.failure.empty());
    REQUIRE(apart.failure.empty());
    CHECK(same.diffs.empty());
    CHECK(apart.diffs.empty());
    // A feed of A reads bank 0 while the load of B writes B's slot: the same bank, or another.
    CHECK(l3_contended(same) > 0.0);
    CHECK(l3_contended(apart) == 0.0);
    // L-T1 cannot see the bank: one tile move costs the same in either slot.
    CHECK(same.lt1_makespan == apart.lt1_makespan);
}

TEST_CASE("L-T2: a schedule its values cannot run in names L-T2", "[program][csp][lt2]") {
    // apply_timed with L-T2's name: a feed moved before its load fails, as L-T1's does (#795), naming the level.
    const platform::DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const csp::DistributedProgram p = csp::lang::parse_distributed(two_feeds(1));
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    csp::DistributedResource lt(d);
    lt.run(p, in, lb.executed());
    REQUIRE(lt.value_failure().empty());
    std::vector<csp::DistributedTransactional::Span> spans = lt.spans(lb.executed());
    for (auto& s : spans)
        if (p.actions[s.action].kind == csp::MeshAction::Kind::Feed) s.start = 0, s.finish = 1;
    csp::ActionValues v;
    const std::string why = csp::DistributedTransactional::apply_timed(v, p, in, spans, "L-T2");
    CHECK_THAT(why, ContainsSubstring("L-T2's schedule starts"));
    CHECK_THAT(why, ContainsSubstring("holds nothing yet"));
}

TEST_CASE("L-T2: a permuted feed's mover holds the pivot before it writes a block", "[program][csp][lt2]") {
    // The bound LU's laswp is a permuted feed: its BlockMover reads the pivot, then writes the tile's rows in the
    // pivot's order, so every write of the tile starts after the pivot's last read (CodeRabbit, local review of
    // step 2).
    std::ifstream f("tests/program/csp/distributed/lu_2x2_64_cyclic.dcsp");
    REQUIRE(f.good());
    std::stringstream ss;
    ss << f.rdbuf();
    const csp::DistributedProgram p = csp::lang::parse_distributed(ss.str());
    const platform::DeviceSpecification d = deck("kpu_dmm_2x2.json");
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    csp::DistributedResource lt(d);
    lt.run(p, in, lb.executed());
    REQUIRE(lt.value_failure().empty());
    std::map<std::size_t, double> pivot_in, first_write;
    for (const auto& t : lt.transactions()) {
        if (t.txn.leg != Leg::Feed || t.txn.resource.kind != ResourceKind::BlockMover) continue;
        if (t.txn.side) pivot_in[t.txn.action] = std::max(pivot_in[t.txn.action], t.finish);
        else if (!first_write.count(t.txn.action) || t.start < first_write[t.txn.action]) first_write[t.txn.action] = t.start;
    }
    REQUIRE_FALSE(pivot_in.empty());
    for (const auto& [a, t] : pivot_in) {
        CAPTURE(a);
        REQUIRE(first_write.count(a));
        CHECK(first_write[a] >= t);
    }
}

namespace {

using Record = csp::DistributedTransactional::Record;
using LegKey = std::tuple<std::size_t, Leg, std::string>;   // (action, leg, tile)

std::string leg_name(const LegKey& k) {
    return "action " + std::to_string(std::get<0>(k)) + "'s " + csp::DistributedTransactional::name(std::get<1>(k)) +
           " of " + std::get<2>(k);
}

// Each process's issue order: its legs by start, ties in the walker's order. A Streamer's drain-outs are their own
// queue (with the fabric's own drain lanes they issue apart from its feeds).
std::map<std::string, std::vector<LegKey>> issue_order(const std::vector<Record>& rs) {
    std::map<std::string, std::vector<std::pair<std::size_t, std::size_t>>> by;   // (start, index)
    for (std::size_t k = 0; k < rs.size(); ++k)
        by[rs[k].process + (rs[k].leg == Leg::DrainOut ? "/drain" : "")].emplace_back(rs[k].start, k);
    std::map<std::string, std::vector<LegKey>> out;
    for (auto& [proc, v] : by) {
        std::sort(v.begin(), v.end());
        for (const auto& [start, k] : v) out[proc].emplace_back(rs[k].action, rs[k].leg, rs[k].tile.to_string());
    }
    return out;
}

// The contract's inputs: one program's L-T1 and L-T2 runs, on L-B's order.
struct Both {
    std::vector<std::size_t> executed;
    std::vector<Record> lt1, lt2;
    std::vector<csp::DistributedResource::Timed> timed;
    std::vector<csp::LegPath> legs;
    std::map<csp::ResourceKind, double> rate;
    double l2_row_bytes = 64.0;
};

Both both_of(const csp::DistributedProgram& p, const platform::DeviceSpecification& d) {
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    Both b;
    b.executed = lb.executed();
    csp::DistributedTransactional l1(descriptor(d));
    l1.run(p, in, b.executed);
    b.lt1 = l1.records();
    csp::DistributedResource l2(d);
    l2.run(p, in, b.executed);
    REQUIRE(l2.value_failure().empty());
    b.lt2 = l2.records();
    b.timed = l2.transactions();
    csp::Resources res(d, p.node_count());
    b.legs = csp::decompose(p, in, b.executed, res);
    for (const auto& [id, ports] : res.all())
        if (id.kind != ResourceKind::Fabric) b.rate[id.kind] = res.rate(id.kind);
    b.l2_row_bytes = double(res.l2_row_bytes());
    return b;
}

struct Verdict {
    std::vector<std::string> violations;
    std::size_t legs = 0, uncontended = 0, slower = 0;
};

// ADR 0002 §2.3.3's ordering contract, as the plan's step 4 states it:
//   1. every process issues its legs in the same order at L-T1 and at L-T2, and in L-B's order of their actions;
//   2. no leg is shorter at L-T2 than at L-T1: L-T2 times every hop of the leg, L-T1's lane among them;
//   3. a leg that never waited behind another leg's transaction takes at most its own pipeline: its side operands'
//      reads, then its blocks through its path, the slowest hop's time per block plus the other hops' fill.
// Bound 3 is L-T2's own bottleneck and not L-T1's rate: L-T2's slowest hop is often one L-T1 does not see (an L2
// bank's 250 MHz rows under a stream, a DRAM channel under a load).
Verdict contract(const Both& b) {
    Verdict v;
    // 1. The order.
    const auto o1 = issue_order(b.lt1), o2 = issue_order(b.lt2);
    std::map<std::size_t, std::size_t> pos;
    for (std::size_t k = 0; k < b.executed.size(); ++k) pos[b.executed[k]] = k;
    for (const auto& [proc, seq] : o2) {
        const auto it = o1.find(proc);
        if (it == o1.end()) {
            v.violations.push_back(proc + " runs legs at L-T2 and none at L-T1");
            continue;
        }
        for (std::size_t k = 0; k < std::max(seq.size(), it->second.size()); ++k) {
            if (k >= seq.size() || k >= it->second.size() || seq[k] != it->second[k]) {
                v.violations.push_back(proc + "'s leg " + std::to_string(k) + " is " +
                                       (k < seq.size() ? leg_name(seq[k]) : "missing") + " at L-T2 and " +
                                       (k < it->second.size() ? leg_name(it->second[k]) : "missing") + " at L-T1");
                break;
            }
            if (k > 0 && pos.at(std::get<0>(seq[k])) < pos.at(std::get<0>(seq[k - 1])))
                v.violations.push_back(proc + " issues " + leg_name(seq[k]) + " before " + leg_name(seq[k - 1]) +
                                       ", against L-B's order");
        }
    }
    for (const auto& [proc, seq] : o1)
        if (!o2.count(proc)) v.violations.push_back(proc + " runs legs at L-T1 and none at L-T2");

    // 2 and 3. The time of each leg.
    std::map<LegKey, csp::DistributedTransactional::Cycle> lt1_time;
    for (const Record& r : b.lt1) lt1_time[{r.action, r.leg, r.tile.to_string()}] = r.finish - r.start;
    const auto pipeline = [&](const csp::LegPath& l, double compute) {
        if (l.leg == Leg::Compute && !l.side) return compute;
        double fill = 0.0, slowest = 0.0;
        for (const csp::Hop& h : l.path) {
            if (h.resource.kind == ResourceKind::Fabric) continue;   // its pushes ride the Streamer's rate
            // A block's longest time on the hop: a block's bytes, or on an L2 bank its largest share of the rows.
            const double carried = h.rows == 0 ? double(std::min<std::uint64_t>(csp::kLt2BlockBytes, l.bytes))
                                               : double(h.rows) * b.l2_row_bytes *
                                                     double(std::min<std::uint64_t>(csp::kLt2BlockBytes, l.bytes)) /
                                                     double(l.bytes);
            const double t = carried / b.rate.at(h.resource.kind);
            fill += t;
            slowest = std::max(slowest, t);
        }
        return fill + double(l.blocks - 1) * slowest;
    };
    std::map<LegKey, double> own;                                       // its main path's pipeline
    std::map<std::pair<std::size_t, Leg>, double> sides;                // its side operands' longest read
    std::map<LegKey, double> waited;                                    // behind other legs: its main path's ...
    std::map<std::pair<std::size_t, Leg>, double> side_waited;          // ... and its side operands'
    for (const Record& r : b.lt2) {
        const LegKey k{r.action, r.leg, r.tile.to_string()};
        const auto t1 = lt1_time.find(k);
        if (t1 == lt1_time.end()) continue;   // reported by the order check
        for (const csp::LegPath& l : b.legs) {
            if (l.action != r.action || l.leg != r.leg) continue;
            if (l.side) sides[{l.action, l.leg}] = std::max(sides[{l.action, l.leg}], pipeline(l, 0.0));
            else if (l.tile.to_string() == std::get<2>(k)) own[k] = std::max(own[k], pipeline(l, double(t1->second)));
        }
    }
    for (const auto& t : b.timed) {
        if (t.txn.side) side_waited[{t.txn.action, t.txn.leg}] += t.contended;
        else waited[{t.txn.action, t.txn.leg, t.txn.tile.to_string()}] += t.contended;
    }
    for (const Record& r : b.lt2) {
        const LegKey k{r.action, r.leg, r.tile.to_string()};
        const auto t1 = lt1_time.find(k);
        if (t1 == lt1_time.end()) continue;
        ++v.legs;
        const auto t2 = r.finish - r.start;
        if (t2 < t1->second)
            v.violations.push_back(leg_name(k) + " takes " + std::to_string(t2) + " cycles at L-T2, under L-T1's " +
                                   std::to_string(t1->second));
        if (t2 > t1->second) ++v.slower;
        const std::pair<std::size_t, Leg> a{r.action, r.leg};
        if (waited[k] > 0.0 || side_waited[a] > 0.0) continue;
        ++v.uncontended;
        const double side = sides.count(a) ? sides.at(a) : 0.0;
        const double bound = r.leg == Leg::Compute ? std::max(side, own[k]) : side + own[k];
        if (double(t2) > std::ceil(bound - 1e-9))
            v.violations.push_back(leg_name(k) + " waited behind no other leg, yet takes " + std::to_string(t2) +
                                   " cycles at L-T2, over its pipeline's " + std::to_string(bound));
    }
    return v;
}

}  // namespace

TEST_CASE("L-T2 keeps L-T1's order, and times each leg within its own pipeline (ADR 0002 §2.3.3)", "[program][csp][lt2]") {
    std::vector<std::pair<std::string, Both>> runs;
    for (const char* mesh : {"1x1", "2x2", "4x4"}) {
        const platform::DeviceSpecification d = deck(std::string("kpu_dmm_") + mesh + ".json");
        runs.emplace_back(std::string("gemm on ") + mesh, both_of(gemm_on(d, std::string(mesh) == "4x4" ? 64 : 32, 64), d));
    }
    for (const char* f : {"lu_32_t16.csp", "lu_64_t16.csp", "matmul_48x48x48_t16.csp", "matmul_7x5x6_t3x2x4.csp",
                          "linear_64_t16_relu.csp", "matmul_int8_16_t4_bias_row.csp", "matmul_int8_nested_acc.csp",
                          "matmul_48_stage_a.csp"})
        runs.emplace_back(f, both_of(csp2_file(f), deck("kpu_dmm_1x1.json")));
    {
        std::ifstream f("tests/program/csp/distributed/lu_2x2_64_cyclic.dcsp");
        REQUIRE(f.good());
        std::stringstream ss;
        ss << f.rdbuf();
        runs.emplace_back("the bound LU on 2x2", both_of(csp::lang::parse_distributed(ss.str()), deck("kpu_dmm_2x2.json")));
    }
    std::size_t uncontended = 0, slower = 0;
    for (const auto& [name, b] : runs) {
        CAPTURE(name);
        const Verdict v = contract(b);
        CAPTURE(v.violations);
        CHECK(v.violations.empty());
        CHECK(v.legs == b.lt1.size());
        uncontended += v.uncontended;
        slower += v.slower;
    }
    // Neither bound is empty: legs ran free of contention, and L-T2 saw hops slower than L-T1's lane.
    CHECK(uncontended > 0);
    CHECK(slower > 0);
}

TEST_CASE("L-T2's ordering contract names the process, or the leg, that breaks it", "[program][csp][lt2]") {
    const platform::DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const Both clean = both_of(csp::lang::parse_distributed(two_feeds(1)), d);
    REQUIRE(contract(clean).violations.empty());
    const auto find = [](const std::vector<Record>& rs, Leg leg) {
        return static_cast<std::size_t>(std::find_if(rs.begin(), rs.end(), [&](const Record& r) { return r.leg == leg; }) -
                                        rs.begin());
    };
    SECTION("a process issuing its second load first") {
        Both b = clean;
        std::size_t first = b.lt2.size(), second = b.lt2.size();
        for (std::size_t k = 0; k < b.lt2.size(); ++k)
            if (b.lt2[k].leg == Leg::Load) (first == b.lt2.size() ? first : second) = k;
        REQUIRE(second < b.lt2.size());
        std::swap(b.lt2[first].start, b.lt2[second].start);
        const Verdict v = contract(b);
        REQUIRE_FALSE(v.violations.empty());
        CHECK_THAT(v.violations.front(), ContainsSubstring("dma[0, 0]'s leg 0"));
    }
    SECTION("a leg shorter at L-T2 than at L-T1") {
        Both b = clean;
        const std::size_t k = find(b.lt2, Leg::Feed);
        REQUIRE(k < b.lt2.size());
        b.lt2[k].finish = b.lt2[k].start;
        const Verdict v = contract(b);
        REQUIRE_FALSE(v.violations.empty());
        CHECK_THAT(v.violations.front(), ContainsSubstring("feed of"));
        CHECK_THAT(v.violations.front(), ContainsSubstring("under L-T1's"));
    }
    SECTION("an uncontended leg over its pipeline") {
        Both b = clean;
        const std::size_t k = find(b.lt2, Leg::Store);
        REQUIRE(k < b.lt2.size());
        b.lt2[k].finish += 1000;
        const Verdict v = contract(b);
        REQUIRE_FALSE(v.violations.empty());
        CHECK_THAT(v.violations.front(), ContainsSubstring("over its pipeline's"));
    }
}

// ---- step 5: stepping (csp/distributed_step.hpp) ----------------------------------------------------------------

TEST_CASE("L-B steps an action at a time, executing each, in L-B's order", "[program][csp][lt2][step]") {
    const platform::DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const csp::DistributedProgram p = csp::lang::parse_distributed(two_feeds(1));
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    const auto st = csp::make_mesh_stepper(driver::ExecutionLevel::Behavioral, p, in, d);
    REQUIRE(st->size() == lb.executed().size());
    bool loaded = false;
    for (std::size_t k = 0; st->step(); ++k) {
        const csp::MeshStep& s = st->current();
        CHECK(s.kind == csp::MeshStep::Kind::Action);
        CHECK(s.action == lb.executed()[k]);
        CHECK(s.applied == std::vector<std::size_t>{s.action});
        CHECK(st->position() == k + 1);
        // The step executes its action: the first load's slot holds its tile from that step on.
        const csp::MeshAction& a = p.actions[s.action];
        if (!loaded && a.kind == csp::MeshAction::Kind::Load) {
            REQUIRE(a.to);
            CHECK(st->values().slot(*a.to).has_value());
            loaded = true;
        }
    }
    CHECK(loaded);
    CHECK(st->position() == st->size());
    CHECK_FALSE(st->step());
    CHECK(csp::value_differences(st->values(), lb.values()).empty());
}

TEST_CASE("L-T2 steps a resource transaction at a time; an action's values take effect once it finishes",
          "[program][csp][lt2][step]") {
    std::vector<std::pair<std::string, std::pair<csp::DistributedProgram, platform::DeviceSpecification>>> cases;
    cases.push_back({"two feeds", {csp::lang::parse_distributed(two_feeds(1)), deck("kpu_dmm_1x1.json")}});
    for (const char* f : {"lu_32_t16.csp", "matmul_48x48x48_t16.csp", "linear_64_t16_relu.csp"})
        cases.push_back({f, {csp2_file(f), deck("kpu_dmm_1x1.json")}});
    {
        const platform::DeviceSpecification d2 = deck("kpu_dmm_2x2.json");
        cases.push_back({"gemm on 2x2", {gemm_on(d2, 32, 64), d2}});
    }
    for (const auto& [name, pd] : cases) {
        CAPTURE(name);
        const auto& [p, d] = pd;
        const TileProgram in = csp::distributed_inputs(p, 3);
        csp::DistributedBehavioral lb;
        lb.run(p, in);
        csp::DistributedResource lt(d);
        lt.run(p, in, lb.executed());
        REQUIRE(lt.value_failure().empty());
        std::map<std::size_t, csp::DistributedTransactional::Cycle> finish;
        for (const auto& sp : lt.spans(lb.executed())) finish[sp.action] = sp.finish;

        const auto st = csp::make_mesh_stepper(driver::ExecutionLevel::ResourceTransactional, p, in, d);
        REQUIRE(st->size() == lt.transactions().size());
        std::map<std::size_t, std::size_t> runs;   // each action's runs
        double at = 0.0;
        bool ok = true;
        while (st->step()) {
            const csp::MeshStep& s = st->current();
            ok = ok && s.kind == csp::MeshStep::Kind::Transaction && s.txn && s.txn->txn.action == s.action;
            ok = ok && s.at >= at;   // in the order the transactions start
            at = s.at;
            for (const std::size_t k : s.applied) ++runs[k];
            // After a step, the actions that have run are exactly those finished by its start (all, after the last).
            if (st->position() < st->size())
                for (const auto& [k, f] : finish) ok = ok && (runs.count(k) != 0) == (double(f) <= s.at);
        }
        CHECK(ok);
        CHECK(st->position() == st->size());
        CHECK(runs.size() == finish.size());
        for (const auto& [k, n] : runs) CHECK(n == 1);
        // Stepped to the end, the values are L-T2's: L-B's, bit for bit.
        CHECK(csp::value_differences(st->values(), lb.values()).empty());
    }
}

TEST_CASE("L-T2's stepper refuses what a run fails: a schedule's failure, or values unlike L-B's", "[program][csp][lt2][step]") {
    // CodeRabbit on #874: the stepper refused only a schedule its values could not run in, while run_mesh() also
    // fails values that differ from L-B's. disagreement() is the stepper's check; values from other inputs differ.
    const platform::DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const csp::DistributedProgram p = csp::lang::parse_distributed(two_feeds(1));
    csp::DistributedBehavioral want, other;
    want.run(p, csp::distributed_inputs(p, 3));
    other.run(p, csp::distributed_inputs(p, 4));
    CHECK(csp::disagreement("", want.values(), want.values()).empty());
    CHECK_THAT(csp::disagreement("L-T2's schedule starts ...", want.values(), want.values()), ContainsSubstring("starts"));
    const std::string why = csp::disagreement("", other.values(), want.values());
    CHECK_FALSE(why.empty());
    CHECK(why == csp::value_differences(other.values(), want.values()).front());
}

TEST_CASE("L-T1 and L-CA do not step a csp 2 program yet, and say so", "[program][csp][lt2][step]") {
    const platform::DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const csp::DistributedProgram p = csp::lang::parse_distributed(two_feeds(1));
    const TileProgram in = csp::distributed_inputs(p, 3);
    CHECK_THROWS_WITH(csp::make_mesh_stepper(driver::ExecutionLevel::BlockSequential, p, in, d),
                      ContainsSubstring("L-T2 a resource transaction"));
    CHECK_THROWS_WITH(csp::make_mesh_stepper(driver::ExecutionLevel::CycleAccurate, p, in, d), ContainsSubstring("#625"));
}

// ---------------------------------------------------------------------------
// L-T2's record (#286's first slice): the run's tile-flow record timed at L-T2, with every resource and transaction.
// ---------------------------------------------------------------------------
TEST_CASE("L-T2's record holds every transaction on the deployment's resources, and reads back as written",
          "[program][csp][lt2][record]") {
    const platform::DeploymentSpec spec = platform::read_spec_file("tests/program/deploy/kpu_dmm_2x2.json");
    const platform::DeviceSpecification& d = spec.device(0);
    const csp::DistributedProgram p = gemm_on(d, 32, 64);
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    csp::DistributedResource lt(d);
    lt.run(p, in, lb.executed());
    const record::TileFlowRecord rec = record::build_csp2_lt2_record(p, lt, in, spec, 0);

    CHECK(rec.level == "L-T2");
    CHECK(rec.op_space == "csp2-actions");
    REQUIRE(rec.resources.size() == lt.resources().all().size());
    REQUIRE(rec.transactions.size() == lt.transactions().size());
    REQUIRE_FALSE(rec.transactions.empty());
    // Each one as L-T2 ran it: its resource, verb, action, leg, block and times, inside the run.
    std::size_t k = 0;
    for (const auto& [r, ports] : lt.resources().all()) {
        CHECK(rec.resources[k].name == d.name + "/" + r.to_string());
        CHECK(rec.resources[k].ports == ports);
        ++k;
    }
    for (std::size_t i = 0; i < rec.transactions.size(); ++i) {
        const auto& t = lt.transactions()[i];
        const record::Transaction& x = rec.transactions[i];
        CAPTURE(i);
        CHECK(rec.resources.at(x.resource).name == d.name + "/" + t.txn.resource.to_string());
        CHECK(x.verb == static_cast<std::uint8_t>(t.txn.verb));
        CHECK(x.op == t.txn.action);
        CHECK(x.leg == static_cast<std::uint8_t>(t.txn.leg));
        CHECK(rec.tiles.at(x.tile).key() == tile_key(t.txn.tile));
        CHECK(x.path == t.path);
        CHECK(x.block == t.txn.block);
        CHECK(x.t0 == t.start);
        CHECK(x.t1 == t.finish);
        CHECK(x.t1 <= static_cast<double>(rec.makespan) + 1e-6);
    }
    // No resource holds more transactions than its ports at any instant (tflow_check's TF15, here on the run itself).
    std::map<std::uint32_t, std::vector<std::pair<double, int>>> ev;
    for (const record::Transaction& x : rec.transactions)
        if (x.t1 > x.t0) {
            ev[x.resource].emplace_back(x.t0, +1);
            ev[x.resource].emplace_back(x.t1, -1);
        }
    for (auto& [r, e] : ev) {
        std::sort(e.begin(), e.end());
        int cur = 0, peak = 0;
        for (const auto& [t, dlt] : e) peak = std::max(peak, cur += dlt);
        CAPTURE(rec.resources[r].name);
        CHECK(peak <= static_cast<int>(rec.resources[r].ports));
    }

    const auto dir = std::filesystem::temp_directory_path() / "kpu-tflow-test-lt2-record";
    std::filesystem::remove_all(dir);
    record::write_tflow(rec, dir.string());
    const record::TileFlowRecord back = record::read_tflow(dir.string());
    CHECK(back.level == "L-T2");
    REQUIRE(back.resources.size() == rec.resources.size());
    for (std::size_t i = 0; i < rec.resources.size(); ++i) {
        CHECK(back.resources[i].name == rec.resources[i].name);
        CHECK(back.resources[i].kind == rec.resources[i].kind);
        CHECK(back.resources[i].ports == rec.resources[i].ports);
    }
    REQUIRE(back.transactions.size() == rec.transactions.size());
    for (std::size_t i = 0; i < rec.transactions.size(); ++i) {
        const record::Transaction &a = rec.transactions[i], &b = back.transactions[i];
        CAPTURE(i);
        CHECK(std::tie(a.resource, a.verb, a.op, a.leg, a.tile, a.path, a.hop, a.block, a.blocks, a.bytes, a.side) ==
              std::tie(b.resource, b.verb, b.op, b.leg, b.tile, b.path, b.hop, b.block, b.blocks, b.bytes, b.side));
        CHECK(a.t0 == b.t0);
        CHECK(a.t1 == b.t1);
        CHECK(a.contended == b.contended);
    }

    SECTION("an L-T1 record carries neither, and a record with one but not the other is refused") {
        csp::DistributedTransactional lt1(spec.device_view(0));
        lt1.run(p, in, lb.executed());
        const auto l1 = record::build_csp2_record(p, lt1, in, spec, 0);
        CHECK(l1.resources.empty());
        CHECK(l1.transactions.empty());
        const auto l1dir = std::filesystem::temp_directory_path() / "kpu-tflow-test-lt1-no-transactions";
        std::filesystem::remove_all(l1dir);
        record::write_tflow(l1, l1dir.string());
        CHECK_FALSE(std::filesystem::exists(l1dir / "transaction.bin"));
        CHECK(record::read_tflow(l1dir.string()).transactions.empty());
        // A record that says L-T2 carries its resources and transactions: one without them is refused at both ends.
        record::TileFlowRecord said = l1;
        said.level = "L-T2";
        CHECK_THROWS_WITH(record::write_tflow(said, l1dir.string()), ContainsSubstring("an L-T2 record needs"));
        {
            std::ifstream in_m(l1dir / "manifest.json");
            std::stringstream ss;
            ss << in_m.rdbuf();
            std::string m = ss.str();
            const auto at = m.find("\"L-T1\"");
            REQUIRE(at != std::string::npos);
            m.replace(at, 6, "\"L-T2\"");
            std::ofstream(l1dir / "manifest.json", std::ios::binary | std::ios::trunc) << m;
        }
        CHECK_THROWS_WITH(record::read_tflow(l1dir.string()), ContainsSubstring("both its resources and its transaction table"));
        std::filesystem::remove_all(l1dir);
        // The table without the resources it indexes.
        {
            std::ifstream in_m(dir / "manifest.json");
            std::stringstream ss;
            ss << in_m.rdbuf();
            std::string m = ss.str();
            const auto at = m.find("\"resources\"");
            REQUIRE(at != std::string::npos);
            m.replace(at, std::string("\"resources\"").size(), "\"resources_gone\"");
            std::ofstream(dir / "manifest.json", std::ios::binary | std::ios::trunc) << m;
        }
        CHECK_THROWS_WITH(record::read_tflow(dir.string()), ContainsSubstring("both its resources and its transaction table"));
    }
    SECTION("a transaction outside the run is refused when written") {
        record::TileFlowRecord bad = rec;
        bad.transactions.front().t1 = static_cast<double>(bad.makespan) + 1.0;
        CHECK_THROWS_WITH(record::write_tflow(bad, (dir / "bad").string()), ContainsSubstring("is not inside the run"));
    }
    std::filesystem::remove_all(dir);
}

TEST_CASE("L-T2: an L2 bank serves a tile's L2 rows, one vector a row, whatever its number system (#786, #415)",
          "[program][csp][lt2]") {
    // A 16x16 tile takes 16 L2 rows in int8 as in fp32 (L-CA: one vector a row, #909), though its bytes are a quarter:
    // its L2 bank hops are 16 rows' service, a row an L2 clock, not 4 blocks'. CodeRabbit on #940.
    const auto l2_hops = [](const csp::LegPath& l) {
        std::vector<const csp::Hop*> out;
        for (const csp::Hop& h : l.path)
            if (h.resource.kind == ResourceKind::L2Bank) out.push_back(&h);
        return out;
    };
    const platform::DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const csp::Resources res(d, 1);
    const double row_time = double(res.l2_row_bytes()) / res.rate(ResourceKind::L2Bank);
    {
        const csp::DistributedProgram p = gemm_on(d, 16, 16);   // int8 A, B; int32 C
        const Decomposed dc = decompose(p, d);
        std::size_t seen = 0;
        for (const csp::LegPath& l : dc.legs)
            for (const csp::Hop* h : l2_hops(l)) {
                CAPTURE(csp::DistributedTransactional::name(l.leg), l.tile.to_string());
                CHECK(h->rows == 16);
                ++seen;
            }
        CHECK(seen > 0);
        // Timed: an int8 feed's L2 bank write holds the bank for 16 rows, though the tile is 4 blocks.
        const TileProgram in = csp::distributed_inputs(p, 3);
        csp::DistributedBehavioral lb;
        lb.run(p, in);
        csp::DistributedResource lt(d);
        lt.run(p, in, lb.executed());
        double a_feed = 0.0;
        std::uint32_t a_blocks = 0;
        for (const auto& t : lt.transactions())
            if (t.txn.leg == Leg::Feed && t.txn.resource.kind == ResourceKind::L2Bank && t.txn.tile.operand == "A") {
                a_feed += t.finish - t.start;
                a_blocks = t.txn.blocks;
            }
        CHECK(a_blocks == 4);
        CHECK(a_feed == Catch::Approx(16 * row_time));
    }
    // A lane the array reads, longer than its side, is cut into vectors of the side, one a row; any other lane stays
    // whole in one row when its bytes fit (CodeRabbit on #940). This deck's array is 64x64.
    REQUIRE(d.cluster->compute_tile.fabric.pe_rows == 64);
    REQUIRE(d.cluster->compute_tile.fabric.pe_cols == 64);
    CHECK(res.l2_rows(1, 64, 1, false, false) == 1);     // an epilogue's 1x64 int8 row: one row
    CHECK(res.l2_rows(1, 128, 1, false, true) == 65);    // read by the array: lane 0's vectors at rows 0 and 64
    CHECK(res.l2_rows(64, 128, 1, false, true) == 128);  // 64 lanes of 2 vectors, tile-major
    CHECK(res.l2_rows(128, 64, 1, true, true) == 128);   // by columns: 64 lanes of 128, cut at C = 64
    CHECK(res.l2_rows(1, 32, 4, false, false) == 2);     // 128 bytes do not fit a row: two of 16 fp32 elements
    CHECK(res.l2_rows(16, 16, 4, false, false) == 16);
    {
        // A gemm's B is laid out by its columns: B's 4x2 tile is 2 lanes of 4, 2 rows; A's 2x4 is 2 lanes, 2 rows; by
        // rows B's would be 4.
        const Decomposed dc = decompose(csp2_file("matmul_6x4x8_t2x2x4.csp"), d);
        std::map<std::string, std::set<std::uint64_t>> rows;   // "feed B", "stream B", ...
        for (const csp::LegPath& l : dc.legs)
            for (const csp::Hop* h : l2_hops(l))
                rows[std::string(csp::DistributedTransactional::name(l.leg)) + " " + l.tile.operand].insert(h->rows);
        CHECK(rows["feed B"] == std::set<std::uint64_t>{2});
        CHECK(rows["stream B"] == std::set<std::uint64_t>{2});
        CHECK(rows["feed A"] == std::set<std::uint64_t>{2});
        CHECK(rows["drain-out C"] == std::set<std::uint64_t>{2});
    }
    {
        // A gemm_sub's A and B are its args[1] and args[2] (its c, args[0], by rows): on lu_6_t4, a 4x2 edge tile as
        // its B takes 2 rows, by its columns (CodeRabbit on #940).
        const csp::DistributedProgram p = csp2_file("lu_6_t4.csp");
        const Decomposed dc = decompose(p, d);
        const TileProgram in = csp::distributed_inputs(p, 3);
        std::map<std::size_t, std::vector<const csp::LegPath*>> streams;   // a gemm_sub's, in its args' order
        for (const csp::LegPath& l : dc.legs)
            if (l.leg == Leg::Stream && p.actions.at(l.action).op == "gemm_sub") streams[l.action].push_back(&l);
        REQUIRE_FALSE(streams.empty());
        bool narrow_b = false;
        for (const auto& [a, ls] : streams) {
            REQUIRE(ls.size() == 3);
            for (std::size_t k = 0; k < 3; ++k) {
                const TensorOperand& o = in.operand(ls[k]->tile.operand);
                const Dim r = o.row_end(ls[k]->tile.ti) - o.row_begin(ls[k]->tile.ti);
                const Dim c = o.col_end(ls[k]->tile.tj) - o.col_begin(ls[k]->tile.tj);
                const auto h = l2_hops(*ls[k]);
                REQUIRE(h.size() == 1);
                CAPTURE(a, k, ls[k]->tile.to_string(), r, c);
                CHECK(h[0]->rows == (k == 2 ? c : r));
                narrow_b = narrow_b || (k == 2 && r != c);
            }
        }
        CHECK(narrow_b);   // the case proves the orientation: some B is not square
    }
    {
        // A row can hold more than one block: on the s1 deck's 128-byte L2 rows (its 128 x 128 int8 array), a 32x32
        // int32 result's 128-byte lanes are a row each, 32 rows for its 64 blocks. Every block is served its share,
        // none in no time (CodeRabbit on #940).
        const platform::DeviceSpecification wide = deck("kpu_dmm_1x1_s1.json");
        csp::gen::DistributedGemm g;
        g.m = g.n = g.k = 32;
        g.tile = 32;
        g.ab_type = "int8";
        g.c_type = "int32";
        const csp::DistributedProgram p = csp::gen::generate_distributed_gemm(g, wide);
        const TileProgram in = csp::distributed_inputs(p, 3);
        csp::DistributedBehavioral lb;
        lb.run(p, in);
        csp::DistributedResource lt(wide);
        lt.run(p, in, lb.executed());
        const csp::Resources wres(wide, 1);
        const double row = double(wres.l2_row_bytes()) / wres.rate(ResourceKind::L2Bank);
        std::map<std::size_t, double> drain_out;   // a leg's L2 bank time
        std::size_t served = 0;
        for (const auto& t : lt.transactions()) {
            if (t.txn.resource.kind != ResourceKind::L2Bank || t.txn.bytes == 0) continue;
            CHECK(t.finish > t.start);
            ++served;
            if (t.txn.leg == Leg::DrainOut) drain_out[t.path] += t.finish - t.start;
        }
        CHECK(served > 0);
        REQUIRE_FALSE(drain_out.empty());
        for (const auto& [k, busy] : drain_out) CHECK(busy == Catch::Approx(32 * row));
    }
    {
        // A gemm's bias-row init, a 4x1 int32 vector, is one L2 row (its one column), at its feed and its stream.
        const Decomposed dc = decompose(csp2_file("matmul_int8_16_t4_bias_row.csp"), d);
        std::size_t seen = 0;
        for (const csp::LegPath& l : dc.legs) {
            if (l.tile.operand != "b" || (l.leg != Leg::Feed && l.leg != Leg::Stream)) continue;
            for (const csp::Hop* h : l2_hops(l)) {
                CHECK(h->rows == 1);
                ++seen;
            }
        }
        CHECK(seen > 0);
    }
}
