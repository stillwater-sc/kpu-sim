// ============================================================================
// tests/program/test_csp2_lt2.cpp
// L-T2 on csp 2 (#283; docs/plans/lt2-resource-transactional.md), step 1: the resources a deployment names, and each
// leg decomposed into ADR 0002 §3.3's transactions (csp/distributed_resource.hpp). Untimed.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/mesh/mesh_beat.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_resource.hpp>
#include <sw/kpu/program/csp/distributed_transactional.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <algorithm>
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
    const std::uint64_t bytes = std::uint64_t(o.row_end(load->tile.ti) - o.row_begin(load->tile.ti)) *
                                (o.col_end(load->tile.tj) - o.col_begin(load->tile.tj)) * d.element_bytes;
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
