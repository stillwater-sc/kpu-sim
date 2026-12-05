// ============================================================================
// tests/program/test_csp2_lt1.cpp
// L-T1 on csp 2 (the one-format migration's M3b, csp/distributed_transactional.hpp). Its proof, while both L-T1s
// exist: for each translated flat program on the 1x1 deck, every tile move costs what today's L-T1 charges, leg for
// leg. Makespans may differ where csp 2 states its concurrency per process; each run's are printed side by side.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>

#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_transactional.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/gen/generate.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/csp/translate_flat.hpp>
#include <sw/kpu/program/driver/csp_run.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/record/tile_flow_lod.hpp>
#include <sw/kpu/program/record/tile_flow_record.hpp>

#include <fstream>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace sw::kpu::program;
namespace csp = sw::kpu::program::csp;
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

// Each leg kind's (tile, cost) pairs, sorted: a multiset to compare.
using Legs = std::map<Leg, std::multiset<std::string>>;

Legs old_legs(const std::string& flat, const platform::DeviceSpecification& d, std::uint64_t& makespan) {
    const csp::lang::Program ast = csp::lang::parse(flat);
    const driver::CspLevelOutcome o =
        driver::csp_run_level(driver::ExecutionLevel::BlockSequential, ast, &d, driver::csp_inputs(ast));
    REQUIRE_FALSE(o.skipped.has_value());
    makespan = o.makespan;
    Legs out;
    std::map<std::size_t, int> store_leg;   // a Store's two records: its eject, then its DMA write
    for (const auto& r : o.records) {
        using K = csp::Action::Kind;
        Leg leg;
        switch (r.kind) {
            case K::Load: leg = Leg::Load; break;
            case K::Move: leg = Leg::Feed; break;
            case K::Feed: leg = Leg::Stream; break;
            case K::Call: leg = Leg::Compute; break;
            case K::Drain: leg = Leg::DrainOut; break;
            case K::Writeback: leg = Leg::Drain; break;
            case K::Store: leg = store_leg[r.action]++ == 0 ? Leg::Push : Leg::Store; break;
            default: continue;   // zero-length: releases
        }
        out[leg].insert(r.tile.to_string() + " " + std::to_string(r.finish - r.start));
    }
    return out;
}

// The copies the translator feeds for an epilogue, as (slot, tile): what an epilogue reads, beyond its call's own
// operands. Today's L-T1 reads these from L3, so their feeds are the translator's, not a cost to compare.
std::set<std::string> epilogue_copies(const csp::DistributedProgram& p) {
    std::set<std::string> out;
    for (const csp::MeshAction& act : p.actions) {
        if (act.epilogue.empty()) continue;
        const std::size_t first = act.kind == csp::MeshAction::Kind::Call ? 2 + (act.init ? 1 : 0) : 0;
        for (std::size_t k = first; k < act.args.size(); ++k)
            if (const TileCoord* t = act.arg_tile(k)) out.insert(act.args[k].to_string() + " " + t->to_string());
    }
    return out;
}

Legs new_legs(const csp::DistributedProgram& p, const TileProgram& inputs, const platform::DeviceSpecification& d,
              std::uint64_t& makespan) {
    csp::DistributedBehavioral lb;
    lb.run(p, inputs);
    csp::DistributedTransactional lt(descriptor(d));
    makespan = lt.run(p, inputs, lb.executed()).makespan;
    const std::set<std::string> epi = epilogue_copies(p);
    Legs out;
    for (const auto& r : lt.records()) {
        if (r.leg == Leg::Feed && r.slot && epi.count(r.slot->to_string() + " " + r.tile.to_string())) continue;
        out[r.leg].insert(r.tile.to_string() + " " + std::to_string(r.finish - r.start));
    }
    return out;
}

TileProgram inputs_for(const csp::DistributedProgram& p, const std::string& flat) {
    TileProgram in = driver::csp_inputs(csp::lang::parse(flat));
    const TileProgram declared = csp::distributed_inputs(p, 3);
    for (const auto& name : declared.operand_order())
        if (!in.has_operand(name)) in.add_operand(declared.operand(name));
    return in;
}

// Every leg today's L-T1 charges, the new one charges the same, kind by kind. Feeds may be more: the translator feeds
// an epilogue's L3 operands into L2, which today's L-T1 reads from L3.
void check_costs(const std::string& what, const std::string& flat, const platform::DeviceSpecification& d) {
    CAPTURE(what);
    const csp::DistributedProgram p = csp::translate_flat(csp::lang::parse(flat));
    std::uint64_t old_span = 0, new_span = 0;
    const Legs a = old_legs(flat, d, old_span);
    const Legs b = new_legs(p, inputs_for(p, flat), d, new_span);
    // Exactly today's legs, kind by kind: new_legs sets aside only the feeds of the translator's epilogue copies, by
    // their slot and tile (CodeRabbit on #785 and its local review).
    // Hop too: on 1x1 there is none, and today's L-T1 has none (CodeRabbit on #785).
    for (const Leg leg : {Leg::Load, Leg::Feed, Leg::Stream, Leg::Compute, Leg::DrainOut, Leg::Drain, Leg::Push, Leg::Store,
                          Leg::Hop}) {
        CAPTURE(csp::DistributedTransactional::name(leg));
        const auto& x = a.count(leg) ? a.at(leg) : std::multiset<std::string>{};
        const auto& y = b.count(leg) ? b.at(leg) : std::multiset<std::string>{};
        CHECK(x == y);
    }
    std::cout << "  L-T1 makespan  " << what << ": today's " << old_span << ", on csp 2 " << new_span << "\n";
}

std::string read_file(const std::string& path) {
    std::ifstream in(path);
    REQUIRE(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

TEST_CASE("M3b: L-T1 on csp 2 charges every tile move what today's L-T1 charges, leg for leg (1x1)",
          "[program][csp][lt1][m3b]") {
    const platform::DeviceSpecification d = deck("kpu_dmm_1x1.json");
    {
        const characterize::DeviceDescriptor dev = descriptor(d);
        std::cout << "  today's L-T1 pools lanes per process kind: dma " << dev.dma_engines << ", bm " << dev.block_movers
                  << ", str " << dev.streamers << ", cf " << dev.compute_tiles
                  << "; csp 2 names each mover, one lane each, issuing in its own order\n";
    }
    for (const char* init : {"none", "bias", "bias-row", "accumulate"})
        for (const char* orient : {"col", "row"}) {
            csp::gen::Options o;
            o.algo = "matmul";
            o.size = 48;
            o.tile = 16;
            o.l3 = 128;
            o.dtype = "int8";
            o.init = init;
            o.orient = orient;
            check_costs(std::string("matmul ") + init + " " + orient, csp::gen::generate(o), d);
            if (std::string(orient) == "row") {
                o.stage_a = true;
                check_costs(std::string("matmul ") + init + " staged", csp::gen::generate(o), d);
            }
        }
    for (const char* place : {"fabric", "combiner", "bm.egress"}) {
        csp::gen::Options o;
        o.algo = "linear";
        o.size = 32;
        o.tile = 16;
        o.l3 = 128;
        o.place = place;
        check_costs(std::string("linear ") + place, csp::gen::generate(o), d);
    }
    for (const Dim size : {Dim{32}, Dim{64}}) {
        csp::gen::Options o;
        o.algo = "lu";
        o.size = size;
        o.tile = 16;
        o.l3 = 128;
        check_costs("lu " + std::to_string(size), csp::gen::generate(o), d);
    }
    for (const char* f : {"tests/program/corpus/matmul_48x48x48_t16.csp", "tests/program/corpus/linear_64_t16_relu.csp",
                          "tests/program/corpus/lu_64_t16.csp", "examples/program/matmul_48_stage_a.csp"})
        check_costs(f, read_file(f), d);
}

TEST_CASE("M3b: L-T1 on csp 2 times a mesh program: every action placed, NoC hops at the link rate",
          "[program][csp][lt1][m3b]") {
    for (const char* mesh : {"1x1", "2x2", "4x4"}) {
        CAPTURE(mesh);
        const platform::DeviceSpecification d = deck(std::string("kpu_dmm_") + mesh + ".json");
        csp::gen::DistributedGemm g;
        g.m = g.n = g.k = std::string(mesh) == "4x4" ? 64 : 32;
        g.tile = 16;
        g.ab_type = "int8";
        g.c_type = "int32";
        const csp::DistributedProgram p = csp::gen::generate_distributed_gemm(g, d);
        const TileProgram in = csp::distributed_inputs(p, 3);
        csp::DistributedBehavioral lb;
        lb.run(p, in);
        // A NoC rate unlike the BlockMover's, fractional on the 2x2, so a hop timed at another rate, or clamped to a
        // byte a cycle, fails (CodeRabbit on #785).
        characterize::DeviceDescriptor dev = descriptor(d);
        dev.noc_bytes_per_cycle = std::string(mesh) == "2x2" ? 0.5 : 32.0;
        REQUIRE(dev.noc_bytes_per_cycle != dev.bm_bytes_per_cycle);
        csp::DistributedTransactional lt(dev);
        const auto sum = lt.run(p, in, lb.executed());
        CHECK(sum.actions == p.actions.size());
        CHECK(sum.makespan > 0);
        std::size_t hops = 0;
        for (const auto& r : lt.records()) {
            CHECK(r.finish >= r.start);
            CHECK(r.start >= r.ready);
            if (r.leg == Leg::Hop) {
                ++hops;
                const TensorOperand& o = in.operand(r.tile.operand);
                const double bytes = double(o.row_end(r.tile.ti) - o.row_begin(r.tile.ti)) *
                                     double(o.col_end(r.tile.tj) - o.col_begin(r.tile.tj)) * dev.element_bytes;
                CHECK(r.finish - r.start == static_cast<std::uint64_t>(std::ceil(bytes / dev.noc_bytes_per_cycle)));
            }
        }
        if (std::string(mesh) != "1x1") CHECK(hops > 0);
        std::cout << "  L-T1 makespan  P1 " << mesh << ": " << sum.makespan << " (" << sum.legs << " legs, " << hops
                  << " hops, " << sum.chains << " chains)\n";
    }
}

TEST_CASE("M3b: one interpreter times a second program as a fresh one does", "[program][csp][lt1][m3b]") {
    // Its process-ownership cache is the run's own (CodeRabbit, local review of M3b-1).
    const platform::DeviceSpecification d = deck("kpu_dmm_2x2.json");
    const auto program = [&](Dim n) {
        csp::gen::DistributedGemm g;
        g.m = g.n = g.k = n;
        g.tile = 16;
        g.ab_type = "int8";
        g.c_type = "int32";
        return csp::gen::generate_distributed_gemm(g, d);
    };
    const csp::DistributedProgram small = program(32), big = program(64);
    const auto order = [](const csp::DistributedProgram& p, const TileProgram& in) {
        csp::DistributedBehavioral lb;
        lb.run(p, in);
        return lb.executed();
    };
    const TileProgram in_small = csp::distributed_inputs(small, 3), in_big = csp::distributed_inputs(big, 3);
    csp::DistributedTransactional reused(descriptor(d)), fresh(descriptor(d));
    reused.run(small, in_small, order(small, in_small));
    const auto again = reused.run(big, in_big, order(big, in_big));
    const auto once = fresh.run(big, in_big, order(big, in_big));
    CHECK(again.makespan == once.makespan);
    CHECK(again.legs == once.legs);
}

TEST_CASE("M3b: getrf's pivot waits for its own slot's credit", "[program][csp][lt1][m3b]") {
    // Q[0] reuses P[0]'s L2 slot: the second getrf may not write it before the first pivot's drain has read it out
    // (CodeRabbit, local review of M3b-1).
    const csp::DistributedProgram p = csp::lang::parse_distributed(R"(csp 2
program reuse machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 inout;
  tensor B[16,16] fp32 tile 16x16 inout;
  vector P[16] int32 tile 16 temp;
  vector Q[16] int32 tile 16 temp;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0, 1;
  channel cc : cf[0] -> l2[0] slots 4, 5, 6;
  channel dc : bm.c[0] -> l3[0] slots 4, 5, 6, 7;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
    store A[0,0] via st;
    store B[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fa;
  }
  process cf[0] {
    call getrf(A[0,0] at l2[0]:0) to A[0,0] at l2[0]:4 reads 1, P[0,0] at l2[0]:5 reads 1 via cc;
    call getrf(B[0,0] at l2[0]:1) to B[0,0] at l2[0]:6 reads 1, Q[0,0] at l2[0]:5 reads 1 via cc;
  }
  process bm.c[0] {
    drain A[0,0] from l2[0]:4 to l3[0]:4 reads 1 via dc;
    drain P[0,0] from l2[0]:5 to l3[0]:5 reads 0 via dc;
    drain B[0,0] from l2[0]:6 to l3[0]:6 reads 1 via dc;
    drain Q[0,0] from l2[0]:5 to l3[0]:7 reads 0 via dc;
  }
  process bm.N[0] {
    push A[0,0] from l3[0]:4 to dma[0, 0] via st;
    push B[0,0] from l3[0]:6 to dma[0, 0] via st;
  }
}
)");
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    csp::DistributedTransactional lt(descriptor(deck("kpu_dmm_1x1.json")));
    lt.run(p, in, lb.executed());
    std::uint64_t p_read = 0, q_written = 0;
    for (const auto& r : lt.records()) {
        if (r.leg == Leg::Drain && r.tile.operand == "P") p_read = r.finish;
        if (r.leg == Leg::Compute && r.tile.operand == "B") q_written = r.start;
    }
    REQUIRE(p_read > 0);
    CHECK(q_written >= p_read);
}

TEST_CASE("M3b: a permuted feed waits for its pivot and reads it", "[program][csp][lt1][m3b]") {
    // The bound LU's laswp is a permuted feed, whose pivot slot is not among its args (CodeRabbit, local review).
    std::ifstream f("tests/program/csp/distributed/lu_2x2_64_cyclic.dcsp");
    REQUIRE(f.good());
    std::stringstream ss;
    ss << f.rdbuf();
    const csp::DistributedProgram p = csp::lang::parse_distributed(ss.str());
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    csp::DistributedTransactional lt(descriptor(deck("kpu_dmm_2x2.json")));
    lt.run(p, in, lb.executed());
    // When each slot was last filled, by the legs in executed order; a permuted feed starts after its pivot's.
    std::map<std::string, std::uint64_t> filled;
    std::size_t permuted = 0;
    for (const auto& r : lt.records()) {
        const csp::MeshAction& a = p.actions[r.action];
        if (r.leg == Leg::Feed && a.permute_from) {
            ++permuted;
            const auto f = filled.find(a.permute_from->to_string());   // its pivot's producer, recorded before it
            REQUIRE(f != filled.end());
            CHECK(r.start >= f->second);
        }
        if (r.slot) filled[r.slot->to_string()] = r.finish;
    }
    CHECK(permuted > 0);
}

TEST_CASE("M3b: an accumulator coming back to an array another took is one leg, its chain closed once",
          "[program][csp][lt1][m3b]") {
    // C opens with a merge to come; D, a 1x1 tile a cycle's work, opens and completes on the same array; C's merge then
    // lands. Today's L-T1 times it as one leg (accumulators interleaved on one array), C's chain is not extended after
    // its close, and the merge reads C's partial only after it left the array (CodeRabbit, local reviews of M3b-1).
    const csp::DistributedProgram p = csp::lang::parse_distributed(R"(csp 2
program inter machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor E[1,1] fp32 tile 1x1 in;
  tensor F[1,1] fp32 tile 1x1 in;
  tensor C[16,16] fp32 tile 16x16 out;
  tensor D[1,1] fp32 tile 1x1 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2, 3;
  channel fa : bm.a[0] -> l2[0] slots 0, 4;
  channel fb : bm.b[0] -> l2[0] slots 1, 5;
  channel cc : cf[0] -> l2[0] slots 2, 3;
  channel dc : bm.c[0] -> l3[0] slots 4, 5;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 2 via ld;
    load B[0,0] to l3[0]:1 reads 2 via ld;
    load E[0,0] to l3[0]:2 reads 1 via ld;
    load F[0,0] to l3[0]:3 reads 1 via ld;
    store D[0,0] via st;
    store C[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
    feed E[0,0] from l3[0]:2 to l2[0]:4 reads 1 via fa;
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
    feed F[0,0] from l3[0]:3 to l2[0]:5 reads 1 via fb;
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
  }
  process cf[0] {
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) to C[0,0] at l2[0]:2 merges 1 reads 1 via cc;
    call gemm(E[0,0] at l2[0]:4, F[0,0] at l2[0]:5) to D[0,0] at l2[0]:3 reads 1 via cc;
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) acc l2[0]:2;
  }
  process bm.c[0] {
    drain D[0,0] from l2[0]:3 to l3[0]:5 reads 1 via dc;
    drain C[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc;
  }
  process bm.N[0] {
    push D[0,0] from l3[0]:5 to dma[0, 0] via st;
    push C[0,0] from l3[0]:4 to dma[0, 0] via st;
  }
}
)");
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    csp::DistributedTransactional lt(descriptor(deck("kpu_dmm_1x1.json")));
    lt.run(p, in, lb.executed());
    std::size_t c_calls = 0;
    std::uint32_t c_chain = csp::DistributedTransactional::kNoChain;
    for (const auto& r : lt.records())
        if (r.leg == Leg::Compute && r.tile.operand == "C") {
            ++c_calls;
            if (c_calls == 1) c_chain = r.chain;   // C opens a chain (so its closing is what is tested)
            if (c_calls == 2) {
                CHECK(r.chain == csp::DistributedTransactional::kNoChain);
                // ...and its merge reads the partial after the chain's results left the array (local review).
                REQUIRE(c_chain != csp::DistributedTransactional::kNoChain);
                CHECK(r.start >= lt.chains().at(c_chain).out1);
            }
        }
    CHECK(c_calls == 2);
    REQUIRE(c_chain != csp::DistributedTransactional::kNoChain);
    CHECK(lt.chains().at(c_chain).calls == 1);
}

TEST_CASE("M3b: a store of a tile waits for an earlier load of it, on another DMA engine", "[program][csp][lt1][m3b]") {
    // dma[0, 0] loads C early in L-B's order but late in time, behind a large tile; dma[0, 1] stores the C the gemm
    // computes. The store writes DRAM after the load has read it (CodeRabbit, local review of M3b-1).
    const csp::DistributedProgram p = csp::lang::parse_distributed(R"(csp 2
program war machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor X[256,256] fp32 tile 256x256 in;
  tensor C[16,16] fp32 tile 16x16 inout;

  channel la : dma[0, 2] -> l3[0] slots 0, 1;
  channel ld : dma[0, 0] -> l3[0] slots 2, 8;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2;
  channel dc : bm.c[0] -> l3[0] slots 9;
  channel st : bm.N[0] -> dma[0, 1] credits 2;

  process dma[0, 2] {
    load A[0,0] to l3[0]:0 reads 1 via la;
    load B[0,0] to l3[0]:1 reads 1 via la;
  }
  process dma[0, 0] {
    load X[0,0] to l3[0]:2 reads 0 via ld;
    load C[0,0] to l3[0]:8 reads 0 via ld;
  }
  process dma[0, 1] {
    store C[0,0] via st;
  }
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
    drain C[0,0] from l2[0]:2 to l3[0]:9 reads 1 via dc;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:9 to dma[0, 1] via st;
  }
}
)");
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    csp::DistributedTransactional lt(descriptor(deck("kpu_dmm_1x1.json")));
    lt.run(p, in, lb.executed());
    std::uint64_t loaded = 0, stored = 0;
    bool load_first = false;
    for (const auto& r : lt.records()) {
        if (r.leg == Leg::Load && r.tile.operand == "C") { loaded = r.finish; load_first = stored == 0; }
        if (r.leg == Leg::Store && r.tile.operand == "C") stored = r.start;
    }
    REQUIRE(loaded > 0);
    REQUIRE(load_first);   // the load comes first in L-B's order
    CHECK(stored >= loaded);
}

namespace {

// Time a hand-written program at L-T1 on the 1x1 deck, in L-B's order.
std::vector<csp::DistributedTransactional::Record> lt1_of(const std::string& text) {
    const csp::DistributedProgram p = csp::lang::parse_distributed(text);
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    csp::DistributedTransactional lt(descriptor(deck("kpu_dmm_1x1.json")));
    lt.run(p, in, lb.executed());
    return lt.records();
}
const csp::DistributedTransactional::Record& leg_of(const std::vector<csp::DistributedTransactional::Record>& rs, Leg leg,
                                                    const std::string& tile, int nth = 0) {
    for (const auto& r : rs)
        if (r.leg == leg && r.tile.to_string() == tile && nth-- == 0) return r;
    FAIL("no " << csp::DistributedTransactional::name(leg) << " of " << tile);
    return rs.front();
}

}  // namespace

TEST_CASE("M3b: DRAM order holds through gathers and scatters, by the operand they index", "[program][csp][lt1][m3b]") {
    // Each later access comes after the earlier in L-B's order, but would start first in time: tiny tiles ahead of
    // it, a large one ahead of the earlier (CodeRabbit on #785).
    SECTION("a plain load of T after a scatter into T") {
        const auto rs = lt1_of(R"(csp 2
program sc machine mesh(1x1) {
  tensor Y[256,256] fp32 tile 256x256 in;
  tensor Z[16,16] fp32 tile 16x16 in;
  tensor T[16,16] fp32 tile 16x16 inout;
  tensor X[4,1] fp32 tile 1x1 in;
  vector jdx[16] int32 tile 16 in;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel lx : dma[0, 1] -> l3[0] slots 2, 3, 4, 5, 6;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load Y[0,0] to l3[0]:0 reads 0 via ld;
    load Z[0,0] to l3[0]:1 reads 1 via ld;
    store Z[0,0] scatter T by jdx via st;
  }
  process bm.N[0] {
    push Z[0,0] from l3[0]:1 to dma[0, 0] via st;
  }
  process dma[0, 1] {
    load X[0,0] to l3[0]:2 reads 0 via lx;
    load X[1,0] to l3[0]:3 reads 0 via lx;
    load X[2,0] to l3[0]:4 reads 0 via lx;
    load X[3,0] to l3[0]:5 reads 0 via lx;
    load T[0,0] to l3[0]:6 reads 0 via lx;
  }
}
)");
        CHECK(leg_of(rs, Leg::Load, "T[0,0]").start >= leg_of(rs, Leg::Store, "Z[0,0]").finish);
    }
    SECTION("a plain store of T after a gather from T") {
        const auto rs = lt1_of(R"(csp 2
program ga machine mesh(1x1) {
  tensor Y[256,256] fp32 tile 256x256 in;
  tensor G[16,16] fp32 tile 16x16 out;
  tensor T[16,16] fp32 tile 16x16 inout;
  tensor X[4,1] fp32 tile 1x1 in;
  vector idx[16] int32 tile 16 in;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel lt : dma[0, 2] -> l3[0] slots 2;
  channel lx : dma[0, 1] -> l3[0] slots 3, 4, 5, 6;
  channel st : bm.N[0] -> dma[0, 1] credits 2;

  process dma[0, 0] {
    load Y[0,0] to l3[0]:0 reads 0 via ld;
    load G[0,0] gather T by idx to l3[0]:1 reads 0 via ld;
  }
  process dma[0, 2] {
    load T[0,0] to l3[0]:2 reads 1 via lt;
  }
  process bm.N[0] {
    push T[0,0] from l3[0]:2 to dma[0, 1] via st;
  }
  process dma[0, 1] {
    load X[0,0] to l3[0]:3 reads 0 via lx;
    load X[1,0] to l3[0]:4 reads 0 via lx;
    load X[2,0] to l3[0]:5 reads 0 via lx;
    load X[3,0] to l3[0]:6 reads 0 via lx;
    store T[0,0] via st;
  }
}
)");
        CHECK(leg_of(rs, Leg::Store, "T[0,0]").start >= leg_of(rs, Leg::Load, "G[0,0]").finish);
    }
    SECTION("a gather after a store to its index vector") {
        // The gather reads idx from DRAM when it runs (CodeRabbit, local review of M3b-1).
        const auto rs = lt1_of(R"(csp 2
program gi machine mesh(1x1) {
  tensor Y[256,256] fp32 tile 256x256 in;
  tensor G[16,16] fp32 tile 16x16 out;
  tensor T[16,16] fp32 tile 16x16 in;
  vector idx[16] int32 tile 16 in;
  tensor X[4,1] fp32 tile 1x1 in;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel lx : dma[0, 1] -> l3[0] slots 3, 4, 5, 6, 7;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load Y[0,0] to l3[0]:0 reads 0 via ld;
    load idx[0,0] to l3[0]:1 reads 1 via ld;
    store idx[0,0] via st;
  }
  process bm.N[0] {
    push idx[0,0] from l3[0]:1 to dma[0, 0] via st;
  }
  process dma[0, 1] {
    load X[0,0] to l3[0]:3 reads 0 via lx;
    load X[1,0] to l3[0]:4 reads 0 via lx;
    load X[2,0] to l3[0]:5 reads 0 via lx;
    load X[3,0] to l3[0]:6 reads 0 via lx;
    load G[0,0] gather T by idx to l3[0]:7 reads 0 via lx;
  }
}
)");
        CHECK(leg_of(rs, Leg::Load, "G[0,0]").start >= leg_of(rs, Leg::Store, "idx[0,0]").finish);
    }
    SECTION("a store to an index vector after a gather has read it") {
        // The gather reads idx from DRAM: a later store to idx, on another engine, waits for that read (CodeRabbit on
        // #785).
        const auto rs = lt1_of(R"(csp 2
program ir machine mesh(1x1) {
  tensor Y[256,256] fp32 tile 256x256 in;
  tensor G[16,16] fp32 tile 16x16 out;
  tensor T[16,16] fp32 tile 16x16 in;
  vector idx[16] int32 tile 16 in;
  tensor X[4,1] fp32 tile 1x1 in;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel li : dma[0, 2] -> l3[0] slots 2;
  channel lx : dma[0, 1] -> l3[0] slots 3, 4, 5, 6;
  channel st : bm.N[0] -> dma[0, 1] credits 2;

  process dma[0, 0] {
    load Y[0,0] to l3[0]:0 reads 0 via ld;
    load G[0,0] gather T by idx to l3[0]:1 reads 0 via ld;
  }
  process dma[0, 2] {
    load idx[0,0] to l3[0]:2 reads 1 via li;
  }
  process bm.N[0] {
    push idx[0,0] from l3[0]:2 to dma[0, 1] via st;
  }
  process dma[0, 1] {
    load X[0,0] to l3[0]:3 reads 0 via lx;
    load X[1,0] to l3[0]:4 reads 0 via lx;
    load X[2,0] to l3[0]:5 reads 0 via lx;
    load X[3,0] to l3[0]:6 reads 0 via lx;
    store idx[0,0] via st;
  }
}
)");
        CHECK(leg_of(rs, Leg::Store, "idx[0,0]").start >= leg_of(rs, Leg::Load, "G[0,0]").finish);
    }
    SECTION("a second store of a tile after its first has landed") {
        const auto rs = lt1_of(R"(csp 2
program waw machine mesh(1x1) {
  tensor Y[256,256] fp32 tile 256x256 in;
  tensor T[16,16] fp32 tile 16x16 inout;
  tensor X[4,1] fp32 tile 1x1 in;

  channel ld : dma[0, 2] -> l3[0] slots 0, 1;
  channel ld2 : dma[0, 0] -> l3[0] slots 2;
  channel lx : dma[0, 1] -> l3[0] slots 3, 4, 5, 6;
  channel s0 : bm.N[0] -> dma[0, 0] credits 2;
  channel s1 : bm.S[0] -> dma[0, 1] credits 2;

  process dma[0, 2] {
    load T[0,0] to l3[0]:0 reads 2 via ld;
    load Y[0,0] to l3[0]:1 reads 0 via ld;
  }
  process bm.N[0] {
    push T[0,0] from l3[0]:0 to dma[0, 0] via s0;
  }
  process bm.S[0] {
    push T[0,0] from l3[0]:0 to dma[0, 1] via s1;
  }
  process dma[0, 0] {
    load Y[0,0] to l3[0]:2 reads 0 via ld2;
    store T[0,0] via s0;
  }
  process dma[0, 1] {
    load X[0,0] to l3[0]:3 reads 0 via lx;
    load X[1,0] to l3[0]:4 reads 0 via lx;
    load X[2,0] to l3[0]:5 reads 0 via lx;
    load X[3,0] to l3[0]:6 reads 0 via lx;
    store T[0,0] via s1;
  }
}
)");
        CHECK(leg_of(rs, Leg::Store, "T[0,0]", 1).start >= leg_of(rs, Leg::Store, "T[0,0]", 0).finish);
    }
}

TEST_CASE("M3b: a gemm timed as one leg closes the chain open on its array", "[program][csp][lt1][m3b]") {
    // C opens a chain; D, too big for the array, runs as one leg and takes it; C's merge is then one leg too, not a
    // continuation of a chain whose array was in use (CodeRabbit on #785).
    const auto rs = lt1_of(R"(csp 2
program big machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor P[128,128] fp32 tile 128x128 in;
  tensor C[16,16] fp32 tile 16x16 out;
  tensor D[128,128] fp32 tile 128x128 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel fa : bm.a[0] -> l2[0] slots 0, 3;
  channel fb : bm.b[0] -> l2[0] slots 1, 4;
  channel cc : cf[0] -> l2[0] slots 5, 6;
  channel dc : bm.c[0] -> l3[0] slots 3, 4;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 2 via ld;
    load B[0,0] to l3[0]:1 reads 2 via ld;
    load P[0,0] to l3[0]:2 reads 2 via ld;
    store D[0,0] via st;
    store C[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
    feed P[0,0] from l3[0]:2 to l2[0]:3 reads 1 via fa;
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
    feed P[0,0] from l3[0]:2 to l2[0]:4 reads 1 via fb;
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
  }
  process cf[0] {
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) to C[0,0] at l2[0]:5 merges 1 reads 1 via cc;
    call gemm(P[0,0] at l2[0]:3, P[0,0] at l2[0]:4) to D[0,0] at l2[0]:6 reads 1 via cc;
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) acc l2[0]:5;
  }
  process bm.c[0] {
    drain D[0,0] from l2[0]:6 to l3[0]:4 reads 1 via dc;
    drain C[0,0] from l2[0]:5 to l3[0]:3 reads 1 via dc;
  }
  process bm.N[0] {
    push D[0,0] from l3[0]:4 to dma[0, 0] via st;
    push C[0,0] from l3[0]:3 to dma[0, 0] via st;
  }
}
)");
    REQUIRE(leg_of(rs, Leg::Compute, "C[0,0]", 0).chain != csp::DistributedTransactional::kNoChain);   // C opens one
    CHECK(leg_of(rs, Leg::Compute, "D[0,0]").chain == csp::DistributedTransactional::kNoChain);
    CHECK(leg_of(rs, Leg::Compute, "C[0,0]", 1).chain == csp::DistributedTransactional::kNoChain);
}

TEST_CASE("M3b: a gemm_sub on the array closes the gemm chain open there", "[program][csp][lt1][m3b]") {
    // gemm_sub runs on the PE array, so C's merge after it is one leg, not a continuation of a chain whose array was in
    // use (CodeRabbit on #785).
    const auto rs = lt1_of(R"(csp 2
program sub machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor E[16,16] fp32 tile 16x16 inout;
  tensor C[16,16] fp32 tile 16x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel fa : bm.a[0] -> l2[0] slots 0, 3;
  channel fb : bm.b[0] -> l2[0] slots 1, 4;
  channel fx : bm.x[0] -> l2[0] slots 2;
  channel cc : cf[0] -> l2[0] slots 5, 6;
  channel dc : bm.c[0] -> l3[0] slots 3, 4;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 3 via ld;
    load B[0,0] to l3[0]:1 reads 3 via ld;
    load E[0,0] to l3[0]:2 reads 1 via ld;
    store E[0,0] via st;
    store C[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
    feed A[0,0] from l3[0]:0 to l2[0]:3 reads 1 via fa;
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
    feed B[0,0] from l3[0]:1 to l2[0]:4 reads 1 via fb;
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
  }
  process bm.x[0] {
    feed E[0,0] from l3[0]:2 to l2[0]:2 reads 1 via fx;
  }
  process cf[0] {
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) to C[0,0] at l2[0]:5 merges 1 reads 1 via cc;
    call gemm_sub(E[0,0] at l2[0]:2, A[0,0] at l2[0]:3, B[0,0] at l2[0]:4) to E[0,0] at l2[0]:6 reads 1 via cc;
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) acc l2[0]:5;
  }
  process bm.c[0] {
    drain E[0,0] from l2[0]:6 to l3[0]:4 reads 1 via dc;
    drain C[0,0] from l2[0]:5 to l3[0]:3 reads 1 via dc;
  }
  process bm.N[0] {
    push E[0,0] from l3[0]:4 to dma[0, 0] via st;
    push C[0,0] from l3[0]:3 to dma[0, 0] via st;
  }
}
)");
    REQUIRE(leg_of(rs, Leg::Compute, "C[0,0]", 0).chain != csp::DistributedTransactional::kNoChain);
    CHECK(leg_of(rs, Leg::Compute, "C[0,0]", 1).chain == csp::DistributedTransactional::kNoChain);
}

TEST_CASE("M3b: a csp 2 run's tile-flow record names getrf's pivot as written by its op", "[program][csp][lt1][m3b]") {
    // The pivot is getrf's second result: its op writes it, as it writes the factored tile (local review of M3b-2).
    csp::gen::Options o;
    o.algo = "lu";
    o.size = 32;
    o.tile = 16;
    o.l3 = 128;
    const std::string flat = csp::gen::generate(o);
    const csp::DistributedProgram p = csp::translate_flat(csp::lang::parse(flat));
    const TileProgram in = inputs_for(p, flat);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    const platform::DeploymentSpec spec = platform::read_spec_file("tests/program/deploy/kpu_dmm_1x1.json");
    csp::DistributedTransactional lt(spec.device_view(0));
    lt.run(p, in, lb.executed());
    const record::TileFlowRecord rec = record::build_csp2_record(p, lt, in, spec, 0);
    std::size_t getrfs = 0;
    for (std::size_t i = 0; i < p.actions.size(); ++i) {
        const csp::MeshAction& a = p.actions[i];
        if (a.kind != csp::MeshAction::Kind::Call || a.op != "getrf") continue;
        ++getrfs;
        const record::Op& op = rec.ops.at(i);
        bool pivot_written = false;
        for (std::size_t k = 0; k < op.tiles.size(); ++k) {
            const record::Tile& t = rec.tiles.at(op.tiles[k]);
            if (t.operand == a.tile2->operand && t.ti == a.tile2->ti && t.tj == a.tile2->tj) pivot_written = op.written[k] == 1;
        }
        CHECK(pivot_written);
    }
    CHECK(getrfs > 0);
}

namespace {

record::TileFlowRecord lt1_record(const csp::DistributedProgram& p, const TileProgram& in, const std::string& deck_file) {
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    const platform::DeploymentSpec spec = platform::read_spec_file("tests/program/deploy/" + deck_file);
    csp::DistributedTransactional lt(spec.device_view(0));
    lt.run(p, in, lb.executed());
    return record::build_csp2_record(p, lt, in, spec, 0);
}

// Does op `op` name `t`, and does it write it?
std::optional<bool> op_names(const record::TileFlowRecord& rec, std::size_t op, const TileCoord& t) {
    const record::Op& o = rec.ops.at(op);
    for (std::size_t k = 0; k < o.tiles.size(); ++k) {
        const record::Tile& x = rec.tiles.at(o.tiles[k]);
        if (x.operand == t.operand && x.ti == t.ti && x.tj == t.tj) return o.written[k] == 1;
    }
    return std::nullopt;
}

}  // namespace

TEST_CASE("M3b: a laswp's op names the pivot it reads", "[program][csp][lt1][m3b]") {
    // No leg moves the pivot (the panel unit's swaps), so the record names it for the op (local review of M3b-2).
    csp::gen::Options o;
    o.algo = "lu";
    o.size = 32;
    o.tile = 16;
    o.l3 = 128;
    const std::string flat = csp::gen::generate(o);
    const csp::DistributedProgram p = csp::translate_flat(csp::lang::parse(flat));
    const record::TileFlowRecord rec = lt1_record(p, inputs_for(p, flat), "kpu_dmm_1x1.json");
    std::size_t laswps = 0;
    for (std::size_t i = 0; i < p.actions.size(); ++i)
        if (p.actions[i].kind == csp::MeshAction::Kind::Call && p.actions[i].op == "laswp") {
            ++laswps;
            const auto named = op_names(rec, i, *p.actions[i].arg_tile(0));
            REQUIRE(named.has_value());
            CHECK_FALSE(*named);   // read, not written
        }
    CHECK(laswps > 0);
}

TEST_CASE("M3b: a permuted feed's transit carries the tile it lands, and its op reads the source",
          "[program][csp][lt1][m3b]") {
    // The bound LU's permuted feeds land their tile under a new name (`as`), which the L2 hold names (local review).
    std::ifstream f("tests/program/csp/distributed/lu_2x2_64_cyclic.dcsp");
    REQUIRE(f.good());
    std::stringstream ss;
    ss << f.rdbuf();
    const csp::DistributedProgram p = csp::lang::parse_distributed(ss.str());
    const record::TileFlowRecord rec = lt1_record(p, csp::distributed_inputs(p, 3), "kpu_dmm_2x2.json");
    std::size_t permuted = 0;
    for (const record::Transit& tr : rec.transits) {
        const csp::MeshAction& a = p.actions.at(tr.op);
        if (a.kind != csp::MeshAction::Kind::Feed || !a.as) continue;
        ++permuted;
        const record::Tile& x = rec.tiles.at(tr.tile);
        CHECK((x.operand == a.as->operand && x.ti == a.as->ti && x.tj == a.as->tj));
        CHECK(op_names(rec, tr.op, *a.as) == std::optional<bool>(true));
        CHECK(op_names(rec, tr.op, a.tile) == std::optional<bool>(false));
        CHECK(op_names(rec, tr.op, *a.permute) == std::optional<bool>(false));   // its pivot, read (CodeRabbit on #787)
    }
    CHECK(permuted > 0);
}

TEST_CASE("M3b: an older record's one pooled L2 draws every compute tile's copies", "[program][csp][lt1][m3b]") {
    // Version 6: one L2 station, a copy on compute tile 1. Only a csp 2 record (version 7) draws L2 per node (local
    // review of M3b-2).
    record::TileFlowRecord rec;
    rec.op_space = "csp-actions";
    rec.phases = true;
    rec.l3_banks = 1;
    rec.l2_slots = 2;
    rec.makespan = 8;
    rec.stations = {{"d/dram", "dram", 0, false, true}, {"d/l3[*]", "l3", 4, true, true}, {"d/l2[*]", "l2", 2, true, true},
                    {"d/l1[*]", "l1", 0, true, false}, {"d/cf[0]", "cf", 1, false, true}, {"d/cf[1]", "cf", 1, false, true}};
    rec.tiles = {{"A", 0, 0}};
    rec.l2_residency.push_back({0, 1, 0, 0, 8, 1, 0, 0, 0});
    const record::Lod lod = record::build_lod(rec);
    const auto occ = [&](const std::string& name) {
        for (std::size_t r = 0; r < lod.rows.size(); ++r)
            if (lod.rows[r].name == name) return lod.levels.back().occ.at(r);
        FAIL("no row " << name);
        return 0.0;
    };
    CHECK(occ("d/l2[*]") > 0.0);
    CHECK(occ("d/l2[*]/slot[0]") > 0.0);
}

TEST_CASE("M3b: an op names every operand it reads: an epilogue's, and a pivot whose slot the program left unnamed",
          "[program][csp][lt1][m3b]") {
    // A call's epilogue operands and a laswp's pivot produce no leg of their own (CodeRabbit on #787).
    SECTION("an epilogue's operand") {
        csp::gen::Options o;
        o.algo = "linear";
        o.size = 32;
        o.tile = 16;
        o.l3 = 128;
        o.place = "combiner";
        const std::string flat = csp::gen::generate(o);
        const csp::DistributedProgram p = csp::translate_flat(csp::lang::parse(flat));
        const record::TileFlowRecord rec = lt1_record(p, inputs_for(p, flat), "kpu_dmm_1x1.json");
        std::size_t checked = 0;
        for (std::size_t i = 0; i < p.actions.size(); ++i) {
            const csp::MeshAction& a = p.actions[i];
            if (a.kind != csp::MeshAction::Kind::Call || a.epilogue.empty()) continue;
            for (std::size_t k = 2 + (a.init ? 1 : 0); k < a.args.size(); ++k) {
                REQUIRE(a.arg_tile(k));
                CHECK(op_names(rec, i, *a.arg_tile(k)).has_value());
                ++checked;
            }
        }
        CHECK(checked > 0);
    }
    SECTION("a pivot in an unnamed slot, named from the slot's hold") {
        const csp::DistributedProgram p = csp::lang::parse_distributed(R"(csp 2
program piv machine mesh(1x1) {
  tensor A[32,32] fp32 tile 16x16 inout;
  vector P[32] int32 tile 16 temp;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0, 1;
  channel cc : cf[0] -> l2[0] slots 4, 5, 6;
  channel dc : bm.c[0] -> l3[0] slots 4, 5;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[1,1] to l3[0]:0 reads 1 via ld;
    load A[1,0] to l3[0]:1 reads 1 via ld;
    store A[1,1] via st;
    store A[1,0] via st;
  }
  process bm.a[0] {
    feed A[1,1] from l3[0]:0 to l2[0]:0 reads 1 via fa;
    feed A[1,0] from l3[0]:1 to l2[0]:1 reads 1 via fa;
  }
  process cf[0] {
    call getrf(A[1,1] at l2[0]:0) to A[1,1] at l2[0]:4 reads 1, P[1,0] at l2[0]:5 reads 1 via cc;
    call laswp(l2[0]:5, A[1,0] at l2[0]:1) to A[1,0] at l2[0]:6 reads 1 via cc;
  }
  process bm.c[0] {
    drain A[1,1] from l2[0]:4 to l3[0]:4 reads 1 via dc;
    drain A[1,0] from l2[0]:6 to l3[0]:5 reads 1 via dc;
  }
  process bm.N[0] {
    push A[1,1] from l3[0]:4 to dma[0, 0] via st;
    push A[1,0] from l3[0]:5 to dma[0, 0] via st;
  }
}
)");
        const record::TileFlowRecord rec = lt1_record(p, csp::distributed_inputs(p, 3), "kpu_dmm_1x1.json");
        bool seen = false;
        for (std::size_t i = 0; i < p.actions.size(); ++i)
            if (p.actions[i].kind == csp::MeshAction::Kind::Call && p.actions[i].op == "laswp") {
                REQUIRE(p.actions[i].arg_tile(0) == nullptr);   // the program does not name it
                CHECK(op_names(rec, i, TileCoord{"P", 1, 0}) == std::optional<bool>(false));
                seen = true;
            }
        CHECK(seen);
    }
}

TEST_CASE("M3b: an L2 copy held to the end is recorded as held, fed any number of times", "[program][csp][lt1][m3b]") {
    // `reads 0`: held to the program's end; tflow_check's TF13 must not take it for a staged copy never fed (CodeRabbit
    // on #787).
    const csp::DistributedProgram p = csp::lang::parse_distributed(R"(csp 2
program held machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor C[16,16] fp32 tile 16x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
    store C[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 0 via fb;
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
)");
    const record::TileFlowRecord rec = lt1_record(p, csp::distributed_inputs(p, 3), "kpu_dmm_1x1.json");
    bool seen = false;
    for (const record::L2Residency& x : rec.l2_residency)
        if (rec.tiles.at(x.tile).operand == "B") {
            CHECK(x.copy == record::L2Residency::kHeld);
            seen = true;
        }
    CHECK(seen);
}

TEST_CASE("M3b: a version-7 node with no L2 slots draws none", "[program][csp][lt1][m3b]") {
    // Node 0 has no L2 channels, node 1 two slots: node 0's station draws no slot rows (local review of M3b-2).
    record::TileFlowRecord rec;
    rec.op_space = "csp2-actions";
    rec.phases = true;
    rec.l3_banks = 1;
    rec.l2_slots = 2;
    rec.makespan = 8;
    rec.stations = {{"d/dram", "dram", 0, false, true},  {"d/l3[0]", "l3", 1, false, true}, {"d/l2[0]", "l2", 0, false, true},
                    {"d/cf[0]", "cf", 1, false, true},    {"d/l3[1]", "l3", 1, false, true}, {"d/l2[1]", "l2", 2, false, true},
                    {"d/cf[1]", "cf", 1, false, true}};
    rec.tiles = {{"A", 0, 0}};
    rec.l2_residency.push_back({0, 1, 1, 0, 8, 1, 0, 0, 0});
    const record::Lod lod = record::build_lod(rec);
    std::size_t node0 = 0, node1 = 0;
    for (const auto& row : lod.rows) {
        if (row.name.rfind("d/l2[0]/slot[", 0) == 0) ++node0;
        if (row.name.rfind("d/l2[1]/slot[", 0) == 0) ++node1;
    }
    CHECK(node0 == 0);
    CHECK(node1 == 2);
}

namespace {

// Two gemms, each with an unnamed bias row on one reused L2 slot (l2[0]:2): b[0] for C[0,0], then b[1] for C[0,1]. The
// second call's operands stream while the slot still holds b[0]; its compute reads b[1].
const char* kReusedEpilogueSlot = R"(csp 2
program epi machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,32] fp32 tile 16x16 in;
  vector b[32] fp32 tile 16 in;
  tensor C[16,32] fp32 tile 16x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2, 3, 4;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1, 5;
  channel fx : bm.x[0] -> l2[0] slots 2;
  channel cc : cf[0] -> l2[0] slots 3, 4;
  channel dc : bm.c[0] -> l3[0] slots 5, 6;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
    load B[0,1] to l3[0]:2 reads 1 via ld;
    load b[0,0] to l3[0]:3 reads 1 via ld;
    load b[1,0] to l3[0]:4 reads 1 via ld;
    store C[0,0] via st;
    store C[0,1] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
    feed B[0,1] from l3[0]:2 to l2[0]:5 reads 1 via fb;
  }
  process bm.x[0] {
    feed b[0,0] from l3[0]:3 to l2[0]:2 reads 1 via fx;
    feed b[1,0] from l3[0]:4 to l2[0]:2 reads 1 via fx;
  }
  process cf[0] {
    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:3 reads 1 via cc then add(l2[0]:2);
    call gemm(l2[0]:0, l2[0]:5) to C[0,1] at l2[0]:4 reads 1 via cc then add(l2[0]:2);
  }
  process bm.c[0] {
    drain C[0,0] from l2[0]:3 to l3[0]:5 reads 1 via dc;
    drain C[0,1] from l2[0]:4 to l3[0]:6 reads 1 via dc;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:5 to dma[0, 0] via st;
    push C[0,1] from l3[0]:6 to dma[0, 0] via st;
  }
}
)";

}  // namespace

TEST_CASE("M3b: a slot's tile at a cycle: holds are half-open, so the next residency owns the boundary",
          "[program][csp][lt1][m3b]") {
    // b[0]'s hold of l2[0]:2 ends on the cycle b[1]'s starts (CodeRabbit on #787).
    const csp::DistributedProgram p = csp::lang::parse_distributed(kReusedEpilogueSlot);
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    csp::DistributedTransactional lt(descriptor(deck("kpu_dmm_1x1.json")));
    lt.run(p, in, lb.executed());
    const csp::SlotRef slot{csp::SlotRef::Pool::L2, 0, 2};
    std::vector<csp::DistributedTransactional::Hold> h;
    for (const auto& x : lt.holds())
        if (x.slot == slot) h.push_back(x);
    REQUIRE(h.size() == 2);
    std::sort(h.begin(), h.end(), [](const auto& a, const auto& b) { return a.t0 < b.t0; });
    REQUIRE(h[0].t1 == h[1].t0);   // the boundary they share
    CHECK(lt.tile_in(slot, h[1].t0)->to_string() == h[1].tile.to_string());
    CHECK(lt.tile_in(slot, h[0].t0)->to_string() == h[0].tile.to_string());
}

TEST_CASE("M3b: a call's unnamed operands are the tiles its slots hold when it computes", "[program][csp][lt1][m3b]") {
    // The second gemm's bias row is b[1], though its operands stream while l2[0]:2 still holds b[0] (CodeRabbit on
    // #787).
    const csp::DistributedProgram p = csp::lang::parse_distributed(kReusedEpilogueSlot);
    const record::TileFlowRecord rec = lt1_record(p, csp::distributed_inputs(p, 3), "kpu_dmm_1x1.json");
    std::size_t second = p.actions.size();
    for (std::size_t i = 0; i < p.actions.size(); ++i)
        if (p.actions[i].kind == csp::MeshAction::Kind::Call && p.actions[i].tile.to_string() == "C[0,1]") second = i;
    REQUIRE(second < p.actions.size());
    CHECK(op_names(rec, second, TileCoord{"b", 1, 0}).has_value());
    CHECK_FALSE(op_names(rec, second, TileCoord{"b", 0, 0}).has_value());
}
