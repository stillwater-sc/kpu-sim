// ============================================================================
// tests/program/test_csp2_tileops_trace.cpp
// The tile-op trace of a csp 2 program (the one-format migration's M3a, csp/distributed_tileops.hpp): L-B runs the program,
// the trace follows the order it ran the actions in, and TileProgramReference replays the trace to the values L-B
// left in DRAM, bit for bit, with every L3 and L2 transaction placed as L-B placed it.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_tileops.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/gen/distributed_reduction.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/tile_program_reference.hpp>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

using namespace sw::kpu::program;
namespace csp = sw::kpu::program::csp;
using Catch::Matchers::ContainsSubstring;

namespace {

platform::DeviceSpecification deck(const std::string& name) {
    return platform::read_spec_file("tests/program/deploy/" + name).device(0);
}

// Run `p` at L-B, take its trace, replay it: the replay must place every transaction and leave L-B's values.
void check_trace(const csp::DistributedProgram& p, const TileProgram& inputs) {
    csp::DistributedBehavioral lb;
    lb.run(p, inputs);
    TileProgram trace = csp::distributed_tileops(p, inputs, lb.executed());
    CHECK(trace.ops().size() > 0);
    // Every slot L-B filled, in the order it filled them, is a slot the trace opens with the same tile: placement is
    // behavior, so the trace records L-B's addresses (CodeRabbit on #784).
    std::vector<std::string> want, got;
    // A preload (#1057) fills its slot first, before the program's first action, and the trace opens it first.
    for (const csp::MeshPreload& pl : p.preloads)
        want.push_back(pl.tile.to_string() + "@l3[" + std::to_string(pl.to.node) + "]:" + std::to_string(pl.to.slot));
    for (const std::size_t i : lb.executed()) {
        const csp::MeshAction& a = p.actions[i];
        const auto at = [](const csp::SlotRef& r) {
            return (r.pool == csp::SlotRef::Pool::L3 ? "l3[" : "l2[") + std::to_string(r.node) + "]:" + std::to_string(r.slot);
        };
        if (a.to && !(a.kind == csp::MeshAction::Kind::Call && a.accumulate)) want.push_back(a.written().to_string() + "@" + at(*a.to));
        if (a.to2) want.push_back(a.tile2->to_string() + "@" + at(*a.to2));
    }
    for (const TileOp& op : trace.ops()) {
        if (op.kind == TileOpKind::L3Load || op.kind == TileOpKind::L3Writeback)
            got.push_back(op.outputs[0].to_string() + "@l3[" + std::to_string(op.l3.l3_tile) + "]:" + std::to_string(op.l3.slot));
        if (op.kind == TileOpKind::L2Stage)
            got.push_back(op.outputs[0].to_string() + "@l2[" + std::to_string(op.l2.cf) + "]:" + std::to_string(op.l2.slot));
    }
    CHECK(got == want);
    TileProgramReference ref;
    REQUIRE_NOTHROW(ref.run(trace));
    INFO(csp::compare_trace(p, trace, lb.result()));
    CHECK(csp::compare_trace(p, trace, lb.result()).empty());
}

std::string read_file(const std::string& path) {
    std::ifstream in(path);
    REQUIRE(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

TEST_CASE("M3a: P1's gemm, every init, int8 and fp32, on 1x1, 2x2 and 4x4: its trace replays to L-B's values",
          "[program][csp][tileops][m3a]") {
    for (const char* mesh : {"1x1", "2x2", "4x4"})
        for (const char* dtype : {"int8", "fp32"})
            for (const char* init : {"none", "bias", "bias-row", "accumulate"}) {
                CAPTURE(mesh, dtype, init);
                // The fp32 decks where they exist (1x1, 4x4); else the int8 deck with an fp32 MAC, as #771's oracle.
                const bool fp32 = std::string(dtype) == "fp32", has_fp32_deck = std::string(mesh) != "2x2";
                platform::DeviceSpecification d = deck(std::string("kpu_dmm_") + mesh + (fp32 && has_fp32_deck ? "_fp32.json" : ".json"));
                if (fp32) ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, "fp32");
                if (std::string(mesh) == "1x1") d.cluster->compute_tile.l2.slots = 12;   // an init's slot, as #771's oracle
                csp::gen::DistributedGemm g;
                g.m = g.n = g.k = std::string(mesh) == "4x4" ? 64 : 32;   // what each deck's L3 holds with an init
                g.tile = 16;
                g.ab_type = dtype;
                g.c_type = std::string(dtype) == "int8" ? "int32" : "fp32";
                g.init = init;
                const csp::DistributedProgram p = csp::gen::generate_distributed_gemm(g, d);
                check_trace(p, csp::distributed_inputs(p, 3));
            }
}

// The trace's ports are the PE array's edges (cycle/compute/pe_array.hpp, after the RTL): A enters west, B north, an
// accumulator's init south (it climbs north to its PE), and a result leaves north (#835: the drain said South).
TEST_CASE("the trace's ports are the PE array's edges: A West, B North, an init South, a result's drain North",
          "[program][csp][tileops]") {
    for (const char* init : {"none", "bias", "bias-row", "accumulate"}) {
        CAPTURE(init);
        platform::DeviceSpecification d = deck("kpu_dmm_1x1.json");
        d.cluster->compute_tile.l2.slots = 12;   // an init's slot, as above
        csp::gen::DistributedGemm g;
        g.m = g.n = g.k = 32;
        g.tile = 16;
        g.ab_type = "int8";
        g.c_type = "int32";
        g.init = init;
        const csp::DistributedProgram p = csp::gen::generate_distributed_gemm(g, d);
        const csp::TileOpsCheck c = csp::check_tileops(p, csp::distributed_inputs(p, 3));
        REQUIRE(c.bad.empty());
        REQUIRE(c.trace);
        std::size_t feeds_a = 0, feeds_b = 0, feeds_init = 0, drains = 0;
        for (const TileOp& op : c.trace->ops()) {
            if (op.kind == TileOpKind::Feed) {
                REQUIRE(op.inputs.size() == 1);
                const std::string& x = op.inputs.front().operand;
                CAPTURE(x, op.port);
                CHECK(op.port_kind == PortKind::Input);
                if (x == "A") {
                    CHECK(op.port == "West");
                    ++feeds_a;
                } else if (x == "B") {
                    CHECK(op.port == "North");
                    ++feeds_b;
                } else {
                    CHECK(op.port == "South");   // anything else a gemm streams in is its init
                    ++feeds_init;
                }
            } else if (op.kind == TileOpKind::Drain) {
                CHECK(op.port_kind == PortKind::Output);
                CHECK(op.port == "North");
                ++drains;
            }
        }
        CHECK(feeds_a > 0);
        CHECK(feeds_b > 0);
        CHECK(drains == 4);   // C is 2 x 2 tiles
        CHECK((feeds_init > 0) == (std::string(init) != "none"));
    }
}

// The flat generator's variants, now the native gemm generator's (the one-format migration's M6-1): every init, in
// sub-blocks of either order, A staged, on one node of the s1 deck. Requantization, the epilogues and a block format
// are test_csp2_epilogue_trace's; LU is the checked-in files' (below).
TEST_CASE("M3a: the native gemm's variants, every init, either order, A staged: each trace replays to L-B's values",
          "[program][csp][tileops][m3a]") {
    for (const char* dtype : {"int8", "fp32"})
        for (const char* init : {"none", "bias", "bias-row", "accumulate"})
            for (const char* order : {"col", "row"})
                for (const bool stage_a : {false, true}) {
                    if (stage_a && std::string(order) != "row") continue;
                    CAPTURE(dtype, init, order, stage_a);
                    const bool fp32 = std::string(dtype) == "fp32";
                    platform::DeviceSpecification d = deck("kpu_dmm_1x1_s1.json");
                    if (fp32) ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, "fp32");
                    csp::gen::DistributedGemm g;
                    g.m = g.n = g.k = 48;
                    g.tile = 16;
                    g.ab_type = dtype;
                    g.c_type = fp32 ? "fp32" : "int32";
                    g.init = init;
                    g.order = order;
                    g.stage_a = stage_a;
                    const csp::DistributedProgram p = csp::gen::generate_distributed_gemm(g, d);
                    check_trace(p, csp::distributed_inputs(p, 3));
                }
}

// Every checked-in csp 2 file: the flat programs the migration carried, translated once, LU at every size, and the
// array schedule view's pair (#879).
TEST_CASE("M3a: the checked-in csp 2 programs: each trace replays to L-B's values", "[program][csp][tileops][m3a]") {
    std::size_t n = 0;
    for (const auto& e : std::filesystem::directory_iterator("tests/program/csp2")) {
        if (e.path().extension() != ".csp") continue;
        CAPTURE(e.path().string());
        const csp::DistributedProgram p = csp::lang::parse_distributed(read_file(e.path().string()));
        check_trace(p, csp::distributed_inputs(p, 3));
        ++n;
    }
    CHECK(n == 29);   // the 19 the migration carried, #879's two kpu-csp-gen gemms (l2b1, l2b2), the tile-pipelining
                      // rungs on a 16 x 16 array: rung 1 (32x16x32), rung 2 in the PEs (k64) and in L2 (l2acc), the
                      // aflow spec record's 8x8x16 matmul (#390 step 6c, tests/fixtures/aflow_spec), the preloaded
                      // 4 x 4 matmul (#1057), and the three rungs written for the L2 in bank groups (_l2b)
}

TEST_CASE("M3a: what the tile-op trace has no op for is refused by name", "[program][csp][tileops][m3a]") {
    SECTION("a reduction's calls") {
        const csp::DistributedProgram p = csp::gen::generate_distributed_rowsum({32, 32, 16}, deck("kpu_dmm_2x2.json"));
        csp::DistributedBehavioral lb;
        lb.run(p, csp::distributed_inputs(p, 3));
        CHECK_THROWS_WITH(csp::distributed_tileops(p, csp::distributed_inputs(p, 3), lb.executed()), ContainsSubstring("has no trace op"));
    }
    SECTION("the bound LU's renaming feeds") {
        const csp::DistributedProgram p = csp::lang::parse_distributed(read_file("tests/program/csp/distributed/lu_2x2_64_cyclic.dcsp"));
        csp::DistributedBehavioral lb;
        lb.run(p, csp::distributed_inputs(p, 3));
        CHECK_THROWS_WITH(csp::distributed_tileops(p, csp::distributed_inputs(p, 3), lb.executed()), ContainsSubstring("no trace op"));
    }
}

TEST_CASE("M3a: the replay holds a tile once per L3 module and per L2, so a mesh trace's copies are placed",
          "[program][csp][tileops][m3a]") {
    TileProgram t("copies");
    TensorOperand a("A", 16, 16, 16, 16);
    t.add_operand(a);
    const auto l3op = [](TileOpKind k, std::uint32_t module, std::uint32_t slot) {
        TileOp op;
        op.kind = k;
        op.outputs = {TileCoord{"A", 0, 0}};
        op.l3 = L3Address{module, slot, 0};
        return op;
    };
    t.push(l3op(TileOpKind::L3Load, 0, 0));
    t.push(l3op(TileOpKind::L3Writeback, 1, 0));   // a push: the same tile on another node
    t.push(l3op(TileOpKind::L3Release, 0, 0));
    t.push(l3op(TileOpKind::L3Release, 1, 0));
    TileProgramReference ref;
    CHECK_NOTHROW(ref.run(t));

    TileProgram twice = t;
    twice.push(l3op(TileOpKind::L3Load, 0, 0));
    twice.push(l3op(TileOpKind::L3Load, 0, 1));    // twice in one module: refused, as the flat machine refuses it
    twice.push(l3op(TileOpKind::L3Release, 0, 0));
    twice.push(l3op(TileOpKind::L3Release, 0, 1));
    TileProgramReference ref2;
    // The duplicate's own refusal, not the end-of-trace one (CodeRabbit, local review of M3a).
    CHECK_THROWS_WITH(ref2.run(twice), ContainsSubstring("is already resident"));
}

namespace {

// Run a csp 2 program at L-B, then take its trace: the trace's refusal, if any. An int32 vector named R holds a valid
// pivot (each entry its own row: no swaps), which L-B checks when a laswp reads it.
std::string trace_refusal(const std::string& text) {
    const csp::DistributedProgram p = csp::lang::parse_distributed(text);
    TileProgram in = csp::distributed_inputs(p, 3);
    if (in.has_operand("R")) {
        TensorOperand& r = in.operand("R");
        for (Dim i = 0; i < r.rows; ++i) r.set_value(i, 0, static_cast<double>(i % r.tile_rows));
    }
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    try {
        (void)csp::distributed_tileops(p, in, lb.executed());
    } catch (const csp::TileOpsTraceError& e) {
        return e.what();
    }
    return {};
}

}  // namespace

TEST_CASE("M3a: a copy read after its tile was recomputed is refused: the tile-op trace holds one value per tile",
          "[program][csp][tileops][m3a]") {
    // C is loaded once and fed twice, through one L2 slot: as the init of C's own gemm, then, once that gemm has freed
    // the slot, as the init of D's. L-B starts D from C's loaded value; the tile-op trace's replay would read C's buffer,
    // recomputed by then (CodeRabbit, local review of M3a).
    const std::string twice = R"(csp 2
program twov machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor C[16,16] fp32 tile 16x16 inout;
  tensor D[16,16] fp32 tile 16x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel fx : bm.x[0] -> l2[0] slots 2;
  channel cc : cf[0] -> l2[0] slots 3, 5;
  channel dc : bm.c[0] -> l3[0] slots 3, 4;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load B[0,0] to l3[0]:0 reads 2 via ld;
    load A[0,0] to l3[0]:1 reads 2 via ld;
    load C[0,0] to l3[0]:2 reads 2 via ld;
    store D[0,0] via st;
    store C[0,0] via st;
  }
  process bm.x[0] {
    feed C[0,0] from l3[0]:2 to l2[0]:2 reads 1 via fx;
    feed C[0,0] from l3[0]:2 to l2[0]:2 reads 1 via fx;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:1 to l2[0]:0 reads 1 via fa;
    feed A[0,0] from l3[0]:1 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:0 to l2[0]:1 reads 1 via fb;
    feed B[0,0] from l3[0]:0 to l2[0]:1 reads 1 via fb;
  }
  process cf[0] {
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) init C[0,0] at l2[0]:2 to C[0,0] at l2[0]:3 reads 1 via cc;
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) init C[0,0] at l2[0]:2 to D[0,0] at l2[0]:5 reads 1 via cc;
  }
  process bm.c[0] {
    drain D[0,0] from l2[0]:5 to l3[0]:4 reads 1 via dc;
    drain C[0,0] from l2[0]:3 to l3[0]:3 reads 1 via dc;
  }
  process bm.N[0] {
    push D[0,0] from l3[0]:4 to dma[0, 0] via st;
    push C[0,0] from l3[0]:3 to dma[0, 0] via st;
  }
}
)";
    CHECK_THAT(trace_refusal(twice), ContainsSubstring("the tile-op trace holds one value per tile"));
}

TEST_CASE("M3a: a stored pivot tile is refused: the tile-op trace has no values for it", "[program][csp][tileops][m3a]") {
    // The replay keeps getrf's row swaps in its own state, not in P's buffer, so a stored P would replay stale
    // (CodeRabbit, local review of M3a).
    const std::string stored = R"(csp 2
program piv machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 inout;
  vector P[16] int32 tile 16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel cc : cf[0] -> l2[0] slots 1, 2;
  channel dc : bm.c[0] -> l3[0] slots 1, 2;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    store A[0,0] via st;
    store P[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
  }
  process cf[0] {
    call getrf(A[0,0] at l2[0]:0) to A[0,0] at l2[0]:1 reads 1, P[0,0] at l2[0]:2 reads 1 via cc;
  }
  process bm.c[0] {
    drain A[0,0] from l2[0]:1 to l3[0]:1 reads 1 via dc;
    drain P[0,0] from l2[0]:2 to l3[0]:2 reads 1 via dc;
  }
  process bm.N[0] {
    push A[0,0] from l3[0]:1 to dma[0, 0] via st;
    push P[0,0] from l3[0]:2 to dma[0, 0] via st;
  }
}
)";
    CHECK_THAT(trace_refusal(stored), ContainsSubstring("pivot tile"));
}

TEST_CASE("M3a: two factored operands' pivots keep their own replay slots", "[program][csp][tileops][m3a]") {
    // P[0] and Q[0] share a row index; each getrf's swaps are replayed for its own laswp, after the other getrf has
    // run (CodeRabbit, local review of M3a).
    const std::string two = R"(csp 2
program twopiv machine mesh(1x1) {
  tensor A[16,32] fp32 tile 16x16 inout;
  tensor B[16,32] fp32 tile 16x16 inout;
  vector P[16] int32 tile 16 temp;
  vector Q[16] int32 tile 16 temp;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2, 3;
  channel fa : bm.a[0] -> l2[0] slots 0, 1, 2, 3;
  channel cc : cf[0] -> l2[0] slots 4, 5, 6, 7, 8, 9;
  channel dc : bm.c[0] -> l3[0] slots 4, 5, 6, 7;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
    load A[0,1] to l3[0]:2 reads 1 via ld;
    load B[0,1] to l3[0]:3 reads 1 via ld;
    store A[0,0] via st;
    store B[0,0] via st;
    store A[0,1] via st;
    store B[0,1] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fa;
    feed A[0,1] from l3[0]:2 to l2[0]:2 reads 1 via fa;
    feed B[0,1] from l3[0]:3 to l2[0]:3 reads 1 via fa;
  }
  process cf[0] {
    call getrf(A[0,0] at l2[0]:0) to A[0,0] at l2[0]:4 reads 1, P[0,0] at l2[0]:5 reads 1 via cc;
    call getrf(B[0,0] at l2[0]:1) to B[0,0] at l2[0]:6 reads 1, Q[0,0] at l2[0]:7 reads 1 via cc;
    call laswp(P[0,0] at l2[0]:5, A[0,1] at l2[0]:2) to A[0,1] at l2[0]:8 reads 1 via cc;
    call laswp(Q[0,0] at l2[0]:7, B[0,1] at l2[0]:3) to B[0,1] at l2[0]:9 reads 1 via cc;
  }
  process bm.c[0] {
    drain A[0,0] from l2[0]:4 to l3[0]:4 reads 1 via dc;
    drain B[0,0] from l2[0]:6 to l3[0]:5 reads 1 via dc;
    drain A[0,1] from l2[0]:8 to l3[0]:6 reads 1 via dc;
    drain B[0,1] from l2[0]:9 to l3[0]:7 reads 1 via dc;
  }
  process bm.N[0] {
    push A[0,0] from l3[0]:4 to dma[0, 0] via st;
    push B[0,0] from l3[0]:5 to dma[0, 0] via st;
    push A[0,1] from l3[0]:6 to dma[0, 0] via st;
    push B[0,1] from l3[0]:7 to dma[0, 0] via st;
  }
}
)";
    const csp::DistributedProgram p = csp::lang::parse_distributed(two);
    check_trace(p, csp::distributed_inputs(p, 3));
}

TEST_CASE("M3a: a fresh gemm onto a tile loaded with values is refused: the tile-op trace's MATMUL_ACCUM would add onto them",
          "[program][csp][tileops][m3a]") {
    const std::string loaded = R"(csp 2
program fresh machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor C[16,16] fp32 tile 16x16 inout;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load B[0,0] to l3[0]:0 reads 1 via ld;
    load A[0,0] to l3[0]:1 reads 1 via ld;
    store C[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:1 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:0 to l2[0]:1 reads 1 via fb;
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
    CHECK_THAT(trace_refusal(loaded), ContainsSubstring("whose values are not zero"));
}

TEST_CASE("M3a: a load before the recomputed value is stored is refused: L-B loads DRAM's", "[program][csp][tileops][m3a]") {
    // C is computed, then reloaded from DRAM before its own store: L-B reads DRAM's old C, the replay the new one
    // (CodeRabbit on #784).
    CHECK_THAT(trace_refusal(R"(csp 2
program reload machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor C[16,16] fp32 tile 16x16 out;
  tensor D[16,16] fp32 tile 16x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2, 3;
  channel dc : bm.c[0] -> l3[0] slots 3, 4;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 2 via ld;
    load B[0,0] to l3[0]:1 reads 2 via ld;
    store D[0,0] via st;
    load C[0,0] to l3[0]:2 reads 0 via ld;
    store C[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
  }
  process cf[0] {
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc;
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) to D[0,0] at l2[0]:3 reads 1 via cc;
  }
  process bm.c[0] {
    drain D[0,0] from l2[0]:3 to l3[0]:3 reads 1 via dc;
    drain C[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc;
  }
  process bm.N[0] {
    push D[0,0] from l3[0]:3 to dma[0, 0] via st;
    push C[0,0] from l3[0]:4 to dma[0, 0] via st;
  }
}
)"), ContainsSubstring("before its recomputed value is stored"));
}

TEST_CASE("M3a: a computed tile left unstored is refused: L-B's DRAM keeps the old value", "[program][csp][tileops][m3a]") {
    CHECK_THAT(trace_refusal(R"(csp 2
program unstored machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor C[16,16] fp32 tile 16x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
  }
  process cf[0] {
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) to C[0,0] at l2[0]:2 reads 0 via cc;
  }
}
)"), ContainsSubstring("ends computed but not stored"));
}

TEST_CASE("M3a: two live copies of a tile in one L3 module are refused by the trace, not the replay",
          "[program][csp][tileops][m3a]") {
    CHECK_THAT(trace_refusal(R"(csp 2
program copies machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor C[16,16] fp32 tile 16x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2;
  channel dc : bm.c[0] -> l3[0] slots 3;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 0 via ld;
    load A[0,0] to l3[0]:2 reads 0 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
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
    drain C[0,0] from l2[0]:2 to l3[0]:3 reads 1 via dc;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:3 to dma[0, 0] via st;
  }
}
)"), ContainsSubstring("two live copies of A[0,0]"));
}

TEST_CASE("M3a: laswp takes its getrf's swaps by provenance and row block", "[program][csp][tileops][m3a]") {
    const auto lu = [](const std::string& lw_pivot, const std::string& target) {
        return std::string(R"(csp 2
program piv machine mesh(1x1) {
  tensor A[32,32] fp32 tile 16x16 inout;
  vector P[32] int32 tile 16 temp;
  vector R[32] int32 tile 16 in;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel fa : bm.a[0] -> l2[0] slots 0, 1, 2;
  channel cc : cf[0] -> l2[0] slots 4, 5, 6;
  channel dc : bm.c[0] -> l3[0] slots 4, 5;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[1,1] to l3[0]:0 reads 1 via ld;
    load )") + target + R"( to l3[0]:1 reads 1 via ld;
    load R[0,0] to l3[0]:2 reads 1 via ld;
    store A[1,1] via st;
    store )" + target + R"( via st;
  }
  process bm.a[0] {
    feed A[1,1] from l3[0]:0 to l2[0]:0 reads 1 via fa;
    feed )" + target + R"( from l3[0]:1 to l2[0]:1 reads 1 via fa;
    feed R[0,0] from l3[0]:2 to l2[0]:2 reads 0 via fa;
  }
  process cf[0] {
    call getrf(A[1,1] at l2[0]:0) to A[1,1] at l2[0]:4 reads 1, P[1,0] at l2[0]:5 reads 0 via cc;
    call laswp()" + lw_pivot + R"(, )" + target + R"( at l2[0]:1) to )" + target + R"( at l2[0]:6 reads 1 via cc;
  }
  process bm.c[0] {
    drain A[1,1] from l2[0]:4 to l3[0]:4 reads 1 via dc;
    drain )" + target + R"( from l2[0]:6 to l3[0]:5 reads 1 via dc;
  }
  process bm.N[0] {
    push A[1,1] from l3[0]:4 to dma[0, 0] via st;
    push )" + target + R"( from l3[0]:5 to dma[0, 0] via st;
  }
}
)";
    };
    // The swaps of the getrf on A[1,1] apply to A[1,0], its own row block.
    const csp::DistributedProgram ok = csp::lang::parse_distributed(lu("P[1,0] at l2[0]:5", "A[1,0]"));
    check_trace(ok, csp::distributed_inputs(ok, 3));
    // A pivot loaded from DRAM carries no getrf's swaps (CodeRabbit on #784).
    CHECK_THAT(trace_refusal(lu("R[0,0] at l2[0]:2", "A[1,0]")), ContainsSubstring("which no getrf in this run wrote"));
    // Its swaps are absolute rows: onto another row block they would land on other rows (CodeRabbit on #784).
    CHECK_THAT(trace_refusal(lu("P[1,0] at l2[0]:5", "A[0,1]")), ContainsSubstring("in another row block"));
}

TEST_CASE("M3a: a fresh gemm onto a tile LU has updated is refused", "[program][csp][tileops][m3a]") {
    // gemm_sub writes C in place; a fresh gemm onto C afterwards would add onto it in the tile-op trace (CodeRabbit on #784).
    CHECK_THAT(trace_refusal(R"(csp 2
program subfresh machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor C[16,16] fp32 tile 16x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel fx : bm.x[0] -> l2[0] slots 2;
  channel cc : cf[0] -> l2[0] slots 3, 4;
  channel dc : bm.c[0] -> l3[0] slots 3;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 2 via ld;
    load B[0,0] to l3[0]:1 reads 2 via ld;
    load C[0,0] to l3[0]:2 reads 1 via ld;
    store C[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
  }
  process bm.x[0] {
    feed C[0,0] from l3[0]:2 to l2[0]:2 reads 1 via fx;
  }
  process cf[0] {
    call gemm_sub(C[0,0] at l2[0]:2, A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) to C[0,0] at l2[0]:3 reads 0 via cc;
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) to C[0,0] at l2[0]:4 reads 1 via cc;
  }
  process bm.c[0] {
    drain C[0,0] from l2[0]:4 to l3[0]:3 reads 1 via dc;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:3 to dma[0, 0] via st;
  }
}
)"), ContainsSubstring("which the trace has written"));
}

TEST_CASE("M3a: an init shaped unlike its result, and not a vector, is refused", "[program][csp][tileops][m3a]") {
    // X[0,1] is X's edge tile, one column wide: L-B, which runs the kernel on the tile alone, takes it as a bias
    // row; the replay sees X's 17 columns (CodeRabbit on #784).
    CHECK_THAT(trace_refusal(R"(csp 2
program rowinit machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor X[16,17] fp32 tile 16x16 in;
  tensor C[16,16] fp32 tile 16x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel fx : bm.x[0] -> l2[0] slots 2;
  channel cc : cf[0] -> l2[0] slots 3;
  channel dc : bm.c[0] -> l3[0] slots 3;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
    load X[0,1] to l3[0]:2 reads 1 via ld;
    store C[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
  }
  process bm.x[0] {
    feed X[0,1] from l3[0]:2 to l2[0]:2 reads 1 via fx;
  }
  process cf[0] {
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) init X[0,1] at l2[0]:2 to C[0,0] at l2[0]:3 reads 1 via cc;
  }
  process bm.c[0] {
    drain C[0,0] from l2[0]:3 to l3[0]:3 reads 1 via dc;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:3 to dma[0, 0] via st;
  }
}
)"), ContainsSubstring("shaped unlike its result"));
}

TEST_CASE("M3a: the replay keeps one L2 partial of a tile across frames: a merge is checked globally",
          "[program][csp][tileops][m3a]") {
    // Two compute tiles' partials of one tile would share its operand buffer (CodeRabbit on #784).
    TileProgram t("frames");
    TensorOperand a("A", 16, 16, 16, 16), y("Y", 16, 16, 16, 16);
    t.add_operand(a);
    t.add_operand(y);
    const auto merge = [](std::uint32_t cf) {
        TileOp op;
        op.kind = TileOpKind::MatMulMerge;
        op.inputs = {TileCoord{"A", 0, 0}, TileCoord{"A", 0, 0}};
        op.outputs = {TileCoord{"Y", 0, 0}};
        op.overwrite = true;
        op.l2 = L2Address{cf, 0};
        return op;
    };
    t.push(merge(0));
    t.push(merge(1));
    TileProgramReference ref;
    CHECK_THROWS_WITH(ref.run(t), ContainsSubstring("is already in L2"));
}

TEST_CASE("M3a: an LU call that reads its result tile as another input is refused", "[program][csp][tileops][m3a]") {
    // trsm_ll(T, T) and gemm_sub(T, T, U): L-B gives each input its own copy; the replay's kernel overwrites the one
    // buffer as it reads it (CodeRabbit on #784).
    const auto lu = [](const std::string& call) {
        return std::string(R"(csp 2
program alias machine mesh(1x1) {
  tensor T[16,16] fp32 tile 16x16 inout;
  tensor U[16,16] fp32 tile 16x16 in;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0, 1, 2;
  channel cc : cf[0] -> l2[0] slots 4;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load T[0,0] to l3[0]:0 reads 1 via ld;
    load U[0,0] to l3[0]:1 reads 1 via ld;
    store T[0,0] via st;
  }
  process bm.a[0] {
    feed T[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa;
    feed U[0,0] from l3[0]:1 to l2[0]:2 reads )") + (call.find("U[0,0]") == std::string::npos ? "0" : "1") + R"( via fa;
  }
  process cf[0] {
    )" + call + R"(
  }
  process bm.c[0] {
    drain T[0,0] from l2[0]:4 to l3[0]:2 reads 1 via dc;
  }
  process bm.N[0] {
    push T[0,0] from l3[0]:2 to dma[0, 0] via st;
  }
}
)";
    };
    // One copy of T, read twice by the call (L-B allows a slot read twice: two reads).
    CHECK_THAT(trace_refusal(lu("call trsm_ll(T[0,0] at l2[0]:0, T[0,0] at l2[0]:0) to T[0,0] at l2[0]:4 reads 1 via cc;")),
               ContainsSubstring("as another input too"));
    CHECK_THAT(trace_refusal(lu("call gemm_sub(T[0,0] at l2[0]:0, T[0,0] at l2[0]:0, U[0,0] at l2[0]:2) to T[0,0] at l2[0]:4 reads 1 via cc;")),
               ContainsSubstring("as another input too"));
}

TEST_CASE("M3a: a temp left unstored replays, and its comparison with L-B leaves the temps out",
          "[program][csp][tileops][m3a]") {
    // T = A . B lives only in the node (a temp); C = T . B is stored. L-B's DRAM keeps T's input value, the replay's
    // buffer what it computed: compare_trace leaves the temps out (CodeRabbit on #784).
    const csp::DistributedProgram p = csp::lang::parse_distributed(R"(csp 2
program chained machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor B[16,16] fp32 tile 16x16 in;
  tensor T[16,16] fp32 tile 16x16 temp;
  tensor C[16,16] fp32 tile 16x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2, 3;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 2 via ld;
    store C[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;
  }
  process cf[0] {
    call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) to T[0,0] at l2[0]:2 reads 1 via cc;
    call gemm(T[0,0] at l2[0]:2, B[0,0] at l2[0]:1) to C[0,0] at l2[0]:3 reads 1 via cc;
  }
  process bm.c[0] {
    drain C[0,0] from l2[0]:3 to l3[0]:2 reads 1 via dc;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:2 to dma[0, 0] via st;
  }
}
)");
    const TileProgram in = csp::distributed_inputs(p, 3);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    TileProgram trace = csp::distributed_tileops(p, in, lb.executed());
    TileProgramReference ref;
    REQUIRE_NOTHROW(ref.run(trace));
    CHECK(csp::compare_trace(p, trace, lb.result()).empty());
    CHECK_FALSE(csp::compare_values(trace, lb.result()).empty());   // the temp is what differs
}

TEST_CASE("M3d-2a: a run's tile-op trace check tells a program with no trace from a replay that fails", "[program][csp][tileops][m3d]") {
    // CodeRabbit, local review of M3d-2a: a replay that threw read as "no trace", and the run passed.
    const csp::DistributedProgram p1 = csp::lang::parse_distributed(read_file("tests/program/csp/distributed/vector_to_node3.dcsp"));
    const TileProgram in = csp::distributed_inputs(p1, 3);
    const csp::TileOpsCheck clean = csp::check_tileops(p1, in);
    CHECK(clean.trace.has_value());
    CHECK(clean.bad.empty());
    CHECK(clean.no_trace.empty());
    const csp::TileOpsCheck thrown = csp::check_tileops(p1, in, [](TileProgram&) { throw std::runtime_error("slot 3 left held"); });
    CHECK(thrown.trace.has_value());
    CHECK(thrown.bad.find("replay: slot 3 left held") != std::string::npos);
    // The bound LU renames its factors (getrf): no tile-op trace form, which is not a failure.
    const csp::DistributedProgram lu = csp::lang::parse_distributed(read_file("tests/program/csp/distributed/lu_2x2_64_cyclic.dcsp"));
    const csp::TileOpsCheck none = csp::check_tileops(lu, csp::distributed_inputs(lu, 3));
    CHECK_FALSE(none.trace.has_value());
    CHECK(none.bad.empty());
    CHECK(none.no_trace.find("renaming call") != std::string::npos);
    CHECK(none.lb_result.has_value());
}
