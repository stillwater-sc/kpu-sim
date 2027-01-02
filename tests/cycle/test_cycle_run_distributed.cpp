// ============================================================================
// tests/cycle/test_cycle_run_distributed.cpp
// Level-2 programs at L-CA (#618, step 5a; docs/plans/noc-rework-mesh-periphery.md §3.5): each program
// runs on the DMM machine built from its deck, and every tile it leaves is checked against L-B's, word
// for word.
//   - P5, the broadcast, on the 1x1, 2x2 and 4x4 decks: every node's L2 holds the vector's tiles;
//   - a round trip by hand: load, feed into L2, drain back to L3, push out of an edge port, store;
//     DRAM holds L-B's tile, and the L3 and L2 residencies are freed as their reads say;
//   - a run is the same twice;
//   - P1's GEMM (step 5b), int8 x int8 -> int32 on each node's PE array, on the 1x1, 2x2 and 4x4 decks:
//     the 1x1's one node interleaves its four chains, so three of each C's four K blocks are merged by
//     the Combiner into the partial in L2 (an L2 accumulator);
//   - P6's add (step 5b) on each node's Combiner, its X and Y rows through the L1 vector buffer, on the
//     1x1, 2x2 and 4x4 decks;
//   - the refusals: a tile function L-CA has no unit for, and a program the checker refuses.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <fstream>
#include <sstream>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/gen/distributed_broadcast.hpp>
#include <sw/kpu/program/csp/gen/distributed_elementwise.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/gen/distributed_reduction.hpp>
#include <sw/kpu/program/csp/gen/distributed_append.hpp>
#include <sw/kpu/program/csp/gen/distributed_gather.hpp>
#include <sw/kpu/program/csp/gen/distributed_transpose.hpp>
#include <sw/kpu/program/csp/gen/distributed_window.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>
#include <string>
#include <tuple>

using namespace sw::kpu::cycle;
namespace dist = sw::kpu::program::csp;
using sw::kpu::program::platform::DeviceSpecification;
using Catch::Matchers::ContainsSubstring;

namespace {

DeviceSpecification deck(const std::string& name) {
    return sw::kpu::program::platform::read_spec_file(std::string(KPU_SOURCE_DIR) + "/tests/program/deploy/" + name).device(0);
}

std::string report(const DistributedRun& r) {
    std::string o = r.failure;
    for (const auto& m : r.mismatches) o += "\n  " + m;
    return o;
}

}  // namespace

TEST_CASE("run_distributed: P5's broadcast leaves every node's L2 holding the vector, as L-B does", "[cycle][dmm][run]") {
    const std::string name = GENERATE(std::string("kpu_dmm_1x1.json"), std::string("kpu_dmm_2x2.json"),
                                      std::string("kpu_dmm_4x4.json"));
    CAPTURE(name);
    const DeviceSpecification d = deck(name);
    const dist::DistributedProgram p = dist::gen::generate_distributed_broadcast({32, 16}, d);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 5));
    INFO(report(r));
    REQUIRE(r.ok);
    CHECK(r.mismatches.empty());
    CHECK(r.kpu_cycles > 0);
}

TEST_CASE("run_distributed: P6's add on the Combiner, its operands through the L1 vector buffer", "[cycle][dmm][run][vector]") {
    const auto [name, n] = GENERATE(std::make_pair(std::string("kpu_dmm_1x1.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_2x2.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_4x4.json"), Dim{64}),
                                    // Many tiles a node (#813): row 0's engine stores among its loads.
                                    std::make_pair(std::string("kpu_dmm_1x1_s1.json"), Dim{64}),
                                    std::make_pair(std::string("kpu_dmm_2x2.json"), Dim{64}),
                                    std::make_pair(std::string("kpu_dmm_4x4.json"), Dim{128}));
    CAPTURE(name, n);
    const DeviceSpecification d = deck(name);
    const dist::DistributedProgram p = dist::gen::generate_distributed_add({n, n, 16}, d);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 9));
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: P9's append, its window summed on the Combiner and merged in L2", "[cycle][dmm][run][vector]") {
    const std::string name = GENERATE(std::string("kpu_dmm_1x1.json"), std::string("kpu_dmm_2x2.json"),
                                      std::string("kpu_dmm_4x4.json"));
    CAPTURE(name);
    const DeviceSpecification d = deck(name);
    const dist::DistributedProgram p = dist::gen::generate_distributed_append({2, 3, 3, 16}, d);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 2));
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: P7's transpose, the BlockMover's on the way into L2", "[cycle][dmm][run][vector]") {
    const auto [name, n] = GENERATE(std::make_pair(std::string("kpu_dmm_1x1.json"), Dim{16}),
                                    std::make_pair(std::string("kpu_dmm_2x2.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_4x4.json"), Dim{64}));
    CAPTURE(name, n);
    const DeviceSpecification d = deck(name);
    const dist::DistributedProgram p = dist::gen::generate_distributed_transpose({n, n}, d);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 3));
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: P3's row reduction, each row summed on the Combiner and chained west", "[cycle][dmm][run][vector]") {
    const auto [name, n] = GENERATE(std::make_pair(std::string("kpu_dmm_1x1.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_2x2.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_4x4.json"), Dim{64}));
    CAPTURE(name, n);
    const DeviceSpecification d = deck(name);
    const dist::DistributedProgram p = dist::gen::generate_distributed_rowsum({n, n, 16}, d);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 8));
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: P2's box filter, its passes on the Combiner with their halos", "[cycle][dmm][run][vector]") {
    // On the 1x1 a pass has no halo; on the 2x2 each node's has one (east or west, north or south); on the
    // 4x4 an interior node's has both, the second on the vector buffer's third lane (the user's,
    // 2026-11-29). The vertical pass keeps a two-row line buffer of its centre's rows.
    const auto [name, n] = GENERATE(std::make_pair(std::string("kpu_dmm_1x1.json"), Dim{16}),
                                    std::make_pair(std::string("kpu_dmm_2x2.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_4x4.json"), Dim{64}));
    CAPTURE(name, n);
    const DeviceSpecification d = deck(name);
    const dist::DistributedProgram p = dist::gen::generate_distributed_box3x3({n, n}, d);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 4));
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: P4's gather and scatter, the indices read by the DMA engines", "[cycle][dmm][run][gather]") {
    // Each mesh row's DMA engine gathers G's rows from the table E by idx, the nodes add G + G on their
    // Combiners, and the engine scatters Z's rows into W by jdx (a permutation: out_rows == m).
    const auto [name, m] = GENERATE(std::make_pair(std::string("kpu_dmm_1x1.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_2x2.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_4x4.json"), Dim{64}));
    CAPTURE(name, m);
    const DeviceSpecification d = deck(name);
    const dist::DistributedProgram p = dist::gen::generate_distributed_gather({m, 16, 2 * m, m, 16}, d);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 3));
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: a gather of rows smaller than a burst is refused, naming it", "[cycle][dmm][run][gather]") {
    // Rows of 8 fp32 are 32 bytes: the DMA engine moves whole 64-byte bursts so far (plan Q3).
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const dist::DistributedProgram p = dist::gen::generate_distributed_gather({16, 8, 32, 16, 8}, d);
    CHECK_THAT(unsupported(p, d), ContainsSubstring("rows of 32 bytes at column byte 0 of E: the DMA engine moves rows "
                                                    "of whole 64-byte bursts on burst boundaries so far"));
}

TEST_CASE("run_distributed: P1's GEMM on every node's PE array gives L-B's C, word for word", "[cycle][dmm][run][gemm]") {
    // The last two hold a 2 x 2 block of C tiles a node: their drains read L2 while the Streamer does, which
    // with the read ports' turns shared made a Streamer row miss its read delay (#734, #735).
    const auto [name, n] = GENERATE(std::make_pair(std::string("kpu_dmm_1x1.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_2x2.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_4x4.json"), Dim{64}),
                                    std::make_pair(std::string("kpu_dmm_2x2.json"), Dim{64}),
                                    std::make_pair(std::string("kpu_dmm_4x4.json"), Dim{128}));
    CAPTURE(name, n);
    const DeviceSpecification d = deck(name);
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm({n, n, n, 16}, d);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 7));
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: #384's edge-tile shapes, any M, N and K, give L-B's C, word for word", "[cycle][dmm][run][gemm]") {
    // The kpugen RTL's matmul shapes (tests/unit/test_matmul.py): every dimension ends in a partial tile, and
    // (1, 11, 1) is one row by one reduction step. On the s1 node, a 1x1 mesh, as the RTL's one tile.
    const auto [m, n, k] = GENERATE(std::make_tuple(Dim{7}, Dim{9}, Dim{6}), std::make_tuple(Dim{9}, Dim{2}, Dim{13}),
                                    std::make_tuple(Dim{1}, Dim{11}, Dim{1}), std::make_tuple(Dim{9}, Dim{7}, Dim{10}));
    const Dim tile = GENERATE(Dim{2}, Dim{4});
    CAPTURE(m, n, k, tile);
    const DeviceSpecification d = deck("kpu_dmm_1x1_s1.json");
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm({m, n, k, tile}, d);
    REQUIRE(p.operand("C")->rows == m);
    REQUIRE(p.operand("C")->cols == n);
    REQUIRE(p.operand("A")->cols == k);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 7));
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: a ragged, non-square gemm over a 4x4 mesh gives L-B's C, word for word", "[cycle][dmm][run][gemm]") {
    // C's 4 x 4 tiles divide over the mesh; its last row and column of tiles, and A's last tile of K, are partial.
    const auto [m, n, k] = GENERATE(std::make_tuple(Dim{30}, Dim{29}, Dim{7}), std::make_tuple(Dim{25}, Dim{31}, Dim{13}));
    CAPTURE(m, n, k);
    const DeviceSpecification d = deck("kpu_dmm_4x4.json");
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm({m, n, k, 8}, d);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 7));
    INFO(report(r));
    REQUIRE(r.ok);
}

namespace {

// #384's value cases (the kpugen RTL's test_matmul.py): C checked twice, against an exact reference and across levels.
// L-B's C must equal C0 + A.B computed here in int64, from the inputs alone (C0 is C's input when C is accumulated
// into, else 0); then run_distributed checks the machine's every tile against L-B's. Checking L-B against the exact
// reference first matters: a stale accumulator L-B shared with L-CA would pass the second check alone.
std::string exact_c_mismatches(const dist::DistributedProgram& p, const TileProgram& in) {
    dist::DistributedBehavioral lb;
    lb.run(p, in);
    const auto& a = in.operand("A");
    const auto& b = in.operand("B");
    const auto& c = lb.result().operand("C");
    const bool accumulate = p.operand("C")->io == "inout";
    std::string bad;
    for (Dim i = 0; i < c.rows; ++i)
        for (Dim j = 0; j < c.cols; ++j) {
            std::int64_t want = accumulate ? static_cast<std::int64_t>(in.operand("C").value(i, j)) : 0;
            for (Dim k = 0; k < a.cols; ++k)
                want += static_cast<std::int64_t>(a.value(i, k)) * static_cast<std::int64_t>(b.value(k, j));
            const double got = c.value(i, j);
            if (got != static_cast<double>(want) && bad.size() < 400)
                bad += "C[" + std::to_string(i) + "," + std::to_string(j) + "] = " + std::to_string(got) + ", want " +
                       std::to_string(want) + "\n";
        }
    return bad;
}

// run_distributed preloads DRAM with the inputs only: an `out` C's image starts as zeros, so a store that added onto
// DRAM, instead of overwriting it, would still give A.B. These hooks fill every byte of C's output image with a
// nonzero pattern first, at the addresses run_distributed's own plan gives it (the same plan_distributed, from the
// same L-B order), on every DMA engine's channel, as the inputs are. `filled` reports that the bytes landed.
DistributedHooks garbage_in_out_c(const dist::DistributedProgram& p, const DeviceSpecification& d, const TileProgram& in,
                                  bool& filled) {
    const dist::MeshOperand& c = *p.operand("C");
    REQUIRE(c.io == "out");
    dist::DistributedBehavioral lb;
    lb.run(p, in);
    const DistributedLayout layout = plan_distributed(p, d, lb.executed()).layout;
    const std::uint64_t base = layout.out_base.at("C");
    const std::uint64_t bytes = std::uint64_t(c.tile_grid_rows()) * c.tile_grid_cols() * layout.stride.at("C");
    DistributedHooks h;
    h.before = [base, bytes, engines = d.dma.engines, &filled](DmmMachine& m) {
        std::vector<std::uint8_t> junk(bytes);
        for (std::size_t q = 0; q < junk.size(); ++q) junk[q] = static_cast<std::uint8_t>(0xA5 ^ (q * 37));
        for (std::uint32_t e = 0; e < engines; ++e) m.channel(e).preload(base, junk);
        filled = m.channel(0).peek(base, junk.size()) == junk;
    };
    return h;
}

}  // namespace

TEST_CASE("run_distributed: #384's extreme values, -128 x -128 summed over a long K, fill int32 without overflow",
          "[cycle][dmm][run][gemm][rtl]") {
    // K = 2048. A's even rows are -128 and its odd rows 127 (126 at k = 0); B's even columns are -128 and its odd
    // columns -127. So C holds the RTL's extreme, -128 x -128 summed: 2048 x 16384 = 2^25, which a 24-bit
    // accumulator cannot hold; and 127 x -127 summed, -33,032,065: every partial sum odd (the one even product
    // first, then odd ones 16 at a time), so past 2^24 an accumulator that rounds through fp32's 24-bit
    // significand gives another C. Without the 126, the partial sums are multiples of 16 and fp32 holds them.
    const DeviceSpecification d = deck("kpu_dmm_1x1_s1.json");
    const Dim m = 16, n = 16, k = 2048;
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm({m, n, k, 16}, d);
    TileProgram in = dist::distributed_inputs(p, 1);
    for (Dim i = 0; i < m; ++i)
        for (Dim kk = 0; kk < k; ++kk) in.operand("A").set_value(i, kk, i % 2 == 0 ? -128.0 : kk == 0 ? 126.0 : 127.0);
    for (Dim kk = 0; kk < k; ++kk)
        for (Dim j = 0; j < n; ++j) in.operand("B").set_value(kk, j, j % 2 == 0 ? -128.0 : -127.0);
    REQUIRE(in.operand("C").type == "int32");
    const std::string bad = exact_c_mismatches(p, in);
    INFO(bad);
    REQUIRE(bad.empty());
    const DistributedRun r = run_distributed(p, d, in);
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: #384's no stale accumulation, each C tile's first K step overwrites its accumulator",
          "[cycle][dmm][run][gemm][rtl]") {
    // Sixteen C tiles in 1 x 1 sub-blocks with single-buffered L2: every tile's chain opens in an L2 accumulator slot
    // the one before it drained. A first K step that added onto the slot, instead of overwriting it, would carry the
    // previous tile's sums into this one. C's output image in DRAM starts as garbage (garbage_in_out_c), which each
    // store must overwrite too. Each tile's values differ (A and B are the seeded pattern), so a carried sum shows.
    const DeviceSpecification d = deck("kpu_dmm_1x1_s1.json");
    dist::gen::DistributedGemm g{16, 16, 12, 4};
    g.sub_rows = g.sub_cols = 1;
    g.l2_buffers = 1;
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm(g, d);
    const TileProgram in = dist::distributed_inputs(p, 5);
    const std::string bad = exact_c_mismatches(p, in);
    INFO(bad);
    REQUIRE(bad.empty());
    bool filled = false;
    const DistributedHooks h = garbage_in_out_c(p, d, in, filled);
    const DistributedRun r = run_distributed(p, d, in, DmmOptions{}, 10'000'000'000, &h);
    INFO(report(r));
    REQUIRE(filled);
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: #384's execute semantics, a gemm overwrites C and an accumulating gemm adds onto it",
          "[cycle][dmm][run][gemm][rtl]") {
    // The RTL's COMPUTE and COMPUTE_ACCUMULATE: --init none gives C = A.B whatever C's DRAM held (garbage, an `out`
    // C's image filled by garbage_in_out_c); --init accumulate gives C += A.B, C (an `inout`) loaded from DRAM.
    const std::string init = GENERATE(std::string("none"), std::string("accumulate"));
    CAPTURE(init);
    const DeviceSpecification d = deck("kpu_dmm_1x1_s1.json");
    dist::gen::DistributedGemm g{8, 8, 8, 4};
    g.init = init;
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm(g, d);
    REQUIRE(p.operand("C")->io == (init == "accumulate" ? "inout" : "out"));
    TileProgram in = dist::distributed_inputs(p, 3);
    if (init == "accumulate")   // C0, nonzero: what C += A.B adds onto
        for (Dim i = 0; i < 8; ++i)
            for (Dim j = 0; j < 8; ++j) in.operand("C").set_value(i, j, 100.0 * static_cast<double>(i + 1) - static_cast<double>(j));
    const std::string bad = exact_c_mismatches(p, in);
    INFO(bad);
    REQUIRE(bad.empty());
    bool filled = init == "accumulate";
    DistributedHooks h;
    if (init == "none") h = garbage_in_out_c(p, d, in, filled);
    const DistributedRun r = run_distributed(p, d, in, DmmOptions{}, 10'000'000'000, &h);
    INFO(report(r));
    REQUIRE(filled);
    REQUIRE(r.ok);
}

namespace {

// X (one 16 x 16 int32 tile, 1 KiB) from DRAM to L3, into L2, back to L3 as a drain, out of the north
// edge port and stored as Z.
const char* kRoundTrip = R"(csp 2
program roundtrip machine mesh(1x1) {
  tensor X[16,16] int32 tile 16x16 in;
  tensor Z[16,16] int32 tile 16x16 out;

  channel in0 : dma[0, 0] -> l3[0] slots 0;
  channel fa0 : bm.a[0] -> l2[0] slots 0;
  channel dc0 : bm.c[0] -> l3[0] slots 4;
  channel st0 : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    store X[0,0] via st0;
  }

  process bm.a[0] {
    feed X[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa0;
  }

  process bm.c[0] {
    drain X[0,0] from l2[0]:0 to l3[0]:4 reads 1 via dc0;
  }

  process bm.N[0] {
    push X[0,0] from l3[0]:4 to dma[0, 0] via st0;
  }
}
)";

}  // namespace

TEST_CASE("run_distributed: a round trip through L2 and back out to DRAM, every residency freed", "[cycle][dmm][run]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(kRoundTrip);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 3));
    INFO(report(r));
    REQUIRE(r.ok);
}

namespace {

// On the 2x2: engine 0 loads X into node 0, which pushes it east to node 1, which stores it out of its
// north edge. bm.N[1]'s process comes before dma[0, 0]'s: the engine's node is its Load's whatever the
// processes' order.
const char* kAcross = R"(csp 2
program across machine mesh(2x2) {
  tensor X[16,16] int32 tile 16x16 in;

  channel in0 : dma[0, 0] -> l3[0] slots 0;
  channel e01 : bm.E[0] -> l3[1] slots 0;
  channel st1 : bm.N[1] -> dma[0, 0] credits 2;

  process bm.N[1] {
    push X[0,0] from l3[1]:0 to dma[0, 0] via st1;
  }

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    store X[0,0] via st1;
  }

  process bm.E[0] {
    push X[0,0] from l3[0]:0 to l3[1]:0 reads 1 via e01;
  }
}
)";

// Two send movers into one engine, each its own channel.
const char* kTwoInto = R"(csp 2
program two_into machine mesh(1x1) {
  tensor X[16,16] int32 tile 16x16 in;
  tensor Y[16,16] int32 tile 16x16 in;

  channel in0 : dma[0, 0] -> l3[0] slots 0, 1;
  channel stn : bm.N[0] -> dma[0, 0] credits 2;
  channel stw : bm.W[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    load Y[0,0] to l3[0]:1 reads 1 via in0;
    store Y[0,0] via stw;
    store X[0,0] via stn;
  }

  process bm.N[0] {
    push X[0,0] from l3[0]:0 to dma[0, 0] via stn;
  }

  process bm.W[0] {
    push Y[0,0] from l3[0]:1 to dma[0, 0] via stw;
  }
}
)";

}  // namespace

TEST_CASE("run_distributed: an engine stores from two channels, each tile to its own Store", "[cycle][dmm][run]") {
    // bm.N pushes X and bm.W pushes Y into dma[0, 0], which stores Y first: the engine's port gives each
    // sender's beats to that sender's next Store, however they interleave on the ring.
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const dist::DistributedProgram two = dist::lang::parse_distributed(kTwoInto);
    const DistributedRun r = run_distributed(two, d, dist::distributed_inputs(two, 1));
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: an engine's node is its Loads', whatever order the processes come in", "[cycle][dmm][run]") {
    const DeviceSpecification d = deck("kpu_dmm_2x2.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(kAcross);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 2));
    INFO(report(r));
    REQUIRE(r.ok);
}

namespace {

// The common frame of three 1x1 GEMM programs: X (int8) in DRAM, fed into L2 slots 0 and 1, a gemm into
// slot 2, its C drained into L3 slot 4, pushed north and stored. `extra` adds to the compute tile's and
// the drain's processes; `x_reads`, `l2_1_reads`, `drain_slots` vary the residencies.
std::string gemm_frame(const std::string& compute, const std::string& drains, const std::string& tensors,
                       int x_reads, int l2_1_reads, const std::string& drain_slots, const std::string& cc_slots) {
    return "csp 2\nprogram g machine mesh(1x1) {\n"
           "  tensor X[16,16] int8 tile 16x16 in;\n  tensor C[16,16] int32 tile 16x16 out;\n" + tensors +
           "  channel in0 : dma[0, 0] -> l3[0] slots 0;\n"
           "  channel fa0 : bm.a[0] -> l2[0] slots 0;\n"
           "  channel fb0 : bm.b[0] -> l2[0] slots 1;\n"
           "  channel cc0 : cf[0] -> l2[0] slots " + cc_slots + ";\n"
           "  channel dc0 : bm.c[0] -> l3[0] slots " + drain_slots + ";\n"
           "  channel st0 : bm.N[0] -> dma[0, 0] credits 2;\n"
           "  process dma[0, 0] {\n    load X[0,0] to l3[0]:0 reads " + std::to_string(x_reads) + " via in0;\n"
           "    store C[0,0] via st0;\n  }\n"
           "  process bm.a[0] {\n    feed X[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa0;\n  }\n"
           "  process bm.b[0] {\n    feed X[0,0] from l3[0]:0 to l2[0]:1 reads " + std::to_string(l2_1_reads) + " via fb0;\n  }\n"
           "  process cf[0] {\n" + compute + "  }\n"
           "  process bm.c[0] {\n" + drains + "  }\n"
           "  process bm.N[0] {\n    push C[0,0] from l3[0]:4 to dma[0, 0] via st0;\n  }\n}\n";
}

}  // namespace

TEST_CASE("run_distributed: gemm(X, X) reads one copy of X by rows and the other by columns", "[cycle][dmm][run][gemm]") {
    // X fed twice, into slots 0 and 1: X * X, not X^T * X. The orientation is the residency's.
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(
        gemm_frame("    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc0;\n",
                   "    drain C[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc0;\n", "", 2, 1, "4", "2"));
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 4));
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: what the PE array cannot read, and a B drained by its columns, are refused",
          "[cycle][dmm][run][gemm]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    // A gemm reading a gemm's result (int32): the array's operands are int8.
    const dist::DistributedProgram chained = dist::lang::parse_distributed(gemm_frame(
        "    call gemm(l2[0]:0, l2[0]:1) to D[0,0] at l2[0]:3 reads 1 via cc0;\n"
        "    call gemm(l2[0]:3, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc0;\n",
        "    drain C[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc0;\n", "  tensor D[16,16] int32 tile 16x16 temp;\n", 2, 2,
        "4", "2, 3"));
    // L-B refuses it first (its inputs do not share a number system); the planner refuses it on its own,
    // in the program's order, for when the array takes more number systems.
    CHECK_THROWS(run_distributed(chained, d, dist::distributed_inputs(chained, 1)));
    std::vector<std::size_t> in_order(chained.actions.size());
    for (std::size_t i = 0; i < in_order.size(); ++i) in_order[i] = i;
    CHECK_THROWS_WITH(plan_distributed(chained, d, in_order), ContainsSubstring("a gemm's result"));
    // X read as B and then drained: its L2 lanes are columns, and the writeback would scramble it.
    const dist::DistributedProgram drained = dist::lang::parse_distributed(gemm_frame(
        "    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc0;\n",
        "    drain C[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc0;\n    drain X[0,0] from l2[0]:1 to l3[0]:5 reads 0 via dc0;\n",
        "", 2, 2, "4, 5", "2"));
    CHECK_THROWS_WITH(run_distributed(drained, d, dist::distributed_inputs(drained, 1)),
                      ContainsSubstring("a gemm's B by its columns"));
}

namespace {

// A 16 x 64 A and a 64 x 16 B: one call, K = 64. B's 16 column lanes of 64 bytes fit an L2 slot.
const char* kLongK = R"(csp 2
program longk machine mesh(1x1) {
  tensor A[16,64] int8 tile 16x64 in;
  tensor B[64,16] int8 tile 64x16 in;
  tensor C[16,16] int32 tile 16x16 out;

  channel in0 : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa0 : bm.a[0] -> l2[0] slots 0;
  channel fb0 : bm.b[0] -> l2[0] slots 1;
  channel cc0 : cf[0] -> l2[0] slots 2;
  channel dc0 : bm.c[0] -> l3[0] slots 4;
  channel st0 : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via in0;
    load B[0,0] to l3[0]:1 reads 1 via in0;
    store C[0,0] via st0;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa0;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb0;
  }
  process cf[0] {
    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc0;
  }
  process bm.c[0] {
    drain C[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc0;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:4 to dma[0, 0] via st0;
  }
}
)";

// X fed into slot 1 and drained back to L3 before the gemm reads it as B: bm.c's process comes before
// cf's, and bm.a's (A, the gemm's other operand) last, so L-B runs the drain first.
const char* kDrainFirst = R"(csp 2
program drainfirst machine mesh(1x1) {
  tensor X[16,16] int8 tile 16x16 in;
  tensor C[16,16] int32 tile 16x16 out;

  channel in0 : dma[0, 0] -> l3[0] slots 0;
  channel fa0 : bm.a[0] -> l2[0] slots 0;
  channel fb0 : bm.b[0] -> l2[0] slots 1;
  channel cc0 : cf[0] -> l2[0] slots 2;
  channel dc0 : bm.c[0] -> l3[0] slots 4, 5;
  channel st0 : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 2 via in0;
    store C[0,0] via st0;
  }
  process bm.b[0] {
    feed X[0,0] from l3[0]:0 to l2[0]:1 reads 2 via fb0;
  }
  process bm.c[0] {
    drain X[0,0] from l2[0]:1 to l3[0]:5 reads 0 via dc0;
    drain C[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc0;
  }
  process cf[0] {
    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc0;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:4 to dma[0, 0] via st0;
  }
  process bm.a[0] {
    feed X[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa0;
  }
}
)";

}  // namespace

TEST_CASE("run_distributed: a long-K gemm whose B fits by its columns runs", "[cycle][dmm][run][gemm]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(kLongK);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 6));
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: a drain of a B is refused whichever runs first", "[cycle][dmm][run][gemm]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(kDrainFirst);
    CHECK_THROWS_WITH(run_distributed(p, d, dist::distributed_inputs(p, 1)), ContainsSubstring("a gemm's B by its columns"));
}

namespace {

// X stored twice through dma[0, 0], by bm.N and by bm.W: one tile, two senders.
const char* kStoredTwice = R"(csp 2
program twice machine mesh(1x1) {
  tensor X[16,16] int32 tile 16x16 inout;

  channel in0 : dma[0, 0] -> l3[0] slots 0;
  channel stn : bm.N[0] -> dma[0, 0] credits 2;
  channel stw : bm.W[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 2 via in0;
    store X[0,0] via stn;
    store X[0,0] via stw;
  }

  process bm.N[0] {
    push X[0,0] from l3[0]:0 to dma[0, 0] via stn;
  }

  process bm.W[0] {
    push X[0,0] from l3[0]:0 to dma[0, 0] via stw;
  }
}
)";

// A transpose reads X's residency by its columns; a sum then accumulates into that same slot.
// Y = sum(X), then add(X, X) merged into it: Y = X + (X + X), the add of a tile with itself under a merge.
const char* kAddSelfAcc = R"(csp 2
program addself machine mesh(1x1) {
  tensor X[16,16] int32 tile 16x16 in;
  tensor Y[16,16] int32 tile 16x16 out;

  channel in0 : dma[0, 0] -> l3[0] slots 0;
  channel fa0 : bm.a[0] -> l2[0] slots 0;
  channel cc0 : cf[0] -> l2[0] slots 1;
  channel dc0 : bm.c[0] -> l3[0] slots 4;
  channel st0 : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    store Y[0,0] via st0;
  }
  process bm.a[0] {
    feed X[0,0] from l3[0]:0 to l2[0]:0 reads 3 via fa0;
  }
  process cf[0] {
    call sum(l2[0]:0) to Y[0,0] at l2[0]:1 merges 1 reads 1 via cc0;
    call add(l2[0]:0, l2[0]:0) acc l2[0]:1;
  }
  process bm.c[0] {
    drain Y[0,0] from l2[0]:1 to l3[0]:4 reads 1 via dc0;
  }
  process bm.N[0] {
    push Y[0,0] from l3[0]:4 to dma[0, 0] via st0;
  }
}
)";

// dma[0, 0] gathers G from the inout table E, and dma[0, 1] scatters G back into E: two channels.
const char* kGatherScatterTwoEngines = R"(csp 2
program twoeng machine mesh(2x2) {
  tensor E[32,16] int32 tile 16x16 inout;
  vector idx[16] int32 tile 16 in;
  vector jdx[16] int32 tile 16 in;
  tensor G[16,16] int32 tile 16x16 temp;

  channel in0 : dma[0, 0] -> l3[0] slots 0;
  channel st1 : bm.N[0] -> dma[0, 1] credits 2;

  process dma[0, 0] {
    load G[0,0] gather E by idx to l3[0]:0 reads 1 via in0;
  }
  process dma[0, 1] {
    store G[0,0] scatter E by jdx via st1;
  }
  process bm.N[0] {
    push G[0,0] from l3[0]:0 to dma[0, 1] via st1;
  }
}
)";

// dma[0, 0] and dma[0, 1] both scatter into the out table W.
const char* kTwoEnginesScatter = R"(csp 2
program twoscatter machine mesh(2x2) {
  tensor X[32,16] int32 tile 16x16 in;
  vector jdx[32] int32 tile 16 in;
  tensor W[32,16] int32 tile 16x16 out;

  channel in0 : dma[0, 0] -> l3[0] slots 0, 1;
  channel st0 : bm.N[0] -> dma[0, 0] credits 2;
  channel st1 : bm.W[0] -> dma[0, 1] credits 2;

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    load X[1,0] to l3[0]:1 reads 1 via in0;
    store X[0,0] scatter W by jdx via st0;
  }
  process dma[0, 1] {
    store X[1,0] scatter W by jdx via st1;
  }
  process bm.N[0] {
    push X[0,0] from l3[0]:0 to dma[0, 0] via st0;
  }
  process bm.W[0] {
    push X[1,0] from l3[0]:1 to dma[0, 1] via st1;
  }
}
)";

const char* kAccIntoColumns = R"(csp 2
program acccols machine mesh(1x1) {
  tensor X[16,16] int32 tile 16x16 in;
  tensor W[16,16] int32 tile 16x16 in;
  tensor Y[16,16] int32 tile 16x16 out;

  channel in0 : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa0 : bm.a[0] -> l2[0] slots 0;
  channel fb0 : bm.b[0] -> l2[0] slots 2;
  channel cc0 : cf[0] -> l2[0] slots 1;
  channel dc0 : bm.c[0] -> l3[0] slots 4;
  channel st0 : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    load W[0,0] to l3[0]:1 reads 1 via in0;
    store Y[0,0] via st0;
  }
  process bm.a[0] {
    feed X[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa0;
  }
  process bm.b[0] {
    feed W[0,0] from l3[0]:1 to l2[0]:2 reads 1 via fb0;
  }
  process cf[0] {
    call transpose(l2[0]:0) to Y[0,0] at l2[0]:1 reads 1 via cc0;
    call sum(l2[0]:2) acc l2[0]:0;
  }
  process bm.c[0] {
    drain Y[0,0] from l2[0]:1 to l3[0]:4 reads 1 via dc0;
  }
  process bm.N[0] {
    push Y[0,0] from l3[0]:4 to dma[0, 0] via st0;
  }
}
)";

// Two senders store through dma[0, 0], and a Load comes between their Stores.
const char* kLoadBetweenStores = R"(csp 2
program between machine mesh(1x1) {
  tensor X[16,16] int32 tile 16x16 inout;
  tensor Z[16,16] int32 tile 16x16 inout;
  tensor W[16,16] int32 tile 16x16 inout;

  channel in0 : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel stn : bm.N[0] -> dma[0, 0] credits 2;
  channel stw : bm.W[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    load Z[0,0] to l3[0]:1 reads 1 via in0;
    store X[0,0] via stn;
    load W[0,0] to l3[0]:2 reads 1 via in0;
    store Z[0,0] via stw;
    store W[0,0] via stn;
  }

  process bm.N[0] {
    push X[0,0] from l3[0]:0 to dma[0, 0] via stn;
    push W[0,0] from l3[0]:2 to dma[0, 0] via stn;
  }

  process bm.W[0] {
    push Z[0,0] from l3[0]:1 to dma[0, 0] via stw;
  }
}
)";

// Y's first tile is loaded into l3[0]:1 and pushed back to the engine; the second is loaded into the
// same slot, so its Load waits for a credit the Push gives only once the Store behind that Load starts.
const char* kReloadPushedSlot = R"(csp 2
program reload machine mesh(1x1) {
  tensor Y[32,16] int32 tile 16x16 inout;

  channel in0 : dma[0, 0] -> l3[0] slots 1;
  channel stn : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load Y[0,0] to l3[0]:1 reads 1 via in0;
    load Y[1,0] to l3[0]:1 reads 1 via in0;
    store Y[0,0] via stn;
    store Y[1,0] via stn;
  }

  process bm.N[0] {
    push Y[0,0] from l3[0]:1 to dma[0, 0] via stn;
    push Y[1,0] from l3[0]:1 to dma[0, 0] via stn;
  }
}
)";

std::vector<std::size_t> in_order(const dist::DistributedProgram& p) {
    std::vector<std::size_t> v(p.actions.size());
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = i;
    return v;
}

}  // namespace

std::string l1_sample(const char* f) {
    std::ifstream in(std::string(KPU_SOURCE_DIR) + "/tests/program/csp/distributed/" + f);
    REQUIRE(in.good());
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// `text` with `what` replaced by `with`, once.
std::string replaced(std::string text, const std::string& what, const std::string& with) {
    const auto at = text.find(what);
    REQUIRE(at != std::string::npos);
    return text.replace(at, what.size(), with);
}

// l1_gemm_collect.dcsp written as one call into L2 with its epilogue: the program M7a's lowering makes of it.
std::string as_one_call(const std::string& text, const std::string& stages, const std::string& reads) {
    std::string t = replaced(text, "channel cc : cmb[0] -> l2[0] slots 2;", "channel cc : cf[0] -> l2[0] slots 2;");
    t = replaced(t, "call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l1[0].north reads 1;",
                 "call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads " + reads + " via cc" + stages + ";");
    return replaced(t, "  process cmb[0] {\n    collect C[0,0] from l1[0].north to l2[0]:2 reads " + reads + " via cc" + stages +
                           ";\n  }\n",
                    "");
}

TEST_CASE("run_distributed: a gemm into north and its collect run as one command, as L-B computes them (#962, M7a)",
          "[cycle][dmm][run][l1]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const std::string relu = l1_sample("l1_gemm_collect.dcsp");
    const std::string direct = replaced(relu, " via cc then relu;", " via cc;");
    // Its L2 residency held to the end (reads 0) after its drain: the slot still holds it when the run ends.
    const std::string held = replaced(relu, "to l2[0]:2 reads 1 via cc then relu;", "to l2[0]:2 reads 0 via cc then relu;");
    for (const auto& [text, stages, reads] : {std::make_tuple(relu, std::string(" then relu"), std::string("1")),
                                              std::make_tuple(direct, std::string(), std::string("1")),
                                              std::make_tuple(held, std::string(" then relu"), std::string("0"))}) {
        INFO(stages << " reads " << reads);
        const dist::DistributedProgram p = dist::lang::parse_distributed(text);
        REQUIRE(unsupported(p, d).empty());
        const auto inputs = dist::distributed_inputs(p, 7);
        const DistributedRun r = run_distributed(p, d, inputs);
        INFO(report(r));
        REQUIRE(r.ok);
        CHECK(r.mismatches.empty());   // every L3 and L2 slot, and the stored C, word for word L-B's
        // The machine runs the program as the one call it lowers to: its commands, and so its time, are that call's.
        const dist::DistributedProgram one = dist::lang::parse_distributed(as_one_call(text, stages, reads));
        const DistributedRun o = run_distributed(one, d, inputs);
        INFO(report(o));
        REQUIRE(o.ok);
        CHECK(r.kpu_cycles == o.kpu_cycles);
        CHECK(r.time == o.time);
        // The plan keeps the program's action indices: the collect's is in no process and no command.
        dist::DistributedBehavioral lb;
        lb.run(p, inputs);
        const DistributedPlan plan = plan_distributed(p, d, lb.executed());
        CHECK(plan.program.nodes.at(0).commands.size() == 1);
        CHECK(plan.program.nodes.at(0).commands[0].result->epilogue.relu == !stages.empty());
        CHECK(lb.slot(dist::SlotRef{dist::SlotRef::Pool::L2, 0, 2}).has_value() == (reads == "0"));
    }
}

TEST_CASE("run_distributed: a stream held to the end is the lane's vector, read through the backdoor (#962, M6)",
          "[cycle][dmm][run][l1]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const std::string text = l1_sample("l1_stream_held.dcsp");
    const dist::DistributedProgram p = dist::lang::parse_distributed(text);
    REQUIRE(unsupported(p, d).empty());
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 4));
    INFO(report(r));
    REQUIRE(r.ok);
    CHECK(r.mismatches.empty());
    // Every lane a stream holds, at L-B and in the machine, and only those: two of A's rows and one of B's columns.
    CHECK(r.backdoor == std::vector<std::string>{
                            "L-B: read l1[0].a:5: A[0,0] row 3", "L-CA: read l1[0].a:5: 16 elements",
                            "L-B: read l1[0].a:6: A[0,0] row 9", "L-CA: read l1[0].a:6: 16 elements",
                            "L-B: read l1[0].b:2: B[0,0] col 4", "L-CA: read l1[0].b:2: 16 elements"});
}

TEST_CASE("run_distributed: a stream L-CA cannot lay out is refused by name (#962)", "[cycle][dmm][run][l1]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const std::string text = l1_sample("l1_stream_held.dcsp");
    // B[0,0] streamed by a row as well as by a column: one residency is laid out one way.
    const std::string both = replaced(text, "    stream B[0,0] col 4 from l2[0]:1 to l1[0].b:2 reads 0;\n",
                                      "    stream B[0,0] col 4 from l2[0]:1 to l1[0].b:2 reads 0;\n"
                                      "    stream B[0,0] row 1 from l2[0]:1 to l1[0].a:7 reads 0;\n");
    const std::string fed = replaced(both, "feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;",
                                     "feed B[0,0] from l3[0]:1 to l2[0]:1 reads 2 via fb;");
    const dist::DistributedProgram p = dist::lang::parse_distributed(fed);
    dist::DistributedBehavioral lb;
    lb.run(p, dist::distributed_inputs(p, 4));
    CHECK_THROWS_WITH(plan_distributed(p, d, lb.executed()),
                      ContainsSubstring("l2[0]:1 is streamed by its rows and read by its columns too: one residency is "
                                        "laid out one way"));
    // An int32 tile in a lane of the array's int8 operands.
    std::string wide = replaced(text, "tensor A[16,16] int8 tile 16x16 in;", "tensor A[16,16] int32 tile 16x16 in;");
    const dist::DistributedProgram q = dist::lang::parse_distributed(wide);
    dist::DistributedBehavioral lq;
    lq.run(q, dist::distributed_inputs(q, 4));
    CHECK_THROWS_WITH(plan_distributed(q, d, lq.executed()),
                      ContainsSubstring("a stream of A[0,0] (int32): the Streamer's lanes carry the array's 1-byte operands"));
}

TEST_CASE("run_distributed: a command that loads a lane a stream holds to the end is refused by name (#962)",
          "[cycle][dmm][run][l1]") {
    // A[0,0]'s row 3 held in A lane 5, then a gemm whose 16 A lanes include it: the machine would fault, the lane
    // holding its vector without a credit, so the plan refuses it (CodeRabbit's local review of step 6a).
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    std::string text = l1_sample("l1_gemm_collect.dcsp");
    text = replaced(text, "feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;", "feed A[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa;");
    text = replaced(text, "  process cf[0] {\n",
                    "  process str[0] {\n    stream A[0,0] row 3 from l2[0]:0 to l1[0].a:5 reads 0;\n  }\n  process cf[0] {\n");
    const dist::DistributedProgram p = dist::lang::parse_distributed(text);
    REQUIRE(unsupported(p, d).empty());
    dist::DistributedBehavioral lb;
    const auto inputs = dist::distributed_inputs(p, 4);
    lb.run(p, inputs);
    // L-B's order, the stream before the gemm (the plan's commands are in it).
    std::vector<std::size_t> order = lb.executed();
    const auto is = [&](std::size_t ai, dist::MeshAction::Kind k) { return p.actions[ai].kind == k; };
    const auto stream = std::find_if(order.begin(), order.end(), [&](std::size_t ai) { return is(ai, dist::MeshAction::Kind::Stream); });
    const auto gemm = std::find_if(order.begin(), order.end(), [&](std::size_t ai) { return is(ai, dist::MeshAction::Kind::Call); });
    REQUIRE((stream != order.end() && gemm != order.end()));
    if (gemm < stream) std::rotate(gemm, stream, stream + 1);   // the stream first: a valid order too (no data between)
    CHECK_THROWS_WITH(plan_distributed(p, d, order),
                      ContainsSubstring("a command after the stream at line 29 loads l1[0].a:5, which the stream holds to "
                                        "the end (reads 0): a held lane takes no other vector"));
    // A second stream into the held lane: refused, naming both streams.
    {
        const std::string twice = replaced(replaced(text, "feed A[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa;",
                                                    "feed A[0,0] from l3[0]:0 to l2[0]:0 reads 3 via fa;"),
                                           "    stream A[0,0] row 3 from l2[0]:0 to l1[0].a:5 reads 0;\n",
                                           "    stream A[0,0] row 3 from l2[0]:0 to l1[0].a:5 reads 0;\n"
                                           "    stream A[0,0] row 4 from l2[0]:0 to l1[0].a:5 reads 0;\n");
        const dist::DistributedProgram t2 = dist::lang::parse_distributed(twice);
        std::vector<std::size_t> all;   // the actions in their processes' order: a valid sequential order here
        for (const auto& pr : t2.processes)
            for (std::size_t ai : pr.actions) all.push_back(ai);
        CHECK_THROWS_WITH(plan_distributed(t2, d, all),
                          ContainsSubstring("the stream at line 30 into l1[0].a:5, which the stream at line 29 holds to "
                                            "the end (reads 0)"));
    }
    // A vector op after it: its rows go into the L1 vector buffer, not the array's lanes, so it plans (CodeRabbit on
    // #970).
    {
        const std::string vec = R"(csp 2
program held_then_add machine mesh(1x1) {
  tensor A[16,16] int8 tile 16x16 in;
  tensor X[16,16] int32 tile 16x16 in;
  tensor Y[16,16] int32 tile 16x16 out;
  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fx : bm.b[0] -> l2[0] slots 1;
  channel cy : cf[0] -> l2[0] slots 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load X[0,0] to l3[0]:1 reads 1 via ld;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;
  }
  process bm.b[0] {
    feed X[0,0] from l3[0]:1 to l2[0]:1 reads 2 via fx;
  }
  process str[0] {
    stream A[0,0] row 3 from l2[0]:0 to l1[0].a:5 reads 0;
  }
  process cf[0] {
    call add(l2[0]:1, l2[0]:1) to Y[0,0] at l2[0]:2 reads 0 via cy;
  }
}
)";
        INFO(vec);
        const dist::DistributedProgram v = dist::lang::parse_distributed(vec);
        REQUIRE(unsupported(v, d).empty());
        std::vector<std::size_t> all;
        for (const auto& pr : v.processes)
            for (std::size_t ai : pr.actions) all.push_back(ai);
        std::stable_partition(all.begin(), all.end(), [&](std::size_t ai) {   // the stream before the add
            return v.actions[ai].kind != dist::MeshAction::Kind::Call;
        });
        CHECK_NOTHROW(plan_distributed(v, d, all));
    }
    // Into a lane past the gemm's 16: planned.
    const dist::DistributedProgram q = dist::lang::parse_distributed(replaced(text, "to l1[0].a:5 reads 0;", "to l1[0].a:20 reads 0;"));
    dist::DistributedBehavioral lq;
    lq.run(q, dist::distributed_inputs(q, 4));
    CHECK_NOTHROW(plan_distributed(q, d, lq.executed()));
}

TEST_CASE("run_distributed: streams, a pass through the array and its collect from east, as L-B computes them (#962, M6)",
          "[cycle][dmm][run][l1]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const std::string direct = l1_sample("l1_stream_pass_collect.dcsp");
    const std::string relu = replaced(direct, "to l2[0]:1 reads 1 via cy;", "to l2[0]:1 reads 1 via cy then relu;");
    for (const auto& [text, stages] : {std::make_pair(direct, false), std::make_pair(relu, true)}) {
        INFO("relu " << stages);
        const dist::DistributedProgram p = dist::lang::parse_distributed(text);
        REQUIRE(unsupported(p, d).empty());
        const auto inputs = dist::distributed_inputs(p, 6);
        const DistributedRun r = run_distributed(p, d, inputs);
        INFO(report(r));
        REQUIRE(r.ok);
        CHECK(r.mismatches.empty());   // Y in L2, L3 and DRAM: A's rows 3 and 9, word for word L-B's (ReLU'd)
        CHECK(r.backdoor.empty());     // no lane is held at the end: the pass streamed them
        // Two stream commands and the pass, which starts lanes 5 and 6 and writes Y's two rows.
        dist::DistributedBehavioral lb;
        lb.run(p, inputs);
        const DistributedPlan plan = plan_distributed(p, d, lb.executed());
        const auto& cmds = plan.program.nodes.at(0).commands;
        REQUIRE(cmds.size() == 3);
        CHECK(cmds[0].stream);
        CHECK(cmds[1].stream);
        REQUIRE(cmds[2].pass);
        CHECK(cmds[2].pass->first == 5);
        CHECK(cmds[2].pass->lanes == 2);
        CHECK(cmds[2].k == 16);
        CHECK(cmds[2].result->epilogue.relu == stages);
        // Y's values: A[0,0]'s rows 3 and 9, as the program says (and, with ReLU, none negative).
        const auto a = inputs.operand("A").values;
        const auto y = lb.values().dram().operand("Y").values;
        REQUIRE(y.size() == 32);
        // (an int8 tile's values are its words, the floats' bits, the element in the low byte)
        const auto word = [](float f) { return static_cast<int>(static_cast<std::int8_t>(std::bit_cast<std::uint32_t>(f) & 0xFF)); };
        const auto want = [&](std::size_t i) { return stages ? std::max(0, word(a[i])) : word(a[i]); };
        bool negative = false;
        for (std::size_t k = 0; k < 16; ++k) {
            negative = negative || word(a[3 * 16 + k]) < 0;
            CHECK(word(y[k]) == want(3 * 16 + k));
            CHECK(word(y[16 + k]) == want(9 * 16 + k));
        }
        CHECK(negative);   // the inputs exercise ReLU
    }
}

TEST_CASE("run_distributed: one lane streamed, passed and streamed again, as L-B computes it (#962)", "[cycle][dmm][run][l1]") {
    // A[0,0]'s rows 3 and 9 both through A lane 5: the second stream waits for the first pass to start the lane.
    // The Streamer's validate and the plan's held-lane check let a lane a pass started take a stream again
    // (CodeRabbit on #970: a second stream into a lane still held waits forever, and is refused).
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    std::string t = l1_sample("l1_stream_pass_collect.dcsp");
    for (const auto& [from, to] : std::vector<std::pair<std::string, std::string>>{
             {"tensor Y[2,16] int8 tile 2x16 out;", "tensor Y[2,16] int8 tile 1x16 out;"},
             {"to l1[0].a:6 reads 1;", "to l1[0].a:5 reads 1;"},
             {"    call pass(l1[0].a:5..7) to Y[0,0] at l1[0].east reads 1;\n",
              "    call pass(l1[0].a:5) to Y[0,0] at l1[0].east reads 1;\n    call pass(l1[0].a:5) to Y[1,0] at l1[0].east reads 1;\n"},
             {"    collect Y[0,0] from l1[0].east to l2[0]:1 reads 1 via cy;\n",
              "    collect Y[0,0] from l1[0].east to l2[0]:1 reads 1 via cy;\n    collect Y[1,0] from l1[0].east to l2[0]:1 reads 1 via cy;\n"},
             {"    drain Y[0,0] from l2[0]:1 to l3[0]:2 reads 1 via dc;\n",
              "    drain Y[0,0] from l2[0]:1 to l3[0]:2 reads 1 via dc;\n    drain Y[1,0] from l2[0]:1 to l3[0]:2 reads 1 via dc;\n"},
             {"    push Y[0,0] from l3[0]:2 to dma[0, 0] via st;\n",
              "    push Y[0,0] from l3[0]:2 to dma[0, 0] via st;\n    push Y[1,0] from l3[0]:2 to dma[0, 0] via st;\n"},
             {"    store Y[0,0] via st;\n", "    store Y[0,0] via st;\n    store Y[1,0] via st;\n"}})
        t = replaced(t, from, to);
    const dist::DistributedProgram p = dist::lang::parse_distributed(t);
    REQUIRE(unsupported(p, d).empty());
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 7));
    INFO(report(r));
    REQUIRE(r.ok);
    CHECK(r.mismatches.empty());
}

TEST_CASE("run_distributed: a pass frees the lanes it starts, and a gemm before it may not load them (#962)",
          "[cycle][dmm][run][l1]") {
    // l1_stream_pass_collect with a gemm of A by B: in the order stream, stream, pass, gemm the gemm's 16 A lanes are
    // free again, so it plans; with the gemm between the streams and the pass, lane 5 still holds A's row 3.
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    std::string text = l1_sample("l1_stream_pass_collect.dcsp");
    text = replaced(text, "  tensor Y[2,16] int8 tile 2x16 out;\n",
                    "  tensor Y[2,16] int8 tile 2x16 out;\n  tensor B[16,16] int8 tile 16x16 in;\n  tensor C[16,16] int32 tile 16x16 out;\n");
    text = replaced(text, "  channel ld : dma[0, 0] -> l3[0] slots 1;", "  channel ld : dma[0, 0] -> l3[0] slots 1, 3;\n  channel fb : bm.b[0] -> l2[0] slots 2;\n  channel cc : cmb[0] -> l2[0] slots 3;");
    text = replaced(text, "    load A[0,0] to l3[0]:1 reads 1 via ld;\n", "    load A[0,0] to l3[0]:1 reads 1 via ld;\n    load B[0,0] to l3[0]:3 reads 1 via ld;\n");
    text = replaced(text, "feed A[0,0] from l3[0]:1 to l2[0]:0 reads 2 via fa;", "feed A[0,0] from l3[0]:1 to l2[0]:0 reads 3 via fa;");
    text = replaced(text, "  process str[0] {", "  process bm.b[0] {\n    feed B[0,0] from l3[0]:3 to l2[0]:2 reads 1 via fb;\n  }\n  process str[0] {");
    text = replaced(text, "    call pass(l1[0].a:5..7) to Y[0,0] at l1[0].east reads 1;\n",
                    "    call pass(l1[0].a:5..7) to Y[0,0] at l1[0].east reads 1;\n"
                    "    call gemm(l2[0]:0, l2[0]:2) to C[0,0] at l1[0].north reads 1;\n");
    text = replaced(text, "    collect Y[0,0] from l1[0].east to l2[0]:1 reads 1 via cy;\n",
                    "    collect Y[0,0] from l1[0].east to l2[0]:1 reads 1 via cy;\n"
                    "    collect C[0,0] from l1[0].north to l2[0]:3 reads 0 via cc;\n");
    const dist::DistributedProgram p = dist::lang::parse_distributed(text);
    REQUIRE(unsupported(p, d).empty());
    dist::DistributedBehavioral lb;
    lb.run(p, dist::distributed_inputs(p, 4));
    std::vector<std::size_t> order = lb.executed();
    const auto call = [&](const char* op) {
        return std::find_if(order.begin(), order.end(), [&](std::size_t ai) {
            return p.actions[ai].kind == dist::MeshAction::Kind::Call && p.actions[ai].op == op;
        });
    };
    REQUIRE(call("pass") < call("gemm"));   // one process: the pass first
    CHECK_NOTHROW(plan_distributed(p, d, order));
    // The pass moved before the streams: its lanes hold nothing yet (CodeRabbit on #971).
    {
        std::vector<std::size_t> early = lb.executed();
        const auto pass = std::find_if(early.begin(), early.end(), [&](std::size_t ai) {
            return p.actions[ai].kind == dist::MeshAction::Kind::Call && p.actions[ai].op == "pass";
        });
        const auto stream = std::find_if(early.begin(), early.end(), [&](std::size_t ai) {
            return p.actions[ai].kind == dist::MeshAction::Kind::Stream;
        });
        REQUIRE((pass != early.end() && stream < pass));
        std::rotate(stream, pass, pass + 1);
        CHECK_THROWS_WITH(plan_distributed(p, d, early), ContainsSubstring("a pass of l1[0].a:5 that no stream before it loads"));
    }
    // The gemm moved before the pass (an order the plan is given, as a check of the rule).
    std::rotate(call("pass"), call("gemm"), call("gemm") + 1);
    CHECK_THROWS_WITH(plan_distributed(p, d, order),
                      ContainsSubstring("loads l1[0].a:5, which the stream holds until a pass starts it: a held lane "
                                        "takes no other vector"));
}

TEST_CASE("run_distributed: the L1 stations L-CA does not run yet are refused by name (#962)", "[cycle][dmm][run][l1]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    // A pass of B lanes, into the south receiver.
    std::string south = l1_sample("l1_stream_pass_collect.dcsp");
    for (const auto& [from, to] : {std::pair<std::string, std::string>{"row 3 from l2[0]:0 to l1[0].a:5", "col 3 from l2[0]:0 to l1[0].b:5"},
                                   {"row 9 from l2[0]:0 to l1[0].a:6", "col 9 from l2[0]:0 to l1[0].b:6"},
                                   {"pass(l1[0].a:5..7) to Y[0,0] at l1[0].east", "pass(l1[0].b:5..7) to Y[0,0] at l1[0].south"},
                                   {"from l1[0].east to", "from l1[0].south to"}})
        south = replaced(south, from, to);
    CHECK_THAT(unsupported(dist::lang::parse_distributed(south), d),
               ContainsSubstring("the south receiver (a pass of B lanes): L-CA does not run it yet (#962)"));
    // A pass built directly, past the reader (CodeRabbit on #971): no lanes, lanes of two sides, and one not lowered
    // with a collect, each refused by name rather than planned as an east pass.
    {
        const dist::DistributedProgram ok = dist::lang::parse_distributed(l1_sample("l1_stream_pass_collect.dcsp"));
        const auto pass = std::find_if(ok.actions.begin(), ok.actions.end(), [](const dist::MeshAction& a) {
            return a.kind == dist::MeshAction::Kind::Call && a.op == "pass";
        });
        REQUIRE(pass != ok.actions.end());
        const std::size_t pi = static_cast<std::size_t>(pass - ok.actions.begin());
        dist::DistributedProgram none = ok;
        none.actions[pi].args.clear();
        CHECK_THAT(unsupported(none, d), ContainsSubstring("a pass with no lanes, or no receiver"));
        dist::DistributedProgram mixed = ok;
        mixed.actions[pi].args[1].station = dist::SlotRef::Station::B;
        CHECK_THAT(unsupported(mixed, d), ContainsSubstring("a pass of l1[0].b:6: its lanes are one side's of one node"));
        dist::DistributedProgram direct = ok;   // into an L2 slot, with no collect from the east receiver
        direct.actions[pi].to = dist::SlotRef{dist::SlotRef::Pool::L2, 0, 1};
        for (auto& pr : direct.processes)
            pr.actions.erase(std::remove_if(pr.actions.begin(), pr.actions.end(), [&](std::size_t ai) {
                                 return direct.actions[ai].kind == dist::MeshAction::Kind::Collect;
                             }),
                             pr.actions.end());
        CHECK_THAT(unsupported(direct, d), ContainsSubstring("a pass into l2[0]:1: L-CA passes A lanes into their node's "
                                                             "east receiver, collected from it into L2"));
    }
    // ReLU on a uint8 pass: the east receiver's ReLU reads its elements signed (CodeRabbit's local review of step 6b).
    std::string u8 = replaced(l1_sample("l1_stream_pass_collect.dcsp"), "tensor A[16,16] int8", "tensor A[16,16] uint8");
    u8 = replaced(replaced(u8, "tensor Y[2,16] int8", "tensor Y[2,16] uint8"), "to l2[0]:1 reads 1 via cy;",
                  "to l2[0]:1 reads 1 via cy then relu;");
    CHECK_THAT(unsupported(dist::lang::parse_distributed(u8), d), ContainsSubstring("with ReLU on int8 at most"));
    CHECK(unsupported(dist::lang::parse_distributed(replaced(u8, " then relu;", ";")), d).empty());
    const std::string relu = l1_sample("l1_gemm_collect.dcsp");
    // A gemm into north held to the end, read only through the harness's backdoor.
    std::string held = replaced(relu, "at l1[0].north reads 1;", "at l1[0].north reads 0;");
    held = replaced(held, "  process cmb[0] {\n    collect C[0,0] from l1[0].north to l2[0]:2 reads 1 via cc then relu;\n  }\n", "");
    CHECK_THAT(unsupported(dist::lang::parse_distributed(held), d),
               ContainsSubstring("a gemm into l1[0].north held to the end (reads 0), which the harness reads through the "
                                 "backdoor: L-CA does not run it yet"));
    // A gemm into north that no collect reads, and a collect from north that no gemm fills.
    const std::string unread = replaced(relu, "  process cmb[0] {\n    collect C[0,0] from l1[0].north to l2[0]:2 reads 1 via cc then relu;\n  }\n", "");
    CHECK_THAT(unsupported(dist::lang::parse_distributed(unread), d), ContainsSubstring("that no collect reads"));
    const std::string unfilled = replaced(relu, "    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l1[0].north reads 1;\n", "");
    CHECK_THAT(unsupported(dist::lang::parse_distributed(unfilled), d), ContainsSubstring("a collect from l1[0].north that no call fills"));
}

TEST_CASE("run_distributed: a node's action between a gemm into north and its collect may not use the collect's slot (#962)",
          "[cycle][dmm][run][l1]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    // C[0,0] and then D[0,0] into north, each collected into l2[0]:2. C holds the slot until its drain, and in this
    // order the drain runs between D's gemm and D's collect: the lowered gemm would open the slot's residency while C
    // still holds it.
    const dist::DistributedProgram p = dist::lang::parse_distributed(R"(csp 2
program l1_between machine mesh(1x1) {
  tensor A[16,16] int8 tile 16x16 in;
  tensor B[16,16] int8 tile 16x16 in;
  tensor C[16,16] int32 tile 16x16 out;
  tensor D[16,16] int32 tile 16x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cmb[0] -> l2[0] slots 2;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 1;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
    store C[0,0] via st;
    store D[0,0] via st;
  }
  process bm.a[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa;
  }
  process bm.b[0] {
    feed B[0,0] from l3[0]:1 to l2[0]:1 reads 2 via fb;
  }
  process cf[0] {
    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l1[0].north reads 1;
    call gemm(l2[0]:0, l2[0]:1) to D[0,0] at l1[0].north reads 1;
  }
  process bm.c[0] {
    drain C[0,0] from l2[0]:2 to l3[0]:2 reads 1 via dc;
    drain D[0,0] from l2[0]:2 to l3[0]:2 reads 1 via dc;
  }
  process cmb[0] {
    collect C[0,0] from l1[0].north to l2[0]:2 reads 1 via cc;
    collect D[0,0] from l1[0].north to l2[0]:2 reads 1 via cc;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:2 to dma[0, 0] via st;
    push D[0,0] from l3[0]:2 to dma[0, 0] via st;
  }
}
)");
    REQUIRE(dist::validate_structure(p).empty());
    REQUIRE(unsupported(p, d).empty());
    // The order: the loads, the feeds, C's gemm and collect, D's gemm, C's drain, D's collect, D's drain, the pushes
    // and the stores.
    std::vector<std::size_t> order;
    for (const char* line : {"load A", "load B", "feed A", "feed B", "to C[0,0] at", "collect C", "to D[0,0] at", "drain C",
                             "collect D",
                             "drain D", "push C", "push D", "store C", "store D"}) {
        const std::string want(line);
        for (std::size_t ai = 0; ai < p.actions.size(); ++ai) {
            const auto& a = p.actions[ai];
            const std::string text = dist::lang::action_text(p, a);
            if (text.find(want) != std::string::npos) order.push_back(ai);
        }
    }
    REQUIRE(order.size() == p.actions.size());
    CHECK_THROWS_WITH(plan_distributed(p, d, order),
                      ContainsSubstring("uses l2[0]:2 between the gemm into l1[0].north (line ") &&
                          ContainsSubstring("so the slot waits for nothing between them"));
}

TEST_CASE("run_distributed: an acc box, an acc into columns, and one tile stored twice are refused", "[cycle][dmm][run][vector]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    // A box filter writes a fresh result (L-B refuses acc on it too).
    dist::DistributedProgram box = dist::gen::generate_distributed_box3x3({16, 16}, d);
    for (auto& a : box.actions)
        if (a.kind == dist::MeshAction::Kind::Call) a.accumulate = true;
    CHECK_THAT(unsupported(box, d), ContainsSubstring("with acc: a box filter writes a fresh result"));
    // A merge into a residency laid out by columns would add rows to columns.
    const dist::DistributedProgram cols = dist::lang::parse_distributed(kAccIntoColumns);
    CHECK_THROWS_WITH(plan_distributed(cols, d, in_order(cols)), ContainsSubstring("by its columns: the merge adds rows"));
    // One tile stored by two senders through one engine.
    const dist::DistributedProgram twice = dist::lang::parse_distributed(kStoredTwice);
    CHECK_THROWS_WITH(plan_distributed(twice, d, in_order(twice)), ContainsSubstring("by two senders"));
    // A box pass whose suffix names a halo it is not given (box3h_w of one tile): refused before the
    // planner reads the missing operand.
    const DeviceSpecification d2 = deck("kpu_dmm_2x2.json");
    dist::DistributedProgram halo = dist::gen::generate_distributed_box3x3({32, 32}, d2);
    bool cut = false;
    for (auto& x : halo.actions)
        if (!cut && x.kind == dist::MeshAction::Kind::Call && x.op.rfind("box3", 0) == 0 && x.args.size() == 2) {
            x.args.pop_back();
            cut = true;
        }
    REQUIRE(cut);
    CHECK_THAT(unsupported(halo, d2), ContainsSubstring("tiles: its halos make 2"));
}

TEST_CASE("run_distributed: an add of a tile with itself, merged into a partial, adds it twice", "[cycle][dmm][run][vector]") {
    // CodeRabbit on #670: the Combiner doubled the merged value, 2 (partial + x), instead of
    // (partial + x) + x.
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(kAddSelfAcc);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 3));
    INFO(report(r));
    CHECK(r.ok);
}

TEST_CASE("run_distributed: an inout table scattered by one engine and gathered by another is refused",
          "[cycle][dmm][run][gather]") {
    // CodeRabbit on #670: the cross-engine inout check keyed gathers and scatters on their moved tile, so
    // a table one engine scatters and another gathers passed it, and the gather read the table as it was
    // before the scatter. A P4 on the 2x2, its table E made inout and scattered by a second engine.
    const DeviceSpecification d = deck("kpu_dmm_2x2.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(kGatherScatterTwoEngines);
    CHECK_THROWS_WITH(plan_distributed(p, d, in_order(p)),
                      ContainsSubstring("E is stored by one DMA engine and loaded by another"));
    // And two engines scattering into one table, with no gather of it (CodeRabbit, outside the diff).
    const dist::DistributedProgram two = dist::lang::parse_distributed(kTwoEnginesScatter);
    CHECK_THROWS_WITH(plan_distributed(two, d, in_order(two)), ContainsSubstring("W is scattered into by 2 DMA engines"));
}

TEST_CASE("run_distributed: the store path's two deadlocks of #663 now run, a Store starting past a waiting Load",
          "[cycle][dmm][run]") {
    // docs/plans/dma-gather-scatter.md, step 3. The planner refused both on #663; the engine's Store now
    // starts past a Load waiting for its credit (it needs none), so neither waits on the other.
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    // Two senders through one engine, with a Load between their Stores.
    const dist::DistributedProgram between = dist::lang::parse_distributed(kLoadBetweenStores);
    const DistributedRun a = run_distributed(between, d, dist::distributed_inputs(between, 2));
    INFO(report(a));
    CHECK(a.ok);
    // A Load into a slot whose earlier tile is pushed back to the engine: the Load waits for the slot's
    // credit, which the Push gives once the Store behind that Load writes.
    const dist::DistributedProgram reload = dist::lang::parse_distributed(kReloadPushedSlot);
    const DistributedRun b = run_distributed(reload, d, dist::distributed_inputs(reload, 2));
    INFO(report(b));
    CHECK(b.ok);
}

TEST_CASE("run_distributed: the same program twice gives the same run", "[cycle][dmm][run]") {
    const DeviceSpecification d = deck("kpu_dmm_2x2.json");
    const dist::DistributedProgram p = dist::gen::generate_distributed_broadcast({32, 16}, d);
    const DistributedRun a = run_distributed(p, d, dist::distributed_inputs(p, 5));
    const DistributedRun b = run_distributed(p, d, dist::distributed_inputs(p, 5));
    REQUIRE(a.ok);
    CHECK(a.time == b.time);
    CHECK(a.kpu_cycles == b.kpu_cycles);
}

TEST_CASE("run_distributed: the refusals", "[cycle][dmm][run]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const dist::DistributedProgram add = dist::gen::generate_distributed_add({16, 16, 16}, d);
    // An unknown tile function is refused as unsupported, before L-B would run (and refuse) it.
    dist::DistributedProgram odd = add;
    for (auto& x : odd.actions)
        if (x.kind == dist::MeshAction::Kind::Call) x.op = "frobnicate";
    CHECK_THROWS_AS(run_distributed(odd, d, dist::distributed_inputs(odd, 1)), DistributedUnsupported);
    CHECK_THROWS_WITH(run_distributed(odd, d, dist::distributed_inputs(odd, 1)), ContainsSubstring("a call (frobnicate)"));
    // A feed whose tile is not whole beats of the movers' bus: a 64-byte vector tile on a 128-byte bus.
    DeviceSpecification wide = deck("kpu_dmm_1x1_s1.json");   // a 128-byte L2 row, the side of its 128 x 128 int8 array
    wide.cluster->l3_tile.block_movers.bytes_per_cycle = 128;   // a beat divides the L2's row
    sw::kpu::program::platform::derive_mesh_views(wide);
    const dist::DistributedProgram bcast = dist::gen::generate_distributed_broadcast({16, 16}, wide);
    CHECK_THROWS_AS(run_distributed(bcast, wide, dist::distributed_inputs(bcast, 1)), DistributedUnsupported);
    CHECK_THROWS_WITH(run_distributed(bcast, wide, dist::distributed_inputs(bcast, 1)),
                      ContainsSubstring("64 bytes are not whole beats of the movers' 128-byte bus"));
    // A whole tile on the wide bus still runs: the round trip's 1 KiB tile.
    const dist::DistributedProgram trip = dist::lang::parse_distributed(kRoundTrip);
    const DistributedRun ok = run_distributed(trip, wide, dist::distributed_inputs(trip, 1));
    INFO(report(ok));
    CHECK(ok.ok);
    // A deck whose array is not output-stationary is refused, not run as os (#913, #915). ws is no deck at all: the
    // PE links do not carry its flows, so the deck check refuses it before anything runs.
    DeviceSpecification ws = d;
    ws.cluster->compute_tile.fabric.dataflow = "ws";
    sw::kpu::program::platform::derive_mesh_views(ws);
    const DistributedRun wr = run_distributed(add, ws, dist::distributed_inputs(add, 1));
    CHECK_FALSE(wr.ok);
    CHECK_THAT(wr.failure, ContainsSubstring("dataflow 'ws'") && ContainsSubstring("links do not carry"));
    // Another map the links carry, tau = (2, 2, 1) holding C: a valid deck, which L-CA refuses until the Streamer
    // derives its timing from tau (#916).
    DeviceSpecification slow = d;
    slow.cluster->compute_tile.fabric.schedules = {{{2, 2, 1}, {0, 0, 1}}};
    CHECK_THROWS_AS(run_distributed(add, slow, dist::distributed_inputs(add, 1)), DistributedUnsupported);
    CHECK_THROWS_WITH(run_distributed(add, slow, dist::distributed_inputs(add, 1)),
                      ContainsSubstring("fabric.schedules[0] is tau = (2, 2, 1), u = (0, 0, 1)") &&
                          ContainsSubstring("runs output-stationary, tau = (1, 1, 1), u = (0, 0, 1), only"));
    // A program the checker refuses is reported, not run.
    dist::DistributedProgram bad = dist::lang::parse_distributed(kRoundTrip);
    bad.channels[0].slots = {99};
    const DistributedRun r = run_distributed(bad, d, dist::distributed_inputs(bad, 1));
    CHECK_FALSE(r.ok);
    CHECK_FALSE(r.failure.empty());
}

TEST_CASE("run_distributed: an fp32 P1 on the fp32 MAC gives L-B's C, bit for bit (lu-at-lca step 1)", "[cycle][dmm][run][gemm]") {
    const auto [name, n] = GENERATE(std::make_pair(std::string("kpu_dmm_2x2.json"), Dim{32}),
                                    std::make_pair(std::string("kpu_dmm_4x4.json"), Dim{64}));
    CAPTURE(name, n);
    DeviceSpecification d = deck(name);
    ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, "fp32");
    dist::gen::DistributedGemm g{n, n, n, 16};
    g.ab_type = g.c_type = "fp32";
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm(g, d);
    // Values whose products and sums round in fp32 (small integers would not, and could not tell a fused MAC
    // from an unfused one): 1 + j * 2^-13, varied by position.
    sw::kpu::program::TileProgram in = dist::distributed_inputs(p, 7);
    for (const char* name : {"A", "B"}) {
        auto& o = in.operand(name);
        for (Dim r = 0; r < o.rows; ++r)
            for (Dim c = 0; c < o.cols; ++c)
                o.set_value(r, c, (1.0 + std::ldexp(double((r * 37 + c * 11 + (name[0] == 'B' ? 5 : 0)) % 211), -13)) *
                                      ((r + c) % 3 == 0 ? -1.0 : 1.0));
    }
    const DistributedRun r = run_distributed(p, d, in);
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: the fp32 MAC refuses a reduction that leaves the array's chain, and int8 operands",
          "[cycle][dmm][run][gemm]") {
    DeviceSpecification d = deck("kpu_dmm_2x2.json");
    ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, "fp32");
    // Four C tiles a node: P1 puts k outermost, so each C tile's reduction resumes from its L2 partial, a merge
    // whose rounding L-B's fused accumulation does not repeat (step 2's init stream resumes it instead).
    dist::gen::DistributedGemm g{64, 64, 64, 16};
    g.ab_type = g.c_type = "fp32";
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm(g, d);
    CHECK_THROWS_WITH(run_distributed(p, d, dist::distributed_inputs(p, 7)),
                      ContainsSubstring("would merge into an L2 partial; with the fp32 MAC"));
    // An int8 program on an fp32 array.
    const dist::DistributedProgram q = dist::gen::generate_distributed_gemm({32, 32, 32, 16}, d);
    CHECK_THROWS_WITH(run_distributed(q, d, dist::distributed_inputs(q, 7)),
                      ContainsSubstring("the PE array's MAC (fp32) gives fp32 results"));
}

namespace {
// c - l . u on one node (docs/plans/lu-at-lca.md, step 2): C, L and U fed into L2, the gemm_sub's
// accumulators starting from C (the init stream) and each product subtracted (the MAC's sign bit).
const char* kGemmSub = R"(csp 2
program gsub machine mesh(1x1) {
  tensor C[16,16] fp32 tile 16x16 in;
  tensor L[16,16] fp32 tile 16x16 in;
  tensor U[16,16] fp32 tile 16x16 in;
  tensor Z[16,16] fp32 tile 16x16 out;

  channel in0 : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel fx : bm.x[0] -> l2[0] slots 0;
  channel fa : bm.a[0] -> l2[0] slots 1;
  channel fb : bm.b[0] -> l2[0] slots 2;
  channel cc : cf[0] -> l2[0] slots 3;
  channel dc : bm.c[0] -> l3[0] slots 3;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load C[0,0] to l3[0]:0 reads 1 via in0;
    load L[0,0] to l3[0]:1 reads 1 via in0;
    load U[0,0] to l3[0]:2 reads 1 via in0;
    store Z[0,0] via st;
  }
  process bm.x[0] {
    feed C[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fx;
  }
  process bm.a[0] {
    feed L[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fa;
  }
  process bm.b[0] {
    feed U[0,0] from l3[0]:2 to l2[0]:2 reads 1 via fb;
  }
  process cf[0] {
    call gemm_sub(l2[0]:0, l2[0]:1, l2[0]:2) to Z[0,0] at l2[0]:3 reads 1 via cc;
  }
  process bm.c[0] {
    drain Z[0,0] from l2[0]:3 to l3[0]:3 reads 1 via dc;
  }
  process bm.N[0] {
    push Z[0,0] from l3[0]:3 to dma[0, 0] via st;
  }
}
)";

// Inputs whose products and sums round in fp32, so a fused MAC and an unfused one differ.
sw::kpu::program::TileProgram rounding_inputs(const dist::DistributedProgram& p) {
    sw::kpu::program::TileProgram in = dist::distributed_inputs(p, 3);
    int salt = 0;
    for (const char* name : {"C", "L", "U"}) {
        auto& o = in.operand(name);
        ++salt;
        for (Dim r = 0; r < o.rows; ++r)
            for (Dim c = 0; c < o.cols; ++c)
                o.set_value(r, c, (1.0 + std::ldexp(double((r * 37 + c * 11 + salt * 5) % 211), -13)) *
                                      ((r + c + salt) % 3 == 0 ? -1.0 : 1.0));
    }
    return in;
}
}  // namespace

TEST_CASE("run_distributed: a gemm_sub from the init stream gives L-B's c - l . u, bit for bit (lu-at-lca step 2)",
          "[cycle][dmm][run][gemm]") {
    DeviceSpecification d = deck("kpu_dmm_1x1.json");
    ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, "fp32");
    const dist::DistributedProgram p = dist::lang::parse_distributed(kGemmSub);
    const DistributedRun r = run_distributed(p, d, rounding_inputs(p));
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: every init lands before its reduction starts, with a lead of R - 2 or more (lu-at-lca step 2)",
          "[cycle][dmm][run][gemm]") {
    DeviceSpecification d = deck("kpu_dmm_1x1.json");
    ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, "fp32");
    const dist::DistributedProgram p = dist::lang::parse_distributed(kGemmSub);
    DmmOptions o;
    o.init_lead_adjust = -3;   // R - 3: PE(0, 0)'s init is a clock late
    const DistributedRun late = run_distributed(p, d, rounding_inputs(p), o);
    CHECK_FALSE(late.ok);
    CHECK_THAT(late.failure, ContainsSubstring("command 0's reduction starts at PE(0,0) before its init has reached it"));
    o.init_lead_adjust = -2;   // R - 2: just in time
    const DistributedRun in_time = run_distributed(p, d, rounding_inputs(p), o);
    INFO(report(in_time));
    CHECK(in_time.ok);
}

TEST_CASE("run_distributed: a gemm_sub on the int8 MAC is refused", "[cycle][dmm][run][gemm]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(kGemmSub);
    CHECK_THROWS_WITH(run_distributed(p, d, rounding_inputs(p)), ContainsSubstring("a gemm_sub on the int8 MAC"));
}

TEST_CASE("run_distributed: a call with too few operands is refused by its count, before they are read", "[cycle][dmm][run][gemm]") {
    DeviceSpecification d = deck("kpu_dmm_1x1.json");
    ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, "fp32");
    std::string t = kGemmSub;
    const std::string full = "call gemm_sub(l2[0]:0, l2[0]:1, l2[0]:2)";
    t.replace(t.find(full), full.size(), "call gemm_sub(l2[0]:0, l2[0]:1)");
    const dist::DistributedProgram p = dist::lang::parse_distributed(t);
    CHECK_THAT(unsupported(p, d), ContainsSubstring("a gemm_sub whose operands are not 3 L2 slot(s)"));
}

namespace {
// Two full-tile gemm_subs back to back on a 16 x 16 array (CodeRabbit on #746): the second's tiles are in L2
// before the first's, so it fires as soon as the first's interval allows, and K2 = 32 >= K1 + R - 1 passes the
// drain rule. Its init must still reach PE(15, 15) after the first's has been consumed there.
const char* kGemmSubTwice = R"(csp 2
program gsub2 machine mesh(1x1) {
  tensor C[16,16] fp32 tile 16x16 in;
  tensor L[16,16] fp32 tile 16x16 in;
  tensor U[16,16] fp32 tile 16x16 in;
  tensor D[16,16] fp32 tile 16x16 in;
  tensor M[16,32] fp32 tile 16x32 in;
  tensor N[32,16] fp32 tile 32x16 in;
  tensor Z[16,16] fp32 tile 16x16 out;
  tensor Y[16,16] fp32 tile 16x16 out;

  channel in0 : dma[0, 0] -> l3[0] slots 0, 1, 2, 3, 4, 5;
  channel fx : bm.x[0] -> l2[0] slots 0, 4;
  channel fa : bm.a[0] -> l2[0] slots 1, 5;
  channel fb : bm.b[0] -> l2[0] slots 2, 6;
  channel cc : cf[0] -> l2[0] slots 3, 7;
  channel dc : bm.c[0] -> l3[0] slots 6, 7;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load D[0,0] to l3[0]:3 reads 1 via in0;
    load M[0,0] to l3[0]:4 reads 1 via in0;
    load N[0,0] to l3[0]:5 reads 1 via in0;
    load L[0,0] to l3[0]:1 reads 1 via in0;
    load U[0,0] to l3[0]:2 reads 1 via in0;
    load C[0,0] to l3[0]:0 reads 1 via in0;
    store Z[0,0] via st;
    store Y[0,0] via st;
  }
  process bm.x[0] {
    feed D[0,0] from l3[0]:3 to l2[0]:4 reads 1 via fx;
    feed C[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fx;
  }
  process bm.a[0] {
    feed M[0,0] from l3[0]:4 to l2[0]:5 reads 1 via fa;
    feed L[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fa;
  }
  process bm.b[0] {
    feed N[0,0] from l3[0]:5 to l2[0]:6 reads 1 via fb;
    feed U[0,0] from l3[0]:2 to l2[0]:2 reads 1 via fb;
  }
  process cf[0] {
    call gemm_sub(l2[0]:0, l2[0]:1, l2[0]:2) to Z[0,0] at l2[0]:3 reads 1 via cc;
    call gemm_sub(l2[0]:4, l2[0]:5, l2[0]:6) to Y[0,0] at l2[0]:7 reads 1 via cc;
  }
  process bm.c[0] {
    drain Z[0,0] from l2[0]:3 to l3[0]:6 reads 1 via dc;
    drain Y[0,0] from l2[0]:7 to l3[0]:7 reads 1 via dc;
  }
  process bm.N[0] {
    push Z[0,0] from l3[0]:6 to dma[0, 0] via st;
    push Y[0,0] from l3[0]:7 to dma[0, 0] via st;
  }
}
)";
}  // namespace

TEST_CASE("run_distributed: an init never meets the one before it still pending, back to back (lu-at-lca step 2)",
          "[cycle][dmm][run][gemm]") {
    DeviceSpecification d = deck("kpu_dmm_1x1_pe16.json");   // a 16 x 16 fp32 array
    const dist::DistributedProgram p = dist::lang::parse_distributed(kGemmSubTwice);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 3));
    INFO(report(r));
    REQUIRE(r.ok);
}

TEST_CASE("run_distributed: LU's getrf runs on the panel unit; its trsm calls are refused (lu-at-lca step 5c)",
          "[cycle][dmm][run]") {
    std::ifstream f(std::string(KPU_SOURCE_DIR) + "/tests/program/csp/distributed/lu_2x2_64_cyclic.dcsp");
    REQUIRE(f.good());
    std::ostringstream s;
    s << f.rdbuf();
    const dist::DistributedProgram p = dist::lang::parse_distributed(s.str());
    // Its permuted feeds (step 4b) and its getrf (step 5c) run; trsm, a gemm with an inverse in step 6, stops it.
    const std::string why = unsupported(p, deck("kpu_dmm_2x2.json"));
    CHECK_THAT(why, !ContainsSubstring("a call (getrf)"));
    CHECK_THAT(why, ContainsSubstring("a call (trsm_"));
}

namespace {
// One node: getrf factors A on the panel unit, writing LU and its pivot P; LU and P are drained to L3; X is fed
// with its rows in P's order, as Y (laswp, step 4b); LU and Y are stored. L-CA must match L-B in every tile.
const char* kGetrf = R"(csp 2
program getrf1 machine mesh(1x1) {
  tensor A[16,16] fp32 tile 16x16 in;
  tensor X[16,16] fp32 tile 16x16 in;
  tensor LU[16,16] fp32 tile 16x16 out;
  vector P[16] int32 tile 16 temp;
  tensor Y[16,16] fp32 tile 16x16 out;
  channel in0 : dma[0, 0] -> l3[0] slots 0, 1;
  channel fx : bm.x[0] -> l2[0] slots 0, 1;
  channel cc : cf[0] -> l2[0] slots 2, 3;
  channel dc : bm.c[0] -> l3[0] slots 2, 3, 4;
  channel st : bm.N[0] -> dma[0, 0] credits 1;
  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via in0;
    load X[0,0] to l3[0]:1 reads 1 via in0;
    store LU[0,0] via st;
    store Y[0,0] via st;
  }
  process bm.x[0] {
    feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fx;
    feed X[0,0] from l3[0]:1 to l2[0]:1 permute P[0] from l3[0]:3 as Y[0,0] reads 1 via fx;
  }
  process cf[0] { call getrf(A[0,0] at l2[0]:0) to LU[0,0] at l2[0]:2 reads 1, P[0] at l2[0]:3 reads 1 via cc; }
  process bm.c[0] {
    drain LU[0,0] from l2[0]:2 to l3[0]:2 reads 1 via dc;
    drain P[0] from l2[0]:3 to l3[0]:3 reads 1 via dc;
    drain Y[0,0] from l2[0]:1 to l3[0]:4 reads 1 via dc;
  }
  process bm.N[0] {
    push LU[0,0] from l3[0]:2 to dma[0, 0] via st;
    push Y[0,0] from l3[0]:4 to dma[0, 0] via st;
  }
}
)";
}  // namespace

TEST_CASE("run_distributed: getrf on the panel unit, its pivot drained and permuting a feed, as L-B (lu-at-lca step 5c)",
          "[cycle][dmm][run]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(kGetrf);
    REQUIRE(unsupported(p, d).empty());
    for (std::uint32_t seed : {3u, 7u}) {
        CAPTURE(seed);
        const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, seed));
        INFO(report(r));
        CHECK(r.ok);   // every tile the machine left in L3, L2 and DRAM is L-B's: LU, P and Y
    }
    // The plan puts the getrf on node 0's panel unit: a panel Feed, the command, and two panel Results.
    const DistributedPlan plan = plan_distributed(p, d, in_order(p));
    const NodeProgram& np = plan.program.nodes.at(0);
    REQUIRE(np.panel.size() == 1);
    CHECK(np.panel[0].op == PanelCommand::Op::Getrf);
    CHECK(np.panel[0].n == 16);
    CHECK(np.commands.empty());   // nothing for the Streamer
    std::size_t feeds = 0, results = 0;
    for (const L2Action& a : np.l2) {
        if (a.unit != L2Action::Unit::Panel) continue;
        feeds += a.kind == L2Action::Kind::Feed;
        results += a.kind == L2Action::Kind::Result;
    }
    CHECK(feeds == 1);
    CHECK(results == 2);
}

namespace {
// LU's order on one node: gemm_sub updates the diagonal tile, Z = C - L U, in the array's chain; getrf then
// factors Z on the panel unit. Z's Result must land before the panel unit's Feed of it (CodeRabbit, #756).
const char* kSubThenGetrf = R"(csp 2
program subgetrf machine mesh(1x1) {
  tensor C[16,16] fp32 tile 16x16 in;
  tensor L[16,16] fp32 tile 16x16 in;
  tensor U[16,16] fp32 tile 16x16 in;
  tensor Z[16,16] fp32 tile 16x16 temp;
  tensor LU[16,16] fp32 tile 16x16 out;
  vector P[16] int32 tile 16 temp;
  channel in0 : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel fx : bm.x[0] -> l2[0] slots 0;
  channel fa : bm.a[0] -> l2[0] slots 1;
  channel fb : bm.b[0] -> l2[0] slots 2;
  channel cc : cf[0] -> l2[0] slots 3, 4, 5;
  channel dc : bm.c[0] -> l3[0] slots 3, 4;
  channel st : bm.N[0] -> dma[0, 0] credits 1;
  process dma[0, 0] {
    load C[0,0] to l3[0]:0 reads 1 via in0;
    load L[0,0] to l3[0]:1 reads 1 via in0;
    load U[0,0] to l3[0]:2 reads 1 via in0;
    store LU[0,0] via st;
  }
  process bm.x[0] { feed C[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fx; }
  process bm.a[0] { feed L[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fa; }
  process bm.b[0] { feed U[0,0] from l3[0]:2 to l2[0]:2 reads 1 via fb; }
  process cf[0] {
    call gemm_sub(l2[0]:0, l2[0]:1, l2[0]:2) to Z[0,0] at l2[0]:3 reads 1 via cc;
    call getrf(Z[0,0] at l2[0]:3) to LU[0,0] at l2[0]:4 reads 1, P[0] at l2[0]:5 reads 1 via cc;
  }
  process bm.c[0] {
    drain LU[0,0] from l2[0]:4 to l3[0]:3 reads 1 via dc;
    drain P[0] from l2[0]:5 to l3[0]:4 reads 0 via dc;
  }
  process bm.N[0] { push LU[0,0] from l3[0]:3 to dma[0, 0] via st; }
}
)";
}  // namespace

TEST_CASE("run_distributed: a gemm_sub's result, then its getrf on the panel unit, as L-B (lu-at-lca step 5c)",
          "[cycle][dmm][run]") {
    DeviceSpecification d = deck("kpu_dmm_1x1_pe16.json");   // a 16 x 16 fp32 array
    const dist::DistributedProgram p = dist::lang::parse_distributed(kSubThenGetrf);
    REQUIRE(unsupported(p, d).empty());
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 5));
    INFO(report(r));
    CHECK(r.ok);
    // In the L2 program, Z's Result comes before the panel unit's Feed of Z.
    const DistributedPlan plan = plan_distributed(p, d, in_order(p));
    const L2Program& l2 = plan.program.nodes.at(0).l2;
    std::optional<std::size_t> result, feed;
    for (std::size_t i = 0; i < l2.size(); ++i) {
        if (l2[i].slot != 3) continue;
        if (l2[i].kind == L2Action::Kind::Result && !result) result = i;
        if (l2[i].kind == L2Action::Kind::Feed && l2[i].unit == L2Action::Unit::Panel && !feed) feed = i;
    }
    REQUIRE((result && feed));
    CHECK(*result < *feed);
}

TEST_CASE("run_distributed: a getrf the panel unit cannot hold is refused before it runs (lu-at-lca step 5c)",
          "[cycle][dmm][run]") {
    std::string big = kGetrf;
    for (const char* from : {"A[16,16] fp32 tile 16x16", "X[16,16] fp32 tile 16x16", "LU[16,16] fp32 tile 16x16",
                             "Y[16,16] fp32 tile 16x16"}) {
        std::string to = from;
        to.replace(to.find("[16,16]"), 7, "[32,32]");
        to.replace(to.find("16x16"), 5, "32x32");
        big.replace(big.find(from), std::string(from).size(), to);
    }
    big.replace(big.find("P[16] int32 tile 16"), 19, "P[32] int32 tile 32");
    const dist::DistributedProgram p = dist::lang::parse_distributed(big);
    CHECK_THAT(unsupported(p, deck("kpu_dmm_1x1.json")), ContainsSubstring("the panel unit factors a square fp32 tile of up to 16"));
    // The panel's lanes are the fp32 words of an L2 row (#941): 16 in the int8 deck's 64-byte row, 64 in the fp32 deck's
    // 256-byte row, which holds the 32 x 32 getrf and runs it as L-B.
    const DeviceSpecification fp32 = deck("kpu_dmm_1x1_fp32.json");
    CHECK(::sw::kpu::cycle::NodeConfig::from(deck("kpu_dmm_1x1.json"), 0).panel_lanes == 16);
    CHECK(::sw::kpu::cycle::NodeConfig::from(fp32, 0).panel_lanes == 64);
    REQUIRE(unsupported(p, fp32).empty());
    {
        const DistributedRun r = run_distributed(p, fp32, dist::distributed_inputs(p, 3));
        INFO(report(r));
        CHECK(r.ok);
    }
    // A getrf built without its pivot result (no validate_structure before the planner) is refused, not planned.
    dist::DistributedProgram one = dist::lang::parse_distributed(kGetrf);
    for (dist::MeshAction& a : one.actions)
        if (a.kind == dist::MeshAction::Kind::Call && a.op == "getrf") {
            a.to2.reset();
            a.tile2.reset();
        }
    CHECK_THAT(unsupported(one, deck("kpu_dmm_1x1.json")), ContainsSubstring("a getrf writes two results"));
    CHECK_THROWS_AS(plan_distributed(one, deck("kpu_dmm_1x1.json"), in_order(one)), DistributedUnsupported);
    // A getrf whose input is smaller than its factors, planned directly, is refused (L-B refuses it too).
    std::string small = kGetrf;
    small.replace(small.find("A[16,16] fp32 tile 16x16"), 24, "A[16,16] fp32 tile 8x8  ");
    const dist::DistributedProgram mismatch = dist::lang::parse_distributed(small);
    CHECK_THROWS_WITH(plan_distributed(mismatch, deck("kpu_dmm_1x1.json"), in_order(mismatch)),
                      ContainsSubstring("the factors are the shape of the tile it factors"));
    // An int32 input with fp32 factors, planned directly, is refused (L-B refuses it too).
    std::string ints = kGetrf;
    ints.replace(ints.find("A[16,16] fp32"), 13, "A[16,16] int32");
    const dist::DistributedProgram typed = dist::lang::parse_distributed(ints);
    CHECK_THROWS_WITH(plan_distributed(typed, deck("kpu_dmm_1x1.json"), in_order(typed)),
                      ContainsSubstring("the panel unit factors fp32"));
    // A getrf in place (its factors into its input's slot) is refused before it runs: the panel unit would wait
    // for its result slot's credit, which returns only after its own read.
    dist::DistributedProgram in_place = dist::lang::parse_distributed(kGetrf);
    for (dist::MeshAction& a : in_place.actions)
        if (a.kind == dist::MeshAction::Kind::Call && a.op == "getrf") a.to->slot = a.args[0].slot;
    CHECK_THAT(unsupported(in_place, deck("kpu_dmm_1x1.json")), ContainsSubstring("a getrf in place"));
}

namespace {
// One node: X and its pivot P from DRAM; X fed into L2 by the BlockMover with its rows in P's order, as Y; Y
// drained and stored (LU's laswp, docs/plans/lu-at-lca.md step 4b).
const char* kPermutedFeed = R"(csp 2
program permuted machine mesh(1x1) {
  tensor X[16,16] fp32 tile 16x16 in;
  vector P[16] int32 tile 16 in;
  tensor Y[16,16] fp32 tile 16x16 out;
  channel in0 : dma[0, 0] -> l3[0] slots 0, 1;
  channel fx : bm.x[0] -> l2[0] slots 0;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 1;
  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    load P[0] to l3[0]:1 reads 1 via in0;
    store Y[0,0] via st;
  }
  process bm.x[0] { feed X[0,0] from l3[0]:0 to l2[0]:0 permute P[0] from l3[0]:1 as Y[0,0] reads 1 via fx; }
  process bm.c[0] { drain Y[0,0] from l2[0]:0 to l3[0]:2 reads 1 via dc; }
  process bm.N[0] { push Y[0,0] from l3[0]:2 to dma[0, 0] via st; }
}
)";
sw::kpu::program::TileProgram pivot_inputs(const dist::DistributedProgram& p, const std::vector<int>& piv) {
    sw::kpu::program::TileProgram in = dist::distributed_inputs(p, 3);
    auto& x = in.operand("X");
    for (Dim r = 0; r < x.rows; ++r)
        for (Dim c = 0; c < x.cols; ++c) x.set_value(r, c, double(r) * 100.0 + double(c));   // each row its own
    for (Dim r = 0; r < 16; ++r) in.operand("P").set_value(r, 0, piv[r]);
    return in;
}
}  // namespace

TEST_CASE("run_distributed: the BlockMover writes a tile's rows in a pivot's order, as L-B does (lu-at-lca step 4b)",
          "[cycle][dmm][run]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(kPermutedFeed);
    REQUIRE(unsupported(p, d).empty());
    // Swaps reaching down the tile, a row left alone, and the identity.
    for (const std::vector<int>& piv : {std::vector<int>{15, 3, 2, 9, 4, 11, 6, 7, 8, 12, 10, 14, 13, 15, 15, 15},
                                        std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}}) {
        const DistributedRun r = run_distributed(p, d, pivot_inputs(p, piv));
        INFO(report(r));
        CHECK(r.ok);   // every tile the machine left in L3, L2 and DRAM is L-B's
    }
    // An entry above its row's range is the BlockMover's fault, as L-B refuses it.
    std::vector<int> bad(16);
    for (int i = 0; i < 16; ++i) bad[i] = i;
    bad[5] = 16;
    sw::kpu::program::TileProgram in = pivot_inputs(p, bad);
    CHECK_THROWS(dist::DistributedBehavioral{}.run(p, in));
}

TEST_CASE("run_distributed: a permuted feed's pivot must be whole beats of the movers' bus", "[cycle][dmm][run]") {
    // On a 128-byte bus the 16 x 16 fp32 tile is whole beats (1024 bytes), and its 64-byte pivot is not.
    DeviceSpecification d = deck("kpu_dmm_1x1_fp32.json");
    d.cluster->l3_tile.block_movers.bytes_per_cycle = 128;   // a beat divides the L2's 256-byte row
    d.movers.bm_bytes_per_cycle = 128;   // the device's view of the cluster, kept consistent
    const dist::DistributedProgram p = dist::lang::parse_distributed(kPermutedFeed);
    CHECK_THAT(unsupported(p, d), ContainsSubstring("the pivot of X[0,0] is 64 bytes, not whole beats of the movers' 128-byte bus"));
}

namespace {
// csp 2's compact bodies (#758): one output tile, its K split four ways, written with loops.
const char* kKsplitLoops = R"(csp 2
program ksplit4 machine mesh(1x1) {
  tensor A[16,64] int8 tile 16x16 in;
  tensor B[64,16] int8 tile 16x16 in;
  tensor C[16,16] int32 tile 16x16 out;
  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 1;
  process dma[0, 0] {
    for k in 0..4 {
      load A[0,k] to l3[0]:0 reads 1 via ld;
      load B[k,0] to l3[0]:1 reads 1 via ld;
    }
    store C[0,0] via st;
  }
  process bm.a[0] { for k in 0..4 { feed A[0,k] from l3[0]:0 to l2[0]:0 reads 1 via fa; } }
  process bm.b[0] { for k in 0..4 { feed B[k,0] from l3[0]:1 to l2[0]:1 reads 1 via fb; } }
  process cf[0] {
    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 merges 3 reads 1 via cc;
    for k in 1..4 { call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2; }
  }
  process bm.c[0] { drain C[0,0] from l2[0]:2 to l3[0]:2 reads 1 via dc; }
  process bm.N[0] { push C[0,0] from l3[0]:2 to dma[0, 0] via st; }
}
)";
}  // namespace

TEST_CASE("run_distributed: a csp 2 program written with loops runs at L-CA, as L-B (#758)", "[cycle][dmm][run]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(kKsplitLoops);
    REQUIRE(p.actions.size() == 23);
    REQUIRE(unsupported(p, d).empty());
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 2));
    INFO(report(r));
    CHECK(r.ok);
}

namespace {
// A gemm from an init (#759): C = D + A B on one node, D a tile shaped as C (or C's own loaded value), or a bias
// row b broadcast down C's rows. `ab` is A's and B's number system, `c` C's (and D's).
std::string gemm_init_program(const std::string& ab, const std::string& c, bool row, bool onto_c = false) {
    const std::string d = onto_c ? "C" : row ? "b" : "D";
    std::string s = "csp 2\nprogram ginit machine mesh(1x1) {\n";
    s += "  tensor A[16,16] " + ab + " tile 16x16 in;\n  tensor B[16,16] " + ab + " tile 16x16 in;\n";
    if (onto_c) s += "  tensor C[16,16] " + c + " tile 16x16 inout;\n";
    else if (row) s += "  vector b[16] " + c + " tile 16 in;\n";
    else s += "  tensor D[16,16] " + c + " tile 16x16 in;\n";
    if (!onto_c) s += "  tensor C[16,16] " + c + " tile 16x16 out;\n";
    const std::string dt = row ? "b[0]" : d + "[0,0]";
    s += R"(  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel fx : bm.x[0] -> l2[0] slots 3;
  channel cc : cf[0] -> l2[0] slots 2;
  channel dc : bm.c[0] -> l3[0] slots 3;
  channel st : bm.N[0] -> dma[0, 0] credits 1;
  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
)";
    s += "    load " + dt + " to l3[0]:2 reads 1 via ld;\n    store C[0,0] via st;\n  }\n";
    s += R"(  process bm.a[0] { feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa; }
  process bm.b[0] { feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb; }
)";
    s += "  process bm.x[0] { feed " + dt + " from l3[0]:2 to l2[0]:3 reads 1 via fx; }\n";
    s += "  process cf[0] { call gemm(A[0,0] at l2[0]:0, B[0,0] at l2[0]:1) init " + dt +
         " at l2[0]:3 to C[0,0] at l2[0]:2 reads 1 via cc; }\n";
    s += R"(  process bm.c[0] { drain C[0,0] from l2[0]:2 to l3[0]:3 reads 1 via dc; }
  process bm.N[0] { push C[0,0] from l3[0]:3 to dma[0, 0] via st; }
}
)";
    return s;
}

DeviceSpecification fp32_deck() { return deck("kpu_dmm_1x1_pe16.json"); }   // a 16 x 16 fp32 array
}  // namespace

TEST_CASE("run_distributed: a gemm from an init tile, a bias row, or C itself, as L-B (#759)", "[cycle][dmm][run][gemm]") {
    struct Case {
        const char* name;
        std::string text;
        bool fp32;
    };
    for (const Case& k : {Case{"int8 from an int32 tile", gemm_init_program("int8", "int32", false), false},
                          Case{"int8 from an int32 bias row", gemm_init_program("int8", "int32", true), false},
                          Case{"fp32 from a tile", gemm_init_program("fp32", "fp32", false), true},
                          Case{"fp32 from a bias row", gemm_init_program("fp32", "fp32", true), true},
                          Case{"int8 onto C itself", gemm_init_program("int8", "int32", false, true), false}}) {
        CAPTURE(k.name);
        const DeviceSpecification d = k.fp32 ? fp32_deck() : deck("kpu_dmm_1x1.json");
        const dist::DistributedProgram p = dist::lang::parse_distributed(k.text);
        REQUIRE(unsupported(p, d).empty());
        const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 4));
        INFO(report(r));
        CHECK(r.ok);
    }
}

TEST_CASE("run_distributed: P1 matmul from each init, int8 and fp32, on 1x1, 2x2 and 4x4 meshes, as L-B (#759)",
          "[cycle][dmm][run][gemm][heavy]") {
    struct Mesh {
        const char* deck;
        Dim size;
    };
    for (const Mesh& m : {Mesh{"kpu_dmm_1x1.json", 16}, Mesh{"kpu_dmm_2x2.json", 32}, Mesh{"kpu_dmm_4x4.json", 64}})
        for (const bool fp32 : {false, true})
            for (const char* init : {"none", "bias", "bias-row", "accumulate"}) {
                CAPTURE(m.deck, fp32, init);
                DeviceSpecification d = deck(m.deck);
                if (fp32) ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, "fp32");
                sw::kpu::program::csp::gen::DistributedGemm g;
                g.m = g.n = g.k = m.size;
                g.tile = 16;
                g.ab_type = fp32 ? "fp32" : "int8";
                g.c_type = fp32 ? "fp32" : "int32";
                g.init = init;
                const dist::DistributedProgram p = sw::kpu::program::csp::gen::generate_distributed_gemm(g, d);
                // It reads back as it prints, through the one text form.
                const dist::DistributedProgram q = dist::lang::parse_distributed(dist::lang::print_distributed(p));
                REQUIRE(unsupported(q, d).empty());
                const DistributedRun r = run_distributed(q, d, dist::distributed_inputs(q, 6));
                INFO(report(r));
                CHECK(r.ok);
            }
}

TEST_CASE("the P1 generator refuses an unknown init, and an init that does not fit the node", "[cycle][dmm][gemm]") {
    sw::kpu::program::csp::gen::DistributedGemm g;
    g.m = g.n = g.k = 32;
    g.tile = 16;
    g.init = "zero";
    CHECK_THROWS_WITH(sw::kpu::program::csp::gen::generate_distributed_gemm(g, deck("kpu_dmm_1x1.json")),
                      ContainsSubstring("none, bias, bias-row or accumulate"));
    g.init = "bias";   // 2 x 2 tiles of C on one node as one sub-block: its accumulators fill L2, the init needs 2 more
    g.sub_rows = g.sub_cols = 2;
    CHECK_THROWS_WITH(sw::kpu::program::csp::gen::generate_distributed_gemm(g, deck("kpu_dmm_1x1.json")),
                      ContainsSubstring("L2 slots"));
    // Left to fit (M5-2b), the block runs in sub-blocks that do, and the machine computes L-B's C.
    g.sub_rows = g.sub_cols = 0;
    const auto d = deck("kpu_dmm_1x1.json");
    const auto q = sw::kpu::program::csp::gen::generate_distributed_gemm(g, d);
    const DistributedRun r = run_distributed(q, d, dist::distributed_inputs(q, 6));
    INFO(report(r));
    CHECK(r.ok);
}

TEST_CASE("M5-2b: the machine runs a node's block in sub-blocks, in either order, A staged or not", "[cycle][dmm][gemm]") {
    // 64 x 64 int8 on one node: a 4 x 4 block of C tiles in 2 x 2 sub-blocks (and 1 x 4, A staged), every tile the
    // machine leaves checked against L-B's.
    const auto d = deck("kpu_dmm_1x1_s1.json");
    for (const char* order : {"row", "col"})
        for (const bool stage : {false, true}) {
            if (stage && std::string(order) == "col") continue;
            sw::kpu::program::csp::gen::DistributedGemm g;
            g.m = g.n = g.k = 64;
            g.tile = 16;
            g.order = order;
            g.stage_a = stage;
            g.sub_rows = stage ? 1 : 2;
            g.sub_cols = stage ? 4 : 2;
            CAPTURE(order, stage);
            const auto q = sw::kpu::program::csp::gen::generate_distributed_gemm(g, d);
            const DistributedRun r = run_distributed(q, d, dist::distributed_inputs(q, 6));
            INFO(report(r));
            CHECK(r.ok);
        }
}

TEST_CASE("M5-2d: two L2 buffers compute the same C as one, and the machine runs them faster", "[cycle][dmm][gemm][l2]") {
    // The flat double-buffering test's property (the RTL's one buffer and two), on csp 2: 64 x 64 int8 on one node
    // in 1 x 1 sub-blocks, each chain whole before the next. With one buffer the next k's tiles and the next
    // chain's accumulator wait for their slot's credit; with two they are fed while the slot before is read.
    // Three and four rounds (round k mod l2_buffers) compute the same C, and are no slower than two.
    const auto d = deck("kpu_dmm_1x1_s1.json");
    Cycle cycles[5] = {0, 0, 0, 0, 0};
    for (const int bufs : {1, 2, 3, 4}) {
        sw::kpu::program::csp::gen::DistributedGemm g;
        g.m = g.n = g.k = 64;
        g.tile = 16;
        g.sub_rows = g.sub_cols = 1;
        g.l2_buffers = bufs;
        CAPTURE(bufs);
        const auto q = sw::kpu::program::csp::gen::generate_distributed_gemm(g, d);
        const DistributedRun r = run_distributed(q, d, dist::distributed_inputs(q, 6));
        INFO(report(r));
        CHECK(r.ok);   // every tile the machine leaves is L-B's
        cycles[bufs] = r.kpu_cycles;
    }
    CHECK(cycles[2] < cycles[1]);
    CHECK(cycles[3] <= cycles[2]);
    CHECK(cycles[4] <= cycles[2]);
}

namespace {
// C = relu(A B) on one node, int8 -> int32, K split kt ways (#759): the Combiner applies the epilogue as the
// array's chain ends, to the whole result.
std::string relu_program(Dim kt, const std::string& call_epi = "relu", const std::string& drain_epi = "") {
    const std::string K = std::to_string(16 * kt), n = std::to_string(kt);
    return "csp 2\nprogram erelu machine mesh(1x1) {\n"
           "  tensor A[16," + K + "] int8 tile 16x16 in;\n  tensor B[" + K + ",16] int8 tile 16x16 in;\n"
           "  tensor C[16,16] int32 tile 16x16 out;\n"
           "  channel ld : dma[0, 0] -> l3[0] slots 0, 1;\n  channel fa : bm.a[0] -> l2[0] slots 0;\n"
           "  channel fb : bm.b[0] -> l2[0] slots 1;\n  channel cc : cf[0] -> l2[0] slots 2;\n"
           "  channel dc : bm.c[0] -> l3[0] slots 2;\n  channel st : bm.N[0] -> dma[0, 0] credits 1;\n"
           "  process dma[0, 0] {\n    for k in 0.." + n + " { load A[0,k] to l3[0]:0 reads 1 via ld; load B[k,0] to l3[0]:1 reads 1 via ld; }\n"
           "    store C[0,0] via st;\n  }\n"
           "  process bm.a[0] { for k in 0.." + n + " { feed A[0,k] from l3[0]:0 to l2[0]:0 reads 1 via fa; } }\n"
           "  process bm.b[0] { for k in 0.." + n + " { feed B[k,0] from l3[0]:1 to l2[0]:1 reads 1 via fb; } }\n"
           "  process cf[0] {\n    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 merges " + std::to_string(kt - 1) +
           " reads 1 via cc" + (call_epi.empty() ? "" : " then " + call_epi) + ";\n" +
           (kt > 1 ? "    for k in 1.." + n + " { call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2; }\n" : "") +
           "  }\n  process bm.c[0] { drain C[0,0] from l2[0]:2 to l3[0]:2 reads 1 via dc" +
           (drain_epi.empty() ? "" : " then " + drain_epi) + "; }\n"
           "  process bm.N[0] { push C[0,0] from l3[0]:2 to dma[0, 0] via st; }\n}\n";
}
}  // namespace

TEST_CASE("run_distributed: the Combiner's ReLU epilogue on a whole int32 result, as L-B (#759)", "[cycle][dmm][run][gemm]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    for (const Dim kt : {Dim(1), Dim(3)}) {
        CAPTURE(kt);
        const dist::DistributedProgram p = dist::lang::parse_distributed(relu_program(kt));
        REQUIRE(unsupported(p, d).empty());
        const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 8));
        INFO(report(r));
        CHECK(r.ok);
        // The inputs make negative sums (values -4 to 4), so the ReLU clears some: with it, L-B's C differs.
        const dist::DistributedProgram q = dist::lang::parse_distributed(relu_program(kt, ""));
        dist::DistributedBehavioral with, without;
        with.run(p, dist::distributed_inputs(p, 8));
        without.run(q, dist::distributed_inputs(q, 8));
        CHECK(with.result().operand("C").values != without.result().operand("C").values);
    }
}

TEST_CASE("run_distributed: an epilogue the cycle model lacks is refused by name (#759)", "[cycle][dmm][run][gemm]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    CHECK_THAT(unsupported(dist::lang::parse_distributed(relu_program(1, "gelu")), d),
               ContainsSubstring("the cycle Combiner applies ReLU to an int32 result so far"));
    CHECK_THAT(unsupported(dist::lang::parse_distributed(relu_program(1, "", "relu")), d),
               ContainsSubstring("the BlockMover's egress vector unit is not modelled at L-CA yet"));
}

namespace {
// C = relu(A B) opened with one merge, then a vector sum merges D into it (#759): the Combiner would have applied
// the ReLU as the array's chain closed, so the merge would add to a finished tile. Or, `fresh`: C is drained and a
// vector add opens a fresh D in the same slot, which a gemm then merges into: D has no epilogue.
std::string epilogue_then_vector(bool fresh) {
    std::string s = R"(csp 2
program ev machine mesh(1x1) {
  tensor A[16,16] int8 tile 16x16 in;
  tensor B[16,16] int8 tile 16x16 in;
  tensor E[16,16] int32 tile 16x16 in;
  tensor C[16,16] int32 tile 16x16 out;
  tensor D[16,16] int32 tile 16x16 out;
  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel fx : bm.x[0] -> l2[0] slots 3;
  channel cc : cf[0] -> l2[0] slots 2;
  channel dc : bm.c[0] -> l3[0] slots 3, 4;
  channel st : bm.N[0] -> dma[0, 0] credits 1;
  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 2 via ld;
    load B[0,0] to l3[0]:1 reads 2 via ld;
    load E[0,0] to l3[0]:2 reads 1 via ld;
)";
    s += fresh ? "    store C[0,0] via st;\n    store D[0,0] via st;\n  }\n" : "    store C[0,0] via st;\n  }\n";
    s += R"(  process bm.a[0] { feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa; feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa; }
  process bm.b[0] { feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb; feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb; }
)";
    if (fresh) {
        s += R"(  process bm.x[0] { feed E[0,0] from l3[0]:2 to l2[0]:3 reads 1 via fx; }
  process cf[0] {
    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc then relu;
    call sum(l2[0]:3) to D[0,0] at l2[0]:2 merges 1 reads 1 via cc;
    call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2;
  }
  process bm.c[0] { drain C[0,0] from l2[0]:2 to l3[0]:3 reads 1 via dc; drain D[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc; }
  process bm.N[0] { push C[0,0] from l3[0]:3 to dma[0, 0] via st; push D[0,0] from l3[0]:4 to dma[0, 0] via st; }
}
)";
    } else {
        s += R"(  process bm.x[0] { feed E[0,0] from l3[0]:2 to l2[0]:3 reads 1 via fx; }
  process cf[0] {
    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 merges 2 reads 1 via cc then relu;
    call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2;
    call sum(l2[0]:3) acc l2[0]:2;
  }
  process bm.c[0] { drain C[0,0] from l2[0]:2 to l3[0]:3 reads 1 via dc; }
  process bm.N[0] { push C[0,0] from l3[0]:3 to dma[0, 0] via st; }
}
)";
    }
    return s;
}
}  // namespace

TEST_CASE("run_distributed: a merge into an epilogued result is refused; a fresh result in its slot has no epilogue (#759)",
          "[cycle][dmm][run][gemm]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const auto lb_order = [](const dist::DistributedProgram& p) {   // the order L-B ran it in, as run_distributed plans
        dist::DistributedBehavioral lb;
        lb.run(p, dist::distributed_inputs(p, 1));
        return lb.executed();
    };
    const dist::DistributedProgram merged = dist::lang::parse_distributed(epilogue_then_vector(false));
    CHECK_THROWS_WITH(plan_distributed(merged, d, lb_order(merged)), ContainsSubstring("whose result has an epilogue"));
    const dist::DistributedProgram fresh = dist::lang::parse_distributed(epilogue_then_vector(true));
    CHECK_NOTHROW(plan_distributed(fresh, d, lb_order(fresh)));
}

TEST_CASE("run_distributed: a deck's L2 rows per slot and row bytes size the node: 32-row tiles (#759)", "[cycle][dmm][run][gemm]") {
    DeviceSpecification d = deck("kpu_dmm_1x1_fp32.json");
    d.cluster->compute_tile.l2.rows_per_slot = 32;   // a 32 x 32 fp32 tile: 32 rows, each lane of 128 bytes in one row
    sw::kpu::program::csp::gen::DistributedGemm g;
    g.m = g.n = g.k = 32;
    g.tile = 32;
    g.ab_type = g.c_type = "fp32";
    g.init = "bias-row";
    const dist::DistributedProgram p = sw::kpu::program::csp::gen::generate_distributed_gemm(g, d);
    REQUIRE(unsupported(p, d).empty());
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 3));
    INFO(report(r));
    CHECK(r.ok);
    // On a 16 x 16 fp32 array the row is 64 bytes, and the tile's 128-byte lanes are refused before it runs.
    CHECK_THROWS_WITH(run_distributed(p, deck("kpu_dmm_1x1_pe16.json"), dist::distributed_inputs(p, 3)),
                      ContainsSubstring("operand A's 32 x 32 tile does not fit an L2 slot of 256 rows of 64 bytes"));
}

TEST_CASE("run_distributed: a matmul runs at L-CA on 1x1 as L-B computes it, every init, either order, staged or not",
          "[cycle][dmm][run][gen][heavy]") {
    // The native gemm generator's (M5-2a, M5-2b), as the flat generator's translated programs ran here before the flat
    // format retired (the one-format migration's M5-3b): 48^3 in 16 x 16 tiles on one node, its 3 x 3 block in
    // sub-blocks, a row or a column of them after another, or A's panel staged.
    for (const char* dtype : {"int8", "fp32"})
        for (const char* init : {"none", "bias", "bias-row", "accumulate"})
            for (const char* order : {"col", "row", "row+stage-a"}) {
                CAPTURE(dtype, init, order);
                const bool int8 = std::string(dtype) == "int8";
                DeviceSpecification d = deck("kpu_dmm_1x1_s1.json");   // its L3 holds a node's panels
                ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, dtype);
                sw::kpu::program::csp::gen::DistributedGemm g;
                g.m = g.n = g.k = 48;
                g.tile = 16;
                g.ab_type = dtype;
                g.c_type = int8 ? "int32" : "fp32";
                g.init = init;
                g.order = std::string(order) == "col" ? "col" : "row";
                g.stage_a = std::string(order) == "row+stage-a";
                // int8 sub-blocks of 1 x 3, their chains interleaved k by k in L2; fp32's one chain at a time (1 x 1), as
                // the machine keeps an fp32 reduction in the array's open chain, each product fused, as L-B computes it.
                g.sub_rows = 1;
                g.sub_cols = int8 ? 3 : 1;
                const dist::DistributedProgram p = sw::kpu::program::csp::gen::generate_distributed_gemm(g, d);
                const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 5));
                INFO(report(r));
                CHECK(r.ok);
                CHECK(r.mismatches.empty());
            }
}

TEST_CASE("run_distributed: the checked-in csp 2 matmuls run at L-CA on 1x1 as L-B computes them", "[cycle][dmm][run][csp2]") {
    // tests/program/csp2, translated once from the flat originals (M5-3a). Not here, though each agrees at L-B
    // (test_csp2_files): streamed_lowest.csp, whose 32x32 tiles do not fit the 1x1 deck's L2 slot (16 rows); the
    // linear corpus program, whose bias add the cycle Combiner does not apply yet (#794); and the LU programs, whose
    // laswp and trsms wait on LU's steps 6-7 (v0.12.0).
    for (const char* f : {"matmul_48_stage_a.csp", "matmul_32x32x32_t16.csp", "matmul_48x48x48_t16.csp",
                          "matmul_6x4x8_t2x2x4.csp", "matmul_7x5x6_t3x2x4.csp", "matmul_int8_16_t4_bias_row.csp",
                          "matmul_int8_4.csp", "matmul_int8_8_t4.csp", "matmul_int8_nested_acc.csp"}) {
        CAPTURE(f);
        std::ifstream in(std::string(KPU_SOURCE_DIR) + "/tests/program/csp2/" + f);
        REQUIRE(in.good());
        std::stringstream ss;
        ss << in.rdbuf();
        const dist::DistributedProgram p = dist::lang::parse_distributed(ss.str());
        const bool int8 = ss.str().find(" int8 ") != std::string::npos;
        const DeviceSpecification d = deck(int8 ? "kpu_dmm_1x1.json" : "kpu_dmm_1x1_fp32.json");
        const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 5));
        INFO(report(r));
        CHECK(r.ok);
        CHECK(r.mismatches.empty());
    }
}

namespace {

// A 16 x 32 int32 tile, added to itself on the Combiner: 16 lanes of 32 elements, one 128-byte L2 row each.
const char* kAddWide = R"(csp 2
program addwide machine mesh(1x1) {
  tensor X[16,32] int32 tile 16x32 in;
  tensor Y[16,32] int32 tile 16x32 out;

  channel in0 : dma[0, 0] -> l3[0] slots 0;
  channel fa0 : bm.a[0] -> l2[0] slots 0;
  channel cc0 : cf[0] -> l2[0] slots 1;
  channel dc0 : bm.c[0] -> l3[0] slots 4;
  channel st0 : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    store Y[0,0] via st0;
  }
  process bm.a[0] {
    feed X[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa0;
  }
  process cf[0] {
    call add(l2[0]:0, l2[0]:0) to Y[0,0] at l2[0]:1 reads 1 via cc0;
  }
  process bm.c[0] {
    drain Y[0,0] from l2[0]:1 to l3[0]:4 reads 1 via dc0;
  }
  process bm.N[0] {
    push Y[0,0] from l3[0]:4 to dma[0, 0] via st0;
  }
}
)";

// A gemm's A of 16 x 32 int8 (16 lanes of 2 vectors of 16 on a 16 x 16 array), drained as well: a drain writes a lane
// a row back.
const char* kGemmAndDrain = R"(csp 2
program gemmdrain machine mesh(1x1) {
  tensor X[16,32] fp32 tile 16x32 inout;
  tensor W[32,16] fp32 tile 32x16 in;
  tensor C[16,16] fp32 tile 16x16 out;

  channel in0 : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa0 : bm.a[0] -> l2[0] slots 0;
  channel fb0 : bm.b[0] -> l2[0] slots 1;
  channel cc0 : cf[0] -> l2[0] slots 2;
  channel dc0 : bm.c[0] -> l3[0] slots 4, 5;
  channel st0 : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    load W[0,0] to l3[0]:1 reads 1 via in0;
    store C[0,0] via st0;
  }
  process bm.a[0] {
    feed X[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa0;
  }
  process bm.b[0] {
    feed W[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb0;
  }
  process cf[0] {
    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc0;
  }
  process bm.c[0] {
    drain X[0,0] from l2[0]:0 to l3[0]:5 reads 0 via dc0;
    drain C[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc0;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:4 to dma[0, 0] via st0;
  }
}
)";

}  // namespace

TEST_CASE("run_distributed: only the array's operands are cut into vectors; a vector op's stay a lane an L2 row (step 1b)",
          "[cycle][dmm][run][vector]") {
    // On a 16 x 16 array, a lane of 32 elements would be 2 vectors of 16, two rows apart. The Combiner reads a lane
    // a row, so the add's operand is moved in whole, one 128-byte row a lane, and the add is L-B's.
    DeviceSpecification d = deck("kpu_dmm_1x1_s1.json");   // its 128-byte rows hold a lane of 32 int32
    const dist::DistributedProgram p = dist::lang::parse_distributed(kAddWide);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 9));
    INFO(report(r));
    CHECK(r.ok);
}

namespace {

// A 32 x 16 fp32 tile, added to itself: 32 rows of 16 elements, a row one 64-byte L2 row of the pe16 deck, whose L1
// vector buffer is 16 rows deep (its array's side, #941).
const char* kAddTall = R"(csp 2
program addtall machine mesh(1x1) {
  tensor X[32,16] fp32 tile 32x16 in;
  tensor Y[32,16] fp32 tile 32x16 out;

  channel in0 : dma[0, 0] -> l3[0] slots 0;
  channel fa0 : bm.a[0] -> l2[0] slots 0;
  channel cc0 : cf[0] -> l2[0] slots 1;
  channel dc0 : bm.c[0] -> l3[0] slots 4;
  channel st0 : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    store Y[0,0] via st0;
  }
  process bm.a[0] {
    feed X[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa0;
  }
  process cf[0] {
    call add(l2[0]:0, l2[0]:0) to Y[0,0] at l2[0]:1 reads 1 via cc0;
  }
  process bm.c[0] {
    drain Y[0,0] from l2[0]:1 to l3[0]:4 reads 1 via dc0;
  }
  process bm.N[0] {
    push Y[0,0] from l3[0]:4 to dma[0, 0] via st0;
  }
}
)";

}  // namespace

TEST_CASE("run_distributed: the L1 vector buffer is as deep as the array's side, so #910's add runs (#941)",
          "[cycle][dmm][run][vector]") {
    // #910: a 32 x 32 int32 add, 32 rows of 32 elements, deadlocked in an L1 vector buffer of 16 rows a lane, a depth
    // the node hard-coded. The buffer is the array's side now (NodeConfig::from), 128 on the s1 deck, so it fits.
    DeviceSpecification d = deck("kpu_dmm_1x1_s1.json");   // a 128 x 128 array; its 128-byte rows hold a lane of 32 int32
    CHECK(::sw::kpu::cycle::NodeConfig::from(d, 0).vector_rows == 128);
    const dist::DistributedProgram p = dist::gen::generate_distributed_add({32, 32, 32}, d);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 9));
    INFO(report(r));
    CHECK(r.ok);
}

TEST_CASE("run_distributed: a vector op of more rows than the array's side is refused, not deadlocked (#910)",
          "[cycle][dmm][run][vector]") {
    // A vector command fires only with room for all its rows, so one of more rows than the L1 vector buffer holds
    // would never fire. Until the planner decomposes it (#941), it is refused by name. A tall tile reaches it: a lane
    // is an L2 row, so a square tile's rows are never more than the side.
    DeviceSpecification d = deck("kpu_dmm_1x1_pe16.json");   // 16 x 16 fp32; a 64-byte row holds 16 fp32
    CHECK(::sw::kpu::cycle::NodeConfig::from(d, 0).vector_rows == 16);
    const dist::DistributedProgram p = dist::lang::parse_distributed(kAddTall);
    CHECK_THROWS_WITH(run_distributed(p, d, dist::distributed_inputs(p, 9)),
                      ContainsSubstring("the add into Y[0,0] has 32 rows, and the L1 vector buffer holds 16 a lane"));
    // L-B computes it: the refusal is the planner's, not the program's.
    dist::DistributedBehavioral lb;
    CHECK_NOTHROW(lb.run(p, dist::distributed_inputs(p, 9)));
}

TEST_CASE("run_distributed: a tile the array reads in several vectors a lane, also read a lane a row, is refused (step 1b)",
          "[cycle][dmm][run][gemm]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1_pe16.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(kGemmAndDrain);
    CHECK_THROWS_WITH(run_distributed(p, d, dist::distributed_inputs(p, 9)),
                      ContainsSubstring("is read by the array, cut into vectors of 16 an L2 row, and a lane a row too") &&
                          ContainsSubstring("its lanes of 32 elements are more than one vector"));
}

namespace {

// An fp32 add merged into a gemm's A, 16 x 32 (16 lanes of 2 vectors of 16 on a 16 x 16 array). A merge writes the
// residency a lane a row, so the planner would not cut it (CodeRabbit, #909); but a Feed declares no merges, so the
// program's own check (D4) refuses it first.
const char* kAccIntoA = R"(csp 2
program accintoa machine mesh(1x1) {
  tensor X[16,32] fp32 tile 16x32 in;
  tensor Y[16,32] fp32 tile 16x32 in;
  tensor W[32,16] fp32 tile 32x16 in;
  tensor C[16,16] fp32 tile 16x16 out;

  channel in0 : dma[0, 0] -> l3[0] slots 0, 1, 2;
  channel fa0 : bm.a[0] -> l2[0] slots 0, 3;
  channel fb0 : bm.b[0] -> l2[0] slots 1;
  channel cc0 : cf[0] -> l2[0] slots 2;
  channel dc0 : bm.c[0] -> l3[0] slots 4;
  channel st0 : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    load Y[0,0] to l3[0]:1 reads 1 via in0;
    load W[0,0] to l3[0]:2 reads 1 via in0;
    store C[0,0] via st0;
  }
  process bm.a[0] {
    feed X[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa0;
    feed Y[0,0] from l3[0]:1 to l2[0]:3 reads 2 via fa0;
  }
  process bm.b[0] {
    feed W[0,0] from l3[0]:2 to l2[0]:1 reads 1 via fb0;
  }
  process cf[0] {
    call add(l2[0]:3, l2[0]:3) acc l2[0]:0;
    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc0;
  }
  process bm.c[0] {
    drain C[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc0;
  }
  process bm.N[0] {
    push C[0,0] from l3[0]:4 to dma[0, 0] via st0;
  }
}
)";

}  // namespace

TEST_CASE("run_distributed: a merge into a Feed's residency, one the array reads in vectors, is refused (step 1b)",
          "[cycle][dmm][run][gemm]") {
    const DeviceSpecification d = deck("kpu_dmm_1x1_pe16.json");   // a 16 x 16 fp32 array, 64-byte rows
    const dist::DistributedProgram p = dist::lang::parse_distributed(kAccIntoA);
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 9));
    CHECK_FALSE(r.ok);
    CHECK_THAT(r.failure, ContainsSubstring("D4 slot l2[0]:0: its results expect 0 merge(s), and the program makes 1"));
}

TEST_CASE("run_distributed: the int8 array's full 64 x 64 int32 result, each row over 4 L2 rows, as L-B (#941)",
          "[cycle][dmm][run][gemm]") {
    // An L2 row holds the array's side of int8 operands, 64 bytes; a result row of 64 int32 is 256 bytes, so it takes
    // 4 consecutive rows and the row never widens. The deck's slots hold the whole result tile: 256 rows of 64 bytes,
    // 16 KiB in L3. Two C tiles a node and K of two tiles, k outer: the chains interleave, so each C tile's second
    // call merges into its partial in L2, the Combiner reading the partial's 4 rows a result row back. K's tile is 256:
    // with each mover filling a row a clock (block_mover.hpp, mover_crossing_entries), two first calls of K's tile 128
    // can end 128 clocks apart, less than the 256 a result tile takes to drain, and the program is refused
    // (test_cycle_result_drain.cpp).
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    REQUIRE(d.cluster->compute_tile.l2.row_bytes == 64);
    REQUIRE(d.cluster->compute_tile.l2.rows_per_slot == 256);
    dist::gen::DistributedGemm wide{64, 128, 512, 64};
    wide.tile_k = 256;
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm(wide, d);
    REQUIRE(unsupported(p, d).empty());
    // The plan lays C over 4 rows a lane: its Result, its merge and its Drain's Writeback are 256 rows.
    const DistributedPlan plan = plan_distributed(p, d, in_order(p));
    std::size_t results = 0, merges = 0, writebacks = 0;
    for (const L2Action& a : plan.program.nodes.at(0).l2) {
        if (a.kind == L2Action::Kind::Result) {
            CHECK(a.rows == 256);
            ++(a.merge ? merges : results);
        }
        if (a.kind == L2Action::Kind::Writeback) {
            CHECK(a.rows == 256);
            CHECK(a.span == 16);   // 16 int32 a 64-byte row
            ++writebacks;
        }
    }
    CHECK(results == 2);
    CHECK(merges == 2);
    CHECK(writebacks == 2);
    for (std::uint32_t seed : {5u, 11u}) {
        CAPTURE(seed);
        const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, seed));
        INFO(report(r));
        CHECK(r.ok);   // C in L3, L2 and DRAM is L-B's, word for word
    }
}

TEST_CASE("run_distributed: an init row and a vector op's lanes over 4 L2 rows each, read whole, as L-B (#941)",
          "[cycle][dmm][run][gemm][vector][wide]") {
    // On the int8 64 x 64 deck an int32 lane of 64 words is 4 rows of 64 bytes. An init row reads its 4 in its clock
    // (the user's, 2026-12-20), so the array's inits keep its cadence; a vector op reads a lane's 4 on 4 clocks, a row
    // a clock a side, and the L1 vector buffer holds the side's 64 lanes, whatever their width.
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    for (const std::string init : {"accumulate", "bias", "bias-row"}) {
        CAPTURE(init);
        dist::gen::DistributedGemm g{64, 128, 256, 64};
        g.tile_k = 256;   // one call a C tile, 256 clocks apart at the least: with K's tile 128 or 64 the program
                          // cannot drain, and is refused (test_cycle_result_drain.cpp)
        g.init = init;
        const dist::DistributedProgram p = dist::gen::generate_distributed_gemm(g, d);
        REQUIRE(unsupported(p, d).empty());
        const DistributedPlan plan = plan_distributed(p, d, in_order(p));
        std::size_t inits = 0;
        for (const StreamerCommand& c : plan.program.nodes[0].commands)
            if (c.init.lanes > 0) {
                CHECK(c.init.span == 4);
                CHECK(c.init.rows_read() == (init == "bias-row" ? 4u : 256u));
                ++inits;
            }
        CHECK(inits > 0);
        const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 5));
        INFO(report(r));
        CHECK(r.ok);
    }
    const auto runs = [&](const dist::DistributedProgram& p, const DeviceSpecification& dk) {
        REQUIRE(unsupported(p, dk).empty());
        const DistributedRun r = run_distributed(p, dk, dist::distributed_inputs(p, 7));
        INFO(report(r));
        CHECK(r.ok);
    };
    runs(dist::gen::generate_distributed_add({64, 64, 64}, d), d);
    runs(dist::gen::generate_distributed_rowsum({64, 64, 64}, d), d);
    runs(dist::gen::generate_distributed_box3x3({64, 64}, d), d);
    // The box filter's halos over 4 rows a lane too: one halo a pass on the 2x2, both (the second on lane C) on an
    // interior node of the 4x4.
    runs(dist::gen::generate_distributed_box3x3({128, 128}, deck("kpu_dmm_2x2.json")), deck("kpu_dmm_2x2.json"));
    runs(dist::gen::generate_distributed_box3x3({256, 256}, deck("kpu_dmm_4x4.json")), deck("kpu_dmm_4x4.json"));
}

TEST_CASE("run_distributed: a residency the array reads in vectors and a vector op reads whole stays refused (#941)",
          "[cycle][dmm][run][vector]") {
    // On the pe16 deck X's lanes of 32 fp32 are 2 vectors of 16 for the gemm, in rows 16v + m; an add reads a lane
    // whole, over 2 consecutive rows. One residency has one layout: the layout pass refuses it, now that a vector op
    // reads a lane over N rows too.
    std::string text = kGemmAndDrain;
    const auto cut = [&](const std::string& from, const std::string& to) {
        const auto at = text.find(from);
        REQUIRE(at != std::string::npos);
        text.replace(at, from.size(), to);
    };
    cut("  tensor C[16,16] fp32 tile 16x16 out;\n",
        "  tensor C[16,16] fp32 tile 16x16 out;\n  tensor Y[16,32] fp32 tile 16x32 out;\n");
    cut("channel cc0 : cf[0] -> l2[0] slots 2;", "channel cc0 : cf[0] -> l2[0] slots 2, 3;");
    cut("channel dc0 : bm.c[0] -> l3[0] slots 4, 5;", "channel dc0 : bm.c[0] -> l3[0] slots 4, 5, 6;");
    cut("    store C[0,0] via st0;\n", "    store C[0,0] via st0;\n    store Y[0,0] via st0;\n");
    // X's drain would be a lane-whole reader too: without it, the refusal is the gemm's and the add's (CodeRabbit). X is
    // read 3 times: once by the gemm, twice by add(x, x).
    cut("feed X[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa0;", "feed X[0,0] from l3[0]:0 to l2[0]:0 reads 3 via fa0;");
    cut("    drain X[0,0] from l2[0]:0 to l3[0]:5 reads 0 via dc0;\n", "");
    cut("    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc0;\n",
        "    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc0;\n"
        "    call add(l2[0]:0, l2[0]:0) to Y[0,0] at l2[0]:3 reads 1 via cc0;\n");
    cut("    drain C[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc0;\n",
        "    drain C[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc0;\n    drain Y[0,0] from l2[0]:3 to l3[0]:6 reads 1 via dc0;\n");
    cut("    push C[0,0] from l3[0]:4 to dma[0, 0] via st0;\n",
        "    push C[0,0] from l3[0]:4 to dma[0, 0] via st0;\n    push Y[0,0] from l3[0]:6 to dma[0, 0] via st0;\n");
    const DeviceSpecification d = deck("kpu_dmm_1x1_pe16.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(text);
    dist::DistributedBehavioral lb;
    REQUIRE_NOTHROW(lb.run(p, dist::distributed_inputs(p, 3)));   // the program is L-B's: the refusal is the planner's
    CHECK_THROWS_AS(run_distributed(p, d, dist::distributed_inputs(p, 3)), DistributedUnsupported);
    CHECK_THROWS_WITH(run_distributed(p, d, dist::distributed_inputs(p, 3)),
                      ContainsSubstring("X[0,0] is read by the array, cut into vectors of 16 an L2 row, and a lane a row "
                                        "too (a vector op, an init or a drain): its lanes of 32 elements are more than one "
                                        "vector"));
}

TEST_CASE("run_distributed: a gemm reading a vector op's result, laid a lane whole over N L2 rows, stays refused (#941)",
          "[cycle][dmm][run][gemm]") {
    // Y = X + X is 16 x 32 fp32: the Combiner writes each lane over 2 rows of 64 bytes. A gemm reads its A in vectors of
    // 16, in rows 16v + m: another layout. The array reads only Feeds from L3, laid for it, so it stays refused.
    std::string text = kGemmAndDrain;
    const auto cut = [&](const std::string& from, const std::string& to) {
        const auto at = text.find(from);
        REQUIRE(at != std::string::npos);
        text.replace(at, from.size(), to);
    };
    cut("  tensor C[16,16] fp32 tile 16x16 out;\n",
        "  tensor C[16,16] fp32 tile 16x16 out;\n  tensor Y[16,32] fp32 tile 16x32 out;\n");
    cut("channel cc0 : cf[0] -> l2[0] slots 2;", "channel cc0 : cf[0] -> l2[0] slots 2, 3;");
    cut("feed X[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa0;", "feed X[0,0] from l3[0]:0 to l2[0]:0 reads 3 via fa0;");
    cut("    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc0;\n",
        "    call add(l2[0]:0, l2[0]:0) to Y[0,0] at l2[0]:3 reads 1 via cc0;\n"
        "    call gemm(l2[0]:3, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc0;\n");
    const DeviceSpecification d = deck("kpu_dmm_1x1_pe16.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(text);
    CHECK_THROWS_AS(run_distributed(p, d, dist::distributed_inputs(p, 3)), DistributedUnsupported);
    CHECK_THROWS_WITH(run_distributed(p, d, dist::distributed_inputs(p, 3)),
                      ContainsSubstring("a gemm reads l2[0]:3, a gemm's result: the PE array's operands are fed from L3"));
}

TEST_CASE("run_distributed: an operand the array reads cut into vectors, still held at the end, is checked by its rows "
          "v*D + lane (#941)",
          "[cycle][dmm][run][gemm]") {
    // A of 16 x 32 fp32 on the pe16 deck: 16 lanes of 2 vectors of 16, lane m's vector v in row 16v + m. Fed held
    // (reads 0) and read by the gemm, it stays in L2 after the run, and the run's L2 check reads it by its vectors' rows, not as
    // a lane over consecutive rows (CodeRabbit, #950).
    std::string text = kGemmAndDrain;
    const auto cut = [&](const std::string& from, const std::string& to) {
        const auto at = text.find(from);
        REQUIRE(at != std::string::npos);
        text.replace(at, from.size(), to);
    };
    cut("    drain X[0,0] from l2[0]:0 to l3[0]:5 reads 0 via dc0;\n", "");
    cut("feed X[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa0;", "feed X[0,0] from l3[0]:0 to l2[0]:0 reads 0 via fa0;");
    const DeviceSpecification d = deck("kpu_dmm_1x1_pe16.json");
    const dist::DistributedProgram p = dist::lang::parse_distributed(text);
    REQUIRE(unsupported(p, d).empty());
    const DistributedRun r = run_distributed(p, d, dist::distributed_inputs(p, 9));
    INFO(report(r));
    CHECK(r.ok);
}

TEST_CASE("run_distributed: a matmul whose result tiles outrun the L2's writes is refused before it runs (#1018)",
          "[cycle][dmm][run][gemm]") {
    // 128 cubed on the 1x1 int8 64 x 64 deck, K's tile 64: four C tiles, each reduced in two calls merged in L2, so a
    // 64 x 64 int32 result tile (256 L2 rows) ends every 64 clocks, and the deck's 4 banks at 250 MHz take one L2 row a
    // clock. Before the check, the run faulted at cycle 1450: column 0's north FIFO overflowed its 64 results.
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    dist::gen::DistributedGemm g{128, 128, 128, 64};
    g.tile_k = 64;
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm(g, d);
    const std::string why = receiver_refusal(p, d);
    CHECK_THAT(why, ContainsSubstring("node 0's command 3's result tile (64 x 64, K = 64)"));
    CHECK_THAT(why, ContainsSubstring("north FIFO, which holds 64"));
    CHECK_THROWS_AS(run_distributed(p, d, dist::distributed_inputs(p, 7)), DistributedUnsupported);
    // K's tile 128: one call a C tile, so a tile ends every 128 clocks. The deck's L2 still falls behind (it faulted at
    // cycle 2374), and an L2 that takes a result row a clock (16 banks) keeps up: not refused, and the run gives L-B's C.
    dist::gen::DistributedGemm g128{128, 128, 128, 64};
    g128.tile_k = 128;
    const dist::DistributedProgram q = dist::gen::generate_distributed_gemm(g128, d);
    CHECK_THAT(receiver_refusal(q, d), ContainsSubstring("north FIFO, which holds 64"));
    DeviceSpecification wide = d;
    wide.cluster->compute_tile.l2.banks = 16;
    wide.l2.banks_per_tile = 16;   // the mesh's view of it, derived from the cluster
    CHECK(receiver_refusal(q, wide).empty());
    const DistributedRun r = run_distributed(q, wide, dist::distributed_inputs(q, 7));
    INFO(report(r));
    CHECK(r.ok);
}

TEST_CASE("operand_ready: a Move waits for its own mover's Moves only (#1018, CodeRabbit on #1020)",
          "[cycle][dmm][run][gemm]") {
    // A 256-row Move on mover 0, then a 1-row Move on mover 1: the program lists them in that order, but the movers run
    // side by side, so the second can be in L2 as soon as its own row is, and the command reading it can fire then.
    const DeviceSpecification d = deck("kpu_dmm_1x1.json");
    const NodeConfig c = NodeConfig::from(d, 0);
    using sw::kpu::isa::MatrixID;
    const TileID big{MatrixID::A, 0, 0, 0}, small{MatrixID::B, 0, 0, 0};
    NodeProgram prog;
    L2Action m0, m1;
    m0.kind = m1.kind = L2Action::Kind::Move;
    m0.slot = 0, m0.tile = big, m0.rows = 256, m0.mover = 0;
    m1.slot = 2, m1.tile = small, m1.rows = 1, m1.mover = 1;
    prog.l2 = {m0, m1};
    StreamerCommand k;
    k.b = StreamerCommand::Operand{2, small, 0, 1};
    k.k = 1;
    StreamerCommand ka = k;
    ka.b = StreamerCommand::Operand{};
    ka.a = StreamerCommand::Operand{0, big, 0, 1};
    prog.commands = {k, ka};
    const std::vector<std::int64_t> ready = operand_ready(prog, c, DmmOptions{});
    REQUIRE(ready.size() == 2);
    CHECK(ready[0] <= 2);     // its one row, at the mover's fill of 4 entries every 7 clocks
    CHECK(ready[1] >= 256);   // 256 rows at no more than a row a clock
}

TEST_CASE("operand_ready: a Move's bound takes the mover's ceiling, not the bus's beats a row (#1018, CodeRabbit on #1020)",
          "[cycle][dmm][run][gemm]") {
    // 256-byte L2 rows and a 64-byte bus: a row of a dense Move can need only one beat of source bytes, so the mover can
    // fill a row a clock, and the crossing (4 entries every 7 clocks) is what holds a 64-row Move: 112 clocks, not the
    // 256 that four beats a row would give.
    NodeConfig c = NodeConfig::from(deck("kpu_dmm_1x1.json"), 0);
    c.l2.row_bytes = 256;
    c.mover_bytes = 64;
    using sw::kpu::isa::MatrixID;
    const TileID t{MatrixID::A, 0, 0, 0};
    NodeProgram prog;
    L2Action m;
    m.kind = L2Action::Kind::Move;
    m.slot = 0, m.tile = t, m.rows = 64, m.mover = 0;
    prog.l2 = {m};
    StreamerCommand k;
    k.a = StreamerCommand::Operand{0, t, 0, 1};
    k.k = 1;
    prog.commands = {k};
    const std::vector<std::int64_t> ready = operand_ready(prog, c, DmmOptions{});
    REQUIRE(ready.size() == 1);
    CHECK(ready[0] <= 112);
}
