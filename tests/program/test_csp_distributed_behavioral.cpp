// ============================================================================
// tests/program/test_csp_distributed_behavioral.cpp
// L-B for programs bound to a mesh (#606; docs/plans/distributed-csp-programs.md §3.3): the samples run with
// real values and reproduce the tile-op kernels' result bit for bit (D6); credits bound every channel; the
// result does not depend on the order the processes are listed in; and a program that cannot finish
// is reported with its stuck processes (D5). LU bound to a mesh (getrf, laswp, trsm_ll, trsm_ur, gemm_sub,
// the pivot travelling with its factored tile) reproduces the flat machine's LU bit for bit.
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

using namespace sw::kpu::program;
using namespace sw::kpu::program::csp;
using sw::kpu::program::csp::lang::parse_distributed;
using Catch::Matchers::ContainsSubstring;

namespace {

const char* kDir = "tests/program/csp/distributed/";

std::string read_file(const std::string& name) {
    std::ifstream in(std::string(kDir) + name, std::ios::binary);
    REQUIRE(in.good());
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

std::string with(std::string t, const std::string& from, const std::string& to) {
    const auto at = t.find(from);
    REQUIRE(at != std::string::npos);
    t.replace(at, from.size(), to);
    return t;
}

// The tile-op reference: the same kernels on the whole operands, C := sum over k of A[i,k] . B[k,j].
TileProgram gemm_reference(const TileProgram& inputs, Dim kt) {
    TileProgram ref = inputs;
    for (Dim k = 0; k < kt; ++k) {
        TileOp op;
        op.kind = TileOpKind::MatMulAccum;
        op.inputs = {TileCoord{"A", 0, k}, TileCoord{"B", k, 0}};
        op.outputs = {TileCoord{"C", 0, 0}};
        TileKernelState st;
        apply(ref, op, st);
    }
    return ref;
}

// The flat machine's LU on the whole operand, in its order (kpu-csp-gen --algo lu): the tile-op kernels, the pivot
// search confined to the diagonal tile, the swaps replayed on the rest of its row of tiles.
TileProgram lu_reference(const TileProgram& inputs, Dim nt) {
    TileProgram ref = inputs;
    TileKernelState st;
    const auto run = [&](TileOpKind kind, std::vector<TileCoord> in, TileCoord out, Dim k, float alpha = 1.0f) {
        TileOp op;
        op.kind = kind;
        op.inputs = std::move(in);
        op.outputs = {out};
        op.pivot_slot = static_cast<int>(k);
        op.alpha = alpha;
        apply(ref, op, st);
    };
    for (Dim k = 0; k < nt; ++k) {
        run(TileOpKind::LuDiagFactor, {}, TileCoord{"A", k, k}, k);
        for (Dim g = 0; g < nt; ++g)
            if (g != k) run(TileOpKind::PivotApply, {}, TileCoord{"A", k, g}, k);
        for (Dim j = k + 1; j < nt; ++j) run(TileOpKind::TrsmLowerLeft, {TileCoord{"A", k, k}}, TileCoord{"A", k, j}, k);
        for (Dim i = k + 1; i < nt; ++i) run(TileOpKind::TrsmUpperRight, {TileCoord{"A", k, k}}, TileCoord{"A", i, k}, k);
        for (Dim i = k + 1; i < nt; ++i)
            for (Dim j = k + 1; j < nt; ++j)
                run(TileOpKind::MatMulAccum, {TileCoord{"A", i, k}, TileCoord{"A", k, j}}, TileCoord{"A", i, j}, k, -1.0f);
    }
    // The mesh program stores its last versions as LU.
    TileProgram want("want");
    TensorOperand lu = ref.operand("A");
    lu.name = "LU";
    want.add_operand(lu);
    return want;
}

std::string replace_all(std::string t, const std::string& from, const std::string& to) {
    for (auto at = t.find(from); at != std::string::npos; at = t.find(from, at + to.size())) t.replace(at, from.size(), to);
    return t;
}

} // namespace

TEST_CASE("one vector, hop by hop: it lands at node 3 with DRAM's values, and every slot it left is free",
          "[program][csp][distributed][behavioral]") {
    const DistributedProgram p = parse_distributed(read_file("vector_to_node3.dcsp"));
    const TileProgram in = distributed_inputs(p);
    DistributedBehavioral lb;
    const auto sum = lb.run(p, in);
    CHECK(sum.actions == 3);
    const auto at3 = lb.slot(SlotRef{SlotRef::Pool::L3, 3, 0});
    REQUIRE(at3.has_value());
    CHECK(at3->first == "A[0,0]");
    CHECK(at3->second == extract_tile(in.operand("A"), 0, 0));
    CHECK_FALSE(lb.slot(SlotRef{SlotRef::Pool::L3, 0, 0}).has_value());      // read once: freed
    CHECK_FALSE(lb.slot(SlotRef{SlotRef::Pool::L3, 1, 0}).has_value());
}

TEST_CASE("one gemm tile on node 1 reproduces the tile-op kernels bit for bit (D6)", "[program][csp][distributed][behavioral]") {
    const DistributedProgram p = parse_distributed(read_file("gemm_one_tile_node1.dcsp"));
    const TileProgram in = distributed_inputs(p);
    DistributedBehavioral lb;
    const auto sum = lb.run(p, in);
    CHECK(sum.calls == 1);
    CHECK(compare_values(lb.result(), gemm_reference(in, 1)).empty());
    // A wrong reference is reported at its first differing element.
    TileProgram off = gemm_reference(in, 1);
    off.operand("C").set_value(3, 5, off.operand("C").value(3, 5) + 1);
    CHECK_THAT(compare_values(lb.result(), off), ContainsSubstring("C(3, 5) is"));
}

TEST_CASE("a K-split gemm: credits make the loads wait, merges make the drain wait", "[program][csp][distributed][behavioral]") {
    const DistributedProgram p = parse_distributed(read_file("gemm_ksplit_node0.dcsp"));
    const TileProgram in = distributed_inputs(p, 3);
    DistributedBehavioral lb;
    const auto sum = lb.run(p, in);
    CHECK(sum.calls == 2);
    CHECK(sum.peak_live <= 5);                                 // two L3 load slots, the drain's, L2's
    CHECK(compare_values(lb.result(), gemm_reference(in, 2)).empty());
}

TEST_CASE("the result does not depend on the order the processes are listed in", "[program][csp][distributed][behavioral]") {
    DistributedProgram p = parse_distributed(read_file("gemm_ksplit_node0.dcsp"));
    const TileProgram in = distributed_inputs(p, 7);
    const TileProgram want = gemm_reference(in, 2);
    std::sort(p.processes.begin(), p.processes.end(), [](const MeshProcess& a, const MeshProcess& b) { return b.id < a.id; });
    for (int i = 0; i < 6; ++i) {
        std::rotate(p.processes.begin(), p.processes.begin() + 1, p.processes.end());
        DistributedBehavioral lb;
        lb.run(p, in);
        INFO("rotation " << i);
        CHECK(compare_values(lb.result(), want).empty());
    }
}

TEST_CASE("a program that cannot finish is a deadlock, naming every stuck process (D5)", "[program][csp][distributed][behavioral]") {
    // A second push from a residency its one read already freed: the tile never arrives again.
    const std::string t = with(read_file("vector_to_node3.dcsp"),
                               "    push A[0,0] from l3[1]:0 to l3[3]:0 reads 0 via s13;     // held at node 3 to the end\n",
                               "    push A[0,0] from l3[1]:0 to l3[3]:0 reads 1 via s13;\n"
                               "    push A[0,0] from l3[1]:0 to l3[3]:0 reads 0 via s13;\n");
    DistributedBehavioral lb;
    const DistributedProgram p = parse_distributed(t);
    try {
        lb.run(p, distributed_inputs(p));
        FAIL("no deadlock reported");
    } catch (const DistributedDeadlock& e) {
        REQUIRE(e.stuck().size() == 1);
        CHECK_THAT(e.stuck()[0], ContainsSubstring("bm.S[1], line 22: its source l3[1]:0 holds nothing yet"));
        CHECK_THAT(std::string(e.what()), ContainsSubstring("deadlock (D5)"));
    }
    // A drain that never sees its merges: the accumulating call was left out.
    const DistributedProgram q = parse_distributed(with(read_file("gemm_ksplit_node0.dcsp"),
                                                        "    call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2;\n", ""));
    try {
        lb.run(q, distributed_inputs(q));
        FAIL("no deadlock reported");
    } catch (const DistributedDeadlock& e) {
        bool drain = false;
        for (const std::string& s : e.stuck()) drain |= s.find("bm.c[0]") != std::string::npos &&
                                                        s.find("still expects 1 merge(s)") != std::string::npos;
        CHECK(drain);
    }
    // A store waiting for a tile its channel delivers second.
    const std::string two = with(with(read_file("gemm_one_tile_node1.dcsp"), "store C[0,0] via st;", "store C[0,0] via st;\n    store C[0,0] via st;"),
                                 "credits 2", "credits 2");
    const DistributedProgram r = parse_distributed(two);
    CHECK_THROWS_AS(lb.run(r, distributed_inputs(r)), DistributedDeadlock);
}

TEST_CASE("a program that ends with a residency still expecting reads is refused", "[program][csp][distributed][behavioral]") {
    const DistributedProgram p = parse_distributed(with(read_file("vector_to_node3.dcsp"),
                                                        "load A[0,0] to l3[0]:0 reads 1", "load A[0,0] to l3[0]:0 reads 2"));
    DistributedBehavioral lb;
    CHECK_THROWS_WITH(lb.run(p, distributed_inputs(p)),
                      ContainsSubstring("ends with A[0,0] in l3[0]:0 still expecting 1 read(s), so its credit never returns"));
}

TEST_CASE("a program that ends with a tile in a store buffer that no store took is refused (CodeRabbit, local review of "
          "#795 PR 1)", "[program][csp][distributed][behavioral]") {
    const DistributedProgram p = parse_distributed(with(read_file("gemm_one_tile_node1.dcsp"), "    store C[0,0] via st;\n", ""));
    DistributedBehavioral lb;
    CHECK_THROWS_WITH(lb.run(p, distributed_inputs(p)),
                      ContainsSubstring("ends with 1 tile(s) in channel st's store buffer (C[0,0] first), which no store took"));
}

TEST_CASE("ActionValues keeps nothing of the program it was reset with, and refuses what L-B refuses (CodeRabbit, local "
          "review of #795 PR 1)", "[program][csp][distributed][behavioral]") {
    const std::string text = read_file("gemm_one_tile_node1.dcsp");
    const TileProgram in = distributed_inputs(parse_distributed(text));
    ActionValues v;
    v.reset(parse_distributed(text), in);   // a temporary: its channels are copied, not pointed at
    const DistributedProgram p = parse_distributed(text);
    const MeshAction* store = nullptr;
    for (const MeshAction& a : p.actions)
        if (a.kind == MeshAction::Kind::Store) store = &a;
    REQUIRE(store);
    CHECK(v.wait_reason(*store) == "channel st has delivered nothing yet");
    // A getrf without its pivot result is refused at reset, before any action runs on the state.
    const std::string lu = R"(csp 2
program g machine mesh(1x1) {
  tensor A[4,4] fp32 tile 4x4 in;
  tensor LU[4,4] fp32 tile 4x4 out;
  channel ld : dma[0, 0] -> l3[0] slots 0;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel cc : cf[0] -> l2[0] slots 1;
  channel dc : bm.c[0] -> l3[0] slots 1;
  channel st : bm.N[0] -> dma[0, 0] credits 1;
  process dma[0, 0] { load A[0,0] to l3[0]:0 reads 1 via ld; store LU[0,0] via st; }
  process bm.a[0] { feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa; }
  process cf[0] { call getrf(l2[0]:0) to LU[0,0] at l2[0]:1 reads 1 via cc; }
  process bm.c[0] { drain LU[0,0] from l2[0]:1 to l3[0]:1 reads 1 via dc; }
  process bm.N[0] { push LU[0,0] from l3[0]:1 to dma[0, 0] via st; }
}
)";
    const DistributedProgram g = parse_distributed(lu);
    ActionValues w;
    CHECK_THROWS_WITH(w.reset(g, distributed_inputs(g)), ContainsSubstring("getrf writes two results, the factors and the pivot"));
}

TEST_CASE("L-B refuses what it cannot run: an unknown tile function, an operand without values", "[program][csp][distributed][behavioral]") {
    const DistributedProgram p = parse_distributed(with(read_file("gemm_one_tile_node1.dcsp"), "call gemm(", "call conv("));
    DistributedBehavioral lb;
    CHECK_THROWS_WITH(lb.run(p, distributed_inputs(p)), ContainsSubstring("tile function 'conv' is not one L-B runs on a mesh yet"));
    const DistributedProgram g = parse_distributed(read_file("gemm_one_tile_node1.dcsp"));
    TileProgram partial("x");
    CHECK_THROWS_WITH(lb.run(g, partial), ContainsSubstring("no values for operand A"));
}

TEST_CASE("merges print and read back, and only a result expects them", "[program][csp][distributed][behavioral]") {
    const DistributedProgram p = parse_distributed(read_file("gemm_ksplit_node0.dcsp"));
    const std::string once = lang::print_distributed(p);
    CHECK_THAT(once, ContainsSubstring("to C[0,0] at l2[0]:2 merges 1 reads 1 via cc;"));
    CHECK(lang::print_distributed(parse_distributed(once)) == once);
    DistributedProgram bad = p;
    bad.actions[0].merges = 1;                                 // a load
    CHECK_THAT(validate_structure(bad), ContainsSubstring("only a call that opens a result expects merges"));
}

TEST_CASE("without merges, the drain would take the partial: the accumulation then has no result", "[program][csp][distributed][behavioral]") {
    const DistributedProgram p = parse_distributed(with(read_file("gemm_ksplit_node0.dcsp"), " merges 1 reads 1", " reads 1"));
    DistributedBehavioral lb;
    try {
        lb.run(p, distributed_inputs(p));
        FAIL("the partial was drained and nothing noticed");
    } catch (const DistributedDeadlock& e) {
        bool acc = false;
        for (const std::string& s : e.stuck()) acc |= s.find("cf[0]") != std::string::npos && s.find("is not live yet") != std::string::npos;
        CHECK(acc);
    }
}

// ---- regressions from the review of #633

namespace {

// Z := X . Y (+ Z when accumulating), on separate one-tile operands: the reference for the calls below.
void mm(TileProgram& t, const char* x, const char* y, const char* z) {
    TileOp op;
    op.kind = TileOpKind::MatMulAccum;
    op.inputs = {TileCoord{x, 0, 0}, TileCoord{y, 0, 0}};
    op.outputs = {TileCoord{z, 0, 0}};
    TileKernelState st;
    apply(t, op, st);
}

const char* kOverlap = R"(csp 2
program overlap machine mesh(1x1) {
  tensor A[4,4] fp32 tile 4x4 inout;
  tensor B[4,4] fp32 tile 4x4 in;
  tensor C[4,4] fp32 tile 4x4 out;
  channel ld : dma[0, 0] -> l3[0] slots 0, 1;
  channel fa : bm.a[0] -> l2[0] slots 0;
  channel fb : bm.b[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2, 3;
  channel dc : bm.c[0] -> l3[0] slots 2, 3;
  channel st : bm.N[0] -> dma[0, 0] credits 2;
  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via ld;
    load B[0,0] to l3[0]:1 reads 1 via ld;
    store A[0,0] via st;
    store C[0,0] via st;
  }
  process bm.a[0] { feed A[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa; }
  process bm.b[0] { feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb; }
  process cf[0] {
    call gemm(l2[0]:0, l2[0]:1) to A[0,0] at l2[0]:2 reads 2 via cc;
    call gemm(l2[0]:2, l2[0]:0) to C[0,0] at l2[0]:3 reads 1 via cc;
  }
  process bm.c[0] {
    drain A[0,0] from l2[0]:2 to l3[0]:2 reads 1 via dc;
    drain C[0,0] from l2[0]:3 to l3[0]:3 reads 1 via dc;
  }
  process bm.N[0] {
    push A[0,0] from l3[0]:2 to dma[0, 0] via st;
    push C[0,0] from l3[0]:3 to dma[0, 0] via st;
  }
}
)";

} // namespace

TEST_CASE("a call's inputs and result never share storage", "[program][csp][distributed][behavioral]") {
    // A' := A . B into A's own coordinate, then C := A' . A: an output naming its input's tile, and
    // two versions of A[0,0] as one call's two operands.
    const DistributedProgram p = parse_distributed(kOverlap);
    const TileProgram in = distributed_inputs(p, 2);
    DistributedBehavioral lb;
    lb.run(p, in);
    TileProgram ref("ref");
    for (const char* n : {"a", "b", "a1", "c"}) {
        TensorOperand o(n, 4, 4, 4, 4);
        if (std::string(n) == "a") o.values = in.operand("A").values;
        if (std::string(n) == "b") o.values = in.operand("B").values;
        ref.add_operand(o);
    }
    mm(ref, "a", "b", "a1");
    mm(ref, "a1", "a", "c");
    CHECK(lb.result().operand("A").values == ref.operand("a1").values);
    CHECK(lb.result().operand("C").values == ref.operand("c").values);
}

TEST_CASE("an accumulator that shares an input's coordinate keeps both values", "[program][csp][distributed][behavioral]") {
    // A' := B . B, then A' += A . B, where A' is A[0,0]'s coordinate and A[0,0] is an operand.
    std::string t = kOverlap;
    const auto cut = [&](const std::string& from, const std::string& to) { t = with(t, from, to); };
    cut("feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb;", "feed B[0,0] from l3[0]:1 to l2[0]:1 reads 3 via fb;");
    cut("feed A[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa;", "feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa;");
    cut("    call gemm(l2[0]:0, l2[0]:1) to A[0,0] at l2[0]:2 reads 2 via cc;\n"
        "    call gemm(l2[0]:2, l2[0]:0) to C[0,0] at l2[0]:3 reads 1 via cc;\n",
        "    call gemm(l2[0]:1, l2[0]:1) to A[0,0] at l2[0]:2 merges 1 reads 1 via cc;\n"
        "    call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2;\n");
    cut("    drain C[0,0] from l2[0]:3 to l3[0]:3 reads 1 via dc;\n", "");
    cut("    push C[0,0] from l3[0]:3 to dma[0, 0] via st;\n", "");
    cut("    store C[0,0] via st;\n", "");
    const DistributedProgram p = parse_distributed(t);
    const TileProgram in = distributed_inputs(p, 4);
    DistributedBehavioral lb;
    lb.run(p, in);
    TileProgram ref("ref");
    for (const char* n : {"a", "b", "z"}) {
        TensorOperand o(n, 4, 4, 4, 4);
        if (std::string(n) == "a") o.values = in.operand("A").values;
        if (std::string(n) == "b") o.values = in.operand("B").values;
        ref.add_operand(o);
    }
    mm(ref, "b", "b", "z");
    mm(ref, "a", "b", "z");
    CHECK(lb.result().operand("A").values == ref.operand("z").values);

    // The same slot twice in one call is two reads: a residency with one is refused by name.
    const DistributedProgram short_of = parse_distributed(with(t, "reads 3 via fb;", "reads 1 via fb;"));
    CHECK_THROWS_WITH(lb.run(short_of, distributed_inputs(short_of)),
                      ContainsSubstring("the call reads l2[0]:1 2 times, but its residency (B[0,0]) has 1 read(s) left"));
}

TEST_CASE("LU bound to a 2x2 mesh reproduces the flat machine's LU bit for bit (D6)", "[program][csp][distributed][behavioral][lu]") {
    const DistributedProgram p = parse_distributed(read_file("lu_2x2_64_cyclic.dcsp"));
    const TileProgram in = distributed_inputs(p);
    DistributedBehavioral lb;
    const auto sum = lb.run(p, in);
    CHECK(sum.calls == 4 + 6 + 6 + 14);                        // getrf, trsm_ll, trsm_ur, gemm_sub (laswp is a feed)
    CHECK(compare_values(lb.result(), lu_reference(in, 4)).empty());
}

TEST_CASE("LU bound to a 4x4 mesh, through its interior nodes, reproduces the flat machine's LU (D6)",
          "[program][csp][distributed][behavioral][lu]") {
    const DistributedProgram p = parse_distributed(read_file("lu_4x4_64.dcsp"));
    for (std::uint64_t seed : {1u, 5u}) {
        const TileProgram in = distributed_inputs(p, seed);
        DistributedBehavioral lb;
        lb.run(p, in);
        INFO("seed " << seed);
        CHECK(compare_values(lb.result(), lu_reference(in, 4)).empty());
    }
}

TEST_CASE("LU's result does not depend on the order the processes are listed in", "[program][csp][distributed][behavioral][lu]") {
    DistributedProgram p = parse_distributed(read_file("lu_2x2_64_cyclic.dcsp"));
    const TileProgram in = distributed_inputs(p, 3);
    const TileProgram want = lu_reference(in, 4);
    std::reverse(p.processes.begin(), p.processes.end());
    for (int i = 0; i < 4; ++i) {
        std::rotate(p.processes.begin(), p.processes.begin() + 7, p.processes.end());
        DistributedBehavioral lb;
        lb.run(p, in);
        INFO("rotation " << i);
        CHECK(compare_values(lb.result(), want).empty());
    }
}

TEST_CASE("getrf writes its pivot as a tile, which laswp and trsm_ll read (lu-at-lca step 3)",
          "[program][csp][distributed][behavioral][lu]") {
    const std::string t = read_file("lu_2x2_64_cyclic.dcsp");
    DistributedBehavioral lb;
    // getrf always writes the pivot; no other call writes a second result.
    const DistributedProgram one = parse_distributed(with(t, "to LU[0,0] at l2[0]:2 reads 1, P[0] at l2[0]:3 reads 1 via cc0;",
                                                          "to LU[0,0] at l2[0]:2 reads 1 via cc0;"));
    CHECK_THROWS_WITH(lb.run(one, distributed_inputs(one)), ContainsSubstring("getrf writes two results, the factors and the pivot"));
    const DistributedProgram two = parse_distributed(with(t, "call trsm_ur(LU[0,0] at l2[0]:4, A[2,0] at l2[0]:0) to A1[2,0] at l2[0]:3 reads 1 via cc0;",
                                                          "call trsm_ur(LU[0,0] at l2[0]:4, A[2,0] at l2[0]:0) to A1[2,0] at l2[0]:3 reads 1, P[1] at l2[0]:2 reads 1 via cc0;"));
    CHECK_THROWS_WITH(lb.run(two, distributed_inputs(two)), ContainsSubstring("trsm_ur writes one result; only getrf writes a second"));
    // A pivot tile is an int32 vector tile as tall as the tile it permutes: P declared fp32 is refused at getrf.
    const DistributedProgram fp = parse_distributed(with(t, "vector P[64] int32 tile 16 temp;", "vector P[64] fp32 tile 16 temp;"));
    CHECK_THROWS_WITH(lb.run(fp, distributed_inputs(fp)),
                      ContainsSubstring("a pivot tile is an int32 vector tile of 16 entries, and P[0,0] is fp32 16x1"));
}

TEST_CASE("a pivot entry names a row at or below its own, in the tile", "[program][csp][distributed][behavioral][lu]") {
    // On one node: P comes from DRAM (an in vector), not from a getrf, so its entries are whatever DRAM holds.
    const char* kSwap = R"(csp 2
program swap machine mesh(1x1) {
  tensor X[4,4] fp32 tile 4x4 in;
  vector P[4] int32 tile 4 in;
  tensor Y[4,4] fp32 tile 4x4 out;
  channel in0 : dma[0, 0] -> l3[0] slots 0, 1;
  channel fx : bm.x[0] -> l2[0] slots 0;
  channel fa : bm.a[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2;
  channel dc : bm.c[0] -> l3[0] slots 2;
  channel st : bm.N[0] -> dma[0, 0] credits 1;
  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    load P[0] to l3[0]:1 reads 1 via in0;
    store Y[0,0] via st;
  }
  process bm.x[0] { feed X[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fx; }
  process bm.a[0] { feed P[0] from l3[0]:1 to l2[0]:1 reads 1 via fa; }
  process cf[0] { call laswp(l2[0]:1, l2[0]:0) to Y[0,0] at l2[0]:2 reads 1 via cc; }
  process bm.c[0] { drain Y[0,0] from l2[0]:2 to l3[0]:2 reads 1 via dc; }
  process bm.N[0] { push Y[0,0] from l3[0]:2 to dma[0, 0] via st; }
}
)";
    const DistributedProgram p = parse_distributed(kSwap);
    TileProgram in = distributed_inputs(p);
    TensorOperand& piv = in.operand("P");
    for (const auto& [entries, ok] : std::vector<std::pair<std::vector<int>, bool>>{
             {{2, 1, 3, 3}, true}, {{0, 1, 2, 3}, true}, {{1, 0, 2, 3}, false}, {{0, 1, 2, 4}, false}, {{-1, 1, 2, 3}, false}}) {
        for (Dim r = 0; r < 4; ++r) piv.set_value(r, 0, entries[r]);
        INFO(entries[0] << " " << entries[1] << " " << entries[2] << " " << entries[3]);
        DistributedBehavioral lb;
        if (!ok) {
            CHECK_THROWS_WITH(lb.run(p, in), ContainsSubstring("pivot P[0,0]'s entry"));
            continue;
        }
        lb.run(p, in);
        // Y is X with rows swapped in order: d with P[d], for d = 0, 1, 2, 3.
        std::vector<Dim> row = {0, 1, 2, 3};
        for (Dim d = 0; d < 4; ++d) std::swap(row[d], row[static_cast<Dim>(entries[d])]);
        for (Dim r = 0; r < 4; ++r)
            for (Dim c = 0; c < 4; ++c) CHECK(lb.result().operand("Y").at(r, c) == in.operand("X").at(row[r], c));
    }
}

TEST_CASE("LU's tile functions compute in fp32 and refuse another number system", "[program][csp][distributed][behavioral][lu]") {
    const DistributedProgram p = parse_distributed(replace_all(read_file("lu_2x2_64_cyclic.dcsp"), " fp32 tile", " int32 tile"));
    DistributedBehavioral lb;
    CHECK_THROWS_WITH(lb.run(p, distributed_inputs(p)), ContainsSubstring("getrf computes in fp32, and LU[0,0] is int32"));
}

TEST_CASE("an LU call writes a finished result: no acc form, and no merges", "[program][csp][distributed][behavioral][lu]") {
    const std::string t = read_file("lu_2x2_64_cyclic.dcsp");
    DistributedBehavioral lb;
    // getrf's acc form would wait for a result expecting merges: refused before the run, not a deadlock.
    const DistributedProgram acc = parse_distributed(with(t, "call getrf(A[0,0] at l2[0]:0) to LU[0,0] at l2[0]:2 reads 1, P[0] at l2[0]:3 reads 1 via cc0;",
                                                          "call getrf(A[0,0] at l2[0]:0) acc l2[0]:2;"));
    CHECK_THROWS_WITH(lb.run(acc, distributed_inputs(acc)), ContainsSubstring("getrf writes a fresh result; it does not accumulate"));
    // A merge into a getrf result would change the values its pivot describes.
    const DistributedProgram merged = parse_distributed(with(t, "call getrf(A[0,0] at l2[0]:0) to LU[0,0] at l2[0]:2 reads 1, P[0]",
                                                             "call getrf(A[0,0] at l2[0]:0) to LU[0,0] at l2[0]:2 merges 1 reads 1, P[0]"));
    CHECK_THROWS_WITH(lb.run(merged, distributed_inputs(merged)), ContainsSubstring("getrf's result is complete, so it expects no merges"));
}

TEST_CASE("L-B refuses values whose number system or shape is not the operand's declaration", "[program][csp][distributed][behavioral][lu]") {
    // An int32 program run with fp32 values would execute as fp32: the values must be the declaration's.
    const DistributedProgram ints = parse_distributed(replace_all(read_file("lu_2x2_64_cyclic.dcsp"), " fp32 tile", " int32 tile"));
    const DistributedProgram fp = parse_distributed(read_file("lu_2x2_64_cyclic.dcsp"));
    DistributedBehavioral lb;
    CHECK_THROWS_WITH(lb.run(ints, distributed_inputs(fp)), ContainsSubstring("operand A is declared int32, and its values are fp32"));
    TileProgram small = distributed_inputs(fp);
    TensorOperand a("A", 32, 32, 16, 16);
    small.operand("A") = a;
    CHECK_THROWS_WITH(lb.run(fp, small), ContainsSubstring("operand A's values do not have its declared shape and tiling"));
}

TEST_CASE("a call with two results waits for both its slots to be free", "[program][csp][distributed][behavioral][lu]") {
    // A transpose of W fills l2[0]:3 just before getrf, and only the call after getrf reads it: getrf's pivot must
    // wait for that slot, so the program deadlocks, naming it, rather than writing over Wt.
    const char* kBusy = R"(csp 2
program busy machine mesh(1x1) {
  tensor X[4,4] fp32 tile 4x4 in;
  tensor W[4,4] fp32 tile 4x4 in;
  tensor F[4,4] fp32 tile 4x4 out;
  tensor T[4,4] fp32 tile 4x4 out;
  tensor Wt[4,4] fp32 tile 4x4 temp;
  vector P[4] int32 tile 4 temp;
  channel in0 : dma[0, 0] -> l3[0] slots 0, 1;
  channel fx : bm.x[0] -> l2[0] slots 0;
  channel fa : bm.a[0] -> l2[0] slots 1;
  channel cc : cf[0] -> l2[0] slots 2, 3;
  process dma[0, 0] {
    load W[0,0] to l3[0]:1 reads 1 via in0;
    load X[0,0] to l3[0]:0 reads 1 via in0;
  }
  process bm.x[0] { feed X[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fx; }
  process bm.a[0] { feed W[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fa; }
  process cf[0] {
    call transpose(l2[0]:1) to Wt[0,0] at l2[0]:3 reads 1 via cc;
    call getrf(l2[0]:0) to F[0,0] at l2[0]:2 reads 1, P[0] at l2[0]:3 reads 1 via cc;
    call transpose(l2[0]:3) to T[0,0] at l2[0]:2 reads 1 via cc;
  }
}
)";
    const DistributedProgram p = parse_distributed(kBusy);
    DistributedBehavioral lb;
    CHECK_THROWS_WITH(lb.run(p, distributed_inputs(p)), ContainsSubstring("its destination l2[0]:3 still holds Wt[0,0]"));
}

TEST_CASE("a call that names its operand's tile waits for it, whatever the interleaving", "[program][csp][distributed][behavioral]") {
    // bm.x feeds Y and then X into one slot. bm.c drains Y by name; the call reads X. By its slot alone, the call
    // could take Y if it ran first (D4 refuses that program); naming X, it waits for X in every order.
    const char* kTwoKinds = R"(csp 2
program twokinds machine mesh(1x1) {
  tensor X[4,4] fp32 tile 4x4 in;
  tensor Y[4,4] fp32 tile 4x4 in;
  tensor T[4,4] fp32 tile 4x4 out;
  channel in0 : dma[0, 0] -> l3[0] slots 0, 1;
  channel fx : bm.x[0] -> l2[0] slots 0;
  channel cc : cf[0] -> l2[0] slots 1;
  channel dc : bm.c[0] -> l3[0] slots 2;
  process dma[0, 0] {
    load Y[0,0] to l3[0]:1 reads 1 via in0;
    load X[0,0] to l3[0]:0 reads 1 via in0;
  }
  process bm.x[0] {
    feed Y[0,0] from l3[0]:1 to l2[0]:0 reads 1 via fx;
    feed X[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fx;
  }
  process cf[0] { call transpose(X[0,0] at l2[0]:0) to T[0,0] at l2[0]:1 reads 0 via cc; }
  process bm.c[0] { drain Y[0,0] from l2[0]:0 to l3[0]:2 reads 0 via dc; }
}
)";
    DistributedProgram p = parse_distributed(kTwoKinds);
    const TileProgram in = distributed_inputs(p, 2);
    const TensorOperand& x = in.operand("X");
    for (int order = 0; order < 4; ++order) {
        std::rotate(p.processes.begin(), p.processes.begin() + 1, p.processes.end());
        DistributedBehavioral lb;
        lb.run(p, in);
        const auto t = lb.slot(SlotRef{SlotRef::Pool::L2, 0, 1});
        REQUIRE(t);
        CAPTURE(order);
        CHECK(t->first == "T[0,0]");
        for (Dim r = 0; r < 4; ++r)
            for (Dim c = 0; c < 4; ++c) CHECK(t->second[std::size_t(r) * 4 + c] == x.at(c, r));
    }
}

namespace {
// One node: X and a pivot P from DRAM, X fed into L2 permuted by P as Y, and Y drained and held in L3.
std::string feed_swap(const std::string& type, const std::string& y_tile) {
    return R"(csp 2
program feedswap machine mesh(1x1) {
  tensor X[4,4] )" + type + R"( tile 4x4 in;
  vector P[4] int32 tile 4 in;
  tensor Y[4,4] )" + type + " tile " + y_tile + R"( out;
  channel in0 : dma[0, 0] -> l3[0] slots 0, 1;
  channel fx : bm.x[0] -> l2[0] slots 0;
  channel dc : bm.c[0] -> l3[0] slots 2;
  process dma[0, 0] {
    load X[0,0] to l3[0]:0 reads 1 via in0;
    load P[0] to l3[0]:1 reads 1 via in0;
  }
  process bm.x[0] { feed X[0,0] from l3[0]:0 to l2[0]:0 permute P[0] from l3[0]:1 as Y[0,0] reads 1 via fx; }
  process bm.c[0] { drain Y[0,0] from l2[0]:0 to l3[0]:2 reads 0 via dc; }
}
)";
}
}  // namespace

TEST_CASE("a permuted feed writes its tile's rows in the pivot's order, whatever its number system (lu-at-lca step 4)",
          "[program][csp][distributed][behavioral][lu]") {
    for (const std::string type : {"fp32", "int32"}) {
        const DistributedProgram p = parse_distributed(feed_swap(type, "4x4"));
        TileProgram in = distributed_inputs(p, 3);
        const std::vector<int> piv = {2, 3, 2, 3};
        for (Dim r = 0; r < 4; ++r) in.operand("P").set_value(r, 0, piv[r]);
        DistributedBehavioral lb;
        lb.run(p, in);
        const auto y = lb.slot(SlotRef{SlotRef::Pool::L3, 0, 2});
        REQUIRE(y);
        CAPTURE(type);
        CHECK(y->first == "Y[0,0]");
        std::vector<Dim> row = {0, 1, 2, 3};                    // swap d with P[d], d = 0 .. 3 in order
        for (Dim d = 0; d < 4; ++d) std::swap(row[d], row[static_cast<Dim>(piv[d])]);
        const TensorOperand& x = in.operand("X");
        for (Dim r = 0; r < 4; ++r)
            for (Dim c = 0; c < 4; ++c)
                CHECK(std::memcmp(&y->second[std::size_t(r) * 4 + c], &x.values[std::size_t(row[r]) * 4 + c], sizeof(float)) == 0);
    }
    // The renamed tile has the source's shape.
    const DistributedProgram bad = parse_distributed(feed_swap("fp32", "2x4"));
    TileProgram in = distributed_inputs(bad, 3);
    for (Dim r = 0; r < 4; ++r) in.operand("P").set_value(r, 0, r);
    DistributedBehavioral lb;
    CHECK_THROWS_WITH(lb.run(bad, in), ContainsSubstring("a permuted feed writes Y[0,0] with X[0,0]'s shape and number system"));
}

// ---- a gemm from an init (#759): the flat form's `acc C init D`, on the mesh --------------------------------

namespace {
// C = D + A B on one node: D a tile shaped as C, or a bias row b broadcast down C's rows.
std::string gemm_init_text(const std::string& ab, const std::string& c, bool row) {
    const std::string dt = row ? "b[0]" : "D[0,0]";
    std::string s = "csp 2\nprogram ginit machine mesh(1x1) {\n";
    s += "  tensor A[16,16] " + ab + " tile 16x16 in;\n  tensor B[16,16] " + ab + " tile 16x16 in;\n";
    s += row ? "  vector b[16] " + c + " tile 16 in;\n" : "  tensor D[16,16] " + c + " tile 16x16 in;\n";
    s += "  tensor C[16,16] " + c + " tile 16x16 out;\n";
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
    s += "  process bm.a[0] { feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa; }\n";
    s += "  process bm.b[0] { feed B[0,0] from l3[0]:1 to l2[0]:1 reads 1 via fb; }\n";
    s += "  process bm.x[0] { feed " + dt + " from l3[0]:2 to l2[0]:3 reads 1 via fx; }\n";
    s += "  process cf[0] { call gemm(l2[0]:0, l2[0]:1) init l2[0]:3 to C[0,0] at l2[0]:2 reads 1 via cc; }\n";
    s += "  process bm.c[0] { drain C[0,0] from l2[0]:2 to l3[0]:3 reads 1 via dc; }\n";
    s += "  process bm.N[0] { push C[0,0] from l3[0]:3 to dma[0, 0] via st; }\n}\n";
    return s;
}

// The flat machine's computation: AccInit from the init's tile, then the gemm (the tile-op kernels).
TileProgram gemm_init_reference(const TileProgram& inputs, bool row) {
    TileProgram ref = inputs;
    TileKernelState st;
    TileOp init;
    init.kind = TileOpKind::AccInit;
    init.inputs = {row ? TileCoord{"b", 0, 0} : TileCoord{"D", 0, 0}};
    init.outputs = {TileCoord{"C", 0, 0}};
    apply(ref, init, st);
    TileOp op;
    op.kind = TileOpKind::MatMulAccum;
    op.inputs = {TileCoord{"A", 0, 0}, TileCoord{"B", 0, 0}};
    op.outputs = {TileCoord{"C", 0, 0}};
    apply(ref, op, st);
    return ref;
}
}  // namespace

TEST_CASE("a gemm from an init tile or a bias row equals the flat machine's AccInit and gemm (D6, #759)",
          "[program][csp][distributed][behavioral]") {
    for (const char* ab : {"int8", "fp32"})
        for (const bool row : {false, true}) {
            const std::string c = std::string(ab) == "int8" ? "int32" : "fp32";
            CAPTURE(ab, row);
            const DistributedProgram p = parse_distributed(gemm_init_text(ab, c, row));
            const TileProgram in = distributed_inputs(p, 5);
            DistributedBehavioral lb;
            CHECK(lb.run(p, in).calls == 1);
            CHECK(compare_values(lb.result(), gemm_init_reference(in, row)).empty());
        }
}

TEST_CASE("a gemm's init is refused in another number system, another width, or on another call", "[program][csp][distributed][behavioral]") {
    const auto lb_error = [](const std::string& text) {
        try {
            const DistributedProgram p = parse_distributed(text);
            DistributedBehavioral lb;
            lb.run(p, distributed_inputs(p));
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    // An fp32 init for an int32 result: an init is in the accumulator's number system.
    std::string t = gemm_init_text("int8", "int32", false);
    t.replace(t.find("tensor D[16,16] int32"), 21, "tensor D[16,16] fp32 ");
    CHECK_THAT(lb_error(t), ContainsSubstring("an init is in the accumulator's number system"));
    // A bias row narrower than the result.
    t = gemm_init_text("int8", "int32", true);
    t.replace(t.find("vector b[16] int32 tile 16"), 26, "vector b[8] int32 tile 8  ");
    CHECK_THAT(lb_error(t), ContainsSubstring("not a vector tile as wide as"));
    // Only a gemm that opens its result starts from an init.
    t = gemm_init_text("int8", "int32", false);
    t.replace(t.find("call gemm("), 10, "call add( ");
    CHECK_THAT(lb_error(t), ContainsSubstring("only a gemm that opens its result starts from an init"));
}

// ---- epilogues (#759): the flat form's `via add(b) @ combiner, relu @ combiner`, on the mesh -----------------

namespace {
// C = epi(A B) on one node, K split `kt` ways (a chain: the epilogue waits for its last merge). `c_decl` is C's
// number system (with `acc` for a scale), `call_epi` the call's `then ...`, `drain_epi` the drain's. The vector
// operands b, qm and qs, when named in an epilogue, are loaded and fed to l2[0]:4, :5 and :6.
std::string epilogue_text(const std::string& ab, const std::string& c_decl, Dim kt, const std::string& call_epi,
                          const std::string& drain_epi, const std::string& vectors) {
    const Dim k = 16 * kt;
    std::string s = "csp 2\nprogram epi machine mesh(1x1) {\n";
    s += "  tensor A[16," + std::to_string(k) + "] " + ab + " tile 16x16 in;\n";
    s += "  tensor B[" + std::to_string(k) + ",16] " + ab + " tile 16x16 in;\n";
    s += "  tensor C[16,16] " + c_decl + " tile 16x16 out;\n";
    std::vector<std::string> vec;
    for (const std::string& v : {std::string("b"), std::string("qm"), std::string("qs")})
        if (vectors.find(v) != std::string::npos) vec.push_back(v);
    for (const std::string& v : vec) s += "  vector " + v + "[16] " + (v == "b" ? (ab == "fp32" ? "fp32" : "int32") : "int32") + " tile 16 in;\n";
    s += "  channel ld : dma[0, 0] -> l3[0] slots 0, 1, 4, 5, 6;\n";
    s += "  channel fa : bm.a[0] -> l2[0] slots 0;\n  channel fb : bm.b[0] -> l2[0] slots 1;\n";
    s += "  channel fx : bm.x[0] -> l2[0] slots 4, 5, 6;\n";
    s += "  channel cc : cf[0] -> l2[0] slots 2;\n  channel dc : bm.c[0] -> l3[0] slots 3;\n";
    s += "  channel st : bm.N[0] -> dma[0, 0] credits 1;\n";
    s += "  process dma[0, 0] {\n";
    for (std::size_t i = 0; i < vec.size(); ++i) s += "    load " + vec[i] + "[0] to l3[0]:" + std::to_string(4 + i) + " reads 1 via ld;\n";
    s += "    for k in 0.." + std::to_string(kt) + " { load A[0,k] to l3[0]:0 reads 1 via ld; load B[k,0] to l3[0]:1 reads 1 via ld; }\n";
    s += "    store C[0,0] via st;\n  }\n";
    s += "  process bm.a[0] { for k in 0.." + std::to_string(kt) + " { feed A[0,k] from l3[0]:0 to l2[0]:0 reads 1 via fa; } }\n";
    s += "  process bm.b[0] { for k in 0.." + std::to_string(kt) + " { feed B[k,0] from l3[0]:1 to l2[0]:1 reads 1 via fb; } }\n";
    if (!vec.empty()) {
        s += "  process bm.x[0] {\n";
        for (std::size_t i = 0; i < vec.size(); ++i)
            s += "    feed " + vec[i] + "[0] from l3[0]:" + std::to_string(4 + i) + " to l2[0]:" + std::to_string(4 + i) + " reads 1 via fx;\n";
        s += "  }\n";
    }
    s += "  process cf[0] {\n    call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 merges " + std::to_string(kt - 1) +
         " reads 1 via cc" + (call_epi.empty() ? "" : " then " + call_epi) + ";\n";
    if (kt > 1) s += "    for k in 1.." + std::to_string(kt) + " { call gemm(l2[0]:0, l2[0]:1) acc l2[0]:2; }\n";
    s += "  }\n";
    s += "  process bm.c[0] { drain C[0,0] from l2[0]:2 to l3[0]:3 reads 1 via dc" + (drain_epi.empty() ? "" : " then " + drain_epi) + "; }\n";
    s += "  process bm.N[0] { push C[0,0] from l3[0]:3 to dma[0, 0] via st; }\n}\n";
    return s;
}

// The flat machine's: the gemm over K, then each stage's kernel on C[0,0].
TileProgram epilogue_reference(const TileProgram& inputs, Dim kt, const std::vector<TileOp>& stages) {
    TileProgram ref = gemm_reference(inputs, kt);
    TileKernelState st;
    for (TileOp op : stages) {
        op.outputs = {TileCoord{"C", 0, 0}};
        apply(ref, op, st);
    }
    return ref;
}
TileOp stage(TileOpKind kind) {
    TileOp op;
    op.kind = kind;
    return op;
}
}  // namespace

TEST_CASE("epilogues equal the flat machine's kernels, once the result is whole (D6, #759)", "[program][csp][distributed][behavioral]") {
    TileOp bias = stage(TileOpKind::BiasAdd);
    bias.inputs = {TileCoord{"b", 0, 0}};
    TileOp relu = stage(TileOpKind::Activation);
    relu.act = ActivationFn::Relu;
    TileOp gelu = stage(TileOpKind::Activation);
    gelu.act = ActivationFn::Gelu;
    TileOp mx = stage(TileOpKind::BlockConvert);
    mx.format = "mxint8";
    TileOp scale = stage(TileOpKind::Requant);
    scale.scale_m = 3;
    scale.scale_shift = 4;
    TileOp chan = stage(TileOpKind::RequantChannels);
    chan.inputs = {TileCoord{"qm", 0, 0}, TileCoord{"qs", 0, 0}};
    struct Case {
        const char* name;
        std::string ab, c, call_epi, drain_epi, vectors;
        Dim kt;
        std::vector<TileOp> ops;
    };
    for (const Case& k : std::vector<Case>{
             {"fp32 bias then relu", "fp32", "fp32", "add(b[0] at l2[0]:4), relu", "", "b", 1, {bias, relu}},
             {"fp32 bias then gelu, a K chain of 3", "fp32", "fp32", "add(b[0] at l2[0]:4), gelu", "", "b", 3, {bias, gelu}},
             {"int8 out of int32: bias then scale, a K chain of 2", "int8", "int8 acc int32", "add(l2[0]:4), scale(3, 4)", "", "b", 2,
              {bias, scale}},
             {"int8 out of an int32 accumulator: scale", "int8", "int8 acc int32", "scale(3, 4)", "", "", 2, {scale}},
             {"per-channel scale", "int8", "int8 acc int32", "scale(qm[0] at l2[0]:4, qs[0] at l2[0]:5)", "", "qm qs", 1, {chan}},
             {"on the drain: relu, then mxint8", "fp32", "fp32", "", "relu, mxint8", "", 2, {relu, mx}}}) {
        CAPTURE(k.name);
        const DistributedProgram p = parse_distributed(epilogue_text(k.ab, k.c, k.kt, k.call_epi, k.drain_epi, k.vectors));
        TileProgram in = distributed_inputs(p, 9);
        if (k.vectors.find("qs") != std::string::npos)   // shifts the requantizer takes: 0 to 7
            for (Dim r = 0; r < 16; ++r) in.operand("qs").set_value(r, 0, double(r % 8));
        DistributedBehavioral lb;
        lb.run(p, in);
        CHECK(compare_values(lb.result(), epilogue_reference(in, k.kt, k.ops)).empty());
        // It reads back as it prints.
        CHECK(lang::print_distributed(parse_distributed(lang::print_distributed(p))) == lang::print_distributed(p));
    }
}

TEST_CASE("an epilogue is refused where it cannot go, and with the wrong operands", "[program][csp][distributed][behavioral]") {
    const auto refusal_of = [](const std::string& text) {
        try {
            parse_distributed(text);
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    std::string t = epilogue_text("fp32", "fp32", 2, "relu", "", "");
    // On an accumulating call.
    std::string acc = t;
    acc.replace(acc.find("acc l2[0]:2;"), 12, "acc l2[0]:2 then relu;");
    CHECK_FALSE(refusal_of(acc).empty());
    // An unknown stage.
    std::string bad = t;
    bad.replace(bad.find("then relu"), 9, "then tanh");
    CHECK_THAT(refusal_of(bad), ContainsSubstring("'tanh' is not an epilogue stage"));
    // On a feed.
    std::string feed = epilogue_text("fp32", "fp32", 1, "", "", "");
    feed.replace(feed.find("reads 1 via fa;"), 15, "reads 1 via fa then relu;");
    CHECK_FALSE(refusal_of(feed).empty());
}

TEST_CASE("an epilogue's stages go in the Combiner's order, a bias needs real values or an accumulator, and a scale may "
          "be a loop expression (#759)", "[program][csp][distributed][behavioral]") {
    const auto refusal_of = [](const std::string& text) {
        try {
            parse_distributed(text);
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    // ReLU before the scale would read accumulator words as the tile's: refused, by the Combiner's order.
    CHECK_THAT(refusal_of(epilogue_text("int8", "int8 acc int32", 1, "relu, scale(1, 1)", "", "")),
               ContainsSubstring("the Combiner's order"));
    CHECK(refusal_of(epilogue_text("int8", "int8 acc int32", 1, "scale(1, 1), relu", "", "")).empty());
    // A bias on a plain int32 result: refused before the run, not by the kernel during it.
    CHECK_THAT(refusal_of(epilogue_text("int8", "int32", 1, "add(l2[0]:4)", "", "b")),
               ContainsSubstring("a bias adds to an fp32 result, or to an accumulator"));
    // scale(m, 4) with m a loop variable is the scalar form, as scale(3, 4).
    std::string looped = epilogue_text("int8", "int8 acc int32", 1, "scale(m, 4)", "", "");
    const std::string call = "    call gemm(l2[0]:0, l2[0]:1)";
    const auto at = looped.find(call);
    REQUIRE(at != std::string::npos);
    looped.insert(at, "    for m in 3..4 {\n");
    looped.insert(looped.find(";\n", at) + 2, "    }\n");
    const DistributedProgram p = parse_distributed(looped);
    const DistributedProgram q = parse_distributed(epilogue_text("int8", "int8 acc int32", 1, "scale(3, 4)", "", ""));
    const TileProgram in = distributed_inputs(p, 9);
    DistributedBehavioral lp, lq;
    lp.run(p, in);
    lq.run(q, in);
    CHECK(compare_values(lp.result(), lq.result()).empty());
}

TEST_CASE("an acc result's activation needs a scale first; a scale's multiplier may be negative; the inputs' "
          "accumulator is checked (#759)", "[program][csp][distributed][behavioral]") {
    const auto refusal_of = [](const std::string& text) {
        try {
            parse_distributed(text);
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    // ReLU on an int32 accumulator declared int8, with no scale: its words are not int8's yet.
    CHECK_THAT(refusal_of(epilogue_text("int8", "int8 acc int32", 1, "relu", "", "")),
               ContainsSubstring("a scale must requantize it into int8 first"));
    // A negative multiplier, as the requantizer takes it.
    const DistributedProgram p = parse_distributed(epilogue_text("int8", "int8 acc int32", 1, "scale(0 - 3, 4), relu", "", ""));
    const TileProgram in = distributed_inputs(p, 9);
    DistributedBehavioral lb;
    lb.run(p, in);
    TileOp neg = stage(TileOpKind::Requant);
    neg.scale_m = -3;
    neg.scale_shift = 4;
    TileOp relu = stage(TileOpKind::Activation);
    relu.act = ActivationFn::Relu;
    CHECK(compare_values(lb.result(), epilogue_reference(in, 1, {neg, relu})).empty());
    CHECK_THAT(refusal_of(epilogue_text("int8", "int8 acc int32", 1, "scale(2147483648, 4)", "", "")), ContainsSubstring("|m| < 2^31"));
    // Inputs whose C does not accumulate as declared are refused.
    TileProgram off = in;
    off.operand("C").acc.clear();
    DistributedBehavioral lb2;
    CHECK_THROWS_WITH(lb2.run(p, off), ContainsSubstring("accumulates in int32 as declared"));
}

TEST_CASE("a vector op into an acc result is refused: its words are the accumulator's (#759)", "[program][csp][distributed][behavioral]") {
    // A sum that would merge into C, an int8 tile accumulating in int32, before its scale: refused at L-B.
    std::string t = epilogue_text("int8", "int8 acc int32", 1, "scale(1, 0)", "", "b");
    t.replace(t.find("merges 0"), 8, "merges 1");
    const std::string call_end = "then scale(1, 0);\n";
    t.insert(t.find(call_end) + call_end.size(), "    call sum(l2[0]:4) acc l2[0]:2;\n");
    const DistributedProgram p = parse_distributed(t);
    DistributedBehavioral lb;
    CHECK_THROWS_WITH(lb.run(p, distributed_inputs(p, 2)), ContainsSubstring("only a gemm accumulates in an `acc` number system"));
    // A vector op that opens an acc result: refused before the run.
    std::string open = epilogue_text("int8", "int8 acc int32", 1, "scale(1, 0)", "", "b");
    const std::string gemm = "call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 merges 0 reads 1 via cc then scale(1, 0);";
    REQUIRE(open.find(gemm) != std::string::npos);
    open.replace(open.find(gemm), gemm.size(), "call add(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc;");
    try {
        parse_distributed(open);
        FAIL("a vector op into an acc result was read");
    } catch (const std::exception& e) {
        CHECK_THAT(std::string(e.what()), ContainsSubstring("only a gemm accumulates in an `acc` number system"));
    }
}

TEST_CASE("a gemm into an acc result scales it in its own epilogue, so no reader sees accumulator words (#759)",
          "[program][csp][distributed][behavioral]") {
    const auto refusal_of = [](const std::string& text) {
        try {
            parse_distributed(text);
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    // No epilogue, or a bias alone: C would leave the gemm in int32 words, which a later vector op would read as int8.
    CHECK_THAT(refusal_of(epilogue_text("int8", "int8 acc int32", 1, "", "", "")),
               ContainsSubstring("its epilogue must scale it into int8"));
    CHECK_THAT(refusal_of(epilogue_text("int8", "int8 acc int32", 1, "add(l2[0]:4)", "", "b")),
               ContainsSubstring("its epilogue must scale it into int8"));
    CHECK(refusal_of(epilogue_text("int8", "int8 acc int32", 1, "add(l2[0]:4), scale(3, 4)", "", "b")).empty());
}

TEST_CASE("a drain's ReLU on an acc result its gemm already scaled is accepted (CodeRabbit on #768)",
          "[program][csp][distributed][behavioral]") {
    const DistributedProgram p = parse_distributed(epilogue_text("int8", "int8 acc int32", 1, "scale(3, 4)", "relu", ""));
    const TileProgram in = distributed_inputs(p, 9);
    DistributedBehavioral lb;
    lb.run(p, in);
    TileOp scale = stage(TileOpKind::Requant);
    scale.scale_m = 3;
    scale.scale_shift = 4;
    TileOp relu = stage(TileOpKind::Activation);
    relu.act = ActivationFn::Relu;
    CHECK(compare_values(lb.result(), epilogue_reference(in, 1, {scale, relu})).empty());
}
