// ============================================================================
// tests/program/test_csp2_migration.cpp
// The one-format migration's oracle (docs/plans/parametric-domain-flow-program.md §4.1, M1): each flat program
// and its csp 2 form, run by the two L-Bs on the same inputs, leave the same values in every operand. While both
// formats exist, this is how a migrated generator or file is shown to compute what it did.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>

#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_check.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/gen/generate.hpp>
#include <sw/kpu/program/csp/lang/compile.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/csp/translate_flat.hpp>
#include <sw/kpu/program/driver/csp_run.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <fstream>
#include <map>
#include <set>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace sw::kpu::program;
namespace csp = sw::kpu::program::csp;

namespace {

const char* kDeploy = "tests/program/deploy/";

// The old format's L-B on its program, from `inputs`: every operand as DRAM holds it at the end.
TileProgram old_lb(const std::string& text, const TileProgram& inputs) {
    const csp::lang::Program ast = csp::lang::parse(text);
    const driver::CspLevelOutcome o = driver::csp_run_level(driver::ExecutionLevel::Behavioral, ast, nullptr, inputs);
    REQUIRE_FALSE(o.skipped.has_value());
    return o.values;
}

// csp 2's L-B on its program, from the same inputs.
TileProgram new_lb(const csp::DistributedProgram& p, const TileProgram& inputs) {
    csp::DistributedBehavioral lb;
    lb.run(p, inputs);
    return lb.result();
}

}  // namespace

TEST_CASE("M1: the flat matmul and P1 on a 1x1 mesh compute the same C, every init, int8 and fp32", "[program][csp][migration]") {
    platform::DeviceSpecification d = platform::read_spec_file(std::string(kDeploy) + "kpu_dmm_1x1.json").device(0);
    d.cluster->compute_tile.l2.slots = 12;   // P1's 2 x 2 accumulators, A's, B's and two init slots
    for (const char* dtype : {"int8", "fp32"})
        for (const char* init : {"none", "bias", "bias-row", "accumulate"}) {
            CAPTURE(dtype, init);
            csp::gen::Options o;
            o.algo = "matmul";
            o.size = 32;
            o.tile = 16;
            o.l3 = 128;
            o.dtype = dtype;
            o.init = init;
            const std::string flat = csp::gen::generate(o);
            csp::gen::DistributedGemm g;
            g.m = g.n = g.k = 32;
            g.tile = 16;
            g.ab_type = dtype;
            g.c_type = std::string(dtype) == "int8" ? "int32" : "fp32";
            g.init = init;
            if (std::string(dtype) == "fp32") d.cluster->compute_tile.fabric.mac = "fp32";
            const csp::DistributedProgram p2 = csp::gen::generate_distributed_gemm(g, d);
            const TileProgram in = csp::distributed_inputs(p2, 7);
            const TileProgram a = old_lb(flat, in), b = new_lb(p2, in);
            INFO(csp::compare_values(b, a));
            CHECK(csp::compare_values(b, a).empty());
        }
}

namespace {

// The flat side's inputs, which keep a per-channel scale's shifts and multipliers in their domain, plus any operand
// only csp 2 names (LU's pivots: a temp, never read before it is written), for csp 2's run. The flat program runs
// on its own inputs (CodeRabbit, local review of M1b).
TileProgram with_csp2_operands(const TileProgram& flat_inputs, const csp::DistributedProgram& p2) {
    TileProgram in2 = flat_inputs;
    const TileProgram declared = csp::distributed_inputs(p2, 11);
    for (const auto& name : declared.operand_order())
        if (!in2.has_operand(name)) in2.add_operand(declared.operand(name));
    return in2;
}

// A flat program translated into csp 2 (D5), printed and read back, then run by both L-Bs on the same inputs.
void check_translation(const csp::gen::Options& o) {
    const std::string flat = csp::gen::generate(o);
    const csp::DistributedProgram t = csp::translate_flat(csp::lang::parse(flat));
    const std::string text = csp::lang::print_distributed(t);
    INFO(text);
    const csp::DistributedProgram p2 = csp::lang::parse_distributed(text);
    // The flat side's inputs, which keep a per-channel scale's shifts and multipliers in their domain, and any
    // operand only csp 2 names (LU's pivots: a temp, never read before it is written) as csp 2 declares it.
    const TileProgram in = driver::csp_inputs(csp::lang::parse(flat));
    const TileProgram a = old_lb(flat, in), b = new_lb(p2, with_csp2_operands(in, p2));
    INFO(csp::compare_values(b, a));
    CHECK(csp::compare_values(b, a).empty());
}

csp::gen::Options matmul(const char* dtype, const char* init, const char* orient) {
    csp::gen::Options o;
    o.algo = "matmul";
    o.size = 48;
    o.tile = 16;
    o.l3 = 128;
    o.dtype = dtype;
    o.init = init;
    o.orient = orient;
    return o;
}

}  // namespace

TEST_CASE("M1a: the translator's matmul computes the flat program's C, every init, both orders, int8 and fp32",
          "[program][csp][migration][translate]") {
    for (const char* dtype : {"int8", "fp32"})
        for (const char* init : {"none", "bias", "bias-row", "accumulate"})
            for (const char* orient : {"col", "row"}) {
                CAPTURE(dtype, init, orient);
                check_translation(matmul(dtype, init, orient));
            }
}

TEST_CASE("M1b: a staged A panel is one feed read by every call of its row, every init, int8 and fp32",
          "[program][csp][migration][translate]") {
    for (const char* dtype : {"int8", "fp32"})
        for (const char* init : {"none", "bias", "bias-row", "accumulate"}) {
            CAPTURE(dtype, init);
            csp::gen::Options o = matmul(dtype, init, "row");
            o.stage_a = true;
            const csp::DistributedProgram p = csp::translate_flat(csp::lang::parse(csp::gen::generate(o)));
            bool many = false;
            for (const csp::MeshAction& a : p.actions) many = many || (a.kind == csp::MeshAction::Kind::Feed && a.reads > 1);
            CHECK(many);   // the staging is one feed, read by each call of its row
            check_translation(o);
        }
}

TEST_CASE("M1b: LU, translated, factors as the flat machine does: getrf's pivot a tile, every update a new residency",
          "[program][csp][migration][translate]") {
    for (const Dim size : {Dim{16}, Dim{32}, Dim{64}, Dim{80}}) {
        CAPTURE(size);
        csp::gen::Options o;
        o.algo = "lu";
        o.size = size;
        o.tile = 16;
        o.l3 = 128;
        check_translation(o);
    }
}

TEST_CASE("M1a: the translator's requantized matmul, by one scale and per channel", "[program][csp][migration][translate]") {
    csp::gen::Options o = matmul("int8", "none", "col");
    o.requant = true;
    o.requant_m = 3;
    o.requant_shift = 4;
    SECTION("one scale") { check_translation(o); }
    SECTION("per channel") {
        o.requant_channels = true;
        check_translation(o);
    }
}

TEST_CASE("M1a: the translator's linear, each epilogue place and activation, and a block format",
          "[program][csp][migration][translate]") {
    for (const char* place : {"fabric", "combiner", "bm.egress"})
        for (const ActivationFn act : {ActivationFn::Relu, ActivationFn::Gelu, ActivationFn::Silu}) {
            CAPTURE(place, static_cast<int>(act));
            csp::gen::Options o;
            o.algo = "linear";
            o.size = 32;
            o.tile = 16;
            o.l3 = 128;
            o.place = place;
            o.act = act;
            check_translation(o);
        }
    csp::gen::Options o;
    o.algo = "linear";
    o.size = 32;
    o.tile = 16;
    o.l3 = 128;
    o.place = "combiner";
    o.format = "mxint8";
    check_translation(o);
}

TEST_CASE("M1a: what the translator does not translate yet is refused by name", "[program][csp][migration][translate]") {
    const auto refused = [](const csp::gen::Options& o, const std::string& why) {
        CAPTURE(why);
        try {
            (void)csp::translate_flat(csp::lang::parse(csp::gen::generate(o)));
            FAIL("translated");
        } catch (const csp::TranslateError& e) {
            INFO(e.what());
            CHECK(std::string(e.what()).find(why) != std::string::npos);
        }
    };
    csp::gen::Options ws = matmul("fp32", "none", "col");
    ws.dataflow = "ws";
    refused(ws, "#395");
    csp::gen::Options is = matmul("fp32", "none", "col");
    is.dataflow = "is";
    refused(is, "#395");
}

TEST_CASE("M1a: a residency nobody reads keeps its slot to the end, as every level holds a `reads 0` residency",
          "[program][csp][migration][translate]") {
    // X is loaded and released unread: csp 2 writes its load `reads 0`, which every level holds to the program's
    // end, so no later load may be given its slot (CodeRabbit, local review of M1a).
    const std::string flat = R"(csp 1.1
program unread machine flat(l3 = 8, l2 = 6) {
  tensor A[16,16] tile 16x16 in;
  tensor B[16,16] tile 16x16 in;
  tensor X[16,16] tile 16x16 in;
  tensor C[16,16] tile 16x16 out;
  resident X[0, 0];
  release X[0, 0];
  resident A[0, 0], B[0, 0];
  acc C[0, 0] in fabric { call gemm(A[0, 0], B[0, 0]) +-> C[0, 0]; }
  store C[0, 0];
  release A[0, 0], B[0, 0];
}
)";
    const csp::DistributedProgram p = csp::translate_flat(csp::lang::parse(flat));
    std::optional<csp::SlotRef> unread;
    for (const csp::MeshAction& a : p.actions)
        if (a.kind == csp::MeshAction::Kind::Load && a.tile.operand == "X") {
            CHECK(a.reads == 0);
            unread = a.to;
        }
    REQUIRE(unread);
    for (const csp::MeshAction& a : p.actions)
        if (a.kind == csp::MeshAction::Kind::Load && a.tile.operand != "X") CHECK_FALSE(*a.to == *unread);
    const TileProgram in = driver::csp_inputs(csp::lang::parse(flat));
    const TileProgram a = old_lb(flat, in), b = new_lb(p, in);
    INFO(csp::compare_values(b, a));
    CHECK(csp::compare_values(b, a).empty());
}

namespace {

// Translate a hand-written flat program, run both L-Bs, and compare (the new L-B raises on a deadlock).
void check_hand(const std::string& flat) {
    const csp::DistributedProgram p = csp::translate_flat(csp::lang::parse(flat));
    INFO(csp::lang::print_distributed(p));
    const TileProgram in = driver::csp_inputs(csp::lang::parse(flat));
    const TileProgram a = old_lb(flat, in), b = new_lb(p, with_csp2_operands(in, p));
    INFO(csp::compare_values(b, a));
    CHECK(csp::compare_values(b, a).empty());
}

}  // namespace

TEST_CASE("M1a: a copy holds its slot until its call reads it, so an init and an epilogue operand never share one",
          "[program][csp][migration][translate]") {
    // The walker frees D's L2 copy before the call; csp 2's call holds it until it runs. Freed at the walker's
    // L2Release, D's slot went to b's copy, which the call also waits for: a deadlock (CodeRabbit on #776).
    check_hand(R"(csp 1.1
program initadd machine flat(l3 = 16, l2 = 8) {
  tensor A[16,16] tile 16x16 in;
  tensor B[16,16] tile 16x16 in;
  tensor D[16,16] tile 16x16 in;
  vector b[16] tile 16 in;
  tensor C[16,16] tile 16x16 out;
  resident A[0, 0], B[0, 0], D[0, 0], b[0];
  acc C[0, 0] in fabric init D[0, 0] { call gemm(A[0, 0], B[0, 0]) +-> C[0, 0]; }
  store C[0, 0] via add(b[0]) @ combiner;
  release A[0, 0], B[0, 0], D[0, 0], b[0];
}
)");
}

TEST_CASE("M1a: an epilogue whose operand is loaded after the chain opens goes on the result's drain",
          "[program][csp][migration][translate]") {
    // b is loaded after D's store, which waits on D's call, which runs after C's opening call on the one fabric:
    // C's epilogue on its opening call waited for b, a deadlock (CodeRabbit on #776). On C's drain it does not.
    check_hand(R"(csp 1.1
program late machine flat(l3 = 16, l2 = 8) {
  tensor A[16,16] tile 16x16 in;
  tensor B[16,16] tile 16x16 in;
  vector b[16] tile 16 in;
  tensor C[16,16] tile 16x16 out;
  tensor D[16,16] tile 16x16 out;
  resident A[0, 0], B[0, 0];
  acc C[0, 0] in fabric { call gemm(A[0, 0], B[0, 0]) +-> C[0, 0]; }
  acc D[0, 0] in fabric { call gemm(A[0, 0], B[0, 0]) +-> D[0, 0]; }
  store D[0, 0];
  resident b[0];
  store C[0, 0] via add(b[0]) @ combiner;
  release A[0, 0], B[0, 0], b[0];
}
)");
}

TEST_CASE("M1a: an init seeds the accumulator it names, not the next chain to open", "[program][csp][migration][translate]") {
    // E's chain opens before C's first call, so D's init, fed for C, went to E (CodeRabbit on #776). The walker
    // marks the init's feed with the accumulator it seeds.
    check_hand(R"(csp 1.1
program nested machine flat(l3 = 16, l2 = 8) {
  tensor A[16,16] tile 16x16 in;
  tensor B[16,16] tile 16x16 in;
  tensor D[16,16] tile 16x16 in;
  tensor C[16,16] tile 16x16 out;
  tensor E[16,16] tile 16x16 out;
  resident A[0, 0], B[0, 0], D[0, 0];
  acc C[0, 0] in fabric init D[0, 0] {
    acc E[0, 0] in fabric {
      call gemm(A[0, 0], B[0, 0]) +-> E[0, 0];
    }
    store E[0, 0];
    call gemm(A[0, 0], B[0, 0]) +-> C[0, 0];
  }
  store C[0, 0];
  release A[0, 0], B[0, 0], D[0, 0];
}
)");
}

TEST_CASE("M1b: each factored operand has its own pivot operand, as tall as it", "[program][csp][migration][translate]") {
    // One cached pivot operand, sized by the first factored operand, could not hold B's pivot at its second tile row
    // (CodeRabbit, local review of M1b).
    const std::string flat = R"(csp 1.1
program two machine flat(l3 = 16, l2 = 8) {
  tensor A[16,16] tile 16x16 inout;
  tensor B[32,32] tile 16x16 inout;
  resident A[0, 0], B[1, 1];
  call getrf(A[0, 0]) -> A[0, 0] pivot 0;
  call getrf(B[1, 1]) -> B[1, 1] pivot 1;
  store A[0, 0];
  store B[1, 1];
  release A[0, 0], B[1, 1];
}
)";
    const csp::DistributedProgram p = csp::translate_flat(csp::lang::parse(flat));
    for (const csp::MeshAction& a : p.actions) {
        if (!a.tile2) continue;
        const csp::MeshOperand* piv = p.operand(a.tile2->operand);
        const csp::MeshOperand* fac = p.operand(a.tile.operand);
        REQUIRE(piv);
        REQUIRE(fac);
        CHECK(piv->rows == fac->rows);
        CHECK(a.tile2->ti < piv->tile_grid_rows());
    }
}

namespace {

std::string read_repo_file(const std::string& path) {
    std::ifstream in(path);
    REQUIRE(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

// M2 (docs/plans/parametric-domain-flow-program.md §4.1): every hand-written flat program in the repository, through
// the translator. Each is either carried into csp 2 and computes the flat program's values bit for bit, or refused
// for a reason the user decided. A new flat file must be added here, to one list or the other.
TEST_CASE("M2: every hand-written flat program translates and computes as the flat program does",
          "[program][csp][migration][translate][m2]") {
    for (const char* f : {"examples/program/matmul_48_stage_a.csp", "tests/program/corpus/linear_64_t16_relu.csp",
                          "tests/program/corpus/lu_64_t16.csp", "tests/program/corpus/matmul_32x32x32_t16.csp",
                          "tests/program/corpus/matmul_48x48x48_t16.csp", "tests/program/csp/matmul_6x4x8_t2x2x4.csp",
                          "tests/program/csp/matmul_7x5x6_t3x2x4.csp", "tests/program/csp/matmul_int8_16_t4_bias_row.csp",
                          "tests/program/dflow/streamed_lowest.csp", "tests/program/tilecmd/matmul_int8_4.csp",
                          "tests/program/tilecmd/matmul_int8_8_t4.csp", "tests/program/tilecmd/matmul_int8_nested_acc.csp"}) {
        CAPTURE(f);
        check_hand(read_repo_file(f));
    }
}

TEST_CASE("M2: the hand-written flat programs the migration does not carry are refused, each for the user's reason",
          "[program][csp][migration][translate][m2]") {
    const auto refused = [](const char* f, const std::string& why) {
        CAPTURE(f, why);
        try {
            (void)csp::translate_flat(csp::lang::parse(read_repo_file(f)));
            FAIL("translated");
        } catch (const csp::TranslateError& e) {
            INFO(e.what());
            CHECK(std::string(e.what()).find(why) != std::string::npos);
        }
    };
    // Retain and inherit: a contract between programs, v0.13.0's host orchestration (D2, #773).
    refused("tests/program/csp/bias_inherit_32_t16.csp", "#773");
    refused("tests/program/csp/matmul_relu_retain_32_t16.csp", "#773");
    refused("tests/program/csp/standalone_tile_8_t4.csp", "#773");
    // Unfused vector calls: csp 2 states fusion as an epilogue, and the unfused variant retires (the user, M2).
    refused("tests/program/csp/linear_64_t16_unfused_gelu.csp", "unfused");
    // Not flat programs: ksplit4_loops.csp is csp 2 already, and leaves_resident.csp is an invalid program, kept to
    // test the flat parser's error.
}

TEST_CASE("M3d-2a: no L3 slot of a translated program receives one tile twice, so a reader by name takes one copy",
          "[program][csp][migration][translate][m3d]") {
    // The translated LU rewrote A[2,3] in place into the L3 slot it had just freed, and three processes read A[2,3]
    // there: D4 refused it at the mesh machine (M2 checked values at L-B alone).
    const platform::DeploymentSpec s =
        platform::read_spec_file(std::string(kDeploy) + "kpu_dmm_1x1_s1.json");
    for (const char* f : {"tests/program/corpus/lu_64_t16.csp", "tests/program/corpus/matmul_48x48x48_t16.csp",
                          "tests/program/corpus/linear_64_t16_relu.csp", "examples/program/matmul_48_stage_a.csp"}) {
        CAPTURE(f);
        const csp::DistributedProgram p = csp::translate_flat(csp::lang::parse(read_repo_file(f)));
        const auto v = csp::check_distributed(p, s.device(0));
        for (const auto& x : v) INFO(x.rule << " " << x.message);
        CHECK(v.empty());
        // A writeback is an in-place update, a new value under the tile's name: no slot receives two of one tile.
        std::map<std::string, std::set<std::string>> got;   // an L3 slot -> the tiles written back into it
        std::map<std::string, std::size_t> twice;
        for (const csp::MeshAction& a : p.actions) {
            if (a.kind != csp::MeshAction::Kind::Drain || !a.to || a.to->pool != csp::SlotRef::Pool::L3) continue;
            const std::string at = a.to->to_string(), t = a.written().to_string();
            if (!got[at].insert(t).second) ++twice[at + " " + t];
        }
        CHECK(twice.empty());
    }
}

TEST_CASE("M3d-2a: an L3 life prefers a slot that has not held its tile, and never needs more slots than it holds at once",
          "[program][csp][migration][translate][m3d]") {
    namespace td = csp::translate_detail;
    // A tile loaded and released 129 times, one copy at a time: one slot (CodeRabbit, local review of M3d-2a: 129).
    std::vector<td::Life> again(129);
    std::vector<td::Life*> lives;
    for (std::size_t i = 0; i < again.size(); ++i) {
        again[i] = td::Life{2 * i, 2 * i + 1, 0, "A[0,0]"};
        lives.push_back(&again[i]);
    }
    CHECK(td::allocate(lives) == 1);
    // A and B in slots 0 and 1, both freed; A again: slot 1, which has not held A, not the lowest.
    td::Life a{0, 1, 0, "A[0,0]"}, b{0, 1, 0, "B[0,0]"}, a2{2, 3, 0, "A[0,0]"};
    CHECK(td::allocate({&a, &b, &a2}) == 2);
    CHECK(a.slot == 0);
    CHECK(b.slot == 1);
    CHECK(a2.slot == 1);
    // Versions (writebacks): a tile rewritten in place never shares a slot with its earlier value, even when that
    // takes a new slot.
    std::vector<td::Life> v(3);
    std::vector<td::Life*> vl;
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = td::Life{2 * i, 2 * i + 1, 0, "A[2,3]"};
        vl.push_back(&v[i]);
    }
    CHECK(td::allocate(vl, /*versions=*/true) == 3);
    CHECK(td::allocate(vl) == 1);
}
