// ============================================================================
// tests/program/test_csp_corpus.cpp
// The CSP corpus (docs/plans/kpu-run-csp-programs.md step 4a): checked-in .csp programs, run through the virtual
// platform as csp 2 (translated onto a 1x1 mesh; the one-format migration's M4-2) on kpu_s1's machine
// (kpu_dmm_1x1_s1.json), against their checked-in answers:
//   - CROSS-MACHINE: L-B's operands are within tolerance of the recorded .result.l0 (Release builds use
//     -march=native, so the last bits follow the host CPU);
//   - THE ORACLE'S CHECK: L-B's L0 trace replays to L-B's values;
//   - L-T1 times it; the mesh machine runs it, and every tile it leaves is L-B's, or it says why it did not run
//     (fp32 gemm, #794; LU's laswp), and the test asserts the reason.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/csp/lang/format.hpp>
#include <sw/kpu/program/platform/virtual_platform.hpp>
#include <sw/kpu/program/serialize/l0_format.hpp>
#include <sw/kpu/program/tile_check.hpp>

#include <cmath>
#include <cstring>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace sw::kpu::program;
namespace lang = sw::kpu::program::csp::lang;
using sw::kpu::program::driver::ExecutionLevel;
using Catch::Matchers::ContainsSubstring;

namespace {

const char* kCorpus = "tests/program/corpus/";

std::string read(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());                         // a missing corpus file is a failure, not a skip
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

struct Case {
    const char* program;                        // .csp
    const char* inputs;                         // .l0 carrying the input values
    const char* expected;                       // .result.l0
    const char* lca_not_run;                    // nullptr: the mesh machine runs it; else why it does not
};

const std::vector<Case>& cases() {
    static const std::vector<Case> c = {
        {"matmul_48x48x48_t16.csp", "matmul_48x48x48_t16.l0", "matmul_48x48x48_t16.result.l0", "fp32"},
        {"linear_64_t16_relu.csp", "linear_64_t16_relu.l0", "linear_64_t16_relu.result.l0", "epilogue"},
        {"lu_64_t16.csp", "lu_64_t16.l0", "lu_64_t16.result.l0", "laswp"},
    };
    return c;
}

const char* kMesh = "tests/program/deploy/kpu_dmm_1x1_s1.json";

constexpr double kAtol = 1e-5;
constexpr double kRtol = 1e-4;

}  // namespace

TEST_CASE("CSP corpus: every program runs at every level it can, and computes its recorded answer",
          "[program][csp][corpus]") {
    platform::VirtualPlatform vp(platform::read_spec_file(kMesh));
    for (const Case& c : cases()) {
        CAPTURE(c.program);
        const lang::Program ast = lang::parse(read(std::string(kCorpus) + c.program));
        const TileProgram values = serialize::from_string(read(std::string(kCorpus) + c.inputs));
        const TileProgram expected = serialize::from_string(read(std::string(kCorpus) + c.expected));
        TileProgram inputs = driver::csp_inputs(ast);
        for (const auto& name : inputs.operand_order()) inputs.operand(name).values = values.operand(name).values;

        const auto h = vp.load_mesh(ast, inputs);
        const auto oracle = vp.mesh_reference(h);
        INFO(oracle.bad);
        REQUIRE(oracle.bad.empty());
        REQUIRE(oracle.trace.has_value());
        REQUIRE(oracle.lb_result.has_value());

        const auto lb = vp.run_mesh(h, ExecutionLevel::Behavioral);
        REQUIRE(lb.values.has_value());
        for (const auto& name : expected.operand_order()) {
            CAPTURE(name);
            const TileCheck rec = check_tiles(*lb.values, expected, name, {}, Proximity{kAtol, kRtol});
            CAPTURE(rec.summary());
            CHECK(rec.pass);
            // The same computation repeated: bit equality (CLAUDE.md), the raw words, so +0 and -0 differ (#804's
            // review; a zero tolerance compares numbers).
            const auto& x = lb.values->operand(name).values;
            const auto& y = oracle.lb_result->operand(name).values;
            REQUIRE(x.size() == y.size());
            CHECK(std::memcmp(x.data(), y.data(), x.size() * sizeof(x[0])) == 0);
        }
        CHECK(vp.run_mesh(h, ExecutionLevel::BlockSequential).makespan > 0);
        const auto lca = vp.run_mesh(h, ExecutionLevel::CycleAccurate);
        if (c.lca_not_run) {
            REQUIRE(lca.not_run);
            CHECK_THAT(*lca.not_run, ContainsSubstring(c.lca_not_run));
        } else {
            CHECK(lca.ok());
            CHECK(lca.makespan > 0);
        }
    }
}

TEST_CASE("CSP corpus: the mesh machine runs an int8 program, every tile it leaves is L-B's",
          "[program][csp][corpus][platform]") {
    platform::VirtualPlatform vp(platform::read_spec_file(kMesh));
    const lang::Program ast = lang::parse(read("tests/program/tilecmd/matmul_int8_8_t4.csp"));
    const auto h = vp.load_mesh(ast, driver::csp_inputs(ast));
    const auto lca = vp.run_mesh(h, ExecutionLevel::CycleAccurate);
    INFO(lca.failure);
    CHECK_FALSE(lca.not_run);
    CHECK(lca.ok());
    CHECK(lca.makespan > 0);
    CHECK_THROWS_WITH(vp.run_mesh(h, ExecutionLevel::ResourceTransactional), ContainsSubstring("#283"));
}

TEST_CASE("CSP corpus: a program's identity is its canonical text", "[program][csp][corpus][platform]") {
    platform::VirtualPlatform vp(platform::read_spec_file(kMesh));
    const std::string text = read(std::string(kCorpus) + "matmul_48x48x48_t16.csp");
    const lang::Program ast = lang::parse(text);
    // The same program, spelled differently: comments, whitespace, redundant parentheses.
    std::string respelled = "// a comment\n" + text;
    for (std::size_t at = respelled.find("0..3"); at != std::string::npos; at = respelled.find("0..3", at + 6))
        respelled.replace(at, 4, "(0)..(1 + 2)");
    const lang::Program ast2 = lang::parse(respelled);
    CHECK(lang::format(ast) == lang::format(ast2));

    const TileProgram inputs = driver::csp_inputs(ast);
    const auto h1 = vp.load_mesh(ast, inputs);
    const auto h2 = vp.load_mesh(ast2, inputs);
    CHECK(vp.mesh_text(h1) == vp.mesh_text(h2));
    const auto r1 = vp.run_mesh(h1, ExecutionLevel::BlockSequential);
    const auto r2 = vp.run_mesh(h2, ExecutionLevel::BlockSequential);
    CHECK(r1.identity == r2.identity);
    CHECK(r1.makespan == r2.makespan);
    CHECK_FALSE(vp.run_mesh(h1, ExecutionLevel::Behavioral).identity == r1.identity);   // the level is part of it
    // Different inputs are a different run of the same program.
    TileProgram other = inputs;
    other.operand("A").values[0] += 1.0f;
    const auto h3 = vp.load_mesh(ast, other);
    CHECK(vp.run_mesh(h3, ExecutionLevel::Behavioral).identity.program_digest == r1.identity.program_digest);
    CHECK_FALSE(vp.run_mesh(h3, ExecutionLevel::Behavioral).identity.snapshot_digest == r1.identity.snapshot_digest);
}

TEST_CASE("CSP format: the canonical text is a fixed point and compiles to the same program",
          "[program][csp][format]") {
    for (const char* f : {"matmul_48x48x48_t16.csp", "linear_64_t16_relu.csp", "lu_64_t16.csp"}) {
        CAPTURE(f);
        const lang::Program ast = lang::parse(read(std::string(kCorpus) + f));
        const std::string once = lang::format(ast);
        CHECK(lang::format(lang::parse(once)) == once);
        const auto a = lang::compile(ast);
        const auto b = lang::compile(once);
        REQUIRE(a.actions.size() == b.actions.size());
        for (std::size_t i = 0; i < a.actions.size(); ++i) {
            CHECK(a.actions[i].kind == b.actions[i].kind);
            CHECK(a.actions[i].tile.to_string() == b.actions[i].tile.to_string());
        }
    }
    // Precedence and associativity survive: a - (b - c) keeps its parentheses, (a * b) + c drops them.
    const std::string src = R"(csp 1.1
program e machine flat(l3 = 8, l2 = 8) {
  tensor A[256,32] tile 32x32 in;
  for i in 0..2 {
    for j in 0..2 {
      resident A[(i * 2) + j, 0];
      release A[4 - (j - i) + 1, 0];
    }
  }
}
)";
    const std::string out = lang::format(lang::parse(src));
    CHECK(out.find("resident A[i * 2 + j, 0];") != std::string::npos);
    CHECK(out.find("release A[4 - (j - i) + 1, 0];") != std::string::npos);
}
