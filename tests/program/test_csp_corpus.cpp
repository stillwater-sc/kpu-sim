// ============================================================================
// tests/program/test_csp_corpus.cpp
// The CSP corpus (docs/plans/kpu-run-csp-programs.md step 4a): the corpus programs' csp 2 forms (tests/program/csp2,
// translated once from the flat originals: the one-format migration's M5-3a), run through the virtual platform on
// the s1 mesh node (kpu_dmm_1x1_s1.json, S1's capacities on a 128 x 128 array), on the inputs the corpus records, against their checked-in answers:
//   - CROSS-MACHINE: L-B's operands are within tolerance of the recorded .result.tileops (Release builds use
//     -march=native, so the last bits follow the host CPU);
//   - THE ORACLE'S CHECK: L-B's tile-op trace replays to L-B's values;
//   - L-T1 times it; the mesh machine runs it, and every tile it leaves is L-B's, or it says why it did not run
//     (fp32 gemm, #794; LU's laswp), and the test asserts the reason.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/virtual_platform.hpp>
#include <sw/kpu/program/serialize/tileops_format.hpp>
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
const char* kCsp2 = "tests/program/csp2/";

std::string read(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());                         // a missing corpus file is a failure, not a skip
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

csp::DistributedProgram program(const std::string& file) { return lang::parse_distributed(read(std::string(kCsp2) + file)); }

struct Case {
    const char* program;                        // .csp, in tests/program/csp2
    const char* inputs;                         // .tileops carrying the input values
    const char* expected;                       // .result.tileops
    const char* lca_not_run;                    // nullptr: the mesh machine runs it; else why it does not
};

const std::vector<Case>& cases() {
    static const std::vector<Case> c = {
        {"matmul_48x48x48_t16.csp", "matmul_48x48x48_t16.tileops", "matmul_48x48x48_t16.result.tileops", "fp32"},
        {"linear_64_t16_relu.csp", "linear_64_t16_relu.tileops", "linear_64_t16_relu.result.tileops", "epilogue"},
        {"lu_64_t16.csp", "lu_64_t16.tileops", "lu_64_t16.result.tileops", "laswp"},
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
        const csp::DistributedProgram p = program(c.program);
        const TileProgram values = serialize::from_string(read(std::string(kCorpus) + c.inputs));
        const TileProgram expected = serialize::from_string(read(std::string(kCorpus) + c.expected));
        TileProgram inputs = csp::distributed_inputs(p);
        for (const auto& name : values.operand_order()) {
            REQUIRE(inputs.has_operand(name));
            REQUIRE(inputs.operand(name).values.size() == values.operand(name).values.size());
            inputs.operand(name).values = values.operand(name).values;
        }

        const auto h = vp.load_mesh(p, inputs);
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
        // L-T1 computes values (#795): in its timed order, they are L-B's.
        const auto lt1 = vp.run_mesh(h, ExecutionLevel::BlockSequential);
        CHECK(lt1.makespan > 0);
        INFO(lt1.failure);
        CHECK(lt1.ok());
        REQUIRE(lt1.values.has_value());
        CHECK(sw::kpu::program::csp::compare_values(*lt1.values, *lb.values).empty());
        // L-T2 (#283): its values, in its own timed order, are L-B's too.
        const auto lt2 = vp.run_mesh(h, ExecutionLevel::ResourceTransactional);
        CHECK(lt2.makespan > 0);
        INFO(lt2.failure);
        CHECK(lt2.ok());
        REQUIRE(lt2.values.has_value());
        CHECK(sw::kpu::program::csp::compare_values(*lt2.values, *lb.values).empty());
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
    const csp::DistributedProgram p = program("matmul_int8_8_t4.csp");
    const auto h = vp.load_mesh(p, csp::distributed_inputs(p));
    const auto lca = vp.run_mesh(h, ExecutionLevel::CycleAccurate);
    INFO(lca.failure);
    CHECK_FALSE(lca.not_run);
    CHECK(lca.ok());
    CHECK(lca.makespan > 0);
    const auto lt2 = vp.run_mesh(h, ExecutionLevel::ResourceTransactional);   // L-T2 runs it too (#283)
    INFO(lt2.failure);
    CHECK(lt2.ok());
    CHECK(lt2.makespan > 0);
}

TEST_CASE("CSP corpus: a deck whose array is not output-stationary is not run at L-CA, and says why (#913, #915)",
          "[program][csp][corpus][platform]") {
    platform::DeploymentSpec spec = platform::read_spec_file(kMesh);
    // ws is refused as a deck (#915): the PE links do not carry its flows.
    spec.device(0).cluster->compute_tile.fabric.dataflow = "ws";
    CHECK_THROWS_WITH(platform::VirtualPlatform(spec), ContainsSubstring("links do not carry"));
    // A map the links carry, tau = (2, 2, 1) holding C: the platform runs L-B and L-T1, and L-CA says why it does not.
    spec.device(0).cluster->compute_tile.fabric.dataflow = "os";
    spec.device(0).cluster->compute_tile.fabric.schedules = {{{2, 2, 1}, {0, 0, 1}}};
    platform::VirtualPlatform vp(spec);
    const csp::DistributedProgram p = program("matmul_int8_8_t4.csp");
    const auto h = vp.load_mesh(p, csp::distributed_inputs(p));
    const auto lca = vp.run_mesh(h, ExecutionLevel::CycleAccurate);
    REQUIRE(lca.not_run);
    CHECK_THAT(*lca.not_run, ContainsSubstring("fabric.schedules[0] is tau = (2, 2, 1)"));
}

TEST_CASE("CSP corpus: a program's identity is its canonical text", "[program][csp][corpus][platform]") {
    platform::VirtualPlatform vp(platform::read_spec_file(kMesh));
    const std::string text = read(std::string(kCsp2) + "matmul_48x48x48_t16.csp");
    const csp::DistributedProgram p = lang::parse_distributed(text);
    // The same program, spelled differently: a comment, and its statements' spaces doubled.
    std::string respelled = "// a comment\n" + text;
    for (std::size_t at = respelled.find(" via "); at != std::string::npos; at = respelled.find(" via ", at + 6))
        respelled.replace(at, 5, "  via  ");
    const csp::DistributedProgram p2 = lang::parse_distributed(respelled);
    CHECK(lang::print_distributed(p) == lang::print_distributed(p2));

    const TileProgram inputs = csp::distributed_inputs(p);
    const auto h1 = vp.load_mesh(p, inputs);
    const auto h2 = vp.load_mesh(p2, inputs);
    CHECK(vp.mesh_text(h1) == vp.mesh_text(h2));
    const auto r1 = vp.run_mesh(h1, ExecutionLevel::BlockSequential);
    const auto r2 = vp.run_mesh(h2, ExecutionLevel::BlockSequential);
    CHECK(r1.identity == r2.identity);
    CHECK(r1.makespan == r2.makespan);
    CHECK_FALSE(vp.run_mesh(h1, ExecutionLevel::Behavioral).identity == r1.identity);   // the level is part of it
    // Different inputs are a different run of the same program.
    TileProgram other = inputs;
    other.operand("A").values[0] += 1.0f;
    const auto h3 = vp.load_mesh(p, other);
    CHECK(vp.run_mesh(h3, ExecutionLevel::Behavioral).identity.program_digest == r1.identity.program_digest);
    CHECK_FALSE(vp.run_mesh(h3, ExecutionLevel::Behavioral).identity.snapshot_digest == r1.identity.snapshot_digest);
}
