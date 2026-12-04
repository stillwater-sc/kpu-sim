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
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/gen/generate.hpp>
#include <sw/kpu/program/csp/lang/compile.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/driver/csp_run.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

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
            CHECK(csp::compare_values(b, a).empty());
            INFO(csp::compare_values(b, a));
        }
}
