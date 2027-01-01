// ============================================================================
// tests/program/test_csp2_files.cpp
// The checked-in csp 2 programs (tests/program/csp2; the one-format migration's M5-3a): the flat files the
// migration carries, and LU at the trace fixtures' sizes, translated once. Each reads as csp 2, prints back the same
// program, passes the checker on the s1 mesh deck (D0-D4), and its tile-op trace replays to L-B's values.
//
// Until M6-1 each was also checked against its flat original's translation; the translator and the originals retired
// with the flat format, and the files are the programs now.
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>

#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_check.hpp>
#include <sw/kpu/program/csp/distributed_tileops.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace sw::kpu::program;
namespace csp = sw::kpu::program::csp;

namespace {

std::string read_file(const std::string& path) {
    std::ifstream in(path);
    REQUIRE(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// The checked-in csp 2 files: the flat files the migration carried, and LU at the trace fixtures' sizes.
const std::vector<const char*>& carried() {
    static const std::vector<const char*> v = {
        "matmul_48_stage_a.csp", "linear_64_t16_relu.csp", "lu_64_t16.csp", "matmul_32x32x32_t16.csp",
        "matmul_48x48x48_t16.csp", "matmul_6x4x8_t2x2x4.csp", "matmul_7x5x6_t3x2x4.csp",
        "matmul_int8_16_t4_bias_row.csp", "streamed_lowest.csp", "matmul_int8_4.csp", "matmul_int8_8_t4.csp",
        "matmul_int8_nested_acc.csp", "lu_4_t2.csp", "lu_4_t4.csp", "lu_6_t2.csp", "lu_6_t4.csp", "lu_48_t16.csp",
        "lu_32_t16.csp", "lu_64_t32.csp", "matmul_int8_4_preload.csp",
    };
    return v;
}

}  // namespace

TEST_CASE("M5-3a: every checked-in csp 2 program reads, prints back, checks and replays", "[program][csp][csp2][m5]") {
    const platform::DeviceSpecification d =
        platform::read_spec_file("tests/program/deploy/kpu_dmm_1x1_s1.json").device(0);
    for (const char* f : carried()) {
        CAPTURE(f);
        const std::string text = read_file(std::string("tests/program/csp2/") + f);
        const csp::DistributedProgram p = csp::lang::parse_distributed(text);
        const std::string printed = csp::lang::print_distributed(p);
        CHECK(csp::lang::print_distributed(csp::lang::parse_distributed(printed)) == printed);
        std::string v;
        for (const auto& x : csp::check_distributed(p, d)) v += x.rule + " " + x.message + "\n";
        INFO(v);
        CHECK(v.empty());
        // Its inputs in its operands' domains (a per-channel scale's, LU's dominant diagonal), as csp 2 declares them.
        const csp::TileOpsCheck tc = csp::check_tileops(p, csp::distributed_inputs(p, 11));
        INFO(tc.bad << tc.no_trace);
        CHECK(tc.bad.empty());
        CHECK(tc.trace.has_value());
    }
}
