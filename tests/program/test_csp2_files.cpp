// ============================================================================
// tests/program/test_csp2_files.cpp
// The checked-in csp 2 programs (tests/program/csp2; the one-format migration's M5-3a): the flat files the
// migration carries, and LU at the L0 fixtures' sizes, translated once. Each reads as csp 2, prints back the same
// program, passes the checker on the s1 mesh deck (D0-D4), and its L0 trace replays to L-B's values.
//
// While the flat originals exist (until M6), each is also exactly its original's translation, and computes the
// original's values word for word: the conversion changed the format, never the program.
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>

#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_check.hpp>
#include <sw/kpu/program/csp/distributed_l0.hpp>
#include <sw/kpu/program/csp/gen/generate.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/csp/translate_flat.hpp>
#include <sw/kpu/program/driver/csp_run.hpp>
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

// A checked-in csp 2 file and its flat original: a file, or kpu-csp-gen's LU at a size and tile.
struct Carried {
    const char* csp2;
    const char* flat;          // a flat file, or empty
    Dim lu_size = 0, lu_tile = 0;
};

const std::vector<Carried>& carried() {
    static const std::vector<Carried> v = {
        {"matmul_48_stage_a.csp", "examples/program/matmul_48_stage_a.csp"},
        {"linear_64_t16_relu.csp", "tests/program/corpus/linear_64_t16_relu.csp"},
        {"lu_64_t16.csp", "tests/program/corpus/lu_64_t16.csp"},
        {"matmul_32x32x32_t16.csp", "tests/program/corpus/matmul_32x32x32_t16.csp"},
        {"matmul_48x48x48_t16.csp", "tests/program/corpus/matmul_48x48x48_t16.csp"},
        {"matmul_6x4x8_t2x2x4.csp", "tests/program/csp/matmul_6x4x8_t2x2x4.csp"},
        {"matmul_7x5x6_t3x2x4.csp", "tests/program/csp/matmul_7x5x6_t3x2x4.csp"},
        {"matmul_int8_16_t4_bias_row.csp", "tests/program/csp/matmul_int8_16_t4_bias_row.csp"},
        {"streamed_lowest.csp", "tests/program/dflow/streamed_lowest.csp"},
        {"matmul_int8_4.csp", "tests/program/tilecmd/matmul_int8_4.csp"},
        {"matmul_int8_8_t4.csp", "tests/program/tilecmd/matmul_int8_8_t4.csp"},
        {"matmul_int8_nested_acc.csp", "tests/program/tilecmd/matmul_int8_nested_acc.csp"},
        {"lu_4_t2.csp", "", 4, 2},
        {"lu_4_t4.csp", "", 4, 4},
        {"lu_6_t2.csp", "", 6, 2},
        {"lu_6_t4.csp", "", 6, 4},
        {"lu_48_t16.csp", "", 48, 16},
        {"lu_32_t16.csp", "", 32, 16},
        {"lu_64_t32.csp", "", 64, 32},
    };
    return v;
}

std::string flat_text(const Carried& c) {
    if (*c.flat) return read_file(c.flat);
    csp::gen::Options o;
    o.algo = "lu";
    o.size = c.lu_size;
    o.tile = c.lu_tile;
    o.l3 = csp::gen::slots_needed(o);
    return csp::gen::generate(o);
}

// The flat original's inputs (its operands' domains: a per-channel scale's, LU's dominant diagonal), and any operand
// only csp 2 names (LU's pivots) as csp 2 declares it.
TileProgram inputs_of(const std::string& flat, const csp::DistributedProgram& p) {
    TileProgram in = driver::csp_inputs(csp::lang::parse(flat));
    const TileProgram declared = csp::distributed_inputs(p, 11);
    for (const auto& name : declared.operand_order())
        if (!in.has_operand(name)) in.add_operand(declared.operand(name));
    return in;
}

}  // namespace

TEST_CASE("M5-3a: every checked-in csp 2 program reads, prints back, checks and replays", "[program][csp][csp2][m5]") {
    const platform::DeviceSpecification d =
        platform::read_spec_file("tests/program/deploy/kpu_dmm_1x1_s1.json").device(0);
    for (const Carried& c : carried()) {
        CAPTURE(c.csp2);
        const std::string text = read_file(std::string("tests/program/csp2/") + c.csp2);
        const csp::DistributedProgram p = csp::lang::parse_distributed(text);
        const std::string printed = csp::lang::print_distributed(p);
        CHECK(csp::lang::print_distributed(csp::lang::parse_distributed(printed)) == printed);
        std::string v;
        for (const auto& x : csp::check_distributed(p, d)) v += x.rule + " " + x.message + "\n";
        INFO(v);
        CHECK(v.empty());
        const csp::L0Check l0 = csp::check_l0(p, inputs_of(flat_text(c), p));
        INFO(l0.bad << l0.no_trace);
        CHECK(l0.bad.empty());
        CHECK(l0.trace.has_value());
    }
}

TEST_CASE("M5-3a: each is its flat original's translation, and computes the original's values word for word",
          "[program][csp][csp2][m5][translate]") {
    for (const Carried& c : carried()) {
        CAPTURE(c.csp2);
        const std::string flat = flat_text(c);
        const csp::DistributedProgram p =
            csp::lang::parse_distributed(read_file(std::string("tests/program/csp2/") + c.csp2));
        CHECK(csp::lang::print_distributed(p) ==
              csp::lang::print_distributed(csp::translate_flat(csp::lang::parse(flat))));
        const TileProgram in = inputs_of(flat, p);
        const driver::CspLevelOutcome o =
            driver::csp_run_level(driver::ExecutionLevel::Behavioral, csp::lang::parse(flat), nullptr,
                                  driver::csp_inputs(csp::lang::parse(flat)));
        REQUIRE_FALSE(o.skipped.has_value());
        csp::DistributedBehavioral lb;
        lb.run(p, in);
        INFO(csp::compare_values(lb.result(), o.values));
        CHECK(csp::compare_values(lb.result(), o.values).empty());
    }
}
