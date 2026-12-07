// ============================================================================
// tests/cycle/test_cycle_mesh_l2.cpp
// The mesh machine's L2 banks and its hardware timing (the one-format migration's M5-2e): what the flat banked-L2
// and compute-subsystem tests checked, on a csp 2 program the native gemm generator makes. The L2's bank count
// times its transfers and never changes a value; an L2 too narrow for the Streamer's read delay breaks the
// hardware's timing, and the run reports it and is not ok. Every run checks each tile the machine leaves against
// L-B's.
//
// The flat L-CA rate test (each deck rate moves CTE's makespan) does not carry: the mesh machine takes its timing
// from structure (the DRAM model, 64-byte beats, banks, queues, and the BlockMover's bus, which it reads from the
// deck in whole beats). The DMA's, the Streamer's and the NoC link's bytes_per_cycle are L-T1's alone.
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>

#include <sw/kpu/cycle/system/run_distributed.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/gen/distributed_elementwise.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <functional>
#include <string>

using namespace sw::kpu::cycle;
namespace program = sw::kpu::program;
namespace dist = sw::kpu::program::csp;

namespace {

program::platform::DeviceSpecification deck(const std::string& name) {
    return program::platform::read_spec_file("tests/program/deploy/" + name).device(0);
}

// int8 C = A . B, 64 x 64 x 64 in 16 x 16 tiles, on one node of the s1 deck with `banks` L2 banks.
DistributedRun run(std::uint32_t banks) {
    program::platform::DeviceSpecification d = deck("kpu_dmm_1x1_s1.json");
    d.cluster->compute_tile.l2.banks = banks;
    program::platform::derive_mesh_views(d);
    dist::gen::DistributedGemm g;
    g.m = g.n = g.k = 64;
    g.tile = 16;
    const dist::DistributedProgram p = dist::gen::generate_distributed_gemm(g, d);
    return run_distributed(p, d, dist::distributed_inputs(p, 5));
}

}  // namespace

TEST_CASE("M5-2e: the L2's banks time its transfers, never its values", "[cycle][dmm][l2][banks]") {
    // The flat banked-L2 test's property (#383, #388): more banks, the same values, a run no longer.
    const DistributedRun four = run(4), eight = run(8);
    INFO(four.failure << " / " << eight.failure);
    CHECK(four.ok);    // every tile the machine leaves is L-B's
    CHECK(eight.ok);
    CHECK(eight.kpu_cycles <= four.kpu_cycles);
}

TEST_CASE("M5-2e: an L2 too narrow for the Streamer's read delay breaks the hardware's timing, and the run says so",
          "[cycle][dmm][l2][timing]") {
    // The flat compute-subsystem test's property, on the mesh machine: one bank cannot return a command's rows within
    // the read delay, so a row is not back by its load. The run names the violation and is not ok.
    const DistributedRun one = run(1);
    CHECK_FALSE(one.ok);
    CHECK(one.failure.find("is not back from L2 by its load") != std::string::npos);
    CHECK(one.failure.find("the read delay") != std::string::npos);
}
