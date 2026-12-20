// ============================================================================
// tests/program/trace_fixtures.hpp
// Tile-op trace fixtures, taken the one way a tile-op trace is made: L-B runs a CSP program and records its trace
// (docs/plans/retire-l0-derivations.md §3.1-3.2; ADR 0004 §4). The program is csp 2 (the one-format migration's
// M5-2g): a matmul is the native gemm generator's, on one node of the s1 mesh deck; an LU, and the shapes the
// generator does not make (rectangular tiles), are checked-in csp 2 files (tests/program/csp2).
//
//   WRONG    TileProgram p = derive(ps); fill(p, ps);      a tile-op trace written by C++
//   CORRECT  TileProgram p = trace_of(gen("matmul", 48, 16));
//
// A trace carries its inputs (distributed_inputs: small integers, a per-channel scale's within its domains, an
// operand factored in place strictly dominant), and the oracle for its values is L-B on the same program
// (lb_values). Paths are relative to the source tree (the tests run from CMAKE_SOURCE_DIR).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#pragma once

#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_tileops.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/tile_program.hpp>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace trace_fixtures {

using sw::kpu::program::Dim;
using sw::kpu::program::TileProgram;
namespace csp = sw::kpu::program::csp;
namespace platform = sw::kpu::program::platform;

// A square operator: matmul (M = N = K = size) or lu (size x size), in tile x tile tiles.
struct Gen {
    std::string algo;
    Dim size = 0, tile = 0;
};
inline Gen gen(const std::string& algo, Dim size, Dim tile) { return Gen{algo, size, tile}; }

// A csp 2 file, relative to the source tree.
inline csp::DistributedProgram program_of_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("trace_fixtures: cannot read " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return csp::lang::parse_distributed(ss.str());
}

// The operator's program: the native gemm generator's fp32 matmul on one node of the s1 deck (sub-blocks fitted to
// its L2), or the checked-in LU file at that size and tile.
inline csp::DistributedProgram program_of(const Gen& g) {
    if (g.algo == "lu")
        return program_of_file("tests/program/csp2/lu_" + std::to_string(g.size) + "_t" + std::to_string(g.tile) + ".csp");
    if (g.algo != "matmul") throw std::runtime_error("trace_fixtures: no csp 2 fixture for '" + g.algo + "'");
    platform::DeviceSpecification d = platform::read_spec_file("tests/program/deploy/kpu_dmm_1x1_s1.json").device(0);
    ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, "fp32");
    csp::gen::DistributedGemm m;
    m.m = m.n = m.k = g.size;
    m.tile = g.tile;
    m.ab_type = m.c_type = "fp32";
    m.name = "matmul";
    return csp::gen::generate_distributed_gemm(m, d);
}

// L-B's run of the program on its synthesized inputs, checked: the trace (which replays to L-B) and L-B's values.
inline csp::TileOpsCheck reference_of(const csp::DistributedProgram& p) {
    csp::TileOpsCheck c = csp::check_tileops(p, csp::distributed_inputs(p));
    if (!c.bad.empty()) throw std::runtime_error("trace_fixtures: " + p.name + ": " + c.bad);
    if (!c.trace) throw std::runtime_error("trace_fixtures: " + p.name + " has no tile-op trace form: " + c.no_trace);
    return c;
}

// The program's tile-op trace, on its inputs, before it runs: what `kpu-run --emit-tileops` writes.
inline TileProgram trace_of(const csp::DistributedProgram& p) { return *reference_of(p).trace; }
inline TileProgram trace_of(const Gen& g) { return trace_of(program_of(g)); }
inline TileProgram trace_of_file(const std::string& path) { return trace_of(program_of_file(path)); }

// Every operand as L-B leaves it: the oracle.
inline TileProgram lb_values(const csp::DistributedProgram& p) { return *reference_of(p).lb_result; }
inline TileProgram lb_values(const Gen& g) { return lb_values(program_of(g)); }

}  // namespace trace_fixtures
