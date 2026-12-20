// ============================================================================
// tests/program/test_csp_gen_distributed_tile_k.cpp
// The native csp 2 gemm generator's K tile (#887): A in tile x tile_k tiles and B in tile_k x tile, so each call
// reduces tile_k of K in the PEs. tile_k = K writes one call per C tile, the whole reduction in the output-stationary
// array; a smaller tile_k writes K / tile_k calls per C tile, merged in L2 as square tiles are.
//
// Every program passes the checker (D0-D4) and round-trips as text, and its tile-op trace replays to L-B's values. C is
// checked against A . B by plain loops over the whole matrices, which share no data movement with the program.
// What the machine cannot hold is refused by name, before anything is written.
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_check.hpp>
#include <sw/kpu/program/csp/distributed_tileops.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/program/numeric.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/tile_check.hpp>

#include <fstream>
#include <sstream>
#include <string>

using namespace sw::kpu::program;
using namespace sw::kpu::program::csp;
using Catch::Matchers::ContainsSubstring;

namespace {

platform::DeviceSpecification device(const char* f, const std::string& mac = "int8") {
    platform::DeviceSpecification d = platform::read_spec_file(std::string("tests/program/deploy/") + f).device(0);
    ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, mac);
    return d;
}

gen::DistributedGemm gemm(Dim m, Dim n, Dim k, Dim tile_k, const std::string& dtype = "int8") {
    gen::DistributedGemm g;
    g.m = m;
    g.n = n;
    g.k = k;
    g.tile = 16;
    g.tile_k = tile_k;
    g.ab_type = dtype;
    g.c_type = dtype == "int8" ? "int32" : "fp32";
    g.name = "matmul";
    return g;
}

double value(const TensorOperand& t, Dim r, Dim c) {
    return t.fp32() ? static_cast<double>(t.at(r, c)) : numeric::decode(t.type, t.word(r, c));
}

// D0-D4, the text's round trip, the tile-op trace's replay, and C = A . B by plain loops.
DistributedProgram passes(const gen::DistributedGemm& g, const platform::DeviceSpecification& d) {
    const DistributedProgram p = gen::generate_distributed_gemm(g, d);
    const std::string text = lang::print_distributed(p);
    INFO(text);
    REQUIRE(validate_structure(p).empty());
    std::string v;
    for (const auto& x : check_distributed(p, d)) v += x.rule + " " + x.message + "\n";
    INFO(v);
    CHECK(v.empty());
    CHECK(lang::print_distributed(lang::parse_distributed(text)) == text);
    const TileProgram in = distributed_inputs(p);
    const TileOpsCheck tc = check_tileops(p, in);
    INFO(tc.bad << tc.no_trace);
    CHECK(tc.bad.empty());
    CHECK(tc.trace.has_value());
    REQUIRE(tc.lb_result);
    TileProgram want = *tc.lb_result;
    TensorOperand& C = want.operand("C");
    for (Dim i = 0; i < g.m; ++i)
        for (Dim j = 0; j < g.n; ++j) {
            double y = 0.0;
            for (Dim k = 0; k < g.k; ++k) y += value(in.operand("A"), i, k) * value(in.operand("B"), k, j);
            if (C.fp32()) C.at(i, j) = static_cast<float>(y);
            else C.set_word(i, j, numeric::encode(C.type, y));
        }
    const OperandsCheck c = check_operands(*tc.lb_result, want);
    INFO(c.summary());
    CHECK(c.pass);
    return p;
}

// The program's calls at node 0: those that open a result, and those that merge into one.
struct Calls {
    std::size_t open = 0, merge = 0;
};
Calls calls(const DistributedProgram& p) {
    Calls c;
    for (const MeshAction& a : p.actions)
        if (a.kind == MeshAction::Kind::Call && a.to && a.to->node == 0) ++(a.accumulate ? c.merge : c.open);
    return c;
}

const MeshOperand& operand(const DistributedProgram& p, const std::string& name) {
    for (const MeshOperand& o : p.operands)
        if (o.name == name) return o;
    FAIL("no operand " << name);
    return p.operands.front();
}

void refused(const gen::DistributedGemm& g, const platform::DeviceSpecification& d, const std::string& why) {
    try {
        (void)gen::generate_distributed_gemm(g, d);
        FAIL("generated");
    } catch (const gen::DistributedGenError& e) {
        CHECK_THAT(e.what(), ContainsSubstring(why));
    }
}

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    REQUIRE(f);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

}  // namespace

TEST_CASE("#887: tile_k = K writes one call per C tile, the whole reduction in the PEs", "[program][csp][distributed][gen][tile_k]") {
    const platform::DeviceSpecification d = device("kpu_dmm_1x1.json");
    const DistributedProgram p = passes(gemm(32, 32, 64, 64), d);
    const Calls c = calls(p);
    CHECK(c.open == 4);   // C's 2 x 2 tiles, one call each
    CHECK(c.merge == 0);
    CHECK(operand(p, "A").tile_rows == 16);
    CHECK(operand(p, "A").tile_cols == 64);
    CHECK(operand(p, "B").tile_rows == 64);
    CHECK(operand(p, "B").tile_cols == 16);
    CHECK(operand(p, "C").tile_rows == 16);
    CHECK(operand(p, "C").tile_cols == 16);
    for (const MeshAction& a : p.actions) CHECK(a.merges == 0);
}

TEST_CASE("#887: it writes rung 2's program, which was edited by hand before the generator could", "[program][csp][distributed][gen][tile_k]") {
    // tests/program/csp2/matmul_int8_32x64x32_k64_pe16.csp, its header comments aside.
    std::string want;
    std::istringstream in(read_file("tests/program/csp2/matmul_int8_32x64x32_k64_pe16.csp"));
    for (std::string line; std::getline(in, line);)
        if (line.rfind("//", 0) != 0) want += line + "\n";
    CHECK(lang::print_distributed(gen::generate_distributed_gemm(gemm(32, 32, 64, 64), device("kpu_dmm_1x1.json"))) == want);
}

TEST_CASE("#887: a smaller tile_k writes K / tile_k calls per C tile, merged in L2", "[program][csp][distributed][gen][tile_k]") {
    const platform::DeviceSpecification d = device("kpu_dmm_1x1.json");
    const Calls two = calls(passes(gemm(32, 32, 64, 32), d));   // K in 2 tiles of 32
    CHECK(two.open == 4);
    CHECK(two.merge == 4);
    const Calls edge = calls(passes(gemm(32, 32, 48, 32), d));   // K = 48: a 32 and an edge tile of 16
    CHECK(edge.open == 4);
    CHECK(edge.merge == 4);
    const Calls odd = calls(passes(gemm(32, 32, 40, 40), d));   // a tile_k that is not a multiple of the tile
    CHECK(odd.open == 4);
    CHECK(odd.merge == 0);
}

TEST_CASE("#887: without tile_k, and with tile_k = tile, the tiles are square as before", "[program][csp][distributed][gen][tile_k]") {
    const platform::DeviceSpecification d = device("kpu_dmm_1x1.json");
    const std::string square = lang::print_distributed(gen::generate_distributed_gemm(gemm(32, 32, 64, 0), d));
    CHECK(lang::print_distributed(gen::generate_distributed_gemm(gemm(32, 32, 64, 16), d)) == square);
    CHECK_THAT(square, ContainsSubstring("tensor A[32,64] int8 tile 16x16 in;"));
}

TEST_CASE("#887: on a mesh, and in fp32", "[program][csp][distributed][gen][tile_k]") {
    // 2 x 2 nodes, each a 1 x 1 block of C tiles, K = 64 in one call each.
    const DistributedProgram mesh = passes(gemm(32, 32, 64, 64), device("kpu_dmm_2x2.json"));
    std::size_t open = 0;
    for (const MeshAction& a : mesh.actions)
        if (a.kind == MeshAction::Kind::Call) {
            CHECK(!a.accumulate);
            ++open;
        }
    CHECK(open == 4);
    // fp32: a 16 x 64 tile is 4 vectors of 16 fp32 a lane, each a 64-byte L2 row, the row's whole width.
    (void)passes(gemm(32, 32, 64, 64, "fp32"), device("kpu_dmm_1x1_pe16.json", "fp32"));
}

TEST_CASE("#887: a K tile the machine cannot hold is refused by name", "[program][csp][distributed][gen][tile_k]") {
    platform::DeviceSpecification d = device("kpu_dmm_1x1.json");   // a 64 x 64 int8 array: L2 slots of 256 rows of 64 bytes
    // One vector an L2 row: 512 int8 elements a lane are 8 vectors of 64, (8 - 1) x 64 + 16 = 464 rows.
    refused(gemm(32, 32, 512, 512), d,
            "--tile-k 512: A's 16 x 512 and B's 512 x 16 tiles do not fit an L2 slot of 256 rows of 64 bytes, a vector a "
            "row (16 lanes of 8 vectors of 64 bytes: 464 rows)");
    // On a 16 x 16 fp32 array (slots of 256 rows of 64 bytes), 128 fp32 elements a lane are 8 vectors of 16, 128 rows:
    // they fit L2, and the 8 KiB tile is past L3's slot.
    const platform::DeviceSpecification f = device("kpu_dmm_1x1_pe16.json", "fp32");
    refused(gemm(32, 32, 128, 128, "fp32"), f, "B's 128 x 16 tiles are 8192 bytes each, larger than an L3 slot's 4096");
    gen::DistributedGemm wide = gemm(64, 64, 64, 32, "fp32");
    wide.tile = 32;   // 32 lanes of 2 vectors each, and a vector's lanes are the array's 16
    refused(wide, f, "A's 32 x 32 and B's 32 x 32 tiles do not fit an L2 slot of 256 rows");
    d.cluster->l3_tile.slot_bytes = 512;   // an L2 slot holds a 16 x 64 tile, and an L3 slot does not
    refused(gemm(32, 32, 64, 64), d, "A's 16 x 64 and B's 64 x 16 tiles are 1024 bytes each, larger than an L3 slot's 512");
    (void)gen::generate_distributed_gemm(gemm(32, 32, 32, 32), d);   // 512 bytes: it fits
}
