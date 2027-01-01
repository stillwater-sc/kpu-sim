// ============================================================================
// tests/program/test_csp_gen_distributed_subblocks.cpp
// The native csp 2 gemm generator's sub-blocks (the one-format migration's M5-2b): a node's block of C tiles in
// sub-blocks that fit its L2, a row or a column of sub-blocks after another, with A's panel optionally staged in
// L2 for its row. The flat generator's orders and staging, which only the translator carried into csp 2.
//
// Every program passes the checker (D0-D4) and round-trips as text, and its tile-op trace replays to L-B's values. C is
// checked against A . B by plain loops over the whole matrices, which share no data movement with the program.
// The feeds are counted: a staged A tile is fed once, an unstaged one once per sub-block column, a B tile once
// per sub-block row.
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

#include <map>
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

gen::DistributedGemm gemm(Dim size, const std::string& dtype = "int8") {
    gen::DistributedGemm g;
    g.m = g.n = g.k = size;
    g.tile = 16;
    g.ab_type = dtype;
    g.c_type = dtype == "int8" ? "int32" : "fp32";
    return g;
}

double value(const TensorOperand& t, Dim r, Dim c) {
    return t.fp32() ? static_cast<double>(t.at(r, c)) : numeric::decode(t.type, t.word(r, c));
}

// D0-D4, the text's round trip, the tile-op trace's replay, and C = A . B (+ a tile init D) by plain loops.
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
            double y = g.init == "bias" ? value(in.operand("D"), i, j) : 0.0;
            for (Dim k = 0; k < g.k; ++k) y += value(in.operand("A"), i, k) * value(in.operand("B"), k, j);
            if (C.fp32()) C.at(i, j) = static_cast<float>(y);
            else C.set_word(i, j, numeric::encode(C.type, y));
        }
    const OperandsCheck c = check_operands(*tc.lb_result, want);
    INFO(c.summary());
    CHECK(c.pass);
    return p;
}

// Each operand's feeds at node 0, and the L2 slots its feeds write.
std::map<std::string, std::size_t> feeds(const DistributedProgram& p) {
    std::map<std::string, std::size_t> n;
    for (const MeshAction& a : p.actions)
        if (a.kind == MeshAction::Kind::Feed && a.to && a.to->node == 0) ++n[a.tile.operand];
    return n;
}

}  // namespace

TEST_CASE("M5-2b: every sub-block shape, in either order, staged or not, computes C", "[program][csp][distributed][gen][subblock]") {
    // 64 x 64 in 16 x 16 tiles on one node: a 4 x 4 block, K in 4 tiles. The s1 deck's L2 (16 slots) holds a
    // 2 x 2 sub-block at most.
    const auto d = device("kpu_dmm_1x1_s1.json");
    for (const auto& [sr, sc] : {std::pair<Dim, Dim>{1, 1}, {1, 2}, {2, 1}, {2, 2}, {1, 4}, {4, 1}})
        for (const char* order : {"row", "col"})
            for (const bool stage : {false, true}) {
                if (stage && std::string(order) == "col") continue;   // refused below
                gen::DistributedGemm g = gemm(64);
                g.sub_rows = sr;
                g.sub_cols = sc;
                g.order = order;
                g.stage_a = stage;
                if (stage && sr * 4 + sc + sr * sc > 16) continue;   // a staged panel of sr x 4 tiles: past this L2
                CAPTURE(sr, sc, order, stage);
                const DistributedProgram p = passes(g, d);
                const auto n = feeds(p);
                CHECK(n.at("A") == 4 * 4 * (stage ? 1 : 4 / sc));   // A's 4 x 4 tiles: once, or once per sub-block column
                CHECK(n.at("B") == 4 * 4 * (4 / sr));               // B's: once per sub-block row
            }
}

TEST_CASE("M5-2b: a block too big for the L2 is fitted with the largest sub-block that fits", "[program][csp][distributed][gen][subblock]") {
    const auto d = device("kpu_dmm_1x1_s1.json");
    // 4 x 4 tiles: 4 + 4 + 16 = 24 slots as one block; 2 x 2 sub-blocks take 8, 2 x 4 take 14 (the largest).
    const DistributedProgram p = passes(gemm(64), d);
    std::size_t acc = 0;
    for (const MeshChannel& ch : p.channels)
        if (ch.name == "cc0") acc = ch.slots.size();
    CHECK(acc == 8);   // 2 x 4 accumulators
    // One that fits is one block, as before (and its A and B rings of two rounds).
    const DistributedProgram q = passes(gemm(32), d);
    CHECK(feeds(q).at("A") == 2 * 2);
    // With an init and a requantized epilogue on its sub-blocks' chains, fed in their order.
    gen::DistributedGemm r = gemm(64);
    r.init = "bias";
    r.c_type = "int8";
    r.acc_type = "int32";
    r.requant = "channels";
    r.act = "relu";
    const DistributedProgram e = gen::generate_distributed_gemm(r, d);
    const TileProgram in = distributed_inputs(e);
    const TileOpsCheck tc = check_tileops(e, in);
    CHECK(tc.bad.empty());
    CHECK(tc.trace.has_value());
}

TEST_CASE("M5-2b: on a mesh, each node's block runs in sub-blocks", "[program][csp][distributed][gen][subblock]") {
    // 64 x 64 on 2x2: each node a 2 x 2 block, in 1 x 2 sub-blocks, column order; A and B streamed east and south.
    // K is 32, so a node's held panels (2 x 2 tiles each) fit the deck's 16 L3 slots.
    gen::DistributedGemm g = gemm(64);
    g.k = 32;
    g.sub_rows = 1;
    g.sub_cols = 2;
    g.order = "col";
    (void)passes(g, device("kpu_dmm_2x2.json"));
    g.order = "row";
    g.stage_a = true;
    g.sub_rows = 1;
    g.sub_cols = 1;
    (void)passes(g, device("kpu_dmm_2x2.json"));
}

TEST_CASE("M5-2b: what the sub-blocks cannot be is refused by name", "[program][csp][distributed][gen][subblock]") {
    const auto refused = [](gen::DistributedGemm g, const char* deck, const std::string& why) {
        CAPTURE(why);
        try {
            (void)gen::generate_distributed_gemm(g, device(deck));
            FAIL("generated");
        } catch (const gen::DistributedGenError& e) {
            CHECK_THAT(e.what(), ContainsSubstring(why));
        }
    };
    gen::DistributedGemm g = gemm(64);
    g.order = "diagonal";
    refused(g, "kpu_dmm_1x1_s1.json", "row or col");
    g.order = "col";
    g.stage_a = true;
    refused(g, "kpu_dmm_1x1_s1.json", "order row");
    g.order = "row";
    g.stage_a = false;
    g.sub_rows = 3;
    g.sub_cols = 1;
    refused(g, "kpu_dmm_1x1_s1.json", "does not divide a node's 4x4 block");
    g.sub_cols = 0;
    refused(g, "kpu_dmm_1x1_s1.json", "given together");
    g.sub_rows = g.sub_cols = 4;
    refused(g, "kpu_dmm_1x1_s1.json", "24 L2 slots for a 4x4 sub-block, and it has 16");
    g.sub_rows = g.sub_cols = 0;
    g.l2_buffers = 0;
    refused(g, "kpu_dmm_1x1_s1.json", "l2_buffers 0: 1 to 64 rounds");
    g.l2_buffers = 65;
    refused(g, "kpu_dmm_1x1_s1.json", "l2_buffers 65: 1 to 64 rounds");
    g.l2_buffers = 3;   // three rounds of a 2 x 2 sub-block: 3 x (2 + 2 + 4) = 24, and the L2 has 16
    g.sub_rows = g.sub_cols = 2;
    refused(g, "kpu_dmm_1x1_s1.json", "24 L2 slots for a 2x2 sub-block, and it has 16");
    g.sub_rows = g.sub_cols = 0;
    {   // three rounds of a 1 x 1 sub-block: 3 x (1 + 1 + 1) = 9, round k mod 3
        gen::DistributedGemm three = g;
        three.sub_rows = three.sub_cols = 1;
        const DistributedProgram p3 = gen::generate_distributed_gemm(three, device("kpu_dmm_1x1_s1.json"));
        int seen = 0;
        for (const MeshChannel& ch : p3.channels) {
            if (ch.name == "fa0") CHECK(ch.slots == std::vector<std::uint32_t>{0, 1, 2});
            if (ch.name == "fb0") CHECK(ch.slots == std::vector<std::uint32_t>{3, 4, 5});
            if (ch.name == "cc0") CHECK(ch.slots == std::vector<std::uint32_t>{6, 7, 8});
            seen += ch.name == "fa0" || ch.name == "fb0" || ch.name == "cc0";
        }
        CHECK(seen == 3);
    }
    g.l2_buffers = 2;   // two rounds of a 2 x 2 sub-block: 2 x (2 + 2 + 4) = 16, the largest that fits
    const DistributedProgram two = gen::generate_distributed_gemm(g, device("kpu_dmm_1x1_s1.json"));
    for (const MeshChannel& ch : two.channels)
        if (ch.name == "cc0") CHECK(ch.slots.size() == 8);   // two rounds of 2 x 2 accumulators
    gen::DistributedGemm big = gemm(64);   // K in 4 tiles: a staged 1 x 1 panel takes 4 + 1 + 1, and an init 2 more
    big.stage_a = true;
    big.init = "bias";
    platform::DeviceSpecification tiny = device("kpu_dmm_1x1_s1.json");
    tiny.cluster->compute_tile.l2.slots = 7;
    try {
        (void)gen::generate_distributed_gemm(big, tiny);
        FAIL("generated");
    } catch (const gen::DistributedGenError& e) {
        CHECK_THAT(e.what(), ContainsSubstring("8 L2 slots for even a 1x1 sub-block, and it has 7"));
    }
}
