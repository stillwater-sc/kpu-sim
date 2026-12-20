// ============================================================================
// tests/program/test_csp2_epilogue_trace.cpp
// A csp 2 epilogue in the tile-op trace (the one-format migration's M5-2c): what the flat requantization, block-format
// and linear tests checked of the trace, on programs the native gemm generator makes. Each stage is recorded as its
// op (REQUANT with C's accumulator, REQUANT_CHANNELS, BIAS_ADD, ACTIVATION, BLOCK_CONVERT), at the opset that
// introduced it; the trace serializes with its values, reads back, and replays to L-B's values word for word.
// What the stages refuse is refused by name: a shift outside 0..62 where L-B uses it, an unknown format or
// activation where the reader meets it.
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
#include <sw/kpu/program/numeric.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/serialize/tileops_format.hpp>
#include <sw/kpu/program/tile_program_reference.hpp>

#include <cstring>
#include <sstream>
#include <string>

using namespace sw::kpu::program;
using namespace sw::kpu::program::csp;
using Catch::Matchers::ContainsSubstring;

namespace {

DistributedProgram program(const gen::DistributedGemm& g) {
    platform::DeviceSpecification d = platform::read_spec_file("tests/program/deploy/kpu_dmm_1x1_s1.json").device(0);
    ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, g.ab_type);
    return gen::generate_distributed_gemm(g, d);
}

gen::DistributedGemm requantized(const char* how) {
    gen::DistributedGemm g;
    g.m = g.n = g.k = 32;
    g.tile = 16;
    g.c_type = "int8";
    g.acc_type = "int32";
    g.requant = how;
    g.requant_m = 3;
    g.requant_shift = 9;
    return g;
}

gen::DistributedGemm linear(const char* act, const char* at, const char* format = "") {
    gen::DistributedGemm g;
    g.m = g.n = g.k = 32;
    g.tile = 16;
    g.ab_type = g.c_type = "fp32";
    g.bias = true;
    g.act = act;
    g.at = at;
    g.format = format;
    return g;
}

// The program's trace, with its values, as .tileops text.
struct Traced {
    TileProgram trace, lb;
    std::string text;
};
Traced traced(const DistributedProgram& p, const TileProgram& in) {
    const TileOpsCheck c = check_tileops(p, in);
    INFO(c.bad << c.no_trace);
    REQUIRE(c.bad.empty());
    REQUIRE(c.trace);
    REQUIRE(c.lb_result);
    std::ostringstream os;
    serialize::WriteOptions with_values;
    with_values.include_values = true;
    serialize::write_tileops(os, *c.trace, with_values);
    return Traced{*c.trace, *c.lb_result, os.str()};
}

// Read back and replayed, C is L-B's word for word.
void replays(const Traced& t) {
    std::istringstream is(t.text);
    TileProgram back = serialize::read_tileops(is);
    (void)TileProgramReference().run(back);
    const auto& a = back.operand("C").values;
    const auto& b = t.lb.operand("C").values;
    CHECK((a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0));
}

std::size_t count(const TileProgram& t, TileOpKind k) {
    std::size_t n = 0;
    for (const TileOp& op : t.ops()) n += op.kind == k;
    return n;
}

}  // namespace

TEST_CASE("csp 2 epilogue trace: REQUANT, with C's accumulator, at opset 1.7, reads back and replays",
          "[program][csp][distributed][tileops][requant]") {
    const DistributedProgram p = program(requantized("scale"));
    const Traced t = traced(p, distributed_inputs(p));
    CHECK(t.trace.operand("C").acc == "int32");
    for (const TileOp& op : t.trace.ops())
        if (op.kind == TileOpKind::Requant) {
            CHECK(op.scale_m == 3);
            CHECK(op.scale_shift == 9);
        }
    CHECK(count(t.trace, TileOpKind::Requant) == 4);   // one per C tile, once its chain ends
    CHECK_THAT(t.text, ContainsSubstring("OPSET tile 1.7.0"));
    CHECK_THAT(t.text, ContainsSubstring("type=int8 acc=int32"));
    CHECK_THAT(t.text, ContainsSubstring("kind=REQUANT out=C:0,0 m=3 shift=9"));
    replays(t);
}

TEST_CASE("csp 2 epilogue trace: a per-channel scale is REQUANT_CHANNELS at opset 1.9, and a bad shift is refused",
          "[program][csp][distributed][tileops][requant]") {
    gen::DistributedGemm g = requantized("channels");
    g.bias = true;
    g.act = "relu";
    const DistributedProgram p = program(g);
    const TileProgram in = distributed_inputs(p);
    const Traced t = traced(p, in);
    CHECK(count(t.trace, TileOpKind::RequantChannels) == 4);
    CHECK(count(t.trace, TileOpKind::BiasAdd) == 4);
    CHECK(count(t.trace, TileOpKind::Activation) == 4);
    CHECK_THAT(t.text, ContainsSubstring("OPSET tile 1.9.0"));
    CHECK_THAT(t.text, ContainsSubstring("kind=REQUANT_CHANNELS in=qm:0,0;qs:0,0 out=C:0,0"));
    replays(t);
    // A shift outside 0..62 is refused where L-B uses it, naming it.
    TileProgram bad = in;
    bad.operand("qs").set_word(3, 0, numeric::encode("int32", 63.0));
    DistributedBehavioral lb;
    CHECK_THROWS_WITH(lb.run(p, bad), ContainsSubstring("the shift 63 is outside 0..62"));
}

TEST_CASE("csp 2 epilogue trace: a linear's BIAS_ADD and ACTIVATION, at either place, read back and replay",
          "[program][csp][distributed][tileops][linear]") {
    for (const char* at : {"combiner", "bm.egress"})
        for (const char* act : {"relu", "gelu", "silu", "atan"}) {
            CAPTURE(at, act);
            const DistributedProgram p = program(linear(act, at));
            const Traced t = traced(p, distributed_inputs(p));
            CHECK(count(t.trace, TileOpKind::BiasAdd) == 4);
            CHECK(count(t.trace, TileOpKind::Activation) == 4);
            CHECK_THAT(t.text, ContainsSubstring("OP kind=BIAS_ADD in="));
            CHECK_THAT(t.text, ContainsSubstring(std::string(" act=") + act));
            replays(t);
        }
    // An activation the reader does not know is refused by name.
    const DistributedProgram p = program(linear("silu", "combiner"));
    std::string text = traced(p, distributed_inputs(p)).text;
    text.replace(text.find(" act=silu"), 9, " act=tanh");
    std::istringstream is(text);
    CHECK_THROWS_WITH(serialize::read_tileops(is), ContainsSubstring("act=tanh: relu, gelu, silu or atan"));
}

TEST_CASE("csp 2 epilogue trace: BLOCK_CONVERT at opset 1.6 reads back and replays; an unknown format is refused",
          "[program][csp][distributed][tileops][mx]") {
    for (const char* format : {"mxint8", "mxfp8"})
        for (const char* at : {"combiner", "bm.egress"}) {
            CAPTURE(format, at);
            const DistributedProgram p = program(linear("relu", at, format));
            const Traced t = traced(p, distributed_inputs(p));
            CHECK(count(t.trace, TileOpKind::BlockConvert) == 4);
            for (const TileOp& op : t.trace.ops())
                if (op.kind == TileOpKind::BlockConvert) CHECK(op.format == format);
            CHECK_THAT(t.text, ContainsSubstring("OPSET tile 1.6.0"));
            CHECK_THAT(t.text, ContainsSubstring(std::string("kind=BLOCK_CONVERT out=C:0,0 format=") + format));
            replays(t);
        }
    const DistributedProgram p = program(linear("relu", "combiner", "mxfp8"));
    std::string text = traced(p, distributed_inputs(p)).text;
    text.replace(text.find("format=mxfp8"), 12, "format=mxfp4");
    std::istringstream is(text);
    CHECK_THROWS_WITH(serialize::read_tileops(is), ContainsSubstring("BLOCK_CONVERT format=mxfp4"));
}

TEST_CASE("csp 2 epilogue: a stage runs where the device has it, or the program is refused (D2)",
          "[program][csp][distributed][check][linear]") {
    // The flat language's placement check, carried to csp 2: a gemm's epilogue on the Combiner, a drain's on the
    // BlockMover's vector unit. A unit the deck does not declare is not checked (the mesh decks declare none).
    platform::DeviceSpecification d = platform::read_spec_file("tests/program/deploy/kpu_dmm_1x1_s1.json").device(0);
    ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, "fp32");
    const auto rules = [&](const gen::DistributedGemm& g) {
        std::string v;
        for (const auto& x : check_distributed(gen::generate_distributed_gemm(g, d), d)) v += x.rule + " " + x.message + "\n";
        return v;
    };
    CHECK(rules(linear("atan", "combiner")).empty());   // undeclared: not checked
    // A mesh's units are its cluster's (the flat fields are views derived from it): set both, as the reader does.
    using Unit = platform::DeviceSpecification::Movers::VectorUnit;
    d.cluster->compute_tile.combiner = d.combiner = Unit{16, 1.0, {"add", "relu", "gelu", "silu", "scale"}};
    d.cluster->l3_tile.block_movers.vector = d.movers.bm_vector = Unit{16, 1.0, {"add", "relu"}};
    CHECK(rules(linear("gelu", "combiner")).empty());
    CHECK_THAT(rules(linear("atan", "combiner")),
               ContainsSubstring("D2 cf[0] C[0,0]: its epilogue's atan runs on the Combiner, which on device \"" + d.name +
                                 "\" runs add, relu, gelu, silu, scale, not atan"));
    CHECK(rules(linear("relu", "bm.egress")).empty());
    CHECK_THAT(rules(linear("gelu", "bm.egress")),
               ContainsSubstring("its epilogue's gelu runs on the BlockMover's vector unit, which on device \"" + d.name +
                                 "\" runs add, relu, not gelu"));
}
