// ============================================================================
// tests/program/test_csp_gen_distributed_epilogue.cpp
// The native csp 2 gemm generator's epilogue (the one-format migration's M5-2a; #759's forms): a bias row, a
// requantization by one scale or per channel, an activation and a block format, on the Combiner or on the
// BlockMover's drain, on 1x1 and 2x2 meshes. The flat generator made these only as text the translator converted;
// the migration retires both.
//
// Every program passes the checker (D0-D4), L-B computes C, and its tile-op trace replays to L-B's values. C is checked
// against an independent reference: A . B by plain loops over the whole matrices, then its init and each stage by
// its scalar function. It shares no data movement with the program, so a tile fed to the wrong chain, a vector of
// the wrong column or a stage out of order shows as a wrong C.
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
#include <sw/kpu/program/tile_kernels.hpp>

#include <cstdint>
#include <string>
#include <vector>

using namespace sw::kpu::program;
using namespace sw::kpu::program::csp;
using Catch::Matchers::ContainsSubstring;

namespace {

// A mesh deck, with L2 room for every case here: the epilogue's vectors take two rounds of slots of their own.
platform::DeviceSpecification device(const char* f, const std::string& mac) {
    platform::DeviceSpecification d = platform::read_spec_file(std::string("tests/program/deploy/") + f).device(0);
    d.cluster->compute_tile.l2.slots = 16;
    ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, mac);
    return d;
}

gen::DistributedGemm gemm(const std::string& dtype) {
    gen::DistributedGemm g;
    g.m = g.n = g.k = 32;
    g.tile = 16;
    g.ab_type = dtype;
    g.c_type = dtype == "int8" ? "int32" : "fp32";
    return g;
}

double value(const TensorOperand& t, Dim r, Dim c) {
    return t.fp32() ? static_cast<double>(t.at(r, c)) : numeric::decode(t.type, t.word(r, c));
}

// The reference C: A . B by plain loops, the init, then the stages in the Combiner's order, each by its scalar
// function (activate, numeric::requantize; numeric::block_convert over each tile's elements, row-major, as the
// format's blocks run). The inputs are small integers, so every sum is exact in fp32 and in int32.
TileProgram reference(const gen::DistributedGemm& g, const TileProgram& in, const TileProgram& lb) {
    TileProgram want = lb;
    TensorOperand& C = want.operand("C");
    const TensorOperand& A = in.operand("A");
    const TensorOperand& B = in.operand("B");
    const std::string acc = g.acc_type.empty() ? g.c_type : g.acc_type;
    ActivationFn fn = ActivationFn::Relu;
    if (!g.act.empty()) REQUIRE(parse_activation(g.act, fn));
    for (Dim i = 0; i < g.m; ++i)
        for (Dim j = 0; j < g.n; ++j) {
            double y = 0;
            for (Dim k = 0; k < g.k; ++k) y += value(A, i, k) * value(B, k, j);
            if (g.init == "bias") y += value(in.operand("D"), i, j);
            if (g.init == "bias-row") y += value(in.operand("b"), j, 0);
            if (g.init == "accumulate") y += value(in.operand("C"), i, j);
            if (g.bias) y += value(in.operand("b"), j, 0);
            if (g.c_type == "fp32") {
                float f = static_cast<float>(y);
                if (!g.act.empty()) f = activate(f, fn);
                C.at(i, j) = f;
                continue;
            }
            numeric::Word w = numeric::encode(acc, y);
            if (g.requant == "scale") w = numeric::requantize(acc, g.c_type, w, g.requant_m, g.requant_shift);
            if (g.requant == "channels")
                w = numeric::requantize(acc, g.c_type, w, static_cast<std::int64_t>(value(in.operand("qm"), j, 0)),
                                        static_cast<int>(value(in.operand("qs"), j, 0)));
            if (g.act == "relu" && numeric::decode(g.c_type, w) < 0) w = numeric::encode(g.c_type, 0.0);
            C.set_word(i, j, w);
        }
    if (!g.format.empty())
        for (Dim ti = 0; ti < C.n_tile_rows(); ++ti)
            for (Dim tj = 0; tj < C.n_tile_cols(); ++tj) {
                std::vector<float> v;
                for (Dim r = C.row_begin(ti); r < C.row_end(ti); ++r)
                    for (Dim c = C.col_begin(tj); c < C.col_end(tj); ++c) v.push_back(C.at(r, c));
                numeric::block_convert(g.format, v.data(), v.size());
                std::size_t n = 0;
                for (Dim r = C.row_begin(ti); r < C.row_end(ti); ++r)
                    for (Dim c = C.col_begin(tj); c < C.col_end(tj); ++c) C.at(r, c) = v[n++];
            }
    return want;
}

// D0-D4, L-B against the reference, the tile-op trace's replay, and the text's round trip.
DistributedProgram passes(const gen::DistributedGemm& g, const char* deploy) {
    const platform::DeviceSpecification d = device(deploy, g.ab_type == "int8" ? "int8" : "fp32");
    const DistributedProgram p = gen::generate_distributed_gemm(g, d);
    const std::string text = lang::print_distributed(p);
    INFO(deploy << "\n" << text);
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
    CHECK(tc.no_trace.empty());   // every epilogue here has a tile-op trace form, and its trace must replay
    CHECK(tc.trace.has_value());
    REQUIRE(tc.lb_result);
    const TileProgram want = reference(g, in, *tc.lb_result);
    const OperandsCheck c = check_operands(*tc.lb_result, want);
    INFO(c.summary());
    CHECK(c.pass);
    return p;
}

}  // namespace

TEST_CASE("M5-2a: a linear's bias and activation, on the Combiner and on the drain, on 1x1 and 2x2 meshes",
          "[program][csp][distributed][gen][epilogue]") {
    for (const char* deploy : {"kpu_dmm_1x1_s1.json", "kpu_dmm_2x2.json"})
        for (const char* at : {"combiner", "bm.egress"})
            for (const char* act : {"relu", "gelu", "silu", "atan"}) {
                CAPTURE(deploy, at, act);
                gen::DistributedGemm g = gemm("fp32");
                g.bias = true;
                g.act = act;
                g.at = at;
                const DistributedProgram p = passes(g, deploy);
                // The stages are where `at` says, and nowhere else.
                for (const MeshAction& a : p.actions) {
                    const bool opens = a.kind == MeshAction::Kind::Call && !a.accumulate;
                    const bool here = std::string(at) == "combiner" ? opens : a.kind == MeshAction::Kind::Drain;
                    CHECK(a.epilogue.empty() != here);
                }
            }
}

TEST_CASE("M5-2a: a block format converts the activated result, at either place", "[program][csp][distributed][gen][epilogue]") {
    for (const char* format : {"mxint8", "mxfp8"})
        for (const char* at : {"combiner", "bm.egress"}) {
            CAPTURE(format, at);
            gen::DistributedGemm g = gemm("fp32");
            g.bias = true;
            g.act = "relu";
            g.format = format;
            g.at = at;
            (void)passes(g, "kpu_dmm_2x2.json");
        }
    gen::DistributedGemm g = gemm("fp32");   // a format alone
    g.format = "mxint8";
    (void)passes(g, "kpu_dmm_1x1_s1.json");
}

TEST_CASE("M5-2a: an int8 result requantized by one scale or per channel, with a bias, relu and an init",
          "[program][csp][distributed][gen][epilogue][requant]") {
    for (const char* deploy : {"kpu_dmm_1x1_s1.json", "kpu_dmm_2x2.json"})
        for (const char* requant : {"scale", "channels"})
            for (const char* init : {"none", "bias", "bias-row"})
                for (const bool bias : {false, true}) {
                    if (bias && std::string(init) == "bias-row") continue;   // both would be b: refused below
                    CAPTURE(deploy, requant, init, bias);
                    gen::DistributedGemm g = gemm("int8");
                    g.c_type = "int8";
                    g.acc_type = "int32";
                    g.requant = requant;
                    g.requant_m = 3;
                    g.requant_shift = 4;
                    g.init = init;
                    g.bias = bias;
                    g.act = "relu";
                    (void)passes(g, deploy);
                }
}

TEST_CASE("M5-2a: each epilogue vector tile streams in once per column and is fed once per chain",
          "[program][csp][distributed][gen][epilogue]") {
    gen::DistributedGemm g = gemm("int8");
    g.c_type = "int8";
    g.acc_type = "int32";
    g.requant = "channels";
    g.bias = true;
    // Two columns per node on 1x1, one per node on 2x2 (pushed south to row 1): C's 2 x 2 tiles either way.
    for (const char* deploy : {"kpu_dmm_1x1_s1.json", "kpu_dmm_2x2.json"}) {
        const DistributedProgram p = passes(g, deploy);
        for (const char* v : {"b", "qm", "qs"}) {
            CAPTURE(deploy, v);
            std::size_t loads = 0, feeds = 0;
            for (const MeshAction& a : p.actions) {
                if (a.tile.operand != v) continue;
                loads += a.kind == MeshAction::Kind::Load;
                feeds += a.kind == MeshAction::Kind::Feed;
            }
            CHECK(loads == 2);        // C's 2 tile columns, each loaded once, at row 0
            CHECK(feeds == 2 * 2);    // one per chain
        }
    }
}

TEST_CASE("M5-2a: a per-channel scale's inputs keep to their domains", "[program][csp][distributed][gen][epilogue][requant]") {
    gen::DistributedGemm g = gemm("int8");
    g.c_type = "int8";
    g.acc_type = "int32";
    g.requant = "channels";
    const DistributedProgram p = gen::generate_distributed_gemm(g, device("kpu_dmm_1x1_s1.json", "int8"));
    const TileProgram in = distributed_inputs(p);
    for (Dim j = 0; j < g.n; ++j) {
        CAPTURE(j);
        const double m = value(in.operand("qm"), j, 0), s = value(in.operand("qs"), j, 0);
        CHECK((m >= 16384 && m < 32768));
        CHECK((s >= 22 && s <= 28));
    }
}

TEST_CASE("M5-2a: what the epilogue cannot be is refused by name", "[program][csp][distributed][gen][epilogue]") {
    const auto refused = [](gen::DistributedGemm g, const std::string& why) {
        CAPTURE(why);
        try {
            (void)gen::generate_distributed_gemm(g, device("kpu_dmm_1x1_s1.json", g.ab_type));
            FAIL("generated");
        } catch (const gen::DistributedGenError& e) {
            CHECK_THAT(e.what(), ContainsSubstring(why));
        }
    };
    gen::DistributedGemm q = gemm("int8");
    q.c_type = "int8";
    q.requant = "scale";
    refused(q, "needs its accumulator's number system");
    q.acc_type = "int32";
    q.at = "bm.egress";
    refused(q, "scaled on the Combiner");
    q.at = "combiner";
    q.init = "accumulate";
    refused(q, "init accumulate");
    q.init = "none";
    q.act = "gelu";
    refused(q, "relu only");
    q.act.clear();
    q.requant = "rounded";
    refused(q, "none, scale or channels");
    gen::DistributedGemm i = gemm("int8");
    i.acc_type = "int32";
    refused(i, "only to be requantized");
    i.acc_type.clear();
    i.bias = true;
    refused(i, "a bias adds to an fp32 result");
    gen::DistributedGemm f = gemm("fp32");
    f.bias = true;
    f.init = "bias-row";
    refused(f, "would both be b");
    f.init = "none";
    f.format = "mxint4";
    refused(f, "mxint8 or mxfp8");
    f.format.clear();
    f.at = "fabric";
    refused(f, "combiner or bm.egress");
    gen::DistributedGemm n = gemm("int8");
    n.format = "mxint8";
    refused(n, "a block format converts an fp32 result");
}

TEST_CASE("M5-2a: an index vector that is also a scale's shift keeps to both domains",
          "[program][csp][distributed][epilogue][requant]") {
    // CodeRabbit on #806: the shift's domain (22..28) overwrote the index's (the rows it indexes), so a gather
    // refused the inputs. Both hold together in 0..min(rows, 63) - 1; a multiplier keeps its own domain.
    for (const Dim rows : {Dim{16}, Dim{100}}) {
        CAPTURE(rows);
        DistributedProgram p;
        p.name = "both";
        p.rows = p.cols = 1;
        p.operands = {MeshOperand{"X", false, rows, 16, 16, 16, "int32", "in"},
                      MeshOperand{"idx", true, 16, 1, 16, 1, "int32", "in"},
                      MeshOperand{"qm", true, 16, 1, 16, 1, "int32", "in"}};
        MeshAction gather;   // a load that gathers X's rows by idx
        gather.kind = MeshAction::Kind::Load;
        gather.tile = TileCoord{"X", 0, 0};
        gather.rows = "X";
        gather.index = "idx";
        MeshAction call;     // a per-channel scale reading qm (its multipliers) and idx (its shifts)
        call.kind = MeshAction::Kind::Call;
        call.op = "gemm";
        call.args = {SlotRef{SlotRef::Pool::L2, 0, 0}, SlotRef{SlotRef::Pool::L2, 0, 1}};
        call.arg_tiles = {TileCoord{"qm", 0, 0}, TileCoord{"idx", 0, 0}};
        call.epilogue = {EpilogueStage{"scale", 2, 1, 0}};
        p.actions = {gather, call};
        const TileProgram in = distributed_inputs(p);
        for (Dim r = 0; r < 16; ++r) {
            CAPTURE(r);
            const double i = value(in.operand("idx"), r, 0), m = value(in.operand("qm"), r, 0);
            CHECK((i >= 0 && i < static_cast<double>(std::min<Dim>(rows, 63))));
            CHECK((m >= 16384 && m < 32768));
        }
    }
}
