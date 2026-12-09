// ============================================================================
// tests/program/test_numeric_kernels.cpp
// The number systems and element kernels every level computes with, and the deployment's vector units: what the
// flat requantization, block-format, linear and typed-values tests checked below the program format, gathered
// here when those files retired with the flat machinery (the one-format migration's M5-2c). Their program-level
// properties are csp 2's now: test_csp_gen_distributed_epilogue (values), test_csp2_epilogue_trace (the tile-op trace
// trace, and a stage's placement).
//
// The references are computed here, independently: a requantization in double precision (exact for these
// magnitudes), block conversions worked by hand, activations against values computed elsewhere.
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/numeric.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/tile_kernels.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace sw::kpu::program;
using Catch::Matchers::ContainsSubstring;

namespace {

constexpr long long kM = 3;
constexpr int kShift = 9;

// x * m / 2^shift in double (exact here), ties to even, clamped to int8.
long long expected(long long x, long long m, int shift) {
    const double q = std::nearbyint(std::ldexp(static_cast<double>(x * m), -shift));
    return static_cast<long long>(std::clamp(q, -128.0, 127.0));
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

std::vector<float> wide_values(std::size_t n) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i)
        v[i] = std::ldexp(float((i * 37) % 101) - 50.0f, static_cast<int>(i % 9) - 4) / 7.0f;
    return v;
}

std::int32_t wrap32(long long x) { return static_cast<std::int32_t>(static_cast<std::uint32_t>(x)); }

}  // namespace

TEST_CASE("typed values: the registry's number systems, on Universal", "[program][numeric]") {
    CHECK(numeric::names() == "fp32, int8, int32");
    CHECK(numeric::mac_names() == "fp32 -> fp32, int8 -> int32");
    CHECK(numeric::find("posit16") == nullptr);
    CHECK_THROWS_WITH(numeric::get("posit16"), ContainsSubstring("'posit16' is not a registered number system"));
    // int8's word is its two's-complement byte, zero-extended.
    CHECK(numeric::encode("int8", -1) == 0xFFu);
    CHECK(numeric::encode("int8", -128) == 0x80u);
    CHECK(numeric::encode("int8", 127) == 0x7Fu);
    CHECK(numeric::decode("int8", 0xFFu) == -1.0);
    CHECK(numeric::decode("int8", 0x80u) == -128.0);
    CHECK(numeric::encode("int8", 200) == numeric::encode("int8", -56));   // modulo 2^8
    CHECK(numeric::decode("int32", numeric::encode("int32", -7)) == -7.0);
    CHECK(numeric::decode("int32", 0x80000000u) == -2147483648.0);
    // fp32's word is the float.
    CHECK(numeric::encode("fp32", 1.5) == numeric::word_of(1.5f));
    for (std::int32_t v : {-128, -1, 0, 1, 127})
        CHECK(numeric::decode("int8", numeric::encode("int8", v)) == double(v));
    // Modulo 2^N for any finite value, even past long long's range; a non-finite one is refused.
    CHECK(numeric::encode("int8", 18446744073709551616.0) == 0u);           // 2^64
    CHECK(numeric::encode("int8", 1099511627781.0) == 5u);                  // 2^40 + 5
    CHECK(numeric::encode("int32", -18446744073709551616.0) == 0u);
    CHECK(numeric::encode("int8", -3.7) == numeric::encode("int8", -3));    // truncated
    CHECK_THROWS_WITH(numeric::encode("int8", std::nan("")), ContainsSubstring("has no integer<8> encoding"));
    CHECK_THROWS_WITH(numeric::encode("int32", HUGE_VAL), ContainsSubstring("has no integer<32> encoding"));
}

TEST_CASE("typed values: the int8 -> int32 MAC wraps at 32 bits", "[program][numeric]") {
    const numeric::Mac mac = numeric::mac("int8", "int32");
    REQUIRE(mac);
    CHECK(numeric::mac("int8", "fp32") == nullptr);
    CHECK(numeric::mac("int32", "int32") == nullptr);
    // 1x1x2: c = 2147483600 + (-128)(-128) + 127*127, past INT32_MAX: it wraps.
    const numeric::Word a[2] = {numeric::encode("int8", -128), numeric::encode("int8", 127)};
    const numeric::Word b[2] = {numeric::encode("int8", -128), numeric::encode("int8", 127)};
    numeric::Word c[1] = {numeric::encode("int32", 2147483600)};
    mac(a, b, c, 1, 1, 2);
    CHECK(numeric::decode("int32", c[0]) == double(wrap32(2147483600LL + 16384 + 16129)));
    CHECK(numeric::decode("int32", c[0]) < 0);
}

TEST_CASE("Requant: the registry rounds ties to even and saturates", "[program][numeric][requant]") {
    auto rq = [](long long x, long long m, int s) {
        const numeric::Word w = numeric::encode("int32", static_cast<double>(x));
        return static_cast<long long>(numeric::decode("int8", numeric::requantize("int32", "int8", w, m, s)));
    };
    CHECK(rq(100, 3, 2) == 75);
    CHECK(rq(10, 1, 2) == 2);                            // 2.5: ties to even
    CHECK(rq(14, 1, 2) == 4);                            // 3.5
    CHECK(rq(-10, 1, 2) == -2);                          // -2.5
    CHECK(rq(-14, 1, 2) == -4);
    CHECK(rq(11, 1, 2) == 3);                            // 2.75
    CHECK(rq(1000, 1, 0) == 127);                        // saturated
    CHECK(rq(-1000, 1, 0) == -128);
    CHECK(rq(7, -2, 1) == -7);                           // a negative multiplier
    CHECK(rq(2147483647, 2147483647, 62) == 1);          // the widest product: (2^31 - 1)^2 / 2^62 -> 1
    for (long long x = -3000; x <= 3000; x += 7) CHECK(rq(x, kM, kShift) == expected(x, kM, kShift));
    CHECK_THROWS_WITH(numeric::requantize("fp32", "int8", 0, 1, 0), ContainsSubstring("both must be integers"));
    CHECK_THROWS_WITH(numeric::requantize("int32", "int8", 0, 1LL << 31, 0), ContainsSubstring("outside (-2^31, 2^31)"));
    CHECK_THROWS_WITH(numeric::requantize("int32", "int8", 0, 1, 63), ContainsSubstring("outside 0..62"));
}

TEST_CASE("Block formats: the registry converts as Universal's mxint8 and mxfp8 do", "[program][numeric][mx]") {
    CHECK(numeric::is_block_format("mxint8"));
    CHECK(numeric::is_block_format("mxfp8"));
    CHECK_FALSE(numeric::is_block_format("int8"));
    CHECK(numeric::block_format_names() == "mxint8, mxfp8");
    CHECK_THROWS_WITH(numeric::block_convert("mxfp4", nullptr, 0), ContainsSubstring("'mxfp4' is not a block format"));
    for (std::size_t n : {std::size_t{256}, std::size_t{70}}) {     // whole blocks, and a short last one
        CAPTURE(n);
        const std::vector<float> in = wide_values(n);
        std::vector<float> i8 = in, f8 = in;
        numeric::block_convert("mxint8", i8.data(), i8.size());
        numeric::block_convert("mxfp8", f8.data(), f8.size());
        CHECK_FALSE(same_bits(i8, in));                  // the formats lose precision on these values
        CHECK_FALSE(same_bits(f8, in));
        // A converted tile is what the format represents: converting it again changes nothing.
        std::vector<float> again = i8;
        numeric::block_convert("mxint8", again.data(), again.size());
        CHECK(same_bits(again, i8));
    }
    // Worked by hand. A block whose largest magnitude is 100 has shared exponent floor(log2 100) = 6.
    // MXINT8's elements reach 2^6, so its scale is 2^0 and the elements round to integers, ties to
    // even. MXFP8's (e4m3) reach 2^8, so its scale is 2^-2: 100 / 0.25 = 400 lies midway between
    // e4m3's 384 and 416, and ties to the even significand, 384 (so 96); 1.3 / 0.25 = 5.2 rounds
    // to e4m3's 5 (so 1.25); -13 / 0.25 = -52 is exact.
    std::vector<float> i8{100.0f, 1.5f, 2.5f, -3.25f, 0.0f}, f8{100.0f, 1.3f, -13.0f};
    numeric::block_convert("mxint8", i8.data(), i8.size());
    numeric::block_convert("mxfp8", f8.data(), f8.size());
    CHECK(i8 == std::vector<float>{100.0f, 2.0f, 2.0f, -3.0f, 0.0f});
    CHECK(f8 == std::vector<float>{96.0f, 1.25f, -13.0f});
    // The blocks are runs of 32: an element in the second block is scaled by that block's maximum.
    std::vector<float> two(33, 0.0f);
    two[0] = 100.0f;
    two[1] = 0.75f;                                      // block 1: scale 2^0, so 0.75 -> 1 (ties: none)
    two[32] = 0.75f;                                     // block 2, alone: exact
    numeric::block_convert("mxint8", two.data(), two.size());
    CHECK(two[1] == 1.0f);
    CHECK(two[32] == 0.75f);
    // #436's review, at the edges of the scale.
    {   // A block maximum just below 128: floor(log2) is 6 (ilogb, not a rounded log2, which gives
        // 7), so the scale is 2^6 and the largest element saturates at code 127 -- 127, not 128.
        std::vector<float> v{0x1.fffffep+6f};
        numeric::block_convert("mxint8", v.data(), v.size());
        CHECK(v[0] == 127.0f);
    }
    {   // e8m0's smallest scale, 2^-127: MXINT8's implicit 2^-6 makes its spacing 2^-133.
        std::vector<float> v{0x1p-127f, 0x1p-133f};
        numeric::block_convert("mxint8", v.data(), v.size());
        CHECK(v == std::vector<float>{0x1p-127f, 0x1p-133f});
    }
    {   // MXFP8 there too: no reciprocal of a scale below 2^-127, so no inf and no NaN.
        std::vector<float> v{0x1p-126f, 0.0f, 0.0f}, w{0x1p-120f, 0x1p-126f};
        numeric::block_convert("mxfp8", v.data(), v.size());
        numeric::block_convert("mxfp8", w.data(), w.size());
        CHECK(v == std::vector<float>{0x1p-126f, 0.0f, 0.0f});
        CHECK(w == std::vector<float>{0x1p-120f, 0x1p-126f});
    }
    // A NaN or an inf anywhere in a block makes its scale NaN, and the block reads back as NaN --
    // even beside zeros, where the largest magnitude is 0 (#436's review).
    for (const char* f : {"mxint8", "mxfp8"}) {
        CAPTURE(f);
        std::vector<float> v{std::numeric_limits<float>::quiet_NaN(), 0.0f}, w{0.0f, -std::numeric_limits<float>::infinity()};
        numeric::block_convert(f, v.data(), v.size());
        numeric::block_convert(f, w.data(), w.size());
        CHECK((std::isnan(v[0]) && std::isnan(v[1])));
        CHECK((std::isnan(w[0]) && std::isnan(w[1])));
    }
    // An element a byte, a scale a block.
    CHECK(numeric::block_bytes("mxint8", 256) == 256 + 8);
    CHECK(numeric::block_bytes("mxfp8", 70) == 70 + 3);
}

TEST_CASE("Linear: the epilogue's element functions", "[program][numeric][linear]") {
    CHECK(activate(-2.5f, ActivationFn::Relu) == 0.0f);
    CHECK(activate(3.25f, ActivationFn::Relu) == 3.25f);
    // Against values computed independently of the kernels.
    CHECK(activate(1.0f, ActivationFn::Gelu) == Catch::Approx(0.8413447460685429).epsilon(1e-6));
    CHECK(activate(-1.0f, ActivationFn::Gelu) == Catch::Approx(-0.15865525393145707).epsilon(1e-6));
    CHECK(activate(1.0f, ActivationFn::Silu) == Catch::Approx(0.7310585786300049).epsilon(1e-6));
    CHECK(activate(-2.0f, ActivationFn::Silu) == Catch::Approx(-0.23840584404423515).epsilon(1e-6));
    CHECK(activate(1.0f, ActivationFn::Atan) == Catch::Approx(0.7853981633974483).epsilon(1e-6));
    CHECK(activate(-10.0f, ActivationFn::Atan) == Catch::Approx(-1.4711276743037347).epsilon(1e-6));
}

TEST_CASE("Linear: movers.vector in the deployment spec", "[program][numeric][spec]") {
    platform::DeploymentSpec spec = platform::read_spec_file("tests/program/deploy/kpu_s1.json");
    spec.devices.at(0).movers.bm_vector =
        platform::DeviceSpecification::Movers::VectorUnit{32, 0.5, {"add", "relu"}};
    const std::string text = platform::to_json(spec);
    CHECK(text.find("\"vector\"") != std::string::npos);
    const platform::DeploymentSpec back = platform::from_json(text);
    REQUIRE(back.devices.at(0).movers.bm_vector.has_value());
    CHECK(back.devices.at(0).movers.bm_vector->lanes == 32);
    CHECK(back.devices.at(0).movers.bm_vector->rate == 0.5);
    CHECK(back.devices.at(0).movers.bm_vector->ops == std::vector<std::string>{"add", "relu"});
    CHECK_FALSE(back.devices.at(0).combiner.has_value());
    CHECK(platform::deployment_digest(back) == platform::deployment_digest(spec));

    std::string bad = text;
    bad.replace(bad.find("\"relu\""), 6, "\"tanh\"");
    CHECK_THROWS_WITH(platform::from_json(bad), ContainsSubstring("'tanh' is not a vector operation"));
}

TEST_CASE("Combiner: written at the device's top level, and its deprecated spelling movers.vector.str reads the same",
          "[program][numeric][spec][combiner]") {
    platform::DeploymentSpec spec = platform::read_spec_file("tests/program/deploy/kpu_s1.json");
    spec.devices.at(0).combiner = platform::DeviceSpecification::Movers::VectorUnit{8, 2.0, {"add", "gelu"}};
    const std::string text = platform::to_json(spec);
    CHECK(text.find("\"combiner\"") != std::string::npos);
    CHECK(text.find("\"vector\"") == std::string::npos);   // no BlockMover unit, so no movers.vector
    const platform::DeploymentSpec back = platform::from_json(text);
    REQUIRE(back.devices.at(0).combiner.has_value());
    CHECK(back.devices.at(0).combiner->lanes == 8);
    CHECK(back.devices.at(0).combiner->rate == 2.0);
    CHECK(back.devices.at(0).combiner->ops == std::vector<std::string>{"add", "gelu"});

    // The old spelling reads as the same Combiner, with the same digest.
    nlohmann::json legacy = nlohmann::json::parse(text);
    nlohmann::json& dev = legacy["devices"][0];
    dev["movers"]["vector"] = nlohmann::json{{"str", dev["combiner"]}};
    dev.erase("combiner");
    const platform::DeploymentSpec old = platform::from_json(legacy.dump());
    REQUIRE(old.devices.at(0).combiner.has_value());
    CHECK(old.devices.at(0).combiner->ops == back.devices.at(0).combiner->ops);
    CHECK(platform::deployment_digest(old) == platform::deployment_digest(back));
    CHECK(platform::to_json(old) == text);

    // Both spellings at once are refused rather than one silently winning.
    nlohmann::json both = nlohmann::json::parse(text);
    both["devices"][0]["movers"]["vector"] = nlohmann::json{{"str", both["devices"][0]["combiner"]}};
    CHECK_THROWS_WITH(platform::from_json(both.dump()), ContainsSubstring("declares both combiner and"));
    // A bad combiner is refused by its own name.
    std::string bad = text;
    bad.replace(bad.find("\"gelu\""), 6, "\"tanh\"");
    CHECK_THROWS_WITH(platform::from_json(bad), ContainsSubstring("combiner.ops: 'tanh' is not a vector operation"));
}
