// ============================================================================
// tests/program/test_domain_flow_record.cpp
// The version-6 domain-flow record's reader, on the checked-in v6 records (tests/fixtures/v6, unpacked by
// v6_fixtures_extract): nothing writes v6 any more, and the reader still reads it, refusing what it cannot hold
// and a snapshot whose range wraps. The flat L-B's writer cases retired with it (the one-format migration's
// M5-2f); version 7, L-B's and the mesh machine's csp 2 record, is test_dflow_mesh's and the machine-dflow
// tests'. And tile_check's per-tile report.
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/record/domain_flow_record.hpp>
#include <sw/kpu/program/tile_check.hpp>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#ifndef KPU_V6
#define KPU_V6 "build/v6_fixtures"
#endif

using namespace sw::kpu::program;
using Catch::Matchers::ContainsSubstring;

namespace {

std::string slurp(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// A copy of a checked-in v6 record, to edit.
std::filesystem::path copy_of(const std::string& bundle, const std::string& name) {
    const auto dir = std::filesystem::temp_directory_path() / ("kpu-dflow-test-" + name);
    std::filesystem::remove_all(dir);
    std::filesystem::copy(std::string(KPU_V6) + "/" + bundle, dir, std::filesystem::copy_options::recursive);
    return dir;
}

}  // namespace

TEST_CASE("dflow: the v6 reader reads a checked-in record, and refuses what this build does not carry", "[dflow][record][v6]") {
    const auto dir = copy_of("csp_matmul_48x48x48_t16.dflow", "v6-elements");
    const record::DomainFlowRecord a = record::read_dflow(dir.string());
    CHECK_FALSE(a.snapshots.empty());
    auto m = nlohmann::json::parse(slurp((dir / "manifest.json").string()));
    // An element the format defines but this build does not compute in (an RTL record's fp8).
    m["operands"][0]["element"] = "fp8_e4m3";
    std::ofstream(dir / "manifest.json") << m.dump();
    CHECK_THROWS_WITH(record::read_dflow(dir.string()), ContainsSubstring("fp8_e4m3 is not a .dflow element this build carries"));
    // A domain other than dense.
    m["operands"][0]["element"] = "fp32";
    m["operands"][0]["domain"] = {{"kind", "lower"}};
    std::ofstream(dir / "manifest.json") << m.dump();
    CHECK_THROWS_WITH(record::read_dflow(dir.string()), ContainsSubstring("this reader holds dense operands only"));
    std::filesystem::remove_all(dir);
}

TEST_CASE("dflow: the v6 reader checks a snapshot's range without wrapping", "[dflow][record][v6]") {
    // 2^31 x 2^31 fp32 elements, whose byte count 2^64 wraps to zero.
    const auto dir = copy_of("csp_matmul_48x48x48_t16.dflow", "v6-wrap");
    const auto m = nlohmann::json::parse(slurp((dir / "manifest.json").string()));
    const auto& cols = m["tables"]["snapshots"]["columns"];
    std::fstream f(dir / "snapshots.bin", std::ios::in | std::ios::out | std::ios::binary);
    REQUIRE(f.good());
    const std::uint32_t huge = 1u << 31;
    int patched = 0;
    for (const auto& c : cols)
        if (c["name"] == "height" || c["name"] == "width") {
            ++patched;
            REQUIRE(c["dtype"] == "u32");
            f.seekp(c["offset"].get<std::streamoff>());                 // snapshot 0's entry
            f.write(reinterpret_cast<const char*>(&huge), sizeof huge);
        }
    f.close();
    REQUIRE(patched == 2);
    CHECK_THROWS_WITH(record::read_dflow(dir.string()), ContainsSubstring("runs past the payload"));
    std::filesystem::remove_all(dir);
}

TEST_CASE("tile_check reports every tile's proximity, not only the misses", "[dflow][tile_check]") {
    TensorOperand a("X", 4, 4, 2, 2), o("X", 4, 4, 2, 2);
    for (std::size_t i = 0; i < 16; ++i) a.values[i] = o.values[i] = 1.0f + static_cast<float>(i);
    a.at(3, 3) += 1.0f;                                 // one element of tile (1,1) out of bound
    const TileCheck c = check_tiles(a, o, ElementFormat{}, Proximity{});
    REQUIRE(c.per_tile.size() == 4);
    for (const auto& t : c.per_tile) {
        CAPTURE(t.tile.to_string());
        const bool off = t.tile.ti == 1 && t.tile.tj == 1;
        CHECK(t.pass == !off);
        CHECK((t.max_abs > 0.0) == off);
    }
    CHECK(c.misses.size() == 1);
}
