// ============================================================================
// tests/program/test_tile_flow_record.cpp
// The tile-flow record (.tflow): a csp 2 program's L-T1 run (version 7, record::build_csp2_record) round-trips
// and writes the same bytes each time; the reader is a trust boundary that refuses a corrupt or hostile bundle;
// and an older bundle (the checked-in version-6 records) reads as its version says, or is refused. The flat
// machinery's v4-v6 writer cases retired with it (the one-format migration's M5-2f); what L-T1 on csp 2 records
// is test_csp2_lt1's.
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_transactional.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/record/tile_flow_lod.hpp>
#include <sw/kpu/program/record/tile_flow_record.hpp>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>

#ifndef KPU_V6
#define KPU_V6 "build/v6_fixtures"
#endif

using namespace sw::kpu::program;
using namespace sw::kpu::program::record;
using Catch::Matchers::ContainsSubstring;

namespace {

std::string slurp(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string scratch(const std::string& name) {
    const auto dir = std::filesystem::temp_directory_path() / ("kpu-tflow-test-" + name);
    std::filesystem::remove_all(dir);
    return dir.string();
}

// int8 C = A . B, size^3 in 16 x 16 tiles on one node of the s1 deck, timed by L-T1 and recorded (version 7).
TileFlowRecord lt1_record(Dim size) {
    const platform::DeploymentSpec spec = platform::read_spec_file("tests/program/deploy/kpu_dmm_1x1_s1.json");
    csp::gen::DistributedGemm g;
    g.m = g.n = g.k = size;
    g.tile = 16;
    const csp::DistributedProgram p = csp::gen::generate_distributed_gemm(g, spec.device(0));
    const TileProgram in = csp::distributed_inputs(p);
    csp::DistributedBehavioral lb;
    lb.run(p, in);
    csp::DistributedTransactional lt(spec.device_view(0));
    lt.run(p, in, lb.executed());
    return build_csp2_record(p, lt, in, spec, 0);
}

}  // namespace

TEST_CASE("the .tflow bundle round-trips, and the same run writes the same bytes",
          "[program][record]") {
    const TileFlowRecord rec = lt1_record(64);
    const std::string a = scratch("a"), b = scratch("b");
    write_tflow(rec, a);
    write_tflow(lt1_record(64), b);
    for (const char* f : {"manifest.json", "residency.bin", "transit.bin", "compute.bin", "op_tiles.bin"}) {
        INFO(f);
        CHECK(slurp(a + "/" + f) == slurp(b + "/" + f));
        CHECK(!slurp(a + "/" + f).empty());
    }

    const TileFlowRecord back = read_tflow(a);
    CHECK(back.level == rec.level);
    CHECK(back.makespan == rec.makespan);
    CHECK(back.stations.size() == rec.stations.size());
    REQUIRE(back.operands.size() == 3);                      // A, B, C of the matmul
    CHECK(back.operands[0].name == rec.operands[0].name);
    CHECK(back.operands[0].tile_rows == 16);
    CHECK(back.element_bytes == rec.element_bytes);
    REQUIRE(back.tiles.size() == rec.tiles.size());
    for (std::size_t i = 0; i < rec.tiles.size(); ++i) CHECK(back.tiles[i].key() == rec.tiles[i].key());
    REQUIRE(back.residency.size() == rec.residency.size());
    for (std::size_t i = 0; i < rec.residency.size(); ++i) {
        CHECK(back.residency[i].tile == rec.residency[i].tile);
        CHECK(back.residency[i].t0 == rec.residency[i].t0);
        CHECK(back.residency[i].t1 == rec.residency[i].t1);
        CHECK(back.residency[i].flags == rec.residency[i].flags);
    }
    REQUIRE(back.transits.size() == rec.transits.size());
    for (std::size_t i = 0; i < rec.transits.size(); ++i) {
        CHECK(back.transits[i].op == rec.transits[i].op);
        CHECK(back.transits[i].hop == rec.transits[i].hop);
        CHECK(back.transits[i].lane == rec.transits[i].lane);
        CHECK(back.transits[i].t1 == rec.transits[i].t1);
    }
    REQUIRE(back.ops.size() == rec.ops.size());
    for (std::size_t i = 0; i < rec.ops.size(); ++i) CHECK(back.ops[i].tiles == rec.ops[i].tiles);
    CHECK(peak_l3_occupancy(back) == peak_l3_occupancy(rec));

    // Every residency carries the L3 address it held, and it round-trips.
    CHECK(back.l3_banks == rec.l3_banks);
    for (std::size_t i = 0; i < rec.residency.size(); ++i)
        CHECK((back.residency[i].l3_tile == rec.residency[i].l3_tile && back.residency[i].slot == rec.residency[i].slot &&
               back.residency[i].bank == rec.residency[i].bank));
    // A newer bundle is refused rather than misread.
    std::string m = slurp(a + "/manifest.json");
    REQUIRE(m.find("\"version\": 7") != std::string::npos);
    m.replace(m.find("\"version\": 7"), 12, "\"version\": 8");
    std::ofstream(a + "/manifest.json", std::ios::binary) << m;
    CHECK_THROWS_WITH(read_tflow(a), ContainsSubstring("version 8"));
}

TEST_CASE("an older .tflow bundle reads as its version says, or is refused", "[program][record][v6]") {
    // The checked-in version-6 record (tests/fixtures/v6, unpacked by v6_fixtures_extract): nothing writes v6 or
    // older any more, and the reader still reads them. Version 1 has no `written` column, and version 2 records
    // writeback as a DMA read (its hop 5 is not an ejection): reading either would be a wrong answer.
    const std::string a = scratch("v6");
    std::filesystem::copy(std::string(KPU_V6) + "/csp_staged.tflow", a, std::filesystem::copy_options::recursive);
    const TileFlowRecord v6 = read_tflow(a);
    CHECK(v6.phases);
    CHECK_FALSE(v6.l2_residency.empty());
    const std::string original = slurp(a + "/manifest.json");
    auto with_version = [&](const char* v, bool says_ops = true) {
        std::string m = original;
        m.replace(m.find("\"version\": 6"), 12, std::string("\"version\": ") + v);
        if (!says_ops) m.replace(m.find("\"ops\": "), 7, "\"opz\": ");
        std::ofstream(a + "/manifest.json", std::ios::binary) << m;
    };
    // Version 6 must say its L2 slots.
    {
        std::string m = original;
        m.replace(m.find("\"l2_slots\": "), 12, "\"l2_slotz\": ");
        std::ofstream(a + "/manifest.json", std::ios::binary) << m;
        CHECK_THROWS_WITH(read_tflow(a), ContainsSubstring("l2_slots"));
    }
    // Version 5 still reads (its records have no L2 or chain tables), and must say its banks.
    with_version("5");
    {
        const TileFlowRecord v5 = read_tflow(a);
        CHECK_FALSE(v5.phases);
        CHECK(v5.l2_residency.empty());
        CHECK(v5.chains.empty());
    }
    {
        std::string m = original;
        m.replace(m.find("\"l3_banks\": "), 12, "\"l3_bankz\": ");
        std::ofstream(a + "/manifest.json", std::ios::binary) << m;
        CHECK_THROWS_WITH(read_tflow(a), ContainsSubstring("l3_banks"));
    }
    // Version 4 still reads; its residencies carry no address.
    with_version("4");
    {
        const TileFlowRecord v4 = read_tflow(a);
        CHECK(v4.l3_banks == 0);
        for (const Residency& x : v4.residency) CHECK(x.slot == kNoSlot);
    }
    // Version 4 is a CSP program's record; one that does not say its ops are actions is refused.
    with_version("4", false);
    CHECK_THROWS_WITH(read_tflow(a), ContainsSubstring("must say what its ops are"));
    // Version 3, a trace run's record, is still read though nothing writes it any more: its ops
    // are TileOps, not actions.
    with_version("3", false);
    CHECK(read_tflow(a).op_space == "l0");
    with_version("2");
    CHECK_THROWS_WITH(read_tflow(a), ContainsSubstring("records writeback as a DMA read"));
    with_version("1");
    CHECK_THROWS_WITH(read_tflow(a), ContainsSubstring("re-record"));
}

TEST_CASE("a corrupt or hostile bundle is refused, not trusted", "[program][record]") {
    // The reader is a trust boundary: everything after it indexes without checking.
    const TileFlowRecord rec = lt1_record(32);
    const std::string dir = scratch("corrupt");
    auto fresh = [&] { std::filesystem::remove_all(dir); write_tflow(rec, dir); };
    auto edit_file = [&](const char* f, const std::function<void(std::string&)>& e) {
        std::string s = slurp(dir + "/" + f);
        e(s);
        std::ofstream(dir + "/" + f, std::ios::binary | std::ios::trunc) << s;
    };
    auto put_f64 = [](std::string& s, std::size_t at, double v) { std::memcpy(s.data() + at, &v, 8); };
    auto put_u32 = [](std::string& s, std::size_t at, std::uint32_t v) { std::memcpy(s.data() + at, &v, 4); };

    SECTION("a truncated column") {
        fresh();
        edit_file("transit.bin", [](std::string& s) { s.resize(s.size() / 2); });
        CHECK_THROWS_WITH(read_tflow(dir), ContainsSubstring("runs past the end"));
    }
    SECTION("an offset that would overflow the bounds check") {
        fresh();
        edit_file("manifest.json", [](std::string& s) {
            const auto p = s.find("\"name\": \"t0\"");
            const auto o = s.find("\"offset\": ", p);
            const auto e = s.find_first_of("\n}", o);
            s.replace(o, e - o, "\"offset\": 18446744073709551600");
        });
        CHECK_THROWS_WITH(read_tflow(dir), ContainsSubstring("runs past the end"));
    }
    SECTION("a time that is not a cycle count") {
        fresh();
        // residency.bin: tile u32 (rows*4, padded to 8), station u32 (same), then t0 f64.
        const std::size_t rows = rec.residency.size(), pad = (rows * 4 + 7) / 8 * 8;
        edit_file("residency.bin", [&](std::string& s) { put_f64(s, 2 * pad, 2.5); });
        CHECK_THROWS_WITH(read_tflow(dir), ContainsSubstring("not a cycle count"));
        edit_file("residency.bin", [&](std::string& s) { put_f64(s, 2 * pad, -1.0); });
        CHECK_THROWS_WITH(read_tflow(dir), ContainsSubstring("not a cycle count"));
    }
    SECTION("an op offset that decreases") {
        fresh();
        // op_tiles.bin: kind u8 (ops, padded to 8), then offset u32 (ops+1).
        const std::size_t base = (rec.ops.size() + 7) / 8 * 8;
        edit_file("op_tiles.bin", [&](std::string& s) { put_u32(s, base + 4 * 2, 0); });
        CHECK_THROWS_WITH(read_tflow(dir), ContainsSubstring("decreases"));
    }
    SECTION("an index past its table") {
        fresh();
        edit_file("compute.bin", [&](std::string& s) {
            const std::size_t pad = (rec.computes.size() * 4 + 7) / 8 * 8;
            put_u32(s, pad, 9999);                     // station column, first row
        });
        CHECK_THROWS_WITH(read_tflow(dir), ContainsSubstring("station index 9999"));
    }
    SECTION("a time past 2^53 is refused by the writer, not rounded") {
        TileFlowRecord bad = rec;
        bad.transits.front().t1 = (Cycle{1} << 53) + 1;
        CHECK_THROWS_WITH(write_tflow(bad, scratch("toolong")), ContainsSubstring("transit t1"));
    }
}
