// ============================================================================
// tests/program/test_dflow_level2.cpp
// The shared tile-flow record's version 7 for level-2 programs (docs/plans/dflow-v7-level2.md, step 1):
// a hand-built record round-trips; the writer refuses a broken reference; and the record it writes is
// the fixture dflow_check.py checks (CTest dflow_level2_check) and breaks (dflow_level2_selftest).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/program/record/dflow_level2.hpp>
#include <sw/kpu/program/record/tile_flow_record.hpp>

#include <filesystem>
#include <string>

using namespace sw::kpu::program::record;
using Catch::Matchers::ContainsSubstring;
using R = DflowLevel2Record;

namespace {

std::uint8_t kind(const char* k) {
    const auto& v = dflow7_event_kinds();
    for (std::size_t i = 0; i < v.size(); ++i)
        if (v[i] == k) return static_cast<std::uint8_t>(i);
    throw std::logic_error(k);
}
std::uint8_t layer(const char* l) {
    const auto& v = dflow7_layers();
    for (std::size_t i = 0; i < v.size(); ++i)
        if (v[i] == l) return static_cast<std::uint8_t>(i);
    throw std::logic_error(l);
}

// A gather of G[0,0] from DRAM (its index read and two row bursts under it), a hop east, a vector add on
// the Combiner, and its result.
R sample() {
    R r;
    r.producer = "kpu-sim test";
    r.run_id = "v7-sample";
    r.program_name = "sample";
    r.program_text = "dcsp 1\nprogram sample machine mesh(1x2) { }\n";
    r.clocks = {{"kpu", 1000.0}, {"dram", 312.5}};
    r.end_ps = 100'000;
    r.operands = {{"G", "fp32", "temp", 16, 16, 16, 16}, {"Z", "fp32", "out", 16, 16, 16, 16}};
    r.tiles = {{0, 0, 0}, {1, 0, 0}};
    // load G (dma), push G east (bm), feed G (bm), call add (cf)
    r.steps = {{0, 0, 0, 0, 1}, {1, 1, 0, 0, 2}, {2, 1, 1, 0, 3}, {5, 3, 1, 1, 4}};
    r.lanes = {{"d/mc[0]/dma[0]"}, {"d/l3[0]/bm[1]"}, {"d/l3[1]/bm[4]"}, {"d/cf[1]/streamer"}, {"d/cf[1]/combiner"}};
    const auto ev = [&](const char* k, std::uint32_t lane, std::uint32_t tile, std::uint64_t action, const char* src,
                        const char* dst, std::uint64_t from, std::uint64_t to) {
        R::Event e;
        e.kind = kind(k);
        e.lane = lane;
        e.tile = tile;
        e.action = action;
        e.src = src ? layer(src) : R::kNone8;
        e.dst = dst ? layer(dst) : R::kNone8;
        e.cycle = from;
        e.end = to;
        return e;
    };
    r.events.push_back(ev("DMA", 0, 0, 0, "dram", "l3", 1000, 20'000));
    R::Event idx = ev("INDEX", 0, 0, R::kNone64, "dram", nullptr, 1000, 4000);
    idx.parent = 0;
    r.events.push_back(idx);
    for (std::uint32_t k = 0; k < 2; ++k) {
        R::Event row = ev("DMA_ROW", 0, 0, R::kNone64, "dram", "l3", 5000 + k * 1000, 6000 + k * 1000);
        row.parent = 0;
        row.row = k;
        row.beat = 0;
        r.events.push_back(row);
    }
    R::Event hop = ev("MESH", 1, 0, 1, "l3", "l3", 21'000, 40'000);
    hop.src_addr = (std::uint64_t{0} << 32) | 0;
    hop.dst_addr = (std::uint64_t{1} << 32) | 0;
    r.events.push_back(hop);
    r.events.push_back(ev("BLOCK_MOVE", 2, 0, 2, "l3", "l2", 41'000, 50'000));
    r.events.push_back(ev("VECTOR", 3, 0, 3, "l2", "vec", 51'000, 60'000));
    r.events.push_back(ev("COMBINE", 4, 1, 3, "vec", "l2", 55'000, 70'000));
    return r;
}

}  // namespace

TEST_CASE(".dflow v7 level-2: a record round-trips, and is the fixture the checker reads", "[program][record][dflow7]") {
    const R r = sample();
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v7_sample";
    std::filesystem::remove_all(dir);
    write_dflow_level2(r, dir);
    const R b = read_dflow_level2(dir);
    CHECK(b.program_text == r.program_text);
    CHECK(b.end_ps == r.end_ps);
    REQUIRE(b.lanes.size() == r.lanes.size());
    CHECK(b.lanes[2].block == "d/l3[1]/bm[4]");
    REQUIRE(b.steps.size() == r.steps.size());
    CHECK(b.steps[3].kind == r.steps[3].kind);
    REQUIRE(b.events.size() == r.events.size());
    for (std::size_t i = 0; i < r.events.size(); ++i) {
        const auto &p = r.events[i], &q = b.events[i];
        CHECK((p.kind == q.kind && p.lane == q.lane && p.tile == q.tile && p.action == q.action && p.parent == q.parent &&
               p.src == q.src && p.dst == q.dst && p.cycle == q.cycle && p.end == q.end && p.row == q.row &&
               p.src_addr == q.src_addr && p.dst_addr == q.dst_addr));
    }
}

TEST_CASE(".dflow v7 level-2: the writer refuses a broken reference", "[program][record][dflow7]") {
    const std::string dir = std::string(KPU_BINARY_DIR) + "/dflow_v7_bad";
    R r = sample();
    r.events[0].lane = 9;
    CHECK_THROWS_WITH(write_dflow_level2(r, dir), ContainsSubstring("event 0's lane 9, past the lanes"));
    r = sample();
    r.events[2].end = r.events[2].cycle - 1;
    CHECK_THROWS_WITH(write_dflow_level2(r, dir), ContainsSubstring("event 2 ends before it starts"));
    r = sample();
    r.steps[0].tile = 7;
    CHECK_THROWS_WITH(write_dflow_level2(r, dir), ContainsSubstring("a step of tile 7"));
    std::filesystem::remove_all(dir);
}
