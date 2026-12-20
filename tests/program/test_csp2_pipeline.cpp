// ============================================================================
// tests/program/test_csp2_pipeline.cpp
// L-T1 on csp 2: the fabric's chain pipeline, double buffering in L2, and the L2 slot credits (the one-format
// migration's M5-2d). What the flat fabric-pipeline, double-buffering and L2-staging tests checked of L-T1, on
// programs the native gemm generator makes: 1 x 1 sub-blocks, so each chain runs its k steps back to back, and
// one L2 buffer or two (l2_buffers).
//
// A "fast" device whose movers never hold the fabric up, so the chains' timing is the array's alone (the old
// test's): each call is its reduction depth at PE(0,0), the wavefront crosses the array once (skew rows + cols
// - 2) and leaves once, and the far PE's result goes rows hops north, behind any results still queued on the
// top link.
//
// Paths are relative to the project root; WORKING_DIRECTORY is CMAKE_SOURCE_DIR.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>

#include <sw/kpu/program/characterize/device_model.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_transactional.hpp>
#include <sw/kpu/program/csp/gen/distributed_gemm.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>

#include <algorithm>
#include <map>
#include <string>
#include <vector>

using namespace sw::kpu::program;
using namespace sw::kpu::program::csp;
using LT = DistributedTransactional;
using Cycle = LT::Cycle;

namespace {

// C = A . B, fp32, square tiles, on one node in 1 x 1 sub-blocks (each chain whole before the next), with
// `bufs` rounds of L2 slots; `stage` stages A's panel instead (1 x all sub-blocks).
DistributedProgram gemm(Dim m, Dim n, Dim k, Dim tile, int bufs, bool stage = false) {
    platform::DeviceSpecification d = platform::read_spec_file("tests/program/deploy/kpu_dmm_1x1_s1.json").device(0);
    ::sw::kpu::program::platform::set_mac(d.cluster->compute_tile, "fp32");
    d.cluster->compute_tile.l2.slots = 64;
    gen::DistributedGemm g;
    g.m = m;
    g.n = n;
    g.k = k;
    g.tile = tile;
    g.ab_type = g.c_type = "fp32";
    g.sub_rows = 1;
    g.sub_cols = stage ? n / tile : 1;
    g.stage_a = stage;
    g.l2_buffers = bufs;
    return gen::generate_distributed_gemm(g, d);
}

// A device whose movers never hold the fabric up; a pe_rows x pe_cols array (0 x 0: none declared).
characterize::DeviceDescriptor fast(Dim pe_rows, Dim pe_cols) {
    characterize::DeviceDescriptor d = characterize::DeviceDescriptor::single();
    d.fabric_macs_per_cycle = pe_rows ? double(pe_rows * pe_cols) : 4096.0;
    d.pe_rows = pe_rows;
    d.pe_cols = pe_cols;
    d.dma_engines = 8;
    d.dma_bytes_per_cycle = 1e6;
    d.bm_bytes_per_cycle = 1e6;
    d.str_bytes_per_cycle = 1e6;
    return d;
}

struct Run {
    LT::Summary sum;
    std::vector<LT::Record> records;
    std::vector<LT::Chain> chains;
    std::vector<LT::Hold> holds;
};

Run lt1(const DistributedProgram& p, const characterize::DeviceDescriptor& d) {
    const TileProgram in = distributed_inputs(p);
    DistributedBehavioral lb;
    lb.run(p, in);
    LT lt(d);
    Run r;
    r.sum = lt.run(p, in, lb.executed());
    r.records = lt.records();
    r.chains = lt.chains();
    r.holds = lt.holds();
    return r;
}

const LT::Record& compute_leg(const Run& r, const TileCoord& tile, std::uint32_t pos) {
    for (const LT::Record& rec : r.records)
        if (rec.leg == LT::Leg::Compute && rec.tile.to_string() == tile.to_string() && rec.chain_pos == pos) return rec;
    FAIL("no compute leg " << pos << " of " << tile.to_string());
    return r.records.front();
}

}  // namespace

TEST_CASE("M5-2d: a chain fills once and drains once, on its own compute tile", "[program][csp][lt1][fabric]") {
    // 64x64 C tiles on a 64x64 array, four k steps of depth 64 each.
    const Run r = lt1(gemm(128, 128, 256, 64, 2), fast(64, 64));
    REQUIRE(r.chains.size() == 4);
    for (const LT::Chain& c : r.chains) {
        CAPTURE(c.tile.to_string());
        REQUIRE(c.closed);
        CHECK(c.calls == 4);
        CHECK(c.rows == 64);
        CHECK(c.cols == 64);
        const Cycle skew = 63 + 63;
        CHECK(c.front - c.in0 == skew);                  // the wavefront crosses once
        CHECK(c.last - c.in1 == skew);                   // and leaves once
        CHECK(c.out1 - c.last == 64 + c.link_delay);     // the far PE's result: 64 hops north
        CHECK(c.link_delay == 0);                        // K = 256 >= 64: the top link keeps up
        // Each call is its reduction depth at PE(0,0): 64 cycles, back to back within the chain.
        const LT::Record& first = compute_leg(r, c.tile, 1);
        const LT::Record& last = compute_leg(r, c.tile, 4);
        CHECK(first.start == c.in0);
        CHECK(last.finish == c.in1);
        CHECK(c.in1 - c.in0 == 4 * 64);
        // The result leaves the array for L2 once the far PE's result is out, not at the last call.
        bool drained = false;
        for (const LT::Record& rec : r.records)
            if (rec.leg == LT::Leg::DrainOut && rec.tile.to_string() == c.tile.to_string()) {
                CHECK(rec.start >= c.out1);
                drained = true;
            }
        CHECK(drained);
    }
}

TEST_CASE("M5-2d: with two L2 buffers the next chain follows right behind, under the previous drain; with one it waits",
          "[program][csp][lt1][fabric][l2]") {
    const Run two = lt1(gemm(128, 128, 256, 64, 2), fast(64, 64));
    REQUIRE(two.chains.size() == 4);
    Cycle steady = 0;
    for (std::size_t i = 0; i < two.chains.size(); ++i) {
        steady += two.chains[i].in1 - two.chains[i].in0;
        if (i == 0) continue;
        const LT::Chain& prev = two.chains[i - 1];
        const LT::Chain& next = two.chains[i];
        CHECK(next.in0 == prev.in1);                     // no bubble: a drain never stalls the operands
        CHECK(next.in0 < prev.out1);                     // the three-tile moment
    }
    CHECK(steady == two.chains.back().in1 - two.chains.front().in0);   // the array never idles between chains
    // One buffer: the next chain's accumulator is the previous one's slot, free only once that result has left.
    const Run one = lt1(gemm(128, 128, 256, 64, 1), fast(64, 64));
    REQUIRE(one.chains.size() == 4);
    for (std::size_t i = 1; i < one.chains.size(); ++i) CHECK(one.chains[i].in0 >= one.chains[i - 1].out1);
    CHECK(two.sum.makespan < one.sum.makespan);
}

TEST_CASE("M5-2d: a chain shorter than the drain waits on the top link, in the grid's registers", "[program][csp][lt1][fabric]") {
    // One k step of depth 16 per chain on a 64x64 array: K = 16 < 64 results per column. The generator's tiles are
    // square, so A's and B's are cut to 64 x 16 and 16 x 64 after it: the program's actions name the same tiles.
    // Two chains: a result's L2 slot is held from its chain's first call, so with two L2 buffers a third chain
    // would wait for the first's result to leave (the flat machine kept results in the array until drained).
    DistributedProgram p = gemm(64, 128, 64, 64, 2);
    for (MeshOperand& o : p.operands) {
        if (o.name == "A") o.cols = o.tile_cols = 16;
        if (o.name == "B") o.rows = o.tile_rows = 16;
    }
    const Run r = lt1(p, fast(64, 64));
    REQUIRE(r.chains.size() == 2);
    CHECK(r.chains[0].link_delay == 0);
    for (std::size_t i = 1; i < r.chains.size(); ++i) {
        const LT::Chain& prev = r.chains[i - 1];
        const LT::Chain& next = r.chains[i];
        CHECK(next.in0 == prev.in1);                     // operands are never held back
        CHECK(next.out1 == prev.out1 + 64);              // 64 results through each top link
        // Results come 16 cycles apart but leave 64 apart: the queue in the grid grows by 48 a chain.
        CHECK(next.link_delay == prev.link_delay + (64 - 16));
    }
    CHECK(r.chains[1].front > r.chains[1].in1);          // K < skew: the fill and the tail overlap
}

TEST_CASE("M5-2d: a C tile smaller than the array leaves the other PEs idle; a larger one, or no array, is one leg",
          "[program][csp][lt1][fabric]") {
    // 32x32 tiles on a 128x64 array: a call is its depth (32), not macs / 8192 (4).
    const Run small = lt1(gemm(64, 64, 64, 32, 2), fast(128, 64));
    REQUIRE_FALSE(small.chains.empty());
    for (const LT::Chain& c : small.chains) {
        CHECK(c.rows == 32);
        CHECK(c.cols == 32);
        CHECK(c.front - c.in0 == 31 + 31);
        const LT::Record& first = compute_leg(small, c.tile, 1);
        CHECK(first.finish - first.start == 32);
    }
    // 64x64 C tiles on a 32x32 array: no chain; each call macs / macs_per_cycle.
    const Run big = lt1(gemm(128, 128, 64, 64, 2), fast(32, 32));
    CHECK(big.chains.empty());
    // No array declared: every call one leg, macs / macs_per_cycle (4096 here).
    const Run none = lt1(gemm(128, 128, 128, 64, 2), fast(0, 0));
    CHECK(none.chains.empty());
    std::size_t calls = 0;
    for (const LT::Record& rec : none.records)
        if (rec.leg == LT::Leg::Compute) {
            ++calls;
            CHECK(rec.chain == LT::kNoChain);
            CHECK(rec.finish - rec.start == (64 * 64 * 64) / 4096);
        }
    CHECK(calls == 2 * 2 * 2);
}

TEST_CASE("M5-2d: an L2 slot holds one residency at a time, its credit taken at the feed and returned at its last read",
          "[program][csp][lt1][l2]") {
    // The flat L2-staging and double-buffering tests' slot invariant: no feed lands in a slot while a read of the
    // copy before it is still due. Staged A panels (read by every call of their row) and plain feeds, one buffer
    // and two, with the movers at the default rates so the credits are what waits.
    for (const bool stage : {false, true})
        for (const int bufs : {1, 2}) {
            CAPTURE(stage, bufs);
            const DistributedProgram p = gemm(64, 64, 64, 16, bufs, stage);
            characterize::DeviceDescriptor d = characterize::DeviceDescriptor::single();
            d.pe_rows = d.pe_cols = 16;
            d.fabric_macs_per_cycle = 256.0;
            const Run r = lt1(p, d);
            std::map<std::string, std::vector<const LT::Hold*>> by_slot;
            std::size_t a_copies = 0;
            for (const LT::Hold& h : r.holds) {
                if (h.slot.pool != SlotRef::Pool::L2) continue;
                CHECK(h.t1 >= h.t0);
                by_slot[h.slot.to_string()].push_back(&h);
                if (h.tile.operand == "A") {
                    ++a_copies;
                    CHECK(h.reads == (stage ? 4u : 1u));   // a staged copy serves its row's 4 calls
                }
            }
            CHECK(a_copies == (stage ? 4u * 4u : 4u * 4u * 4u));   // staged: each A tile fed once; else per C tile
            for (auto& [slot, hs] : by_slot) {
                CAPTURE(slot);
                std::sort(hs.begin(), hs.end(), [](const LT::Hold* x, const LT::Hold* y) { return x->t0 < y->t0; });
                for (std::size_t i = 1; i < hs.size(); ++i) CHECK(hs[i]->t0 >= hs[i - 1]->t1);
            }
        }
}
