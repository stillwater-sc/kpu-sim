// ============================================================================
// tests/cycle/test_cycle_l3_blockmover.cpp
// The L3 tile's BlockMover side, step 3b of the join (#548; docs/plans/cycle-based-kpu-prototype.md
// §6): DRAM -> DMA -> L3 -> BlockMover -> L2 -> BlockMover -> L3 -> DMA -> DRAM, bit for bit.
//
// The BlockMover's Reads are consumers of a residency (its Release waits for them), its Writes are
// producers (under the slot's credit, which the Release before them returns to the mover). The
// slot credits are checked every cycle three ways: the engine's, the mover's and the tile's.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "l3_bm_rig.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace sw::kpu::cycle;
using namespace sw::kpu::cycle::test;
using Catch::Matchers::ContainsSubstring;
using sw::kpu::isa::MatrixID;

namespace {

constexpr Picoseconds kLimit = 1'000'000'000;   // 1 ms
constexpr std::uint32_t kSlot = 1024;            // the L3 slot's bytes
constexpr std::uint64_t kDram = 0x100000;

TileID tile(MatrixID m, std::uint32_t n) { return TileID{m, n, 0, 0}; }
std::uint64_t at(std::uint32_t slot) { return std::uint64_t(slot) * kSlot; }

// A dense 16 x 16 int8 tile (256 bytes: four 64-byte beats), distinct per seed.
std::vector<std::uint8_t> tile16(std::uint32_t seed) {
    std::vector<std::uint8_t> v(256);
    for (std::uint32_t i = 0; i < 256; ++i) v[i] = static_cast<std::uint8_t>(seed * 41 + i * 3 + (i >> 4));
    return v;
}
std::vector<std::uint8_t> transposed16(const std::vector<std::uint8_t>& t) {
    std::vector<std::uint8_t> v(256);
    for (std::uint32_t r = 0; r < 16; ++r)
        for (std::uint32_t c = 0; c < 16; ++c) v[c * 16 + r] = t[r * 16 + c];
    return v;
}

}  // namespace

TEST_CASE("A tile from DRAM through L3 into L2 lanes and back through L3 to DRAM, bit for bit",
          "[cycle][l3][blockmover][join]") {
    // Slot 0 is the DMA's (a Load), slot 1 the mover's (a Write): each holds its credit at the start.
    for (const bool transpose : {false, true}) {
        CAPTURE(transpose);
        const std::vector<std::uint8_t> a = tile16(1);
        const L3Program l3p{l3_load(0, kDram, 256), l3_read(0, 256), l3_write(1, 256), l3_store(1, kDram + 0x1000, 256),
                            l3_release(0), l3_release(1)};
        L2Action wb = l2_writeback_dense(0, tile(MatrixID::A, 0), at(1), 16, 16, 1);
        wb.l3_slot = 1;
        const L2Program l2p{l2_move_dense(0, tile(MatrixID::A, 0), at(0), 16, 16, 1, transpose), wb,
                            l2_release(0, tile(MatrixID::A, 0))};
        L3BmRig r(l3p, l2p, L3BmRig::Options{});
        CHECK(r.dma.holds(0));
        CHECK(!r.dma.holds(1));
        CHECK(r.bm.holds_l3(1));
        r.channel.preload(kDram, a);
        REQUIRE(r.sim.run_until_idle(kLimit));
        // The mover's lanes went into L2 as rows or columns; written back densely, they are the tile
        // or its transpose, stored by the engine.
        CHECK(r.channel.peek(kDram + 0x1000, 256) == (transpose ? transposed16(a) : a));
        CHECK(r.dma.holds(0));          // slot 0's next producer: none, so the engine's
        CHECK(r.dma.holds(1));
        CHECK(!r.bm.holds_l3(1));
        CHECK(r.l3.counts().completions == 2);   // two residencies, each released
    }
}

TEST_CASE("A Release waits for the BlockMover's Reads of its tile: the slot is not refilled under it",
          "[cycle][l3][blockmover][join]") {
    // The mover is slow to read A0 from slot 0: first it moves X into its one L2 slot and writes X
    // back, and only then moves A0. The engine meanwhile has A1 to load into slot 0, after A0's
    // Release. If the Release did not wait for the Read, A1 would land in slot 0 before the mover
    // read A0, and the mover's Read, bound to A0, would never be served.
    const std::vector<std::uint8_t> x = tile16(7), a0 = tile16(1), a1 = tile16(2);
    const L3Program l3p{l3_load(1, kDram + 0x2000, 256),  // X
                        l3_load(0, kDram, 256),           // A0
                        l3_read(1, 256),                  // the mover's Move of X
                        l3_write(2, 256),                 // its Writeback of X
                        l3_read(0, 256),                  // its Move of A0
                        l3_release(0),                    // A0's Release: after its Read
                        l3_load(0, kDram + 0x1000, 256),  // A1, into slot 0 again
                        l3_read(0, 256),                  // the Move of A1
                        l3_write(3, 256),                 // the Writeback of A0
                        l3_store(2, kDram + 0x10000, 256), l3_store(3, kDram + 0x11000, 256),
                        l3_release(1), l3_release(2), l3_release(3), l3_release(0)};
    auto wb = [](MatrixID m, std::uint32_t l3) {
        L2Action w = l2_writeback_dense(0, tile(m, 0), at(l3), 16, 16, 1);
        w.l3_slot = l3;
        return w;
    };
    // One L2 slot for everything, in turn: X (written back into slot 2), A0 (into slot 3), then A1,
    // moved and released (its Read is what frees slot 0 at the end).
    const L2Program l2p{l2_move_dense(0, tile(MatrixID::B, 0), at(1), 16, 16, 1, false), wb(MatrixID::B, 2),
                        l2_release(0, tile(MatrixID::B, 0)),
                        l2_move_dense(0, tile(MatrixID::A, 0), at(0), 16, 16, 1, false), wb(MatrixID::A, 3),
                        l2_release(0, tile(MatrixID::A, 0)),
                        l2_move_dense(0, tile(MatrixID::A, 1), at(0), 16, 16, 1, false),
                        l2_release(0, tile(MatrixID::A, 1))};
    L3BmRig::Options o;
    o.l2.slots = 1;
    L3BmRig r(l3p, l2p, o);
    r.channel.preload(kDram, a0);
    r.channel.preload(kDram + 0x1000, a1);
    r.channel.preload(kDram + 0x2000, x);
    REQUIRE(r.sim.run_until_idle(kLimit));
    CHECK(r.channel.peek(kDram + 0x10000, 256) == x);
    CHECK(r.channel.peek(kDram + 0x11000, 256) == a0);   // A0, as the mover read it: not A1
    // Five residencies: X, A0, X's copy, A1, A0's copy; A0's in slot 0 ended before A1's began.
    const auto& res = r.l3.residencies();
    REQUIRE(res.size() == 5);
    std::optional<Cycle> a0_released, a1_filling;
    for (const auto& x : res)
        if (x.slot == 0) (x.ticket == 1 ? a0_released = x.released_at : a1_filling = x.filling_from);
    REQUIRE(a0_released);
    REQUIRE(a1_filling);
    CHECK(*a1_filling > *a0_released);
}

TEST_CASE("A Release returns the slot's credit to its next producer: the engine's Load, then the mover's Write",
          "[cycle][l3][blockmover][join]") {
    // One L3 slot, reused: A is loaded into it, read into L2, released; the result is written back
    // into the same slot (its credit now the mover's), stored, released (back to the engine).
    const std::vector<std::uint8_t> a = tile16(3);
    const L3Program l3p{l3_load(0, kDram, 256), l3_read(0, 256), l3_release(0), l3_write(0, 256),
                        l3_store(0, kDram + 0x1000, 256), l3_release(0)};
    L2Action wb = l2_writeback_dense(0, tile(MatrixID::A, 0), at(0), 16, 16, 1);
    wb.l3_slot = 0;
    const L2Program l2p{l2_move_dense(0, tile(MatrixID::A, 0), at(0), 16, 16, 1, true), wb, l2_release(0, tile(MatrixID::A, 0))};
    L3BmRig::Options o;
    o.l3_slots = 1;
    L3BmRig r(l3p, l2p, o);
    CHECK(r.dma.holds(0));
    CHECK(!r.bm.holds_l3(0));
    r.channel.preload(kDram, a);
    bool mover_held = false;
    r.sim.add_invariant("the mover's turn", [&] { mover_held = mover_held || r.bm.holds_l3(0); });
    REQUIRE(r.sim.run_until_idle(kLimit));
    CHECK(mover_held);   // between the first Release and the Write
    CHECK(r.channel.peek(kDram + 0x1000, 256) == transposed16(a));
    CHECK(r.dma.holds(0));   // the last Release: no producer follows, so the engine's
}

TEST_CASE("The second tile buffer reads the next transposed Move's tile while this one writes L2: same values, sooner",
          "[cycle][l3][blockmover][prefetch]") {
    // Two transposed (B-like) Moves back to back into two L2 slots, then written back densely. A column row needs the
    // whole tile in, so with one buffer the second Move's L3 read starts only when the first Move ends; with two it
    // is read while the first writes its rows. The values are the same; the second Move ends sooner.
    const std::vector<std::uint8_t> b0 = tile16(4), b1 = tile16(5);
    const L3Program l3p{l3_load(0, kDram, 256), l3_load(1, kDram + 0x1000, 256), l3_read(0, 256), l3_read(1, 256),
                        l3_write(2, 256), l3_write(3, 256), l3_store(2, kDram + 0x2000, 256),
                        l3_store(3, kDram + 0x3000, 256), l3_release(0), l3_release(1), l3_release(2), l3_release(3)};
    auto wb = [](std::uint32_t l2, MatrixID m, std::uint32_t l3) {
        L2Action w = l2_writeback_dense(l2, tile(m, 0), at(l3), 16, 16, 1);
        w.l3_slot = l3;
        return w;
    };
    const L2Program l2p{l2_move_dense(0, tile(MatrixID::B, 0), at(0), 16, 16, 1, true),
                        l2_move_dense(1, tile(MatrixID::A, 0), at(1), 16, 16, 1, true),
                        wb(0, MatrixID::B, 2), wb(1, MatrixID::A, 3),
                        l2_release(0, tile(MatrixID::B, 0)), l2_release(1, tile(MatrixID::A, 0))};
    Cycle second_done[3] = {0, 0, 0};
    for (const std::uint32_t buffers : {1u, 2u}) {
        CAPTURE(buffers);
        L3BmRig::Options o;
        o.tile_buffers = buffers;
        L3BmRig r(l3p, l2p, o);
        r.channel.preload(kDram, b0);
        r.channel.preload(kDram + 0x1000, b1);
        REQUIRE(r.sim.run_until_idle(kLimit));
        CHECK(r.channel.peek(kDram + 0x2000, 256) == transposed16(b0));
        CHECK(r.channel.peek(kDram + 0x3000, 256) == transposed16(b1));
        const auto& spans = r.bm.spans();
        REQUIRE(spans.size() == 4);
        for (std::size_t i = 0; i < 2; ++i) {   // each Move's data gate is recorded, read ahead or not
            INFO("Move " << i);
            CHECK(std::count_if(spans[i].causes.begin(), spans[i].causes.end(),
                                [](const Cause& c) { return c.gate == Gate::Data; }) == 1);
        }
        REQUIRE(spans[1].completed);
        second_done[buffers] = *spans[1].completed;
        // The counters hold a Move from its start: two while a read ahead overlaps the head (CodeRabbit on #1066).
        const Counters& k = r.bm.counts();
        CHECK(k.max_occupancy == buffers);
        CHECK(k.occupancy == 0);
        CHECK(k.arrivals == 4);
        CHECK(k.completions == 4);
    }
    // Sooner by about the tile's L3 read (4 beats) and the request's latency.
    CHECK(second_done[2] + 4 <= second_done[1]);
}

TEST_CASE("A mover filling the L2 alone writes a row a clock: its crossing is deep enough for the round trip",
          "[cycle][l3][blockmover][crossing]") {
    // One dense 64-row Move of 64-byte rows, the mover the L2's only writer, so its 4 banks take its 4 rows an L2
    // clock: only the crossing can hold it below a row a clock. A push waits up to 2 L2 edges (8 KPU clocks) to be
    // seen and its credit 2 KPU clocks to come back, so 4 entries carried half a row a clock and the machine's
    // depth (mover_crossing_entries) carries one.
    constexpr std::uint32_t kRows = 64, kBytes = kRows * 64;
    std::vector<std::uint8_t> a(kBytes);
    for (std::uint32_t i = 0; i < kBytes; ++i) a[i] = static_cast<std::uint8_t>(i * 7 + (i >> 6));
    const L3Program l3p{l3_load(0, kDram, kBytes), l3_read(0, kBytes), l3_write(1, kBytes),
                        l3_store(1, kDram + 0x10000, kBytes), l3_release(0), l3_release(1)};
    L2Action wb = l2_writeback_dense(0, tile(MatrixID::A, 0), kBytes, kRows, 64, 1);
    wb.l3_slot = 1;
    const L2Program l2p{l2_move_dense(0, tile(MatrixID::A, 0), 0, kRows, 64, 1, false), wb,
                        l2_release(0, tile(MatrixID::A, 0))};
    CHECK(mover_crossing_entries(1.0, 0.25) == 10);
    CHECK(mover_crossing_entries(1.0, 0.5) == 6);     // 2 x 2 + 2 into the L2, 2 + 2 x 2 back
    CHECK(mover_crossing_entries(2.0, 0.25) == 18);   // 2 x 8 + 2
    CHECK_THROWS_WITH(mover_crossing_entries(1.0, 0.0), ContainsSubstring("the clocks must be positive"));
    double rate[2] = {0, 0};
    for (const std::size_t link : {std::size_t{4}, mover_crossing_entries(1.0, 0.25)}) {
        CAPTURE(link);
        L3BmRig::Options o;
        o.l3_slot_bytes = kBytes;
        o.l2.rows_per_slot = kRows;
        o.l2_link = link;
        L3BmRig r(l3p, l2p, o);
        r.channel.preload(kDram, a);
        REQUIRE(r.sim.run_until_idle(kLimit));
        CHECK(r.channel.peek(kDram + 0x10000, kBytes) == a);
        const auto& move = r.bm.spans().at(0);
        REQUIRE(move.completed);
        const auto data = std::find_if(move.causes.begin(), move.causes.end(),
                                       [](const Cause& c) { return c.gate == Gate::Data; });
        REQUIRE(data != move.causes.end());
        // From the Move's first beat to its end: the tile's 64 rows into the L2.
        const double clocks = double(*move.completed) - double(r.kpu.first_after(data->at) - 1);
        rate[link == 4 ? 0 : 1] = kRows / clocks;
    }
    CAPTURE(rate[0], rate[1]);
    CHECK(rate[0] < 0.55);   // 4 entries: about half a row a clock
    CHECK(rate[1] > 0.99);   // the machine's: a row a clock, the mover's one L2 write (9 entries: 0.93)
}

TEST_CASE("A BlockMover has one or two tile buffers", "[cycle][l3][blockmover][prefetch]") {
    const L2Program l2p{l2_move_dense(0, tile(MatrixID::A, 0), at(0), 16, 16, 1, false), l2_release(0, tile(MatrixID::A, 0))};
    for (const std::uint32_t bad : {0u, 3u}) {
        CAPTURE(bad);
        Simulator sim;
        Domain& d = sim.add_domain(Domain::from_ghz("kpu", 1.0));
        BlockMover::Config c{4, 16, 64, 64, 2, 8};
        c.tile_buffers = bad;
        CHECK_THROWS_WITH(BlockMover("bm", d, c, l2p), ContainsSubstring("the tile buffers 1 or 2"));
    }
}

TEST_CASE("A BlockMover read that is not the program's next Read is a fault", "[cycle][l3][blockmover][join]") {
    // The L3 program reads slot 1; the mover's Move reads slot 0.
    const L3Program l3p{l3_load(0, kDram, 256), l3_load(1, kDram + 0x1000, 256), l3_read(1, 256), l3_release(0),
                        l3_release(1)};
    const L2Program l2p{l2_move_dense(0, tile(MatrixID::A, 0), at(0), 16, 16, 1, false), l2_release(0, tile(MatrixID::A, 0))};
    L3BmRig r(l3p, l2p, L3BmRig::Options{});
    r.channel.preload(kDram, tile16(1));
    r.channel.preload(kDram + 0x1000, tile16(2));
    CHECK_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("reads 256 bytes of slot 1"));
}

TEST_CASE("The slot credits start with each slot's first producer", "[cycle][l3][blockmover][join]") {
    const L3Program p{l3_write(0, 64), l3_load(1, kDram, 64), l3_release(0), l3_load(0, kDram + 64, 64),
                      l3_release(1), l3_release(0)};
    CHECK(blockmover_holds_at_start(p, 0));
    CHECK(!blockmover_holds_at_start(p, 1));
    CHECK(!blockmover_holds_at_start(p, 2));   // no producer: the engine's
    // Reads and Writes have no DRAM, so they need no address.
    CHECK_NOTHROW(validate_l3_program(p, 3, 1024, "test"));
    CHECK_THROWS_WITH(validate_l3_program(L3Program{l3_read(0, 100)}, 1, 1024, "test"),
                      ContainsSubstring("not a positive multiple of 64"));
}

TEST_CASE("A strided Move's per-row reads make one Read; it completes when all its bytes are served",
          "[cycle][l3][blockmover][join]") {
    // #600's review: a strided Move asks L3 for each row at l3_address + k * pitch. Two 64-byte rows
    // of slot 0 (the program's Read of 128 bytes), written back strided into slot 1.
    std::vector<std::uint8_t> t(128);
    for (std::uint32_t i = 0; i < 128; ++i) t[i] = static_cast<std::uint8_t>(i * 5 + 3);
    const L3Program l3p{l3_load(0, kDram, 128), l3_read(0, 128), l3_write(1, 128), l3_store(1, kDram + 0x1000, 128),
                        l3_release(0), l3_release(1)};
    L2Action wb = l2_writeback(0, tile(MatrixID::A, 0), at(1), 64, 2);
    wb.l3_slot = 1;
    const L2Program l2p{l2_move(0, tile(MatrixID::A, 0), at(0), 64, 2), wb, l2_release(0, tile(MatrixID::A, 0))};
    L3BmRig r(l3p, l2p, L3BmRig::Options{});
    r.channel.preload(kDram, t);
    REQUIRE(r.sim.run_until_idle(kLimit));
    CHECK(r.channel.peek(kDram + 0x1000, 128) == t);
}

TEST_CASE("A read past its Read's bytes, or past the program's Reads, is a fault", "[cycle][l3][blockmover][join]") {
    SECTION("one request larger than the Read") {
        // The program reads 64 bytes of slot 0; the dense Move asks for its whole 256-byte tile.
        const L3Program l3p{l3_load(0, kDram, 256), l3_read(0, 64), l3_release(0)};
        const L2Program l2p{l2_move_dense(0, tile(MatrixID::A, 0), at(0), 16, 16, 1, false), l2_release(0, tile(MatrixID::A, 0))};
        L3BmRig r(l3p, l2p, L3BmRig::Options{});
        r.channel.preload(kDram, tile16(1));
        CHECK_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("past the 64 bytes action 1 reads"));
    }
    SECTION("more rows than the Read's bytes") {
        // The program reads 64 bytes of slot 0; the strided Move asks for two 64-byte rows: the first
        // completes the Read, the second has none left.
        const L3Program l3p{l3_load(0, kDram, 128), l3_read(0, 64), l3_release(0)};
        const L2Program l2p{l2_move(0, tile(MatrixID::A, 0), at(0), 64, 2), l2_release(0, tile(MatrixID::A, 0))};
        L3BmRig r(l3p, l2p, L3BmRig::Options{});
        r.channel.preload(kDram, std::vector<std::uint8_t>(128, 1));
        CHECK_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("past the program's Reads"));
    }
}

TEST_CASE("A read whose address wraps the address space is outside its slot", "[cycle][l3][blockmover][join]") {
    // #600's review: address - base + bytes wrapped below the slot's size near 2^64.
    const L3Program l3p{l3_load(0, kDram, 64), l3_read(0, 64), l3_release(0)};
    const L2Program l2p{l2_move_dense(0, tile(MatrixID::A, 0), ~std::uint64_t{0} - 63, 1, 16, 1, false),
                        l2_release(0, tile(MatrixID::A, 0))};
    L3BmRig r(l3p, l2p, L3BmRig::Options{});
    r.channel.preload(kDram, std::vector<std::uint8_t>(64, 1));
    CHECK_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("outside its slot"));
}

TEST_CASE("A strided Writeback into an L3 slot is contiguous rows, or refused", "[cycle][l3][blockmover][join]") {
    // #600's review: an L3 Write is a whole tile, its beats in order, so rows `l3_pitch` apart with a
    // pitch past the row would leave gaps the Write never fills. Refused before anything runs.
    L2Action wb = l2_writeback(0, tile(MatrixID::A, 0), at(1), 128, 2);
    wb.l3_slot = 1;
    const L2Program l2p{l2_move(0, tile(MatrixID::A, 0), at(0), 64, 2), wb, l2_release(0, tile(MatrixID::A, 0))};
    const L3Program l3p{l3_load(0, kDram, 128), l3_read(0, 128), l3_write(1, 128), l3_release(0), l3_release(1)};
    CHECK_THROWS_WITH(L3BmRig(l3p, l2p, L3BmRig::Options{}), ContainsSubstring("rows 128 bytes apart"));
}

TEST_CASE("A read inside its slot but past the tile produced in it is a fault", "[cycle][l3][blockmover][join]") {
    // #600's review: a 64-byte tile in a 1024-byte slot; a 64-byte read at offset 128 is inside the
    // slot, but past the tile: its bytes would be an earlier tile's.
    const L3Program l3p{l3_load(0, kDram, 64), l3_read(0, 64), l3_release(0)};
    const L2Program l2p{l2_move(0, tile(MatrixID::A, 0), at(0) + 128, 64, 1), l2_release(0, tile(MatrixID::A, 0))};
    L3BmRig r(l3p, l2p, L3BmRig::Options{});
    r.channel.preload(kDram, std::vector<std::uint8_t>(64, 1));
    CHECK_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("past the 64-byte tile"));
}

namespace {
// A pivot of 16 int32 entries (64 bytes, one beat), little-endian as L3 holds an int32 vector.
std::vector<std::uint8_t> pivot16(const std::vector<std::int32_t>& p) {
    std::vector<std::uint8_t> v(64);
    for (std::size_t i = 0; i < 16; ++i)
        for (std::size_t b = 0; b < 4; ++b) v[i * 4 + b] = static_cast<std::uint8_t>(std::uint32_t(p[i]) >> (8 * b));
    return v;
}
// A permuted Move of slot 0's tile by slot 2's pivot into L2, written back densely to slot 1 and stored.
struct Permuted {
    L3Program l3p{l3_load(0, kDram, 256), l3_load(2, kDram + 0x2000, 64), l3_read(2, 64), l3_read(0, 256),
                  l3_write(1, 256), l3_store(1, kDram + 0x1000, 256), l3_release(0), l3_release(1), l3_release(2)};
    L2Program l2p() const {
        L2Action m = l2_move_dense(0, tile(MatrixID::A, 0), at(0), 16, 16, 1, false);
        m.pivot_address = at(2);
        L2Action wb = l2_writeback_dense(0, tile(MatrixID::A, 0), at(1), 16, 16, 1);
        wb.l3_slot = 1;
        return L2Program{m, wb, l2_release(0, tile(MatrixID::A, 0))};
    }
};
}  // namespace

TEST_CASE("A permuted Move reads the pivot, then the tile, and writes the tile's rows in the pivot's order (lu-at-lca 4b)",
          "[cycle][l3][blockmover][join]") {
    const std::vector<std::uint8_t> a = tile16(3);
    const std::vector<std::int32_t> piv = {15, 3, 2, 9, 4, 11, 6, 7, 8, 12, 10, 14, 13, 15, 15, 15};
    // The rows L-B's swaps give: row d with row P[d], d = 0 .. 15 in turn.
    std::vector<std::uint8_t> want = a;
    for (std::size_t d = 0; d < 16; ++d)
        for (std::size_t c = 0; c < 16; ++c) std::swap(want[d * 16 + c], want[std::size_t(piv[d]) * 16 + c]);
    const Permuted p;
    L3BmRig r(p.l3p, p.l2p(), L3BmRig::Options{});
    r.channel.preload(kDram, a);
    r.channel.preload(kDram + 0x2000, pivot16(piv));
    REQUIRE(r.sim.run_until_idle(kLimit));
    CHECK(r.channel.peek(kDram + 0x1000, 256) == want);
    CHECK(r.l3.counts().completions == 3);   // the tile's, the pivot's and the result's residencies, each released
}

TEST_CASE("A pivot entry outside its row's range is the BlockMover's fault", "[cycle][l3][blockmover][join]") {
    std::vector<std::int32_t> piv(16);
    for (std::int32_t i = 0; i < 16; ++i) piv[std::size_t(i)] = i;
    for (const std::int32_t bad : {16, 4}) {   // past the tile; above row 5 (a swap with an earlier row)
        CAPTURE(bad);
        piv[5] = bad;
        const Permuted p;
        L3BmRig r(p.l3p, p.l2p(), L3BmRig::Options{});
        r.channel.preload(kDram, tile16(3));
        r.channel.preload(kDram + 0x2000, pivot16(piv));
        CHECK_THROWS_WITH(r.sim.run_until_idle(kLimit),
                          ContainsSubstring("has entry 5 = " + std::to_string(bad) + ": each is a row from 5 to 15"));
    }
}

TEST_CASE("Only a Move of a tile's rows takes a pivot", "[cycle][l3][blockmover][join]") {
    L2Action rows = l2_move_dense(0, tile(MatrixID::A, 0), at(0), 16, 16, 1, false);
    rows.pivot_address = at(2);
    CHECK_NOTHROW(validate_l2_program(L2Program{rows, l2_release(0, tile(MatrixID::A, 0))}, 2, 16, 256, "test"));
    L2Action columns = l2_move_dense(0, tile(MatrixID::A, 0), at(0), 16, 16, 1, true);
    columns.pivot_address = at(2);
    CHECK_THROWS_WITH(validate_l2_program(L2Program{columns, l2_release(0, tile(MatrixID::A, 0))}, 2, 16, 256, "test"),
                      ContainsSubstring("only a Move of the tile's rows takes them in a pivot's order"));
    // A strided Move, or a dense Writeback, would ignore a pivot: refused, not silently copied in order.
    L2Action strided = l2_move(0, tile(MatrixID::A, 0), at(0), 256, 16);
    strided.pivot_address = at(2);
    CHECK_THROWS_WITH(validate_l2_program(L2Program{strided, l2_release(0, tile(MatrixID::A, 0))}, 2, 16, 256, "test"),
                      ContainsSubstring("only a Move of the tile's rows takes them in a pivot's order"));
    L2Action wb = l2_writeback_dense(0, tile(MatrixID::A, 0), at(1), 16, 16, 1);
    wb.pivot_address = at(2);
    CHECK_THROWS_WITH(validate_l2_program(L2Program{rows, wb, l2_release(0, tile(MatrixID::A, 0))}, 2, 16, 256, "test"),
                      ContainsSubstring("only a Move of the tile's rows takes them in a pivot's order"));
}

TEST_CASE("A strided Move of a row narrower than the bus is refused: only a dense one moves a narrow row (#993)",
          "[cycle][l3][blockmover][join]") {
    // A strided action moves its rows by whole beats of the bus; a 16-byte row has none of a 64-byte bus.
    const L2Program l2p{l2_move(0, tile(MatrixID::A, 0), at(0), 16, 4), l2_release(0, tile(MatrixID::A, 0))};
    const L3Program l3p{l3_load(0, kDram, 64), l3_read(0, 64), l3_release(0)};
    L3BmRig::Options o;
    o.l2.row_bytes = 16;
    CHECK_THROWS_WITH(L3BmRig(l3p, l2p, o), ContainsSubstring("is strided, by 64-byte beats, and the 16-byte row is "
                                                              "narrower than one: only a dense action moves a narrow row"));
}

TEST_CASE("A permuted Move's pivot is whole beats of its mover's bus", "[cycle][l3][blockmover][join]") {
    // A 16-row pivot is 64 bytes: one beat of a 64-byte bus, half of a 128-byte one.
    const Permuted p;
    L3BmRig::Options o;
    o.bus_bytes = 128;
    o.l2.row_bytes = 128;   // a row of whole beats, so the pivot is what the mover refuses
    CHECK_THROWS_WITH(L3BmRig(p.l3p, p.l2p(), o), ContainsSubstring("'s pivot is 64 bytes, not whole 128-byte beats"));
}
