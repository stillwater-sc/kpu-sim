// ============================================================================
// tests/cycle/test_cycle_combiner.cpp
// The north result FIFOs and the Combiner on the cycle core, step 2d (#545;
// docs/plans/cycle-based-kpu-prototype.md §5.1, §5.3 rungs 3-4): the array's results into the result
// tile's L2 slot, and from there back to L3 by the BlockMover's Writeback. So C in L3 is checked
// against the int8 operands' product, int32 exact, on the whole path from L3 to L3.
//
// Rung 3: a K chain writes only at its end. Rung 4: back-to-back commands run with no bubble, and the
// Streamer's drain rule (#890) holds a reduction end off every even gap of 2..2R - 2 after the last, where
// a forced even gap collides; the two tiles' results interleave, and the Combiner writes both.
// Every clock is measured from the run: each row leaves the FIFOs at s + K + C + 2i, `result` is its
// last, and `completed` comes before it (early release).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "compute_rig.hpp"

#include <sw/kpu/cycle/compute/combiner.hpp>
#include <sw/kpu/cycle/compute/l2_program.hpp>
#include <sw/kpu/cycle/compute/streamer.hpp>
#include <sw/kpu/cycle/simulator.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace sw::kpu::cycle;
using namespace sw::kpu::cycle::test;
using Catch::Matchers::ContainsSubstring;
using sw::kpu::isa::MatrixID;

namespace {

constexpr Picoseconds kLimit = 1'000'000'000;   // 1 ms
using Matrix = std::vector<std::vector<std::int32_t>>;

std::int32_t value(std::uint32_t seed, std::uint32_t r, std::uint32_t c) {
    return static_cast<std::int8_t>(static_cast<std::uint8_t>(seed * 59 + r * 37 + c * 11 + 5));
}
Matrix operand(std::uint32_t seed, std::uint32_t rows, std::uint32_t cols) {
    Matrix m(rows, std::vector<std::int32_t>(cols));
    for (std::uint32_t r = 0; r < rows; ++r)
        for (std::uint32_t c = 0; c < cols; ++c) m[r][c] = value(seed, r, c);
    return m;
}
Matrix product(const Matrix& a, const Matrix& b) {
    Matrix c(a.size(), std::vector<std::int32_t>(b[0].size(), 0));
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b[0].size(); ++j)
            for (std::size_t k = 0; k < b.size(); ++k) c[i][j] += a[i][k] * b[k][j];
    return c;
}
Matrix transpose(const Matrix& m) {
    Matrix t(m[0].size(), std::vector<std::int32_t>(m.size()));
    for (std::size_t r = 0; r < m.size(); ++r)
        for (std::size_t c = 0; c < m[0].size(); ++c) t[c][r] = m[r][c];
    return t;
}

TileID tile(MatrixID m, std::uint32_t n) { return TileID{m, n, 0, 0}; }

// The rig's lanes are 4 deep: a command of k elements a lane reads span(lanes, k) L2 rows, one vector a row.
constexpr std::uint32_t kDepth = 4;
std::uint32_t span(std::uint32_t lanes, std::uint32_t k) { return vector_rows(lanes, k, kDepth); }

// An operand's lanes (A's rows, or B's columns: transpose(B)) into L3 as the L2 lays them out: command n's `k`
// int8 elements a lane from row n * span, lane m's vector v in row n * span + v * 4 + m, 16-byte rows.
void load_lanes(L3Standin& l3, std::uint64_t at, const Matrix& lanes, std::uint32_t k) {
    const std::uint32_t blocks = static_cast<std::uint32_t>(lanes[0].size() / k);
    const std::uint32_t rows = span(static_cast<std::uint32_t>(lanes.size()), k);
    for (std::uint32_t n = 0; n < blocks; ++n) {
        std::vector<std::vector<std::uint8_t>> block(lanes.size(), std::vector<std::uint8_t>(k));
        for (std::size_t m = 0; m < lanes.size(); ++m)
            for (std::uint32_t e = 0; e < k; ++e) block[m][e] = static_cast<std::uint8_t>(lanes[m][n * k + e]);
        load_vectors(l3, at + std::uint64_t(n) * rows * 16, block, kDepth, 16);
    }
}

// The result tile written back to L3: row i is w int32, little-endian, in a 16-byte row.
Matrix read_result(const L3Standin& l3, std::uint64_t at, std::uint32_t h, std::uint32_t w) {
    Matrix c(h, std::vector<std::int32_t>(w));
    for (std::uint32_t i = 0; i < h; ++i) {
        const auto row = l3.peek(at + std::uint64_t(i) * 16, 16);
        for (std::uint32_t j = 0; j < w; ++j) {
            std::uint32_t u = 0;
            for (std::uint32_t b = 0; b < 4; ++b) u |= std::uint32_t(row[j * 4 + b]) << (8 * b);
            c[i][j] = static_cast<std::int32_t>(u);
        }
    }
    return c;
}

// s, measured: the clock row 0's first element of `command` was presented to the array.
Cycle measured_s(const PEArray& a, std::uint32_t command) {
    for (const auto& m : a.macs())
        if (m.row == 0 && m.col == 0 && m.k == 0 && m.command == command) return m.at - 1;
    FAIL("PE(0,0) never multiplied command " << command << "'s first element");
    return 0;
}

constexpr std::uint64_t kA = 0x10000, kB = 0x20000, kC = 0x40000;

// One result tile C = A B, h x w, K = 16 * blocks, a chain of `blocks` commands: A in slot 0, B in
// slot 1, C in slot 2, written back to kC.
struct One {
    std::uint32_t h = 4, w = 4, blocks = 1;
    StreamerCommand::Epilogue epilogue{};
};
L2Program one_program(const One& o) {
    const TileID ta = tile(MatrixID::A, 0), tb = tile(MatrixID::B, 0), tc = tile(MatrixID::C, 0);
    L2Program p{l2_move(0, ta, kA, 16, span(o.h, 16) * o.blocks), l2_move(1, tb, kB, 16, span(o.w, 16) * o.blocks)};
    for (std::uint32_t n = 0; n < o.blocks; ++n) {
        p.push_back(l2_feed(0, ta, span(o.h, 16)));
        p.push_back(l2_feed(1, tb, span(o.w, 16)));
    }
    p.push_back(l2_result(2, tc, o.h));
    p.push_back(l2_release(0, ta));
    p.push_back(l2_release(1, tb));
    p.push_back(l2_writeback(2, tc, kC, 16, o.h));
    p.push_back(l2_release(2, tc));
    return p;
}
StreamerProgram one_commands(const One& o) {
    const TileID ta = tile(MatrixID::A, 0), tb = tile(MatrixID::B, 0), tc = tile(MatrixID::C, 0);
    StreamerProgram p;
    for (std::uint32_t n = 0; n < o.blocks; ++n) {
        StreamerCommand c{{0, ta, n * span(o.h, 16), o.h}, {1, tb, n * span(o.w, 16), o.w}, 16, n == 0, n + 1 == o.blocks,
                          std::nullopt};
        if (n + 1 == o.blocks) c.result = StreamerCommand::Result{2, tc, o.epilogue};
        p.push_back(c);
    }
    return p;
}

}  // namespace

TEST_CASE("The compute machine counts a result row over N L2 rows: a Result of one row a result row is refused (#941)",
          "[cycle][combiner]") {
    // 4 int32 a result row are 16 bytes; in 8-byte rows they take 2 rows each, so the Result is 8 rows, not 4.
    const One o{4, 4, 1, {}};
    ComputeRig::Options opt;
    opt.l2.row_bytes = 8;
    opt.bus_bytes = 8;
    CHECK_THROWS_WITH(ComputeRig(one_program(o), one_commands(o), opt),
                      ContainsSubstring("'s result is") && ContainsSubstring("8 rows; the L2 program's Result is") &&
                          ContainsSubstring("4 rows"));
}

TEST_CASE("Rung 3: a chain writes its result tile only at its end, into L2 and back to L3 exact",
          "[cycle][combiner]") {
    for (std::uint32_t blocks : {1u, 3u}) {
        CAPTURE(blocks);
        const One o{4, 4, blocks, {}};
        const Matrix a = operand(1, 4, 16 * blocks), b = operand(2, 16 * blocks, 4);
        ComputeRig r(one_program(o), one_commands(o), ComputeRig::Options{});
        load_lanes(r.l3, kA, a, 16);
        load_lanes(r.l3, kB, transpose(b), 16);
        REQUIRE(r.sim.run_until_idle(kLimit));
        CHECK(read_result(r.l3, kC, 4, 4) == product(a, b));

        // The tile's rows, written once each, after the chain's last command fired.
        REQUIRE(r.combiner.records().size() == 1);
        const auto& rec = r.combiner.records()[0];
        REQUIRE(rec.rows.size() == 4);
        const auto& cmds = r.st.records();
        for (Cycle at : rec.rows) CHECK(at > cmds.back().accepted);
        for (const auto& l : r.array.launches()) CHECK(l.command == blocks - 1);
        // Row i leaves the FIFOs at s + K + C + 2i (s the chain's, K the whole reduction's), and
        // `result` is the last row's clock.
        const Cycle s = measured_s(r.array, 0);
        for (std::uint32_t i = 0; i < 4; ++i) {
            CAPTURE(i);
            CHECK(rec.rows[i] == s + 16 * blocks + 4 + 2 * i);
        }
        REQUIRE(rec.result);
        CHECK(*rec.result == rec.rows.back());
        // Early release: the operands' slots return at `completed`, before `result`.
        CHECK(*cmds.back().completed < *rec.result);
        // Every slot is free at the end, and its credit back with its next producer (none: the mover).
        for (std::uint32_t sl = 0; sl < 3; ++sl) {
            CAPTURE(sl);
            CHECK(r.l2.state(sl) == L2::State::Free);
            CHECK(r.bm.holds(sl));
            CHECK_FALSE(r.st.holds_credit(sl));
        }
    }
}

TEST_CASE("Rung 4: back-to-back commands run with no bubble, two result tiles", "[cycle][combiner]") {
    // C0 = A B0 and C1 = A B1, A read by both: the second command fires I = K clocks after the first. One vector an
    // L2 row: the mover fills a tile's 16 rows as fast as a command streams them, so B1 moves in before B0 and the
    // first command fires with every tile resident.
    const TileID ta = tile(MatrixID::A, 0), b0 = tile(MatrixID::B, 0), b1 = tile(MatrixID::B, 1),
                 c0 = tile(MatrixID::C, 0), c1 = tile(MatrixID::C, 1);
    const std::uint32_t v = span(4, 16);   // an operand's rows: 4 lanes of 4 vectors, one an L2 row
    const L2Program p{l2_move(0, ta, kA, 16, v),    l2_move(2, b1, kB + 0x1000, 16, v), l2_move(1, b0, kB, 16, v),
                      l2_feed(0, ta, v),            l2_feed(1, b0, v),                 l2_feed(0, ta, v),
                      l2_feed(2, b1, v),            l2_result(3, c0, 4),               l2_result(4, c1, 4),
                      l2_release(0, ta),            l2_release(1, b0),                 l2_release(2, b1),
                      l2_writeback(3, c0, kC, 16, 4), l2_writeback(4, c1, kC + 0x1000, 16, 4), l2_release(3, c0),
                      l2_release(4, c1)};
    const StreamerProgram cmds{{{0, ta, 0, 4}, {1, b0, 0, 4}, 16, true, true, StreamerCommand::Result{3, c0, {}}},
                               {{0, ta, 0, 4}, {2, b1, 0, 4}, 16, true, true, StreamerCommand::Result{4, c1, {}}}};
    const Matrix a = operand(3, 4, 16), mb0 = operand(4, 16, 4), mb1 = operand(5, 16, 4);
    ComputeRig r(p, cmds, ComputeRig::Options{});
    load_lanes(r.l3, kA, a, 16);
    load_lanes(r.l3, kB, transpose(mb0), 16);
    load_lanes(r.l3, kB + 0x1000, transpose(mb1), 16);
    REQUIRE(r.sim.run_until_idle(kLimit));
    CHECK(read_result(r.l3, kC, 4, 4) == product(a, mb0));
    CHECK(read_result(r.l3, kC + 0x1000, 4, 4) == product(a, mb1));
    REQUIRE(r.st.records().size() == 2);
    CHECK(r.st.records()[1].accepted == r.st.records()[0].accepted + 16);   // no bubble
    // PE(0,0) multiplies all 32 elements on consecutive clocks.
    std::vector<Cycle> at;
    for (const auto& m : r.array.macs())
        if (m.row == 0 && m.col == 0) at.push_back(m.at);
    REQUIRE(at.size() == 32);
    for (std::size_t i = 1; i < at.size(); ++i) CHECK(at[i] == at[i - 1] + 1);
    // The second tile's rows follow the first's by the commands' spacing.
    for (std::uint32_t i = 0; i < 4; ++i)
        CHECK(r.combiner.records()[1].rows[i] == r.combiner.records()[0].rows[i] + 16);
}

TEST_CASE("Rung 4: the drain rule holds a reduction end off an even gap; a forced even gap collides",
          "[cycle][combiner]") {
    // One-element reductions: their interval is max(K, h, w) = 4, an even gap below 2R - 1 = 7 that would
    // collide, so the Streamer holds the second command one clock, to the odd gap of 5 (the RTL's rule held it
    // to 7). Its results then interleave with the first's in each column, and the Combiner writes both tiles.
    const TileID ta = tile(MatrixID::A, 0), b0 = tile(MatrixID::B, 0), c0 = tile(MatrixID::C, 0),
                 c1 = tile(MatrixID::C, 1);
    const L2Program p{l2_move(0, ta, kA, 16, 4), l2_move(1, b0, kB, 16, 4), l2_feed(0, ta, 4), l2_feed(1, b0, 4),
                      l2_feed(0, ta, 4), l2_feed(1, b0, 4), l2_result(3, c0, 4), l2_result(4, c1, 4),
                      l2_release(0, ta), l2_release(1, b0), l2_writeback(3, c0, kC, 16, 4),
                      l2_writeback(4, c1, kC + 0x1000, 16, 4), l2_release(3, c0), l2_release(4, c1)};
    const StreamerProgram cmds{{{0, ta, 0, 4}, {1, b0, 0, 4}, 1, true, true, StreamerCommand::Result{3, c0, {}}},
                               {{0, ta, 0, 4}, {1, b0, 0, 4}, 1, true, true, StreamerCommand::Result{4, c1, {}}}};
    const Matrix a = operand(6, 4, 1), b = operand(7, 1, 4);
    const auto rig = [&](std::int32_t adjust) {
        ComputeRig::Options o;
        o.drain_adjust = adjust;
        auto r = std::make_unique<ComputeRig>(p, cmds, o);
        load_lanes(r->l3, kA, a, 1);
        load_lanes(r->l3, kB, transpose(b), 1);
        return r;
    };
    {
        auto r = rig(0);
        REQUIRE(r->sim.run_until_idle(kLimit));
        CHECK(r->st.records()[1].accepted - r->st.records()[0].accepted == 5);
        // The second tile's row 0 is written before the first tile's row 3: they interleave.
        CHECK(r->combiner.records()[1].rows[0] < r->combiner.records()[0].rows[3]);
        CHECK(read_result(r->l3, kC, 4, 4) == product(a, b));
        CHECK(read_result(r->l3, kC + 0x1000, 4, 4) == product(a, b));
    }
    auto r = rig(1);   // every even gap seen as odd: the second fires at 4
    REQUIRE_THROWS_WITH(r->sim.run_until_idle(kLimit), ContainsSubstring("a north collision at PE(0,0)"));
}

// Four one-element reductions into slots 2..5, back to back (#890): each fires the odd gap of 5 after the last,
// their results interleave in every column, and each tile is written whole. `result_link` is the Combiner's
// crossing into the L2, and `depth` its north FIFOs'.
struct Four {
    std::unique_ptr<ComputeRig> r;
    Matrix a, b;
};
Four four(std::size_t result_link, std::uint32_t depth, std::int64_t phase_flip = -1) {
    const TileID ta = tile(MatrixID::A, 0), tb = tile(MatrixID::B, 0);
    L2Program p{l2_move(0, ta, kA, 16, 4), l2_move(1, tb, kB, 16, 4)};
    StreamerProgram cmds;
    for (std::uint32_t n = 0; n < 4; ++n) {
        p.push_back(l2_feed(0, ta, 4));
        p.push_back(l2_feed(1, tb, 4));
        p.push_back(l2_result(2 + n, tile(MatrixID::C, n), 4));
        cmds.push_back({{0, ta, 0, 4}, {1, tb, 0, 4}, 1, true, true, StreamerCommand::Result{2 + n, tile(MatrixID::C, n), {}}});
    }
    p.push_back(l2_release(0, ta));
    p.push_back(l2_release(1, tb));
    for (std::uint32_t n = 0; n < 4; ++n) {
        p.push_back(l2_writeback(2 + n, tile(MatrixID::C, n), kC + 0x1000 * n, 16, 4));
        p.push_back(l2_release(2 + n, tile(MatrixID::C, n)));
    }
    ComputeRig::Options o;
    o.result_link = result_link;
    o.fifo_depth = depth;
    o.phase_flip = phase_flip;
    Four f{std::make_unique<ComputeRig>(p, cmds, o), operand(20, 4, 1), operand(21, 1, 4)};
    load_lanes(f.r->l3, kA, f.a, 1);
    load_lanes(f.r->l3, kB, transpose(f.b), 1);
    return f;
}

TEST_CASE("Four tiles back to back: each 5 clocks after the last, their results interleaved, every tile exact",
          "[cycle][combiner]") {
    Four f = four(16, 0);
    REQUIRE(f.r->sim.run_until_idle(kLimit));
    const auto& rec = f.r->st.records();
    REQUIRE(rec.size() == 4);
    for (std::size_t n = 1; n < 4; ++n) CHECK(rec[n].accepted - rec[n - 1].accepted == 5);
    for (std::uint32_t n = 0; n < 4; ++n) CHECK(read_result(f.r->l3, kC + 0x1000 * n, 4, 4) == product(f.a, f.b));
    for (std::size_t n = 1; n < 4; ++n)
        CHECK(f.r->combiner.records()[n].rows[0] < f.r->combiner.records()[n - 1].rows[3]);   // interleaved
    for (std::uint32_t j = 0; j < 4; ++j) CHECK(f.r->combiner.fifo_max(j) <= 4);
}

TEST_CASE("The receiver steers by the phase bit (#891): two tiles a column, one FIFO a phase, a wrong bit faults",
          "[cycle][combiner]") {
    {
        Four f = four(16, 0);
        REQUIRE(f.r->sim.run_until_idle(kLimit));
        for (std::uint32_t n = 0; n < 4; ++n) CHECK(read_result(f.r->l3, kC + 0x1000 * n, 4, 4) == product(f.a, f.b));
        const auto& rec = f.r->st.records();
        for (std::size_t n = 1; n < 4; ++n) CHECK(rec[n].phase != rec[n - 1].phase);
        for (std::uint32_t j = 0; j < 4; ++j) {   // both phases' FIFOs carried results, on every column
            CAPTURE(j);
            CHECK(f.r->combiner.fifo_max(j, 0) > 0);
            CHECK(f.r->combiner.fifo_max(j, 1) > 0);
        }
        for (std::uint32_t p = 0; p < 2; ++p) CHECK(f.r->combiner.phase_tiles_max(p) == 1);   // equal tiles: one at a time
    }
    // The second tile's bit inverted: its results disagree with the clock they arrive in.
    Four f = four(16, 0, 1);
    REQUIRE_THROWS_WITH(f.r->sim.run_until_idle(kLimit), ContainsSubstring("disagrees with the clock"));
}

// Tiles of the given shapes on an 8 x 8 array, each its own result: h x K of A times K x w of B, A and B one 8 x 8
// operand each (slots 0 and 1), tile n in slot 2 + n, written back to kC + 0x1000 n. Rows are 32 bytes: 8 int32.
struct Shape {
    std::uint32_t h, w, k;
};
struct Seq {
    std::unique_ptr<ComputeRig> r;
    Matrix a, b;
    StreamerProgram cmds;
};
// The rig's L2 and its crossing, for the drain's tests (#1018): the defaults are seq()'s own.
struct SeqL2 {
    std::uint32_t banks = 4;
    std::uint32_t read_delay = 160;     // every tile reads A's and B's row 0, both in bank 0: the reads queue
    std::size_t streamer_link = 512;    // and so do they on the Streamer's link to the L2
    std::size_t result_link = 16;
};
Seq seq(const std::vector<Shape>& shapes, std::int64_t phase_flip = -1, const SeqL2& l2 = SeqL2{}) {
    const TileID ta = tile(MatrixID::A, 0), tb = tile(MatrixID::B, 0);
    L2Program p{l2_move(0, ta, kA, 32, 8), l2_move(1, tb, kB, 32, 8)};
    StreamerProgram cmds;
    for (std::uint32_t n = 0; n < shapes.size(); ++n) {
        const Shape& s = shapes[n];
        p.push_back(l2_feed(0, ta, s.h));
        p.push_back(l2_feed(1, tb, s.w));
        p.push_back(l2_result(2 + n, tile(MatrixID::C, n), s.h));
        cmds.push_back({{0, ta, 0, s.h}, {1, tb, 0, s.w}, s.k, true, true, StreamerCommand::Result{2 + n, tile(MatrixID::C, n), {}}});
    }
    p.push_back(l2_release(0, ta));
    p.push_back(l2_release(1, tb));
    for (std::uint32_t n = 0; n < shapes.size(); ++n) {
        p.push_back(l2_writeback(2 + n, tile(MatrixID::C, n), kC + 0x1000 * n, 32, shapes[n].h));
        p.push_back(l2_release(2 + n, tile(MatrixID::C, n)));
    }
    ComputeRig::Options o;
    o.l2 = L2::Config{std::uint32_t(2 + shapes.size()), 16, l2.banks, 32, 4, 2, 1};
    o.lanes = 8;
    o.bus_bytes = 32;
    o.read_delay = l2.read_delay;
    o.streamer_link = l2.streamer_link;
    o.result_link = l2.result_link;
    o.phase_flip = phase_flip;
    Seq q{std::make_unique<ComputeRig>(p, cmds, o), operand(22, 8, 8), operand(23, 8, 8), cmds};
    const Matrix bt = transpose(q.b);
    for (std::uint32_t m = 0; m < 8; ++m) {
        std::vector<std::uint8_t> ra(32, 0), rb(32, 0);
        for (std::uint32_t e = 0; e < 8; ++e) {
            ra[e] = static_cast<std::uint8_t>(q.a[m][e]);
            rb[e] = static_cast<std::uint8_t>(bt[m][e]);
        }
        q.r->l3.load(kA + std::uint64_t(m) * 32, ra);
        q.r->l3.load(kB + std::uint64_t(m) * 32, rb);
    }
    return q;
}
// Tile n's result as written back: h rows of w int32 in 32-byte rows.
Matrix read_wide(const L3Standin& l3, std::uint64_t at, std::uint32_t h, std::uint32_t w) {
    Matrix c(h, std::vector<std::int32_t>(w));
    for (std::uint32_t i = 0; i < h; ++i) {
        const auto row = l3.peek(at + std::uint64_t(i) * 32, 32);
        for (std::uint32_t j = 0; j < w; ++j) {
            std::uint32_t u = 0;
            for (std::uint32_t b = 0; b < 4; ++b) u |= std::uint32_t(row[j * 4 + b]) << (8 * b);
            c[i][j] = static_cast<std::int32_t>(u);
        }
    }
    return c;
}
Matrix part(const Matrix& a, const Matrix& b, const Shape& s) {
    Matrix x(s.h, std::vector<std::int32_t>(s.k)), y(s.k, std::vector<std::int32_t>(s.w));
    for (std::uint32_t i = 0; i < s.h; ++i)
        for (std::uint32_t k = 0; k < s.k; ++k) x[i][k] = a[i][k];
    for (std::uint32_t k = 0; k < s.k; ++k)
        for (std::uint32_t j = 0; j < s.w; ++j) y[k][j] = b[k][j];
    return product(x, y);
}

TEST_CASE("A wrong phase bit on a tile that shares its column with none is caught by the clock (#891)",
          "[cycle][combiner]") {
    // Two 2 x 2, K = 8 tiles end 8 apart: an even gap past the first's 3 clocks on a column, so both are phase 0 and
    // never interleave. The second's bit inverted steers it consistently (the next tile, row by row), so only the
    // bit against its arrival clock shows it (CodeRabbit's local review).
    const std::vector<Shape> s{{2, 2, 8}, {2, 2, 8}};
    {
        Seq q = seq(s);
        REQUIRE(q.r->sim.run_until_idle(kLimit));
        CHECK(q.r->st.records()[0].phase == q.r->st.records()[1].phase);
        for (std::uint32_t n = 0; n < 2; ++n) CHECK(read_wide(q.r->l3, kC + 0x1000 * n, 2, 2) == part(q.a, q.b, s[n]));
    }
    Seq q = seq(s, 1);
    REQUIRE_THROWS_WITH(q.r->sim.run_until_idle(kLimit), ContainsSubstring("disagrees with the clock it reached column 0"));
}

TEST_CASE("Short tiles behind a tall one (#891): a phase holds three tiles, and a fourth is an L1Fault",
          "[cycle][combiner]") {
    // An 8 x 8, K = 8 tile, then 1 x 1, K = 1 tiles. The tall one is in the receiver until its last row leaves its
    // far column, 7 + 14 clocks after it ends; the drain rule keeps the short ones off its even gaps of 2..14, so the
    // ones of its phase end 16, 18, 20... after it, and wait behind its rows in column 0's FIFO, written one a clock.
    // The short ones end at odd gaps first (1, 3, ... 15: the other phase, written at once); from 16 on they share
    // its phase. Eleven shorts put three tiles in phase 0, every one exact; thirteen open a fourth, and the receiver
    // faults. The check before the run refuses both: it is a bound, and refuses more than the receiver needs.
    const Shape tall{8, 8, 8}, one{1, 1, 1};
    const auto shapes = [&](std::uint32_t shorts) {
        std::vector<Shape> s{tall};
        s.insert(s.end(), shorts, one);
        return s;
    };
    {
        const auto s = shapes(11);
        Seq q = seq(s);
        REQUIRE(q.r->sim.run_until_idle(kLimit));
        CHECK(q.r->st.records()[0].phase == false);
        CHECK(q.r->combiner.phase_tiles_max(0) == 3);
        CHECK(q.r->combiner.phase_tiles_max(1) == 1);
        for (std::uint32_t n = 0; n < s.size(); ++n) {
            CAPTURE(n);
            CHECK(read_wide(q.r->l3, kC + 0x1000 * n, s[n].h, s[n].w) == part(q.a, q.b, s[n]));
        }
    }
    Seq q = seq(shapes(13));
    CHECK_THAT(receiver_refusal(q.cmds), ContainsSubstring("the receiver holds 3 tiles a phase"));   // refused before
    REQUIRE_THROWS_WITH(q.r->sim.run_until_idle(kLimit), ContainsSubstring("opens tile 4 of phase 0"));
}

TEST_CASE("A full crossing into the L2: whole rows wait in the north FIFOs, and a FIFO past its depth faults",
          "[cycle][combiner]") {
    // A one-entry crossing takes a row only once the L2 has taken the last, one an L2 clock (4 KPU clocks), slower
    // than the four tiles' rows come: the rows wait in the FIFOs, and the tiles are still exact.
    {
        Four f = four(1, 16);
        REQUIRE(f.r->sim.run_until_idle(kLimit));
        CHECK(f.r->combiner.write_waits() > 0);
        for (std::uint32_t n = 0; n < 4; ++n) CHECK(read_result(f.r->l3, kC + 0x1000 * n, 4, 4) == product(f.a, f.b));
    }
    // With FIFOs of 4 the wait overflows one: the array cannot wait, so that is an L1Fault.
    Four f = four(1, 4);
    REQUIRE_THROWS_WITH(f.r->sim.run_until_idle(kLimit), ContainsSubstring("north FIFO overflows"));
}

TEST_CASE("The Combiner applies the tile's epilogue as it writes: bias, then ReLU", "[cycle][combiner]") {
    const One o{4, 4, 1, StreamerCommand::Epilogue{{-1000, 0, 500, 7}, true}};
    const Matrix a = operand(8, 4, 16), b = operand(9, 16, 4);
    ComputeRig r(one_program(o), one_commands(o), ComputeRig::Options{});
    load_lanes(r.l3, kA, a, 16);
    load_lanes(r.l3, kB, transpose(b), 16);
    REQUIRE(r.sim.run_until_idle(kLimit));
    Matrix want = product(a, b);
    bool clipped = false, kept = false;
    for (auto& row : want)
        for (std::size_t j = 0; j < 4; ++j) {
            row[j] = std::max(0, row[j] + o.epilogue.bias[j]);
            (row[j] == 0 ? clipped : kept) = true;
        }
    CHECK(clipped);   // the operands give both signs
    CHECK(kept);
    CHECK(read_result(r.l3, kC, 4, 4) == want);
}

TEST_CASE("A tile on the array's corner: the padded columns are dropped, the tile's rows are whole",
          "[cycle][combiner]") {
    const One o{2, 3, 1, {}};
    const Matrix a = operand(10, 2, 16), b = operand(11, 16, 3);
    ComputeRig r(one_program(o), one_commands(o), ComputeRig::Options{});
    load_lanes(r.l3, kA, a, 16);
    load_lanes(r.l3, kB, transpose(b), 16);
    REQUIRE(r.sim.run_until_idle(kLimit));
    CHECK(read_result(r.l3, kC, 2, 3) == product(a, b));
    CHECK(r.combiner.dropped() == 2);   // column 3 of rows 0 and 1
    CHECK(r.combiner.records()[0].rows.size() == 2);
    CHECK(r.l3.peek(kC + 12, 4) == std::vector<std::uint8_t>(4, 0));   // the row past the tile's columns
}

TEST_CASE("A result slot used twice: the second tile's command waits for the slot's credit", "[cycle][combiner]") {
    // C0 then C1 in slot 2: the second command fires only after C0 is written back and its slot
    // released, its credit routed to the Streamer (the slot's next producer is a Result).
    const TileID ta = tile(MatrixID::A, 0), tb = tile(MatrixID::B, 0), c0 = tile(MatrixID::C, 0),
                 c1 = tile(MatrixID::C, 1);
    const std::uint32_t v = span(4, 16);   // an operand's rows: 4 lanes of 4 vectors, one an L2 row
    const L2Program p{l2_move(0, ta, kA, 16, v),      l2_move(1, tb, kB, 16, v),   l2_feed(0, ta, v),
                      l2_feed(1, tb, v),              l2_result(2, c0, 4),         l2_writeback(2, c0, kC, 16, 4),
                      l2_release(2, c0),              l2_feed(0, ta, v),           l2_feed(1, tb, v),
                      l2_result(2, c1, 4),            l2_release(0, ta),           l2_release(1, tb),
                      l2_writeback(2, c1, kC + 0x1000, 16, 4), l2_release(2, c1)};
    const StreamerCommand::Epilogue relu{{}, true};
    const StreamerProgram cmds{{{0, ta, 0, 4}, {1, tb, 0, 4}, 16, true, true, StreamerCommand::Result{2, c0, {}}},
                               {{0, ta, 0, 4}, {1, tb, 0, 4}, 16, true, true, StreamerCommand::Result{2, c1, relu}}};
    const Matrix a = operand(12, 4, 16), b = operand(13, 16, 4);
    ComputeRig r(p, cmds, ComputeRig::Options{});
    load_lanes(r.l3, kA, a, 16);
    load_lanes(r.l3, kB, transpose(b), 16);
    REQUIRE(r.sim.run_until_idle(kLimit));
    Matrix c = product(a, b), relu_c = c;
    for (auto& row : relu_c)
        for (auto& v : row) v = std::max(0, v);
    CHECK(read_result(r.l3, kC, 4, 4) == c);
    CHECK(read_result(r.l3, kC + 0x1000, 4, 4) == relu_c);
    CHECK(r.st.records()[1].accepted > *r.combiner.records()[0].result);   // after C0 was written
    CHECK(r.st.counts().stalls[static_cast<std::size_t>(Stall::NoCredit)] > 0);
    CHECK(r.l2.acquires() == 4);
    CHECK(r.bm.holds(2));   // slot 2's last Release: no producer follows, so the mover's
}

TEST_CASE("A slot whose first producer is a Result, then a Move: the Move waits for the credit", "[cycle][combiner]") {
    // Slot 2 holds C first (no consumer: it is released once written), then D moved in from L3. The
    // BlockMover reaches its Move of D before the command producing C fires, and only the slot's
    // credit holds it back: the Streamer's until C's Release passes it on (CodeRabbit, #595:
    // check_feeds, which did not model the credit, refused this schedule).
    const TileID ta = tile(MatrixID::A, 0), tb = tile(MatrixID::B, 0), tc = tile(MatrixID::C, 0),
                 td = tile(MatrixID::A, 9);
    const std::uint32_t v = span(4, 16);   // an operand's rows: 4 lanes of 4 vectors, one an L2 row
    const L2Program p{l2_move(0, ta, kA, 16, v),   l2_move(1, tb, kB, 16, v),   l2_feed(0, ta, v),
                      l2_feed(1, tb, v),           l2_result(2, tc, 4),         l2_release(0, ta),
                      l2_release(1, tb),           l2_release(2, tc),
                      l2_move(2, td, 0x30000, 16, v), l2_writeback(2, td, kC + 0x2000, 16, v), l2_release(2, td)};
    const StreamerProgram cmds{{{0, ta, 0, 4}, {1, tb, 0, 4}, 16, true, true, StreamerCommand::Result{2, tc, {}}}};
    REQUIRE_NOTHROW(check_feeds(cmds, p, kDepth, kDepth));
    const Matrix a = operand(16, 4, 16), b = operand(17, 16, 4), d = operand(18, 4, 16);
    ComputeRig r(p, cmds, ComputeRig::Options{});
    load_lanes(r.l3, kA, a, 16);
    load_lanes(r.l3, kB, transpose(b), 16);
    load_lanes(r.l3, 0x30000, d, 16);
    REQUIRE(r.sim.run_until_idle(kLimit));
    REQUIRE(r.combiner.records()[0].result);   // C was written before D moved in
    CHECK(r.l2.acquires() == 4);
    for (std::uint32_t i = 0; i < v; ++i)   // D's rows, back to L3 as they came
        CHECK(r.l3.peek(kC + 0x2000 + std::uint64_t(i) * 16, 16) == r.l3.peek(0x30000 + std::uint64_t(i) * 16, 16));
    CHECK(r.bm.holds(2));
}

TEST_CASE("A result with no result tile to write is an L1Fault", "[cycle][combiner]") {
    // The command ends its reduction, so the array launches its results, but it names no result tile.
    One o{4, 4, 1, {}};
    StreamerProgram cmds = one_commands(o);
    cmds.back().result.reset();
    L2Program p = one_program(o);
    p.erase(std::remove_if(p.begin(), p.end(), [](const L2Action& x) { return x.slot == 2; }), p.end());
    ComputeRig r(p, cmds, ComputeRig::Options{});
    load_lanes(r.l3, kA, operand(14, 4, 16), 16);
    load_lanes(r.l3, kB, transpose(operand(15, 16, 4)), 16);
    REQUIRE_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("which produces no result tile"));
}

TEST_CASE("A north FIFO past its depth is an L1Fault: results never wait", "[cycle][combiner]") {
    // Column 0's results come, column 1's never: the tile's rows cannot leave, and column 0's FIFO,
    // two deep, overflows at its third result.
    Simulator sim;
    Domain& d = sim.add_domain(Domain::from_ghz("kpu", 1.0));
    struct Source : Component {
        using Component::Component;
        Link<ArrayResult>* out = nullptr;
        std::uint32_t sent = 0;
        void evaluate(Cycle now) override {
            if (sent < 3 && now % 2 == 0 && out->can_push(now)) {   // a column's results come every other clock
                ++sent;
                out->push(now, ArrayResult{sent, sent - 1, 0, 0, 1, false});
            }
        }
        [[nodiscard]] bool idle() const override { return sent == 3; }
    };
    const TileID ta = tile(MatrixID::A, 0), tb = tile(MatrixID::B, 0), tc = tile(MatrixID::C, 0);
    const StreamerProgram cmds{{{0, ta, 0, 4}, {1, tb, 0, 2}, 16, true, true, StreamerCommand::Result{2, tc, {}}}};
    auto& src = sim.add<Source>("array", d);
    auto& cmb = sim.add<Combiner>("combiner", d, Combiner::Config{2, 2, 16}, cmds);
    auto& l0 = sim.link<ArrayResult>("north 0", src, cmb, 8);
    auto& l1 = sim.link<ArrayResult>("north 1", src, cmb, 8);
    auto& w = sim.link<L2RowWrite>("writes", cmb, src, 4);
    src.out = &l0;
    cmb.connect({&l0, &l1}, w);
    REQUIRE_THROWS_WITH(sim.run_until_idle(kLimit), ContainsSubstring("column 0's north FIFO overflows its 2 results"));
}

TEST_CASE("The result tiles are checked before anything runs", "[cycle][combiner][streamer]") {
    Domain d = Domain::from_ghz("kpu", 1.0);
    const TileID ta = tile(MatrixID::A, 0), tb = tile(MatrixID::B, 0), tc = tile(MatrixID::C, 0);
    const Streamer::Config cfg{4, 4, 3, 16, 16, 1, 32, 0, 0};
    StreamerCommand c{{0, ta, 0, 4}, {1, tb, 0, 4}, 16, true, true, StreamerCommand::Result{2, tc, {}}};
    CHECK_NOTHROW(Streamer("st", d, cfg, {c}));
    StreamerCommand open = c;
    open.last = false;
    StreamerCommand close = c;
    close.first = false;
    close.result.reset();
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {open, close}), ContainsSubstring("does not end its chain"));
    StreamerCommand same = c;
    same.result->slot = 1;
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {same}), ContainsSubstring("in an operand's slot"));
    StreamerCommand bias = c;
    bias.result->epilogue.bias = {1, 2};
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {bias}), ContainsSubstring("a bias of 2 for 4 columns"));
    // A result row wider than the L2's row takes N consecutive rows (#941): 4 int32 in 8-byte rows are 2 rows each. A
    // row under one word is refused; so is a crossing into the L2 that cannot hold a result row's rows.
    CHECK_NOTHROW(Combiner("cmb", d, Combiner::Config{4, 4, 8}, {c}));
    CHECK_THROWS_WITH(Combiner("cmb", d, Combiner::Config{4, 4, 2}, {c}), ContainsSubstring("2-byte row"));
    // A row over several holds whole words, or a word would straddle two rows; in one row, any row of a word or more.
    CHECK_THROWS_WITH(Combiner("cmb", d, Combiner::Config{4, 4, 6}, {c}), ContainsSubstring("6-byte row"));
    CHECK_NOTHROW(Combiner("cmb", d, Combiner::Config{4, 4, 18}, {c}));
    {
        Simulator sim;
        Domain& k = sim.add_domain(Domain::from_ghz("kpu", 1.0));
        auto& cmb = sim.add<Combiner>("cmb", k, Combiner::Config{4, 4, 8}, StreamerProgram{c});
        std::vector<Link<ArrayResult>*> north;
        for (int j = 0; j < 4; ++j) north.push_back(&sim.link<ArrayResult>("north " + std::to_string(j), cmb, cmb, 4));
        auto& narrow = sim.link<L2RowWrite>("writes", cmb, cmb, 1);
        CHECK_THROWS_WITH(cmb.connect(north, narrow),
                          ContainsSubstring("result rows take 2 L2 rows each, and the crossing into the L2 holds 1"));
    }
    // The L2 program's Results agree with the commands' result tiles.
    const One o{4, 4, 1, {}};
    CHECK_NOTHROW(check_feeds(one_commands(o), one_program(o), kDepth, kDepth));
    L2Program fewer = one_program(o);
    fewer.erase(std::remove_if(fewer.begin(), fewer.end(),
                               [](const L2Action& x) { return x.kind == L2Action::Kind::Result; }),
                fewer.end());
    CHECK_THROWS(check_feeds(one_commands(o), fewer, kDepth, kDepth));
    L2Program rows = one_program(o);
    for (L2Action& x : rows)
        if (x.kind == L2Action::Kind::Result) x.rows = 2;
    CHECK_THROWS_WITH(check_feeds(one_commands(o), rows, kDepth, kDepth), ContainsSubstring("the L2 program's Result is C[0,0,0], 2 rows"));
    CHECK_THROWS_WITH(validate_l2_program({l2_result(0, tc, 4), l2_result(0, tc, 4)}, 2, 16, 16, "l2"),
                      ContainsSubstring("no Release before this Move"));
}

TEST_CASE("A vector op's and an init's lanes over N L2 rows: each operand's span is the row's, checked before anything "
          "runs (#941)",
          "[cycle][combiner][streamer]") {
    Domain d = Domain::from_ghz("kpu", 1.0);
    const TileID ta = tile(MatrixID::A, 0), tb = tile(MatrixID::B, 0), tc = tile(MatrixID::C, 0), ti = tile(MatrixID::C, 1);
    const Streamer::Config cfg{4, 4, 4, 16, 8, 1, 32, 0, 0};   // 8-byte rows: 2 int32 a row
    // add(A, B): lanes of 4 words are 2 rows of 8 bytes each, read whole.
    StreamerCommand add{{0, ta, 0, 4, false, 2}, {1, tb, 0, 4, false, 2}, 4, true, true, StreamerCommand::Result{2, tc, {}}};
    add.vector = StreamerCommand::Vector{StreamerCommand::Vector::Op::Add, false};
    CHECK_NOTHROW(Streamer("st", d, cfg, {add}));
    CHECK_NOTHROW(Combiner("cmb", d, Combiner::Config{4, 4, 8}, {add}));
    StreamerCommand narrow = add;
    narrow.b.span = 1;
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {narrow}),
                      ContainsSubstring("an operand lane of 4 words is 2 rows of the L2's 8 bytes; the command reads 1"));
    // The array reads its operands in vectors, one an L2 row: a span is a vector op's or an init's.
    StreamerCommand gemm{{0, ta, 0, 4}, {1, tb, 0, 4}, 2, true, true, StreamerCommand::Result{2, tc, {}}};
    CHECK_NOTHROW(Streamer("st", d, cfg, {gemm}));
    StreamerCommand spanned = gemm;
    spanned.a.span = 2;
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {spanned}), ContainsSubstring("one an L2 row (span 1)"));
    // An init of 4 rows of 4 words: 2 L2 rows a row, 8 in all (a bias row repeated: its 2).
    StreamerCommand init = gemm;
    init.init = StreamerCommand::Operand{3, ti, 0, 4, false, 2};
    CHECK_NOTHROW(Streamer("st", d, cfg, {init}));
    CHECK(init.init.rows_read() == 8);
    init.init.repeat = true;
    CHECK(init.init.rows_read() == 2);
    init.init.span = 1;
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {init}),
                      ContainsSubstring("an init row of 4 words is 2 rows of the L2's 8 bytes; the command reads 1"));
    // check_feeds counts a vector op's rows by their spans: its Feeds 8 rows each, its Result's 4 rows 2 each.
    const L2Program p{l2_move(0, ta, 0, 8, 8), l2_move(1, tb, 64, 8, 8), l2_feed(0, ta, 8), l2_feed(1, tb, 8),
                      l2_result(2, tc, 8), l2_release(0, ta), l2_release(1, tb), l2_writeback(2, tc, 128, 8, 8),
                      l2_release(2, tc)};
    CHECK_NOTHROW(check_feeds(StreamerProgram{add}, PanelProgram{}, p, 0, 0, 8));
    L2Program short_feed = p;
    short_feed[2].rows = 4;
    CHECK_THROWS_WITH(check_feeds(StreamerProgram{add}, PanelProgram{}, short_feed, 0, 0, 8), ContainsSubstring("is 8 rows by the commands, 4 by its Feed"));
}

TEST_CASE("Combiner: on the fp32 MAC, a merge into an L2 partial and the int32 epilogue are refused (lu-at-lca Q5)",
          "[cycle][combiner]") {
    Simulator sim;
    Domain& d = sim.add_domain(Domain::from_ghz("kpu", 1.0));
    const TileID ta = tile(MatrixID::A, 0), tb = tile(MatrixID::B, 0), tc = tile(MatrixID::C, 0);
    StreamerCommand merge{{0, ta, 0, 4}, {1, tb, 0, 2}, 16, true, true, StreamerCommand::Result{2, tc, {}, true}};
    CHECK_THROWS_WITH(Combiner("cmb", d, Combiner::Config{4, 4, 64, true}, {merge}), ContainsSubstring("merges into an L2 partial"));
    StreamerCommand relu{{0, ta, 0, 4}, {1, tb, 0, 2}, 16, true, true, StreamerCommand::Result{2, tc, {{}, true}}};
    CHECK_THROWS_WITH(Combiner("cmb", d, Combiner::Config{4, 4, 64, true}, {relu}), ContainsSubstring("int32 epilogue"));
    CHECK_NOTHROW(Combiner("cmb", d, Combiner::Config{4, 4, 64, false}, {merge}));
}

namespace {
// A Streamer program of result tiles of the given shapes, as receiver_refusal reads it (no operands needed).
StreamerProgram shaped(const std::vector<Shape>& shapes) {
    StreamerProgram cmds;
    for (std::uint32_t n = 0; n < shapes.size(); ++n)
        cmds.push_back({{0, tile(MatrixID::A, 0), 0, shapes[n].h}, {1, tile(MatrixID::B, 0), 0, shapes[n].w}, shapes[n].k, true, true,
                        StreamerCommand::Result{2 + n, tile(MatrixID::C, n), {}}});
    return cmds;
}
}  // namespace

TEST_CASE("The receiver's depth, checked before anything runs (#891): equal and ragged tiles pass, a tall tile "
          "with short ones behind it is refused", "[cycle][combiner]") {
    // A 16 x 16 array's programs: equal tiles, a ragged edge in M, N and both, a short K, all accepted.
    const Shape t16{16, 16, 16};
    CHECK(receiver_refusal(shaped(std::vector<Shape>(8, t16))).empty());
    CHECK(receiver_refusal(shaped({t16, {16, 4, 16}, {4, 16, 16}, {4, 4, 16}, t16, {16, 4, 16}, {4, 16, 16}, {4, 4, 16}})).empty());
    CHECK(receiver_refusal(shaped({{16, 16, 4}, {16, 4, 4}, {4, 16, 4}, {4, 4, 4}, {16, 16, 4}})).empty());
    CHECK(receiver_refusal(shaped({t16, {1, 16, 16}, t16, {16, 1, 16}, {1, 1, 16}})).empty());
    // A tall tile, then single-element tiles: two behind it pass (three tiles a phase at most), three are refused,
    // naming the four.
    std::vector<Shape> s{t16};
    s.insert(s.end(), 2, Shape{1, 1, 1});
    CHECK(receiver_refusal(shaped(s)).empty());
    s.push_back(Shape{1, 1, 1});
    const std::string why = receiver_refusal(shaped(s));
    CHECK_THAT(why, ContainsSubstring("commands 0, 1, 2 and 3"));
    CHECK_THAT(why, ContainsSubstring("16 x 16, K = 16"));
    // A vector result holds the array tiles behind it until it is written, which the bound counts. Its interval
    // covers its rows, so it holds them a clock or two: a 16-row vector result with seven 1 x 1 tiles behind it
    // cannot put four tiles in a phase (CodeRabbit's local review asked).
    StreamerProgram v;
    StreamerCommand sum{{0, tile(MatrixID::A, 1), 0, 16}, {}, 1, true, true, StreamerCommand::Result{9, tile(MatrixID::C, 9), {}}};
    sum.vector = StreamerCommand::Vector{StreamerCommand::Vector::Op::Sum, false};
    v.push_back(sum);
    for (std::uint32_t n = 0; n < 7; ++n) v.push_back(shaped({{1, 1, 1}}).front());
    CHECK(receiver_refusal(v).empty());
    // But a vector result is written only after the tiles before it: behind an 8 x 1, K = 8 tile, a one-row vector
    // holds the four 1 x 1 tiles after it until the tall tile's rows are out, and they can fill a phase.
    StreamerProgram w = shaped({{8, 1, 8}});
    StreamerCommand one = sum;
    one.a.lanes = 1;
    w.push_back(one);
    for (std::uint32_t n = 0; n < 4; ++n) w.push_back(shaped({{1, 1, 1}}).front());
    CHECK_THAT(receiver_refusal(w), ContainsSubstring("commands 2, 3, 4 and 5"));
    // One write port for both phases: an 8 x 8 tile and a 5 x 1 reduction (K = 15 then K = 1) still being written
    // hold the 1 x 1 tiles behind them, which then fill a phase (CodeRabbit on #899).
    StreamerProgram x = shaped({{8, 8, 8}});
    StreamerProgram five = shaped({{5, 1, 15}, {5, 1, 1}});
    five[0].last = false;
    five[0].result.reset();
    five[1].first = false;
    x.insert(x.end(), five.begin(), five.end());
    for (std::uint32_t n = 0; n < 5; ++n) x.push_back(shaped({{1, 1, 1}}).front());
    CHECK_FALSE(receiver_refusal(x).empty());
}

TEST_CASE("The receiver's depth check is sound (#891): every sequence that opens a fourth tile of a phase is refused",
          "[cycle][combiner]") {
    // Random sequences of tile shapes on an 8 x 8 array, run through the receiver itself: a run that faults on a fourth
    // tile must be one the check refused. (Refusing more is allowed: the check is a bound.) Half the sequences are a
    // tall tile and small ones behind it, which is what fills a phase; the rest are any shapes.
    std::uint64_t seed = 12345;
    const auto next = [&](std::uint32_t n) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>((seed >> 33) % n);
    };
    const std::uint32_t dims[] = {1, 2, 4, 8};
    std::uint32_t faulted = 0, refused = 0;
    // KPU_TRIALS widens the sweep by hand (1200 were run when the check was written: 29 needed a fourth tile).
    std::uint32_t kTrials = 120;
    if (const char* env = std::getenv("KPU_TRIALS")) {
        char* end = nullptr;
        const long v = std::strtol(env, &end, 10);
        REQUIRE((end != env && *end == '\0' && v > 0 && v <= 100000));   // a whole count, 1..100000
        kTrials = static_cast<std::uint32_t>(v);
    }
    for (std::uint32_t trial = 0; trial < kTrials; ++trial) {
        std::vector<Shape> s;
        const bool tall = trial % 2 == 0;
        const std::uint32_t len = tall ? 8 + next(14) : 3 + next(10);
        for (std::uint32_t i = 0; i < len; ++i)
            s.push_back(tall ? Shape{dims[next(2)], dims[next(2)], dims[next(2)]} : Shape{dims[next(4)], dims[next(4)], dims[next(4)]});
        if (tall) s.front() = Shape{8, 8, 8};
        const bool refuse = !receiver_refusal(shaped(s)).empty();
        refused += refuse;
        Seq q = seq(s);
        bool third = false, idle = false;
        std::string other;
        try {
            idle = q.r->sim.run_until_idle(kLimit);
        } catch (const std::exception& e) {
            third = std::string(e.what()).find("opens tile 4") != std::string::npos;
            if (!third) other = e.what();
        }
        // Every trial reaches one of the two outcomes under test: it finishes, or it opens a fourth tile.
        INFO("trial " << trial << " ended with: " << (other.empty() ? "not idle" : other));
        CHECK((idle || third));
        faulted += third;
        CAPTURE(trial, len);
        if (third && !refuse) {
            std::string d;
            for (std::size_t i = 0; i < s.size(); ++i) {
                d += std::to_string(s[i].h) + "x" + std::to_string(s[i].w) + "k" + std::to_string(s[i].k) + " fired " +
                     std::to_string(q.r->st.records()[i].accepted) + " p" + std::to_string(q.r->st.records()[i].phase);
                const auto& cr = q.r->combiner.records()[i];
                d += " rows";
                for (auto c : cr.rows) d += " " + std::to_string(c);
                d += "\n";
            }
            WARN(d);
        }
        if (third) CHECK(refuse);
    }
    CHECK(faulted > 0);   // not vacuous: some sequences do need a fourth tile
    WARN("receiver depth sweep: " << faulted << " of " << kTrials << " opened a fourth tile, " << refused << " refused");
}


TEST_CASE("The L2's write rate, checked before anything runs (#1018): back-to-back 64 x 64 int32 tiles outrun 4 banks",
          "[cycle][combiner]") {
    // The int8 64 x 64 decks: FIFOs of 64, 64-byte L2 rows (a result row is 4 of them), a crossing of 16, 4 banks of one
    // write port at 250 MHz under a 1 GHz array, and 256-row slots: the L2 takes a result row every 4 clocks, and a
    // tile's rows come every 2.
    const ResultDrain deck{64, 64, 16, 4, 1, 256, 0.25};
    const Shape k64{64, 64, 64}, k256{64, 64, 256};
    CHECK(receiver_drain_refusal(shaped({k64}), deck).empty());                     // one tile: its column waits, and fits
    const std::string why = receiver_drain_refusal(shaped({k64, k64, k64, k64}), deck);   // a tile every 64 clocks
    CHECK_THAT(why, ContainsSubstring("north FIFO, which holds 64"));
    CHECK_THAT(why, ContainsSubstring("a result row is 4 L2 rows, and the L2 takes 4 rows an L2 clock, 1 a clock"));
    CHECK(receiver_drain_refusal(shaped({k256, k256, k256, k256}), deck).empty());  // a tile every 256: the L2 keeps up
    // The L2 that would take them: 16 banks, a result row a clock.
    CHECK(receiver_drain_refusal(shaped({k64, k64, k64, k64}), ResultDrain{64, 64, 16, 16, 1, 256, 0.25}).empty());
    // An L2 at 0.29 of the array's clock: an edge every 3.45 clocks, 1.16 rows a clock, which the replay takes as every 4,
    // never as every 3 (CodeRabbit on #1020): tiles every 200 clocks need 1.28 rows a clock, so they outrun the machine's
    // L2, and a replay at 1.33 would let them pass.
    const Shape k200{64, 64, 200};
    CHECK_FALSE(receiver_drain_refusal(shaped({k200, k200, k200, k200}), ResultDrain{64, 64, 16, 4, 1, 256, 0.29}).empty());
    // No drain stated: nothing to bound.
    CHECK(receiver_drain_refusal(shaped({k64, k64, k64, k64}), ResultDrain{}).empty());
}

TEST_CASE("The drain check is sound (#1018): every sequence whose results overflow a north FIFO is refused",
          "[cycle][combiner]") {
    // Random sequences on an 8 x 8 array whose L2 takes its rows slower than they come (1 or 2 banks at 250 MHz: a
    // quarter or a half of a row a clock, against a row every 2), run through the receiver itself: a run that
    // overflows a north FIFO must be one the check refused. Refusing more is allowed, as the check is on the fastest
    // schedule; the count of those is reported.
    std::uint64_t seed = 1018;
    const auto next = [&](std::uint32_t n) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>((seed >> 33) % n);
    };
    const std::uint32_t dims[] = {1, 2, 4, 8};
    const std::size_t links[] = {1, 2, 4, 16};
    std::uint32_t kTrials = 120;
    if (const char* env = std::getenv("KPU_TRIALS")) {
        char* end = nullptr;
        const long v = std::strtol(env, &end, 10);
        REQUIRE((end != env && *end == '\0' && v > 0 && v <= 100000));   // a whole count, 1..100000
        kTrials = static_cast<std::uint32_t>(v);
    }
    std::uint32_t overflowed = 0, refused = 0, ran_refused = 0, late_reads = 0;
    for (std::uint32_t trial = 0; trial < kTrials; ++trial) {
        std::vector<Shape> s;
        const std::uint32_t len = 2 + next(8);
        for (std::uint32_t i = 0; i < len; ++i) s.push_back(Shape{dims[1 + next(3)], dims[1 + next(3)], dims[next(4)]});
        const SeqL2 l2{1 + next(2), 160, 512, links[next(4)]};
        const ResultDrain drain{8, 32, l2.result_link, l2.banks, 1, 16, 0.25};   // seq()'s L2: 16-row slots
        Seq q = seq(s, -1, l2);
        // At the rig Streamer's own clocks (Streamer::timing), as run_distributed replays a node's.
        const bool refuse = !receiver_drain_refusal(q.cmds, drain, {}, Streamer::timings(q.cmds, q.r->st.config())).empty();
        refused += refuse;
        bool overflow = false, idle = false;
        std::string other;
        try {
            idle = q.r->sim.run_until_idle(kLimit);
        } catch (const std::exception& e) {
            overflow = std::string(e.what()).find("north FIFO overflows") != std::string::npos;
            if (!overflow) other = e.what();
        }
        std::string d;
        for (const Shape& x : s) d += std::to_string(x.h) + "x" + std::to_string(x.w) + "k" + std::to_string(x.k) + " ";
        INFO("trial " << trial << " (" << d << "banks " << l2.banks << ", crossing " << l2.result_link
                      << ") ended with: " << (other.empty() ? "not idle" : other));
        // Every trial finishes, overflows, opens a fourth tile of a phase (receiver_refusal's, #891), or (a 1-bank L2 busy
        // with the rows) has a Streamer read miss the rig's read delay, which says nothing of the drain.
        const bool late_read = other.find("(the read delay)") != std::string::npos;
        late_reads += late_read;
        CHECK((idle || overflow || late_read || other.find("opens tile 4") != std::string::npos));
        overflowed += overflow;
        ran_refused += idle && refuse;
        if (overflow) CHECK(refuse);
    }
    CHECK(overflowed > 0);   // not vacuous: some sequences do outrun the L2
    WARN("drain sweep: " << overflowed << " of " << kTrials << " overflowed a north FIFO, " << refused << " refused, "
                         << ran_refused << " of them ran, " << late_reads << " missed a read delay");
}
