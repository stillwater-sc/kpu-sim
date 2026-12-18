// ============================================================================
// tests/cycle/test_cycle_panel_unit.cpp
// The panel unit (docs/plans/lu-at-lca.md §3.4, step 5b) in the single-tile rig: L3 -> BlockMover -> L2 ->
// panel unit -> L2 -> BlockMover -> L3. Its getrf, trtri_l and trtri_u equal L-B's kernels (tile_kernels.hpp,
// step 5a) bit for bit; its clocks come from its micro-ops; and with it reading and writing the L2, a
// Streamer at its read delay never faults.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>

#include "compute_rig.hpp"

#include <sw/kpu/cycle/compute/panel_unit.hpp>
#include <sw/kpu/program/tile_kernels.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

using namespace sw::kpu::cycle;
using namespace sw::kpu::cycle::test;
namespace prog = sw::kpu::program;
using sw::kpu::isa::MatrixID;

namespace {

constexpr Picoseconds kLimit = 1'000'000'000;   // 1 ms
constexpr std::uint64_t kA = 0x10000, kLU = 0x20000, kP = 0x30000, kLi = 0x40000, kUi = 0x50000;

TileID tile(MatrixID m, std::uint32_t n) { return TileID{m, n, 0, 0}; }
const TileID tA = tile(MatrixID::A, 0), tLU = tile(MatrixID::C, 0), tP = tile(MatrixID::C, 1),
             tLi = tile(MatrixID::C, 2), tUi = tile(MatrixID::C, 3);

ComputeRig::Options options(const PanelProgram& panel) {
    ComputeRig::Options o;
    o.l2 = L2::Config{6, 16, 4, 64, 4, 2, 1};   // 64-byte rows: 16 fp32 a row
    o.bus_bytes = 64;
    o.panel = panel;
    return o;
}

std::vector<float> random_tile(std::uint32_t n, std::uint32_t seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> v(std::size_t(n) * n);
    for (float& x : v) x = u(g);
    return v;
}

std::vector<std::uint8_t> bytes(const std::vector<float>& v) {
    std::vector<std::uint8_t> b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}
std::vector<float> floats(const std::vector<std::uint8_t>& b) {
    std::vector<float> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), v.size() * 4);
    return v;
}
std::vector<std::int32_t> ints(const std::vector<std::uint8_t>& b) {
    std::vector<std::int32_t> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), v.size() * 4);
    return v;
}
// Every element the same bits, or both NaN: a NaN's payload and sign are the host's choice (x86 propagates the
// NaN of whichever operand the compiler's FMA form puts first), so two builds of one expression can differ there.
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], 4) != 0 && !(std::isnan(a[i]) && std::isnan(b[i]))) return false;
    return true;
}

// L-B's getrf on an n x n tile: the factors, and the pivot tile (entry d: the row swapped with row d).
std::pair<std::vector<float>, std::vector<std::int32_t>> lb_getrf(const std::vector<float>& a, std::uint32_t n) {
    prog::TileProgram k("getrf");
    prog::TensorOperand o("z", n, n, n, n);
    o.values = a;
    k.add_operand(o);
    prog::TileOp op;
    op.kind = prog::TileOpKind::LuDiagFactor;
    op.outputs = {prog::TileCoord{"z", 0, 0}};
    op.pivot_slot = 0;
    prog::TileKernelState st;
    prog::apply(k, op, st);
    std::vector<std::int32_t> piv(n);
    for (std::uint32_t d = 0; d < n; ++d) piv[d] = std::int32_t(d);
    for (const auto& [r, with] : st.pivots[0]) piv[r] = std::int32_t(with);
    return {k.operand("z").values, piv};
}

// getrf alone: A in slot 0, the factors to slot 1 and the pivot to slot 2, both written back to L3.
L2Program getrf_program(std::uint32_t n) {
    return {l2_move_dense(0, tA, kA, n, n, 4, false), l2_panel_feed(0, tA, n),        l2_panel_result(1, tLU, n),
            l2_panel_result(2, tP, n),                l2_release(0, tA),              l2_writeback_dense(1, tLU, kLU, n, n, 4),
            l2_writeback_dense(2, tP, kP, n, 1, 4),   l2_release(1, tLU),             l2_release(2, tP)};
}
PanelProgram getrf_commands(std::uint32_t n) {
    return {PanelCommand{PanelCommand::Op::Getrf, n, {0, tA}, {1, tLU}, PanelCommand::Tile{2, tP}}};
}

struct Getrf {
    std::vector<float> lu;
    std::vector<std::int32_t> piv;
    PanelUnit::Record rec;
};
Getrf run_getrf(const std::vector<float>& a, std::uint32_t n, std::uint32_t div_latency = 12) {
    ComputeRig::Options o = options(getrf_commands(n));
    o.panel_div_latency = div_latency;
    ComputeRig r(getrf_program(n), {}, o);
    r.l3.load(kA, bytes(a));
    const bool done = r.sim.run_until_idle(kLimit);
    if (!done) UNSCOPED_INFO(r.sim.dump());
    REQUIRE(done);
    REQUIRE(r.parts.panel);
    REQUIRE(r.parts.panel->records().size() == 1);
    return {floats(r.l3.peek(kLU, std::size_t(n) * n * 4)), ints(r.l3.peek(kP, std::size_t(n) * 4)),
            r.parts.panel->records()[0]};
}

}  // namespace

TEST_CASE("The panel unit's getrf equals L-B's, factors and pivot, bit for bit", "[cycle][panel]") {
    constexpr std::uint32_t n = 16;
    for (std::uint32_t seed = 1; seed <= 4; ++seed) {
        CAPTURE(seed);
        const std::vector<float> a = random_tile(n, seed);
        const auto [lu, piv] = lb_getrf(a, n);
        const Getrf got = run_getrf(a, n);
        CHECK(same_bits(got.lu, lu));
        CHECK(got.piv == piv);
    }
}

TEST_CASE("The panel unit's pivot search is L-B's scan: ties, NaNs, a zero column", "[cycle][panel]") {
    constexpr std::uint32_t n = 16;
    std::vector<float> a = random_tile(n, 7);
    for (std::uint32_t r = 0; r < n; ++r) a[std::size_t(r) * n] *= 0.25f;   // column 0 under 0.25
    SECTION("a tie takes the lower row") {
        a[std::size_t(3) * n] = -2.0f;
        a[std::size_t(9) * n] = 2.0f;
    }
    SECTION("a NaN below the diagonal loses to every number") {
        a[std::size_t(1) * n] = 1.0f;
        a[std::size_t(2) * n] = std::numeric_limits<float>::quiet_NaN();
        a[std::size_t(3) * n] = 5.0f;   // a tree whose comparator lets the NaN win its pair picks row 1
    }
    SECTION("a NaN in the diagonal row is kept") {
        a[0] = std::numeric_limits<float>::quiet_NaN();
        a[std::size_t(5) * n] = 9.0f;
    }
    SECTION("a zero column skips its divide and update") {
        for (std::uint32_t r = 0; r < n; ++r) a[std::size_t(r) * n + 4] = 0.0f;
    }
    const auto [lu, piv] = lb_getrf(a, n);
    const Getrf got = run_getrf(a, n);
    CHECK(got.piv == piv);
    CHECK(same_bits(got.lu, lu));
}

TEST_CASE("A tile smaller than the unit's lanes factors the same way", "[cycle][panel]") {
    constexpr std::uint32_t n = 8;
    const std::vector<float> a = random_tile(n, 3);
    const auto [lu, piv] = lb_getrf(a, n);
    const Getrf got = run_getrf(a, n);
    CHECK(same_bits(got.lu, lu));
    CHECK(got.piv == piv);
}

TEST_CASE("getrf, then trtri_l and trtri_u, each reading its operand from L2, equal L-B's kernels",
          "[cycle][panel]") {
    constexpr std::uint32_t n = 16;
    std::vector<float> a = random_tile(n, 5);
    for (std::uint32_t d = 0; d < n; ++d) a[std::size_t(d) * n + d] += 4.0f;   // a well-conditioned U
    // LU is read three times: by trtri_l, by trtri_u, and by its drain.
    const L2Program p{l2_move_dense(0, tA, kA, n, n, 4, false), l2_panel_feed(0, tA, n), l2_panel_result(1, tLU, n),
                      l2_panel_result(2, tP, n),  l2_release(0, tA),
                      l2_panel_feed(1, tLU, n),   l2_panel_result(3, tLi, n),
                      l2_panel_feed(1, tLU, n),   l2_panel_result(4, tUi, n),
                      l2_writeback_dense(1, tLU, kLU, n, n, 4), l2_writeback_dense(2, tP, kP, n, 1, 4),
                      l2_writeback_dense(3, tLi, kLi, n, n, 4), l2_writeback_dense(4, tUi, kUi, n, n, 4),
                      l2_release(1, tLU), l2_release(2, tP), l2_release(3, tLi), l2_release(4, tUi)};
    const PanelProgram cmds{PanelCommand{PanelCommand::Op::Getrf, n, {0, tA}, {1, tLU}, PanelCommand::Tile{2, tP}},
                            PanelCommand{PanelCommand::Op::TrtriL, n, {1, tLU}, {3, tLi}, std::nullopt},
                            PanelCommand{PanelCommand::Op::TrtriU, n, {1, tLU}, {4, tUi}, std::nullopt}};
    ComputeRig r(p, {}, options(cmds));
    r.l3.load(kA, bytes(a));
    REQUIRE(r.sim.run_until_idle(kLimit));

    const auto [lu, piv] = lb_getrf(a, n);
    CHECK(same_bits(floats(r.l3.peek(kLU, n * n * 4)), lu));
    CHECK(ints(r.l3.peek(kP, n * 4)) == piv);
    CHECK(same_bits(floats(r.l3.peek(kLi, n * n * 4)), prog::trtri_lower(lu, n)));
    CHECK(same_bits(floats(r.l3.peek(kUi, n * n * 4)), prog::trtri_upper(lu, n)));

    // One command at a time, each loading, computing and storing in turn; every slot free at the end.
    const auto& rec = r.parts.panel->records();
    REQUIRE(rec.size() == 3);
    for (std::size_t i = 0; i < rec.size(); ++i) {
        CAPTURE(i);
        REQUIRE((rec[i].loaded && rec[i].computed && rec[i].stored));
        CHECK(rec[i].fired < *rec[i].loaded);
        CHECK(*rec[i].loaded < *rec[i].computed);
        CHECK(*rec[i].computed <= *rec[i].stored);
        if (i > 0) CHECK(rec[i].fired > *rec[i - 1].stored);
    }
    CHECK(rec[1].micro_ops == n * (n - 1) / 2);       // trtri_l: one FMA a (row, earlier row)
    CHECK(rec[2].micro_ops == n * (n - 1) / 2 + n);   // trtri_u: the same, and a divide a row
    for (std::uint32_t s = 0; s < 5; ++s) CHECK(r.l2.state(s) == L2::State::Free);
    // The clocks, against §3.4's estimates (getrf about 440, trtri_l about 140, trtri_u about 280).
    for (std::size_t i = 0; i < rec.size(); ++i)
        UNSCOPED_INFO(to_string(cmds[i].op) << ": compute " << (*rec[i].computed - *rec[i].loaded) << " clocks, load "
                                            << (*rec[i].loaded - rec[i].fired) << ", store "
                                            << (*rec[i].stored - *rec[i].computed));
    CHECK(true);
}

TEST_CASE("The panel unit's clocks are its datapath's: a slower divider delays each column's chain",
          "[cycle][panel]") {
    constexpr std::uint32_t n = 16;
    const std::vector<float> a = random_tile(n, 9);
    const Getrf fast = run_getrf(a, n, 12), slow = run_getrf(a, n, 24);
    const Cycle c_fast = *fast.rec.computed - *fast.rec.loaded, c_slow = *slow.rec.computed - *slow.rec.loaded;
    // Each column's divide is on the chain (its updates wait for its multipliers, the next search for its
    // updates), except the last column's, which divides no row.
    CHECK(c_slow - c_fast == 12 * (n - 1));
    CHECK(same_bits(fast.lu, slow.lu));
    // getrf's micro-ops: a search a column, its swaps, a divide and n - 1 - d updates a nonzero column.
    std::uint64_t swaps = 0;
    for (std::uint32_t d = 0; d < n; ++d) swaps += fast.piv[d] != std::int32_t(d);
    CHECK(fast.rec.micro_ops == n + swaps + n + n * (n - 1) / 2);
}

TEST_CASE("With the panel unit on the L2's ports, a Streamer at its read delay never faults", "[cycle][panel]") {
    // A getrf, and an int8 GEMM chain of five commands streamed while it loads, computes and stores: A in slot 3,
    // B in slot 4, C into slot 5. The Streamer's reads come first at the L2, so its rows are back by its read
    // delay, and the panel unit's reads and writes wait.
    constexpr std::uint32_t n = 16;
    const TileID ga = tile(MatrixID::A, 1), gb = tile(MatrixID::B, 0), gc = tile(MatrixID::C, 9);
    const std::uint32_t v = vector_rows(4, 16, 4);   // A's and B's 4 lanes of 4 vectors, one an L2 row: 16 rows
    L2Program p{l2_move_dense(0, tA, kA, n, n, 4, false), l2_move(3, ga, 0x60000, 64, v), l2_move(4, gb, 0x70000, 64, v),
                l2_panel_feed(0, tA, n), l2_panel_result(1, tLU, n), l2_panel_result(2, tP, n), l2_release(0, tA)};
    StreamerProgram cmds;
    for (int k = 0; k < 4; ++k) {
        p.push_back(l2_feed(3, ga, v));
        p.push_back(l2_feed(4, gb, v));
        cmds.push_back(StreamerCommand{{3, ga, 0, 4}, {4, gb, 0, 4}, 16, k == 0, false, std::nullopt});
    }
    p.push_back(l2_feed(3, ga, v));
    p.push_back(l2_feed(4, gb, v));
    cmds.push_back(StreamerCommand{{3, ga, 0, 4}, {4, gb, 0, 4}, 16, false, true, StreamerCommand::Result{5, gc, {}}});
    p.push_back(l2_result(5, gc, 4));
    for (const L2Action& a : {l2_release(3, ga), l2_release(4, gb), l2_writeback_dense(1, tLU, kLU, n, n, 4),
                              l2_writeback_dense(2, tP, kP, n, 1, 4), l2_writeback(5, gc, 0x80000, 64, 4),
                              l2_release(1, tLU), l2_release(2, tP), l2_release(5, gc)})
        p.push_back(a);
    // One reduction chain of five commands over the same A and B: C = 5 (A B), written by the last.
    std::vector<std::vector<std::uint8_t>> ab(4, std::vector<std::uint8_t>(16)), bb = ab;   // the lanes
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 16; ++k) {
            ab[std::size_t(i)][std::size_t(k)] = std::uint8_t(std::int8_t((i + k) % 7 - 3));
            bb[std::size_t(i)][std::size_t(k)] = std::uint8_t(std::int8_t((i * 3 + k) % 5 - 2));
        }
    const std::vector<float> a = random_tile(n, 11);
    ComputeRig r(p, cmds, options(getrf_commands(n)));
    r.l3.load(kA, bytes(a));
    load_vectors(r.l3, 0x60000, ab, 4, 64);
    load_vectors(r.l3, 0x70000, bb, 4, 64);
    REQUIRE(r.sim.run_until_idle(kLimit));   // an L1Fault, had a Streamer row come back late, would throw

    const auto [lu, piv] = lb_getrf(a, n);
    CHECK(same_bits(floats(r.l3.peek(kLU, n * n * 4)), lu));
    CHECK(ints(r.l3.peek(kP, n * 4)) == piv);
    // C = 5 (A B), int32.
    const std::vector<std::int32_t> c = ints(r.l3.peek(0x80000, 4 * 64));
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            std::int32_t s = 0;
            for (int k = 0; k < 16; ++k)
                s += std::int32_t(std::int8_t(ab[std::size_t(i)][std::size_t(k)])) * std::int8_t(bb[std::size_t(j)][std::size_t(k)]);
            CHECK(c[std::size_t(i) * 16 + j] == 5 * s);
        }
    // The two units ran at once: the getrf's load and compute overlap the Streamer's commands.
    const auto& pr = r.parts.panel->records()[0];
    const auto& sr = r.st.records();
    REQUIRE(!sr.empty());
    CHECK(pr.fired < *sr.back().completed);
    CHECK(*pr.stored > sr.front().accepted);
}

TEST_CASE("The panel unit refuses what it cannot run", "[cycle][panel]") {
    const L2Program p = getrf_program(16);
    const auto refuses = [&](PanelCommand c) {
        ComputeRig::Options o = options({c});
        o.panel_lanes = 16;
        CHECK_THROWS_AS(ComputeRig(p, {}, o), std::invalid_argument);
    };
    refuses(PanelCommand{PanelCommand::Op::Getrf, 32, {0, tA}, {1, tLU}, PanelCommand::Tile{2, tP}});   // past its lanes
    refuses(PanelCommand{PanelCommand::Op::Getrf, 16, {0, tA}, {1, tLU}, std::nullopt});               // no pivot
    refuses(PanelCommand{PanelCommand::Op::TrtriL, 16, {0, tA}, {1, tLU}, PanelCommand::Tile{2, tP}});  // a pivot
    refuses(PanelCommand{PanelCommand::Op::Getrf, 16, {0, tA}, {0, tLU}, PanelCommand::Tile{2, tP}});   // one slot
    // A row too narrow for the tile's.
    ComputeRig::Options o = options(getrf_commands(16));
    o.l2.row_bytes = 32;
    CHECK_THROWS_AS(ComputeRig(getrf_program(8), {}, o), std::invalid_argument);
}

TEST_CASE("The L2 program names the panel unit only on a Feed or a fresh Result", "[cycle][panel]") {
    L2Action move = l2_move_dense(0, tA, kA, 16, 16, 4, false);
    move.unit = L2Action::Unit::Panel;
    CHECK_THROWS_AS(validate_l2_program({move}, 2, 16, 64, "t"), std::invalid_argument);
    L2Action merge = l2_merge(0, tA, 16);
    merge.unit = L2Action::Unit::Panel;
    CHECK_THROWS_AS(validate_l2_program({l2_move_dense(0, tA, kA, 16, 16, 4, false), merge}, 2, 16, 64, "t"),
                    std::invalid_argument);
}

TEST_CASE("check_feeds checks the panel unit's queue: its Feeds, its Results, and that it can finish",
          "[cycle][panel]") {
    const L2Program p = getrf_program(16);
    CHECK_NOTHROW(check_feeds({}, getrf_commands(16), p));
    // The commands read a tile the program's panel Feeds do not.
    PanelProgram other = getrf_commands(16);
    other[0].in.tile = tile(MatrixID::A, 5);
    CHECK_THROWS_AS(check_feeds({}, other, p), std::invalid_argument);
    // Without the panel unit's commands, its Feed and Results are unmatched.
    CHECK_THROWS_AS(check_feeds({}, PanelProgram{}, p), std::invalid_argument);
    // A Streamer Feed is not a panel Feed.
    L2Program streamer_feed = p;
    streamer_feed[1].unit = L2Action::Unit::Streamer;
    CHECK_THROWS_AS(check_feeds({}, getrf_commands(16), streamer_feed), std::invalid_argument);
    // A deadlock: the getrf waits for slot 1's credit, whose Release the L2 runs after slot 0's, which waits for
    // the getrf's read of slot 0.
    const TileID tz = tile(MatrixID::B, 7);
    const L2Program stuck{l2_move_dense(0, tA, kA, 16, 16, 4, false), l2_move_dense(1, tz, kLU, 16, 16, 4, false),
                          l2_panel_feed(0, tA, 16),  l2_release(0, tA), l2_release(1, tz),
                          l2_panel_result(1, tLU, 16), l2_panel_result(2, tP, 16)};
    CHECK_NOTHROW(validate_l2_program(stuck, 6, 16, 64, "t"));
    try {
        check_feeds({}, getrf_commands(16), stuck);
        FAIL("a deadlocked schedule passed");
    } catch (const std::invalid_argument& e) {
        CHECK(std::string(e.what()).find("the panel unit at command 0") != std::string::npos);
    }
}
