// ============================================================================
// tests/cycle/test_cycle_streamer.cpp
// The Streamer and the L1 lane buffers on the cycle core, step 2b (#543;
// docs/plans/cycle-based-kpu-prototype.md §5.1, §7; docs/plans/systolic-tile-at-lca.md §3.2-3.3).
//
// The operands go L3 -> L2 by the BlockMover (step 2a), and the Streamer's commands read them, one A
// vector and one B vector a clock, into the L1 lane buffers, which stream them to a stand-in for the array.
// The rig's array is 4 x 4, so a lane is 4 elements deep, and a command of 16 elements a lane is a sequence of
// 4 tiles, streamed as 4 vectors a lane, one a tile (docs/plans/block-algebra-programs.md §3.1).
// Every clock the lanes check their credit is conserved (it is held exactly when left <= 1), the L2
// its banks' ports and slot states, and the rig that the BlockMover holds no live slot's credit.
// Every clock below is measured from the run, never computed by the component from a formula: the
// reads, the loads, `completed`, the stream's skew, the commands' spacing.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "streamer_rig.hpp"

#include <sw/kpu/cycle/compute/l1_lanes.hpp>
#include <sw/kpu/cycle/compute/l2_program.hpp>
#include <sw/kpu/cycle/compute/streamer.hpp>
#include <sw/kpu/cycle/simulator.hpp>

#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace sw::kpu::cycle;
using namespace sw::kpu::cycle::test;
using Catch::Matchers::ContainsSubstring;
using sw::kpu::isa::MatrixID;

namespace {

constexpr Picoseconds kLimit = 1'000'000'000;   // 1 ms
constexpr std::uint64_t kA = 0x10000;           // where A's rows are in L3
constexpr std::uint64_t kB = 0x20000;           // B's, one row per column (pre-arranged)
constexpr std::uint32_t kRow = 16;              // the L2's row: 16 int8 elements

const TileID kTileA{MatrixID::A, 0, 0, 0};
const TileID kTileB{MatrixID::B, 0, 0, 0};

// Element k of L3 row r of the operand: distinct per operand, row and element.
std::uint8_t element(char side, std::uint32_t r, std::uint32_t k) {
    return static_cast<std::uint8_t>((side == 'A' ? 1 : 101) + r * 7 + k * 3);
}

// A reduction chain of `blocks` commands on an h x w tile, K elements a lane. One vector an L2 row (step 1b):
// lane m's vector v of command n is row n·span + v·4 + m of its operand's slot, span the command's rows (the
// rig's lanes are 4 deep).
struct Chain {
    std::uint32_t h = 4, w = 4, k = 16, blocks = 1;
};
constexpr std::uint32_t kDepth = 4;
std::uint32_t span(const Chain& c, char side) {
    return static_cast<std::uint32_t>(L2Action::dense_l2_rows(side == 'A' ? c.h : c.w, c.k, kDepth));
}

L2Program l2_program(const Chain& c) {
    L2Program p{l2_move(0, kTileA, kA, kRow, c.blocks * span(c, 'A')), l2_move(1, kTileB, kB, kRow, c.blocks * span(c, 'B'))};
    for (std::uint32_t n = 0; n < c.blocks; ++n) {
        p.push_back(l2_feed(0, kTileA, span(c, 'A')));
        p.push_back(l2_feed(1, kTileB, span(c, 'B')));
    }
    p.push_back(l2_release(0, kTileA));
    p.push_back(l2_release(1, kTileB));
    return p;
}

StreamerProgram commands(const Chain& c) {
    StreamerProgram p;
    for (std::uint32_t n = 0; n < c.blocks; ++n)
        p.push_back({{0, kTileA, n * span(c, 'A'), c.h}, {1, kTileB, n * span(c, 'B'), c.w}, c.k, n == 0, n + 1 == c.blocks,
                     std::nullopt});
    return p;
}

// L3 holds each operand's L2 rows as the BlockMover would write them: command n's lane m, element k, the
// operand's element (n·lanes + m, k), in row n·span + (k / 4)·4 + m at k mod 4; rows no lane fills are zero.
void load(StreamerRig& r, const Chain& c) {
    for (const char side : {'A', 'B'}) {
        const std::uint32_t lanes = side == 'A' ? c.h : c.w, rows = c.blocks * span(c, side);
        std::vector<std::vector<std::uint8_t>> l2(rows, std::vector<std::uint8_t>(kRow, 0));
        for (std::uint32_t n = 0; n < c.blocks; ++n)
            for (std::uint32_t m = 0; m < lanes; ++m)
                for (std::uint32_t k = 0; k < c.k; ++k)
                    l2[n * span(c, side) + (k / kDepth) * kDepth + m][k % kDepth] = element(side, n * lanes + m, k);
        for (std::uint32_t row = 0; row < rows; ++row)
            r.l3.load((side == 'A' ? kA : kB) + std::uint64_t(row) * kRow, l2[row]);
    }
}

// Lane m of `side` streamed its blocks' elements, in order, one a clock with no gap, `first` on the
// chain's first element and `last` on its last. Returns the clock the sink took its first element.
Cycle check_lane(const StreamerRig& r, const Chain& c, char side, std::uint32_t m) {
    CAPTURE(side, m);
    const auto got = r.sink.lane(side, m);
    const std::uint32_t lanes = side == 'A' ? c.h : c.w;
    REQUIRE(got.size() == c.blocks * c.k);
    for (std::size_t i = 0; i < got.size(); ++i) {
        CAPTURE(i);
        const std::uint32_t n = static_cast<std::uint32_t>(i / c.k), k = static_cast<std::uint32_t>(i % c.k);
        CHECK(got[i].e.bits == element(side, n * lanes + m, k));
        CHECK(got[i].e.command == n);
        CHECK(got[i].e.k == k);
        CHECK(got[i].e.first == (i == 0));
        CHECK(got[i].e.last == (i + 1 == got.size()));
        if (i > 0) CHECK(got[i].at == got[i - 1].at + 1);
    }
    return got.front().at;
}

StreamerRig::Options options() { return StreamerRig::Options{}; }

}  // namespace

TEST_CASE("One command: one A vector and one B vector a clock, loaded D later, streamed with the array's skew",
          "[cycle][streamer][l1]") {
    const Chain c{4, 4, 16, 1};
    StreamerRig r(l2_program(c), commands(c), options());
    load(r, c);
    REQUIRE(r.sim.run_until_idle(kLimit));
    const Cycle D = r.st.config().read_delay;
    REQUIRE(r.st.records().size() == 1);
    const Cycle a = r.st.records()[0].accepted;

    // Lane m's vector v (A and B) is read at a + 1 + m + 4v: one of each per clock, never more, 16 clocks of
    // reads with 4 in flight a side.
    std::map<std::pair<Cycle, char>, int> per_clock;
    for (const auto& i : r.st.issues()) {
        CAPTURE(i.at, i.side, i.lane, i.v);
        CHECK(i.v < 4);
        CHECK(i.at == a + 1 + i.lane + 4 * i.v);
        ++per_clock[{i.at, i.side}];
    }
    CHECK(r.st.issues().size() == 32);
    for (const auto& [key, n] : per_clock) CHECK(n == 1);
    // No lane ever holds more than its depth, the array's side.
    CHECK(r.st.a_lanes().capacity() == 4);
    CHECK(r.st.b_lanes().capacity() == 4);
    for (std::uint32_t m = 0; m < 4; ++m) {
        CHECK(r.st.a_lanes().stats(m).loads == 4);
        CHECK(r.st.a_lanes().stats(m).seamless == 3);   // each vector after the first, as the one before it leaves
    }

    // `completed` is the clock the last vector loaded: the last read's (lane 3's vector 3), D later.
    REQUIRE(r.st.records()[0].completed);
    CHECK(*r.st.records()[0].completed == a + D + 16);
    CHECK(r.st.max_round_trip() <= D);

    // Lane m loads at a + 1 + D + m and streams from the next clock; the sink takes each element a
    // clock after it leaves. So lane m's stream starts m clocks after lane 0's: the skew.
    for (std::uint32_t m = 0; m < 4; ++m) {
        CHECK(check_lane(r, c, 'A', m) == a + 3 + D + m);
        CHECK(check_lane(r, c, 'B', m) == a + 3 + D + m);
    }
    // The operand slots were released, their credits are back at the BlockMover, and the Streamer
    // waited for its tiles (the tile-ready tokens) before it fired.
    CHECK(r.l2.state(0) == L2::State::Free);
    CHECK(r.l2.state(1) == L2::State::Free);
    CHECK(r.bm.holds(0));
    CHECK(r.bm.holds(1));
    CHECK(r.st.counts().stalls[static_cast<std::size_t>(Stall::NoData)] > 0);
    CHECK(r.st.counts().completions == 1);
}

TEST_CASE("The read clocks are the schedule's: a lane skew of 2 moves each lane's reads and deepens its vectors (#916)",
          "[cycle][streamer][l1][schedule]") {
    namespace sch = sw::kpu::schedule;
    // tau = (2, 2, 1) holding C on the rig's 4 x 4 array: lane skew 2 a side, element stride 1, so the lanes are
    // 4 x 2 / 1 = 8 elements deep, and lane m's vector v is read at m·2 + v·8. The PE array cannot run this map (its
    // links move one PE a clock; the deck check refuses it at L-CA, #915): this is the Streamer alone, into a sink.
    const sch::ScheduleDerivation s =
        sch::derive({{2, 2, 1}, {0, 0, 1}, "skew 2"}, sch::Rdg::matmul(), 4, 4, sch::Links::pe_array());
    REQUIRE(s.lane_depth('A') == 8);
    constexpr std::uint32_t D = 8, h = 4, k = 16;
    const std::uint32_t rows = static_cast<std::uint32_t>(L2Action::dense_l2_rows(h, k, D));   // (2 - 1)·8 + 4 = 12
    const L2Program program{l2_move(0, kTileA, kA, kRow, rows), l2_move(1, kTileB, kB, kRow, rows), l2_feed(0, kTileA, rows),
                            l2_feed(1, kTileB, rows), l2_release(0, kTileA), l2_release(1, kTileB)};
    const StreamerProgram cmds{{{0, kTileA, 0, h}, {1, kTileB, 0, h}, k, true, true, std::nullopt}};
    StreamerRig::Options o = options();
    o.schedule = s;
    StreamerRig r(program, cmds, o);
    // Lane m's vector v in row v·8 + m, element k at k mod 8 (one vector an L2 row, at the schedule's depth).
    for (const char side : {'A', 'B'}) {
        std::vector<std::vector<std::uint8_t>> l2(rows, std::vector<std::uint8_t>(kRow, 0));
        for (std::uint32_t m = 0; m < h; ++m)
            for (std::uint32_t e = 0; e < k; ++e) l2[(e / D) * D + m][e % D] = element(side, m, e);
        for (std::uint32_t row = 0; row < rows; ++row)
            r.l3.load((side == 'A' ? kA : kB) + std::uint64_t(row) * kRow, l2[row]);
    }
    REQUIRE(r.sim.run_until_idle(kLimit));
    REQUIRE(r.st.records().size() == 1);
    const Cycle a = r.st.records()[0].accepted;
    CHECK(r.st.a_lanes().capacity() == 8);
    CHECK(r.st.b_lanes().capacity() == 8);
    // The reads moved with the skew: lane m's vector v at a + 1 + 2m + 8v, never a + 1 + m + 4v (os's).
    for (const auto& i : r.st.issues()) {
        CAPTURE(i.side, i.lane, i.v);
        CHECK(i.at == a + 1 + 2 * i.lane + 8 * i.v);
        CHECK(i.at == a + 1 + s.read_clock(i.side, i.lane, i.v));
    }
    CHECK(r.st.issues().size() == 2 * h * 2);   // two vectors a lane, both sides
    // Each lane streams its 16 elements in order, one a clock with no gap (its second vector lands as the first
    // leaves), and lane m starts 2m clocks after lane 0: the skew.
    const Cycle Dr = r.st.config().read_delay;
    for (const char side : {'A', 'B'})
        for (std::uint32_t m = 0; m < h; ++m) {
            CAPTURE(side, m);
            const auto got = r.sink.lane(side, m);
            REQUIRE(got.size() == k);
            for (std::uint32_t e = 0; e < k; ++e) {
                CHECK(got[e].e.bits == element(side, m, e));
                if (e > 0) CHECK(got[e].at == got[e - 1].at + 1);
            }
            CHECK(got.front().at == a + 3 + Dr + 2 * m);
        }
}

TEST_CASE("A Streamer's schedule must hold C on its array and stream an element a clock (#916)", "[cycle][streamer][schedule]") {
    namespace sch = sw::kpu::schedule;
    Simulator sim;
    Domain& d = sim.add_domain(Domain::from_ghz("kpu", 1.0));
    const StreamerCommand c{{0, kTileA, 0, 4}, {1, kTileB, 0, 4}, 16, true, true, std::nullopt};
    Streamer::Config cfg{4, 4, 2, 64, 16, 1, 32};
    cfg.schedule = sch::derive(sch::SpaceTimeMap::output_stationary(), sch::Rdg::matmul(), 8, 4, sch::Links::pe_array());
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {c}), ContainsSubstring("must hold C on its 4 x 4 array"));
    cfg.schedule = sch::derive(sch::SpaceTimeMap::b_stationary(), sch::Rdg::matmul(), 4, 4, sch::Links::any());
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {c}), ContainsSubstring("must hold C"));
    cfg.schedule = sch::derive({{2, 2, 2}, {0, 0, 1}, "stride 2"}, sch::Rdg::matmul(), 4, 4, sch::Links::pe_array());
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {c}), ContainsSubstring("element stride of 2; the L1 lanes stream one element a clock"));
    cfg.schedule.reset();   // empty: output-stationary on the lanes
    const Streamer os("st", d, cfg, {c});
    CHECK(os.derivation().map.tau == sch::Vec3{1, 1, 1});
    CHECK(os.derivation().lane_depth('A') == 4);
}

TEST_CASE("A tile smaller than the array runs on its corner: L = max(h, w) read slots", "[cycle][streamer][l1]") {
    const Chain c{2, 4, 8, 1};
    StreamerRig r(l2_program(c), commands(c), options());
    load(r, c);
    REQUIRE(r.sim.run_until_idle(kLimit));
    const Cycle a = r.st.records()[0].accepted, D = r.st.config().read_delay;
    std::uint32_t reads_a = 0, reads_b = 0;
    for (const auto& i : r.st.issues()) (i.side == 'A' ? reads_a : reads_b)++;
    CHECK(reads_a == 4);   // 8 elements a lane: two tiles, two vectors a lane
    CHECK(reads_b == 8);
    CHECK(*r.st.records()[0].completed == a + D + 8);   // B lane 3's vector 1, read at a + 1 + 3 + 4
    for (std::uint32_t m = 0; m < 2; ++m) check_lane(r, c, 'A', m);
    for (std::uint32_t m = 0; m < 4; ++m) check_lane(r, c, 'B', m);
    CHECK(r.sink.lane('A', 2).empty());   // the lanes past the tile idle
    CHECK(r.sink.lane('A', 3).empty());
}

TEST_CASE("Early release: `completed` comes before the lanes finish, and the operand slots are freed by then",
          "[cycle][streamer][l1][l2]") {
    const Chain c{4, 4, 16, 1};
    StreamerRig r(l2_program(c), commands(c), options());
    load(r, c);
    std::optional<Picoseconds> freed[2];
    bool live[2] = {false, false};
    r.sim.add_invariant("slot freed", [&] {
        for (std::uint32_t s = 0; s < 2; ++s) {
            if (r.l2.live(s)) live[s] = true;
            else if (live[s] && !freed[s]) freed[s] = r.sim.now();
        }
    });
    REQUIRE(r.sim.run_until_idle(kLimit));
    const Picoseconds completed = r.kpu.edge(*r.st.records()[0].completed);
    Cycle last = 0;
    for (const auto& g : r.sink.got()) last = std::max(last, g.at);
    for (std::uint32_t s = 0; s < 2; ++s) {
        CAPTURE(s);
        REQUIRE(freed[s]);
        CHECK(*freed[s] <= completed);           // the slot can be released at `completed`
        CHECK(*freed[s] < r.kpu.edge(last));     // long before the array has its last element
    }
}

TEST_CASE("A chain of commands back to back: every lane streams with no gap, the chain marked once",
          "[cycle][streamer][l1]") {
    const Chain c{4, 4, 16, 3};
    StreamerRig r(l2_program(c), commands(c), options());
    load(r, c);
    REQUIRE(r.sim.run_until_idle(kLimit));
    const Cycle D = r.st.config().read_delay;
    const auto& rec = r.st.records();
    REQUIRE(rec.size() == 3);
    for (std::size_t n = 0; n < 3; ++n) {
        CAPTURE(n);
        if (n > 0) CHECK(rec[n].accepted == rec[n - 1].accepted + 16);   // I = max(k, h, w, the reads' span)
        CHECK(*rec[n].completed == rec[n].accepted + D + 16);
    }
    for (std::uint32_t m = 0; m < 4; ++m) {
        check_lane(r, c, 'A', m);   // 48 elements a lane, consecutive clocks
        check_lane(r, c, 'B', m);
        // Each vector after the first (12 a lane: 3 commands of 4) loaded in the clock its lane's last element left.
        CHECK(r.st.a_lanes().stats(m).seamless == 11);
        CHECK(r.st.b_lanes().stats(m).seamless == 11);
    }
}

TEST_CASE("A command fired a clock early loads a lane without its credit: an L1Fault", "[cycle][streamer][l1]") {
    const Chain c{4, 4, 16, 2};
    StreamerRig::Options o = options();
    o.interval_adjust = -1;
    StreamerRig r(l2_program(c), commands(c), o);
    load(r, c);
    REQUIRE_THROWS_WITH(r.sim.run_until_idle(kLimit),
                        ContainsSubstring("a load into lane 0 for command 1 without its credit") &&
                            ContainsSubstring("1 more element to stream"));
}

TEST_CASE("A row not back by its load is an L1Fault: the read delay a configuration needs is measured",
          "[cycle][streamer][l1]") {
    const Chain c{4, 4, 16, 2};
    const auto run = [&](std::uint32_t delay) {
        StreamerRig::Options o = options();
        o.read_delay = delay;
        StreamerRig r(l2_program(c), commands(c), o);
        load(r, c);
        REQUIRE(r.sim.run_until_idle(kLimit));
        for (std::uint32_t m = 0; m < 4; ++m) check_lane(r, c, 'A', m);
        return r.st.max_round_trip();
    };
    const Cycle need = run(64);
    CAPTURE(need);
    CHECK(need > 16);   // the L2's 4 clocks of 4 ns, and the crossings both ways
    CHECK(run(static_cast<std::uint32_t>(need)) == need);   // the round trip does not depend on D
    StreamerRig::Options o = options();
    o.read_delay = static_cast<std::uint32_t>(need - 1);
    StreamerRig r(l2_program(c), commands(c), o);
    load(r, c);
    REQUIRE_THROWS_WITH(r.sim.run_until_idle(kLimit), ContainsSubstring("is not back from L2 by its load"));
}

TEST_CASE("The lane buffer's credit is left <= 1: a load before it is a fault, at it a seamless block",
          "[cycle][l1]") {
    L1LaneBuffers l("A", 1, 8);
    l.load(0, 0, {1, 2, 3, 4}, 7, true, true);
    l.settle();
    l.check(0);
    CHECK_FALSE(l.credit(0));
    std::vector<L1Element> out;
    for (Cycle t = 1; t <= 2; ++t) {
        out.push_back(*l.stream(t, 0));
        l.settle();
        l.check(t);
    }
    // Clock 3: two elements left at its start, so no credit; the load faults.
    out.push_back(*l.stream(3, 0));
    REQUIRE_THROWS_AS(l.load(3, 0, {5, 6}, 8, false, true), L1Fault);
    REQUIRE_THROWS_WITH(l.load(3, 0, {5, 6}, 8, false, true), ContainsSubstring("lane 0 for command 8 without its credit"));
    l.settle();
    l.check(3);
    CHECK(l.credit(0));   // one left: its last element leaves next clock
    // Clock 4: the last element leaves and the next block loads, streaming from clock 5.
    out.push_back(*l.stream(4, 0));
    l.load(4, 0, {5, 6}, 8, false, true);
    l.settle();
    l.check(4);
    CHECK(l.stats(0).seamless == 1);
    out.push_back(*l.stream(5, 0));
    out.push_back(*l.stream(6, 0));
    REQUIRE(out.size() == 6);
    for (std::uint32_t i = 0; i < 6; ++i) CHECK(out[i].bits == i + 1);
    CHECK(out[0].first);
    CHECK(out[3].last);   // command 7's block is a whole chain: its k = 3 is `last`
    CHECK_FALSE(out[4].first);
    CHECK(out[5].last);
    CHECK_FALSE(l.stream(7, 0));
}

TEST_CASE("A held vector (#962): a stream's lane holds it, streams nothing, and is read only through the backdoor",
          "[cycle][l1][stream]") {
    L1LaneBuffers l("A", 2, 8);
    CHECK_FALSE(l.backdoor_vector(0));
    l.hold(0, 0, {4, 5, 6}, 3);
    l.settle();
    l.check(0);
    CHECK(l.held(0));
    CHECK_FALSE(l.credit(0));   // a held lane does not hold its credit
    CHECK(l.empty());           // nothing left to stream: a held vector streams nothing
    for (Cycle t = 1; t < 20; ++t) {
        CHECK_FALSE(l.stream(t, 0));
        l.settle();
        l.check(t);
    }
    CHECK(l.backdoor_vector(0) == std::vector<std::uint32_t>{4, 5, 6});
    // A load into it, or another stream, is the lane's fault, named.
    REQUIRE_THROWS_WITH(l.load(20, 0, {1}, 4, true, true),
                        ContainsSubstring("a load into lane 0 for command 4 without its credit (it holds command 3's "
                                          "streamed vector)"));
    REQUIRE_THROWS_WITH(l.hold(20, 0, {1}, 5), ContainsSubstring("a stream into lane 0 for command 5, which holds command "
                                                                 "3's vector"));
    // ... and so is a stream into a lane still streaming, even its last element.
    l.load(20, 1, {1, 2}, 6, true, true);
    l.settle();
    REQUIRE_THROWS_WITH(l.hold(21, 1, {9}, 7),
                        ContainsSubstring("a stream into lane 1 for command 7, which has 2 element(s) of command 6 to stream"));
    // A one-element vector held is still held: no credit, which check() requires.
    L1LaneBuffers one("B", 1, 4);
    one.hold(0, 0, {9}, 0);
    one.settle();
    one.check(0);
    CHECK_FALSE(one.credit(0));
    // Started by a pass, its one element left: the lane holds its credit at once, as check() requires, before the
    // end of the clock settles it (CodeRabbit's local review of step 6b).
    one.start(1, 0, 1);
    one.check(1);
    CHECK(one.credit(0));
}

namespace {
// A stream of `k` elements of L2 row `row` of slot `slot` into lane `lane` of `side`.
StreamerCommand stream_command(std::uint32_t slot, const TileID& tile, std::uint32_t row, std::uint32_t k, char side,
                               std::uint32_t lane) {
    StreamerCommand c{{slot, tile, row, 1}, {}, k, true, true, std::nullopt};
    c.stream = StreamerCommand::Stream{side, lane};
    return c;
}
}  // namespace

TEST_CASE("A pass is checked against the streams it starts (#962)", "[cycle][streamer][l1][stream]") {
    // A pass of a lane no stream holds, or of a vector of another length, would wait for it forever: validate refuses
    // it (CodeRabbit's local review of step 6b).
    const L2Program l2{l2_move(0, kTileA, kA, kRow, 4), l2_feed(0, kTileA, 1), l2_release(0, kTileA)};
    const auto pass = [](std::uint32_t first, std::uint32_t lanes, std::uint32_t k) {
        StreamerCommand c{{0, kTileB, 0, lanes}, {}, k, true, true, StreamerCommand::Result{1, kTileB, {}, false}};
        c.pass = StreamerCommand::Pass{first, lanes};
        return c;
    };
    REQUIRE_THROWS_WITH(StreamerRig(l2, {stream_command(0, kTileA, 0, 4, 'A', 1), pass(1, 1, 3)}, options()),
                        ContainsSubstring("a pass of A lane 1, 3 elements, which a stream holds with 4"));
    REQUIRE_THROWS_WITH(StreamerRig(l2, {stream_command(0, kTileA, 0, 4, 'A', 1), pass(1, 2, 4)}, options()),
                        ContainsSubstring("a pass of A lane 2, 4 elements, which no earlier stream holds"));
}

TEST_CASE("A stream command (#962): one L2 read into one lane, which holds the row's first k elements",
          "[cycle][streamer][l1][stream]") {
    const Chain c{4, 4, 4, 1};   // one vector a lane: the slot's row m is lane m's
    const L2Program l2{l2_move(0, kTileA, kA, kRow, 4), l2_move(1, kTileB, kB, kRow, 4), l2_feed(0, kTileA, 1),
                       l2_feed(1, kTileB, 1), l2_release(0, kTileA), l2_release(1, kTileB)};
    const StreamerProgram cmds{stream_command(0, kTileA, 2, 4, 'A', 3), stream_command(1, kTileB, 1, 3, 'B', 0)};
    StreamerRig r(l2, cmds, options());
    load(r, c);
    REQUIRE(r.sim.run_until_idle(kLimit));
    REQUIRE(r.st.records().size() == 2);
    // One read each, a clock after it fires, of its row.
    REQUIRE(r.st.issues().size() == 2);
    for (std::size_t n = 0; n < 2; ++n) CHECK(r.st.issues()[n].at == r.st.records()[n].accepted + 1);
    CHECK(r.st.issues()[0].side == 'A');
    CHECK(r.st.issues()[0].lane == 3);
    CHECK(r.st.issues()[1].side == 'B');
    // The lanes hold their vectors: A's row 2 (lane 2's elements), B's row 1's first 3, and stream nothing.
    std::vector<std::uint32_t> a, b;
    for (std::uint32_t k = 0; k < 4; ++k) a.push_back(element('A', 2, k));
    for (std::uint32_t k = 0; k < 3; ++k) b.push_back(element('B', 1, k));
    CHECK(r.st.a_lanes().backdoor_vector(3) == a);
    CHECK(r.st.b_lanes().backdoor_vector(0) == b);
    CHECK_FALSE(r.st.a_lanes().backdoor_vector(0));
    for (std::uint32_t m = 0; m < 4; ++m) {
        CHECK(r.sink.lane('A', m).empty());
        CHECK(r.sink.lane('B', m).empty());
    }
    CHECK(r.l2.state(0) == L2::State::Free);   // its one Feed spent, the slot released
    CHECK(r.st.idle());
}

TEST_CASE("A stream command is checked before it runs, and a gemm into its held lane is the lane's fault (#962)",
          "[cycle][streamer][l1][stream]") {
    const L2Program l2{l2_move(0, kTileA, kA, kRow, 4), l2_feed(0, kTileA, 1), l2_release(0, kTileA)};
    StreamerCommand bad = stream_command(0, kTileA, 0, 4, 'A', 0);
    bad.result = StreamerCommand::Result{1, kTileB};
    REQUIRE_THROWS_WITH(StreamerRig(l2, {bad}, options()),
                        ContainsSubstring("a stream reads one L2 row of one slot, and is a chain of its own with no result"));
    REQUIRE_THROWS_WITH(StreamerRig(l2, {stream_command(0, kTileA, 0, 5, 'A', 0)}, options()),
                        ContainsSubstring("a stream of 5 elements, into a lane of 4"));
    REQUIRE_THROWS_WITH(StreamerRig(l2, {stream_command(0, kTileA, 0, 4, 'B', 4)}, options()),
                        ContainsSubstring("a stream into B lane 4; the array has 4"));
    // A second stream into a lane an earlier one holds would wait for it forever (CodeRabbit on #970); another lane
    // is fine.
    const L2Program two{l2_move(0, kTileA, kA, kRow, 4), l2_feed(0, kTileA, 1), l2_feed(0, kTileA, 1), l2_release(0, kTileA)};
    REQUIRE_THROWS_WITH(StreamerRig(two, {stream_command(0, kTileA, 0, 4, 'A', 1), stream_command(0, kTileA, 1, 4, 'A', 1)},
                                    options()),
                        ContainsSubstring("a stream into A lane 1, which an earlier stream holds"));
    REQUIRE_NOTHROW(StreamerRig(two, {stream_command(0, kTileA, 0, 4, 'A', 1), stream_command(0, kTileA, 1, 4, 'A', 2)},
                                options()));
    // A held lane 0, then a gemm whose A streams through lane 0: its load faults, naming the held vector.
    const Chain c{4, 4, 4, 1};
    L2Program both{l2_move(0, kTileA, kA, kRow, 4), l2_move(1, kTileB, kB, kRow, 4), l2_feed(0, kTileA, 1),
                   l2_feed(0, kTileA, 4), l2_feed(1, kTileB, 4), l2_release(0, kTileA), l2_release(1, kTileB)};
    StreamerProgram cmds{stream_command(0, kTileA, 0, 4, 'A', 0)};
    for (const StreamerCommand& g : commands(c)) cmds.push_back(g);
    StreamerRig r(both, cmds, options());
    load(r, c);
    REQUIRE_THROWS_WITH(r.sim.run_until_idle(kLimit),
                        ContainsSubstring("a load into lane 0 for command 1 without its credit (it holds command 0's "
                                          "streamed vector)"));
}

TEST_CASE("The L2's two readers share its banks' ports: a Writeback of A while the Streamer reads it",
          "[cycle][streamer][l2][blockmover]") {
    // Both read slot 0 at once: the slot counts its two readers, and the Release waits for both. Each tile is
    // 16 L2 rows: 4 lanes of 4 vectors, one an L2 row.
    const Chain c{4, 4, 16, 1};
    L2Program p{l2_move(0, kTileA, kA, kRow, 16), l2_move(1, kTileB, kB, kRow, 16), l2_feed(0, kTileA, 16),
                l2_feed(1, kTileB, 16), l2_writeback(0, kTileA, 0x80000, kRow, 16), l2_release(0, kTileA),
                l2_release(1, kTileB)};
    StreamerRig::Options o = options();
    o.read_delay = 64;
    StreamerRig r(p, commands(c), o);
    load(r, c);
    bool both = false;
    r.sim.add_invariant("two readers", [&] { both = both || r.l2.readers(0) == 2; });
    REQUIRE(r.sim.run_until_idle(kLimit));
    for (std::uint32_t m = 0; m < 4; ++m) {
        check_lane(r, c, 'A', m);
        check_lane(r, c, 'B', m);
    }
    for (std::uint32_t row = 0; row < 16; ++row)   // the Writeback copied the slot's rows as they are
        CHECK(r.l3.peek(0x80000 + std::uint64_t(row) * kRow, kRow) == r.l3.peek(kA + std::uint64_t(row) * kRow, kRow));
    CHECK(both);
    std::uint64_t reads = 0;
    for (const auto& b : r.l2.banks()) reads += b.reads;
    CHECK(reads == 48);   // the Streamer's 32 (4 vectors a lane, one a row) and the Writeback's 16
    CHECK(r.l2.state(0) == L2::State::Free);
}

TEST_CASE("A tile moved into its slot again is read only after its own Move: a token admits its residency's Feeds",
          "[cycle][streamer][l2]") {
    // A[0] and B[0] each go through their slot twice, the second time with other data (L3 rows 16-31: 4 lanes of
    // 4 vectors, one an L2 row).
    // The first residency's token must not admit the second command: it would read the first
    // residency's data, or overrun its Release's count of consumers (CodeRabbit, #593).
    L2Program p;
    for (std::uint32_t n = 0; n < 2; ++n) {
        p.push_back(l2_move(0, kTileA, kA + std::uint64_t(n) * 16 * kRow, kRow, 16));
        p.push_back(l2_move(1, kTileB, kB + std::uint64_t(n) * 16 * kRow, kRow, 16));
        p.push_back(l2_feed(0, kTileA, 16));
        p.push_back(l2_feed(1, kTileB, 16));
        p.push_back(l2_release(0, kTileA));
        p.push_back(l2_release(1, kTileB));
    }
    const StreamerCommand cmd{{0, kTileA, 0, 4}, {1, kTileB, 0, 4}, 16, true, true, std::nullopt};
    StreamerRig r(p, {cmd, cmd}, options());
    load(r, Chain{4, 4, 16, 2});
    REQUIRE(r.sim.run_until_idle(kLimit));
    for (const char side : {'A', 'B'})
        for (std::uint32_t m = 0; m < 4; ++m) {
            CAPTURE(side, m);
            const auto got = r.sink.lane(side, m);
            REQUIRE(got.size() == 32);
            for (std::size_t i = 0; i < 32; ++i) {
                CAPTURE(i);
                const std::uint32_t n = static_cast<std::uint32_t>(i / 16), k = static_cast<std::uint32_t>(i % 16);
                CHECK(got[i].e.bits == element(side, n * 4 + m, k));
                CHECK(got[i].e.first == (k == 0));
                CHECK(got[i].e.last == (k == 15));
            }
        }
    // The second command fired only after the second Moves made the slots READY again.
    REQUIRE(r.st.records().size() == 2);
    CHECK(r.l2.acquires() == 4);
    CHECK(r.l2.releases() == 4);
}

TEST_CASE("Two runs are identical", "[cycle][streamer]") {
    const Chain c{4, 4, 16, 3};
    const auto run = [&] {
        StreamerRig r(l2_program(c), commands(c), options());
        load(r, c);
        REQUIRE(r.sim.run_until_idle(kLimit));
        std::vector<std::uint64_t> v{static_cast<std::uint64_t>(r.sim.now()), r.st.counts().busy,
                                     static_cast<std::uint64_t>(r.st.max_round_trip())};
        for (const auto& g : r.sink.got()) v.insert(v.end(), {static_cast<std::uint64_t>(g.at), g.e.bits});
        for (const auto& b : r.l2.banks()) v.insert(v.end(), {b.reads, b.stalls, b.in_flight_integral});
        return v;
    };
    CHECK(run() == run());
}

TEST_CASE("The Streamer's program is checked before anything runs", "[cycle][streamer]") {
    Domain d = Domain::from_ghz("kpu", 1.0);
    const Streamer::Config cfg{};
    const auto cmd = [](std::uint32_t h, std::uint32_t w, std::uint32_t k) {
        return StreamerCommand{{0, kTileA, 0, h}, {1, kTileB, 0, w}, k, true, true, std::nullopt};
    };
    CHECK_NOTHROW(Streamer("st", d, cfg, {cmd(4, 4, 16)}));
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {cmd(5, 4, 16)}), ContainsSubstring("5 A lanes, the array has 1 to 4"));
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {cmd(4, 0, 16)}), ContainsSubstring("0 B lanes"));
    // One vector an L2 row: 17 elements a lane are 5 vectors of 4, rows 0 to 19 of a 16-row slot.
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {cmd(4, 4, 17)}),
                      ContainsSubstring("A's 5 vectors a lane end at row 19, past the slot's 16"));
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {cmd(4, 4, 0)}), ContainsSubstring("a command streams no elements"));
    // Counted wide: 2^32 - 1 elements a lane are 2^30 vectors of 4, never a count wrapped to 0 or to a small span.
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {cmd(4, 4, 0xFFFFFFFFu)}),
                      ContainsSubstring("A's 1073741824 vectors a lane end at row 4294967295, past the slot's 16"));
    CHECK(L2Action::dense_vectors(0xFFFFFFFFu, 4) == 1073741824u);
    CHECK(L2Action::dense_l2_rows(4, 0xFFFFFFFFu, 4) == 4294967296ull);
    Streamer::Config narrow = cfg;   // a vector of 4 int8 elements in a 2-byte row
    narrow.row_bytes = 2;
    CHECK_THROWS_WITH(Streamer("st", d, narrow, {cmd(4, 4, 16)}), ContainsSubstring("A's vector of 4 bytes, past the L2's 2-byte row"));
    StreamerCommand past = cmd(4, 4, 16);
    past.a.row = 13;
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {past}), ContainsSubstring("A rows 13 to 16, past the slot's 16"));
    StreamerCommand one = cmd(4, 4, 16);
    one.b.slot = 0;
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {one}), ContainsSubstring("A and B in one slot"));
    // A chain opened and never closed, one continued that was never opened, and one opened inside another.
    StreamerCommand open = cmd(4, 4, 16), cont = cmd(4, 4, 16);
    open.last = false;
    cont.first = false;
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {open}), ContainsSubstring("leaves its chain open"));
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {cont}), ContainsSubstring("continues a chain no command opened"));
    CHECK_THROWS_WITH(Streamer("st", d, cfg, {open, cmd(4, 4, 16)}), ContainsSubstring("opens a chain inside"));
    CHECK_NOTHROW(Streamer("st", d, cfg, {open, cont}));
    // The L2 program must feed what the commands read, and a Feed no more rows than its Move wrote.
    const Chain c{4, 4, 16, 2};
    // A command's rows are its lanes' vectors (one an L2 row): 4 vectors of 4 lanes, 16 rows; of 2 lanes, 14.
    CHECK_NOTHROW(check_feeds(commands(c), l2_program(c), kDepth, kDepth));
    CHECK_THROWS_WITH(check_feeds(commands(c), l2_program(Chain{4, 4, 16, 1}), kDepth, kDepth),
                      ContainsSubstring("slot 0: the commands read it 2 times, the L2 program's Feeds 1"));
    CHECK_THROWS_WITH(check_feeds(commands(Chain{4, 2, 16, 2}), l2_program(c), kDepth, kDepth),
                      ContainsSubstring("slot 1: read 0 of B[0,0,0] is 14 rows by the commands, 16 by its Feed"));
    // The order across a slot's tiles is checked too: commands that read A1 before A0, where the L2
    // feeds A0, releases it and only then moves A1 in, would wait forever (CodeRabbit, #593).
    const TileID a1{MatrixID::A, 1, 0, 0}, b1{MatrixID::B, 1, 0, 0};
    const L2Program two{l2_move(0, kTileA, kA, kRow, 4), l2_move(1, kTileB, kB, kRow, 4), l2_feed(0, kTileA, 4),
                        l2_feed(1, kTileB, 4), l2_release(0, kTileA), l2_release(1, kTileB),
                        l2_move(0, a1, kA, kRow, 4), l2_move(1, b1, kB, kRow, 4), l2_feed(0, a1, 4),
                        l2_feed(1, b1, 4), l2_release(0, a1), l2_release(1, b1)};
    const StreamerCommand first{{0, kTileA, 0, 4}, {1, kTileB, 0, 4}, 16, true, true, std::nullopt};
    const StreamerCommand second{{0, a1, 0, 4}, {1, b1, 0, 4}, 16, true, true, std::nullopt};
    CHECK_NOTHROW(check_feeds({first, second}, two));
    CHECK_THROWS_WITH(check_feeds({second, first}, two),
                      ContainsSubstring("slot 0: read 0 is of A[1,0,0] by the commands, of A[0,0,0] by the L2"));
    // Each slot's order can match while the order across slots cannot complete: the first command
    // needs B1, whose Move waits behind A1's, which waits for A0's Release, which waits for the
    // first command (CodeRabbit, #593).
    const L2Program three{l2_move(0, kTileA, kA, kRow, 4), l2_move(1, kTileB, kB, kRow, 4), l2_feed(0, kTileA, 4),
                          l2_feed(1, kTileB, 4), l2_release(0, kTileA), l2_release(1, kTileB),
                          l2_move(0, a1, kA, kRow, 4), l2_move(2, b1, kB, kRow, 4), l2_feed(0, a1, 4),
                          l2_feed(2, b1, 4), l2_release(0, a1), l2_release(2, b1)};
    const StreamerCommand x{{0, kTileA, 0, 4}, {2, b1, 0, 4}, 16, true, true, std::nullopt};
    const StreamerCommand y{{0, a1, 0, 4}, {1, kTileB, 0, 4}, 16, true, true, std::nullopt};
    CHECK_THROWS_WITH(check_feeds({x, y}, three),
                      ContainsSubstring("the schedule cannot complete: the Streamer waits at command 0") &&
                          ContainsSubstring("the BlockMover at action 6 (Move A[1,0,0] in slot 0)"));
    const StreamerCommand x_ok{{0, kTileA, 0, 4}, {1, kTileB, 0, 4}, 16, true, true, std::nullopt};
    const StreamerCommand y_ok{{0, a1, 0, 4}, {2, b1, 0, 4}, 16, true, true, std::nullopt};
    CHECK_NOTHROW(check_feeds({x_ok, y_ok}, three));
    // A Writeback is a consumer the Release waits for, as the L2 counts it.
    const L2Program wb{l2_move(0, kTileA, kA, kRow, 4), l2_move(1, kTileB, kB, kRow, 4), l2_feed(0, kTileA, 4),
                       l2_feed(1, kTileB, 4), l2_writeback(0, kTileA, 0x80000, kRow, 4), l2_release(0, kTileA),
                       l2_release(1, kTileB)};
    CHECK_NOTHROW(check_feeds({first}, wb));
    // The rows can agree while the layout does not: a 1 x 5 lane moved in vectors of 2 takes rows 0, 2 and 4, as many
    // as an array of depth 4 reads (rows 0 and 4), but each vector elsewhere (CodeRabbit, #909).
    const StreamerCommand five{{0, kTileA, 0, 1}, {1, kTileB, 0, 1}, 5, true, true, std::nullopt};
    const auto dense5 = [&](std::uint32_t va) {
        return L2Program{l2_move_dense(0, kTileA, kA, 1, 5, 1, false, va), l2_move_dense(1, kTileB, kB, 1, 5, 1, false, kDepth),
                         l2_feed(0, kTileA, 5), l2_feed(1, kTileB, 5), l2_release(0, kTileA), l2_release(1, kTileB)};
    };
    CHECK_NOTHROW(check_feeds({five}, dense5(kDepth), kDepth, kDepth));
    CHECK_THROWS_WITH(check_feeds({five}, dense5(2), kDepth, kDepth),
                      ContainsSubstring("slot 0: read 0 of A[0,0,0] is moved into L2 in vectors of 2, and the array reads its A in vectors of 4"));
    // Each read is checked against its own residency: the same tile moved into the same slot twice, once in vectors of
    // 2 and once of 4, is refused at the read of the first, whichever comes first (CodeRabbit, #909).
    const auto twice = [&](std::uint32_t first, std::uint32_t second) {
        L2Program p;
        for (const std::uint32_t va : {first, second}) {
            p.push_back(l2_move_dense(0, kTileA, kA, 1, 5, 1, false, va));
            p.push_back(l2_move_dense(1, kTileB, kB, 1, 5, 1, false, kDepth));
            p.push_back(l2_feed(0, kTileA, 5));
            p.push_back(l2_feed(1, kTileB, 5));
            p.push_back(l2_release(0, kTileA));
            p.push_back(l2_release(1, kTileB));
        }
        return p;
    };
    CHECK_NOTHROW(check_feeds({five, five}, twice(kDepth, kDepth), kDepth, kDepth));
    CHECK_THROWS_WITH(check_feeds({five, five}, twice(2, kDepth), kDepth, kDepth),
                      ContainsSubstring("slot 0: read 0 of A[0,0,0] is moved into L2 in vectors of 2"));
    CHECK_THROWS_WITH(check_feeds({five, five}, twice(kDepth, 2), kDepth, kDepth),
                      ContainsSubstring("slot 0: read 1 of A[0,0,0] is moved into L2 in vectors of 2"));
    CHECK_THROWS_WITH(validate_l2_program({l2_move(0, kTileA, 0, 16, 4), l2_feed(0, kTileA, 8)}, 2, 16, 16, "l2"),
                      ContainsSubstring("8 rows, but its Move wrote 4"));
    CHECK_THROWS_WITH(validate_l2_program({l2_move(0, kTileA, 0, 16, 4), l2_feed(0, kTileB, 4)}, 2, 16, 16, "l2"),
                      ContainsSubstring("the slot holds A[0,0,0]"));
}

TEST_CASE("A program that streams an init needs the array's init links connected (lu-at-lca step 2)", "[cycle][streamer][l1]") {
    Simulator sim;
    Domain& d = sim.add_domain(Domain::from_ghz("kpu", 1.0));
    Streamer::Config cfg{4, 4, 4, 16, 64, 4, 32};
    StreamerCommand c{{0, TileID{MatrixID::A, 0, 0, 0}, 0, 4}, {1, TileID{MatrixID::B, 0, 0, 0}, 0, 4}, 4, true, true,
                      StreamerCommand::Result{3, TileID{MatrixID::C, 0, 0, 0}, {}}};
    c.init = StreamerCommand::Operand{2, TileID{MatrixID::C, 1, 0, 0}, 0, 4};
    auto& st = sim.add<Streamer>("st", d, cfg, StreamerProgram{c});
    auto& sink = sim.add<LaneSink>("sink", d);
    auto& reads = sim.link<L2RowRead>("reads", st, sink, 4);
    auto& data = sim.link<L2RowData>("data", sink, st, 4);
    auto& ready = sim.link<SlotReady>("ready", sink, st, 4);
    std::vector<Link<L1Element>*> a, b;
    for (int m = 0; m < 4; ++m) {
        a.push_back(&sim.link<L1Element>("a" + std::to_string(m), st, sink, 2));
        b.push_back(&sim.link<L1Element>("b" + std::to_string(m), st, sink, 2));
    }
    st.connect(reads, data, ready, a, b);
    sink.connect(a, b);
    CHECK_THROWS_WITH(sim.step(), ContainsSubstring("the array's init links are not connected"));
}
