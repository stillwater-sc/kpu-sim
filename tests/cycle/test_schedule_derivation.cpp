// The space-time map's derivation (#914; docs/plans/space-time-schedule.md, step 2): what (τ, S), matmul's RDG and
// the array's shape imply, checked against the numbers the PE array and the Streamer use today.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/schedule/schedule_derivation.hpp>
#include <sw/kpu/program/stream/stream_signature.hpp>

#include <cstdint>
#include <set>

using namespace sw::kpu::schedule;
using Catch::Matchers::ContainsSubstring;

TEST_CASE("schedule: output-stationary gives the array's and the Streamer's numbers today", "[schedule]") {
    for (const auto& [R, C] : {std::pair{16u, 16u}, std::pair{16u, 24u}, std::pair{4u, 4u}}) {
        CAPTURE(R, C);
        const ScheduleDerivation s = derive(SpaceTimeMap::output_stationary(), Rdg::matmul(), R, C, Links::pe_array());
        // C held in each PE; A one PE east a clock, B one PE south a clock (pe_array.hpp).
        CHECK(s.stationary == 'C');
        CHECK(s.flow[0].step == Vec2{0, 1});
        CHECK(s.flow[1].step == Vec2{1, 0});
        CHECK(s.flow[2].stationary());
        for (const Flow& f : s.flow) CHECK(f.clocks_a_hop == 1);
        // A enters by the west edge, B by the north; C enters by none (CodeRabbit, #920).
        CHECK(s.flow[0].entry_edge() == "west");
        CHECK(s.flow[1].entry_edge() == "north");
        CHECK(s.flow[2].entry_edge().empty());
        // Lane m starts m clocks after lane 0, and streams an element a clock (streamer.hpp: a + 2 + D + m + k).
        CHECK(s.lane_skew('A') == 1);
        CHECK(s.lane_skew('B') == 1);
        CHECK(s.element_stride() == 1);
        CHECK(s.entry_clock('A', 3, 5) == 3 + 5);
        // The lanes as deep as the array's sides (block-algebra decision A1): R for A, C for B.
        CHECK(s.lane_depth('A') == R);
        CHECK(s.lane_depth('B') == C);
        // Lane m's vector v is read at m + v·D (streamer.hpp: a + 1 + m + v·d), one read a clock a side.
        CHECK(s.read_clock('A', 2, 3) == 2 + 3 * R);
        CHECK(s.reads_per_clock('A') == 1.0);
        CHECK(s.reads_per_clock('B') == 1.0);
        CHECK(s.fill_rows_per_clock('A') == 1.0);
    }
}

TEST_CASE("schedule: at depth D = R, the A side's reads take every clock exactly once", "[schedule]") {
    const ScheduleDerivation s = derive(SpaceTimeMap::output_stationary(), Rdg::matmul(), 16, 16, Links::pe_array());
    std::set<std::uint64_t> clocks;
    for (std::uint32_t v = 0; v < 4; ++v)
        for (std::uint32_t m = 0; m < 16; ++m) CHECK(clocks.insert(s.read_clock('A', m, v)).second);
    CHECK(clocks.size() == 64);
    CHECK(*clocks.rbegin() == 63);   // no gap: clocks 0..63
}

TEST_CASE("schedule: the drain rule is #890's, an even gap of 2..2h - 2", "[schedule]") {
    const ScheduleDerivation s = derive(SpaceTimeMap::output_stationary(), Rdg::matmul(), 16, 16, Links::pe_array());
    for (const std::uint32_t h : {1u, 2u, 4u, 16u})
        for (std::int64_t gap = 0; gap <= 40; ++gap) {
            CAPTURE(h, gap);
            const bool streamer = gap % 2 == 0 && gap >= 2 && gap <= 2 * (std::int64_t(h) - 1);   // streamer.hpp
            CHECK(s.drain_collides(gap, h) == streamer);
        }
}

TEST_CASE("schedule: weight- and input-stationary hold B and A, on links that carry them", "[schedule]") {
    const ScheduleDerivation ws = derive(SpaceTimeMap::b_stationary(), Rdg::matmul(), 16, 16, Links::any());
    CHECK(ws.stationary == 'B');
    CHECK(ws.flow[1].stationary());
    CHECK_FALSE(ws.flow[2].stationary());   // C flows
    const ScheduleDerivation is = derive(SpaceTimeMap::a_stationary(), Rdg::matmul(), 16, 16, Links::any());
    CHECK(is.stationary == 'A');
    CHECK(is.flow[0].stationary());
    // The stationary operand is the stream-signature layer's too.
    CHECK(SpaceTimeMap::b_stationary().stationary_operand() == "B");
    CHECK(SpaceTimeMap::a_stationary().stationary_operand() == "A");
    // The Streamer's timing is derived only for a map that holds C.
    CHECK_THROWS_WITH(ws.lane_depth('A'), ContainsSubstring("holds B"));
    // The hexagonal map holds nothing; every operand flows, C along a diagonal.
    const ScheduleDerivation hex = derive(SpaceTimeMap::fully_streaming(), Rdg::matmul(), 16, 16, Links::any());
    CHECK(hex.stationary == 0);
    CHECK(hex.flow[2].step == Vec2{-1, -1});
    CHECK(hex.flow[2].entry_edge() == "south+east");
}

TEST_CASE("schedule: a map the array cannot run is refused, naming why", "[schedule]") {
    // Today's PE links carry output-stationary only. Under ws, S = [e_j; e_k], so A steps (1, 0) and C (0, 1): the
    // first operand whose flow the links lack is named.
    CHECK_THROWS_WITH(derive(SpaceTimeMap::b_stationary(), Rdg::matmul(), 16, 16, Links::pe_array()),
                      ContainsSubstring("operand A flows (1, 0)") && ContainsSubstring("links do not carry"));
    CHECK(derive(SpaceTimeMap::b_stationary(), Rdg::matmul(), 16, 16, Links::any()).flow[2].step == Vec2{0, 1});
    // τ = (0, 0, 1): A and B reach every point along j and i in one clock, a broadcast (fused_mlp_sure.cpp's τ).
    const SpaceTimeMap wave{{0, 0, 1}, {0, 0, 1}, "k-wavefront"};
    CHECK_THROWS_WITH(derive(wave, Rdg::matmul(), 16, 16, Links::any()),
                      ContainsSubstring("tau . d_a = 0 for d_a = (0, 1, 0), a broadcast"));
    // A value used before it is made.
    const SpaceTimeMap back{{1, 1, -1}, {0, 0, 1}, "backwards"};
    CHECK_THROWS_WITH(derive(back, Rdg::matmul(), 16, 16, Links::any()),
                      ContainsSubstring("tau . d_c = -1") && ContainsSubstring("used before it is made"));
    // τ·u = 0: two points on one PE in one clock.
    const SpaceTimeMap clash{{1, 1, 1}, {1, -1, 0}, "clash"};
    CHECK_THROWS_WITH(derive(clash, Rdg::matmul(), 16, 16, Links::any()), ContainsSubstring("tau . u = 0"));
    // A large τ: lanes x skew is 2^32, which a 32-bit product wraps to 0 (CodeRabbit, #914). With stride τ_k the
    // depth is 16 and the reads are 2^32 apart; with stride 1 the depth itself is above 2^32 - 1.
    const int big = 1 << 28;
    const ScheduleDerivation wide = derive({{big, big, big}, {0, 0, 1}, "wide"}, Rdg::matmul(), 16, 16, Links::pe_array());
    CHECK(wide.lane_depth('A') == 16);
    CHECK(wide.read_clock('A', 0, 1) == std::uint64_t(1) << 32);
    CHECK_THROWS_WITH(derive({{big, big, 1}, {0, 0, 1}, "deep"}, Rdg::matmul(), 16, 16, Links::pe_array()),
                      ContainsSubstring("lane depth, 4294967296 vectors, is above 2^32 - 1"));
    // τ·u above INT_MAX: computed in 64 bits, so not a conflict, and not an overflow (CodeRabbit, #920).
    const int imax = 2147483647;
    const ScheduleDerivation huge = derive({{imax, imax, 2}, {1, 1, 1}, "huge"}, Rdg::matmul(), 16, 16, Links::any());
    CHECK(huge.stationary == 0);
    CHECK(huge.flow[0].clocks_a_hop == imax);
    // No array.
    CHECK_THROWS_WITH(derive(SpaceTimeMap::output_stationary(), Rdg::matmul(), 0, 16, Links::pe_array()),
                      ContainsSubstring("an array of 0 x 16 PEs"));
}

TEST_CASE("schedule: the stream-signature layer uses the promoted map", "[schedule]") {
    // stream_signature.hpp's SpaceTimeMap is this one, not a copy.
    const sw::kpu::program::stream::SpaceTimeMap m = SpaceTimeMap::output_stationary();
    CHECK(m.tau == Vec3{1, 1, 1});
    CHECK(m.proj == Vec3{0, 0, 1});
    CHECK(sw::kpu::program::stream::parallel(m.tau, Vec3{2, 2, 2}));
}
