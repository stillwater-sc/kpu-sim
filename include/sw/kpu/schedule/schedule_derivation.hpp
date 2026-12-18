#pragma once
// ============================================================================
// include/sw/kpu/schedule/schedule_derivation.hpp
// What a space-time map (τ, S) implies for the PE array and the Streamer, derived from the map, the SURE's
// reduced dependence graph (RDG) and the array's shape (docs/plans/space-time-schedule.md §3, step 2, #914).
//
// THE SURE. A matmul over the index space x = (i, j, k):
//   a(i, j, k) = a(i, j-1, k)                           d_a = (0, 1, 0)   A[i, k] is the same for every j
//   b(i, j, k) = b(i-1, j, k)                           d_b = (1, 0, 0)   B[k, j] is the same for every i
//   c(i, j, k) = c(i, j, k-1) + a(i, j, k) b(i, j, k)   d_c = (0, 0, 1)   C[i, j] accumulates over k
// The three vectors are its RDG (Rdg::matmul(), decision Q3: hard-coded for matmul; gemm and gemm_sub share it).
// Here i, j and k index the algorithm's space. The machine sees only their projections: lanes, vectors, skews and
// rates. k names the reduction in the SURE, never a lane or an L2 size.
//
// THE MAP. Point x runs at clock τ·x on PE S x, S the 2 x 3 projection whose null space is u (SpaceTimeMap::proj).
// derive() refuses a map, naming what fails:
//   - causality: τ·d >= 1 for every d. τ·d = 0 sends a value to every point along d in one clock, a broadcast,
//     which the PE links do not provide; τ·d < 0 uses a value before it is made;
//   - no conflict: τ·u != 0, so two points on one PE never share a clock;
//   - the links: each operand's flow S·d is one the array's links carry (Links: (0, 0) is held in place).
//
// WHAT IT GIVES. For any valid map: the stationary operand, and each operand's flow (its PE step) and clocks a hop
// (τ·d). For a map that holds C in place (u ∥ d_c, the output-stationary family), the Streamer's timing as well:
//   - the A side's lanes are the rows i, the B side's the columns j, and both stream along k:
//     lane skew τ_i (A) or τ_j (B), element stride τ_k;
//   - the entry clock of lane m's element e, relative to the command: m·skew + e·stride (τ·x at the boundary point);
//   - the lane depth D: the depth whose reads, lane m's vector v at m·skew + v·D·stride, take every clock once,
//     D = lanes·skew / stride. For os that is R for A and C for B (block-algebra decision A1, derived);
//   - reads a clock per side, lanes / (D·stride), and the fill rate double buffering needs, the same rows a clock;
//   - the drain rule: results move north one PE a clock (the machine's result path), and row i of a reduction
//     ending at e launches at e + τ_i·i + τ_j·j. Two reductions' results meet on a north link exactly when their
//     ends differ by (τ_i + 1)·n for some n in 1..h-1, h the earlier tile's rows (os: an even gap of 2..2h-2, #890).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/schedule/space_time_map.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::schedule {

// A PE step: (rows, columns) a hop. (0, 0) is held in place.
using Vec2 = std::array<int, 2>;

// A SURE's reduced dependence graph, by operand.
struct Rdg {
    Vec3 a{0, 1, 0}, b{1, 0, 0}, c{0, 0, 1};
    static Rdg matmul() { return {}; }
};

// The flows the array's links carry, by operand.
struct Links {
    std::vector<Vec2> a, b, c;
    // Today's PE array (pe_array.hpp): A west -> east, B north -> south, C held in each PE.
    static Links pe_array() { return {{{0, 1}}, {{1, 0}}, {{0, 0}}}; }
    // Any flow of one hop, diagonals included, or none: for deriving a map's needs before any array is chosen.
    static Links any() {
        std::vector<Vec2> all;
        for (int r = -1; r <= 1; ++r)
            for (int c = -1; c <= 1; ++c) all.push_back({r, c});
        return {all, all, all};
    }
};

// The 2 x 3 projection S for u: the two axes other than u, in index order, for an axis; the hexagonal S for (1,1,1).
inline std::array<Vec3, 2> projection(const Vec3& u) {
    if (u == Vec3{0, 0, 1}) return {Vec3{1, 0, 0}, Vec3{0, 1, 0}};
    if (u == Vec3{0, 1, 0}) return {Vec3{1, 0, 0}, Vec3{0, 0, 1}};
    if (u == Vec3{1, 0, 0}) return {Vec3{0, 1, 0}, Vec3{0, 0, 1}};
    if (u == Vec3{1, 1, 1}) return {Vec3{1, 0, -1}, Vec3{0, 1, -1}};
    throw std::invalid_argument("schedule: no projection S for u = (" + std::to_string(u[0]) + ", " +
                                std::to_string(u[1]) + ", " + std::to_string(u[2]) +
                                "): an axis or (1, 1, 1)");
}

// An operand's place under a map.
struct Flow {
    Vec2 step{0, 0};                // S·d: its PE step a hop; (0, 0): held in place
    std::int64_t clocks_a_hop = 0;  // τ·d
    [[nodiscard]] bool stationary() const { return step == Vec2{0, 0}; }
    // The edge it enters the array by, the side its step moves away from: "north" for a step south (1, 0), "west"
    // for a step east (0, 1), both joined by "+" for a diagonal ("south+east" for (-1, -1)); empty when held in place.
    [[nodiscard]] std::string entry_edge() const {
        std::string e = step[0] > 0 ? "north" : step[0] < 0 ? "south" : "";
        const std::string w = step[1] > 0 ? "west" : step[1] < 0 ? "east" : "";
        if (!w.empty()) e += (e.empty() ? "" : "+") + w;
        return e;
    }
};

class ScheduleDerivation {
public:
    SpaceTimeMap map;
    std::uint32_t rows = 0, cols = 0;   // the array: R x C PEs
    std::array<Flow, 3> flow;           // a, b, c
    char stationary = 0;                // 'A', 'B', 'C', or 0: none is held

    // The Streamer's timing, for a map that holds C (below): each throws otherwise.
    [[nodiscard]] bool holds_c() const { return stationary == 'C'; }
    [[nodiscard]] std::uint32_t lanes(char side) const { return side_index(side) == 0 ? rows : cols; }
    [[nodiscard]] std::uint32_t lane_skew(char side) const {
        require_c();
        return static_cast<std::uint32_t>(side_index(side) == 0 ? map.tau[0] : map.tau[1]);
    }
    [[nodiscard]] std::uint32_t element_stride() const {
        require_c();
        return static_cast<std::uint32_t>(map.tau[2]);
    }
    // The depth whose reads take every clock once: lanes · skew / stride.
    [[nodiscard]] std::uint32_t lane_depth(char side) const {
        require_c();
        return static_cast<std::uint32_t>(depth64(side));   // derive() refused a depth above UINT32_MAX
    }
    // Lane m's element e enters the array's edge at this clock, relative to the command: τ·x at the boundary point.
    [[nodiscard]] std::uint64_t entry_clock(char side, std::uint32_t lane, std::uint64_t element) const {
        return std::uint64_t(lane) * lane_skew(side) + element * element_stride();
    }
    // Lane m's vector v is read at this clock, relative to the command's first read.
    [[nodiscard]] std::uint64_t read_clock(char side, std::uint32_t lane, std::uint64_t vector) const {
        return std::uint64_t(lane) * lane_skew(side) + vector * lane_depth(side) * element_stride();
    }
    // L2 reads (one vector, one row each) a clock on a side, while a command streams.
    [[nodiscard]] double reads_per_clock(char side) const {
        return double(lanes(side)) / (double(lane_depth(side)) * element_stride());
    }
    // L2 rows a clock an operand's fill must write, so its next tile is in by the time this one's last vector is
    // read (double buffering, no reuse): the rate it is read.
    [[nodiscard]] double fill_rows_per_clock(char side) const { return reads_per_clock(side); }
    // The drain rule's step: two reductions' results meet on a north link when their ends are a multiple of it apart
    // (τ_i + 1: a result climbs one row a clock while the next row's leaves τ_i later).
    [[nodiscard]] std::int64_t drain_step() const {
        require_c();
        return std::int64_t(map.tau[0]) + 1;
    }
    // Two reductions ending `gap` clocks apart, the earlier of `h` rows, meet on a north link (§3.5).
    [[nodiscard]] bool drain_collides(std::int64_t gap, std::uint32_t h) const {
        const std::int64_t step = drain_step();
        return gap > 0 && gap % step == 0 && gap / step <= std::int64_t(h) - 1;
    }
    // The farthest a reduction of `h` rows can end behind a later one and still collide with it: (h − 1) steps.
    [[nodiscard]] std::int64_t drain_reach(std::uint32_t h) const { return drain_step() * (std::int64_t(h) - 1); }

    // lanes · skew / stride in 64 bits, so a large τ cannot wrap the product.
    [[nodiscard]] std::uint64_t depth64(char side) const {
        require_c();
        return std::uint64_t(lanes(side)) * lane_skew(side) / element_stride();
    }

private:
    static std::size_t side_index(char side) {
        if (side == 'A') return 0;
        if (side == 'B') return 1;
        throw std::invalid_argument(std::string("schedule: side '") + side + "', A or B");
    }
    void require_c() const {
        if (!holds_c())
            throw std::logic_error("schedule: the Streamer's timing is derived for a map that holds C in place (" +
                                   map.name + " holds " + (stationary ? std::string(1, stationary) : "none") + ")");
    }
};

inline std::string to_string(const Vec3& v) {
    return "(" + std::to_string(v[0]) + ", " + std::to_string(v[1]) + ", " + std::to_string(v[2]) + ")";
}
inline std::string to_string(const Vec2& v) { return "(" + std::to_string(v[0]) + ", " + std::to_string(v[1]) + ")"; }

// The map's derivation on an R x C array with `links`, or a refusal naming the dependence, the vector or the flow.
inline ScheduleDerivation derive(const SpaceTimeMap& map, const Rdg& rdg, std::uint32_t R, std::uint32_t C,
                                 const Links& links) {
    const std::string at = "schedule: map " + map.name + ", tau = " + to_string(map.tau) + ", u = " + to_string(map.proj);
    if (R == 0 || C == 0)
        throw std::invalid_argument(at + ": an array of " + std::to_string(R) + " x " + std::to_string(C) + " PEs");
    const std::array<Vec3, 3> d{rdg.a, rdg.b, rdg.c};
    const std::array<const char*, 3> name{"d_a", "d_b", "d_c"};
    const std::array<const std::vector<Vec2>*, 3> allowed{&links.a, &links.b, &links.c};
    for (std::size_t o = 0; o < 3; ++o) {
        const std::int64_t t = dot64(map.tau, d[o]);
        if (t == 0)
            throw std::invalid_argument(at + ": tau . " + name[o] + " = 0 for " + name[o] + " = " + to_string(d[o]) +
                                        ", a broadcast: the value reaches every point along it in one clock");
        if (t < 0)
            throw std::invalid_argument(at + ": tau . " + name[o] + " = " + std::to_string(t) + " for " + name[o] +
                                        " = " + to_string(d[o]) + ": a value used before it is made");
    }
    if (dot64(map.tau, map.proj) == 0)
        throw std::invalid_argument(at + ": tau . u = 0: two points on one PE share a clock");
    const std::array<Vec3, 2> S = projection(map.proj);
    ScheduleDerivation r;
    r.map = map;
    r.rows = R;
    r.cols = C;
    for (std::size_t o = 0; o < 3; ++o) {
        Flow& f = r.flow[o];
        f.step = {dot(S[0], d[o]), dot(S[1], d[o])};
        f.clocks_a_hop = dot64(map.tau, d[o]);
        if (std::find(allowed[o]->begin(), allowed[o]->end(), f.step) == allowed[o]->end())
            throw std::invalid_argument(at + ": operand " + std::string(1, char('A' + o)) + " flows " +
                                        to_string(f.step) + " (S . " + name[o] +
                                        "), which the array's links do not carry");
        if (f.stationary()) r.stationary = char('A' + o);
    }
    if (r.holds_c()) {
        for (const char side : {'A', 'B'}) {
            if ((std::uint64_t(r.lanes(side)) * r.lane_skew(side)) % r.element_stride() != 0)
                throw std::invalid_argument(at + ": no lane depth on the " + std::string(1, side) +
                                            " side takes every read clock once (lanes x skew is not a multiple of "
                                            "the element stride)");
            if (r.depth64(side) > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument(at + ": the " + std::string(1, side) + " side's lane depth, " +
                                            std::to_string(r.depth64(side)) + " vectors, is above 2^32 - 1");
        }
    }
    return r;
}

}  // namespace sw::kpu::schedule
