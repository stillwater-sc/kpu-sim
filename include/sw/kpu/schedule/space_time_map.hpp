#pragma once
// ============================================================================
// include/sw/kpu/schedule/space_time_map.hpp
// A space-time map over a matmul's index space x = (i, j, k): the schedule vector τ gives each point its clock,
// t(x) = τ·x, and the projection direction u is the axis collapsed onto one PE (docs/plans/space-time-schedule.md).
//
// Promoted from the stream-signature layer (stream/stream_signature.hpp, which still uses it) so the cycle core
// can include it without the program model (#914, decision Q4). What a map implies for the array and the
// Streamer is schedule_derivation.hpp's.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Stillwater Supercomputing, Inc.
// ============================================================================

#include <array>
#include <cstdint>
#include <string>

namespace sw::kpu::schedule {

// 3-D integer vector over the matmul iteration axes (i, j, k).
using Vec3 = std::array<int, 3>;

inline int dot(const Vec3& a, const Vec3& b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
// The dot product in 64 bits: τ·d and τ·u for any int τ, which can overflow int (schedule_derivation.hpp).
inline std::int64_t dot64(const Vec3& a, const Vec3& b) {
    return std::int64_t(a[0]) * b[0] + std::int64_t(a[1]) * b[1] + std::int64_t(a[2]) * b[2];
}
// parallel (same or opposite direction) for the axis/[1,1,1] vectors we use.
inline bool parallel(const Vec3& a, const Vec3& b) {
    // cross product == 0
    return a[1]*b[2] - a[2]*b[1] == 0 &&
           a[2]*b[0] - a[0]*b[2] == 0 &&
           a[0]*b[1] - a[1]*b[0] == 0;
}

// ============================================================================
// SpaceTimeMap — schedule τ (time = τ·x) + projection u (collapsed/stationary axis).
// A variable with propagation direction e_V is stationary iff u ∥ e_V.
// ============================================================================
struct SpaceTimeMap {
    Vec3 tau  = {1, 1, 1};   // schedule vector
    Vec3 proj = {0, 0, 1};   // projection direction (which axis is projected out)
    std::string name = "output-stationary";

    static SpaceTimeMap output_stationary() { return {{1,1,1}, {0,0,1}, "output-stationary"}; }
    static SpaceTimeMap b_stationary()      { return {{1,1,1}, {1,0,0}, "weight(B)-stationary"}; }
    static SpaceTimeMap a_stationary()      { return {{1,1,1}, {0,1,0}, "A-stationary"}; }
    static SpaceTimeMap fully_streaming()   { return {{1,1,1}, {1,1,1}, "fully-streaming(hex)"}; }

    // schedule/projection aligned (τ ∥ u) → the contention-free hexagonal case.
    bool aligned() const { return parallel(tau, proj); }

    // The operand held stationary is the one whose propagation direction is ∥ u
    // (C for proj=k, B for proj=i, A for proj=j; "" when nothing is stationary/hex).
    std::string stationary_operand() const {
        if (proj == Vec3{1, 1, 1}) return "";
        if (proj == Vec3{0, 0, 1}) return "C";
        if (proj == Vec3{1, 0, 0}) return "B";
        if (proj == Vec3{0, 1, 0}) return "A";
        return "";
    }
};

}  // namespace sw::kpu::schedule
