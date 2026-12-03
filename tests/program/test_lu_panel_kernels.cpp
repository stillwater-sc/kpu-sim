// ============================================================================
// tests/program/test_lu_panel_kernels.cpp
// L-B's kernels for the diagonal tile, written to the panel unit's algorithms (docs/plans/lu-at-lca.md §3.4,
// step 5a): getrf's fused update and true-divide multipliers (Q9, Q10), and the triangles' inverses,
// trtri_lower and trtri_upper. The panel unit (step 5b) is tested bit for bit against these.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>

#include <sw/kpu/program/tile_kernels.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

using namespace sw::kpu::program;

namespace {

constexpr Dim T = 16;

std::vector<float> random_tile(std::uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<float> v(std::size_t(T) * T);
    for (float& x : v) x = u(g);
    return v;
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!same_bits(a[i], b[i])) return false;
    return true;
}

// getrf by L-B's kernel (LuDiagFactor) on one T x T fp32 tile: the factors, and the swaps.
std::pair<std::vector<float>, std::vector<std::pair<Dim, Dim>>> getrf(const std::vector<float>& a) {
    TileProgram prog("getrf");
    TensorOperand o("z", T, T, T, T);
    o.values = a;
    prog.add_operand(o);
    TileOp op;
    op.kind = TileOpKind::LuDiagFactor;
    op.outputs = {TileCoord{"z", 0, 0}};
    op.pivot_slot = 0;
    TileKernelState st;
    apply(prog, op, st);
    return {prog.operand("z").values, st.pivots[0]};
}

// §3.4's getrf, column by column, as the panel unit computes it: the scan, the swap, the multipliers by a
// true divide, the update fused.
std::vector<float> getrf_by_definition(std::vector<float> a) {
    auto at = [&](Dim r, Dim c) -> float& { return a[std::size_t(r) * T + c]; };
    for (Dim d = 0; d < T; ++d) {
        Dim best = d;
        float bestval = std::fabs(at(d, d));
        for (Dim r = d + 1; r < T; ++r)
            if (std::fabs(at(r, d)) > bestval) { bestval = std::fabs(at(r, d)); best = r; }
        if (best != d)
            for (Dim c = 0; c < T; ++c) std::swap(at(d, c), at(best, c));
        const float p = at(d, d);
        if (p == 0.0f) continue;
        for (Dim r = d + 1; r < T; ++r) {
            const float f = at(r, d) / p;
            at(r, d) = f;
            for (Dim c = d + 1; c < T; ++c) at(r, c) = std::fma(-f, at(d, c), at(r, c));
        }
    }
    return a;
}

// The same, with the update rounded twice (the product, then the difference): what Q9 refused. volatile keeps
// any compiler from contracting it.
std::vector<float> getrf_unfused(std::vector<float> a) {
    auto at = [&](Dim r, Dim c) -> float& { return a[std::size_t(r) * T + c]; };
    for (Dim d = 0; d < T; ++d) {
        Dim best = d;
        float bestval = std::fabs(at(d, d));
        for (Dim r = d + 1; r < T; ++r)
            if (std::fabs(at(r, d)) > bestval) { bestval = std::fabs(at(r, d)); best = r; }
        if (best != d)
            for (Dim c = 0; c < T; ++c) std::swap(at(d, c), at(best, c));
        const float p = at(d, d);
        if (p == 0.0f) continue;
        for (Dim r = d + 1; r < T; ++r) {
            const float f = at(r, d) / p;
            at(r, d) = f;
            for (Dim c = d + 1; c < T; ++c) {
                volatile float prod = f * at(d, c);
                at(r, c) = at(r, c) - prod;
            }
        }
    }
    return a;
}

// L (unit lower) and U (upper) of a factored tile, as dense T x T matrices.
std::vector<float> unit_lower(const std::vector<float>& lu) {
    std::vector<float> l(lu.size(), 0.0f);
    for (Dim r = 0; r < T; ++r)
        for (Dim c = 0; c <= r; ++c) l[std::size_t(r) * T + c] = r == c ? 1.0f : lu[std::size_t(r) * T + c];
    return l;
}
std::vector<float> upper(const std::vector<float>& lu) {
    std::vector<float> u(lu.size(), 0.0f);
    for (Dim r = 0; r < T; ++r)
        for (Dim c = r; c < T; ++c) u[std::size_t(r) * T + c] = lu[std::size_t(r) * T + c];
    return u;
}
// max |A . B - I|, in double.
double off_identity(const std::vector<float>& a, const std::vector<float>& b) {
    double worst = 0.0;
    for (Dim i = 0; i < T; ++i)
        for (Dim j = 0; j < T; ++j) {
            double s = 0.0;
            for (Dim k = 0; k < T; ++k) s += double(a[std::size_t(i) * T + k]) * double(b[std::size_t(k) * T + j]);
            if (!std::isfinite(s)) return std::numeric_limits<double>::infinity();   // std::max would keep worst
            worst = std::max(worst, std::fabs(s - (i == j ? 1.0 : 0.0)));
        }
    return worst;
}
// A factored tile with a well-conditioned U: getrf of a diagonally dominant tile.
std::vector<float> factored(std::uint32_t seed) {
    std::vector<float> a = random_tile(seed);
    for (Dim d = 0; d < T; ++d) a[std::size_t(d) * T + d] += 4.0f;
    return getrf(a).first;
}

}  // namespace

TEST_CASE("getrf's update is fused, its multipliers a true divide (Q9, Q10)", "[lu][panel][kernels]") {
    bool fused_differs = false;
    for (std::uint32_t seed = 1; seed <= 8; ++seed) {
        const std::vector<float> a = random_tile(seed);
        const std::vector<float> got = getrf(a).first;
        CHECK(same_bits(got, getrf_by_definition(a)));
        fused_differs = fused_differs || !same_bits(got, getrf_unfused(a));
    }
    // The test can tell the two apart: on these tiles, a separately rounded update gives other bits.
    CHECK(fused_differs);
}

TEST_CASE("getrf's pivot search is L-B's scan: the largest, the lowest on a tie, a NaN only in its own row",
          "[lu][panel][kernels]") {
    std::vector<float> a = random_tile(11, 0.0f, 0.5f);
    SECTION("a tie takes the lower row") {
        a[std::size_t(3) * T] = -2.0f;
        a[std::size_t(9) * T] = 2.0f;
        CHECK(getrf(a).second.front() == std::pair<Dim, Dim>{0, 3});
    }
    SECTION("a NaN below the diagonal is never chosen") {
        a[std::size_t(1) * T] = 1.0f;
        a[std::size_t(2) * T] = std::numeric_limits<float>::quiet_NaN();
        a[std::size_t(3) * T] = 5.0f;   // a tree that lets the NaN win its pair would pick row 1
        CHECK(getrf(a).second.front() == std::pair<Dim, Dim>{0, 3});
    }
    SECTION("a NaN in the diagonal row is kept") {
        a[0] = std::numeric_limits<float>::quiet_NaN();
        a[std::size_t(5) * T] = 9.0f;
        const auto swaps = getrf(a).second;
        CHECK((swaps.empty() || swaps.front().first != 0));
    }
}

TEST_CASE("the residual check reports a NaN entry as infinitely wrong", "[lu][panel][kernels]") {
    std::vector<float> id(std::size_t(T) * T, 0.0f);
    for (Dim d = 0; d < T; ++d) id[std::size_t(d) * T + d] = 1.0f;
    CHECK(off_identity(id, id) == 0.0);
    std::vector<float> bad = id;
    bad[T - 1] = std::numeric_limits<float>::quiet_NaN();
    CHECK(std::isinf(off_identity(id, bad)));
}

TEST_CASE("trtri_lower is L's inverse, read below the diagonal only", "[lu][panel][kernels]") {
    for (std::uint32_t seed = 1; seed <= 4; ++seed) {
        const std::vector<float> lu = factored(seed);
        const std::vector<float> x = trtri_lower(lu, T);
        CHECK(off_identity(unit_lower(lu), x) < 1e-5);
        for (Dim r = 0; r < T; ++r) {
            CHECK(same_bits(x[std::size_t(r) * T + r], 1.0f));                // a unit diagonal, exactly
            for (Dim c = r + 1; c < T; ++c) CHECK(same_bits(x[std::size_t(r) * T + c], 0.0f));   // +0 above it
        }
        // U's half of the tile is not read.
        std::vector<float> other = lu;
        for (Dim r = 0; r < T; ++r)
            for (Dim c = r; c < T; ++c) other[std::size_t(r) * T + c] = 7.0f;
        CHECK(same_bits(trtri_lower(other, T), x));
    }
}

TEST_CASE("trtri_upper is U's inverse, read on and above the diagonal only", "[lu][panel][kernels]") {
    for (std::uint32_t seed = 1; seed <= 4; ++seed) {
        const std::vector<float> lu = factored(seed);
        const std::vector<float> y = trtri_upper(lu, T);
        CHECK(off_identity(upper(lu), y) < 1e-5);
        for (Dim r = 1; r < T; ++r)
            for (Dim c = 0; c < r; ++c) CHECK(y[std::size_t(r) * T + c] == 0.0f);   // zero below the diagonal
        std::vector<float> other = lu;
        for (Dim r = 1; r < T; ++r)
            for (Dim c = 0; c < r; ++c) other[std::size_t(r) * T + c] = 7.0f;
        CHECK(same_bits(trtri_upper(other, T), y));
    }
}

TEST_CASE("trtri_upper of a singular U gives IEEE infinities and NaNs, not an error", "[lu][panel][kernels]") {
    std::vector<float> lu = factored(5);
    lu[std::size_t(T - 1) * T + (T - 1)] = 0.0f;
    const std::vector<float> y = trtri_upper(lu, T);
    CHECK(std::isinf(y[std::size_t(T - 1) * T + (T - 1)]));   // 1 / 0
    CHECK(std::isnan(y[std::size_t(T - 1) * T]));             // 0 / 0: every lane divides
}

TEST_CASE("trtri refuses a tile that is not T x T", "[lu][panel][kernels]") {
    CHECK_THROWS(trtri_lower(std::vector<float>(10), T));
    CHECK_THROWS(trtri_upper(std::vector<float>(10), T));
}
