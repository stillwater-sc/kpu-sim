// ============================================================================
// tests/timing/test_slot_pool.cpp
// Each L2 slot is always in exactly one state, FREE, OWNED, READY or READING, and a transition from the wrong
// state is a SlotFault by name (docs/plans/slot-credits-at-lca.md §3.4, §6; #387 step 3b). The mesh machine's L2
// (cycle/compute/l2.hpp) keeps its slots in a SlotPool. The flat L-CA's tag-CAM and driver cases retired with it
// (the one-format migration's M5-2e).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <sw/kpu/timing/slot_pool.hpp>

using namespace sw::kpu::timing;
using Catch::Matchers::ContainsSubstring;

namespace {

TileID tile(int ti, int tj, sw::kpu::isa::MatrixID m = sw::kpu::isa::MatrixID::A) {
    TileID t;
    t.matrix = m;
    t.ti = static_cast<decltype(t.ti)>(ti);
    t.tj = static_cast<decltype(t.tj)>(tj);
    return t;
}

}  // namespace

TEST_CASE("SlotPool: a slot's life is FREE, OWNED, READY, READING, READY, FREE", "[timing][slots]") {
    SlotPool p(2);
    const TileID a = tile(0, 0);
    CHECK(p.state(0) == SlotPool::State::Free);
    p.acquire(0, a);
    CHECK(p.state(0) == SlotPool::State::Owned);
    CHECK(p.owner(0) == a);
    p.signal(0, a);
    CHECK(p.state(0) == SlotPool::State::Ready);
    p.take(0, a);
    p.take(0, a);                               // two consumers of one copy may overlap
    CHECK(p.state(0) == SlotPool::State::Reading);
    CHECK(p.readers(0) == 2);
    p.done(0, a);
    CHECK(p.state(0) == SlotPool::State::Reading);
    p.done(0, a);
    CHECK(p.state(0) == SlotPool::State::Ready);
    p.release(0, a);
    CHECK(p.state(0) == SlotPool::State::Free);
    CHECK(p.all_free());
    CHECK(p.acquires() == 1);
    CHECK(p.releases() == 1);
}

TEST_CASE("SlotPool: a transition from the wrong state is a fault, by name", "[timing][slots]") {
    SlotPool p(2);
    const TileID a = tile(0, 0), b = tile(0, 1);
    CHECK_THROWS_WITH(p.signal(0, a), ContainsSubstring("L2 slot 0: SIGNAL by") && ContainsSubstring("from FREE"));
    CHECK_THROWS_WITH(p.release(0, a), ContainsSubstring("RELEASE") && ContainsSubstring("from FREE"));
    CHECK_THROWS_WITH(p.take(0, a), ContainsSubstring("TAKE") && ContainsSubstring("from FREE"));
    p.acquire(0, a);
    CHECK_THROWS_WITH(p.acquire(0, b), ContainsSubstring("ACQUIRE") && ContainsSubstring("from OWNED") &&
                                           ContainsSubstring("held by " + a.to_string()));
    CHECK_THROWS_WITH(p.signal(0, b), ContainsSubstring("but " + a.to_string() + " holds it"));
    CHECK_THROWS_WITH(p.release(0, a), ContainsSubstring("from OWNED"));      // not landed yet
    p.signal(0, a);
    p.take(0, a);
    CHECK_THROWS_WITH(p.release(0, a), ContainsSubstring("from READING"));    // a consumer is reading it
    CHECK_THROWS_WITH(p.acquire(5, a), ContainsSubstring("past the program's 2 slots"));
}
