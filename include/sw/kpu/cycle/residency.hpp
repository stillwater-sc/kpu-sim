#pragma once
// ============================================================================
// include/sw/kpu/cycle/residency.hpp
// A slot pool's residencies, as the pool keeps them (#1023, step 4b of docs/plans/station-view-and-dependency-flows.md,
// §3.1): each tile a slot held, from the clock it arrived to the clock its release freed the slot.
//
// A residency opens where the pool's counters accept the tile (an L2 slot's ACQUIRE, an L3 slot's first beat or its
// placement) and closes where they complete it (the L2's Release, the L3 slot's last read). So the residencies live
// at a clock are the pool's occupancy at that clock, the count xue/ records: the Station view's tiles and xue's counts
// cannot disagree. Nothing here is derived after the run from the events: an event says when a move ended, not when
// its slot was taken or freed.
//
// Each residency keeps the item whose write made it READY (its writer) and the consumer whose release freed it (its
// reader), as cause.hpp's references, so the run's writer (machine_dflow.hpp) joins both to their events. A merge (the
// L2's REACQUIRE) rewrites the tile in its slot: the residency continues, READY again at the merge's last row, and its
// writer is the merge's.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/cause.hpp>
#include <sw/kpu/cycle/time.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::cycle {

struct Residency {
    std::uint32_t slot = 0;
    std::uint64_t tile = 0;              // the machine's tile tag (the layout key)
    Cycle arrived = 0;                   // the clock the pool accepted it
    std::optional<Cycle> ready;          // the clock it was whole, READY (none: it never was); the L3's, the first
                                         // clock its readers see it
    std::optional<Cycle> released;       // the clock its release freed the slot (none: held to the end of the run)
    EventRef writer{};                   // the item whose last write made it READY (none: placed, or unrecorded)
    EventRef reader{};                   // the consumer whose release freed it (none: no consumer, or unrecorded)
};

// The residencies of one pool, in the order they opened. A slot has at most one open at a time.
class ResidencyLog {
public:
    void open(std::uint32_t slot, std::uint64_t tile, Cycle now) {
        if (open_.size() <= slot) open_.resize(slot + 1, kNone);
        if (open_[slot] != kNone)
            throw std::logic_error("residency: slot " + std::to_string(slot) + " opened while it holds a tile");
        open_[slot] = all_.size();
        all_.push_back({slot, tile, now, std::nullopt, std::nullopt, {}, {}});
    }
    void ready(std::uint32_t slot, Cycle at, EventRef writer) {
        Residency& r = live(slot, "made ready");
        r.ready = at;
        r.writer = writer;
    }
    void close(std::uint32_t slot, Cycle now, EventRef reader) {
        Residency& r = live(slot, "released");
        r.released = now;
        r.reader = reader;
        open_[slot] = kNone;
    }
    [[nodiscard]] const std::vector<Residency>& all() const { return all_; }
    void clear() {
        all_.clear();
        open_.clear();
    }

private:
    static constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
    Residency& live(std::uint32_t slot, const char* what) {
        if (slot >= open_.size() || open_[slot] == kNone)
            throw std::logic_error(std::string("residency: slot ") + std::to_string(slot) + " " + what + " holding no tile");
        return all_[open_[slot]];
    }
    std::vector<Residency> all_;
    std::vector<std::size_t> open_;   // by slot: its open residency in all_
};

}  // namespace sw::kpu::cycle
