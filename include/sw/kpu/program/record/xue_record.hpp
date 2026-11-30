#pragma once
// ============================================================================
// include/sw/kpu/program/record/xue_record.hpp
// The XUE series record, `.xue` (docs/plans/debug-server-hierarchy-views.md §3.2, step 2): a run's
// operational-analysis counters (cycle/counters.hpp) kept per time bin instead of per run, per
// resource, so a view can roll them up the structure record's block tree over any window and drill
// down from the SoC to one resource.
//
// BINS. A bin is `bin_ps` picoseconds of the run, one time base across the clock domains (§8 Q3). An
// edge at time t counts in bin t / bin_ps, and each row holds the counts of the resource's own domain's
// cycles in the bin: T (`cycles`), A, C, B, the stalls by cause, idle, Q (the occupancy integral), and
// the occupancy at the bin's end. A bin in which a resource counted no cycle has no row: the table is
// sparse.
//
// THE PYRAMID. Level 0 is the bins; level k's bin b sums level 0's bins [b * 2^k, (b + 1) * 2^k). Every
// count is a sum, and `occupancy_end` is the last covered bin's, so each level is exact, not an average,
// and a window's laws (X = C/T, U = B/T, S = B/C, N = Q/T, R = Q/C) come from its summed counts. The top
// level has one bin per resource: the run's totals.
//
// STATE RUNS (step 3a, §3.3). Optional: each component's one state a cycle (busy, stalled by cause, idle;
// counters.hpp), as runs, one row each time it changes, so a view can draw a resource's cycles exactly.
// A run is [from_ps, to_ps) and `cycles` long; recorded only inside [states_from_ps, states_to_ps) when
// the run bounded them (a long run's window; §8 Q4). Links have no state, so no runs.
//
// The container is columnar.hpp's: `manifest.json`, one table per level, `level<k>.bin`, and the runs'
// `states.bin`.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace sw::kpu::program::record {

inline constexpr std::uint32_t kXueVersion = 1;
inline constexpr std::size_t kXueStalls = 5;   // cycle::kStallCauses, in its order

struct XueRecord {
    struct Domain {
        std::string name;
        double period_ps = 0;
    };
    struct Resource {
        std::string block;        // the structure record's block id (empty: the run named none)
        std::string name;         // the simulator's name
        std::uint32_t domain = 0;  // into domains
        bool link = false;
    };
    struct Row {
        std::uint32_t resource = 0;
        std::uint64_t bin = 0;
        std::uint64_t cycles = 0, arrivals = 0, completions = 0, busy = 0, idle = 0;
        std::array<std::uint64_t, kXueStalls> stalls{};
        std::uint64_t occupancy = 0;       // the integral over the bin (Q)
        // Held at the end of the resource's last cycle in the bin. A component's balances bin by bin
        // (the last bin's + A - C); a link's is sampled as its sender's cycles close, and a crossing's
        // receiver may pop after that within the bin, so a link balances at quiescence.
        std::uint64_t occupancy_end = 0;
    };

    struct StateRun {
        std::uint32_t resource = 0;
        std::uint64_t from_ps = 0, to_ps = 0;   // [from, to): its first cycle's edge to the edge after its last
        std::uint64_t cycles = 0;
        std::uint8_t state = 0;                 // cycle::State: idle 0, busy 1, stalled 2
        std::uint8_t cause = 0;                 // cycle::Stall, when stalled
    };

    std::uint64_t bin_ps = 0;
    std::uint64_t end_ps = 0;              // the run's last edge
    bool has_states = false;               // the runs were recorded
    std::uint64_t states_from_ps = 0, states_to_ps = 0;   // their window (to 0: to the end)
    std::vector<StateRun> states;          // sorted by (resource, from_ps)
    std::vector<std::string> stall_names;  // the causes, in the stalls' order
    std::vector<Domain> domains;
    std::vector<Resource> resources;
    std::vector<std::vector<Row>> levels;  // levels[0]: the bins; each level sorted by (resource, bin)

    // Level k from level 0, for every k until one bin covers the run (computes levels[1..]).
    void build_pyramid();
};

// Write `rec` to `dir` (created if absent); read one back. Throws RecordError on a malformed or
// unreadable bundle, or one of another version.
void write_xue(const XueRecord& rec, const std::string& dir);
XueRecord read_xue(const std::string& dir);

inline void XueRecord::build_pyramid() {
    levels.resize(1);
    // One more level each time the last bin's index halves, until it is 0: no span to overflow.
    std::uint64_t last = bin_ps ? end_ps / bin_ps : 0;
    while (last > 0) {
        last /= 2;
        const std::vector<Row>& prev = levels.back();
        std::vector<Row> next;
        for (const Row& r : prev) {   // sorted by (resource, bin): pairs are adjacent
            const std::uint64_t b = r.bin / 2;
            if (!next.empty() && next.back().resource == r.resource && next.back().bin == b) {
                Row& n = next.back();
                n.cycles += r.cycles;
                n.arrivals += r.arrivals;
                n.completions += r.completions;
                n.busy += r.busy;
                n.idle += r.idle;
                for (std::size_t k = 0; k < kXueStalls; ++k) n.stalls[k] += r.stalls[k];
                n.occupancy += r.occupancy;
                n.occupancy_end = r.occupancy_end;   // the later bin's
            } else {
                Row n = r;
                n.bin = b;
                next.push_back(n);
            }
        }
        levels.push_back(std::move(next));
    }
}

}  // namespace sw::kpu::program::record
