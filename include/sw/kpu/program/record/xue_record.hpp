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
// the occupancy at the bin's end.
//
// SPARSE ROWS (#715). Every resource closes every cycle of its domain, so a resource's T in a bin is its
// domain's: the CLOCKS table holds each domain's cycles in each bin (none where the domain had no edge).
// A resource has a row only in a bin where it did something: an arrival, a completion, a busy or stalled
// cycle, an occupancy integral, or an occupancy at the bin's end other than the last bin's. A bin with no
// row is idle for its domain's cycles, with nothing held: T = idle = the clock's cycles, every other count
// 0, the occupancy unchanged. counts() sums a window that way. A run's resources are idle most of the
// time, so this keeps the record in proportion to what the run did, not to resources x bins.
//
// THE PYRAMID. Level 0 is the bins; level k's bin b sums level 0's bins [b * 2^k, (b + 1) * 2^k), the
// clocks as well as the rows: a level-k row's T and idle count its absent bins' idle cycles too, and a
// level-k bin has no row only where every bin under it has none. Every
// count is a sum, and `occupancy_end` is the last covered row's, so each level is exact, not an average,
// and a window's laws (X = C/T, U = B/T, S = B/C, N = Q/T, R = Q/C) come from its summed counts. The top
// level has one bin per resource: the run's totals.
//
// STATE RUNS (step 3a, §3.3). Optional: each component's one state a cycle (busy, stalled by cause, idle;
// counters.hpp), as runs, one row each time it changes, so a view can draw a resource's cycles exactly.
// A run is [from_ps, to_ps) and `cycles` long; recorded only inside [states_from_ps, states_to_ps) when
// the run bounded them (a long run's window; §8 Q4). Links have no state, so no runs.
//
// The container is columnar.hpp's: `manifest.json`, level 0's rows and clocks, `rows.bin` and
// `clocks.bin`, and the runs' `states.bin`. Version 4 (#715): only level 0 is stored; the coarser
// levels are sums of it, so a reader builds them (read_xue calls build_pyramid, and the debug server
// builds each level the first time a window asks for it). Every column is unsigned, at the narrowest
// width that holds it in its table (u8, u16, u32 or u64), and a row stores no T and no idle, which the
// reader computes from the clocks. Every row and clock is in a bin of the run, at most end_ps / bin_ps,
// so the top level is one bin. Version 3 stored every level; version 2 stored T and idle, every column
// 64 bits wide; version 1 had no clocks and a row for every bin.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::program::record {

inline constexpr std::uint32_t kXueVersion = 4;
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

    // A domain's cycles in one bin (only bins in which it had an edge).
    struct Clock {
        std::uint32_t domain = 0;
        std::uint64_t bin = 0;
        std::uint64_t cycles = 0;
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
    std::vector<std::vector<Clock>> clocks;  // clocks[k]: level k's, sorted by (domain, bin)

    // Level k from level 0, for every k until one bin covers the run (computes levels[1..] and clocks[1..]).
    void build_pyramid();
    // Domain d's cycles in level k's bins [b0, b1).
    [[nodiscard]] std::uint64_t domain_cycles(std::size_t k, std::uint32_t d, std::uint64_t b0, std::uint64_t b1) const;
    // Domain d's cycles in level k's bin b, exactly: no [b, b + 1), which wraps at the last bin (#719's review).
    [[nodiscard]] std::uint64_t clock_at(std::size_t k, std::uint32_t d, std::uint64_t b) const;
    // Resource r's counts over level k's bins [b0, b1), its absent bins counted idle: T and idle from its
    // domain's clock, the rest summed from its rows, and occupancy_end its last row's before b1 (0: none).
    // `bin` is b0.
    [[nodiscard]] Row counts(std::size_t k, std::uint32_t r, std::uint64_t b0, std::uint64_t b1) const;
};

inline std::uint64_t XueRecord::domain_cycles(std::size_t k, std::uint32_t d, std::uint64_t b0, std::uint64_t b1) const {
    if (k >= clocks.size()) throw std::out_of_range("XueRecord: no clocks at level " + std::to_string(k));
    const std::vector<Clock>& c = clocks[k];
    auto it = std::lower_bound(c.begin(), c.end(), std::make_pair(d, b0), [](const Clock& x, const auto& key) {
        return x.domain != key.first ? x.domain < key.first : x.bin < key.second;
    });
    std::uint64_t n = 0;
    for (; it != c.end() && it->domain == d && it->bin < b1; ++it) n += it->cycles;
    return n;
}

inline std::uint64_t XueRecord::clock_at(std::size_t k, std::uint32_t d, std::uint64_t b) const {
    if (k >= clocks.size()) throw std::out_of_range("XueRecord: no clocks at level " + std::to_string(k));
    const std::vector<Clock>& c = clocks[k];
    const auto it = std::lower_bound(c.begin(), c.end(), std::make_pair(d, b), [](const Clock& x, const auto& key) {
        return x.domain != key.first ? x.domain < key.first : x.bin < key.second;
    });
    return it != c.end() && it->domain == d && it->bin == b ? it->cycles : 0;
}

inline XueRecord::Row XueRecord::counts(std::size_t k, std::uint32_t r, std::uint64_t b0, std::uint64_t b1) const {
    if (k >= levels.size()) throw std::out_of_range("XueRecord: no level " + std::to_string(k));
    if (r >= resources.size()) throw std::out_of_range("XueRecord: no resource " + std::to_string(r));
    const std::vector<Row>& L = levels[k];
    const auto before = [](const Row& x, const std::pair<std::uint32_t, std::uint64_t>& key) {
        return x.resource != key.first ? x.resource < key.first : x.bin < key.second;
    };
    Row out;
    out.resource = r;
    out.bin = b0;
    const auto first = std::lower_bound(L.begin(), L.end(), std::make_pair(r, std::uint64_t{0}), before);
    auto it = std::lower_bound(first, L.end(), std::make_pair(r, b0), before);
    if (it != first) out.occupancy_end = std::prev(it)->occupancy_end;   // held since its last row
    std::uint64_t stalled = 0;
    for (; it != L.end() && it->resource == r && it->bin < b1; ++it) {
        out.arrivals += it->arrivals;
        out.completions += it->completions;
        out.busy += it->busy;
        for (std::size_t s = 0; s < kXueStalls; ++s) out.stalls[s] += it->stalls[s];
        out.occupancy += it->occupancy;
        out.occupancy_end = it->occupancy_end;
    }
    for (const std::uint64_t s : out.stalls) stalled += s;
    out.cycles = domain_cycles(k, resources[r].domain, b0, b1);
    out.idle = out.cycles - out.busy - stalled;   // a component: one state a cycle; a link: busy or idle
    return out;
}

// Write `rec`'s level 0 to `dir` (created if absent); read one back, its pyramid built. Throws RecordError
// on a malformed or unreadable bundle, or one of another version.
void write_xue(const XueRecord& rec, const std::string& dir);
XueRecord read_xue(const std::string& dir);

inline void XueRecord::build_pyramid() {
    levels.resize(1);
    clocks.resize(1);
    for (const Row& r : levels[0])
        if (r.resource >= resources.size())
            throw std::invalid_argument("XueRecord: a row of resource " + std::to_string(r.resource) + ", past the " +
                                        std::to_string(resources.size()) + " resources");
    // One more level each time the last bin's index halves, until it is 0: no span to overflow.
    std::uint64_t last = bin_ps ? end_ps / bin_ps : 0;
    while (last > 0) {
        last /= 2;
        std::vector<Clock> clk;
        for (const Clock& c : clocks.back()) {   // sorted by (domain, bin): pairs are adjacent
            const std::uint64_t b = c.bin / 2;
            if (!clk.empty() && clk.back().domain == c.domain && clk.back().bin == b) clk.back().cycles += c.cycles;
            else clk.push_back({c.domain, b, c.cycles});
        }
        clocks.push_back(std::move(clk));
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
        // T and idle count the absent bins' idle cycles: from the clock, as counts() does.
        const std::size_t k = clocks.size() - 1;
        for (Row& n : next) {
            std::uint64_t stalled = 0;
            for (const std::uint64_t s : n.stalls) stalled += s;
            n.cycles = clock_at(k, resources[n.resource].domain, n.bin);
            n.idle = n.cycles - n.busy - stalled;
        }
        levels.push_back(std::move(next));
    }
}

}  // namespace sw::kpu::program::record
