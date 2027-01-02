#pragma once
// ============================================================================
// include/sw/kpu/cycle/system/schedule_rates.hpp
// What the array's schedule asks of the L2, beside what the deck's L2 gives it (#918; docs/plans/space-time-schedule.md
// §3.3-§3.4, step 6): computed from the deck before anything runs, so a run that will wait on its reads or its fills
// is named before it does.
//
// REQUIRED (schedule::ScheduleDerivation): while a command streams, each side reads lanes / (D·stride) vectors a clock,
// one L2 row each (os: 1 a side); and under double buffering, with no reuse, an operand's next tile must be filled
// while this one is read, its rows at the rate they are read (os: 1 row a clock an operand).
//
// PROVIDED (the deck's L2 and movers, the node's crossings, the machine's clocks), rows an array clock:
//   - reads: the L2's banks x read ports a clock of its own, scaled by f_L2 / f_array, shared by the two sides, and
//     at most the Streamer's crossing: its entries turn over once every `sync` L2 clocks (the synchronizer);
//   - a fill, per operand (each has its own BlockMover): the least of the mover's bus (bytes a clock / row bytes),
//     the L2's write ports (banks x write ports, scaled), and the mover's crossing into the L2, whose entries turn
//     over once every `sync` L2 clocks. A beat is seen at the L2's `sync`-th edge after its push, 4 to 8 array clocks
//     with the defaults, and its credit returns 2 array clocks after the L2 takes it: about 8 clocks a turnover, and
//     the formula takes exactly 8 (adding the credit's 2 on top would predict 0.4 rows a clock, a 64-row Move in 160
//     clocks or more; step 1b measured 130 to 150, its start-up included). With the defaults the crossing gives 0.5
//     rows a clock an operand;
//   - the fills together: the two operands' movers write through the same ports, so the two fills share banks x
//     write ports a clock (1 row an array clock on the defaults, against the 2 they need).
//
// A bound is a required rate above the provided one. It says the run will wait, not that it is wrong: the credits
// hold the schedule to the slower rate.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/mesh/l3_node.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>
#include <sw/kpu/schedule/schedule_derivation.hpp>

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace sw::kpu::cycle {

struct ScheduleRates {
    ::sw::kpu::schedule::ScheduleDerivation derivation;
    double reads_needed[2] = {0, 0};   // vectors a clock, A and B, while a command streams
    double reads_provided = 0;         // L2 rows a clock the Streamer can read, both sides together
    double fill_needed[2] = {0, 0};    // rows a clock an operand's next tile needs, A and B (double buffering, no reuse)
    double fill_provided = 0;          // rows a clock one operand's BlockMover can write into the L2
    double writes_provided = 0;        // rows a clock the L2's write ports take, both fills together
    std::string fill_limit;            // what sets fill_provided
    std::vector<std::string> bounds;   // each rate the schedule needs that the L2 does not give, in words

    // One line of rates and one a bound, for kpu-run's summary.
    [[nodiscard]] std::string describe(const std::string& indent = "  ") const {
        std::ostringstream o;
        const auto n = [](double x) {
            std::ostringstream s;
            s << std::setprecision(3) << x;
            return s.str();
        };
        const auto& m = derivation.map;
        o << indent << "schedule tau = " << ::sw::kpu::schedule::to_string(m.tau)
          << ", u = " << ::sw::kpu::schedule::to_string(m.proj) << " on " << derivation.rows << " x " << derivation.cols
          << ": reads A " << n(reads_needed[0]) << ", B " << n(reads_needed[1]) << " a clock (the L2 serves "
          << n(reads_provided) << "); fills A " << n(fill_needed[0]) << ", B " << n(fill_needed[1])
          << " rows a clock while a tile streams (the L2 fills " << n(fill_provided) << " an operand: " << fill_limit
          << "; its write ports take " << n(writes_provided) << " for both)\n";
        for (const std::string& b : bounds) o << indent << b << "\n";
        return o.str();
    }
};

// The schedule's rates and the deck's, for device `d`'s nodes (all alike), at the machine's clocks.
inline ScheduleRates schedule_rates(const program::platform::DeviceSpecification& d, double kpu_ghz = 1.0,
                                    double l2_ghz = 0.25, std::size_t sync = 2) {
    NodeConfig c = NodeConfig::from(d, 0);
    c.mover_l2_link = mover_crossing_entries(kpu_ghz, l2_ghz, sync);   // as the machine sizes it
    ScheduleRates r;
    r.derivation = c.array_schedule
                       ? *c.array_schedule
                       : ::sw::kpu::schedule::derive(::sw::kpu::schedule::SpaceTimeMap::output_stationary(),
                                                     ::sw::kpu::schedule::Rdg::matmul(), c.fabric_rows, c.fabric_cols,
                                                     ::sw::kpu::schedule::Links::pe_array());
    const double per_l2 = l2_ghz / kpu_ghz;                  // L2 clocks an array clock
    const double turnover = double(sync) / per_l2;           // array clocks a crossing's entries take to turn over
    for (int s = 0; s < 2; ++s) {
        const char side = s == 0 ? 'A' : 'B';
        r.reads_needed[s] = r.derivation.reads_per_clock(side);
        r.fill_needed[s] = r.derivation.fill_rows_per_clock(side);
    }
    // With bank groups (l2.hpp's BANK GROUPS), Design B's rule: A's tiles in one group and B's in another, so the two
    // sides are served by two groups' ports; without them, by every bank's.
    // Two groups when the L2 has them: an L2 of one group has only its banks (CodeRabbit's local review).
    const double serving = c.l2.group ? double(std::min(2 * c.l2.group, c.l2.banks)) : double(c.l2.banks);
    r.reads_provided = std::min(serving * c.l2.read_ports * per_l2, double(c.streamer_link) / turnover);
    // rows the bus fills a mover clock (the KPU's, as the ports' rows here are an array clock's): a row's beats, or
    // (a row narrower than the bus, #993) one row, the mover's one L2 write a clock
    const double bus = std::min(1.0, double(c.mover_bytes) / c.l2.row_bytes);
    const double ports = serving * c.l2.write_ports * per_l2;   // both fills', an operand's below
    const double own = (c.l2.group ? double(c.l2.group) : double(c.l2.banks)) * c.l2.write_ports * per_l2;
    // The machine sizes the crossing for a row a clock (mover_crossing_entries, above), so it binds only a NodeConfig
    // built with a shallower one.
    const double crossing = double(c.mover_l2_link) / turnover;
    r.fill_provided = std::min({bus, own, crossing});
    r.writes_provided = ports;
    std::ostringstream lim;
    if (r.fill_provided == crossing)
        lim << "the mover's crossing, " << c.mover_l2_link << " entries every " << sync << " L2 clocks";
    else if (r.fill_provided == bus)
        lim << (c.mover_bytes >= c.l2.row_bytes
                    ? "the mover's one L2 write a clock, a " + std::to_string(c.l2.row_bytes) + "-byte row of its " +
                          std::to_string(c.mover_bytes) + "-byte bus"
                    : "the mover's bus, " + std::to_string(c.mover_bytes) + " of a " + std::to_string(c.l2.row_bytes) +
                          "-byte row a clock");
    else
        lim << "the L2's write ports, " << (c.l2.group ? c.l2.group : c.l2.banks)
            << (c.l2.group ? " banks of its group x " : " banks x ") << c.l2.write_ports << " a clock of its own";
    r.fill_limit = lim.str();
    const auto n = [](double x) {
        std::ostringstream s;
        s << std::setprecision(3) << x;
        return s.str();
    };
    const double reads = r.reads_needed[0] + r.reads_needed[1];
    if (reads > r.reads_provided + 1e-9)
        r.bounds.push_back("read-bound: the two sides need " + n(reads) + " rows a clock, the L2 serves " +
                           n(r.reads_provided));
    for (int s = 0; s < 2; ++s)
        if (r.fill_needed[s] > r.fill_provided + 1e-9)
            r.bounds.push_back(std::string("fill-bound: ") + (s == 0 ? "A" : "B") + " needs " + n(r.fill_needed[s]) +
                               " row a clock while a tile streams, the L2 provides " + n(r.fill_provided) +
                               " (the commands wait for their tiles unless a tile is reused)");
    const double fills = r.fill_needed[0] + r.fill_needed[1];
    if (fills > r.writes_provided + 1e-9)
        r.bounds.push_back("fill-bound: the two fills need " + n(fills) + " rows a clock, the L2's write ports take " +
                           n(r.writes_provided));
    return r;
}

}  // namespace sw::kpu::cycle
