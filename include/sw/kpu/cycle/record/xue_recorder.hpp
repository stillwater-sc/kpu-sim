#pragma once
// ============================================================================
// include/sw/kpu/cycle/record/xue_recorder.hpp
// The cycle core's XUE series (docs/plans/debug-server-hierarchy-views.md §3.2, step 2): every
// component's and link's counters (counters.hpp), cut into bins of `bin_ps` picoseconds, into an .xue
// record (program/record/xue_record.hpp).
//
// HOW IT CUTS. It takes the simulator's step hook, which runs at the start of every step, before any
// edge at its time is taken. When a step's time falls in a later bin than the last, the recorder
// takes the difference between each counter and its value at the bin's start, and that is the bin's
// row: the counts of every edge in it, exactly. finish() closes the last bin, builds the pyramid,
// and returns the record.
//
// SPARSE ROWS (#715). Each bin also takes each domain's cycles in it, its clock. A resource that only
// idled through a bin, holding nothing, gets no row: its counts are its domain's clock, all idle. That
// rests on every resource closing every cycle of its domain (simulator.hpp's step), which each cut
// checks: a resource whose cycles in a bin are not its domain's is a logic_error.
//
// It only reads the counters: a run with it and without it is the same run (I2), and each resource's
// bins sum to its run totals (I3). One recorder at a time: the simulator has one step hook, and a second
// recorder is refused. A Simulator::reset() while it records is refused at the next step (a record never
// mixes two runs' counts). Domains must have distinct names, which the record keys them by. The machine is
// whole at the first step: a component or link added after it is refused (in the cycle hook, or by
// finish()), since the recorder indexed and baselined only those it found then.
//
// STATE RUNS (step 3a): with Options::states, it also takes the simulator's cycle hook and keeps each
// component's state as runs (xue_record.hpp), only inside [from_ps, to_ps) when given (§8 Q4).
//
// With states, its runs tile each component's cycles.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/counters.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/simulator.hpp>
#include <sw/kpu/program/record/xue_record.hpp>

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::cycle {

struct XueRecorderOptions {
    bool states = false;                 // record each component's state runs
    Picoseconds from_ps = 0, to_ps = 0;  // only cycles that start in [from, to); to 0: to the end
};

class XueRecorder {
public:
    static_assert(kStallCauses == program::record::kXueStalls, "the .xue record's stall causes are the counters'");

    using Options = XueRecorderOptions;

    XueRecorder(Simulator& sim, Picoseconds bin_ps, Options o = {}) : sim_(&sim), bin_(bin_ps), opt_(o) {
        if (bin_ps == 0) throw std::invalid_argument("cycle::XueRecorder: bins must be at least 1 ps");
        if (o.to_ps && o.to_ps <= o.from_ps) throw std::invalid_argument("cycle::XueRecorder: an empty state window");
        if (sim.has_step_hook())
            throw std::invalid_argument("cycle::XueRecorder: the simulator's step hook is taken (one recorder at a time)");
        if (o.states && sim.has_cycle_hook())
            throw std::invalid_argument("cycle::XueRecorder: the simulator's cycle hook is taken (one recorder at a time)");
        sim.set_step_hook([this](Picoseconds t) { on_step(t); });
        if (o.states)
            sim.set_cycle_hook([this](const Component& x, State s, Stall c, Picoseconds from, Picoseconds to) {
                on_cycle(x, s, c, from, to);
            });
    }
    ~XueRecorder() {
        if (sim_) {
            sim_->set_step_hook(nullptr);
            if (opt_.states) sim_->set_cycle_hook(nullptr);   // only the hook it installed
        }
    }
    XueRecorder(const XueRecorder&) = delete;
    XueRecorder& operator=(const XueRecorder&) = delete;

    // The record: the last bin closed, the pyramid built. The recorder detaches.
    program::record::XueRecord finish() {
        if (!started_) start();
        std::size_t now_counted = 0;
        sim_->for_each_counted([&](const std::string&, const std::string&, bool, const Counters&) { ++now_counted; });
        if (now_counted != counted_.size())
            throw std::logic_error("cycle::XueRecorder: " + std::to_string(now_counted - counted_.size()) +
                                   " components or links were added after recording started; their counts are not in the bins");
        cut(current_);
        rec_.end_ps = sim_->now();
        std::sort(rec_.clocks[0].begin(), rec_.clocks[0].end(), [](const auto& a, const auto& b) {
            return a.domain != b.domain ? a.domain < b.domain : a.bin < b.bin;
        });
        for (auto& level : rec_.levels)
            std::sort(level.begin(), level.end(), [](const auto& a, const auto& b) {
                return a.resource != b.resource ? a.resource < b.resource : a.bin < b.bin;
            });
        rec_.build_pyramid();
        if (opt_.states) {
            for (const auto& [i, run] : open_) rec_.states.push_back(run);
            std::sort(rec_.states.begin(), rec_.states.end(), [](const auto& a, const auto& b) {
                return a.resource != b.resource ? a.resource < b.resource : a.from_ps < b.from_ps;
            });
            rec_.has_states = true;
            rec_.states_from_ps = opt_.from_ps;
            rec_.states_to_ps = opt_.to_ps;
        }
        sim_->set_step_hook(nullptr);
        if (opt_.states) sim_->set_cycle_hook(nullptr);   // only the hook it installed
        sim_ = nullptr;
        return std::move(rec_);
    }

private:
    void on_step(Picoseconds t) {
        if (!started_) start();
        if (t < last_t_)
            throw std::logic_error("cycle::XueRecorder: the simulator was reset while it recorded (a step at " +
                                   std::to_string(t) + " ps after one at " + std::to_string(last_t_) + ")");
        last_t_ = t;
        const std::uint64_t b = t / bin_;
        if (b != current_) {
            cut(current_);
            current_ = b;
        }
    }

    // One component's cycle: it extends the component's open run, or closes it and opens another.
    void on_cycle(const Component& x, State s, Stall cause, Picoseconds from, Picoseconds to) {
        if (!started_) start();
        if (from < opt_.from_ps || (opt_.to_ps && from >= opt_.to_ps)) return;
        const auto at = index_.find(&x);
        if (at == index_.end())
            throw std::logic_error("cycle::XueRecorder: component " + x.name() +
                                   " was added after recording started; the recorder indexes the machine at its first step");
        const std::uint32_t i = at->second;
        const std::uint8_t st = static_cast<std::uint8_t>(s);
        const std::uint8_t ca = s == State::Stalled ? static_cast<std::uint8_t>(cause) : 0;
        auto it = open_.find(i);
        if (it != open_.end() && it->second.state == st && it->second.cause == ca && it->second.to_ps == from) {
            it->second.to_ps = to;
            ++it->second.cycles;
            return;
        }
        if (it != open_.end()) rec_.states.push_back(it->second);
        open_[i] = program::record::XueRecord::StateRun{i, from, to, 1, st, ca};
    }

    // The resources, their domains and their counts at the start: components, then links.
    void start() {
        started_ = true;
        rec_.bin_ps = bin_;
        for (std::size_t s = 0; s < kStallCauses; ++s) rec_.stall_names.push_back(to_string(static_cast<Stall>(s)));
        std::map<std::string, std::uint32_t> domain;
        sim_->for_each_domain([&](const std::string& name, double period_ps, Cycle) {
            if (domain.count(name))
                throw std::invalid_argument("cycle::XueRecorder: two clock domains named " + name +
                                            "; the record keys domains by name");
            domain[name] = static_cast<std::uint32_t>(rec_.domains.size());
            rec_.domains.push_back({name, period_ps});
        });
        sim_->for_each_component([&](const Component& x) {
            index_[&x] = static_cast<std::uint32_t>(rec_.resources.size());
            rec_.resources.push_back({x.block(), x.name(), domain.at(x.domain().name()), false});
            counted_.push_back(&x.counts());
        });
        sim_->for_each_link([&](const LinkBase& l) {
            std::string block;
            if (l.from() && !l.from()->block().empty()) block = l.from()->block() + "/link[" + l.name() + "]";
            rec_.resources.push_back({block, l.name(), domain.at(l.domain().name()), true});
            counted_.push_back(&l.counts());
        });
        last_.resize(counted_.size());
        for (std::size_t i = 0; i < counted_.size(); ++i) last_[i] = *counted_[i];
        for (const auto& r : rec_.resources) domain_of_.push_back(r.domain);
        clock_last_ = domain_cycles();
        rec_.levels.assign(1, {});
        rec_.clocks.assign(1, {});
    }

    // Every domain's cycles clocked so far, in the record's domain order.
    std::vector<Cycle> domain_cycles() const {
        std::vector<Cycle> c;
        sim_->for_each_domain([&](const std::string&, double, Cycle n) { c.push_back(n); });
        return c;
    }

    // Bin b's clocks, each domain's cycles in it; and its rows, each resource's counts since the bin's
    // start, where it did more than idle (xue_record.hpp's sparse rows).
    void cut(std::uint64_t b) {
        const std::vector<Cycle> clock = domain_cycles();
        if (clock.size() != rec_.domains.size())
            throw std::logic_error("cycle::XueRecorder: a clock domain was added after recording started");
        for (std::size_t d = 0; d < clock.size(); ++d)
            if (clock[d] != clock_last_[d])
                rec_.clocks[0].push_back({static_cast<std::uint32_t>(d), b, clock[d] - clock_last_[d]});
        for (std::size_t i = 0; i < counted_.size(); ++i) {
            const Counters& now = *counted_[i];
            const Counters& was = last_[i];
            const std::uint32_t d = domain_of_[i];
            if (now.cycles - was.cycles != clock[d] - clock_last_[d])
                throw std::logic_error("cycle::XueRecorder: " + rec_.resources[i].name + " closed " +
                                       std::to_string(now.cycles - was.cycles) + " cycles in bin " + std::to_string(b) +
                                       ", its domain " + std::to_string(clock[d] - clock_last_[d]) +
                                       "; a bin's absent rows count its domain's cycles idle");
            const bool idled = now.arrivals == was.arrivals && now.completions == was.completions && now.busy == was.busy &&
                               now.stalls == was.stalls && now.occupancy_integral == was.occupancy_integral &&
                               now.occupancy == was.occupancy;
            if (idled) {
                last_[i] = now;   // its idle cycles: the clock's, which counts() puts back
                continue;
            }
            program::record::XueRecord::Row r;
            r.resource = static_cast<std::uint32_t>(i);
            r.bin = b;
            r.cycles = now.cycles - was.cycles;
            r.arrivals = now.arrivals - was.arrivals;
            r.completions = now.completions - was.completions;
            r.busy = now.busy - was.busy;
            r.idle = now.idle - was.idle;
            for (std::size_t s = 0; s < kStallCauses; ++s) r.stalls[s] = now.stalls[s] - was.stalls[s];
            r.occupancy = now.occupancy_integral - was.occupancy_integral;
            r.occupancy_end = now.occupancy;
            rec_.levels[0].push_back(r);
            last_[i] = now;
        }
        clock_last_ = clock;
    }

    Simulator* sim_;
    Picoseconds bin_;
    Options opt_;
    std::map<const Component*, std::uint32_t> index_;                     // a component's resource
    std::map<std::uint32_t, program::record::XueRecord::StateRun> open_;  // each component's current run
    bool started_ = false;
    std::uint64_t current_ = 0;
    Picoseconds last_t_ = 0;
    std::vector<const Counters*> counted_;   // each resource's live counts
    std::vector<Counters> last_;             // each resource's counts at the current bin's start
    std::vector<std::uint32_t> domain_of_;  // each resource's domain
    std::vector<Cycle> clock_last_;         // each domain's cycles at the current bin's start
    program::record::XueRecord rec_;
};

}  // namespace sw::kpu::cycle
