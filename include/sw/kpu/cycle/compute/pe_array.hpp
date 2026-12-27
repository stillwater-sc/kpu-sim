#pragma once
// ============================================================================
// include/sw/kpu/cycle/compute/pe_array.hpp
// The PE array on the cycle core (#544; docs/plans/cycle-based-kpu-prototype.md §5.1, step 2c): R x C
// registered MAC processing elements, output-stationary, as the RTL builds them
// (embodied-ai-soc-generator b57c881, tiles/systolic/core/pe.py and systolic_array.py).
//
// EVERY PE HAS AN INPUT REGISTER ON EACH OF ITS LINKS, so a value moves one PE a clock:
//   - west -> east: A, with its markers `valid`, `first` (the reduction's first product) and `last`;
//   - north -> south: B;
//   - south -> north: results, with `valid`.
// A PE computes on its registers. While A is valid it accumulates c += a * b, and `first` overwrites
// (c = a * b), so a reduction needs no clear. THE MAC is the deck's (cluster.compute_tile.fabric.mac): int8
// operands into int32 with wrap, or fp32 into fp32, FUSED, c <- fma(a, b, c), one rounding a product, `first`
// being fma(a, b, +0) (docs/plans/lu-at-lca.md, Q5). L-B's fp32 gemm computes exactly this, so every tile is
// bit for bit, a reduction split across commands included. Either way the values travel as 32-bit words.
//
// THE INIT STREAM (docs/plans/lu-at-lca.md, step 2; accumulator-init-stream.md: everything enters from the
// edges). A reduction may start from a value, d(i, j), not zero: the accumulator's init, streamed in at the
// SOUTH edge, one link a column. Each element names its row and its command, and climbs its column one PE a
// clock through an init register of each PE's, until PE(row, j) LATCHES it, holding it pending. When the
// command's first A element (marked `init`) reaches the PE, its first product starts from the pending value:
// c <- fma(a, b, d) in fp32, d + a * b (with wrap) in int. A reduction marked `init` whose PE holds no init
// for it, an init arriving where one is already pending, and one left pending at the end, are faults: the
// Streamer's schedule must land every init before its reduction starts (streamer.hpp). A padded column takes
// no init. The MAC's SIGN BIT (`negate` on A's elements) subtracts each product: c <- fma(-a, b, c). On `last` it LAUNCHES c + a * b north, driving its
// north output with it in place of the result passing from the south; a launch while a result is
// passing is a NORTH COLLISION, an L1Fault (the RTL's out_collision; the Streamer's drain rule
// prevents it, step 2d). The array has no skew registers: its callers, the L1 lanes, stagger their
// streams (l1_lanes.hpp).
// A result carries its reduction's PHASE (#891), the bit A's `last` element brought: the parity of the reduction's
// end clock, which the Streamer writes. Two tiles interleaved on a column have opposite phases, and the receiving L1
// stream buffer sorts by it (ArrayResult, below).
//
// THE EDGES. Each clock the array takes one element from each row's west link and each column's
// north link (an element presented at clock t is in the edge PE's register at t + 1), and drives
// each column's result, if any, onto its north output link.
//
// THE PASS (#962, docs/plans/streamer-combiner-instructions.md step 6b): an A element marked `pass` (a held lane a
// pass started, l1_lanes.hpp) is the identity recurrence: the PE makes no MAC, keeps its accumulator, and hands the
// element east unchanged, so row i's vector leaves its east edge C clocks after it entered, into the row's east link,
// the east receiving buffer's (combiner.hpp). Its clocks count as a padded PE's: A with no product.
//
// Nothing here is a formula: the RTL's clocks (PE(i,j) multiplies element k at s + 1 + i + j + k,
// and column j carries row i's result at s + K + j + 2i) emerge from the registers, and the tests
// measure them from the array's log of what each PE did (macs(), launches()).
//
// A DRIVES THE PE, as in the RTL: it computes while A is valid, whatever B holds. A tile smaller than
// the array runs on its corner, so A flows east past the tile's last column into PEs whose B lane is
// idle: they multiply by 0 and launch a PADDED result, which leaves the north edge like any other
// (the RTL's result buffers drop the columns past the tile, step 2d) and collides like any other.
// So A and B must meet per reduction: every product of a reduction has its B, of the same command
// and element, or none has (a padded column). A skew off by a clock does neither, and is a defect of
// the caller's, raised by name.
//
// THE OBSERVER (#836, the PE-array dataflow view): an optional ArrayObserver (array_observer.hpp) is told every
// occupied register each clock, as the PEs compute on it, and every element crossing the edges. Null, the default,
// costs one test a clock. The accumulator has no valid bit; it is reported live from a reduction's first product
// through its last, the one location whose occupancy is derived (§3.1 of docs/plans/pe-array-dataflow-view.md).
// Each location and edge element carries its value (aflow version 2, the value view): an operand's bits as its row
// holds them, an accumulator word otherwise, and the accumulator's word after the clock's product.
//
// COUNTERS. The array is busy in a clock any PE holds an operand or a result; an item is a result,
// arriving when it launches and completing when it leaves the north edge. Each PE's clocks are
// counted by what it does (#547, the utilization heatmap): a MAC of A and B (`useful`); a MAC of A
// with no B, a column past the tile (`padded`); no operand while a result passes north through it
// (`draining`); no operand and no result (`waiting`, on L1). They add up to the array's clocks.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/compute/array_observer.hpp>
#include <sw/kpu/cycle/compute/l1_lanes.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/trace.hpp>
#include <sw/kpu/program/platform/deployment_spec.hpp>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

// One result leaving the array's north edge: PE(row, col)'s reduction for `command`.
//
// ON THE WIRE (#891, docs/plans/result-path.md): the word, its valid bit (the link's), `padded` and `phase`, the parity
// of its reduction's end clock (the Streamer's, on the A stream). `phase` is what the receiving L1 stream buffer sorts
// a column by. `id`, `row`, `col` and `command` are SHADOW fields: the model's, for checking and for the record, and
// not in the hardware. A receiver may check them, never steer by them.
struct ArrayResult {
    std::uint64_t id = 0;
    std::uint32_t row = 0, col = 0;
    std::uint32_t command = 0;
    std::int32_t value = 0;
    bool padded = false;   // a column past the tile's: no B in any product
    bool phase = false;    // its reduction's phase, copied from A's `last` element
};

class PEArray : public Component {
public:
    struct Config {
        std::uint32_t rows = 4;            // R
        std::uint32_t cols = 4;            // C
        std::uint32_t element_bytes = 1;   // A's and B's, signed (int8: 1)
        bool log = true;                   // keep macs() and launches()
        bool fp32 = false;                 // the fused fp32 MAC (4-byte elements), else the integer one

        // From a device's declared fabric: pe_rows x pe_cols.
        static Config from(const sw::kpu::program::platform::DeviceSpecification& d) {
            if (!d.fabric.pe_rows || !d.fabric.pe_cols)
                throw std::invalid_argument("cycle::PEArray: device " + d.name + " declares no fabric.pe_rows/pe_cols");
            Config c;
            c.rows = static_cast<std::uint32_t>(*d.fabric.pe_rows);
            c.cols = static_cast<std::uint32_t>(*d.fabric.pe_cols);
            return c;
        }
    };
    // What a PE did, for the tests and the trace.
    struct Mac {
        Cycle at;
        std::uint32_t row, col, command, k;
    };
    // A PE's clocks, by what it did in them.
    struct PeCycles {
        std::uint64_t useful = 0, padded = 0, draining = 0, waiting = 0;
        [[nodiscard]] std::uint64_t total() const { return useful + padded + draining + waiting; }
        PeCycles& operator+=(const PeCycles& o) {
            useful += o.useful;
            padded += o.padded;
            draining += o.draining;
            waiting += o.waiting;
            return *this;
        }
    };
    struct Launch {
        Cycle at;          // the clock the PE launched
        Cycle left;        // the clock column `col` drove it out of the north edge
        std::uint32_t row, col, command;
        std::int32_t value;
        bool padded;
    };

    PEArray(std::string name, Domain& d, Config cfg) : Component(std::move(name), d), config_(cfg) {
        if (cfg.rows == 0 || cfg.cols == 0)
            throw std::invalid_argument("cycle::PEArray " + this->name() + ": the rows and columns must be positive");
        if (cfg.element_bytes != 1 && cfg.element_bytes != 2 && cfg.element_bytes != 4)
            throw std::invalid_argument("cycle::PEArray " + this->name() + ": an element is 1, 2 or 4 bytes");
        if (cfg.fp32 && cfg.element_bytes != 4)
            throw std::invalid_argument("cycle::PEArray " + this->name() + ": an fp32 MAC takes 4-byte elements");
        clear();
    }

    // west: one link per row (A); north_in: one per column (B); north_out: one per column (results).
    void connect(std::vector<Link<L1Element>*> west, std::vector<Link<L1Element>*> north_in,
                 std::vector<Link<ArrayResult>*> north_out) {
        if (west.size() != config_.rows || north_in.size() != config_.cols || north_out.size() != config_.cols)
            throw std::invalid_argument("cycle::PEArray " + name() + ": " + std::to_string(west.size()) + " west, " +
                                        std::to_string(north_in.size()) + " north and " +
                                        std::to_string(north_out.size()) + " result links, for " +
                                        std::to_string(config_.rows) + " x " + std::to_string(config_.cols) + " PEs");
        west_ = std::move(west);
        north_in_ = std::move(north_in);
        north_out_ = std::move(north_out);
    }

    // east_out: one per row, the east receiving buffer's (#962, step 6b): a pass's elements leave by it. Without it, no
    // pass may run.
    void connect_east(std::vector<Link<L1Element>*> east_out) {
        if (east_out.size() != config_.rows)
            throw std::invalid_argument("cycle::PEArray " + name() + ": " + std::to_string(east_out.size()) +
                                        " east links, for " + std::to_string(config_.rows) + " rows");
        east_out_ = std::move(east_out);
    }

    // south_in: one per column, the accumulator inits' stream (step 2). Without it, no command may ask for one.
    void connect_init(std::vector<Link<InitElement>*> south_in) {
        if (south_in.size() != config_.cols)
            throw std::invalid_argument("cycle::PEArray " + name() + ": " + std::to_string(south_in.size()) +
                                        " init links, for " + std::to_string(config_.cols) + " columns");
        south_in_ = std::move(south_in);
    }

    // Perfetto lanes, one per PE, with a span for each multiply (opt-in: R x C lanes).
    void trace_lanes(Tracer& t) {
        tracer_ = &t;
        lanes_.clear();
        for (std::uint32_t i = 0; i < config_.rows; ++i)
            for (std::uint32_t j = 0; j < config_.cols; ++j)
                lanes_.push_back(t.add_lane(name() + " PE(" + std::to_string(i) + "," + std::to_string(j) + ")",
                                            domain().name()));
    }

    // The observer of the array's registers and edges (null: none). It must outlive the run, or be detached first.
    void observe(ArrayObserver* o) {
        acc_.assign(o ? pes_.size() : 0, Acc{});   // first: an observer is never published without its state
        observer_ = o;
    }

    void evaluate(Cycle now) override {
        if (west_.empty()) throw std::logic_error(where(now) + ": not connected");
        const std::uint32_t R = config_.rows, C = config_.cols;
        // The edges' inputs this clock.
        std::vector<Operand> west(R), north(C);
        for (std::uint32_t i = 0; i < R; ++i)
            if (west_[i]->can_pop(now)) {
                west[i] = operand(west_[i]->pop(now));
                if (observer_) observer_->on_edge(now, AflowEdge::West, i, west[i].command, west[i].k, flags(west[i]), raw(west[i]));
            }
        for (std::uint32_t j = 0; j < C; ++j)
            if (north_in_[j]->can_pop(now)) {
                north[j] = operand(north_in_[j]->pop(now));
                if (observer_) observer_->on_edge(now, AflowEdge::NorthIn, j, north[j].command, north[j].k, flags(north[j]), raw(north[j]));
            }
        // The observer's frame, every PE's registers as they compute on them this clock, taken before anything can
        // fault, and delivered at the end of the clock or, when a PE raises, as the exception leaves the array: the
        // failing clock is in the record (CodeRabbit's local review of #836 PR 1).
        ArrayObserver* deliver = observer_;
        if (observer_) {
            try {
                seen_.clear();
                acc_at_.assign(pes_.size(), kNoEntry);
                for (std::uint32_t i = 0; i < R; ++i)
                    for (std::uint32_t j = 0; j < C; ++j) observe_pe(i, j, pe(i, j));
            } catch (const std::bad_alloc&) {   // only the recording fails, never the run (CodeRabbit on #842)
                seen_.clear();
                deliver = nullptr;
                observer_->on_lost(now);
            }
        }
        FrameOnExit frame{deliver, now, seen_};
        std::vector<Init> south(C);
        for (std::uint32_t j = 0; j < south_in_.size(); ++j)
            if (south_in_[j]->can_pop(now)) {
                const InitElement e = south_in_[j]->pop(now);
                if (e.row >= R || e.col != j)
                    throw std::logic_error(where(now) + ": an init for PE(" + std::to_string(e.row) + "," +
                                           std::to_string(e.col) + ") on column " + std::to_string(j) + "'s link");
                south[j] = Init{true, static_cast<std::int32_t>(e.bits), e.row, e.command};
                if (observer_) observer_->on_edge(now, AflowEdge::SouthIn, j, e.command, e.row, 0, e.bits);
            }
        std::vector<Init> climb(std::size_t(R) * C);   // what each PE's init register passes north

        // Each PE on its registers: its product, its accumulator, and what it drives north.
        std::vector<Result> up(std::size_t(R) * C);   // each PE's north output this clock
        bool busy = false;
        for (std::uint32_t i = 0; i < R; ++i)
            for (std::uint32_t j = 0; j < C; ++j) {
                PE& p = pe(i, j);
                busy = busy || p.a.valid || p.b.valid || p.c_up.valid || p.init.valid || p.pending.valid;
                if (p.init.valid) {   // an init: latched here if it is this row's, else it climbs on
                    if (p.init.row == i) {
                        if (p.pending.valid)
                            throw L1Fault(where(now) + ": an init for command " + std::to_string(p.init.command) +
                                          " reached PE(" + std::to_string(i) + "," + std::to_string(j) +
                                          ") while command " + std::to_string(p.pending.command) + "'s is still pending");
                        p.pending = p.init;
                    } else {
                        climb[std::size_t(i) * C + j] = p.init;
                    }
                }
                PeCycles& pc = pe_cycles_[std::size_t(i) * C + j];
                if (p.a.valid) ++(p.b.valid && !p.a.pass ? pc.useful : pc.padded);   // a pass makes no product
                else ++(p.c_up.valid ? pc.draining : pc.waiting);
                Result out = p.c_up;
                // A pass's element (#962, step 6b): the PE makes no MAC and hands A east as it is (the latch, below).
                if (p.a.valid && p.a.pass) {
                    if (p.a.first || p.a.last || p.a.init)
                        throw std::logic_error(where(now) + ": a pass's element at PE(" + std::to_string(i) + "," +
                                               std::to_string(j) + ") marked as a reduction's");
                } else if (p.a.valid) {
                    // The operands meet: every product of the reduction with its B, or none.
                    const bool padded = p.a.first ? !p.b.valid : p.padded;
                    if (padded == p.b.valid || (p.b.valid && (p.a.k != p.b.k || p.a.command != p.b.command)))
                        throw std::logic_error(where(now) + ": the operands do not meet at PE(" + std::to_string(i) +
                                               "," + std::to_string(j) + "): " + describe(p.a, "A") + ", " +
                                               describe(p.b, "B") + (padded == p.b.valid ? ", in a reduction "
                                                   + std::string(padded ? "with no B before" : "with its B before")
                                                   : std::string()));
                    p.padded = padded;
                    // The accumulator before this product: its own, or, on a reduction's first, the init it
                    // latched (a padded column takes none) or zero.
                    std::int32_t start = p.c;
                    if (p.a.first) {
                        start = 0;
                        if (p.a.init && !padded) {
                            if (!p.pending.valid || p.pending.command != p.a.command)
                                throw L1Fault(where(now) + ": command " + std::to_string(p.a.command) +
                                              "'s reduction starts at PE(" + std::to_string(i) + "," + std::to_string(j) +
                                              ") before its init has reached it" +
                                              (p.pending.valid ? " (command " + std::to_string(p.pending.command) +
                                                                     "'s is pending)" : std::string()));
                            start = p.pending.v;
                            p.pending = Init{};
                        }
                    }
                    std::int32_t total = 0;
                    if (config_.fp32) {   // fused, one rounding: c <- fma(+-a, b, c); `first` from the init or +0
                        const float a = p.a.negate ? -as_float(p.a.v) : as_float(p.a.v);
                        const float c = as_float(start);
                        total = as_word(p.b.valid ? std::fma(a, as_float(p.b.v), c) : c);
                    } else {
                        std::int64_t product = p.b.valid ? std::int64_t(p.a.v) * p.b.v : 0;
                        if (p.a.negate) product = -product;
                        total = wrap(std::int64_t(start) + product);
                    }
                    // The accumulator's entry carries its word after this product (its occupancy was taken before it).
                    if (deliver &&acc_at_[std::size_t(i) * C + j] != kNoEntry)
                        seen_[acc_at_[std::size_t(i) * C + j]].value = static_cast<std::uint32_t>(total);
                    if (config_.log) macs_.push_back({now, i, j, p.a.command, p.a.k});
                    ++mac_count_[std::size_t(i) * C + j];
                    if (tracer_)
                        tracer_->span(lanes_[std::size_t(i) * C + j], "k=" + std::to_string(p.a.k), domain().edge(now),
                                      domain().edge(now + 1));
                    if (p.a.last) {
                        if (p.c_up.valid)
                            throw L1Fault(where(now) + ": a north collision at PE(" + std::to_string(i) + "," +
                                          std::to_string(j) + "): its result for command " +
                                          std::to_string(p.a.command) + " launched while PE(" +
                                          std::to_string(p.c_up.row) + "," + std::to_string(j) + ")'s for command " +
                                          std::to_string(p.c_up.command) + " passed it");
                        out = Result{true, total, i, p.a.command, padded, launched_, p.a.phase};
                        if (config_.log) launches_.push_back({now, 0, i, j, p.a.command, total, padded});
                        ++launched_;
                        counters().accept();
                    } else {
                        p.c = total;
                    }
                }
                up[std::size_t(i) * C + j] = out;
            }

        // The north edge: row 0's outputs leave.
        for (std::uint32_t j = 0; j < C; ++j) {
            const Result& r = up[j];
            if (!r.valid) continue;
            if (!north_out_[j]->can_push(now))
                throw L1Fault(where(now) + ": column " + std::to_string(j) + "'s result buffer did not take PE(" +
                              std::to_string(r.row) + "," + std::to_string(j) + ")'s result (the array cannot wait)");
            north_out_[j]->push(now, ArrayResult{++id_, r.row, j, r.command, r.value, r.padded, r.phase});
            if (observer_) observer_->on_edge(now, AflowEdge::NorthOut, j, r.command, r.row, r.padded ? aflow_flag::padded : 0,
                                              static_cast<std::uint32_t>(r.value));
            if (config_.log) launches_[r.launch].left = now;
            counters().complete();
        }

        // The east edge (#962, step 6b): a pass's element leaves row i's last PE into the row's east link, the east
        // receiving buffer's (combiner.hpp); any other A leaves the array there and is dropped, as it always was.
        for (std::uint32_t i = 0; i < R; ++i) {
            const Operand& a = pe(i, C - 1).a;
            if (!a.valid || !a.pass) continue;
            if (east_out_.empty())
                throw std::logic_error(where(now) + ": a pass's element leaves row " + std::to_string(i) +
                                       "'s east edge, and no east receiver is connected");
            if (!east_out_[i]->can_push(now))
                throw L1Fault(where(now) + ": row " + std::to_string(i) + "'s east receiver did not take command " +
                              std::to_string(a.command) + "'s element " + std::to_string(a.k) + " (the array cannot wait)");
            L1Element e{++id_, i, a.command, a.k, raw(a)};
            e.pass = true;
            east_out_[i]->push(now, e);
            if (observer_) observer_->on_edge(now, AflowEdge::EastOut, i, a.command, a.k, flags(a), raw(a));
        }

        // Every register latches its input: A from the west, B from the north, results from the south.
        std::vector<PE> next = pes_;
        for (std::uint32_t i = 0; i < R; ++i)
            for (std::uint32_t j = 0; j < C; ++j) {
                PE& n = next[std::size_t(i) * C + j];
                n.a = j == 0 ? west[i] : pe(i, j - 1).a;
                n.b = i == 0 ? north[j] : pe(i - 1, j).b;
                n.c_up = i + 1 == R ? Result{} : up[std::size_t(i + 1) * C + j];
                n.init = i + 1 == R ? south[j] : climb[std::size_t(i + 1) * C + j];
                n.pending = pe(i, j).pending;   // updated above
            }
        pes_ = std::move(next);
        if (busy) counters().busy();
    }

    [[nodiscard]] bool idle() const override {
        for (const PE& p : pes_)
            if (p.a.valid || p.b.valid || p.c_up.valid || p.init.valid || p.pending.valid) return false;
        return true;
    }

    void reset() override { clear(); }

    [[nodiscard]] std::string describe() const override {
        std::size_t a = 0, results = 0;
        for (const PE& p : pes_) {
            a += p.a.valid;
            results += p.c_up.valid;
        }
        return std::to_string(a) + " PEs with operands, " + std::to_string(results) + " results moving north, " +
               std::to_string(launched_) + " launched";
    }

    [[nodiscard]] const Config& config() const { return config_; }
    // Its PEs' registers: R x C, the operands' width (#1023).
    [[nodiscard]] std::vector<Station> stations() const override {
        return {{"pes", "pe_grid", {{"rows", config_.rows}, {"cols", config_.cols}, {"operand_bits", 8ull * config_.element_bytes}}}};
    }
    [[nodiscard]] const std::vector<Mac>& macs() const { return macs_; }
    [[nodiscard]] const std::vector<Launch>& launches() const { return launches_; }
    // PE(i, j)'s multiplies over the run: its utilization's numerator.
    [[nodiscard]] std::uint64_t macs_at(std::uint32_t i, std::uint32_t j) const {
        return mac_count_.at(std::size_t(i) * config_.cols + j);
    }
    [[nodiscard]] const PeCycles& pe_cycles(std::uint32_t i, std::uint32_t j) const {
        return pe_cycles_.at(std::size_t(i) * config_.cols + j);
    }
    [[nodiscard]] PeCycles pe_cycles_total() const {
        PeCycles t;
        for (const PeCycles& c : pe_cycles_) t += c;
        return t;
    }
    // The command row i's west PE multiplies this clock, if any: what the row's trace lane shows.
    [[nodiscard]] std::optional<std::uint32_t> west_command(std::uint32_t i) const {
        const PE& p = pes_.at(std::size_t(i) * config_.cols);
        return p.a.valid ? std::optional<std::uint32_t>(p.a.command) : std::nullopt;
    }

private:
    struct Operand {
        bool valid = false;
        std::int32_t v = 0;
        std::uint32_t k = 0, command = 0;
        bool first = false, last = false;
        bool init = false, negate = false;
        bool phase = false;   // the reduction's phase (#891), read on `last`
        bool pass = false;    // a pass's element (#962): no MAC, handed east, out of the east edge
    };
    // An init element on its way north, or held at its PE.
    struct Init {
        bool valid = false;
        std::int32_t v = 0;
        std::uint32_t row = 0, command = 0;
    };
    struct Result {
        bool valid = false;
        std::int32_t value = 0;
        std::uint32_t row = 0, command = 0;
        bool padded = false;
        std::size_t launch = 0;   // its launch's number: its entry in launches_, when logged
        bool phase = false;       // on the wire with the word (#891)
    };
    // Delivers a clock's frame to the observer when evaluate() leaves, normally or by an exception.
    struct FrameOnExit {
        ArrayObserver* observer;
        Cycle now;
        const std::vector<AflowPeEntry>& frame;
        FrameOnExit(ArrayObserver* o, Cycle n, const std::vector<AflowPeEntry>& f) : observer(o), now(n), frame(f) {}
        FrameOnExit(const FrameOnExit&) = delete;
        FrameOnExit& operator=(const FrameOnExit&) = delete;
        ~FrameOnExit() {
            if (!observer) return;
            try {
                observer->on_pes(now, frame);
            } catch (...) {   // a recorder never turns a fault into a terminate, nor hides it
            }
        }
    };
    // The accumulator's occupancy, for the observer only: open from a reduction's first product through its last.
    struct Acc {
        bool open = false;
        std::uint32_t command = 0, k = 0;
        bool padded = false;
    };
    struct PE {
        Operand a, b;
        Result c_up;
        std::int32_t c = 0;   // the accumulator
        bool padded = false;  // its reduction's products have no B (a column past the tile)
        Init init;            // the init register: an element climbing north through it this clock
        Init pending;         // the init latched for a reduction still to start
    };

    [[nodiscard]] std::string where(Cycle now) const { return "cycle::PEArray " + name() + " at cycle " + std::to_string(now); }
    PE& pe(std::uint32_t i, std::uint32_t j) { return pes_[std::size_t(i) * config_.cols + j]; }
    static std::int32_t wrap(std::int64_t v) { return static_cast<std::int32_t>(static_cast<std::uint32_t>(v)); }
    static float as_float(std::int32_t w) { return std::bit_cast<float>(w); }
    static std::int32_t as_word(float f) { return std::bit_cast<std::int32_t>(f); }
    [[nodiscard]] Operand operand(const L1Element& e) const {
        const std::uint32_t bits = 8 * config_.element_bytes;
        std::int64_t v = e.bits;
        if (!config_.fp32 && bits < 32 && (e.bits >> (bits - 1)) & 1u) v -= std::int64_t(1) << bits;   // sign-extend
        return {true, static_cast<std::int32_t>(v), e.k, e.command, e.first, e.last, e.init, e.negate, e.phase, e.pass};
    }
    static std::uint8_t flags(const Operand& o) {
        return std::uint8_t((o.first ? aflow_flag::first : 0) | (o.last ? aflow_flag::last : 0) |
                            (o.init ? aflow_flag::init : 0) | (o.negate ? aflow_flag::negate : 0));
    }
    static std::uint16_t u16(std::uint32_t v) { return static_cast<std::uint16_t>(v); }
    static std::uint32_t word(std::int32_t v) { return static_cast<std::uint32_t>(v); }
    // An operand's bits as its row holds them: element_bytes wide, before the integer MAC's sign extension.
    [[nodiscard]] std::uint32_t raw(const Operand& o) const {
        const std::uint32_t bits = 8 * config_.element_bytes;
        return bits >= 32 ? word(o.v) : word(o.v) & ((std::uint32_t(1) << bits) - 1);
    }
    static constexpr std::size_t kNoEntry = ~std::size_t{0};
    // PE(i, j)'s occupied locations this clock, in AflowLoc order, onto seen_; and its accumulator's occupancy on.
    void observe_pe(std::uint32_t i, std::uint32_t j, const PE& p) {
        const auto add = [&](AflowLoc loc, std::uint8_t f, std::uint32_t command, std::uint32_t k, std::uint32_t origin,
                             std::uint32_t value) {
            seen_.push_back({u16(i), u16(j), loc, f, u16(command), u16(k), u16(origin), value});
        };
        if (p.a.valid) add(AflowLoc::A, flags(p.a), p.a.command, p.a.k, 0, raw(p.a));
        if (p.b.valid) add(AflowLoc::B, flags(p.b), p.b.command, p.b.k, 0, raw(p.b));
        if (p.pending.valid) add(AflowLoc::CIn, 0, p.pending.command, 0, p.pending.row, word(p.pending.v));
        if (p.init.valid) add(AflowLoc::Init, 0, p.init.command, 0, p.init.row, word(p.init.v));
        Acc& acc = acc_[std::size_t(i) * config_.cols + j];
        // A pass's element is no product (#962 step 6b): the PE keeps its accumulator, so the record shows it as it
        // was, held if a reduction left it open, and none otherwise (#1001 step 4).
        if (p.a.valid && !p.a.pass) {   // a product this clock: the accumulator is live, and stays open unless the last
            const bool padded = p.a.first ? !p.b.valid : p.padded;
            const std::uint8_t alu = padded ? 1 : 0;
            // Its word after this product is set where the PE computes it (evaluate); until then, the sum it held.
            acc_at_[std::size_t(i) * config_.cols + j] = seen_.size();
            add(AflowLoc::Acc, std::uint8_t(flags(p.a) | (padded ? aflow_flag::padded : 0) | (alu << aflow_flag::alu_shift)),
                p.a.command, p.a.k, 0, word(p.c));
            acc = Acc{!p.a.last, p.a.command, p.a.k, padded};
        } else if (acc.open) {   // between a reduction's products: the partial sum held
            const std::uint8_t alu = p.c_up.valid ? 2 : 3;
            add(AflowLoc::Acc, std::uint8_t((acc.padded ? aflow_flag::padded : 0) | (alu << aflow_flag::alu_shift)),
                acc.command, acc.k, 0, word(p.c));
        }
        if (p.c_up.valid)
            add(AflowLoc::North, p.c_up.padded ? aflow_flag::padded : 0, p.c_up.command, 0, p.c_up.row, word(p.c_up.value));
    }

    static std::string describe(const Operand& o, const char* side) {
        if (!o.valid) return std::string(side) + " none";
        return std::string(side) + " of command " + std::to_string(o.command) + " element " + std::to_string(o.k);
    }

    void clear() {
        pes_.assign(std::size_t(config_.rows) * config_.cols, PE{});
        mac_count_.assign(pes_.size(), 0);
        pe_cycles_.assign(pes_.size(), PeCycles{});
        macs_.clear();
        launches_.clear();
        launched_ = 0;
        id_ = 0;
        acc_.assign(observer_ ? pes_.size() : 0, Acc{});
    }

    Config config_;
    std::vector<PE> pes_;   // row-major
    std::vector<std::uint64_t> mac_count_;
    std::vector<PeCycles> pe_cycles_;
    std::vector<Mac> macs_;
    std::vector<Launch> launches_;
    std::size_t launched_ = 0;   // results launched, logged or not
    std::uint64_t id_ = 0;
    std::vector<Link<L1Element>*> west_, north_in_;
    std::vector<Link<InitElement>*> south_in_;   // the init stream's, one a column (none: no init)
    std::vector<Link<L1Element>*> east_out_;     // the east receiver's, one a row (#962; none: no pass)
    std::vector<Link<ArrayResult>*> north_out_;
    Tracer* tracer_ = nullptr;
    std::vector<std::uint32_t> lanes_;
    ArrayObserver* observer_ = nullptr;
    std::vector<Acc> acc_;                 // by PE, while observed
    std::vector<AflowPeEntry> seen_;       // this clock's occupied locations, while observed
    std::vector<std::size_t> acc_at_;      // by PE: its accumulator entry in seen_ on a product clock (kNoEntry: none)
};

}  // namespace sw::kpu::cycle
