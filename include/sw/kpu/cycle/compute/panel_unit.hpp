#pragma once
// ============================================================================
// include/sw/kpu/cycle/compute/panel_unit.hpp
// The panel unit on the cycle core (docs/plans/lu-at-lca.md §3.4, step 5b): a small fp32 datapath beside the
// Combiner, in the KPU's clock domain, that runs the diagonal tile's work of LU: getrf, trtri_l and trtri_u.
//
// ITS PROGRAM is a queue of commands, in order (panel_program.hpp). A command FIRES when the unit holds its
// operand's tile-ready token (SlotReady, from the L2: a token admits its residency's panel Feeds, one a command)
// and the credit of every slot it writes: it is those slots' producer, as the Streamer is for the Combiner's.
// It then runs to its end, one command at a time:
//   LOAD     n row reads, one a clock, on its own L2 read port; the rows land in its register file.
//   COMPUTE  micro-ops, one issued a clock, in order, against a scoreboard (below).
//   STORE    its result's n rows, then getrf's pivot's n rows, one a clock, on its own L2 write port. The
//            first row of each ACQUIREs its slot, the last SIGNALs it READY (l2.hpp).
// Both ports are of the kind that waits: the L2 serves them after the Streamer's reads and the Combiner's writes.
// The unit holds its whole tile, so a late row only delays it; it never faults at a port.
//
// THE REGISTER FILE is two n x n fp32 tiles, n <= `lanes`: A, the tile it reads (getrf factors it in place),
// and X, trtri's inverse (identity at the start). It reads every operand from L2, as its command names it: it
// keeps nothing from one command to the next (reuse is stated in the program, never implicit).
//
// THE MICRO-OPS are §3.4's algorithms, the ones L-B's kernels are written to (tile_kernels.hpp), on every lane:
//   getrf, column d:  SEARCH  the pivot over A(d..n-1, d) on the compare tree: the largest |a|, the lowest row
//                             on a tie, a NaN never chosen below row d and kept in row d (L-B's scan exactly)
//                     SWAP    rows d and the pivot's, when they differ
//                     DIV     A(r, d) / A(d, d) for every r > d, a true divide, unless the pivot is zero
//                     UPDATE  row r > d: A(r, c) <- fma(-A(r, d), A(d, c), A(r, c)) for c > d, a row a clock
//   trtri_l:  for b = 0 .. n-1, for a = b+1 .. n-1:  X[a] <- fma(-A(a, b), X[b], X[a])
//   trtri_u:  for b = n-1 .. 0:  X[b] <- X[b] / A(b, b);  for a = b-1 .. 0:  X[a] <- fma(-A(a, b), X[b], X[a])
// The trtri orders interleave the rows in the FMA pipeline, and give each row its operations in the kernels'
// order (trtri_l's b ascending, trtri_u's b descending, then its divide), so the bits are the kernels'.
//
// ITS TIMING IS STATE, not a formula. Each element of A and X, and the pivot register, has the clock its value
// is written. A micro-op issues at the first clock its unit takes an issue (one a clock) and every element it
// reads is written; its results are written `latency` clocks later: fma_latency, div_latency, a swap's one, a
// search's ceil(log2(candidates)) tree stages. Its values are computed as it issues, in order. COMPUTE ends when
// the last result is written. (The register file's ports are not modelled apart: a micro-op reads at most two
// rows or columns, and one issues a clock.)
//
// COUNTERS. A command is an item: it arrives when it fires and completes when its last row is written to the
// L2's link. The unit is busy in a clock it has a command under way; otherwise it is stalled waiting for its
// next command's tile (no data) or a slot's credit.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/compute/block_mover.hpp>
#include <sw/kpu/cycle/compute/l2.hpp>
#include <sw/kpu/cycle/compute/l2_program.hpp>
#include <sw/kpu/cycle/compute/panel_program.hpp>
#include <sw/kpu/cycle/compute/streamer.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/memory/l3_program.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

class PanelUnit : public Component {
public:
    struct Config {
        std::uint32_t lanes = 16;         // the largest tile, n: one column a lane
        std::uint32_t fma_latency = 4;    // KPU clocks, pipelined
        std::uint32_t div_latency = 12;   // KPU clocks, pipelined
        std::uint32_t slots = 2;          // the L2's
        std::uint32_t row_bytes = 64;     // the L2's row: at least 4 n bytes
    };
    // A command's clocks: fired, its last row loaded, its compute done, its last row written to the L2's link.
    struct Record {
        std::uint32_t command = 0;
        Cycle fired = 0;
        std::optional<Cycle> loaded, computed, stored;
        std::uint64_t micro_ops = 0;
    };

    PanelUnit(std::string name, Domain& d, Config cfg, PanelProgram program, const L2Program& l2)
        : Component(std::move(name), d), config_(cfg), program_(std::move(program)) {
        if (cfg.lanes == 0 || cfg.fma_latency == 0 || cfg.div_latency == 0 || cfg.slots == 0)
            throw std::invalid_argument("cycle::PanelUnit " + this->name() +
                                        ": its lanes, latencies and the L2's slots must be positive");
        for (std::size_t i = 0; i < program_.size(); ++i) {
            const PanelCommand& c = program_[i];
            const std::string at = "cycle::PanelUnit " + this->name() + ": command " + std::to_string(i) + " (" +
                                   to_string(c.op) + ")";
            if (c.n == 0 || c.n > cfg.lanes)
                throw std::invalid_argument(at + ": a tile of " + std::to_string(c.n) + " rows; the unit holds 1 to " +
                                            std::to_string(cfg.lanes));
            if (std::uint64_t(c.n) * 4 > cfg.row_bytes)
                throw std::invalid_argument(at + ": a row of " + std::to_string(c.n) + " fp32 words, past the L2's " +
                                            std::to_string(cfg.row_bytes) + "-byte row");
            if ((c.op == PanelCommand::Op::Getrf) != c.pivot.has_value())
                throw std::invalid_argument(at + (c.pivot ? ": only getrf writes a pivot" : ": getrf writes its pivot too"));
            for (std::uint32_t s : {c.in.slot, c.out.slot, c.pivot ? c.pivot->slot : c.out.slot})
                if (s >= cfg.slots)
                    throw std::invalid_argument(at + ": slot " + std::to_string(s) + ", of " + std::to_string(cfg.slots));
            if (c.in.slot == c.out.slot || (c.pivot && (c.pivot->slot == c.in.slot || c.pivot->slot == c.out.slot)))
                throw std::invalid_argument(at + ": its operand and results are in slots of their own");
        }
        initial_.assign(cfg.slots, false);
        for (std::uint32_t s = 0; s < cfg.slots; ++s) initial_[s] = panel_holds_at_start(l2, s);
        clear();
    }

    // reads: row requests to the L2; data: the rows back; ready: its Feeds' tile-ready tokens; credits: the
    // slots its Results write; writes: its result rows.
    void connect(Link<L2RowRead>& reads, Link<L2RowData>& data, Link<SlotReady>& ready, Link<SlotCredit>& credits,
                 Link<L2RowWrite>& writes) {
        reads_ = &reads;
        data_ = &data;
        ready_ = &ready;
        credits_ = &credits;
        writes_ = &writes;
    }

    void evaluate(Cycle now) override {
        if (!reads_ || !data_ || !ready_ || !credits_ || !writes_)
            throw std::logic_error(where(now) + ": not connected");
        while (ready_->can_pop(now)) {
            const SlotReady t = ready_->pop(now);
            if (t.slot >= config_.slots || t.feeds == 0 || tokens_[t.slot])
                throw std::logic_error(where(now) + ": a token for slot " + std::to_string(t.slot) + " (" +
                                       t.tile.to_string() + ")" +
                                       (t.slot < config_.slots && tokens_[t.slot] ? ", which still holds one" : ""));
            tokens_[t.slot] = Token{t.tile, t.feeds};
        }
        while (credits_->can_pop(now)) {
            const SlotCredit c = credits_->pop(now);
            if (c.slot >= config_.slots || held_[c.slot])
                throw std::logic_error(where(now) + ": a credit for slot " + std::to_string(c.slot) + ", which " +
                                       (c.slot < config_.slots ? "it holds already" : "the L2 does not have"));
            held_[c.slot] = true;
        }

        bool worked = false;
        std::optional<Stall> wait;
        switch (phase_) {
            case Phase::Idle: {
                if (head_ == program_.size()) break;
                const PanelCommand& c = program_[head_];
                const bool tile = tokens_[c.in.slot] && tokens_[c.in.slot]->tile == c.in.tile;
                const bool credit = held_[c.out.slot] && (!c.pivot || held_[c.pivot->slot]);
                if (!tile) { wait = Stall::NoData; break; }
                if (!credit) { wait = Stall::NoCredit; break; }
                if (--tokens_[c.in.slot]->feeds == 0) tokens_[c.in.slot].reset();
                held_[c.out.slot] = false;   // spent as it fires: the RTL's ACQUIRE
                if (c.pivot) held_[c.pivot->slot] = false;
                records_.push_back(Record{static_cast<std::uint32_t>(head_), now, std::nullopt, std::nullopt, std::nullopt, 0});
                counters().accept();
                n_ = c.n;
                a_.assign(std::size_t(n_) * n_, 0.0f);
                requested_ = landed_ = 0;
                phase_ = Phase::Load;
                worked = true;
                [[fallthrough]];
            }
            case Phase::Load: {
                if (phase_ != Phase::Load) break;
                const PanelCommand& c = program_[head_];
                if (requested_ < n_ && reads_->can_push(now)) {   // one request a clock: its read port
                    reads_->push(now, L2RowRead{++id_, c.in.slot, requested_, c.in.tile, requested_ == 0,
                                                requested_ + 1 == n_, std::nullopt, false, {}});   // the panel unit records no events
                    ++requested_;
                }
                while (data_->can_pop(now)) {
                    const L2RowData d = data_->pop(now);
                    if (d.slot != c.in.slot || !(d.tile == c.in.tile) || d.row >= n_ || d.bytes.size() < std::size_t(n_) * 4)
                        throw std::logic_error(where(now) + ": a row of " + d.tile.to_string() + " in slot " +
                                               std::to_string(d.slot) + ", not of " + c.in.tile.to_string());
                    std::memcpy(&a_[std::size_t(d.row) * n_], d.bytes.data(), std::size_t(n_) * 4);
                    ++landed_;
                }
                worked = true;
                if (landed_ == n_) {
                    records_.back().loaded = now;
                    start_compute(c, now);
                }
                break;
            }
            case Phase::Compute: {
                worked = true;
                if (!ops_.empty()) {
                    if (ready_at(ops_.front()) <= now) issue(ops_.front(), now);
                } else if (now >= done_at_) {
                    records_.back().computed = now;
                    start_store();
                }
                break;
            }
            case Phase::Store: {
                worked = true;
                if (!rows_.empty() && writes_->can_push(now)) {   // one row a clock: its write port
                    writes_->push(now, std::move(rows_.front()));
                    rows_.pop_front();
                }
                if (rows_.empty()) {
                    records_.back().stored = now;
                    counters().complete();
                    ++head_;
                    phase_ = Phase::Idle;
                }
                break;
            }
        }
        if (worked) counters().busy();
        else if (wait) counters().stall(*wait);
    }

    [[nodiscard]] bool idle() const override { return head_ == program_.size() && phase_ == Phase::Idle; }

    // Every clock: a slot's credit is held only while the unit has a command still to write it, and the
    // scoreboard never says a value was written before the clock its micro-op issued.
    void check(Cycle now) const override {
        if (phase_ == Phase::Load && (requested_ > n_ || landed_ > requested_))
            throw std::logic_error(where(now) + ": " + std::to_string(landed_) + " rows landed of " +
                                   std::to_string(requested_) + " requested, of " + std::to_string(n_));
        for (std::uint32_t s = 0; s < config_.slots; ++s) {
            if (!held_[s]) continue;
            bool writes = false;
            for (std::size_t i = head_ + (phase_ == Phase::Idle ? 0 : 1); i < program_.size() && !writes; ++i)
                writes = program_[i].out.slot == s || (program_[i].pivot && program_[i].pivot->slot == s);
            if (!writes)
                throw std::logic_error(where(now) + ": holds slot " + std::to_string(s) +
                                       "'s credit, which no command still to fire writes");
        }
    }

    void reset() override { clear(); }

    [[nodiscard]] std::string describe() const override {
        static const char* names[] = {"idle", "loading", "computing", "storing"};
        std::string d = "command " + std::to_string(head_) + " of " + std::to_string(program_.size()) + ", " +
                        names[static_cast<int>(phase_)];
        if (phase_ == Phase::Idle && head_ < program_.size()) {
            const PanelCommand& c = program_[head_];
            d += std::string(" (") + to_string(c.op) + " of " + c.in.tile.to_string() + ": token " +
                 (tokens_[c.in.slot] && tokens_[c.in.slot]->tile == c.in.tile ? "held" : "awaited") + ", credit " +
                 (held_[c.out.slot] && (!c.pivot || held_[c.pivot->slot]) ? "held" : "awaited") + ")";
        }
        return d;
    }

    [[nodiscard]] const Config& config() const { return config_; }
    [[nodiscard]] const std::vector<Record>& records() const { return records_; }
    // Holds slot `slot`'s credit: free for the result of a command still to fire.
    [[nodiscard]] bool holds_credit(std::uint32_t slot) const { return held_.at(slot); }

private:
    enum class Phase : std::uint8_t { Idle, Load, Compute, Store };
    struct Token {
        TileID tile;
        std::uint32_t feeds;
    };
    // One micro-op: its kind and its operands' coordinates (d: the column or row b; r: the row a).
    struct Op {
        enum class Kind : std::uint8_t { Search, Swap, Div, Update, FmaL, FmaU, DivU } kind;
        std::uint32_t d = 0, r = 0;
    };

    static constexpr Cycle kNow = 0;   // an element written before the command: ready at once

    void start_compute(const PanelCommand& c, Cycle now) {
        phase_ = Phase::Compute;
        a_ready_.assign(a_.size(), kNow);
        x_ready_.assign(a_.size(), kNow);
        pivot_ready_ = kNow;
        pivots_.assign(n_, 0);
        x_.assign(a_.size(), 0.0f);
        for (std::uint32_t i = 0; i < n_; ++i) x_[std::size_t(i) * n_ + i] = 1.0f;
        last_issue_ = now;   // the first micro-op issues the clock after the last row lands
        done_at_ = now + 1;
        ops_.clear();
        switch (c.op) {
            case PanelCommand::Op::Getrf: ops_.push_back({Op::Kind::Search, 0, 0}); break;   // the rest as it runs
            case PanelCommand::Op::TrtriL:
                for (std::uint32_t b = 0; b < n_; ++b)
                    for (std::uint32_t a = b + 1; a < n_; ++a) ops_.push_back({Op::Kind::FmaL, b, a});
                break;
            case PanelCommand::Op::TrtriU:
                for (std::uint32_t b = n_; b-- > 0;) {
                    ops_.push_back({Op::Kind::DivU, b, b});
                    for (std::uint32_t a = b; a-- > 0;) ops_.push_back({Op::Kind::FmaU, b, a});
                }
                break;
        }
    }

    float& A(std::uint32_t r, std::uint32_t c) { return a_[std::size_t(r) * n_ + c]; }
    float& X(std::uint32_t r, std::uint32_t c) { return x_[std::size_t(r) * n_ + c]; }
    Cycle& Ar(std::uint32_t r, std::uint32_t c) { return a_ready_[std::size_t(r) * n_ + c]; }
    Cycle& Xr(std::uint32_t r, std::uint32_t c) { return x_ready_[std::size_t(r) * n_ + c]; }
    Cycle a_at(std::uint32_t r, std::uint32_t c) const { return a_ready_[std::size_t(r) * n_ + c]; }
    Cycle x_at(std::uint32_t r, std::uint32_t c) const { return x_ready_[std::size_t(r) * n_ + c]; }
    Cycle x_row(std::uint32_t r) const {
        Cycle t = kNow;
        for (std::uint32_t j = 0; j < n_; ++j) t = std::max(t, x_at(r, j));
        return t;
    }

    // The first clock the micro-op may issue: after the last issue, and once every element it reads is written.
    Cycle ready_at(const Op& o) const {
        Cycle t = last_issue_ + 1;
        switch (o.kind) {
            case Op::Kind::Search:
                for (std::uint32_t r = o.d; r < n_; ++r) t = std::max(t, a_at(r, o.d));
                break;
            case Op::Kind::Swap:
                t = std::max(t, pivot_ready_);
                for (std::uint32_t c = 0; c < n_; ++c) t = std::max({t, a_at(o.d, c), a_at(o.r, c)});
                break;
            case Op::Kind::Div:
                t = std::max(t, pivot_ready_);
                for (std::uint32_t r = o.d; r < n_; ++r) t = std::max(t, a_at(r, o.d));
                break;
            case Op::Kind::Update:
                t = std::max(t, a_at(o.r, o.d));
                for (std::uint32_t c = o.d + 1; c < n_; ++c) t = std::max({t, a_at(o.d, c), a_at(o.r, c)});
                break;
            case Op::Kind::FmaL:
            case Op::Kind::FmaU:
                t = std::max({t, a_at(o.r, o.d), x_row(o.d), x_row(o.r)});
                break;
            case Op::Kind::DivU:
                t = std::max({t, a_at(o.d, o.d), x_row(o.d)});
                break;
        }
        return t;
    }

    // Issues the head micro-op at `now`: computes its values, marks its results' clocks, and (getrf) queues the
    // micro-ops its result decides.
    void issue(Op o, Cycle now) {
        ops_.pop_front();
        last_issue_ = now;
        ++records_.back().micro_ops;
        const auto written = [&](Cycle& at, std::uint32_t latency) {
            at = std::max(at, now + latency);
            done_at_ = std::max(done_at_, at);
        };
        switch (o.kind) {
            case Op::Kind::Search: {
                const std::uint32_t d = o.d;
                const std::uint32_t p = search(d);
                pivots_[d] = p;
                std::uint32_t stages = 1;
                while ((1u << stages) < n_ - d) ++stages;   // ceil(log2(candidates)), at least one
                written(pivot_ready_, stages);
                // What the search decides: the swap, and (a nonzero pivot) the column's divide and updates.
                const float pivot = A(p, d);
                std::deque<Op> next;
                if (p != d) next.push_back({Op::Kind::Swap, d, p});
                if (pivot != 0.0f) {
                    next.push_back({Op::Kind::Div, d, 0});
                    for (std::uint32_t r = d + 1; r < n_; ++r) next.push_back({Op::Kind::Update, d, r});
                }
                if (d + 1 < n_) next.push_back({Op::Kind::Search, d + 1, 0});
                ops_.insert(ops_.begin(), next.begin(), next.end());
                break;
            }
            case Op::Kind::Swap:
                for (std::uint32_t c = 0; c < n_; ++c) {
                    std::swap(A(o.d, c), A(o.r, c));
                    written(Ar(o.d, c), 1);
                    written(Ar(o.r, c), 1);
                }
                break;
            case Op::Kind::Div: {
                const float p = A(o.d, o.d);
                for (std::uint32_t r = o.d + 1; r < n_; ++r) {
                    A(r, o.d) = A(r, o.d) / p;
                    written(Ar(r, o.d), config_.div_latency);
                }
                break;
            }
            case Op::Kind::Update: {
                const float f = A(o.r, o.d);
                for (std::uint32_t c = o.d + 1; c < n_; ++c) {
                    A(o.r, c) = std::fma(-f, A(o.d, c), A(o.r, c));
                    written(Ar(o.r, c), config_.fma_latency);
                }
                break;
            }
            case Op::Kind::FmaL:
            case Op::Kind::FmaU: {
                const float t = A(o.r, o.d);
                for (std::uint32_t j = 0; j < n_; ++j) {   // every lane
                    X(o.r, j) = std::fma(-t, X(o.d, j), X(o.r, j));
                    written(Xr(o.r, j), config_.fma_latency);
                }
                break;
            }
            case Op::Kind::DivU: {
                const float dv = A(o.d, o.d);
                for (std::uint32_t j = 0; j < n_; ++j) {
                    X(o.d, j) = X(o.d, j) / dv;
                    written(Xr(o.d, j), config_.div_latency);
                }
                break;
            }
        }
    }

    // The compare tree over A(d..n-1, d): adjacent pairs, the lower row on the left, the right taken only when
    // strictly larger. A NaN in row d ranks above every number (L-B's scan keeps it); below row d, under every
    // number (the scan never takes it). So the tree gives the scan's row: the largest |a|, the lowest on a tie.
    std::uint32_t search(std::uint32_t d) {
        struct Cand {
            std::uint32_t row;
            float key;
        };
        std::vector<Cand> v;
        for (std::uint32_t r = d; r < n_; ++r) {
            const float a = std::fabs(A(r, d));
            const float key = std::isnan(a) ? (r == d ? std::numeric_limits<float>::infinity() : -1.0f) : a;
            v.push_back({r, key});
        }
        while (v.size() > 1) {
            std::vector<Cand> up;
            for (std::size_t i = 0; i + 1 < v.size(); i += 2) up.push_back(v[i + 1].key > v[i].key ? v[i + 1] : v[i]);
            if (v.size() % 2) up.push_back(v.back());
            v = std::move(up);
        }
        return v.front().row;
    }

    void start_store() {
        const PanelCommand& c = program_[head_];
        const std::vector<float>& out = c.op == PanelCommand::Op::Getrf ? a_ : x_;
        rows_.clear();
        for (std::uint32_t r = 0; r < n_; ++r) {
            std::vector<std::uint8_t> b(config_.row_bytes, 0);
            std::memcpy(b.data(), &out[std::size_t(r) * n_], std::size_t(n_) * 4);
            rows_.push_back(L2RowWrite{++id_, c.out.slot, r, n_, c.out.tile, std::move(b), false, {}});
        }
        if (c.pivot)
            for (std::uint32_t r = 0; r < n_; ++r) {   // an n x 1 int32 tile: entry r in row r
                std::vector<std::uint8_t> b(config_.row_bytes, 0);
                const std::int32_t e = static_cast<std::int32_t>(pivots_[r]);
                std::memcpy(b.data(), &e, 4);
                rows_.push_back(L2RowWrite{++id_, c.pivot->slot, r, n_, c.pivot->tile, std::move(b), false, {}});
            }
        phase_ = Phase::Store;
    }

    [[nodiscard]] std::string where(Cycle now) const {
        return "cycle::PanelUnit " + name() + " at cycle " + std::to_string(now);
    }

    void clear() {
        held_ = initial_;
        tokens_.assign(config_.slots, std::nullopt);
        records_.clear();
        ops_.clear();
        rows_.clear();
        phase_ = Phase::Idle;
        head_ = 0;
        n_ = requested_ = landed_ = 0;
        id_ = 0;
    }

    Config config_;
    PanelProgram program_;
    std::vector<bool> initial_, held_;              // by slot: its credits, at the start and now
    std::vector<std::optional<Token>> tokens_;      // by slot: a residency's token, while it admits a panel Feed
    std::vector<Record> records_;
    Phase phase_ = Phase::Idle;
    std::size_t head_ = 0;
    std::uint32_t n_ = 0, requested_ = 0, landed_ = 0;
    std::vector<float> a_, x_;                      // the register file
    std::vector<Cycle> a_ready_, x_ready_;          // the scoreboard: each element's clock written
    Cycle pivot_ready_ = 0, last_issue_ = 0, done_at_ = 0;
    std::vector<std::uint32_t> pivots_;
    std::deque<Op> ops_;
    std::deque<L2RowWrite> rows_;
    std::uint64_t id_ = 0;
    Link<L2RowRead>* reads_ = nullptr;
    Link<L2RowData>* data_ = nullptr;
    Link<SlotReady>* ready_ = nullptr;
    Link<SlotCredit>* credits_ = nullptr;
    Link<L2RowWrite>* writes_ = nullptr;
};

// The L2 slot credits with the panel unit as a holder too (step 5b): a slot's credit has one holder, and none
// while the slot is live.
inline void check_l2_slot_credits(const BlockMover& bm, const PanelUnit& pu, const L2& l2) {
    check_l2_slot_credits(bm, l2);
    for (std::uint32_t s = 0; s < l2.config().slots; ++s) {
        if (!pu.holds_credit(s)) continue;
        if (bm.holds(s) || l2.live(s))
            throw std::logic_error("check_l2_slot_credits: " + pu.name() + " holds slot " + std::to_string(s) +
                                   "'s credit while " +
                                   (bm.holds(s) ? bm.name() + " holds it too"
                                                : l2.name() + "'s slot is " + sw::kpu::timing::SlotPool::name(l2.state(s))));
    }
}

// No slot's credit is with the Streamer and the panel unit at once.
inline void check_l2_slot_credits(const Streamer& st, const PanelUnit& pu, const L2& l2) {
    for (std::uint32_t s = 0; s < l2.config().slots; ++s)
        if (st.holds_credit(s) && pu.holds_credit(s))
            throw std::logic_error("check_l2_slot_credits: slot " + std::to_string(s) + "'s credit is held by " + st.name() +
                                   " and " + pu.name() + ": a credit has one holder");
}

}  // namespace sw::kpu::cycle
