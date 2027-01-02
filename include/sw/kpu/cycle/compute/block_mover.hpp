#pragma once
// ============================================================================
// include/sw/kpu/cycle/compute/block_mover.hpp
// The BlockMover on the cycle core (#542; docs/plans/cycle-based-kpu-prototype.md §5.1, step 2a):
// L3 -> L2 by rows, at its bus width per beat, strided, under the L2 slot's credit; and the
// writeback, L2 -> L3. It executes the program's Moves and Writebacks (l2_program.hpp) in order, one
// at a time.
//
// ONE L2 PORT EACH (#618, decision 5). A BlockMover is the L2's port `port`: it runs the program's
// Moves and Writebacks whose `mover` is its port, in order, and holds at the start the credits of the
// slots whose first producer is one of its Moves. A single-tile system has one, port 0.
//
// A MOVE waits for its slot's credit (the BlockMover holds its slots' at the start; a Release returns
// one), spends it, and then, each clock:
//   - asks L3 for its next row (row k at l3_address + k * l3_pitch: the stride), while it has a row
//     buffer free and the request link a credit;
//   - takes one beat of `bus_bytes` from L3 into the row it belongs to (one beat a clock: the bus
//     width);
//   - sends its oldest complete row to the L2 slot, while the link to L2 has a credit.
// It ends when its last row has gone to L2.
//
// A WRITEBACK asks L2 for the slot's rows in order, with at most `read_window` requested and not
// yet sent on to L3 (the mover's requests in flight); takes each returning row into a row buffer
// while one is free; and writes the oldest out to L3 one beat a clock, at l3_address + k * l3_pitch.
// L2 holds its reads until the slot is READY with the tile: the BlockMover never asks early.
//
// THE DENSE LAYOUTS (#548, the join; l2_program.hpp): L3 holds the tile densely, row-major, as the
// memory subsystem places it, and L2 a vector a row (l2_program.hpp: lane m's vector v is row v·D + m,
// a lane of one vector row m). The transform is the BlockMover's, on its write into L2
// (docs/01-architecture/memory-hierarchy-roles.md), through a TILE BUFFER of one L2 slot's bytes:
//   - a dense Move asks L3 for the whole tile in one request, and takes its beats into the tile
//     buffer, one a clock. It writes the slot's rows in order: a DenseRows row (a vector of the
//     tile's row m) goes to L2 as soon as its bytes are in; a DenseColumns row (of column j, B's
//     transpose) needs every row, so the rows go only once the whole tile is in: the transpose's
//     latency, built as state. A row no lane fills goes as zeros;
//   - a dense Writeback asks L2 for the slot's rows, as a strided one does, packs each row's first
//     tile_cols elements into the tile buffer, and writes the buffer to L3 one beat a clock, each
//     beat as soon as its bytes are in, the last padded with zeros to the 64-byte beat.
//
// TWO TILE BUFFERS (tile_buffers = 2, the default). A dense Move's tile has to be in whole before a column row can
// go (B's transpose), and each Move's L3 request waits for the Move before it to end, so with one buffer every B tile
// cost its whole L3 read (a beat a clock) on top of its L2 writes. With two, once the head Move's tile is all in, the
// next action, when it is a dense Move too (not permuted), asks L3 for its tile and takes the beats into the second
// buffer while the head writes its rows. Only the L2 writes wait for the slot's credit: the read fills the mover's own
// buffer, and the L3 serves it only once its slot holds that tile READY (the tag match). A Move read ahead starts then,
// with its L3 request: its span's order gate is the head, whose tile is all in; its first beat is its data gate, and
// the slot's credit, spent when it becomes the head, a gate of its L2 writes. So two Moves of a port can overlap, one
// reading L3 while the other writes L2, and the L3 slot's credit names the Move that read it. tile_buffers = 1 is the
// mover before this: one Move at a time.
//
// A PERMUTED MOVE (LU's laswp, docs/plans/lu-at-lca.md step 4b): a DenseRows Move with a pivot asks L3 for the
// pivot first (tile_rows int32 entries, one or more beats), then for the tile. Once the pivot is in, the mover
// knows each lane's source row: the rows in order, with row d swapped with row P[d] for d = 0, 1, ... in turn.
// Lane r goes to L2 as soon as its source row's bytes are in. An entry outside d .. tile_rows - 1 is the
// mover's BlockMoverFault: the program's data is wrong, and the run stops, as L-B refuses it.
//
// THE L3 SLOT'S CREDIT (#548, the join; connect_l3_credits): a Writeback into an L3 tile's slot is
// that slot's producer, so it waits for the slot's credit, from the L3 tile, before it starts, and
// spends it. The L3 tile returns it when its next producer is a Writeback (l3_tile.hpp).
//
// COUNTERS. A Move or Writeback is an item: it arrives when it starts and completes when its last
// row (or beat) is sent. The mover is busy in a clock it moves anything; otherwise stalled for a
// credit (the slot's, or a link's) or for data (L3's beats, L2's rows).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/compute/l2.hpp>
#include <sw/kpu/cycle/compute/l2_program.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/memory/l3_program.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

// A pivot a permuted Move read from L3 names no row it may swap with: the program's data is wrong.
// The entries a BlockMover's crossings into and out of the L2 need to carry one row a KPU clock, the mover's rate
// (one L2 write or read a clock), with no push waiting for a credit. An entry is held for the crossing's longest
// round trip: seen at the receiver's `sync`-th edge strictly after its push, at most sync of its periods later, and
// its credit back at the sender's `credit_sync`-th edge strictly after the pop, at most credit_sync of the sender's
// periods later (link.hpp). The L2 pops a landed row at once when its bank's port is free (4 banks take a mover's
// 4 rows an L2 clock), so the round trip is all the crossing holds an entry for. At 1 GHz and 250 MHz with two-flop
// synchronizers: 2 L2 clocks and 2 KPU clocks, 10 KPU clocks, 10 entries each way. With 4, a mover filled half a row
// a clock, whatever the L2's banks could take.
inline std::size_t mover_crossing_entries(double kpu_ghz, double l2_ghz, std::size_t sync = 2,
                                          std::size_t credit_sync = 2) {
    if (!(kpu_ghz > 0) || !(l2_ghz > 0))
        throw std::invalid_argument("cycle::mover_crossing_entries: the clocks must be positive");
    const double ratio = kpu_ghz / l2_ghz;   // KPU clocks an L2 clock
    // Into the L2 (the writes, the Writebacks' reads): sync L2 periods there, credit_sync KPU periods back. Out of it
    // (the read data): sync KPU periods there, credit_sync L2 periods back, at the same one row a KPU clock.
    const double into = double(sync) * ratio + double(credit_sync);
    const double out = double(sync) + double(credit_sync) * ratio;
    return static_cast<std::size_t>(std::ceil(std::max(into, out) - 1e-9));
}

class BlockMoverFault : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class BlockMover : public Component {
public:
    struct Config {
        std::uint32_t slots = 2;
        std::uint32_t rows_per_slot = 16;
        std::uint32_t row_bytes = 256;     // the L2's row
        std::uint32_t bus_bytes = 64;      // one beat a clock
        std::uint32_t row_buffers = 2;     // rows assembled or held at once
        std::uint32_t read_window = 8;     // a Writeback's rows requested from L2, not yet sent on to L3
        std::uint32_t port = 0;            // its L2 port (#618): it runs the Moves and Writebacks naming it
        std::uint32_t tile_buffers = 2;    // 2: the next dense Move's tile is read from L3 while this one writes L2
    };

    BlockMover(std::string name, Domain& d, Config cfg, const L2Program& program)
        : Component(std::move(name), d), config_(cfg) {
        // A row is whole beats of the bus, or (an array narrower than a beat, #993) a part of one that divides it:
        // a dense Move cuts its rows from the tile buffer, one row a mover clock (the KPU's), whatever its width; a
        // strided one moves a row by beats, so it needs the wide row (checked per action below).
        if (cfg.slots == 0 || cfg.rows_per_slot == 0 || cfg.row_bytes == 0 || cfg.bus_bytes == 0 ||
            (cfg.row_bytes % cfg.bus_bytes != 0 && cfg.bus_bytes % cfg.row_bytes != 0) || cfg.row_buffers == 0 ||
            cfg.read_window == 0 || cfg.tile_buffers == 0 || cfg.tile_buffers > 2)
            throw std::invalid_argument("cycle::BlockMover " + this->name() +
                                        ": slots, rows, row buffers and the read window must be positive, a row "
                                        "whole beats of the bus or dividing one, and the tile buffers 1 or 2");
        validate_l2_program(program, cfg.slots, cfg.rows_per_slot, cfg.row_bytes, "cycle::BlockMover " + this->name());
        for (std::size_t i = 0; i < program.size(); ++i) {
            const L2Action& a = program[i];
            // A Writeback into an L3 tile's slot is a Write of a whole tile, its beats contiguous
            // (l3_tile.hpp): strided rows must be packed, a row apart.
            if (a.kind == L2Action::Kind::Writeback && a.l3_slot && a.layout == L2Action::Layout::Strided && a.rows > 1 &&
                a.l3_pitch != cfg.row_bytes)
                throw std::invalid_argument("cycle::BlockMover " + this->name() + ": action " + std::to_string(i) +
                                            " writes back into L3 slot " + std::to_string(*a.l3_slot) + " rows " +
                                            std::to_string(a.l3_pitch) + " bytes apart; an L3 Write is a whole tile, "
                                            "its rows " + std::to_string(cfg.row_bytes) + " bytes apart");
            // A strided action moves its rows by whole beats of the bus: a row narrower than the bus has none (#993).
            if ((a.kind == L2Action::Kind::Move || a.kind == L2Action::Kind::Writeback) &&
                a.layout == L2Action::Layout::Strided && a.mover == cfg.port && cfg.row_bytes < cfg.bus_bytes)
                throw std::invalid_argument("cycle::BlockMover " + this->name() + ": action " + std::to_string(i) +
                                            " is strided, by " + std::to_string(cfg.bus_bytes) +
                                            "-byte beats, and the " + std::to_string(cfg.row_bytes) +
                                            "-byte row is narrower than one: only a dense action moves a narrow row");
            if ((a.kind != L2Action::Kind::Move && a.kind != L2Action::Kind::Writeback) ||
                a.layout == L2Action::Layout::Strided)
                continue;
            // The tile buffer is every port's size; the bus is this port's own, so only its actions
            // must be whole beats of it.
            // A permuted Move reads its pivot first, in whole beats of this port's bus too.
            if (a.pivot_address && a.mover == cfg.port && a.pivot_bytes() % cfg.bus_bytes != 0)
                throw std::invalid_argument("cycle::BlockMover " + this->name() + ": action " + std::to_string(i) +
                                            "'s pivot is " + std::to_string(a.pivot_bytes()) + " bytes, not whole " +
                                            std::to_string(cfg.bus_bytes) + "-byte beats");
            if (a.dense_bytes() > std::uint64_t(cfg.rows_per_slot) * cfg.row_bytes ||
                (a.mover == cfg.port && a.dense_bytes() % cfg.bus_bytes != 0))
                throw std::invalid_argument("cycle::BlockMover " + this->name() + ": action " + std::to_string(i) +
                                            "'s dense tile is " + std::to_string(a.dense_bytes()) +
                                            " bytes, for a tile buffer of one slot (" +
                                            std::to_string(cfg.rows_per_slot * cfg.row_bytes) + ") in " +
                                            std::to_string(cfg.bus_bytes) + "-byte beats");
        }
        program_ = program;
        for (std::size_t i = 0; i < program.size(); ++i)
            if ((program[i].kind == L2Action::Kind::Move || program[i].kind == L2Action::Kind::Writeback) &&
                program[i].mover == cfg.port) {
                // A Writeback's residency: the producers into its slot before it, less the one it reads.
                std::uint32_t producers = 0;
                for (std::size_t j = 0; j < i; ++j)
                    if (program[j].slot == program[i].slot && is_producer(program[j].kind)) ++producers;
                actions_.push_back({i, program[i], producers == 0 ? 0 : producers - 1});
            }   // the Feeds are the Streamer's, the Releases the L2's,
                                                       // and the other ports' Moves their BlockMovers'
        clear();
    }

    void connect(Link<L3RowRead>& l3_reads, Link<Beat>& l3_data, Link<Beat>& l3_writes, Link<L2RowWrite>& l2_writes,
                 Link<L2RowRead>& l2_reads, Link<L2RowData>& l2_data, Link<SlotCredit>& credits) {
        l3_reads_ = &l3_reads;
        l3_data_ = &l3_data;
        l3_writes_ = &l3_writes;
        l2_writes_ = &l2_writes;
        l2_reads_ = &l2_reads;
        l2_data_ = &l2_data;
        credits_ = &credits;
    }
    // The L3 tile's credits for the slots the Writebacks produce into; `held`: the slots whose credit
    // the mover holds at the start (their first producer is a Writeback).
    void connect_l3_credits(Link<SlotCredit>& credits, std::vector<bool> held) {
        l3_credits_ = &credits;
        l3_initial_ = std::move(held);
        l3_held_ = l3_initial_;
        l3_credit_.assign(l3_initial_.size(), {});
    }

    void evaluate(Cycle now) override {
        if (!l3_reads_ || !l3_data_ || !l3_writes_ || !l2_writes_ || !l2_reads_ || !l2_data_ || !credits_)
            throw std::logic_error(where(now) + ": not connected");
        while (credits_->can_pop(now)) {
            const SlotCredit c = credits_->pop(now);
            if (c.slot >= config_.slots || held_[c.slot])
                throw std::logic_error(where(now) + ": a credit for slot " + std::to_string(c.slot) + ", which " +
                                       (c.slot >= config_.slots ? "does not exist" : "it already holds"));
            held_[c.slot] = true;
            credit_[c.slot] = {c.by, domain().edge(now)};   // its cause, and when it came (cause.hpp)
        }
        while (l3_credits_ && l3_credits_->can_pop(now)) {
            const SlotCredit c = l3_credits_->pop(now);
            if (c.slot >= l3_held_.size() || l3_held_[c.slot])
                throw std::logic_error(where(now) + ": an L3 credit for slot " + std::to_string(c.slot) + ", which " +
                                       (c.slot >= l3_held_.size() ? "does not exist" : "it already holds"));
            l3_held_[c.slot] = true;
            l3_credit_[c.slot] = {c.by, domain().edge(now)};
        }
        if (head_ == actions_.size()) return;
        const Action& a = actions_[head_];
        bool moved = false;
        std::optional<Stall> wait;
        const auto waiting = [&](Stall s) { if (!wait) wait = s; };
        prefetch(now, moved);   // the second tile buffer: L3 reads ahead of the L2 slot's credit
        std::optional<Cause> order;

        if (!started_) {
            if (a.action.kind == L2Action::Kind::Move) {
                if (!held_[a.action.slot]) {
                    // the slot's credit: its last tile not yet released (the mover busy if it read ahead)
                    moved ? counters().busy() : counters().stall(Stall::NoCredit);
                    return;
                }
                held_[a.action.slot] = false;
            }
            if (a.action.kind == L2Action::Kind::Writeback && l3_credits_ && a.action.l3_slot) {
                const std::uint32_t s3 = *a.action.l3_slot;
                if (s3 >= l3_held_.size())
                    throw std::logic_error(where(now) + ": a Writeback into L3 slot " + std::to_string(s3) + " of " +
                                           std::to_string(l3_held_.size()));
                if (!l3_held_[s3]) {
                    counters().stall(Stall::NoCredit);   // the L3 slot's credit: its last tile not yet released
                    return;
                }
                l3_held_[s3] = false;
            }
            started_ = true;
            if (!head_spanned_) counters().accept();   // a Move read ahead was accepted with its L3 request
            // Its gates (cause.hpp): the previous item on this port, and the slot credit it spent. A Writeback's data
            // gate is its first row back from L2 (note_data). A Move read ahead has its span already, from its L3
            // request (prefetch): only its credit is new.
            if (!head_spanned_) {
                if (!spans_.empty())
                    order = Cause{CauseKind::Order, Gate::Order, self(spans_.size() - 1),
                                  domain().edge(*spans_.back().completed + 1)};
                else
                    order = Cause{CauseKind::Order, Gate::Order, {}, domain().edge(0)};
                spans_.push_back({a.ticket, a.action.kind, a.action.tile, now, std::nullopt, {*order}});
                head_span_ = spans_.size() - 1;
                head_spanned_ = true;
                order.reset();
            }
            Span& sp = spans_[head_span_];
            if (a.action.kind == L2Action::Kind::Move) {
                const auto& [by, at] = credit_[a.action.slot];
                sp.causes.push_back({CauseKind::Credit, Gate::Credit, by, at});
            } else if (l3_credits_ && a.action.l3_slot) {
                const auto& [by, at] = l3_credit_[*a.action.l3_slot];
                sp.causes.push_back({CauseKind::Credit, Gate::Credit, by, at});
            }
        }
        const bool dense = a.action.layout != L2Action::Layout::Strided;
        if (a.action.kind == L2Action::Kind::Move) (dense ? move_dense(now, a.action, moved, waiting) : move(now, a.action, moved, waiting));
        else (dense ? writeback_dense(now, a.action, moved, waiting) : writeback(now, a.action, moved, waiting));

        // A dense Writeback ends with its last beat to L3; a dense Move with its last lane and its
        // whole response taken (the padding beats too: a next Move must not receive them); every
        // other transfer with its last row.
        const bool finished = !dense ? done_ == a.action.rows
                            : a.action.kind == L2Action::Kind::Writeback ? sent_ == a.action.dense_bytes()
                                                                         : done_ == a.action.rows && tile_.size() == a.action.dense_bytes();
        if (finished) {
            counters().complete();
            spans_[head_span_].completed = now;
            ++head_;
            started_ = false;
            requested_ = done_ = 0;
            sent_ = 0;
            rows_.clear();
            tile_.clear();
            pivot_.clear();
            source_.clear();
            head_spanned_ = false;
            if (next_requested_) {   // the next Move's tile, read ahead: its buffer and span become the head's
                tile_.swap(next_tile_);
                head_span_ = next_span_;
                head_spanned_ = true;
                requested_ = 1;      // its one request is made
                next_requested_ = false;
            }
            moved = true;
        }
        if (moved) counters().busy();
        else if (wait) counters().stall(*wait);
    }

    [[nodiscard]] bool idle() const override { return head_ == actions_.size(); }
    // Each Move or Writeback as it ran (docs/plans/debug-server-hierarchy-views.md §3.3): its action in
    // the L2 program, its kind and tile, the cycle it started (its credits taken) and the cycle it finished.
    struct Span {
        std::size_t ticket = 0;
        L2Action::Kind kind = L2Action::Kind::Move;
        TileID tile{};
        Cycle started = 0;
        std::optional<Cycle> completed;
        // What opened its gates (cause.hpp): order, the previous item on this port; credit, the slot's (a Move's L2
        // slot, a Writeback's L3 slot); data, a Writeback's first row back from L2, which names the slot's writer, and a
        // Move's first beat from L3, which names the item that filled its L3 slot (#1023 step 3c). The gates that set
        // `started` are order and credit: a Move's L3 rows and a Writeback's L2 rows arrive after it starts.
        std::vector<Cause> causes;
    };
    [[nodiscard]] const std::vector<Span>& spans() const { return spans_; }

    void check(Cycle now) const override {
        if (next_tile_.size() > std::size_t(config_.rows_per_slot) * config_.row_bytes || (!next_requested_ && !next_tile_.empty()))
            throw std::logic_error(where(now) + ": " + std::to_string(next_tile_.size()) +
                                   " bytes in the second tile buffer" + (next_requested_ ? "" : ", with no read ahead"));
        if (tile_.size() > std::size_t(config_.rows_per_slot) * config_.row_bytes)
            throw std::logic_error(where(now) + ": " + std::to_string(tile_.size()) + " bytes in a tile buffer of " +
                                   std::to_string(config_.rows_per_slot * config_.row_bytes));
        if (rows_.size() > config_.row_buffers)
            throw std::logic_error(where(now) + ": " + std::to_string(rows_.size()) + " rows held in " +
                                   std::to_string(config_.row_buffers) + " row buffers");
        if (head_ < actions_.size() && actions_[head_].action.kind == L2Action::Kind::Writeback &&
            requested_ - done_ > config_.read_window)
            throw std::logic_error(where(now) + ": " + std::to_string(requested_ - done_) +
                                   " rows requested and not sent on, past the read window of " +
                                   std::to_string(config_.read_window));
    }

    void reset() override { clear(); }

    [[nodiscard]] std::string describe() const override {
        if (head_ == actions_.size()) return "all " + std::to_string(actions_.size()) + " transfers done";
        const L2Action& a = actions_[head_].action;
        std::string d = std::string(to_string(a.kind)) + " " + std::to_string(head_ + 1) + " of " +
                        std::to_string(actions_.size()) + " (slot " + std::to_string(a.slot) + ", " + a.tile.to_string();
        if (!started_) d += ": waiting for the slot's credit" + std::string(requested_ ? ", its tile read ahead" : "");
        else d += ": " + std::to_string(done_) + " of " + std::to_string(a.rows) + " rows done, " +
                  std::to_string(requested_) + " requested";
        d += ")";
        if (next_requested_) d += "; the next Move's tile read ahead, " + std::to_string(next_tile_.size()) + " bytes in";
        d += "; credits held:";
        for (std::uint32_t s = 0; s < config_.slots; ++s)
            if (held_[s]) d += " " + std::to_string(s);
        return d;
    }

    [[nodiscard]] const Config& config() const { return config_; }
    // Holds slot `slot`'s credit: the slot is free for its next Move.
    [[nodiscard]] bool holds(std::uint32_t slot) const { return held_.at(slot); }
    // Holds L3 slot `slot`'s credit: the slot is free for its next Writeback.
    [[nodiscard]] bool holds_l3(std::uint32_t slot) const { return slot < l3_held_.size() && l3_held_[slot]; }

private:
    struct Action {
        std::size_t ticket;
        L2Action action;
        std::uint32_t residency = 0;   // a Writeback's: the slot's producer it reads (l2_program.hpp)
    };
    struct Row {
        std::uint32_t row = 0;
        std::vector<std::uint8_t> bytes;   // filled so far (a Move), or the whole row (a Writeback)
        std::uint32_t sent = 0;            // a Writeback's bytes written out to L3
    };

    [[nodiscard]] std::string where(Cycle now) const {
        return "cycle::BlockMover " + name() + " at cycle " + std::to_string(now);
    }
    [[nodiscard]] std::uint64_t l3_row(const L2Action& a, std::uint32_t row) const {
        return a.l3_address + std::uint64_t(row) * a.l3_pitch;
    }

    template <class Waiting>
    void move(Cycle now, const L2Action& a, bool& moved, Waiting&& waiting) {
        // The oldest complete row to L2.
        if (!rows_.empty() && rows_.front().bytes.size() == config_.row_bytes) {
            if (l2_writes_->can_push(now)) {
                Row r = std::move(rows_.front());
                rows_.pop_front();
                l2_writes_->push(now, L2RowWrite{++id_, a.slot, r.row, a.rows, a.tile, std::move(r.bytes), false, self()});
                ++done_;
                moved = true;
            } else {
                waiting(Stall::NoCredit);
            }
        }
        // One beat from L3, into the oldest row still filling: L3 returns them in order.
        if (l3_data_->can_pop(now)) {
            Row* filling = nullptr;
            for (Row& r : rows_)
                if (r.bytes.size() < config_.row_bytes) {
                    filling = &r;
                    break;
                }
            const Beat& b = l3_data_->peek(now);
            const std::uint64_t want = filling ? l3_row(a, filling->row) + filling->bytes.size() : 0;
            if (!filling || b.tag != filling->row || b.address != want || b.bytes.size() != config_.bus_bytes)
                throw std::logic_error(where(now) + ": a beat from L3 at " + std::to_string(b.address) + " (row " +
                                       std::to_string(b.tag) + ", " + std::to_string(b.bytes.size()) + " bytes), " +
                                       (filling ? "expected " + std::to_string(config_.bus_bytes) + " bytes at " +
                                                      std::to_string(want) + " for row " + std::to_string(filling->row)
                                                : std::string("with no row requested")));
            const Beat beat = l3_data_->pop(now);
            note_l3_data(now, beat);
            filling->bytes.insert(filling->bytes.end(), beat.bytes.begin(), beat.bytes.end());
            moved = true;
        } else {
            for (const Row& r : rows_)
                if (r.bytes.size() < config_.row_bytes) {
                    waiting(Stall::NoData);   // a requested row's beats have not come
                    break;
                }
        }
        // The next row's request.
        if (requested_ < a.rows && rows_.size() < config_.row_buffers) {
            if (l3_reads_->can_push(now)) {
                l3_reads_->push(now, L3RowRead{++id_, l3_row(a, requested_), config_.row_bytes, requested_, self()});
                rows_.push_back(Row{requested_, {}, 0});
                ++requested_;
                moved = true;
            } else {
                waiting(Stall::NoCredit);
            }
        }
    }

    template <class Waiting>
    void writeback(Cycle now, const L2Action& a, bool& moved, Waiting&& waiting) {
        // One beat of the oldest row out to L3.
        if (!rows_.empty()) {
            if (l3_writes_->can_push(now)) {
                Row& r = rows_.front();
                Beat b;
                b.id = ++id_;
                b.address = l3_row(a, r.row) + r.sent;
                b.bytes.assign(r.bytes.begin() + r.sent, r.bytes.begin() + r.sent + config_.bus_bytes);
                b.tag = r.row;
                b.first = r.sent == 0;
                r.sent += config_.bus_bytes;
                b.last = r.sent == config_.row_bytes;
                b.by = self();   // the slot's producer (cause.hpp)
                l3_writes_->push(now, std::move(b));
                if (r.sent == config_.row_bytes) {
                    rows_.pop_front();
                    ++done_;
                }
                moved = true;
            } else {
                waiting(Stall::NoCredit);
            }
        }
        // A row from L2, while a row buffer is free; they return in order.
        if (l2_data_->can_pop(now) && rows_.size() < config_.row_buffers) {
            const L2RowData& d = l2_data_->peek(now);
            const std::uint32_t want = done_ + static_cast<std::uint32_t>(rows_.size());
            if (d.slot != a.slot || !(d.tile == a.tile) || d.row != want || d.bytes.size() != config_.row_bytes)
                throw std::logic_error(where(now) + ": a row from L2 (slot " + std::to_string(d.slot) + ", " +
                                       d.tile.to_string() + " row " + std::to_string(d.row) + "), expected row " +
                                       std::to_string(want) + " of " + a.tile.to_string() + " in slot " +
                                       std::to_string(a.slot));
            L2RowData data = l2_data_->pop(now);
            note_data(now, data);
            rows_.push_back(Row{data.row, std::move(data.bytes), 0});
            moved = true;
        } else if (rows_.empty() && requested_ > done_) {
            waiting(Stall::NoData);
        }
        // The next row's request, within the read window.
        if (requested_ < a.rows && requested_ - done_ < config_.read_window) {
            if (l2_reads_->can_push(now)) {
                l2_reads_->push(now, L2RowRead{++id_, a.slot, requested_, a.tile, requested_ == 0, requested_ + 1 == a.rows,
                                               actions_[head_].residency, false, self()});
                ++requested_;
                moved = true;
            } else {
                waiting(Stall::NoCredit);
            }
        }
    }

    // A Move the second tile buffer reads ahead: dense, whole tile, one request (not permuted).
    [[nodiscard]] static bool reads_ahead(const L2Action& a) {
        return a.kind == L2Action::Kind::Move && a.layout != L2Action::Layout::Strided && !a.pivot_address;
    }
    // One L3 beat of a dense Move's tile into `buf`, checked as move_dense checks it.
    void take_beat(Cycle now, const L2Action& a, std::vector<std::uint8_t>& buf, std::size_t span) {
        const Beat& b = l3_data_->peek(now);
        const std::uint64_t want = a.l3_address + buf.size();
        if (b.tag != 0 || b.address != want || b.bytes.size() != config_.bus_bytes || buf.size() + b.bytes.size() > a.dense_bytes())
            throw std::logic_error(where(now) + ": a beat from L3 at " + std::to_string(b.address) + " (" +
                                   std::to_string(b.bytes.size()) + " bytes), expected " + std::to_string(config_.bus_bytes) +
                                   " bytes at " + std::to_string(want) + " of the dense tile " + a.tile.to_string() +
                                   ", read ahead");
        const Beat beat = l3_data_->pop(now);
        note_l3_data(now, beat, span);
        buf.insert(buf.end(), beat.bytes.begin(), beat.bytes.end());
    }
    // The second tile buffer (above): the head Move's tile, read ahead and still arriving before its slot's credit;
    // else, once the head's tile is all in, the next Move's request and its beats.
    void prefetch(Cycle now, bool& moved) {
        if (config_.tile_buffers < 2) return;
        const L2Action& h = actions_[head_].action;
        if (!reads_ahead(h)) return;
        if (!started_ && requested_) {   // the head was read ahead: its beats come before its credit
            if (tile_.size() < h.dense_bytes() && l3_data_->can_pop(now)) {
                take_beat(now, h, tile_, head_span_);
                moved = true;
            }
            if (tile_.size() < h.dense_bytes()) return;
        }
        if (requested_ == 0 || tile_.size() < h.dense_bytes() || head_ + 1 >= actions_.size()) return;
        const L2Action& nx = actions_[head_ + 1].action;
        if (!reads_ahead(nx)) return;
        if (!next_requested_) {
            if (l3_reads_->can_push(now)) {
                // The next Move starts here, with its L3 request: its order gate is the head, whose tile is all in
                // (the second buffer's turn); its L2 slot's credit is a gate of its writes, spent when it is the head.
                const Action& na = actions_[head_ + 1];
                spans_.push_back({na.ticket, nx.kind, nx.tile, now, std::nullopt,
                                  {Cause{CauseKind::Order, Gate::Order, self(head_span_), domain().edge(now)}}});
                next_span_ = spans_.size() - 1;
                counters().accept();   // held from its request: two Moves in the mover while they overlap
                l3_reads_->push(now, L3RowRead{++id_, nx.l3_address, static_cast<std::uint32_t>(nx.dense_bytes()), 0,
                                               self(next_span_)});
                next_requested_ = true;
                moved = true;
            }
            return;
        }
        if (next_tile_.size() < nx.dense_bytes() && l3_data_->can_pop(now)) {
            take_beat(now, nx, next_tile_, next_span_);
            moved = true;
        }
    }

    // A dense Move: the whole tile from L3 into the tile buffer, its lanes out to L2.
    template <class Waiting>
    void move_dense(Cycle now, const L2Action& a, bool& moved, Waiting&& waiting) {
        // Sizes checked against the row and the tile buffer when the program was (validate_l2_program).
        const std::uint32_t e = a.element_bytes, whole = a.tile_rows * a.tile_cols * e;
        const bool columns = a.layout == L2Action::Layout::DenseColumns;
        const bool permuted = a.pivot_address.has_value();
        // L2 row `done_` is lane m's vector v (l2_program.hpp: row v·D + m), elements [k0, k1) of the lane; a row
        // no lane fills goes as zeros. A lane of one vector is row m, whole. A lane over N consecutive rows (a span,
        // #941): row m·N + v holds its elements [v·E, (v + 1)·E).
        const std::uint32_t n = a.lane_elements(), d = a.row_elements(), N = a.lane_rows();
        const bool cut = a.vectors() > 1;
        const std::uint32_t v = cut ? done_ / a.vector : done_ % N, m = cut ? done_ % a.vector : done_ / N;
        const bool filler = m >= a.lanes();
        const std::uint32_t k0 = v * d, k1 = std::min(n, k0 + d);
        // The next row to L2, once its bytes are in: its lane's (a tile row's), or (a column) the whole tile's; a
        // permuted Move's lane, its source row's, once the pivot has said which.
        if (done_ < a.rows && (!permuted || !source_.empty())) {
            const std::uint32_t from = filler ? 0 : permuted ? source_[m] : m;
            const std::size_t need = filler ? 0 : columns ? whole : (std::size_t(from) * n + k1) * e;
            if (tile_.size() >= need) {
                if (l2_writes_->can_push(now)) {
                    std::vector<std::uint8_t> row(config_.row_bytes, 0);
                    if (filler) {   // a row no lane fills: zeros
                        (void)0;
                    } else if (columns) {
                        for (std::uint32_t r = k0; r < k1; ++r)
                            for (std::uint32_t b = 0; b < e; ++b)
                                row[std::size_t(r - k0) * e + b] = tile_[(std::size_t(r) * a.tile_cols + m) * e + b];
                    } else {
                        std::copy(tile_.begin() + (std::size_t(from) * n + k0) * e,
                                  tile_.begin() + (std::size_t(from) * n + k1) * e, row.begin());
                    }
                    l2_writes_->push(now, L2RowWrite{++id_, a.slot, done_, a.rows, a.tile, std::move(row), false, self()});
                    ++done_;
                    moved = true;
                } else {
                    waiting(Stall::NoCredit);
                }
            }
        }
        // One beat from L3: they return in order, a permuted Move's pivot first.
        if (permuted && pivot_.size() < a.pivot_bytes()) {
            if (l3_data_->can_pop(now)) {
                const Beat& b = l3_data_->peek(now);
                const std::uint64_t want = *a.pivot_address + pivot_.size();
                if (b.tag != 0 || b.address != want || b.bytes.size() != config_.bus_bytes)
                    throw std::logic_error(where(now) + ": a beat from L3 at " + std::to_string(b.address) + " (" +
                                           std::to_string(b.bytes.size()) + " bytes), expected " +
                                           std::to_string(config_.bus_bytes) + " bytes at " + std::to_string(want) +
                                           " of the pivot of " + a.tile.to_string());
                const Beat beat = l3_data_->pop(now);   // the pivot's: its tile's first beat is the data gate
                pivot_.insert(pivot_.end(), beat.bytes.begin(), beat.bytes.end());
                if (pivot_.size() == a.pivot_bytes()) source_ = sources(now, a);
                moved = true;
            } else if (requested_) {
                waiting(Stall::NoData);
            }
        } else if (l3_data_->can_pop(now)) {
            const Beat& b = l3_data_->peek(now);
            const std::uint64_t want = a.l3_address + tile_.size();
            if (requested_ == 0 || b.tag != 0 || b.address != want || b.bytes.size() != config_.bus_bytes ||
                tile_.size() + b.bytes.size() > a.dense_bytes())
                throw std::logic_error(where(now) + ": a beat from L3 at " + std::to_string(b.address) + " (" +
                                       std::to_string(b.bytes.size()) + " bytes), expected " +
                                       std::to_string(config_.bus_bytes) + " bytes at " + std::to_string(want) +
                                       " of the dense tile " + a.tile.to_string());
            const Beat beat = l3_data_->pop(now);
            note_l3_data(now, beat);
            tile_.insert(tile_.end(), beat.bytes.begin(), beat.bytes.end());
            moved = true;
        } else if (requested_ && tile_.size() < a.dense_bytes()) {
            waiting(Stall::NoData);
        }
        // The tile's one request; a permuted Move's pivot's before it.
        const std::uint32_t requests = permuted ? 2 : 1;
        if (requested_ < requests) {
            if (l3_reads_->can_push(now)) {
                const bool pivot = permuted && requested_ == 0;
                l3_reads_->push(now, L3RowRead{++id_, pivot ? *a.pivot_address : a.l3_address,
                                               static_cast<std::uint32_t>(pivot ? a.pivot_bytes() : a.dense_bytes()), 0,
                                               self()});
                ++requested_;
                moved = true;
            } else {
                waiting(Stall::NoCredit);
            }
        }
    }

    // A permuted Move's lanes, from its pivot: the tile's rows in order, row d swapped with row P[d] for
    // d = 0, 1, ... in turn (getrf's order, as L-B applies them). Lane r takes row source[r].
    std::vector<std::uint32_t> sources(Cycle now, const L2Action& a) const {
        std::vector<std::uint32_t> source(a.tile_rows);
        for (std::uint32_t r = 0; r < a.tile_rows; ++r) source[r] = r;
        for (std::uint32_t d = 0; d < a.tile_rows; ++d) {
            std::int32_t p = 0;
            std::memcpy(&p, pivot_.data() + std::size_t(d) * 4, 4);
            if (p < std::int32_t(d) || p >= std::int32_t(a.tile_rows))
                throw BlockMoverFault(where(now) + ": the pivot of " + a.tile.to_string() + " has entry " + std::to_string(d) +
                                      " = " + std::to_string(p) + ": each is a row from " + std::to_string(d) + " to " +
                                      std::to_string(a.tile_rows - 1));
            std::swap(source[d], source[std::uint32_t(p)]);
        }
        return source;
    }

    // A dense Writeback: the slot's rows from L2, packed into the tile buffer, out to L3 by beats.
    template <class Waiting>
    void writeback_dense(Cycle now, const L2Action& a, bool& moved, Waiting&& waiting) {
        const auto lane = static_cast<std::uint32_t>(a.lane_bytes());
        const std::uint32_t bus = config_.bus_bytes, whole = a.tile_rows * a.tile_cols * a.element_bytes;
        // A lane over N consecutive rows (a span, #941): row m·N + c holds elements [c·E, (c + 1)·E) of the lane.
        const std::uint32_t N = a.lane_rows(), E = a.row_elements();
        // The next beat out to L3, once its bytes are in (the last one padded with zeros).
        if (sent_ < a.dense_bytes()) {
            const bool all_in = done_ == a.rows;
            if (tile_.size() >= std::size_t(sent_) + bus || (all_in && sent_ < a.dense_bytes())) {
                if (l3_writes_->can_push(now)) {
                    if (all_in && tile_.size() < a.dense_bytes()) tile_.resize(a.dense_bytes(), 0);
                    Beat b;
                    b.id = ++id_;
                    b.address = a.l3_address + sent_;
                    b.bytes.assign(tile_.begin() + sent_, tile_.begin() + sent_ + bus);
                    b.tag = 0;
                    b.first = sent_ == 0;
                    sent_ += bus;
                    b.last = sent_ == a.dense_bytes();
                    b.by = self();   // the slot's producer (cause.hpp)
                    l3_writes_->push(now, std::move(b));
                    moved = true;
                } else {
                    waiting(Stall::NoCredit);
                }
            }
        }
        // A row from L2: its first tile_cols elements (a span's row: its elements of the lane) into the tile buffer;
        // they return in order.
        if (l2_data_->can_pop(now)) {
            const L2RowData& d = l2_data_->peek(now);
            if (d.slot != a.slot || !(d.tile == a.tile) || d.row != done_ || d.bytes.size() != config_.row_bytes)
                throw std::logic_error(where(now) + ": a row from L2 (slot " + std::to_string(d.slot) + ", " +
                                       d.tile.to_string() + " row " + std::to_string(d.row) + "), expected row " +
                                       std::to_string(done_) + " of " + a.tile.to_string() + " in slot " +
                                       std::to_string(a.slot));
            const L2RowData data = l2_data_->pop(now);
            note_data(now, data);
            const std::uint32_t c = done_ % N;
            const std::uint32_t take =
                N == 1 ? lane : (std::min(a.lane_elements(), (c + 1) * E) - c * E) * a.element_bytes;
            tile_.insert(tile_.end(), data.bytes.begin(), data.bytes.begin() + take);
            ++done_;
            if (done_ == a.rows && tile_.size() != whole)
                throw std::logic_error(where(now) + ": " + std::to_string(tile_.size()) + " bytes packed of a " +
                                       std::to_string(whole) + "-byte tile");
            moved = true;
        } else if (requested_ > done_) {
            waiting(Stall::NoData);
        }
        // The next row's request, within the read window.
        if (requested_ < a.rows && requested_ - done_ < config_.read_window) {
            if (l2_reads_->can_push(now)) {
                l2_reads_->push(now, L2RowRead{++id_, a.slot, requested_, a.tile, requested_ == 0, requested_ + 1 == a.rows,
                                               actions_[head_].residency, false, self()});
                ++requested_;
                moved = true;
            } else {
                waiting(Stall::NoCredit);
            }
        }
    }

    // This port's item `span` (cause.hpp); its current one by default.
    [[nodiscard]] EventRef self(std::optional<std::size_t> span = std::nullopt) const {
        return {EventRef::Unit::Mover, config_.port, static_cast<std::uint32_t>(span ? *span : head_span_)};
    }
    // A Move's first beat of its tile from L3: its data gate, opened by the item that filled the slot, when the slot
    // became READY (#1023 step 3c; a beat that names none, the single-tile system's, at its arrival). A permuted Move's
    // pivot, read first from a slot of its own, is not its data gate: the tile supplies the rows it writes (CodeRabbit
    // on #1030). One data gate an event, so the pivot's producer is not recorded.
    void note_l3_data(Cycle now, const Beat& b, std::optional<std::size_t> span = std::nullopt) {
        Span& sp = spans_.at(span.value_or(head_span_));
        if (std::none_of(sp.causes.begin(), sp.causes.end(), [](const Cause& c) { return c.gate == Gate::Data; }))
            sp.causes.push_back({CauseKind::Data, Gate::Data, b.by, b.by ? b.at : domain().edge(now)});
    }
    // A Writeback's first row back from L2: its data gate, opened by the slot's writer.
    void note_data(Cycle now, const L2RowData& d) {
        Span& sp = spans_.at(head_span_);
        if (std::none_of(sp.causes.begin(), sp.causes.end(), [](const Cause& c) { return c.gate == Gate::Data; }))
            sp.causes.push_back({CauseKind::Data, Gate::Data, d.by, domain().edge(now)});
    }

    void clear() {
        spans_.clear();
        credit_.assign(config_.slots, {});
        l3_credit_.assign(l3_initial_.size(), {});
        held_.assign(config_.slots, true);
        for (std::uint32_t s = 0; s < config_.slots; ++s) held_[s] = mover_holds_at_start(program_, s, config_.port);
        head_ = 0;
        started_ = false;
        requested_ = done_ = 0;
        sent_ = 0;
        rows_.clear();
        tile_.clear();
        next_tile_.clear();
        next_requested_ = false;
        head_span_ = next_span_ = 0;
        head_spanned_ = false;
        pivot_.clear();
        source_.clear();
        id_ = 0;
        l3_held_ = l3_initial_;
    }

    Config config_;
    L2Program program_;
    std::vector<Action> actions_;
    std::vector<Span> spans_;
    std::vector<bool> held_;     // the slots whose credit the mover holds
    // By slot: the cause of the credit it holds, and when it came (none and 0: held from the start).
    std::vector<std::pair<EventRef, Picoseconds>> credit_, l3_credit_;
    std::size_t head_ = 0;
    bool started_ = false;
    std::uint32_t requested_ = 0, done_ = 0;
    std::deque<Row> rows_;
    std::vector<std::uint8_t> tile_;   // a dense transfer's tile buffer
    std::vector<std::uint8_t> next_tile_;   // the second: the next dense Move's tile, read ahead
    bool next_requested_ = false;           // the next Move's L3 request is made
    std::size_t head_span_ = 0, next_span_ = 0;   // the head Move's span, and the next one's once it is read ahead
    bool head_spanned_ = false;                   // the head has its span (from its start, or its read ahead)
    std::vector<std::uint8_t> pivot_;  // a permuted Move's pivot, as it arrives
    std::vector<std::uint32_t> source_;   // a permuted Move's lanes: the tile row each takes (once the pivot is in)
    std::uint32_t sent_ = 0;           // a dense Writeback's bytes written out to L3
    std::uint64_t id_ = 0;
    Link<L3RowRead>* l3_reads_ = nullptr;
    Link<Beat>* l3_data_ = nullptr;
    Link<Beat>* l3_writes_ = nullptr;
    Link<L2RowWrite>* l2_writes_ = nullptr;
    Link<L2RowRead>* l2_reads_ = nullptr;
    Link<L2RowData>* l2_data_ = nullptr;
    Link<SlotCredit>* credits_ = nullptr;
    Link<SlotCredit>* l3_credits_ = nullptr;
    std::vector<bool> l3_initial_, l3_held_;   // the L3 slots whose credit the mover holds
};

// The BlockMover and its L2 together, every cycle: the mover never holds a slot's credit while
// the L2's slot is live.
inline void check_l2_slot_credits(const BlockMover& bm, const L2& l2) {
    const std::uint32_t slots = l2.config().slots;
    if (bm.config().slots != slots)
        throw std::logic_error("check_l2_slot_credits: " + bm.name() + " has " + std::to_string(bm.config().slots) +
                               " slot credits, " + l2.name() + " " + std::to_string(slots) + " slots");
    for (std::uint32_t s = 0; s < slots; ++s)
        if (bm.holds(s) && l2.live(s))
            throw std::logic_error("check_l2_slot_credits: " + bm.name() + " holds slot " + std::to_string(s) +
                                   "'s credit while " + l2.name() + "'s slot is " +
                                   sw::kpu::timing::SlotPool::name(l2.state(s)));
}

// The same over an L2's BlockMover ports (#618): each slot's credit is with at most one of them, and
// with none while the slot is live.
inline void check_l2_slot_credits(const std::vector<BlockMover*>& bms, const L2& l2) {
    for (const BlockMover* bm : bms) check_l2_slot_credits(*bm, l2);
    for (std::uint32_t s = 0; s < l2.config().slots; ++s) {
        std::string holders;
        int n = 0;
        for (const BlockMover* bm : bms)
            if (bm->holds(s)) {
                holders += (n++ ? ", " : "") + bm->name();
            }
        if (n > 1)
            throw std::logic_error("check_l2_slot_credits: slot " + std::to_string(s) + "'s credit is held by " +
                                   holders + ": a credit has one holder");
    }
}

}  // namespace sw::kpu::cycle
