#pragma once
// ============================================================================
// include/sw/kpu/cycle/memory/dma_engine.hpp
// A DMA engine on the cycle core (#538; docs/plans/cycle-based-kpu-prototype.md §4.1, §4.3):
// it executes a program's Loads and Stores (l3_program.hpp) between one DRAM channel
// (Lpddr5Channel, on its request and response links) and one L3 tile (L3Tile, on a direct link).
//
//   Load   starts, in the program's order, once the engine holds its slot's credit, and spends
//          it. Its tile is split into 64-byte bursts, each a DRAM read; each read's bytes are
//          pushed to the L3 tile as one beat, when the L3 link has a credit. It completes when its
//          last beat is pushed. The slot's credit comes back only when the tile's Release frees it.
//   Fill   as a Load, but its beats come from the program, not DRAM: no burst, no window, only
//          the slot's credit and the L3 link's (l3_program.hpp).
//   Store  starts with no wait: in the program's order, but past Loads waiting for their credits
//          (docs/plans/dma-gather-scatter.md §3.5), unless one of those Loads will read DRAM bytes the
//          Store writes (a gather's: its table and indices), or an earlier Store has not started
//          yet. A Store needs no credit, so none waits on one, and its staged beats always drain.
//          The L3 tile ejects the slot's beats into
//          the engine's STORE BUFFER (`store_buffer_beats` of them, popped only with room); each
//          staged beat becomes a DRAM write, which leaves the buffer as it is sent. It completes
//          when its last write is acknowledged.
// The engine holds every slot's credit at the start but those whose first producer is the
// BlockMover's Write (#548, the join: the BlockMover's Reads and Writes are not the engine's). A Load waiting for a credit holds the
// Loads and Fills after it (they start in order) and passes only Stores; commands already started keep going. The
// started commands are kept in the program's order, so the order rules below read "earlier" as the program does.
//
// THE BURST WINDOWS. At most `window` reads and `write_window` writes are in flight. A read is in
// flight from its request until its beat has been pushed to L3: its response is always taken off
// the response link, into a landing buffer the read window bounds, so a read waiting for L3 never
// holds up the writes' acknowledgments behind it. The two windows are separate so that the store
// path always drains: a Store's writes never wait on reads, which can wait on L3 (over the NoC,
// behind the very ejections the Stores drain; noc_fabric.hpp). Each cycle the engine sends at
// most one burst: the oldest started command's next one (a Load's next read, or a Store's first
// staged beat) that its window allows.
//
// THE PROGRAM'S ORDER ON DRAM. A burst waits while an earlier command, in the program's order,
// has not yet sent its own burst to the same 64 bytes, when either of the two is a write: a Load
// reads what the Stores before it wrote, a Store never overwrites bytes a Load before it has yet
// to read, and two Stores land in order. The request link is a FIFO and the channel takes each
// request's bytes as it accepts it (lpddr5_channel.hpp), so sending in order is enough.
// (A Store whose bytes an earlier Load has yet to read is the one case in which a write waits on
// a read, and so on L3; a program that keeps the bytes it stores apart from those it still has to
// load never has it.)
//
// GATHER AND SCATTER (docs/plans/dma-gather-scatter.md). A Load or Store with a row map (L3RowMap)
// first reads its indices from DRAM: the 64-byte bursts that cover them, in the read window, ordered
// after any earlier Store to those bytes, so indices an earlier Store wrote are read after it. Each
// index is checked as it lands: one outside the table is a DmaFault, naming the row and the value.
// Once every index has landed, the tile's burst j (its bytes j*64 to j*64 + 63, row k = j*64 /
// row_bytes) goes to table + index[k] * row_stride + column_offset + (j*64 mod row_bytes). The L3
// sees the tile at the offsets a Load's or Store's would. Its order rules hold burst by burst: a
// command whose indices have not all landed holds every burst to its table that the rules would
// order after it. A scatter's writes go in the tile's order, so of two rows to one address the
// later lands last.
//
// Each cycle, in this order: (1) every landed slot credit is taken; (2) the oldest DRAM response
// is taken: a read's beat lands in the landing buffer, a write's acknowledgment is counted; (3)
// the oldest landed beat is pushed to L3, if the L3 link has a credit; (4) one ejected beat is
// staged, if the store buffer has room; (5) one burst is sent, within its window and with the
// request link's credit; (6) the next command starts, if it can.
//
// COUNTERS. A command is an item (counters.hpp): it arrives when it starts and completes when its
// last burst does. The engine is busy in a cycle anything moves, or while bursts are in flight;
// otherwise stalled on what blocked it (no credit: a slot's, L3's, the request link's, a window
// or the store buffer). dma() adds the engine's own: bursts, the most in flight, and the cycles
// each cause held something up (several can in one cycle).
//
// EVENTS (memory_events.hpp): with a sink attached (set_events), the engine reports each action's
// start and completion, each burst's post and retirement, the store buffer's occupancy when it
// changes, and the causes that held something up in a cycle. It only reports: nothing it does
// depends on the sink.
//
// CHECKS, every cycle: the windows and the store buffer within their bounds, and a slot credit
// never received twice. check_slot_credits() checks the engine and its L3 tile together: a slot's
// credit is never with the engine while the slot is live.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/memory/l3_program.hpp>
#include <sw/kpu/cycle/memory/l3_tile.hpp>
#include <sw/kpu/cycle/memory/lpddr5_channel.hpp>
#include <sw/kpu/cycle/memory/memory_events.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

// An index a gather or scatter read from DRAM names no row of its table: the program's data is wrong,
// and the run stops, as L-B refuses it.
class DmaFault : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct DmaCounts {
    std::uint64_t loads = 0, stores = 0, fills = 0; // completed
    std::uint64_t read_bursts = 0, write_bursts = 0; // sent (a gather's or scatter's rows included)
    std::uint64_t index_bursts = 0;                  // sent: the indices' reads, apart from read_bursts
    std::uint64_t max_in_flight = 0;                 // reads and writes together
    std::uint64_t max_reads_in_flight = 0, max_writes_in_flight = 0;
    std::array<std::uint64_t, kDmaWaits> waits{};    // cycles each cause held something up
    [[nodiscard]] std::uint64_t waited(DmaWait w) const { return waits[static_cast<std::size_t>(w)]; }
};

class DmaEngine : public Component {
public:
    struct Config {
        std::uint32_t slots = 2;               // the L3 tile's: the engine starts with every credit
        std::uint32_t slot_bytes = 4096;       // the L3 tile's, to check the program
        std::size_t window = 8;                // reads in flight
        std::size_t store_buffer_beats = 4;
        std::size_t write_window = 0;          // writes in flight; 0 = `window` (last: older positional
                                               // initializers keep their meaning)
    };
    // When each command started and completed, for the tests; and what opened its gates (cause.hpp; #1023 step 3c): a
    // Load's or Fill's slot credit (from the residency's last reader; none for a credit held at the start), and a
    // Store's data (its first beat into the store buffer, which names the send that ejected it).
    struct Span {
        std::uint64_t ticket = 0;
        Cycle started = 0;
        std::optional<Cycle> completed;
        std::vector<Cause> causes;
    };

    DmaEngine(std::string name, Domain& d, Config cfg, const L3Program& program)
        : Component(std::move(name), d), config_(cfg) {
        if (config_.write_window == 0) config_.write_window = cfg.window;
        if (cfg.slots == 0 || cfg.window == 0 || cfg.store_buffer_beats == 0)
            throw std::invalid_argument("cycle::DmaEngine " + this->name() +
                                        ": slots, the window and the store buffer must be positive");
        validate_l3_program(program, cfg.slots, cfg.slot_bytes, "cycle::DmaEngine " + this->name());
        initial_.assign(cfg.slots, true);
        for (std::uint32_t s = 0; s < cfg.slots; ++s) initial_[s] = !blockmover_holds_at_start(program, s);
        for (std::size_t i = 0; i < program.size(); ++i)
            if (program[i].kind == L3Action::Kind::Load || program[i].kind == L3Action::Kind::Fill ||
                program[i].kind == L3Action::Kind::Store) {   // Releases are the tile's, Reads and Writes the BlockMover's
                by_ticket_[i] = commands_.size();
                Command c;
                c.ticket = i;
                c.action = program[i];
                commands_.push_back(std::move(c));
            }
        clear();
    }

    void connect(Link<DramRequest>& to_dram, Link<DramResponse>& from_dram, Link<L3Beat>& to_l3,
                 Link<L3Beat>& from_l3, Link<SlotCredit>& credits) {
        to_dram_ = &to_dram;
        from_dram_ = &from_dram;
        to_l3_ = &to_l3;
        from_l3_ = &from_l3;
        credits_ = &credits;
    }

    // The sink this engine reports to, as engine `engine` (null: none, the default).
    void set_events(MemoryEvents* events, std::uint32_t engine = 0) {
        events_ = events;
        engine_ = engine;
    }

    void evaluate(Cycle now) override {
        if (!to_dram_ || !from_dram_ || !to_l3_ || !from_l3_ || !credits_)
            throw std::logic_error("cycle::DmaEngine " + name() + ": not connected");
        bool moved = false;
        std::array<bool, kDmaWaits> waiting{};
        auto wait = [&](DmaWait w) { waiting[static_cast<std::size_t>(w)] = true; };

        // 1. Slot credits back from L3.
        while (credits_->can_pop(now)) {
            const SlotCredit c = credits_->pop(now);
            if (c.slot >= config_.slots || held_[c.slot])
                throw std::logic_error(where(now) + ": a credit for slot " + std::to_string(c.slot) +
                                       ", which it already holds or does not have");
            held_[c.slot] = true;
            credit_cause_[c.slot] = {c.by, domain().edge(now)};   // its cause, and when it came
            moved = true;
        }
        // 2. The oldest DRAM response, always taken.
        if (from_dram_->can_pop(now)) {
            DramResponse r = from_dram_->pop(now);
            const auto it = in_flight_.find(r.id);
            if (it == in_flight_.end())
                throw std::logic_error(where(now) + ": a DRAM response to request " + std::to_string(r.id) +
                                       ", which it never sent");
            if (it->second.index) {   // a gather's or scatter's indices: decoded and checked, not to L3
                land_indices(now, it->second, r.bytes);
                --reads_;
                if (events_) events_->burst_retired(engine_, domain().edge(now), r.id);
                in_flight_.erase(it);
            } else if (commands_[it->second.command].action.kind == L3Action::Kind::Load) {
                if (it->second.answered)
                    throw std::logic_error(where(now) + ": a second DRAM response to read " + std::to_string(r.id));
                it->second.answered = true;
                landed_.push_back({r.id, std::move(r.bytes)});
            } else {
                --writes_;
                if (events_) events_->burst_retired(engine_, domain().edge(now), r.id);
                finish_burst(now, it);
            }
            moved = true;
        }
        // 3. The oldest landed read's beat, to L3; with none, the oldest Fill's next beat.
        const std::optional<std::size_t> fill = landed_.empty() ? next_fill() : std::nullopt;
        if (fill) {
            if (to_l3_->can_push(now)) {
                Command& c = commands_[*fill];
                L3Beat b;
                b.id = ++beat_id_;
                b.ticket = c.ticket;
                b.slot = c.action.slot;
                b.offset = c.sent * kL3BeatBytes;
                b.tile_bytes = c.action.bytes;
                b.by = self(c.span);
                b.bytes.assign(c.action.data.begin() + b.offset, c.action.data.begin() + b.offset + kL3BeatBytes);
                to_l3_->push(now, std::move(b));
                ++c.sent;
                if (++c.done == c.bursts()) complete(now, *fill);
                moved = true;
            } else {
                wait(DmaWait::L3Credit);
            }
        } else if (!landed_.empty()) {
            if (to_l3_->can_push(now)) {
                const auto it = in_flight_.find(landed_.front().id);
                const Command& c = commands_[it->second.command];
                L3Beat b;
                b.id = ++beat_id_;
                b.ticket = c.ticket;
                b.slot = c.action.slot;
                b.offset = it->second.offset;
                b.tile_bytes = c.action.bytes;
                b.by = self(c.span);
                b.bytes = std::move(landed_.front().bytes);
                const std::uint64_t id = landed_.front().id;
                landed_.pop_front();
                to_l3_->push(now, std::move(b));
                --reads_;
                if (events_) events_->burst_retired(engine_, domain().edge(now), id);
                finish_burst(now, it);
                moved = true;
            } else {
                wait(DmaWait::L3Credit);
            }
        }
        // 4. One ejected beat into the store buffer.
        if (from_l3_->can_pop(now)) {
            if (staged_.size() < config_.store_buffer_beats) {
                L3Beat b = from_l3_->pop(now);
                const auto t = by_ticket_.find(b.ticket);
                if (t == by_ticket_.end() || commands_[t->second].action.kind != L3Action::Kind::Store ||
                    commands_[t->second].action.slot != b.slot || commands_[t->second].action.bytes != b.tile_bytes)
                    throw std::logic_error(where(now) + ": an ejected beat of action " + std::to_string(b.ticket) +
                                           " (slot " + std::to_string(b.slot) + ", " + std::to_string(b.tile_bytes) +
                                           " bytes), which is not one of its Stores");
                note_store_data(now, commands_[t->second], b.by);
                staged_.push_back(std::move(b));
                if (events_) events_->store_buffer(engine_, domain().edge(now), staged_.size());
                moved = true;
            } else {
                wait(DmaWait::StoreBuffer);
            }
        }
        // 5. One burst: the oldest started command's next.
        if (send_burst(now, wait)) moved = true;
        // 6. The next command to start: the first not started, in the program's order, or a Store past
        // Loads waiting for their credits (one a cycle).
        std::optional<std::size_t> pick;
        bool blocked = false;   // a Load ahead waits for its credit
        for (std::size_t i = next_; i < commands_.size() && !pick; ++i) {
            const Command& c = commands_[i];
            if (c.started) continue;
            if (c.action.kind == L3Action::Kind::Load || c.action.kind == L3Action::Kind::Fill) {
                if (!blocked && held_[c.action.slot]) pick = i;
                else blocked = true;   // it, and the Loads after it, wait; a Store may still pass
                continue;
            }
            if (!blocked || !read_before(i)) pick = i;
            break;   // Stores keep their own order: none passes one that waits
        }
        if (blocked) wait(DmaWait::SlotCredit);
        if (pick) {
            Command& c = commands_[*pick];
            if (c.action.kind != L3Action::Kind::Store) held_[c.action.slot] = false;
            c.started = true;
            active_.insert(std::upper_bound(active_.begin(), active_.end(), *pick), *pick);
            Span sp;
            sp.ticket = c.ticket;
            sp.started = now;
            if (c.action.kind != L3Action::Kind::Store) {
                const auto& [by, at] = credit_cause_[c.action.slot];
                sp.causes.push_back({CauseKind::Credit, Gate::Credit, by, at});
            } else if (c.data) {
                sp.causes.push_back(*c.data);   // its first beat came before it started
            }
            spans_.push_back(std::move(sp));
            c.span = spans_.size() - 1;
            if (events_) events_->action_started(engine_, domain().edge(now), c.ticket, c.action);
            counters().accept();
            while (next_ < commands_.size() && commands_[next_].started) ++next_;
            moved = true;
        }

        std::optional<Stall> stall;
        std::uint32_t mask = 0;
        for (std::size_t w = 0; w < kDmaWaits; ++w)
            if (waiting[w]) {
                ++dma_.waits[w];
                mask |= 1u << w;
                if (!stall) stall = Stall::NoCredit;
            }
        if (events_ && mask) events_->dma_waits(engine_, domain().edge(now), mask);
        if (moved || !in_flight_.empty()) counters().busy();
        else if (stall) counters().stall(*stall);
    }

    [[nodiscard]] bool idle() const override { return next_ == commands_.size() && active_.empty() && staged_.empty(); }

    void check(Cycle now) const override {
        if (reads_ > config_.window || writes_ > config_.write_window || reads_ + writes_ != in_flight_.size() ||
            landed_.size() > reads_)
            throw std::logic_error(where(now) + ": " + std::to_string(reads_) + " reads (" + std::to_string(landed_.size()) +
                                   " landed) and " + std::to_string(writes_) + " writes in flight, " +
                                   std::to_string(in_flight_.size()) + " in all; the windows are " +
                                   std::to_string(config_.window) + " and " + std::to_string(config_.write_window));
        if (staged_.size() > config_.store_buffer_beats)
            throw std::logic_error(where(now) + ": " + std::to_string(staged_.size()) +
                                   " beats in the store buffer, past its " + std::to_string(config_.store_buffer_beats));
    }

    void reset() override { clear(); }

    [[nodiscard]] std::string describe() const override {
        std::string d;
        if (next_ < commands_.size()) {
            const Command& c = commands_[next_];
            d = "next command " + std::to_string(next_ + 1) + " of " + std::to_string(commands_.size()) + " (" +
                to_string(c.action.kind) + " slot " + std::to_string(c.action.slot) +
                (c.action.kind != L3Action::Kind::Store && !held_[c.action.slot] ? ": waiting for its credit)" : ")");
        } else {
            d = "every command started";
        }
        std::uint32_t held = 0;
        for (const bool h : held_) held += h ? 1 : 0;
        return d + "; " + std::to_string(active_.size()) + " active, " + std::to_string(in_flight_.size()) +
               " bursts in flight, store buffer " + std::to_string(staged_.size()) + " of " +
               std::to_string(config_.store_buffer_beats) + ", slot credits held " + std::to_string(held) + " of " +
               std::to_string(config_.slots);
    }

    [[nodiscard]] const Config& config() const { return config_; }
    [[nodiscard]] bool holds(std::uint32_t slot) const { return held_.at(slot); }
    [[nodiscard]] std::uint32_t held_count() const {
        return static_cast<std::uint32_t>(std::count(held_.begin(), held_.end(), true));
    }
    [[nodiscard]] std::size_t in_flight() const { return in_flight_.size(); }
    [[nodiscard]] const DmaCounts& dma() const { return dma_; }
    [[nodiscard]] const std::vector<Span>& spans() const { return spans_; }

private:
    struct Command {
        std::size_t ticket;
        L3Action action;
        std::uint32_t sent = 0, done = 0;   // bursts
        std::vector<bool> sent_beats;       // a Store's: which of its beats have been written
        std::size_t span = 0;
        std::optional<Cause> data;          // a Store's data gate, held until it starts (note_store_data)
        // A gather's or scatter's indices: the bursts sent and landed, and each row's index.
        std::uint32_t index_sent = 0, index_done = 0;
        bool started = false;
        std::vector<std::uint32_t> index;
        [[nodiscard]] std::uint32_t bursts() const { return action.bytes / kL3BeatBytes; }
        // The 64-byte bursts that cover the indices, from the one holding index[0].
        [[nodiscard]] std::uint64_t index_first() const { return action.rows->index_address / kL3BeatBytes * kL3BeatBytes; }
        [[nodiscard]] std::uint32_t index_bursts() const {   // from first to last, never past the address space
            if (!action.rows) return 0;
            const std::uint64_t last = action.rows->index_address + (4ull * action.rows->rows - 1);
            return static_cast<std::uint32_t>(last / kL3BeatBytes - index_first() / kL3BeatBytes + 1);
        }
        [[nodiscard]] bool indexed() const { return !action.rows || index_done == index_bursts(); }
        // Burst j's DRAM address: a range's, or, once every index has landed, its row's.
        [[nodiscard]] std::uint64_t address(std::uint32_t j) const {
            const std::uint64_t at = std::uint64_t(j) * kL3BeatBytes;
            if (!action.rows) return action.dram_address + at;
            const L3RowMap& m = *action.rows;
            const std::uint32_t k = static_cast<std::uint32_t>(at / m.row_bytes);
            return m.table + std::uint64_t(index[k]) * m.row_stride + m.column_offset + at % m.row_bytes;
        }
        // Whether a burst it has yet to send could be to the 64 bytes at `line`.
        [[nodiscard]] bool may_send_to(std::uint64_t line) const {
            const bool store = action.kind == L3Action::Kind::Store;
            if (action.rows && !indexed()) {   // its rows are not known yet: any of its table's
                const L3RowMap& m = *action.rows;
                // (lines and the table are burst-aligned; the validator keeps the table's end in the space)
                return line >= m.table && line - m.table < std::uint64_t(m.table_rows) * m.row_stride;
            }
            if (!action.rows) {
                if (line < action.dram_address || line - action.dram_address >= action.bytes) return false;   // no wrap
                const std::uint32_t beat = static_cast<std::uint32_t>((line - action.dram_address) / kL3BeatBytes);
                return store ? !sent_beats[beat] : beat >= sent;
            }
            for (std::uint32_t j = store ? 0 : sent; j < bursts(); ++j)
                if ((!store || !sent_beats[j]) && address(j) == line) return true;
            return false;
        }
    };
    struct Burst {
        std::size_t command;
        std::uint32_t offset;    // a tile burst's byte in the tile; an index burst's number
        bool answered = false;   // a read's response has landed; it stays in the window until L3 takes it
        bool index = false;      // one of a gather's or scatter's index reads
    };

    [[nodiscard]] std::string where(Cycle now) const {
        return "cycle::DmaEngine " + name() + " at cycle " + std::to_string(now);
    }

    // An earlier active command has yet to send its burst to `address`, and one of the two writes.
    // A gather's or scatter's index reads count as reads: a write after them waits for them.
    [[nodiscard]] bool ordered_after(std::size_t position, std::uint64_t address, bool write) const {
        for (std::size_t j = 0; j < position; ++j) {
            const Command& e = commands_[active_[j]];
            if (e.action.kind == L3Action::Kind::Fill) continue;   // no DRAM
            if (write && e.action.rows && e.index_sent < e.index_bursts()) {
                const std::uint64_t from = e.index_first() + std::uint64_t(e.index_sent) * kL3BeatBytes;
                const std::uint64_t left = std::uint64_t(e.index_bursts() - e.index_sent) * kL3BeatBytes;
                if (address >= from && address - from < left) return true;   // offsets: no wrap at the space's end
            }
            const bool e_write = e.action.kind == L3Action::Kind::Store;
            if (!write && !e_write) continue;
            if (e.may_send_to(address)) return true;
        }
        return false;
    }

    // The DRAM bytes a command may touch, as the program says them: its range; a gather's or scatter's
    // table, and a gather's indices too (its rows are run-time data). [first, last] pairs, inclusive, so
    // a range ending at the address space's top does not wrap (every range is at least one byte).
    [[nodiscard]] static std::vector<std::pair<std::uint64_t, std::uint64_t>> footprint(const L3Action& a) {
        if (!a.rows) return {{a.dram_address, a.dram_address + (a.bytes - 1)}};
        const L3RowMap& m = *a.rows;
        return {{m.table, m.table + (std::uint64_t(m.table_rows) * m.row_stride - 1)},
                {m.index_address, m.index_address + (4ull * m.rows - 1)}};
    }
    // Whether a Load before Store i, not started yet, will read DRAM bytes the Store writes: the Store
    // then waits for it (a Store never overwrites bytes an earlier Load has yet to read).
    [[nodiscard]] bool read_before(std::size_t i) const {
        auto writes = footprint(commands_[i].action);
        if (commands_[i].action.rows) writes.pop_back();   // a scatter reads its indices, it does not write them
        for (std::size_t j = next_; j < i; ++j) {
            const Command& e = commands_[j];
            if (e.started || e.action.kind != L3Action::Kind::Load) continue;   // a Fill reads no DRAM
            for (const auto& [r0, r1] : footprint(e.action))
                for (const auto& [w0, w1] : writes)
                    if (r0 <= w1 && w0 <= r1) return true;   // inclusive ranges overlap
        }
        return false;
    }

    // An index burst's bytes: each row's int32 it covers, checked against the table's rows.
    void land_indices(Cycle now, const Burst& b, const std::vector<std::uint8_t>& bytes) {
        Command& c = commands_[b.command];
        const L3RowMap& m = *c.action.rows;
        const std::uint64_t base = c.index_first() + std::uint64_t(b.offset) * kL3BeatBytes;
        for (std::uint32_t k = 0; k < m.rows; ++k) {
            const std::uint64_t at = m.index_address + 4ull * k;
            if (at < base || at - base >= kL3BeatBytes) continue;   // an offset: base + 64 can wrap
            const std::size_t o = static_cast<std::size_t>(at - base);
            std::uint32_t u = 0;
            for (std::size_t x = 0; x < 4; ++x) u |= std::uint32_t(o + x < bytes.size() ? bytes[o + x] : 0) << (8 * x);
            const std::int32_t v = static_cast<std::int32_t>(u);
            if (v < 0 || static_cast<std::uint32_t>(v) >= m.table_rows)
                throw DmaFault(where(now) + ": action " + std::to_string(c.ticket) + "'s index for row " + std::to_string(k) +
                               " is " + std::to_string(v) + ", not a row of its table (it has " +
                               std::to_string(m.table_rows) + ")");
            c.index[k] = static_cast<std::uint32_t>(v);
        }
        ++c.index_done;
    }

    template <class Wait>
    bool send_burst(Cycle now, Wait&& wait) {
        for (std::size_t position = 0; position < active_.size(); ++position) {
            const std::size_t ci = active_[position];
            Command& c = commands_[ci];
            std::optional<DramRequest> r;
            std::deque<L3Beat>::iterator staged = staged_.end();
            if (c.action.kind == L3Action::Kind::Fill) continue;   // its beats go in step 3
            std::uint32_t offset = 0;
            bool index = false;
            if (c.action.rows && c.index_sent < c.index_bursts()) {   // its indices first
                index = true;
                offset = c.index_sent;
                r.emplace();
                r->address = c.index_first() + std::uint64_t(c.index_sent) * kL3BeatBytes;
            } else if (!c.indexed()) {
                continue;   // waiting for its own index reads, in flight
            } else if (c.action.kind == L3Action::Kind::Load) {
                if (c.sent == c.bursts()) continue;
                offset = c.sent * kL3BeatBytes;
                r.emplace();
                r->address = c.address(c.sent);
            } else {
                staged = std::find_if(staged_.begin(), staged_.end(), [&](const L3Beat& b) { return b.ticket == c.ticket; });
                if (staged == staged_.end()) continue;
                offset = staged->offset;
                r.emplace();
                r->write = true;
                r->address = c.address(offset / kL3BeatBytes);
            }
            if (ordered_after(position, r->address, r->write)) {
                wait(DmaWait::Order);
                continue;   // a younger command's burst, elsewhere, may go
            }
            if (r->write ? writes_ >= config_.write_window : reads_ >= config_.window) {
                wait(DmaWait::Window);
                continue;   // the other window may let a younger command's burst go
            }
            if (!to_dram_->can_push(now)) {
                wait(DmaWait::RequestCredit);
                return false;
            }
            r->id = ++request_id_;
            r->size = kL3BeatBytes;
            r->tag = c.ticket;
            if (events_) events_->burst_posted(engine_, domain().edge(now), c.ticket, r->id, r->address, r->write);
            if (index) {
                ++c.index_sent;
                ++dma_.index_bursts;
                ++reads_;
                in_flight_.emplace(r->id, Burst{ci, offset, false, true});
                to_dram_->push(now, std::move(*r));
                dma_.max_in_flight = std::max<std::uint64_t>(dma_.max_in_flight, in_flight_.size());
                dma_.max_reads_in_flight = std::max<std::uint64_t>(dma_.max_reads_in_flight, reads_);
                return true;
            }
            if (r->write) {
                c.sent_beats[offset / kL3BeatBytes] = true;
                r->bytes = std::move(staged->bytes);
                staged_.erase(staged);
                if (events_) events_->store_buffer(engine_, domain().edge(now), staged_.size());
                ++dma_.write_bursts;
                ++writes_;
            } else {
                ++dma_.read_bursts;
                ++reads_;
            }
            in_flight_.emplace(r->id, Burst{ci, offset, false});
            to_dram_->push(now, std::move(*r));
            ++c.sent;
            dma_.max_in_flight = std::max<std::uint64_t>(dma_.max_in_flight, in_flight_.size());
            dma_.max_reads_in_flight = std::max<std::uint64_t>(dma_.max_reads_in_flight, reads_);
            dma_.max_writes_in_flight = std::max<std::uint64_t>(dma_.max_writes_in_flight, writes_);
            return true;
        }
        return false;
    }

    void finish_burst(Cycle now, std::unordered_map<std::uint64_t, Burst>::iterator it) {
        const std::size_t ci = it->second.command;
        in_flight_.erase(it);
        if (++commands_[ci].done == commands_[ci].bursts()) complete(now, ci);
    }

    void complete(Cycle now, std::size_t ci) {
        Command& c = commands_[ci];
        active_.erase(std::find(active_.begin(), active_.end(), ci));
        spans_[c.span].completed = now;
        counters().complete();
        if (events_) events_->action_completed(engine_, domain().edge(now), c.ticket);
        if (c.action.kind == L3Action::Kind::Load) ++dma_.loads;
        else if (c.action.kind == L3Action::Kind::Fill) ++dma_.fills;
        else ++dma_.stores;
    }

    // The oldest started Fill with a beat still to push.
    [[nodiscard]] std::optional<std::size_t> next_fill() const {
        for (const std::size_t ci : active_)
            if (commands_[ci].action.kind == L3Action::Kind::Fill && commands_[ci].sent < commands_[ci].bursts()) return ci;
        return std::nullopt;
    }

    // Its span `i` (cause.hpp): a Dma item of the periphery. Its port is the engine's number, which only its DmaPort
    // knows (flow.engine): the port names it on the beats it takes.
    [[nodiscard]] EventRef self(std::size_t i) const {
        return {EventRef::Unit::Dma, 0, static_cast<std::uint32_t>(i), EventRef::kPeriphery};
    }
    // A Store's first beat into the store buffer: its data gate, opened by the send that ejected it.
    void note_store_data(Cycle now, Command& c, const EventRef& by) {
        const Cause d{CauseKind::Data, Gate::Data, by, domain().edge(now)};
        if (!c.started) {
            if (!c.data) c.data = d;
            return;
        }
        auto& causes = spans_[c.span].causes;
        if (std::none_of(causes.begin(), causes.end(), [](const Cause& x) { return x.gate == Gate::Data; }))
            causes.push_back(d);
    }

    void clear() {
        for (Command& c : commands_) {
            c.sent = c.done = 0;
            c.sent_beats.assign(c.action.kind == L3Action::Kind::Store ? c.bursts() : 0, false);
            c.span = 0;
            c.index_sent = c.index_done = 0;
            c.started = false;
            c.data.reset();
            c.index.assign(c.action.rows ? c.action.rows->rows : 0, 0);
        }
        held_ = initial_;
        credit_cause_.assign(config_.slots, {});
        next_ = 0;
        active_.clear();
        staged_.clear();
        in_flight_.clear();
        landed_.clear();
        reads_ = writes_ = 0;
        spans_.clear();
        dma_ = {};
        beat_id_ = request_id_ = 0;
    }

    Config config_;
    std::vector<bool> initial_;   // the slots whose credit the engine holds at the start
    std::vector<Command> commands_;
    std::unordered_map<std::size_t, std::size_t> by_ticket_;   // a Load's or Store's action -> its command
    std::vector<bool> held_;                                   // the slot credits it holds
    std::vector<std::pair<EventRef, Picoseconds>> credit_cause_;   // each held credit's: by whom, and when
    std::size_t next_ = 0;                                     // the next command to start
    std::vector<std::size_t> active_;                          // started, not complete, in the program's order
    std::deque<L3Beat> staged_;                                // the store buffer
    std::unordered_map<std::uint64_t, Burst> in_flight_;       // by DRAM request id
    struct Landed {
        std::uint64_t id;
        std::vector<std::uint8_t> bytes;
    };
    std::deque<Landed> landed_;                                // reads answered, not yet pushed to L3
    std::size_t reads_ = 0, writes_ = 0;                       // in flight
    std::vector<Span> spans_;
    DmaCounts dma_;
    std::uint64_t beat_id_ = 0, request_id_ = 0;
    Link<DramRequest>* to_dram_ = nullptr;
    Link<DramResponse>* from_dram_ = nullptr;
    Link<L3Beat>* to_l3_ = nullptr;
    Link<L3Beat>* from_l3_ = nullptr;
    Link<SlotCredit>* credits_ = nullptr;
    MemoryEvents* events_ = nullptr;
    std::uint32_t engine_ = 0;
};

// The engine and its L3 tile together: a slot's credit is never with the engine while the slot is
// live, which would let a Load into a live slot start. For Simulator::add_invariant.
inline void check_slot_credits(const DmaEngine& dma, const L3Tile& l3) {
    const std::uint32_t slots = l3.config().slots;
    if (dma.config().slots != slots)
        throw std::logic_error("check_slot_credits: " + dma.name() + " has " + std::to_string(dma.config().slots) +
                               " slot credits, " + l3.name() + " " + std::to_string(slots) + " slots");
    for (std::uint32_t s = 0; s < slots; ++s)
        if (dma.holds(s) && l3.live(s))
            throw std::logic_error("check_slot_credits: " + dma.name() + " holds slot " + std::to_string(s) +
                                   "'s credit while " + l3.name() + "'s slot is " + L3Tile::to_string(l3.state(s)));
}

// The same with the BlockMover on the tile's other side (#548, the join): each slot's credit is the
// engine's or the mover's (`Mover::holds_l3`), never both, and neither's while the slot is live.
template <class Mover>
inline void check_slot_credits(const DmaEngine& dma, const Mover& bm, const L3Tile& l3) {
    check_slot_credits(dma, l3);
    for (std::uint32_t s = 0; s < l3.config().slots; ++s) {
        if (!bm.holds_l3(s)) continue;
        if (dma.holds(s) || l3.live(s))
            throw std::logic_error("check_slot_credits: " + bm.name() + " holds L3 slot " + std::to_string(s) +
                                   "'s credit while " +
                                   (dma.holds(s) ? dma.name() + " holds it too"
                                                 : l3.name() + "'s slot is " + L3Tile::to_string(l3.state(s))));
    }
}

}  // namespace sw::kpu::cycle
