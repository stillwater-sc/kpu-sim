#pragma once
// ============================================================================
// include/sw/kpu/cycle/compute/l2.hpp
// A compute tile's L2 on the cycle core (#542; docs/plans/cycle-based-kpu-prototype.md §5.1, step
// 2a): banks of rows, read and write ports per bank, a read latency, in its own clock domain (250
// MHz by default). It holds the bytes it was written. Step 2b (#543) adds the Streamer's reads.
//
// ROWS AND BANKS. The L2 is `slots` x `rows_per_slot` rows of `row_bytes`, numbered slot-major; row
// n is in bank n mod `banks`, at index n / `banks` in it (docs/plans/banked-l2-at-lca.md §3: slot
// s's row k is in bank (s * rows_per_slot + k) mod banks). With `bank_skew` (docs/plans/result-path.md
// §3.4), slot s's rows start at bank s mod banks instead: row k is in bank (s * rows_per_slot + k + s)
// mod banks, at the same index, so two slots' rows k meet in different banks. It needs rows_per_slot
// a multiple of the banks (each slot then fills whole bank rows). With `group` (BANK GROUPS, below) a slot belongs
// to one group of `group` banks instead. Each L2 clock, a bank serves at most
// `read_ports` reads and `write_ports` writes. Requests are served in arrival order, reads and
// writes each: one whose bank has no port left this clock waits, and so does every request behind
// it (a stall, counted on its bank).
//
// BANK GROUPS (docs/plans/l2-bank-architecture.md §3.1, Design B, decided 2027-01-01). With `group` = G, the banks
// are banks / G groups of G, and `slot_groups` puts each slot in one, fixed hardware: the program chooses slots, not
// the map. Slot s, at position p among its group's slots, has its row k in bank g·G + (k mod G), at index
// p·(rows_per_slot / G) + k / G, so any G consecutive rows of a slot are in G different banks, and two slots of
// different groups never share a bank. With two-port (1R1W) macros, one read and one write a bank a clock
// (read_ports = write_ports = 1), each operand's group serves its Streamer reads on the read ports and its fill on
// the write ports, and the result path has groups of its own. It needs rows_per_slot a multiple of G, and no
// bank_skew (the groups replace it).
//
// ONE PORT PER BLOCKMOVER (#618, decision 5: docs/plans/noc-rework-mesh-periphery.md §7). The L2 has
// `movers` BlockMover ports (connect_mover; connect is port 0): a DMM node's feeds a, b, x and its
// drain, or a single-tile system's one BlockMover. Each port has its own write, read and data links
// and its own credits, and runs the Moves and Writebacks whose `mover` names it.
//
// THE WRITERS: the BlockMover ports' Moves and the Combiner's result rows (connect_combiner, #545).
// They share the banks' write ports, the Combiner's first: the result path cannot wait, so the
// BlockMovers write in the ports it leaves free, as in the RTL. A CONCURRENCY MANAGER sorts the
// BlockMover ports' head rows over the banks each clock: every head whose bank has a write port left
// is written, the ports taking turns in a priority that rotates by one port a clock, and a port
// whose head finds its bank's ports taken waits that clock. That wait is a BANK CONFLICT, counted on
// the bank (BankStats::stalls). So rows bound for different banks are written in the same clock,
// and only rows that meet in a bank are serialized. Each port keeps its rows in order.
//
// THE READERS: each BlockMover port's Writebacks, the Streamer's commands (connect_streamer) and the
// Combiner's reads of the partials it merges into (connect_combiner_reads, #618), each with its own
// request and data links, served in its own order. A partial's read is not one of the program's
// consumers: it counts toward no Release.
//
// A MERGE (a Result whose rows say `merge`) rewrites the slot's live tile: its first row REACQUIREs the
// slot (READY -> OWNED, the tile kept), its last SIGNALs it READY again, as a Move's would. A consumer
// after it in the program reads the merged tile (its residency: the producers before it, l2_program.hpp). They share the banks' read ports.
// The Streamer's reads are served first: its rows must be back by its read delay, a fixed depth (streamer.hpp:
// the hardware cannot wait), as the Combiner's writes go first on the write ports. The other readers (the
// BlockMover ports' Writebacks, the Combiner's partials) can wait, and take turns at the ports the Streamer
// leaves, the first in turn rotating clock by clock. With the turns shared, a Streamer row could wait behind a
// drain for an L2 clock or more, so its round trip had no bound (#735: 36 KPU clocks against a read delay of
// 32, with four C tiles a node); first, it is the pipeline's own (26 at 1 and 0.25 GHz, a 4-clock latency).
//
// THE PANEL UNIT (docs/plans/lu-at-lca.md §3.4, step 5b; connect_panel) is a reader and a writer of the kind that
// waits: it holds a whole tile, so a late row only delays it. Its reads take turns with the BlockMover ports'
// Writebacks and the Combiner's partials, after the Streamer's; its writes take turns with the BlockMover ports in
// the concurrency manager, after the Combiner's. Its Feeds have tile-ready tokens of their own, and the slots its
// Results write return their credits to it.
//
// THE READ LATENCY is state, not a formula: a read served at clock c is in the read pipeline until
// clock c + read_latency, when its row leaves on the data link. While a row cannot leave (the link
// has no credit) it waits, and no new read is served: the pipeline never holds more than a bank's
// ports times the latency. A read is IN FLIGHT from the clock it is served to the clock its row
// leaves, and each bank counts its reads in flight every clock: their integral and their maximum
// answer #495's question (how many requests must be outstanding to keep up) by measurement. Each
// reader has its own pipeline, held only by its own data link.
//
// SLOTS follow #387's protocol (timing/slot_pool.hpp, l2_program.hpp): a Move's first row ACQUIREs
// the slot, its last SIGNALs it READY and sends the Streamer the tile-ready token (SlotReady); a
// consumer's first read (a Writeback's, or a Streamer command's of one operand) TAKEs it (READING)
// and its last row's departure is DONE; a Release frees it and pushes its credit to the slot's next
// producer: the BlockMover for a Move, the Streamer for a Result (l2_program.hpp). A Result's rows
// (the Combiner's) ACQUIRE and SIGNAL the slot as a Move's do. A row of
// another tile into a live slot, or a transition from the wrong state, is a SlotFault. A read waits,
// with no fault, until its slot holds its tile, READY: the tile-ready token. The L2 executes the
// program's Releases in order, one at a time; each waits until its slot is READY with its tile and
// every consumer (Writeback and Feed) of that tile before it in the program is done.
//
// THE CAUSES (#1023; cause.hpp). Each slot keeps the writer whose last row made it READY and its latest consumer done.
// The tile-ready token, and every row a read returns, carry the writer; a Release's credit carries the consumer done
// last (the writer, when the tile had none). So the Streamer and the BlockMovers record which item opened their gates.
//
// COUNTERS. A tile is an item: it arrives when its slot is ACQUIREd and completes when its Release
// frees it, so the occupancy is the live slots. Each residency is logged beside those two counts (residency.hpp,
// #1023 step 4b): its ACQUIRE, its SIGNAL and writer, its Release and the consumer done last, so the record's stations
// agree with xue/. The L2 is busy in a clock it moves anything (a row
// written or read, a row leaving, a slot freed) or holds reads in its pipeline; otherwise it is
// stalled on what its head request waits for: a bank (bank busy), its tile (no data), or a credit.
//
// THE OBSERVER (#390; docs/plans/resource-occupancy-per-clock.md §3.2): one optional pointer, null by default. The L2
// reports each bank access where a port serves it: the L2 clock its request landed, the clock it was served, the clocks
// it stood at its queue's head with its bank's ports taken (its bank conflicts, the stalls BankStats counts) and the last
// of them. The aflow recorder writes them as the banks stream. It reports each slot-pool operation too, where the L2
// makes it, with the slot's state before and after (step 2: the slots stream). A null observer costs one test an
// access or operation.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/compute/l2_program.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/memory/l3_program.hpp>
#include <sw/kpu/cycle/residency.hpp>
#include <sw/kpu/timing/slot_pool.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

using SlotFault = sw::kpu::timing::SlotFault;

// The bank a slot's row is in: the L2's map (ROWS AND BANKS, BANK GROUPS), the one source for the L2, the result
// drain's replay (combiner.hpp) and the record's checks (aflow_check.py's A22). `group` 0: the slot-major interleave
// over every bank, `skew` starting slot s at bank s mod banks; else slot s's group, `slot_groups[s]`, of `group`.
inline std::uint32_t l2_bank_of(std::uint32_t slot, std::uint32_t row, std::uint32_t rows_per_slot, std::uint32_t banks,
                                bool skew, std::uint32_t group, const std::vector<std::uint32_t>& slot_groups) {
    if (group != 0) return slot_groups.at(slot) * group + row % group;
    return static_cast<std::uint32_t>((std::uint64_t(slot) * rows_per_slot + row + (skew ? slot : 0)) % banks);
}

class L2 : public Component {
public:
    struct Config {
        std::uint32_t slots = 2;
        std::uint32_t rows_per_slot = 16;
        std::uint32_t banks = 4;
        std::uint32_t row_bytes = 256;
        std::uint32_t read_latency = 4;   // L2 clocks from a read served to its row leaving
        std::uint32_t read_ports = 2;     // per bank, per clock
        std::uint32_t write_ports = 1;
        std::uint32_t movers = 1;         // BlockMover ports
        bool bank_skew = false;           // slot s's rows start at bank s mod banks (§ ROWS AND BANKS)
        std::uint32_t group = 0;          // banks a group (§ BANK GROUPS); 0: no groups, the slot-major interleave
        std::vector<std::uint32_t> slot_groups{};   // each slot's group, with `group`
    };
    // Who waited for a bank's port: each reader's and each writer's bank conflicts (result-path.md §3.4).
    enum class Waiter : std::uint32_t { StreamerRead, WritebackRead, PartialRead, PanelRead, ResultWrite, MoverWrite, PanelWrite };
    static constexpr std::size_t kWaiters = 7;
    [[nodiscard]] static const char* to_string(Waiter w) {
        static constexpr const char* names[kWaiters] = {"streamer read", "writeback read", "partial read", "panel read",
                                                        "result write", "mover write", "panel write"};
        return names[static_cast<std::size_t>(w)];
    }
    using State = sw::kpu::timing::SlotPool::State;
    // Each bank's accesses, waits and reads in flight, over the run.
    struct BankStats {
        std::uint64_t reads = 0, writes = 0;
        std::uint64_t stalls = 0;               // bank conflicts: clocks a head request waited for this bank's port
        std::array<std::uint64_t, kWaiters> waited{};   // the same, by who waited (they sum to stalls)
        std::uint64_t in_flight_integral = 0;   // the sum over clocks of the reads in flight
        std::uint64_t max_in_flight = 0;
    };
    // One bank access, as a port served it (#390). Clocks are the L2's.
    static constexpr Cycle kNoStall = ~Cycle{0};
    struct Access {
        Cycle requested = 0;           // the clock its request landed on its link: it joined its queue
        Cycle served = 0;              // the clock a bank port served it
        std::uint64_t stalls = 0;      // the clocks it stood at its queue's head with its bank's ports taken
        Cycle last_stall = kNoStall;   // the last of them (kNoStall: none)
        std::uint32_t bank = 0;
        bool write = false;
        Waiter client = Waiter::StreamerRead;
        std::uint32_t port = 0;        // the BlockMover port of a Move's write or a Writeback's read; else 0
        std::uint32_t slot = 0, row = 0;
        std::uint64_t request = 0;     // the requester's id for it (L2RowRead's or L2RowWrite's)
        TileID tile{};
        bool first = false, last = false;   // a read's: its consumer's first and last row
        bool merge = false;            // a write: a merge's row
        bool partial = false;          // a read: the Combiner's read of a partial
    };
    // A slot-pool operation, as the L2 makes it (#390 step 2): the protocol's six steps (timing/slot_pool.hpp).
    enum class SlotOp : std::uint8_t {
        Acquire,     // a producer's first row: FREE -> OWNED
        Signal,      // its last row, the tile-ready token: OWNED -> READY
        Take,        // a consumer's first read: READY or READING -> READING
        Done,        // a consumer's last row leaving: READING -> READING, or READY with no reader left
        Release,     // the program's Release, its credit sent: READY -> FREE
        Reacquire,   // a merge's first row, the tile kept: READY -> OWNED
    };
    struct SlotChange {
        Cycle clock = 0;   // the L2's
        std::uint32_t slot = 0;
        State from = State::Free, to = State::Free;
        SlotOp op = SlotOp::Acquire;
        TileID tile{};
    };
    class Observer {
    public:
        virtual ~Observer() = default;
        virtual void on_access(const Access& a) = 0;
        virtual void on_slot(const SlotChange&) {}
    };
    // Observe the L2's accesses (null: none, the default).
    void observe(Observer* o) { observer_ = o; }

    L2(std::string name, Domain& d, Config cfg, const L2Program& program)
        : Component(std::move(name), d), config_(cfg) {
        if (cfg.slots == 0 || cfg.rows_per_slot == 0 || cfg.banks == 0 || cfg.row_bytes == 0 || cfg.read_latency == 0 ||
            cfg.read_ports == 0 || cfg.write_ports == 0 || cfg.movers == 0)
            throw std::invalid_argument("cycle::L2 " + this->name() +
                                        ": slots, rows, banks, row bytes, the read latency, the ports and the "
                                        "BlockMover ports must be positive");
        // else two slots' rows could share a bank row (with groups too: refused below, for the groups replace it)
        if (cfg.bank_skew && cfg.group == 0 && cfg.rows_per_slot % cfg.banks != 0)
            throw std::invalid_argument("cycle::L2 " + this->name() + ": a bank skew needs a slot's " +
                                        std::to_string(cfg.rows_per_slot) + " rows a multiple of the " +
                                        std::to_string(cfg.banks) + " banks");
        if (cfg.group != 0) {
            const std::string at = "cycle::L2 " + this->name() + ": groups of " + std::to_string(cfg.group) + " banks";
            if (cfg.banks % cfg.group != 0)
                throw std::invalid_argument(at + " do not divide its " + std::to_string(cfg.banks) + " banks");
            if (cfg.rows_per_slot % cfg.group != 0)   // else a slot's rows would not fill whole bank rows
                throw std::invalid_argument(at + " need a slot's " + std::to_string(cfg.rows_per_slot) +
                                            " rows a multiple of " + std::to_string(cfg.group));
            if (cfg.bank_skew) throw std::invalid_argument(at + " replace the bank skew: not both");
            if (cfg.slot_groups.size() != cfg.slots)
                throw std::invalid_argument(at + " name " + std::to_string(cfg.slot_groups.size()) + " slots' groups, of " +
                                            std::to_string(cfg.slots) + " slots");
            for (std::uint32_t s = 0; s < cfg.slots; ++s)
                if (cfg.slot_groups[s] >= cfg.banks / cfg.group)
                    throw std::invalid_argument(at + " put slot " + std::to_string(s) + " in group " +
                                                std::to_string(cfg.slot_groups[s]) + ", of " +
                                                std::to_string(cfg.banks / cfg.group));
        } else if (!cfg.slot_groups.empty()) {
            throw std::invalid_argument("cycle::L2 " + this->name() + ": slots' groups with no group size");
        }
        position_.assign(cfg.slots, 0);
        if (cfg.group != 0) {   // each slot's place among its group's slots
            std::vector<std::uint32_t> in(cfg.banks / cfg.group, 0);
            for (std::uint32_t s = 0; s < cfg.slots; ++s) position_[s] = in[cfg.slot_groups[s]]++;
        }
        validate_l2_program(program, cfg.slots, cfg.rows_per_slot, cfg.row_bytes, "cycle::L2 " + this->name());
        for (std::size_t i = 0; i < program.size(); ++i) {
            const L2Action& a = program[i];
            if ((a.kind == L2Action::Kind::Move || a.kind == L2Action::Kind::Writeback) && a.mover >= cfg.movers)
                throw std::invalid_argument("cycle::L2 " + this->name() + ": action " + std::to_string(i) +
                                            " runs on BlockMover port " + std::to_string(a.mover) + ", of " +
                                            std::to_string(cfg.movers));
        }
        readers_ = std::vector<Reader>(cfg.movers + 3);   // the ports', the Streamer's, the Combiner's, the panel's
        writes_.assign(cfg.movers, nullptr);
        credits_.assign(cfg.movers, nullptr);
        // Each Release is bound to the Move before it into its slot, and waits for that tile's
        // consumers before it in the program.
        // Each Move's Feeds are what its tile-ready token admits.
        std::vector<std::uint32_t> consumers(cfg.slots, 0);
        std::vector<std::uint32_t> produced(cfg.slots, 0);   // the producers into each slot so far
        feeds_.assign(cfg.slots, {});
        panel_feeds_.assign(cfg.slots, {});
        res_consumers_.assign(cfg.slots, {});
        merges_.assign(cfg.slots, {});
        for (std::size_t i = 0; i < program.size(); ++i) {
            const L2Action& a = program[i];
            if (is_producer(a.kind)) {
                // A merge follows the residency the producers before it made: its partial read waits for
                // exactly that one, with its consumers done.
                if (a.kind == L2Action::Kind::Result && a.merge) merges_[a.slot].push_back(produced[a.slot]);
                ++produced[a.slot];
                consumers[a.slot] = 0;
                feeds_[a.slot].push_back(0);
                panel_feeds_[a.slot].push_back(0);
                res_consumers_[a.slot].push_back(0);
            } else if (a.kind == L2Action::Kind::Writeback || a.kind == L2Action::Kind::Feed) {
                ++consumers[a.slot];
                if (!res_consumers_[a.slot].empty()) ++res_consumers_[a.slot].back();
                if (a.kind == L2Action::Kind::Feed)
                    ++(a.unit == L2Action::Unit::Panel ? panel_feeds_ : feeds_)[a.slot].back();
            } else {
                // Its credit goes to the slot's next producer: the Streamer's or the panel unit's for a
                // Result, the BlockMover port's that runs it for a Move (port 0 when none follows).
                Owner to = Owner::Mover;
                std::uint32_t to_mover = 0;
                for (std::size_t n = i + 1; n < program.size(); ++n)
                    if (program[n].slot == a.slot && is_producer(program[n].kind)) {
                        if (program[n].kind == L2Action::Kind::Result)
                            to = program[n].unit == L2Action::Unit::Panel ? Owner::Panel : Owner::Streamer;
                        to_mover = program[n].mover;
                        break;
                    }
                releases_.push_back({i, a.slot, a.tile, consumers[a.slot], to, to_mover, produced[a.slot]});
            }
        }
        clear();
    }

    // The BlockMover's side. writes: a Move's rows; reads: a Writeback's row requests; data: their
    // rows back; credits: freed slots.
    void connect(Link<L2RowWrite>& writes, Link<L2RowRead>& reads, Link<L2RowData>& data, Link<SlotCredit>& credits) {
        connect_mover(0, writes, reads, data, credits);
    }
    // BlockMover port `k`'s side, as connect's.
    void connect_mover(std::uint32_t k, Link<L2RowWrite>& writes, Link<L2RowRead>& reads, Link<L2RowData>& data,
                       Link<SlotCredit>& credits) {
        if (k >= config_.movers)
            throw std::invalid_argument("cycle::L2 " + name() + ": BlockMover port " + std::to_string(k) + ", of " +
                                        std::to_string(config_.movers));
        writes_[k] = &writes;
        readers_[k].reads = &reads;
        readers_[k].data = &data;
        credits_[k] = &credits;
    }
    // The Streamer's side (#543). reads: its commands' row requests; data: their rows back; ready:
    // the tile-ready tokens.
    // credits: the result slots' credits, for the Streamer's commands that produce results (#545).
    void connect_streamer(Link<L2RowRead>& reads, Link<L2RowData>& data, Link<SlotReady>& ready,
                          Link<SlotCredit>* credits = nullptr) {
        readers_[config_.movers].reads = &reads;
        readers_[config_.movers].data = &data;
        ready_ = &ready;
        st_credits_ = credits;
    }
    // The Combiner's result rows (#545).
    void connect_combiner(Link<L2RowWrite>& writes) {
        result_writes_ = &writes;
    }
    // The Combiner's reads of the partials it merges into, and their rows back (#618).
    void connect_combiner_reads(Link<L2RowRead>& reads, Link<L2RowData>& data) {
        readers_[config_.movers + 1].reads = &reads;
        readers_[config_.movers + 1].data = &data;
    }

    // The panel unit's side (step 5b). reads: its commands' row requests; data: their rows back; ready: the
    // tile-ready tokens of its Feeds; credits: the slots its Results write; writes: its result rows.
    void connect_panel(Link<L2RowRead>& reads, Link<L2RowData>& data, Link<SlotReady>& ready, Link<SlotCredit>& credits,
                       Link<L2RowWrite>& writes) {
        readers_[config_.movers + 2].reads = &reads;
        readers_[config_.movers + 2].data = &data;
        panel_ready_ = &ready;
        panel_credits_ = &credits;
        panel_writes_ = &writes;
    }

    void evaluate(Cycle now) override {
        for (std::uint32_t k = 0; k < config_.movers; ++k)
            if (!writes_[k] || !readers_[k].reads || !credits_[k])
                throw std::logic_error(where(now) + ": BlockMover port " + std::to_string(k) + " is not connected");
        std::fill(reads_now_.begin(), reads_now_.end(), 0);
        std::fill(writes_now_.begin(), writes_now_.end(), 0);
        bool moved = false;
        std::optional<Stall> wait;
        const auto waiting = [&](Stall s) { if (!wait) wait = s; };

        // Each reader's rows whose latency is over leave, in order, while its data link has a credit.
        for (Reader& rd : readers_) {
            rd.held = false;
            if (!rd.reads) continue;
            while (!rd.pipe.empty() && rd.pipe.front().ready_at <= now) {
                if (!rd.data->can_push(now)) {
                    rd.held = true;
                    waiting(Stall::NoCredit);
                    break;
                }
                InFlight r = std::move(rd.pipe.front());
                rd.pipe.pop_front();
                --in_flight_[r.bank];
                --rd.in_flight[r.bank];
                if (r.last) {
                    pool_op(now, SlotOp::Done, r.data.slot, r.data.tile);
                    if (!r.partial) {
                        ++consumers_done_[r.data.slot];
                        slots_[r.data.slot].done_by = r.reader;   // the latest consumer done: its Release's cause
                    }
                }
                rd.data->push(now, std::move(r.data));
                moved = true;
            }
        }

        // Writes, each writer's in arrival order, while the head's bank has a write port this clock:
        // the Combiner's first; then the concurrency manager's rounds over the BlockMover ports, each
        // round taking one head row from every port that can write it, in a priority that rotates by
        // one port a clock, until a round writes nothing. A port whose head's bank is taken is done for
        // the clock: its bank conflict, counted.
        const auto try_write = [&](Link<L2RowWrite>* writes, Waiter who, std::uint32_t port, Head& head) -> bool {
            if (!writes || !writes->can_pop(now)) return false;
            const L2RowWrite& w = writes->peek(now);
            check_row(now, w.slot, w.row, "the write of " + w.tile.to_string());
            const std::uint32_t b = bank(w.slot, w.row);
            if (writes_now_[b] == config_.write_ports) {
                ++banks_[b].stalls;
                ++banks_[b].waited[static_cast<std::size_t>(who)];
                head.stall(now);
                waiting(Stall::BankBusy);
                return false;
            }
            std::optional<Access> seen;   // reported once the write is done and counted: a write that throws is not one
            if (observer_) {
                seen = head.access(writes->landed(now), now, b, true, who, port);
                seen->slot = w.slot;
                seen->row = w.row;
                seen->request = w.id;
                seen->tile = w.tile;
                seen->merge = w.merge;
            }
            head = Head{};
            write(now, writes->pop(now));
            ++writes_now_[b];
            ++banks_[b].writes;
            if (seen) observer_->on_access(*seen);
            moved = true;
            return true;
        };
        while (try_write(result_writes_, Waiter::ResultWrite, 0, write_heads_[config_.movers])) {
        }
        // The panel unit's writes take their turn as one more port.
        const std::uint32_t writers = config_.movers + (panel_writes_ ? 1 : 0);
        std::vector<bool> done(writers, false);
        for (bool round = true; round;) {
            round = false;
            for (std::uint32_t t = 0; t < writers; ++t) {
                const std::uint32_t k = static_cast<std::uint32_t>((now + t) % writers);
                if (done[k]) continue;
                if (k < config_.movers ? try_write(writes_[k], Waiter::MoverWrite, k, write_heads_[k])
                                       : try_write(panel_writes_, Waiter::PanelWrite, 0, write_heads_[config_.movers + 1]))
                    round = true;
                else done[k] = true;
            }
        }

        // Each reader's reads, in its arrival order, while the head's slot holds its tile and its bank
        // has a read port; none while a row is held at the end of its pipeline. The Streamer's first
        // (its read delay is fixed); the others take turns at the ports it leaves, the first rotating
        // clock by clock.
        Reader& streamer = readers_[config_.movers];
        if (streamer.reads) serve(now, streamer, Waiter::StreamerRead, 0, moved, waiting);
        const std::size_t others = readers_.size() - 1;
        for (std::size_t turn = 0; turn < others; ++turn) {
            std::size_t k = (now + turn) % others;
            if (k >= config_.movers) ++k;                // past the Streamer's
            Reader& rd = readers_[k];
            const Waiter who = k < config_.movers ? Waiter::WritebackRead : k == config_.movers + 1 ? Waiter::PartialRead : Waiter::PanelRead;
            if (rd.reads) serve(now, rd, who, k < config_.movers ? static_cast<std::uint32_t>(k) : 0, moved, waiting);
        }

        // Tile-ready tokens to the Streamer, in order, while its link has a credit.
        while (!tokens_.empty() && ready_->can_push(now)) {
            ready_->push(now, tokens_.front());
            tokens_.pop_front();
            moved = true;
        }
        if (!tokens_.empty()) waiting(Stall::NoCredit);
        while (!panel_tokens_.empty() && panel_ready_->can_push(now)) {
            panel_ready_->push(now, panel_tokens_.front());
            panel_tokens_.pop_front();
            moved = true;
        }
        if (!panel_tokens_.empty()) waiting(Stall::NoCredit);

        // The head Release.
        if (head_ < releases_.size()) {
            const Release& c = releases_[head_];
            // Bound to the producer before it in the program: after a merge, the merge's tile.
            if (pool_.state(c.slot) == State::Ready && pool_.owner(c.slot) == c.tile && moves_[c.slot] == c.producers &&
                consumers_done_[c.slot] == c.consumers) {
                Link<SlotCredit>* to = c.to == Owner::Streamer ? st_credits_
                                       : c.to == Owner::Panel  ? panel_credits_
                                                               : credits_[c.to_mover];
                if (!to)
                    throw std::logic_error(where(now) + ": slot " + std::to_string(c.slot) + "'s next producer is a " +
                                           (c.to == Owner::Panel ? "panel unit's" : "Streamer's") +
                                           " Result, and no such unit takes its credit");
                if (to->can_push(now)) {
                    // The credit's cause (cause.hpp): the consumer done last, or the writer when the tile had none.
                    const EventRef by = c.consumers > 0 ? slots_[c.slot].done_by : slots_[c.slot].ready_by;
                    pool_op(now, SlotOp::Release, c.slot, c.tile);
                    residencies_.close(c.slot, now, c.consumers > 0 ? slots_[c.slot].done_by : EventRef{});
                    slots_[c.slot] = Slot{};
                    consumers_done_[c.slot] = 0;
                    to->push(now, SlotCredit{++credit_id_, c.slot, by});
                    counters().complete();
                    ++head_;
                    moved = true;
                } else {
                    waiting(Stall::NoCredit);
                }
            } else {
                waiting(Stall::NoData);
            }
        }

        for (std::uint32_t b = 0; b < config_.banks; ++b) {
            banks_[b].in_flight_integral += in_flight_[b];
            banks_[b].max_in_flight = std::max<std::uint64_t>(banks_[b].max_in_flight, in_flight_[b]);
        }
        // Reads waiting out their latency are work under way, not a stall.
        bool under_way = false;
        for (const Reader& rd : readers_) under_way = under_way || (!rd.held && !rd.pipe.empty());
        if (moved || under_way) counters().busy();
        else if (wait) counters().stall(*wait);
    }

    [[nodiscard]] bool idle() const override {
        bool empty = tokens_.empty() && panel_tokens_.empty();
        for (const Reader& rd : readers_) empty = empty && rd.pipe.empty();
        return head_ == releases_.size() && empty;
    }

    // Every clock: no bank past its ports, every slot's rows agree with its state, the reads in
    // flight agree with the pipelines and stay within each reader's ports times the latency, and
    // the counters' tiles are the live slots.
    void check(Cycle now) const override {
        std::size_t in_flight = 0, piped = 0;
        for (const Reader& rd : readers_) piped += rd.pipe.size();
        for (std::uint32_t b = 0; b < config_.banks; ++b) {
            std::uint64_t by_reader = 0;
            for (std::size_t i = 0; i < readers_.size(); ++i) {
                const std::uint64_t n = readers_[i].in_flight[b];
                if (n > std::uint64_t(config_.read_ports) * config_.read_latency)
                    throw std::logic_error(where(now) + ": bank " + std::to_string(b) + " has " + std::to_string(n) +
                                           " reads of reader " + std::to_string(i) +
                                           " in flight, past its ports times the latency");
                by_reader += n;
            }
            if (by_reader != in_flight_[b])
                throw std::logic_error(where(now) + ": bank " + std::to_string(b) + " has " +
                                       std::to_string(in_flight_[b]) + " reads in flight, its readers " +
                                       std::to_string(by_reader));
            if (reads_now_[b] > config_.read_ports || writes_now_[b] > config_.write_ports)
                throw std::logic_error(where(now) + ": bank " + std::to_string(b) + " served " +
                                       std::to_string(reads_now_[b]) + " reads and " + std::to_string(writes_now_[b]) +
                                       " writes, past its " + std::to_string(config_.read_ports) + " and " +
                                       std::to_string(config_.write_ports) + " ports");
            in_flight += in_flight_[b];
        }
        if (in_flight != piped)
            throw std::logic_error(where(now) + ": " + std::to_string(in_flight) + " reads in flight by bank, " +
                                   std::to_string(piped) + " in the pipelines");
        std::uint32_t live = 0;
        for (std::uint32_t s = 0; s < config_.slots; ++s) {
            const Slot& sl = slots_[s];
            const State st = pool_.state(s);
            live += st != State::Free;
            const bool ok = st == State::Free    ? sl.written == 0
                            : st == State::Owned ? sl.written > 0 && sl.written < sl.rows
                                                 : sl.rows > 0 && sl.written == sl.rows;
            if (!ok)
                throw std::logic_error(where(now) + ": slot " + std::to_string(s) + " is " +
                                       sw::kpu::timing::SlotPool::name(st) + " with " + std::to_string(sl.written) +
                                       " of " + std::to_string(sl.rows) + " rows written");
        }
        if (live != counters().counts().occupancy)
            throw std::logic_error(where(now) + ": " + std::to_string(live) + " live slots, but the counters hold " +
                                   std::to_string(counters().counts().occupancy) + " tiles");
    }

    void reset() override { clear(); }

    [[nodiscard]] std::string describe() const override {
        std::string d;
        if (head_ < releases_.size()) {
            const Release& c = releases_[head_];
            d = "Release " + std::to_string(head_ + 1) + " of " + std::to_string(releases_.size()) + " (slot " +
                std::to_string(c.slot) + ", " + c.tile.to_string() + ": " + std::to_string(consumers_done_[c.slot]) +
                " of " + std::to_string(c.consumers) + " consumers done)";
        } else {
            d = "all " + std::to_string(releases_.size()) + " Releases done";
        }
        std::size_t piped = 0;
        for (const Reader& rd : readers_) piped += rd.pipe.size();
        d += "; " + std::to_string(piped) + " reads in flight; slots:";
        for (std::uint32_t s = 0; s < config_.slots; ++s) {
            d += " " + std::to_string(s) + " " + sw::kpu::timing::SlotPool::name(pool_.state(s));
            if (pool_.state(s) != State::Free)
                d += " (" + slots_[s].tile.to_string() + ", " + std::to_string(slots_[s].written) + "/" +
                     std::to_string(slots_[s].rows) + " rows)";
        }
        return d;
    }

    // Queries, for the tests and the cross-component invariants.
    [[nodiscard]] const Config& config() const { return config_; }
    // Its slots, each a tile of rows_per_slot rows of row_bytes, over its banks and their ports (#1023).
    [[nodiscard]] std::vector<Station> stations() const override {
        return {{"slots", "slot_pool",
                 {{"slots", config_.slots}, {"rows_per_slot", config_.rows_per_slot}, {"row_bytes", config_.row_bytes},
                  {"banks", config_.banks}, {"read_ports", config_.read_ports}, {"write_ports", config_.write_ports}}}};
    }
    [[nodiscard]] State state(std::uint32_t slot) const { return pool_.state(slot); }
    [[nodiscard]] bool live(std::uint32_t slot) const { return state(slot) != State::Free; }
    // The consumers reading the slot now (#387's reader count).
    [[nodiscard]] std::uint32_t readers(std::uint32_t slot) const { return pool_.readers(slot); }
    // The bank a slot's row is in, and its index there.
    [[nodiscard]] std::uint32_t bank(std::uint32_t slot, std::uint32_t row) const {
        return l2_bank_of(slot, row, config_.rows_per_slot, config_.banks, config_.bank_skew, config_.group,
                          config_.slot_groups);
    }
    [[nodiscard]] std::uint32_t index(std::uint32_t slot, std::uint32_t row) const {
        if (config_.group != 0) return position_.at(slot) * (config_.rows_per_slot / config_.group) + row / config_.group;
        return static_cast<std::uint32_t>(global(slot, row) / config_.banks);
    }
    // Row `index` of bank `bank`, as the bank holds it.
    [[nodiscard]] std::vector<std::uint8_t> bank_row(std::uint32_t bank, std::uint32_t index) const {
        const std::size_t at = std::size_t(index) * config_.row_bytes;
        const auto& s = storage_.at(bank);
        if (at + config_.row_bytes > s.size()) throw std::out_of_range("cycle::L2 " + name() + ": no such bank row");
        return {s.begin() + at, s.begin() + at + config_.row_bytes};
    }
    [[nodiscard]] const std::vector<BankStats>& banks() const { return banks_; }
    // Every tile a slot held, in the order they were ACQUIREd (residency.hpp).
    [[nodiscard]] const std::vector<Residency>& residencies() const { return residencies_.all(); }
    // Bank `bank`'s reads in flight now, and the tile slot `slot` holds or is being written with.
    [[nodiscard]] std::uint64_t in_flight(std::uint32_t bank) const { return in_flight_.at(bank); }
    [[nodiscard]] const TileID& tile(std::uint32_t slot) const { return slots_.at(slot).tile; }
    [[nodiscard]] std::uint64_t acquires() const { return pool_.acquires(); }
    [[nodiscard]] std::uint64_t releases() const { return pool_.releases(); }

private:
    enum class Owner : std::uint8_t { Mover, Streamer, Panel };
    struct Release {
        std::size_t ticket;
        std::uint32_t slot;
        TileID tile;
        std::uint32_t consumers;   // the tile's Writebacks and Feeds before the Release
        Owner to;                  // its credit's next holder: the next producer's unit
        std::uint32_t to_mover;    // a Move's: the BlockMover port that runs it
        std::uint32_t producers;   // the producers into its slot before it: it frees the last one's tile
    };
    struct Slot {
        TileID tile{};
        std::uint32_t rows = 0;        // the Move's
        std::uint32_t written = 0;
        std::vector<bool> landed;
        EventRef ready_by{};             // the writer whose last row made it READY (cause.hpp)
        EventRef done_by{};              // its latest consumer done
    };
    struct InFlight {
        Cycle ready_at;
        std::uint32_t bank;
        bool last;
        L2RowData data;
        bool partial = false;   // the Combiner's read of a partial: no program consumer
        EventRef reader{};        // the read's consumer (cause.hpp)
    };
    // One reader's links, its served reads in order (their ready clocks rise), and its reads in
    // flight by bank.
    // A queue's head request: the bank conflicts it has waited so far (#390's record).
    struct Head {
        std::uint64_t stalls = 0;
        Cycle last = kNoStall;
        void stall(Cycle now) {
            ++stalls;
            last = now;
        }
        [[nodiscard]] Access access(Cycle requested, Cycle served, std::uint32_t bank, bool write, Waiter who,
                                    std::uint32_t port) const {
            Access a;
            a.requested = requested;
            a.served = served;
            a.stalls = stalls;
            a.last_stall = last;
            a.bank = bank;
            a.write = write;
            a.client = who;
            a.port = port;
            return a;
        }
    };
    struct Reader {
        Head head;
        Link<L2RowRead>* reads = nullptr;
        Link<L2RowData>* data = nullptr;
        std::deque<InFlight> pipe;
        std::vector<std::uint64_t> in_flight;
        bool held = false;   // its pipeline's head cannot leave this clock
    };

    template <class Waiting>
    void serve(Cycle now, Reader& rd, Waiter who, std::uint32_t port, bool& moved, Waiting&& waiting) {
        while (!rd.held && rd.reads->can_pop(now)) {
            const L2RowRead& r = rd.reads->peek(now);
            check_row(now, r.slot, r.row, "the read of " + r.tile.to_string());
            if (!holds(r.slot, r.tile) || (r.residency && moves_[r.slot] != *r.residency + 1)) {
                waiting(Stall::NoData);   // the tile-ready token, of this read's residency
                return;
            }
            // A merge's read of its partial: the residency the merge follows, READY with every consumer of
            // it done, so the merge's rows replace a tile no one still reads.
            if (r.partial && r.first) {   // its first row: the rest follow under the slot it TAKEs
                const std::size_t k = merge_next_[r.slot];
                if (k >= merges_[r.slot].size())
                    throw std::logic_error(where(now) + ": a partial's read of slot " + std::to_string(r.slot) +
                                           ", which no merge in the program follows");
                const std::uint32_t ordinal = merges_[r.slot][k];
                if (moves_[r.slot] != ordinal || pool_.state(r.slot) != State::Ready ||
                    consumers_done_[r.slot] != res_consumers_[r.slot].at(ordinal - 1)) {
                    waiting(Stall::NoData);
                    return;
                }
            }
            if (r.row >= slots_[r.slot].rows)
                throw std::logic_error(where(now) + ": the read of " + r.tile.to_string() + " row " + std::to_string(r.row) +
                                       " in slot " + std::to_string(r.slot) + ", whose Move wrote " +
                                       std::to_string(slots_[r.slot].rows) + " rows");
            const std::uint32_t b = bank(r.slot, r.row);
            if (reads_now_[b] == config_.read_ports) {
                ++banks_[b].stalls;
                ++banks_[b].waited[static_cast<std::size_t>(who)];
                rd.head.stall(now);
                waiting(Stall::BankBusy);
                return;
            }
            std::optional<Access> seen;   // reported once the read is served and counted
            if (observer_) {
                seen = rd.head.access(rd.reads->landed(now), now, b, false, who, port);
                seen->slot = r.slot;
                seen->row = r.row;
                seen->request = r.id;
                seen->tile = r.tile;
                seen->first = r.first;
                seen->last = r.last;
                seen->partial = r.partial;
            }
            rd.head = Head{};
            const L2RowRead req = rd.reads->pop(now);
            if (req.partial && req.last) ++merge_next_[req.slot];
            if (req.first) pool_op(now, SlotOp::Take, req.slot, req.tile);
            const std::size_t at = offset(req.slot, req.row);
            rd.pipe.push_back({now + config_.read_latency, b, req.last,
                               L2RowData{req.id, req.slot, req.row, req.tile,
                                         {storage_[b].begin() + at, storage_[b].begin() + at + config_.row_bytes},
                                         slots_[req.slot].ready_by},
                               req.partial, req.by});
            ++in_flight_[b];
            ++rd.in_flight[b];
            ++reads_now_[b];
            ++banks_[b].reads;
            if (seen) observer_->on_access(*seen);
            moved = true;
        }
    }

    // One slot-pool operation, reported to the observer with the slot's state before and after.
    void pool_op(Cycle now, SlotOp op, std::uint32_t slot, const TileID& tile) {
        const State from = pool_.state(slot);
        switch (op) {
            case SlotOp::Acquire: pool_.acquire(slot, tile); break;
            case SlotOp::Signal: pool_.signal(slot, tile); break;
            case SlotOp::Take: pool_.take(slot, tile); break;
            case SlotOp::Done: pool_.done(slot, tile); break;
            case SlotOp::Release: pool_.release(slot, tile); break;
            case SlotOp::Reacquire: pool_.reacquire(slot, tile); break;
        }
        if (observer_) {
            SlotChange c;
            c.clock = now;
            c.slot = slot;
            c.from = from;
            c.to = pool_.state(slot);
            c.op = op;
            c.tile = tile;
            observer_->on_slot(c);
        }
    }

    [[nodiscard]] std::uint64_t global(std::uint32_t slot, std::uint32_t row) const {
        return std::uint64_t(slot) * config_.rows_per_slot + row;
    }
    [[nodiscard]] std::size_t offset(std::uint32_t slot, std::uint32_t row) const {
        return std::size_t(index(slot, row)) * config_.row_bytes;
    }
    [[nodiscard]] std::string where(Cycle now) const { return "cycle::L2 " + name() + " at cycle " + std::to_string(now); }
    [[nodiscard]] bool holds(std::uint32_t slot, const TileID& tile) const {
        const State st = pool_.state(slot);
        return (st == State::Ready || st == State::Reading) && slots_[slot].tile == tile;
    }
    void check_row(Cycle now, std::uint32_t slot, std::uint32_t row, const std::string& what) const {
        if (slot >= config_.slots || row >= config_.rows_per_slot)
            throw std::logic_error(where(now) + ": " + what + " names slot " + std::to_string(slot) + " row " +
                                   std::to_string(row) + ", past the L2's " + std::to_string(config_.slots) + " x " +
                                   std::to_string(config_.rows_per_slot) + " rows");
    }

    void write(Cycle now, const L2RowWrite& w) {
        const std::string row = w.tile.to_string() + " row " + std::to_string(w.row) + " into slot " + std::to_string(w.slot);
        if (w.bytes.size() != config_.row_bytes || w.rows == 0 || w.rows > config_.rows_per_slot || w.row >= w.rows)
            throw std::logic_error(where(now) + ": " + row + " (" + std::to_string(w.bytes.size()) + " bytes, of " +
                                   std::to_string(w.rows) + " rows) is not a row of its Move");
        Slot& s = slots_[w.slot];
        const State st = pool_.state(w.slot);
        if (st == State::Free && !w.merge) {
            pool_op(now, SlotOp::Acquire, w.slot, w.tile);   // FREE -> OWNED: the Move's first row
            residencies_.open(w.slot, w.tile.ti, now);
            s = Slot{w.tile, w.rows, 0, std::vector<bool>(w.rows, false), {}, {}};
            counters().accept();
        } else if (w.merge && st == State::Ready && s.tile == w.tile && s.written == s.rows) {
            if (w.rows != s.rows)
                throw std::logic_error(where(now) + ": " + row + " merges " + std::to_string(w.rows) +
                                       " rows into a tile of " + std::to_string(s.rows));
            pool_op(now, SlotOp::Reacquire, w.slot, w.tile);   // READY -> OWNED: the merge's first row, the tile kept
            consumers_done_[w.slot] = 0;       // the residency it follows had all its consumers (its partial's read)
            s.written = 0;
            s.landed.assign(s.rows, false);
        } else if (w.merge && st != State::Owned) {
            throw SlotFault(where(now) + ": " + row + " merges into a slot " + sw::kpu::timing::SlotPool::name(st) +
                            (s.tile == w.tile ? std::string("") : " with " + s.tile.to_string()) +
                            ": a merge rewrites a READY tile, whole");
        } else if (st != State::Owned || !(s.tile == w.tile)) {
            throw SlotFault(where(now) + ": " + row + ", which holds " + s.tile.to_string() + " (" +
                            sw::kpu::timing::SlotPool::name(st) + "): a Move into a live slot");
        } else if (w.rows != s.rows) {
            throw std::logic_error(where(now) + ": " + row + " says its Move is " + std::to_string(w.rows) +
                                   " rows, its first row " + std::to_string(s.rows));
        }
        if (s.landed[w.row]) throw std::logic_error(where(now) + ": " + row + " written twice");
        const std::uint32_t b = bank(w.slot, w.row);
        std::copy(w.bytes.begin(), w.bytes.end(), storage_[b].begin() + offset(w.slot, w.row));
        s.landed[w.row] = true;
        if (++s.written == s.rows) {
            pool_op(now, SlotOp::Signal, w.slot, w.tile);   // OWNED -> READY: the tile-ready token
            s.ready_by = w.by;
            residencies_.ready(w.slot, now, w.by);   // after a merge: READY again, the merge's
            // The token for this residency's Feeds, the slot's next Move's in the program.
            const std::uint32_t feeds = feeds_[w.slot].at(moves_[w.slot]);
            const std::uint32_t panel = panel_feeds_[w.slot].at(moves_[w.slot]++);
            if (ready_ && feeds > 0) tokens_.push_back(SlotReady{++token_id_, w.slot, w.tile, feeds, w.by});
            if (panel > 0) {
                if (!panel_ready_)
                    throw std::logic_error(where(now) + ": " + row + " is read by the panel unit, and none is connected");
                panel_tokens_.push_back(SlotReady{++token_id_, w.slot, w.tile, panel, w.by});
            }
        }
    }

    void clear() {
        pool_ = sw::kpu::timing::SlotPool(config_.slots);
        slots_.assign(config_.slots, Slot{});
        residencies_.clear();
        consumers_done_.assign(config_.slots, 0);
        merge_next_.assign(config_.slots, 0);
        const std::uint64_t rows = std::uint64_t(config_.slots) * config_.rows_per_slot;
        std::uint64_t per_bank = (rows + config_.banks - 1) / config_.banks;
        if (config_.group != 0) {   // the fullest group's slots, each rows_per_slot / group rows of each of its banks
            std::vector<std::uint64_t> in(config_.banks / config_.group, 0);
            for (const std::uint32_t g : config_.slot_groups) ++in[g];
            per_bank = *std::max_element(in.begin(), in.end()) * (config_.rows_per_slot / config_.group);
        }
        storage_.assign(config_.banks, std::vector<std::uint8_t>(per_bank * config_.row_bytes, 0));
        banks_.assign(config_.banks, BankStats{});
        in_flight_.assign(config_.banks, 0);
        reads_now_.assign(config_.banks, 0);
        writes_now_.assign(config_.banks, 0);
        write_heads_.assign(config_.movers + 2, Head{});
        for (Reader& rd : readers_) {
            rd.head = Head{};
            rd.pipe.clear();
            rd.in_flight.assign(config_.banks, 0);
            rd.held = false;
        }
        tokens_.clear();
        panel_tokens_.clear();
        moves_.assign(config_.slots, 0);
        head_ = 0;
        credit_id_ = token_id_ = 0;
    }

    Config config_;
    std::vector<Release> releases_;
    sw::kpu::timing::SlotPool pool_;
    std::vector<Slot> slots_;
    std::vector<std::uint32_t> consumers_done_;
    std::vector<std::vector<std::uint32_t>> res_consumers_;   // by slot: each producer's residency's consumers
    std::vector<std::vector<std::uint32_t>> merges_;          // by slot: each merge's producers before it
    std::vector<std::size_t> merge_next_;                     // by slot: the next merge whose partial is read
    std::vector<std::vector<std::uint8_t>> storage_;   // by bank, row-major
    std::vector<std::uint32_t> position_;              // by slot: its place among its group's slots (BANK GROUPS)
    std::vector<BankStats> banks_;
    std::vector<std::uint64_t> in_flight_;             // by bank
    std::vector<std::uint32_t> reads_now_, writes_now_;   // this clock's accesses, by bank
    std::vector<Head> write_heads_;   // each writer's head: the BlockMover ports', the Combiner's (movers), the panel's
    Observer* observer_ = nullptr;
    ResidencyLog residencies_;
    std::vector<Reader> readers_;   // the BlockMover ports' (0 .. movers - 1), the Streamer's, the Combiner's, the panel's
    std::deque<SlotReady> tokens_;                     // tile-ready tokens not yet sent
    std::deque<SlotReady> panel_tokens_;               // the panel unit's
    std::vector<std::vector<std::uint32_t>> panel_feeds_;   // by slot: each of its Moves' panel Feeds, in order
    std::vector<std::vector<std::uint32_t>> feeds_;    // by slot: each of its Moves' Feeds, in order
    std::vector<std::size_t> moves_;                   // by slot: its Moves signalled READY so far
    std::size_t head_ = 0;
    std::uint64_t credit_id_ = 0, token_id_ = 0;
    std::vector<Link<L2RowWrite>*> writes_;    // per BlockMover port
    std::vector<Link<SlotCredit>*> credits_;   // per BlockMover port
    Link<SlotReady>* ready_ = nullptr;
    Link<SlotCredit>* st_credits_ = nullptr;
    Link<L2RowWrite>* result_writes_ = nullptr;
    Link<SlotReady>* panel_ready_ = nullptr;
    Link<SlotCredit>* panel_credits_ = nullptr;
    Link<L2RowWrite>* panel_writes_ = nullptr;
};

}  // namespace sw::kpu::cycle
