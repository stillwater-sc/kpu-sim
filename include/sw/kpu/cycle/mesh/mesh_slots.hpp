#pragma once
// ============================================================================
// include/sw/kpu/cycle/mesh/mesh_slots.hpp
// A mesh node's L3 slots on the cycle core (#618, step 1; docs/plans/noc-rework-mesh-periphery.md
// §3.2): the storage the node's receive ports write and its movers read.
//
// A SLOT is FREE, FILLING (a tile's first beat has landed) or READY (every beat of it has). It holds
// one tile at a time, the one its channel's producer sent under the slot's credit:
//   - a beat lands in a FREE slot and starts its fill, or in a slot FILLING with the same tile. A beat
//     of another tile into a live slot is a fault (a write into a live slot, ADR 0004 §5), and so are a
//     beat outside its tile, a beat written twice and a beat for another node;
//   - a READY slot is read by the node's movers. Each finished read of the tile counts one of its
//     residency's `reads`; the last frees the slot (a residency of `reads 0` is held to the end of the
//     program, and its reads count nothing) and queues its credit for the port its producer
//     sent it through, which pushes it back on that adjacency's credit link.
//
// BANKS AND PORTS (the user's decision, 2026-11-28; docs/plans/noc-rework-mesh-periphery.md §3.2).
// Every access is one beat, a receive port's write or a mover's read, and each has its own port
// into the store: one per receive port, and one per mover that reads (attach_reader, numbered by the
// mover's role). A slot lives
// in one bank, bank = slot mod banks, so the tiles a node streams at once (A, B, C, D in their own
// slots) are in different banks when the program places them so. Each cycle an ARBITER takes every
// port's request and sorts them over the banks: a bank serves `bank_ports` of them, and only the
// requests beyond that wait. A waiting request is a BANK CONFLICT, counted on its bank for every
// cycle it waits (bank_stats()). The bank's ports go to the requests in a priority that rotates by
// one port a cycle, so no port waits behind another for good.
//
// WHY STAGED. The receive ports and the movers are components of their own, and they share this
// store, not a link. So that no component sees another's work of the same cycle (link.hpp), every
// request is staged during evaluate and the arbiter decides at commit: a write granted in cycle c
// has landed by c + 1, and a read granted in cycle c gives its beat to its mover at c + 1. A port
// keeps one request at a time, so a granted read every cycle sustains a beat a cycle.
//
// COUNTERS. A tile is an item: it arrives when it is placed or its first beat lands, and completes
// when its last read frees the slot. So the occupancy is the live slots.
//
// CAUSES (cause.hpp; #1023 step 3c). A residency keeps its producer, the item its beats name, and when it became READY
// (the first clock a reader sees it): what a read's data gate names. Each finished read names its reader, and the
// last one's reference goes up in the slot's credit, to the producer that waits for it.
//
// RESIDENCIES (residency.hpp; #1023 step 4b). Each tile a slot held, from its arrival (placed, or its first beat) to the
// read that freed the slot, beside the counters' accept and complete: the record's stations, which agree with xue/.
//

// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/mesh/mesh_beat.hpp>
#include <sw/kpu/cycle/residency.hpp>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <optional>
#include <tuple>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

class MeshSlots : public Component {
public:
    struct Config {
        std::uint32_t node = 0;
        std::uint32_t slots = 16;            // cluster.l3_tile.capacity_tiles
        std::uint32_t slot_bytes = 4096;
        std::uint32_t ports = 4;             // receive ports, each with its own credit queue
        std::uint32_t banks = 4;             // cluster.l3_tile.banks
        std::uint32_t bank_ports = 1;        // cluster.l3_tile.bank_ports: accesses a bank serves a cycle
    };
    struct BankStats {
        std::uint64_t reads = 0, writes = 0;
        std::uint64_t conflicts = 0;         // request-cycles spent waiting for this bank's ports
    };
    // A read's beat, granted at a commit, for its mover to take.
    struct Granted {
        std::uint32_t offset = 0;
        std::vector<std::uint8_t> bytes;
    };
    enum class SlotState : std::uint8_t { Free, Filling, Ready };

    MeshSlots(std::string name, Domain& d, Config cfg) : Component(std::move(name), d), cfg_(cfg) {
        if (cfg.slots == 0 || cfg.slot_bytes == 0 || cfg.slot_bytes % kMeshBeatBytes != 0 || cfg.banks == 0 ||
            cfg.bank_ports == 0)
            throw std::invalid_argument("cycle::MeshSlots " + this->name() +
                                        ": slots, slot bytes, banks and bank ports must be positive, the bytes whole beats");
        clear();
    }

    [[nodiscard]] const Config& config() const { return cfg_; }
    // Its slots, each a tile of slot_bytes (#1023).
    [[nodiscard]] std::vector<Station> stations() const override {
        return {{"slots", "slot_pool", {{"slots", cfg_.slots}, {"slot_bytes", cfg_.slot_bytes}, {"banks", cfg_.banks}}}};
    }

    // A tile already resident when the run starts, with `reads` reads before its slot is free (0: held
    // to the end of the program, as `reads 0` states) and no
    // producer to credit. It stands in for a producer this step does not build (a DMA load, step 3).
    void place(std::uint32_t slot, std::uint64_t tile, std::vector<std::uint8_t> bytes, std::uint32_t reads) {
        Slot& s = at(slot, "place");
        if (s.state != SlotState::Free) throw std::logic_error(where() + ": place into live slot " + std::to_string(slot));
        if (bytes.empty() || bytes.size() > cfg_.slot_bytes)
            throw std::invalid_argument(where() + ": place a tile of 1.." + std::to_string(cfg_.slot_bytes) + " bytes");
        s = Slot{};
        s.state = SlotState::Ready;
        s.tile = tile;
        s.tile_bytes = static_cast<std::uint32_t>(bytes.size());
        s.reads = reads;
        s.bytes = std::move(bytes);   // no producer: no credit, and its readers' data gates name none
        counters().accept();
        residencies_.open(slot, tile, 0);   // resident when the run starts: READY at once, written by no item
        residencies_.ready(slot, 0, {});
    }

    [[nodiscard]] std::uint32_t bank_of(std::uint32_t slot) const { return slot % cfg_.banks; }
    [[nodiscard]] const std::vector<BankStats>& bank_stats() const { return banks_; }
    [[nodiscard]] std::uint64_t bank_conflicts() const {
        std::uint64_t n = 0;
        for (const BankStats& b : banks_) n += b.conflicts;
        return n;
    }

    // ---- the receive ports' side: one write request at a time, landed when the arbiter grants it.
    [[nodiscard]] bool write_pending(std::uint32_t port) const { return pending_writes_.at(port).has_value(); }
    void write(std::uint32_t port, const MeshBeat& b) {
        if (port >= cfg_.ports) throw std::logic_error(where() + ": write from port " + std::to_string(port));
        if (pending_writes_[port]) throw std::logic_error(where() + ": port " + std::to_string(port) + " wrote with a write pending");
        pending_writes_[port] = b;
    }
    // A freed slot, and the source of the beats that filled it: its credit's destination.
    struct Freed {
        std::uint32_t slot = 0;
        std::uint32_t source = 0;
        EventRef by{};   // its last reader, naming its node
    };
    // The next credit queued for `port`, freed by a commit before this cycle.
    [[nodiscard]] std::optional<Freed> credit(std::uint32_t port) const {
        if (credits_.at(port).empty()) return std::nullopt;
        return credits_[port].front();
    }
    void take_credit(std::uint32_t port) { credits_.at(port).pop_front(); }
    // Every tile a slot held, in the order they arrived (residency.hpp).
    [[nodiscard]] const std::vector<Residency>& residencies() const { return residencies_.all(); }

    // ---- the movers' side: reads see the store as of the last commit.
    [[nodiscard]] SlotState state(std::uint32_t slot) const { return slots_.at(slot).state; }
    [[nodiscard]] bool holds(std::uint32_t slot, std::uint64_t tile) const {
        const Slot& s = slots_.at(slot);
        return s.state == SlotState::Ready && s.tile == tile;
    }
    [[nodiscard]] std::uint32_t tile_bytes(std::uint32_t slot) const { return slots_.at(slot).tile_bytes; }
    [[nodiscard]] std::uint32_t reads_left(std::uint32_t slot) const { return slots_.at(slot).reads; }
    [[nodiscard]] const std::vector<std::uint8_t>& bytes(std::uint32_t slot) const { return slots_.at(slot).bytes; }
    // The item that filled `slot` (naming its node; none: placed, or no producer recorded it), and the edge of the
    // first clock a reader saw it READY: a read's data gate.
    [[nodiscard]] std::pair<EventRef, Picoseconds> ready_cause(std::uint32_t slot) const {
        const Slot& s = slots_.at(slot);
        return {s.by, s.ready_at};
    }
    // One read of the tile in `slot` is done, by `reader` (naming its node) (staged; the slot frees at commit if it
    // was the last, and its credit names the reader).
    void finish_read(std::uint32_t slot, std::uint64_t tile, EventRef reader = {}) {
        staged_reads_.push_back({slot, tile, reader});
    }

    // ---- the reading movers' side: each its own port, one beat request at a time.
    // A mover's read port, at construction (before the run). Its number is the mover's role on the
    // node (send N, E, S, W, then feed a, b, x), never the order it was built in: the arbiter's
    // priority follows the numbers, so the run must not depend on that order.
    void attach_reader(std::uint32_t port) {
        if (port >= pending_reads_.size()) {
            pending_reads_.resize(port + 1);
            granted_.resize(port + 1);
            attached_.resize(port + 1, false);
        }
        if (attached_[port]) throw std::logic_error(where() + ": read port " + std::to_string(port) + " attached twice");
        attached_[port] = true;
    }
    [[nodiscard]] std::uint32_t readers() const { return static_cast<std::uint32_t>(pending_reads_.size()); }
    // A beat of the tile in `slot`, at `offset`; granted at a commit, then taken with take_read.
    void request_read(std::uint32_t reader, std::uint32_t slot, std::uint64_t tile, std::uint32_t offset) {
        if (reader >= readers() || !attached_[reader])
            throw std::logic_error(where() + ": a read from port " + std::to_string(reader) + ", not attached");
        if (pending_reads_[reader] || granted_[reader])
            throw std::logic_error(where() + ": reader " + std::to_string(reader) + " asked again before its last beat");
        at(slot, "read");
        pending_reads_[reader] = ReadRequest{slot, tile, offset};
    }
    [[nodiscard]] bool read_outstanding(std::uint32_t reader) const {
        return pending_reads_.at(reader).has_value() || granted_.at(reader).has_value();
    }
    [[nodiscard]] const std::optional<Granted>& read_data(std::uint32_t reader) const { return granted_.at(reader); }
    Granted take_read(std::uint32_t reader) {
        Granted g = std::move(*granted_.at(reader));
        granted_[reader].reset();
        return g;
    }

    void evaluate(Cycle) override {}

    void commit(Cycle now) override {
        arbitrate(now);
        // Reads finished in one clock are in no order of their own: sorted by the reader too, so the one a credit names
        // (the last) does not depend on the order the components were built in (CodeRabbit, local review of 3c).
        std::sort(staged_reads_.begin(), staged_reads_.end(), [](const StagedRead& x, const StagedRead& y) {
            const auto k = [](const StagedRead& r) {
                return std::make_tuple(r.slot, r.tile, static_cast<std::uint8_t>(r.reader.unit), r.reader.node,
                                       r.reader.port, r.reader.index);
            };
            return k(x) < k(y);
        });
        for (const auto& [slot, tile, reader] : staged_reads_) {
            Slot& s = at(slot, "read");
            if (s.state != SlotState::Ready || s.tile != tile)
                throw std::logic_error(where() + ": a read of tile " + std::to_string(tile) + " from slot " +
                                       std::to_string(slot) + ", which does not hold it ready");
            if (s.reads == 0) continue;          // `reads 0`: held to the end, however often it is read
            if (--s.reads > 0) continue;
            if (s.producer) credits_[*s.producer].push_back({slot, s.source, reader});
            s = Slot{};
            counters().complete();
            residencies_.close(slot, now, reader);
        }
        staged_reads_.clear();
    }

    [[nodiscard]] bool idle() const override {
        if (!staged_reads_.empty()) return false;
        for (const auto& w : pending_writes_)
            if (w) return false;
        for (std::uint32_t r = 0; r < readers(); ++r)
            if (read_outstanding(r)) return false;
        for (const auto& q : credits_)
            if (!q.empty()) return false;
        return true;
    }

    void check(Cycle) const override {
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            const Slot& s = slots_[i];
            if (s.state == SlotState::Free) continue;
            if (s.state == SlotState::Ready && s.bytes.size() != s.tile_bytes)
                throw std::logic_error(where() + ": slot " + std::to_string(i) + " ready but not whole");
        }
    }

    void reset() override { clear(); }

    [[nodiscard]] std::string describe() const override {
        std::string o;
        for (std::size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].state != SlotState::Free)
                o += (o.empty() ? "" : " ") + std::to_string(i) +
                     (slots_[i].state == SlotState::Ready ? ":ready" : ":filling");
        return o.empty() ? "all free" : o;
    }

private:
    struct Slot {
        SlotState state = SlotState::Free;
        std::uint64_t tile = 0;
        std::uint32_t tile_bytes = 0;
        std::uint32_t reads = 0;
        std::optional<std::uint32_t> producer;   // the receive port its credit goes back through
        std::uint32_t source = 0;                // the beats' sender, which the credit names
        std::vector<std::uint8_t> bytes;
        std::vector<bool> landed;                // per beat, while filling
        EventRef by{};                           // its producer, as its beats name it (cause.hpp)
        Picoseconds ready_at = 0;                // the edge of the first clock a reader sees it READY
    };
    struct StagedRead {
        std::uint32_t slot = 0;
        std::uint64_t tile = 0;
        EventRef reader{};
    };
    struct ReadRequest {
        std::uint32_t slot = 0;
        std::uint64_t tile = 0;
        std::uint32_t offset = 0;
    };

    // The arbiter: every port's request, sorted over the banks. Ports are numbered writers first
    // (the receive ports), then readers; the priority starts one port further on each cycle.
    void arbitrate(Cycle now) {
        const std::uint32_t n = cfg_.ports + readers();
        if (n == 0) return;
        std::vector<std::uint32_t> used(cfg_.banks, 0);
        const std::uint32_t first = static_cast<std::uint32_t>(now % n);
        std::vector<std::uint32_t> writes, reads;   // granted, in priority order
        for (std::uint32_t k = 0; k < n; ++k) {
            const std::uint32_t id = (first + k) % n;
            const bool writer = id < cfg_.ports;
            std::uint32_t slot = 0;
            if (writer) {
                if (!pending_writes_[id]) continue;
                slot = pending_writes_[id]->slot;
                if (slot >= cfg_.slots) {   // refused when it lands, naming it
                    writes.push_back(id);
                    continue;
                }
            } else {
                if (!pending_reads_[id - cfg_.ports]) continue;
                slot = pending_reads_[id - cfg_.ports]->slot;
            }
            const std::uint32_t b = bank_of(slot);
            if (used[b] == cfg_.bank_ports) {
                ++banks_[b].conflicts;
                continue;
            }
            ++used[b];
            (writer ? writes : reads).push_back(id);
        }
        for (std::uint32_t p : writes) {
            land(p, *pending_writes_[p], now);
            ++banks_[bank_of(pending_writes_[p]->slot)].writes;
            pending_writes_[p].reset();
        }
        for (std::uint32_t id : reads) {
            const std::uint32_t r = id - cfg_.ports;
            const ReadRequest q = *pending_reads_[r];
            const Slot& s = slots_[q.slot];
            if (s.state != SlotState::Ready || s.tile != q.tile)
                throw std::logic_error(where() + ": a read of tile " + std::to_string(q.tile) + " from slot " +
                                       std::to_string(q.slot) + ", which does not hold it ready");
            if (q.offset >= s.tile_bytes || q.offset % kMeshBeatBytes != 0)
                throw std::logic_error(where() + ": a read at byte " + std::to_string(q.offset) + " of a " +
                                       std::to_string(s.tile_bytes) + "-byte tile");
            const std::uint32_t len = std::min(kMeshBeatBytes, s.tile_bytes - q.offset);
            granted_[r] = Granted{q.offset, std::vector<std::uint8_t>(s.bytes.begin() + q.offset,
                                                                      s.bytes.begin() + q.offset + len)};
            ++banks_[bank_of(q.slot)].reads;
            pending_reads_[r].reset();
        }
    }

    [[nodiscard]] std::string where() const { return "cycle::MeshSlots " + name(); }
    Slot& at(std::uint32_t slot, const char* what) {
        if (slot >= slots_.size())
            throw std::logic_error(where() + ": " + what + " slot " + std::to_string(slot) + ", past its " +
                                   std::to_string(slots_.size()));
        return slots_[slot];
    }

    void land(std::uint32_t port, const MeshBeat& b, Cycle now) {
        const std::string beat = "beat " + std::to_string(b.id) + " of tile " + std::to_string(b.tile);
        if (b.node != cfg_.node)
            throw std::logic_error(where() + ": " + beat + " is for node " + std::to_string(b.node) +
                                   ", not this one: a mesh link's receiver is its neighbour");
        Slot& s = at(b.slot, "write");   // the arbiter passes an out-of-range slot here, to be named
        if (b.tile_bytes == 0 || b.tile_bytes > cfg_.slot_bytes || b.offset % kMeshBeatBytes != 0 ||
            b.offset >= b.tile_bytes || b.bytes.size() != std::min<std::uint32_t>(kMeshBeatBytes, b.tile_bytes - b.offset))
            throw std::logic_error(where() + ": " + beat + " is outside its tile");
        if (s.state == SlotState::Free) {
            const std::uint32_t beats = (b.tile_bytes + kMeshBeatBytes - 1) / kMeshBeatBytes;
            s = Slot{};
            s.state = SlotState::Filling;
            s.tile = b.tile;
            s.tile_bytes = b.tile_bytes;
            s.reads = b.reads;
            s.producer = port;
            s.source = b.source;
            s.bytes.assign(b.tile_bytes, 0);
            s.landed.assign(beats, false);
            s.by = b.by;
            counters().accept();
            residencies_.open(b.slot, b.tile, now);
        } else if (s.state == SlotState::Ready || s.tile != b.tile || s.producer != port || s.source != b.source) {
            throw std::logic_error(where() + ": " + beat + " into slot " + std::to_string(b.slot) + ", live with tile " +
                                   std::to_string(s.tile) + ": a write into a live slot");
        } else if (s.tile_bytes != b.tile_bytes || s.reads != b.reads) {
            throw std::logic_error(where() + ": " + beat + " disagrees with its tile's size or reads");
        }
        const std::size_t k = b.offset / kMeshBeatBytes;
        if (s.landed[k]) throw std::logic_error(where() + ": " + beat + " written twice");
        s.landed[k] = true;
        std::copy(b.bytes.begin(), b.bytes.end(), s.bytes.begin() + b.offset);
        if (std::all_of(s.landed.begin(), s.landed.end(), [](bool x) { return x; })) {
            s.state = SlotState::Ready;
            s.landed.clear();
            s.ready_at = domain().edge(now + 1);   // landed at this commit: its readers see it next clock
            residencies_.ready(b.slot, now + 1, s.by);
        }
    }

    void clear() {
        slots_.assign(cfg_.slots, Slot{});
        credits_.assign(cfg_.ports, {});
        pending_writes_.assign(cfg_.ports, std::nullopt);
        for (auto& r : pending_reads_) r.reset();
        for (auto& g : granted_) g.reset();
        banks_.assign(cfg_.banks, BankStats{});
        staged_reads_.clear();
        residencies_.clear();
    }

    Config cfg_;
    std::vector<Slot> slots_;
    ResidencyLog residencies_;
    std::vector<std::deque<Freed>> credits_;           // per receive port: freed slots to credit back
    std::vector<std::optional<MeshBeat>> pending_writes_;   // per receive port
    std::vector<std::optional<ReadRequest>> pending_reads_; // per reading mover
    std::vector<std::optional<Granted>> granted_;           // per reading mover: its beat, to take
    std::vector<bool> attached_;
    std::vector<BankStats> banks_;
    std::vector<StagedRead> staged_reads_;   // finished reads
};

}  // namespace sw::kpu::cycle
