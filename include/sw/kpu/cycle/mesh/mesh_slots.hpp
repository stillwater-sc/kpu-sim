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
// WHY STAGED. The receive ports and the movers are components of their own, and they share this
// store, not a link. So that no component sees another's work of the same cycle (link.hpp), writes
// and finished reads are staged during evaluate and applied here, at commit, in a fixed order (by
// port, then by beat). A mover that reads a slot in cycle c sees it as it was at the end of c - 1.
//
// COUNTERS. A tile is an item: it arrives when it is placed or its first beat lands, and completes
// when its last read frees the slot. So the occupancy is the live slots.
//
// Banks are untimed (#417), so the store takes every port's beat in the same cycle.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/mesh/mesh_beat.hpp>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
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
    };
    enum class SlotState : std::uint8_t { Free, Filling, Ready };

    MeshSlots(std::string name, Domain& d, Config cfg) : Component(std::move(name), d), cfg_(cfg) {
        if (cfg.slots == 0 || cfg.slot_bytes == 0 || cfg.slot_bytes % kMeshBeatBytes != 0)
            throw std::invalid_argument("cycle::MeshSlots " + this->name() +
                                        ": slots and slot bytes must be positive, the bytes whole beats");
        clear();
    }

    [[nodiscard]] const Config& config() const { return cfg_; }

    // A tile already resident when the run starts, with `reads` reads before its slot is free (0: held
    // to the end of the program, as `reads 0` states) and no
    // producer to credit. It stands in for a producer this step does not build (a DMA load, step 3).
    void place(std::uint32_t slot, std::uint64_t tile, std::vector<std::uint8_t> bytes, std::uint32_t reads) {
        Slot& s = at(slot, "place");
        if (s.state != SlotState::Free) throw std::logic_error(where() + ": place into live slot " + std::to_string(slot));
        if (bytes.empty() || bytes.size() > cfg_.slot_bytes)
            throw std::invalid_argument(where() + ": place a tile of 1.." + std::to_string(cfg_.slot_bytes) + " bytes");
        s = Slot{SlotState::Ready, tile, static_cast<std::uint32_t>(bytes.size()), reads, std::nullopt, 0, std::move(bytes), {}};
        counters().accept();
    }

    // ---- the receive ports' side (staged; applied at commit).
    void write(std::uint32_t port, const MeshBeat& b) {
        if (port >= cfg_.ports) throw std::logic_error(where() + ": write from port " + std::to_string(port));
        staged_writes_.push_back({port, b});
    }
    // A freed slot, and the source of the beats that filled it: its credit's destination.
    struct Freed {
        std::uint32_t slot = 0;
        std::uint32_t source = 0;
    };
    // The next credit queued for `port`, freed by a commit before this cycle.
    [[nodiscard]] std::optional<Freed> credit(std::uint32_t port) const {
        if (credits_.at(port).empty()) return std::nullopt;
        return credits_[port].front();
    }
    void take_credit(std::uint32_t port) { credits_.at(port).pop_front(); }

    // ---- the movers' side: reads see the store as of the last commit.
    [[nodiscard]] SlotState state(std::uint32_t slot) const { return slots_.at(slot).state; }
    [[nodiscard]] bool holds(std::uint32_t slot, std::uint64_t tile) const {
        const Slot& s = slots_.at(slot);
        return s.state == SlotState::Ready && s.tile == tile;
    }
    [[nodiscard]] std::uint32_t tile_bytes(std::uint32_t slot) const { return slots_.at(slot).tile_bytes; }
    [[nodiscard]] std::uint32_t reads_left(std::uint32_t slot) const { return slots_.at(slot).reads; }
    [[nodiscard]] const std::vector<std::uint8_t>& bytes(std::uint32_t slot) const { return slots_.at(slot).bytes; }
    // One read of the tile in `slot` is done (staged; the slot frees at commit if it was the last).
    void finish_read(std::uint32_t slot, std::uint64_t tile) { staged_reads_.push_back({slot, tile}); }

    void evaluate(Cycle) override {}

    void commit(Cycle) override {
        std::stable_sort(staged_writes_.begin(), staged_writes_.end(), [](const Staged& a, const Staged& b) {
            return std::tie(a.port, a.beat.offset) < std::tie(b.port, b.beat.offset);
        });
        for (const Staged& w : staged_writes_) land(w.port, w.beat);
        staged_writes_.clear();
        std::sort(staged_reads_.begin(), staged_reads_.end());
        for (const auto& [slot, tile] : staged_reads_) {
            Slot& s = at(slot, "read");
            if (s.state != SlotState::Ready || s.tile != tile)
                throw std::logic_error(where() + ": a read of tile " + std::to_string(tile) + " from slot " +
                                       std::to_string(slot) + ", which does not hold it ready");
            if (s.reads == 0) continue;          // `reads 0`: held to the end, however often it is read
            if (--s.reads > 0) continue;
            if (s.producer) credits_[*s.producer].push_back({slot, s.source});
            s = Slot{};
            counters().complete();
        }
        staged_reads_.clear();
    }

    [[nodiscard]] bool idle() const override {
        if (!staged_writes_.empty() || !staged_reads_.empty()) return false;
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
    };
    struct Staged {
        std::uint32_t port;
        MeshBeat beat;
    };

    [[nodiscard]] std::string where() const { return "cycle::MeshSlots " + name(); }
    Slot& at(std::uint32_t slot, const char* what) {
        if (slot >= slots_.size())
            throw std::logic_error(where() + ": " + what + " slot " + std::to_string(slot) + ", past its " +
                                   std::to_string(slots_.size()));
        return slots_[slot];
    }

    void land(std::uint32_t port, const MeshBeat& b) {
        const std::string beat = "beat " + std::to_string(b.id) + " of tile " + std::to_string(b.tile);
        if (b.node != cfg_.node)
            throw std::logic_error(where() + ": " + beat + " is for node " + std::to_string(b.node) +
                                   ", not this one: a mesh link's receiver is its neighbour");
        Slot& s = at(b.slot, "write");
        if (b.tile_bytes == 0 || b.tile_bytes > cfg_.slot_bytes || b.offset % kMeshBeatBytes != 0 ||
            b.offset >= b.tile_bytes || b.bytes.size() != std::min<std::uint32_t>(kMeshBeatBytes, b.tile_bytes - b.offset))
            throw std::logic_error(where() + ": " + beat + " is outside its tile");
        if (s.state == SlotState::Free) {
            const std::uint32_t beats = (b.tile_bytes + kMeshBeatBytes - 1) / kMeshBeatBytes;
            s = Slot{SlotState::Filling, b.tile, b.tile_bytes, b.reads, port, b.source,
                     std::vector<std::uint8_t>(b.tile_bytes), std::vector<bool>(beats, false)};
            counters().accept();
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
        }
    }

    void clear() {
        slots_.assign(cfg_.slots, Slot{});
        credits_.assign(cfg_.ports, {});
        staged_writes_.clear();
        staged_reads_.clear();
    }

    Config cfg_;
    std::vector<Slot> slots_;
    std::vector<std::deque<Freed>> credits_;           // per receive port: freed slots to credit back
    std::vector<Staged> staged_writes_;
    std::vector<std::pair<std::uint32_t, std::uint64_t>> staged_reads_;
};

}  // namespace sw::kpu::cycle
