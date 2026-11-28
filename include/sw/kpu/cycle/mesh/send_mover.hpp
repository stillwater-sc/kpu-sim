#pragma once
// ============================================================================
// include/sw/kpu/cycle/mesh/send_mover.hpp
// A mesh node's send mover, bm_N .. bm_W (#618, step 1; docs/plans/noc-rework-mesh-periphery.md
// §3.2): it owns its outgoing link and runs one CSP, the program's process for that role.
//
// Its CSP is a list of sends, executed in order, one at a time. A send moves one tile from a slot of
// its own node to a slot of the neighbour across its link:
//   - it starts once its source slot holds the tile READY (the tag match) and it holds the credit
//     for the destination slot. Starting spends the credit: the neighbour's slot is this send's;
//   - it pushes the tile's beats, one a cycle, while the link has room (the link's own credits);
//   - after its last beat it counts one read of the source tile, which frees the source slot when it
//     is the residency's last.
// The destination slots' credits come back on the credit link, one per freed slot. The mover starts
// with the credits of the neighbour's slots that its channel owns (the program's channel slots), so
// no credit is ever pooled: a send waits for its own slot's credit, never for any free slot.
//
// COUNTERS. A send is an item: accepted when it starts, completed after its last beat. A cycle it
// pushes a beat is busy.
//
// The mover never reorders its sends, never picks a slot and never forwards on its own: a forwarded
// tile is a send the program states.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/mesh/mesh_beat.hpp>
#include <sw/kpu/cycle/mesh/mesh_slots.hpp>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

class SendMover : public Component {
public:
    struct Send {
        std::uint32_t from_slot = 0;   // in this node's store
        std::uint64_t tile = 0;
        std::uint32_t to_node = 0;     // the neighbour across the link
        std::uint32_t to_slot = 0;     // the slot the channel owns there
        std::uint32_t reads = 1;       // the destination residency's reads (`reads n`)
    };

    // `credits`: the destination slots the channel owns, whose credits the mover holds at the start.
    // `source`: its id in its beats, which their slots' credits name (on the periphery, a DMA
    // engine's, so the credit ring can take a credit back to it).
    SendMover(std::string name, Domain& d, MeshSlots& store, std::vector<Send> csp, std::vector<std::uint32_t> credits,
              std::uint32_t source = 0)
        : Component(std::move(name), d), store_(&store), csp_(std::move(csp)), initial_(credits.begin(), credits.end()),
          source_(source) {
        if (initial_.size() != credits.size())
            throw std::invalid_argument("cycle::SendMover " + this->name() + ": a slot's credit given twice");
        for (const Send& s : csp_)
            if (s.from_slot >= store.config().slots || s.reads == 0)
                throw std::invalid_argument("cycle::SendMover " + this->name() + ": a send from slot " +
                                            std::to_string(s.from_slot) + " with " + std::to_string(s.reads) +
                                            " reads; its node has " + std::to_string(store.config().slots) +
                                            " slots, and a residency takes at least one read");
        clear();
    }

    // out: beats to the neighbour; credits: its freed slots, back.
    void connect(Link<MeshBeat>& out, Link<MeshCredit>& credits) {
        out_ = &out;
        credits_ = &credits;
    }

    void evaluate(Cycle now) override {
        if (!out_ || !credits_) throw std::logic_error("cycle::SendMover " + name() + ": not connected");
        while (credits_->can_pop(now)) {
            const MeshCredit c = credits_->pop(now);
            if (c.to != source_)
                throw std::logic_error("cycle::SendMover " + name() + ": a credit for source " + std::to_string(c.to) +
                                       ", not its own (" + std::to_string(source_) + ")");
            if (!held_.insert(c.slot).second)
                throw std::logic_error("cycle::SendMover " + name() + ": a second credit for slot " +
                                       std::to_string(c.slot) + " of its neighbour, which it already holds");
        }
        if (next_ == csp_.size()) return;
        const Send& s = csp_[next_];
        if (!started_) {
            if (!store_->holds(s.from_slot, s.tile)) {
                counters().stall(Stall::NoData);
                return;
            }
            if (!held_.count(s.to_slot)) {
                counters().stall(Stall::NoCredit);
                return;
            }
            held_.erase(s.to_slot);
            started_ = true;
            offset_ = 0;
            counters().accept();
        }
        // The residency's reads are the program's: a source freed before this send's last beat had
        // fewer reads stated than it has readers. Refuse it rather than read a free slot.
        if (!store_->holds(s.from_slot, s.tile))
            throw std::logic_error("cycle::SendMover " + name() + ": tile " + std::to_string(s.tile) + " left slot " +
                                   std::to_string(s.from_slot) + " before its send finished");
        if (!out_->can_push(now)) {
            counters().stall(Stall::NoCredit);
            return;
        }
        const auto& src = store_->bytes(s.from_slot);
        const std::uint32_t size = store_->tile_bytes(s.from_slot);
        const std::uint32_t n = std::min(kMeshBeatBytes, size - offset_);
        MeshBeat b{next_id_++, s.to_node, s.to_slot, s.tile, offset_, size, s.reads, source_,
                   std::vector<std::uint8_t>(src.begin() + offset_, src.begin() + offset_ + n)};
        out_->push(now, std::move(b));
        counters().busy();
        offset_ += n;
        if (offset_ == size) {
            store_->finish_read(s.from_slot, s.tile);
            counters().complete();
            started_ = false;
            ++next_;
        }
    }

    [[nodiscard]] bool idle() const override { return next_ == csp_.size(); }
    [[nodiscard]] std::size_t sends_done() const { return next_; }
    [[nodiscard]] bool holds_credit(std::uint32_t slot) const { return held_.count(slot) != 0; }
    void reset() override { clear(); }

    [[nodiscard]] std::string describe() const override {
        if (next_ == csp_.size()) return "done";
        const Send& s = csp_[next_];
        return "send " + std::to_string(next_) + " tile " + std::to_string(s.tile) + " slot " +
               std::to_string(s.from_slot) + " -> " + std::to_string(s.to_node) + ":" + std::to_string(s.to_slot) +
               (started_ ? " at byte " + std::to_string(offset_) : held_.count(s.to_slot) ? " waiting for its tile"
                                                                                          : " waiting for its credit");
    }

private:
    void clear() {
        held_ = initial_;
        next_ = 0;
        started_ = false;
        offset_ = 0;
        next_id_ = 1;
    }

    MeshSlots* store_;
    std::vector<Send> csp_;
    std::set<std::uint32_t> initial_, held_;
    std::uint32_t source_;
    Link<MeshBeat>* out_ = nullptr;
    Link<MeshCredit>* credits_ = nullptr;
    std::size_t next_ = 0;
    bool started_ = false;
    std::uint32_t offset_ = 0;
    std::uint64_t next_id_ = 1;
};

}  // namespace sw::kpu::cycle
