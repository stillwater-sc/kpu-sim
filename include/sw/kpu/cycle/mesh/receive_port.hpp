#pragma once
// ============================================================================
// include/sw/kpu/cycle/mesh/receive_port.hpp
// A mesh node's receive port, rx_N .. rx_W (#618, step 1; docs/plans/noc-rework-mesh-periphery.md
// §3.2). It is not a mover and runs no CSP.
//
// Each cycle it takes at most one beat off its link and asks the node's MeshSlots to write it into
// the slot the beat names. The slot was free under the credit this node granted; the write waits
// only for its bank (mesh_slots.hpp), and while it waits the port takes nothing more off its link,
// so the link's own credits hold the sender back. And each cycle it pushes at most one freed slot's credit back on its credit
// link, the same adjacency reversed, to the slot's one producer: the send mover across the link. The credit names the
// residency's last reader (cause.hpp; #1023 step 3c), the producer's credit gate.
//
// COUNTERS. A beat is an item, taken and written in the same cycle, so the port's completions are
// its beats and its occupancy stays zero. Credits are not counted as items. A cycle it moves either
// is busy.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <map>
#include <optional>
#include <utility>
#include <vector>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/mesh/mesh_beat.hpp>
#include <sw/kpu/cycle/mesh/mesh_slots.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace sw::kpu::cycle {

class ReceivePort : public Component {
public:
    ReceivePort(std::string name, Domain& d, MeshSlots& store, std::uint32_t port)
        : Component(std::move(name), d), store_(&store), port_(port) {
        if (port >= store.config().ports)
            throw std::invalid_argument("cycle::ReceivePort " + this->name() + ": port " + std::to_string(port) +
                                        " of a store with " + std::to_string(store.config().ports));
    }

    // in: beats from the neighbour; credits: freed slots, back to the neighbour's send mover.
    void connect(Link<MeshBeat>& in, Link<MeshCredit>& credits) {
        in_ = &in;
        credits_ = &credits;
    }

    void evaluate(Cycle now) override {
        if (!in_ || !credits_) throw std::logic_error("cycle::ReceivePort " + name() + ": not connected");
        bool moved = false;
        bool waited = false;
        if (store_->write_pending(port_)) {
            waited = true;                          // its last beat waits for its bank: hold the link
        } else if (in_->can_pop(now)) {
            MeshBeat b = in_->pop(now);
            // A tile's transaction (debug-server-hierarchy-views.md §3.3): its first beat to arrive, to the
            // beat that completes its bytes, in whatever order they come (DRAM serves row hits first, so a
            // Load's beats can land out of order). Found by its tile and slot, not by the latest span.
            const std::pair<std::uint64_t, std::uint32_t> key{b.tile, b.slot};
            auto open = open_.find(key);
            if (open == open_.end()) {
                open = open_.emplace(key, Open{spans_.size(), 0}).first;
                spans_.push_back({b.tile, b.node, b.slot, now, std::nullopt});
            }
            open->second.bytes += static_cast<std::uint32_t>(b.bytes.size());
            if (open->second.bytes >= b.tile_bytes) {
                spans_[open->second.span].completed = now;
                open_.erase(open);
            }
            store_->write(port_, std::move(b));
            counters().accept();     // a beat passes through: taken and handed on in the cycle
            counters().complete();
            moved = true;
        }
        if (const auto freed = store_->credit(port_)) {
            if (credits_->can_push(now)) {
                credits_->push(now, MeshCredit{next_id_++, freed->slot, freed->source, freed->by});   // its last reader
                store_->take_credit(port_);
                moved = true;
            } else if (!moved) {
                counters().stall(Stall::NoCredit);
                return;
            }
        }
        if (moved) counters().busy();
        else if (waited) counters().stall(Stall::BankBusy);
    }

    [[nodiscard]] bool idle() const override { return !store_->credit(port_) && !store_->write_pending(port_); }
    void reset() override {
        next_id_ = 1;
        spans_.clear();
        open_.clear();
    }
    // Each tile it received: its tag, the slot it went to, its first beat's cycle and its last's.
    struct Span {
        std::uint64_t tile = 0;
        std::uint32_t node = 0, slot = 0;
        Cycle started = 0;
        std::optional<Cycle> completed;
    };
    [[nodiscard]] const std::vector<Span>& spans() const { return spans_; }

private:
    MeshSlots* store_;
    std::uint32_t port_;
    Link<MeshBeat>* in_ = nullptr;
    Link<MeshCredit>* credits_ = nullptr;
    std::uint64_t next_id_ = 1;
    std::vector<Span> spans_;
    struct Open {
        std::size_t span;      // into spans_
        std::uint32_t bytes;   // landed so far
    };
    std::map<std::pair<std::uint64_t, std::uint32_t>, Open> open_;   // (tile, slot) -> its open span
};

}  // namespace sw::kpu::cycle
