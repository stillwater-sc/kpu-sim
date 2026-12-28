#pragma once
// ============================================================================
// include/sw/kpu/cycle/mesh/send_mover.hpp
// A mesh node's send mover, bm_N .. bm_W (#618, step 1; docs/plans/noc-rework-mesh-periphery.md
// §3.2): it owns its outgoing link and runs one CSP, the program's process for that role.
//
// Its CSP is a list of sends, executed in order, one at a time. A send moves one tile from a slot of
// its own node to a slot of the neighbour across its link, reading it through its own port into the
// node's L3 (mesh_slots.hpp: a beat a request, granted when its bank has a port free):
//   - it starts once its source slot holds the tile READY (the tag match) and it holds the credit
//     for the destination slot. Starting spends the credit: the neighbour's slot is this send's;
//   - it reads the tile's beats, one request at a time, and pushes each onto the link while the link
//     has room (the link's own credits): a beat a cycle while its bank grants one a cycle;
//   - after its last beat it counts one read of the source tile, which frees the source slot when it
//     is the residency's last.
// The destination slots' credits come back on the credit link, one per freed slot. The mover starts
// with the credits of the neighbour's slots that its channel owns (the program's channel slots), so
// no credit is ever pooled: a send waits for its own slot's credit, never for any free slot.
//
// COUNTERS. A send is an item: accepted when it starts, completed after its last beat. A cycle it
// pushes a beat is busy.
//
// CAUSES (cause.hpp; #1023 step 3c). A send's gates are its order (the send before it), its data (its source slot READY:
// the item that filled it) and its credit (the destination slot's, from that residency's last reader; none for a credit
// held at the start, or a Store's send). Its beats name it, so the slot they fill keeps it as its producer, and its
// finished read names it, so the source slot's credit does when it is the last.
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
#include <map>
#include <optional>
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
        std::uint32_t reads = 1;       // the destination residency's reads (`reads n`; 0: held to the end)
        // A Store's send, by an edge node's mover onto the periphery, to this DMA engine: no slot at the
        // other end, so no slot credit (the engine's store buffer drains it, dma_engine.hpp).
        std::optional<std::uint32_t> to_engine = std::nullopt;
    };

    // `credits`: the destination slots the channel owns, whose credits the mover holds at the start.
    // `source`: its id in its beats, which their slots' credits name (on the periphery, a DMA
    // engine's, so the credit ring can take a credit back to it).
    // `port`: its read port into the store, numbered by its role (send N, E, S, W = 0..3).
    SendMover(std::string name, Domain& d, MeshSlots& store, std::uint32_t port, std::vector<Send> csp,
              std::vector<std::uint32_t> credits, std::uint32_t source = 0)
        : Component(std::move(name), d), store_(&store), csp_(std::move(csp)), initial_(credits.begin(), credits.end()),
          source_(source), reader_(port) {
        if (initial_.size() != credits.size())
            throw std::invalid_argument("cycle::SendMover " + this->name() + ": a slot's credit given twice");
        for (const Send& s : csp_)
            if (s.from_slot >= store.config().slots)
                throw std::invalid_argument("cycle::SendMover " + this->name() + ": a send from slot " +
                                            std::to_string(s.from_slot) + "; its node has " +
                                            std::to_string(store.config().slots) + " slots");
        stores_only_ = std::all_of(csp_.begin(), csp_.end(), [](const Send& x) { return x.to_engine.has_value(); });
        store.attach_reader(port);   // last: a refused mover takes no port
        clear();
    }

    // out: beats to the neighbour; credits: its freed slots, back (none for a mover whose every send is
    // a Store's, onto the periphery).
    void connect(Link<MeshBeat>& out, Link<MeshCredit>& credits) {
        out_ = &out;
        credits_ = &credits;
    }
    void connect(Link<MeshBeat>& out) {
        if (!stores_only_)
            throw std::logic_error("cycle::SendMover " + name() + ": a credit link is needed for its sends to slots");
        out_ = &out;
    }

    void evaluate(Cycle now) override {
        if (!out_ || (!credits_ && !stores_only_))
            throw std::logic_error("cycle::SendMover " + name() + ": not connected");
        while (credits_ && credits_->can_pop(now)) {
            const MeshCredit c = credits_->pop(now);
            credit_cause_[c.slot] = {c.by, domain().edge(now)};   // its cause, and when it came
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
            if (!s.to_engine) {
                if (!held_.count(s.to_slot)) {
                    counters().stall(Stall::NoCredit);
                    return;
                }
                held_.erase(s.to_slot);
            }
            started_ = true;
            requested_ = sent_ = 0;
            size_ = store_->tile_bytes(s.from_slot);
            counters().accept();
            Span sp;
            sp.send = next_;
            sp.started = now;
            if (!spans_.empty())
                sp.causes.push_back({CauseKind::Order, Gate::Order, self(spans_.size() - 1),
                                     domain().edge(*spans_.back().completed + 1)});
            else
                sp.causes.push_back({CauseKind::Order, Gate::Order, {}, domain().edge(0)});
            const auto [by, at] = store_->ready_cause(s.from_slot);
            sp.causes.push_back({CauseKind::Data, Gate::Data, by, at});
            if (!s.to_engine) {
                const auto c = credit_cause_.find(s.to_slot);
                sp.causes.push_back({CauseKind::Credit, Gate::Credit, c == credit_cause_.end() ? EventRef{} : c->second.first,
                                     c == credit_cause_.end() ? domain().edge(0) : c->second.second});
                if (c != credit_cause_.end()) credit_cause_.erase(c);
            }
            spans_.push_back(std::move(sp));
        }
        // The residency's reads are the program's: a source freed before this send's last beat had
        // fewer reads stated than it has readers. Refuse it rather than read a free slot.
        if (!store_->holds(s.from_slot, s.tile))
            throw std::logic_error("cycle::SendMover " + name() + ": tile " + std::to_string(s.tile) + " left slot " +
                                   std::to_string(s.from_slot) + " before its send finished");
        // A beat the arbiter granted last cycle moves to the buffer; the buffer's beat goes onto the
        // link while it has room; and the next beat is asked for once the buffer is free, so a grant
        // every cycle keeps a beat a cycle on the link.
        if (!buffer_ && store_->read_data(reader_)) buffer_ = store_->take_read(reader_);
        bool moved = false;
        if (buffer_ && out_->can_push(now)) {
            const std::uint32_t n = static_cast<std::uint32_t>(buffer_->bytes.size());
            out_->push(now, MeshBeat{next_id_++, s.to_node, s.to_slot, s.tile, buffer_->offset, size_, s.reads, source_,
                                     std::move(buffer_->bytes), s.to_engine, self(spans_.size() - 1)});
            buffer_.reset();
            sent_ += n;
            moved = true;
        }
        if (sent_ == size_) {
            store_->finish_read(s.from_slot, s.tile, self(spans_.size() - 1));
            counters().complete();
            spans_.back().completed = now;
            counters().busy();
            started_ = false;
            ++next_;
            return;
        }
        if (!buffer_ && !store_->read_outstanding(reader_) && requested_ < size_) {
            store_->request_read(reader_, s.from_slot, s.tile, requested_);
            requested_ += std::min(kMeshBeatBytes, size_ - requested_);
        }
        if (moved) counters().busy();
        else if (buffer_) counters().stall(Stall::NoCredit);      // the link is full
        else counters().stall(Stall::BankBusy);                  // its beat waits for its bank
    }

    [[nodiscard]] bool idle() const override { return next_ == csp_.size(); }
    [[nodiscard]] std::size_t sends_done() const { return next_; }
    // Each send as it ran (docs/plans/debug-server-hierarchy-views.md §3.3): its index into the program,
    // the cycle it took its tile and credit, and the cycle its last beat left.
    struct Span {
        std::size_t send = 0;
        Cycle started = 0;
        std::optional<Cycle> completed;
        std::vector<Cause> causes;   // its order, data and (a send to a slot) credit gates (cause.hpp)
    };
    // Its span `i` (cause.hpp): a Send of its side (its read port, N, E, S, W = 0..3), naming its node.
    [[nodiscard]] EventRef self(std::size_t i) const {
        return {EventRef::Unit::Send, reader_, static_cast<std::uint32_t>(i), store_->config().node};
    }
    [[nodiscard]] const std::vector<Span>& spans() const { return spans_; }
    [[nodiscard]] const std::vector<Send>& program() const { return csp_; }
    [[nodiscard]] bool holds_credit(std::uint32_t slot) const { return held_.count(slot) != 0; }
    void reset() override { clear(); }

    [[nodiscard]] std::string describe() const override {
        if (next_ == csp_.size()) return "done";
        const Send& s = csp_[next_];
        // The wait as evaluate() meets it: the source tile first, then (a send to a slot) the slot's credit.
        const char* wait = !store_->holds(s.from_slot, s.tile)            ? " waiting for its tile"
                           : !s.to_engine && !held_.count(s.to_slot)       ? " waiting for its credit"
                                                                           : " ready";
        const std::string to = s.to_engine ? "engine " + std::to_string(*s.to_engine)
                                           : std::to_string(s.to_node) + ":" + std::to_string(s.to_slot);
        return "send " + std::to_string(next_) + " tile " + std::to_string(s.tile) + " slot " +
               std::to_string(s.from_slot) + " -> " + to + (started_ ? " at byte " + std::to_string(sent_) : wait);
    }

private:
    void clear() {
        held_ = initial_;
        next_ = 0;
        started_ = false;
        requested_ = sent_ = size_ = 0;
        buffer_.reset();
        next_id_ = 1;
        spans_.clear();
        credit_cause_.clear();
    }

    MeshSlots* store_;
    std::vector<Send> csp_;
    std::set<std::uint32_t> initial_, held_;
    std::uint32_t source_;
    bool stores_only_ = false;      // every send a Store's: it needs no credit link
    std::uint32_t reader_;                  // its read port into the store
    std::optional<MeshSlots::Granted> buffer_;   // a granted beat, waiting for the link
    Link<MeshBeat>* out_ = nullptr;
    Link<MeshCredit>* credits_ = nullptr;
    std::size_t next_ = 0;
    bool started_ = false;
    std::uint32_t requested_ = 0, sent_ = 0, size_ = 0;   // the send's bytes asked for and sent, of its tile's
    std::uint64_t next_id_ = 1;
    std::vector<Span> spans_;
    std::map<std::uint32_t, std::pair<EventRef, Picoseconds>> credit_cause_;   // a held credit's: by whom, and when
};

}  // namespace sw::kpu::cycle
