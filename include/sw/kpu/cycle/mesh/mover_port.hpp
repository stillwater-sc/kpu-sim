#pragma once
// ============================================================================
// include/sw/kpu/cycle/mesh/mover_port.hpp
// A feed or drain BlockMover's port into its node's L3 (#618, step 2c; docs/plans/noc-rework-mesh-
// periphery.md §3.2, §7 decision 5): one port per BlockMover, into the node's banked MeshSlots.
//
// The BlockMover (compute/block_mover.hpp) speaks to an L3 by address, as it does to the single-tile
// system's L3Tile: row or tile reads (L3RowRead) answered by 64-byte beats, and its Writebacks' beats.
// The port turns those into the node's own accesses, one beat at a time through the store's arbiter:
//   - READS, for a feed mover (a, b, x). The port's Reads are the program's, in order: {slot, tile,
//     bytes}. A read request is bound to the Read at the head and must lie inside its slot. Each beat
//     is a request on the port's read port, made once the slot holds its tile READY (the tag match),
//     granted when the slot's bank has a port free; the beat goes back to the mover the next cycle. The
//     Read is done when its bytes have all been served, and counts one of the residency's reads.
//   - WRITES, for the drain (c). The port's Writes are the program's, in order: {slot, tile, bytes,
//     reads}. Each beat of the mover's Writeback lands in the slot through the port's write port, as a
//     receive port's does: a producer of the slot, under the slot's credit, which the mover holds (it
//     waits for it before its Writeback starts, block_mover.hpp). When the residency's last read frees
//     the slot, its credit comes back here and goes on to the mover.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/compute/l2_program.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/memory/l3_program.hpp>
#include <sw/kpu/cycle/mesh/mesh_beat.hpp>
#include <sw/kpu/cycle/mesh/mesh_slots.hpp>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

class MoverPort : public Component {
public:
    struct Read {
        std::uint32_t slot = 0;
        std::uint64_t tile = 0;
        std::uint32_t bytes = 0;     // what the mover's Move reads of it: the tile, or its rows
    };
    struct Write {
        std::uint32_t slot = 0;
        std::uint64_t tile = 0;
        std::uint32_t bytes = 0;     // the tile's size in L3, whole beats
        std::uint32_t reads = 1;     // the residency's reads (`reads n`; 0: held to the end)
    };
    struct Config {
        std::uint32_t read_port = 0;                 // its read port into the store (by role: a 4, b 5, x 6)
        std::optional<std::uint32_t> write_port;     // its write port, for the drain (after the receive ports)
        std::uint32_t source = 0;                    // its id in its beats, which their slots' credits name
    };

    MoverPort(std::string name, Domain& d, MeshSlots& store, Config cfg, std::vector<Read> reads,
              std::vector<Write> writes)
        : Component(std::move(name), d), store_(&store), cfg_(cfg), reads_(std::move(reads)), writes_(std::move(writes)) {
        for (const Read& r : reads_)
            if (r.slot >= store.config().slots || r.bytes == 0 || r.bytes > store.config().slot_bytes ||
                r.bytes % kMeshBeatBytes != 0)
                throw std::invalid_argument(where() + ": a Read of " + std::to_string(r.bytes) + " bytes of slot " +
                                            std::to_string(r.slot) + ", not whole beats inside a slot");
        if (!writes_.empty() && !cfg.write_port)
            throw std::invalid_argument(where() + ": Writes, and no write port");
        if (cfg.write_port && *cfg.write_port >= store.config().ports)
            throw std::invalid_argument(where() + ": write port " + std::to_string(*cfg.write_port) + " of a store with " +
                                        std::to_string(store.config().ports));
        for (const Write& w : writes_)
            if (w.slot >= store.config().slots || w.bytes == 0 || w.bytes > store.config().slot_bytes ||
                w.bytes % kMeshBeatBytes != 0)
                throw std::invalid_argument(where() + ": a Write of " + std::to_string(w.bytes) + " bytes into slot " +
                                            std::to_string(w.slot) + ", not whole beats inside a slot");
        if (!reads_.empty()) store.attach_reader(cfg.read_port);
        clear();
    }

    // The mover's L3 side: its read requests, the beats back, its Writebacks' beats, and the credits of
    // the slots its Writebacks produce into.
    void connect(Link<L3RowRead>* reads, Link<Beat>* data, Link<Beat>* writes, Link<SlotCredit>* credits) {
        mover_reads_ = reads;
        mover_data_ = data;
        mover_writes_ = writes;
        credits_ = credits;
    }

    void evaluate(Cycle now) override {
        bool moved = false;
        std::optional<Stall> wait;
        const auto waiting = [&](Stall s) { if (!wait) wait = s; };
        if (mover_reads_) serve_reads(now, moved, waiting);
        if (mover_writes_ && cfg_.write_port) take_writes(now, moved, waiting);
        else if (mover_writes_ && mover_writes_->can_pop(now))
            throw std::logic_error(where(now) + ": a write from its mover, on a port with no write port (a feed)");
        if (cfg_.write_port && credits_) {
            if (const auto freed = store_->credit(*cfg_.write_port)) {
                if (credits_->can_push(now)) {
                    credits_->push(now, SlotCredit{++credit_id_, freed->slot});
                    store_->take_credit(*cfg_.write_port);
                    moved = true;
                } else {
                    waiting(Stall::NoCredit);
                }
            }
        }
        if (moved) counters().busy();
        else if (wait) counters().stall(*wait);
    }

    [[nodiscard]] bool idle() const override {
        if (req_ || buffer_) return false;
        if (!reads_.empty() && store_->read_outstanding(cfg_.read_port)) return false;
        if (cfg_.write_port && (store_->write_pending(*cfg_.write_port) || store_->credit(*cfg_.write_port))) return false;
        return true;
    }
    void reset() override { clear(); }
    [[nodiscard]] std::size_t reads_done() const { return read_head_; }
    [[nodiscard]] std::size_t reads() const { return reads_.size(); }
    [[nodiscard]] std::size_t writes_done() const { return write_head_; }

    [[nodiscard]] std::string describe() const override {
        std::string d = "reads " + std::to_string(read_head_) + "/" + std::to_string(reads_.size()) + ", writes " +
                        std::to_string(write_head_) + "/" + std::to_string(writes_.size());
        if (req_) d += "; serving " + std::to_string(req_->bytes) + " bytes at " + std::to_string(req_->address);
        return d;
    }

private:
    [[nodiscard]] std::string where() const { return "cycle::MoverPort " + name(); }
    [[nodiscard]] std::string where(Cycle now) const { return where() + " at cycle " + std::to_string(now); }
    [[nodiscard]] std::uint64_t base(std::uint32_t slot) const { return std::uint64_t(slot) * store_->config().slot_bytes; }

    template <class Waiting>
    void serve_reads(Cycle now, bool& moved, Waiting&& waiting) {
        // The next request, bound to the Read at the head.
        if (!req_ && mover_reads_->can_pop(now)) {
            const L3RowRead& q = mover_reads_->peek(now);
            if (read_head_ >= reads_.size())
                throw std::logic_error(where(now) + ": a read of " + std::to_string(q.bytes) + " bytes at " +
                                       std::to_string(q.address) + ", past the port's Reads");
            const Read& r = reads_[read_head_];
            const std::uint64_t b = base(r.slot);
            if (q.address < b || q.address - b >= store_->config().slot_bytes || q.bytes == 0 ||
                q.bytes % kMeshBeatBytes != 0 || (q.address - b) % kMeshBeatBytes != 0 ||
                q.bytes > store_->config().slot_bytes - (q.address - b) || served_ + q.bytes > r.bytes)
                throw std::logic_error(where(now) + ": a read of " + std::to_string(q.bytes) + " bytes at " +
                                       std::to_string(q.address) + ", outside Read " + std::to_string(read_head_) +
                                       " (" + std::to_string(r.bytes) + " bytes of slot " + std::to_string(r.slot) + ")");
            req_ = mover_reads_->pop(now);
            asked_ = sent_ = 0;
            moved = true;
        }
        if (!req_) return;
        const Read& r = reads_[read_head_];
        // A granted beat to the buffer; the buffer's beat back to the mover; then the next beat asked for.
        if (!buffer_ && store_->read_data(cfg_.read_port)) buffer_ = store_->take_read(cfg_.read_port);
        if (buffer_ && mover_data_->can_push(now)) {
            Beat b;
            b.id = ++beat_id_;
            b.address = req_->address + sent_;
            b.bytes = std::move(buffer_->bytes);
            b.bytes.resize(kMeshBeatBytes, 0);   // a tile's last beat, padded to the bus
            b.tag = req_->tag;
            b.first = sent_ == 0;
            sent_ += kMeshBeatBytes;
            b.last = sent_ == req_->bytes;
            mover_data_->push(now, std::move(b));
            buffer_.reset();
            moved = true;
            if (sent_ == req_->bytes) {
                served_ += req_->bytes;
                req_.reset();
                if (served_ == r.bytes) {
                    store_->finish_read(r.slot, r.tile);
                    served_ = 0;
                    ++read_head_;
                }
                return;
            }
        } else if (buffer_) {
            waiting(Stall::NoCredit);
        }
        if (!buffer_ && !store_->read_outstanding(cfg_.read_port) && asked_ < req_->bytes) {
            if (!store_->holds(r.slot, r.tile)) {
                waiting(Stall::NoData);   // its tile has not arrived
                return;
            }
            const std::uint32_t off = static_cast<std::uint32_t>(req_->address - base(r.slot)) + asked_;
            if (off >= store_->tile_bytes(r.slot))
                throw std::logic_error(where(now) + ": a read at byte " + std::to_string(off) + " of slot " +
                                       std::to_string(r.slot) + ", past the " + std::to_string(store_->tile_bytes(r.slot)) +
                                       "-byte tile it holds");
            store_->request_read(cfg_.read_port, r.slot, r.tile, off);
            asked_ += kMeshBeatBytes;
        } else if (!buffer_ && store_->read_outstanding(cfg_.read_port)) {
            waiting(Stall::BankBusy);
        }
    }

    template <class Waiting>
    void take_writes(Cycle now, bool& moved, Waiting&& waiting) {
        if (store_->write_pending(*cfg_.write_port)) {
            waiting(Stall::BankBusy);
            return;
        }
        if (!mover_writes_->can_pop(now)) return;
        const Beat& w = mover_writes_->peek(now);
        if (write_head_ >= writes_.size())
            throw std::logic_error(where(now) + ": a write at " + std::to_string(w.address) + ", past the port's Writes");
        const Write& x = writes_[write_head_];
        const std::uint64_t b = base(x.slot);
        if (w.address < b || w.address >= b + x.bytes || (w.address - b) % kMeshBeatBytes != 0 ||
            w.bytes.size() != kMeshBeatBytes)
            throw std::logic_error(where(now) + ": a write of " + std::to_string(w.bytes.size()) + " bytes at " +
                                   std::to_string(w.address) + ", outside Write " + std::to_string(write_head_) + " (" +
                                   std::to_string(x.bytes) + " bytes into slot " + std::to_string(x.slot) + ")");
        Beat beat = mover_writes_->pop(now);
        const std::uint32_t off = static_cast<std::uint32_t>(beat.address - b);
        store_->write(*cfg_.write_port, MeshBeat{++beat_id_, store_->config().node, x.slot, x.tile, off, x.bytes, x.reads,
                                                 cfg_.source, std::move(beat.bytes)});
        moved = true;
        if ((written_ += kMeshBeatBytes) == x.bytes) {
            written_ = 0;
            ++write_head_;
        }
    }

    void clear() {
        read_head_ = write_head_ = 0;
        served_ = asked_ = sent_ = written_ = 0;
        req_.reset();
        buffer_.reset();
        beat_id_ = credit_id_ = 0;
    }

    MeshSlots* store_;
    Config cfg_;
    std::vector<Read> reads_;
    std::vector<Write> writes_;
    Link<L3RowRead>* mover_reads_ = nullptr;
    Link<Beat>* mover_data_ = nullptr;
    Link<Beat>* mover_writes_ = nullptr;
    Link<SlotCredit>* credits_ = nullptr;
    std::size_t read_head_ = 0, write_head_ = 0;
    std::uint32_t served_ = 0, asked_ = 0, sent_ = 0, written_ = 0;
    std::optional<L3RowRead> req_;
    std::optional<MeshSlots::Granted> buffer_;
    std::uint64_t beat_id_ = 0, credit_id_ = 0;
};

}  // namespace sw::kpu::cycle
