#pragma once
// ============================================================================
// include/sw/kpu/cycle/periphery/dma_port.hpp
// A DMA engine's port onto the periphery ring (#618, step 4; docs/plans/noc-rework-mesh-periphery.md
// §3.4), at its memory controller's stop, on the controllers' clock.
//
// The DMA engine (memory/dma_engine.hpp) speaks to one L3 by slot, as it does to the single-tile
// system's L3Tile: its Loads' 64-byte beats out, its Stores' beats in, and slot credits. A DMM engine
// carries one flow (check D1): its Loads go to one node, and its Stores come from that node's edge. The
// port turns the engine's side into the ring's:
//   - a Load's beat becomes a MeshBeat for its node's slot, with the tile and the `reads` its residency
//     takes (from the flow, Load by Load) and the engine's id as its source;
//   - a slot's MeshCredit, off the credit ring, becomes the engine's SlotCredit;
//   - a Store's MeshBeat, off the data ring, becomes the engine's ejected beat of the next Store its
//     sender feeds: each Store names the send mover its channel comes from (the beats' source), so beats
//     of two channels, interleaved on the ring, each go to their own Store. The engine's store buffer
//     drains them (matched by action, dma_engine.hpp), so the edge node needs no slot credit.
// It moves at most one of each a cycle.
// CAUSES (cause.hpp; #1023 step 3c). It passes each token's reference on: a Load's beat names the engine's span (the
// port names the engine, which only its flow knows), a credit the residency's last reader, and a Store's beat the send
// that ejected it.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/component.hpp>
#include <sw/kpu/cycle/link.hpp>
#include <sw/kpu/cycle/memory/l3_program.hpp>
#include <sw/kpu/cycle/mesh/mesh_beat.hpp>

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::cycle {

class DmaPort : public Component {
public:
    // What the engine's L3 program does not say: each Load's tile and reads, in the program's order.
    struct Load {
        std::uint64_t tile = 0;
        std::uint32_t reads = 1;
    };
    struct Flow {
        std::uint32_t engine = 0;    // its id: its beats' source, which their slots' credits name
        std::uint32_t node = 0;      // where its Loads go
        std::vector<Load> loads;
        std::vector<std::uint32_t> store_sources;   // each Store's sender (its beats' source), in Store order
    };

    DmaPort(std::string name, Domain& d, Flow flow, const L3Program& program) : Component(std::move(name), d), flow_(std::move(flow)) {
        std::size_t k = 0;
        for (std::size_t i = 0; i < program.size(); ++i) {
            if (program[i].kind == L3Action::Kind::Load) {
                if (k == flow_.loads.size())
                    throw std::invalid_argument(where() + ": the program has more Loads than the flow describes");
                load_of_[i] = k++;
            } else if (program[i].kind == L3Action::Kind::Store) {
                const std::size_t k = stores_.size();
                if (k >= flow_.store_sources.size())
                    throw std::invalid_argument(where() + ": the program has more Stores than the flow names senders for");
                stores_.push_back({i, program[i].slot, program[i].bytes, flow_.store_sources[k]});
            } else if (program[i].kind != L3Action::Kind::Release) {
                throw std::invalid_argument(where() + ": action " + std::to_string(i) + " is a " +
                                            to_string(program[i].kind) + "; a DMM engine Loads and Stores");
            }
        }
        if (k != flow_.loads.size())
            throw std::invalid_argument(where() + ": the flow describes " + std::to_string(flow_.loads.size()) +
                                        " Loads, the program has " + std::to_string(k));
        // Two senders' Stores to the same DRAM bytes would have to land in the program's order, which the
        // port cannot hold to: the later sender's beats could fill the engine's store buffer ahead of the
        // earlier Store's, which the engine must write first. Refused.
        for (std::size_t x = 0; x < stores_.size(); ++x)
            for (std::size_t y = x + 1; y < stores_.size(); ++y) {
                const auto [x0, x1] = footprint(program[stores_[x].ticket]);
                const auto [y0, y1] = footprint(program[stores_[y].ticket]);
                if (stores_[x].source != stores_[y].source && x0 < y1 && y0 < x1)
                    throw std::invalid_argument(where() + ": actions " + std::to_string(stores_[x].ticket) + " and " +
                                                std::to_string(stores_[y].ticket) + " store over the same DRAM bytes from "
                                                "two senders, whose order the port cannot keep");
            }
        if (stores_.size() != flow_.store_sources.size())
            throw std::invalid_argument(where() + ": the flow names " + std::to_string(flow_.store_sources.size()) +
                                        " Stores' senders, the program has " + std::to_string(stores_.size()));
        clear();
    }

    // A Store's DRAM bytes, as far as the program says: its range, or a scatter's whole table (its
    // rows are run-time data).
    static std::pair<std::uint64_t, std::uint64_t> footprint(const L3Action& a) {
        if (a.rows) return {a.rows->table, a.rows->table + std::uint64_t(a.rows->table_rows) * a.rows->row_stride};
        return {a.dram_address, a.dram_address + a.bytes};
    }

    // The engine's side: its Loads' beats, the Stores' beats to it, its slot credits.
    void connect_engine(Link<L3Beat>& loads, Link<L3Beat>& stores, Link<SlotCredit>& credits) {
        engine_loads_ = &loads;
        engine_stores_ = &stores;
        engine_credits_ = &credits;
    }
    // The ring's side: into the data ring, out of it (Stores' beats), out of the credit ring.
    void connect_ring(Link<MeshBeat>& to_ring, Link<MeshBeat>* stores, Link<MeshCredit>& credits) {
        to_ring_ = &to_ring;
        ring_stores_ = stores;
        ring_credits_ = &credits;
    }

    void evaluate(Cycle now) override {
        if (!engine_loads_ || !engine_stores_ || !engine_credits_ || !to_ring_ || !ring_credits_)
            throw std::logic_error(where(now) + ": not connected");
        bool moved = false, waited = false;
        if (engine_loads_->can_pop(now)) {
            if (to_ring_->can_push(now)) {
                L3Beat b = engine_loads_->pop(now);
                const auto it = load_of_.find(b.ticket);
                if (it == load_of_.end())
                    throw std::logic_error(where(now) + ": a beat of action " + std::to_string(b.ticket) +
                                           ", not one of its Loads");
                const Load& l = flow_.loads[it->second];
                EventRef by = b.by;
                if (by) by.port = flow_.engine;   // the engine's span, of this engine
                to_ring_->push(now, MeshBeat{++id_, flow_.node, b.slot, l.tile, b.offset, b.tile_bytes, l.reads,
                                             flow_.engine, std::move(b.bytes), std::nullopt, by});
                moved = true;
            } else {
                waited = true;
            }
        }
        if (ring_credits_->can_pop(now)) {
            if (engine_credits_->can_push(now)) {
                const MeshCredit c = ring_credits_->pop(now);
                if (c.to != flow_.engine)
                    throw std::logic_error(where(now) + ": a credit for source " + std::to_string(c.to) + ", not engine " +
                                           std::to_string(flow_.engine));
                engine_credits_->push(now, SlotCredit{++id_, c.slot, c.by});   // its last reader
                moved = true;
            } else {
                waited = true;
            }
        }
        if (ring_stores_ && ring_stores_->can_pop(now)) {
            if (engine_stores_->can_push(now)) {
                MeshBeat m = ring_stores_->pop(now);
                // The next Store its sender feeds, in the program's order.
                std::size_t& next = next_of_[m.source];
                while (next < stores_.size() && stores_[next].source != m.source) ++next;
                if (next >= stores_.size())
                    throw std::logic_error(where(now) + ": a Store's beat from sender " + std::to_string(m.source) +
                                           ", past the program's Stores it feeds");
                const StoreAt& st = stores_[next];
                std::uint32_t& offset = offset_of_[m.source];
                if (m.tile_bytes != st.bytes || m.offset != offset)
                    throw std::logic_error(where(now) + ": a Store's beat at byte " + std::to_string(m.offset) + " of " +
                                           std::to_string(m.tile_bytes) + ", where action " + std::to_string(st.ticket) +
                                           " stores byte " + std::to_string(offset) + " of " + std::to_string(st.bytes));
                L3Beat b;
                b.id = ++id_;
                b.ticket = st.ticket;
                b.slot = st.slot;
                b.offset = offset;
                b.tile_bytes = st.bytes;
                b.bytes = std::move(m.bytes);
                b.bytes.resize(kL3BeatBytes, 0);
                b.by = m.by;   // the send that ejected it
                engine_stores_->push(now, std::move(b));
                offset += kL3BeatBytes;
                if (offset >= st.bytes) {
                    offset = 0;
                    ++next;
                    ++stores_done_;
                }
                moved = true;
            } else {
                waited = true;
            }
        }
        if (moved) counters().busy();
        else if (waited) counters().stall(Stall::NoCredit);
    }

    [[nodiscard]] bool idle() const override { return true; }   // it holds nothing: its queues are links
    void reset() override { clear(); }
    [[nodiscard]] std::size_t stores_done() const { return stores_done_; }

private:
    struct StoreAt {
        std::size_t ticket;
        std::uint32_t slot, bytes;
        std::uint32_t source;   // the send mover its beats come from
    };
    [[nodiscard]] std::string where() const { return "cycle::DmaPort " + name(); }
    [[nodiscard]] std::string where(Cycle now) const { return where() + " at cycle " + std::to_string(now); }
    void clear() {
        next_of_.clear();
        offset_of_.clear();
        stores_done_ = 0;
        id_ = 0;
    }

    Flow flow_;
    std::map<std::size_t, std::size_t> load_of_;   // a Load's ticket -> its place in the flow
    std::vector<StoreAt> stores_;
    Link<L3Beat>* engine_loads_ = nullptr;
    Link<L3Beat>* engine_stores_ = nullptr;
    Link<SlotCredit>* engine_credits_ = nullptr;
    Link<MeshBeat>* to_ring_ = nullptr;
    Link<MeshBeat>* ring_stores_ = nullptr;
    Link<MeshCredit>* ring_credits_ = nullptr;
    std::map<std::uint32_t, std::size_t> next_of_;      // by sender: its next Store
    std::map<std::uint32_t, std::uint32_t> offset_of_;  // by sender: the byte its next beat lands at
    std::size_t stores_done_ = 0;
    std::uint64_t id_ = 0;
};

}  // namespace sw::kpu::cycle
