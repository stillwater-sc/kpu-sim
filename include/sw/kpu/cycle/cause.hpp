#pragma once
// ============================================================================
// include/sw/kpu/cycle/cause.hpp
// What opened each of a work item's gates, as the component that waited records it (#1023, step 3 of
// docs/plans/station-view-and-dependency-flows.md, §3.2).
//
// A gate opens when a token arrives: a tile-ready token (the slot is READY), a slot's credit (a Release),
// a row's bytes. Each token carries a reference to the work item that produced it (an EventRef), so the
// waiting component records, while it runs, the item that opened the gate and when. Nothing is inferred
// after the run from tile identity or order: with tile reuse, double buffering or a late fill, the latest
// move of a tile is not always the one a command read, and those are the runs the record is for.
//
// An EventRef is a unit, its own count of its items, and the node it ran at. The run's writer (machine_dflow.hpp)
// joins it to the event with the same unit, node and count:
//   Mover      port: its L2 port (l2_port: a feed's 0..2, the drain's 3); index: its span (BlockMover::spans())
//   Streamer   index: its command (Streamer::records())
//   Combiner   index: the command whose result it writes (Combiner::Record::command)
//   Send       port: its side (N, E, S, W = 0..3); index: its span (SendMover::spans())     (step 3c)
//   Dma        port: its engine; index: its span (DmaEngine::spans()); node: kPeriphery    (step 3c)
// THE NODE. kHere, the default, is the waiter's own node: a unit's reference to an item of its own node. A reference
// that leaves its node (in a slot's credit, or a mesh beat to a neighbour) names its node, and a DMA engine's names
// the periphery, which is no node's.
// A token no item produced (a credit held at the start, a panel unit's row: the panel unit records no events)
// carries Unit::None, and its gate has no cause to draw.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/time.hpp>

#include <cstdint>

namespace sw::kpu::cycle {

struct EventRef {
    enum class Unit : std::uint8_t { None = 0, Mover = 1, Streamer = 2, Combiner = 3, Send = 4, Dma = 5 };
    static constexpr std::uint32_t kHere = 0xFFFFFFFFu;        // the waiter's node
    static constexpr std::uint32_t kPeriphery = 0xFFFFFFFEu;   // a DMA engine's: no node's
    Unit unit = Unit::None;
    std::uint32_t port = 0;
    std::uint32_t index = 0;
    std::uint32_t node = kHere;
    // The same reference, naming `n` as its node when it names none (it leaves its node).
    [[nodiscard]] EventRef at_node(std::uint32_t n) const {
        EventRef r = *this;
        if (r && r.node == kHere) r.node = n;
        return r;
    }
    [[nodiscard]] explicit operator bool() const { return unit != Unit::None; }
    friend bool operator==(const EventRef&, const EventRef&) = default;
};

// Credits up, data down (kpu-execution-model.md): a Data cause follows a tile downstream, from its producer to its
// consumer; a Credit cause runs from the consumer whose release freed a buffer to the producer that waited for it;
// an Order cause is a unit's own sequence (the previous item on one engine, or the Streamer's interval and drain
// rule). There is no request cause.
enum class CauseKind : std::uint8_t { Data = 0, Credit = 1, Order = 2 };

// The waiting item's gates (array_observer.hpp's AflowFire names the Streamer's): order, the previous item on the
// unit; interval and drain, the Streamer's rules; a, b, init, halo, a command's operands' tile-ready tokens; slot, its
// result slot's credit; buffer, the L1 vector buffer's room; credit, a Move's L2 slot credit or a Writeback's L3 slot
// credit; data, the rows a Writeback reads (its slot READY with the tile it drains), the L3 tile a Move or a send reads
// (its slot READY: the item that filled it), and the beats a DMA Store writes (step 3c); lane, one of a pass's held L1
// lanes: the stream command whose vector it holds (step 5). Lane is appended, so a record written before it keeps its
// gates' numbers.
enum class Gate : std::uint8_t { Order = 0, Interval, A, B, Init, Halo, Slot, Drain, Buffer, Credit, Data, Lane };

struct Cause {
    CauseKind kind = CauseKind::Data;
    Gate gate = Gate::Data;
    EventRef by{};          // the item that opened it (Unit::None: none did)
    Picoseconds at = 0;     // when it opened, at the waiting unit: the edge of the clock its token arrived
};

}  // namespace sw::kpu::cycle
