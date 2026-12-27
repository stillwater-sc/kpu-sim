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
// An EventRef is node-local: a unit and its own count of its items. The run's writer (machine_dflow.hpp)
// joins it to the event with the same unit, node and count:
//   Mover      port: its L2 port (l2_port: a feed's 0..2, the drain's 3); index: its span (BlockMover::spans())
//   Streamer   index: its command (Streamer::records())
//   Combiner   index: the command whose result it writes (Combiner::Record::command)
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
    enum class Unit : std::uint8_t { None = 0, Mover = 1, Streamer = 2, Combiner = 3 };
    Unit unit = Unit::None;
    std::uint32_t port = 0;
    std::uint32_t index = 0;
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
// credit; data, the rows a Writeback reads (its slot READY with the tile it drains).
enum class Gate : std::uint8_t { Order = 0, Interval, A, B, Init, Halo, Slot, Drain, Buffer, Credit, Data };

struct Cause {
    CauseKind kind = CauseKind::Data;
    Gate gate = Gate::Data;
    EventRef by{};          // the item that opened it (Unit::None: none did)
    Picoseconds at = 0;     // when it opened, at the waiting unit: the edge of the clock its token arrived
};

}  // namespace sw::kpu::cycle
