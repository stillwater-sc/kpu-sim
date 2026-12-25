#pragma once
// ============================================================================
// include/sw/kpu/cycle/compute/array_observer.hpp
// What the PE array and the Streamer tell an observer of their state, as it happens (#836, the PE-array dataflow
// view; docs/plans/pe-array-dataflow-view.md §3.4): the AflowRecorder (record/aflow_recorder.hpp) is the one
// observer. Each component holds one optional pointer, null by default; a null observer costs one test a clock.
//
// The calls name the machine's own state, never a formula:
//   - the PE array reports each occupied register a clock, as the PEs compute on it in that clock (so an A entry
//     at PE(i, j) in clock t is a MAC at t: the same clock PEArray::macs() logs), and each element that crosses
//     its edges, as it pops or pushes it;
//   - the Streamer reports each L2 row's transaction where it does each step: its read, its return from L2, and
//     its write, whole, into its L1 stream buffer (or onto the init links, or into the L1 vector buffer); each
//     element a stream buffer streams; and the buffers' state at the end of each clock.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/time.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace sw::kpu::cycle {

class L1LaneBuffers;

// The storage locations of a PE, as the view names them (§3.1).
enum class AflowLoc : std::uint8_t {
    A = 0,        // the token consolidator's A slot (PE::a)
    B = 1,        // its B slot (PE::b)
    CIn = 2,      // its C-in slot: an init latched, waiting for its reduction's first product (PE::pending)
    Init = 3,     // the init register: an init climbing north through the PE (PE::init)
    Acc = 4,      // the accumulator, live from a reduction's first product through its last (derived, §3.1)
    North = 5,    // the north register: a result passing north (PE::c_up)
};

// An entry's flags.
namespace aflow_flag {
inline constexpr std::uint8_t first = 1u << 0;
inline constexpr std::uint8_t last = 1u << 1;
inline constexpr std::uint8_t init = 1u << 2;
inline constexpr std::uint8_t negate = 1u << 3;
inline constexpr std::uint8_t padded = 1u << 4;
// On an accumulator entry, bits 5-6: the PE's ALU class in the clock (#547): 0 useful, 1 padded, 2 draining,
// 3 waiting. An accumulator entry is live only while a reduction is open, so only 0 and 1 occur today, and
// the view takes draining and waiting from the cell's other entries.
inline constexpr unsigned alu_shift = 5;
}  // namespace aflow_flag

// One occupied location of one PE in one clock.
struct AflowPeEntry {
    std::uint16_t row = 0, col = 0;
    AflowLoc loc = AflowLoc::A;
    std::uint8_t flags = 0;
    std::uint16_t command = 0, k = 0;
    std::uint16_t origin_row = 0;   // a result's PE row (North), an init's target row (Init, CIn); else 0
    // The location's value (format version 2, the value view): A and B, the element's bits as its row holds them
    // (element_bytes wide, in the array's element format); C-in, Init and North, the accumulator word; the
    // accumulator, its word after this clock's product, or the partial sum it holds between products.
    std::uint32_t value = 0;
};

// The array's edges.
// The array's edges. EastOut (#1001): a pass's element leaving its row's east edge, into the east receiver.
enum class AflowEdge : std::uint8_t { West = 0, NorthIn = 1, SouthIn = 2, NorthOut = 3, EastOut = 4 };

// The sides of an L2 row's transaction: A or B into the stream buffers, an init row onto the south links, a
// vector command's row into the L1 vector buffer.
enum class AflowSide : std::uint8_t { A = 'A', B = 'B', Init = 'I', Vector = 'V' };

class ArrayObserver {
public:
    virtual ~ArrayObserver() = default;
    // The array's occupied registers in clock `now`, row-major, in AflowLoc order within a PE.
    virtual void on_pes(Cycle now, const std::vector<AflowPeEntry>& occupied) = 0;
    // An element crossing an edge in clock `now`: `index` is the row (West) or column; `k_or_row` the element's
    // k (West, NorthIn) or the PE row it is for (SouthIn) or came from (NorthOut); `value` its bits: an element's as
    // its row holds them (West, NorthIn), the accumulator word (SouthIn, NorthOut).
    virtual void on_edge(Cycle now, AflowEdge edge, std::uint32_t index, std::uint32_t command, std::uint32_t k_or_row,
                         std::uint8_t flags, std::uint32_t value) = 0;
    // The array could not take clock `now`'s frame for the observer (out of memory): the observer stops, and says why.
    // The run goes on.
    virtual void on_lost(Cycle now) = 0;
};

// A command's firing (#879, the array schedule view), as the Streamer decides it: the clock it fired, and the first
// clock each of its gates held. A command fires in the first clock all its gates hold, so `fired` is the latest of
// them, and the gates at `fired` are what it waited on (aflow_check.py A13). Each gate is the Streamer's own state:
//   order     the clock after the previous command fired: the queue is in order, one command a clock (0: the first);
//   interval  the previous command's interval passed: its fire clock + lead + I (the L1 credit), 0 for the first;
//   a, b, init, halo   the clock its operand's tile-ready token arrived from the L2 (the tile was in L2);
//   slot      the clock its result slot's credit came back (a Release), or a merge's partial was staged;
//   drain     the clock from which the drain rule let a reduction-ending command go: no reduction still draining
//             ends an even gap of 2..2h - 2 before it (streamer.hpp, #890);
//   buffer    the first clock, while it was the head, the L1 vector buffer had room for all its rows.
// kAflowGateNone: the gate is not the command's (no B, no result, not reduction-ending, not a vector command).
inline constexpr Cycle kAflowGateNone = ~Cycle{0};
struct AflowFire {
    std::uint32_t command = 0;
    Cycle fired = 0;
    Cycle order = 0, interval = 0;
    Cycle a = kAflowGateNone, b = kAflowGateNone, init = kAflowGateNone, halo = kAflowGateNone;
    Cycle slot = kAflowGateNone, drain = kAflowGateNone, buffer = kAflowGateNone;
    bool merge = false;   // the slot gate is a merge's staged partial, not a credit
};

class StreamerObserver {
public:
    virtual ~StreamerObserver() = default;
    // Command `f.command` fired in clock `f.fired`, the clock it read nothing yet: its first row is read at f.fired + 1.
    virtual void on_fire(const AflowFire& f) = 0;
    // Row `row` (the Streamer's count of its rows, from 0) read from L2 slot `slot`, row `l2_row`, in clock `now`.
    // A copy (a repeated init row's lane after the first) reads nothing: it loads the row its lane 0 read.
    // `buffer`: a Vector row's lane of the L1 vector buffer (0 A, 1 B, 2 C); 0 for the others.
    virtual void on_read(Cycle now, std::uint32_t row, AflowSide side, std::uint32_t lane, std::uint32_t buffer,
                         std::uint32_t command, std::uint32_t slot, std::uint32_t l2_row, bool copy) = 0;
    virtual void on_return(Cycle now, std::uint32_t row) = 0;
    // Written whole: `elements` into the lane's stream buffer (A, B: one vector, at most the lane's depth), words onto the init links, or the row's
    // bytes into the vector buffer. `seamless`: in the clock its lane's previous row's last element left.
    // `bytes` and `word_bytes`: the row as it was written, little-endian words of `word_bytes` each: an A or B row's
    // elements (element_bytes wide) or an init row's 4-byte accumulator words. A vector row's are empty: its bytes
    // are the Combiner's. The observer decodes them, so the Streamer allocates nothing for it.
    virtual void on_write(Cycle now, std::uint32_t row, std::uint32_t elements, bool seamless,
                          std::span<const std::uint8_t> bytes, std::uint32_t word_bytes) = 0;
    // Stream buffer `lane` of side A or B streamed element `k` of the row written into it (its place in the vector,
    // not in the command's stream) in clock `now`; `emptied`: it was the row's last.
    virtual void on_stream(Cycle now, AflowSide side, std::uint32_t lane, std::uint32_t k, bool emptied) = 0;
    // The stream buffers at the end of clock `now`, after its loads and the credits' return.
    virtual void on_lanes(Cycle now, const L1LaneBuffers& a, const L1LaneBuffers& b) = 0;
};

// The receiving L1 stream buffer, the Combiner's north side (#891 step 5; docs/plans/result-path.md §3.5), as it
// steers and writes: each result word into its column's phase FIFO, each array row into the L2's crossing, and the
// FIFOs' occupancy at the end of each clock. The tile and row a word is given are the receiver's own count (its
// shadow command and row are only checked), so the record shows what the receiver did, not what the wire said.
class CombinerObserver {
public:
    virtual ~CombinerObserver() = default;
    // A result word into column `col`'s phase-`phase` FIFO in clock `now`: row `row` of command `command`'s tile.
    // `padded`: a column past the tile's, counted by the column and dropped, never held.
    virtual void on_word_in(Cycle now, std::uint32_t col, std::uint32_t phase, std::uint32_t command, std::uint32_t row,
                            bool padded) = 0;
    // Row `row` of command `command`'s array tile, from the phase-`phase` FIFOs, written into the L2's crossing for
    // slot `slot` in clock `now` (a merge: added to its partial first).
    virtual void on_row_written(Cycle now, std::uint32_t command, std::uint32_t row, std::uint32_t phase,
                                std::uint32_t slot, bool merge) = 0;
    // The phase FIFOs at the end of clock `now`: `occupancy[2 j + p]`, the words column j's phase-p FIFO holds.
    virtual void on_fifos(Cycle now, std::span<const std::uint16_t> occupancy) = 0;
    // The east receiving buffer (#1001): element `k` of command `command`, a pass, into the receiver's row `lane` in
    // clock `now`, as it leaves the array's east edge.
    virtual void on_east_in(Cycle now, std::uint32_t lane, std::uint32_t command, std::uint32_t k) = 0;
    // Row `row` of command `command`'s pass tile, the east receiver's row `lane`, written into the L2's crossing for
    // slot `slot` in clock `now`.
    virtual void on_east_written(Cycle now, std::uint32_t command, std::uint32_t row, std::uint32_t lane,
                                 std::uint32_t slot) = 0;
};

}  // namespace sw::kpu::cycle
