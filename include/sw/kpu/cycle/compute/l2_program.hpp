#pragma once
// ============================================================================
// include/sw/kpu/cycle/compute/l2_program.hpp
// What the BlockMover and an L2 execute (#542; docs/plans/cycle-based-kpu-prototype.md §5.1, step
// 2a), and what moves between them and the Streamer (#543, step 2b).
//
// A program is a sequence of actions on L2 slots, in the program's order:
//   Move       L3 -> L2: `rows` rows of the L2's row size, the first at `l3_address` and each next
//              `l3_pitch` bytes on (strided), into slot `slot`'s rows 0..rows-1, as tile `tile`
//   Writeback  L2 -> L3: the slot's rows, back to `l3_address`, `l3_pitch` apart
// A Move or Writeback with a DENSE layout (#548, the join) moves a tile that L3 holds densely, as
// the memory subsystem placed it: `tile_rows` x `tile_cols` elements of
// `element_bytes`, row-major from `l3_address`, padded to whole 64-byte beats. L2's data is
// pre-arranged (docs/01-architecture/memory-hierarchy-roles.md), so the BlockMover transforms the
// tile as it writes L2, never the Streamer as it reads it:
//   DenseRows     lane m is the tile's row m: tile_rows lanes of tile_cols elements
//   DenseColumns  lane j is the tile's column j (the transpose, for B): tile_cols lanes of tile_rows
//                 elements
// ONE VECTOR AN L2 ROW (docs/plans/block-algebra-programs.md step 1b, A12, A13): a Move with a `vector`
// of D elements cuts each lane into vectors of D, the vectors the Streamer's lanes take one at a time
// (D: its side's lane depth). Lane m's vector v is the slot's row v·D + m, tile-major, its first
// elements the vector's, the rest of the row zero. A lane of one vector is row m, as it always was; a
// tile of L lanes and nv vectors takes (nv − 1)·D + L rows, and the rows no lane fills (m ≥ L, before
// the last vector) are written as zeros. `vector` 0: each lane whole in one row.
// A LANE OVER CONSECUTIVE ROWS (#941, the static data path): an L2 row holds the array's side of its MAC's
// operands, so a lane of wider elements (an int8 array's int32 results) can be wider than a row. A dense Move or
// Writeback with a `span` of E elements lays lane m over the N = ceil(n / E) consecutive rows m·N .. m·N + N − 1,
// E elements a row, the last row's rest zero: a tile of L lanes takes L·N rows. The row never widens.
// A Writeback is DenseRows, a lane a row (or N rows, with a `span`): L2 row i's first tile_cols elements are the
// tile's row i in L3.
//   Feed       L2 -> L1: one Streamer command's reads of `rows` of the slot's rows, as one operand
//              (streamer.hpp); a command reads each of its two operands as a Feed of its own
//   Result     the result path's rows into the slot (#545, step 2d): `rows` rows of a Streamer
//              command's result tile, written by the Combiner (combiner.hpp)
//   Release    frees the slot: its credit returns to the slot's next producer, the BlockMover for a
//              Move into it, the Streamer for a Result
// A Feed or Result names its UNIT (docs/plans/lu-at-lca.md §3.4, step 5b): the Streamer's (the default), or the
// panel unit's, which reads a whole diagonal tile and writes getrf's or trtri's results (panel_unit.hpp). A
// panel Feed is a consumer as any Feed is; a panel Result a producer, whose slot's credit the panel unit holds.
// The BlockMover executes the Moves and Writebacks, in order, and the Streamer its commands; the L2
// executes the Releases, each bound to the PRODUCER before it into its slot (a Move or a Result),
// after every Writeback and Feed of that tile before it: the tile's CONSUMERS.
//
// A slot's credit is held by its next producer: the BlockMover's for a Move, the Streamer's for a
// Result (it spends it when the command that produces the tile starts: the RTL's ACQUIRE as the
// COMPUTE starts). At the start each slot's credit is its first producer's; a slot no producer
// names is the BlockMover's.
//
// THE SLOT PROTOCOL is #387's (timing/slot_pool.hpp): a Move's first row ACQUIREs its slot (FREE ->
// OWNED), its last SIGNALs it (READY), and a Result's rows do the same; a consumer's first read TAKEs it (READING), its last row's
// data DONE (consumers may overlap: the slot counts its readers); a Release frees it (READY -> FREE).
// A transition from the wrong state is a SlotFault.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <sw/kpu/cycle/cause.hpp>
#include <sw/kpu/timing/tile_descriptor.hpp>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::cycle {

using TileID = sw::kpu::timing::TileID;

struct L2Action {
    enum class Kind : std::uint8_t { Move, Writeback, Feed, Result, Release };
    enum class Layout : std::uint8_t { Strided, DenseRows, DenseColumns };
    enum class Unit : std::uint8_t { Streamer, Panel };
    Kind kind = Kind::Move;
    std::uint32_t slot = 0;
    TileID tile{};
    std::uint64_t l3_address = 0;   // Move: the source's first row; Writeback: the destination's
    std::uint32_t l3_pitch = 0;     // bytes from one row to the next in L3 (at least the row size)
    std::uint32_t rows = 0;         // Move, Writeback, Feed and Result
    // A Move's or Writeback's layout in L3 (Strided: `l3_pitch` apart; dense: the tile's shape).
    Layout layout = Layout::Strided;
    std::uint32_t tile_rows = 0, tile_cols = 0, element_bytes = 0;
    // A dense Move's vector: elements an L2 row, its lanes cut into vectors of this many (above). 0: a lane a row.
    std::uint32_t vector = 0;
    // A dense Move's or Writeback's lane over consecutive rows: elements an L2 row (above). 0: a lane a row.
    std::uint32_t span = 0;
    // A Writeback into an L3 tile's slot (#548, the join): the slot whose credit it waits for, when
    // the BlockMover is connected to the L3 tile's credits (block_mover.hpp). None: no L3 credit.
    std::optional<std::uint32_t> l3_slot;
    // The BlockMover port that runs a Move or a Writeback (#618, decision 5: one L2 port per
    // BlockMover; on a DMM node, feeds a, b, x and the drain). A single-tile system has one: 0.
    std::uint32_t mover = 0;
    // A Result that merges into the slot's live tile (the Combiner's merge of a partial, #618): its rows
    // are the partial plus the array's results, and the slot keeps its residency. False: an overwrite,
    // which opens the slot as a Move does.
    bool merge = false;
    // A permuted Move (LU's laswp on the feed, docs/plans/lu-at-lca.md step 4): a DenseRows Move whose lanes take
    // the tile's rows in a pivot's order. The pivot is tile_rows int32 entries, dense in L3 at `pivot_address`;
    // entry d is the row swapped with row d, applied in order d = 0, 1, ... None: the rows in order.
    std::optional<std::uint64_t> pivot_address;
    // The unit a Feed reads for, or a Result is written by: the Streamer's (and its Combiner's), or the panel
    // unit's (docs/plans/lu-at-lca.md §3.4). Only a Feed or a Result names the panel unit.
    Unit unit = Unit::Streamer;

    // The pivot's bytes in L3: tile_rows int32 entries, then zeros to whole 64-byte beats.
    [[nodiscard]] std::uint64_t pivot_bytes() const { return (std::uint64_t(tile_rows) * 4 + 63) / 64 * 64; }

    // A dense tile's bytes in L3: its elements, then zeros to whole 64-byte beats. Wide: a shape
    // whose bytes pass 32 bits is refused by its size, never wrapped (validate_l2_program).
    [[nodiscard]] std::uint64_t dense_bytes() const {
        return (std::uint64_t(tile_rows) * tile_cols * element_bytes + 63) / 64 * 64;
    }
    // A dense tile's lanes, and each lane's elements: tile_rows of tile_cols (DenseRows), tile_cols of tile_rows
    // (DenseColumns).
    [[nodiscard]] std::uint32_t lanes() const { return layout == Layout::DenseColumns ? tile_cols : tile_rows; }
    [[nodiscard]] std::uint32_t lane_elements() const { return layout == Layout::DenseColumns ? tile_rows : tile_cols; }
    // A dense lane's bytes: tile_cols elements (DenseRows) or tile_rows (DenseColumns).
    [[nodiscard]] std::uint64_t lane_bytes() const { return std::uint64_t(lane_elements()) * element_bytes; }
    // A dense lane's vectors, and the elements of an L2 row: one vector, a span's row, or the whole lane.
    [[nodiscard]] std::uint32_t vectors() const { return dense_vectors(lane_elements(), vector); }
    [[nodiscard]] std::uint32_t row_elements() const {
        if (span && span < lane_elements()) return span;
        return vector && vector < lane_elements() ? vector : lane_elements();
    }
    // A dense lane's consecutive rows: N with a span, else 1.
    [[nodiscard]] std::uint32_t lane_rows() const { return dense_vectors(lane_elements(), span); }
    // The L2 rows a dense tile takes (above): (nv − 1)·D + L cut into vectors, L·N over consecutive rows.
    [[nodiscard]] std::uint64_t dense_rows() const {
        return span ? std::uint64_t(lanes()) * lane_rows() : dense_l2_rows(lanes(), lane_elements(), vector);
    }

    // A lane of n elements cut into vectors of d (0: whole), and the rows L such lanes take, tile-major. Wide: no n
    // or d wraps either (a count past a slot's rows is refused by its size, never wrapped to a small one).
    static std::uint32_t dense_vectors(std::uint32_t n, std::uint32_t d) { return d && n > d ? (n - 1) / d + 1 : 1; }
    static std::uint64_t dense_l2_rows(std::uint32_t lanes, std::uint32_t n, std::uint32_t d) {
        const std::uint64_t nv = dense_vectors(n, d);
        return nv == 1 ? lanes : (nv - 1) * d + lanes;
    }
    // The span a lane of n elements of e bytes takes in rows of `row_bytes`: 0 when the lane fits one row, else the
    // elements a row holds. A row narrower than one element: 0 too (the row check refuses it).
    static std::uint32_t lane_span(std::uint32_t n, std::uint32_t e, std::uint32_t row_bytes) {
        return e == 0 || std::uint64_t(n) * e <= row_bytes || row_bytes < e ? 0 : row_bytes / e;
    }
    // The consecutive rows a lane of n elements of e bytes takes in rows of `row_bytes` (1 when it fits one).
    static std::uint32_t lane_rows_of(std::uint32_t n, std::uint32_t e, std::uint32_t row_bytes) {
        return dense_vectors(n, lane_span(n, e, row_bytes));
    }
};
using L2Program = std::vector<L2Action>;

namespace l2_detail {
inline L2Action action(L2Action::Kind k, std::uint32_t slot, TileID tile, std::uint64_t l3_address,
                       std::uint32_t l3_pitch, std::uint32_t rows) {
    L2Action a;
    a.kind = k;
    a.slot = slot;
    a.tile = tile;
    a.l3_address = l3_address;
    a.l3_pitch = l3_pitch;
    a.rows = rows;
    return a;
}
}  // namespace l2_detail

inline L2Action l2_move(std::uint32_t slot, TileID tile, std::uint64_t l3_address, std::uint32_t l3_pitch,
                        std::uint32_t rows) {
    return l2_detail::action(L2Action::Kind::Move, slot, tile, l3_address, l3_pitch, rows);
}
inline L2Action l2_writeback(std::uint32_t slot, TileID tile, std::uint64_t l3_address, std::uint32_t l3_pitch,
                             std::uint32_t rows) {
    return l2_detail::action(L2Action::Kind::Writeback, slot, tile, l3_address, l3_pitch, rows);
}
// A dense tile of `tile_rows` x `tile_cols` elements in L3, moved into L2 lanes: its rows, or its
// columns when `transpose` (B's lanes are its columns); with a `vector` of D, a vector an L2 row (above).
// With a `span` of E, a lane over consecutive rows, E elements a row (above).
inline L2Action l2_move_dense(std::uint32_t slot, TileID tile, std::uint64_t l3_address, std::uint32_t tile_rows,
                              std::uint32_t tile_cols, std::uint32_t element_bytes, bool transpose,
                              std::uint32_t vector = 0, std::uint32_t span = 0) {
    L2Action a = l2_detail::action(L2Action::Kind::Move, slot, tile, l3_address, 0, 0);
    a.layout = transpose ? L2Action::Layout::DenseColumns : L2Action::Layout::DenseRows;
    a.tile_rows = tile_rows;
    a.tile_cols = tile_cols;
    a.element_bytes = element_bytes;
    a.vector = vector;
    a.span = span;
    a.rows = static_cast<std::uint32_t>(a.dense_rows());   // a count past 32 bits: refused by validate_l2_program
    return a;
}
// The slot's `tile_rows` rows back to L3 as a dense tile, each row's first `tile_cols` elements; with a `span` of E,
// each tile row from its N consecutive L2 rows, E elements a row (above).
inline L2Action l2_writeback_dense(std::uint32_t slot, TileID tile, std::uint64_t l3_address, std::uint32_t tile_rows,
                                   std::uint32_t tile_cols, std::uint32_t element_bytes, std::uint32_t span = 0) {
    L2Action a = l2_detail::action(L2Action::Kind::Writeback, slot, tile, l3_address, 0, 0);
    a.layout = L2Action::Layout::DenseRows;
    a.tile_rows = tile_rows;
    a.tile_cols = tile_cols;
    a.element_bytes = element_bytes;
    a.span = span;
    a.rows = static_cast<std::uint32_t>(a.dense_rows());   // a count past 32 bits: refused by validate_l2_program
    return a;
}
// `rows`: the command's lanes of this operand (its h A rows or w B rows).
inline L2Action l2_feed(std::uint32_t slot, TileID tile, std::uint32_t rows) {
    return l2_detail::action(L2Action::Kind::Feed, slot, tile, 0, 0, rows);
}
// `rows`: the result tile's rows (the command's h).
inline L2Action l2_result(std::uint32_t slot, TileID tile, std::uint32_t rows) {
    return l2_detail::action(L2Action::Kind::Result, slot, tile, 0, 0, rows);
}
inline L2Action l2_merge(std::uint32_t slot, TileID tile, std::uint32_t rows) {
    L2Action a = l2_result(slot, tile, rows);
    a.merge = true;
    return a;
}
// The panel unit's read of a tile, and its write of a result (step 5b): `rows`, the tile's.
inline L2Action l2_panel_feed(std::uint32_t slot, TileID tile, std::uint32_t rows) {
    L2Action a = l2_feed(slot, tile, rows);
    a.unit = L2Action::Unit::Panel;
    return a;
}
inline L2Action l2_panel_result(std::uint32_t slot, TileID tile, std::uint32_t rows) {
    L2Action a = l2_result(slot, tile, rows);
    a.unit = L2Action::Unit::Panel;
    return a;
}
inline L2Action l2_release(std::uint32_t slot, TileID tile) {
    return l2_detail::action(L2Action::Kind::Release, slot, tile, 0, 0, 0);
}

inline const char* to_string(L2Action::Kind k) {
    switch (k) {
        case L2Action::Kind::Move: return "Move";
        case L2Action::Kind::Writeback: return "Writeback";
        case L2Action::Kind::Feed: return "Feed";
        case L2Action::Kind::Result: return "Result";
        case L2Action::Kind::Release: return "Release";
    }
    return "?";
}

// The program's own consistency, before anything runs: every slot exists, every transfer fits its
// slot and strides at least a row, a Move goes only into a slot its last tile was released from,
// and a Writeback, Feed or Release names the tile the slot holds (a Writeback or Feed no more rows
// than its Move wrote). Raises std::invalid_argument naming the action. (The run checks the same protocol again, state by state: a level's defect is a SlotFault.)
inline void validate_l2_program(const L2Program& p, std::uint32_t slots, std::uint32_t rows_per_slot,
                                std::uint32_t row_bytes, const std::string& who) {
    std::vector<int> held(slots, 0);           // 0 free, 1 holds a tile
    std::vector<TileID> tile(slots);
    std::vector<std::uint32_t> rows(slots, 0);   // the slot's Move's rows
    for (std::size_t i = 0; i < p.size(); ++i) {
        const L2Action& a = p[i];
        const std::string at = who + ": action " + std::to_string(i) + " (" + to_string(a.kind) + " slot " +
                               std::to_string(a.slot) + ", " + a.tile.to_string() + ")";
        if (a.slot >= slots) throw std::invalid_argument(at + ": there are " + std::to_string(slots) + " slots");
        // A pivot belongs to a Move of a dense tile's rows alone: any other action would ignore it.
        if (a.pivot_address && (a.kind != L2Action::Kind::Move || a.layout != L2Action::Layout::DenseRows))
            throw std::invalid_argument(at + ": only a Move of the tile's rows takes them in a pivot's order");
        if (a.unit == L2Action::Unit::Panel && a.kind != L2Action::Kind::Feed && a.kind != L2Action::Kind::Result)
            throw std::invalid_argument(at + ": only a Feed or a Result names the panel unit");
        if (a.unit == L2Action::Unit::Panel && a.merge)
            throw std::invalid_argument(at + ": the panel unit writes a fresh result; it does not merge");
        if (a.kind == L2Action::Kind::Move || a.kind == L2Action::Kind::Writeback) {
            if (a.rows == 0 || a.rows > rows_per_slot)
                throw std::invalid_argument(at + ": " + std::to_string(a.rows) + " rows, a slot holds 1 to " +
                                            std::to_string(rows_per_slot));
            if (a.layout != L2Action::Layout::Strided) {
                const bool cols = a.layout == L2Action::Layout::DenseColumns;
                if (a.tile_rows == 0 || a.tile_cols == 0 ||
                    (a.element_bytes != 1 && a.element_bytes != 2 && a.element_bytes != 4))
                    throw std::invalid_argument(at + ": a dense tile of " + std::to_string(a.tile_rows) + " x " +
                                                std::to_string(a.tile_cols) + " elements of " +
                                                std::to_string(a.element_bytes) + " bytes");
                if (cols && a.kind == L2Action::Kind::Writeback)
                    throw std::invalid_argument(at + ": a Writeback writes its rows back as the tile's rows");
                if (a.vector && a.kind == L2Action::Kind::Writeback)
                    throw std::invalid_argument(at + ": a Writeback writes a lane a row; only a Move cuts lanes into vectors");
                if (a.vector && a.span)
                    throw std::invalid_argument(at + ": a lane cut into vectors and laid over consecutive rows: one or the other");
                // A span lays a lane wider than a row over rows of whole elements, as many as a row holds: one layout,
                // the one the Combiner writes and every reader assumes. One that fits a row is no span.
                if (a.span && (a.span != L2Action::lane_span(a.lane_elements(), a.element_bytes, row_bytes)))
                    throw std::invalid_argument(at + ": a span of " + std::to_string(a.span) + " elements of " +
                                                std::to_string(a.element_bytes) + " bytes for lanes of " +
                                                std::to_string(a.lane_elements()) + " in the L2's " +
                                                std::to_string(row_bytes) + "-byte row: a span is the row's " +
                                                std::to_string(L2Action::lane_span(a.lane_elements(), a.element_bytes, row_bytes)) +
                                                " elements (0: the lane fits a row)");
                // Lane m's vector v is row v·D + m: with two or more vectors a lane, the lanes fit below D.
                if (a.vectors() > 1 && a.lanes() > a.vector)
                    throw std::invalid_argument(at + ": " + std::to_string(a.lanes()) + " lanes of " +
                                                std::to_string(a.vectors()) + " vectors of " + std::to_string(a.vector) +
                                                ", more lanes than a vector's elements");
                if (a.rows != a.dense_rows())
                    throw std::invalid_argument(at + ": " + std::to_string(a.rows) + " L2 rows for a tile of " +
                                                std::to_string(a.tile_rows) + " x " + std::to_string(a.tile_cols) +
                                                (cols ? ", a lane a column" : ", a lane a row") +
                                                (a.vectors() > 1 ? " in vectors of " + std::to_string(a.vector) : std::string()) +
                                                (a.span ? " over " + std::to_string(a.lane_rows()) + " rows" : std::string()) +
                                                ": " + std::to_string(a.dense_rows()));
                if (std::uint64_t(a.row_elements()) * a.element_bytes > row_bytes)
                    throw std::invalid_argument(at + ": " + (a.vectors() > 1 ? "a vector of " : "a lane of ") +
                                                std::to_string(std::uint64_t(a.row_elements()) * a.element_bytes) +
                                                " bytes, past the L2's " + std::to_string(row_bytes) + "-byte row");
            } else if (a.rows > 1 && a.l3_pitch < row_bytes)
                throw std::invalid_argument(at + ": pitch " + std::to_string(a.l3_pitch) + " is under the row's " +
                                            std::to_string(row_bytes) + " bytes, so its rows overlap in L3");
        } else if ((a.kind == L2Action::Kind::Feed || a.kind == L2Action::Kind::Result) &&
                   (a.rows == 0 || a.rows > rows_per_slot)) {
            throw std::invalid_argument(at + ": " + std::to_string(a.rows) + " rows, a slot holds 1 to " +
                                        std::to_string(rows_per_slot));
        }
        switch (a.kind) {
            case L2Action::Kind::Result:
                if (a.merge) {   // into the tile the slot holds: its residency goes on
                    if (!held[a.slot] || tile[a.slot] != a.tile)
                        throw std::invalid_argument(at + ": a merge into a slot that holds " +
                                                    (held[a.slot] ? tile[a.slot].to_string() : std::string("no tile")));
                    if (a.rows != rows[a.slot])
                        throw std::invalid_argument(at + ": a merge of " + std::to_string(a.rows) + " rows into a tile of " +
                                                    std::to_string(rows[a.slot]));
                    break;
                }
                [[fallthrough]];
            case L2Action::Kind::Move:
                if (held[a.slot])
                    throw std::invalid_argument(at + ": the slot still holds " + tile[a.slot].to_string() +
                                                " (no Release before this Move)");
                held[a.slot] = 1;
                tile[a.slot] = a.tile;
                rows[a.slot] = a.rows;
                break;
            case L2Action::Kind::Writeback:
            case L2Action::Kind::Feed:
            case L2Action::Kind::Release:
                if (!held[a.slot] || tile[a.slot] != a.tile)
                    throw std::invalid_argument(at + ": the slot holds " +
                                                (held[a.slot] ? tile[a.slot].to_string() : std::string("no tile")));
                if (a.kind != L2Action::Kind::Release && a.rows > rows[a.slot])
                    throw std::invalid_argument(at + ": " + std::to_string(a.rows) + " rows, but its Move wrote " +
                                                std::to_string(rows[a.slot]));
                if (a.kind == L2Action::Kind::Release) held[a.slot] = 0;
                break;
        }
    }
}

// A producer: it fills a slot (FREE -> OWNED -> READY).
inline bool is_producer(L2Action::Kind k) { return k == L2Action::Kind::Move || k == L2Action::Kind::Result; }

// Whether slot `slot`'s credit is BlockMover port `mover`'s at the start: its first producer is a
// Move that port runs. A slot no action produces into is port 0's, as the one-mover rule had it.
inline bool mover_holds_at_start(const L2Program& p, std::uint32_t slot, std::uint32_t mover) {
    for (const L2Action& a : p)
        if (a.slot == slot && is_producer(a.kind)) return a.kind == L2Action::Kind::Move && a.mover == mover;
    return mover == 0;
}

// Whether slot `slot`'s credit is the Streamer's at the start: its first producer is its Result.
inline bool streamer_holds_at_start(const L2Program& p, std::uint32_t slot) {
    for (const L2Action& a : p)
        if (a.slot == slot && is_producer(a.kind))
            return a.kind == L2Action::Kind::Result && a.unit == L2Action::Unit::Streamer;
    return false;
}

// Whether slot `slot`'s credit is the panel unit's at the start: its first producer is a panel Result.
inline bool panel_holds_at_start(const L2Program& p, std::uint32_t slot) {
    for (const L2Action& a : p)
        if (a.slot == slot && is_producer(a.kind))
            return a.kind == L2Action::Kind::Result && a.unit == L2Action::Unit::Panel;
    return false;
}

// --- what moves between the BlockMover and the L2 (a 1 GHz to 250 MHz crossing each way) ----------

// One row into an L2 slot, from a Move.
struct L2RowWrite {
    std::uint64_t id = 0;
    std::uint32_t slot = 0;
    std::uint32_t row = 0;           // within the slot
    std::uint32_t rows = 0;          // the Move's rows: the last one SIGNALs the slot
    TileID tile{};
    std::vector<std::uint8_t> bytes; // the L2's row size
    bool merge = false;              // a merge's row: its first REACQUIREs the slot's live tile
    EventRef by{};                     // its writer (cause.hpp): the item whose last row makes the slot READY
};
// A request for one row of a slot, from a consumer (a Writeback, or one operand of a Streamer
// command): `first` and `last` are its first and last.
struct L2RowRead {
    std::uint64_t id = 0;
    std::uint32_t slot = 0;
    std::uint32_t row = 0;
    TileID tile{};
    bool first = false, last = false;
    // The residency it reads: the slot's producer it follows in the program (0 the first). With
    // BlockMover ports running at once (#618), a Writeback on one port can ask before another
    // port's Move refills the slot, perhaps with the same tile; the L2 serves it only once the slot
    // holds this residency. Absent: the tile alone binds it (one in-order reader).
    std::optional<std::uint32_t> residency;
    // The Combiner's read of a partial it is about to merge into: not one of the program's consumers.
    bool partial = false;
    EventRef by{};   // its reader (cause.hpp): the consumer whose last row's departure is DONE
};
// The row's bytes, `read_latency` L2 clocks after the read was served.
struct L2RowData {
    std::uint64_t id = 0;            // the read's
    std::uint32_t slot = 0;
    std::uint32_t row = 0;
    TileID tile{};
    std::vector<std::uint8_t> bytes;
    EventRef by{};   // the residency's writer (cause.hpp): the item that made the slot READY with the tile
};

// The tile-ready token, L2 -> Streamer: slot `slot` is READY with `tile`, its Move's last row
// written. It admits `feeds` commands' reads of this residency, the program's Feeds of it, and no
// more: the Streamer spends one per command that reads the operand, and drops the token when none is
// left, so a later residency of the same tile is admitted only by its own token (CodeRabbit, #593).
// The Streamer fires a command only when it holds a token for each of its operands.
struct SlotReady {
    std::uint64_t id = 0;
    std::uint32_t slot = 0;
    TileID tile{};
    std::uint32_t feeds = 0;
    EventRef by{};   // the writer whose last row made the slot READY (cause.hpp)
};

// --- what moves between the BlockMover and L3 -----------------------------------------------------

// A request for `bytes` of L3 at `address`, returned as beats (cycle::Beat) of the mover's bus width,
// in order, the request's `tag` on each.
struct L3RowRead {
    std::uint64_t id = 0;
    std::uint64_t address = 0;
    std::uint32_t bytes = 0;
    std::uint64_t tag = 0;
    EventRef by{};   // the Move that asks (cause.hpp): the reader its slot's credit names when it is the last
};

}  // namespace sw::kpu::cycle
