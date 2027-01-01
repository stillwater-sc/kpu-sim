#pragma once
// ============================================================================
// include/sw/kpu/program/record/dflow_mesh.hpp
// The shared tile-flow record, version 8, for a program BOUND TO A MESH (docs/plans/dflow-v7-level2.md, step
// 1): a `csp 2` program's run at a timed level (L-CA first), its transactions as events on lanes
// named by the run's structure record blocks, timed in picoseconds across the run's clocks.
//
// The bundle is a `kpu-dflow` bundle (columnar.hpp), version 8, its program of form "dcsp":
//
//   manifest.json   format "kpu-dflow", version 8, level, producer, run_id, program {form "dcsp",
//                   name, text}, layers and event_kinds (version 7's lists, verbatim), time {unit
//                   "ps", clocks [{name, period_ps}], end_ps}, operands, step_kinds, processes,
//                   lanes [{block}], structure {digest} (the run's structure record), and tables
//   tiles.bin       the tiles steps and events name: operand, ti, tj
//   steps.bin       the program's actions in L-B's executed order: kind (into step_kinds), process
//                   (into processes), node, tile, line
//   events.bin      one row per event: v6's columns (id, parent, action, src_addr, dst_addr, tile,
//                   lane, row, beat, kind, process, src, dst), with `cycle` and `end` in picoseconds
//   snapshots.bin   (with manifest `values`, §2.7) one row per recorded tile value: step (none: a final),
//                   first (a byte offset into elements.bin), tile, height, width, role (0: actual), and
//                   where the step left it: layer, node, slot
//   elements.bin    the snapshots' elements, column b (u8): each in its operand's number system,
//                   little-endian, back to back
//   causes.bin      (version 8) one row per cause, an edge from the event that opened a gate to the event that
//                   waited at it (docs/plans/station-view-and-dependency-flows.md §3.2): from, to (event ids),
//                   kind (into the manifest's cause_kinds), gate (into its gates), last (1: it opened in the clock
//                   `to` started, so it held `to` until then), at (picoseconds: when it opened). The manifest's
//                   `causes` says whether the level records them: L-CA does (cycle/cause.hpp), L-B and L-T1 do not,
//                   and their table is empty.
//   residencies.bin (version 8, #1023 step 4b; present when the manifest's `residencies` is true) one row per tile an
//                   L3 or L2 slot held, as the slot pool kept it (cycle/residency.hpp): lane (the pool's block, into
//                   the lanes), slot, tile (none: a tile the record does not name), layer (l3 or l2), arrive, ready,
//                   release (picoseconds: the edge of the clock the pool accepted it, made it READY and freed it;
//                   ready and release none when it never was, or was held to the end of the run), writer and reader
//                   (event ids: the event whose write made it READY, the consumer whose release freed it; none when no
//                   event did). The residencies live at t are the pool's occupancy at t, the count xue/ records.
//
// VERSION 8 (#1023, step 3b) only adds the causes: a version 7 record is still read, with none, and causes false.
// Step 4b adds the residencies to version 8, unreleased: a record without the `residencies` key has none.
//
// Version 7 only adds to version 6 (dflow-v7-level2.md §2): a flat-machine program's record is written and read as
// before (domain_flow_record.hpp), and its lists are version 7's prefixes.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sw::kpu::program::record {

inline constexpr std::uint32_t kDflowMeshVersion = 8;

// Version 8's causes (cycle/cause.hpp's CauseKind and Gate, in their order): credits up, data down, and a unit's own
// order. A reader takes them from the record's own manifest.
inline const std::vector<std::string>& dflow8_cause_kinds() {
    static const std::vector<std::string> v = {"data", "credit", "order"};
    return v;
}
inline const std::vector<std::string>& dflow8_gates() {
    static const std::vector<std::string> v = {"order", "interval", "a",      "b",      "init", "halo",
                                               "slot",  "drain",    "buffer", "credit", "data", "lane"};
    return v;
}
// The gate lists a version 8 record may carry: this one, or the one before `lane` was appended (#1023 step 5), which
// numbers the gates it has as this one does.
inline bool dflow8_gates_known(const std::vector<std::string>& g) {
    const auto& v = dflow8_gates();
    return g == v || (g.size() == v.size() - 1 && std::equal(g.begin(), g.end(), v.begin()));
}

// Version 7's lists: version 6's, with the vector buffer's layer and five kinds appended (§2.2, §2.3).
inline const std::vector<std::string>& dflow7_layers() {
    static const std::vector<std::string> v = {"dram", "l3", "l2", "acc", "l1", "vec"};
    return v;
}
inline const std::vector<std::string>& dflow7_event_kinds() {
    static const std::vector<std::string> v = {"DMA",    "BLOCK_MOVE", "STREAM",  "COMPUTE", "DRAIN",
                                               "CREDIT", "TOKEN",      "BM_ROW",  "STR_ROW", "DRAIN_ROW",
                                               "MESH",   "VECTOR",     "COMBINE", "DMA_ROW", "INDEX"};
    return v;
}
// The Combiner's process "cmb", and the steps "stream" and "collect" (#962), are appended to the lists below: a record
// carries its own lists, so a reader takes one written before them (dflow7_processes_before_l1 and
// dflow7_step_kinds_before_l1) as well as one written since.
inline const std::vector<std::string>& dflow7_processes() {
    static const std::vector<std::string> v = {"dma", "bm", "str", "cf", "cmb"};
    return v;
}
inline const std::vector<std::string>& dflow7_processes_before_l1() {
    static const std::vector<std::string> v = {"dma", "bm", "str", "cf"};
    return v;
}
// A mesh program's action kinds, the steps' (distributed.hpp's MeshAction::Kind, in its order).
inline const std::vector<std::string>& dflow7_step_kinds() {
    static const std::vector<std::string> v = {"load", "push", "feed", "drain", "store", "call", "stream", "collect"};
    return v;
}
inline const std::vector<std::string>& dflow7_step_kinds_before_l1() {
    static const std::vector<std::string> v = {"load", "push", "feed", "drain", "store", "call"};
    return v;
}

struct DflowMeshRecord {
    static constexpr std::uint8_t kNone8 = 0xFF;
    static constexpr std::uint32_t kNone32 = 0xFFFFFFFFu;
    static constexpr std::uint64_t kNone64 = ~std::uint64_t{0};

    struct Clock {
        std::string name;
        double period_ps = 0;
    };
    struct Operand {
        std::string name, type, io;
        std::uint32_t rows = 0, cols = 0, tile_rows = 0, tile_cols = 0;
    };
    struct Tile {
        std::uint32_t operand = 0, ti = 0, tj = 0;
    };
    struct Step {
        std::uint8_t kind = 0, process = 0;   // into dflow7_step_kinds(), dflow7_processes()
        std::uint32_t node = 0, tile = kNone32, line = 0;
    };
    struct Lane {
        std::string block;                    // the structure record's block id
    };
    struct Event {
        std::uint64_t parent = kNone64, action = kNone64, src_addr = kNone64, dst_addr = kNone64;
        std::uint32_t tile = kNone32, lane = 0, row = kNone32, beat = kNone32;
        std::uint8_t kind = 0, process = kNone8, src = kNone8, dst = kNone8;
        std::uint64_t cycle = 0, end = 0;     // picoseconds: [cycle, end]
    };
    // An edge from the event that opened a gate to the event that waited at it (causes.bin, version 8).
    struct Cause {
        std::uint64_t from = 0, to = 0;   // event ids
        std::uint8_t kind = 0, gate = 0;  // into dflow8_cause_kinds(), dflow8_gates()
        std::uint8_t last = 0;            // 1: it opened in the clock `to` started
        std::uint64_t at = 0;             // picoseconds: when it opened, at the waiting unit
    };
    // A tile an L3 or L2 slot held, from its arrival to its release (residencies.bin, version 8, #1023 step 4b).
    struct Residency {
        std::uint32_t lane = 0, slot = 0, tile = kNone32;   // its pool's block (a lane), its slot, the tile
        std::uint8_t layer = kNone8;                        // into dflow7_layers(): l3 or l2
        std::uint64_t arrive = 0, ready = kNone64, release = kNone64;   // picoseconds
        std::uint64_t writer = kNone64, reader = kNone64;               // event ids
    };
    // A tile's value where a step left it (§2.7): `step` none for a final (in DRAM at the end). `layer`
    // into dflow7_layers(), `node` and `slot` its place (none for DRAM). In memory each element is a
    // 32-bit word (numeric.hpp): fp32's float, another system's bit pattern zero-extended, as a TileProgram
    // holds it; the bundle stores its operand's width of it (dflow_element_bytes), little-endian, as
    // version 6 does.
    struct Snapshot {
        std::uint64_t step = kNone64;
        std::uint64_t first = 0;              // its first element in `elements` (in memory, not bytes)
        std::uint32_t tile = 0, rows = 0, cols = 0;
        std::uint8_t layer = kNone8;
        std::uint32_t node = kNone32, slot = kNone32;
    };

    std::string level = "L-CA", producer, run_id;
    std::string program_name, program_text;   // the dcsp program
    std::vector<Clock> clocks;
    std::uint64_t end_ps = 0;
    std::vector<Operand> operands;
    std::vector<Tile> tiles;
    std::vector<Step> steps;
    std::vector<Lane> lanes;
    std::string structure_digest;             // the run's structure record (empty: none named)
    std::vector<Event> events;
    // Tile values (§2.7): L-B writes them; a level that records none leaves `values` false.
    bool values = false;
    std::vector<Snapshot> snapshots;
    std::vector<float> elements;
    std::optional<std::uint64_t> values_cut_at;   // the first step whose snapshot the byte cap refused
    // What opened each gate (version 8): a level that records them sets `causes_recorded` (L-CA); L-B and L-T1 leave
    // it false, and `causes` empty, so an empty table never reads as "nothing waited".
    bool causes_recorded = false;
    std::vector<Cause> causes;
    // Each slot residency (version 8, #1023 step 4b): a level that records them sets `residencies_recorded` (L-CA).
    bool residencies_recorded = false;
    std::vector<Residency> residencies;
    // The program's preloads (#1057): each tile the harness placed in an L3 slot before the run, which no event
    // delivered. The manifest's optional `preloads`, written only when there are any, so a record without them reads
    // as one that has none. A chain whose data starts at a preloaded tile's L3 slot is complete there.
    struct Preload {
        std::uint32_t tile = 0, node = 0, slot = 0, reads = 0;
    };
    std::vector<Preload> preloads;
    // The version the bundle was read at (a reader's; a writer writes kDflowMeshVersion).
    std::uint32_t version = kDflowMeshVersion;
    // How many processes and step kinds the record's own lists name: read_dflow_mesh's, from its manifest, so a record
    // written before #962 (four processes, six step kinds) is checked against its own lists (CodeRabbit, local review
    // of 4c). Unset: the current lists, as a writer writes them.
    std::optional<std::size_t> declared_processes, declared_step_kinds;
};

// Write `rec` to `dir`, creating it; read one back. Throws RecordError on a malformed record or bundle.
void write_dflow_mesh(const DflowMeshRecord& rec, const std::string& dir);
DflowMeshRecord read_dflow_mesh(const std::string& dir);

}  // namespace sw::kpu::program::record
