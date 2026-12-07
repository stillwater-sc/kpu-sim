// ============================================================================
// include/sw/kpu/program/record/domain_flow_record.hpp
// The domain-flow record (.dflow): a CSP program's L-B run as a sequence of CSP state transitions
// (docs/plans/domain-flow-debugger.md §3.4, step 2; #363). One step is one action; the frame is
// domains (residencies) in channels, at their L3 addresses; the program position is the walker's.
//
// A .dflow bundle is a directory in the shared columnar container (record/columnar.hpp):
//
//   manifest.json   format "kpu-dflow", version, level "L-B", run_id, the program (name, text),
//                   machine {l3, banks, place}, channels (capacity, or null: unbounded at L-B),
//                   processes, kinds, operands, loop variables, totals {actions, loads, stores},
//                   the step limit and whether it cut steps.bin, the refusal (if L-B refused the
//                   program), what L-B does not model, and tables{name: {file, rows, columns}}
//   steps.bin       one row per recorded action, in program order (cut at the step limit)
//   tiles.bin       the tiles steps and residencies name (operand, ti, tj), interned
//   residency.bin   one row per L3 residency, for the WHOLE run: tile, address, open, close
//   where.bin       the program positions steps name: line and a range of loops.bin, interned
//   loops.bin       one row per (loop, iteration) a position names: variable, value, bound, line
//   iteration.bin   one row per loop iteration at every depth, for the WHOLE run (and depth 0, the
//                   program): its first and last action, its loads, stores and peak occupancy
//   snapshots.bin   (version 2) one row per recorded tile value: the action after which it was
//                   taken (kNone64: the run's final value), the tile, the channel that holds it,
//                   its shape (height x width), and where its elements start in elements.bin
//   elements.bin    (version 2) the snapshots' elements, float32, row-major, back to back
//   lt1_legs.bin    (version 3) the L-T1 overlay: one row per leg of an action as L-T1 timed it
//                   -- the action (the join key), its kind, process, lane, start and finish in
//                   cycles, the leg (a Store has two), and a Load's slot wait. Empty without one.
//   lt1_tiles.bin   (version 3) every final tile's proximity to L-B under L-T1 (tile_check):
//                   max |a - o|, max relative error, and whether it is within the bound
//   lt1_chains.bin  (version 4) the fabric pipeline: one row per accumulator's gemm chain L-T1
//                   timed as a systolic stream (docs/plans/l2-reuse-and-fabric-pipeline-view.md):
//                   its tile, compute tile, the PEs its C tile occupies, its first, last and Drain
//                   actions, and in0, front, in1, last, out1, link_delay in cycles. Empty when the
//                   deployment declares no fabric (manifest lt1.fabric is then null).
//   lt1_calls.bin   (version 4) each stream call: its action, its chain, and its place in it
//   l2_staging.bin  (version 5) L2 staging (docs/plans/l2-reuse-and-fabric-pipeline-view.md
//                   step 3): one row per staged copy -- its tile, compute tile and L2 slot, the
//                   Move that staged it and the L2Release that freed it, its L3 residency, and
//                   its Feeds (the reuse count). Steps carry the L2 address they write, read or
//                   free (l2_cf, l2_slot; flag kHasL2), the staging (staging), and kStages on a
//                   staging Move. The manifest's machine.l2 is the program's `l2 = N` (0: none).
//                   Optional columns (#455): l2_staging.partial and .merges, an L2 accumulator's
//                   partial (opened by its overwrite Drain, merged into, never fed), and
//                   steps.merge, each Drain's merge (0 none, 1 overwrite, 2 accumulate). A record
//                   without them reads as no partials (read_col_or). And (#456) steps.stages, a
//                   bit per csp::VeOp the action's stages apply, and steps.init_tile, the init
//                   stage's tile (none: kNone32). And (#395) steps.dataflow, a Call's or its
//                   Drain's dataflow as the program states it (0 default: the deployment's).
//                   And (csp 1.1, docs/plans/slot-credits-at-lca.md) every L2 copy is a staging:
//                   an unstaged operand's one-Feed copy (Move, Feed, L2Release), and a result's
//                   slot, a partial with one merge (its Drain an overwrite). A step of such a
//                   copy carries flag kCopy (128), which tells it from a staging the program states.
//   (version 6)     the record kpu-sim and the KPU RTL share (docs/plans/shared-tile-flow-record.md,
//                   #386). The manifest names the level and the producer, time (null at L-B), every
//                   layer's geometry (L-B models DRAM and L3; L2's banks and rows, the accumulator and
//                   L1 are declared not modelled), each operand's element type (its number system:
//                   fp32, int8, int32; #394 step 3) and domain (dense at L-B), and the result (no
//                   cycles at L-B; values unchecked). elements.bin becomes a byte payload (column b,
//                   u8): each element at its operand's width, little-endian (int8 one byte, int32 and
//                   fp32 four); a snapshot's first is a byte offset, and its role says actual or
//                   expected (L-B: actual). events.bin holds the events a timed level emits; L-B writes
//                   it empty, with no time column. In memory the record keeps 32-bit words
//                   (numeric.hpp) and element offsets.
//
// THE L-T1 OVERLAY (§3.7, step 5). L-B has no time; the overlay is a second run, L-T1's, of the same
// program, joined on the action index. Its cycles are UNCALIBRATED, as L-T1 always says, and only
// its two tables carry time. Its values are checked per tile against L-B's, the oracle.
//
// VALUES (§3.6, step 4). At L-B the values are the oracle's. A run records the FINAL value of every
// operand's every tile (from L-B's result), and, for the tiles selected (kpu-run --dflow-values),
// the tile's value in the channel each action leaves it in: Load (L3), Move (L2), Feed and Call
// (the fabric; a Call's is the accumulator so far), Drain (L2), Writeback (L3), Store (DRAM) and
// Inherit (L3). A byte cap bounds them: finals first; snapshots stop at the cap, and the manifest
// says where. The elements are in each operand's number system, as the operands carry them; the cap
// counts payload bytes, so an int8 tile costs a quarter of an fp32 one.
//
// There is no time column: L-B has no time (§3.7). Indices that name nothing are kNone8/32/64.
// The record is written by the run that is the oracle (driver::csp_reference, through its
// observer), never by a separate walk of the program (§6 invariant 1).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#pragma once

#include <sw/kpu/program/csp/vocabulary.hpp>             // Chan, kChannels
#include <sw/kpu/program/record/tile_flow_record.hpp>   // RecordError
#include <sw/kpu/program/tile_check.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::program::record {

// Version 2: tile values (snapshots, elements). A version-1 bundle has none and is still read.
// Version 3: the L-T1 overlay (lt1_legs, lt1_tiles). Version 4: the fabric pipeline (lt1_chains,
// lt1_calls, manifest lt1.fabric and lt1.one_leg). Version 5: L2 staging (l2_staging, the steps'
// l2_cf, l2_slot and staging, machine.l2). Version 6: the shared record (level, producer, time,
// geometry, element types, domains, the byte payload, events, result). Versions 1 to 5 are still read;
// a version-6 bundle is read when it holds what L-B writes (dense operands, actual values, each
// operand in a number system both the format and the registry name: fp32, int8, int32).
inline constexpr std::uint32_t kDflowVersion = 6;

// An operand's element in the byte payload (#394 step 3; shared-tile-flow-record.md §7.1): its
// bytes per element, little-endian. The name must be one the format defines AND one the numeric
// registry computes in, since the record's elements are that system's words. Throws RecordError
// otherwise.
inline std::uint32_t dflow_element_bytes(const std::string& element) {
    static const char* const kFormat[] = {"int8", "int32", "fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2"};
    const bool in_format = std::any_of(std::begin(kFormat), std::end(kFormat),
                                       [&](const char* e) { return element == e; });
    const numeric::NumberSystem* ns = numeric::find(element);
    if (!in_format || !ns || ns->bits % 8 != 0)
        throw RecordError("record: " + element + " is not a .dflow element this build carries (" + numeric::names() +
                          " in the registry; the format's int8, int32, fp32, fp16, bf16, fp8_e4m3, fp8_e5m2)");
    return ns->bits / 8;
}
inline constexpr std::uint8_t kNone8 = 0xFF;
inline constexpr std::uint32_t kNone32 = 0xFFFFFFFFu;
inline constexpr std::uint64_t kNone64 = ~std::uint64_t{0};

struct DomainFlowRecord {
    // Step flags.
    static constexpr std::uint8_t kOpens = 1, kCloses = 2, kRetains = 4, kHasPlace = 8, kPinned = 16, kHasL2 = 32,
                                  kStages = 64,
                                  kCopy = 128;  // a copy the walker places in L2 (slot-credits-at-lca.md)
    // Residency flags.
    static constexpr std::uint8_t kLoaded = 1, kInherited = 2, kRetained = 4, kResPinned = 8;

    struct Operand {
        std::string name;
        std::uint64_t rows = 0, cols = 0, tile_rows = 0, tile_cols = 0;
        std::string element = numeric::kFp32;       // its number system (§7.1); the payload's width
    };
    struct Tile { std::uint32_t operand = 0, ti = 0, tj = 0; };
    struct Step {
        std::uint64_t action = 0;
        std::uint8_t kind = 0;
        std::uint8_t process = kNone8;              // csp::ProcessKind; none for the credit actions
        std::uint8_t from = kNone8, to = kNone8;    // csp::Chan; none unless the action moves a tile
        std::uint32_t tile = 0;                     // index into tiles
        std::uint64_t residency = kNone64;
        std::uint8_t flags = 0;
        std::uint64_t where = 0;                    // index into wheres
        std::array<std::uint32_t, csp::kChannels> held{};   // tiles each channel holds AFTER the action
        std::uint32_t l3_tile = kNone32, slot = kNone32, bank = kNone32;   // valid when kHasPlace
        std::uint32_t l2_cf = kNone32, l2_slot = kNone32;                 // valid when kHasL2
        std::uint64_t staging = kNone64;                                    // index into stagings
        std::uint8_t merge = 0;     // a Drain's merge into an L2 accumulator (csp::Merge: 0 none, 1 overwrite, 2 accumulate)
        // The vector stages the action applies as it moves its tile (csp::Action::context; #456): bit
        // (1 << csp::VeOp) per op, so init, add, scale, relu, ... on a Drain into an L2 accumulator
        // are the Combiner's. The language fixes their order (init or add, scale, then relu).
        std::uint16_t stages = 0;
        std::uint32_t init_tile = kNone32;          // the init stage's tile (index into tiles), if any
        std::uint8_t dataflow = 0;  // a Call's or its Drain's dataflow (csp::Dataflow: 0 default, 1 os, 2 ws, 3 is; #395)
    };
    struct Staging {
        std::uint32_t tile = 0, cf = 0, slot = 0;
        std::uint64_t open = 0;                     // the staging Move
        std::uint64_t close = kNone64;              // its L2Release
        std::uint64_t residency = kNone64;          // the L3 residency it copies
        std::uint64_t feeds = 0;                    // Feeds of the copy: its reuse count
        // An L2 accumulator's partial (#429; #455), not a staged copy: its overwrite Drain opens it,
        // the Combiner merges every Drain into it (merges, the first included), its Writeback reads
        // it and its L2Release frees it. Never fed.
        std::uint8_t partial = 0;
        std::uint64_t merges = 0;
    };
    struct Residency {
        std::uint32_t tile = 0;
        std::uint8_t chan = static_cast<std::uint8_t>(csp::Chan::L3);
        std::uint64_t open = 0;
        std::uint64_t close = kNone64;              // its Release, or its Retain (kRetained)
        std::uint32_t l3_tile = 0, slot = 0, bank = 0;
        std::uint8_t flags = 0;
    };
    struct Where { std::uint32_t line = 0, loop_first = 0; std::uint16_t loop_count = 0; };
    struct Loop { std::uint32_t var = 0; std::int64_t value = 0, hi = 0; std::uint32_t line = 0; };
    struct Iteration {
        std::uint16_t depth = 0;                    // 0: the whole program
        std::uint32_t line = 0;                     // the loop's `for` line (0 at depth 0)
        std::int64_t value = 0;                     // the loop's index in this iteration
        std::uint64_t first = 0, last = 0;          // its first and last action
        std::uint64_t actions = 0, loads = 0, stores = 0;
        std::array<std::uint32_t, csp::kChannels> peak{};
    };
    struct Refusal { std::uint64_t action = 0; std::string what; };
    struct Snapshot {
        std::uint64_t step = kNone64;               // the action after which it was taken; none: final
        std::uint64_t first = 0;                    // its first element in `elements` (in memory, not bytes)
        std::uint32_t tile = 0, rows = 0, cols = 0;
        std::uint8_t chan = static_cast<std::uint8_t>(csp::Chan::Dram);
    };

    std::string program_name, program_text, run_id;
    std::uint32_t l3 = 0, banks = 1;
    std::uint32_t l2 = 0;                           // the program's `l2 = N`: staging slots per compute tile
    std::vector<Staging> stagings;
    std::string place = "fifo";
    std::vector<Operand> operands;
    std::vector<std::string> vars;                  // loop variables, by index
    std::vector<Tile> tiles;
    std::vector<Step> steps;
    std::vector<Residency> residencies;
    std::vector<Where> wheres;
    std::vector<Loop> loops;
    std::vector<Iteration> iterations;
    std::uint64_t actions = 0, loads = 0, stores = 0;
    std::uint64_t step_limit = 0;                   // 0: none
    bool cut = false;                               // steps.bin holds fewer than `actions` rows
    std::optional<Refusal> refusal;
    // Values (version 2).
    std::vector<Snapshot> snapshots;
    // In memory each element is a 32-bit word (numeric.hpp): fp32's float, another system's bit
    // pattern zero-extended. The bundle stores each at its operand's width (dflow_element_bytes).
    std::vector<float> elements;
    std::string values_selected;                    // "" (none), "all", or the selection as given
    std::uint64_t values_cap = 0;                   // bytes
    std::optional<std::uint64_t> values_cut_at;     // the first action whose snapshot the cap refused
    std::string finals_note;                        // empty: finals recorded; else why not
    // The L-T1 overlay (version 3); `lt1` is false when the run had none.
    struct Leg {
        std::uint64_t action = 0;
        std::uint64_t start = 0, finish = 0, slot_wait = 0;     // cycles, L-T1's, uncalibrated
        std::uint32_t lane = 0;
        std::uint8_t kind = 0, proc = kNone8, leg = 0;          // proc: none for a credit action
    };
    struct Proximity { std::uint32_t tile = 0; double max_abs = 0.0, max_rel = 0.0; bool pass = true; };
    bool lt1 = false;
    std::string lt1_run_id;
    std::uint64_t lt1_makespan = 0, lt1_slot_bound = 0, lt1_slot_wait_cycles = 0;
    std::vector<std::pair<std::string, std::uint32_t>> lt1_lanes;   // process -> lanes
    double lt1_atol = 0.0, lt1_rtol = 0.0;
    bool lt1_pass = true;
    std::vector<Leg> legs;
    std::vector<Proximity> proximity;
    // The fabric pipeline (version 4): present when the deployment gives the PE array.
    struct Chain {
        std::uint32_t tile = 0, lane = 0, rows = 0, cols = 0, calls = 0;
        std::uint64_t first_action = 0, last_action = 0, drain_action = kNone64;   // none: no Drain recorded
        std::uint64_t in0 = 0, front = 0, in1 = 0, last = kNone64, out1 = kNone64, link_delay = 0;   // none: calls not over
        // #395: its dataflow (1 os, 2 ws, 3 is) and, for ws and is, PRELOAD's R clocks and S rows
        // streamed. Optional columns: absent = os.
        std::uint8_t dataflow = 1;
        std::uint32_t preload = 0, streamed = 0;
    };
    struct Call { std::uint64_t action = 0; std::uint32_t chain = 0, pos = 0; };
    bool fabric = false;
    std::uint32_t pe_rows = 0, pe_cols = 0;
    std::string default_dataflow = "os";    // the deployment's fabric.dataflow: a default step's (#395)
    std::uint64_t link_delay_cycles = 0;
    std::vector<std::pair<std::string, std::uint64_t>> one_leg;     // calls timed as one leg, by why
    std::vector<Chain> chains;
    std::vector<Call> calls;

    // A timed level's record (#402; docs/plans/shared-tile-flow-record.md, version 6.2): level
    // "L-T1" or "L-CA", the events it emitted with their cycles, and its own final values. The
    // steps, tiles, residencies and positions are the program's, the same at every level (ADR 0002).
    // "L-B": no time and no events (its steps are its events).
    struct Event {
        std::uint64_t parent = kNone64, action = kNone64, where = kNone64, src_addr = kNone64, dst_addr = kNone64;
        std::uint32_t tile = kNone32, lane = 0, row = kNone32, beat = kNone32;
        std::uint8_t kind = 0, process = kNone8, src = kNone8, dst = kNone8;   // into event_kinds, processes, layers
        std::uint64_t cycle = 0, end = 0;
    };
    std::string level = "L-B";
    std::vector<Event> events;
    std::uint64_t cycles = 0;                       // a timed record's cycles to result: its latest end
    std::vector<std::string> level_notes;           // what a timed level does not model (not_modelled)
    // A banked L2 (#401): banks of rows, row i in bank i mod banks. Set, a timed record declares L2
    // in the rows form, its events' L2 addresses are rows, and its transfers have row events.
    struct L2Rows { std::uint32_t banks = 1, rows = 1, row_bytes = 1; };
    std::optional<L2Rows> l2_rows;
    bool timed() const { return level != "L-B"; }

    std::string tile_name(std::uint32_t t) const {
        const Tile& x = tiles.at(t);
        return operands.at(x.operand).name + "[" + std::to_string(x.ti) + "," + std::to_string(x.tj) + "]";
    }
};

// A version-6 bundle was written here from a flat program's L-B run (DomainFlowRecorder, write_dflow); the writer
// retired with the flat format (the one-format migration, M6-3), and csp 2 runs write the mesh record
// (dflow_mesh.hpp). The reader stays, for the checked-in version-6 records.
// Read a bundle back. Throws RecordError on a malformed or unknown-version bundle.
DomainFlowRecord read_dflow(const std::string& dir);

} // namespace sw::kpu::program::record
