# The PE-array dataflow view: occupancy first

**Date:** 2026-12-09
**Status:** Design
**Tracking:** #836. Related: #835 (the trace's `DRAIN` port is `North`), #547 (the PE clock classes), #594 (the PE array).

## 1. Problem Statement

The PE array and its L1 lanes carry the machine's most important dataflow, and it is the easiest to get
wrong. On 2026-12-09, "B south", meaning the direction B travels, was read as "B enters at the south edge",
and nothing in the debugger could settle it from a run:

- The Machine view draws the array as one block with its XUE counters.
- The domain-flow debugger shows a `STREAM` as a single transaction.
- `tools/visualization/systolic_dataflow_animation.html` is a teaching animation, not driven by a run.
- The PE array's log (`PEArray::macs()`, `launches()`) is used only by the tests. The mesh nodes build their
  arrays with `log = false` (`l3_node.hpp:249`), so a machine run keeps no log at all.

This plan covers the **occupancy view**: clock by clock, which storage locations in the L1 lanes and in each
PE hold an A, a B or a C element, and which command and element it is. A **value view**, showing the numbers
held in those same locations, follows on the same record (§3.6). It is designed for here but not built in
this plan's PRs.

### Which level records it

Only **L-CA** has the state:

| Level | What it has of the array | Can it drive this view? |
|---|---|---|
| L-B | whole-tile calls; no clock | no |
| L-T1 | one tile move or compute per action, timed under its slot's credit | no: a compute is one interval, with no lanes or PEs inside it |
| L-T2 | an enum and a contract (`execution_level.hpp`); no executor | not today. At its decomposition (a `read`, `write` or `push` per resource) it could show a lane's block as an interval, never a PE's register |
| **L-CA** | every lane buffer and PE register, every clock, with the element's command, `k` and value | **yes** |

So the record is L-CA's, written by the components that hold the state. Nothing reconstructs it from
formulas, and nothing re-simulates the array in the browser. A view that shifted registers in JavaScript
would be a second model of the array, and could disagree with the one it claims to show.

## 2. Architecture

```
 L-CA node n (l3_node.hpp)                                     run directory
 ┌──────────────────────────────────────────────────┐
 │  Streamer ── L1 A lanes (R) ──► west  ┌────────┐ │
 │     │      ── L1 B lanes (C) ──► north│PEArray │ │          aflow/
 │     │      ── init rows ──────► south │ R x C  │ │          ├── manifest.json   format kpu-aflow 1
 │     │                                └───┬────┘ │          ├── node<n>.lanes   per clock: each lane's block
 │     │  lanes' state, each clock            │      │          ├── node<n>.pes     per clock: each occupied register
 │     ▼                                      ▼      │          └── node<n>.edges   ingress and egress, per clock
 │  ArrayRecorder  ◄──── array's registers, each clock  │
 │  (window: nodes, clocks; a byte cap)           │  ──────►   run.json  artifacts.aflow = "aflow"
 └──────────────────────────────────────────────────┘
                                                                     │
          tools/trace/aflow_check.py  ◄──────────────────────────────┤  orientation and conservation
                                                                     ▼
          kpu-debug-server ─► tools/visualization/array/ (index.html, array_data.js)
                               ▲ opened from: the runs index, the Machine view's pe_array block,
                               │              a STREAM event in the domain-flow debugger (at its clock)
```

The recorder is attached the way the Perfetto tracer is (`PEArray::trace_lanes`): one optional pointer per
component, null by default. When it is null the array's `evaluate` does no extra work. The simulator's
step hook is not used, because `XueRecorder` already owns it (`simulator.hpp:245`).

## 3. Design

### 3.1 The storage locations, as the view names them

The full KPU PE collects operands into instructions in a **32-entry CAM** and dispatches a complete
instruction to its ALU. The systolic array is the simplification in which that CAM is **one token
consolidator**: once a PE's operands are in their registers, the MAC fires. The record names L-CA's
registers in those terms, so the view will still read correctly once the PE grows its CAM:

| Location | L-CA state | Holds | Colour |
|---|---|---|---|
| L1 A lane `i` | `L1LaneBuffers` "A", lane `i` | a block of up to a row's elements: `left`, command, credit | A |
| L1 B lane `j` | `L1LaneBuffers` "B", lane `j` | the same, one column's | B |
| init link `j` | the Streamer's `init_out_[j]` | one init element on its way into the south edge | C (init) |
| PE consolidator, slot A | `PE::a` | A's element: command, `k`, `first`/`last`/`init`/`negate` | A |
| PE consolidator, slot B | `PE::b` | B's element: command, `k` | B |
| PE consolidator, slot C-in | `PE::pending` | the latched init, waiting for its reduction's first product | C (init) |
| PE init register | `PE::init` | an init element climbing north through the PE | C (init), outlined |
| PE accumulator | `PE::c`, live while a reduction is open | the partial sum of command `x`, through element `k` | C (acc) |
| PE north register | `PE::c_up` | a result passing north, its PE of origin and command | C (result) |
| ALU, this clock | the MAC fired | `useful`, `padded`, `draining` or `waiting` (#547) | the cell's border |

The accumulator has no `valid` bit in L-CA. The recorder takes it as **occupied** from a reduction's first
product through its `last`, when the result launches. This is the one location whose occupancy is derived,
and the record says so (`acc` entries come from the MAC's `first` and `last`).

**Why the ALU is a border rather than a slot:** it holds nothing between clocks. What it did each clock is
the #547 class, which the array already counts per PE.

### 3.2 The record: `aflow/`, format `kpu-aflow` version 1

A bundle like the others (`bundle_format.hpp`): a directory with a `manifest.json`, plus one set of binary
streams per recorded node. The binary layouts are little-endian and fixed-width, so the browser reads them
with `DataView` and does not parse text.

```jsonc
// aflow/manifest.json
{
  "format": "kpu-aflow", "version": 1,
  "producer": "kpu-run 0.11.0",
  "clock": { "domain": "kpu", "period_ps": 1000 },
  "window": { "from": 0, "to": 287 },              // clocks recorded, [from, to)
  "nodes": [
    { "node": 0, "block": "dmm1x1/cf[0]/array",   // the structure record's block (kind pe_array): the Machine view's link
      "rows": 64, "cols": 64, "lane_capacity": 64,
      "commands": [ { "id": 0, "step": 5, "label": "mm.csp:14" } ],   // joins to dflow's STREAM events
      "streams": { "lanes": "node0.lanes", "pes": "node0.pes", "edges": "node0.edges" } }
  ]
}
```

**`node<n>.pes`: one frame per clock, holding the occupied locations only.**

```
frame  := u32 clock, u32 count, entry[count]
entry  := u16 row, u16 col, u8 loc, u8 flags, u16 command, u16 k, u16 origin_row
          loc:   0 A, 1 B, 2 C-in (pending), 3 init climbing, 4 accumulator, 5 north (result passing)
          flags: first, last, init, negate, padded; for loc 4, the ALU class of the clock (2 bits)
          origin_row: a result's PE row (loc 5), an init's target row (loc 3); else 0
```

That is 12 bytes per occupied location, written in the order rows, columns, locations, so a reader can
seek to a frame and build one grid. An idle PE has no entry. A PE whose only state is the ALU class
(`waiting` or `draining`, with nothing held) has no entry either: the view derives `waiting` from the empty
cell, and `draining` from a `north` entry.

**`node<n>.lanes`: one frame per clock, holding every lane's state.**

```
frame  := u32 clock, lane[R + C]               A lanes, then B lanes
lane   := u16 left, u16 command, u8 credit, u8 loaded_this_clock, u16 streamed_k (0xFFFF: none)
```

This is the "loading in parallel, streaming every element" animation. A load shows `left` jumping to the
block's length with `loaded_this_clock` set, and each clock after it streams one element, showing `left`
falling by one and `streamed_k` naming the element that went west or north. The frame is dense because
lanes are few (R + C, 128 at 64 × 64) and change almost every clock while streaming.

**`node<n>.edges`: the array's ingress and egress, one record per event.**

```
event  := u32 clock, u8 edge (0 west, 1 north-in, 2 south-in, 3 north-out), u16 index, u16 command,
          u16 k_or_row, u8 flags
```

This lets the checker and the view follow each element across the boundary, and a result into the
Combiner's column buffer, without inferring it from the edge PEs' registers.

### 3.3 Size, and the window

One entry per occupied location per clock grows as R · C · clocks. The guide's one-tile run (64 × 64,
287 clocks) is an upper bound of about 4096 × 6 × 287 × 12 B ≈ 85 MB if every location were full every
clock. The wavefront keeps it far below that: A and B together occupy at most the PEs inside the moving
diagonal band. The first PR measures the real figure on the guide's runs and states it in the format
document.

The record is **off by default** and taken through a window:

```
kpu-run ... --run-dir <dir> --aflow [node=<n>[,<n>...]] [from=<clock>] [to=<clock>] [cap=<MB>]
```

- `node`: the nodes to record. The default is node 0 alone. A 4 × 4 mesh's 16 arrays are not recorded
  unless asked for.
- `from` and `to`: the clocks. The default is the whole run.
- `cap`: 256 MB by default. A recording that would pass the cap stops at the clock that reached it, and the
  manifest says `"truncated_at": <clock>`. This makes a run that is too long visible as truncated, rather
  than filling the disk silently.

WRONG: record every node every clock, then thin it out in the viewer.
CORRECT: record what was asked for, and say in the manifest exactly what was not recorded.

### 3.4 The recorder

```cpp
// include/sw/kpu/cycle/record/aflow_recorder.hpp
class AflowRecorder {
public:
    struct Window { std::vector<std::uint32_t> nodes; Cycle from = 0, to = ~Cycle{0}; std::uint64_t cap_bytes; };
    void attach(std::uint32_t node, PEArray& array, Streamer& streamer);   // sets each component's observer
    void write(const std::filesystem::path& dir) const;                     // manifest + streams, via .tmp and rename
};

// in PEArray::evaluate, at the end of the clock, after the registers latch:
if (observer_) observer_->on_array(now, pes_view());   // a read-only view of the register file
// in Streamer::evaluate, after the lanes settle:
if (observer_) observer_->on_lanes(now, a_, b_, streamed_this_clock_);
```

The edge events are produced where they happen. West and north ingress are recorded where the array pops
its links, south ingress where it pops an init, and north egress where it pushes an `ArrayResult`. Nothing
is reconstructed afterwards.

WRONG: rebuild the register file in the recorder from `macs()` and the RTL's `s + 1 + i + j + k`.
CORRECT: copy the registers the array latched. The formula is a test of the record (§5), never its source.

### 3.5 The occupancy view

`tools/visualization/array/`: `index.html`, plus `array_data.js`, which reads the record and builds frames.
`array_data.js` is pure and tested under Node, like the other views' data layers.

```
            B lanes (C bars, filling on a load and draining one element a clock)
          ┌─────────────────────────────────────────────┐
  A lanes │  ┌──┬──┬──┬──┐                               │   north-out: results leaving,
  (R bars)│  │▣▣│▣ │  │  │  each PE: a 2 × 3 grid of     │   per column, into the
          │  ├──┼──┼──┼──┤  slots (A, B, C-in / init,    │   Combiner's buffers
  west  ─►│  │▣ │▣▣│▣ │  │  acc, north), coloured A, B, C │
          │  ├──┼──┼──┼──┤  border: the ALU's class      │
          │  │  │▣ │▣▣│▣ │                               │
          │  └──┴──┴──┴──┘                               │
          └─────────────────────────────────────────────┘
            init links (south, C), climbing north
  ─────────────────────────────────────────────────────────
  clock 42 / 287   ◄◄  ◄  ▶  ►  ►►   [A][B][C] streams   jump: cmd 0 first product · last product · first result
```

- **Colours:** A, B and C each have one hue, and C's four locations are four tones of it. The palette is
  checked for contrast in light and dark, like the other views'.
- **Zoom:** at 64 × 64 a PE is a few pixels across, and each cell shows only its dominant occupant. Zooming in
  shows the full slot grid. Hovering a cell shows its location, command, `k` and flags.
- **Wavefronts** appear because the registers move. They are not drawn as lines.
- **Faults in place:** a run that stopped on an `L1Fault` or a logic error names its PE and clock. The view
  opens at that clock with the PE outlined. The recorder writes its last frame before the exception leaves
  the array, as `machine_run.hpp` already records an unfinished run.

### 3.6 Built on the same record later: the value view

Version 2 of the format adds a `u32 value` to each `pes` entry, the register's bits, plus the lanes' block
words. The occupancy view ignores it, and the value view prints it in each slot. The value view then shows
the accumulator's partial sums growing along a reduction, and a result's bits leaving the north edge. It is
a separate PR and a format bump, because it adds a field.

### 3.7 How it fits the debug server and the other views

- **The debug server** lists `aflow/` with the run, and serves the bundle's binary streams as
  `application/octet-stream`.
- **The Machine view:** the `pe_array` block (`<device>/cf[<n>]/array` in `structure.json`) links to
  the array view on that node, at the clock under the Machine view's cursor. This keeps the views in lock
  step (memory: debug-viewer-lockstep), so every view's input stays alive and linked.
- **The domain-flow debugger:** a `STREAM` event links to the array view at its start clock, filtered to
  its command. The manifest's `commands` carry the step for the link back.

## 4. Implementation Steps

Each step is one PR (memory: pr-cadence, one concern and under about 20 files).

1. **The record.** Adds:
   - `include/sw/kpu/cycle/record/aflow_recorder.hpp`;
   - observer hooks in `pe_array.hpp`, `streamer.hpp` and `l1_lanes.hpp` (a `streamed_k` read);
   - the attachment in `l3_node.hpp` and `machine_run.hpp`;
   - kpu-run's `--aflow` window, the artifact `aflow` in `run.json`, and `check_run_dir.py`'s optional artifact;
   - the format document `docs/02-simulation/aflow-format.md`, and a row in `debugging-a-machine-run.md`'s table.

   Its tests are §5's 1 to 3.
2. **The checker:** `tools/trace/aflow_check.py`, with self-tests that break a clean record (§5, 4).
3. **The occupancy view.** Adds:
   - `tools/visualization/array/` (`index.html`, `array_data.js`) and its Node tests;
   - the debug server's listing and MIME types;
   - the Machine view's link from the `pe_array` block;
   - the domain-flow debugger's link from a `STREAM` event.
4. **The guide:** the matmul guide's "which way the operands go" uses the view on the one-tile run, with a
   screenshot and the three clocks to look at.
5. **Later: the value view** (format version 2), §3.6.

## 5. Verification

1. **The record is the array's own state.** On the one-tile matmul, with `log = true`, the recorded
   accumulator entries carrying `first` correspond one to one with `PEArray::macs()` where `k` is the
   command's first. Every `north` entry's origin and leaving clock match `launches()`. Every L1 lane's
   loads match `L1LaneBuffers::stats()`.
2. **The orientation, measured from the record.** On the one-tile run, the test checks the RTL's clocks
   against the record, not the other way round:
   - PE(i, j) holds A and B of element k at clock `s + 1 + i + j + k`;
   - column j carries row i's result at `s + K + j + 2i`.
3. **The window and the cap.**
   - `node=` records only those nodes.
   - `from` and `to` record only those clocks.
   - A cap that is too small stops the recording at a clock, and the manifest says `truncated_at`.
   - A run without `--aflow` writes no `aflow/` and does no extra work. Its record-free timing is unchanged,
     because the counters are bit-identical.
4. **`aflow_check.py`** checks orientation and conservation. It exits 1 on a violation and 2 when the record
   is unreadable. The invariants:
   - A1: an A element at PE(i, j) at clock t+1 was at PE(i, j−1) at t, or entered the west edge at t (j = 0);
   - A2: B, the same, from the north;
   - A3: inits and results only move north;
   - A4: every result leaves the north edge in row order per column;
   - A5: every MAC has its A and B of the same command and `k`, or is padded;
   - A6: each lane's `left` falls by exactly one a clock while it streams, and a load happens only with the lane's credit.

   Each self-test takes a clean record, breaks one invariant, and sees exactly that check fail.
5. **The view's data layer** runs under Node: frames from a small hand-made record, the occupancy grid at a
   clock, the jump targets, and a truncated record shown as truncated.
6. The full gcc and clang suites, and the guide's commands run as written.

## 6. Key Invariants

- **The record is L-CA's state, copied, never inferred**, except the accumulator's occupancy (§3.1), and the
  record says how that is derived.
- **No second model of the array.** The view and the checker read the record, and neither shifts registers.
- **Off costs nothing.** A run without `--aflow` executes the same code path apart from one null check per
  component per clock, and its counters are unchanged.
- **The manifest says what is not there:** the nodes, the clock window, and a truncation.
- **The names follow the machine's orientation:** A west, B north, init south, results north (#835).
  "South" never means where B enters.
- **Every view stays linked** (lockstep): the array view is reachable from the runs index, the Machine
  view's `pe_array` block, and a `STREAM` event.

## 7. Open questions

1. **The name.** This plan uses `aflow` (array flow), after `dflow`, `tflow` and `mflow`. The alternative is
   `peflow`, which is more explicit but breaks the four-letter pattern.
2. **The default node.** This plan records node 0. A mesh run might be better served by the busiest node,
   but that is only known after the run, so the default would be a guess.
3. **The Combiner's column buffers.** Results leave the north edge into them. This plan stops the record at
   the edge (`north-out`). Adding the buffers' occupancy would carry the picture through to L2, as one more
   stream in a later version.
