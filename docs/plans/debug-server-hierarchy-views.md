# The Debug Server's Machine Views: Transactions and Cycles on the SoC › Cluster › Subcluster › Resource Hierarchy

**Date:** 2026-11-29
**Status:** Approved 2026-11-29: §8 Q1–Q7 as recommended. Steps 1 to 7 built (2026-11-30). Step 7 is the calibration view as a two-run compare. L-T1 joins it when L-T1 runs level-2 programs; L-T1 work is frozen until then
**Extends:** `cycle-mflow-and-debug-server.md` (the server and the `.mflow` pattern, §3.8 for the
components after the memory side) and `kpu-debug-server-full.md` (the full server)
**Builds on:**
- the structure record (`shared-structure-record.md`, #392): the block tree;
- the shared tile-flow record `.dflow` v6 (`shared-tile-flow-record.md`, #386): transactions, credits,
  tokens and row events;
- the cycle core's operational-analysis counters (`include/sw/kpu/cycle/counters.hpp`; XUE,
  `docs/xue-observation-architecture.md`);
- the Investigate view (#448): structural drill-down, with no time axis.

**First test case:** P4's gather and scatter at L-CA (`dma-gather-scatter.md`).

## 1. Problem Statement

The user's two debugging workflows, 2026-11-29:

1. **Isolated transaction flows: how the machine works.**
   - Examples:
     - a DMA engine pushing a tile into an L3;
     - a Streamer pushing a vector into an L1 stream buffer;
     - the compute fabric's row or column edge receiving its operands.
   - One transaction, or one chain of them, is followed across the resources it touches.
   - These are behavioral views, to understand and explain the machine.
2. **Drill-down: where the trouble is.**
   - The machine's aggregate behavior is observed through the XUE statistics: throughput X,
     utilization U, the stalls by cause, occupancy and residence.
   - That finds a resource that is under- or over-utilized.
   - The view then drills into the cluster › subcluster › resource hierarchy to see how its
     transactions and cycles evolve.
   - This is how trouble spots are found in logs of a million cycles or more.

Both workflows serve L-CA and L-T1/T2: values answer to L-B and timing to L-CA, and L-T1/T2 are
calibrated from L-CA's statistics (CLAUDE.md). The same views must show either level, and
compare them.

**What exists, and what it can't do:**

| What exists | What it shows | What it can't do for these workflows |
|---|---|---|
| The structure record's block tree (#392) | `die › array › cluster[n] › l3[n] / cf[n] › banks, movers, L2 banks, L1` | It carries no time. It also lacks the cycle core's Streamer, PE array, Combiner, vector buffer, receive ports, mesh and periphery links |
| The Investigate view (#448) | Drill-down and connectivity lenses over the block tree | No transactions, no cycles |
| The Perfetto trace (`cycle/trace.hpp`) | One flat track per component and link | No hierarchy, no rollup; it doesn't scale to a million cycles of 500 components |
| `.mflow` and the memflow view | The memory side: bursts, DRAM commands, requests, waits | Only the memory side; no L3 slots, mesh, L2, L1 or fabric |
| `.dflow` v6 and `.tflow` (L-B, L-T1, the RTL) | Tile transactions, credits and tokens, row events | L-CA writes neither, and there are no per-cycle states |
| The counters (`counters.hpp`) | A, C, busy, stall by cause, idle, the occupancy integral, per component and link | Totals over the run only: no series in time, so nothing to drill down from |

**The missing piece** is a time axis on the hierarchy. Transactions and cycle states belong on the
block tree, and the XUE statistics should be series in time that roll up the tree, so a view
can go from the whole SoC over a million cycles to one resource over one cycle.

## 2. Architecture

```
 cycle::Simulator (L-CA)                     L-T1 / L-T2 executor
 ┌──────────────────────────────────┐        ┌──────────────────────────────┐
 │ every Component and Link:        │        │ every resource:              │
 │   block id (structure record)    │        │   block id                   │
 │   counters, per cycle            │        │   transactions (spans)       │
 │   events: transaction begin/end, │        └──────────────┬───────────────┘
 │   credit, token  (sink, off=free)│                       │
 └───────────────┬──────────────────┘                       │
                 │                                          │
      ┌──────────┴─────────────┬────────────────────────────┤
      ▼                        ▼                            ▼
 ┌──────────────────┐  ┌──────────────────────┐   ┌───────────────────────┐
 │ states (L-CA)    │  │ XUE series           │   │ transactions          │
 │ per resource:    │  │ per resource, per    │   │ .dflow v7 events, on  │
 │ state runs (RLE) │  │ time bin: A, C, B,   │   │ lanes = block ids:    │
 │ busy / stall by  │  │ stall by cause, Q    │   │ kind, tile, action,   │
 │ cause / idle     │  │ (+ the LOD pyramid)  │   │ t0, t1, parent, cause │
 └────────┬─────────┘  └──────────┬───────────┘   └───────────┬───────────┘
          └───────────────────────┼───────────────────────────┘
                                  │  run dir: structure.json · xue/ · states/ · events (.dflow)
                                  ▼
 ┌──────────────────────────────────────────────────────────────────────────┐
 │ kpu-debug-server: the windowed API (§3.5)                                │
 │   /api/runs/<r>/tree                        the block tree, with totals  │
 │   /api/runs/<r>/xue?node=&t0=&t1=&bins=     a subtree's series, rolled up│
 │   /api/runs/<r>/states?node=&t0=&t1=        a resource's state runs      │
 │   /api/runs/<r>/events?node=&t0=&t1=&kind=  its transactions             │
 │   /api/runs/<r>/flow?event=                 a transaction's chain        │
 └───────────────────────────────┬──────────────────────────────────────────┘
                                 ▼
 ┌──────────────────────────────────────────────────────────────────────────┐
 │ the Machine view (one shell, beside memflow, tileflow, floorplan, ...)   │
 │  ┌───────────────┐ ┌────────────────────────────────┐ ┌───────────────┐  │
 │  │ XUE MAP       │ │ HIERARCHY TIMELINE             │ │ RESOURCE CARD │  │
 │  │ the floorplan │◄►│ rows = the block tree, folded │◄►│ X U S N R,   │  │
 │  │ or a treemap, │ │ a row = rolled-up U strip, or  │ │ stalls, the   │  │
 │  │ heat = U or a │ │ unfolded: state runs and spans │ │ latency       │  │
 │  │ stall cause   │ │ time: 1M cycles down to 1      │ │ histogram     │  │
 │  └───────────────┘ └────────────────────────────────┘ └───────────────┘  │
 │                FLOW LENS: one transaction's chain, lit across all three   │
 └──────────────────────────────────────────────────────────────────────────┘
```

**The organizing rule** is the tile-flow debugger's: **the record is not the view.** Producers write
records. The server derives windows and levels of detail from them, and the views read only
those.

## 3. Design

### 3.1 One hierarchy: the structure record's block tree

Every component and link the cycle core builds names its **block id** in the structure record.
That id is the key the records, the server and the views share:

```
 dmm4x4/die
 ├── dmm4x4/array
 │   └── cluster[n]                                  (a DMM node: the L3 tile and its compute tile)
 │       ├── l3[n]           banks[0..3], bm[0..7] (4 send movers + 4 L2-side movers), rx[N,E,S,W] (new)
 │       └── cf[n]           l2[0..3], l1[0..1], streamer (new), vector[A,B,C] (new), array (new), combiner (new)
 ├── mc[k]                   dma[0..1], channel (new: the LPDDR5 channel), port (new: the DMA port)
 ├── mesh, credit, periphery networks: their links and ring stops, as blocks (new) so they can be rows
 └── cpu ...
```

- **The cycle core gains a naming map.** `DmmMachine` gives each `Component` and `Link` its block
  id at construction, for example `node3.bm_E` → `dmm4x4/l3[3]/bm[1]`, and `node3.combiner` →
  `dmm4x4/cf[3]/combiner`. A run writes the run's structure record (`kpu-floorplan --structure`)
  into its run directory.
- **The structure record gains what the cycle core has and the record doesn't** (marked *new*
  above): the Streamer, the vector buffer's lanes, the PE array and the Combiner; the receive
  ports; the LPDDR5 channel and the DMA port; and links as blocks. These are §3's vocabulary
  plus `streamer`, `pe_grid`, `combiner` and `link`. The RTL record (#392) adds them as its own
  generator learns them.
- **Two orders of the same tree,** switchable in the timeline:
  - **By place (physical):** cluster by cluster, as the tree is.
  - **By layer (logical):** all DMA engines, then all L3 tiles, then all L2s, L1s and arrays. This
    is the pipeline ladder `DRAM → L3 → L2 → L1 → CF` from the tile-flow debugger, and it shows
    one layer's resources side by side.

### 3.2 XUE as series in time, rolled up the tree

The counters already keep A, C, busy, stall by cause, idle and the occupancy integral exactly, per
component and link. Kept per **time bin** instead of per run, they become the drill-down's data:

```cpp
// Each component's and link's counters, accumulated per bin of `bin_ps` picoseconds (a common time
// base across the clock domains), and written as columns: one row per (resource, bin).
struct XueBin {
    std::uint32_t resource;          // the block id's index in the run's structure record
    std::uint32_t bin;
    std::uint32_t cycles;            // the resource's own domain's cycles in the bin
    std::uint32_t arrivals, completions;
    std::uint32_t busy, idle;
    std::array<std::uint32_t, kStalls> stalled;   // by cause, counters.hpp's
    std::uint64_t occupancy;         // the integral over the bin
};
```

- **The laws hold per bin and per window**, because they are counts: X = C/T, U = B/T, S = B/C,
  N = Q/T, R = Q/C, and Little's law N = XR. A window's value is computed from its bins' summed
  counts, never by averaging their rates.
- **Rolling up:** a subtree's row sums its resources' counts. Its U is the summed busy over the
  summed cycles, and its stalls are the summed causes. So a cluster's strip says how busy its
  resources are together, and which cause dominates.
- **The LOD pyramid:** bins of 2^k base bins, so a million-cycle window draws from about 1,000
  values per row whatever the zoom (the tile-flow debugger's pyramid, on XUE). Built by the reader
  since #715 (version 4), not stored: see "Levels on demand" below.
- **Sparse rows (#715):** a resource has a row only in a bin where it did more than idle, and a
  clock table holds each domain's cycles per bin. Every resource closes every cycle of its
  domain, so a bin with no row is idle for its domain's cycles: T comes from the clock, and idle is T
  less busy and the stalls. Dense rows made a 0.7 µs 4x4 run's record 611 MB, 95% of it idle; sparse,
  it is 39 MB.
- **Narrow columns (#715, version 3):** a row stores no T and no idle (the reader computes both from the
  clock), and every column is unsigned at the narrowest width that holds it in its table (u8, u16, u32
  or u64). A 1 ns bin's counts fit in a byte. The same run's record is 5.9 MB.
- **Levels on demand (#715, version 4):** the record stores level 0 only, its rows and its clocks.
  Every coarser level is a sum of level 0, so `read_xue` builds the pyramid as it reads, and the debug
  server builds level k from level 0 the first time a window asks for it (0.1 s for the run above),
  keeping it while the run is cached. Every bin is at most `end_ps / bin_ps`, so the top level is one
  bin, the run's totals. The same run's record is 3.0 MB.
- **Cost:** the simulator adds each component's counters into its current bin as it already
  counts them. With recording off, nothing changes (the I2 test: identical runs with and without
  it).

### 3.3 Cycles and transactions on the resource rows

An unfolded resource row has two layers, drawn together:

- **State runs (L-CA only).** The component's one state per cycle (busy, stalled by cause, or idle;
  `counters.hpp`), stored as runs: `(resource, from, to, state)`, written only when the state
  changes. The run lengths are the compression, since a resource holds one state for many cycles.
  A link's occupancy is stored as runs too.
- **Transactions (every level).** Spans from `.dflow` events, on the lane of the block that ran
  them:
  - **The kinds `.dflow` v6 has:** `DMA`, `BLOCK_MOVE`, `STREAM`, `COMPUTE`, `DRAIN`, the row events,
    `CREDIT` and `TOKEN`.
  - **The kinds the cycle core adds,** in a v7:
    - `MESH_PUSH`, a send mover's one hop;
    - `PERIPHERY`, a ring transit;
    - `VECTOR`, a Streamer's rows into the L1 vector buffer;
    - `COMBINE`, the Combiner's vector op;
    - `MERGE`, a result merged into its L2 partial;
    - `INDEX_FETCH` and `ROW_BURST`, a gather's or scatter's.
  - **Links:** `parent` (a row event's, or a gather's row bursts under its `DMA`), and `cause` edges
    (a credit's or token's to the transaction it lets go), as #286 and the tile-flow debugger
    define them.
  - **The `.dflow` identity (D2) is unchanged.** So an L-CA record and an L-T1 or RTL record of the
    same program join event by event, and `dflow_diff.py` compares them.

### 3.4 The views

**A. The XUE map: where to look.** The die (the floorplan, `rect`s from the structure record), or a
treemap when the record has no floorplan. Each block is coloured by a chosen statistic over the
selected window: U, one stall cause's share, or N against capacity. A time brush selects the
window. Clicking a block selects it in the timeline and the card.

```
 window [0, 1,048,576) cycles · colour: U        stall: no credit ▣
 ┌──────┬──────┬──────┬──────┐   mc[0] ███████░  0.91  (P4: the gather's rows)
 │ l3[0]│ cf[0]│ l3[1]│ cf[1]│   mc[1] ███████░  0.88
 │ 0.42 │ 0.18 │ 0.35 │ 0.20 │   mc[2] ██░░░░░░  0.22   <- under-used: why?
 ├──────┼──────┼──────┼──────┤   ...
```

**B. The hierarchy timeline: how it evolves.** Rows are the block tree, folded or unfolded, in
either order (§3.1).
- **A folded row** is its subtree's rolled-up strip: U as the strip's height, and the dominant
  stall cause as its colour.
- **An unfolded leaf** shows its state runs and its transactions.
- **The zoom** goes from the whole run down to single cycles, with one clock-domain ruler per
  domain (kpu, l2, mc, dram), since a cycle means something different in each.

```
 ▼ dmm4x4                         ▁▂▅▇▇▇▆▅▅▆▇▇▇▆▃▁    (rolled up)
   ▼ mc[0]                        ▇▇▇▇▇▇▇▇▆▆▇▇▇▇▅▂
       dma[0]   ▕IDX▏▕row▏▕row▏▕row▏▕row▏ ... ▕IDX▏▕wr▏▕wr▏        (spans)
                ████▓▓██████░░░░██████▓▓▓▓▓████      busy ▓ stall(order) ░ idle
       channel  RD RD RD RD   WR WR WR WR  (the DRAM commands, from .mflow)
   ► cluster[0]                   ▂▃▅▅▅▃▂▂▃▅▅▅▃▂▁
   ▼ cluster[1]
     ▼ l3[1]
         bm[1] (E)    ▕push G[1,0] → l3[2]▏
         rx[W]        ▕recv G[1,0]▏
     ▼ cf[1]
         streamer     ▕vector G[1,0] → vec.A▏
         combiner        ▕add G+G → Z[1,0]▏
```

**C. The resource card: what the numbers are.** For the selected block and window:
- X, U, S, N and R;
- busy, each stall cause and idle as shares of T;
- arrivals and completions;
- the latency histogram of its transactions;
- for a pool (an L3 or L2 slot pool), occupancy against capacity in time.

For a subtree, the same numbers rolled up, plus a table of its children to sort by any column:
the drill-down's next step.

**D. The flow lens: one transaction's story** (workflow 1). Selecting a transaction lights its
chain and dims everything else, in all three views:
- its parent and children (a gather's index fetch and row bursts);
- the tile's earlier and later transactions (its `.dflow` identity: the same tile, the next
  layer);
- the credits and tokens that let it go (the `cause` edges).

The map draws the chain's path over the floorplan, with the hops on the mesh and the periphery
(#448's lenses). The timeline shows the chain's spans, with arrows for the cause edges. Stepping
moves along the chain.

### 3.5 Scale: why the server, not static files

A 4×4 deck at L-CA has about 500 components and links. Over a million cycles that is 5·10^8
component-cycles, and no browser should load them. The server answers windowed queries
instead:
- the tree with run totals;
- a subtree's XUE series at the bins the window and the pixel width need, from the pyramid;
- a resource's state runs and transactions only for a window narrow enough to draw them.

It reads the columnar files the records already use (`record/columnar.hpp`), with a time index per
resource. The static, no-server viewers keep working for small runs.

*As built (step 4):* each table is read into typed arrays and kept while the run's version stands,
rather than memory-mapped, because on Windows a mapped file cannot be replaced or deleted while the
map is open, and a producer rewrites its runs. Memory-mapping can come back when a run outgrows
memory.

### 3.6 L-CA against L-T1/T2: the calibration view

The same hierarchy and the same `.dflow` identity let two runs of one program sit side by side:
two timelines, or one with paired rows. The difference shows per block:
- U and X per block, in the XUE map's diff colouring;
- each matched transaction's latency difference, in the card's histogram;
- the transactions only one run has.

This is the multi-fidelity loop made visible: L-T1's latencies are built from L-CA's statistics,
and this view shows where they disagree.

## 4. P4 as the first test case

P4 on the 2×2 deck exercises almost every row. The views must show this, as tests:

| Workflow | What the view shows |
|---|---|
| **Isolated flow** | Select `G[1,0]`'s gather. The lens lights: the `INDEX_FETCH` on `mc[0]/dma[0]`, its 16 `ROW_BURST`s, and the DRAM reads on `mc[0]/channel` at the rows idx named (shuffled addresses). Then the L3 slot's residency on `l3[0]`; the `MESH_PUSH` east on `l3[0]/bm[1]` and its `rx[W]` on `l3[1]`; the Feed into `cf[1]/l2`; the `VECTOR` into `vec.A`; the `COMBINE` (A + A); the drain; the `MESH_PUSH` west; and the scatter's `ROW_BURST` writes on `mc[0]/dma[0]` |
| **Drill-down** | The XUE map over the run: the west-edge DMA engines are the busy blocks, and the east cluster's compute tile is idle most of the run. Drill into `mc[0]/dma[0]`: its stall share "an earlier command's burst to the same address" (the order rule) and the read/write switches on its channel. Once step 4 of the DMA plan lands, the controller's write batching should show as fewer read-to-write turnarounds |
| **Calibration** | L-T1 and L-CA side by side: L-T1 has no index fetch, so its gather latencies are short by the fetch's round trip; the diff colouring shows it on `mc[*]/dma[*]` |

## 5. Implementation Steps

Each step is one PR, with P4 as its test case. Steps 1 to 3 are the data, 4 the server, and 5 to 7
the views.

1. **The naming map and the structure additions.**
   - Block ids on the cycle core's components and links (`DmmMachine`, `L3Node`).
   - The structure record's new kinds (§3.1), from `kpu-floorplan`.
   - `run_distributed` writes `structure.json` into its run directory.
   - Test: every component and link of the 1×1, 2×2 and 4×4 machines names a block, and every
     block it names exists.
2. **XUE series** (`counters.hpp`, the simulator).
   - Per-bin accumulation, the columnar `xue/` table, and the LOD pyramid.
   - Tests:
     - recording changes nothing (I2);
     - the bins' sums equal the run's counters exactly (I3);
     - Little's law per window at quiescence.
3. **L-CA transactions and state runs.**
   - An events sink per component (`MemoryEvents`' pattern, null by default).
   - The `.dflow` v7 kinds, and the state runs.
   - A checker: every span inside its parent, cause edges acyclic, and each event on its block's
     lane.
   - The `.mflow` M4 form for gathers and scatters (the follow-up from `dma-gather-scatter.md`'s
     step 1).
4. **The server's windowed API** (§3.5), on `kpu-debug-server`, with its tests on a recorded P4 run.
   *Built:* `tools/debug-server/kpu_debug/machine.py`, with the `/api/runs/<run>/` windows. The
   machine-dflow test writes each run as a run directory (`machine_run_<name>`), and
   `test_machine_windows.py` tests the windows.
5. **The hierarchy timeline and the resource card,** the drill-down's core.
   *Built:* the Machine view, `tools/visualization/machine/` (`machine.js` holds the logic, and
   `index.html` the canvas timeline and the card), opened from a machine run's row as
   `?run=<run id>`. The windows gained `own=1` (a node's own resources only), so an open block's own
   row and its children's rows never count a resource twice. `test_viewer.py` runs the logic under
   Node and, on P4, checks that the card's numbers equal the server's counts.
   - **The card's window:** it asks for enough bins (`cardBins`, up to 4,096) that the server's
     widening to whole bins is at most two of them.
   - **Not yet:** the occupancy-against-capacity plot for a pool. The structure record carries no
     slot capacities yet.
6. **The XUE map and the flow lens.**
   *Built:* in the Machine view.
   - **The map:** coloured from a new window, `totals` (every block's subtree counts in one reply), and
     drawn over the structure record's rects (a treemap without them). Above it, the time brush.
   - **The lens:** from `flow`, which now names each event's tile and lists the tile's transactions.
   - **The tests:** on P4, the lens lights exactly the chain `flow` gives, for every event; the map's U
     equals the card's; and every map block drills to a timeline row.
   - **Not yet: the cause edges.** `.dflow` v7 carries no credit or token causes, so the lens draws
     none.
   - **The L-CA record is thin.** P4's L-CA record has only its 14 step-level transactions. The P4
     story in §4 (the index fetch, its row bursts, the mesh pushes) shows once the L-CA writer records
     those kinds, as rows under their DMA and MESH steps.
7. **L-T1 in the same records, and the calibration view.**
   *Built (the view, 2026-11-30), as a compare of any two runs of one program:* `?run=<A>&with=<B>`.
   The user's choice, since no L-T1 runs level-2 programs and L-T1 work is frozen (2026-11-24).
   - **The join:** a new window, `compare?with=`. Two runs' transactions are joined by identity:
     the kind, the program step, the tile, the row and the beat, and the count of earlier
     transactions alike. The lane and the addresses are left out, as D2 leaves them, so a
     transaction placed elsewhere still joins. Runs of different programs are not joined.
   - **The view:** the map colours each block by B less A over the whole runs, on a diverging
     ramp. The card adds the row's laws in both runs, the joined transactions' latency
     differences, the mean latency by kind, and the transactions only one run has.
   - **The test pair:** P4 with the L2 at 250 MHz and at 500 MHz (`machine_run_p4`,
     `machine_run_p4_l2fast`). The 14 transactions join one for one; the DMAs and BlockMoves are
     faster in B.
   - **The map as a floorplan (2026-11-30):** the Machine view's map draws the die with the floorplan
     viewer's renderer (`tools/visualization/common/floorplan.js`, shared by both), and each network
     link is shaded by the traffic of the cycle-core links that carry it, which the structure record
     now names on each network link (`blocks`).
   - **Not yet:**
     - L-T1 itself. It needs an L-T1 for level-2 programs that writes this run directory: the
       structure record, `.xue`, and `.dflow` v7 on block lanes.
     - Paired timeline rows: the timeline shows run A only.

## 6. Verification

- **Data, steps 1 to 3:** I2 (recording changes nothing) and I3 (the record equals the counters).
  A hand-built run with known spans and states; P4 on the 1×1, 2×2 and 4×4 decks.
- **Server, step 4:** a window's rolled-up counts equal the sum of its resources' bins, at every
  pyramid level. A narrow window returns exactly the spans and runs inside it.
- **Views, steps 5 to 7:** headless-browser tests (the viewers' existing `test_viewer.py` pattern).
  - The P4 lens lights exactly the chain the record gives.
  - A drill-down from the map selects the same block in the timeline and the card.
  - The card's numbers equal the server's.

## 7. Key Invariants

- **One key for a resource,** the structure record's block id, in every record and view.
- **A window's statistics are computed from counts,** never by averaging rates, so the operational
  laws hold for any window and any subtree.
- **Recording is free when off** and changes nothing when on.
- **The record is not the view.** Views read the server's windows, never the simulator.
- **KPU terms throughout:** buffers, credits, tokens and slots. A view never says hit, miss or
  evict.

## 8. Decisions (approved 2026-11-29, all seven as recommended)

| # | Question | Recommendation |
|---|---|---|
| Q1 | L-CA's transactions: extend the shared `.dflow` (v7, with the RTL), or a record of the cycle core's own (`.cflow`, as `cycle-mflow-and-debug-server.md` §3.8 sketched)? | **Extend `.dflow`.** One identity (D2) across L-B, L-T1, L-CA and the RTL makes the calibration view and RTL comparison a join, not a translation. The cycle core's extra kinds are additive |
| Q2 | The hierarchy's source: the structure record's block tree, or the deck's spec hierarchy directly? | **The structure record.** It is shared with the RTL and has the floorplan for the map. Add the cycle core's missing blocks to it (§3.1) |
| Q3 | XUE bins: a common time base in picoseconds across clock domains, or each domain's own cycles? | **A common base in picoseconds,** with each resource's own cycles counted in the bin. A window then means the same instant on every row, and U stays per-domain exact |
| Q4 | L-CA's per-cycle states: keep every state run, or only the bins plus transactions? | **Keep the runs.** They are exact and compress well, and a drill-down to the cycle needs them. Add an option to bound them to a window for very long runs |
| Q5 | The views: a new Machine view in the server's shell, or grow the tile-flow viewer? | **A new Machine view,** beside the tile-flow, memory-flow, floorplan and Investigate views, sharing their readers. Its timeline is the hierarchy, and the others' axes are not |
| Q6 | The timeline's row orders: by place, by layer, or both? | **Both, switchable** (§3.1). By place finds a cluster's trouble, and by layer compares one layer's resources |
| Q7 | Where this sits in the order of work: before or after the DMA plan's steps 3 to 5? | **Steps 1 and 2 (naming and XUE series) next,** since they are small and every later view needs them. Then step 3 on P4, alongside the DMA plan's step 3. |
