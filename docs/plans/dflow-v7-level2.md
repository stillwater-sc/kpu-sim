# `.dflow` Version 7: Level-2 Programs and L-CA's Transactions

**Date:** 2026-11-29
**Status:** Approved 2026-11-29: §5 Q1–Q4 as recommended. Being implemented
**Part of:** `debug-server-hierarchy-views.md` step 3b-2 (the §8 Q1 decision: extend the shared `.dflow`)
**Extends:** `shared-tile-flow-record.md` (version 6, shared with the KPU RTL)

## 1. Problem

Step 3b-1 (#674) gives L-CA's transactions in memory (`machine_transactions`):
- DMA Loads, Stores and Fills;
- mesh pushes and receives;
- BlockMover moves and writebacks;
- Streamer commands and Combiner results.

Each is a span on a structure record block, with its tile. Writing them as `.dflow` lets the
tile-flow viewer, `dflow_diff.py` and the calibration view read them. Version 6 can't take them:

| Version 6 | What L-CA's distributed runs need |
|---|---|
| The steps are a **level-1** program's actions, and an event joins to one (E5) | The program is a **level-2** program (`dcsp 1`); its actions are the join target |
| `layers` is exactly `dram, l3, l2, acc, l1`, and its data edges have no L3 → L3 | A mesh hop moves a tile from one node's L3 to its neighbour's; the vector engine reads L2 into the L1 vector buffer and writes L2 |
| `event_kinds` is exactly ten kinds | A hop, a vector command and a Combiner result are kinds of their own; a gather's index reads and rows are sub-transactions |
| `lane` is an instance number | The views key a row by its block id (step 1) |
| `time` is in one clock's cycles | L-CA has four clock domains (dram, mc, kpu, l2); the views' one time base is picoseconds (§8 Q3) |

Version 6 says the lists change only with a new version. So this is version 7.

## 2. Design

Everything is **additive**. A version-6 record reads unchanged, and a v7 writer of a level-1 run
writes what v6 did.

**2.1 A level-2 program.** The manifest's `program` gains `form`, either `"csp"` (level 1, as now) or
`"dcsp"` (level 2), and its text. For `dcsp`:
- the steps are the program's actions in L-B's executed order (`DistributedBehavioral::executed()`),
  one row each, with its process (`dma`, `bm`, `str`, `cf`), its kind and its tile;
- an event's `action` is the step it carries out, so E5's join holds as it does at level 1.

**2.2 Layers and data edges.** `layers` becomes `dram, l3, l2, acc, l1, vec`, with `vec` the L1
vector buffer (appended, so existing indices keep their meaning). The new data edges:
- `l3 → l3`: a mesh hop. Its `src_addr` and `dst_addr` are (node, slot), encoded as node × 2^32 + slot.
- `l2 → vec`: a vector command's rows.
- `vec → l2`: a Combiner result, or a merge into its partial.

**2.3 Event kinds.** Appended to the ten:

| Kind | Layers | From (3b-1) |
|---|---|---|
| `MESH` | l3 → l3 | a send's span to its receive's end: one hop is one data step (E2), not two events |
| `VECTOR` | l2 → vec | a vector command (`VECTOR`) |
| `COMBINE` | vec → l2 | a vector command's result (`RESULT`); a merge carries `merge` |
| `DMA_ROW` | a row event of a `DMA` | a gather's or scatter's row: `row` is the tile's row, `beat` its burst |
| `INDEX` | dram → none | a gather's or scatter's index read, a child of its `DMA` |

The existing kinds cover the rest: `DMA` (dram ↔ l3: Loads and Stores, STORE_PUSH ending at the
engine), `BLOCK_MOVE` (l3 ↔ l2: moves and writebacks), `STREAM` (l2 → l1), `COMPUTE` and `DRAIN`.

**2.4 Lanes are blocks.** The manifest gains `lanes`, one entry per lane:
`{"block": "<structure record block id>"}`. An event's `lane` indexes it. The manifest also names the
run's structure record, by its provenance digest, so a view joins the two. `lane` stays out of the
identity (D2), as in v6.

**2.5 Time.** `time.unit` may be `"ps"`: the events' `cycle` and `end` columns are then picoseconds,
and `time.clocks` lists the run's domains with their periods. A level with one clock keeps
`"cycle"`.

**2.6 The checker.** `dflow_check.py` reads versions 1–7:
- E1 to E5 with the new layers, edges and kinds;
- a new **E6**: every lane's block exists in the named structure record when it is given, and every
  event of a block's lane is a kind that block's kind can run (a `block_mover` runs `MESH` or
  `BLOCK_MOVE`; a `dma_engine` runs `DMA`, `DMA_ROW` and `INDEX`).

## 3. Steps

1. The format: the v7 constants and the writer and reader (`domain_flow_record.hpp` and `.cpp`),
   `dflow_check.py` versions 1–7 with E6, and its self-test. The shared doc's §3–§5 updated.
2. L-CA's writer: `machine_transactions` → a v7 record, with the run's dcsp program, its L-B steps
   and the lanes. Tested on P6, P1 and P4: `dflow_check.py` passes, and every event joins to its step.
3. The views read v7: the tile-flow viewer's swimlanes by lane block, which feeds the machine
   views' timeline (step 5).

## 4. Invariants

- **A v6 record reads unchanged,** and a level-1 run's record is the same in v6 and v7.
- **One data step is one event** (E2), across levels and producers: an L-CA hop is one `MESH`, as an
  L-T1 or RTL hop will be.
- **Lanes are blocks.** A view never keys a row by an instance number alone.

## 5. Decisions (approved 2026-11-29, all four as recommended)

| # | Question | Recommendation |
|---|---|---|
| Q1 | A level-2 program in `.dflow`: its steps are its actions in L-B's executed order, and the events join to them? | **Yes.** It keeps E5's join, and with it `dflow_diff.py` between L-B, L-CA and later L-T1 at level 2 |
| Q2 | The new layer and kinds: `vec`; `MESH`, `VECTOR`, `COMBINE`, `DMA_ROW`, `INDEX`. Is a hop one `MESH` event from send to receive, or two (a send and a receive)? | **One per hop.** It is one data step, which E2 keys; the send's and receive's own spans stay in the XUE state runs |
| Q3 | Time in picoseconds for a multi-clock level, or each event in its own block's clock cycles? | **Picoseconds,** as the XUE series (§8 Q3 there): one axis across lanes |
| Q4 | The RTL side: v7 is additive, and the RTL keeps writing v6 until it has level-2 runs. Land it in kpu-sim now and tell the generator's maintainers, or agree it with them first? | **Land it now and tell them.** Nothing in v6 changes. The RTL adopts v7 when it runs level-2 programs |
