# The Domain-Flow Debugger at Level 2, and Machine Runs from kpu-run
**Date:** 2026-11-30
**Status:** Approved 2026-11-30: §7 Q1–Q4 as recommended. Steps 1 and 2 built (#703, #705); step 3a (L-B's values in the record) built, 3b (the debugger's value panel) next

## 1. Problem Statement

The user's workflow, 2026-11-30: a headless server produces trace files, and each opens in the
resource, trace or domain-flow views, to debug the simulator and to understand the CSP and
domain-flow programs. The domain-flow debugger began in the RTL generator and was moved here as a
view the two repositories share (ADR 0005).

**What works now:**
- `.mflow` bundles, structure records and machine runs open from the debug server's runs index
  (#694, the Machine view; #700, `.dflow` up to version 6).
- The domain-flow debugger shows a **level-1** program: one tile's channels, its L3 slots, L2 and
  fabric, one CSP action per step, with tile values.

**What is missing:**

| Gap | Effect |
|---|---|
| **No command writes a machine run.** `kpu-run --run-dir` records the memory subsystem, the compute subsystem and `--system`. A distributed program on the DMM mesh (P1–P9) runs only inside `test_cycle_machine_dflow`, which writes `machine_run_*` | The runs a user opens in the Machine view come from a test fixture, not from a command |
| **The domain-flow debugger reads versions 1–6.** A level-2 record (version 7: a `dcsp` program, its steps in L-B's order, the machine's events on block lanes, in picoseconds) is listed by the server but opens nowhere | The distributed programs have no program-level view: which action runs where, on which channel, in what order |
| **A level-2 record carries no tile values** | A level-2 step can't show what it computed, as a level-1 step does |

## 2. Architecture

```
 kpu-run --distributed <P1..P9> --deploy kpu_dmm_2x2.json --run-dir runs/p4   (new, step 1)
   ├── L-B: DistributedBehavioral  ──►  lb.dflow       (.dflow 7: steps, values; step 3)
   └── L-CA: DmmMachine            ──►  structure.json, xue/, dflow/ (.dflow 7: steps + events)
                                         run.json: kind "dmm"
                                │
                                ▼   debug server: the runs index
        ┌──────────────────────────┬─────────────────────────────┬──────────────────────────┐
        │ Machine view             │ Floorplan viewer            │ Domain-flow debugger     │
        │ (structure + xue + dflow)│ (structure)                 │ (dflow 1-6, and 7: step 2)│
        └──────────────────────────┴─────────────────────────────┴──────────────────────────┘

 The domain-flow debugger at level 2 (step 2):
 ┌───────────────────────────────────────────────────────────────────────────────────────┐
 │ transport · step ribbon (L-B's executed order; one step = one dcsp action)             │
 ├────────────────────┬───────────────────────────────────────────┬──────────────────────┤
 │ PROGRAM            │ MACHINE: the die (common/floorplan.js)     │ INSPECTOR            │
 │ the dcsp text,     │ the step's process lit on its block        │ the step: its action,│
 │ the step's line    │ (dma[e], l3[n]/bm, cf[n]); its channel     │ process, tile; its   │
 │ lit; channels      │ drawn from source to destination (mesh,    │ events at L-CA, with │
 │ listed with their  │ periphery); each L3's slots, filled by the │ their times; the     │
 │ slots              │ tiles resident at this step                │ tile's other steps   │
 └────────────────────┴───────────────────────────────────────────┴──────────────────────┘
```

## 3. Design

### 3.1 Machine runs from kpu-run (step 1)

```
kpu-run --distributed gather --shape 32,16,64,32,16 --deploy tests/program/deploy/kpu_dmm_2x2.json \
        --run-dir runs/p4
```

- **What it does:** it generates the program (the `distributed_*` generators: add, gemm, gather,
  broadcast, reduction, transpose, window, append, chained_gemm). L-B runs it, `plan_distributed`
  plans it, and `DmmMachine` runs it with the XUE recorder on.
- **What it writes:** the run directory the debug server reads, the same files the test writes now:
  `run.json` (kind `dmm`), `structure.json` (`machine_structure`), `xue/`, and `dflow/`
  (`machine_dflow`).
- **The test** keeps writing its fixtures through the same function, so the command and the test can
  never drift apart.

**Correct:**
```cpp
// One function, in cycle/system/, used by kpu-run and by the test.
RunDirectory write_machine_run(const DistributedProgram& p, const DeploymentSpec& s, const std::string& dir,
                               const DmmMachine::Options& o = {});
```
**Wrong:** a second copy of the run-directory writer in `kpu_run.cpp`, beside the test's.

### 3.2 Level 2 in the domain-flow debugger (step 2)

- **One page, two machine panels.** The step axis, the transport, the program panel and the
  inspector are shared. The machine panel is the level-1 channel graph for versions 1–6, and the die
  for version 7.
- **The die at level 2:**
  - It is drawn from the run's structure record, which the manifest names by digest and which sits
    beside the record in a run directory, with `common/floorplan.js`, as the Machine view's map.
  - A step lights its process's block: the step's `process` kind and `node`, mapped to the lane
    block its events name.
  - Its channel is drawn from source to destination along the network links that carry it (the
    record's `networks`).
- **Residency:** each L3's slots, filled by the tiles resident at the step, from the program's
  channels and the steps so far (Load into a slot, Release out). This is the same rule as level 1's
  residency, per node.
- **Timed events:** the inspector lists the step's events at L-CA, with their lanes and picosecond
  times, and links each to the Machine view at that event (`?run=<run>&event=<id>`, which opens the
  flow lens).
- **It reads, never executes:** every residency and placement shown is the record's or derived from
  its columns (level 1's invariant 7).

### 3.3 Values at level 2 (step 3)

- **L-B's record of a level-2 run:** `DistributedBehavioral` computes every tile's values. It writes a
  `.dflow` 7 with steps and no events, plus the tile-value tables level 1 uses: `values`, with
  snapshots per step and finals.
- **The comparison:** the L-CA record's values are checked against it per tile (`tile_check`, as at
  level 1). D5 holds: values answer to L-B.

## 4. Implementation Steps

1. **`kpu-run --distributed ... --run-dir`.**
   - `write_machine_run` goes in `cycle/system/`, and `test_cycle_machine_dflow` uses it.
   - kpu-run gets the option and its help, a CTest that runs P4 through the command, and a check
     that the server opens the result in the Machine view.
2. **The domain-flow debugger reads version 7.**
   - A parser for the v7 tables, the die panel (`common/floorplan.js`), a step's process and channel,
     L3 residency per node, and the inspector's events with links to the Machine view.
   - The server links `dflow7` artifacts to it.
   - Tests: the data layer under Node on P4, P1 and P6; and a headless page on a served machine run.
3. **Values at level 2.** L-B's v7 record with tile values, the viewer's value panel for it, and the
   per-tile check of L-CA against it.
   - **3a, built:**
     - `.dflow` 7's value tables (`dflow-v7-level2.md` §2.7);
     - `behavioral_dflow` (`program/csp/distributed_record.hpp`), L-B's record of a run, through a
       per-action observer on `DistributedBehavioral`;
     - `MeshRecordBuilder`, the steps and tiles L-B's and L-CA's records share (`machine_dflow` builds on it);
     - the checker's E7;
     - `kpu-run --run-dir` writing `lb.dflow/` beside the machine run's records.
   - **The L-CA check:** `run_distributed` already compares every tile the machine leaves in L3, L2 and
     DRAM with L-B's, word for word, so L-CA's record carries no values of its own.

## 5. Verification

- **Step 1:** `kpu-run --distributed gather ... --run-dir` writes a run whose `dflow_check.py
  --structure` passes, and whose files are byte for byte the test's for the same program and deck.
  The debug server lists it with the Machine, Floorplan and (after step 2) Domain-flow views.
- **Step 2:** on P4, every step's lit block is a lane its events use. Every channel drawn runs from its
  source's block to its destination's. The residency at every step equals the slots the steps so far
  filled and released.
- **Step 3:** each tile's final values in L-B's v7 record equal L-B's run. L-CA's tiles are within
  tolerance of them (`tile_check`).

## 6. Key Invariants

- **One writer of a machine run.** The command and the test call the same function.
- **The record is not the view.** The domain-flow debugger reads the record, and the residency it
  shows is derived from the record's columns, never simulated.
- **Values answer to L-B.** A level-2 value shown at L-CA is compared with L-B's, never trusted alone.
- **Shared with the RTL:** version 7 stays additive. A v6 record reads as before, and the RTL adopts v7
  when it runs level-2 programs.

## 7. Decisions (approved 2026-11-30, all four as recommended)

| # | Question | Recommendation |
|---|---|---|
| Q1 | Level 2 in the domain-flow debugger: the same page with a second machine panel, or a new page? | **The same page.** The step axis, program and inspector are the same idea at both levels, and one page is what the RTL generator shares |
| Q2 | The level-2 machine panel: the die (`common/floorplan.js`, from the structure record), or a schematic channel graph as at level 1? | **The die.** It is where the actions run, it is already shared with the Machine view, and the floorplan's networks are the channels' paths. A record without a floorplan falls back to the channel graph |
| Q3 | The order of the steps: the command first (step 1), or the viewer first? | **The command first.** Every later view needs runs a user can make, not test fixtures |
| Q4 | Level-2 values (step 3): now, or after the view? | **After.** The view is useful without values, and values need L-B's v7 writer, a C++ change of its own |
