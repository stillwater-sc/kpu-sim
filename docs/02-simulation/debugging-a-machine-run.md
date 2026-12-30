# Debugging a machine run

How to run a program bound to a mesh (`.dcsp`) on the DMM machine at L-CA, check what it recorded, and debug its behaviour
with the debug server:
- its transactions and cycles on the machine's hierarchy (the Machine view);
- the die (the floorplan viewer);
- the program step by step (the domain-flow debugger);
- where each tile is at a time t, what is in it, and what it waited for (the Station view).

The single-L3 subsystem runs (`--memory-subsystem`, `--compute-subsystem`, `--system`) retired with the flat
machine's path (the one-format migration, M3d-2b). A machine run's directory holds each DMA engine's `.mflow`
record, whose views the companion guide, `debugging-a-cycle-core-run.md`, describes.

**A worked example from start to finish:** `docs/getting-started/matmul/README.md` takes one int8 matmul
from `kpu-csp-gen` through `kpu-run`, its checks and these views, and says what a correct run looks like.

**The plans behind this:** `docs/plans/debug-server-hierarchy-views.md` (the Machine view) and
`docs/plans/domain-flow-level2-and-machine-runs.md` (machine runs from kpu-run, and the domain-flow
debugger on mesh programs). `docs/plans/station-view-and-dependency-flows.md` (#1023: the cause edges, the
chain check and the Station view).

Every command below runs from the repository root, against a configured `build/` directory.

```
 kpu-csp-gen --distributed ──► p.dcsp ──► kpu-run --run-dir ──► runs/p/   ──► kpu-debug-server ──► a laptop's browser
 (bound to a mesh)                        (L-B, then L-CA,        run.json        (the runs index)        Machine view
                                           every tile checked)    summary.txt                             floorplan viewer
                                                                  structure.json                          domain-flow debugger
                                                                  xue/   dflow/
```

## 1. Run

A **program bound to a mesh** (`dcsp`) is a set of processes on a DMM mesh's nodes:
- each node's DMA engines, its BlockMovers (`bm.N` … `bm.W` send to a neighbour, `bm.a`, `bm.b` and
  `bm.x` feed its L2, `bm.c` drains it), and its compute tile (`cf`);
- the channels between them, each with its slots.

`kpu-csp-gen --distributed` writes the canonical schedules of the nine pattern classes. You can also
write or edit a `.dcsp` file by hand; `tests/program/csp/distributed/` has small examples.

```bash
cmake --build build --target run csp-gen
mkdir -p runs
./build/tools/csp-gen/kpu-csp-gen --algo gather --distributed --size 32 --tile 16 \
    --target tests/program/deploy/kpu_dmm_2x2.json -o runs/p4.dcsp
./build/tools/kpu-run/kpu-run --program runs/p4.dcsp --deploy tests/program/deploy/kpu_dmm_2x2.json \
    --run-dir runs/p4
```

```
csp 2 gather on dmm2x2 (4 nodes, 10 processes, 14 actions; inputs synthesized)
  L-CA  346.250 ns, 347 kpu cycles, 14 transactions, 14 steps, XUE bins of 1000 ps
  every tile the machine left in L3, L2 and DRAM matches L-B's
  L-B's tile-op trace is not made: tile-op trace of gather: action 0 (G[0,0]): a gather or a scatter has no trace op
  the operational laws hold on all 744 components and links
  DMA engine 0's memory-flow record (mem.mflow) is not written: MflowRecorder: action 0 gathers or scatters; the .mflow record has no form for a gather's or scatter's bursts yet
  L-T1  not timed: L-T1: call add has no cost yet (a vector or a reduction call)
  run directory: runs/p4 (open it with tools/debug-server)
```

A gather is a hard first example: three of its lines say what is not modelled yet, each with the reason.
A matmul's run has none of them (`docs/getting-started/matmul/README.md`, section 2).

**What happens:**
1. L-B, the behavioral model, runs the program first. It is the oracle for values, and its order of the
   actions is the one every record uses.
2. The program then runs on the deployment's `DmmMachine`, cycle by cycle: DRAM, the DMA engines, the
   periphery ring, the mesh, each node's L3, BlockMovers, L2, Streamer, PE array and Combiner.
3. Every tile the machine leaves in L3, in L2 and in DRAM is checked against L-B's.
4. L-B's tile-op trace is replayed against L-B, the machine's counters are checked against the operational laws
   (flow balance, U = XS, N = XR), and L-T1 times the program's tile moves (uncalibrated). Each line says
   when its step does not apply to the program, and why.
5. `kpu-run` exits 0 when all of them match, 1 when the run fails or a tile differs, and 2 on a usage
   error. A failed run is recorded too, so you can debug it.

**The XUE bin:** `--bin-ps <ps>` sets it (default 1000, 1 ns). It is the Machine view's finest time step,
and `xue/` grows as the run's length over it, so give a long run a larger bin.

**The decks:** `kpu_dmm_1x1.json`, `kpu_dmm_2x2.json` and `kpu_dmm_4x4.json` in `tests/program/deploy/`.
`--deploy` takes one deck of one device.

**The patterns** (`kpu-csp-gen --help` has each one's shape and options):

| `--algo` | Pattern | What moves |
|---|---|---|
| `matmul` | P1 | an edge-streamed systolic GEMM: A east, B south, C north, one hop at a time |
| `box3x3` | P2 | a 3×3 box filter with a halo exchange between neighbours |
| `rowsum` | P3 | row sums chained west along each mesh row and broadcast back east |
| `gather` | P4 | rows gathered by an index at the DMA, the mesh moving only the tiles, scattered back |
| `broadcast` | P5 | a vector to every node |
| `add` | P6 | Z = X + Y, both operands streamed into every node |
| `transpose` | P7 | Y = Xᵀ, each tile routed along its row to the diagonal and down its column |
| `chained` | P8 | E = (A·B)·D, the intermediate held in L2 |
| `append` | P9 | a KV-cache decode, a head per node |

**The run directory:**

| File | What it is | Read by |
|---|---|---|
| `run.json` | the command, build, device, status, result and the artifacts' names (kind `dmm`) | the debug server, `check_run_dir.py` |
| `summary.txt` | what `kpu-run` printed | you |
| `trace.tileops` | L-B's tile-op trace: every tile operation, in order, with its tiles, its L3 or L2 slot and the program line that issued it, and the inputs' values; written when its replay reproduced L-B (`tileops-trace-format.md`) | the replay, `kpu-run --program trace.tileops` |
| `structure.json` | the structure record: the machine's block tree (every component and link is a block), the floorplan's rects, and its networks, each link naming the links that carry it; and each block's stations, the places it holds values (its `resources`: L3 and L2 slots, the L1 stream buffers, the PE registers, the Combiner's FIFOs, DRAM, each link's credits), with their capacities (#1023) | the Machine view, the floorplan viewer, the domain-flow debugger |
| `xue/` | the XUE series: each component's and link's counts (cycles, arrivals, completions, busy, idle, stalls by cause, occupancy) per bin (`--bin-ps`, 1 ns by default; `run.json` states it), level 0 of an LOD pyramid that the readers build, and each component's state runs | the Machine view |
| `dflow/` | the `.dflow` version 8 record: the program's text, its actions in L-B's order (the steps), and the machine's transactions (DMA, MESH, BLOCK_MOVE, STREAM, VECTOR, COMBINE, DRAIN), each joined to its step, on its block's lane, in picoseconds; and `causes.bin`, what opened each of their gates: the event that made an operand ready, freed a slot, or ran before it (#1023); and `residencies.bin`, each tile an L3 or L2 slot held, from its arrival to its release, with the events that wrote it and freed it: the slots' occupancy, which xue's counts (#1023) | the Machine view, the domain-flow debugger, `dflow_check.py` |
| `lb.dflow/` | L-B's own record of the run: the same steps, and every tile's values, where each step left it and finally in DRAM | the domain-flow debugger, `dflow_check.py` |
| `counters.json` | every component's and link's counters over the run, the operational laws' input | kpu-run |
| `mem.mflow`, `mem.dma<e>.mflow` | each DMA engine's DRAM commands and bursts, when its recorder can record them | the memory-side debugger and the DRAM views (`debugging-a-cycle-core-run.md`), `mflow_check.py` |
| `tflow/` | L-T1's tile-flow record (version 7), when L-T1 can time the program | the tile-flow viewer, `tflow_check.py` |
| `lt2.tflow/` | L-T2's record (#286): the same run timed at L-T2, a version-7 record that also holds each resource of the deployment and every transaction it performed (read, write, push), when L-T2 ran | the tile-flow viewer's resource rows, `tflow_check.py` (TF15–TF17) |
| `aflow/` | the PE-array dataflow record, when the run asked for it with `--aflow`: each L2 row's read, return, parallel write into its L1 stream buffer and element stream, and every occupied PE register each clock, for node 0 or the nodes named (`aflow-format.md`) | the PE-array view (`/view/array/`, linked from the run and from a `pe_array` block's card in the Machine view); `aflow_check.py`, and `check_run_dir.py` (its shape) |

**A sweep** (#782): `--deploy` given several times runs the program once on each deployment, each a run of its own
(every level, every check against L-B), and ends with a table of what each level gave on each:

```bash
kpu-run --program tests/program/csp2/matmul_int8_8_t4.csp \
    --deploy tests/program/deploy/kpu_dmm_1x1_s1.json --deploy tests/program/deploy/kpu_dmm_1x1.json \
    --deploy tests/program/deploy/kpu_dmm_1x1_pe16.json --run-dir runs/sweep
```

```
sweep: tests/program/csp2/matmul_int8_8_t4.csp on 3 deployments
  deployment       device      L-T1 L-T2 L-CA exit
  kpu_dmm_1x1_s1   dmm1x1_s1     97  234  572    0
  kpu_dmm_1x1      dmm1x1       101  258  512    0
  kpu_dmm_1x1_pe16 dmm1x1_pe16  101  258  492    0
```

- **The run directories:** `runs/sweep/<deployment file's stem>/`, one per deployment. Each is checked as any run's is,
  and the debug server lists them side by side. The table is `runs/sweep/sweep.txt` too.
- **The cells:** L-T1's and L-T2's makespans (uncalibrated cycles) and L-CA's kpu cycles. A level that did not run,
  or was not timed, says so. A failed one reads FAILED, and its run's summary above the table says why.
- **The exit code** is the worst run's. A deployment the program does not fit fails its own run, and the sweep runs
  the rest.
- **Refused in a sweep:** two deployment files with one stem, and the options that name one output
  (`--emit-tileops*`, `--step`).

## 2. Check

Check before you look: a check that fails names what to look at.

```bash
python3 tools/kpu-run/check_run_dir.py runs/p4 --status ok
python3 tools/trace/dflow_check.py runs/p4/dflow --structure runs/p4/structure.json
python3 tools/trace/structure_check.py runs/p4/structure.json
python3 tools/trace/chain_check.py runs/p4
```

- **`check_run_dir.py`**: `run.json` says what ran and how it ended, and every artifact it names is there.
- **`dflow_check.py`**: the transaction record's invariants. Every event joins a step it can carry out,
  and every span lies inside its parent. With `--structure` (E6), every lane is a block of the run, and
  every event is a kind that block can run.
- **`structure_check.py`**: the block tree and the networks. S4 includes each network link's carriers,
  which must be link blocks.
- **`chain_check.py`**: every result's dependency chain, from the cause edges L-CA recorded (`causes.bin`,
  `.dflow` version 8). A result is the Combiner's write of a command's result into L2 (a DRAIN or COMBINE).
  Its chain is complete when, walked back along the data edges, every operand reaches a DMA Load, and
  forward the result reaches its tile's write into L3 and its DMA Store (or the program holds it in L2 to
  the end, `reads 0`). `--results N` also requires N results. It lists the run's **bubbles**: the events
  whose last gate was an order or a credit, opened after their data was ready, so the machine had the data
  and waited. Each has its cost, the wait. Bubbles are reported, not violations. `--verbose` lists every
  chain and bubble, and `--json` is for scripts.

Each exits 0 when everything holds, 1 on a violation, and 2 when it cannot read its input.

## 3. Serve

The machine that ran the simulation usually has no browser. The debug server lists every run and record
under a root and serves them, with the views, on loopback:

```bash
python3 tools/debug-server/kpu_debug_server.py --root runs
```

On the laptop, run `ssh -N -L 8080:localhost:8080 <server>` and open `http://localhost:8080`.

The page is the workbench. Its left pane holds the runs under a database you **Open**: any directory under the root, as a tree.
Select a run and its views fill the centre, one tab a view. The right pane shows the run's result, the command that
wrote it, and its artifacts (`tools/debug-server/README.md`, "The workbench"). The runs as one flat list are at
`/list.html`. The views a run gets:

| What | Opens in |
|---|---|
| a machine run (it has `structure.json` and `xue/`) | **the Machine view**, its own tab |
| its `structure` artifact | **the floorplan viewer** |
| its `dflow` artifact, and any `.dflow` bundle (versions 1 to 8) | **the domain-flow debugger** |
| a machine run with a `dflow` artifact | **the Station view** |
| an `.mflow` record | the memory-side debugger and the four DRAM views (see the companion guide) |

The tree updates as runs appear, change or go. When the selected run is rewritten, a bar offers to reload its views.

## 4. View

### The Machine view: the machine's hierarchy in time

`/view/machine/index.html?run=<run>`. Everything is read from the server's windows of the run, so a run of
a million cycles draws as fast as a short one.

- **The XUE map** (top). The die as the floorplan viewer draws it.
  - Each block is coloured by a statistic over the window shown: U (busy share), X (completions per
    cycle), N (occupancy per cycle), or one stall cause's share.
  - The mesh, credit network and periphery ring are drawn over the blocks, each link shaded and thickened
    by the U of the links that carry it.
  - Zoom with the wheel or + and −, drag to pan, and click a block to select it.
  - Above the map, the time brush shows the whole run. Drag across it to choose the window.
- **The hierarchy timeline.** Rows are the block tree, either by place (die › cluster › L3 tile and
  compute tile › movers, ports, L2, Streamer …) or by layer (DMA engines, L3 tiles, BlockMovers, L2,
  Streamers, PE arrays, Combiners, side by side).
  - A folded row is its subtree rolled up: the strip's height is U, and the colour above it is the
    dominant stall cause.
  - An open block's own resources get a row of their own, so nothing is counted twice.
  - In a narrow enough window, a leaf row shows its state runs (busy, stalled by cause, idle) and its
    transactions.
  - There is one ruler per clock domain (dram, mc, kpu, l2), because a cycle means something different in
    each.
  - Drag to pan, ctrl or cmd and the wheel to zoom, click a label to fold, click a row to select it.
- **The resource card** (right). For the selected row over the window:
  - X, U, S, N and R, computed from counts, so the operational laws hold for any window and any subtree;
  - busy, each stall cause and idle as shares;
  - the latency histogram of its transactions;
  - its children, sortable by any column. Clicking a child selects it: that is how you drill down.
- **The flow lens.** Click a transaction. Its story lights up and everything else dims, in the timeline
  and on the map, where its path is drawn across the blocks:
  - its parent and children;
  - the other transactions of its program step;
  - its tile's other transactions, layer by layer.

  - its causes and effects: the events whose cause edges (`/chain`), walked back, reach it, and those it reaches
    forward. The timeline draws each edge as an arrow from the cause's end to the waiter's start: data solid,
    credit and order dashed, and the gate that opened last, which set the waiter's start, heavier. A record without
    causes (version 7) says so in the panel.

  The lens panel steps along the story (`[` and `]`), zooming to each step. Its edge table lists each edge's gate
  and when it opened; click one to step to its cause.
  `?run=<run>&event=<id>` opens the lens on a transaction directly.
- **Two runs of one program.** `?run=<A>&with=<B>`, or **Compare with** above the map.
  - The map colours each block and link by B less A over the whole runs.
  - The card adds the row's laws in both runs, a histogram of each joined transaction's latency
    difference, the mean latency by kind, and the transactions only one run has.
  - Transactions join by identity (kind, program step, tile, row, beat), not by where they ran.
  - Use it for before and after a change: run the same `.dcsp` on the same deck into two run directories,
    one per build.

### The Station view: where each tile is, at a time t

`/view/stations/index.html?run=<run>`. The machine as its stations, where a tile can be at a time t, and what
it waited for. It reads only the server's windows (`tree`, `stations`, `xue`, `value`, `chain`), the run's
`dflow/` and its `aflow/` manifest: the views draw one model, never one of their own.

- **The mesh** (top, on a mesh of more than one node). Each node with its L3 and L2 fill at t. Click a node
  to open it.
- **The node.** Its stations left to right, the way data flows down: DRAM (the periphery's channels, beside
  every node), the L3 slots, the L2 slots, the L1 lanes (A and B), the PE array, and the Combiner; the
  return path (Combiner → L2 → L3 → DRAM) below them. A slot is free, **filling** (written, not yet ready),
  **ready** (until released), or past its pool's slots. The request and credit queues are a row of their
  own: they hold requests, not tiles.
- **The panel.** Click a slot or a station. It shows the station's capacity and tiles, its occupancy over the
  run (click the strip to move t there), and the values of the tile it holds at t, as L-B computed them
  (hover an element to read it). A station whose values the run did not record says why: the L1 lanes and
  the array are recorded by `aflow/` (`kpu-run --aflow`), and the PE-array link opens them there.
- **The chain.** In the panel, follow a slot's tile, or click any event. The chain pane lists its causes and
  effects, each with the edges into it (data, credit, order, lane) and the gate that opened last. The
  stations and nodes it ran on stay lit and the rest dim. Click an event to go to its start. The pane embeds
  the PE-array view at the array command the chain ran (`aflow/`).
- **Playback.** Play runs t forward at a speed from 1 ns to 10 µs of the run a second. Step by action (the
  next or the last event's start) or by clock (the next or the last edge of a clock domain: kpu, l2, ...),
  with the buttons or the arrow keys; shift takes ten steps, Home and End go to the ends, space plays. Zoom
  shows the mesh, the node, or its PE array at t.
- **The program.** The run's `.dcsp` on the left: the lines of the steps in progress at t lit, those done
  greyed. Click a line to go to its next step's start. The domain-flow debugger draws its program pane with
  the same code (`tools/visualization/common/program.js`).
- **The URL** holds the state (`run`, `t`, `node`, `sel`, `ev`, `zoom`), so a link opens the moment it shows.

### The floorplan viewer: the die

`/view/floorplan/index.html?structure=<url>`. The structure record's die, its blocks by kind, and each
network as a layer with show/hide and opacity. It also shows the die's area breakdown, a block
inspector, and **Compare with…** for a second record. It reads the model's records and, converted, the
RTL generator's (`tools/trace/structure_from_floorplan.py`).

### The domain-flow debugger: the program, step by step

`/view/domainflow/index.html?bundle=<url>`. One step is one action of the program, in L-B's order.

**A mesh program's record** (a machine run's `dflow/`):
- **The program:** the `dcsp` text, with the step's line lit and the lines of steps already taken
  greyed. Click a line to go to its action's step.
- **The machine:** the die, with the blocks that carry out the step lit. A transaction on a block the
  floorplan does not place (a Streamer, a Combiner) lights its compute tile.
- **Residency after the step:** every L3 and L2 slot that holds a tile, with the reads left before it is
  freed (`held` for a `reads 0` slot). It is read from the program's own text in L-B's order: each action
  names the slot it writes, the reads that release it, and the slots it reads. A place where the program
  and the record disagree is listed in red.
- **Its transactions:** each with its lane, its start and end in ns, and a link to the Machine view's
  flow lens on it.
- **The tile's values:** a heatmap of the step's tile where the step left it (hover an element to read
  it), or its final value in DRAM. They come from L-B's record. Viewing the machine run's `dflow/`, the
  debugger takes them from `lb.dflow/` beside it, whose steps are the same.
- Step with the arrow keys, Home and End, or **run to next** an action of one kind.

**A flat-machine program's record** (version 6: the RTL's, or the checked-in records in `tests/fixtures/v6`, which
kpu-sim's retired flat path wrote) shows one tile program's channels, its L3 slots, L2 and fabric, with tile values. Its
own README is `tools/visualization/domainflow/README.md`.

## 5. Two ways in

**Following one transaction: how the machine works.**
1. Open the run in the domain-flow debugger and step to the action you care about. P4's step 6, for
   example, is `push G[1,0] from l3[0]:2 to l3[1]:0`: the die lights `l3[0]/bm[1]`, and the residency
   shows G[1,0] arriving in `l3[1]` slot 0.
2. Click its transaction's **machine view** link. The flow lens shows G[1,0]'s whole story: the gather
   that loaded it into `l3[0]` (DMA), the hop east (MESH), the feed into `l2[1]` (BLOCK_MOVE), and the
   vector add that reads it (VECTOR). The add's result is another tile, Z[1,0], with a story of its own:
   click its drain to follow it back west to the scatter.

**Following a tile through the stations: M7.** Rung M7 of the movement ladder,
`tests/program/ladder/m7_pass_collect.dcsp`, is one tile's whole path on one node: A[0,0] loaded into L3 slot 1, fed
into L2 slot 0, rows 3 and 9 streamed into A lanes 5 and 6, passed across the array, collected through ReLU into L2
slot 1, drained to L3 slot 2, and stored as Y[0,0]. Record it and check its chain:

```bash
build/tools/kpu-run/kpu-run --program tests/program/ladder/m7_pass_collect.dcsp \
    --deploy tests/program/deploy/kpu_dmm_1x1.json --run-dir runs/m7 --aflow on
python3 tools/trace/chain_check.py runs/m7 --results 1
```

`chain_check` reports 1 result, complete, and 1 bubble of 1 ns: the second row's STREAM waited one clock behind
the first's on the Streamer. Open `/view/stations/index.html?run=m7` and:
1. Press → to step by action. The first press stops at 625 ps, where the store's DMA event opens (it waits for
   its tile). At the second, 66 ns, the Streamer's first row starts, and the program pane lights
   `stream A[0,0] row 3`; L3 slot 1 and L2 slot 0 are ready, holding A[0,0]. Click L2 slot 0: the panel shows
   A[0,0]'s values and its occupancy.
2. **Follow** the slot's tile. The chain of the BLOCK_MOVE that wrote it has 1 cause (the DMA Load) and 6
   effects, the two STREAMs, the pass, the Combiner's collect, the drain and the store, down to DRAM.
3. Click the collect (DRAIN, the Combiner, 182 to 184 ns). Its 5 causes are the Load, the feed, the two rows
   and the pass; the edges into it say what opened last: the pass's data at 182 ns. The PE-array pane shows the
   pass, the command the chain ran.
4. Step on. Y[0,0]'s L2 slot 1 fills from 188 ns, after the collect's event ends at 184 ns: the residency starts
   when the tile is written, which is the record's timing, not the view's. Then L3 slot 2, and the store at
   222 ns.

**Following the 2 × 2 matmul.** `docs/getting-started/matmul/README.md`, rung 3, records the 2 × 2 mesh run
(`runs/matmul/mesh2x2`). `chain_check.py runs/matmul/mesh2x2 --results 24` reports 24 results, all complete,
and 28 bubbles costing 4.1 µs in all: 24 behind a credit (a BlockMover feeding A or B, waiting for the Streamer's read to free its L2 slot)
and 4 behind order (a B tile waiting for the one before it on the same BlockMover). Open the Station view on it:
1. The mesh shows the four nodes' L3 and L2 fill. Click cluster[0].
2. Play at 100 ns/s: A and B's tiles fill L3 and L2, and C[0,0]'s partial results move through the Combiner.
   Pause near 157 ns and click the Combiner's DRAIN of C[0,0]: its chain reaches back to the DMA Loads of
   A[0,0] and B[0,0], and forward through the next K step's partials (the DRAINs at 282 ns and 538 ns) to the
   drain into L3 and the store.
3. Click a node in the mesh to see another node's tiles at the same t, or zoom to the array to see the
   command running there.

**Finding where the time goes: drill down.**
1. Open the run in the Machine view, with the map coloured by U over the whole run. The busy blocks stand
   out, and so do the idle ones.
2. Colour by a stall cause to see where that cause concentrates.
3. Click a block. The card shows its X, U, S, N, R and stall shares; sort its children by U or a stall
   column, and click the worst to go down a level.
4. Narrow the window on the time brush to where the strip shows the trouble, until the rows show state
   runs and transactions, and click a transaction to see what it waited for.

## 6. When something is wrong

Start with the simplest run that shows it: the 1×1 deck before the 2×2, one tile before many. Then find
the first rung where the records diverge.

1. **A tile differs from L-B's.** `kpu-run` names the slot or the stored tile (`l3[1]:0 should hold
   G[1,0]`, `DRAM: stored Z[0,0] differs from L-B's`). Find the actions that wrote and read that slot in
   the domain-flow debugger, then their transactions in the Machine view.
2. **The run does not finish.** `kpu-run` reports how far it got (`did not finish: stopped at …`), and the
   records up to that point are written. In the Machine view, the stalled rows show what each component
   was waiting for. The domain-flow debugger's residency shows what each slot still held.
3. **A check fails.** Its message names the event, step or block. `?run=<run>&event=<id>` opens the
   Machine view's lens on an event.
4. **It is slow but correct.** Use the drill-down above. To measure a change, compare the run before it
   with the run after it.

## 7. Not yet

- **L-T1 in the two-run compare.** L-T1 times csp 2 programs and writes `tflow/`, which the tile-flow viewer
  opens, but it is uncalibrated and computes no values yet (#795). The Machine view's compare joins two L-CA
  runs; an L-CA against L-T1 compare waits for L-T1's calibration.
- **Values in the L1 lanes and the array without `aflow/`.** A machine run records them only with
  `kpu-run --aflow`, and the PE-array view draws them. The Station view says so on those stations.
