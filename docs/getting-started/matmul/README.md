# Matmul end to end: a csp 2 program, its runs at L-B and L-CA, its records and its views

This guide takes one int8 matmul, C = A · B, through kpu-sim from start to finish:
1. write the program with `kpu-csp-gen`;
2. run it with `kpu-run`, at L-B (values) and L-CA (cycles), with L-T1 alongside;
3. read the run directory the run writes;
4. check it: kpu-run's own checks, the record checkers, and an independent check of the answer, the
   partial sums, the dataflow and the order of the machine's transactions;
5. look at it in the debug server's views, and know what a correct run looks like there;
6. climb from one tile on one node to a ragged matmul on a 4 × 4 mesh, with bias and accumulate.

Why it matters: L-CA is meant to be the reference the RTL is checked against. A reference is only
useful if you can see, and check, that it does what the architecture says. That is what this guide
teaches. Section 7 says what is already matched to the RTL and what is not yet.

Every command runs from the repository root, against a configured `build/` directory. Every run in this
guide is also a CTest (section 9), so the commands keep running and keep passing their checks. The
figures quoted from the outputs (cycles, actions, counts) are this release's, and may move with the model.

```
 kpu-csp-gen ──► mm.csp ──► kpu-run --run-dir ──► runs/matmul/<run>/ ──► checkers ──► kpu-debug-server ──► browser
 (--algo matmul,            L-B: the values         run.json                check_matmul.py   (the runs index)   domain-flow debugger
  --target <deck>)          L-CA: the cycles        summary.txt             check_run_dir.py                     Machine view
                            L-T1: tile moves        lb.dflow/ dflow/        dflow_check.py                       occupancy viewer
                            every tile checked      tflow/ xue/             tflow_check.py ...                   tile-flow viewer
                            against L-B             structure.json                                               floorplan viewer
                                                    mem*.mflow  counters.json
```

**Two authorities** (ADR 0002, ADR 0006). **Values answer to L-B**, the behavioral model: it executes every
action of the program and computes every tile. **Timing answers to L-CA**, the cycle core: the
`DmmMachine`, every component on its own clock, moving real bytes. L-CA computes values too, and kpu-run
checks every tile it leaves in L3, L2 and DRAM against L-B's. A level that timed without computing would
be unvalidated, not cheap.

## 0. Build

```bash
cmake --build build --target csp-gen run
mkdir -p runs/matmul
```

## 1. Generate the program: one tile on one node

Start with the smallest matmul there is: one 16 × 16 tile of A, one of B, and one of C, on a 1 × 1
mesh (one node). Start here when something is wrong, too (section 8).

```bash
build/tools/csp-gen/kpu-csp-gen --algo matmul --size 16 --tile 16 \
    --target tests/program/deploy/kpu_dmm_1x1.json -o runs/matmul/one_tile.csp
```

`--algo matmul` writes P1, the edge-streamed systolic schedule. `--target` is the deployment deck: the
mesh (`array.rows`, `array.cols`), each node's L3 and L2 slots, its 64 × 64 PE array, its DMA engines and
DRAM. A matmul is int8 × int8 into int32 by default, as the KPU's MAC and the kpugen RTL compute it. The
program is checked against the deck before it is written, and a schedule that does not fit is refused
with the reason.

The whole program:

```
csp 2
program matmul machine mesh(1x1) {
  tensor A[16,16] int8 tile 16x16 in;
  tensor B[16,16] int8 tile 16x16 in;
  tensor C[16,16] int32 tile 16x16 out;

  channel in0 : dma[0, 0] -> l3[0] slots 0, 1, 2, 3;
  channel fa0 : bm.a[0] -> l2[0] slots 0;
  channel fb0 : bm.b[0] -> l2[0] slots 1;
  channel cc0 : cf[0] -> l2[0] slots 2;
  channel dc0 : bm.c[0] -> l3[0] slots 4, 5;
  channel st0 : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    load A[0,0] to l3[0]:0 reads 1 via in0;
    load B[0,0] to l3[0]:2 reads 1 via in0;
    store C[0,0] via st0;
  }
  process bm.a[0] { feed A[0,0] from l3[0]:0 to l2[0]:0 reads 1 via fa0; }
  process bm.b[0] { feed B[0,0] from l3[0]:2 to l2[0]:1 reads 1 via fb0; }
  process cf[0]   { call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l2[0]:2 reads 1 via cc0; }
  process bm.c[0] { drain C[0,0] from l2[0]:2 to l3[0]:4 reads 1 via dc0; }
  process bm.N[0] { push C[0,0] from l3[0]:4 to dma[0, 0] via st0; }
}
```

(The generator writes each process over several lines; they are folded here.)

How to read it:
- **Tensors** are the operands in DRAM, tiled. Each has its number system and whether it is an input,
  an output or both.
- **Channels** are the credits. A channel names a sender, the buffer it fills, and the slots it may
  fill. A sender pushes only into a slot that is free: that is the credit-based dataflow of
  `docs/01-architecture/kpu-execution-model.md`. There are no caches anywhere: L3 and L2 are buffers,
  and every tile's placement is written in the program.
- **Processes** are the machine's movers, each with its actions in order:
  - the DMA engine `load`s A and B from DRAM into L3 slots, and later `store`s C;
  - the BlockMovers `bm.a` and `bm.b` `feed` A and B from L3 into L2;
  - the compute tile `cf` `call`s the gemm on the two L2 slots, into C's slot in L2;
  - `bm.c` `drain`s C from L2 back into L3;
  - `bm.N` `push`es C out of the node's north port to the DMA engine, which stores it.
- **`reads N`** is how many times the tile is read before its slot's credit is returned. A slot is
  freed by being read, never evicted.

### Which way the operands go

P1 is the same orientation at both scales: the mesh's nodes, and the PEs inside each node's array.

| Operand | Enters at | Moves | In the PE array (`include/sw/kpu/cycle/compute/pe_array.hpp`) |
|---|---|---|---|
| A | the west edge | east | row i of A streams west → east along PE row i |
| B | the north edge | south | column j of B streams north → south down PE column j |
| C (the result) | | north | each PE(i, j) accumulates C[i, j], output-stationary; results leave by the north edge |
| an init (bias D, bias row b, or the old C) | the north row of the mesh | south | it enters the array's **south** edge and climbs each column to its PE |

So C[0,0] is in PE(0,0), as in the RTL: PE(i,j) multiplies its k-th pair at clock s + 1 + i + j + k.
The generator's help says "A east, B south, C north": that is the direction each one **travels**, not
the edge it enters at. Section 5's PE-array view shows it on the run, a clock at a time.

## 2. Run it

```bash
build/tools/kpu-run/kpu-run --program runs/matmul/one_tile.csp \
    --deploy tests/program/deploy/kpu_dmm_1x1.json --run-dir runs/matmul/one_tile --aflow on
```

```
csp 2 matmul on dmm1x1 (1 nodes, 6 processes, 8 actions; inputs synthesized)
  L-CA  286.875 ns, 287 kpu cycles, 8 transactions, 8 steps, XUE bins of 1000 ps
  every tile the machine left in L3, L2 and DRAM matches L-B's
  L-B's tile-op trace (19 ops) replays to L-B's values
  the operational laws hold on all 306 components and links
  aflow: 1 node, 1.0 MB
  L-T1  makespan 166 cycles, 11 tile moves and computes, 1 chains (uncalibrated)
  L-T1's values, applied in its timed order, match L-B's in every slot and in DRAM
  L-T2  makespan 251 cycles, 465 resource transactions in 11 tile moves and computes (uncalibrated)
  L-T2's busiest resources: memory[0] 35.9%, dma[0, 0] 25.5%, l3[0].bank[0] 25.5%
  L-T2's values, applied in its timed order, match L-B's in every slot and in DRAM
  run directory: runs/matmul/one_tile (open it with tools/debug-server)
```

What happened, in order:
1. **The inputs.** A and B are synthesized from a fixed seed, so every run of the program sees the same
   values. `--inputs <values.tileops>` gives your own.
2. **L-B** ran the program and computed every tile. Its order of the actions is the one every record uses.
3. **L-CA** ran the program on the deck's `DmmMachine`, cycle by cycle: DRAM and its controller, the
   DMA engine, the L3 and its BlockMovers, the L2, the Streamer, the 64 × 64 PE array, and the Combiner.
   One C tile took 287 cycles of the 1 GHz KPU clock.
4. **"every tile the machine left in L3, L2 and DRAM matches L-B's".** The cycle core's tiles,
   compared with L-B's, every element.
5. **"L-B's tile-op trace replays to L-B's values".** L-B wrote the run as a tile-op trace (the tile-level
   instructions), and replaying that trace reproduced L-B bit for bit. The trace is `trace.tileops` in the
   run directory (section 4 reads it).
6. **"the operational laws hold".** Every component's and link's counters obey flow balance, U = XS
   and N = XR. A timing model whose counters break these is accounting wrongly, whatever its makespan.
7. **"aflow: 1 node, 1.0 MB".** `--aflow on` recorded node 0's L1 stream buffers and PE array, every
   clock, into `aflow/` (section 5 reads it). Without it, nothing is recorded and the run is unchanged.
8. **L-T1** moved whole tiles under the same credits and reports a makespan. It is **uncalibrated**:
   don't compare its 166 cycles with L-CA's 287. It applies L-B's values in its own timed order, and
   every slot and DRAM must come out as L-B's.
9. **L-T2** runs L-T1's schedule with each tile move split into 64-byte blocks, read and written on the
   deck's resources (DRAM channels, the DMA engine, the L3 and L2 banks, the BlockMovers, the NoC links,
   the Streamers) and pushed into the compute tile. It reports its makespan and its three busiest resources
   (their time on their ports over the makespan's), and checks its values as L-T1 does. It is uncalibrated too.
   `--level resource-transactional` runs it alone beside L-B; `--level` names any one level
   (`behavioral`, `block-sequential`, `resource-transactional`, `cycle-accurate`), and every level runs by default.

kpu-run exits 0 when everything matches, 1 when the run fails or a tile differs, and 2 on a usage error.
A failed run still writes `run.json`, with the reason, and the records written before it failed. When
the machine itself throws, that can be `run.json` and `tflow/` alone, with no machine records to view.

## 3. The run directory

| File | Level | What it is | Read by |
|---|---|---|---|
| `run.json` | | the command, the build, the deck, the status and the result's counts (`data_errors`, `replay_errors`, `law_errors`) | the debug server, `check_run_dir.py`, `check_matmul.py` |
| `summary.txt` | | what kpu-run printed | you |
| `trace.tileops` | L-B | the **tile-op trace**: every tile operation L-B executed, in order, each naming its tiles, its L3 or L2 slot and the program line that issued it, with the inputs' values. Written when its replay reproduced L-B | the replay, `kpu-run --program trace.tileops`, you |
| `lb.dflow/` | L-B | the program's steps in L-B's order, the residency after each, and **every tile's values**: where each step left it, and finally in DRAM | the domain-flow debugger, `check_matmul.py` |
| `dflow/` | L-CA | the same steps, and the machine's **transactions**, each on its block's lane, in picoseconds: `DMA`, `MESH`, `BLOCK_MOVE`, `STREAM` (the Streamer firing a gemm), `DRAIN` (the Combiner writing the result into L2) | the domain-flow debugger, the occupancy viewer, the Machine view, `dflow_check.py`, `check_matmul.py` |
| `xue/` | L-CA | every block's and link's activity per time bin: busy, stalled by cause, idle, occupancy | the Machine view |
| `counters.json` | L-CA | every component's and link's counters over the run: the operational laws' input | kpu-run |
| `structure.json` | the machine | the block tree, each block's place on the die, and the networks | the floorplan viewer, the Machine view, `structure_check.py` |
| `mem.mflow`, `mem.dma<e>.mflow` | L-CA | each DMA engine's DRAM commands and bursts | the memory-side debugger and the DRAM views, `mflow_check.py` |
| `tflow/` | L-T1 | where every tile was, and when, station by station | the tile-flow viewer, `tflow_check.py` |
| `aflow/` | L-CA | with `--aflow`: each L2 row's trip into its L1 stream buffer (read, return, parallel write, stream), and every PE register and edge crossing, each clock (`docs/02-simulation/aflow-format.md`) | the PE-array view, `aflow_check.py` |

## 4. Check it

Check before you look: a check that fails names what to look at.

```bash
python3 tools/kpu-run/check_run_dir.py runs/matmul/one_tile --status ok
python3 tools/trace/dflow_check.py runs/matmul/one_tile/dflow --structure runs/matmul/one_tile/structure.json
python3 tools/trace/structure_check.py runs/matmul/one_tile/structure.json
python3 tools/trace/tflow_check.py runs/matmul/one_tile/tflow
python3 tools/trace/mflow_check.py runs/matmul/one_tile/mem.mflow --summary
python3 tools/trace/aflow_check.py runs/matmul/one_tile/aflow --summary
```

- **`check_run_dir.py`**: `run.json` says what ran and how it ended, and every artifact it names is there.
- **`dflow_check.py`**: every transaction joins a step it can carry out, every span lies inside its
  parent, and (with `--structure`) every lane is a block of this machine.
- **`structure_check.py`**: the block tree and the networks are consistent.
- **`tflow_check.py`**: L-T1's record is consistent.
- **`mflow_check.py`**: the DRAM's timing invariants hold. `--summary` says what the memory did:

  ```
    run: 459 cycles; 3 requests (2 loads, 1 stores, 0 fills), 24 bursts (8 reads, 16 writes)
    pages: 23 hits, 1 empty, 0 conflicts; hit rate 95.8%; 24.0 RD/WR per ACT
  ```

  Those cycles are the memory controller's (1.6 GHz): 459 of them are the 287 ns of the run.
- **`aflow_check.py`**: the PE array's record holds to the machine's orientation and to conservation: A
  moves east from the west edge and B south from the north edge, one PE a clock; every A meets its B, or
  its product is padded (A passing columns with no B, past column 15 here); each L1 stream buffer streams one element a clock; and every L2 row is back from L2 by its write.
  It also checks the values: each element keeps its value from its L2 row to every PE it passes, and each
  accumulator's partial sum is the int8 into int32 MAC of the A and B its PE held.
  `--summary` says how close the L2 came to starving the array, and the number systems it checked:

  ```
    node 0: 32 rows, narrowest slack 6, 0 seamless writes, 0 bubbles (0 clocks); values int8 into int32
  ```

Each exits 0 when everything holds, 1 on a violation, and 2 when it cannot read its input.

### The independent check: `check_matmul.py`

kpu-run compares L-CA with L-B. That would pass a bug they share, such as a MAC that rounds through
fp32 in both. So check L-B itself, from its record, with nothing from the simulator's arithmetic:

```bash
python3 docs/getting-started/matmul/check_matmul.py runs/matmul/one_tile
```

```
  ok    status: matmul on dmm1x1, 287 kpu cycles at L-CA
  ok    inputs: 4 copies of input tiles equal DRAM
  ok    answer: C = A . B over 1x1 tiles of C, K in 1 tiles
  ok    partials: 1 partial sums, one a gemm, each init + the next k
  ok    dataflow: C result north x1
  ok    order: 5 uses, each after its tile arrived, was fed or was written
every check holds
```

| Check | What it proves |
|---|---|
| `status` | the run finished, and kpu-run found no differing tile, no replay error and no broken law |
| `inputs` | every copy of A and B, wherever a step left it, equals its DRAM original: moving a tile never changes it |
| `answer` | C = init + A · B in Python's exact integers (wrapped to int32, as the MAC wraps) |
| `partials` | each C tile's partial sums, one a gemm, in L-B's record and in order: the first starts from the init and never from an earlier tile's result, and each later one adds the next k, none skipped and none repeated |
| `dataflow` | every push is one hop, in its operand's direction (the table in section 1) |
| `order` | in L-CA's record, every tile is used only after it arrived, compared by when each transaction **ends** for a push, feed, drain or store (a span starts when its process reaches the action, waiting included, so its start says nothing about the data) and by when a gemm **fires** for what it reads. A move whose data started before its tile arrived, but ended after, passes: the record has no per-row times at this level. In full: a push or feed after its tile reached that L3, a gemm after every slot it reads (A, B, an init) was fed, a merge into C after the previous merge into it ended, a drain, push or store of C after the gemm that last wrote it, a store after C reached the L3 it leaves from, and a refill of an L2 slot after the gemm reading its previous tile fired. A gemm's DRAIN comes after it fired, the last gemm into each C has one, and every step has its transaction |

`--init <mode>` asserts which init the run should have, and fails when the program's operands say
otherwise.

The checker is itself tested: `test_check_matmul.py` breaks a clean run one way at a time (a C tile off
by one, an input changed in L2, two partial sums swapped, a first merge starting from another tile's
result, an A tile pushed south, a gemm fired before its A or its B was fed, a merge overlapping the one
before it, a C tile stored before it reached L3, an L2 slot refilled too early, a gemm with no
transaction, a chain whose last gemm never drains, a DRAIN before its gemm fired, a wrong `--init`) and expects the check that names the fault to fail.

### The tile-op trace: the run as tile operations

`trace.tileops` is the run written as what L-B did to each tile, one line an operation, in the order it ran
the program (the format: `docs/02-simulation/tileops-trace-format.md`). The one-tile run's 19 operations,
less the values:

```bash
grep '^OP ' runs/matmul/one_tile/trace.tileops
```

```
OP kind=L3_LOAD out=A:0,0 l3=0 slot=0 bank=0 label="line 15"
OP kind=L3_MOVE out=A:0,0 l3=0 slot=0 bank=0 label="line 21"
OP kind=L3_RELEASE out=A:0,0 l3=0 slot=0 bank=0 label="line 21"
OP kind=L2_STAGE out=A:0,0 l2=0 slot=0 label="line 21"
OP kind=L3_LOAD out=B:0,0 l3=0 slot=2 bank=0 label="line 16"
OP kind=L3_MOVE out=B:0,0 l3=0 slot=2 bank=0 label="line 25"
OP kind=L3_RELEASE out=B:0,0 l3=0 slot=2 bank=0 label="line 25"
OP kind=L2_STAGE out=B:0,0 l2=0 slot=1 label="line 25"
OP kind=FEED in=A:0,0 port_kind=input port="West" label="line 29"
OP kind=FEED in=B:0,0 port_kind=input port="North" label="line 29"
OP kind=MATMUL_ACCUM in=A:0,0;B:0,0 out=C:0,0 label="line 29"
OP kind=DRAIN out=C:0,0 port_kind=output port="North" label="line 29"
OP kind=L2_RELEASE out=A:0,0 l2=0 slot=0 label="line 29"
OP kind=L2_RELEASE out=B:0,0 l2=0 slot=1 label="line 29"
OP kind=L2_STAGE out=C:0,0 l2=0 slot=2 label="line 29"
OP kind=L2_RELEASE out=C:0,0 l2=0 slot=2 label="line 33"
OP kind=L3_WRITEBACK out=C:0,0 l3=0 slot=4 bank=0 label="line 33"
OP kind=L3_STORE out=C:0,0 l3=0 slot=4 bank=0 label="line 37"
OP kind=L3_RELEASE out=C:0,0 l3=0 slot=4 bank=0 label="line 37"
```

It is the order and the placement, with no times: A and B loaded into L3 slots 0 and 2, moved to L2
slots 0 and 1, fed into the fabric for the gemm at line 29, C drained into L2 slot 2, written back to
L3 slot 4 and stored. Compare it with the one-tile transaction table in section 5, which has the same
steps with L-CA's times. On a larger run, follow one tile with `grep 'C:1,0' trace.tileops`. Replay the trace
on its own with `kpu-run --program runs/matmul/one_tile/trace.tileops`.

The ports are the PE array's edges: A is fed in on `West`, B on `North`, and C drains out of `North`,
the edge the array's results leave by. A bias or an old C, when the gemm has one, is fed in on `South`.

## 5. Look at it

The machine that ran the simulation usually has no browser. Serve the runs from it:

```bash
python3 tools/debug-server/kpu_debug_server.py --root runs
```

On your laptop, run `ssh -N -L 8080:localhost:8080 <server>` and open `http://localhost:8080`. The index
lists each run with its status and deck. Each record's name links to its raw files; the bracketed link
beside it opens it in a view: `[domainflow]`, `[occupancy]`, `[tileflow]`, `[floorplan]` or `[array]`, and
the run's `[machine view]`.

### What a correct one-tile run looks like

L-CA's transactions for the one-tile run, from its `dflow/` (times in ns; the KPU clock is 1 GHz, so they
are KPU cycles too):

| Transaction | Lane | Start | End | Action |
|---|---|---:|---:|---|
| `DMA` | `mc[0]/dma[0]` | 0.0 | 21.9 | load A[0,0] into l3[0]:0 |
| `DMA` | `mc[0]/dma[0]` | 0.6 | 31.9 | load B[0,0] into l3[0]:2 |
| `BLOCK_MOVE` | `l3[0]/bm[4]` | 0.0 | 60.0 | feed A[0,0] into l2[0]:0 |
| `BLOCK_MOVE` | `l3[0]/bm[5]` | 0.0 | 72.0 | feed B[0,0] into l2[0]:1 |
| `STREAM` | `cf[0]/streamer` | 78.0 | 127.0 | the gemm fires: A and B rows read from L2 into the array's L1 lanes |
| `DRAIN` | `cf[0]/combiner` | 145.0 | 176.0 | the Combiner writes C[0,0] into l2[0]:2 |
| `BLOCK_MOVE` | `l3[0]/bm[7]` | 0.0 | 237.0 | drain C[0,0] into l3[0]:4 |
| `DMA` | `mc[0]/dma[0]` | 1.2 | 287.5 | store C[0,0] |

How to read it:
- **A transaction ends at the clock edge after its last cycle.** The store's last memory-controller cycle
  (1.6 GHz) starts at 286.875 ns, so it ends at 287.5 ns. kpu-run reports the last edge the simulation
  took, 286.875 ns.
- **A span starts when its process reaches the action**, waiting included. Every BlockMover's first
  action is reached at 0, so its span shows the wait for its tile and its credit, then the move.
  Read the ends, and the order they come in.
- **The order is the program's dataflow:** the loads end before the feeds that read them, both feeds
  end before the gemm fires (the Streamer waits for both tiles' tile-ready tokens), the Combiner writes C
  after the array drains its results north, and the drain and store follow. Nothing moves before its
  credit and its data are both there. `check_matmul.py`'s `order` check is this, for every tile.
- **The clocks differ.** The record's clocks are `dram` (3.2 GHz), `mc` (1.6 GHz), `kpu` (1 GHz) and
  `l2` (250 MHz). Moving a tile into or out of the L2 runs at the L2's pace, through its banks.

### The domain-flow debugger: the program, step by step

Open the `[domainflow]` link beside the run's `dflow` (L-CA) or `lb_dflow` (L-B) record. One step is one
action, in L-B's order.
- **The program**, with the step's line lit.
- **The die**, with the blocks that carry out the step lit.
- **The residency after the step:** every L3 and L2 slot holding a tile, and the reads left before its
  credit returns. After A[0,0]'s load, it is in `l3[0]:0` with 1 read to go. After its feed, that read
  is spent and the slot is free.
- **The step's transactions** (L-CA's record), each linking to the Machine view's flow lens.
- **The step's tile as a heatmap.** Hover an element to read it, or press `final` for its value in DRAM.

What to look for: each tile in the slot the program names, each slot freed after its last read, and on a
larger run, C's heatmap changing at each merge.

### The Machine view: the machine's hierarchy in time

Open the run's `[machine view]`.
- **The map:** the die, each block coloured by how busy it was. On the one-tile run almost everything is
  idle: one DMA engine, a few BlockMovers, one Streamer, one PE array and one Combiner do the work.
- **The hierarchy timeline:** the block tree in time, one ruler per clock domain. In a narrow window a
  leaf row shows its state runs (busy, stalled on a credit, on data, idle) and its transactions.
- **The flow lens:** click C[0,0]'s store. Its whole story lights up: the loads of A and B, the feeds,
  the gemm's stream, the Combiner's drain, the drain to L3, the store.

### The occupancy viewer and the tile-flow viewer

- **The occupancy viewer** (`[occupancy]` beside `dflow`, the timed record): one lane per process and one per L3 and L2 slot,
  each slot lane showing the tiles it held, from the transaction that filled it to the credit that freed
  it. C's slot in L2 is held from the gemm that opens it to the drain.
- **The tile-flow viewer** (`[tileflow]` beside `tflow`, L-T1's record): where every tile was and when, on the floorplan and
  as station swimlanes. L-T1 is uncalibrated, so read it for the order of moves, not their times.

### The PE-array view: which way the operands go, on the run

Open `[array]` beside `aflow`, or the Machine view's card for the `pe_array` block, or the `array` link
beside the `STREAM` event in the domain-flow debugger (the gemm's step). It is node 0's array, from the
record: nothing in it is modelled by the view. Opened from the `STREAM` event, the gemm's rows are outlined,
and `domain flow` in the bar goes back to its step.

![The PE-array view on the one-tile run at clock 140](img/array-view-one-tile.png)

- **The array schedule** (top, a version-3 record): the whole run's commands, each one's tile drawn from its first
  element entering the array to its last, and before it, in yellow, the clocks it waited past its own pace, labelled
  with what it waited on (an operand's tile not yet in L2, its result slot, the drain rule). Under it, a strip per PE
  row shows its useful products each clock. Hover a tile for its fire and its wait, and click it to move the clock to
  its fire. A gap between two tiles is a bubble, and the label says why. On the one-tile run there is one tile.
- **The L1 stream-buffer schedule** (below it): one row per L1 lane, A's 16 then B's 16 (the other 96 lanes
  are idle on a 16 × 16 tile; tick `idle lanes` to see them). Each L2 row is one transaction: read from
  L2 (grey), back and waiting (yellow, its slack), written into the stream buffer in one clock (black),
  and streamed one element a clock (blue for A, orange for B).
- **The array** (below): the A stream buffers at the west edge, the B stream buffers at the north edge,
  and each PE's registers. Results leaving the north edge are drawn above it.

The three clocks to look at (pick them from `jump`):

| Clock | What happens | Where to look |
|---:|---|---|
| 114 | **command 0's first product**: A[0][0] and B[0][0] meet in PE(0, 0), the north-west corner | A enters from the left, B from the top. Nothing enters at the south edge: this run has no init |
| 129 | **the first result out**: C[0][0] leaves the north edge of column 0 | results go north, the way B came in, not out of the south edge |
| 159 | **the last product**: PE(15, 15) multiplies its k = 15 pair | the wavefront has crossed the 16 × 16 tile diagonally |

They are the RTL's clocks. The gemm fires at a = 78 (the `STREAM` in section 5's table): lane m's L2 row
is read at a + 1 + m and written into its stream buffer 32 clocks later, at a + 33 + m, the array's read
delay. So the writes make a staircase, one lane a clock, which is the array's skew. Lane 0 streams its
first element at 112, it enters the west edge at s = 113, and then:
- PE(i, j) multiplies its k-th pair at s + 1 + i + j + k: 114 for PE(0, 0) and k = 0, 159 for PE(15, 15) and k = 15;
- column j carries row i's result out at s + K + j + 2i: 129 for row 0 on column 0.

**The slack** is how long a row waited between coming back from L2 and its write: the L2's margin. Its
narrowest, 6 clocks on lane A1, is outlined in red, and it is `aflow_check.py`'s summary number. A row
that came back after its write clock would be a fault, and the `[array]` link would open at it (the
Machine view's link opens at its own cursor's time instead).

At clock 140 (the screenshot), A's first element has crossed 26 columns of row 0, B's has come 26 rows
down column 0, and the first results are leaving north. A keeps moving east past column 15, and B south past row 15, through
PEs that hold nothing to multiply: the tile is 16 × 16 on a 64 × 64 array.

**The values.** Tick `values` and widen `PE size` until the numbers fit: each slot prints the number it holds,
A and B as int8 and the accumulator as an int32 sum. Hover a PE for its slots' values and its accumulator's
partial sums, one per product back to k = 0; hover a stream buffer for the elements it has still to stream.
At clock 159, PE(15, 15)'s last partial sum is C[15][15], the number that leaves the north edge of column 15
15 clocks later, the same number `check_matmul.py` checks.

`docs/02-simulation/debugging-a-machine-run.md` covers the views in depth.

## 6. Climb the ladder

Each rung adds one thing. Run it, check it with `check_matmul.py`, and look at what changed.

### Rung 2: edge tiles, on kpu_s1's node

```bash
build/tools/csp-gen/kpu-csp-gen --algo matmul --m 7 --n 9 --k 6 --tile 4 \
    --target tests/program/deploy/kpu_dmm_1x1_s1.json -o runs/matmul/edge_tiles.csp
build/tools/kpu-run/kpu-run --program runs/matmul/edge_tiles.csp \
    --deploy tests/program/deploy/kpu_dmm_1x1_s1.json --run-dir runs/matmul/edge_tiles
python3 docs/getting-started/matmul/check_matmul.py runs/matmul/edge_tiles
```

`--m`, `--n` and `--k` set C's M × N and the reduction's K separately (each defaults to `--size`). Over
4 × 4 tiles, every dimension ends in an edge tile: C's last row of tiles is 3 high and its last column 1
wide, and K = 6 is a tile of 4 and one of 2. The `kpu_dmm_1x1_s1` deck is `kpu_s1`'s machine as a one-node mesh: a 128 × 64 PE array,
128 L3 slots, and 8 DMA engines on its one memory controller. A tile smaller than the array runs on its corner. These are the
kpugen RTL's own edge-tile shapes (#384); `tests/cycle/test_cycle_run_distributed.cpp` runs the others.

### Rung 3: a 2 × 2 mesh

```bash
build/tools/csp-gen/kpu-csp-gen --algo matmul --m 32 --n 64 --k 48 --tile 16 \
    --target tests/program/deploy/kpu_dmm_2x2.json -o runs/matmul/mesh2x2.csp
build/tools/kpu-run/kpu-run --program runs/matmul/mesh2x2.csp \
    --deploy tests/program/deploy/kpu_dmm_2x2.json --run-dir runs/matmul/mesh2x2
python3 docs/getting-started/matmul/check_matmul.py runs/matmul/mesh2x2
```

```
csp 2 matmul on dmm2x2 (4 nodes, 27 processes, 124 actions; inputs synthesized)
  L-CA  1023.750 ns, 1024 kpu cycles, 140 transactions, 124 steps, XUE bins of 1000 ps
  ...
  ok    answer: C = A . B over 2x4 tiles of C, K in 3 tiles
  ok    partials: 24 partial sums, one a gemm, each init + the next k
  ok    dataflow: A east x6, B south x12, C result north x12
  ok    order: 102 uses, each after its tile arrived, was fed or was written
```

Now the program uses the mesh:
- **A enters at the west column** (`dma[0, 0]` loads into `l3[0]`, `dma[0, 1]` into `l3[2]`) and each
  tile is pushed one hop east (`bm.E`). **B enters at the north row** (`l3[0]` and `l3[1]`) and is pushed
  one hop south (`bm.S`). Each node computes its own block of C: here 1 × 2 tiles of C a node.
- **Reuse is in the program.** `feed A[0,0] ... reads 2`: one A tile in L2 feeds two gemms, one per B
  tile of the node's block. A tile in L3 has a read for each mover that takes it.
- **Each C tile is a chain of K/T = 3 gemms:** `call gemm(...) to C[0,0] at l2[0]:3 merges 2` opens it,
  and two `call gemm(...) acc l2[0]:3` add the next k. The `partials` check verifies each merge.
- **C goes north:** row 1's nodes drain their C tiles and push them north (`bm.N`), and row 0 stores
  everything out of its edge.

In the views:
- **Domain-flow debugger:** step through `cf[0]`'s calls and watch C[0,0]'s heatmap at each merge.
- **Machine view:** the flow lens on A[0,0] shows its load into `l3[0]`, its hop east to `l3[1]`, a feed
  into each node's L2, and two gemm streams on each of `cf[0]` and `cf[1]`.
- **Occupancy viewer:** C's L2 slots, each held from its first gemm to its drain, while A's and B's
  slots refill under them.

### Rung 4: bias and accumulate

```bash
build/tools/csp-gen/kpu-csp-gen --algo matmul --m 32 --n 64 --k 48 --tile 16 --init bias \
    --target tests/program/deploy/kpu_dmm_2x2.json -o runs/matmul/mesh2x2_bias.csp
build/tools/kpu-run/kpu-run --program runs/matmul/mesh2x2_bias.csp \
    --deploy tests/program/deploy/kpu_dmm_2x2.json --run-dir runs/matmul/mesh2x2_bias
python3 docs/getting-started/matmul/check_matmul.py runs/matmul/mesh2x2_bias
```

`--init` sets where each accumulator starts:

| `--init` | C = | The init's path |
|---|---|---|
| `none` (default) | A · B | the first gemm of each chain overwrites its PE's accumulator |
| `bias` | D + A · B | D (int32) is loaded at the north row, pushed south, fed into L2 (`bm.x`), and streamed into the array's south edge as the gemm's `init` |
| `bias-row` | b + A · B, b broadcast down the rows | the same, with the vector b |
| `accumulate` | C + A · B | C's old value takes D's path: C is both input and output |

The `dataflow` line adds the init: `D south x4`. The first partial sum of each C tile now starts from D,
and the `partials` check says so.

### Rung 5: a 4 × 4 mesh, one C tile a node

```bash
build/tools/csp-gen/kpu-csp-gen --algo matmul --size 64 --tile 16 \
    --target tests/program/deploy/kpu_dmm_4x4.json -o runs/matmul/mesh4x4.csp
build/tools/kpu-run/kpu-run --program runs/matmul/mesh4x4.csp \
    --deploy tests/program/deploy/kpu_dmm_4x4.json --run-dir runs/matmul/mesh4x4
python3 docs/getting-started/matmul/check_matmul.py runs/matmul/mesh4x4
```

```
csp 2 matmul on dmm4x4 (16 nodes, 111 processes, 392 actions; inputs synthesized)
  L-CA  800.625 ns, 801 kpu cycles, 392 transactions, 392 steps, XUE bins of 1000 ps
  ...
  ok    answer: C = A . B over 4x4 tiles of C, K in 4 tiles
  ok    partials: 64 partial sums, one a gemm, each init + the next k
  ok    dataflow: A east x48, B south x48, C result north x40
```

Now each node owns one C tile, and its four gemms into it run back to back on the Streamer. Compare
their transactions with the 2 × 2 run's:
- **On the 2 × 2,** each node alternates between its two C tiles, so every gemm's results drain out of
  the array (`DRAIN`), and the Combiner merges them into C's slot in L2.
- **On the 4 × 4,** the four gemms form one chain: the partial sum stays in the PEs, which is what
  output-stationary means, and C drains **once**, after the last gemm. Only that last `call` has a
  `DRAIN` transaction.

L-B records a partial sum for every gemm either way, which is what the `partials` check reads. L-CA's
`order` check knows the difference: a merge into C waits for an earlier merge only when one wrote L2.

C's tiles go north one hop a node: row r's tiles take r hops, then leave row 0 for the store, which is
the 40 north pushes.

### Rung 6: a ragged matmul on a 4 × 4 mesh

```bash
build/tools/csp-gen/kpu-csp-gen --algo matmul --m 30 --n 29 --k 7 --tile 8 --init bias-row \
    --target tests/program/deploy/kpu_dmm_4x4.json -o runs/matmul/mesh4x4_ragged.csp
build/tools/kpu-run/kpu-run --program runs/matmul/mesh4x4_ragged.csp \
    --deploy tests/program/deploy/kpu_dmm_4x4.json --run-dir runs/matmul/mesh4x4_ragged
python3 docs/getting-started/matmul/check_matmul.py runs/matmul/mesh4x4_ragged
```

Sixteen nodes, one C tile each, the last row and column ragged (30 = 3 × 8 + 6, 29 = 3 × 8 + 5), and a
reduction shorter than one tile.

### Rung 7: preloaded, so every node starts at once

On a mesh, the loaded program's nodes start one after another. A node streams its first gemm only after
its A tile arrives from the west and its B tile from the north, one hop at a time. On the 2 × 2 128³
matmul in 64 × 64 tiles, the four nodes' first STREAMs are at 442, 466, 602 and 626 ns. `--preload`
puts every input tile in the L3 of each node that feeds it before the run starts (csp 2's `preload`
statement, #1057). The program then has no DMA load, no push east or south, and no inbound channel.
The result path (the drains, C north, the stores) is unchanged.

```bash
build/tools/csp-gen/kpu-csp-gen --algo matmul --size 128 --tile 64 --preload \
    --target tests/program/deploy/kpu_dmm_2x2.json -o runs/matmul/mesh2x2_preload.csp
build/tools/kpu-run/kpu-run --program runs/matmul/mesh2x2_preload.csp \
    --deploy tests/program/deploy/kpu_dmm_2x2.json --run-dir runs/matmul/mesh2x2_preload
python3 docs/getting-started/matmul/check_matmul.py runs/matmul/mesh2x2_preload
python3 tools/trace/chain_check.py runs/matmul/mesh2x2_preload      # each chain ends at preloaded tiles
```

The program's head now lists each node's tiles, in slots of its own:

```
  preload A[0,0] to l3[0]:0 reads 1;
  preload B[0,0] to l3[0]:2 reads 1;
  preload A[0,1] to l3[0]:1 reads 1;
  preload B[1,0] to l3[0]:3 reads 1;
```

All four nodes' first STREAMs are at 202 ns, and L-CA finishes in 3074 cycles, against 3483 loaded.
Preloading is harness work: a preloaded tile costs nothing in the run. So it measures the array and
its feeds, not the DRAM and the mesh. A slot that a preload fills is never refilled, so every tile a
node feeds needs a slot of its own, where the loaded program takes turns in two. Some shapes fit loaded
and not preloaded. A 16 × 16 C with K 128 in 16 × 16 tiles on one node needs 18 of its 16 slots. The
generator then picks K's tile longer, as it does for a schedule it cannot place:

```
kpu-csp-gen: K's tile is 32, not --tile's 16: a shorter one is not placed (distributed gemm 16x16x128 on "dmm1x1": a node needs 18 L3 slots, and the tile has 16)
```

With `--tile-k 16` given, it refuses instead.

### What the generator refuses

The generator checks the schedule against the deck and refuses, with the reason, what does not fit:

```
kpu-csp-gen: distributed gemm 32x48x64 on "dmm2x2": C's 2x3 tiles do not divide over the 2x2 mesh
kpu-csp-gen: distributed gemm 64x128x96 on "dmm4x4": a node needs 18 L3 slots, and the tile has 16
```

On a mesh larger than 1 × 1, C's tile grid must divide over the nodes. On one node any shape runs, so
the RTL's single-tile edge cases run there (rung 2).

## 7. L-CA as the RTL's reference: what is matched, and what is not yet

**Matched by construction, and tested:**
- **The PE array** is the RTL's registered output-stationary array (`pe_array.hpp`, after
  embodied-ai-soc-generator's `systolic_array.py`): a value moves one PE a clock, A west → east, B
  north → south, results north. The RTL's clocks are not written as formulas; they emerge from the
  registers, and `tests/cycle/test_cycle_pe_array.cpp` measures them ("Rung 2, a 4 x 4 array and one
  command: the wavefront, measured").
- **The Streamer** fires a command as the RTL's `streamer.py` does: when both operands' tile-ready tokens
  are held, the previous command's interval has passed, and the north drain rule allows it
  (`streamer.hpp`, `tests/cycle/test_cycle_streamer.cpp`).
- **The MAC** is the deck's: int8 × int8 into int32 with wrap, as in the RTL.
- **The matmul cases from the kpugen RTL's tests** (#384) run at L-B and L-CA: edge tiles in every
  dimension, extreme values (K = 2048 of −128 × −128), no stale accumulation, and COMPUTE overwrites
  while COMPUTE_ACCUMULATE adds (`tests/cycle/test_cycle_run_distributed.cpp`).

**Not yet** (v0.11.0):
- **The cycle counts checked against the RTL's** (#385): the wavefront is the RTL's, but no test yet
  compares a whole tile's clocks with a kpugen simulation's.
- **DRAM addresses, strides and output isolation** (#825): csp 2 has no DRAM address or stride until
  the BlockMover's byte addressing (#382).
- **The RTL's tile command stream on csp 2** (#397), and two programs on one machine.
- **Weight- and input-stationary dataflows** (#395), **conv2d** (#400), and **fp32 at L-CA** (#794;
  an fp32 matmul runs at L-B and L-T1 today, and says why L-CA did not run).

## 8. When something is wrong

Start with the simplest run that shows it: one tile on one node, then reuse, then a mesh. Find the
first rung where the records diverge.

1. **kpu-run reports a tile that differs from L-B's.** It names the slot or the stored tile. Find the
   actions that wrote and read that slot in the domain-flow debugger, then their transactions in the
   Machine view.
2. **`check_matmul.py` fails but kpu-run passed.** L-B and L-CA agree on something wrong. `answer` or
   `partials` points at the arithmetic or the accumulation (the MAC, an init, a stale accumulator);
   `dataflow` at the generator's schedule; `order` at the cycle core's credits or tile-ready tokens.
3. **The run does not finish.** kpu-run reports how far it got, and the records up to there are
   written. In the Machine view, the stalled rows show what each component waited for; in the
   domain-flow debugger, the residency shows what each slot still held.
4. **A record checker fails.** Its message names the event, the step or the block.

## 9. It is tested

Every run in this guide is a CTest: generated, run from an empty run directory, its run directory
checked, its answer checked by `check_matmul.py`, and its `trace.tileops` replayed; and the checker's
self-test runs on the 2 × 2 run. The preloaded rung runs twice: as above, and as rung 6 with `--preload`. The one-tile run records `aflow/`, which `aflow_check.py` checks (with
the narrowest slack quoted in section 5) and the PE-array view's data layer is held to.
That last check runs under Node.js: put `node` on PATH, or it skips.

```bash
ctest --test-dir build -R matmul_guide
```
