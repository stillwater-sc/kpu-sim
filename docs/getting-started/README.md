# Getting started: eight small programs on a 4 x 4 KPU

This guide is a way back into the tooling, one idea at a time. It is a sequence of eight short
programs for a 4 x 4 domain-flow machine (a DMM, 16 nodes). It starts with matrices in memory and ends
with a distributed matrix multiply. Each program adds one thing to the one before it:

| Step | Program | What it adds |
|---|---|---|
| 0 | [`00_memory.dcsp`](programs/00_memory.dcsp) | the memory image: two matrices, a vector and a 32-bit matrix in DRAM |
| 1 | [`01_one_tile.dcsp`](programs/01_one_tile.dcsp) | one tile from DRAM into the L3 of your choice |
| 2 | [`02_noc_move.dcsp`](programs/02_noc_move.dcsp) | a NoC move: the tile to the neighbouring node's L3 |
| 3 | [`03_noc_copy.dcsp`](programs/03_noc_copy.dcsp) | a NoC copy: the tile in two (then three) L3s |
| 4 | [`04_distribute.dcsp`](programs/04_distribute.dcsp) | a whole matrix, tile by tile, one tile per node |
| 5 | [`05_transpose.dcsp`](programs/05_transpose.dcsp) | a transpose: each tile routed to its mirror node and transposed there |
| 6 | [`06_matvec.dcsp`](programs/06_matvec.dcsp) | a vector streamed in, and y = A . v |
| 7 | [`07_matmul.dcsp`](programs/07_matmul.dcsp) | a second matrix streamed in, and C = A . B |

Every program runs at two levels: **L-B**, the behavioral model, which computes the values, and
**L-CA**, the cycle-accurate machine, which times them. Each run writes both levels' records into one
run directory. You open them in the browser from the debug server, so you can step through what each
level did. The rest of this guide shows how.

Every command runs from the repository root, with the `release` preset's build in `build/`.

## 1. The machine

```
            DRAM, through 8 memory controllers x 2 DMA engines, on the periphery ring
                 |        |        |        |
            +--------+--------+--------+--------+
            |   0    |   1    |   2    |   3    |      node n = 4 * row + column
            +--------+--------+--------+--------+
     ---    |   4    |   5    |   6    |   7    |   ---
            +--------+--------+--------+--------+      edge nodes: 0 1 2 3, 4 7, 8 11, 12 13 14 15
     ---    |   8    |   9    |   10   |   11   |   ---  interior nodes: 5 6 9 10 (no DMA port)
            +--------+--------+--------+--------+
            |   12   |   13   |   14   |   15   |
            +--------+--------+--------+--------+
                 |        |        |        |
```

The deployment is [`tests/program/deploy/kpu_dmm_4x4.json`](../../tests/program/deploy/kpu_dmm_4x4.json).
Each node has:

- an **L3** of 16 slots;
- four **send movers**, `bm.N`, `bm.E`, `bm.S` and `bm.W`. Each pushes a tile one hop to the
  neighbour on its side. That is the NoC: a push-only mesh, with no request and no response;
- a **compute tile**, with:
  - an **L2** of 8 slots;
  - the feed movers `bm.a` and `bm.b` (L3 to L2);
  - the compute fabric `cf` (L2 to L2);
  - the drain mover `bm.c` (L2 to L3).

A **DMA engine** (`dma[c, e]`, controller c, engine e) reaches the mesh only at an edge node. Every
engine reaches every edge node.

Data moves only by **credit**. A write into a slot waits for that slot's credit and spends it. A slot
is freed, and its credit returned upstream, when its tile's last read is done. These are buffers, not
caches: nothing is fetched on demand. The model is
[`docs/01-architecture/kpu-execution-model.md`](../01-architecture/kpu-execution-model.md).

## 2. The language, in one screen

A level-2 program (`dcsp 1`) is flat: each process lists its actions in order. Here is step 2 in full:

```
dcsp 1
program noc_move machine mesh(4x4) {
  tensor A[64,64] int8 tile 16x16 in;               // an operand: 64 x 64, in 16 x 16 tiles
  ...
  channel ld : dma[0, 0] -> l3[0] slots 0;           // a flow: who writes, where, which slots
  channel east : bm.E[0] -> l3[1] slots 0;

  process dma[0, 0] {                                // a block of the machine, and its actions
    load A[0,0] to l3[0]:0 reads 1 via ld;
  }
  process bm.E[0] {
    push A[0,0] from l3[0]:0 to l3[1]:0 reads 0 via east;
  }
}
```

| Action | Runs in | Moves |
|---|---|---|
| `load T to l3[n]:s reads R via ch` | a DMA engine | DRAM to an edge node's L3 |
| `push T from l3[n]:s to l3[m]:s' reads R via ch` | a send mover | L3 to the neighbour's L3 (one hop) |
| `push T from l3[n]:s to dma[c, e] via ch` and `store T via ch` | an edge node's outward mover, then its DMA engine | L3 to DRAM |
| `feed T from l3[n]:s to l2[n]:s' reads R via ch` | `bm.a`, `bm.b` | L3 to L2 |
| `call f(l2[n]:a, ...) to T at l2[n]:s reads R via ch` | `cf` | computes a new tile in L2 |
| `call f(...) acc l2[n]:s` | `cf` | accumulates into a tile in L2 (`merges k` on the first call says how many) |
| `drain T from l2[n]:s to l3[n]:s' reads R via ch` | `bm.c` | L2 to L3 |

**`reads R`** is the heart of it. Every write opens a residency and says how many reads it will
serve. The R-th read frees the slot. **`reads 0`** holds the tile to the end of the program: it may be
read any number of times, and it is never freed. Reuse is always stated, never implied. The full
grammar is in
[`include/sw/kpu/program/csp/distributed.hpp`](../../include/sw/kpu/program/csp/distributed.hpp).

## 3. Run one, and debug it

```bash
build/tools/kpu-run/kpu-run --program docs/getting-started/programs/02_noc_move.dcsp \
    --deploy tests/program/deploy/kpu_dmm_4x4.json --run-dir runs/02_noc_move
```

kpu-run does four things:

1. **Checks** the program against the machine. Every channel is used, every push is one hop, every
   slot exists, and every residency gets its reads.
2. **Runs it at L-B**, which computes every tile's value.
3. **Runs it at L-CA**, which times every transaction.
4. **Compares** every tile that L-CA left in L3, L2 and DRAM with L-B's.

It prints a line such as:

```
dcsp noc_move on dmm4x4 (16 nodes, 2 processes, 2 actions)
  L-CA  37.500 ns, 38 kpu cycles, 2 transactions, 2 steps
  every tile the machine left in L3, L2 and DRAM matches L-B's
```

The run directory holds both levels' records:

| File | Level | What it is | Open it in |
|---|---|---|---|
| `lb.dflow/` | **L-B** | the program's steps in L-B's order, the residency after each, and every tile's values: where each step left it, and finally in DRAM | the domain-flow debugger |
| `dflow/` | **L-CA** | the same steps, and the machine's transactions (DMA, MESH, BLOCK_MOVE, STREAM, VECTOR, COMBINE, DRAIN), each on its block's lane, in picoseconds | the domain-flow debugger |
| `xue/` | **L-CA** | every block's activity over time: busy, stalled on a credit, on data, on arbitration | the Machine view |
| `structure.json` | the machine | the block tree, with each block's place on the die | the floorplan viewer |
| `summary.txt`, `run.json` | | what ran, and its status | the index |

Check the records, then check the answers:

```bash
python3 tools/kpu-run/check_run_dir.py runs/02_noc_move                      # every record is readable and consistent
python3 docs/getting-started/programs/check_answers.py runs/02_noc_move      # the answers, by plain arithmetic
```

`check_answers.py` doesn't trust kpu-run's comparison. It reads L-B's values from `lb.dflow` and
recomputes everything in Python:

- a moved or copied tile equals its DRAM original;
- XT is X with its rows and columns exchanged;
- y = A . v and C = A . B, in exact integer arithmetic.

Then serve the runs and open them:

```bash
python3 tools/debug-server/kpu_debug_server.py --root runs
```

On a laptop, run `ssh -N -L 8080:localhost:8080 <server>`, then open `http://localhost:8080`. The
index lists each run. A run's `[machine view]` opens the Machine view, and its `dflow` and `lb_dflow`
links open the domain-flow debugger.

In **the domain-flow debugger**:

- **Step through the program** with the buttons, the slider or the arrow keys.
- **Each step shows:**
  - its line of the program;
  - the die, with the blocks it used lit;
  - every L3 and L2 slot's residency after it;
  - its transactions (L-CA's record);
  - the step's tile as a heatmap. Hover to read an element, or press `final` for its value in DRAM.
    Viewing L-CA's `dflow/`, the debugger takes these values from `lb.dflow/` beside it.
- **"Run to next"** jumps to the next step of a kind, such as the next `call`.

In **the Machine view**:

- the die colored by how busy each block was;
- the block tree in time, expanded row by row;
- each block's stalls by cause.

[`docs/02-simulation/debugging-a-machine-run.md`](../02-simulation/debugging-a-machine-run.md) covers
both views in depth.

Run all eight at once:

```bash
for f in docs/getting-started/programs/0*.dcsp; do
  n=$(basename "$f" .dcsp)
  build/tools/kpu-run/kpu-run --program "$f" --deploy tests/program/deploy/kpu_dmm_4x4.json --run-dir runs/$n
  python3 docs/getting-started/programs/check_answers.py runs/$n
done
```

The Machine view's `xue/` record of steps 5 to 7 is 10 to 40 MB per run. The domain-flow records are
well under a megabyte.

## 4. The steps

### Step 0: the memory image

[`00_memory.dcsp`](programs/00_memory.dcsp) declares four inputs and nothing else, so nothing moves.

```
tensor A[64,64] int8 tile 16x16 in;     // the first matrix: 4 x 4 tiles of 16 x 16
tensor B[64,64] int8 tile 16x16 in;     // the second matrix
tensor v[64,1] int8 tile 16x1 in;       // the vector: 4 tiles of 16
tensor X[64,64] int32 tile 16x16 in;    // a 32-bit matrix, for the transpose
```

**There is no machine state between programs.** Each program starts from DRAM and ends when its
last action does. "The matrices in memory that later programs use" therefore works like this:
kpu-run synthesizes each input's values from its place in this list, so every program starts with
these same four lines in this order and sees the same A, B, v and X. Each step then repeats the steps
before it and adds one.

*Look at:* the run has no steps, so the debugger has nothing to step through. Its `lb.dflow` still
records each input's value in DRAM (its finals). From step 1 on, the tile panel's `final` button shows
a tile's DRAM value.

### Step 1: one tile into the L3 of your choice

[`01_one_tile.dcsp`](programs/01_one_tile.dcsp): `load A[0,0] to l3[7]:0 reads 0`. A DMA engine writes
the top-left tile of A into slot 0 of node 7's L3. The tile is held there to the end.

*Try:* change the 7 (in the channel and in the load) to another edge node. Then try an interior node,
5. The check refuses it: `node 5 has no edge port; a DMA engine reaches the mesh only at an edge
node`. Step 4 shows how a tile reaches an interior node.

### Step 2: a NoC move

[`02_noc_move.dcsp`](programs/02_noc_move.dcsp): the tile enters node 0, then `bm.E[0]` pushes it one
hop east to node 1. The load says `reads 1`, so the push is its last read. The push frees node 0's
slot, and the slot's credit goes back to the DMA engine.

*Look at:* the residency table. After step 0, `l3[0]` holds A[0,0] with 1 read to go. After step 1,
only `l3[1]` holds it. In L-CA's `dflow`, the push is one MESH transaction on node 0's east mover.

### Step 3: a NoC copy

[`03_noc_copy.dcsp`](programs/03_noc_copy.dcsp) is the same pair of actions, but the load says
`reads 0`: node 0 keeps the tile, and the push copies it. A second push, south to node 4, makes a
third copy. **A move and a copy differ only in the reads count.**

*Try:* change the load to `reads 1` while keeping both pushes. The check refuses it with
`D4 slot l3[0]:0: its residencies declare 1 read(s), and the program makes 2`. That is
reuse-is-deliberate at work.

### Step 4: distribute a matrix over the DMM

[`04_distribute.dcsp`](programs/04_distribute.dcsp) puts A[i,j] in node (i, j) = 4i + j, held.

- **The twelve edge nodes** take their tile straight from their DMA engine.
- **The four interior nodes** take theirs from the edge node beside them, one hop in: node 5's tile
  enters node 1 and is pushed south.

*Look at:* in the domain-flow debugger, the push of A[2,1] (step 8) lights the mover that sends it,
on edge node 13. The residency table shows the tile leave node 13's L3 and arrive in node 9's.

### Step 5: transpose in the DMM

[`05_transpose.dcsp`](programs/05_transpose.dcsp) computes XT[j,i] = X[i,j]^T at node (j, i).

- **The route.** X is distributed as in step 4. Each tile then travels along its row to the diagonal
  node (i, i), then along that column to node (j, i).
- **The transpose.** The node's compute tile exchanges the tile's rows and columns: `feed`, then
  `call transpose`, then `drain`.
- **There is no single "transpose" NoC instruction.** The mesh moves the tile, and the destination's
  compute tile transposes it.
- **Where XT ends.** It stays in the DMM, held: it is a `temp`, with no copy in DRAM.

The transpose uses X, not A, because L-CA's transpose so far moves only 32-bit words. A is int8
because L-CA's GEMM is int8 x int8 into int32.

*Look at:* "run to next: call" steps from transpose to transpose. The heatmap of each XT tile is its X
tile mirrored on the diagonal.

### Step 6: y = A . v

[`06_matvec.dcsp`](programs/06_matvec.dcsp):

1. **The vector streams in.** v[k] enters at the top of column k and is pushed down the column. Each
   node (i, k) now holds A[i,k] and v[k].
2. **Each node computes its partial,** `call gemm` of a 16 x 16 tile with a 16 x 1 tile, into int32.
3. **Each row sums its partials from east to west.**
   - Node (i, 3) sends its partial west.
   - Each node `call add`s its own partial to what arrives, and sends the sum on.
   - Node (i, 0), on the west edge, stores y[i] to DRAM.

*Look at:* the row reductions in the Machine view's timeline: four chains of add, drain and push,
running from east to west.

### Step 7: C = A . B

[`07_matmul.dcsp`](programs/07_matmul.dcsp) computes C[i,j] at node (i, j). C[i,j] = sum over k of
A[i,k] . B[k,j], so node (i, j) needs all of row i of A and all of column j of B.

- **Row i of A:** A[i,k], held at node (i, k) after the distribution, is sent along row i, east and
  west, to every node of the row.
- **Column j of B:** B[k,j] enters at the top of column j and is pushed down it.
- **Each node:**
  1. multiplies in k order: one `call gemm` opens C[i,j] in L2 (`merges 3`), and three
     `call gemm ... acc` merge into it;
  2. drains C[i,j] to its L3;
  3. stores it. An interior node first sends it one hop out to the edge.

*Look at:* the residency table mid-run. Each node holds its own A tile, the row's A tiles passing
through, and the column's B tiles, each with its reads to go. In the Machine view, compare the L2 feed
movers' stalls with the movers' pushes.

## 5. How the larger programs are written

Steps 4 to 7 run to hundreds of lines, so
[`make_programs.py`](programs/make_programs.py) writes them. The script is written to be read. It
keeps every program free of deadlock in three ways:

1. **Every L3 residency gets its own slot.** No node needs more than its 16, so no write into L3 ever
   waits for a credit.
2. **A tile's route can't wait on itself.** Each mover sends in the order (phase, k, hop). A tile's
   h-th hop waits only for its (h-1)-th, which every mover sends first, so a route's waits can never
   close a cycle.
3. **Step 6's row reduction is a chain.** Each node's westward sum waits for the sum from the node
   directly east, and the eastmost node starts without one. Its pushes come after every route on
   their movers.

To change a generated program, edit the script, not the `.dcsp` file, and run
`python3 docs/getting-started/programs/make_programs.py`. A test fails if a committed program differs
from what the script writes.

These programs are deliberately simple, not fast. The tools' own generators schedule the same
operators for speed:

- `kpu-csp-gen --distributed --algo transpose` (P7);
- `kpu-csp-gen --distributed --algo matmul` (P1).

Give both `--target tests/program/deploy/kpu_dmm_4x4.json --size 64 --tile 16 -o <file.dcsp>`.

Running both and comparing their makespans with steps 5 and 7 is a good next exercise.

## 6. What the machine does not do yet

These programs found the following limits. Each is a fact about today's simulator, not a rule of the
architecture:

- **Transpose at L-CA moves 32-bit words only.** L-B transposes int8, but L-CA refuses it.
- **GEMM at L-CA is int8 x int8 into int32.** An fp32 GEMM runs at L-B only.
- **No state carries from one program to the next.** Each program starts from DRAM, so step N repeats
  the steps before it.
- **The `xue/` record is tens of MB for a run under a microsecond.** Idle bins no longer take rows, but
  every count is still 64 bits wide and every pyramid level is stored
  ([#715](https://github.com/stillwater-sc/kpu-sim/issues/715)).

## 7. Where next

- [`docs/02-simulation/debugging-a-machine-run.md`](../02-simulation/debugging-a-machine-run.md): the
  views in depth, and the checkers.
- [`docs/ONBOARDING.md`](../ONBOARDING.md): the ideas behind the simulator, and the level-1 program
  path (`.csp`, the L-T1 and L-T2 levels).
- [`docs/01-architecture/kpu-execution-model.md`](../01-architecture/kpu-execution-model.md): the
  credit model.

Every program in this guide runs in CTest (`ctest --test-dir build -R getting_started`): it is run, its run directory is
checked, and its answers are recomputed. The guide can't drift from what the tools do.
