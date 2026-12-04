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

These are CSP programs **bound to a mesh** of nodes, and each runs at two **execution levels**. Section 1
explains both terms before the guide uses them. Each run writes both execution levels' records into one
run directory. You open them in the browser from the debug server, so you can step through what each
level did. The rest of this guide shows how.

Every command runs from the repository root, with the `release` preset's build in `build/`.

## 1. Programs, and the levels that run them

- A **CSP program** says how the data moves on one machine, for one problem size. It is **bound** to that
  machine. There are no program levels.
- An **execution level** says how finely the simulator breaks the program's transactions up: L-B,
  L-T1, L-T2 or L-CA.

**Today there are two CSP formats, and there must be one.** A program for the flat machine is a `.csp` file
and a program for a mesh of nodes is a `.dcsp` file, with two IRs, two L-Bs, two L-CA paths and two record
versions behind them. The flat machine is a 1x1 mesh node, so one format covers both: the resources' CSPs,
on a mesh of any size. That is planned, with a parametric domain-flow program that binds to it
([`docs/plans/parametric-domain-flow-program.md`](../plans/parametric-domain-flow-program.md)). This guide
uses the two formats as they are today.

You pick a program, bound to the machine you deploy, and run it at one or more execution levels.

### What a CSP program is

A CSP program (communicating sequential processes) says how the data moves:

- which tile goes where, and in what order;
- which slot each tile lands in;
- how many reads the tile serves before its slot is freed;
- which compute call consumes it.

It does not say what the operator means. That is the job of the **domain-flow program** above it: the
operator's index space and its dependences, and the rule that sequences its tiles. **Binding** turns the
domain-flow program into a CSP program for one machine and one problem size: the tiling, the order, the
reuse and the placement, worked out for that machine's mesh, slots and bandwidths. Today the binding is
done by `kpu-csp-gen`, for the operators it knows, by a script, or by hand, as this guide does. A
domain-flow program that is parametric in the algorithm and the machine, with a binder that checks it, is
planned (the same plan).

```
 domain-flow program    what is computed, and the rule that sequences it
        |  binding, to one machine and one size: kpu-csp-gen, a script, or you
        v
 bound CSP program      how the data moves: on a flat machine (.csp) or a mesh of nodes (.dcsp)
        |  every execution level interprets the same program
        v
 L-B   L-T1   L-T2   L-CA        values answer to L-B, timing to L-CA
```

### Today's two formats: the flat machine, and the mesh of nodes

A program **bound to a flat machine** (`csp 1.1`, a `.csp` file) sees the machine as one L3 and one
compute fabric: `machine flat(l3 = 128, l2 = 8)`. It is written in a structured form, with loops over the
tile indices, `resident` and `release`, and `acc` blocks. Here is part of
[`tests/program/corpus/linear_64_t16_relu.csp`](../../tests/program/corpus/linear_64_t16_relu.csp):

```
for j in 0..4 {
  resident B[:, j], b[j];
  for i in 0..4 {
    resident A[i, :];
    acc C[i, j] in fabric {
      for k in 0..4 { call gemm(A[i, k], B[k, j]) +-> C[i, j]; }
    }
    store C[i, j] via add(b[j]) @ fabric, relu @ fabric;
    release A[i, :];
  }
  release B[:, j], b[j];
}
```

Its processes are implicit. Each statement implies the actions of the DMA, the block movers, the
streamers and the compute fabric, and the walker places each tile in a slot of the one L3. Nothing in it
names a node, because a flat machine has only one.

A program **bound to a mesh** (`csp 2`, the one bound format, today in a `.dcsp` file) sees the machine as it is built: a mesh of
nodes, each an L3 with a compute tile beside it, joined by a one-hop, push-only NoC, with DRAM reached
through DMA engines on the periphery (`machine mesh(4x4)`). It keeps the flat machine's rules, and adds a
location to everything:

- **Every process is named by its node and its role:** `dma[0, 0]`, `bm.E[5]`, `bm.a[10]`, `cf[10]`. Each
  lists its own actions in order. No sequencer orders the actions of different processes. A process
  waits only for credits, and the leaf compute calls' releases pace everything above them.
- **Every tile is placed by the program.** A write names the node and the slot it lands in:
  `to l3[7]:0`.
- **Every byte that crosses between nodes is a stated push** on a named channel, one hop at a time.
  Distance is not free: moving a tile three nodes away takes three pushes and two slots on the way.

This is the distributed-memory machine (DMM) model of MPI programs. A program bound to a mesh names its
ranks (the nodes), its data partition, and its communication. A schedule that runs well on the flat
machine can still be a poor distributed program, because its tiles land on the wrong nodes or its
traffic crowds one link.

The two columns below are today's two forms. They are becoming one: `csp 2`, the mesh form, is the one bound
format, and the flat machine is its 1x1 node; the structured form retires when everything has migrated
(epic #763, #762).

| | Bound to a flat machine (structured `.csp`, retiring) | Bound to a mesh (`csp 2`, today in a `.dcsp` file) |
|---|---|---|
| The machine it sees | one L3, one compute fabric | a mesh of nodes, each an L3 with its own compute tile |
| Processes | implicit in each statement | named by node and role, each with its own action list |
| Placement | the walker picks the slots of the one L3 | the program names each tile's node and slot |
| Communication | none: there is one L3 | one-hop NoC pushes, and DMA loads and stores at the edge nodes |
| Its form | structured: loops, `resident`, `release`, `acc` | each process's actions, in order; a body may loop (`for k in 0..4 { ... }`), its indices and slots expressions of the loop variables |
| Written by | `kpu-csp-gen --algo ...`, or by hand | `kpu-csp-gen --distributed --algo ...`, a script such as [`make_programs.py`](programs/make_programs.py), or by hand |
| Runs on | a flat deployment (`kpu_s1.json`) at L-B, L-T1 and L-CA | a DMM deployment (`kpu_dmm_4x4.json`) at L-B and L-CA |
| The question it answers | is this tile schedule good on one compute tile: its tiling, dataflow, reuse, L2 staging and epilogues? | is this distribution good on the machine: its partition, its routes, its NoC and DMA traffic, its slots per node? |

Both compute the same thing. A distributed program computes exactly what the same operator bound to the
flat machine computes, and both answer to L-B.

**A program bound to a mesh names its processes explicitly.** Each process's body lists its actions, and may
loop over them (`for k in 0..4 { ... }`) rather than write each one out. A structured form above it is designed
but not built: partition maps, owners, and broadcasts along rows and columns, like MPI's collectives
([`docs/plans/csp-language.md`](../plans/csp-language.md) §3.5). Until it is, a program bound to a mesh is the
explicit per-process program, written by a generator or a script. That is why
[`make_programs.py`](programs/make_programs.py) writes steps 4 to 7 (section 6).

**This guide binds to a mesh** because each step is about where things are: a tile in the L3 of your
choice, a NoC move and a NoC copy between nodes, and a matrix spread over the 16 nodes. A program bound to
the flat machine cannot say any of that, since that machine has one L3 and no NoC. For the flat machine,
see [`docs/ONBOARDING.md`](../ONBOARDING.md).

### Execution levels: how finely a program is run

Every execution level interprets the same program. They differ in how far they break up a transaction
([ADR 0002](../architecture/adr/0002-csp-interpretations-and-virtual-platform.md)):

| Execution level | A transaction is | It gives you |
|---|---|---|
| **L-B**, behavioral | a whole move, done at once | the values: L-B is the oracle that every other level is checked against |
| **L-T1**, block-sequential | one tile move, timed under its slot's credit | fast tile-level timing (flat-machine programs only: its work on mesh programs is frozen) |
| **L-T2**, resource-transactional | each resource's reads and writes | not built yet |
| **L-CA**, cycle-accurate | protocol events, cycle by cycle | the timing: every component and link, and every stall and its cause |

Every level computes values, not only times. A level that got placement or timing wrong leaves
the wrong values, so `kpu-run` checks L-CA's tiles against L-B's.

The guide's programs run at **L-B**, which computes the values and records every tile's contents, and
at **L-CA**, the cycle-accurate DMM machine, which times them.

## 2. The machine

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

## 3. The language, in one screen

A program bound to a mesh (`csp 2`, section 1) lists each process's actions in order; a process may also loop, `for k in 0..4 { ... }`, with its actions' indices and slots written as expressions of the loop variables. Here is step 2 in full:

```
csp 2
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
| `feed T from l3[n]:s to l2[n]:s' permute P[k] from l3[n]:p as U reads R via ch` | `bm.x` | L3 to L2 with T's rows in pivot P[k]'s order, written as U (LU's laswp) |
| `call f(l2[n]:a, ...) to T at l2[n]:s reads R via ch` | `cf` | computes a new tile in L2 |
| `call f(...) acc l2[n]:s` | `cf` | accumulates into a tile in L2 (`merges k` on the first call says how many) |
| `call f(X[i,j] at l2[n]:a, ...) ...` | `cf` | an operand may name the tile its slot must hold: the call waits for that tile, as a feed waits for the one it names |
| `call getrf(x) to LU[k,k] at l2[n]:s reads R, P[k] at l2[n]:s2 reads R2 via ch` | `cf` | a second result, through the same channel (LU's pivot) |
| `drain T from l2[n]:s to l3[n]:s' reads R via ch` | `bm.c` | L2 to L3 |

**`reads R`** is the heart of it. Every write opens a residency and says how many reads it will
serve. The R-th read frees the slot. **`reads 0`** holds the tile to the end of the program: it may be
read any number of times, and it is never freed. Reuse is always stated, never implied. The full
grammar is in
[`include/sw/kpu/program/csp/distributed.hpp`](../../include/sw/kpu/program/csp/distributed.hpp).

## 4. Run one, and debug it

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

The Machine view's `xue/` record of steps 5 to 7 is 1 to 3 MB per run. It grows as the run's length over its 1 ns bin;
`--bin-ps 4000` records 4 ns bins: 07_matmul's goes from 3.0 MB to 1.4 MB (its state runs keep their size). The domain-flow records are
well under a megabyte.

## 5. The steps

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

## 6. How the larger programs are written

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

## 7. What the machine does not do yet

These programs found the following limits. Each is a fact about today's simulator, not a rule of the
architecture:

- **Transpose at L-CA moves 32-bit words only.** L-B transposes int8, but L-CA refuses it.
- **GEMM at L-CA is int8 x int8 into int32.** An fp32 GEMM runs at L-B only.
- **No state carries from one program to the next.** Each program starts from DRAM, so step N repeats
  the steps before it.

## 8. Where next

- [`docs/02-simulation/debugging-a-machine-run.md`](../02-simulation/debugging-a-machine-run.md): the
  views in depth, and the checkers.
- [`docs/ONBOARDING.md`](../ONBOARDING.md): the ideas behind the simulator, and programs bound to
  the flat machine (`.csp`, run at L-T1 and L-T2 too).
- [`docs/01-architecture/kpu-execution-model.md`](../01-architecture/kpu-execution-model.md): the
  credit model.

Every program in this guide runs in CTest (`ctest --test-dir build -R getting_started`): it is run, its run directory is
checked, and its answers are recomputed. The guide can't drift from what the tools do.
