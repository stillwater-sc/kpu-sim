# Block-Algebra Programs: Array-Deep L1 Lanes, Matmul Written as Its Block Composition, and the CSP Made Visible

**Date:** 2026-12-16
**Status:** In Progress; step 1 implemented (1a, the lanes; 1b, one vector an L2 row). The user decided A1–A14 on 2026-12-17 (§7): what sets the lane depth, an
embedded language in Python, the generator as the first back end, double buffering by default, the milestones,
and that the lanes never bound a command's sequence of tiles.
**Related:**
- `docs/plans/parametric-domain-flow-program.md`: §3.2 Model A, algorithm and schedule separated, which is to be
  worked out first, and §7 Q6, the `.dfp` file extension. This plan is a first, narrow Model A front end, for
  matmul's block compositions.
- `docs/plans/blocked-linear-algebra-test-set.md` (#479): the GEMM schedule space, its loop orders and the `kc`
  blocking. This plan gives those loop orders a written form.
- `docs/plans/l2-bank-architecture.md`: the L2 banks the K tiles stream from.
- `include/sw/kpu/program/csp/gen/distributed_gemm.hpp`: the P1 generator, which becomes the first back end (§3.3).
- `include/sw/kpu/cycle/compute/streamer.hpp` and `l1_lanes.hpp`: the L1 stream buffers.

## 1. Problem Statement

### 1.1 The L1 stream buffers are as deep as an L2 row, not as deep as the array

A lane buffer holds one block of up to `row_bytes / element_bytes` elements (`Streamer::elements_per_row`,
`streamer.hpp:478`). On the pe16 decks the L2 row is 256 bytes, so every lane holds up to 256 int8 elements, and
each run's array record says `lane_capacity 256`. A call with A's tile 16 x 128 (`--tile-k 128`) loads a whole
128-element row of A into each lane in one command, and the PE-array view draws 128-deep buffers.

The machine has no such buffer. A stream buffer absorbs the skew across the array's ingress, so it is as deep as
the array is wide: 16 elements on a 16 x 16 array. A long reduction is a sequence of 16 x 16 tiles held in L2 and
staged into the L1 stream buffers one after another, the PEs accumulating across them. Today a long reduction can
be modelled only as one oversized L1 block (K in the PEs) or as 16 x 16 products whose partial sums the Combiner
merges in L2 (K in L2). Neither is the machine.

What the machine does is already executable at L-CA. 16 x 16 x 96 at tile 16 on `dmm1x1_pe16` runs as one chain
of six 16 x 16 commands, 16 elements per lane, accumulating in the PEs into one result tile:

| L2 buffering of the K tiles | KPU clocks | clocks waiting for B's tile |
|---|---|---|
| one slot per operand (`--l2-buffers 1`, the default) | 739 | 450 |
| two slots per operand (`--l2-buffers 2`) | 511 | 222 |

Values match L-B at every level, and the array record passes A0–A17. What is missing is the bound: nothing stops a
block longer than the array, and the generator's K-in-the-PEs schedule depends on one.

### 1.2 A CSP program is the machine's assembly, and nobody should have to write matmul in it

The 16 x 16 x 96 program above is 59 lines: six processes, six channels, every tile's L3 and L2 slot, and every
residency's read count. Its schedule, "a C tile accumulates over K in the PEs, its K tiles alternating between
two L2 slots", appears nowhere in it. It has to be reconstructed from the slot numbers. A 128³ program on a 4 x 4
mesh at tile 16 is 2,275 lines.

Software developers already know the schedules, as the loop orders of blocked matmul:

```
inner product:  for i, j { for k { C[i,j] += A[i,k] * B[k,j] } }      // a C block's dot product over K
outer product:  for k { for i, j { C[i,j] += A[i,k] * B[k,j] } }      // K rank-T updates of all of C
blocked K:      for kk { for i, j { for k in kk { C[i,j] += A[i,k] * B[k,j] } } }   // GotoBLAS's kc
```

These are the same schedules `kpu-csp-gen` emits, chosen by flags (`--tile-k`, `--sub`, `--order`, `--stage-a`,
`--l2-buffers`) whose meaning is in a 700-line header. The program should state the loop order, and a compiler
should work out the resources: slots, buffering, channels, read counts and processes.

### 1.3 The CSP of a run cannot be seen

A run directory holds the records (`aflow/`, `tflow/`, `dflow/`, `mem.mflow`) but not the program that made them.
No view shows the program, or links an L1 command or a feed in the PE-array or tile-flow view back to its line.

### 1.4 What any answer must keep

- **CSP 2 stays the one bound format, and every level runs it** (ADR 0002, ADR 0004). The block program has no
  execution semantics of its own: it compiles to CSP, and L-B on that CSP is the oracle.
- **Hand-written CSP stays first class**, for experiments and for kernel authors.
- **Reuse is stated, never implicit** (the user's rule). A held operand is written in the program, or follows
  from its loop order by a rule this plan states (§3.2). It never comes from a level's choice.
- **No cache semantics.** L2 and L1 are buffers, filled by push under credit.

## 2. Architecture

```
   written by software developers                     written by kernel authors and experimenters
 ┌─────────────────────────────────┐
 │  block program (.dfp)           │
 │   tensors, block size T         │
 │   a loop nest of  C += A * B    │
 │   holds and buffering hints     │
 └───────────────┬─────────────────┘
                 │ kpu-dfp-compile --target deck.json
                 ▼
 ┌─────────────────────────────────┐         ┌──────────────────────────────┐
 │  the block compiler             │         │  hand-written CSP (.csp)     │
 │   1. classify the loop nest     │         └──────────────┬───────────────┘
 │      (chains, partials, holds)  │                        │
 │   2. live ranges → slots,       │                        │
 │      buffer rounds, read counts │                        │
 │   3. emit CSP 2 + a schedule    │                        │
 │      report                     │                        │
 └───────────────┬─────────────────┘                        │
                 ▼                                          │
 ┌─────────────────────────────────────────────────────────┴┐
 │  CSP 2 (.csp): processes, channels, slots, reads n        │   the one bound format
 └───────────────┬───────────────────────────────────────────┘
                 │ kpu-run --run-dir   (copies the .csp, and the .dfp and the report if any)
                 ▼
   L-B (the oracle) ─ L-T1 ─ L-T2 ─ L-CA ──► records ──► debug server: a Program view, lines linked to the records

 L-CA's compute tile, with array-deep lanes (§3.1):

   L2 (a C tile's sequence of 16 x 16 A tiles) Streamer: one command a tile, one chain     L1: R lanes, R deep
   ┌─────┬─────┬─────┬─────┐                 ┌─────────────────────────────────┐            ┌──┐
   │ k=0 │ k=1 │ k=2 │ k=3 │ ── R vector ──► │ c0 first, c1, c2, c3 last       │ ─ 1 el/clk►│  │ ─► PE row
   └─────┴─────┴─────┴─────┘    reads,       └─────────────────────────────────┘            └──┘
     ▲ the next A tile lands in the other     pipelined
       round's slot (double buffering)       (the same on B's side: C lanes, C deep)
```

## 3. Design

### 3.1 L1 lanes as deep as the ingress pipeline (Part 1)

**What a lane is (A1, A10, the user's).** The L1 is the parallel-to-serial transform between L2 and the array. An
L2 read returns one **vector**, and the vector goes into **one** stream buffer, which streams it out one element a
array clock. On an array of R rows by C columns, the row side consumes R elements a clock and the column side C. A
lane is as deep as its vector: **the row side's lanes R deep, the column side's C deep** (16 and 24 on a 16 x 24
array, 16 everywhere on today's square decks). Each side then needs one vector a clock, two in all, and with L2's
4 clocks of latency that is **8 vector requests in flight**: the rate `l2-bank-architecture.md` is built for (its
"one vector = one L2 row").

**The machine consumes tiles (A9, the user's).** The array consumes a sequence of A tiles and B tiles and produces
an output subtile. Under an output-stationary schedule, lane m streams row m of each A tile (column m of each B tile)
in turn: one vector a tile, refilled back to back while the PEs keep accumulating. Nothing in the L2 vectors, the
L1 lanes or the array is sized by the matmul's reduction dimension: that is the schedule's decomposition of the
matmul into tile sequences, a decision about what L2 holds and reuses, never about what fits in L1. A non-square
array is a choice for reuse of the side that streams from the smaller of R and C.

**What is wrong today.** A command reads **one** L2 row per lane, and that row holds the lane's elements of **every**
tile in the command's sequence (`streamer.hpp`: a row "loads into its lane ... whole"). So the lane is as deep as the
sequence: 256 elements on the pe16 decks, whose L2 row is 256 bytes. That is why the plan's first draft tied the
sequence to the lanes (and why Q9 was asked): both followed from the model's error.

**The fix**, in two parts (A11):
- **1a, the lanes.** **The Streamer issues one A read and one B read per array clock.** Lane m's v-th vector goes
  to L2 at `a + 1 + m + v·D` and loads into its lane `read_delay` clocks later, in the clock the lane's previous
  vector's last element leaves (the lane's credit, `l1_lanes.hpp`). **A lane is D deep**, and the array record says
  so. The L2 counts one read per vector. The L2 row still holds the lane's elements of every tile, and a vector's
  read returns its tile's slice. A partial last tile's short vector still takes a read slot, so a command of n tiles
  reads on a side for `(lanes - 1) + (n - 1)·D + 1` clocks; the Streamer's interval keeps that span, so two
  commands' reads never share a clock on one side.
- **1b, the L2 layout** (with `l2-bank-architecture.md`). **An L2 row holds one vector** of D elements, one tile's
  row or column, so a lane's vectors of a command's n tiles span n L2 rows, in the layout the BlockMover writes (the transform is on the write into L2,
  never on the Feed). It settles one row width against two data widths (an int8 operand vector of 16 bytes, an int32
  result row of 64), the 64-byte mover bus, and a non-square array's two vector widths. The bank mapping follows from
  that layout.
  - **As built (A12–A14), before #941.** A row was **64 bytes**, one vector of up to 16 elements of up to 32 bits,
    padded when narrower: an int8 operand vector used 16 of them, an int32 result row all 64. #941 replaced A12: the
    row is the square array's side of its MAC's operands, so a 64 x 64 int8 array's row holds 64 int8 elements, and
    a 16 x 16 array is fp32. A slot holds a residency's **whole
    tile sequence**, tile-major: lane m's vector v is the slot's row v·D + m, D the side's lane depth (R for A's rows,
    C for B's columns), so a tile of L lanes and nv vectors takes (nv − 1)·D + L rows; a lane of one vector is row m,
    as before. The BlockMover cuts the lanes as it writes (`L2Action::vector`), writing the rows no lane fills as
    zeros, and the Streamer reads lane m's vector v from that row. The spec's default slot is 64 rows (4 KiB); the
    pe16 decks take 256, so a `--tile-k 256` int8 tile fits. The banks are today's (A14).
  - **What it costs on today's L2.** A tile of one vector a lane keeps its 16 rows, so the t16 rungs keep their
    clocks (499 and 1936). A k64 operand tile is 64 rows where it was 16, and today's L2 fills it at about 2 KPU clocks
    a row (each mover's crossing, 4 banks of one write port shared by both fills), so the k64 rung waits for its
    second command's tiles: 931 clocks, not 756 (`tests/program/csp2/README.md`). The fill rate is the bank plan's to
    size (`l2-bank-architecture.md` §2.1: up to 4 fills an SRAM clock per operand, in groups of their own).

```cpp
// WRONG: one read per lane per command, the row holding every tile's elements; the lane as deep as the sequence
a_ = L1LaneBuffers("A", config_.a_lanes, elements_per_row(config_));          // 256 on the pe16 decks

// CORRECT: a lane as deep as its side's vector; one vector a tile, one read a side a clock
a_ = L1LaneBuffers("A", config_.a_lanes, config_.a_lane_depth);               // R
b_ = L1LaneBuffers("B", config_.b_lanes, config_.b_lane_depth);               // C
// lane m's v-th vector: read at a + 1 + m + v * D, loaded at a + 1 + D_read + m + v * D
```

**Values.** The PEs see the same elements in the same order, whether a lane's tiles arrive as one block or as one
vector a tile, so the products and their order of accumulation are unchanged. Every level's values are still checked
against L-B per tile.

**The records.** The array record (aflow version 5, the same widths as version 4) replaces `lane_capacity` with the
two depths. Each A or B row is one vector, a tile's row or column: a lane's rows of a command are its vectors in the
tiles' order, so a row's place in the lane's stream is the elements of the lane's earlier rows. `aflow_check.py`'s A18 checks that no row is deeper than its side, and the
PE-array view draws each side's buffers at its depth.

### 3.2 The block program (Part 2)

A block program states the tensors, the block size, and one loop nest of block products. Nothing in it names a
slot, a channel, a process or a read count.

The block program is an embedded language (A3), hosted in Python (A8). The notation below
shows the loop nest it builds, not a file syntax: in the host, the same nest is a few calls, for example
`for_(i, j, lambda: for_(k, lambda: C[i, j].acc(A[i, k] @ B[k, j])))`, and the program is a script.

```
dfp 1
program matmul {
  tensor A[M, K] int8 in;
  tensor B[K, N] int8 in;
  tensor C[M, N] int32 out;
  block 16;                                 // T: the array's edge, by default the target's

  for i, j {                                // inner product: each C block's dot product over K
    for k { C[i, j] += A[i, k] * B[k, j]; }
  }
}
```

```
  for k {                                   // outer product: K rank-T updates, C's partials held in L2
    for i, j { C[i, j] += A[i, k] * B[k, j]; }
  }
```

```
  for kk by 4 {                             // blocked K (kc = 4 blocks): chains of 4 in the PEs, merged in L2
    for i, j { for k in kk { C[i, j] += A[i, k] * B[k, j]; } }
  }
```

Optional clauses state what the loop order alone leaves open. Each is a decision about reuse or buffering,
written where it is made:

```
  for i { hold A[i, :];                     // A's block row held in L2 while its j loop runs (reuse, stated)
    for j { for k { C[i, j] += A[i, k] * B[k, j]; } }
  }
  buffer A, B 3;                            // three L2 rounds for the streamed K blocks (default 2)
  distribute C block over mesh;             // a mesh target: node (r, c) owns a block of C (P1's distribution)
```

**What the loop nest means for the machine.** The compiler reads four facts off the nest:

| The nest says | The machine does |
|---|---|
| a `k` loop innermost, under a fixed C block | the C block is output-stationary and accumulates its whole sequence of A and B tiles in the PEs, each tile streamed through L2 one vector a lane. Two command forms do this, with the same values: **one Streamer command over the whole sequence** (the generator's `tile_k = K`, the compiler's first form), or **a chain of one command per tile** (the 16 x 96 run in §1). Either way only the last command writes C |
| a `k` loop outside the C block's loops | C's partials live across it, so each C block is an L2 accumulator: each product's result is merged by the Combiner (the K-in-L2 schedule) |
| an operand block whose indices do not change across a loop | it may be reused across that loop. It is held only when a `hold` says so, or when the outer-product rule makes the reuse the loop order's whole point: A[i, k] and B[k, j] are held across the `i, j` loop under `for k` |
| a streamed operand | its blocks rotate through `buffer` rounds of L2 slots (default 2), so the next block lands while this one is read |

**Out of scope for the first version:** loop bodies other than `C += A * B` (an epilogue, an init, a fused
chain), triangular and data-dependent loops (LU's pivot), and loop bounds that are not multiples of the block.
`kpu-csp-gen` keeps all of those (§3.3).

### 3.3 The block compiler

`kpu-dfp-compile prog.dfp --target deck.json -o prog.csp` (and a library call, for the tests). It does three things:

1. **Classify the loop nest** into the facts above: the chains, the partials, the holds and the streams. It
   refuses any nest it does not recognize, and the refusal names the loop, never a slot.
2. **Allocate.** Each block's live range follows from the nest. The compiler turns the ranges into L3 and L2 slots,
   buffer rounds and `reads n` counts, and checks them against the deck. Its errors are stated in the program's
   terms, for example "the inner product holds 2 rounds of A and B, and C's 2 result slots: 6 L2 slots; the deck has 4".
3. **Emit** CSP 2, with a comment header carrying the source loop nest, and a **schedule report** (`<name>.schedule.txt`):
   each operand's residency (streamed or held, over which loop), its buffer rounds, its slots, and its reuse count.

**The first back end is the generator.** Every nest in §3.2 is a P1 schedule that `DistributedGemm` already emits:

| Loop nest | `DistributedGemm` |
|---|---|
| inner product | `tile_k = K`, `sub 1x1`: one call per C tile, consuming the tile's whole sequence of A and B tiles, one vector a tile per lane (§3.1). The chain form (one command a tile) is the same nest; the compiler emits the single call |
| outer product | `tile_k = T`, `sub` = the node's block |
| blocked K, `kc` blocks | `tile_k = kc · T`: each call reduces kc blocks of K in the PEs, merged in L2 |
| `hold A[i, :]` | `stage_a` |
| `buffer A, B 2` | `l2_buffers = 2` |
| `distribute C block over mesh` | the mesh's block distribution (P1's only one) |

So the compiler's first version is the embedded language, the classifier and this mapping. The generator's emitted CSP is the
compiler's output, and the two are byte-identical by construction (a test, §5). The allocation moves out of the
generator into the compiler as the nests outgrow P1 (a `buffer 3`, a loop order P1 has no flag for): the
generator's flags then become a thin front end on the same allocator.

```
WRONG    kpu-csp-gen --algo matmul --size 128 --tile 16 --sub 1x1 --l2-buffers 2 ...
         // the schedule is a set of flags; reading it back from the CSP means decoding slot numbers

CORRECT  for i, j { for k { C[i, j] += A[i, k] * B[k, j]; } }    buffer A, B 2;
         // the schedule is the loop order; the slots are the compiler's, and its report says why
```

### 3.4 Seeing the CSP (Part 3)

- **The run keeps its program.** `kpu-run --run-dir` copies the `.csp` into the run as `program.csp`, along with
  the `.dfp` and the schedule report when it was compiled from one, and lists them in `run.json`.
- **The debug server gets a Program view**: the source with line numbers, and links both ways. A Streamer
  command, a feed or a load in the PE-array, tile-flow or memory view links to its CSP line. A CSP line links to
  its first and last clock in each record. The CSP parser already knows each action's line, which is how a
  refusal names it.
- **A compiled run shows both layers**, the block program beside its CSP, each loop of the nest linked to the
  actions it became.

## 4. Implementation Steps

Each step is one PR (`pr-cadence`), in this order. Part 1 is a correction to the machine's resources, so it
goes first.

1. **Lanes as deep as the ingress pipeline** (§3.1; v0.11.0), in two PRs (A11).
   - **1a, the lanes:**
     - `cycle/compute/streamer.hpp`: a lane's depth is its side's (`lane_depth`: R for A, C for B); a command's
       reads, one vector per lane per tile, one A read and one B read a clock; each lane refilled as its last
       element leaves; the interval keeps the reads' span.
     - `cycle/compute/l1_lanes.hpp`: each side's capacity from its depth, and each block's place in the lane's stream (`k0`).
     - `cycle/record/aflow_recorder.hpp`, `docs/02-simulation/aflow-format.md`, `tools/trace/aflow_check.py` and
       `tools/kpu-run/check_run_dir.py`: aflow v5, the two depths, a row as one vector, and A18 (no row deeper than
       its side).
     - `tools/visualization/array/`: each side's buffers drawn at its depth.
     - Tests: a 16 x 128 call streams 8 vectors a lane through 16-deep lanes with L-B's values; one A and one B
       read a clock; the pinned one-row-a-lane tests updated.
     - `scripts/regenerate-runs.sh`: rerun; the long-sequence cases (`--tile-k`) stay.
   - **1b, the L2 layout** (A12–A14; done): an L2 row is one vector, lane m's vector v in row v·D + m (the
     BlockMover's write, `l2_program.hpp`'s dense layouts, the Streamer's reads, `check_feeds`, `run_distributed.hpp`'s
     and the generator's fit checks); a 64-byte row, padded, for every data width; each side's own vector length on a
     non-square array. The bank map and the macros stay with `l2-bank-architecture.md`.
2. **The embedded block language and its IR** (§3.2; v0.12.0): the Python API (A8) building the loop
   nest, the IR and the classifier in `include/sw/kpu/program/dfp/`; tests that build the inner and outer
   products and each refusal.
3. **The block compiler on the generator** (§3.3; v0.12.0): `tools/dfp-compile/` (`kpu-dfp-compile`), the mapping onto
   `DistributedGemm`, the comment header and the schedule report. Tests: for each nest, the compiled CSP is
   byte-identical to the generator's, and it runs at every level matching L-B. `kpu-run` accepts a `.dfp` and
   compiles it first.
4. **The run keeps its program; the Program view** (§3.4; v0.12.0): `kpu-run` copies the sources, the debug server serves
   them, and the view links lines to the records' commands and actions.
5. **The allocator moves into the compiler** (later, when a nest outgrows P1): live ranges → slots for any
   recognized nest, `buffer 3`, and the generator's matmul flags rewritten as a front end on it. Its own plan
   when it starts.

## 5. Verification

```bash
cmake --build --preset release
(cd build && TMPDIR=$PWD/.tmp ctest -R "cycle|csp2|dfp|level_models|viewer|kpu_debug_server" --output-on-failure)   # a subshell: the rest runs from the root

# Part 1: the 16 x 96 chain (one command a tile), and a single call over a sequence of tiles (4 vectors a lane)
./build/tools/csp-gen/kpu-csp-gen --algo matmul --m 16 --n 16 --k 96 --tile 16 --dtype int8 --l2-buffers 2 \
    --target tests/program/deploy/kpu_dmm_1x1_pe16.json -o /tmp/c.csp
./build/tools/kpu-run/kpu-run --program /tmp/c.csp --deploy tests/program/deploy/kpu_dmm_1x1_pe16.json \
    --run-dir runs/chain96 --aflow on                       # every level matches L-B
python3 tools/trace/aflow_check.py runs/chain96/aflow --summary   # PASS; lane depths 16, 16
./build/tools/csp-gen/kpu-csp-gen --algo matmul --size 64 --tile 16 --tile-k 64 --dtype int8 \
    --target tests/program/deploy/kpu_dmm_1x1_pe16.json -o /tmp/k64.csp
./build/tools/kpu-run/kpu-run --program /tmp/k64.csp --deploy tests/program/deploy/kpu_dmm_1x1_pe16.json \
    --run-dir runs/k64 --aflow on                           # every level matches L-B; 4 vectors a lane a call
scripts/regenerate-runs.sh                                  # all cases PASS; no lane holds more than 16

# Part 2: each nest compiles to the generator's CSP, byte for byte, and runs
./build/tools/dfp-compile/kpu-dfp-compile tests/program/dfp/matmul_inner.dfp \
    --target tests/program/deploy/kpu_dmm_1x1_pe16.json -o /tmp/inner.csp
diff /tmp/inner.csp <(kpu-csp-gen ... the mapped flags ...)            # identical
```

Expected:

- The 16 x 96 chain at `--l2-buffers 2` takes 511 clocks, as before Part 1, because its calls are already 16 deep.
- A call consuming a sequence of 4 tiles streams 4 vectors through each 16-deep lane, with L-B's values.
- In the PE-array view, every stream buffer is drawn 16 deep on the pe16 decks.
- Step 1b: every case of `scripts/regenerate-runs.sh` matches L-B at every level and passes A0–A18; the t16 rungs keep
  499 and 1936 clocks, and the k64 rung takes 931 (its fills, on today's L2).

## 6. Key Invariants

- **An L2 row holds one vector** (step 1b). Lane m's vector v of a residency is its slot's row v·D + m, D the side's
  lane depth; a vector is at most D elements and fits the row, and a lane of several vectors has at most D lanes.

- **No L1 block is deeper than its side's vector.** Every block loaded into an A lane is at most R elements and
  into a B lane at most C; a call's sequence of tiles streams as one vector a tile and is not bounded by the lanes. The array
  record's A-check enforces the bound on every run.
- **The block program executes only through its CSP.** No level reads a `.dfp`, and L-B on the compiled CSP is
  the oracle.
- **Reuse comes from the program.** An operand is held only by a `hold` or by the outer-product rule, both
  written in the block program, and the schedule report lists each one.
- **The compiler's errors name loops and operands**, never only a slot number.
- **A run carries its program**, so every record in a run directory can be traced back to the lines that made it.

## 7. Decisions and Questions

**Decided (2026-12-17, the user):**

| # | Decision |
|---|---|
| A1 | The lane depth is set by the ingress bandwidth. The L1 transforms parallel to serial: the row side pipelines R vector requests from L2 into its R lanes, which stream one element a clock, and the pipeline must hide L2's read latency while delivering the array's ingress bandwidth. So the row side's lanes are R deep and the column side's C deep: on a 16 x 24 array, 16 and 24 |
| A2 | (2026-12-17, superseded the same day by A9 and A10) a call longer than the lanes refused. The lanes do not bound a call's sequence of tiles: it streams as one vector a tile |
| A3 | The block program (`.dfp`) is an embedded language |
| A4 | The first back end is the generator |
| A5 | Streamed operands are double buffered by default |
| A6 | The lane fix in v0.11.0; the compiler (steps 2–4) in v0.12.0 |
| A7 | This plan is Model A's first slice (`parametric-domain-flow-program.md` §3.2) |
| A8 | The embedded language's host is Python |
| A9 | A non-square array is chosen for reuse of the side that streams from the smaller of R and C, and has nothing to do with K. K is part of deciding what L2 holds and reuses, never bounded by the lanes |
| A10 | An L2 read of a vector is placed in a single L1 stream buffer, which streams it out one element a array clock. With L2's 4 clocks of latency and two vectors needed each clock, 8 vector requests are in flight |
| A11 | Step 1 is two PRs: 1a, the lanes (the Streamer's vector reads, the depths, the record and the view), now; 1b, the L2 layout (one vector an L2 row, the row width, the BlockMover's layout), with the L2 bank plan |
| A12 | ~~An L2 row is 64 bytes, padded: one vector of up to 16 elements of up to 32 bits, operands and results alike.~~ **Replaced (2026-12-19, #941):** an L2 row is the square array's side of its MAC's operands (R elements), the depth of an L1 stream buffer; a wider element (an int8 array's int32 results) takes consecutive rows. The BlockMover writes one row a bus beat, and C keeps sharing the L2 until the bank plan gives it banks of its own (`docs/01-architecture/kpu-execution-model.md`, "The Static Data Path") |
| A13 | A slot holds a residency's whole tile sequence, tile-major: lane m's vector of tile v is row v·D + m. A Feed still names one slot an operand; the deck sets the slot's rows (a capacity), never the row's width, which is the array's (#941) |
| A14 | Step 1b is the layout only, on today's banks (4 banks, 2 read ports and 1 write port each): the bank plan's macros, groups and allocation are PRs of their own, after its §7 decisions |

**Open:** none from §3.1. Later steps add their own.
