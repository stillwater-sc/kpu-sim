# Block-Algebra Programs: Array-Deep L1 Lanes, Matmul Written as Its Block Composition, and the CSP Made Visible

**Date:** 2026-12-16
**Status:** Design. The user decided A1–A7 on 2026-12-17 (§7): the lane depth, refusing an over-long call, an
embedded language, the generator as the first back end, double buffering by default, and the milestones.
Open: §7.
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

   L2 (16 x 16 A tiles of one C tile's K)    Streamer: one command a tile, one chain       L1: R lanes, R deep
   ┌─────┬─────┬─────┬─────┐                 ┌─────────────────────────────────┐            ┌──┐
   │ k=0 │ k=1 │ k=2 │ k=3 │ ── R vector ──► │ c0 first, c1, c2, c3 last       │ ─ 1 el/clk►│  │ ─► PE row
   └─────┴─────┴─────┴─────┘    reads,       └─────────────────────────────────┘            └──┘
     ▲ the next K tile lands in the other     pipelined
       round's slot (double buffering)       (the same on B's side: C lanes, C deep)
```

## 3. Design

### 3.1 L1 lanes as deep as the ingress pipeline (Part 1)

**What sets the depth (A1, the user's).** The L1 is the parallel-to-serial transform between L2 and the array. On
an array of R rows by C columns, the row side consumes R elements per array clock in steady state and the column
side C. To feed the row side, the Streamer pipelines R vector requests to L2 and writes them into the R lane
buffers, each of which then streams its elements out one a clock. That pipeline has to hide L2's read latency and
still deliver the array's ingress bandwidth. So **a lane is as deep as the number of requests it pipelines: the
row side's lanes R deep, the column side's C deep.** On a 16 x 24 array (16 rows of 24 columns), A's 16 lanes are 16
deep and B's 24 lanes are 24 deep. On today's square decks, every lane is 16 deep.

```cpp
// WRONG: a lane as deep as an L2 row (256 int8 on the pe16 decks)
a_ = L1LaneBuffers("A", config_.a_lanes, elements_per_row(config_));

// CORRECT: a lane as deep as its side's ingress pipeline
a_ = L1LaneBuffers("A", config_.a_lanes, config_.a_lane_depth);   // R: the array's rows
b_ = L1LaneBuffers("B", config_.b_lanes, config_.b_lane_depth);   // C: the array's columns
```

**A call longer than the lanes is refused (A2, the user's).** A command's `k` must fit both sides' lanes. A call
whose tile reduces more of K than that is refused when the program is planned, before anything runs. The refusal
names the call's CSP line, its K, and each side's depth. Splitting a long tile into chained segments is not
designed yet: the user wants the constraint seen first. Today's programs that break the bound are the
K-in-the-PEs cases (`--tile-k` above 16 on the pe16 decks), and they are refused until a design for them is chosen.

```
WRONG    call gemm(...) streams 128 elements through each lane      // a 128-deep buffer that does not exist
CORRECT  kpu-run: csp line 49: call gemm reduces 128 of K, the lanes are 16 (A) and 16 (B) deep
```

A long reduction is written the way the machine runs it: a C tile's K as a chain of T x T calls (`call gemm ... to
C` then `acc`), each K tile streaming through L2 rounds. The generator already emits that at `--tile-k 16`, and
with `--l2-buffers 2` it double-buffers the K tiles (§1.1's table).

**The records.** The array record's `lane_capacity` becomes the two depths (`a_lane_depth`, `b_lane_depth`), and the
PE-array view draws each side's buffers at its depth, not at the longest row the run streamed (`bufferDepth`).

### 3.2 The block program (Part 2)

A block program states the tensors, the block size, and one loop nest of block products. Nothing in it names a
slot, a channel, a process or a read count.

The block program is an embedded language (A3), hosted in a general-purpose language (Q8). The notation below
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
| a `k` loop innermost, under a fixed C block | one chain in the PEs: the C block is output-stationary, its K blocks streamed through L2, one Streamer command per block, and only the chain's last command writes C |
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
| inner product | `tile_k = T`, `sub 1x1`: each C tile's K tiles one chain of T x T calls |
| outer product | `tile_k = T`, `sub` = the node's block |
| blocked K, `kc` blocks | none yet: the generator has no `kc`. Refused in the first version, then step 5's allocator |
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

1. **Lanes as deep as the ingress pipeline** (§3.1; v0.11.0).
   - `cycle/compute/streamer.hpp`: `Config::a_lane_depth` and `b_lane_depth`; a command whose `k` exceeds
     either is refused.
   - `cycle/compute/l1_lanes.hpp`: each side's capacity from its depth.
   - `cycle/compute/compute_machine.hpp`: the depths from the array's rows and columns.
   - `cycle/system/run_distributed.hpp`: a call longer than the lanes refused at planning, naming its CSP line.
   - `cycle/record/aflow_recorder.hpp` and `docs/02-simulation/aflow-format.md`: the two depths (aflow v5), with an
     A-check that no block exceeds its side's depth.
   - `tools/visualization/array/array_data.js`: each side's buffers drawn at its depth.
   - Tests: a call at K = the depth runs; one beyond it is refused with its line; a non-square array's lanes take
     their two depths.
   - `scripts/regenerate-runs.sh`: the K-in-the-PEs cases (`_k48` … `_k112`, `_k256`, `mesh4_..._k32`/`_k64`/`_k128`)
     replaced by chains of 16 x 16 calls at `--l2-buffers 2`; `--tile-k` above the lanes reported as refused.
2. **The embedded block language and its IR** (§3.2; v0.12.0): the host language's API (Q8) building the loop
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
cd build && TMPDIR=$PWD/.tmp ctest -R "cycle|csp2|dfp|level_models|viewer|kpu_debug_server" --output-on-failure

# Part 1: the 16 x 96 chain of 16 x 16 calls runs; a 128-deep call is refused
./build/tools/csp-gen/kpu-csp-gen --algo matmul --m 16 --n 16 --k 96 --tile 16 --dtype int8 --l2-buffers 2 \
    --target tests/program/deploy/kpu_dmm_1x1_pe16.json -o /tmp/c.csp
./build/tools/kpu-run/kpu-run --program /tmp/c.csp --deploy tests/program/deploy/kpu_dmm_1x1_pe16.json \
    --run-dir runs/chain96 --aflow on                       # every level matches L-B
python3 tools/trace/aflow_check.py runs/chain96/aflow --summary   # PASS; lane capacity 16
./build/tools/csp-gen/kpu-csp-gen --algo matmul --size 32 --tile 16 --tile-k 32 --dtype int8 \
    --target tests/program/deploy/kpu_dmm_1x1_pe16.json -o /tmp/k32.csp
./build/tools/kpu-run/kpu-run --program /tmp/k32.csp --deploy tests/program/deploy/kpu_dmm_1x1_pe16.json
                                                            # refused: reduces 32 of K, the lanes are 16 deep
scripts/regenerate-runs.sh                                  # all cases PASS; no lane holds more than 16

# Part 2: each nest compiles to the generator's CSP, byte for byte, and runs
./build/tools/dfp-compile/kpu-dfp-compile tests/program/dfp/matmul_inner.dfp \
    --target tests/program/deploy/kpu_dmm_1x1_pe16.json -o /tmp/inner.csp
diff /tmp/inner.csp <(kpu-csp-gen ... the mapped flags ...)            # identical
```

Expected:

- The 16 x 96 chain at `--l2-buffers 2` takes 511 clocks, as before Part 1, because its calls are already 16 deep.
- A call longer than the lanes is refused before the run, with its CSP line.
- In the PE-array view, every stream buffer is drawn 16 deep on the pe16 decks.

## 6. Key Invariants

- **No L1 block is deeper than its side's ingress pipeline.** Every Streamer command's `k` is at most the A lanes'
  depth (the array's rows) and the B lanes' (its columns); the planning refuses a longer call, and the array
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
| A2 | A call longer than the lanes is refused for now: the constraint is to be seen before a solution is designed |
| A3 | The block program (`.dfp`) is an embedded language |
| A4 | The first back end is the generator |
| A5 | Streamed operands are double buffered by default |
| A6 | The lane fix in v0.11.0; the compiler (steps 2–4) in v0.12.0 |
| A7 | This plan is Model A's first slice (`parametric-domain-flow-program.md` §3.2) |

**Open:**

| # | Question | Recommendation |
|---|---|---|
| Q8 | The embedded language's host: Python, C++, or both? | Python first: the user's model ingestion and the views are Python, a program is a short script, and it calls the compiler's C++ through a binding or emits the nest for `kpu-dfp-compile`. C++ next to the generator if the tests need it |
| Q9 | On a non-square array, a command's K must fit both sides' lanes: is it min(R, C), or does the column side's extra depth serve something else (more requests in flight)? | min(R, C) until the L2 bank plan's request pipeline is modelled. Today's decks are square, so nothing changes yet |
| Q10 | Today a lane is filled from one L2 row holding that lane's K elements. A1 describes R vector requests, each delivering one element to every lane. Should the L2 layout follow A1 (a vector across the lanes per request), as `l2-bank-architecture.md` assumes? | yes, in that plan's implementation, not in step 1. Step 1 bounds the depth, which both layouts share |
