# The result path: drain a tile while the next one computes, at any K

**Date:** 2026-12-15
**Status:** Design
**Tracking:** #891. Follows #890 (the exact drain rule, merged in #893). Feeds #880 (the checkerboard demo). Related:
#879 (the array schedule view), `docs/plans/systolic-tile-at-lca.md` (where the RTL's result path was adopted),
`docs/01-architecture/combiner.md`.

## 1. Problem Statement

An output-stationary tile ends its reduction on the A stream's `last` flag. The PE then **launches** its accumulator
north, and the next tile's `first` overwrites the accumulator, so a new reduction starts the next clock. Compute
already overlaps the drain. What does not overlap cleanly is the results' **way out**.

### 1.1 The north chain (today's PE)

Each PE has one north result register (`PE::c_up`, `include/sw/kpu/cycle/compute/pe_array.hpp`). A result climbs
one PE a clock, and a launch into a register that holds a passing result is a `NORTH_COLLISION`.

- B flows south and C flows north on separate links: **B and C never contend.**
- **C contends with C.** Row i launches at PE(i, j) at e + i + j (e: the reduction's end, fired + lead + K) and climbs
  i hops, so it reaches the north edge at e + j + 2i. A tile's results fill every other slot of the column for
  2h − 1 clocks.
- #890 made the Streamer's rule exact: the next reduction's end may not fall an **even gap of 2..2h − 2** after a
  reduction still draining.
- So at K = 16 on a 16 × 16 array, a tile takes **17 clocks, not the interval's 16**: an even interval costs a clock a
  tile. (The RTL's rule cost 15: 31 clocks a tile.)

### 1.2 The row buffer and the L2 (today's Combiner)

The results are collected into rows before they reach the L2: **this is modelled** (checked 2026-12-15).

- One **north FIFO per column** (`combiner.hpp`) takes each result the column drives out of its north edge.
- A **row leaves only when every column of its tile holds its element**: a vector of w words (N for a full tile on
  an N × N array).
- The row is written into the result's L2 slot as one row, after the epilogue (bias, ReLU) or the merge with its
  partial.
- The element stream's skew and gaps are absorbed there: the L2 sees whole rows.
- The FIFOs are modelled inside the Combiner component. Architecturally they are the result side of L1 (fabric → L1
  → Combiner → L2).

**What is missing is the record and the view.** aflow records the A and B stream buffers, the PEs and the edges.
Results appear only as marks leaving the north edge. The FIFOs' occupancy, a row's assembly, and its write into the
L2 (or its wait for the crossing) are in no record and on no screen.

**The exact rule exposed the L2's write rate** (#893). Two tiles' results now interleave in a column, so whole rows
reach the L2 up to one a KPU clock. The L2 has 4 banks at 250 MHz with one write port each: one row a KPU clock at
best.

- Each slot is 16 rows, and every slot starts at bank 0 (`L2::bank()`: (slot · 16 + row) mod 4). So two tiles' rows
  meet in a bank, and the L2 takes about three rows an L2 clock.
- The 16-entry crossing fills, and rows wait in the FIFOs (`write_waits()`).
- The L2 program is in order, so a later Release comes back late. The L2-merge contrast program went from 1887
  clocks to 1936.

### 1.3 What this plan settles

1. A result path with **no bubble at any K**: a tile every max(K, h, w) clocks, the interval the L1 credit already
   sets.
2. **One tile on a column at a time**, so its rows arrive in order and the L2's banks take them in turn.
3. **The result side recorded and shown**: the row buffer, each row's assembly and its write, so the viewer shows what
   the model does.
4. **The L2's write capacity sized** against what the array produces and the BlockMover moves.

## 2. Architecture

```
                 B (south)                                     L2 (250 MHz, 4 banks x 1 write port)
                    |                                               ^
                    v                                               | whole rows, one a clock, bank r mod 4
   A (east) -> [ PE(i,j): acc, SAMPLE, north reg ] ---+       [ Combiner: epilogue / merge ]
                    ^          |                      |                     ^
                    |          | launch at            |                     | a row of w words when every
                    |          | last + (h - 1 - i)   |                     | column holds its element
                    |          v                      |       [ north FIFOs, one a column ]  <- the row buffer
                 init (north, from the south edge)    +--------> north edge (column j: row i at e + j + h - 1 + i)

   Today:     launch at `last`; row i at the edge at e + j + 2i (every other clock, 2h - 1 clocks a tile)
   Proposed:  SAMPLE at `last`; launch h - 1 - i clocks later; row i at the edge at e + j + h - 1 + i
              (every clock, h clocks a tile, rows in order)
```

## 3. Design

### 3.1 The candidates (#891)

| | Candidate | Per PE | Tile period | Rows reach the L2 |
|---|---|---|---|---|
| A | Today, with #890's exact rule | — | max(K, h, w), plus 1 when the gap would be even and below 2h − 1 | two tiles interleaved, up to 1 a clock; banks conflict |
| B | Two north chains a column, tiles alternating | a second 32-bit north register, a mux, a second north link a column | max(K, h, w) when K ≥ h (a chain's own gap is 2P, even, so it needs 2P ≥ 2h − 1) | two chains into two FIFO sets; up to 1 a clock, interleaved |
| C | **Sample and shift out** (recommended) | a 32-bit sample register, a ⌈log2 R⌉-bit delay counter | max(K, h, w) for equal tiles; ≥ 2h − h′ before a shorter tile | one tile at a time, in row order, 1 a clock |
| D | Free-slot insertion: the sample joins the chain at the next empty slot | a sample register, an empty-slot test | max(K, h, w) on average | variable latency; the Combiner's order is lost |
| E | Leave the PE; the generator picks K ≥ 2h − 1 (`--tile-k`, #887) | — | K | as A, rarely interleaved |

**Recommendation: C.** It is the start/end-flag design:
- `first` resets (overwrites) the accumulator;
- `last` samples it into the sample register, and the next tile accumulates at once;
- each row's results leave the column in one packed run.

B costs a whole extra chain and still interleaves two tiles' rows at the L2. D's variable latency breaks the fixed
schedule the array relies on (the hardware cannot wait). E leaves the bubble at the small K that small arrays and
the checkerboard demo need.

### 3.2 Candidate C, exactly

PE(i, j) samples its accumulator on `last`, at e + i + j. It **launches** the sample into its north register
d_i = h − 1 − i clocks later, at e + j + h − 1. That clock is **the same for every row of column j**. So the
column's h results enter the chain in one clock, then shift north together, one PE a clock.

- **Arrivals.** Row i reaches the north edge at e + j + h − 1 + i: one a clock, row 0 first, h clocks a tile.
- **No collision on the way.** All of a column's results move in lockstep from the same clock, so none launches
  into an occupied register.
- **The next tile** (h′ rows, its end g after this one's) launches at e + g + j + h′ − 1. This tile's row i′ is in
  PE(i, j)'s north register until e + j + 2h − 2 − i. The worst case is row 0. So the rule is
  g ≥ 2h − h′, which is **g ≥ h for equal tiles**: the interval max(K, h, w) already holds it. The drain gate binds
  only before a shorter tile.
- **The sample register** holds from e + i + j to e + j + h − 1, and the next tile samples at e + g + i + j. So
  g ≥ h − 1 − i suffices: one sample register a PE.
- **Everything streams from the edges.** d_i = h − 1 − i needs h, the tile's rows. h travels on A's `last`
  element, as `first`, `last` and `negate` do. i is the PE's own row.
- **Latency.** The tile's last row arrives when it does today (e + j + 2h − 2). Row 0 arrives h − 1 clocks later
  than today. `result` (the last row written) does not move.

**WRONG** (a broadcast load, a global write into the array):

```cpp
// every PE of column j loads its sample when PE(h-1, j) sees `last`: a column-wide wire
if (column_load[j]) north_ = sample_;
```

**CORRECT** (each PE's own delay, from what the A stream carried):

```cpp
// On `last` (from the west, with the tile's rows h): sample, and count down h - 1 - i clocks.
if (a.valid && a.last) { sample_ = acc_after_this_mac; launch_in_ = a.rows - 1 - row_; sampled_ = true; }
// Each clock: the chain shifts; a sample whose count reached 0 enters the register the shift just emptied.
north_next = from_south;                       // the result passing, if any
if (sampled_ && launch_in_ == 0) {
    if (north_next.valid) throw L1Fault("a north collision ...");   // the Streamer's rule must prevent it
    north_next = sample_; sampled_ = false;
} else if (sampled_) --launch_in_;
```

`NORTH_COLLISION` stays as the proof, with the rule's test hook (`drain_adjust`) able to force one.

### 3.3 The Streamer's rule under C

```cpp
// A reduction-ending command with h' rows may end at e' only when, for each reduction still draining (end e, rows h):
//     e' - e >= 2h - h'          (equal tiles: e' - e >= h, which the interval already gives)
bool collides(Cycle now, const StreamerCommand& c) const;   // the same entry point as #890's
```

Today's `drains_` list and the aflow drain gate carry over. Only `colliding()` changes: no parity, one bound.

### 3.4 The row buffer under C

Rows now arrive in order, one tile at a time per column. So:
- the Combiner's per-tile search (`array_row()`, #893) becomes the common case of a FIFO head;
- column j's FIFO holds at most w − j results (row i's column 0 waits w − 1 clocks for its column w − 1). A depth of
  C still suffices.

The search stays, for a smaller tile behind a larger one.

### 3.5 The L2's write capacity

The demand, per tile period P = max(K, h, w):

| Writer | Rows each P | Rung 1 (K = 16, h = w = 16, P = 16) |
|---|---|---|
| The Combiner (C) | h | 16: one row a clock, the L2's whole write rate |
| The BlockMover (A and B moved in, when not reused) | h + w | up to 32 |

The supply is banks · write_ports · f_L2 / f_KPU rows a KPU clock: 4 · 1 · 0.25 / 1 = **1**.

- **Under C the bank conflict goes away.** One tile's rows arrive in order, so consecutive rows land on banks
  r mod 4 in turn.
- **The rate does not.** At P = h the Combiner alone takes every write port, and the BlockMover's Moves wait (the
  Combiner writes first). This is the next limit, and the plan sizes it rather than hides it. The options, each a
  deployment change measured on rungs 1 and 2:
  1. **Write ports:** 2 a bank, so the BlockMover writes alongside the Combiner.
  2. **Banks:** 8, at the same row size.
  3. **Rows that fill the L2's row.** A C row of 16 int32 is 64 bytes in a 256-byte L2 row, so 4 C rows would make
     one write. This changes a result slot's layout, and so the Writeback's and the merge's reads: the widest of the
     three.
  4. **Slots' base banks:** slot s starting at bank s mod 4. It helps A's interleaving, and is not needed under C.

### 3.6 The result side, recorded and shown

aflow version 4 adds, per node:

- `node<n>.results`: each result row's clocks:
  - its first element into its FIFO;
  - when it was whole (every column in);
  - when it was written into the crossing to the L2;
  - and its tile, row, slot and wait (clocks whole but not written).
- The north FIFOs' occupancy, per column, in the clocks recorded: the row buffer's fill.

The array view gains:
- a **row buffer** strip above the north edge: each column's FIFO and the row being assembled;
- a row marker when a row leaves for the L2.

The array schedule gains each tile's **rows-written** span after its array span. Then a gap in the element stream
can be seen to collapse into whole rows, and a row waiting for the L2 shows as a wait, not as nothing.

`aflow_check.py` gains:
- **A15:** a row is whole only when every column of its tile holds its element, and it is written no earlier.
- **A16:** the FIFOs' occupancy is the elements in minus the elements out, never past the depth.

## 4. Implementation Steps

1. **Record and show the result side** (independent of C; first, so the change can be seen):
   - `cycle/compute/combiner.hpp`: a `CombinerObserver` (`on_result_in`, `on_row_whole`, `on_row_written`), null by
     default.
   - `cycle/record/aflow_recorder.hpp`: version 4, `node<n>.results`.
   - `docs/02-simulation/aflow-format.md`.
   - `tools/trace/aflow_check.py`: A15 and A16, each with a test that breaks a clean record.
   - `tools/visualization/array/`: the row buffer strip, and the rows-written span in the schedule.
   - The viewer's tests (`test_viewer.py`).
2. **Sample and shift out in the PE** (`cycle/compute/pe_array.hpp`):
   - the sample register and the delay counter;
   - `rows` on the A element (`l1_lanes.hpp`'s `L1Element`, written by the Streamer);
   - the measured wavefront updated (`check_wavefront`: row i at e + j + h − 1 + i);
   - the gap sweep rewritten for C's bound.
3. **The Streamer's rule** (`cycle/compute/streamer.hpp`):
   - `colliding()` becomes e′ − e < 2h − h′;
   - the tests: back-to-back equal tiles at the interval, with no drain wait, and a short tile behind a tall one held
     to 2h − h′.
4. **The Combiner**:
   - the in-order fast path;
   - the FIFO depth's bound tested (w − j per column).
5. **Rungs 1 and 2 at L-CA**:
   - rung 1's tiles at the interval (16 clocks), no drain wait;
   - the L2 write rate measured: the Combiner's share, the BlockMover's waits, `write_waits()`;
   - the numbers in `tests/program/csp2/README.md`.
6. **The L2's write capacity**: the options of §3.5, measured on rungs 1 and 2. The deployment change is the user's
   decision (§7, Q2).
7. **L-T1**: its chains are already spaced `rows` apart (`distributed_transactional.hpp`, `close_chain`), which is
   C's spacing for equal tiles. Check the out1 clock against C's and align them, with a test.
8. **The RTL**: hand the sample-and-shift PE and the Streamer's rule to embodied-ai-soc-generator (`pe.py`,
   `streamer.py`), with these tests as its acceptance.

## 5. Verification

```bash
cmake --build build -j12 && (cd build && ctest -j12 --output-on-failure)        # then build_clang
build/tests/cycle/test_cycle_pe_array        # the wavefront under C: row i at e + j + h - 1 + i; no collision at any g >= h
build/tests/cycle/test_cycle_combiner        # rows in order; FIFO depth <= w - j; the L2 crossing's waits
build/tools/kpu-run/kpu-run --program tests/program/csp2/matmul_int8_32x16x32_t16_pe16.csp \
    --deploy tests/program/deploy/kpu_dmm_1x1_pe16.json --run-dir runs/rung1 --aflow on
python3 tools/trace/aflow_check.py runs/rung1/aflow           # PASS, A0-A16
```

Expected:
- **Rung 1:** the four tiles 16 clocks apart, with no drain wait.
- **Rung 2:** K in the PEs (644) unchanged or better.
- **Rung 2, K in L2:** the bank conflicts gone. `write_waits()` either 0, or measured and named against the L2's
  write rate.
- **The array view:** the row buffer filling and each row leaving whole.
- **Values:** every L-CA run's values match L-B's.

## 6. Key Invariants

- **No bubble from the result path at any K:** equal tiles issue at max(K, h, w). The drain rule binds only before
  a shorter tile (2h − h′).
- **One tile on a column's north chain at a time.** Its rows leave in row order, one a clock.
- **No collision, proved, not assumed:** `NORTH_COLLISION` stays an `L1Fault`, and a forced violation of the rule
  raises it.
- **Everything streams from the edges:** the launch delay comes from the A stream's `rows` and the PE's own row; no
  column-wide control.
- **A row is written whole**, never an element at a time. The row buffer absorbs the element stream's skew and gaps.
  A row may wait for the L2, and a FIFO past its depth is a fault.
- **The result side is in the record:** every row's assembly and write is in aflow and on the viewer, so the view
  shows what the model does.
- **Values unchanged:** every level's values match L-B's per tile.

## 7. Open questions (the user's)

- **Q1. Candidate C?** Sample and shift out, as recommended, or B (two chains), or E (the generator picks K).
- **Q2. The L2's write capacity** (§3.5). Which option the deployments take: write ports, banks, or C rows packed into
  the L2's row. Or leave it as the next measured limit.
- **Q3. Step 1 first?** The result side's record and view do not depend on C. They make today's behaviour visible and
  could ship before it.
