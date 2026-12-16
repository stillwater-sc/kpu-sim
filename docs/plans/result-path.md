# The result path: two tiles on one north chain, told apart by a phase bit

**Date:** 2026-12-15, rewritten 2026-12-16
**Status:** Design
**Tracking:** #891. Follows #890 (the exact drain rule, merged in #893). Feeds #880 (the checkerboard demo). Related:
#879 (the array schedule view), `docs/plans/systolic-tile-at-lca.md` (where the RTL's result path was adopted),
`docs/01-architecture/combiner.md`.

**Decided (2026-12-16):**
- **The odd-gap rule (#893) is the propagation design.** A column has one north chain, results climb one PE a
  clock, and nothing in a PE counts. A reduction may not end an even gap of 2..2h − 2 after one still draining.
- **Two tiles' results interleave on a column**, and the receiving L1 stream buffer tells them apart by a
  **phase bit**: the parity of the reduction's end clock.
- **The L2's write capacity stays measured.** Placement on the banks has to enable two concurrent vector reads and
  two concurrent vector writes: the BlockMover's push from L3, and now and then a result row from the Combiner.
- **The array first**, then the result side's record and view.

The first version of this plan (#895) recommended sampling and shifting a column out as a block. That is withdrawn,
and §3.1 says why.

## 1. Problem Statement

An output-stationary tile ends its reduction on the A stream's `last` flag:
- the PE **launches** its accumulator north into its result register (`PE::c_up`, `pe_array.hpp`);
- the next tile's `first` overwrites the accumulator, so compute overlaps the drain;
- each clock, `c_up` takes the result from the PE to its south, so a result climbs one PE a clock.

### 1.1 Why the chain needs a rule

A and B have one source per register (west, north), so they are pure shift registers and cannot collide. `c_up`
has **two** sources: the result passing from the south, and the PE's own launch. Within a tile, row i launches at
e + i + j (e = fired + lead + K) and climbs i hops. It reaches the edge at e + j + 2i: every other clock, 2h − 1
clocks a tile.

The next tile's launch wavefront starts at row 0 and sweeps south behind the climbing results, closing at 2 PEs a
clock. Row r's result passes row s at e + j + 2r − s, and the next tile's row s launches at e + g + j + s. These
meet when g = 2(r − s).

On a 16 × 16 array at K = 16:
- tile n's row 8 launches at 24;
- it reaches row 0 at 32;
- tile n+1's row 0 launches at 32 into the same register.

At an odd gap they cross between clocks. #893's Streamer refuses an even gap of 2..2h − 2. At K = 16 a tile takes
17 clocks, where the RTL's old rule took 31.

### 1.2 What the receiver does today, and why it is not hardware

At an odd gap, tile n+1's results fill tile n's empty slots, so a column delivers two tiles interleaved.
- **The receiver is modelled.** The Combiner has one north FIFO per column (`combiner.hpp`). A row of w words
  leaves only when every column holds its element, and it is written into the L2 as one row, after the epilogue or
  the merge.
- **Its tags are not hardware.** Each `ArrayResult` carries its full `command` and `row`, and `array_row()` (#893)
  searches each column's FIFO for the tile's next element by command. The hardware's north link carries a 32-bit
  word and a valid bit, not a command number and a row index.

### 1.3 What is not recorded or shown

aflow records the A and B stream buffers, the PEs and the edges. Results appear only as marks leaving the north
edge. The receiving buffer is in no record and on no screen:
- its FIFOs' occupancy;
- a row's assembly from its skewed, interleaved elements;
- the row's write into the L2, or its wait for the crossing.

So the viewer does not show how the gaps in the element stream collapse into whole rows.

### 1.4 The L2's banks

Interleaved results reach the L2 as rows up to one a KPU clock. The L2 has 4 banks at 250 MHz, with 2 read ports
and 1 write port each.
- Slot s's row k is in bank (16s + k) mod 4 = k mod 4, so **every slot starts at bank 0**. Two tiles' rows meet in
  a bank.
- The 16-entry crossing fills, and rows wait in the FIFOs (`write_waits()`).
- The L2-merge contrast program went from 1887 clocks to 1936.

That is a placement question, not a capacity one: decision 3.

### 1.5 What this plan settles

1. **A phase bit** on every result, from the edge streams: the only thing besides the word that the north link
   carries.
2. **A receiver** that sorts each column by phase, builds rows from the FIFO heads, and knows each row's tile from
   the order the Streamer fired. No command or row number travels with a result.
3. **The bank placement measured** against two reads and two writes in flight, and a placement change filed if the
   measurement asks for one.
4. **The result side recorded and shown.**

## 2. Architecture

```
            B (south)
               |
               v
A (east) -> [ PE(i,j): acc, c_up ]          A's `last` element carries the phase bit p = parity(e)
               ^      |                     a launch writes { word, valid, p } into c_up
               |      | climbs one PE a clock (one chain a column; the odd-gap rule keeps it collision free)
               |      v
      init (from the south edge)
                      |  column j: tile with phase p at e + j + 2i, the other phase in the odd slots between
                      v
  +----------------------- the receiving L1 stream buffer (in the Combiner) ------------------------+
  |  column 0            column 1                    column w-1                                      |
  |  [FIFO p=0][FIFO p=1] [FIFO p=0][FIFO p=1]  ...  [FIFO p=0][FIFO p=1]   <- steered by the bit       |
  |      \________________________|____________________________/                                     |
  |                               | row i of phase p is whole when every column's p-FIFO has a head   |
  |  phase queues:  p=0: [cmd n,   cmd n+2 ...]    <- filled in fire order by the Streamer            |
  |                 p=1: [cmd n+1, ...]            the head names the row's tile, slot, epilogue, rows |
  +---------------------------------------------------------------------------------------------------+
                      | one vector of w words: epilogue or merge
                      v
                L2 (250 MHz, 4 banks: 2 read ports, 1 write port each) <- the BlockMover's pushes share the write ports
```

## 3. Design

### 3.1 The candidates, and the decision

| | Candidate | Per PE | Verdict |
|---|---|---|---|
| A | **One chain, the odd-gap rule (#893), a phase bit** | 1 bit on the A element and in `c_up` | **Decided.** Pure propagation, no counter; one clock a tile at an even K |
| B | Sample and shift a column out as one block | a sample register, a delay counter | Withdrawn: a counter in every PE, and a column-wide schedule that the propagation does not need |
| C | One-entry hold: the sample waits for a free slot | a hold register, an empty-slot test | Not taken: variable latency, and the rule is simpler |
| D | Two north chains a column | a second register and link | Not taken: twice the wires for a clock a tile |
| E | The generator picks K ≥ 2h − 1 | — | Not taken: small K is what small arrays and #880 need |

### 3.2 At most two tiles a column, of opposite phase

Take the phase of a reduction as **p = parity(e)**, e being its end clock (fired + lead + K). Its results reach
column j's edge at e + j + 2i, so every word of that tile arrives in a clock of parity p + j.

- **Two tiles of the same phase never overlap in a column.** Their gap is even, so the rule makes it at least
  2h − 1, h being the earlier one's rows. The earlier one's last row leaves at e + j + 2h − 2, before the later one's
  first.
- **Two tiles of opposite phase may overlap**, and they occupy alternate clocks.
- So each phase delivers one tile at a time, in row order, to each column.

**WRONG** (a bit that toggles per tile):

```cpp
// Fails for unequal tiles. Tile n is 16 x 16; tile n+1, 2 x 2 with K = 2, ends 17 after it; the rule puts
// tile n+2 4 after n+1 (2 would collide with n+1, 3 makes 20 with n, even). n+2 ends 21 after n, inside n's
// 31 clocks: n and n+2 overlap in a column with the same toggle bit, and their rows mix in one FIFO.
// By parity, n+2 (21 after n, odd) has n+1's phase, and n+1's last row has left before n+2's first.
phase_ = !phase_;
```

**CORRECT** (the bit is the parity of the reduction's end, which is what the rule's parity is about):

```cpp
// streamer.hpp, when a reduction-ending command fires: its end e, and the phase its results arrive in.
const std::int64_t e = std::int64_t(now) + lead_of(c) + c.k;
const bool phase = (e & 1) != 0;          // written on every A element of the command, like `last` and `negate`
```

The bit travels on the A elements (`L1Element::phase`), as `first`, `last`, `init` and `negate` do. The PE copies
it into `c_up` on `last`, and `ArrayResult::phase` carries it to the receiver. Everything still streams from the
edges.

**The bit is redundant with time, on purpose.** A word of phase p reaches column j's FIFO in a clock of parity
p + j + (the link's latency). A receiver could derive the phase from its own clock and so carry no wire. The model
carries the bit and **checks it against the arrival clock**, a fault on a mismatch. **The RTL carries the wire**
(decided 2026-12-16); deriving it from the clock is an optimization for later, with this check as its acceptance.

### 3.3 The receiver

```cpp
// combiner.hpp: the result side of L1, per column j and phase p
std::array<std::deque<Word>, 2> fifo_[C];   // Word: { value, padded }; no command, no row
std::array<std::deque<std::size_t>, 2> queue_;   // the result tiles of each phase, in fire order (indices into tiles_)
std::array<std::uint32_t, 2> row_;           // the next row of each phase's head tile
```

- **Steering.** A word goes into `fifo_[j][phase]`. A word with no tile in its phase's queue is an `L1Fault`. A word
  past the depth is a fault, as today.
- **The queues.** When the Streamer fires a reduction-ending command, it pushes the tile onto `queue_[phase]`: the
  Combiner already learns the program's result tiles up front, and the phase is what is new. The head of
  `queue_[p]` is the tile whose rows phase p is delivering.
- **A row.** Row `row_[p]` of phase p's head tile is whole when `fifo_[j][p]` has a head for every column j of
  that tile (w columns). The heads are popped together, and the epilogue or the merge is applied. The row is written
  as one vector, or waits in the FIFOs while the L2's crossing is full (`write_waits()`, as #893 does).
- **The next tile.** After row h − 1, `queue_[p]` pops and `row_[p]` resets.
- **The skew.** For a few clocks, column 0 may hold the next same-phase tile's row 0 behind the current tile's row
  h − 1, while column w − 1 is still finishing. Order keeps them apart. The heads are always one tile's one row,
  and a column's new tile is behind its old one in the FIFO.
- **Two phases, two rows ready.** When both phases have a whole row in one clock, the older tile's goes first: the
  L2 program is in order, and the Release behind it is what waits.
- **Merges.** A merge tile needs its partial staged (`start_partial`). The partials stay in fire order, so a
  merge tile of one phase may wait in its FIFOs behind the other phase's. The depth bounds that, and the fault
  stays.

**The queue's depth is 3** (decided 2026-12-16, revised from 2 the same day).
- **What tiles need.** Equal tiles need one tile a phase, and a tile finishing in the far columns with the next of
  its phase starting in column 0 need two. The receiver also writes one row a clock, older tile first, so a tile
  can stay up to 8 clocks past its rows being whole (13 when the L2 makes rows wait). In 600 random sequences of
  shapes on an 8 × 8 array, 46 needed three tiles in a phase and none needed four.
- **Why not 2.** At depth 2, no check made from the commands alone was both sound and tight. Each extra entry is a
  slot, a row count and an epilogue: a few dozen bits.
- **The guard.** The receiver faults on a fourth tile.
- **The check before a run.** `receiver_refusal` (combiner.hpp) refuses a Streamer program that can put a fourth
  tile of one phase in the receiver, from the commands alone, as a bound every schedule meets:
  - a tile is in the receiver from its end e until its last row is written: w + 2h − 3 clocks for the row to be
    whole at its far column, plus ⌈h/2⌉ for the rows written ahead of it;
  - each later tile of its phase ends an even gap after the one before, at least that one's 2h − 1 (the drain
    rule);
  - every command between them adds its interval, max(K, h, w).
- **Who runs it.** L-CA's planning (run_distributed refuses before the machine runs), and **csp-gen before it
  writes a program**: csp-gen runs L-B once, for the order L-CA plans in (decided 2026-12-16).
- **The check is tested against the receiver itself.** A random sweep of 1200 sequences found that every one which
  needed a fourth tile (29 of them) had been refused.
- **What it still accepts.** Equal tiles, and ragged edges in M, N and both, at full and short K. A full h for the
  written-ahead term would refuse a ragged edge at K = 4.
- **What it does not cover: the L2 stalling.** The bound assumes the crossing into the L2 takes the rows. While it
  stays full, rows wait in the FIFOs and no tile is written. Then even single-element tiles 2 clocks apart can
  fill a phase. The receiver's fault is the guard for that, and keeping the L2's banks free is the placement's job
  (§3.4).

**What the model keeps, for checking only.** `ArrayResult` keeps `command` and `row` as shadow fields, which the
receiver may not read to steer. After it builds a row, it **asserts** that every word's shadow command and row are
its head tile's and `row_[p]`. A receiver that steers wrongly then faults on the first wrong word, not on a wrong
value tiles later.

### 3.4 The L2's banks: placement, not capacity

The L2 has 4 banks, each with 2 read ports and 1 write port, at 250 MHz: 8 row reads and 4 row writes an L2 clock,
which is 2 reads and 1 write a KPU clock. The capacity stays. **The placement has to let the concurrent rows meet
different banks:**
- **The reads:** the Streamer's A row and B row, every KPU clock.
- **The writes:** the BlockMover's push from L3, and the Combiner's result rows, now from two tiles interleaved.

Today every slot starts at bank 0, so slot choice cannot spread them. The plan measures per bank on rungs 1 and 2:
- the conflicts (`BankStats::stalls`), split by the reader or writer that waited;
- the Combiner's `write_waits()`;
- the BlockMover's write waits.

Then it compares slot s's base bank at 0 (today) with a base bank of s mod 4. If the measurement asks for a
placement change, that is its own issue: the bank is derived from the slot, so the change is the L2's slot-to-bank
map in the deployment, and the program does not change.

### 3.5 The result side, recorded and shown

aflow version 4 adds, per node, **`node<n>.results`**, with each result row's:
- tile, row, phase and slot;
- the clock its first word entered a FIFO;
- the clock it was whole;
- the clock it was written into the L2's crossing;
- its wait (clocks whole but not written).

It also adds each column's **phase FIFOs' occupancy** in the clocks recorded.

The array view gains a **receiving-buffer strip** above the north edge: each column's two phase FIFOs, coloured by
tile, and the row being assembled. A row marker shows when a row leaves for the L2. The array schedule gains each
tile's **rows-written** span. Then the interleave shows as two colours alternating on a column, collapsing into
whole rows. A row waiting for the L2 shows as a wait.

`aflow_check.py` gains:
- **A15:** a row is whole only when every column of its tile holds its element, and it is written no earlier.
- **A16:** each phase FIFO's occupancy is its words in minus its words out, never past the depth.
- **A17:** a column's words of one phase belong to one tile at a time, in row order. A tile's words all arrive in
  clocks of parity p + j (+ the link's latency).

## 4. Implementation Steps

The array first (decision 4), each step its own PR.

1. **The phase bit, from the edge:**
   - `l1_lanes.hpp`: `L1Element::phase`;
   - `streamer.hpp`: p = parity(e) on a reduction-ending command's A elements;
   - `pe_array.hpp`: `Result::phase`, copied on `last`, and `ArrayResult::phase`. `command` and `row` become
     shadow fields, documented as not on the wire;
   - tests: a tile's words all carry its p; two interleaved tiles carry opposite bits; each arrives in its parity's
     clocks.
2. **The receiver** (`combiner.hpp`):
   - the phase FIFOs, the phase queues, the row build from the heads, the older-first rule and the queue's depth
     fault (depth 3);
   - `receiver_refusal`, run by L-CA's planning and by `tools/csp-gen` before it writes: refuse a node's tile
     sequence that can put a fourth tile of one phase in the receiver (§3.3), tested on refused and accepted shapes
     and against the receiver by a random sweep;
   - `array_row()`'s search by command goes; the shadow check takes its place;
   - tests: rung 4's interleave and #893's four-tile case, now steered by phase. A short tile behind a tall one. A
     forced wrong bit (a test hook, like `drain_adjust`) faults. The FIFO depth's high-water mark.
3. **Rungs 1 and 2 at L-CA**: values against L-B, and the clocks unchanged from #893's (rung 1 at 499, rung 2 at
   644, l2acc at 1936). The receiver changes what steers, not when. **Done** (2026-12-16): all three at those clocks, every tile
   L-B's, pinned by `kpu_run_rung_*`. Steps 5 and 6 come next, then step 4 (reordered 2026-12-16: the view helps
   read the placement's measurement).
4. **The bank placement measured** (§3.4): per bank, per reader and writer, base bank 0 against s mod 4, with the
   numbers in `tests/program/csp2/README.md`. A follow-up issue if it asks for a change. **Done** (2026-12-16):
   `L2::Config::bank_skew` and each bank's conflicts by who waited (`BankStats::waited`), measured by
   `test_cycle_l2_bank_placement`. On l2acc, the skew spreads the conflicts over the banks: bank 0 goes from 54 to
   at most 37 a bank. The total stays (117 to 119), and so do the result rows' conflicts (16 to 15): two tiles'
   rows at one a KPU clock are the L2's whole write capacity. The gain is 9 clocks of 1936, and 3 of 499 on
   rung 1. It does not ask for a change, so there is no follow-up issue. The verdict is about today's model only:
   4 banks of 2 read ports and 1 write port. `docs/plans/l2-bank-architecture.md` replaces that model with real
   SRAM macros and grouped placement.
5. **The record:**
   - `combiner.hpp`: a `CombinerObserver` (`on_word_in`, `on_row_whole`, `on_row_written`), null by default;
   - `cycle/record/aflow_recorder.hpp`: version 4;
   - `docs/02-simulation/aflow-format.md`;
   - `tools/trace/aflow_check.py`: A15 to A17, each with a test that breaks a clean record.
   **Done** (2026-12-16). The Combiner reports each word into a phase FIFO, each row's write and the FIFOs at
   the end of each clock. aflow version 4 records them as `results`, `rwords` and `fifos`. A row's "whole" is the
   clock its last column's word came in, and its wait is `written − whole`. On l2acc, 16 rows waited, at most
   9 clocks, and the FIFOs held at most 12 of 16.
6. **The view:** `tools/visualization/array/` (`array_data.js`, `index.html`): the receiving-buffer strip, row
   markers, the rows-written span; `test_viewer.py`. **Done** (2026-12-16). The strip draws each column's two phase
   FIFOs from the record's words and rows, held to its frames clock by clock, in each tile's colour. The row markers
   and the rows-written span use the same colours. On l2acc the first tiles' interleave shows on all 16 columns at
   once (clock 248).
7. **L-T1:** its chains are spaced `rows` apart (`distributed_transactional.hpp`, `close_chain`). Compare its out1
   with L-CA's interleaved rows on rungs 1 and 2, and align them with a test, or record why L-T1's bound holds.
8. **The RTL:** hand the phase bit, the PE's copy into `c_up`, the receiver and the odd-gap rule to
   embodied-ai-soc-generator (`pe.py`, `streamer.py`), with these tests as its acceptance.

## 5. Verification

```bash
cmake --build build -j12 && (cd build && ctest -j12 --output-on-failure)        # then build_clang
build/tests/cycle/test_cycle_pe_array      # phase = parity(e) on every word; arrival parity p + j; the even-gap sweep unchanged
build/tests/cycle/test_cycle_combiner      # rows built by phase; short behind tall; a wrong bit faults; queue depth
build/tools/kpu-run/kpu-run --program tests/program/csp2/matmul_int8_32x16x32_t16_pe16.csp \
    --deploy tests/program/deploy/kpu_dmm_1x1_pe16.json --run-dir runs/rung1 --aflow on
python3 tools/trace/aflow_check.py runs/rung1/aflow           # PASS, A0-A17
```

Expected:
- **Rung 1:** the tiles 17 clocks apart (the odd-gap rule), the interleave visible and steered by phase, 499 clocks.
- **Rung 2:** 644 clocks, with K in the PEs.
- **l2acc:** 1936 clocks, with the bank conflicts measured per writer.
- **Values:** every L-CA run's values match L-B's.
- **The array view:** two phases alternating on a column, and whole rows leaving the receiving buffer.

## 6. Key Invariants

- **Pure propagation:** one north chain a column, one PE a clock, no counter in a PE. The odd-gap rule keeps it
  collision free, and `NORTH_COLLISION` stays as the proof.
- **The phase is the parity of the reduction's end.** At most one tile of each phase is in a column at a time, and
  its words arrive in row order.
- **The wire carries a word, a valid bit and the phase bit.** The receiver steers by the phase and by order alone.
  The shadow command and row are checked, never read to steer.
- **Everything streams from the edges:** the phase rides the A stream with `first` and `last`.
- **A row is written whole**, never a word at a time, and the older tile's row first. A row may wait for the L2,
  and a FIFO or a phase queue past its depth is a fault.
- **The L2's capacity is fixed and measured.** Concurrency comes from where the slots sit on the banks.
- **The result side is in the record:** every row's assembly and write is in aflow and on the viewer.
- **Values unchanged:** every level's values match L-B's per tile.

## 7. Decisions (2026-12-16)

- **The phase bit's wire: the RTL carries it.** Deriving it at the receiver from the clock and column is an
  optimization for later. The model's check of the bit against the arrival clock stays either way.
- **The phase queue's depth is 3**, revised from 2 when the receiver's own row writes were measured (§3.3). L-CA's
  planning refuses a sequence that would need more, and csp-gen runs that check (with L-B, for L-CA's order)
  before it writes a program.
