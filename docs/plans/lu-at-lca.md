# LU at L-CA: Mapping getrf, trsm, laswp and the Trailing Update onto the Compute Tile

**Date:** 2026-12-02
**Status:** Design approved (2026-12-02, the decisions in §7). Steps 1–5 done. Step 5's design (§3.4)
approved 2026-12-03, with Q8–Q10 decided (§7.1).

## 1. Problem Statement

LU bound to a mesh runs at L-B:
- The mesh L-B runs getrf, laswp, trsm_ll, trsm_ur and gemm_sub (#738).
- All 186 bindings of the program-model study pass D0–D6 (`docs/analysis/domain-flow-program-models/06-binding-lu.md`).
- The checker refuses ambiguous reads (#739).
- With #741 (L2 serves the Streamer first), the cycle-level machine runs every streamed matmul binding the study made: P1 and block-cyclic SUMMA, on 2x2/64, 4x4/64 and 4x4/128, every tile matching L-B.

**L-CA refuses LU before it runs** (`run_distributed.hpp`, `unsupported()`). The compute tile it models
(L2 → Streamer → L1 → PE array → north FIFOs → Combiner → L2) can do none of LU's five calls:

| LU needs | the compute tile at L-CA today |
|---|---|
| fp32 products, summed in fp32 | the PE array is integer: int8 operands, int32 accumulators (`pe_array.hpp`) |
| an update in place, C − L · U | a gemm writes a fresh result. Its C can start from an init stream (`accumulator-init-stream.md`, step 2), but always adds |
| getrf: a pivot search and T dependent eliminations | nothing. The plans say getrf, trsm and laswp have "array mappings [that] are not designed" (`l2-reuse-and-fabric-pipeline-view.md`) |
| trsm: a triangular solve | nothing |
| laswp: a row permutation, chosen at run time | the BlockMover transforms tiles on their way into L2 (P7's transpose), but with no run-time permutation |
| the pivot, carried from getrf to every laswp and trsm_ll | the mesh L-B carries it in the tile's payload; the hardware has no place for it |

The study measured why this matters. In every LU binding the getrf chain is the critical path: 37% of it, with
every getrf on it (06 §6.6). The cycle cost of getrf is the binding's largest lever, and today it is an
assumed constant (160 cycles in the replay). L-CA must derive it from a datapath.

## 2. Architecture

The compute tile, with what this plan adds marked `[+]`:

```
              L3 slot ──── BlockMover feed ───────────────────────────►  L2 slot
                           [+] row permutation, by the pivot          (A, B, init, pivot)
                               (laswp; trsm_ll's swap)                      │
                                                                            │  Streamer reads first (#741)
                                                                            ▼
   pivot vector tile ──► BlockMover                          Streamer ──► L1 lanes
   [+] a second result                                       [+] fp32 lanes, [+] MAC sign bit
                                                                            │
                                                                            ▼
                                        init stream (C) ──►  PE array, output-stationary
                                        (existing, step 2)   [+] fp32 MAC: c += a * b, or c -= a * b
                                                                            │ results north
                                                                            ▼
                                                             north FIFOs ──► Combiner ──► L2
                                                                                │
                              [+] panel unit (beside the Combiner, on L2's ports, after the Streamer):
                                  getrf (with its pivot), trtri_l, trtri_u: the diagonal tile's work
```

## 3. Design

### 3.1 The five calls, mapped

| call | where | how |
|---|---|---|
| `gemm_sub(c, l, u)` | PE array | c is streamed into the accumulators as the init stream (existing); each product is subtracted (a MAC sign bit per command) |
| `trsm_ll(d, x)` | BlockMover + PE array | the program states it as `laswp` + `gemm(L⁻¹, ·)`; L⁻¹ comes from `trtri_l` (below) |
| `trsm_ur(d, x)` | PE array | stated as `gemm(·, U⁻¹)`; U⁻¹ comes from `trtri_u` |
| `laswp(p, x)` | BlockMover | a row permutation on the feed into L2, by the pivot vector tile p |
| `getrf(x)` | panel unit | the diagonal factorization; it writes the factors and the pivot vector as two results |
| `trtri_l(d)`, `trtri_u(d)` (new) | panel unit | the inverses of the unit-lower and upper factors, once per step |

After this, the **array** does every product in LU: the trailing update and both panels. Only the
**diagonal tile's** work, one tile per step, runs anywhere else.

### 3.2 The program states the algorithm; L-B runs the same one

The trap is an L-CA that computes trsm by multiplying with an inverse while L-B substitutes. The values
would then differ in the last bits, and the per-tile check would need a tolerance where none is due.
Bit equality is the bar where the same computation is repeated (CLAUDE.md, ADR 0001 D5).

```
// WRONG: L-CA swaps in another algorithm behind the same call; L-B still substitutes.
call trsm_ll(l2[0]:4, l2[0]:1) to LU[0,2] ...        // L-B: forward substitution
                                                      // L-CA: secretly L^-1 . x on the array

// CORRECT: the bound program says what is computed, and every level runs exactly that.
call getrf(l2[0]:0) to LU[0,0], P[0] ...              // the factors, and the pivot as its own tile
call trtri_l(l2[0]:2) to Li[0] ...                    // L^-1, once per step
feed A[0,2] from l3[0]:1 to l2[0]:1 permute P[0] ...  // laswp on the BlockMover's write
call gemm(l2[0]:5, l2[0]:1) to LU[0,2] ...            // L^-1 . (P x) on the array
```

The binder (`bind_lu.py`, and in time the compiler) emits the second form. L-B gains `trtri_l` and `trtri_u`,
and the permuted feed. Its result then equals L-CA's bit for bit, and both differ from the substituting
form only as a reordering of the same mathematics. The flat machine's kernels keep substitution for the
flat programs.

### 3.3 The pivot is a tile

Today the mesh L-B carries the pivot in the factored tile's payload (#738). Hardware has no such place, so:
- **The pivot is its own residency:** an int32 vector tile of T entries, `P[k]`, which getrf writes as a
  second result.
- **It moves like any tile:** pushed with credit, read by the BlockMover that permutes a feed.
- **No sideband is needed.** It costs a slot wherever it is held. (This plan first said the bindings had
  already counted that slot. They had not: step 3 found one binding of 128 that no longer fits, at its L3
  limit. See step 3.)
- **The format gains a call with two results** (`to LU[k,k], P[k]`). 06 §6.9 item 3 named this gap.

### 3.4 The panel unit

(Design approved 2026-12-03, with the user's Q8–Q10 in §7.1.)

A small fp32 datapath beside the Combiner, in the KPU's clock domain. It runs the diagonal tile's three calls,
one tile at a time: getrf, trtri_l and trtri_u.

```
             L2 (250 MHz)                                     panel unit (KPU clock)
   ┌──────────────────────────┐   read port (waits;   ┌──────────────────────────────────────────────┐
   │ readers: Streamer first, │   rotates with the    │  command queue (program order, like the     │
   │ then the ones that wait ─┼── Writebacks and ───► │  Streamer's): getrf | trtri_l | trtri_u      │
   │                          │   the merges' reads)  │                                              │
   │ writers: Combiner first, │                       │  tile register file: T x T fp32, a row or a  │
   │ then the ones that wait ◄┼── write port (waits; ─│  column per port per clock (2R, 2W)          │
   │                          │   rotates with the    │      │                    ▲                  │
   └──────────────────────────┘   BlockMover ports)   │      ▼                    │                  │
          ▲  tile-ready tokens ───────────────────►   │  T lanes: an FMA and a divider each,         │
          │  slot credits (its Results) ◄─────────    │  pipelined   +  a compare tree, log2 T deep  │
                                                      └──────────────────────────────────────────────┘
```

**Its ports.** One L2 read port and one write port, both of the kind that can wait:
- **Reads:** after the Streamer's (#741), taking turns with the BlockMovers' Writebacks and the Combiner's reads
  of its partials.
- **Writes:** after the Combiner's, taking turns with the BlockMover ports in the concurrency manager.
- **It never faults at a port.** It holds a whole tile in its register file, so a late row only delays it.
  The Streamer and the Combiner keep their fixed depths, and a Streamer row is never delayed past its read delay
  (§6).

**Its program.** A queue of commands, in the program's order, as the Streamer has:

```cpp
struct PanelCommand {                 // panel_program.hpp, as built in 5b
    enum class Op : std::uint8_t { Getrf, TrtriL, TrtriU };
    struct Tile { std::uint32_t slot = 0; TileID tile{}; };
    Op op = Op::Getrf;
    std::uint32_t n = 0;              // the tile's rows and columns
    Tile in;                          // the tile it reads
    Tile out;                         // the factors, or the inverse
    std::optional<Tile> pivot;        // getrf's second result: n rows of one int32
};
```

- **A command fires** when it holds its operand's tile-ready token, and the credit of each slot it writes. It is
  those slots' producer, as the Streamer is for the Combiner's results: a slot's credit returns to its next
  producer, whichever unit that is (l2_program.hpp).
- **Its results go through the call's channel,** `cf[n] -> l2[n]`, as every call's do (Q8). L-CA sends a call to
  the panel unit by its op.
- **The L2 program** gains no new kinds. A Feed and a Result each gain a field naming their unit, Streamer or
  panel. A panel Feed is a consumer of its tile and counts toward its Release, as any Feed does.
- **One command at a time.** It loads its tile (T reads), computes, then writes its results. The panel unit does
  not overlap commands. That could be added later, if measured on the critical path.

**It reads every operand from L2.** trtri_l and trtri_u read `LU[k,k]` again, though getrf has just written it.
Reuse must be stated in the program (memory: reuse is deliberate):

```
// WRONG: the panel unit keeps getrf's factors in its register file for the trtri that follows.
//        L-B never sees that reuse, and the slot's reads no longer match the program's.
// CORRECT: each command reads its operand from its L2 slot, as the call names it.
call getrf(A[0,0] at l2[0]:0) to LU[0,0] at l2[0]:2 reads 3, P[0] at l2[0]:3 reads 1 via cc0;
call trtri_l(LU[0,0] at l2[0]:2) to Li[0] at l2[0]:4 reads 1 via cc0;
call trtri_u(LU[0,0] at l2[0]:2) to Ui[0] at l2[0]:5 reads 1 via cc0;
```

**Its register file** is two T × T fp32 tiles, T = `lanes` (16 by default): 2 KiB at 16. One holds the tile it
reads (getrf factors it in place); the other, trtri's inverse, since every lane of trtri writes and would
overwrite the factors it still reads. A larger diagonal tile is refused before the run. Its ports are not modelled
apart: a micro-op reads at most two rows or columns, and one issues a clock.

**Its datapath is the algorithm.** The panel unit computes on its register file, micro-op by micro-op. It does not
call L-B's kernel and add a delay: the step's tests compare the two, and a shared function would make that test
vacuous. The algorithms below are defined once, and L-B's kernels are written to them (step 5a).

- **getrf, column d** (m = T − 1 − d rows below the diagonal), as L-B's kernel does it:
  1. **The pivot search** over column d, rows d … T − 1, on the compare tree. The result must be L-B's scan
     exactly: the largest |a|, the lowest row on a tie. A NaN is never chosen, except in row d, where it is kept.
     A tree whose comparator only asks "is the right larger?" gets the NaN case wrong:

     ```
     // rows d..d+3 = 1, 2, NaN, 5.   L-B's scan: row d+3.
     // WRONG tree: (d,d+1) -> d+1; (d+2,d+3) -> d+2, since 5 > NaN is false; then NaN wins: row d+1.
     // CORRECT: a NaN below row d compares as smaller than every number; in row d it wins.
     ```
  2. **The swap** of rows d and the pivot's, if they differ: one clock. The pivot tile's entry d is recorded.
  3. **The multipliers:** a zero pivot skips 3 and 4, as L-B does. Otherwise, each a(r, d) for r > d is divided
     by the pivot, one vector divide on column d. It is a true divide, as L-B's is (Q10).
  4. **The rank-1 update:** each row r > d, columns d + 1 … T − 1, gets a ← fma(−f_r, u, a): one row a clock
     (Q9).
- **trtri_l** (X = L⁻¹, L unit lower, read below the diagonal only). Row by row, a = 0 … T − 1: x ← e_a, then
  x ← fma(−L[a,b], X[b], x) for b = 0 … a − 1, on every lane. The b order is oldest row first, so rows interleave
  in the FMA pipeline.
- **trtri_u** (Y = U⁻¹, U upper, the diagonal included). Row by row, a = T − 1 … 0: x ← e_a, then
  x ← fma(−U[a,b], Y[b], x) for b = T − 1 … a + 1, then Y[a] ← x / U[a,a], on every lane. The b order is again
  oldest row first. A zero on U's diagonal gives IEEE infinities and NaNs, the same at both levels: both are
  simulated on the same host.
- **Every lane computes.** A lane whose result is structurally zero still runs its operations, at both levels.
  So the bits agree, the sign of a zero and which elements are NaN included. A NaN's own bits are not compared:
  x86 propagates the NaN of whichever operand the compiler's FMA form puts first, so two builds of one
  expression can differ there (found in 5b).

**Its timing is its datapath's, as state.** The panel unit issues micro-ops clock by clock: a micro-op issues when
its unit is free and its operands' rows or columns are written (a scoreboard). The clocks come from that, not
from a formula:

```cpp
// WRONG: a constant, or a formula, for the call's clocks (the replay's 160).
done = start + T * T + T * log2(T);
// CORRECT: issue micro-ops against the units and a scoreboard; the call ends when its last write leaves.
struct Config {
    std::uint32_t lanes = 16;          // T: the largest diagonal tile
    std::uint32_t fma_latency = 4;     // KPU clocks, pipelined: one issue a clock
    std::uint32_t div_latency = 12;    // KPU clocks, pipelined
    std::uint32_t row_bytes = 256;     // the L2's row
};
```

The latencies are assumptions, set by the deck, until the RTL sets them. With these, the estimates at T = 16
(not a model's measurement) are:

| | compute | dominated by |
|---|---|---|
| getrf | about 440 clocks | 16 divides of 12 clocks; the updates' 120 rows |
| trtri_l | about 140 | 120 FMAs, rows interleaved |
| trtri_u | about 280 | each row's divide and FMA latency, in series |

Each call also loads 16 rows and writes 16 (getrf writes 32: its pivot is 16 rows of one word, its tile's layout,
so its drain is an ordinary Writeback).

**What it does to the critical path.** With trsm as an inverse and a gemm (Q2), all three calls are on every
step's chain: getrf, then trtri_l and trtri_u, then the panels' gemms, then the next diagonal tile's gemm_sub.
The estimates put the step's panel work near 900 clocks, against the replay's 160 for getrf. Step 7 measures it,
and 06 is updated. Ways to cut it, each measured first and none in this plan:
- trtri_l and trtri_u interleaved on the unit: they are independent, so one fills the other's divide bubbles;
- a second panel unit;
- the next column's pivot search starting as the update produces that column (look-ahead within getrf).

**The number system is fp32.** L-B's LU kernels are fp32, and so is the panel unit. Another number system is
refused before the run, as L-B refuses it.

### 3.5 fp32 on the array

- **The number system is the deck's:** the PE array's MAC takes it through the numeric registry (Universal), and is not hard-coded.
- **The MAC's order and rounding must be L-B's.** L-B's fp32 `MatMulAccum` sums k = 0 … K − 1 in float.
  The PE computes the same sequence, `c ← c ± a · b`.
- **Fused or unfused,** the choice must be the same on both, or the bits differ (Q5).

## 4. Implementation Steps

Each step is one PR, with its regression tests.

1. **fp32 MAC on the PE array, fused** (`include/sw/kpu/cycle/compute/pe_array.hpp`, `l1_lanes.hpp`, `streamer.hpp`,
   and L-B's fp32 `MatMulAccum` in `tile_kernels.hpp`):
   - the number system comes from the deck;
   - the MAC is c ← fma(a, b, c), and L-B's fp32 kernel is the same, by `std::fma` (Q5);
   - an fp32 P1 binding runs at L-CA, bit for bit with L-B;
   - `unsupported()` accepts an fp32 gemm.
2. **The MAC sign bit, and gemm_sub as init + subtract** (`pe_array.hpp`, `streamer.hpp`, `run_distributed.hpp`):
   - a gemm_sub runs at L-CA from the init stream;
   - L-B's gemm_sub is already c − l · u in this order.
   - **Done:**
     - The init stream is new hardware in the cycle core: an init register per PE, climbing north from the
       south edge, and a latch.
     - The Streamer reads c's rows first, then A's and B's after a lead of R clocks. R − 2 is the measured
       minimum, and a test holds it.
     - **An fp32 chain resumed from an L2 partial stays refused.** Resuming one in place needs the slot read as
       the init and rewritten by the result, which no LU binding needs. It is a later step.
3. **The pivot vector tile and the call with two results** (`distributed.hpp`, `distributed_text.hpp`,
   `distributed_behavioral.hpp`, `distributed_check.hpp`):
   - getrf writes `LU[k,k], P[k]`;
   - L-B carries the pivot as a tile, not a payload.
   - **Done:**
     - The form is `call getrf(x) to LU[k,k] at s reads n, P[k] at s2 reads n2 via ch`: a second result through
       the call's own channel, in another of its slots. Only getrf writes one, and it always does.
     - **The pivot tile:** int32, as tall as the diagonal tile; entry d is the row swapped with row d (d
       itself for none). getrf's kernel records a swap only where the rows differ, in increasing d, so the
       two forms convert exactly. An entry outside d to height − 1 is refused.
     - **The consumers** read it as an operand: `laswp(p, x)`, `trsm_ll(d, p, x)`. Until step 4 the binder
       feeds `P[k]` into L2 through `bm.a`.
     - **D4** counts the second result's residency. replay.py reads the form too.
     - **L-CA** refuses a call with two results until the panel unit (step 5).
     - **The bindings:** over the grid in 06 §6.6 (288 configurations), 127 fit, against 128 before. Every
       one passes D0–D5, D6 bit for bit with the flat machine's LU (two seeds), and replay.py's checks. The
       one lost was at its node's L3 limit. 06's "186" came from a grid it does not record, which this
       step could not reproduce.
4. **The permuted feed** (`block_mover.hpp`, L-B's feed, the format's `permute P[k]`):
   - laswp becomes a feed;
   - trsm_ll becomes a permuted feed and a gemm.
   - **4a done** (format, L-B, D4, binder, replay; the user's Q6 and Q7):
     - `feed X from l3[t]:a to l2[t]:b permute P[k] from l3[t]:p as Y reads n via ch`. The pivot is read by
       name from the feeding node's own L3, and the result, new values, takes the new name `Y`.
     - At L-B the words move whole, in getrf's order of swaps, so a tile of any number system permutes alike.
     - **laswp is a feed:** a laswp-only L tile is fed permuted as `LU[k,g]`, then drained. The binder emits no
       laswp call; L-B still runs one, for hand-written programs.
     - **trsm_ll is a permuted feed and a solve:** the feed writes `S[k,j]` (a temp tensor), and
       `trsm_ll(d, x)` solves without swapping. It becomes a gemm with the inverse in step 6.
     - **`P[k]` stays in L3.** The feeds read it there, so it no longer takes an L2 slot.
     - **The bindings:** 127 fit 06 §6.6's grid, as before. Every one passes D0–D5, D6 bit for bit, and
       replay.py. A step makes 6 fewer calls on the 4 x 4 tile test (30, not 36).
     - **L-CA refuses a permuted feed** until 4b gives the BlockMover its permuted write.
   - **4b done** (`block_mover.hpp`, `l2_program.hpp`, `run_distributed.hpp`):
     - **A permuted Move** is a DenseRows Move with a pivot address. It asks L3 for the pivot first (the
       tile's height of int32 entries, whole beats), then for the tile. Each lane's source row comes from
       the pivot, swaps applied in order as at L-B, and a lane goes to L2 once its source row is in.
     - **The L3 program** has two Reads for the feed, the pivot's and then the tile's, so the pivot slot's
       Release waits for this read too.
     - **A bad entry** (outside d to height − 1) is the mover's `BlockMoverFault`, as L-B refuses it.
     - **Columns:** a gemm's B streams by columns, and the BlockMover permutes rows only, so a permuted
       feed of a B operand is refused.
     - **Measured:** a permuted 16 x 16 fp32 feed from DRAM, drained and stored, matches L-B at L-CA. The
       LU bindings still stop at getrf, the panel unit's (step 5).
5. **The panel unit** (§3.4), in three PRs:
   - **5a. L-B's kernels, written to §3.4's algorithms** (`tile_kernels.hpp`):
     - getrf's update by `std::fma` (Q9);
     - `trtri_lower` and `trtri_upper`, new, with tests against a solve.
     - The flat machine's LU changes its last bits with getrf. Its tests and goldens are re-derived, as step 1's
       were.
     - **Done** (`test_lu_panel_kernels`):
       - getrf is bit for bit with §3.4's definition, and the test tells it from an unfused update. Built
         without contraction, the old kernel fails it.
       - The pivot scan's tie and NaN cases are tested, as §3.4 states them.
       - Each inverse is tested against its triangle, and reads only its own half. A singular U gives IEEE
         infinities and NaNs.
       - **No test or golden changed.** This host's Release builds (`-march=native`) already contracted
         `a -= f * u` to an FMA. A build that did not (MSVC's) now computes the fused bits too.
       - The inverses are functions on a T x T tile, not tile ops yet: step 6 makes them L-B's calls.
   - **5b. The panel unit** (new `include/sw/kpu/cycle/compute/panel_unit.hpp`, `l2.hpp`'s two ports,
     `l2_program.hpp`'s unit field):
     - tested in the single-tile rig: each call on random, tied, NaN and singular tiles, bit for bit with 5a's
       kernels;
     - its clocks per call recorded, and the ports' turns tested against a Streamer at its read delay.
     - **Done** (`test_cycle_panel_unit`):
       - getrf, trtri_l and trtri_u equal 5a's kernels bit for bit (NaNs as NaNs): random tiles, a tie, a NaN
         below and in the diagonal row, a zero column, an 8 x 8 tile, and getrf then both trtri, each reading
         `LU` from L2.
       - A naive compare tree fails the NaN test, as §3.4 says.
       - **The clocks** are the micro-ops', against an element scoreboard. A divider 12 clocks slower adds
         exactly 12 x 15 clocks to getrf: each column's divide is on the chain but the last's. Measured at
         T = 16 (FMA 4, divide 12):

         | | compute | load | store | §3.4's estimate |
         |---|---|---|---|---|
         | getrf | 397 | 40 | 32 | 440 |
         | trtri_l | 130 | 38 | 16 | 140 |
         | trtri_u | 319 | 41 | 16 | 280 |

         One step's three calls take about 1,030 clocks, against the replay's 160 for getrf.
       - A getrf beside a five-command GEMM chain: the Streamer never faults, and both results are exact.
       - **The program:** a Feed and a Result name their unit (`l2_panel_feed`, `l2_panel_result`). The L2
         sends the panel unit its own tokens and credits. `check_feeds` checks and steps the panel unit's
         queue, and names it in a deadlock. `build_compute` builds the unit when its options carry panel
         commands.
   - **5c. The node and the runner** (`l3_node.hpp`, `run_distributed.hpp`):
     - a node with panel commands builds the unit;
     - `unsupported()` accepts getrf with its two results, and trtri_l and trtri_u;
     - a getrf, its drains and its pivot's permuted feeds run at L-CA, bit for bit with L-B.
     - **Done:**
       - A node with panel commands builds the panel unit (`NodeProgram::panel`). A getrf call becomes a panel
         Feed, a panel command and two panel Results. The array's open chain goes on past it.
       - `unsupported()` accepts getrf: one square fp32 tile, up to the unit's 16 lanes, a row an L2 row.
       - **Measured:** on one node, a getrf's factors and pivot are drained; the pivot permutes a feed; LU and the
         permuted tile are stored. Every tile the machine leaves in L3, L2 and DRAM matches L-B (two seeds). The LU
         bindings now stop at trsm (step 6).
       - **trtri is not accepted yet.** L-B has no trtri call until step 6, and L-CA runs L-B first, so step 6
         accepts it.
       - The panel unit has no block in the structure record yet (kpu-structure has none to name).
6. **trtri at L-B, and the binder's new form** (`distributed_behavioral.hpp`, `bind/bind_lu.py`):
   - L-B's calls trtri_l and trtri_u, on 5a's kernels;
   - trsm becomes a permuted feed and a gemm with an inverse, as §3.2 shows.
7. **LU at L-CA** (`run_distributed.hpp`'s plan):
   - every call accepted;
   - every binding that fits 06 §6.6's grid runs, every tile checked against L-B;
   - 06 updated with measured cycles in place of the replay's.

## 5. Verification

- **Steps 1–2:** an fp32 P1 binding and a gemm_sub, each at L-CA, every tile bit for bit with L-B. Test: `test_cycle_run_distributed`.
- **Step 3:** the format round-trips a two-result call. D4 counts the pivot tile's reads, and L-B passes every binding rebound with `P[k]` (127 of 06 §6.6's grid).
- **Step 4:** a permuted feed lands each row where the pivot says, at L-B and L-CA alike.
- **Step 5:**
  - the panel unit's getrf, trtri_l and trtri_u equal L-B's kernels bit for bit, on random tiles, tiles with tied
    and NaN pivots, and singular tiles;
  - its clocks are recorded per call, and compared with §3.4's estimates;
  - with the panel unit reading and writing, a Streamer at its measured read delay never faults.
- **Step 7:**
  - `kpu-run --program <lu binding> --deploy <deck>` completes, with "every tile the machine left in L3, L2 and DRAM matches L-B's", for every binding that fits 06 §6.6's grid;
  - `check_run_dir.py` passes every run directory;
  - the critical path is measured at L-CA, and compared with the replay's estimate (06 §6.6).

## 6. Key Invariants

- **L-CA repeats L-B's computation:** every tile is bit-equal, because the bound program names every algorithmic step, and no level substitutes one.
- **Credits up, data down:** the pivot is a tile, pushed with credit like any other. Nothing fetches on demand.
- **Transforms belong to the BlockMover's write into L2** (memory-hierarchy roles): the permutation is one, as transpose is.
- **Everything streams from the edges:** gemm_sub's C enters the fabric as the init stream, not by a write into the array.
- **The Streamer's reads come first at L2 (#741):** the panel unit's ports never delay a Streamer row past its read delay.
- **The panel unit waits; it never faults at L2.** It holds its whole tile, so its ports are the kind that wait.
- **Reuse is stated:** each panel command reads its operand from L2, as the program names it.
- **Number systems come from the registry:** the array's fp32 is the deck's, not hard-coded.

## 7. Decisions (2026-12-02), and the questions they answered

The user decided each question below:

| | decision |
|---|---|
| Q1 | **(A) a panel unit beside the Combiner** runs getrf, trtri_l and trtri_u |
| Q2 | **trsm as an inverse and a gemm**: a permuted feed, then `gemm(L⁻¹, ·)` or `gemm(·, U⁻¹)` on the array |
| Q3 | **the pivot is its own tile**, getrf's second result; the format gains a call with two results |
| Q4 | **gemm_sub from the init stream with a MAC sign bit** (re-confirmed 2026-12-02, below) |
| Q5 | **the fp32 MAC is fused**: c ← fma(±a, b, c), one rounding a product |
| Q6 | (2026-12-03, step 4) **a permuted feed renames its result with `as`**: `feed A1[2,0] from l3[0]:1 to l2[0]:2 permute P[2] from l3[0]:7 as LU[2,0] ...` |
| Q7 | (2026-12-03, step 4) **a call names the tile each operand must hold**: `call trsm_ll(LU[0,0] at l2[0]:4, S[0,2] at l2[0]:1) ...` |
| Q8 | (2026-12-03, step 5) **the panel unit writes through the call's channel, `cf[n]`** |
| Q9 | (2026-12-03, step 5) **getrf's rank-1 update is fused**: a ← fma(−f, u, a) |
| Q10 | (2026-12-03, step 5) **getrf's multipliers are a divide**, f = a / p, and so is trtri_u's diagonal |

**Why Q7.** With laswp a permuted feed, a laswp-only L tile passes through `bm.x`'s L2 slots on its way to `bm.c`'s
drain, the slots where calls read their x operands. A call that reads by its slot alone could take it, and D4's
ambiguity rule (#739) refuses the mix. Keeping each L2 slot to one set of readers in the binder fixed it, at a slot:
64 of 06 §6.6's 288 bindings fit, against 127. A call that names its operands reads by name, as a feed does, and
the binder's measured fit stays at 127. A named operand is optional, so every existing program stays valid; the LU
binder names every operand. It lands before step 4, in its own PR.

**What Q5 asks of L-B.** L-B's fp32 kernels must compute exactly what the array does, or the per-tile check is
not bit for bit:
- **Fused, and in the array's order:** each product is fused into the accumulator, k = 0 … K − 1.
- **gemm_sub accumulates onto c.** Each `− l · u` product is fused onto c itself, not summed apart and then
  subtracted once: c ← fma(−l_ik, u_kj, c), k in order.
- **The flat machine's LU changes too:** its trailing update is the same kernel, so its last bits change with it.
- **The kernels pin their contraction:** `std::fma`, explicitly, so no compiler choice changes a bit.

The questions as posed, with the recommendations the decisions followed:

- **Q1. Where do getrf and trtri run?**
  - **(A) A panel unit beside the Combiner** (recommended): small, one tile per step, its timing its own.
  - (B) On the array, as T rank-1 updates (K = 1 gemms), with the Combiner searching for the pivot. No new unit, but T round trips through the array per getrf, about 2–3 times (A)'s clocks, and on the critical path.
  - (C) The Combiner, extended with a sequential mode. It mixes the result path, which cannot wait, with a long-running task.
- **Q2. trsm as an inverse and a gemm, or a systolic triangular solver?**
  - **The inverse** (recommended): the array keeps one PE function, and the panels' work is gemm. It costs a trtri per step, and the inverse's milder numerical behaviour, which is usual for tile sizes like 16 (batched GPU trsm does the same).
  - A solver: new PE modes (a division at the diagonal) for one tile function.
- **Q3. The pivot: its own tile, with a call that has two results (recommended), or a 17th row of the factored tile's slot?**
  - The row needs no format change, but every slot holding a factored tile grows, and every reader must know the row is not data.
- **Q4. gemm_sub: the init stream with a MAC sign bit (recommended), or the Combiner's merge, extended to subtract and to fp32?**
  - **Correction (2026-12-02):** this said the init stream was implemented at L-CA. The cycle core had none:
    only the older flat-machine L-CA did.
  - **The RTL** loads a bias or an existing C into the Combiner's slot and adds the array's sum there: a merge,
    which in fp32 rounds the sum once more.
  - **The user re-confirmed the init stream,** knowing that. Every product then fuses onto C however the
    schedule groups calls. The RTL would gain the same path, since kpu-sim leads the RTL.
  - The merge reads C back through the Combiner's staging, one partial at a time.
- **Q5. fp32 MAC: fused or unfused?**
  - Whichever the RTL builds; L-B's kernel must then match it.
  - Today L-B computes `acc += a * b` in float, and a compiler may contract it to an FMA unless told not to. The kernels need `-ffp-contract` pinned either way.

### 7.1 The panel unit's questions (2026-12-03, step 5)

The user decided each as recommended: Q8 (A), Q9 fused, Q10 a divide.

- **Q8. Through which channel does the panel unit write?**
  - **(A) The call's channel, `cf[n]`** (recommended). The format, D4 and the binder are unchanged, and L-CA sends
    a call to its unit by its op. A slot of the channel may be written by either unit in turn; its credit returns
    to its next producer, as a slot shared by a Move and a Result already does.
  - (B) A channel of its own, `pu[n] -> l2[n]`. The hardware's two writers are explicit in the program. But the
    panel calls' slots split from the gemms', and when the binder last split slots between readers (Q7), the fit
    fell from 127 to 64.
- **Q9. getrf's rank-1 update: fused?**
  - **Fused, a ← fma(−f, u, a)** (recommended). It is Q5's choice on the array, and one rounding a product.
    L-B's getrf kernel moves to `std::fma`, and the flat machine's LU changes its last bits, as step 1's gemm_sub
    did.
  - Unfused, a ← a − (f · u), two roundings, written so that no compiler contracts it.
  - **Either way, the kernel must change.** Today it is `a -= f * u`. Whether a compiler contracts that to an FMA
    depends on the compiler and the target, and the Release build targets `-march=native`. So the flat LU's bits
    can differ from one build to another now.
- **Q10. getrf's multipliers: a divide, or a reciprocal and a multiply?**
  - **A divide, f = a / p** (recommended). It is L-B's kernel today, and correctly rounded. A tiny pivot cannot
    overflow its reciprocal. It costs a divider per lane, and a divide's latency per column (the largest term in
    §3.4's getrf estimate).
  - A reciprocal, then multiplies: one divider, and LAPACK's dgetf2 does the same (with a divide when the pivot is
    below its safe minimum). Each multiplier rounds twice, the flat LU changes its bits again, and the
    safe-minimum fallback brings the divide back for those pivots.
  - trtri_u's diagonal follows the same choice.
