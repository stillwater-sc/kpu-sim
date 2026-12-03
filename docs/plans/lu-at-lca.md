# LU at L-CA: Mapping getrf, trsm, laswp and the Trailing Update onto the Compute Tile

**Date:** 2026-12-02
**Status:** Design approved (2026-12-02, the decisions in §7). Implementation starts with step 1.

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

A small fp32 vector datapath beside the Combiner, T lanes wide:
- **Its ports:** one L2 read and one write, served after the Streamer's (#741) and the Combiner's.
- **Its work:** a tile at a time, one diagonal tile's getrf and trtri per step.
- **Its timing is its datapath's,** not a constant. For getrf, each of the T pivot columns takes:
  - a max-reduction over the column, log₂ T stages;
  - a row swap, one row;
  - a scale, one row;
  - a rank-1 update, T − d rows, one vector operation each.

  That is about T² + T log₂ T operations, roughly 350 clocks at T = 16. trtri is about T²/2 each way.

  These are the plan's estimates; the model's clocks are what it measures.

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
5. **The panel unit** (new `include/sw/kpu/cycle/compute/panel_unit.hpp`, `l3_node.hpp`):
   - getrf, trtri_l and trtri_u, on L2's ports;
   - its clocks measured, not assumed.
6. **trtri at L-B, and the binder's new form** (`distributed_behavioral.hpp`, `tile_kernels.hpp`,
   `bind/bind_lu.py`):
   - trsm becomes laswp + gemm with an inverse, as §3.2 shows.
7. **LU at L-CA** (`run_distributed.hpp`'s plan):
   - every call accepted;
   - every binding that fits 06 §6.6's grid runs, every tile checked against L-B;
   - 06 updated with measured cycles in place of the replay's.

## 5. Verification

- **Steps 1–2:** an fp32 P1 binding and a gemm_sub, each at L-CA, every tile bit for bit with L-B. Test: `test_cycle_run_distributed`.
- **Step 3:** the format round-trips a two-result call. D4 counts the pivot tile's reads, and L-B passes every binding rebound with `P[k]` (127 of 06 §6.6's grid).
- **Step 4:** a permuted feed lands each row where the pivot says, at L-B and L-CA alike.
- **Step 5:** the panel unit's getrf and trtri equal L-B's kernels bit for bit on random and singular tiles, and its clocks are measured per call.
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
