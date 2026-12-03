# 6. Binding Distributed LU on 2x2, 2x4 and 4x4 Meshes

Part of [the program-model study](README.md). This part binds LU, the study's algorithm with data-dependent
control. It uses the decisions D1–D5 ([04 §4.7](04-communicators-and-binding.md#47-the-design-questions-decided)),
as [05](05-binding-matmul.md) did for matmul.

## 6.1 Setup

- **The algorithm** is the flat machine's LU (`kpu-csp-gen --algo lu`): right-looking, with the pivot search
  confined to the diagonal tile. Each step k makes five kinds of call:

  | call | on | does |
  |---|---|---|
  | `getrf(x)` | A[k,k] | factors the tile, and writes its row swaps as a second result, the pivot tile `P[k]` |
  | `laswp` | A[k,g], g < k | applies `P[k]`'s row swaps to the finished L tiles on its left: since LU-at-L-CA step 4, a permuted feed (`permute P[k] ... as LU[k,g]`), not a call |
  | `trsm_ll(d, x)` | A[k,j], j > k | solves with L[k,k]: U's row panel. The swap is on its feed (`as S[k,j]`) |
  | `trsm_ur(d, x)` | A[i,k], i > k | solves with U[k,k]: L's column panel |
  | `gemm_sub(c, l, u)` | A[i,j], i, j > k | c − l · u: the trailing update |

  The pivot was first carried in the factored tile's payload. Since LU-at-L-CA step 3
  (`docs/plans/lu-at-lca.md` §3.3) it is its own tile, an int32 vector of 16 entries, `P[k]`, and the binder
  sends it along the mesh row to laswp and trsm_ll. The study's numbers below were measured with the payload
  form; §6.6 gives what the pivot tile changes.
- **The problem:** fp32, 16 x 16 tiles. Sizes 64 (4 x 4 tiles), 96 (6 x 6) and 128 (8 x 8). A starts in DRAM,
  and its factors end there.
- **The machines:**
  - `tests/program/deploy/kpu_dmm_2x2.json` and `kpu_dmm_4x4.json`: 16 L3 slots per node, 8 L2 slots per
    compute tile.
  - **The 2x4** is a study deck, `bind/kpu_dmm_2x4.json`. It is the 2x2's node with 4 memory controllers of 2
    engines each, so each of its 8 edge nodes has a DMA engine. It is not a test deck.

## 6.2 The tools, and how far to trust them

**`bind/bind_lu.py`** is the binder. It emits a real `dcsp 1` program, and **`kpu-csp-check --distributed`
checks every binding against D0–D4** (structure, resources, one hop, credits, placement). Those rules do not
depend on the tile function, so the real checker applies.

**The C++ mesh L-B runs these five kernels** (`distributed_behavioral.hpp`, added after this study first
ran). It runs the flat machine's kernels (`tile_kernels.hpp`). The pivot is a tile, `P[k]`, moved with credit
like any other (`temp`, so it never reaches DRAM).
- **D5 at L-B:** every binding that fits passes `kpu-csp-check --distributed --run`: 127 of the 288 configurations of
  3 meshes × sizes 64, 96 and 128 × both distributions × both orders × look-ahead 0 and 1 × both defer modes × `--min-buffers` 1 and 2 (§6.6). The study first reported 186, on a grid it did not record; that count could not be reproduced.
- **D6 at L-B:** every one reproduces the flat machine's LU on the same inputs, bit for bit. Two of them are
  tests (`tests/program/csp/distributed/lu_*.dcsp`).
- **Not yet:** L-CA timing for LU.

**`bind/replay.py`** was written first, as a stand-in for D5 and D6 while L-B lacked the kernels. It is kept
for what L-B does not do: a first-order timing, and the static ambiguity checks (§6.4).
- **What it does:** it executes the program text as `distributed.hpp` specifies it: processes, slot credits,
  reads, merges, and store credits. It carries values in float64, and gives a first-order timing.
- **Its checks:**
  - **Liveness:** every process runs to its end.
  - **Values:** the stored LU against an independent blocked LU, and the reconstruction P · A = L · U.
  - **The critical path:** what set each action's start, traced back from the last action.

**Calibration, on the P1 matmul** (2x2/64, 4x4/64, 4x4/128), which both the replay and L-B run:
- **Values and liveness agree with L-B:** live, and exact.
- **Timing is an estimate under stated costs.** At 4x4/64 the replay gives 324 cycles against L-CA's 801.
  The replay has no DRAM latency and no contention (an L3's banks are free, and only each process's own order
  serializes it), and its LU call costs are assumptions. Use its cycles to compare bindings, not as a
  prediction.

**Negative tests:**
- a read of a slot nothing fills: blocked, with each stuck process named;
- an operand slot read twice: blocked;
- `trsm_ll` swapped for `trsm_ur` in one call: values fail at 1.2;
- `laswp` swapped for `trsm_ll` in one call: values fail at 0.11.

**Costs** (cycles, the replay's defaults; each is a flag):

| | cycles | why |
|---|---|---|
| a move of one tile (load, push, feed, drain, store) | 16 | 1 KB at the deck's 64 B per cycle |
| `gemm_sub`, `trsm_ll`, `trsm_ur` | 48 | 16 + 16 + 16: stream, fill, drain on the 64 x 64 fabric (assumed) |
| `getrf` | 160 | 16 dependent pivot steps, each a search and a rank-1 update (assumed) |
| `laswp` | 16 | a row permutation, one pass |

## 6.3 What the binder decides

| Decision | Choice | Parameter |
|---|---|---|
| the distribution | blocked (node (r, c) owns rows r·a .. and columns c·b ..) or block-cyclic (rows r, r + P, ...) | `--dist` |
| each broadcast's topology (D3) | two chains from the tile's owner, one hop a push, out to the farthest node that needs the tile; a node in between forwards it | — |
| A[k,k] and its pivot | one tile: the pivot rides with the factored tile, along its mesh row (to A[k,*]) and its mesh column (to A[*,k]) | — |
| the L and U panels | L tile A[i,k] along its mesh row; U tile A[k,j] along its mesh column | — |
| loads | just in time: each tile arrives for the step-0 call that first reads it; an interior node's tiles pass through the nearer edge node of its column | — |
| stores | row k, once step k is done with it; from an interior node through the edge, unless a broadcast already left that version there, which is then stored (reuse is deliberate) | — |
| the L panel's order | `panel-first`: the whole panel, then the update; `streamed`: L tile A[i,k] just before row i's update | `--order` |
| look-ahead (D5) | updates in order of the panel that next reads the tile, and step k's update emitted before panel k + 1 + L | `--lookahead L` |
| who defers | every node, or only the nodes with work in the coming panel | `--defer all \| panel-nodes` |
| buffering | each pool's minimum: 2 (double) or 1 | `--min-buffers` |

The slots are allocated by replaying the emission order, and each pool is sized from that replay. Part of the
bound 2x2 program, at 64 and block-cyclic (365 lines in all):

```
  tensor A[64,64] fp32 tile 16x16 in;
  tensor A1[64,64] fp32 tile 16x16 temp;          // A2, A3 likewise
  tensor LU[64,64] fp32 tile 16x16 out;
  channel dc0 : bm.c[0] -> l3[0] slots 2, 3, 4, 5;    // node 0's home: its 4 tiles' current versions
  channel w1to0 : bm.W[1] -> l3[0] slots 6, 7;        // what node 1 sends west
  ...
  process cf[0] {
    call getrf(l2[0]:0) to LU[0,0] at l2[0]:2 reads 1 via cc0;
    call trsm_ll(l2[0]:4, l2[0]:1) to LU[0,2] at l2[0]:3 reads 1 via cc0;
    call trsm_ur(l2[0]:4, l2[0]:0) to A1[2,0] at l2[0]:2 reads 1 via cc0;
    call gemm_sub(l2[0]:1, l2[0]:5, l2[0]:6) to A1[2,2] at l2[0]:3 reads 1 via cc0;
  ...
  process bm.E[0] {
    push LU[0,0] from l3[0]:2 to l3[1]:0 reads 1 via e0to1;     // A[0,0] and its pivot, east
    push A1[2,0] from l3[0]:4 to l3[1]:1 reads 2 via e0to1;     // an L tile, east
```

## 6.4 Two hazards in the format, found by binding

**1. In place needs single assignment.** The flat program updates A in place. On the mesh, a read names a
tile and a slot. If every version of tile (i, j) is called `A[i,j]`, a read of a later version can take an
earlier one still in the slot. So the binder renames each version:
- `A[i,j]` is the loaded version;
- `A<k>[i,j]` is the version after step k − 1, a `temp` tensor;
- `LU[i,j]` is the last version, which is stored.

The format accepts this as it stands. The Model A source can stay in place; renaming is the binder's job.

**2. A read must have one residency to take.** Single assignment is not enough. **The replay found a
deadlock that D0–D4 pass,** in the 4x4/128 block-cyclic binding:
- Node 2 received `LU[1,2]` twice through slot `l3[2]:8`. First came the U panel's broadcast copy, for a feed.
  Then came the store's transit copy, from interior node 6 on its way to the edge.
- Node 2's store push names `LU[1,2]`, so it took the first copy, the broadcast's.
- The feed then waited for the second copy, which sat behind tiles that waited on the feed.

**When is a read ambiguous?** A slot has one writer, its channel's sender. If only one process reads a tile
from the slot, that process reads its copies in its own order, and the run is deterministic. So the hazard needs
two readers of the same tile. A call reads by slot alone, so it counts as a reader of every tile its slot
receives, even in the slot's writer. A call in another process than the writer is ambiguous whenever the slot
receives more than one residency and another process reads it too. A U tile fed twice into one L2 slot, read
only by the compute tile, is safe.

**By that rule, 20 of the 70 bindings that had passed before the fix were ambiguous.** All were 4x4 bindings
in which a broadcast's copy and a store's transit copy met in one slot. They completed by luck of the
interleaving. The replay's first, stricter rule (any tile received twice) had flagged 32; the other 12 were
the safe L2 case.

The fixes:
- **The binder** never puts two residencies of one tile in one slot.
- **The checker** (`kpu-csp-check`, D4) refuses an ambiguous read, naming the slot, the tile and the
  processes. Of the deadlocked binding it reports: `slot l3[2]:8 receives LU[1,2] 2 times, and 2 processes
  read it (bm.N[2], bm.b[2])`. Every program in the repository, the generators' outputs and every LU
  binding that fits pass it (127 on §6.6's grid, with the pivot tile).
- **The replay** applies the same rule before running a program. It also refuses a slot written by more than
  one process, which the C++ structure check refuses (a slot belongs to one channel).

With that rule, every read has one residency to take. Each process then blocks on one named event, so the
program is deterministic: one complete execution (the emission order) means every execution completes.

## 6.5 Traffic, slots and balance

Look-ahead 0, double-buffered, `panel-first`. Every column passes D0–D4 (the ambiguous-read rule among them) and
liveness, and P · A = L · U holds to the precision shown.

| | 2x2/64 blocked | 2x2/64 cyclic | 2x4/64 blocked | 2x4/64 cyclic | 4x4/64 (both) | 4x4/128 blocked | 4x4/128 cyclic |
|---|---|---|---|---|---|---|---|
| DRAM loads, stores | 16, 16 | 16, 16 | 16, 16 | 16, 16 | 16, 16 | 64, 64 | 64, 64 |
| pushes: load transit | 0 | 0 | 0 | 0 | 4 | 16 | 16 |
| pushes: A[k,k] and pivot | 6 | 7 | 14 | 15 | 18 | 36 | 42 |
| pushes: L panel | 5 | 6 | 14 | 14 | 14 | 62 | 80 |
| pushes: U panel | 5 | 6 | 5 | 6 | 14 | 62 | 80 |
| pushes: store transit | 0 | 0 | 0 | 0 | 3 | 13 | 8 |
| **mesh pushes (tile-hops)** | **16** | **19** | **33** | **35** | **53** | **189** | **226** |
| feeds L3 → L2 | 68 | 73 | 77 | 80 | 82 | 488 | 542 |
| calls: getrf, laswp, trsm_ll, trsm_ur, gemm_sub | 4, 6, 6, 6, 14 | same | same | same | same | 8, 28, 28, 28, 140 | same |
| L3 slots per node (max of 16) | 10 | 10 | 10 | 10 | 10 | 13 | 14 |
| L2 slots per node (max of 8) | 8 | 8 | 8 | 8 | 8 | 8 | 8 |
| calls on the busiest / idlest node | 14 / 6 | 11 / 7 | 7 / 3 | 6 / 3 | 4 / 1 | 30 / 6 | 21 / 9 |
| balance | 0.64 | 0.75 | 0.64 | 0.75 | 0.56 | 0.48 | 0.60 |
| cycles (replay) | 1632 | 1632 | 1472 | 1504 | 1504 | 3488 | 3616 |
| P · A = L · U, max relative error | 1.5e-14 | 1.5e-14 | 1.5e-14 | 1.5e-14 | 1.5e-14 | 5.3e-14 | 5.3e-14 |

**Balance** is the sum over steps of each step's calls spread evenly over the nodes, divided by the sum of each
step's busiest node: 1.0 is perfect.

**Notes:**
- **At 4x4/64 the distributions coincide:** one tile per node.
- **The 2x4 is wide:** an L tile crosses a 4-node row, a U tile a 2-node column (14 against 5 pushes).
- **Block-cyclic moves more than blocked** (226 against 189 at 4x4/128). Its panel's owners are spread over the
  mesh, so its chains are longer.
- **Reuse saved hops:** storing a broadcast's copy at the edge, instead of sending the tile again, saved 3 hops
  for blocked and 8 for block-cyclic at 4x4/128.

**What does not fit.** None of the bindings tried for 2x2/96 or 2x4/128 fits, at any order, look-ahead or
buffering: they need
17 or 18 L3 slots of 16. A node's L3 holds:
- its home: one slot per owned tile, which is 9 at 2x2/96 and 8 at 2x4/128;
- one pool per incoming direction, sized for what that neighbour has in flight;
- the DMA's pool, at an edge node.

A slot belongs to one channel, so a slot idle in the west pool cannot take a tile arriving from the north.
With 7 or 8 slots left after the home, three or four directional pools run out. The `streamed` order and
single buffering bring the need down to 17 or 18, one or two slots short.

## 6.6 Time: the factorization is a chain of getrfs

The best binding of 4x4/128 (block-cyclic, look-ahead 1, deferred only on the panel's nodes; §6.7) takes 3424
cycles. **Its critical path:**

| on the path | cycles | share |
|---|---|---|
| getrf × 8 | 1280 | 37% |
| gemm_sub | 624 | 18% |
| trsm_ll, trsm_ur, laswp | 464 | 14% |
| pushes (mesh hops) | 352 | 10% |
| feeds and drains | 640 | 19% |
| load, store | 64 | 2% |
| waiting for a credit | 0 | 0% |

**Each step takes 400 to 510 cycles**, and the step's critical chain is:
1. getrf;
2. A[k,k] out along the chains;
3. trsm on the next panel's tiles;
4. their broadcast;
5. the update of A[k+1,k+1];
6. its getrf.

**Sensitivity** (cycles; each column changes one cost):

| binding | default | getrf 64 | getrf 480 | links at 32 B/cycle | DRAM latency 200 | trsm, gemm_sub 96 |
|---|---|---|---|---|---|---|
| 4x4/128 cyclic, look-ahead 1, panel nodes | 3424 | 2656 | 5984 | 4480 | 3776 | 4432 |
| 4x4/128 blocked, look-ahead 0 | 3488 | 2720 | 6048 | 4384 | 3848 | 4784 |
| 4x4/128 cyclic, look-ahead 0 | 3616 | 2848 | 6176 | 4720 | 4120 | 4768 |
| 2x2/64 cyclic, look-ahead 1, panel nodes | 1568 | 1184 | 2848 | 2064 | 1768 | 1952 |
| 2x4/64 blocked, look-ahead 0 | 1472 | 1088 | 2752 | 1968 | 1672 | 1808 |

**The getrf columns move by exactly Nt × Δt.** Every getrf is on the critical path: other nodes' updates may run
during a getrf, but none shortens it.
The pivot search is the binding's largest lever: a 2.5x faster getrf takes 22–26% off.

**The pivot's travel is not the cost.** A[k,k] reaches its last reader 32 cycles after its getrf ends on the
2x2, and 48 or 64 on the 2x4 and 4x4: the drain into L3 (16), then one hop (16) on the 2x2, or 2 or 3 hops on
the others, at every step. With the pivot search confined to the diagonal tile, the pivot never
leaves the row and column that need A[k,k] anyway. It rode with that tile and cost no message of its own.

**As its own tile, the pivot costs a message per hop and a slot.** `P[k]` is 64 bytes, so it reaches its last
reader 1 cycle after A[k,k] in the replay (225 against 224 cycles at step 0 of the 2x2 test). It goes along the
mesh row only, since only laswp and trsm_ll read it. Its residencies cost slots: over the grid of
3 meshes × sizes 64, 96 and 128 × both distributions × both orders × look-ahead 0 and 1 × both defer modes ×
`--min-buffers` 1 and 2 (288 configurations), 128 fit with the payload form and 127 with the pivot tile.
The one lost is 4x4/128 cyclic, panel-first, look-ahead 1, with double buffering: node 10's L3 needs 17 slots,
and it had used all 16.

**A panel-wide pivot would cost far more.** This is an estimate, not a binding. ScaLAPACK's partial pivoting
searches the whole column below the diagonal. That is one reduction down a mesh column per pivot column: 16
reductions per step, each crossing the column, about 16 × 3 hops × 16 cycles ≈ 770 cycles per step on the 4x4,
which is 5 getrfs. That is why tile-local pivoting (or PLASMA's pairwise pivoting) suits this machine.

## 6.7 Look-ahead (D5): per node, or not at all

Cycles / L3 slots, double-buffered, `panel-first` (`streamed` is equal, or better where noted):

| | look-ahead 0 | 1, every node defers | 2, every node defers | 1, panel's nodes defer | 2, panel's nodes defer |
|---|---|---|---|---|---|
| 2x2/64 blocked | 1632 / 10 | 1664 / 14 | 1712 / 14 | 1632 / 10 | 1632 / 10 |
| 2x2/64 cyclic | 1632 / 10 | 1568 / 10 | 1568 / 10 | 1568 / 10 | 1568 / 10 |
| 2x4/64 blocked | 1472 / 10 | 1520 / 12 | 1600 / 12 | 1520 / 10 | 1520 / 10 |
| 2x4/64 cyclic | 1504 / 10 | 1504 / 10 | 1504 / 10 | 1504 / 10 | 1504 / 10 |
| 4x4/64 | 1504 / 10 | 1504 / 10 | 1504 / 10 | 1504 / 10 | 1504 / 10 |
| 4x4/128 blocked | 3488 / 13 | 3792 / 16 | does not fit | 3488 / 13 | 3488 / 13 |
| 4x4/128 cyclic | 3616 / 14 | 3520 / 16 | 3488 / 16 (`streamed`) | **3424 / 13** | **3424 / 13** |

**Deferring every node's update can hurt.** On 4x4/128 blocked it is 9% slower, and costs 3 more slots per
node:
- A CSP process runs its actions in a fixed order, so look-ahead is a static priority, and the binder chooses
  it.
- With blocked tiles (a = 2), consecutive diagonal tiles often share a node: node 5 owns A[2,2] and A[3,3].
- Deferring everyone's step-0 update moves node 5's share past panel 1. Node 5 then runs it just when it
  becomes the critical node for panels 2 and 3. Its critical path carries 1056 cycles of gemm_sub, against 768
  with no look-ahead.

**Deferring only on the panel's nodes never loses to look-ahead 0, except on the 2x4 at 64** (1472 against
1520). Every node with no work in the coming panel updates as early as it can. On 4x4/128 block-cyclic it is
the best binding found: 5% faster than look-ahead 0, and one slot cheaper. Deeper look-ahead (2) adds nothing
at these sizes.

**Single buffering** (`--min-buffers 1`) saves 0 to 5 slots per node and costs 1–7%. For example, 4x4/128
blocked runs in 3712 cycles at 11 slots, against 3488 at 13.

## 6.8 Distribution: balance does not decide it here

Block-cyclic balances the work better: 0.60 against 0.48 at 4x4/128, with 21 calls on its busiest node against
30. Yet blocked is faster at look-ahead 0 (3488 against 3616):
- **The run is bound by the chain of §6.6,** not by the update.
- **A step's update is 1 to 4 gemm_subs per node** at these sizes, which is well under the step's 400-cycle
  chain.
- **Blocked has shorter chains:** 189 pushes against 226.

Balance would decide when a node's update reaches the chain: about 9 gemm_subs per node per step, so Nt²/(P·Q) ≥
9. On the 4x4 that is Nt ≥ 12, which holds 9 tiles per node and, like 2x2/96, does not fit 16 slots.
**On this deck, a resident LU never grows large enough per node for balance to matter.** That regime needs an
out-of-core binding, with the trailing matrix streamed from DRAM.

## 6.9 What this means for the format and the plan

1. **In place is single assignment once bound.** The Model A source keeps `A` in place; the binder names
   versions. The format already has the means: `temp` tensors.
2. **A read must bind to one residency.** The checker now refuses an ambiguous read (D4, §6.4). Without that
   rule, D0–D4 passed programs whose completion depends on the interleaving. Binding reads to writes in the
   format would remove the hazard instead of refusing it: evidence for the plan's open question Q2 (`reads n`
   against Release/Retain/Inherit).
3. **A call has one result.** getrf's pivot rode with the factored tile. **Done** (LU-at-L-CA step 3): a call
   writes a second result, and getrf writes `P[k]`. A panel-wide pivot needs a reduction of values down a
   mesh column, which the format can express only as tiles.
4. **The mesh L-B runs the LU kernels** (done after this study): the flat machine's kernels, now with the
   pivot as a tile.
5. **Look-ahead is a per-node priority, not a global depth.** D5's parameter should be stated per node, or
   derived by the binder from the panel's owners.
6. **Per-channel pools fragment L3.** At 2x2/96 and 2x4/128 the slots exist, in the wrong pools. Credits per
   channel over a shared slot pool would fit both.

## 6.10 Reproduce

From the repository root:

```
B=docs/analysis/domain-flow-program-models/bind
python3 $B/bind_lu.py --dist cyclic --deploy tests/program/deploy/kpu_dmm_4x4.json --mesh 4x4 --size 128 --tile 16 \
    --lookahead 1 --defer panel-nodes --order streamed -o lu_4x4.dcsp --summary lu_4x4.json
build/tools/csp-check/kpu-csp-check --distributed lu_4x4.dcsp --deploy tests/program/deploy/kpu_dmm_4x4.json
python3 $B/replay.py lu_4x4.dcsp --check lu
python3 $B/bind_lu.py --dist blocked --deploy $B/kpu_dmm_2x4.json --mesh 2x4 --size 64 --tile 16 -o lu_2x4.dcsp
build/tools/csp-check/kpu-csp-check --distributed lu_2x4.dcsp --deploy $B/kpu_dmm_2x4.json
python3 $B/replay.py lu_2x4.dcsp --check lu --t-getrf 480
```

The calibration on P1:

```
build/tools/csp-gen/kpu-csp-gen --distributed --algo matmul --size 64 --tile 16 --target tests/program/deploy/kpu_dmm_4x4.json -o p1.dcsp
python3 $B/replay.py p1.dcsp --check matmul
```

## 6.11 Next

1. ~~Add the ambiguous-read rule to `kpu-csp-check` (D4)~~: done.
2. ~~Add the LU kernels to the mesh L-B~~: done. Every binding passes D5 and D6 at L-B, and the checker has the
   ambiguity rule (D4, #739). Next, L-CA. The bugs it waited on are fixed (#740, #741), but its compute tile has
   no fp32 array and no home for getrf, trsm and laswp. `docs/plans/lu-at-lca.md` (#742) proposes the mapping,
   for review. Then the replay's timing retires.
3. An out-of-core LU binding (the trailing matrix streamed from DRAM), for the sizes where balance decides.
4. A panel-wide pivot, bound as a column reduction, to measure the §6.6 estimate.
