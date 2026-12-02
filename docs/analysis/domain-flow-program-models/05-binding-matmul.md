# 5. Binding SUMMA, Cannon and P1 by Hand, on 2x2 and 4x4 Meshes

Part of [the program-model study](README.md). The schedules are those of
[04 §4.5](04-communicators-and-binding.md#45-a-communicator-form-for-kpu-domain-flow-programs), bound under
the user's decisions D1–D5 (04 §4.7). In particular, the binder picks each collective's topology (D3).

## 5.1 Setup

- **The problem:** C = A · B, int8 operands, int32 result, 16 x 16 tiles. Sizes 64 (a 4 x 4 tile grid) and
  128 (8 x 8).
- **The machines:** `tests/program/deploy/kpu_dmm_2x2.json` and `kpu_dmm_4x4.json`. Each node has 16 L3 slots
  and its compute tile 8 L2 slots. DMA engines reach the mesh only at edge nodes (the checker's rule D2).
  The 2x2 has 2 memory controllers and the 4x4 has 8, with 2 engines each.
- **Two situations,** which separate the algorithms:
  - **Streamed:** A and B start in DRAM and C ends there. This is a matmul on its own.
  - **Resident:** A and B are already in the nodes' L3, distributed, and C stays there. This is the
    situation inside LU, where each trailing update finds the matrix in place, and in chained operators.

## 5.2 The reference binder

`bind/bind_matmul.py` binds the edge-streamed schedule of the P1 generator (`csp/gen/distributed_gemm.hpp`):
- k outer;
- A enters each mesh row at its west edge and moves east, one hop a step;
- B enters each column at the north edge and moves south;
- C accumulates in L2, drains to L3, and moves north to the edge DMA.

The **distribution is its parameter**: `blocked` (P1's) or `cyclic` (block-cyclic, SUMMA's). For a matmul
from DRAM, the binder's topology choice for SUMMA's row and column broadcasts (D3) is a **chain rooted at the
edge**, since that is where the tiles enter. So the edge-streamed schedule *is* SUMMA's broadcast pattern.

**The binder checks itself:** with `--dist blocked` it reproduces `kpu-csp-gen --distributed --algo matmul`
line for line, for 2x2/64, 4x4/64 and 4x4/128. From the repository root:

```
python3 docs/analysis/domain-flow-program-models/bind/bind_matmul.py --dist blocked --deploy tests/program/deploy/kpu_dmm_2x2.json --mesh 2x2 --size 64 --tile 16 -o p1_2x2.dcsp
python3 docs/analysis/domain-flow-program-models/bind/bind_matmul.py --dist cyclic  --deploy tests/program/deploy/kpu_dmm_2x2.json --mesh 2x2 --size 64 --tile 16 -o summa_2x2.dcsp
python3 docs/analysis/domain-flow-program-models/bind/metrics.py p1_2x2.dcsp summa_2x2.dcsp
build/tools/csp-check/kpu-csp-check --distributed summa_2x2.dcsp --deploy tests/program/deploy/kpu_dmm_2x2.json --run
build/tools/kpu-run/kpu-run --program summa_2x2.dcsp --deploy tests/program/deploy/kpu_dmm_2x2.json --run-dir runs/summa_2x2
```

## 5.3 Streamed: P1 and SUMMA, bound and run

Counted from the bound programs (`bind/metrics.py`):

| | P1 2x2 /64 | SUMMA 2x2 /64 | P1 = SUMMA 4x4 /64 | P1 4x4 /128 | SUMMA 4x4 /128 |
|---|---|---|---|---|---|
| C tiles per node (a x b) | 2 x 2 | 2 x 2 | 1 x 1 | 2 x 2 | 2 x 2 |
| DRAM loads | 32 | 32 | 32 | 128 | 128 |
| DRAM stores | 16 | 16 | 16 | 64 | 64 |
| A mesh pushes (tile-hops) | 16 | 16 | 48 | 192 | 192 |
| B mesh pushes | 16 | 16 | 48 | 192 | 192 |
| C mesh pushes | 8 | 8 | 24 | 96 | 96 |
| **mesh pushes, total** | **40** | **40** | **120** | **480** | **480** |
| feeds L3 → L2 | 64 | 64 | 128 | 512 | 512 |
| gemm calls | 64 | 64 | 64 | 512 | 512 |
| L3 slots per node | 12 | 12 | 8 | 12 | 12 |
| L2 slots per node | 8 | 8 | 3 | 8 | 8 |
| D0–D4 (structure, credits, placement) | pass | pass | pass | pass | pass |
| D5 at L-B (liveness), rounds | pass, 25 | pass, 25 | pass, 13 | pass, 49 | pass, 49 |
| L-CA, every tile checked against L-B (§5.6) | 2403.75 ns, 2404 cycles | 2403.75 ns, 2404 cycles | 800.625 ns, 801 cycles | 5680.0 ns, 5681 cycles | 5680.0 ns, 5681 cycles |

For the 4x4 at 64, the two distributions are the same program: one C tile per node.

**The formulas** (Mt, Nt, Kt tiles; a P x Q mesh):

| | streamed, any distribution |
|---|---|
| A mesh pushes | Mt · Kt · (Q − 1) |
| B mesh pushes | Kt · Nt · (P − 1) |
| C mesh pushes | Mt · Nt · (P − 1) / 2 |
| DRAM loads, stores | Mt · Kt + Kt · Nt, Mt · Nt |
| L3 slots per node | 2a + 2b + 2 (drains) + 2 (C in transit, rows below the first) |

**Finding 1: for a streamed matmul, the distribution changes nothing in the traffic.** Blocked and
block-cyclic bind to the same counts: every A tile crosses its whole mesh row, every B tile its whole
column. The distribution only decides which node computes which C tile. SUMMA from DRAM, broadcast as
edge-rooted chains, *is* P1, permuted. The schedule that matters here is the stream pattern, not the owner
function.

## 5.4 Resident: SUMMA and Cannon, bound by hand

Here A, B and C are in the nodes' L3 at the start, and C stays there. This binding is by hand: the counts
come from the schedules' rules, applied tile by tile.

**SUMMA, resident.** A, B, C block-cyclic. For each k, A[i, k] is broadcast along the mesh row of i from its
owner. The binder's topology (D3) is **two chains** from the owner, east and west: Q − 1 pushes, and the
latency of the longer chain. B is broadcast likewise down columns.

**Cannon, resident.** A, B, C blocked, on a square mesh (q x q). Each node owns one block of b x b tiles.
- **Skew:** A's block row i moves i blocks west, B's block column j moves j blocks north.
- **Then a multiply,** of the blocks each node now holds.
- **Then q − 1 steps:** each shifts A one block west and B one block north, then multiplies.
- **The wrap:** the mesh is **not a torus**, so a block leaving column 0 to column q − 1 travels q − 1 hops
  back along the row.

| | SUMMA 2x2 /64 | Cannon 2x2 /64 | SUMMA 4x4 /64 | Cannon 4x4 /64 | SUMMA 4x4 /128 | Cannon 4x4 /128 |
|---|---|---|---|---|---|---|
| tiles per block (b x b) | — | 2 x 2 | — | 1 x 1 | — | 2 x 2 |
| A skew (tile-hops) | 0 | 8 | 0 | 20 | 0 | 80 |
| A broadcast / shifts | 16 | 16 | 48 | 72 | 192 | 288 |
| B, skew plus shifts or broadcast (as A, by symmetry) | 16 | 24 | 48 | 92 | 192 | 368 |
| **mesh pushes, total** | **32** | **48** | **96** | **184** | **384** | **736** |
| on a torus, for comparison | 32 | 48 | 96 | 128 | 384 | 512 |
| DRAM traffic | none | none | none | none | none | none |

**How the Cannon counts arise** (4x4 /64, one tile per node):
- **Skew of A:** tile A[i, k] goes from column k to column (k − i) mod 4. Rows 0..3 cost 0, 6, 8 and 6 hops:
  20 in all.
- **Each shift step:** in every row, three tiles move one hop west and one wraps three hops east, so 6 hops a
  row, 24 a step, 72 over 3 steps.
- **B:** the same down the columns. Total 2 · (20 + 72) = 184.

**SUMMA, 4x4 /64:** 16 A tiles × 3 hops + 16 B tiles × 3 hops = 96.

**L3 slots per node, resident:**

| | SUMMA | Cannon |
|---|---|---|
| 4x4 /64 (1 tile per node) | A, B, C owned (3) + this step's received A and B (2) = 5; double-buffered 7 | A, B, C (3) + incoming A and B (2) = 5 |
| 4x4 /128, 2x2 /64 (a = b = 2) | A and B owned (4 + 4), C (4), this step's received A (2) and B (2) = **16 of 16**: no room to double-buffer | blocks A, B, C (12) + incoming tiles, passed on tile by tile (1–2) = 13–14 |

**Finding 2: with resident operands on a non-torus mesh, SUMMA's broadcast moves about half of what
Cannon's shifts do.** 96 against 184 on the 4x4 at 64, and 384 against 736 at 128. Two reasons:
- Each wrap costs q − 1 hops instead of one.
- The skew is pure overhead. On a torus Cannon still pays the skew (128 against 96).

Cannon's advantage is memory. At a 2 x 2 block of C tiles per node (four tiles), SUMMA needs all 16 L3 slots with no double buffering;
Cannon needs 13–14.

**Finding 3: the slots per node decide the schedule.** At a = b = 2, SUMMA's broadcast fits only
single-buffered. Look-ahead and replication (D5) have no room, and a larger problem on the same mesh does
not fit at all unless k is split into narrower panels. That is the trade the binder must see and report, in
the numbers above.

## 5.5 What the binder had to decide

| Decision | Streamed | Resident |
|---|---|---|
| the grid onto the mesh | identity | identity (Cannon: square only) |
| each broadcast's topology (D3) | a chain rooted at the edge where the tile enters | two chains from the owner |
| the distribution's effect | none on traffic; which node computes which C tile | which node owns each operand, so the broadcast roots |
| the wrap (Cannon) | n/a | q − 1 hops back along the row, or not Cannon |
| slots | pools of 2a, 2b, 2, 2 per node | owned blocks + one step's receives; checked against 16 |

Every entry is a function of the program's distribution and the deployment's P, Q and slots: the binder can
compute each one and report it before anything runs.

## 5.6 Two simulator bugs found, and fixed

Running the bound programs at L-CA first hit two bugs. Both were pre-existing, and reproduced with the
generator's own programs:

1. **2x2, 64/16** (P1 and SUMMA), #734: `cycle::XueRecorder: periphery.port0->periphery.port1.cw closed 0 cycles in
   bin 1780`. This error was not the run's failure: it hid that failure.
   - The step at 1.78 µs clocked the dram and mc domains.
   - The kpu domain's Streamer then threw, before those domains' links closed their cycle.
   - The XUE recorder's last cut found the links a cycle short of their clocks, and its error replaced the run's.
   - Fixed in #740: a step that fails finishes its bookkeeping before it rethrows, so the run reports its own failure.
2. **4x4, 128/16** (P1 and SUMMA), #735: `cycle::Streamer node6.st at cycle 3844: the row for B lane 4 of command 29
   is not back from L2 by its load, 32 clocks after its read (the read delay)`. The run #734 hid had the same
   failure, on node 1.
   - L2's readers shared each bank's read ports in turns: the BlockMover ports' Writebacks and drains, the Streamer, and the Combiner's partial reads.
   - With a 2 x 2 block of C tiles a node, the drains read L2 while the Streamer did, and a Streamer row waited behind them: 36 clocks, against a read delay of 32.
   - Fixed in #741: L2 serves the Streamer's reads first, as the Combiner's writes already go first. Its rows come back in 26.

**Every streamed binding now runs at L-CA,** every tile matching L-B, and every run directory passing
`check_run_dir.py`:

| | 2x2 /64 | 4x4 /64 | 4x4 /128 |
|---|---|---|---|
| P1 (blocked) | 2403.75 ns, 2404 cycles | 800.625 ns, 801 cycles | 5680.0 ns, 5681 cycles |
| SUMMA (block-cyclic) | 2403.75 ns, 2404 cycles | 800.625 ns, 801 cycles | 5680.0 ns, 5681 cycles |

**Finding 1 holds in cycles.** Streamed from DRAM, the two distributions move the same tiles over the same
links, and take the same time to the cycle. At 4x4/64 the time is the one measured before the fix: there, no
drain met a Streamer read.

## 5.7 Next

1. ~~Fix the two bugs, and measure L-CA time for every streamed binding~~: done (#740, #741; §5.6).
2. Bind resident SUMMA and Cannon for real. This needs a way to start a run with operands in L3, or a
   chained program whose first operator leaves them there.
3. Bind distributed LU, to size the pivot's latency and the look-ahead's slot cost, which Finding 3 says is
   already tight. Done in [06](06-binding-lu.md).
