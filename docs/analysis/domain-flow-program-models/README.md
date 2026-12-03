# Domain-Flow Program Models: a Comparative Study

**Date:** 2026-12-01
**For:** `docs/plans/parametric-domain-flow-program.md` §3.6 (the exploration) and its Q1 (which program
model).
**Question:** what does a portable, retargetable, readable program for a distributed-memory KPU look like?
It must be specific about where tiles live and how often they are reused, because that decides energy and
performance. It must also name no matrix size and no machine value, so that a compiler or JIT can bind it
to any problem and any mesh.

## How it is organized

| Part | What it holds |
|---|---|
| [01 — the three KPU models](01-kpu-models.md) | the six algorithms in Model A (algorithm + schedule), Model B (virtual grid + fold) and Model C (stream graph + windows) |
| [02 — the prior art on one device](02-single-node-prior-art.md) | the six algorithms in Halide, TVM, polyhedral (PolyBench/Pluto, Tiramisu), CUDA (with CUTLASS swizzles, Stream-K, clusters), cuSOLVER/cuBLAS, StreamIt and Spatial |
| [03 — matmul and LU on distributed memory](03-distributed-matmul-lu.md) | MPI SUMMA, Cannon and 2.5D; ScaLAPACK and HPL; HPF; Chapel; Legion/Regent; PaRSEC/DPLASMA; COSMA and CTF; the KPU's generator today |
| [04 — communicators, distributions and the binder](04-communicators-and-binding.md) | how MPI makes placement algebraic; what CUDA's binder loses; a communicator form for KPU programs; open design questions |
| [05 — binding SUMMA, Cannon and P1 by hand](05-binding-matmul.md) | the three schedules bound for 2x2 and 4x4 meshes: a reference binder (`bind/`) that reproduces today's generator, the traffic and slots counted, L-B and L-CA runs of the streamed bindings (resident SUMMA and Cannon counted by hand), and two simulator bugs found (#734, #735) |
| [06 — binding distributed LU](06-binding-lu.md) | LU bound on 2x2, 2x4 and 4x4 meshes, blocked and block-cyclic, with and without look-ahead: 127 bindings of a stated 288-configuration grid checked (D0–D6, liveness, P · A = L · U; the first report's 186 came from an unrecorded grid and could not be reproduced); two format hazards; the pivot's cost; look-ahead per node |

The six algorithms, chosen from the classes the KPU's generators cover (P1–P9) to stress different things:
matmul (reuse, placement), chained matmul (an intermediate kept in the nodes), a 3 x 3 window (halo),
softmax over rows (reduce, then broadcast), gather/scatter by an index (indirection), and LU with partial
pivoting (data-dependent control).

All code is idiomatic sketch, not compiled. Each part names the version of the idiom it follows. Line counts
are code lines as written, comments excluded, and are marked "est." where a program is described rather than
shown.

## What the comparison shows

### Program size

| | matmul | LU with pivoting | Placement and reuse are |
|---|---|---|---|
| KPU Model A | 12 | 17 | written in the schedule, checked at binding |
| KPU Model B | 14 | 19 (4 launches per panel) | decided by the fold; the program must constrain it for neighbours |
| KPU Model C | 11 | 9 (a cyclic graph) | windows written; order decided at run time |
| Halide / TVM | 7 | not expressible (host loop) | in the schedule, one device |
| Polyhedral (SCoP) | 6 | not affine (without pivoting: 4) | computed by the tool |
| CUDA | 14 + launch | library | within a block only; across blocks, the scheduler's |
| cuSOLVER / cuBLAS | 1 call | 2 calls | the library's, invisible |
| StreamIt | 11 + helpers | poor fit | as duplication in streams |
| Spatial | 16 | explicit controllers | every memory and transfer written |
| MPI SUMMA | ~17 | ~150 (est.) | explicit: block distribution, broadcasts on row/column communicators |
| ScaLAPACK | ~12 for both | (included) | a descriptor: 2D block-cyclic |
| HPF | ~6 | ~30 (est.) | directives; communication inferred, and unpredictable |
| Chapel | ~6 naive | ~8 + helpers | a domain map; reuse by explicit replication |
| Legion / Regent | ~15 + mapper | ~60 + mapper (est.) | the mapper's: a programmable binder |
| PaRSEC / DPLASMA | ~12 per task class | ~80 (est.) | a descriptor and per-task affinity; tile dataflow algebraic |
| KPU today | 310 lines of C++ | none yet | fixed in the generator |

Small programs come in two kinds. Either they hide placement and reuse in a library or an inference
(cuSOLVER, HPF, polyhedral), or they keep it in a separate, short schedule (Halide, ScaLAPACK's
descriptor). The programs that are specific *and* portable on distributed memory are the MPI family's. They
are specific because they name the distribution and the collectives, and portable because the grid's size
comes from the runtime.

### The core finding: the distribution is the fold

On distributed memory, every system that is efficient and portable has three things
([03 §3.11](03-distributed-matmul-lu.md#311-side-by-side)):

1. **a grid whose size comes from outside the program** (a communicator, a BLACS context, Chapel's locales);
2. **a distribution that is an algebraic owner function** (block, cyclic, 2D block-cyclic NB), carried as
   data (a descriptor) or as a replaceable object (a domain map, a partition with a mapper);
3. **explicit communication and reuse**, or reuse computed with a proof (COSMA). Where they were inferred
   (HPF, naive Chapel), performance was unpredictable.

CUDA's binder is hard, and leaves efficiency on the table, because its virtual grid **has no distribution**.
The scheduler folds blocks onto SMs dynamically, without knowing which blocks share data, and production code
patches the losses by hand (swizzles, Stream-K, clusters). ScaLAPACK folds a block grid larger than the
machine with a *static, algebraic* distribution: block-cyclic. Owners, live tiles per node, and hops and
uses per tile all follow from it at binding.

**For the KPU this suggests Model A's schedule in MPI's vocabulary**
([04 §4.5](04-communicators-and-binding.md#45-a-communicator-form-for-kpu-domain-flow-programs)): a grid
named by the program and sized by the deployment; groups (rows, columns, neighbours); first-class
distributions; collectives over groups, lowered to one-hop pushes under credits; and holds whose use counts
are expressions in the grid (`hold x for local_cols(q)`). SUMMA, Cannon and today's edge-streamed P1 are then
three schedules of one algorithm. They differ by a distribution and a communication pattern, and compare on
hops, uses and live slots before anything runs.

The KPU differs from an MPI cluster in ways that make the binder's job **more exact**, not harder:
- **Memory is scarce:** S tiles per node, so every hold is counted and checked.
- **Movement is hop-by-hop and is energy:** a broadcast is a chain of credited pushes, and its topology
  must be chosen and reported.
- **The binder knows everything:** every resource, credit and slot. L-CA checks what it decides.

## Decisions

From [04 §4.7](04-communicators-and-binding.md#47-the-design-questions-decided), decided:

| # | Decision (the user, 2026-12-01) |
|---|---|
| D1 | Model A's schedule adopts the communicator vocabulary: grid, groups, distributions, collectives, holds with algebraic counts |
| D2 | A distribution is a language object |
| D3 | The compiler or the runtime picks each collective's topology (and reports it) |
| D4 | A virtual grid larger than the mesh is allowed |
| D5 | Look-ahead and replication are schedule parameters, bounded by the slots per node |

## Next steps

The bindings are in [05](05-binding-matmul.md) and [06](06-binding-lu.md):
- **Matmul streamed from DRAM:** the distribution does not change the traffic. SUMMA's edge-rooted broadcasts
  *are* P1.
- **Matmul with resident operands:** SUMMA moves about half of what Cannon does on a non-torus mesh, but needs
  every L3 slot at a 2 x 2 block of C tiles (four tiles) per node.
- **LU:**
  - The factorization is a chain of getrfs, each on the critical path. The pivot, now its own 64-byte tile
    beside the diagonal tile, costs 1 to 3 hops and a slot.
  - Look-ahead must be decided per node. Deferring every node's update helps block-cyclic but slows blocked
    by 9% on the 4x4 at 128; deferring only on the coming panel's nodes is never slower than no look-ahead
    except on the 2x4 at 64, and is the best binding found.
  - Binding found two hazards in the format: in-place versions, and a slot receiving one tile twice. D0–D4
    pass both.

Then:

1. Done: the two L-CA bugs 05 found are fixed (#740, #741), and every streamed matmul binding runs at L-CA, P1 and
   SUMMA in the same time to the cycle ([05 §5.6](05-binding-matmul.md#56-two-simulator-bugs-found-and-fixed)).
2. Done: the checker refuses an ambiguous read (D4), and the mesh L-B runs the LU kernels; every one of 06's
   bindings passes D0–D6 there. L-CA needs hardware not yet designed (an fp32 array, and a home for getrf,
   trsm and laswp); `docs/plans/lu-at-lca.md` proposes it, for review.
3. Bind resident SUMMA and Cannon for real, from a chained program whose first operator leaves the operands
   in L3.
4. An out-of-core LU, for the sizes where the distribution's balance decides.
