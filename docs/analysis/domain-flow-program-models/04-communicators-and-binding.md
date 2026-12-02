# 4. Communicators, Distributions and the Binder

Part of [the program-model study](README.md). This part takes up the question the study is for.

## 4.1 The tension

On a distributed-memory machine, placement and reuse decide energy and performance. A tile that lands on the
wrong node costs hops on every use. A tile that is not held is moved again. So the program must be able to
be **specific** about where tiles live and how often they are used once there.

Being specific seems to require naming the machine: P, Q, the slots per node. That makes the program a
binding for one machine, the assembly of `csp 2`. The alternative, CUDA's, is **algebraic**: the program
names a virtual grid sized by the problem, and a binder folds it onto the hardware. But CUDA's binder is
dynamic and does not know which blocks share data. It leaves efficiency on the table, which production code
recovers by hand (swizzles, Stream-K, clusters; [02 §2.4](02-single-node-prior-art.md#24-cuda)).

The question: **can a program be specific about placement and reuse, and still algebraic in the machine?**
MPI answers yes, for distributed memory, and has done so for thirty years.

## 4.2 What MPI's communicator does

An MPI program never names the machine. It names *groups of processes* and *functions over them*:

| MPI concept | What it is | What it parameterizes |
|---|---|---|
| `MPI_COMM_WORLD` | all processes; `MPI_Comm_size` gives p at run time | the machine's size, from outside |
| `MPI_Dims_create(p, 2, dims)` | factor p into a P x Q grid | the grid's shape, chosen at run time, constrained by the program (2D; square for Cannon) |
| `MPI_Cart_create(..., reorder = 1, ...)` | a Cartesian topology; `reorder` lets the library renumber ranks to fit the physical network | **the binder**: the virtual grid onto the physical machine |
| `MPI_Cart_shift`, `MPI_Cart_sub`, `MPI_Comm_split` | neighbours; rows, columns, layers as sub-communicators | the *structure* the algorithm talks about: my row, my column, my west neighbour |
| a distribution (block, block-cyclic NB; ScaLAPACK's descriptor) | an owner function: block (I, J) on process (I mod P, J mod Q) | placement, as an algebraic function of the grid |
| a collective on a sub-communicator (`MPI_Bcast(x, row)`) | "everyone in my row gets x" | the *intent* of a movement; its topology (tree, ring, pipeline) is the library's choice, by message size |

So SUMMA ([03 §3.1](03-distributed-matmul-lu.md#31-mpi-summa)) is specific: block distribution, A panels
broadcast along rows, B panels along columns, each panel held for a GEMM over the process's nb columns.
And it is algebraic: P, Q and nb = N / Q are never values in it. The reuse factor is derived from the
distribution, not written as a number.

**Three things MPI does not give, which a KPU needs:**
1. **Memory is not scarce.** An MPI rank holds gigabytes, so holding a panel is free. A KPU node holds S tiles
   in L3. Every hold must be counted and checked at binding, and a broadcast must be consumed before the
   next one arrives.
2. **Movement is not hop-by-hop.** `MPI_Bcast` hides the topology. On the KPU a broadcast along a row *is*
   a chain of one-hop pushes under credits, and its hop count *is* energy. The topology must be chosen
   explicitly (by the program or the binder) and reported.
3. **The binder is mostly unused.** `reorder = 1` permits topology-aware mapping, and most MPI implementations
   do little with it. On the KPU the binder knows every resource and every credit, so it can do the mapping
   exactly, and L-CA can check the result.

## 4.3 What CUDA's binder leaves on the table

| Loss | Why | The patch |
|---|---|---|
| cross-block reuse in L2 | the scheduler issues blocks in `blockIdx` order, unaware of shared tiles | threadblock swizzling (CUTLASS): a hand-written fold |
| idle SMs in the last wave | the block count is rarely a multiple of the SM count | Stream-K: split the k loop across SMs |
| no communication between blocks | blocks are not co-resident by contract | thread block clusters + distributed shared memory (Hopper) |
| no residency across kernels | each launch starts from global memory | kernel fusion by hand (FlashAttention) |

Every patch lets the program say a little more about placement. The underlying cause is that the virtual
grid has **no distribution**: the mapping from blocks to SMs is the scheduler's, dynamic and invisible. A
ScaLAPACK descriptor is the opposite. The fold of the matrix's block grid onto the process grid is
block-cyclic: static, deterministic, and the program can reason about it.

**This is the key observation.** When the problem's tile grid is larger than the machine, *a block-cyclic
distribution is the fold*. It is algebraic, it can be analyzed at binding (owners, live tiles per node, hops
per tile), and it needs no run-time scheduler. CUDA's binder is hard and leaves efficiency on the table
because it folds dynamically and blindly. A distribution-based binder folds statically and with the reuse in
view.

## 4.4 The other binders

| Binder | Systems | What the program says | What is lost or gained |
|---|---|---|---|
| dynamic, locality-blind | CUDA | a virtual grid | reuse across blocks; recovered by hand |
| static, algebraic | MPI + ScaLAPACK descriptors, HPL | a grid, a distribution, collectives | collective topology hidden; memory assumed ample |
| compiler inference | HPF | distribution directives only | communication and reuse unpredictable; HPF failed on this |
| programmable policy | Legion mappers | nothing about placement | full control, in a separate component the domain expert writes |
| optimizer with a proof | COSMA, CTF | the contraction only | optimal for matmul-like contractions; not general |
| library-internal | cuSOLVER, ScaLAPACK routines | a call | nothing visible |
| dataflow runtime | PaRSEC | a task graph with affinities | order adapts at run time; placement by descriptor |

## 4.5 A communicator form for KPU domain-flow programs

Take Model A ([01](01-kpu-models.md)) and give its schedule MPI's vocabulary. The pieces:

- **A grid:** `grid G = nodes(2D)`. The program asks for a 2D grid. The binder gives it P x Q from the
  deployment, as `MPI_Dims_create` does; the program may constrain it (`square`).
- **Groups:** `G.row(p)`, `G.col(q)`, `G.west`, …: the sub-communicators.
- **Distributions,** first-class (as Chapel's domain maps) and algebraic (as ScaLAPACK's descriptors):
  `blocked(G, T)`, `cyclic(G, T)`, `block_cyclic(G, T, NB)`, `replicated(G.row)`. Each gives
  `owner(I, J)`, `local(I, J)` and counts such as `local_cols(q)`, all expressions in P and Q.
- **Collectives on groups,** each lowering to one-hop pushes under credits: `broadcast(x, over G.row(p),
  from owner)`, `reduce(x, +, over G.col(q), to owner)`, `shift(x, G.west)`, `halo(x, depth 1)`. A
  topology hint (`as chain from west`, `as two chains from the owner`) is optional; without one the binder
  chooses and reports.
- **Holds with algebraic counts:** `hold x for local_cols(q)`. The binder checks the sum of live holds
  against S on every node, at every step.

**SUMMA:**
```
func matmul(A: tensor[M, K], B: tensor[K, N]) -> C: tensor[M, N] {
  C[i, j] = sum over k of A[i, k] * B[k, j]
}
schedule matmul on grid G = nodes(2D) with tile T {
  dist    C, A, B = block_cyclic(G, T)
  for k   in K / T {
    broadcast A[:, k] over G.row(p), from owner(A[:, k])     // as a chain along the row
    broadcast B[k, :] over G.col(q), from owner(B[k, :])
    hold    each received A tile for local_cols(q) uses, each B tile for local_rows(p) uses
    compute C's local blocks
  }
}
```

**Cannon:** the same algorithm, another schedule. Only the distribution and the communication change:
```
schedule matmul on grid G = nodes(2D, square) with tile T {
  dist    C, A, B = blocked(G, T)
  skew    A by its row index along G.row, B by its column index along G.col
  for s   in G.size {
    compute C's local block from the A and B blocks held
    shift   A one hop over G.west, B one hop over G.north     // every tile used once per step
  }
}
```
Today's KPU P1 generator is this second schedule without the skew: edge-streamed rather than pre-skewed.
Writing both as schedules of one algorithm makes the comparison a *program* change (a different
distribution, a different communication), not a different 310-line C++ file.

**LU with partial pivoting:**
```
func lu(A: tensor[N, N]) -> (A, piv) { ... as in 01 §1.6 ... }
schedule lu on grid G = nodes(2D) with tile T {
  dist    A = block_cyclic(G, T)                              // load balance as the matrix shrinks
  for p   in N / T {
    on    G.col(owner_col(p)):  piv[p], L[p.., p] = getrf(A[p.., p])     // the pivot search: a reduce over the column
    broadcast piv[p] over G (all rows)                        // a value: the escape
    swap  rows by piv[p] in every column block                // local, or a pairwise exchange over G.col
    broadcast L[p.., p] over G.row(r), from owner_col(p)
    broadcast U[p, p+1..] over G.col(q), from owner_row(p)
    hold  L tiles for local_cols(q), U tiles for local_rows(p)
    compute the trailing update on the local blocks of A[p+1.., p+1..]
  }
  lookahead 1                                                 // a schedule parameter; costs slots
}
```
This is SUMMA's schedule inside a panel loop, as in ScaLAPACK and HPL, with the pivot as a broadcast value.

**3 x 3 window:** `dist X, Y = blocked(G, T)`, `halo X depth 1`. Neighbours are one hop away *because the
distribution is blocked*, and the program says so.

## 4.6 What the binder decides, and how it can be checked

Given the program, the problem sizes and the deployment, the binder:
1. **Maps the grid onto the mesh.** For a 2D grid on a P x Q mesh this is the identity, or a transpose when
   the shapes suit. The problem's tile grid is folded by the *distribution*, statically, so there is no
   run-time scheduler to lose efficiency.
2. **Chooses each collective's topology** (a chain from one end, two chains from the owner, pipelined
   segments), unless the program gives one. This is HPL's broadcast-topology knob, made a decision the
   binder takes per machine and reports.
3. **Assigns slots** from the holds and the live ranges, and **checks** them against S and the L2 capacity.
   It refuses with the violated constraint named.
4. **Reports the cost:** hops per tile, uses per tile, live tiles per node per step, and an energy estimate.
   Two schedules of one algorithm (SUMMA, Cannon) compare on these numbers before anything runs.
5. **Emits `csp 2`**, which L-B runs for values and L-CA for every cycle. L-CA's measured time and traffic
   check the binder's report.

This addresses the CUDA problem directly. The KPU binder is **static and total**: it knows every resource,
every credit, every slot. What it decides is visible in the bound program and its report, and the
cycle-accurate level checks it.

## 4.7 The open design questions

| # | Question | Leaning |
|---|---|---|
| D1 | Should Model A's schedule adopt the communicator vocabulary (grid, groups, distributions, collectives, holds with algebraic counts)? | yes: it is the form 03 converges on, and it keeps the program specific and algebraic |
| D2 | Distribution as a first-class object (Chapel's domain maps) or as data (ScaLAPACK's descriptor)? | an object in the language, printed as data in the bound program's header |
| D3 | Collective topology: written by the programmer, chosen by the binder, or both? | both: the binder chooses and reports; the program may pin one |
| D4 | May the program's grid differ from the mesh: a virtual grid folded by a distribution? | yes, through block-cyclic distributions only: no dynamic fold |
| D5 | Look-ahead and replication (2.5D's c): schedule parameters bounded by S? | yes, with the slot cost checked at binding |

**Next:** write the six algorithms of [01](01-kpu-models.md) in this form. Bind SUMMA, Cannon and the
edge-streamed P1 by hand for 2x2 and 4x4 meshes, and compare hops per tile, uses per tile and live slots per
node. Check that the edge-streamed binding equals today's generator, action for action.
