# 3. Matmul and LU on Distributed-Memory Machines

Part of [the program-model study](README.md). On distributed memory the question that 01 and 02 leave
implicit becomes the whole question: **which node holds which tile, and how many times is a tile used once
it has arrived.** These are the quintessential programs. They are listed in roughly historical order, and
each section ends with what it contributes to the KPU question.

**About the code.** Idiomatic sketches, not compiled; each section names the idiom it follows. Error
handling, buffer allocation and edge cases (sizes not divisible by the grid) are left out unless they shape
the program.

---

## 3.1 MPI: SUMMA

SUMMA (van de Geijn and Watts, 1997) is the algorithm behind ScaLAPACK's `pdgemm` and most distributed
GEMMs. The P x Q process grid owns C in blocks. For each panel k, the owners of A's column panel broadcast it
along their process rows, the owners of B's row panel broadcast it along their process columns, and every
process does a local GEMM. Idiom: MPI 3.1, C.

```c
// The grid: the program asks for a 2D grid and is given P x Q by the runtime.
int p, dims[2] = {0, 0}, periods[2] = {0, 0}, me[2];
MPI_Comm_size(MPI_COMM_WORLD, &p);
MPI_Dims_create(p, 2, dims);                                    // P x Q chosen from p: not in the program
MPI_Comm grid, row, col;
MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &grid);
MPI_Cart_coords(grid, rank, 2, me);
MPI_Comm_split(grid, me[0], me[1], &row);                       // my process row
MPI_Comm_split(grid, me[1], me[0], &col);                       // my process column

// The distribution: block. Each process owns an (M/P) x (N/Q) block of C, and the matching blocks of A, B.
int mb = M / dims[0], nb = N / dims[1], kb = K / dims[1];       // A's local block is mb x kb
for (int k = 0; k < K; k += T) {                                // panels of width T
  int owner_col = k / kb, owner_row = k / (K / dims[0]);
  if (me[1] == owner_col) pack(A_local, k % kb, T, Apanel);     // mb x T
  MPI_Bcast(Apanel, mb * T, MPI_FLOAT, owner_col, row);         // along my row
  if (me[0] == owner_row) pack(B_local, k % (K / dims[0]), T, Bpanel);   // T x nb
  MPI_Bcast(Bpanel, T * nb, MPI_FLOAT, owner_row, col);         // along my column
  sgemm(mb, nb, T, Apanel, Bpanel, C_local);                    // C_local += Apanel . Bpanel
}
```
About 17 lines. **What is parametric:** P and Q come from the runtime (`MPI_Dims_create`). The program
refers to the grid through `row` and `col`, never through a P or a Q value. **Where reuse is:** a received
A panel (mb x T) is used once by a local GEMM that sweeps all nb columns. It is reused across nb / T tile
columns. That is algebraic in the grid: nb = N / Q. **What the program does not decide:** how `MPI_Bcast`
moves data. A tree, a pipelined ring, or a scatter-allgather is the MPI library's choice, by message size.

## 3.2 MPI: Cannon

Cannon's algorithm (1969) needs a square periodic grid. A and B are pre-skewed, then each step shifts A
one hop west and B one hop north, every process multiplying what it holds. Only nearest-neighbour messages,
like a systolic array.

```c
int dims[2] = {q, q}, periods[2] = {1, 1}, left, right, up, down;
MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &grid);
MPI_Cart_shift(grid, 1, -1, &right, &left);                     // west neighbour
MPI_Cart_shift(grid, 0, -1, &down, &up);                        // north neighbour
skew(A_local, B_local, grid);                                   // A row i shifted i, B column j shifted j
for (int s = 0; s < q; s++) {
  sgemm(b, b, b, A_local, B_local, C_local);
  MPI_Sendrecv_replace(A_local, b * b, MPI_FLOAT, left, 0, right, 0, grid, MPI_STATUS_IGNORE);
  MPI_Sendrecv_replace(B_local, b * b, MPI_FLOAT, up, 0, down, 0, grid, MPI_STATUS_IGNORE);
}
```
About 10 lines. Each tile is used once per step and then moved on: no reuse in a node beyond one GEMM,
nearest-neighbour traffic only, and memory per process is three blocks. That is the KPU's systolic scheme
(today's P1 generator, 3.10) on a periodic grid.

## 3.3 MPI: 2.5D matmul

The 2.5D algorithm (Solomonik and Demmel, Euro-Par 2011) arranges p processes as a q x q x c grid. It keeps
c copies of A and B, one per layer, and each layer does 1/c of the k range. Communication drops by √c and
memory grows by c. **It is the reuse/memory trade written as a parameter.**

```c
int c = replication;                                            // c layers; c <= p^(1/3)
int q = (int)sqrt(p / c), dims[3] = {q, q, c};
MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 1, &grid3);
MPI_Cart_sub(grid3, (int[]){1, 1, 0}, &layer);                  // a q x q layer
MPI_Cart_sub(grid3, (int[]){0, 0, 1}, &fiber);                  // the c copies of one position
MPI_Bcast(A_local, b * b, MPI_FLOAT, 0, fiber);                 // replicate A, B down the fibres
MPI_Bcast(B_local, b * b, MPI_FLOAT, 0, fiber);
cannon_steps(layer, A_local, B_local, C_local, q / c, my_layer * (q / c));   // 1/c of the k range
MPI_Reduce(C_local, C_sum, b * b, MPI_FLOAT, MPI_SUM, 0, fiber);
```
`c` is set by the memory each process has. The analogue on a KPU is L3 slots S: how many copies of a panel
the mesh can afford to hold.

## 3.4 ScaLAPACK: `pdgemm`, `pdgetrf`, and HPL

ScaLAPACK separates three things: the **process grid** (BLACS), the **distribution** (a descriptor:
2D block-cyclic with block size NB), and the **algorithm** (the library routine). Idiom: ScaLAPACK 2.2,
C calling the Fortran interface.

```c
int ctxt, nprow = P, npcol = Q, myrow, mycol, info, descA[9], descB[9], descC[9];
Cblacs_get(-1, 0, &ctxt);
Cblacs_gridinit(&ctxt, "Row", nprow, npcol);                    // the P x Q grid
Cblacs_gridinfo(ctxt, &nprow, &npcol, &myrow, &mycol);
int mloc = numroc_(&M, &NB, &myrow, &izero, &nprow);            // my share of rows: block-cyclic
int nloc = numroc_(&N, &NB, &mycol, &izero, &npcol);
descinit_(descA, &M, &K, &NB, &NB, &izero, &izero, &ctxt, &mloc, &info);
descinit_(descB, &K, &N, &NB, &NB, &izero, &izero, &ctxt, &kloc, &info);
descinit_(descC, &M, &N, &NB, &NB, &izero, &izero, &ctxt, &mloc, &info);

pdgemm_("N", "N", &M, &N, &K, &one, A, &ione, &ione, descA, B, &ione, &ione, descB,
        &zero, C, &ione, &ione, descC);                         // matmul: SUMMA inside
pdgetrf_(&N, &N, A, &ione, &ione, descA, ipiv, &info);          // LU with partial pivoting
```
About 12 lines for both. **The descriptor is the distribution, as data:** global sizes, block size NB, the
source process, the grid context, the local leading dimension. Block (I, J) of the matrix lives on process
(I mod P, J mod Q), at local block (I div P, J div Q). That is an algebraic owner function, parameterized by
the grid, and every routine reads it. The program never writes the owner computation; `numroc_` and the
routines do.

**Why 2D block-cyclic for LU:** as the factorization proceeds, the active trailing matrix shrinks toward the
bottom right. A *block* distribution would idle the processes that own the finished top-left. *Cyclic*
spreads every region over every process, so all stay busy to the end. NB trades load balance (small NB)
against GEMM efficiency (large NB).

**HPL**, the Linpack benchmark, is `pdgetrf` with its schedule made into parameters. `HPL.dat` sets P and Q,
NB, the panel factorization (left- or right-looking, recursive), the **broadcast topology** for the panel
(increasing ring, modified ring, long, …), and the **look-ahead depth**. These are exactly the choices a KPU
binder would make, exposed as tuning knobs, because no single choice is best on every machine.

## 3.5 HPF: distribution directives

High Performance Fortran (1993) put the distribution in the program as directives, and left the
communication to the compiler.

```fortran
!HPF$ PROCESSORS PROCS(NP, NQ)
      REAL A(N, N), B(N, N), C(N, N)
!HPF$ DISTRIBUTE (CYCLIC(NB), CYCLIC(NB)) ONTO PROCS :: A, B, C
!HPF$ INDEPENDENT
      FORALL (I = 1:N, J = 1:N) C(I, J) = SUM(A(I, :) * B(:, J))
```
About 6 lines, and the distribution is algebraic and named (`CYCLIC(NB)` over a processor arrangement whose
size is a parameter). **The lesson is historical:** HPF compilers could not reliably generate efficient
communication from such programs. Performance was unpredictable and depended on compiler heuristics the
programmer could not see. MPI won because communication was explicit. Algebraic distribution was not the
mistake. Leaving the communication and the reuse for the compiler to infer was.

## 3.6 Chapel: domain maps

Chapel separates the index set (a *domain*), its distribution over *locales* (a *domain map*), and the
parallel loop over it. The distribution is a library object that can be replaced without touching the
algorithm. Idiom: Chapel 2.x.

```chapel
config const n = 4096, nb = 64;                               // program parameters, settable at launch
const Space = {0..<n, 0..<n};
const D = blockCycDist.createDomain(Space, blocksize=(nb, nb));   // 2D block-cyclic over all locales
var A, B, C: [D] real;                                        // the grid of locales: from the runtime

forall (i, j) in D do                                         // each iteration runs where C[i, j] lives
  C[i, j] = + reduce [k in 0..<n] (A[i, k] * B[k, j]);        // remote A, B elements fetched implicitly
```
About 6 lines, and naive: every remote `A[i, k]` is fetched implicitly, with no reuse. The HPCC benchmark
versions of matmul and LU (`hpl.chpl`) add explicit replication: panels copied into *replicated* arrays
(`replicatedDist`) before the local updates. That makes the reuse explicit, and is the same move as
SUMMA's broadcast.

```chapel
// LU, the shape of HPCC's hpl.chpl: block-cyclic A, one panel at a time
for blk in 0..<n by nb {
  panelSolve(A, blk..#nb, blk..);                             // pivot search: a reduction over a column
  updateBlockRow(A, blk..#nb, blk+nb..);                      // swaps and trsm
  replicate(A[blk+nb.., blk..#nb], Lrep);                     // L panel to every locale that needs it
  replicate(A[blk..#nb, blk+nb..], Urep);
  forall (i, j) in A.domain[blk+nb.., blk+nb..] do            // local trailing update
    A[i, j] -= + reduce [k in blk..#nb] (Lrep[i, k] * Urep[k, j]);
}
```

**What Chapel contributes:** the distribution is a first-class, replaceable object (`blockDist`,
`cyclicDist`, `blockCycDist`, or a user-written domain map). The algorithm is written over global indices,
and the locale grid comes from the runtime. As with HPF, efficiency needs the reuse made explicit
(replication), not inferred.

## 3.7 Legion and Regent: partitions and mappers

Legion separates **what** (tasks over *logical regions* with declared privileges), **how the data is split**
(*partitions*, possibly several views of one region), and **where things run and live** (the *mapper*, a
separate policy object that places tasks on processors and region instances in memories). Idiom: Regent.

```lua
task gemm_tile(C : region(ispace(int2d), float), A : region(ispace(int2d), float),
               B : region(ispace(int2d), float)) where reads(A, B), reduces +(C) do
  -- local GEMM on the three tiles
end

task matmul(A, B, C, nb : int)
  var tiles = ispace(int2d, {M / nb, N / nb})
  var pC = partition(equal, C, tiles)                          -- C in nb x nb tiles
  var pA = partition(equal, A, ispace(int2d, {M / nb, K / nb}))
  var pB = partition(equal, B, ispace(int2d, {K / nb, N / nb}))
  for k = 0, K / nb do
    __demand(__index_launch)
    for t in tiles do
      gemm_tile(pC[t], pA[{t.x, k}], pB[{k, t.y}])             -- the runtime finds the data movement
    end
  end
end
-- placement: a mapper (C++), e.g. tile t on node (t.x mod P, t.y mod Q), instances kept for reuse
```
About 15 lines of Regent, plus a mapper in C++. **What Legion contributes:** the program is free of
placement, and the *mapper* is the binder, made a programmable, swappable component with full visibility
(it sees every task and region instance). Production codes (S3D, FlexFlow) write custom mappers. That is an
admission that the default binder leaves performance behind, and also the mechanism to recover it without
touching the program.

## 3.8 PaRSEC / DPLASMA: parameterized task graphs

DPLASMA's dense linear algebra is written as a parameterized task graph (PTG, in the JDF language). Each
task class has a parameter range, its dataflow to and from other tasks, and an **affinity**: the data
element whose owner runs it. The distribution is a descriptor (2D block-cyclic, as ScaLAPACK).

```
GEMM(m, n, k)                                          // the trailing update of a tiled LU
  k = 0 .. descA.mt - 1
  m = k + 1 .. descA.mt - 1
  n = k + 1 .. descA.nt - 1
  : descA(m, n)                                        // affinity: runs on the owner of tile (m, n)
  READ  A <- C GETRF_PANEL(k, m)                       // the L tile, from the panel task
  READ  B <- C TRSM(k, n)                              // the U tile
  RW    C <- (k == 0) ? descA(m, n) : C GEMM(m, n, k - 1)
          -> (m == k + 1 && n == k + 1) ? A GETRF_PANEL(k + 1, ...) : C GEMM(m, n, k + 1)
BODY
  dgemm(-1, A, B, 1, C)
END
```
One such block per task class (panel, swap, trsm, gemm): about 80 lines for LU (estimated). **What PaRSEC contributes:**
the dataflow between tiles is written algebraically (`GEMM(m, n, k - 1)`), sized by the matrix, placed by
the distribution, and the runtime moves each tile once to every consumer. This is the closest prior art to
Model C. The order is decided at run time, inside a statically known graph.

## 3.9 Communication-optimal libraries: COSMA and CTF

- **COSMA** (Kwasniewski et al., SC 2019) derives the communication-optimal decomposition of a matmul for
  any process count and memory size, from a red-blue pebbling lower bound. It chooses the grid shape and the
  local block shape itself. **The binder as an optimizer with a proof.**
- **Cyclops Tensor Framework** (Solomonik et al.) maps tensor contractions onto a virtual processor grid
  and picks the mapping and the 2.5D replication automatically.

Both show that, for matmul at least, the placement and reuse decision can be *computed* from P, the memory
size and the shapes. The programmer writes only the contraction.

## 3.10 The KPU today: C++ generators and the bound program

Today's distributed matmul on the KPU is a C++ generator, `csp/gen/distributed_gemm.hpp` (310 lines),
emitting the bound `.dcsp` for one size and one mesh:

- **Distribution:** C stationary and *blocked*. Node (r, c) owns an a x b block of C's tiles, and C's tile
  grid must divide over the mesh.
- **Streams:** systolic. A enters each mesh row at its west edge and moves east one hop at a time. B enters
  each column at the north edge and moves south. C drains north to the edge DMA. One DMA engine per edge
  stream.
- **Slots per node:** L3 holds A in 2a, B in 2b, C's drains in 2, C in transit in 2. L2 holds a for A, b for
  B, a·b accumulators. Each tile serves its feed plus its onward push.

The algorithm is Cannon-like (nearest neighbour, no broadcast), with a blocked distribution and the reuse
fixed by the generator's slot formulas. There is no distributed LU generator yet; the flat (1x1) `lu`
generator exists. The generator *is* the program, the schedule and the binder in one, and none of its
choices can be changed without editing C++. That is the situation the plan sets out to replace.

---

## 3.11 Side by side

| | Grid from | Distribution | Communication | Reuse | LU's pivot | Lines (matmul / LU) |
|---|---|---|---|---|---|---|
| MPI SUMMA | runtime (`MPI_Dims_create`) | block, in code | explicit broadcasts on row/col communicators | algebraic (nb = N/Q), by structure | explicit, by hand | ~17 / ~150 by hand (est.) |
| MPI Cannon | fixed square periodic | block, skewed | nearest-neighbour shifts | none beyond one GEMM | n/a | ~10 / n/a |
| MPI 2.5D | runtime, with replication c | block, c copies | broadcasts, shifts, reductions on sub-communicators | the parameter c | n/a | ~9 / (2.5D LU exists) |
| ScaLAPACK | BLACS grid (P x Q given) | **a descriptor**: 2D block-cyclic, NB | inside the library | inside the library | inside | ~12 for both |
| HPL | `HPL.dat` | 2D block-cyclic, NB | **broadcast topology a parameter** | look-ahead depth a parameter | inside | (a benchmark) |
| HPF | `PROCESSORS` directive | **a directive**: `CYCLIC(NB)` | inferred by the compiler | inferred | inferred | ~6 / ~30 (est.) |
| Chapel | runtime locales | **a domain map object** | implicit, or explicit replication | explicit replication when tuned | written in the loop | ~6 naive / ~8 + helpers |
| Legion / Regent | runtime | partitions | inferred from privileges | **the mapper's** | written as tasks | ~15 + mapper / ~60 + mapper (est.) |
| PaRSEC / DPLASMA | runtime | a descriptor; affinity per task | **tile dataflow, written algebraically** | each tile moved once per consumer | written as task classes | ~12 per task class / ~4 classes, ~80 (est.) |
| COSMA / CTF | computed | computed | computed | computed, optimal | n/a | 1 call / n/a |
| KPU today | the generator's input | blocked, in C++ | systolic, in C++ | slot formulas in C++ | not yet | 310 C++ / none |

Three ideas recur, and they are the ones a KPU program needs:
1. **The grid is a named object whose size comes from outside the program:** a communicator, a BLACS
   context, a set of locales.
2. **The distribution is an algebraic owner function, carried as data or as a replaceable object:** a
   descriptor, a directive, a domain map, a partition with a mapper.
3. **Communication and reuse are explicit, or computed with a proof.** Where they were left to inference
   (HPF, naive Chapel), performance was unpredictable.
