# The Domain-Flow Program: Three Program Models, and One CSP Format They Lower To

**Date:** 2026-12-01 (revised twice the same day: one bound format, not two; the three models restored)
**Status:** The format track (steps 3–6, 8) is v0.10.0's critical path: epic #763, #758–#762 (B1–B4, §7). Design. The three program models (§3.2–§3.4) are compared by writing the same algorithms in each
(§3.6); Model A is worked out first. Decided: the one bound format and the user's answers A1–A4 (§7). Open:
Q1–Q6 (§7).
**Related:**
- ADR 0002 (CSP interpretations; the execution levels), ADR 0004 (the CSP program is a written language).
- `docs/plans/csp-language.md` (the structured `.csp`), `docs/plans/distributed-csp-programs.md` (the `.dcsp`
  mesh programs, P1–P9), `docs/plans/l3-placement-at-lb.md` (the walker gives each residency its address).
- `docs/plans/retire-concurrent-timing-executor.md` (L-CA's flat path), `docs/plans/dflow-v7-level2.md` and
  `docs/plans/shared-tile-flow-record.md` (`.dflow` v6 and v7).
- `include/sw/kpu/program/csp/gen/` (`kpu-csp-gen`: today's schedules, one C++ generator per operator and
  dataflow).

## 1. Problem Statement

### 1.1 Two representations where there must be one

The machine is one collection of resources: DMA engines, L3 tiles, BlockMovers, L2, Streamers and compute
fabrics, joined by channels with slots and credits. A program bound to that machine is therefore one thing:
**the collection of the resources' CSPs, each with its actions.** There can be only one format for it.

The project has two, and everything downstream of the format is doubled:

| | `.csp` (structured, implicit processes) | `.dcsp` (flat, explicit processes) |
|---|---|---|
| The machine | `machine flat(l3 = N, l2 = M)`: one L3, one fabric | `machine mesh(PxQ)`: nodes of L3 + compute tile |
| The IR | `CspProgram` (`csp/csp_program.hpp`) | `DistributedProgram` (`csp/distributed.hpp`) |
| The text form | `csp/lang/` (parse, validate, walk, place) | `csp/lang/distributed_text.hpp` |
| L-B | the CSP interpreter, writing the L0 trace | `DistributedBehavioral` |
| L-T1 | `transactional.hpp` | none (frozen) |
| L-CA | `CspDriver` on `ConcurrentTimingExecutor` | `run_distributed` on `DmmMachine` |
| The record | `.dflow` v6 | `.dflow` v7 |
| The debugger | the channel-graph panel | the mesh panel |
| The writers | `kpu-csp-gen --algo ...` | `kpu-csp-gen --distributed --algo ...`, scripts |

**Step 1 of this plan's first version did not fix this.** It renamed the two forms ("bound to the flat
machine", "bound to a mesh"; #726–#730) and called them "the same kind of program, bound to two kinds of
machine". They are not: they are two IRs with two interpreters at every level. The first version even kept
both on purpose (its Q5: "keep both for now"). The rename removed the word "level" and left the two
representations.

**The flat machine is a 1x1 DMM node** (decided, A2). It is not a second kind of machine, and its program is
not a second kind of program: it is the one format with P x Q = 1 x 1.

### 1.2 The sequencing is fixed when it should be computed

The domain-flow program articulates the tile sequences that get the right data into the right L3 at the
right time, so that the Streamers have the right data to sequence the right tiles into the fabric. Today that
articulation is a constant (a hand-written file, for one machine and one size) or C++ (a generator per
operator and dataflow, with the parameters in code). Neither is a program a person can read, vary, check
and retarget.

### 1.3 Two kinds of representation, and the gap between them

A bound CSP program, `.csp` or `.dcsp`, is **the machine's assembly language**: every size, slot, node and
hop is a number. It is the right thing for every execution level to run, and the wrong thing to write. A
matmul program does not name its matrix sizes, and does not name the machine's mesh, slots or bandwidths:
those are **program parameters** and **hardware parameters**, and a compiler (ahead of time) or a runtime
JIT (at launch) turns the program into the bound form. What is missing is that program: portable across
problem sizes and retargetable across machines, and readable. **What it looks like is the open question.**
Three program models answer it (§3.2–§3.4), each with working prior art; the plan compares the programs they
give.

### 1.4 What any answer must keep

- **Push only, with credits.** A producer pushes only with a downstream credit; no request/response.
- **Everything streams from the edges.** Operands enter at the mesh edge and move one hop at a time.
- **Reuse is deliberate.** What stays in L3 or L2, and for how many uses, is stated in the data movement:
  in the program, or in a schedule the compiler reports, never by accident of an execution order.
- **L3 placement is behaviour.** Each residency's address is given once, by binding; no level allocates.
- **Values answer to L-B, timing to L-CA.**

## 2. Architecture

```
   DOMAIN-FLOW PROGRAM                       portable, retargetable, readable:
   (Model A, B or C, §3)                     PROGRAM parameters (M, N, K, types) and
                                             HARDWARE parameters (P x Q, S, L2, bandwidths, clocks)
              │                              named, never valued
              │   compile (ahead of time)  or  JIT (at launch)
              │   with: the problem's sizes  +  the deployment JSON (kpu_dmm_*.json)
              ▼
   ┌──────────────────────────────┐
   │ BINDER (per model)           │  chooses or checks the schedule parameters (tile T, panel,
   │                              │  fold), checks capacity (slots, L2, DMA engines per stream),
   └──────────────┬───────────────┘  places every residency; refuses, naming the violated constraint
                  ▼
   THE CSP PROGRAM  (.csp, `csp 2`, §3.8)    the machine's assembly: ONE format, mesh(PxQ), 1x1 = the
   one IR (CspProgram)                       flat machine; every resource's process explicit; compact
                  │                          (loops with numeric bounds); every parameter a number
     ┌────────────┼──────────────────┬──────────────────────┐
     ▼            ▼                  ▼                      ▼
    L-B          L-T1               L-T2                   L-CA
  functional    tile moves, any     (not built)           every cycle of every
                mesh (makespan)                           resource (DmmMachine)
     └────────────┴─────────┬────────┴──────────────────────┘
                            ▼
              ONE RECORD  (.dflow v8 = v6 ∪ v7)  →  one debugger panel
```

| Term | Meaning |
|---|---|
| domain-flow program | the algorithm, and how it maps onto a KPU, in parameters: the program a person writes (§3) |
| program parameters | the problem: shapes (M, N, K), element types, options such as an epilogue |
| hardware parameters | the machine: mesh P x Q, L3 slots S, L2 capacity, link and DRAM bandwidths, clock ratios. From the deployment JSON |
| schedule parameters | choices between them: tile size T, panel width, fold, order. Written, or chosen by the binder (Q4) |
| binding | the compiler's or JIT's work: substitute, choose or check, place, emit |
| CSP program (`.csp`) | the one bound format, the machine's assembly: the resources' CSPs for one machine and one size |
| execution level | L-B, L-T1, L-T2, L-CA (unchanged) |

## 3. Design

### 3.1 The question the models answer

The three models differ in **what the writer writes**, **where the parameters enter**, and **what the
binder must decide**. Each is shown on two algorithms that pull in opposite directions:

- **matmul**, C = A · B: regular and affine; everything turns on reuse and placement.
- **LU with partial pivoting**: the pivot is found at run time, so the order of later work depends on data.

Each program is written as a person would write it: no matrix size and no machine value appears in it. The
binder is given both, from the problem and the deployment. The syntax is a sketch: the question is the
**shape** of each program, and §3.6 sets out how to compare them.

### 3.2 Model A: algorithm and schedule, separated (the Halide model)

The algorithm says what is computed, over index spaces, with no sizes and no machine. A schedule, written
apart from it, says how it maps onto any KPU: a tiling, a space map (which node owns what), a time map (in
what order), the streams, the holds, and the requirements. It is the algorithm/schedule split of Halide and
TVM, with the schedule affine and checked, as in polyhedral scheduling.

```
// What is computed. No sizes, no machine.
func matmul(A: tensor[M, K], B: tensor[K, N]) -> C: tensor[M, N] {
  C[i, j] = sum over k of  A[i, k] * B[k, j]
}

// How it maps onto any KPU mesh. Names hardware parameters; never values them.
schedule matmul on kpu(mesh P x Q, l3 slots S) with tile T {
  tile     C in T x T blocks, and the sum over k in steps of T
  place    C block (i, j) on node (i mod P, j mod Q)          // block-cyclic owners
  order    k outermost, then each node's (i, j) blocks         // the SUMMA order
  stream   A along the mesh rows, B along the mesh columns     // in at the edges, one hop a step
  hold     each node's A row panel while it computes that row  // the stated reuse
  require  live tiles per node <= S                           // checked when bound
}
```

```
func lu(A: tensor[N, N]) -> (L, U, piv) {              // right-looking, blocked
  for each panel p {
    piv[p], A[p.., p]  = getrf(A[p.., p])               // factor the panel: the pivot is found here
    A[p, p+1..]        = trsm(L[p, p], laswp(A[p, p+1..], piv[p]))
    A[p+1.., p+1..]   -= A[p+1.., p] * A[p, p+1..]      // the trailing update: a matmul
  }
}
schedule lu on kpu(mesh P x Q, l3 slots S) with tile T {
  place    panel p on mesh column (p mod Q); the trailing update as matmul's schedule
  order    panels in sequence; within a panel, affine
  stream   piv[p] from the panel's owner along its mesh row   // the escape: a value, not a time
}
```

**Binding.** Substitute M, N, K and P, Q, S; choose or check T. Each tile's residency is its live range
under the time map; the binder places it and checks every `require` ("node (1,2) needs 19 live tiles at step
7; S = 17"). For LU the time map is fixed per panel, and the pivot is a streamed value (C's token).

**WRONG vs CORRECT:**
```
WRONG    resident A[i, k] @ slots(0..3)               // one machine's slots, in the program
CORRECT  hold each node's A row panel while ...        // the reuse; slots follow from live ranges and S
```

| Strengths | Weaknesses |
|---|---|
| residency and reuse are computed and checked before anything runs | data-dependent control (LU's pivot) needs an escape from the affine time map |
| the algorithm is portable as written; retargeting is a new schedule, or the same schedule re-bound | the schedule is a second language to learn, and affine maps are not obvious to read |
| energy (reuse per tile) reads off the schedule; a design space is a sweep of P, Q, S, T | non-affine algorithms (sparse, irregular) need another kind of time map |

### 3.3 Model B: a virtual tile machine, folded by a binder (the SIMT model)

The writer targets a conceptual machine sized by the **problem**: a grid of virtual nodes, each with named
slots, each running the same body on its own coordinates, as a CUDA block does. A binder folds the virtual
grid onto the physical mesh, as a GPU folds a grid onto its SMs, but before the run and with the reuse
stated.

```
// One virtual node per C block, as a CUDA block computes one output tile.
kernel matmul(A, B, C) on grid(M / T, N / T) with tile T {
  node (r, c) {
    slot a, b, acc
    acc = 0
    for k in 0 .. K / T {
      a = receive A[r, k] from the west;   forward it east
      b = receive B[k, c] from the north;  forward it south
      acc += gemm(a, b)
    }
    send acc to C[r, c] at the south edge
  }
}
launch matmul(A, B, C) on kpu(mesh P x Q, l3 slots S)
  fold (r, c) onto node (r mod P, c mod Q), in k order        // the binder's choice, or the writer's
```

```
// The host loops over panels and launches a kernel per step, as cuSOLVER does.
for each panel p {
  launch getrf_panel(A, piv, p) on grid(N / T - p, 1)      // the pivot search: control flow inside the kernel
  launch swap_and_solve(A, piv, p) on grid(1, N / T - p)
  launch matmul(A[p+1.., p], A[p, p+1..], A[p+1.., p+1..]) // the trailing update reuses matmul
}
```

**Binding.** A fold, for example (r, c) → (r mod P, c mod Q), with an order of turns. Folded virtual nodes
share one physical L3; the binder proves the slot budget, turns duplicated fetches into one stated reuse,
and turns virtual hops into NoC routes.

**WRONG vs CORRECT:**
```
WRONG    the fold re-fetches A[r, k] for every folded c   // reuse lost silently, in the binder
CORRECT  the fold's merges are printed in the bound program as holds, and counted in its report
```

| Strengths | Weaknesses |
|---|---|
| the easiest to write and to teach; the program scales with the problem, not the machine | the fold decides much of the reuse: a naive fold re-fetches what a better one holds, so the binder needs a cost model, and its choices must be visible |
| data-dependent control is ordinary control flow in a node, or on the host | a large problem on a small mesh folds deep: one physical L3 holds many virtual nodes' slots |
| the SIMT bargain without SIMT's flaw: what stays near the compute is still written down | the host-launch structure (LU) serializes the steps unless the binder overlaps launches |

### 3.4 Model C: a stream graph with buffer windows, run by per-node sequencers

The program is a graph: **generators** at the edges (iterators over tile coordinates, sized by the
problem), **operators** (the fabric, BlockMover transforms, broadcast, reduce), and **windows**, buffers with
a declared reuse ("the last w tiles of this stream, kept for r uses"). Placement rules map the graph onto the
mesh; at run time a sequencer per L3 tile steps its iterators and pushes when credits allow.

```
graph matmul(A: [M, K], B: [K, N]) -> C: [M, N] with tile T {
  a  = read A in row panels                     // a generator at the edge
  b  = read B in column panels
  ap = window(a, K / T tiles, N / T uses)       // a panel, kept for every C column: the stated reuse
  bb = broadcast(b, along columns)
  c  = gemm(ap, bb), accumulated over k         // the fabric
  write c to C, epilogue bias + relu at the egress BlockMover
}
map matmul onto kpu(mesh P x Q, l3 slots S) {
  ap on its row's owner;  gemm on the owner of C (block-cyclic)
}
```

```
graph lu(A: [N, N]) -> (L, U, piv) with tile T {
  panels = read A in column panels
  f, piv = getrf(panels)                        // piv: a token stream, one per panel
  s      = laswp(read A in row panels, piv)     // consumes the tokens as they come
  u      = trsm(f, s)
  trail  = gemm(f, u) subtracted from the trailing blocks
  write f, u, trail back to A
}
```

**Binding.** The placement rules and the windows give the L3 slots. The tile order is not fixed before the
run: it follows from credits and iterator state, inside the stated windows. A pivot is a token in a stream,
natively.

**WRONG vs CORRECT:**
```
WRONG    a buffer that keeps "whatever fits" and is looked up by tag    // a cache by another name
CORRECT  window(a, K / T tiles, N / T uses): its size and its uses are the program's
```

| Strengths | Weaknesses |
|---|---|
| data-dependent control is native: a pivot or a sparsity pattern is a token in a stream | performance and residency are bounded by the windows, not fixed: less is provable before the run |
| adapts at run time to bandwidth and contention, which L-CA can measure | L-B, the values authority, must fix one order of its own, and the levels must agree on values across orders |
| maps directly onto push with credits | the windows must stay explicit, or the model slides back into caching |

### 3.5 The three side by side

| | A: algorithm + schedule | B: virtual machine + fold | C: stream graph + windows |
|---|---|---|---|
| Closest prior art | Halide, TVM, polyhedral scheduling | CUDA grids and blocks, cuSOLVER's host loop | StreamIt, Spatial, dataflow accelerators |
| The writer states | the algorithm; space and time maps, holds | a per-node body on a virtual grid; a fold | streams, operators, windows; placement rules |
| Program parameters enter as | index-space bounds (M, N, K) | the grid's size (M / T, N / T), loop bounds | the generators' sizes |
| Hardware parameters enter as | the schedule's terms (P, Q, S) | the fold's target (P, Q, S) | the placement rules' terms (P, Q, S) |
| Reuse is stated in | holds; checked against live ranges | slots in the body; merged by the fold | windows |
| Residency decided | at binding, from live ranges | at binding, by the fold | windows at binding; order at run time |
| Data-dependent control (LU) | an escape: a streamed value, time map per panel | control flow in a node, or host launches | native: tokens |
| What the binder must decide | little: it checks; T if not written | the fold, and the reuse it merges | placement within the rules; the run decides the order |
| Static guarantees | strongest | medium (the fold's quality) | bounds only |
| Portability, retargeting | re-bind; the schedule may need tuning per machine class | re-bind with another fold | re-bind; the run adapts |

### 3.6 Exploring the program space

The comparison above is a claim; the programs are the evidence. Write the same algorithms in each model,
from the operator classes the generators cover today (P1–P9, `distributed-csp-programs.md`), chosen to
stress different things:

| Algorithm | What it stresses |
|---|---|
| matmul (P1) | reuse and placement; the SUMMA and systolic orders |
| chained matmul, E = (A · B) · D (P8) | an intermediate that lives only in the nodes |
| 3 x 3 window (P2) | a halo exchange between neighbours |
| row reduction then broadcast (P3), softmax | reduce and broadcast back |
| gather and scatter by an index (P4) | data-dependent addressing at the DMA |
| LU with partial pivoting | data-dependent control |

For each program and model, compare:
- **Complexity:** its length, and the number of concepts a reader must hold.
- **Expressiveness:** whether every program parameter and hardware parameter stays a parameter; what the
  writer must state, and what the binder infers.
- **Checkability:** what can be proved before the run (capacity, reuse, deadlock freedom).
- **The bound result:** bound for a 1x1, a 2x2 and a 4x4 mesh, whether it equals the generator's program
  for that class, action for action, and gives the same values at L-B.

The programs and the comparison are in `docs/analysis/domain-flow-program-models/`: the six algorithms in
the three models, in the single-device prior art (Halide, TVM, polyhedral, CUDA, cuSOLVER, StreamIt,
Spatial), and matmul and LU on distributed memory (MPI SUMMA, Cannon and 2.5D, ScaLAPACK and HPL, HPF,
Chapel, Legion, PaRSEC, COSMA). Its finding: efficient, portable distributed programs name a grid sized from
outside, an algebraic distribution, and explicit communication and reuse; **the distribution is the fold**
that CUDA's dynamic binder lacks. It proposes Model A's schedule in MPI's vocabulary (grid, groups,
distributions, collectives, algebraic holds), with design questions D1–D5, now decided (§7). The model is chosen from it (Q1).

### 3.7 Where to start

**Model A first** (the user's direction): it matches the project's thesis (residency written down and
checked before the run; the energy argument reads off the schedule). **C's tokens** are its candidate escape
for LU, and **B** a candidate front end that lowers to A (a fold is a space map plus an order). The
exploration (§3.6) tests that recommendation against the programs rather than assuming it.

### 3.8 The one bound format: the machine's assembly

Every model lowers to one format, `csp 2`. It is what the compiler or JIT emits and every execution level
runs; nobody writes it, any more than anyone writes the assembly of a C function. It keeps `.dcsp`'s
explicitness and adds `.csp`'s compactness (A1): it names the machine as a mesh, declares the operands, the
channels (each with its slots or credits), and one process per resource, each with its actions. A process
body may loop, but every bound is a number and every index an affine expression of the loop variables and
constants. Every program, hardware and schedule parameter has been substituted.

Here is what matmul compiles to for M = N = K = 32, T = 16, on the flat machine (a 1x1 mesh):

```
csp 2
// compiled: matmul (§3.2), M = N = K = 32, T = 16, for kpu_dmm_1x1.json
program matmul_32_t16 machine mesh(1x1) {
  tensor A[32,32] int8 tile 16x16 in;
  tensor B[32,32] int8 tile 16x16 in;
  tensor C[32,32] int32 tile 16x16 out;

  channel ld : dma[0, 0] -> l3[0] slots 0..7;
  channel fa : bm.a[0] -> l2[0] slots 0, 1;
  channel fb : bm.b[0] -> l2[0] slots 2, 3;
  channel cc : cf[0] -> l2[0] slots 4;
  channel dc : bm.c[0] -> l3[0] slots 8;
  channel st : bm.N[0] -> dma[0, 0] credits 2;

  process dma[0, 0] {
    for i in 0..2 { for k in 0..2 { load A[i,k] to l3[0]:(2*i + k) reads 2 via ld; } }   // each read by 2 C tiles
    for k in 0..2 { for j in 0..2 { load B[k,j] to l3[0]:(4 + 2*k + j) reads 2 via ld; } }
    for i in 0..2 { for j in 0..2 { store C[i,j] via st; } }
  }
  process bm.a[0] { for i in 0..2 { for j in 0..2 { for k in 0..2 {
    feed A[i,k] from l3[0]:(2*i + k) to l2[0]:k reads 1 via fa; } } } }
  // bm.b[0], str[0], cf[0], bm.c[0], bm.N[0]: likewise, one loop nest each
}
```

For a 2x2 mesh the same program compiles to the same format with `machine mesh(2x2)`, the node indices, and
the NoC `push` actions between nodes: one format, one IR, one reader.

**WRONG vs CORRECT:**
```
WRONG    machine flat(l3 = 128, l2 = 8)              // a second kind of machine, so a second format
CORRECT  machine mesh(1x1)                           // the flat machine is the 1x1 node (A2)

WRONG    a person writes, reads or retargets csp 2   // it is assembly: one size, one machine
CORRECT  a person writes a domain-flow program (§3); the compiler or JIT emits csp 2
```

**The union of today's two forms.** Each construct either moves into the one format or into the domain-flow
program, and none is lost:

| Today | In the one format | Or in the domain-flow program |
|---|---|---|
| implicit `dma`, `bm`, `str`, `cf` (`.csp`) | `dma[0,0]`, `bm.a[0]`, `bm.b[0]`, `str[0]`, `cf[0]`, `bm.c[0]`, explicit | |
| `resident` / `release` (`.csp`); `reads n` (`.dcsp`) | `reads n` on the write that opens a residency (Q2) | holds, slots, windows |
| `acc C in fabric { ... }` | `call ... accumulate`, and `merges k` on the call that opens the result | the reduction |
| `store C via add(b) @ fabric, relu @ fabric`; `@ combiner`, `@ bm.egress` | the epilogue on the action at its place: the Combiner's call, or the BlockMover's write | the epilogue option |
| L2 staging (`l2 = N`, Move, Writeback, L2Release) | `feed` into an L2 slot with `reads n`; a Writeback is a `drain` | the stage's hold |
| Retain, Inherit | a residency held across uses (`reads n` counting every use) (Q2) | holds |
| the dataflow (`os`, `ws`, `is`) | the order of the feeds and which operand's slot is held | the time map, the fold, or the windows |
| mesh `push`, gather/scatter at the DMA, `temp` operands (`.dcsp`) | unchanged | the space map, streams |
| LU's `getrf`, `laswp`, `trsm`; formats (`mxint8`, `mxfp8`) | tile functions and epilogue ops of the one IR | the escape for the pivot |

**The Streamer.** `.dcsp` has no Streamer process: its compute tile reads L2 directly. The 1x1 node is the
flat machine (A2), whose Streamer sequences tiles from L2 into the fabric, so the one format names `str[n]`
on every node, and the mesh programs gain it in migration (step 3).

**Today's `.csp` files** are written in a structured form (loops, `resident`, `acc`, implicit processes): a
schedule for one size and one machine. They become domain-flow programs (A3), with their sizes and the
machine lifted out as parameters.

### 3.9 One IR

`CspProgram` stays as the one IR's name; `DistributedProgram` and its `Mesh*` types merge into it and retire.
The IR holds the machine's shape (P x Q), the operands, the channels, the processes (by node and role), and
each process's actions as a compact body (loops over numeric ranges, affine indices), with an expander that
gives the flat action sequence the levels execute. The printer and the reader round-trip, as both do today.

### 3.10 The execution levels on the one format

- **L-B, functional.** It sequences every data-movement action (load, push, feed, stream, drain, store) of
  every process, in an order that respects credits (a fair interleaving, as `DistributedBehavioral` does
  today), and evaluates every fabric operator and epilogue functionally, in the operands' number systems
  (the shared L0 kernels). It computes the values every other level answers to, and it writes the record
  with them. One L-B replaces today's two.
- **L-T1** times the one format on any mesh (M3b: per-node streamers, a tile-sized hop between nodes), and reports a
  makespan; it computes no values yet (#795). The 1x1 limit A4 first set was lifted.
- **L-CA** models every cycle of every resource: `DmmMachine` runs the one format on any mesh, the 1x1 node
  included. The flat path (`CspDriver` on `ConcurrentTimingExecutor`) retires, as
  `retire-concurrent-timing-executor.md` already decided.

### 3.11 One record

`.dflow` v8 is the union of v6 and v7 (A3): the program's text, its actions in L-B's order as the steps,
each residency's node, slot and bank, L2 staging, the machine's transactions on block lanes in picoseconds,
and the tile values. A 1x1 run's record is the same shape as a 4x4's. The checkers (`dflow_check.py`,
`dflow_mesh_check.py`) merge, and the domain-flow debugger has one panel: the die with its residencies,
where the flat machine is the one-node die. The RTL side writes v6 today (`dflow-v7-level2.md` Q4), so the
readers keep reading v6 until it moves (Q3).

## 4. Implementation Steps

Two tracks. The program track decides what a person writes; the format track builds the one target that
every model lowers to. The format track does not depend on the model chosen.

**The program track:**
1. **Explore** (§3.6): the six algorithms in models A, B and C, written as programs (paper, no compiler),
   with the comparison, in `docs/analysis/domain-flow-program-models/`. The model is chosen from it (Q1).
2. **Model A worked out first:** its language, and a compiler, `bind(program, problem sizes, deployment) →
   csp 2 | BindError`; P1 bound for 1x1, 2x2, 4x4 and 8x8 meshes, equal to the generator's output action for
   action; the `require` checks (live ranges per node and step, L2 capacity, one DMA engine per edge
   stream). Then the escape for LU's pivot.

**The format track:**

3. **The one format and IR.** `csp 2`: the grammar (mesh machine, explicit processes, compact bodies), the
   merged `CspProgram`, the expander, the printer and reader (round trip). Today's `.dcsp` files read as
   `csp 2` after a mechanical rewrite. Files: `csp/csp_program.hpp`, `csp/lang/`, `csp/distributed.hpp`
   (merged in).
   - **Done (#758),** built on `DistributedProgram` (B1). The header is `csp 2`, and a `dcsp 1` header is refused
     with the one change to make. A process body may loop, `for v in lo..hi { ... }` (hi excluded, nested).
     Every integer an action takes is an expression of the loop variables: +, - and *, and parentheses, its
     value a 32-bit count. The reader expands the loops into the actions every level runs; each process keeps
     its body (`BodyStmt`), so the printer writes the loops back. Every `dcsp 1` text in the repository (the
     fixtures, the getting-started programs, the tests, the binders) is now `csp 2`. The files keep their
     `.dcsp` names, and the `.dflow` v7 record its `"form": "dcsp"`, until the migration (#762).
4. **The 1x1 node is the flat machine.** Close the gaps in the one IR and the DMM node: the Streamer
   process, epilogues at their places (the Combiner, the BlockMover's write), L2 staging, formats, the LU
   tile functions. Check `kpu_dmm_1x1.json`'s node against `kpu_s1.json`'s machine, resource by resource.
   - **759a (gemm from an init):** `call gemm(a, b) init d`. The init is the gemm's last operand: a tile shaped
     as C (a bias tile, or C's own loaded value to accumulate onto), or a vector as wide as C, its bias row
     broadcast down C's rows, in C's number system.
     - L-B runs the flat machine's AccInit, then the fused gemm (the same kernels, so the same bits).
     - L-CA streams the init into the array's accumulators as gemm_sub's c, without the sign bit. A bias
       row is fed into L2 by its column (one L2 row), and the Streamer reads it once and holds it for every
       lane (`Operand::repeat`): sixteen reads of one row would meet in one bank.
     - Measured: int8 from an int32 tile or bias row, fp32 from a tile or bias row, and int8 onto C itself,
       each at L-CA bit for bit with L-B, and L-B equal to the flat machine's AccInit and gemm.
     - **The generator:** `kpu-csp-gen --distributed --algo matmul --init bias|bias-row|accumulate`.
       - The init enters each mesh column at its north edge with B and rides B's channel south, in a slot
         range of its own (one CSP per flow, D1). Each node holds every init tile it sees, so its pushes never
         wait behind its own stream.
       - From the north, C's tiles are loaded and stored by the same DMA engine, which `accumulate` needs:
         each engine has a DRAM channel of its own.
       - Measured: every init, int8 and fp32, on 1x1, 2x2 and 4x4 meshes, through `kpu-run`, every tile bit
         for bit with L-B.
       - The fp32 runs need a deck whose fabric's `mac` is fp32 (deck parity, 759c).
   - **759b (epilogues):** `... then add(b[0] at l2[0]:4), relu`, on a gemm that opens its result (the Combiner,
     once the whole result has landed: after its last merge) or on a drain (the BlockMover's write to L3).
     - Stages: add (a bias row), relu, gelu, silu, atan, mxint8, mxfp8, scale(m, shift), and scale(qm, qs) per
       channel. A stage's operands are the action's last, so the read and residency accounting covers them.
     - An operand may name its accumulator's number system, `tensor C[..] int8 acc int32`, which `scale`
       requantizes.
     - L-B applies the flat machine's kernels (BiasAdd, Activation, Requant, RequantChannels, BlockConvert): the
       same bits. The kernels' integer ReLU now covers an int32 tile too, as the Combiner applies it.
     - L-CA runs what the cycle Combiner models, ReLU on an int32 result, over a K chain as well, bit for bit.
       It refuses the rest by name: a bias, the other activations, formats, scale, an `acc` operand, a drain's
       epilogue (the BlockMover's egress vector unit), and a merge into a result whose epilogue has run.
   - **759c (deck parity, first part):**
     - The cluster declares its slot sizes: `l3_tile.slot_bytes`, `compute_tile.l2.rows_per_slot` and
       `row_bytes`. The defaults are 4096, 16 and 256, so a default deck is unchanged. The mesh node reads them;
       they were constants. Measured: a 32 x 32 fp32 tile runs on a 1x1 node of 32-row slots, as L-B.
     - `kpu_dmm_1x1_fp32.json` and `kpu_dmm_4x4_fp32.json`: the fp32 MAC, so `kpu-run` runs fp32 matmul from a
       file.
     - Still to come: a 1x1 deck matching `kpu_s1` resource by resource (its L3 of 128 slots, its fabric and
       engines), as the migration needs it.
5. **L-B on the one format**, merging the CSP interpreter and `DistributedBehavioral`.
6. **L-CA on the one format** through `DmmMachine` on every mesh, 1x1 included; the flat path retires.
   **L-T1** times the one format on any mesh (as built in M3b; A4's 1x1 limit was lifted).
7. **`.dflow` v8**, its checker, and the debugger's one panel.

**Then:**

8. **Migrate** (A3): the corpus's `.csp` files become domain-flow programs; the tests follow; each generator
   retires once its algorithm is a program that compiles to the same actions (`kpu-csp-gen` becomes the
   compiler over a program library); the `.dcsp` files become `csp 2`; the old IR, parsers, L-B and record
   writer are deleted.

### 4.1 The migration (steps 5, 6 and 8) in detail (written 2026-12-04, for review)

Everything migrates in v0.10.0 (B2). Before the old format can be deleted, these have to move to `csp 2`:

| What | Where | Count |
|---|---|---|
| Hand-written structured programs (`csp 1.x`) | `tests/program/{corpus,csp,tilecmd,dflow}/`, `examples/program/` | 17 files |
| Tests that read or build the old IR, or run its levels | `tests/program/`, `tests/cycle/` | 47 files |
| The flat generators' variants | `csp/gen/generate.hpp`: matmul (os/ws/is, `--orient`, `--stage-a`, `--init`, `--requant`), linear (`--act`, `--place`, `--format`), lu | 3 algorithms, about 12 variants |
| Library users of the old IR | `driver/csp_run.hpp` (the levels), `csp/behavioral.hpp` (its L-B), `csp/transactional.hpp` (L-T1), `timing/csp_driver.hpp` (CTE), `cycle/compute/csp_compute_program.hpp` and `cycle/memory/csp_l3_program.hpp` and `cycle/system/kpu_system.hpp` (the flat cycle-core paths, `--system`, `--compute-subsystem`, `--memory-subsystem`), `csp/tile_commands.hpp` (the RTL lowering, #397), `src/program/loadable.cpp` and `kpu_device.cpp` (`.kpuld`), `platform/virtual_platform.hpp` and the orchestrator (v0.13.0), `record/tile_flow_record.hpp` (`.dflow` v6) | 13 places |

**M1, as built after D5: the translator** (`include/sw/kpu/program/csp/translate_flat.hpp`).
- **M1a (done):** a flat program's walker action stream into `csp 2` on a 1x1 mesh. Each action goes to the
  node process that performs it. Each writer's slots are allocated from the walker's lifetimes (open to
  Release), so its credits cannot deadlock, and it needs only its peak of live residencies. That fits the 1x1
  deck's 16 L3 slots for the programs below; a flat program holding more tiles at once needs a deck with more,
  which the L-CA runner checks (the translator does not). A drain's stages become an epilogue,
  and their L3 operands are fed into L2.
  - **At L-B:** matmul (every init, both orders, int8 and fp32, requantized by one scale or per channel) and
    linear (every epilogue place and activation, a block format) compute the flat program's values bit for bit.
  - **At L-CA:** matmul runs on 1x1, every init, both orders, int8 and fp32, bit for bit with L-B.
  - **Refused by name:** L2 merges (ws, is: v0.11.0) and the vector calls (with their generators).
- **M1b:**
  - **Staging (done):** `--stage-a`'s staged A panel is one Move and a Feed per call in the walker; in `csp 2`
    it is one feed whose `reads` counts those calls. Every init, int8 and fp32, agrees at L-B and runs at L-CA
    on 1x1, bit for bit with L-B.
  - **LU (done):** the flat LU's in-place updates become new residencies of `bm.c`'s (each slot has one
    writer). getrf writes its pivot as the second result P[k], a temp int32 vector the translator declares,
    and its `reads` count the laswps. laswp, trsm_ll, trsm_ur and the trailing update (`gemm_sub`) are the
    `csp 2` calls. LU agrees at L-B bit for bit, 1 to 5 tiles a side. L-CA runs only getrf until LU's
    steps 6–7 (v0.12.0).
- **ws and is are deferred to v0.11.0** (the user, 2026-12-04). Each call computes a fresh partial, which the
  Combiner merges into C's L2 slot (C := C + P). `csp 2`'s accumulating gemm instead fuses each product onto the
  running result: fp32 rounds differently, and L-CA would time it as output-stationary. The translator refuses
  them by name. The flat generator's `--dataflow ws|is` go with the old IR (M6) and return in `csp 2` with
  dataflow selection (#395), next to the explicit Streamer (#775).

**M2, the hand-written flat programs (done):**
- **Carried:** 12 of the 18 `.csp` files. Each agrees with its flat program bit for bit at L-B. Of the 9 matmuls
  among them that fit the 1x1 deck, every one runs at L-CA bit for bit with L-B. The other three carried files fall
  short of L-CA only on the machine's side:
  - `streamed_lowest.csp`'s 32x32 tiles exceed the deck's L2 slot;
  - the linear corpus program's bias add waits on the cycle Combiner (#761);
  - `lu_64_t16.csp`'s laswp and trsms wait on LU's steps 6–7 (v0.12.0): L-CA runs only getrf (above).
- **Refused:**
  - three use retain or inherit (#773, v0.13.0);
  - `linear_64_t16_unfused_gelu.csp` is the unfused variant, which the user retired (2026-12-04). `csp 2` states
    fusion as an epilogue, so the variant and its file go with the old IR.
- **Not flat:** `ksplit4_loops.csp` is `csp 2` already, and `leaves_resident.csp` is an invalid program that tests
  the flat parser.
- `test_csp2_migration`'s M2 cases list every file, so a new flat file must be placed in one list or the other.

**M3–M6, as decided (2026-12-04/05).**

**D3 revised (the user, 2026-12-05): L-T1 stays, ported onto `csp 2`.** L-T1 moves whole tiles. That is the
first transaction view of the machine, at a complexity a person can check: anyone can work out roughly how many
clocks a tile move takes. With it, the tile-flow view shows whether a schedule's and an allocation's broad
strokes are right. Cycle displays (L-CA) are not for reasoning about a schedule. L-T2 decomposes a tile move into
its hardware transactions (unimplemented, #283), and L-CA does the cycle accounting.

On `csp 2`, every action is already a tile move on a named process, channel and slots, so L-T1 is native to it:
- one lane per process;
- each action timed by the per-tile costs of today's L-T1;
- credits taken from the channels' slots;
- a push between nodes is a tile-sized hop.

The old L-T1 is deleted in M6, once the new one carries its work.

**The debug viewer stays in lock step (the user, 2026-12-05).** The views are how the team checks a domain-flow
program and how new members learn the machine. Every PR that changes what a level produces keeps each view's
input alive on the `csp 2` path, with the run directory linking to it, and ports the view's tests in the same PR.
No view goes dark between PRs:

| View | Reads | On the `csp 2` path |
|---|---|---|
| Tile-flow | `.tflow` | written by L-T1 on `csp 2` (M3b), linked from the run directory |
| Domain-flow | `.dflow` v7 | already written (L-B and L-CA, `--run-dir`). The mesh test moves off the old v6 reference (M3d) |
| Memory-side, DRAM timing, bank, swimlanes, block | `.mflow` | written by the mesh machine run (M3c) |
| Machine, floorplan | the run API, `structure.json` | already written |
| Occupancy | `.dflow` v7 (a run's `dflow/`) | ported in M3d-1, linked from the run directory |

**The user's other decisions (2026-12-04):**
- **The L0 trace is ported:** `csp 2`'s L-B records it, and `TileProgramReference` replays it, so L-B stays the
  one place a program becomes an L0 trace.
- **The memory and compute records are ported, the modes retire.** The mesh machine run writes `.mflow` and the
  counters, so the LPDDR5 invariant checks run on real programs. `--memory-subsystem`, `--compute-subsystem` and
  `--system` retire with the flat cycle-core paths.
- **`.dflow` v7 is the record.** The v6 options retire. `--step` on `csp 2`'s L-B is filed as #781 and sweeps as
  #782, both for v0.11.0.
- **CTE's L-CA goes:** `--level cycle-accurate`, `--window` and `--dflow-lca`. The mesh machine replaces it.

**The sequence:**
1. **M3a, the L0 trace from `csp 2`'s L-B (done):** `csp/distributed_l0.hpp`.
   - **How:** the trace follows the order L-B ran the actions in (`executed()`), so L-B stays the one place a
     program becomes a trace.
   - **What the ops mean:** each action becomes the ops a flat program's walker records. A push between nodes
     is the source's `L3_MOVE` and the destination's `L3_WRITEBACK`.
   - **The replay:** it now holds a tile once per L3 module and per L2. That is the flat machine's rule
     whenever there is one module, so flat traces replay as before.
   - **Shown:** each trace replays to L-B's values bit for bit, with every transaction placed. That covers:
     - P1, every init, int8 and fp32, 1x1, 2x2 and 4x4;
     - every translated generator variant, LU included;
     - the 12 carried hand-written files.
   - **Refused by name:** the calls with no L0 op (reductions, box filters, transpose, `add`), gathers and
     scatters, and the bound LU's renaming feeds.
2. **M3b, L-T1 on `csp 2`,** in three PRs:
   - **M3b-1 (done): the interpreter,** `csp/distributed_transactional.hpp`.
     - **Its costs are today's L-T1's, leg for leg, from the same device descriptor.** The Streamer stays
       implicit (D1): each call's operand streams and its result's drain out of the array are its legs. A push
       between nodes is a tile-sized hop at `noc_bytes_per_cycle`.
     - **Its schedule is one pass in L-B's executed order,** where every dependency points backwards.
     - **Shown:** each translated program on 1x1 has the same multiset of (tile, cost) per leg kind as today's
       L-T1. That covers matmul (every init, both orders, staged), linear (every epilogue place), LU and the
       corpus files. Feeds may add the translator's epilogue-operand feeds.
     - **The makespans differ in two explained ways.** Today's L-T1 pools lanes per process kind: on the 1x1
       deck, dma 1, bm 8, str 1, cf 1, all BlockMover legs in one program order.
       - **Longer on `csp 2` (matmul, linear):** every copy holds its L2 slot's credit until its call reads
         it, where today's L-T1 lets an unstaged copy hold none. So a feed waits for its slot, and the
         translator's double buffering is what bounds it. `csp 2`'s figure is the stricter one.
       - **Shorter on `csp 2` (LU):** each named mover (`bm.a`, `bm.c`, `bm.N`) issues in its own order, so
         independent feeds and writebacks overlap.
     - **On meshes:** it times P1 on 2x2 and 4x4, with every hop at the link rate.
   - **M3b-2 (done): the record, `.tflow` version 7, written by `kpu-run`, read by the tile-flow viewer.** Under
     the lock-step rule, the viewer comes in the same PR as the record (CodeRabbit on #787 held the PR to it, and
     M3b-3 folded in).
     - **The record:** version 6's tables, its ops the `csp 2` actions (`"ops": "csp2-actions"`), and its
       stations per node (`l3[n]`, `l2[n]`, `l1[n]`, `cf[n]`). A residency's L3 module and an L2 hold's compute
       tile are its node.
       - Each op names every tile it reads: its legs', a call's operands, an epilogue's operands, a permuted
         feed's pivot, and a pivot in an unnamed slot, from the slot's hold.
       - A copy held to the end (`reads 0`) is marked `copy = 3`.
     - **`kpu-run`:** a `csp 2` run times L-T1 before L-CA, prints its makespan, and writes `tflow/` in the run
       directory.
       - A program L-CA refuses still gets its tile view. The bound LU's trsm is refused until LU's steps 6–7,
         and its record is written and named in the manifest.
       - A program whose calls L-T1 can't cost yet (a reduction's `add`) says so.
       - A `tflow/` that can't be written is noted, and the run keeps its machine artifacts.
     - **`tflow_check.py` reads version 7,** its rules per station:
       - TF5 and TF6: a tile may be held on several nodes. A move into or out of a node's L3 runs while that node
         holds it, and a permuted feed's source holds what it reads.
       - TF9: a fill counts only for its own node's residency.
       - TF12: the module is the node.
       - TF13: each compute tile's L2 has its own slots, a hold names a compute tile the record has, and a held
         copy may go unfed.
       - TF8: the pyramid's per-node L2 rows.

       Its self-test has a version-7 class.
     - **The tile-flow viewer reads version 7:**
       - `csp 2`'s action kinds;
       - L2 slot rows per node (the drawing, the hover and the inspector);
       - held copies;
       - a note on the per-node stations;
       - `?bundle=` loading.

       The debug server links a run's `tflow/` to it. Its tests run on P1's and the bound LU's records.
     - **The pyramid** draws L2 per node for version 7 only; older records keep their pooled L2.
     - **`check_run_dir.py`** takes `tflow/` as an optional bundle.
3. **M3c (done): `.mflow` and the counters from the mesh machine run,** under `--run-dir`.
   - **The memory-flow record, one per DMA engine:** each engine has its own LPDDR5 channel, so each gets
     its own recorder, the one the memory-subsystem run uses. Engine 0's record is `mem.mflow`, and engine e's
     is `mem.dma<e>.mflow`, named in run.json as `mflow_dma<e>`.
     - **Its cycles are the engine's,** the memory controller's clock. Recorded in the KPU's clock, two of an
       engine's reports fell in one cycle, and one cause's waits overlapped. `mflow_check`'s M7 found it.
     - **A gather's or scatter's rows** have no `.mflow` form yet. That engine's record is refused, and the
       summary says why. The run and the other engines' records stand.
   - **The counters:** `counters.json`, every component's and link's counters. `kpu-run` checks the
     operational laws on them, as the memory, compute and system runs check theirs. A broken law fails the run,
     and run.json's result states `law_errors`.
   - **Lock step:** the debug server links each engine's record to the memory-side views (the memory-flow
     debugger, DRAM timing, bank, swimlanes, block). `check_run_dir.py` requires `counters.json` for a `dmm` run
     and takes the engine records as optional bundles. Each 2x2 matmul engine's record is checked by
     `mflow_check.py` in ctest.
4. **M3d, `kpu-run` routes a flat program through the translator** onto the one `csp 2` path. **Decided
   2026-12-05:**
   - **A flat program needs a mesh deck.** `kpu-run` refuses a plain deck for a flat program and names the 1x1 mesh
     deck to use. A 1x1 mesh deck sized like `kpu_s1` is added, so the moved tests keep their machine.
   - **The occupancy viewer is ported to `.dflow` v7 first,** in its own PR (M3d-1), so no view goes dark.
   - **`--timeline` and `--bubbles` are refused with their reason** and filed for v0.11.0 (#791, #792).
     `--tile-commands` is refused per D4 (#397).

   **M3d-1 (done): the occupancy viewer reads `.dflow` v7.**
   - **The record:** each L-CA event carries its step's slots (`machine_dflow`). A load's landing slot, a feed's
     source and landing, a drain's, and a call's result slot are each written as node * 2^32 + slot. A store's DMA
     names its tile and the slot its push to the engine read. Before, only `MESH` events had addresses.
   - **The viewer:** lanes on the run's blocks, picoseconds, and each node's L3 and L2 slots on their own lanes.
     With no credits in v7, a holding ends at its tile's last read out of the slot or at the slot's next landing,
     whichever is first. A read goes to the residency it consumes, the latest landing of its tile that had landed by
     the read's end (a feed's event starts while it waits, before its load lands). A tile nothing reads out again is
     held until the slot's next landing, or to the end.
     The debug server links a timed `.dflow` (a run's `dflow/`) to the viewer, and not L-B's untimed one.

   **M3d-2a (done): the routing.** `kpu-run` runs a CSP program translated onto `csp 2` (L-B, L-T1, the mesh
   machine), with `--run-dir`, `--bin-ps`, `--inputs` and `--emit-l0*`, on a mesh deck. `kpu_dmm_1x1_s1.json` is
   `kpu_s1`'s machine as a 1x1 mesh: a 128x64 array, 8 DMA engines, 128 L3 slots, its address folds. A plain deck,
   or none, is refused, with the mesh deck to use.
   - **The run's value checks.** L-B's L0 trace is replayed (`TileProgramReference`) on every run that has one,
     beside L-CA. When L-CA does not run, the replay is the only check beside L-B, until L-T1 computes values
     (#795). A program with no L0 form has no trace, and says so: the bound LU's renaming getrf, or a gather's
     rows. When such a program's L-CA does not run either, L-B is its only value level, and L-T1 times it.
   - **L-CA not run (decided 2026-12-05).** The mesh machine computes int8 gemm, fp32 getrf and some fp32 vector
     calls. A program it does not model yet (an fp32 gemm, #794; LU's laswp) reports "L-CA not run: <reason>"
     and passes on L-B and the replay. run.json states it (`lca_not_run`), and `check_run_dir.py` takes the
     summary alone. This applies to `csp 2` programs too: the bound LU's run exits 0.
   - **A translator bug it found:** an L3 slot received one tile twice (LU rewrites A[2,3] in place into the slot it
     had just freed), so a reader by name could take either copy, and D4 refused it at the machine. An L3 slot now
     never receives one tile twice. M2 had checked values at L-B alone.
   - **The tests that moved:** the plain runs (matmul, the linear with `--inputs`, LU, per-channel requant) run on
     the new deck. Retain and inherit are refused with #773, and the weight-stationary requant with #395. New
     tests cover an int8 matmul at every level, with its run directory checked; the deck refusals; an emitted
     trace run as an L0 program; and the LU's run directory without L-CA.
   - **Re-cut from the first split:** the options only the flat machine's levels serve (its run modes, `--level`,
     the v6 records, `--step`, `--timeline`, `--bubbles`, `--tile-commands`, sweeps) keep the old path in M3d-2a,
     so their checker and viewer tests keep their inputs.

   **M3d-2b-1 (done): the version-6 readers read checked-in records (decided 2026-12-06).** `kpu-run`'s flat path
   is kpu-sim's only producer of version-6 `.dflow` and `.tflow`. Its readers stay: the RTL writes version-6
   `.dflow`, and a reader's version-6 support retires on purpose. So 26 records it wrote at `b1d804b3` are checked in
   as `tests/fixtures/v6/records.tar.gz`, 3.4 MB; as files they would be 250 MB, mostly `.tflow` LOD pyramids. The
   ctest `v6_fixtures_extract` unpacks them, and about 40 reader tests read them there:
   - `dflow_check` and `dflow_diff`;
   - `tflow_check` v4–v6;
   - the domain-flow, occupancy and tile-flow viewers;
   - the debug server's v6 link.

   Every one of those tests passes with the producers' outputs removed.

   **M3d-2b-2 (done): the old flat path retired whole.** `kpu-run`'s flat path (`run_csp_program`, its sweep, and the
   memory, compute and system run modes) is deleted, and every one of its options is refused with where its job went:
   `--step` (#781), sweeps (#782, done: `kpu-run` with several `--deploy`), `--timeline` (#791), `--bubbles` (#792), `--tile-commands` (#397); the run modes
   because the mesh machine's run directory carries their records (M3c); `--level`, `--window` and the v6 records
   because a run runs every level and `--run-dir` writes version 7.
   - **Tests:** about 100 go with the path. The run-directory failure tests (a summary or a manifest that cannot be
     written) and `check_run_dir`'s self-test move to the `csp 2` path. The checker keeps the `dmm` kind alone.
     `mflow_check`'s M8 run-directory self-test goes until a machine run states each engine's counts (#799). The
     converter's self-test reads its decks with `kpu-floorplan`, since `kpu-run` runs mesh decks.
   - **Docs:** ONBOARDING (steps 4–6), the debuggers how-to, the debugging guides, the viewers' and tools' READMEs,
     CLAUDE.md and the architecture guide's §4 teach the `csp 2` path.

5. **M4, the library users. Decided 2026-12-06: the virtual platform moves to `csp 2` now, and the host waits for
   v0.13.0.**
   - **M4-1 (done): the host waits.** The loadable library (`.kpuld`), whose operators carried flat CSP programs, and
     the host orchestration built on it are removed, along with their tests: `KpuDevice`, the orchestrator, the
     call ABI and MMIO, and reservation. They come back on `csp 2` with v0.13.0's host orchestration (#773, #774). The
     schema and the golden `.kpuld` files stay. The tile-command lowering is deleted (D4, #397); its reference
     executor, `tools/trace/tile_cmds_run.py`, stays for #397. FlatBuffers, which built only the loadable, leaves the
     build.
   - **M4-2 (done): the virtual platform runs `csp 2`.** `load_mesh` takes a `csp 2` program, or a flat one it
     translates. `run_mesh` runs it at L-B (its values), L-T1 (its makespan) or the mesh machine (its agreement
     with L-B, or why it did not run). `mesh_reference` is the oracle: L-B, its trace, and the replay. The corpus
     test, `examples/program` and the platform tests use it, and the corpus programs reproduce their recorded
     results through it. The flat API (`load_csp`, `run_csp`, `csp_reference`) stays for the tests of the flat
     machinery until M5 moves or deletes them, and M6 deletes it. `examples/program`'s `--placement` (the walker's
     slots, executed) went with the walker: in `csp 2`, a program's slots are its own.
6. **M5, the remaining tests,** rewritten on `csp 2` or deleted where they test only the old machinery. **Decided
   2026-12-06:**
   - **The old format (`csp 1.x`) retires.** The translator runs the old walker, so M6 cannot delete one without the
     other. There are 17 checked-in `csp 1.x` files:
     - **12 are translated** once and checked in as `csp 2` (M5-3): M2's carried set, the corpus's four, the staged
       example, `matmul_6x4x8_t2x2x4`, `matmul_7x5x6_t3x2x4`, `matmul_int8_16_t4_bias_row`, `streamed_lowest`
       and the three tile-command programs.
     - **5 are deleted** with the flat parser in M6: the three retain/inherit programs (#773), the unfused linear
       (retired), and `leaves_resident`, which tests the flat parser's own error.

     `ksplit4_loops.csp` is `csp 2` already and stays. `kpu-csp-gen` emits `csp 2` by default, and `kpu-run`
     refuses `csp 1.x` with the reason. M6 then deletes the parser, the walker and the translator with the rest.
   - **The generators (decided 2026-12-06).** `kpu-csp-gen` made LU, the linear, requantization, block formats, a
     staged A and the row order only as flat text the translator converted. Before the rewrites, the matmul family
     is ported to the native `csp 2` gemm generator. LU becomes checked-in `csp 2` files at the corpus sizes, and a
     native LU generator waits for v0.11.0.
   - **Tests of features `csp 2` cannot express yet are deleted:** ws/is (#395), retain/inherit (#773), an L2
     accumulator's init, and an init from a staged copy. Their properties go into the issues, so they are rewritten
     when the feature lands.

   **M5-1 (done): the tests of the old machinery alone are deleted,** 20 files:
   - the flat cycle-core rungs: `test_cycle_csp_l3`, the memory, compute and system subsystems, and the L3 demo;
   - CTE's driver and its linear;
   - the flat language, program, generator, driver and structure tests;
   - the placement passes at every level;
   - the bubble report and the v6 timed record;
   - retain/inherit (#773, with its properties).

   Their `csp 2` counterparts are in the run, machine-dflow, L0, L-T1 and migration tests. Not carried, and noted
   here: the deck's DRAM write batching on the mesh machine (the memory subsystem's case), LU through every path of
   the flat generator, and the flat validator's symbolic pass over a 1M² program.
   **M5-2a (done): the native gemm generator's epilogue.**
   - **Options:** a bias row, a requantization by one scale or per channel (C declared `int8 acc int32`), an
     activation and a block format, on the Combiner (the gemm's whole result) or on the BlockMover's drain into L3.
     A requantized result is scaled on the Combiner, so its epilogue runs there only: `bm.egress` with a
     requantization is refused.
   - **Data movement:** each column vector (`b`, `qm`, `qs`) streams in with B at row 0 and is pushed south. bm.x
     feeds it once per chain, in two rounds of L2 slots.
   - **The CLI:** `kpu-csp-gen --distributed` takes `--algo linear`, `--requant`, `--requant-channels`, `--act`,
     `--format` and `--place`.
   - **Inputs:** `distributed_inputs` keeps a per-channel scale's multipliers and shifts in their domains, as the
     flat `csp_inputs` did.
   - **The test** checks C against an independent reference: a plain whole-matrix gemm, then each stage's scalar
     function.

   **M5-2b (done): a node's block in sub-blocks.**
   - **The sub-blocks:** each sub-block's accumulators are live in L2 together, and its chains run k by k. It drains
     before the next opens.
   - **Their size:** given (`sub_rows x sub_cols`, dividing the block), or by default the largest that fits the
     L2. A block that fits is one sub-block, as before, so existing programs are unchanged.
   - **Their order:** a row of sub-blocks after another, or a column (`order`).
   - **Staged A:** `stage_a` feeds A's panel of a sub-block row into L2 once, for every sub-block of the row.
   - **The L3:** when sub-blocks reuse A's and B's tiles, every tile of the node's panels is held in L3 and fed
     once per sub-block that reads it. The init, the epilogue's vectors and C's pushes north follow the chains'
     order.
   - **The CLI:** `kpu-csp-gen --distributed` takes `--sub RxC`, `--orient row|col` and `--stage-a`.
   - **The mesh machine** runs sub-blocked programs, and its values match L-B's. **M5-2c (done): the value files.** The flat requantization, block-format, linear,
   accumulator-init, dataflow and typed-values tests are deleted.
   - **Now on `csp 2`:**
     - the values: `test_csp_gen_distributed_epilogue`, M5-2a;
     - the L0 trace: `test_csp2_epilogue_trace`. It checks REQUANT with C's accumulator, REQUANT_CHANNELS,
       BIAS_ADD, ACTIVATION and BLOCK_CONVERT at their opsets. Each trace serializes, reads back, and replays
       word for word, and the bad shifts, activations and formats are refused by name.
   - **New:** the checker's D2 refuses an epilogue stage on a unit the deck declares without it, the flat
     language's placement check. An undeclared unit is not checked.
   - **Gathered** into `test_numeric_kernels`: the cases below the program format (the number systems, the MAC's
     wrap, requantization, block conversion, the activations, the deck's vector units).
   - **The deferred properties:** ws/is go to #395, the L-CA tile contexts to #794, and an L2 accumulator's init
     and a staged init to #808.

   **M5-2d (done): L-T1's timing files, and L2 double buffering.**
   - **The generator** takes `l2_buffers` (1 or 2; the flat `--l2-buffers`), and `kpu-csp-gen --distributed`
     takes `--l2-buffers`. With two, a sub-block's A, B and accumulator slots come in two rounds, alternating by
     the node's step.
   - **The test:** `test_csp2_pipeline` ports the flat fabric-pipeline, double-buffering and L2-staging
     properties to L-T1 on csp 2:
     - a chain fills and drains once;
     - with two buffers the next chain follows right behind, and with one it waits for the result slot;
     - a short chain queues on the top link;
     - a C tile smaller or larger than the array, or no declared array;
     - an L2 slot holds one residency at a time, a staged copy serving its row's calls.
   - **On the mesh machine,** two buffers compute the same C as one, and run faster (`test_cycle_run_distributed`).
   - **Retired:** the flat L-T1's leg-for-leg comparison in `test_csp2_lt1`.
   - **Not carried:**
     - the flat language's late store, and a store between chains: csp 2 states every process's order itself;
     - "the pipeline changes timing, never values": L-T1 computes no values yet (#795);
     - an in-place gemm's preload;
     - a third short chain queueing behind two: csp 2 holds a result's L2 slot from its chain's first call, so
       two buffers hold two results.

   **M5-2e (done): the L-CA files.**
   - **Retired:**
     - the flat L-CA rate, banked-L2 and bank-rows tests;
     - the flat compute-subsystem test;
     - `test_slot_pool`'s tag-CAM and CTE cases (its SlotPool cases stay: the mesh machine's L2 keeps its slots in
       one).
   - **Now on the mesh machine,** in `test_cycle_mesh_l2`: the L2's banks time its transfers and never change a
     value, and an L2 too narrow for the Streamer's read delay breaks the hardware's timing, which the run reports.
   - **Moved:** the deck's bank-count validation, to `test_deployment_spec`.
   - **Carried by issues:** per-PE clocks by cause, the array heatmap, L2 bank occupancy and the north FIFOs go to
     #811. The bank-rows record's properties are for the occupancy view (#390).
   - **Not carried:** "each deck rate moves L-CA's makespan", a CTE configuration property. The mesh machine takes
     its timing from structure: the DRAM model, 64-byte beats, banks, queues, and the BlockMover's bus
     (`cluster.l3_tile.block_movers.bytes_per_cycle`, in whole beats dividing the L2's row). The DMA's, the
     Streamer's and the NoC link's `bytes_per_cycle` are L-T1's alone (CodeRabbit on #812). The one-node gemm is
     compute-bound.
   - **Found:** the P6 add generator deadlocks at L-B with more than one tile per node, instead of refusing.

   **M5-2f (done): the record files.**
   - **The `.mflow` recorder's run cases** are on the mesh machine's runs:
     - a one-tile run's rows;
     - the DMA engine's waits as intervals that add up to its counts;
     - recording changes nothing (I2);
     - each engine's record against the engine's own counts (I3), on one node and on a 2x2 mesh;
     - a v3 bundle read as v3.

     The bundles `mflow_check.py`, the memflow viewer and the DRAM views read now come from the mesh machine. Fills
     were the flat memory subsystem's stand-in for C, so the viewer's `--expect-fills` retired with it. The
     recorder's own unit cases are unchanged.
   - **The tile-flow record:** version 7 (L-T1 on csp 2) round-trips byte for byte, and the hostile-bundle cases
     run on it. The older versions are read from the checked-in v6 record.
   - **The level-of-detail pyramid** runs on a version-7 record. Its foreign slots go on each node's L3.
   - **The domain-flow record:** the v6 reader's hardening runs on the checked-in v6 record. The flat L-B's
     writer cases retired.
   - **Retired:** the virtual platform's `load_csp`/`run_csp` case, and the stepper test (#781: stepping a csp 2
     program).
   - **Not carried:** `kpu_soc_2x2`'s run at every level. The deck is flat (topology single) and csp 2 runs on a
     mesh. The RTL's int8 rung runs on the mesh machine.

   **M5-3a (done): the flat files, translated once.** `tests/program/csp2/` holds the 12 carried flat files and LU
   at the L0 fixtures' sizes (6/2, 32/16, 64/32; 64/16 is the corpus's), each translated by `translate_flat` and
   opening with a comment naming its original. `test_csp2_files` checks each one:
   - it reads, prints back, passes D0-D4 on the s1 deck, and its L0 trace replays;
   - while the originals exist, it is exactly their translation, with the same values word for word.

   Also, each directory whose tests read the v6 records unpacks its own copy under a fixture of its own (`tests/`,
   `tools/kpu-run`, `tools/debug-server`), so a ctest run in that directory includes its setup (CodeRabbit on
   #814).

   **M5-2g (done): the L0 fixtures.**
   - **`trace_fixtures.hpp`** makes its traces from csp 2: a matmul is the native gemm generator's, and an LU or a
     rectangular-tile program is a checked-in file. LU was added at 4/2, 4/4, 6/4 and 48/16. Its seven tests and
     the virtual platform's L0-handle cases run on them.
   - **csp 2's L0 trace gains the walker's FEED and DRAIN.** A FEED for each operand a gemm streams into the array
     (A West, B North, an init South), and a DRAIN for its result. Each op is labelled `line N` from its action.
     The characterization, the dependency analysis and the L0 summaries read these. M3a's trace had left them
     out, though its header promised the walker's ops.
   - **`distributed_inputs`** makes a factored operand (LU's A) strictly diagonally dominant, as the flat
     `csp_inputs` did.
   - **The L0 corpus** is regenerated from the cases' csp 2 forms on the inputs it records. Its answers are
     unchanged. LU names its int32 pivot operand, so its input needs a 1.3.0 reader.
   - **Retired:** `test_csp_spec_oracle` (CTE); its values oracle holds on the mesh machine.
   - **Folded in from #815:** the docs name `build/tests/v6_fixtures`.

   **M5-3b-1 (done): `kpu-run` reads csp 2 only.**
   - **A flat (`csp 1.x`) program is refused by name,** pointing at `tests/program/csp2/` and `kpu-csp-gen
     --distributed`.
   - **csp 2 programs take `--inputs` and `--emit-l0*`,** the flat path's options. `kpu-run` now writes the L0
     corpus byte for byte from the csp 2 programs and the recorded inputs, and the corpus README gives the commands.
   - **Every program** is checked for a mesh deck, and its retired options are refused with where their job went.
   - **`kpu-run`'s 227 tests run csp 2 programs.**
     - The requantized linears are written by `kpu-csp-gen --distributed`. The flat `ws` refusal moves to
       `kpu-csp-gen` (M5-3b-2).
     - The retain/inherit and invalid-flat-program tests become one "`csp 1.x` is refused" test.
   - **Also on csp 2:** `test_csp_corpus`, the `run_levels` example, and `test_cycle_run_distributed`'s
     generated and checked-in matmuls (the native generator at every init, order and staging).
   - **The includes:** `kpu-run` no longer includes the flat stack's headers.

   **M5-3b-2 (done): `kpu-csp-gen` writes csp 2 only.**
   - **Every program is csp 2,** bound to the `--target` deck's mesh. `--target` is required, and `--distributed`
     is accepted and no longer needed.
   - **The flat format's options are refused by name:** `--l3`, `--dataflow ws|is` (#395), `--place unfused`, and
     `--algo lu` (its csp 2 programs are checked in; a native LU generator is v0.11.0).
   - **The flat generator** (`gen/generate.hpp`) is no longer called by any tool, only by the translator's tests,
     which M6 deletes with it.
   - **Also:** the usage text, the tool's README, the domain-flow README and ONBOARDING describe csp 2. And, folded
     in from #817: ONBOARDING's reading checklist names csp 2's constructs, and `run_levels`' exit-code text says
     that L-CA "not run" passes.

   M5 is complete: no tool, example or test reads a flat file or writes flat text, except the translator's own
   tests, which go with the translator.
   **M5-3:** the format change.
7. **M6, the deletion:** the old IR, parser, walker, placer, L-B, L-T1, CTE's CSP driver, the flat cycle-core
   paths, and the v6 writer.

   **CTE itself stays.** Its engine (`concurrent_timing_executor.hpp`, its processes, credit pools and tag CAM)
   still runs the schedule and graph runners and `kpu-memsim`; retiring it is R5/R6 of
   `docs/plans/retire-concurrent-timing-executor.md` (v0.11.0). M6 deletes only its CSP driver
   (`timing/csp_driver.hpp`, `csp_records.hpp`). `models/dataflow/` is not part of the flat stack (#266).

   **The order** (each PR builds and passes alone):
   - **M6-1:** the tests off the flat stack;
   - **M6-2:** what csp 2 keeps of flat headers, moved out (the lexer, L-B's tile helpers, `VeOp`, the compute
     rig);
   - **M6-3:** the v6 writers and the virtual platform's flat API;
   - **M6-4:** the flat headers;
   - **M6-5:** the flat `.csp` files.

   **M6-1 (done): no test uses the flat generator, the translator or the flat driver.**
   - **Ported** onto csp 2 sources (each tested a csp 2 property through a flat source):
     - `test_csp2_l0_trace`: the flat generator's variants become the native gemm's (every init, sub-blocks in
       either order, A staged; the epilogues are `test_csp2_epilogue_trace`'s), and the carried flat files
       become every checked-in csp 2 file;
     - `test_csp2_lt1`: getrf's pivot, laswp's and an epilogue's operands on `tests/program/csp2`'s LU and
       linear;
     - `test_csp2_files`: inputs from `distributed_inputs`, which keeps the domains.
   - **Deleted:** `test_csp2_migration` (the translator's), and `test_csp2_files`' flat-equality case.
   - **Stale includes** dropped from `test_cycle_run_distributed` and `test_virtual_platform`.
   - **A generator bug the port found:** a bias row's b[j] was fed into both init slots when consecutive chains
     opened from it (down a column of chains), two live copies in one L2, which L0 refuses. Consecutive chains
     now share the copy, fed once and read once by each, and its L3 copy's reads count the feeds.
   - **Folded in from #818 (CodeRabbit, Minor):** an LU cell of the characterize sweep is refused when its program
     does not fit the cell's L3; the unbounded-L3 test matches its cell's row; `kpu-csp-gen`'s header example fits
     the s1 deck; its README's opening lists csp 2's operators and dataflow. `dflow_rtl_sample.py --program-out`
     is documented as the one flat text kpu-sim still writes: a v6 record's own program (its test no longer
     writes it).

   **M6-2 (done): what csp 2 keeps of the flat headers is in headers of its own.** No behavior changes.
   - `csp/lang/lex.hpp`: the lexer and `SyntaxError`, out of `lang/parse.hpp`; csp 2's reader includes it, not the
     flat parser.
   - `csp/tile_values.hpp`: `extract_tile`, `insert_tile` and `BehavioralError`, out of the flat L-B; csp 2's
     L-B, its record, the mesh machine and four tests call them as free functions.
   - `csp/vocabulary.hpp`: the process kinds, `Chan`, `Place` and `VeOp`, out of the flat IR (`csp_program.hpp`);
     the deployment spec, csp 2's IR and its L0 trace include it.
   - `cycle/compute/compute_machine.hpp`: `ComputeOptions`, `build_compute` and `ComputeMachine`, out of the flat
     compute subsystem; the Combiner's and panel unit's rig includes it.

   After it, csp 2's reader, L-B, L-T1, checker, L0 trace and the mesh machine include no flat header. Only its
   record reaches one, through the v6 record's writer, which M6-3 trims.

   **M6-3 (done): the flat writers and the virtual platform's flat API are gone.** None had a caller after M5.
   - **The tile-flow record:** `build_csp_record` (versions 4-6 from a flat L-T1 outcome). `read_tflow` reads
     versions 3-7, the retired flat records (4-6) among them, and csp 2 runs write version 7 (`build_csp2_record`).
   - **The domain-flow record:** the version-6 writer (`DomainFlowRecorder`, `write_dflow`, `attach_lt1`,
     `ValueSelection`). `read_dflow` stays, for the checked-in version-6 records; csp 2 runs write the mesh record
     (`dflow_mesh.hpp`).
   - **`record/timed_record.hpp`,** which nothing included.
   - **The virtual platform:** `CspProgramHandle`, `load_csp`, `run_csp`, `csp_reference`, `csp_supported`,
     `CspCursor` and its `step_begin`, and `load_mesh` of a flat program. Its csp 2 API (`load_mesh`, `run_mesh`,
     `mesh_reference`, the cursors) is unchanged.

   After it, no header or source outside the flat stack includes a flat header, directly or through another
   (checked with `g++ -M` on the virtual platform, the records, the memory-side harness and the machine run).
   Folded in from #820 (CodeRabbit, Minor): `lex.hpp` includes `<utility>` for its `std::move`.

   **M6-4 (done): the flat headers are deleted,** 24 of them, about 11,000 lines:
   - the language: `lang/{parse, compile, context, format, place, print, validate, walk}.hpp`;
   - the IR and its levels: `csp_program.hpp`, `behavioral.hpp` (L-B), `transactional.hpp` (L-T1), `bubbles.hpp`,
     `translate_flat.hpp`, and the flat generator, `gen/generate.hpp`;
   - the driver: `driver/{csp_run, csp_step, csp_timeline}.hpp`;
   - CTE's CSP driver: `timing/{csp_driver, csp_records}.hpp`;
   - the flat cycle paths: `cycle/memory/{csp_l3_program, memory_subsystem}.hpp`,
     `cycle/compute/{csp_compute_program, compute_subsystem}.hpp`, `cycle/system/kpu_system.hpp`.

   csp 2's reader refuses a `csp 1.x` header as "the flat format, retired". Comments that named the deleted
   headers, ONBOARDING's map of the code and the project CLAUDE.md's reference list now name csp 2's.
   **Folded in from #821 (CodeRabbit, Minor):** the simulator's architecture guide
   (`docs/02-simulation/simulator-architecture.md`) is rewritten for csp 2: the pipeline, reading and checking, the
   platform's csp 2 API, L-B and its L0 trace, L-T1, the mesh machine, and the records a run directory holds.

   **M6-5 (done): the flat programs are deleted,** the 17 `csp 1.1` files: `examples/program/matmul_48_stage_a.csp`,
   the corpus's four, `tests/program/csp/`'s eight, `tests/program/dflow/streamed_lowest.csp` and
   `tests/program/tilecmd/`'s three. The carried ones are `tests/program/csp2/`, and git history holds the originals.
   - `kpu_run_refuses_csp1` reads a stub that is only a `csp 1.1` header (`tools/kpu-run/testdata/csp1_header.csp`).
   - `tests/program/tilecmd/matmul_int8_8_t4.json`, the RTL tile-command golden, stays for #397, which brings the
     lowering back on csp 2.
   - The getting-started guide describes one format; the csp 2 files' README, the corpus README and the v6
     fixtures' provenance say where the programs went.

   **The one-format migration is complete:** one program format (`csp 2`), one IR, one L-B, one L-T1 and one L-CA
   (the mesh machine). CTE's engine retires on its own plan (v0.11.0).

   **Folded in from #822 (CodeRabbit, Minor):** the architecture guide says L-B waits on a slot not yet filled or
   still held (credit-based execution), and fails only on a deadlock or a slot left expecting reads; ONBOARDING's
   stack diagram shows the csp 2 pipeline and its records.

**The PR sequence as first proposed** (each its own PR, each kept green), kept for its inventory:
1. **M1, the generators.** Each flat algorithm emits `csp 2` on a 1x1 mesh, as P1 already does for matmul:
   - matmul's `--stage-a` (L2 staging as feeds with `reads`), `--orient row`, and ws and is (the order of the
     feeds and which slot is held);
   - linear (epilogues at the Combiner or the BlockMover's write);
   - lu (the binder's form, ported from `bind_lu.py`).

   **The proof for each:** the new program's L-B values equal the old program's L-B values, tile for tile, run
   side by side while both L-Bs exist. That comparison is the migration's oracle, and it needs both formats
   alive, so it comes before any deletion.
2. **M2, the 17 hand-written files,** converted to `csp 2`, each with the same side-by-side L-B check. The
   files that use `retain` and `inherit` (`matmul_relu_retain_32_t16.csp`, `bias_inherit_32_t16.csp`) wait
   for decision D2 below.
3. **M3, the levels on `csp 2`** (#760, #761):
   - `kpu-run`'s one path reads `csp 2`, at L-B (`DistributedBehavioral`), L-T1 (any mesh) and L-CA
     (`DmmMachine`);
   - the old `--level` path, the flat cycle-core paths and CTE's driver are no longer reached.
4. **M4, the library users:** the loadable, the device, the virtual platform and the orchestrator, the
   tile-command lowering, and the records, each moved to the `csp 2` IR or retired (D3, D4).
5. **M5, the 47 tests:** rewritten on `csp 2`, or deleted where they test only the old machinery (its walker,
   its placement pass, CTE).
6. **M6, the deletion:** the old IR, its parser, validator, walker and placer, its L-B, L-T1's old reader,
   CTE's CSP driver, the flat cycle-core paths, and the v6 writer.

**Decided (2026-12-04), the user's answers to D1–D5 below:**

| | Decision | Its effect on the sequence |
|---|---|---|
| D1 | The Streamer stays implicit: a call's operands are its Streamer's reads | No `str[t]` process now. It arrives with dataflow selection (#395, v0.11.0; #775), when there is a Streamer schedule to state |
| D2 | `retain` and `inherit` are deferred | Filed for v0.13.0 (host orchestration, #773). Their two files and their tests leave v0.10.0 |
| D3 | L-T1 retires. **Revised 2026-12-05: L-T1 stays, ported onto `csp 2`** (below) | M3b ports it; the old `transactional.hpp` is deleted in M6 |
| D4 | The RTL lowering (#397) and `.kpuld`'s CSP path move out of v0.10.0 | #397 is in v0.11.0 already; the loadable's CSP path is filed for v0.13.0 (#774). Their code on the old IR is deleted in M6 |
| D5 | Migrate by translating the old walker's action stream into `csp 2` on a 1x1 mesh | M1 is the translator. M2 runs it over every generator variant and hand-written file, each checked by the side-by-side oracle (#771) |

The questions as posed, with the recommendations the decisions followed:
- **D1, the Streamer process.** The plan names `str[t]` on every node (§3.8), but not its actions. Options:
  - (a) explicit `stream` actions, one a Streamer command (the reads of a call's operands);
  - (b) no process: a call's operands are its Streamer's reads, as today.

  (b) keeps the format smaller, and the cycle core already derives the commands. Recommendation: (b), with
  the Streamer named only in the machine.
- **D2, retain and inherit.** Both are a residency that crosses a program boundary.
  - The proposal: `load ... from previous` opens a residency without a DMA read (inherit), and `reads 0`
    on the last write marks it retained.
  - The format needs a program-to-program contract. The other option is to drop them until v0.13.0's host
    orchestration, which is where they are used.
  - Recommendation: drop now, file them for v0.13.0.
- **D3, L-T1.** It reads only the old IR (`transactional.hpp`). Options:
  - (a) port it to `csp 2` on 1x1, as A4 says;
  - (b) retire it in v0.10.0, now that L-CA is the cycle core.

  (a) is a real port. Recommendation: (a) only if L-T1 is still wanted before v0.11.0's L-T2; else (b).
- **D4, the RTL lowering (#397) and `.kpuld`.** Both are built on the old IR. Options:
  - (a) port them now;
  - (b) move #397 and the loadable's CSP path to v0.11.0 and v0.13.0 with their users, deleting them
    from v0.10.0's code.

  Recommendation: (b): no v0.10.0 exit criterion needs them.

- **D5, how M1 and M2 migrate.** Two routes:
  - (a) a `csp 2` generator for each flat variant (stage-a, row orientation, ws, is, linear's places), and the
    17 files converted by hand;
  - (b) a translator from the old walker's action stream to `csp 2` on a 1x1 mesh. The walker already
    expands any flat program into explicit Loads, Moves, Calls, Drains, Writebacks and Stores, with its L3
    and L2 slots placed. The translator groups those actions by resource process and counts each residency's
    reads.

  (b) migrates every generator variant and every hand-written file the same way, each checked by the
  side-by-side oracle (#771: the flat matmul and P1 on 1x1 already agree bit for bit). Hand-written `csp 2`
  generators then come later, where a better schedule than the walker's is wanted. Recommendation: (b).

The migration is several weeks of PRs at the current review cadence (one CodeRabbit review an hour, about
two review rounds a PR). M1 and M2 can start once D5 is decided; M3 to M6 depend on D1–D4.

## 5. Verification

- **The exploration:** every algorithm of §3.6 written in each model, with no matrix size or machine value
  in any program; the comparison table filled from the programs.
- **Round trip:** every `csp 2` program prints and reads back to the same IR; every `.dcsp` file, rewritten,
  reads as the same program it was.
- **Values (L-B):** for every corpus program and P1–P9, the one L-B's values equal today's L-B's, bit for
  bit (the same computation, repeated); a flat program compiled for `mesh(1x1)` equals its `.csp` run.
- **L-CA:** every program runs on `DmmMachine` with every tile checked against L-B; a 1x1 run's timing is
  compared with today's flat L-CA, and every difference is explained (they are different simulators of the
  same node).
- **L-T1:** any mesh, timed at the tile-move costs (M3b lifted A4's 1x1 limit).
- **The record:** v8 bundles pass the merged checker; a v6 bundle still reads (Q3).
- **The compiler:** for P1 on 1x1, 2x2, 4x4 and 8x8, the compiled program equals the generator's, action for
  action, and every level gives the same values; a binding past S or L2 is refused with the constraint
  named.

## 6. Key Invariants

- **A domain-flow program names no matrix size and no machine value.** Program and hardware parameters
  stay parameters until the compiler or JIT binds them.
- **One bound format, one IR, one L-B, one record version written.** No `machine flat`: the flat machine is
  `mesh(1x1)`.
- **Every resource's process is explicit** in a CSP program, and it has no free parameters: its loops have
  numeric bounds and affine indices.
- **Binding is a pure function** of (program, problem sizes, deployment): a CSP program every level runs,
  or the constraint it violates.
- **L-B sequences every data movement and evaluates every fabric operator; L-CA models every cycle of every
  resource.** Values answer to L-B, timing to L-CA.
- **Every residency comes from a stated hold, window, slot or `reads n`**, and is placed once; no level
  allocates.

## 7. Decisions and Questions

**Decided (2026-12-01):**

| # | Decision |
|---|---|
| — | One bound CSP format; the flat machine is not a second format. Model A is worked out first; the three models are compared by their programs (§3.6) |
| A1 | The one CSP format is compact: loops with numeric bounds, not fully unrolled |
| A2 | The flat machine is a 1x1 DMM node |
| A3 | Today's `.csp` files become domain-flow programs; the corpus and the tests migrate; `.dflow` v6 and v7 merge |
| D1–D5 | The study's design questions (`docs/analysis/domain-flow-program-models/` §4.7): Model A's schedule in MPI's vocabulary (grid, groups, distributions, collectives, algebraic holds); a distribution is a language object; the compiler or runtime picks collective topology; a virtual grid larger than the mesh is allowed; look-ahead and replication are schedule parameters bounded by the slots per node |
| A4 | L-T1 stays limited to 1x1 until it is extended. L-B is functional: every data movement sequenced, every fabric operator evaluated. L-CA models every cycle of every resource |

**Decided (2026-12-03), when the format track became v0.10.0's critical path (epic #763):**

| # | Decision |
|---|---|
| B1 | The one format is built on `DistributedProgram`, which already has explicit processes on a mesh and runs at L-CA on `DmmMachine`; it takes the name `CspProgram` when the old IR retires (§3.9) |
| B2 | Everything migrates in v0.10.0 (step 8): every generator, the corpus and the fixtures; the old IR, parsers, L-B and v6 writer are deleted |
| B3 | The one record is `.dflow` v7 for now; v8 (step 7) is later. This amends A3's merge of v6 and v7 |
| B4 | v0.10.0's exit criterion is matmul end to end in the one format. The format track (steps 3–6 and 8: #758–#762) is in v0.10.0; the program track (the Model A compiler, step 2) and v8 come after |

**Open:**

| # | Question | Recommendation |
|---|---|---|
| Q1 | Which program model, after the exploration (§3.6)? | decide from the programs; the expectation is A, with C's tokens as the escape and B as a front end |
| Q2 | The residency model of the one format: `reads n` (the n-th read frees the slot, `.dcsp`'s) or explicit Release / Retain / Inherit (`.csp`'s) | `reads n`, with `reads 0` for held: it is credit-native, and Retain / Inherit become a count over every use |
| Q3 | The RTL side writes `.dflow` v6: read v6 until it writes v8, or agree v8 with it first? | keep reading v6 until the RTL side writes v8, and tell its maintainers now |
| Q4 | Does the binder choose schedule parameters (T, the fold, the order) or only check the writer's? | check first; a search over them later, as a tool over the compiler |
| Q5 | Compile ahead of time, JIT at launch, or both? | both from one compiler: ahead of time for the tests and the corpus, at launch when the sizes are known only then |
| Q6 | The domain-flow program's file extension, now that `.csp` is the bound format | `.dfp` |
