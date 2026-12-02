# The Domain-Flow Program, Parametric in the Algorithm and the Machine

**Date:** 2026-12-01
**Status:** Design (three candidate program models, §3; a recommendation, §3.5; decisions to make, §7).
Step 1 (the terms) done, §4.
**Related:**
- ADR 0002 (CSP interpretations; the execution levels), ADR 0004 (the CSP program is a written language).
- `docs/plans/csp-language.md` (§3.1 the principles, §3.5 the structured mesh form, designed and not built).
- `docs/plans/distributed-csp-programs.md` (the mesh programs, P1–P9) and `docs/plans/l3-placement-at-lb.md`
  (the walker gives each residency its L3 address).
- `include/sw/kpu/program/csp/gen/` (`kpu-csp-gen`: today's schedules, one C++ generator per operator and
  dataflow).

## 1. Problem Statement

### 1.1 "Program level" is the wrong word

The project calls a `.csp` program "level 1" and a `.dcsp` program "level 2", next to the execution levels
L-B, L-T1, L-T2 and L-CA. Two kinds of "level" convolute the model, and the first one does not exist:

- **A stored-program machine has no program levels.** An ISA program is one program; so is a SIMT kernel.
  The SIMT abstraction solves allocation *programmatically*: an abstract map from the algorithm onto a
  conceptual machine (threads, warps, a grid), which the hardware binds to whatever it has.
- **A domain-flow program should have no levels either.** What differ between `.csp` and `.dcsp` today
  are the machine they are written for (one flat L3 and one fabric, or a mesh of L3+CT nodes) and how much
  of the mapping is spelled out by hand (implicit processes, or explicit owners and NoC pushes). Both are
  the same thing: **a tile sequencing bound to one machine and one problem size.**

Execution levels are real and stay: one program, interpreted at four granularities (ADR 0002).

### 1.2 The sequencing is fixed when it should be computed

The domain-flow program's job is to articulate the tile sequences that get the right data into the right
L3 at the right time, so the Streamers have the right data to sequence the right tiles into the fabric.
Today that articulation is fixed:

| Where the schedule lives | What it is fixed to |
|---|---|
| A hand-written `.csp` / `.dcsp` | one machine (L3 slots, mesh shape) and one problem size; every owner, slot and hop written out |
| `kpu-csp-gen` (`csp/gen/*.hpp`) | parametric, but the parameters live in C++: one generator per (operator, dataflow), and a new algorithm or a new machine parameter is new C++ |

So the schedule is either a constant or code. Neither is a program a writer can vary, check and compare:
the domain-flow program must be **dynamic and variable** in the algorithm's parameters (shapes, tile
size) and the resource parameters (mesh P x Q, L3 slots S, L2 capacity, link and DRAM bandwidth, clock
ratios), and the bound sequencing must follow from it.

### 1.3 What any answer must keep

These are decided, and every model in §3 keeps them:

- **Push only, with credits.** A producer pushes only with a downstream credit; no request/response.
- **Everything streams from the edges.** Operands enter at the mesh edge and move one hop at a time; no
  global writes into the array.
- **Reuse is deliberate.** What stays in L3 or L2, and for how many uses, is stated in the data movement.
  Residency that falls out of an execution order is the failure of the stored-program and SIMT models.
- **L3 placement is behaviour.** The walker gives each residency its address once; no level allocates.
- **Values answer to L-B, timing to L-CA.**

## 2. Architecture

The terms this plan proposes, and where each lives:

```
   DOMAIN-FLOW PROGRAM                 what is computed + the rule that sequences it,
   (the algorithm, parametric)         in terms of problem and machine PARAMETERS
              │
              │   bind( problem sizes,  machine parameters:  P x Q, S, L2, bandwidths, clocks, T )
              ▼
   ┌───────────────────────────┐
   │ BINDER                    │       checks the capacity constraints, sizes the residencies,
   │  (per model, §3)          │       resolves owners, hops and order; the walker places L3
   └─────────────┬─────────────┘
                 │  refuses, naming the violated constraint
                 ▼
   BOUND CSP PROGRAM                   one machine instance, one problem size:
   (what .csp / .dcsp are today)       processes, channels, actions, slots  (printable, testable)
                 │
      ┌──────────┼──────────────┬──────────────┐
      ▼          ▼              ▼              ▼
     L-B        L-T1           L-T2           L-CA          EXECUTION LEVELS (unchanged)
   (values)                                  (timing)
```

| Term | Replaces | Meaning |
|---|---|---|
| domain-flow program | "the DFP" + "program level" | the algorithm and its sequencing rule, parametric |
| machine parameters | deployment constants baked into a program | P x Q, S, L2, bandwidths, clock ratios, tile size |
| binding | hand-writing a `.dcsp`; running a generator | substituting parameters, checking, emitting |
| bound CSP program | "level-1 program", "level-2 program" | the sequencing for one machine and one size |
| execution level | (unchanged) | L-B, L-T1, L-T2, L-CA |

`.csp` and `.dcsp` stay as the bound program's text: what the binder prints and the levels and tests read.

## 3. Design: three candidate program models

The models differ in **what the writer writes** and **when the binding happens**. The running example is
C = A·B on a P x Q mesh with S L3 slots per node and tile size T.

### 3.1 Model A: a parametric space-time schedule

The program is the computation plus a schedule whose terms are parameters, never constants: a tiling, a
space map (tile → node), a time map (tile → step), the streams, and the holds. It is the algorithm/schedule
split of Halide, with the schedule affine and checked.

```
dfp matmul(M, N, K) on mesh(P, Q, slots S, tile T) {
  C[i,j] += A[i,k] * B[k,j]
  tiles   i' = i / T,  j' = j / T,  k' = k / T
  space   owner(C[i',j'])  = (i' mod P, j' mod Q)          // block-cyclic over the mesh
  time    step(i',j',k')   = k' + panel(i', j')            // k outer per owner (SUMMA order)
  stream  A[i',k'] along row,  B[k',j'] along col           // in at the edge, one hop a step
  hold    A-panel(i')  while j' in owner's columns          // the stated reuse
  require live_tiles(owner, step) <= S                      // checked at binding
}
```

**Binding.** Substitute the parameters. A tile's L3 residency is its live range under `step`; the walker
places it. `require` is checked; on failure the binder names it ("node (1,2) needs 19 live tiles at step 7;
S = 17"), and the writer changes T, a hold, or the map.

**WRONG vs CORRECT:**
```
WRONG    resident A[i, k] @ slots(0..3)          // one machine's slot numbers, in the program
CORRECT  hold A-panel(i') while j' in cols(owner) // the reuse; slots follow from live ranges and S
```

| Strengths | Weaknesses |
|---|---|
| residency and reuse are computed and checked before anything runs | data-dependent control (LU's pivot) does not fit an affine time map; it needs an escape (§3.5) |
| energy (reuse per tile) reads off the schedule; design space = sweep P, Q, S, T | non-affine algorithms (sparse, irregular) need a different time map |
| matches bulk-synchronous algorithms (SUMMA, Cannon, systolic) directly | |

### 3.2 Model B: a virtual tile machine, folded by a binder

The closest analogue to SIMT. The writer targets a conceptual machine sized by the **problem**: a grid of
virtual nodes, each with a virtual L3 of named slots, each running its own sequence with explicit
residency, as a CUDA block runs its body. A binder folds the virtual grid onto the physical mesh, as a
GPU's block scheduler folds a grid onto its SMs, but before the run.

```
vgrid G(M/T, N/T)                                   // one virtual node per C tile
node (r, c) in G {
  slot a, b, acc                                    // logical L3 slots
  acc <- zero
  for k in 0..K/T {
    a <- recv A[r,k] from west                      // edge streams, forwarded east
    b <- recv B[k,c] from north
    acc += gemm(a, b)
    release a, b
  }
  push acc to south edge
}
```

**Binding.** A fold, for example (r, c) → (r mod P, c mod Q) with an order of turns. Folded virtual nodes
run one after another, or interleaved; their logical slots share one physical L3. The binder proves the
slot budget, turns duplicated fetches into one stated reuse, and turns virtual hops into NoC routes.

**WRONG vs CORRECT:**
```
WRONG    the fold re-fetches A[r,k] for every folded c   // reuse lost silently, in the binder
CORRECT  the fold's merges are printed in the bound program as holds, and counted in its report
```

| Strengths | Weaknesses |
|---|---|
| easy to write and to teach; the program scales with the problem, not the machine | the fold decides much of the reuse: a naive fold re-fetches what a better one holds, so the binder needs a cost model and fold strategies, and its choices must be visible |
| the SIMT bargain without SIMT's flaw: what stays near the compute is still written down | a large problem on a small mesh folds deep: one physical L3 holds many virtual nodes' slots |

### 3.3 Model C: a stream graph with buffer windows, run by per-node sequencers

The program is a graph: **generators** at the edges (iterators over tile coordinates, sized by the
problem), **operators** (BlockMover transforms, broadcast, reduce, the fabric), and **buffers** with a
declared reuse window ("the last w tiles of this stream, kept for r uses"). Binding places buffers in L3
and operators on nodes; at run time a sequencer per L3 tile steps its iterators and pushes when credits
allow.

```
graph matmul(M, N, K, T) {
  A  = dram_stream(A, order = row-panels(T))
  B  = dram_stream(B, order = col-panels(T))
  Ap = window(A, tiles = K/T, uses = N/T)          // a panel, held for every C column
  Bk = broadcast(B, along = col)
  C  = fabric.gemm(Ap, Bk, acc = stationary)
  drain(C, to = dram, epilogue = bias+relu @ bm_egress)
}
place  window Ap -> l3(row owner),  fabric -> owner(C)   // rules, in machine parameters
```

**Binding.** The placement rules and the windows give the L3 slots. The tile order is not fixed before the
run: it follows from credits and iterator state, inside the stated windows.

**WRONG vs CORRECT:**
```
WRONG    a buffer that keeps "whatever fits" and is looked up by tag    // a cache by another name
CORRECT  window(A, tiles = K/T, uses = N/T): its size and its uses are the program's
```

| Strengths | Weaknesses |
|---|---|
| data-dependent control is native: a pivot or a sparsity pattern is a token in a stream | performance and residency are bounded by the windows, not fixed: less is provable before the run |
| adapts at run time to bandwidth and contention, which L-CA can measure | L-B, the values authority, must fix one order of its own, and the levels must agree on values across orders |
| maps directly onto push with credits | the windows must stay explicit, or the model slides back into caching |

### 3.4 The three side by side

| | A: parametric schedule | B: virtual machine + fold | C: stream graph + sequencers |
|---|---|---|---|
| The writer states | space and time maps, holds | a per-node body on a virtual grid | streams, windows, placement rules |
| Residency decided | at binding, from live ranges | at binding, by the fold | windows at binding; order at run time |
| Data-dependent control | needs an escape | per-node control flow | native |
| Static guarantees | strongest | medium (the fold's quality) | bounds only |
| Bound output | a `.dcsp` (or `.csp` on one node) | a `.dcsp` | sequencer programs; the flat per-process lists give way |
| Closest prior art | polyhedral scheduling, Halide schedules | CUDA grids and blocks | StreamIt, Spatial, dataflow accelerators |

### 3.5 Recommendation

**Model A as the core, with Model C's stream tokens as its escape, and Model B as a front end.**

- **A** matches the project's thesis: residency is written into the program and checked before the run,
  and the energy argument (deliberate reuse) reads off the schedule.
- **C's tokens** give A what it lacks for LU: a pivot is a value streamed between steps, and the time map
  is fixed per panel, not across panels.
- **B** lowers to A: a fold is a space map plus an order. It is a friendlier way to write the same thing,
  not a fourth model.

In every model `.csp` and `.dcsp` stop being written by hand: they are what binding prints, and every
existing test keeps reading them.

## 4. Implementation Steps

Gated on the decisions in §7. A sketch for the recommendation:

1. **The terms (docs only).** Replace "level-1 / level-2 program" with "bound CSP program" (for one node,
   or for a mesh) in `docs/getting-started/README.md`, `docs/plans/csp-language.md`,
   `docs/plans/distributed-csp-programs.md`, and the headers that say it (`csp_program.hpp`,
   `csp/distributed.hpp`). The file formats keep their names.
   **Done (2026-12-01).** The docs (#726): the getting-started guide, the two machine-run guides,
   `ONBOARDING.md`, the coverage report, the two tools' READMEs, and the two plans above, with a dated
   terms note on them and on ADR 0004; implemented plans keep their wording as history. The messages
   (#727) and the comments (#728) in the code. The identifiers: the mesh program's `.dflow` record and
   its viewer (#729: `DflowMeshRecord`, `dflow_mesh.*`, `dflow_mesh_check.py`, `mesh.js`), and the IR's
   types (`Action2`, `Channel2`, `Process2`, `Operand2` → `MeshAction`, `MeshChannel`, `MeshProcess`,
   `MeshOperand`). The `.dflow` v7 format is unchanged: it never named a level.
2. **The binder's contract.** `bind(dfp, problem, machine) → BoundProgram | BindError`, where `BindError`
   names the violated constraint. The output is today's IR (`CspProgram` / the distributed IR), so every
   execution level runs it unchanged.
3. **One algorithm, end to end.** Write P1 (the distributed GEMM, `csp/gen/distributed_gemm.hpp`) as a
   Model A program; bind it for 2x2, 4x4 and 8x8 meshes and several S and T; check the bound programs
   against the generator's output action for action.
4. **The constraint checks.** `require` over live ranges per node and step; L2 capacity; one DMA engine
   per edge stream (the generator's rule D1).
5. **The escape.** A streamed value (LU's pivot), with the time map fixed per panel; LU bound and checked
   at L-B.
6. **Retire the generators one by one** as each algorithm is written as a program and bound to the same
   actions; `kpu-csp-gen` becomes `bind` over a program library.

## 5. Verification

- **Equivalence:** for P1 on 2x2, 4x4 and 8x8, the bound program equals the generator's, action for action
  (`kpu-csp-gen --distributed --algo matmul` vs `bind`), and every execution level gives the same values
  (L-B) and the same L-CA time.
- **Refusal:** a binding that exceeds S or L2 is refused with the constraint named, never truncated or
  spilled.
- **Sweeps:** one program bound over a grid of (P, Q, S, T) runs at L-B with values within the tile bound
  of the reference, and reports reuse per tile.

## 6. Key Invariants

- One domain-flow program per algorithm; no machine constants in it.
- Binding is a pure function of (program, problem, machine) and either yields a bound program that every
  execution level runs, or names the constraint it violates.
- Every residency in a bound program comes from a stated hold, window or slot; none from execution order.
- The walker places every L3 residency once; no level allocates.
- The bound program is printable as `.csp` / `.dcsp` and round-trips.

## 7. Decisions and Questions

| # | Question | Recommendation |
|---|---|---|
| Q1 | Which program model (§3)? | A, with C's tokens as the escape and B as a front end |
| Q2 | Rename now? Retire "level-1/level-2 program" in docs and headers ahead of any model | yes: step 1 is independent |
| Q3 | Does the binder choose parameters (search T, a fold), or only check the writer's? | check first; search later, as a separate tool over `bind` |
| Q4 | Where do machine parameters come from? | the deployment JSON (`kpu_dmm_*.json`), plus the program's own schedule choices (as `place = fifo` is today) |
| Q5 | Is the bound program's text still `.csp` / `.dcsp`, or one format for both? | keep both for now; one format is a later step once mesh-of-one = flat is shown |
