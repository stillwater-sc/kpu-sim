# One CSP Format, and the Domain-Flow Program That Binds to It

**Date:** 2026-12-01 (rewritten the same day: one bound format, not two)
**Status:** Design. Decided: Model A (§3.4), and the user's answers A1–A4 (§7). Open: Q1–Q5 (§7).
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
representations, so this plan replaces it.

**The flat machine is a 1x1 DMM node** (decided, A2). It is not a second kind of machine, and its program is
not a second kind of program: it is the single format with P x Q = 1 x 1.

### 1.2 The sequencing is fixed when it should be computed

The domain-flow program articulates the tile sequences that get the right data into the right L3 at the
right time, so that the Streamers have the right data to sequence the right tiles into the fabric. Today that
articulation is a constant (a hand-written file, for one machine and one size) or C++ (a generator per
operator and dataflow, with the parameters in code). It must be **dynamic and variable** in the algorithm's
parameters (shapes, tile size) and the resource parameters (mesh P x Q, L3 slots S, L2 capacity, link and
DRAM bandwidth, clock ratios). That is Model A (§3.4), and it lowers to the one format.

### 1.3 What any answer must keep

- **Push only, with credits.** A producer pushes only with a downstream credit; no request/response.
- **Everything streams from the edges.** Operands enter at the mesh edge and move one hop at a time.
- **Reuse is deliberate.** What stays in L3 or L2, and for how many uses, is stated in the data movement.
- **L3 placement is behaviour.** Each residency's address is given once, by binding; no level allocates.
- **Values answer to L-B, timing to L-CA.**

## 2. Architecture

```
   DOMAIN-FLOW PROGRAM  (.dfp, Model A)       the algorithm + its schedule, in PARAMETERS:
   tiling, space map, time map, streams,      problem sizes, and the machine's P x Q, S, L2,
   holds, requires                            bandwidths, clocks, T
              │
              │   bind( program, problem, machine )      machine = the deployment JSON
              ▼
   ┌──────────────────────────────┐
   │ BINDER                       │  substitutes, checks every `require` (slots, L2, one DMA
   │  bind() → CspProgram | Error │  engine per edge stream), places every residency, emits
   └──────────────┬───────────────┘  refuses, naming the violated constraint
                  ▼
   THE CSP PROGRAM  (.csp, `csp 2`)            ONE format: machine mesh(PxQ), 1x1 = the flat machine;
   one IR (CspProgram)                         every resource's process explicit; compact (loops with
                  │                            numeric bounds); no free parameters
     ┌────────────┼──────────────────┬──────────────────────┐
     ▼            ▼                  ▼                      ▼
    L-B          L-T1               L-T2                   L-CA
  functional:   1x1 only, until     (not built)           every cycle of every
  every data    extended (A4)                             resource (DmmMachine)
  movement
  sequenced,
  every fabric
  op evaluated
     └────────────┴─────────┬────────┴──────────────────────┘
                            ▼
              ONE RECORD  (.dflow v8 = v6 ∪ v7)  →  one debugger panel
```

| Term | Meaning |
|---|---|
| domain-flow program (`.dfp`) | the algorithm and its schedule, parametric; Model A (§3.4). Today's structured `.csp` files become these (A3) |
| machine parameters | P x Q, S, L2, bandwidths, clock ratios, tile size: the deployment JSON (`kpu_dmm_*.json`) |
| binding | substituting parameters, checking, placing, emitting the CSP program |
| CSP program (`.csp`) | the one bound format: the resources' CSPs for one machine and one size |
| execution level | L-B, L-T1, L-T2, L-CA (unchanged) |

## 3. Design

### 3.1 The one format: the resources' CSPs, compact

A CSP program names the machine as a mesh, declares its operands, its channels (each with its slots or
credits), and one process per resource, each listing its actions. It keeps `.dcsp`'s explicitness and adds
`.csp`'s compactness (A1): a process body may loop, but every bound is a number and every index an affine
expression of the loop variables and constants. Nothing in it is a parameter.

```
csp 2
// C = A . B, 32 x 32 x 32 in 16 x 16 tiles, on the flat machine: a 1x1 mesh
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
    feed A[i,k] from l3[0]:(2*i + k) to l2[0]:(k mod 2) reads 1 via fa; } } } }
  // bm.b[0], str[0], cf[0], bm.c[0], bm.N[0]: likewise, one loop nest each
}
```

The same program on a 2x2 mesh differs only in `machine mesh(2x2)`, the node indices, and the NoC `push`
actions between nodes: one format, one IR, one reader.

**WRONG vs CORRECT:**
```
WRONG    machine flat(l3 = 128, l2 = 8)              // a second kind of machine, so a second format
CORRECT  machine mesh(1x1)                           // the flat machine is the 1x1 node (A2)

WRONG    for k in 0..K/T { ... }                      // a parameter in a bound program
CORRECT  for k in 0..8 { ... }                        // bound: every bound a number

WRONG    resident A[i, :];  (dma, bm, str, cf implied)  // implicit processes: a schedule, not a binding
CORRECT  process bm.a[0] { feed A[i,k] ... }          // every resource's process explicit
```

**The union of today's two forms.** Each construct either moves into the one format or into the domain-flow
program (§3.4), and none is lost:

| Today | In the one format | Or in the domain-flow program |
|---|---|---|
| implicit `dma`, `bm`, `str`, `cf` (`.csp`) | `dma[0,0]`, `bm.a[0]`, `bm.b[0]`, `str[0]`, `cf[0]`, `bm.c[0]`, explicit | |
| `resident` / `release` (`.csp`); `reads n` (`.dcsp`) | `reads n` on the write that opens a residency (Q2) | `hold` |
| `acc C in fabric { ... }` | `call ... accumulate`, and `merges k` on the call that opens the result | the reduction's time map |
| `store C via add(b) @ fabric, relu @ fabric`; `@ combiner`, `@ bm.egress` | the epilogue on the action at its place: the Combiner's call, or the BlockMover's write | |
| L2 staging (`l2 = N`, Move, Writeback, L2Release) | `feed` into an L2 slot with `reads n`; a Writeback is a `drain` | the stage's hold |
| Retain, Inherit | a residency held across uses (`reads n` counting every use) (Q2) | `hold` |
| the dataflow (`os`, `ws`, `is`) | the order of the feeds and which operand's slot is held | the time map |
| mesh `push`, gather/scatter at the DMA, `temp` operands (`.dcsp`) | unchanged | the space map, streams |
| LU's `getrf`, `laswp`, `trsm`; formats (`mxint8`, `mxfp8`) | tile functions and epilogue ops of the one IR | the escape for the pivot (§3.4) |

**The Streamer.** `.dcsp` has no Streamer process: its compute tile reads L2 directly. The 1x1 node is the
flat machine (A2), and the flat machine's Streamer sequences tiles from L2 into the fabric, so the one
format names `str[n]` on every node, and the mesh programs gain it in migration (step 2).

### 3.2 One IR

`CspProgram` stays as the one IR's name; `DistributedProgram` and its `Mesh*` types merge into it and retire.
The IR holds the machine's shape (P x Q), the operands, the channels, the processes (by node and role), and
each process's actions as a compact body (loops over numeric ranges, affine indices), with an expander that
gives the flat action sequence the levels execute. The printer and the reader round-trip, as both do today.

### 3.3 The execution levels on the one format

- **L-B, functional.** It sequences every data-movement action (load, push, feed, stream, drain, store) of
  every process, in an order that respects credits (a fair interleaving, as `DistributedBehavioral` does
  today), and evaluates every fabric operator and epilogue functionally, in the operands' number systems
  (the shared L0 kernels). It computes the values every other level answers to, and it writes the record
  with them. One L-B replaces today's two.
- **L-T1** runs the one format on a 1x1 mesh only, until it is extended (A4), and refuses a larger mesh by
  name.
- **L-CA** models every cycle of every resource: `DmmMachine` runs the one format on any mesh, the 1x1 node
  included. The flat path (`CspDriver` on `ConcurrentTimingExecutor`) retires, as
  `retire-concurrent-timing-executor.md` already decided.

### 3.4 The domain-flow program: Model A, parametric

Decided: Model A, a parametric space-time schedule. The program is the computation and a schedule whose
terms are parameters: a tiling, a space map (tile → node), a time map (tile → step), streams, holds and
requirements.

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

**Binding** substitutes the parameters, derives each tile's residency from its live range under `step`,
places it, checks every `require` (naming a failure: "node (1,2) needs 19 live tiles at step 7; S = 17"), and
emits the one format. On a 1x1 mesh the space map is constant and the program is today's flat schedule.

**WRONG vs CORRECT:**
```
WRONG    resident A[i, k] @ slots(0..3)               // one machine's slots, in the algorithm
CORRECT  hold A-panel(i') while j' in cols(owner)     // the reuse; slots follow from live ranges and S
```

**The escape.** Data-dependent control (LU's pivot) does not fit an affine time map: a pivot is a value
streamed between steps (Model C's token), and the time map is fixed per panel. **Model B** (a virtual tile
grid, folded) can be a front end that lowers to A: a fold is a space map plus an order. The comparison of
the three models is in this plan's first version (#723).

### 3.5 One record

`.dflow` v8 is the union of v6 and v7 (A3): the program's text, its actions in L-B's order as the steps,
each residency's node, slot and bank, L2 staging, the machine's transactions on block lanes in picoseconds,
and the tile values. A 1x1 run's record is the same shape as a 4x4's. The checkers (`dflow_check.py`,
`dflow_mesh_check.py`) merge, and the domain-flow debugger has one panel: the die with its residencies,
where the flat machine is the one-node die. The RTL side writes v6 today (`dflow-v7-level2.md` Q4), so the
readers keep reading v6 until it moves (Q3).

## 4. Implementation Steps

Format and levels first, so that Model A's binder has one target; then Model A; then the migration.

1. **The one format and IR.** `csp 2`: the grammar (mesh machine, explicit processes, compact bodies), the
   merged `CspProgram`, the expander, the printer and reader (round trip). Today's `.dcsp` files read as
   `csp 2` after a mechanical rewrite. Files: `csp/csp_program.hpp`, `csp/lang/`, `csp/distributed.hpp`
   (merged in).
2. **The 1x1 node is the flat machine.** Close the gaps in the one IR and the DMM node: the Streamer
   process, epilogues at their places (the Combiner, the BlockMover's write), L2 staging, formats, the LU
   tile functions. Check `kpu_dmm_1x1.json`'s node against `kpu_s1.json`'s machine, resource by resource.
3. **L-B on the one format**, merging the CSP interpreter and `DistributedBehavioral`: every data movement
   sequenced, every fabric operator evaluated.
4. **L-CA on the one format** through `DmmMachine` on every mesh, 1x1 included; the flat path retires.
   **L-T1** reads the one format on 1x1 and refuses larger meshes.
5. **`.dflow` v8**, its checker, and the debugger's one panel.
6. **Model A:** the `.dfp` language and `bind()`; P1 (the distributed GEMM) written as a program and bound
   for 1x1, 2x2, 4x4 and 8x8 meshes; the `require` checks (live ranges per node and step, L2 capacity, one
   DMA engine per edge stream).
7. **Migrate** (A3): the corpus's `.csp` files become `.dfp` programs; the tests follow; each generator
   retires once its algorithm is a program that binds to the same actions (`kpu-csp-gen` becomes `bind`
   over a program library); the `.dcsp` files become `csp 2`; the old IR, parsers, L-B and record writer are
   deleted.
8. **The escape:** LU's pivot as a streamed value; LU bound and checked at L-B.

## 5. Verification

- **Round trip:** every program prints and reads back to the same IR; every `.dcsp` file, rewritten, reads
  as the same program it was.
- **Values (L-B):** for every corpus program and P1–P9, the one L-B's values equal today's L-B's, bit for
  bit (the same computation, repeated); a flat program bound to `mesh(1x1)` equals its `.csp` run.
- **L-CA:** every program runs on `DmmMachine` with every tile checked against L-B; a 1x1 run's timing is
  compared with today's flat L-CA, and every difference is explained (they are different simulators of the
  same node).
- **L-T1:** 1x1 programs run as today; a larger mesh is refused by name.
- **The record:** v8 bundles pass the merged checker; a v6 bundle still reads (Q3).
- **Model A:** for P1 on 1x1, 2x2, 4x4 and 8x8, `bind` equals the generator, action for action, and every
  level gives the same values; a binding past S or L2 is refused with the constraint named.

## 6. Key Invariants

- **One bound format, one IR, one L-B, one record version written.** No `machine flat`: the flat machine is
  `mesh(1x1)`.
- **Every resource's process is explicit** in a CSP program; implicit processes exist only in a domain-flow
  program.
- **A CSP program has no free parameters.** Its loops have numeric bounds and affine indices.
- **Binding is a pure function** of (program, problem, machine): a CSP program every level runs, or the
  constraint it violates.
- **L-B sequences every data movement and evaluates every fabric operator; L-CA models every cycle of every
  resource.** Values answer to L-B, timing to L-CA.
- **Every residency comes from a stated hold or `reads n`**, and is placed once; no level allocates.

## 7. Decisions and Questions

**Decided (2026-12-01):**

| # | Decision |
|---|---|
| — | The domain-flow program is Model A, parametric in the algorithm and the machine |
| A1 | The one CSP format is compact: loops with numeric bounds, not fully unrolled |
| A2 | The flat machine is a 1x1 DMM node |
| A3 | Today's `.csp` files become Model A programs; the corpus and the tests migrate; `.dflow` v6 and v7 merge |
| A4 | L-T1 stays limited to 1x1 until it is extended. L-B is functional: every data movement sequenced, every fabric operator evaluated. L-CA models every cycle of every resource |

**Open:**

| # | Question | Recommendation |
|---|---|---|
| Q1 | The domain-flow program's extension, now that `.csp` is the bound format | `.dfp` |
| Q2 | The residency model of the one format: `reads n` (the n-th read frees the slot, `.dcsp`'s) or explicit Release / Retain / Inherit (`.csp`'s) | `reads n`, with `reads 0` for held: it is credit-native, and Retain / Inherit become a count over every use |
| Q3 | The RTL side writes `.dflow` v6: read v6 until it writes v8, or agree v8 with it first? | keep reading v6 until the RTL side writes v8, and tell its maintainers now |
| Q4 | Does the binder choose parameters (T, the map) or only check the writer's? | check first; a search tool over `bind` later |
| Q5 | Where machine parameters come from | the deployment JSON, plus the program's own schedule choices |
