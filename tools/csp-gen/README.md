# kpu-csp-gen: a generator of test and experiment programs

`kpu-csp-gen` writes CSP programs (`.csp`) in `csp 2`, the one program format, bound to a mesh
deployment (`--target`): matmul and the linear operator, at a chosen size and tiling, and the mesh
primitives (broadcast, add, rowsum, box3x3, transpose, chained, append, gather). Its one dataflow is
output-stationary. `kpu-run` executes them. `--algo lu` and `--dataflow ws|is` are refused by name:
LU's csp 2 programs are checked in (`tests/program/csp2/lu_*.csp`) until a native LU generator
(v0.11.0), and weight- and input-stationary are not in csp 2 yet (#395).

**It is not the source of the KPU's operator library.** It is a generator of test and experiment
programs for the simulator. It stands in for the compiler's lowering until that exists. Programs
at the scale of MTL5 or PyTorch come from lowering Domain Flow Programs, not from this tool.

## Where programs are meant to come from

ADR 0002 ([`docs/architecture/adr/0002-csp-interpretations-and-virtual-platform.md`](../../docs/architecture/adr/0002-csp-interpretations-and-virtual-platform.md))
says that a CSP program is **derived** from a Domain Flow Program (DFP) and never hand-written:
"Nothing below the DFP is a separate program to maintain."

Its §3.1 places that derivation on the compiler side (domain_flow), not in the platform:

```cpp
CspProgram lower_to_csp(const DomainFlowProgram&, const LoweringOptions&);
```

So the answer to thousands of operators is a lowering pass over one DFP per operator, not one
hand-written schedule per operator. That lowering does not exist yet: it is #281, "derive
explicit CSP processes and channels from the Domain Flow Program", on the roadmap for v0.11.0.

## What `kpu-csp-gen` solves

The tool came out of [`docs/plans/kpu-run-csp-programs.md`](../../docs/plans/kpu-run-csp-programs.md)
(October 2026), for three reasons.

1. **It takes program generation out of the simulator.** Before it, `kpu-run` derived its own
   programs (`--algo`) or ran unrolled L0 traces, and its L-T1 *inferred* residency rather than
   executing the program's. The plan made `kpu-run` an executor of a `.csp` program only, and
   moved generation into a separate tool, whose role is described as "Not its role: simulating
   anything".
2. **It supplies valid programs while no lowering exists.** Every level, the golden corpus
   (`tests/program/corpus/`), the viewers and the bubble report need real CSP programs. The
   generator writes each operator's canonical tiled schedule at any size, tiling and L3. It
   validates what it writes (`lang::validate`), and writes ordinary text, which can be printed,
   edited and fed back in.
3. **Its options probe the architecture, not operator coverage.** Each option switches on a
   machine feature under test:

   | Option | Exercises |
   |---|---|
   | `--sub`, `--orient`, `--stage-a`, `--l2-buffers` | a node's block in sub-blocks, their order, L2 staging as stated reuse, and rounds of L2 slots (2: double buffering; up to 64, as the L2 holds) |
   | `--tile-k` | where K accumulates: in the PEs within one call, or across calls by the Combiner's merges in L2 (#887) |
   | `--init` | the accumulator's initial value, streamed in from the array's edge |
   | `--dtype`, `--requant`, `--requant-channels` | number systems, and requantization on the Combiner |
   | `--place`, `--act`, `--format` | where an epilogue runs (the Combiner, or the BlockMover's drain) and what it does |

   Weight- and input-stationary dataflows (`--dataflow ws|is`) are not in csp 2 yet (#395), and are refused.

   The aim is to compare data paths on one operator, which is the architecture work. The plan's
   Q4 says the same: one canonical schedule per operator, and a later schedule search "belongs to
   the generator, not the simulator".

## Scope

The tool has grown past the plan's original brief. The plan settled on one canonical schedule per
operator with two options. Since then it has gained `--init`, `--dtype`, `--requant`,
`--requant-channels`, `--format`, and a node's sub-blocks, staging and L2 buffers. The flat
generator also had LU and three dataflows, which retired with the flat format (the one-format
migration; LU waits for v0.11.0, ws and is for #395). It is becoming a small compiler for matmul and
the linear operator. That serves the architecture experiments well, but it is not the road to MTL5
or PyTorch: each new operator added here would be hand-written schedule code that ADR 0002 says
should not exist.

**The direction** (decided 2026-11-18; `docs/plans/blocked-linear-algebra-test-set.md`, epic #479):
- **Schedule variability is in scope.** GEMM's schedule space moves into a shared library: shapes,
  blocks per level, loop order, partial-C carriage, and a choice by shape with a search
  (#480–#482). `kpu-csp-gen` becomes a front end to that library, which the DFP → CSP lowering
  (`lower_to_csp`, #281) will also call.
- **New operators come as reference schedules for a validation test set**, not for coverage:
  TRSM, SYRK, Cholesky, out-of-core LU, QR and TSQR, GEMV and GER, batched GEMM, SYMM and TRMM,
  Hessenberg and Schur (#483–#492). Each is kept as a golden program that the lowering must
  reproduce, so the test set is the compiler's acceptance suite rather than a second source of
  programs.
- **Operator coverage for MTL5 or PyTorch** stays with the lowering.

## Usage

```bash
kpu-csp-gen --algo matmul --size 64 --tile 16 --target tests/program/deploy/kpu_dmm_1x1_s1.json -o mm.csp
kpu-run --program mm.csp --deploy tests/program/deploy/kpu_dmm_1x1_s1.json --run-dir runs/mm
```

- `--algo`, `--size`, `--tile` and `--target <spec.json>` are required (`--size` not for a matmul or linear given all of
  `--m`, `--n` and `--k`, below). The target is a `dmm_mesh` deployment, and
  the program is bound to its mesh.
- **A matmul or linear of any shape:** `--m`, `--n` and `--k` set C's rows and columns and the reduction's length,
  each defaulting to `--size`; with all three, `--size` may be left out. #384's edge-tile shapes, such as
  `--m 7 --n 9 --k 6 --tile 4`, end in a partial tile in every dimension. On a mesh larger than 1x1, C's tiles
  must divide over the nodes.
- **K's tile (`--tile-k <Tk>`, #887):** A in `T x Tk` tiles and B in `Tk x T`, so each call reduces `Tk` of K in the
  PEs. `--tile-k K` writes one call per C tile, the whole reduction in the output-stationary array; a smaller `Tk`
  writes `K / Tk` calls per C tile, merged in L2. A `Tk` whose tiles do not fit an L2 slot (a lane a row: `T` lanes of
  `Tk` elements) or an L3 slot is refused. Without it, `Tk` is the first of `T` (as is, with a partial last call
  when it does not divide K), then `2T`, `4T`, ... dividing K, then K, that is placed and whose
  results the L2 writes as fast as the array makes them (#953): the result path drains one L2 row an array clock, so a 64 x 64 int32 result tile needs about 256 clocks of reduction behind it. `--size 256
  --tile 64` on `kpu_dmm_2x2.json` gets `Tk` 256, and says so on stderr; a program whose `T x T` tiles fit keeps
  them. A schedule that no `Tk` lets drain is refused, naming the first command that overflows. A program L-CA does
  not plan (such as `--requant` with its int32 accumulator) is not checked against the receiver at all: it is written
  with `T` kept, and stderr says its results were not checked. On `kpu_dmm_1x1_pe16.json`'s 16 x 16 array, `--m 32 --n 32 --k 64 --tile 16 --tile-k 64` takes 644 clocks at L-CA, and without `--tile-k` 1936.
- **Every program is `csp 2`,** the one program format (the one-format migration, M5-3b). `--distributed` is
  accepted, and no longer needed. The flat format's options are refused by name:
  - `--l3`: csp 2 takes the L3 from the deck;
  - `--dataflow ws|is`: #395;
  - the unfused epilogue: retired;
  - `--algo lu`: LU's csp 2 programs are checked in, in `tests/program/csp2/lu_*.csp`, until a native csp 2 LU
    generator (v0.11.0).
- `kpu-csp-gen --help` lists every option and the combinations each accepts.
- [`docs/ONBOARDING.md`](../../docs/ONBOARDING.md) step 5 shows what to look for in the programs
  it writes.

## The code

| Piece | Where |
|---|---|
| The generators, a library | `include/sw/kpu/program/csp/gen/distributed_*.hpp` (the gemm's: `distributed_gemm.hpp`) |
| The executable, a thin wrapper | `tools/csp-gen/csp_gen.cpp` |
| Its CLI tests | `tools/csp-gen/CMakeLists.txt` |

The build target is `csp-gen`; the binary it writes is `kpu-csp-gen`. In a Visual Studio
solution it is under **Tools → Driver**.
