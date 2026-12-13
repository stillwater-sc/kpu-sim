# The tile-op trace golden corpus

*The L0 corpus before #837.*

Checked-in tile-op traces (`.tileops`) that CI **loads and executes**, so the format cannot rot quietly.

This exists because `kernels/bin/*.kpubin` did rot: opcodes were renumbered with no version
bump, and those files now abort with `std::get: wrong index for variant`. A version policy
that is not tested is a version policy that will be wrong.

## What is here

**Every trace here is one kpu-sim wrote** (kpu-run-csp-programs step 5). A tile-op trace is the
trace of a CSP execution (ADR 0004 §4), and kpu-sim is its one source. Each case is a
`<case>.csp` program, written by `kpu-csp-gen`, beside:
- `<case>.tileops`: the program's tile-op trace, with its inputs inline;
- `<case>.result.tileops`: every operand after the run.

`kpu-run` wrote both files, and only after every level that could run the program agreed with
the trace (the regeneration command is below). There is no second trace generator to drift from
it. Before step 5 these files were written by `driver::derive`, a C++ derivation, which was a
second source. The derivations were deleted in retire-l0-derivations PR 3.

`test_csp_corpus` runs each program through the virtual platform on
`tests/program/deploy/kpu_s1.json` at L-B, L-T1 and L-CA, and asserts the reason where L-CA is
refused (LU). It makes the two claims below: within tolerance of the recorded result across
machines, and bit-identical to L-B, the oracle, on one machine (L-B also writes the trace, and its replay
must reproduce L-B before it is written).

| CSP program (`tests/program/csp2/`) | inputs / results |
|---|---|
| `matmul_48x48x48_t16.csp` | `matmul_48x48x48_t16.tileops` / `.result.tileops` |
| `lu_64_t16.csp` | `lu_64_t16.tileops` / `.result.tileops` |
| `linear_64_t16_relu.csp` | `linear_64_t16_relu.tileops` / `.result.tileops` |
| `matmul_32x32x32_t16.csp` | `matmul_32x32x32_t16_kernel.tileops` (structure only) |

**The traces:**

| File | Role |
|---|---|
| `<case>.tileops` | the program's trace with its **inputs** inline — a test case |
| `<case>.result.tileops` | every operand **after execution** — the expected outputs |
| `matmul_32x32x32_t16_kernel.tileops` | a **kernel**: structure only, `VALUES none`, `MIN_CONSUMER 1.0.0` |
| `needs_a_newer_reader.tileops` | **hand-written**: a supported container version with `MIN_CONSUMER 9.0.0`, so only the min_consumer gate can refuse it |
| `needs_a_newer_container.tileops` | **hand-written**: `KPUTILEOPS 9.0.0`, so only the container-major check can refuse it |
| `legacy_kpul0_kernel.l0` | the kernel's bytes **before #835 and #837**: magic `KPUL0`, drain port `South`. Never regenerated. It read during #837's compatibility window; now it is the evidence that a trace from before the rename is refused by its magic alone, with a message naming the rename |

Two refusal fixtures rather than one, because a single file cannot test both gates. An
earlier draft declared `KPUL0 9.0.0` (the magic before #837) *and* `MIN_CONSUMER 9.0.0` — and the reader rejects the
container major **before** reading `MIN_CONSUMER`, so the fixture passed with
`UnsupportedVersion` even if the min_consumer gate were broken. A test that passes for the
wrong reason guards nothing.

Two files per case rather than one, because LU factors `A` **in place**: a single
post-execution snapshot would have overwritten the input it was supposed to preserve.

**The kernel entry is here because `VALUES none` is a mode the format supports.** Without a
checked-in file written that way, the kernel path existed only in a round-trip test that
never touched a file, and a reader change could have broken it in CI's blind spot. Its
`MIN_CONSUMER` is `1.0.0` and that is the property it guards: a structure-only file needs
nothing beyond the original reader, so demanding more would lock out a consumer for no
reason. Its **container** line is deliberately unasserted — a file that still loads on a
newer reader is the whole point of the version policy.

It carries no expected-output half, because a program with no inputs has no answer to
record. `test_tileops_corpus` runs it the way `kpu-run --program ... --fill-inputs` does: inputs
are **synthesized** first, and the result must equal the program's trace run on the same
inputs. Executing it as loaded would run
on zeros, where every level agrees about nothing — which is why the driver refuses that
combination outright.

## How CI uses them

`test_tileops_corpus` makes **two separate claims**, and keeping them apart matters because they
fail for different reasons:

| Claim | Scope | Strictness |
|---|---|---|
| the recorded answer is still the answer | **cross-machine** | within tolerance (`atol 1e-5`, `rtol 1e-4`) |
| executing a corpus file equals executing the program's trace today | **same machine** | **bit-identical** |
| each file is still the trace kpu-sim writes from its program today | any | **byte-identical** |
| re-serializing a corpus file reproduces it | any | **byte-identical** |

**Why every fixture value must be exactly representable.** The inputs kpu-run synthesizes
(`fill_operand`, by operand name) are integers in [-8, 8] plus a multiple of **1/8**: none of them
needs rounding. A square operand the program factors in place (LU's `A`) is also made
**strictly diagonally dominant** (9 × cols + 8 added to its diagonal, an integer: `csp_inputs` did it, `distributed_inputs` does now). Without that, LU
pivots on near-ties, which a host's code generation can tip: the first regeneration in step 5
failed on the clang builds by exactly that. (`driver::fill`, which wrote
the corpus before step 5, kept the same rule: matmul's `A` in quarters, `B` and LU in eighths.)
The per-operand granularity is incidental — the property that matters is that none of them
round. That is a requirement, not a coincidence: Release builds with `-march=native`, so
host-specific code
generation is free to compute `a - b * c` with one rounding instead of two, and a value that
needs rounding can therefore differ between machines. If the *inputs* differ, no checked-in
file can be reproduced anywhere else.

The LU fill used `* 0.1f`, which left **3129** of its off-diagonal values inexact, and CI
failed on the LU corpus **input** — not its output. With a power of two the product is exact,
so nothing rounds and there is nothing for code generation to vary. Verified: the LU input
file now hashes identically under `-O0`, `-O3 -march=native -ffp-contract=fast`,
`-O3 -march=x86-64 -ffp-contract=off` and `-O2 -ffp-contract=fast`.

**Why the recorded answers are still not compared bit-exactly.** Exact *inputs* do not make
exact *outputs*: LU divides, so its intermediates need rounding no matter how the inputs are
chosen, and those are the values host-specific code generation can vary. This project builds Release with
`-march=native -mtune=native`, so instruction selection — FMA contraction, vectorisation
width, reduction order — follows the *host CPU*. Two machines compute different last bits for
the same program, and no checked-in file can promise otherwise.

The first version of this corpus did compare bit-exactly and passed locally, which was luck
rather than evidence: `fill_matmul` produces exact quarter-integers, so matmul's arithmetic
stays exactly representable whatever the compiler emits. Tile LU divides, its intermediates
are not representable, and **CI failed on LU alone** — on both levels identically, which is
what distinguishes a machine difference from a model disagreement.

The tolerance still has teeth: perturbing one recorded element by 50% fails the check by four
orders of magnitude. It catches an op that starts computing something else, which is what a
golden output is for; it does not pretend to catch a differing last bit.

The byte-stability check *is* exact and will fail on any format change — which is the point.
It is not a nuisance to route around: the checked-in files are the evidence that old files
still load.

## The bytes are the evidence

`*.tileops` (and `*.l0`, the old-magic fixture) is marked `-text` in `.gitattributes`, so git never converts line endings on these
files, and `--emit-tileops` writes them in **binary** mode. Both are required for the same reason:
a byte-stability check cannot survive an encoding that depends on the platform that checked
the file out or wrote it.

This was not theoretical. CI went red on three builds while the corpus was green locally,
because a Windows checkout had rewritten every LF as CRLF and the re-serialization comparison
saw different bytes.

## Regenerated for opset 1.2.0: the L3 transactions (2026-10-12)

`docs/plans/l3-placement-at-lb.md` step 4 (ADR 0004 §5): every trace records each CSP action on
an L3 residency as an `L3_*` op with its tile and address (`l3= slot= bank=`), and the replay
checks placement as L-B executes it. The version question, answered:
- **New ops** are an op-set bump: `OPSET tile 1.2.0`. A 1.1 reader refuses them by name
  (`UnknownOp`), so no reader runs a trace without its placement.
- **No existing op gained a field**, so `MIN_CONSUMER` is unchanged (1.1.0 for a test case,
  1.0.0 for the kernel).
- **The diff is the added ops and the OPSET line.** With the `L3_*` ops removed, every trace is
  byte-identical to the one before, and the `.result.l0` files did not change at all: the values
  are the same.

## Regenerating, which is a decision and not a chore

**The procedure (since 2026-12-07, the one-format migration's M5-2g and M5-3b).** Each case's trace is its csp 2
program, `tests/program/csp2/<case>.csp`, run by L-B on the inputs the case's `.tileops` already records. `kpu-run`
writes it only after every level that could run the program agreed with it:

```
kpu-run --program tests/program/csp2/matmul_48x48x48_t16.csp \
        --inputs tests/program/corpus/matmul_48x48x48_t16.tileops \
        --deploy tests/program/deploy/kpu_dmm_1x1_s1.json \
        --emit-tileops tests/program/corpus/matmul_48x48x48_t16.tileops
kpu-run --program tests/program/csp2/matmul_32x32x32_t16.csp \
        --deploy tests/program/deploy/kpu_dmm_1x1_s1.json \
        --emit-tileops-kernel tests/program/corpus/matmul_32x32x32_t16_kernel.tileops
```

(`lu_64_t16` and `linear_64_t16_relu` as the first.) Leave the `.result.tileops` files alone: the inputs are the
recorded ones, so the answers do not move. An answer that has to move is a change to what an op computes, which is
an op-set question (below), not a regeneration.

Then run `test_tileops_corpus`. Its "every corpus file is still the trace kpu-sim produces from its program today" case
holds each file to the trace byte for byte, built as `kpu-run` builds it, and its execution cases hold the recorded
answers. The test compares and never writes. After an edit to a csp 2 program, rerun the commands, then the test.

The flat procedure this replaces (`kpu-run --program <case>.csp` on the flat program, with `csp_inputs`'
synthesized inputs) retired with the flat format; git history has it.

Before regenerating, answer this: **does the change need a version bump?**

- a new record carrying *semantics*, or any change to an existing record's meaning → raise
  `min_consumer` for files that use it, so older readers refuse rather than mis-read
- a new *optional attribute* → no bump; ignoring it is harmless by construction (R8)
- a change to what an op *computes* → that is an **op-set** bump, not a container bump

Regenerating without answering that is how a corpus becomes a rubber stamp: the files still
load, because they were written by the same code that reads them.

The magic is the **first line**, with nothing before it — not even a comment — because a
file has to be identifiable by its opening bytes. Comments are allowed on every line after
it. The first draft of `needs_a_newer_reader.tileops` put a comment first, and the corpus test
caught it on the day it was written: the file was refused as `NotATileOpsTrace` when the point of
the fixture was to exercise `UnsupportedVersion`.

`needs_a_newer_reader.tileops` is never regenerated. It is hand-written on purpose, so no tool
can quietly bring it in line with the current version.

The kernel entry is the matmul 32³ program's trace written by `--emit-tileops-kernel`: the
default `WriteOptions`, no values. `test_tileops_corpus` asserts that it equals the trace kpu-sim
produces today, so a compiler change or a format change fails there and forces the version
question rather than being absorbed silently.

## Renamed and regenerated for the tile-op trace (2026-12-09, #835 and #837)

The L0 trace became the **tile-op trace**: the files are `.tileops`, and the magic is `KPUTILEOPS`
(spelled out, never `KPUTOPS`, which reads as TOPS). In the same change a `DRAIN`'s port became
`North`, the edge the PE array's results leave by (#835); it said `South`. The version question,
answered:
- **No version moved.** The magic adds no record and changes no record's meaning, and a reader from
  before the rename refuses a `KPUTILEOPS` file by its magic (`NotATileOpsTrace`), so it cannot mis-read
  one. A port is a name: the replay and every level ignore it, and no value changed.
- **The traces were regenerated** by the procedure below. Each differs from the one before in its
  magic, its `DRAIN` ports and its `PRODUCER` line, and in nothing else.
- **The `.result.tileops` files were not regenerated.** Their magic was changed by hand, and their
  values are the ones recorded. Today's `--emit-tileops-result` also writes LU's pivot operand `P`, which
  the recorded LU result never carried; adding it is a change to what the corpus records, not part
  of a rename.
- **The hand-written fixtures** (`needs_a_newer_*`) and `tests/program/tflow/shared_reader.tileops`
  had their magic, and the latter its `DRAIN` ports, changed by hand.

## Regenerated from csp 2 (2026-12-07)

The one-format migration (docs/plans/parametric-domain-flow-program.md §4.1, M5-2g) retires the flat format, so each
case's trace is now made from its csp 2 form, `tests/program/csp2/<case>.csp`. That form was translated once from
the `.csp` beside it, and `test_csp2_files` holds it to the original's translation and values. The trace is made
on the inputs the case's `.l0` already records, so the regenerated files keep their inputs and their recorded
answers (the `.result.l0` files are unchanged).

What changed in the traces:
- **The op stream** is csp 2's L-B's, with the walker's FEED and DRAIN for each gemm's operands and result, and
  `line N` labels from the csp 2 program.
- **LU** names its pivot operand `P` (int32), as csp 2 declares it. A typed operand needs a 1.3.0 reader, so
  `lu_64_t16.tileops` is `KPUL0 1.3.0`, `MIN_CONSUMER 1.3.0`. The other cases are unchanged at 1.1.0.

The files are written by the procedure above: `kpu-run` on the program's csp 2 form and the file's recorded inputs.
The test's byte-for-byte check holds them to that. It compares, and does not write (CodeRabbit on #816).
