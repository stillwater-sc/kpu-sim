# The `.kpuld` golden corpus

Checked-in loadables, the container's evidence (#305).

> **No reader loads them until v0.13.0.** The loadable library and the host orchestration built on it (`KpuDevice`, the
> orchestrator, MMIO) were removed in the one-format migration's M4 (decided 2026-12-06), since their operators carried
> flat CSP programs. They come back on `csp 2` with the host orchestration (#773, #774), and these files are then loaded
> again, or replaced with a version bump. The schema is `schemas/kpu_loadable.fbs`.

| File | Role |
|---|---|
| `matmul_32_external.kpuld` | format 2.0.0: one CSP operator with its L0 oracle, three tensors, **data external** — compared **byte for byte** |
| `matmul_32_external_v1.kpuld` | the format 1.0.0 golden file as it was checked in: an L0 operator, which this reader **refuses with the reason** |
| `needs_a_newer_reader.kpuld` | **hand-built**: a supported container version with `min_consumer 9.0.0`, so only the min_consumer gate can refuse it |

## Why a corpus at all

`kernels/bin/*.kpubin` **rotted**: opcodes were renumbered with no version bump, and those
files now abort with `std::get: wrong index for variant`. A version policy that is not tested
is a version policy that will be wrong, so a checked-in file is the evidence that an existing
loadable still works.

A binary container makes this *more* important than it was for the L0 text, not less: the
generated FlatBuffers accessors do not bounds-check, so a file this reader mis-parses is
undefined behaviour rather than a wrong answer.

## What each file proves

`matmul_32_external.kpuld` is compared **byte for byte** against what this build writes. That
is deliberately strict and will fail on a change to the container, to the embedded CSP or L0 text, or
to the project version that stamps `producer_version`. Before regenerating, answer the question
that matters: **did the format change?** If only the project version moved, regeneration is
routine. If the format moved, it needs a version decision first — a regenerated fixture always
passes, because the code that writes it is the code that reads it.

`needs_a_newer_reader.kpuld` is **hand-built and never regenerated**, because the normal writer
*cannot* produce it: `write()` always stamps the current version and derives `min_consumer` from
the records present. That impossibility is what makes the fixture trustworthy — no tool can
quietly bring it into line. It declares a container version this reader **does** support, so the
only thing that can refuse it is the `min_consumer` gate itself; the test also checks that the
*message* names the demand rather than the container, because #265's corpus once had a fixture
that passed for the wrong reason by tripping the earlier gate. Format 2.0.0 made its container
version (1.0.0) one this reader refuses, so its `format_version` was patched by hand to 2.0.0:
one byte, at offset 0x46. It is still a file the writer cannot produce.

`matmul_32_external_v1.kpuld` is the format-1 golden file, renamed when format 2.0.0 replaced it
(kpu-run-csp-programs step 4d.2). It is never regenerated either: it is the evidence that an old
loadable is refused, with "carries L0 operators", rather than run.

## The bytes are the evidence

`*.kpuld` is `-text -diff` in `.gitattributes`, from the format's first commit. Without `-text`,
a Windows checkout rewrites bytes that happen to look like line endings and the byte comparison
fails there and nowhere else — which cost #299 several CI rounds on the L0 corpus, where the
files were at least human-readable. `-diff` keeps git from trying to render a binary diff.

## Regenerating

`matmul_32_external.kpuld` was regenerated on 2026-10-12 for L0 opset 1.2.0 (the L3
transactions, `docs/plans/l3-placement-at-lb.md` step 4). The container format did not change;
its embedded L0 text did, which a reader older than opset 1.2.0 refuses by op name.

**Suspended until the reader returns (v0.13.0):** the regeneration duties below, at every release tag, and
`test_loadable`'s `canonical_fixture()`, describe the reader and its test, which were removed in M4-1. They are the
fixtures' history, and they apply again when the loadable comes back.

It was regenerated again on 2026-11-16 for the v0.9.0 tag, which moved the build's version: two
bytes changed, `producer_version` 0.8.0 → 0.9.0 (offset 0x38) and the embedded L0 text's
`PRODUCER kpu-sim` line. The format did not change. **Every release tag needs this
regeneration, right after the tag**: the build takes its version from the tag, so until the file
is regenerated `test_loadable` fails on every fresh build, `main` included. (The L0 corpus masks its `PRODUCER` line instead:
it is text, and the format's versions sit on the lines around it.)

It was regenerated on 2026-11-18 for csp 1.1 (`docs/plans/slot-credits-at-lca.md`, #387): every
program now declares its L2 slots (`l2 = N`), and every tile it copies into L2 has a slot the walker
places. The embedded CSP text changed (its `csp 1.1` header, and `l2 = 6`), and so did its L0 text
(the copies' `L2_STAGE` and `L2_RELEASE` ops, opset 1.3.0). The container format did not change. A
reader of csp 1.1 refuses a csp 1.0 program by its version, with the reason; this fixture's older
bytes are refused that way.

`matmul_32_external.kpuld` is `write()` applied to the loadable that
`tests/program/test_loadable.cpp` builds in `canonical_fixture()` — the test asserts that
equality, so the two cannot drift. There is deliberately **no tool** that regenerates the
refusal fixture.
