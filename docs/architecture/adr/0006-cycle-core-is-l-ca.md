# ADR 0006: The cycle core is L-CA; ConcurrentTimingExecutor is frozen

| | |
|---|---|
| **Status** | **Accepted** (2026-12-08) |
| **Date** | 2026-12-08 |
| **Formalizes** | Decision 5 of the bottom-up cycle prototype (2026-11-27): the cycle core replaces `ConcurrentTimingExecutor` as L-CA (`docs/plans/retire-concurrent-timing-executor.md` §1, R0) |
| **Supersedes in part** | ADR 0001 D2's CYCLE_ACCURATE row, and its disposition of `ConcurrentTimingExecutor` ("Keep"); ADR 0002 §4's `CycleAccurateInterpreter` row |
| **Tracking** | #622 (R0), epic #619; the one-format migration, #763 |

---

## 1. Context

L-CA is the timing authority: values answer to L-B, timing to L-CA (CLAUDE.md, "Authorities"). It is also
what the KPU RTL is checked against (kpu-sim leads the RTL). So L-CA's resource model must be the machine's.

ADR 0001 kept `ConcurrentTimingExecutor` (CTE, `include/sw/kpu/timing/`) as the CYCLE_ACCURATE tier. Its model is
not the machine's:
- its resources are pools and queues, not the machine's components;
- its links carry no beats, and its clocks are not the machine's clock domains;
- so it could not show double buffering paying off. On the RTL's 8×8×16 gemm with and without double
  buffering (`docs/analysis/cycle-prototype-evaluation.md`), the RTL's ratio is 0.82×, the cycle core's
  0.65×, and CTE's 0.96×.

The cycle core (`include/sw/kpu/cycle/`) was built bottom up from the machine's components: the LPDDR5
channels and memory controllers, the DMA engines, the push-only XY mesh NoC, the L3 tiles and their slot
credits, the BlockMovers, L2's banks, the Streamer, the PE array and the Combiner, each on its own clock domain,
with every link carrying beats.

By 2026-12-07 the cycle core already did the job:
- `kpu-run --program` runs every csp 2 program at L-CA on the mesh machine (`DmmMachine`, driven by
  `cycle/system/run_distributed.hpp`), on 1x1, 2x2 and 4x4 meshes;
- every tile the machine leaves in L3, L2 and DRAM is checked against L-B's;
- CTE's CSP driver is gone (M3d-2b-2, #800; the flat stack, M6, #821–#823), and R2 (#624) closed as superseded
  by #761.

This ADR records what is already true, and freezes what is left of CTE.

## 2. Decision

**L-CA is the cycle core.** A csp 2 program runs at L-CA on `DmmMachine` (`include/sw/kpu/cycle/`), through
`run_distributed`, and its every tile is checked against L-B's.

**`ConcurrentTimingExecutor` is frozen.** `include/sw/kpu/timing/` takes fixes only:
- no new features, and no new code that depends on it;
- its numbers are not a reference for the RTL or for any other level.

What still uses it, until each piece retires:

| User | Retires in |
|---|---|
| `kpu-memsim` (`memory_side_harness.hpp`, and `timing/schedule/`'s matmul schedule generator) | R4, #626 (v0.11.0) |
| The operator-schedule and network runners (`timing/schedule/`, `timing/graph/`, `examples/schedule/`, the m1–m3 examples, the resnet baseline) | R5, #627 (v0.11.0) |
| Four cycle-core headers, through `slot_pool.hpp`, `tile_descriptor.hpp` and `noc_topology.hpp` (types only, no CTE behavior) | R1, #623 |
| `src/program/dram_bridge.cpp` | R6, #628 (v0.11.0) |

R6 (#628) deletes `include/sw/kpu/timing/` and `tests/timing/`.

**L-CA refuses what it does not model, by name.** Such a program reports "L-CA not run: <reason>", is still checked at
L-B and by its L0 trace's replay, and never falls back to CTE. Today L-CA refuses an fp32 gemm on the PE array,
and an epilogue on a partial int32 result (#794, v0.11.0).

## 3. Consequences

- **The RTL's reference is the cycle core.** A kpu-sim/RTL comparison (#384's cases, #385, #397) runs at
  L-CA on `DmmMachine`. int8 × int8 → int32 matmul, the PE array's MAC and the RTL's, is checked there for any
  M, N and K on the 1x1 node, and for extreme values, no stale accumulation, and overwrite vs accumulate
  (#827, #828).
- **CLAUDE.md's implementation reference** lists `cycle/` for L-CA, and `timing/` under "frozen, retiring" with
  this ADR. `timing/` is no longer a template for credit-based code. The credit model to follow is the
  cycle core's: its slot credits (`cycle/mesh/`), its links and its components.
- **A gap in the cycle core is a refusal and an issue,** not a reason to run CTE.
- **ADR 0001 and ADR 0002** still describe CTE as the cycle-accurate tier. Each gets a note pointing here. Their
  other decisions stand.

## 4. Alternatives considered

- **Fix CTE's resource model in place.** Rejected: its pools, queues and untimed links are its structure.
  Giving it components, beats and clock domains is a rewrite, and the cycle core is that rewrite, already
  checked against the RTL's double-buffering result.
- **Keep both as L-CA: CTE for speed, the cycle core for detail.** Rejected: two timing authorities give two
  answers to "how long does this take", and only one is the machine's. A faster timed level is L-T1's or
  L-T2's job, calibrated against L-CA, not a second L-CA.
