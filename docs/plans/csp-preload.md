# csp 2 Preload: An Input Tile in L3 at Time 0, at Every Level

**Date:** 2026-12-31
**Status:** In progress. Step 1 (the language, the checks and L-B): #1059. Step 2 (L-T1 and L-T2): #1060. Step 3 (L-CA
and the records): #1061. Step 4 (the generator and the demo) in review.
**Issue:** #1057
**Raised by:** the architect, 2026-12-31, reviewing the 2x2 matmul's wavefront animation:
> So we should have another schedule where we first buffer the A and B tiles in the appropriate
> L3s, and then kick off the array compute to get 4 tiles working concurrently on the four
> result C tiles.

The decision is a harness-only `preload` statement in csp 2 that every level executes. An
L-CA-only switch was rejected, because the levels and the views would then disagree about what
the program did.

## 1. Problem Statement

On the 2x2 int8 matmul 128³ (`kpu_dmm_2x2`, 64 x 64 tiles), each node owns one C tile. Its
operands arrive through the edge DMA engines and the mesh's east and south forwarding:

- **Node 0's inputs are serialized.** One DMA engine (`mc[0]/dma[0]`) loads node 0's four tiles
  one after another, about 160 ns each (at 172, 332, 492 and 652 ns).
- **The starts are staggered.** Node 1's first call streams at 442 ns and node 0's at 602 ns.
- **The arrays are mostly idle.** Each array has activity in about 560 of the run's 3,483 clocks.

One 64 x 64 int8 array consumes about 64 GB/s: two 4 KB tiles in about 128 clocks at 1 GHz. That
is about what the whole mesh's DRAM delivers (2 controllers x 2 channels x 16 bit x 8533 MT/s,
about 68 GB/s). Bandwidth could feed one array; latency cannot. A schedule that buffers first,
then computes, needs the operands in L3 before the compute starts.

No csp 2 program can say that today. Every level gets an input tile into L3 only by executing a
DMA Load, and each level times that Load. A preload separates the cost of ingress from the cost
of compute, so the views can show four arrays computing together, and the machine's ingress can
then be measured on its own.

## 2. Architecture

```
   TODAY: every input tile reaches L3 through a Load, at run time

   DRAM ──Load──> L3[edge node] ──Push (bm.E / bm.S)──> L3[interior node] ──Feed──> L2 ──Stream──> array
          ~160 ns/tile/engine           one hop per node                    130–260 ns

   WITH PRELOAD: the harness puts the tile in its node's L3 slot before cycle 0

   harness ──preload (t = 0, no event, no credit)──> L3[node] ──Feed──> L2 ──Stream──> array
                                                       │
                                                       └─ slot owned by no channel; its last read
                                                          frees it and returns no credit
```

A preload is a **declaration of the program**, not an action of a process. It names a tile, an L3
slot and the residency's reads, like a Load's `to` and `reads`, and has no channel, no process and
no time of its own. Every level seeds it at reset:

```
                     ┌───────────────── DistributedProgram ──────────────────┐
                     │ operands  channels  preloads  processes  actions      │
                     └──────────────────────────┬────────────────────────────┘
                                                │ seeded at reset, before the first action
     ┌──────────────┬──────────────┬────────────┴─┬──────────────┬─────────────────┐
     ▼              ▼              ▼              ▼              ▼                 ▼
 ActionValues    L-T1 slots    L-T2 held     L-CA MeshSlots   tile-op trace    D4 Demand
 ::reset fill    live_[s]=0    held[s]=tile  ::place(padded)  L3_LOAD v0       writes[s]
 (L-B values)    hold Seeded                 before recorders  (replayed)       writer "preload"
```

## 3. Design

### 3.1 The statement

```
tensor A[128, 128] int8 in;
...
channel fa0 : bm.a[0] -> ct[0] slots 0;
preload A[0,0] to l3[0]:0 reads 1;      // after the channels, before the processes
preload A[0,1] to l3[0]:1 reads 1;
preload B[0,0] to l3[0]:2 reads 1;
...
process bm.a[0] { feed A[0,0] from l3[0]:0 to ct[0]:0 via fa0; ... }
```

`reads n` means what it means on a Load: the n-th read frees the slot, and `reads 0` holds the
tile to the end of the program.

```cpp
// include/sw/kpu/program/csp/distributed.hpp
// A tile in an L3 slot before the run starts, as if its Load had finished at time 0. Harness-only:
// no DRAM read, no channel, no credit. The last of its reads frees the slot, and no producer is
// credited, so nothing may write the slot again (validate_structure refuses it).
struct MeshPreload {
    TileCoord tile;                 // an `in` or `inout` operand's tile
    SlotRef to;                     // an L3 slot (to.pool == L3)
    std::uint32_t reads = 1;        // 0: held to the end
    int line = 0;                   // the source line, for messages
};

struct DistributedProgram {
    std::vector<MeshOperand> operands;
    std::vector<MeshChannel> channels;
    std::vector<MeshPreload> preloads;     // new: seeded by every level at reset
    std::vector<MeshProcess> processes;
    std::vector<MeshAction> actions;
};
```

**WRONG:** a new `MeshAction::Kind::Preload` in a `dma` process.

- It would need a process to run in (`validate_structure` refuses an action that is in no process).
- It would appear in `executed()`, in the `.dflow` steps (`dflow7_step_kinds`, M7) and in L-T1's spans.
- It would add a case to eight exhaustive switches.
- It would imply that a DMA engine performs it, which it does not: no engine ever touches the tile.

**CORRECT:** a declaration, seeded at reset. No step, no event, no switch. The record says
explicitly where the tile came from, through its residency (writer none, arrival 0).

### 3.2 The rules (`validate_structure`, `check_distributed`)

| Rule | What it refuses | Why |
|---|---|---|
| P1 operand | a preload of a `temp` or `out` operand's tile, or a tile outside the operand | only the program's inputs have values before the run |
| P2 pool | a preload into anything but an L3 slot, or a slot past `l3_per_tile` | L2 and L1 are filled by the BlockMover and the Streamer, never by the harness |
| P3 one owner | a preload into a slot that a channel owns, or into a slot another preload names | the slot's credit is held by a producer from the start (`dma_engine.hpp:146`, `l3_node.hpp:180`): its Load or Push would fire at once into a live slot at L-CA, while L-B waits, and the levels would disagree |
| P4 never rewritten | any action that writes a preloaded slot | a freed preloaded slot returns no credit (`mesh_slots.hpp:223`), so a write into it could never be granted |
| D4 | the preload is a write of its slot in `Demand` (writer `preload`) | so "read but nothing writes it" and the read counts hold as for a Load |

### 3.3 Each level

| Level | Where | What the preload does |
|---|---|---|
| L-B values | `ActionValues::reset` (`action_values.hpp:72`) | `fill(p.to, p.tile, extract_tile(op, i, j), p.reads)` from the inputs, after the slots are cleared. L-T1 and L-T2 get it too, through `apply_timed` |
| tile-op trace | `distributed_tileops` (`distributed_tileops.hpp`, before the walk) | an `L3_LOAD` op at DRAM version 0 and a `live` entry, so `TileProgramReference` replays it like a Load |
| L-T1 | `DistributedTransactional::reset` | `live_[to] = {ready 0}`; its hold carries `Residency::Seeded` (`tile_flow_record.hpp:162`, set for the first time), which TF9 already accepts |
| L-T2 | `DistributedResource::decompose` | `held[to] = tile` before the walk; no leg |
| L-CA | `plan_distributed`, `run_distributed` | the plan interns each preload's tile key and lists it. After `DmmMachine` is built and before `hooks->before` attaches the recorders, `m.node(n).l3().place(slot, key, bytes, reads)`, the bytes padded to `tile_bytes` |
| L-CA end check | `run_distributed.hpp:1488` | unchanged: a preloaded slot matches L-B's as any slot does |

```cpp
// WRONG: placing the bytes unpadded. A feed reads bytes_of(tile), padded to 64-byte beats, and
// MeshSlots refuses a read past tile_bytes (mesh_slots.hpp:329).
m.node(n).l3().place(slot, key, DistributedLayout::bytes(t, w), reads);

// CORRECT: the same padded bytes a DMA Load would have written.
m.node(n).l3().place(slot, key, layout.padded_bytes(t, w), reads);
```

### 3.4 The records and their checks

- **`.dflow`:** no step and no event. The preloaded residency is written as any other
  (`residencies.bin`: writer `kNone64`, arrive 0, ready 0). R1 and C1 already accept a residency
  with no writer. The manifest gains `"preloads": n`, so a reader knows what a writerless
  residency means.
- **The chain check** (`kpu_debug/machine.py:1022`, `tools/trace/chain_check.py`): a backward end
  is complete at a DMA Load from DRAM, **or** at a feed out of an L3 slot whose residency has no
  writer and arrives at 0, matched to a preload the manifest declares. The report names it
  `preload`, never `DMA`.
- **`.tflow`:** the hold's `Seeded` flag (above).
- **The views:** the Station view's L3 at t = 0 shows the tile, from the residencies, in a colour
  marked `preloaded`. The occupancy page draws the slot as held from 0. The event-built views
  show no event for it, which is the truth.
- **`.mflow` and `aflow`:** untouched. No DRAM request is made, and the array's activity is unchanged.

### 3.5 The generator

`kpu-csp-gen --algo matmul --preload` (a flag without a value; `--l3` is taken):

- Every A and B tile a node feeds gets a preload into a slot of that node's own: `a * Kt` A slots
  and `Kt * b` B slots, no round robin (a freed preloaded slot is never refilled). The capacity
  check counts them. On `kpu_dmm_2x2` at 128³, each node needs 4 of its 16 slots, plus C's 2.
- The A and B loads and the east and south pushes are not emitted, and neither are their channels
  (`in*`, `a*to*`, `b*to*`), or D3 would refuse them as unused.
- A preload's reads are the node's feeds of that tile; there is no push onward.
- Init and epilogue-vector tiles are preloaded the same way, when the program has them.
- The C tiles' drain north and the stores are unchanged: the result path still runs.

## 4. Implementation Steps

Each step is one PR, with its tests, and each leaves every level running every program.

1. **The language, the checks and L-B** (`distributed.hpp`, `lang/distributed_text.hpp`,
   `distributed_check.hpp`, `action_values.hpp`, `distributed_tileops.hpp`):
   - `MeshPreload` and its parse and print, so the text round-trips;
   - P1 to P4 and the D4 write;
   - the `ActionValues` seeding and the tile-op trace's `L3_LOAD`.
   Tests: `tests/program/test_csp_preload.cpp` covers a hand-written 1x1 and 2x2 program, the
   round trip, each refusal, L-B's values against the loaded program's, and `check_tileops`.
2. **L-T1 and L-T2** (`distributed_transactional.hpp`, `distributed_resource.hpp`,
   `src/program/tile_flow_record.cpp`): seeding, the `Seeded` hold, and the values through
   `apply_timed`. Tests: the same programs time with their first feed at 0; `tflow_check` passes.
3. **L-CA and the records** (`run_distributed.hpp`, `machine_dflow.hpp`, `dflow_mesh.cpp`,
   `kpu_debug/machine.py`, `chain_check.py`, the Station view's L3 colour):
   - the plan's preload list and `place()`;
   - the manifest's count;
   - the chain rule's preload end.
   Tests: `tests/cycle/test_cycle_preload.cpp` checks L-CA bit-equal to L-B and the first BlockMove
   at its own cost from 0; `dflow_mesh_check` and `chain_check` pass on the run, and the chain
   check's new end is mutation-tested.
4. **The generator and the demo** (`gen/distributed_gemm.hpp`, `tools/csp-gen/csp_gen.cpp`, the
   machine-run guide): `--preload`, its capacity refusal, and a deck test that runs the 2x2 128³
   at every level. Then the 2x2 run's `aflow/`, rendered with `aflow_wavefront.py`, with the four
   arrays' first-call clocks in the PR.

## 5. Verification

```bash
cmake --build --preset release
cd build && ctest -R "csp_preload|cycle_preload|csp_gen|distributed|run_distributed|chain|station_view" --output-on-failure

kpu-csp-gen --algo matmul --preload --size 128 --tile 64 \
  --target tests/program/deploy/kpu_dmm_2x2.json -o mm2x2p.dcsp
kpu-run mm2x2p.dcsp --target tests/program/deploy/kpu_dmm_2x2.json --level all --run-dir r2x2p --aflow on
python3 tools/trace/dflow_mesh_check.py r2x2p/dflow
python3 tools/trace/chain_check.py r2x2p
```

Expected:

- every level's values equal L-B's, bit-equal at L-CA, and the tile-op trace replays;
- no DMA Load in the run's `.mflow` (stores only), and the chains end at preloads;
- the four nodes' first STREAM within one BlockMove's cost of each other (about 130 to 260 ns, from
  the cycle the feed starts), instead of the 442 to 626 ns spread today.

## 6. Key Invariants

- **One program, every level.** A preload is seeded by L-B, L-T1, L-T2 and L-CA alike. No level
  skips it, and no level invents one.
- **Harness-only, and said so.** No record shows a preload as a DMA Load or as any event. The
  residency's missing writer and the manifest's count are the only marks, and the chain check
  accepts the end only when the program declares it.
- **Values come from the inputs.** A preloaded tile holds exactly what its Load would have written
  (padded the same way), so the end-of-run checks are unchanged.
- **A preloaded slot has one residency.** No channel owns it and no action writes it, so no credit
  is ever outstanding for it, and the machine cannot write into a live slot.
- **No cache semantics.** A preload is a placement before the run: the tile flows downstream
  from L3 once, under the same credits as a loaded tile.

## 7. Decisions and Questions

| # | Question | Recommendation |
|---|---|---|
| Q1 | A declaration, or an action kind? | A declaration (§3.1): no step, no switch, no process |
| Q2 | Can a preloaded slot be refilled after its last read? | No (P4). A refill needs a producer holding the slot's credit, which a preload has not. A schedule that reuses the slot loads into it instead |
| Q3 | Preload into L2 too, so a node's second call need not wait on its BlockMove? | Not here. L2 is filled by the BlockMover, and holding both K tiles in L2 is a schedule change, the follow-up named in #1057 |
| Q4 | A barrier, so the nodes start on one clock exactly? | Not here. Measure the start skew first (§5) |
