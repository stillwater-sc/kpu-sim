# L-T2 on csp 2: the resource-transactional level (#283)

**Date:** 2026-12-13
**Status:** In Progress (steps 1 and 2: `csp/distributed_resource.hpp`; step 3: `kpu-run`, `--level`, the example and the guide; step 4: the ordering contract, in `test_csp2_lt2`; step 5: `csp/distributed_step.hpp`, `VirtualPlatform::step_mesh_begin`)

v0.11.0's exit criterion (`roadmap-to-v1.md`): **L-T2 runs every program L-T1 runs, with values bit-equal to
L-B's, and per-resource read/write/push events in the spatial viewer.** This plan covers the first two parts.
The viewer is #286, which reads the record this plan defines.

## 1. Problem Statement

L-T2 is the only level with no implementation. `VirtualPlatform::run_mesh` throws at
`ExecutionLevel::ResourceTransactional` ("L-T2 does not exist yet (#283)"), and `kpu-run` runs L-B, L-T1 and
L-CA.

#283 was filed before csp 2. Its text names the retired flat stack: `TileProgramReference`,
`TileTransactionExecutor`, `IInterpreter`, `ConcurrentTimingExecutor`. Two of its premises have since changed:

- **#281 is done by the format.** #281 asked for explicit processes and channels, so that L-T2 would not
  re-infer which resource owns a transaction. A csp 2 program already names every process (`dma[..]`,
  `bm.a[n]`, `bm.N[n]`, ...), every channel and every slot. The one implicit process is the Streamer, and its
  legs follow from each call's operands (the user's D1). L-T2 needs nothing more from the program.
- **L-T1 now computes values in its own timed order (#795).** `ActionValues` (#865) and
  `DistributedTransactional::apply_timed` (#866) are the value machinery L-T2 reuses. L-T2 adds no value code.

What L-T1 cannot answer, and L-T2 must (ADR 0002 §2.2): **where is the bandwidth or occupancy bottleneck?**
L-T1 moves a whole tile as one leg on one lane. It cannot see that two feeds on one node contend for an L3 bank,
that a DMA load and a DMA store share the DRAM channel, or that a hop waits for a NoC link. L-T2 splits each leg
into the transactions the resources perform, and queues each transaction on its own resource.

## 2. Architecture

```
                         one csp 2 program (DistributedProgram)
                                        │
                     ┌──────────────────┴────────────────────┐
                     ▼                                       │
        L-B  DistributedBehavioral ── executed() ──┐         │
             ActionValues (the oracle)             │         │
                                                   ▼         ▼
        L-T1 DistributedTransactional      L-T2 DistributedResource   (NEW)
             one leg per tile move,             │
             one lane per process               ├─ decompose(action) → [ResourceTxn]   (§3.2)
                                                │     every txn: one resource, one verb
                                                │     from §3.3: read | write | push
                                                ├─ schedule: one queue per resource    (§3.3)
                                                │     memory, DMA engine, L3 bank,  
                                                │     L3 port, BlockMover, L2 bank,
                                                │     Streamer, fabric, NoC link
                                                ├─ spans(): each action's main leg     (§3.4)
                                                │     first txn start .. last txn finish
                                                └─ apply_timed(ActionValues, spans)    (#866, reused)
                                                          │
                                                          ▼
                                   value_differences(L-T2, L-B): bit for bit
                                                          │
        L-CA run_machine (the mesh machine) ◄─ calibrates ┘  (later: §4 step 6)
```

The level sits beside L-T1, not on top of it. Both take L-B's executed order and the device, and both hand their
spans to the same `apply_timed`. L-T2 is a finer **decomposition** of the same legs, as ADR 0002 §2.2 says, not a
different program.

## 3. Design

### 3.1 The resources, from the deployment

The resources and their rates come from the system spec that L-CA already reads (`kpu_dmm_1x1.json`), not
from new fields. A resource L-T2 cannot rate from the spec is an error, not a default (ADR 0002 §2.3.4: a gap is
the program's or the spec's, never the interpreter's).

| Resource | Instance | Verbs | Spec source |
|---|---|---|---|
| Memory | per controller, one port per channel | `read`, `write` | `memory.dram` (channels, burst bytes, data rate) |
| DMA engine | per controller × engine | `read`, `write` | `memory.dma.bytes_per_cycle` |
| L3 bank | per node × bank, `bank = slot mod banks` (as `mesh_slots.hpp`) | `read`, `write` | `l3_tile.banks`, `bank_ports` |
| BlockMover | per node, each named mover (`bm.a`, `bm.b`, `bm.x`, `bm.c`, `bm.N/E/S/W`) | `read`, `write` | `l3_tile.block_movers.bytes_per_cycle` |
| NoC link | per directed neighbour pair | `read`, `write` | `noc.link_bytes_per_cycle` |
| L2 bank | per node × bank | `read`, `write` | `compute_tile.l2.banks` |
| Streamer | per node × streamer | `read`, `write` | `compute_tile.streamers` |
| Compute tile | per node | **`push` only** | `compute_tile.fabric` |

```cpp
// WRONG: a verb set per device. The fabric could be read, and every new device grows a case.
struct Txn { std::string device; std::string op; };          // "cf", "drain_read"

// CORRECT: the closed vocabulary of ADR 0002 §3.3, by construction.
enum class Verb : std::uint8_t { Read, Write, Push };
enum class ResourceKind : std::uint8_t { Memory, DmaEngine, L3Bank, BlockMover, NocLink, L2Bank, Streamer, Fabric };
constexpr bool allowed(ResourceKind k, Verb v) {
    return k == ResourceKind::Fabric ? v == Verb::Push : v != Verb::Push;
}
struct ResourceTxn {
    std::size_t action;        // the program action it belongs to: one action, many txns
    Leg leg;                   // L-T1's leg it refines (the same enum, so the two levels join)
    ResourceId resource;       // {kind, node, index}
    Verb verb;
    TileCoord tile;
    std::uint32_t block, blocks;   // which block of the tile's bytes, of how many
    std::uint64_t bytes;
};
// A ResourceTxn is only made through make_txn(), which throws on !allowed(kind, verb). The rule that no transaction
// reads the fabric is therefore a property of the type, which a test checks for every program in the corpus.
```

### 3.2 Decomposition: each leg becomes the transactions its resources perform

A leg moves a tile in **blocks**. A transaction moves one block across one resource. "A span always contains
all of its hops" (ADR 0002 §3.3): every leg keeps every resource on its path.

| L-T1 leg | L-T2 transactions, per block, in order |
|---|---|
| Load (DRAM→L3) | memory `read` → DMA engine `write` → L3 bank `write` |
| Feed (L3→L2), Drain (L2→L3), Push (to a slot) | source bank `read` → BlockMover `write` → destination bank `write` |
| Hop (L3→L3, another node) | L3 bank `read` → BlockMover `write` → NoC link `write` → the neighbour's L3 bank `write` |
| Push (L3→DMA buffer) | L3 bank `read` → BlockMover `write` → DMA engine `read` (into its store buffer) |
| Store (buffer→DRAM) | DMA engine `write` → memory `write` |
| Stream (L2→L1, a call's operand) | L2 bank `read` → Streamer `write` → fabric `push` (in) |
| Compute | fabric `push`: one transaction per call, timed as L-T1 times the chain |
| DrainOut (L1→L2, a call's result) | fabric `push` (out) → Streamer `write` → L2 bank `write` |

What a verb means (step 1): a memory or bank `read`s a block out and `write`s one in; a mover (BlockMover,
Streamer, NoC link) `write`s a block on, and `read`s a side operand in; a DMA engine `read`s a block from the mesh
into its store buffer and `write`s one on. Each resource appears once on a path.

**Side operands** are their own legs, read into the mover that uses them: a drain's or push's epilogue operands
and a permuted feed's pivot (bank `read` → BlockMover `read`), and a call's operands it does not stream, an
epilogue's (applied by the Combiner on the result path) and a laswp's pivot (L2 bank `read` → Streamer `read`).

**The DRAM is its controller's channels**, one port each, not its banks and pages. Those, and the periphery ring a
DMA flow crosses, are L-CA's, which calibrates L-T2 (step 6).

**A `Drain` is observably a push followed by writes** (#283's definition of done): the DrainOut row starts with
the fabric's `push` out, and no row reads the fabric.

Blocks pipeline. Block *k*'s `write` at the next resource may start once block *k*'s `read` has finished, and
need not wait for block *k+1*. A leg's time is therefore set by its slowest resource plus the pipeline's fill,
not by the sum of its resources. When nothing contends, L-T2's leg time comes close to L-T1's
`bytes / rate`, and the difference is the fill.

### 3.3 The schedule: one queue per resource

L-T1's rules stay as they are: a dependency in L-B's order, a slot's credit, a process issuing in order, and a
store buffer's credit. L-T2 applies them at the **action** level, then adds one rule at the **transaction**
level:

- A resource serves `ports` transactions at a time (a bank's `bank_ports`; one for a mover, an engine, a link or
  a streamer lane). A transaction starts at the latest of: its predecessor in the leg's chain has finished, and
  its resource has a free port.
- Ties go to the earlier action in L-B's executed order. The schedule is deterministic, and the comparison
  with L-T1 (§5) is reproducible.

This is a list schedule over transactions, as L-T1's is over legs. It is not a discrete-event simulation with
time-varying arbitration. That is L-CA's job, and the reason L-CA is the calibration.

```cpp
// WRONG: a pooled resource. Two feeds on node 0 from slots 0 and 4 (both bank 0) would not contend.
Cycle l3_free[node];

// CORRECT: the bank is the unit of contention, as in mesh_slots.hpp.
std::map<ResourceId, std::vector<Cycle>> free_at;   // one entry per port of the resource
```

**As built (step 2).** `DistributedResource` derives from L-T1's `DistributedTransactional`, which applies
every action-level rule and asks a virtual `place(action, leg, tile, earliest, duration)` where each leg runs. L-T1
answers `[earliest, earliest + duration)`. L-T2 runs the leg's transactions from `earliest`. So the two levels
cannot disagree on a rule, only on a leg's time. Further choices:

- **Rates in KPU cycles:** a DRAM channel is `data_rate_mtps × width / 8` bytes a µs. An L3 bank moves a beat a
  cycle, and an L2 bank a row a cycle of its own clock. The clocks are L-CA's defaults (`kpu_ghz` 1.0, `l2_ghz`
  0.25, `Lt2Clocks`), since the spec declares neither. Times are fractional inside a leg, and a leg's start and
  finish round out to whole cycles.
- **The compute tile** is not decomposed. Its compute holds `cf[n]` for L-T1's duration (the chain model), and
  its pushes of a stream or a drain-out take no time of their own, since the Streamer's rate governs them.
- **No backfill:** legs take their resources in L-B's order, so a later leg does not fill an earlier gap.
- **Side reads first:** a mover writes a permuted tile, or one with an epilogue, only once it holds the pivot or
  the operands, so a leg's side reads run before its tile's blocks. A call's side reads, for the Combiner, run
  beside its compute.

### 3.4 Values: #866's machinery, unchanged

Each action's span is its **main leg**: the first transaction's start to the last transaction's finish. The main
leg is the one #866 uses, any leg but Stream and DrainOut. `apply_timed(v, p, inputs, spans)` then checks and
applies each action exactly as it does for L-T1, and `value_differences` compares the result with L-B's, bit for
bit. The only change to #866's code is that `apply_timed` takes the level's name for its messages, so that a
failure says "L-T2's schedule starts ..." and not "L-T1's".

Bit equality is the right bar. L-T2 repeats L-B's computation in a different order of time, and the
accumulation order is fixed by the program's WAW order (ADR 0002 §2.3.1).

### 3.5 What a run reports

```cpp
struct Summary {
    Cycle makespan;
    std::size_t actions, transactions;
    std::map<ResourceId, Cycle> busy;              // per resource: the bottleneck question
    std::map<ResourceId, Cycle> waited;            // cycles transactions waited for this resource's ports
    // As built (step 2): DistributedResource::use() gives, per resource, busy, waited, and contended: the part of
    // waited spent behind ANOTHER leg's transaction. A leg's own blocks queueing behind each other (two DRAM channels
    // feeding one DMA engine) is waited, not contended.
};
const std::vector<ResourceTxn>& transactions() const;   // with start/finish: #286's record, and step()'s unit
```

`kpu-run` prints L-T2's makespan, its three busiest resources with their utilization, and the values line
("L-T2's values, applied in its timed order, match L-B's in every slot and in DRAM"). It reports L-T2 as
**uncalibrated**, as L-T1 is.

**Its record (#286's first slice).** With `--run-dir`, `kpu-run` writes `lt2.tflow/`: the run's version-7 tile-flow
record built over L-T2's legs (`record::build_csp2_lt2_record`), plus the resources it timed the run on (manifest
`resources`: name, kind, node, index, ports; every one of the deployment's, and the NoC links the program's hops cross) and the `transaction` table, one row per `transactions()` entry with its
resource, verb, action, leg, tile, decomposed leg (`path`), hop, block, bytes and its fractional `[t0, t1)` and
contention. `tflow_check.py` holds it to TF1–TF14 and to its own TF15 (no resource has more transactions in flight than
ports; only the compute tile pushes), TF16 (a block takes its hops in order, each once) and TF17 (each transaction lies
inside its leg's transit or compute). The tile-flow viewer draws one row per resource. A run of one level removes the
other level's record, so a directory never shows an earlier run's.

## 4. Implementation Steps

Each step is one PR, under ~20 files, with the affected tests in each round.

0. **This plan**, docs-only. With it, #283's text is updated to csp 2 and #281 is closed as done by the format
   (both after the user's approval, §7).
1. **The resources and the decomposition**, untimed. A new `include/sw/kpu/program/csp/distributed_resource.hpp`
   holds `Verb`, `ResourceKind`, `ResourceId`, `ResourceTxn`, `make_txn`, the resource table built from the
   system spec (§3.1), and `decompose(action) → [ResourceTxn]` (§3.2). Tests
   (`tests/program/test_csp2_lt2.cpp`) check that every corpus program decomposes, that every transaction has
   one resource and an allowed verb, that the fabric is never read, that each DrainOut starts with a `push`, and
   that each leg's blocks cover the tile's bytes exactly once per hop.
2. **The schedule and the values.** `DistributedResource::run(p, inputs, executed)`: per-resource queues
   (§3.3), the spans, and `apply_timed` (§3.4). `apply_timed` gains the level's name (a change in
   `distributed_transactional.hpp`). `VirtualPlatform::run_mesh` runs L-T2 where it throws today. The tests are
   #866's agreement set at L-T2: gemm 1×1, 2×2 and 4×4, LU 32 and 64, the fp32 and int8 matmuls, the bias/ReLU
   linear and the nested accumulation. Two contention cases come with their own expected numbers: two feeds in
   one bank wait for each other, and in different banks they overlap. The corpus test requires L-T2's values to
   equal L-B's on every program.
3. **`kpu-run`, the example and the guide.** L-T2 joins a run's levels (`kpu_run.cpp`). Its makespan,
   busiest resources and values line are printed, and a mismatch fails the run (exit 1). The MUST_MATCH patterns
   in `tools/kpu-run/CMakeLists.txt` and `examples/program/run_levels.cpp` gain the L-T2 lines.
   `--level resource-transactional` selects it, which meets #283's first definition-of-done item.
4. **The ordering contract** (ADR 0002 §2.3.3). A test runs L-T1 and L-T2 on the corpus and checks that every
   process issues its actions in the same order at both levels. With no contention configured (one bank per
   slot, enough ports), each leg's L-T2 time must be within the pipeline's fill of L-T1's.
   *As built:* the test runs the agreement set (gemm 1×1, 2×2, 4×4; LU 32, 64 and the bound LU on 2×2; the
   fp32, int8 and epilogue matmuls) and checks three things. Every process issues its legs in the same order at
   both levels, and in L-B's order. No leg is shorter at L-T2 than at L-T1. A leg that waited behind no other
   leg's transaction (`Timed::contended`, new) takes at most its own pipeline: its side operands' reads, then the
   slowest hop's time per block plus the other hops' fill. The bound is L-T2's own bottleneck, not L-T1's rate,
   because the two differ. On the corpus, L-T2's legs take 1× to 4.25× L-T1's, and the slowest hop is often one L-T1
   does not see: a stream is bound by its L2 bank's 250 MHz rows (64 B a cycle, against the Streamer's 256), and a
   load by the DRAM channels. Contention needs no special deck: the record says which legs waited, and 2727 of
   the corpus's 3016 legs did not.
5. **`step()` by transaction.** The VirtualPlatform cursor steps L-T2 one resource transaction at a time
   (ADR 0002 §3.2: "the unit of stepping is the level").
   *As built:* csp 2 had no stepping at any level (the flat stack's `csp_step.hpp` retired with it), so the step
   adds it for csp 2: `csp/distributed_step.hpp`, reached through `VirtualPlatform::step_mesh_begin(h, level)`. L-T2
   steps one transaction a step, by start. An action's values take effect once the steps pass its main leg's
   finish, in `apply_timed`'s order, so stepping to the end leaves L-T2's values, which are L-B's. L-B steps one
   action a step, executed for real (#781's stepper; `kpu-run --step` walks either level). L-T1 and L-CA
   refuse, L-CA's naming #625 (R3; #285, the driver, is closed).
6. **Calibration** (after v0.11.0's exit criterion, or as the user decides). Compare L-T2's per-resource busy
   time with L-CA's `machine_transactions` on the same program, and report the ratio as L-T2's provenance.

#286 (the spatial record and viewer) reads `transactions()` from step 2 on. #284 (the backdoor) is independent
of this plan.

## 5. Verification

```bash
cmake --build build -j12 && cmake --build build_clang -j12
build/tests/program/test_csp2_lt2                       # steps 1-2, 4: decomposition, values, contention, ordering
build/tests/program/test_csp_corpus                     # step 2: L-T2 == L-B on every corpus program
build/tools/kpu-run/kpu-run --program tests/program/csp2/matmul_48x48x48_t16.csp \
    --deploy tests/program/deploy/kpu_dmm_1x1.json      # step 3: the L-T2 lines, exit 0
(cd build && ctest --output-on-failure) ; (cd build_clang && ctest --output-on-failure)
```

Expected:
- every corpus program: "L-T2's values, applied in its timed order, match L-B's in every slot and in DRAM";
- a schedule broken by hand (a feed's first transaction moved before its load's last) fails, naming the action
  and the cycle, as #866's tests do for L-T1;
- the two-feeds-one-bank case shows a nonzero `waited` on that bank, and the two-banks case shows none.

## 6. Key Invariants

1. **Every transaction has exactly one resource and one verb from §3.3.** A fabric transaction is a `push`, and
   no transaction reads the fabric (by type, and checked on the corpus).
2. **Every leg keeps all its hops.** No leg skips a resource on its physical path.
3. **Values are bit-equal to L-B's**, applied in L-T2's own timed order through `ActionValues`.
4. **L-T2 does not contradict L-T1's order.** Per process, actions issue in the same order at both levels.
5. **Credits, not caches.** A transaction waits for its resource's port and its slot's credit. Nothing is
   fetched on demand.
6. **No interpreter special cases.** A resource L-T2 cannot rate from the spec is an error to fix in the spec or
   the program.

## 7. Decisions for the user

1. **The block size.** I recommend 64 bytes, the mesh's beat and the DRAM burst (`kMeshBeatBytes`,
   `burst_bytes`). A 64×64 fp32 tile is then 256 blocks per hop. That is fine for the corpus, and it is also the
   size at which L-CA's banks arbitrate, so calibration compares like with like. The alternative is one row of
   the tile per block: fewer transactions, but bank contention coarser than L-CA's.
2. **Banks are timed at L-T2.** L-CA already arbitrates L3 banks (`mesh_slots.hpp`: `bank = slot mod banks`,
   `bank_ports` per cycle). The placement plan's "banks are untimed (#417)" predates that. I recommend L-T2 time
   L3 and L2 banks the same way, and #417 be updated to say so.
3. **#281 is closed as done by csp 2**, and #283's body is rewritten against csp 2 (its definition of done kept,
   its class names replaced). Nothing is posted on either issue without your go-ahead.
