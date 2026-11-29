# The DMA engine's gather and scatter, and its write-drain policy, at L-CA

**Date:** 2026-11-29
**Status:** Design (for the user's review: §7 lists the decisions it asks for)
**Issue:** #618 (P4 at L-CA); P4's program form is #616's

## 1. Problem Statement

P4 (embedding lookup and its write-back) is one of the two pattern classes L-CA does not run.
`run_distributed`'s `unsupported()` refuses it: "a gather or scatter (run-time indices at the DMA, not
yet at L-CA)".

The program already says what P4 does. A level-2 `load G[i,j] gather E by idx` fills G's tile row
k from row `idx[r0 + k]` of the table E, where r0 is the tile's first row. A `store Z[i,j] scatter W
by jdx` writes Z's tile row k to row `jdx[r0 + k]` of W. L-B executes both
(`distributed_behavioral.hpp`), and refuses an index outside the table.

The indices are **run-time data**: they live in DRAM, and nothing on the mesh depends on them
(`distributed_gather.hpp`, decision 2 of `distributed-csp-programs.md`). The mesh moves G and Z as
whole tiles in a static pattern. Only the DMA engine reads the indices, and turns them into DRAM
addresses.

The cycle core's DMA engine (`cycle/memory/dma_engine.hpp`) cannot do this today:
- an `L3Action` Load or Store is **one contiguous range**, `dram_address` to `+bytes`, in 64-byte
  bursts;
- the engine never reads data that decides an address.

The user's decision, 2026-11-29: **the DMA must be able to gather and scatter.**

Also decided by the user, and on the same engine: **the write-drain policy** (§3.5). It replaces the
store path's current rule, that a Store waits behind every Load before it. That rule is the stall
CodeRabbit found twice on #663, and the planner refuses the stalling orders for now.

## 2. Architecture

```
             DRAM (one LPDDR5 channel per engine)
               ▲  requests            │ responses
               │                      ▼
 ┌─────────────┴──────────────────────────────────────────────────────┐
 │ DmaEngine                                                          │
 │                                                                    │
 │  program (L3Actions, in order)                                     │
 │    Load   ─────────────────────────────┐                           │
 │    Load gather  ──► INDEX FETCH ──► index buffer ──► ROW BURSTS ─┐ │
 │    Store  ─────────────────────────────┐                         │ │
 │    Store scatter ─► INDEX FETCH ──► index buffer ──► ROW WRITES ┐│ │
 │                                                                 ││ │
 │  ┌─────────────────────── burst arbiter ───────────────────────┐││ │
 │  │ reads (Loads' and index fetches') first, until              │◄┘│ │
 │  │   ≥ 4 writes are pending, or no read for N clocks (§3.5);   │◄─┘ │
 │  │ then writes, until none are pending                         │    │
 │  └─────────────────────────────────────────────────────────────┘    │
 │        ▲ staged Store beats (store buffer)    │ Load beats          │
 └────────┼──────────────────────────────────────┼─────────────────────┘
          │                                      ▼
     DmaPort ◄──── periphery ring ◄── mesh     DmaPort ──► periphery ring ──► mesh
```

A gather is two phases on one command:
1. **Index fetch:** the engine reads the tile's indices from DRAM into a per-command index buffer.
2. **Row bursts:** for each row k, it reads (gather) or writes (scatter) at the address
   `base + idx[k] * row_stride + column offset`.

The mesh still sees a tile: a gather's beats reach L3 in the tile's row order, and a scatter's come
from L3 the same way.

## 3. Design

### 3.1 The action: a row map instead of a range

```cpp
// WRONG: the planner reads the index vector out of the DRAM image and emits one Load per row (or a
// row-address list). The addresses would then be compile-time data: the engine never reads an index,
// and a program whose indices an earlier Store computes would load stale rows.
for (k ...) program.push_back(l3_load(slot, E_base + idx[k] * stride, row_bytes));

// CORRECT: the action names where the indices are; the engine reads them at run time.
struct L3Action {
    ...
    // A gather (Load) or scatter (Store): row k of the tile is at
    //   table + index[k] * row_stride + column_offset,
    // where index[k] is the int32 at index_address + 4k, read from DRAM by the engine.
    struct RowMap {
        std::uint64_t index_address = 0;   // idx[r0], in DRAM
        std::uint64_t table = 0;           // the table's (E's, W's) first row
        std::uint32_t table_rows = 0;      // its rows: an index at or past it is refused
        std::uint32_t row_stride = 0;      // bytes between its rows
        std::uint32_t column_offset = 0;   // the tile's first column, in bytes into a row
        std::uint32_t row_bytes = 0;       // the tile's row
        std::uint32_t rows = 0;            // the tile's rows; rows * row_bytes == bytes
    };
    std::optional<RowMap> rows;            // Load and Store only
};
```

`plan_distributed` fills `RowMap` from `DistributedLayout`: the base addresses and strides of E or W,
and idx or jdx. It never reads the indices themselves.

### 3.2 The engine: index fetch, then row bursts

**Index fetch.**
- A gathering or scattering command, once started, first reads `ceil(4 · rows / 64)` bursts of
  indices into its index buffer: 16 rows' indices are one burst.
- These are ordinary reads in the read window. They are ordered after any earlier Store that
  writes those bytes (§3.3), so indices an earlier Store computed are read after it writes them.
- **An index is checked as it lands.** An index of 0 up to `table_rows - 1` is accepted. Anything
  else stops the run as a `DmaFault` naming the command, the row and the value, as L-B refuses it.

**Row bursts.**
- **The first phase handles only rows that are whole, aligned bursts:** `row_bytes` a multiple of 64,
  with `column_offset` and `row_stride` also multiples of 64. P4's rows (16 fp32 values, 64 bytes)
  qualify. Anything else is refused at construction, naming it (§7 Q3).
- A gather's row k is `row_bytes / 64` read bursts. Each beat lands in L3 at its tile offset
  `k · row_bytes + j · 64`, so the L3 sees the same tile as for a Load.
- A scatter's staged beat at tile offset o is a write to row `o / row_bytes`'s address. That write
  can be sent only once row k's index has landed.

### 3.3 Order: addresses are per burst now

`ordered_after()` keeps the engine's DRAM order rules:
- a Load reads what Stores before it wrote;
- a Store never overwrites bytes an earlier Load has yet to read;
- two Stores land in order.

Today it tests whether an address falls in a command's range `[dram_address, +bytes)`. With
gathers and scatters, a command's footprint is a list of bursts, which is known once its indices have
landed. So:

```cpp
// Each command's footprint: the bursts it reads or writes, with whether each is done.
//   a plain Load or Store: its range, as today
//   a gather or scatter:   its index bursts (reads), then its row bursts, known once their index lands
// A row burst whose index has not landed is unknown: a later command whose burst might be it waits.
[[nodiscard]] bool ordered_after(std::size_t position, std::uint64_t address, bool write) const;
```

- **Unknown is conservative.** While a scatter's indices are still in flight, a later read or write
  to the scatter's table waits. One to any other address does not.
- **Repeated indices.** If a scatter names one row twice, its later row lands last, as in L-B, where
  row k + 1 overwrites row k. The engine sends a scatter's writes to one address in row order.
- **Gather and scatter on one table** (read the rows, write them back) are ordered by the same rule,
  burst by burst.

### 3.4 The planner and the runner

- `unsupported()` stops refusing a Load or Store with `rows`, and refuses only what §3.2 refuses.
- `plan_distributed` emits a Load with a `RowMap` for `gather E by idx`, and a Store with one for
  `scatter W by jdx`.
- The index vectors are inputs in DRAM, laid out as every other operand.
- G and Z are `temp`, so they have no DRAM image. The checks compare W, the slots and the stores
  with L-B's.

### 3.5 The write-drain policy (the user's, 2026-11-29)

An LPDDR5 data bus pays a turnaround bubble each time it switches from reads to writes or back
(tWTR, tRTW). It is customary to batch writes:

```
reads have priority                                       (READ mode)
  switch to WRITE mode when  pending writes >= 4
                         or  no read has been waiting for N clocks   (N: 4 bits, programmable)
writes have priority until no write is pending            (WRITE mode, §7 Q5)
  then back to READ mode
```

- **Where it lives:** the DMA engine's burst arbiter (step 5 in `send_burst`). Each engine owns its
  own channel, so the engine is the one requester whose order the channel sees. The LPDDR5
  controller's FR-FCFS then reorders within the batch it is given.
- **Configuration:** the threshold and N are fields of `DmaEngine::Config`, and of the deck's
  `memory.dma`: `write_batch` (default 4) and `read_idle_clocks` (default 0, 4 bits).
- **What it changes about Stores.** A Store needs no credit, so it **starts as soon as it is
  reached, past a Load waiting for its slot credit.** Its staged beats are then writes the arbiter can
  send.
  - This is the engine-side fix for #663's stall.
  - The planner's two refusals added on #663 come out: a Load after a Store with two or more senders,
    and a Load into a slot pushed to an engine.
  - The WAR rule (§3.3: a Store never overwrites bytes an earlier Load has yet to read) now also
    covers **earlier Loads not yet started**. A Store whose bytes an unstarted Load will read waits
    for it, as P9's inout tile needs.

```cpp
// WRONG: a Store starts only when every command before it has, so a credit-waiting Load holds it,
// and with it every beat in the store buffer (the #663 stall).
if (next_ < commands_.size() && can_start(commands_[next_])) start(next_++);

// CORRECT: commands start in order, except that a Store passes a Load waiting for its credit.
// Address order is still kept, by ordered_after(), over started and unstarted commands alike.
```

## 4. Implementation Steps

Each step is one PR through the CI and CodeRabbit loop. Steps 1 and 2 are P4.

1. **The engine's gather and scatter** (`cycle/memory/l3_program.hpp`, `dma_engine.hpp`;
   `tests/cycle/test_cycle_dma_engine.cpp`):
   - `L3Action::rows` and the `RowMap` checks at construction;
   - the index fetch into a per-command index buffer, with the index-range fault;
   - row bursts for gathers, and indexed writes for scatters;
   - `ordered_after()` per burst, with unknown rows conservative;
   - a counter for index bursts, and events (`memory_events.hpp`) for the index fetch.
2. **P4 at L-CA** (`cycle/system/run_distributed.hpp`; `tests/cycle/test_cycle_run_distributed.cpp`):
   - the `RowMap` from `DistributedLayout`;
   - `unsupported()` narrowed;
   - P4 on the 1×1, 2×2 and 4×4 decks, matching L-B word for word.
3. **The write-drain policy** (`dma_engine.hpp`, `deployment_spec`, the decks):
   - the arbiter's READ and WRITE modes;
   - Stores starting past a waiting Load, with WAR over unstarted Loads;
   - #663's two planner refusals removed.
4. **The third lane** (P2's two-halo passes, the user's 2026-11-29): the L1 vector buffer gets a
   lane C, and `box3h_we` and `box3v_ns` run on the 4×4 deck.

P8's fp32 GEMM (fp32 × fp32 accumulating in fp32; an fp16 GEMM is fp16 × fp16 accumulating in fp32)
gets its own plan, since it is the PE array's number system.

## 5. Verification

```bash
cmake --build build -j<load> && cmake --build build_clang -j<load>
build/tests/cycle/test_cycle_dma_engine "[gather]"      # step 1
build/tests/cycle/test_cycle_run_distributed "*P4*"     # step 2
cd build && ctest -L cycle && ctest                      # every step, gcc and clang
```

**Step 1, engine unit tests against a byte image:**
- a gather of rows in a shuffled order lands the right rows in L3;
- a scatter with a repeated index leaves the later row;
- an index of `table_rows` or -1 is a `DmaFault` naming the row;
- a gather after a Store that writes its index vector reads the new indices;
- a gather after a Store to one of its rows reads the stored row;
- mutants fail: ignoring the index, dropping the order check, sending a repeated row out of order.

**Step 2:** P4 matches L-B word for word on all three decks, and so does a P4 whose idx has repeats
and whose jdx is a permutation.

**Step 3:**
- the arbiter's mode switches at 4 pending writes, and after N idle read clocks, for N = 0 and 15;
- #663's two stalling programs now run instead of being refused;
- a test counts read-to-write switches to show writes are batched.

## 6. Key Invariants

- **The indices stay at the DMA.** No program, planner or mesh component reads an index; only the
  engine does, from DRAM, at run time.
- **The engine's DRAM order rules hold burst by burst.** A read sees every earlier write to its
  bytes, a write never overwrites bytes an earlier read has yet to take, and two writes to one byte
  land in program order, rows within a scatter included.
- **An index outside the table is a fault, never a wrapped or clamped address.**
- **The L3 sees a tile:** a gather's beats arrive at the same offsets a Load's would.
- **No Store waits for a credit** (step 3), so the store buffer always drains.

## 7. Decisions for the user

| # | Question | Recommendation |
|---|---|---|
| Q1 | Who reads the indices: the engine from DRAM (§3.2), or a separate Fill into an engine index register the program issues? | **The engine, from DRAM.** It is the only form in which indices an earlier Store computed (a top-k, a sort) are read in order, and it keeps the program a tile pattern. |
| Q2 | When are a command's indices fetched: when it starts (as §3.2), or prefetched for the next gather while the current one's rows stream? | **When it starts, for the first phase.** Measure the bubble on P4, then decide on prefetch. |
| Q3 | Rows smaller than a burst (int8 or fp16 rows under 64 bytes; columns not burst-aligned): refuse them (§3.2), or do them now? Doing them needs LPDDR5's write data mask for a scatter (the channel has none today), or a read-modify-write. | **Refuse in the first phase, then add the data mask** to the channel as its own step. A read-modify-write would make a scatter's partial row a read, and two scatters to one burst a race. |
| Q4 | An index outside the table: a fault that stops the run (as L-B), or a defined behavior (skip the row, zero it)? | **A fault, naming the row and the value.** |
| Q5 | The write-drain policy: does WRITE mode drain until no write is pending, or to a low watermark? Is the threshold fixed at 4 or programmable (4 to 8)? And "N from 0 to 16 in 4 bits" holds 0 to 15: is 15 the limit, or 1 to 16 with N - 1 stored? | **Drain to empty; a programmable threshold of 4 to 8, default 4; N from 0 to 15, default 0.** |
| Q6 | Where the policy lives: the DMA engine's arbiter (§3.5), or the LPDDR5 controller's scheduler? | **The DMA engine.** It owns its channel, and the policy is the requester's batching. The controller keeps FR-FCFS within a batch. |
