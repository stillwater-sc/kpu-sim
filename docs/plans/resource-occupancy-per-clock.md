# The resource-occupancy view per clock: L2 banks, L2 slot states, the L1 stream buffers and the Streamer on one axis

**Date:** 2026-12-22
**Status:** In Progress (the decisions, §7, taken 2026-12-22)
**Tracking:** #390 (milestone v0.11.0). Builds on #836 (the `aflow` record and the PE-array view), #879 (the array
schedule view), #962 (the L1 stations) and the occupancy page (`tools/visualization/occupancy/`).

## 1. Problem Statement

#390 asks for every resource of the tile on one clock axis: what occupies it, for whom, and when. Several of its
parts already exist, built after #390 was filed:

| #390 part | Where it is today | State |
|---|---|---|
| Process lanes (DMA, BlockMover, Streamer, compute) and L3/L2 slot lanes, with an overlay of two runs | the occupancy page, from `.dflow` v6 and v7 | built |
| L1 stream buffers: each L2 row's read, return, parallel write and stream; each lane's state per clock | `aflow` `rows` and `lanes`, the array page | built |
| **The L1 stream buffers' accesses on the occupancy page:** each write and read on each buffer's one port, beside the banks | the accesses are in `aflow` (`rows`, `rwords`, `results`); only the array page draws them, one node, no transactions | **missing** |
| The Streamer's commands: each fire and the clock each of its gates held | `aflow` `fires` (v3), the array schedule view | built |
| The fabric's edges, the PE array, the drain north | `aflow` `edges`, `pes` | built |
| The result buffers: each result row's assembly in the phase FIFOs | `aflow` `results`, `rwords`, `fifos` (v4) | built |
| **The L2 banks:** each access, its client, its tile and row, and each conflict | nowhere: L-CA counts it (`L2::BankStats`), no record carries it | **missing** |
| **The L2 slot states** (EMPTY, FILLING, READY, READING), each credit returned and token sent | nowhere: `.dflow` v7 records no credits, so the occupancy page derives a holding's end from the reads | **missing** |
| One page that shows them together | the occupancy page has the transactions and slots; the array page has the clock-level array; neither has both | **missing** |
| The invariants panel, with jump-to-clock | `aflow_check.py` and `dflow_check.py` report to the terminal only | **missing** |
| An RTL run beside a kpu-sim run, aligned by identity | `dflow_rtl_sample.py` writes a hand-made RTL-level `.dflow` v6 (#386): L2 geometry, BlockMover and Streamer rows, credits and tokens; the overlay joins `.dflow`s only | partly |

So the L2 is the gap. It is the resource the schedule depends on most and the one hardest to see:
- four (or 16) banks on a 250 MHz clock serve a 1 GHz array;
- the Streamer's reads must be back by a fixed read delay, so a bank conflict on a Streamer read is the one stall
  the hardware cannot absorb;
- the Combiner's writes go first on the write ports, the BlockMovers write in the ports it leaves free, and the
  Writebacks and partials read in the ports the Streamer leaves.

L-CA already arbitrates all of this every L2 clock (`include/sw/kpu/cycle/compute/l2.hpp`), and keeps only totals.
A run that stalls on a bank tells you how many clocks it lost on which bank, never which access waited for which.

The slot states are the second gap. L-CA's slot pool knows each slot's state every clock (Free, Owned, Ready,
Reading) and each transition's cause. The occupancy page has to guess a v7 holding's end from the last read
(`tools/visualization/occupancy/README.md`), because the record has no credits.

## 2. Architecture

```
   L-CA, one node (run_distributed)                                  the record                  the views
   ┌───────────────────────────────────────────────────────┐
   │ BlockMover ports ──write──►┌──────────── L2 ─────────┐ │
   │ Combiner rows ────write──► │ banks 0..B-1, ports      │ │  L2Observer   ┌─ aflow/ (version 6) ─────┐
   │                            │ concurrency manager      │─┼─────────────► │ node<n>.banks   NEW      │──┐
   │ Streamer reads ◄──read──── │ slot pool: Free/Owned/   │ │               │ node<n>.slots   NEW      │  │
   │ Writebacks, partials ◄──── │   Ready/Reading          │ │               │ rows lanes fires ...     │  │
   │                            └──────────────────────────┘ │ ArrayObserver │ (versions 1-5, as today) │  │
   │ Streamer ──► L1 lanes ──► PE array ──► phase FIFOs ─────┼─────────────► └──────────────────────────┘  │
   └───────────────────────────────────────────────────────┘                  aflow_check.py A20-A25 NEW  │
                                                                                                          ▼
   dflow/ (version 7: steps, events, slots) ───────────────────────────────►  occupancy page: one ps axis
                                                                              ├─ process lanes   (dflow)
                                                                              ├─ L3 slot lanes   (dflow)
                                                                              ├─ L2 slot lanes   (aflow slots, else dflow)
                                                                              ├─ L2 bank lanes   (aflow banks)  NEW
                                                                              ├─ Streamer lane   (aflow fires)  NEW
                                                                              ├─ L1 stream buffers (aflow rows, rwords, results) NEW
                                                                              └─ invariants panel (the checkers' JSON) NEW
```

The array page stays the place for the PE grid and the per-lane animation. The occupancy page links to it at a clock,
and back.

## 3. Design

### 3.1 The record: two streams per node, the banks in `aflow` version 6 and the slots in version 7

`aflow` is already the per-node, per-clock record, with a window, a byte cap, a checker and a reader in the page. The
banks and slots belong to the same node and the same window, so they are two more streams, not a new record.

**`node<n>.banks`: one record per L2 bank access, 38 bytes.**

```
access := u32 requested     the L2 clock the request first stood at the head of its queue
          u32 served        the L2 clock a bank port served it
          u32 stalls        the clocks of those it waited for its bank's port (a bank conflict, BankStats's count)
          u32 last_stall    the last of them (0xFFFFFFFF: none): the clock A23 checks
          u16 bank, u8 kind (0 read, 1 write), u8 client,
          u16 port          the BlockMover port of a Move's write or a Writeback's read; else 0
          u16 slot, u16 row the row in its slot (the bank follows from the layout: §3.3)
          u32 request       the requester's id for it (L2RowRead's or L2RowWrite's id, each requester's own count)
          u8 matrix, u8 flags, u16 ti, u16 tj, u16 tk     the tile it names (0xFFFF: an index past the u16)
client := the L2's Waiter: 0 streamer read, 1 writeback read, 2 partial read, 3 panel read,
          4 result write, 5 mover write, 6 panel write
flags  := bit 0 first, 1 last (a read's: its consumer's first and last row), 2 merge (a write), 3 partial (a read)
```

- **The stall** is `stalls`, counted where the L2 counts `BankStats::stalls`: the clocks the request stood at its
  queue's head and its bank had no port left. `served − requested` is at least that: the rest of the wait is a read's
  tile not yet Ready, or its reader's pipeline held. So the totals `BankStats::stalls` and `waited[client]` are sums of
  the stream, and the checker holds them equal (A21).
- **A Streamer read names no command.** The L2 does not know it; the Streamer's reads are its non-copy `rows`, in
  order, on one link served in order, so the checker and the view join the k-th Streamer access to the k-th non-copy
  row (A25), and take the row's command.
- **Clocks are L2 clocks.** The manifest gains `l2: {period_ps, banks, read_ports, write_ports, read_latency,
  rows_per_slot, slots, bank_skew}`. The view converts with `period_ps`, as it does the KPU clock.
- **A head-of-line wait is a stall.** The L2 serves its requests in order, so one that waits because the request
  ahead of it waits is recorded with its own `requested` and `served`. The view shows who was ahead of it.

**`node<n>.slots`: one record per slot-pool operation, 16 bytes (version 7: step 1 shipped version 6 with the banks
alone, so the slots came as a version of their own).**

```
change := u32 clock (L2), u16 slot, u8 from, u8 to, u8 op, u8 matrix, u16 ti, u16 tj, u16 tk
state  := 0 Free, 1 Owned (FILLING), 2 Ready, 3 Reading
op     := 0 acquire (a producer's first row: Free -> Owned), 1 signal (its last row, the tile-ready token: Owned -> Ready),
          2 take (a consumer's first read: Ready or Reading -> Reading), 3 done (a consumer's last row leaving: Reading
          -> Reading, or Ready with no reader left), 4 release (the credit returned: Ready -> Free), 5 reacquire (a
          merge's first row: Ready -> Owned)
```

The record names the pool's own operations, the ones `timing/slot_pool.hpp` defines, rather than a cause the view would
have to map them to. The L2 knows no command, so none is recorded; the view joins a slot's reads to the Streamer's rows
(A25) for that.

The view draws each slot's states as a strip and marks each token and credit. This replaces the v7 page's derived
holding wherever the record has a `slots` stream.

**The L1 stream buffers' accesses: already one record per access, in versions 4 and 5.** Each stream buffer has one
port in and one out (#975: the input buffers are written only by the Streamer and read only by the array, the receivers
written only by the array and read only by the Combiner). Every access on those ports is a record the components already
write, where they do it:

| Buffer | Port | Access | Record |
|---|---|---|---|
| A, B lane | in (the Streamer) | one vector written, whole, in one clock | a `rows` row's `written` |
| A, B lane | out (the array) | the vector streamed, one element a clock, with no gap: `first_out` to `last_out` | the same row (each element is an `edges` event) |
| init row | in, out | the init words onto the south links | an `I` row |
| receiver column | in (the array) | one result word into its phase FIFO | an `rwords` word |
| receiver | out (the Combiner) | one result row written into the L2's crossing, across the columns | a `results` row's `written` |

So version 6 adds no L1 stream: a second copy would be a duplicate model. The occupancy page draws one lane per stream
buffer from these records (§3.4), and the checker holds the one-way rule on them (A26).

**Versions 6 and 7 change nothing earlier.** The readers read versions 1 to 5, with no banks and no slots, and say so.

### 3.2 The observer: the L2 reports what it does

`array_observer.hpp`'s rule holds for the L2: the component reports its own state, where it does each step, and
never a formula. One optional pointer, null by default.

```cpp
// WRONG: rebuild the banks from the rows afterwards. The bank follows from the layout, but the clock a port served
// a request does not: it is the concurrency manager's, and only the L2 knows it.
for (const Row& r : rows) bank_of(r.slot, r.row) ...;

// CORRECT: the L2 reports each access where its port serves it, and each transition where the pool makes it.
// (As built: L2::Observer, l2.hpp. An access is an L2::Access, step 1; a slot operation an L2::SlotChange, step 2:
// the pool's own operation, its states before and after and its tile, with no command, which the L2 does not know.)
struct L2::Observer {
    virtual void on_access(const L2::Access&) {}    // requested, served, stalls, bank, kind, client, port, slot, row, tile
    virtual void on_slot(const L2::SlotChange&) {}  // clock, slot, from, to, op (acquire ... reacquire), tile
};
```

The L2 already counts at the two places this hooks (`l2.hpp`: the write ports' `++banks_[b].writes`, the read
ports' `++banks_[b].reads`, and the stall counters beside them). A request needs its arrival clock kept until it is
served. That is one field on the queued request.

### 3.3 The checker: `aflow_check.py` A20-A25

| Rule | What it holds |
|---|---|
| A20 ports | no bank serves more reads in an L2 clock than `read_ports`, nor more writes than `write_ports` |
| A21 stalls | each bank's stalls, by client, are the sum of its accesses' `served − requested`, and equal the run's counters (the manifest's `bank_stats`) |
| A22 layout | each access's bank is its row's (`(slot · rows_per_slot + row [+ slot if bank_skew]) mod banks`); a fixed-size L2 wraps a transfer's rows over the banks in order |
| A23 priority | in the clock an access last waited (`last_stall`), its bank's ports of its kind were all taken: a Streamer read's by Streamer reads only, a Combiner write's by Combiner writes only |
| A24 slots | every operation is one of the pool's six, from the state its slot's last left it in (Free when the run starts), naming the tile its acquire named; a read is of a slot that is Ready or Reading and holds its tile in its clock, a write of one that is Owned. The slots held at the end are in the summary: the record does not say which tiles the program retains |
| A25 joins | each Streamer read in `banks` is a row in `rows`, and its `served + read_latency` (joined in picoseconds) is strictly before that row's `returned`, and its request strictly after the row's `issued` |
| A26 L1 ports | each stream buffer's port makes one access at a time, in its one direction: no lane is written twice in a clock or while it still streams a vector (bar a seamless write, in the clock its last element leaves), no two of its vectors stream in one clock, a receiver column takes at most one word a clock, and one result row leaves the receivers a clock |

A21 and A22 carry the properties of the flat level's bank-rows test (deleted in M5-2e; #390's comment, 1-4).
Its properties 5 and 6, hidden stalls and bank waits as a bubble's cause, are step 5's (§4).

### 3.4 The view: the occupancy page reads a run's `aflow` beside its `dflow`

A run directory has both (`kpu-run --run-dir --aflow on`). The page loads `aflow/` when it is beside the `dflow/` it
opens, or when it is chosen, and adds its lanes on the same picosecond axis:

- **L2 bank lanes**, one per bank, per node:
  - each access as a bar over its served clock, coloured by client and outlined by kind (read, write);
  - its wait drawn before it, from `requested` to `served`, as a hatched stub;
  - a clock where a Streamer read waited is marked red, since the hardware cannot absorb it.
- **L2 slot lanes:** the states as a strip, with token and credit marks. They come from `slots` when the record has
  them, and from the page's derived holdings otherwise; the lane says which.
- **The Streamer lane:** each command from its fire to its last element out of L1, with its gates' clocks in the
  inspector (`fires`). The record has no `completed` clock for a command; its end is its rows' last `last_out` (an init
  row's, its write). The clocks it waited past the array's pace, `max(order, interval)` to its fire, are a stub before it.
- **L1 stream-buffer lanes, one per buffer, per node** (§3.1's table): each A and B lane's vector writes as ticks
  and its streams as bars, the init rows, each receiver column's words in, and the receivers' rows out. A side folds to
  one lane (its busy clocks) and unfolds to its buffers; a click opens the array page at that clock.
- **Selecting a tile** lights its whole life on every lane, the banks included: the L3 load, the Move's rows into the
  banks, the Streamer's reads, the L1 lanes, the array, the FIFOs, the Combiner's rows, the slot's credit.
- **The invariants panel** lists the checkers' JSON (`aflow_check.py --json`, `dflow_check.py --json`), packed into
  the page by `pack.py`. Each violation names a clock, and a click jumps there.

```
WRONG: draw a bank as idle when the record has no banks stream (a v5 record, or a level that does not model banks).
CORRECT: a resource the record does not carry is listed as not modelled, never drawn idle (#390, "Inputs").
```

### 3.5 Size

A 64 × 64 node streams 64 + 64 L2 rows a command and writes 64 result rows. With its tiles' Moves that is a few
hundred accesses a command, at 24 bytes, against the `pes` stream's 12 bytes per occupied PE a clock. So the banks add
a few percent to a record, and the existing window and byte cap bound them as they bound the rest.

### 3.6 The bubbles' causes: the margin rule (step 5)

A fire records the clock each of its gates held and which held last (`binding`). Step 5 joins a gate to the bank
accesses it waited on, from the record alone (decision 5, §7):

- **An operand gate** (a, b, init, halo) is the tile-ready token for its operand's slot: it holds after the slot's
  last signal (or a merge's reacquire). The gate waited on the tile's **fill**, the writes into the slot from its
  acquire to that signal.
- **The result-slot gate** is the slot's credit: it holds after the slot's last release. The gate waited on the
  slot's **writeback**, the reads out of it (a Writeback's, a partial's, a panel's) from its last signal to the release.

A27 holds those joins' order (each gate strictly after its slot operation, in picoseconds). The token's and credit's
latency is not in the record, so it holds no distance.

**The margin rule** (decision 6). A fire that waited past its pace on one binding gate is credited the bank stalls
of the queue that served its window's last access: the accesses of the same client and BlockMover port. A queue is
served in order, so its stalls are serial delay. Accesses on another queue finished earlier and did not hold the last
row back. The credit stops at the gate's **margin**, its clock less the command's next-latest gate's: past that, the
other gate would have held the fire anyway. An access is credited to one bubble at most. Every other stall is
**hidden**: a tied gate's (removing one stall frees nothing), a non-binding gate's, an access no gate waited on (a
result write the Combiner's time hides), and a clock past the margin. Credited and hidden sum to the banks' stalls.

On the merge run (C += A.B, one node), the banks stall 44 L2 clocks (176 KPU clocks). Of those, 72 KPU clocks are
the cause of 4 bubbles, each bound by its B tile's fill, and the other 104 are hidden.

## 4. Implementation Steps

Each step is one PR, with the viewer kept in lock step: every view reads what it read before.

1. **The banks.** `L2Observer::on_access`; `AflowRecorder` writes `node<n>.banks`, the manifest's `l2` and
   `bank_stats`; version 6. `aflow_check.py` A20-A23, with twins that break each. The array page reads version 6. `docs/02-simulation/aflow-format.md`.
   Files: `include/sw/kpu/cycle/compute/l2.hpp`, `include/sw/kpu/cycle/compute/array_observer.hpp` (or a new
   `l2_observer.hpp`), `include/sw/kpu/cycle/record/aflow_recorder.hpp`, `tools/trace/aflow_check.py`,
   `tools/trace/test_aflow_check.py`, `tests/cycle/test_cycle_aflow_recorder.cpp`.
2. **The slots.** `L2::Observer::on_slot`; `node<n>.slots`, version 7; A24 and A25. The same files, and a merge fixture
   (`aflow_check_merge`) so the reacquires are checked.
3. **The view: banks, slots and the L1 stream buffers.** The occupancy page reads `aflow/` beside `dflow/`: bank lanes,
   slot-state lanes, a lane per L1 stream buffer with each access (§3.1's table), the tile highlight across them.
   `aflow_check.py` A26. `pack.py` packs both. Files: `tools/visualization/occupancy/index.html`, `pack.py`,
   `test_viewer_v7.py`, and the debug server's link (`tools/debug-server/`). Built in two PRs:
   - **3a, the lanes.** `aflow_lanes.js` over the array view's data layer, which decodes the banks and slots. The
     aflow manifest's `tiles` joins the two records' tiles by name. The page finds `aflow/` beside a served `dflow/`
     (the debug server's existing link) or from a folder. `test_viewer_aflow.py` covers it. A bank access's queued time
     and its bank stalls are drawn apart: a partial or writeback read can wait a hundred L2 clocks for its data with
     no stall on its bank.
   - **3b, A26.** `aflow_check.py` A26, the L1 stream buffers' one-way ports (#982).
   - **3c, the packed page's aflow.** `pack.py --aflow <run>/aflow` embeds the streams the lanes read: each node's
     rows, its L2's bank accesses and slot operations, and its receivers' results, words and FIFOs. The PE, lane and
     edge frames are the array page's, and nearly all of the record (12 MB of a bias run's 13): they are embedded
     empty, and the page says so. A packed bias run with its aflow is 421 KiB. The A it sits beside must be a
     version-7 record, timed in picoseconds, so `pack.py` packs a version-7 dflow now too.
4. **The view: the Streamer and the invariants panel.** The Streamer lane, the links to the array page at a clock and
   back, and the checkers' JSON in the page. Three PRs:
   - **4a, the Streamer lane** (one per node, from `fires`): each command from its fire to its last element out, its
     wait as a stub, its gates in the inspector, lit for every tile its rows move. `pack.py --aflow` packs `fires`.
   - **4b, the links to the array page** at a clock, and back. They meet in picoseconds, which the array page already
     takes (`?ps=`, its clock `floor(ps / period)`). A served occupancy page's aflow item links to
     `/view/array/index.html?bundle=<run>/aflow/&node=<n>&ps=<its start>`, and the array page's bar links to
     `/view/occupancy/index.html?bundle=<run>/dflow/&ps=<its clock's>`, which centres the view there and marks it.
   - **4c, the invariants panel.** `pack.py --check` embeds the checkers' `--json` reports. A violation's message names
     its clock as text, so each checker parses the first clock (`aflow_check.py`: `clock` and `domain`) or event
     (`dflow_mesh_check.py`: `event`) its message names into the report, in the one place every violation passes
     through. The panel opens it on the violation's node's clocks.
5. **The bubbles' causes reach the banks.** A fire's gate "a tile not yet in L2" names the bank accesses its tile was
   waiting on; a stall the Combiner's time hides is shown as hidden, not as a delay (#390's comment, 5 and 6). §3.6
   has the rule. Two PRs:
   - **5a, the checker:** A27 holds the gates' joins, and `aflow_check.py --summary` credits each node's bank stalls
     to its bubbles by the margin rule, the rest hidden.
   - **5b, the page:** a Streamer command's inspector names its cause, and the bank lanes draw a credited stall apart
     from a hidden one. The causes come from the checker's report (decision 6): `pack.py --check` embeds it, and the
     debug server's `/api/check` serves it, both through `tools/trace/check_report.py`. A page with no report shows
     no causes, and says so.
6. **The RTL beside kpu-sim.** The kpugen exporter writes `aflow` (version 7 now), which kpu-sim specifies (#386's
   rule: the format is kpu-sim's and the RTL does not fork it). A checked-in RTL record of an 8 × 8 × 16 matmul on a
   4 × 4 array (OS, WS, IS) is a viewer fixture, and the overlay joins the two runs' bank accesses and slot transitions by
   identity, with a jump to the first divergence. Three PRs:
   - **6a, the join:** `tools/trace/aflow_diff.py` joins two records node by node, on identity, never on position:
     - a bank access by its client, kind, slot, row and tile;
     - a slot operation by its slot, op and tile;
     - a fire by its command;
     - in each case, the n-th such item.

     A tile is its name in `tiles`, never the run's key for it. Bank and port are placement: a matched access whose
     bank or port differs is reported as placed differently. Times are compared in picoseconds, each record by its own
     clocks. The tool reports the one-sided items, the first and largest divergence, and the accesses placed
     differently. `aflow_diff_selftest` runs it on the merge and mesh runs, each against edited copies of itself.
   - **6b, the overlay:** the occupancy page takes a second aflow (B), draws each matched item's other time beside it,
     and jumps to the first divergence that `aflow_diff.py` reports. `aflow_diff.py --pairs` names each matched pair by
     its place in each stream, so the page draws the join and computes none. `pack.py --aflow-b` embeds B's aflow and
     that join. The served page's B (a debug-server join) follows.
   - **6c, the spec record:** the checked-in fixture, `tests/fixtures/aflow_spec/` (decided 2026-12-23). It is
     kpu-sim's own cycle-accurate record of the matmul, the record the RTL's must reproduce, and not a hand-written
     RTL-level sample: kpu-sim leads the RTL. CI checks it, runs the program afresh, and requires `aflow_diff.py` to
     find the two the same, so a change in the machine's timing shows there first. Both runs are viewer fixtures.
     - **The array:** as the step's first wording asked, a 4 × 4 array: the int8 `kpu_dmm_1x1_pe4` deck (#993). Its
       L2 row is 4 bytes, under the 64-byte beat, which the BlockMover writes one row a mover clock. The first record
       ran the 4 × 4 tiles on the 64 × 64 `kpu_dmm_1x1` deck, as a row then had to be whole beats.
     - **The dataflows,** the one departure from that wording: the cycle-accurate machine runs output-stationary schedules only, so the spec is OS. WS and
       IS: #992.

Steps 1 and 2 are the record, 3 and 4 the view; 5 and 6 can follow in either order.

## 5. Verification

```bash
cmake --build build -j8
cd build && ctest -R "aflow|occupancy|debug_server" --output-on-failure
# a ladder rung and the matmul, recorded and checked
build/tools/kpu-run/kpu-run --program tests/program/ladder/m7_pass_collect.dcsp \
    --deploy tests/program/deploy/kpu_dmm_1x1.json --run-dir runs/m7 --aflow on
python3 tools/trace/aflow_check.py runs/m7/aflow --json      # A0-A25: PASS
python3 tools/visualization/occupancy/pack.py runs/m7/dflow --aflow runs/m7/aflow -o m7.html
```

Expected:
- **The counters:** every recorded run's `banks` stream sums to its `BankStats` (A21). A run whose program puts two
  operands' rows in one bank shows the conflicts on that bank's lane, at the clocks the counters say.
- **The fixture:** a hand-built two-request conflict (two writes into one bank in one L2 clock, one write port) records
  one access served a clock late, and the twin that serves both in one clock fails A20.
- **The slots:** each slot's transitions in M1-M7 and the matmul reproduce the slot states the L2's own per-clock
  check (`l2.hpp`'s "every slot's rows agree with its state") accepts.
- **The view's data layer**, run in Node, draws one bar per access on its bank's lane and one strip per slot. A v5
  record draws no bank lanes and lists the banks as not modelled.

## 6. Key Invariants

- The record copies the L2's state, never a formula: the served clock is the concurrency manager's.
- Each bank's stall totals are the sum of its recorded accesses' waits, by client.
- No bank serves past its ports in any L2 clock.
- A Streamer read is served before any other reader of its bank in its clock, and a Combiner write before any
  BlockMover write.
- Every slot operation is one of the pool's six, and a slot's tile is read only while Ready or Reading.
- A resource the record does not carry is drawn as not modelled, never as idle.
- Versions 1-5 still read, and every view reads what it read before.

## 7. Decisions (the user's, 2026-12-22)

1. **Where the banks and slots are recorded: `aflow` versions 6 (the banks) and 7 (the slots)**, two streams per node, under its window and cap. The
   RTL's exporter writes `aflow` for the clock-level resources (step 6), and the #386 v6 sample's rows and credits move
   there.
2. **Where they are drawn: the occupancy page**, which reads a run's `aflow/` beside its `dflow/`, on one picosecond
   axis. The PE grid stays on the array page, linked both ways at a clock.
3. **Granularity: one record per bank access.**
4. **The L1 stream buffers' accesses are drawn on the occupancy page too, one record per access** (added with the
   decisions). The records exist (§3.1's table); step 3 draws them and A26 checks them.
5. **A bubble's cause is joined from the record (2026-12-23)**: a gate, the slot operation it followed and the bank
   accesses into or out of that slot are all recorded, so `aflow_check.py` and the page derive the cause, and no
   new record version or C++ is needed. A27 holds the join.
6. **The margin rule (2026-12-23)**: the binding gate's stalls are credited up to its margin over the next-latest
   gate; the rest, and every stall on a non-binding gate's accesses or behind the Combiner's time, is hidden (§3.6).
