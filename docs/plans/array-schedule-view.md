# The array schedule view: the PE array over time, and what every bubble waited on

**Date:** 2026-12-14
**Status:** In Progress (step 1, the record: version 3 of `aflow`, the commands' fires, #882; step 2, the view)
**Tracking:** #879. Builds on the PE-array dataflow record (#836, `docs/plans/pe-array-dataflow-view.md`). Feeds
#880 (the checkerboard demo) and #425 (the reuse and bubble view). Related: #811, #792.

## 1. Problem Statement

A pipelined sequence of tiles keeps the systolic array busy only when the next tile's operands are in place before
the current tile drains. Today a run shows whether that held, but not why it did not:

- The PE-array view (`tools/visualization/array/`) draws one clock at a time. It has no time axis across a run.
- `aflow_check.py --summary` counts each lane's bubbles (clocks a stream buffer sat empty between two rows). It
  cannot say what the next row waited for.
- #811's per-PE causes (useful, padded, draining, waiting) are totals over a run.

A bubble is upstream of the array. The array streams whatever the Streamer writes into the L1 stream buffers, and
the Streamer writes a command's rows on a fixed schedule from the clock the command **fires**. So the gap between two
tiles is the time the next command waited to fire, and its cause is the condition it waited on.

### When a command fires (`streamer.hpp`)

A command fires in the first clock all of these hold:

| Gate | Holds when | What a wait on it means |
|---|---|---|
| order | the previous command has fired (one a clock) | nothing: the queue is in order |
| interval | the previous command's interval has passed (its lead + I: max(K, h, w) and its halo's and init's terms, `aflow-format.md`) | nothing: the array's own pace, the L1 credit |
| a, b, init, halo | the operand's tile-ready token has arrived from L2 | its tile was not in L2 yet: the BlockMover, L3, DMA |
| slot | its result slot's credit is back (or a merge's partial is staged) | the previous result has not left L2 |
| drain | the drain rule lets a reduction-ending command go | results would collide on the north links |
| buffer | the L1 vector buffer has room for all its rows | the Combiner has not consumed the previous rows |

Each gate is a state the Streamer already holds. Recording the clock each one first held, and the clock the command
fired, names the cause of every wait without inferring anything from the timing.

## 2. Architecture

```
 L-CA node n                                                    run directory
 ┌───────────────────────────────────────────────────────┐
 │ L2 ── SlotReady (token) ──►┐                           │      aflow/   (format kpu-aflow 3)
 │ L2 ── SlotCredit ─────────►│ Streamer                  │      ├── manifest.json   commands: operand and result slots
 │ Combiner ── staged ───────►│  head command: gates      │      ├── node<n>.rows/lanes/pes/edges/words   (as before)
 │                            │  fire ──► on_fire(gates) ─┼──►   └── node<n>.fires   each command: fired, each gate's
 │                            │  rows ──► L1 ──► array    │                          clock, the binding gates
 └───────────────────────────────────────────────────────┘
                                                                    │
            aflow_check.py: A13 (fired = the latest gate), A14      ▼
            (first read = fired + 1), --summary: waits by cause    the array schedule view (step 2)
```

## 3. Design

### 3.1 The record (step 1, this PR)

`StreamerObserver::on_fire(const AflowFire&)` is called as a command fires, before the Streamer's state changes:

```cpp
struct AflowFire {
    std::uint32_t command;
    Cycle fired;
    Cycle order, interval;                       // always the command's
    Cycle a, b, init, halo, slot, drain, buffer; // kAflowGateNone where the command has no such gate
    bool merge;                                  // the slot gate is a merge's staged partial
};
```

The Streamer keeps each gate's clock where it already handles the gate: a token's arrival (`Token::at`), a credit's
return (`held_at_`), a staged partial's (`staged_at_`), the first clock the head had room in the vector buffer
(`buffer_at_`). The interval and drain gates are its own countdowns, read exactly
(`accepted + lead + I`, I as `Streamer::fire` keeps it; `accepted + 1 + wait − K`).

WRONG: infer what a command waited on from the gaps between its rows, or from the DMA's and the BlockMover's records.
CORRECT: record the Streamer's own gates as it decides. The record's invariant (A13) then holds the decision to them:
a command fires at the latest of its gates, and the binding gates are exactly the ones at that clock.

The recorder writes `node<n>.fires`, 44 bytes a command (`aflow-format.md`). The manifest's commands gain their
operands' and result's L2 slots. The tiles are named by each command's program step, which the debug views already
link to: the machine's own tile ids are its residencies', not the program's tensor coordinates.

### 3.2 The view (step 2)

`tools/visualization/array/`, a third panel at the top, **the array schedule**, on the same clock cursor as the
others and on the stream-buffer schedule's clocks (one pan and zoom for both):

- A lane of the commands: each one's tile drawn from its first element entering the array (its first A or B row's
  write + 2) to its last (the latest row's last element out + 1), and a tick at its fire. A gap between two tiles is
  a bubble.
- Each command's wait past its own pace (`fired − max(order, interval)`) drawn before its fire, labelled with the
  kind of gate that bound it: "the drain rule", "B's tile in L2", "its partial staged in L2". The hover names the
  slot too: "waited 117 clocks past its own pace (clock 622) on its partial staged in L2 (slot 5)". The order and
  interval gates are the array's own pace, so they name a wait only when nothing else bound it.
- Under it, a strip per PE row that ever held a product, from the `pes` frames: its useful products each clock
  (an A entry with its B), darker for more, padded products (an A with no B) in grey, and results draining north (a
  north register in a PE with no product). Empty is waiting.
- The totals: the waits by kind of gate (commands and clocks), and the useful products as a share of the array's
  PE-clocks. The `jump` list gains the longest wait.
- Clicking a tile, or its wait, moves the clock to its fire and marks its command, so the other two panels show the
  stream buffers and the PEs then.

`array_data.js` computes the schedule (`arraySchedule`, `describeTile`, `waitCause`: pure, tested under Node against
the checker's decoding and summary), and `index.html` draws it. A record before version 3 has no fires: the panel
says so and still draws the PE rows.

## 4. Implementation Steps

1. **The record** (this PR): `array_observer.hpp` (`AflowFire`, `on_fire`), `streamer.hpp` (the gates' clocks),
   `aflow_recorder.hpp` (the `fires` stream, version 3), `aflow_check.py` (A13, A14, the waits summary), the readers
   (`check_run_dir.py`, `array_data.js` decode version 3), the format document, and two test programs:
   `matmul_int8_32_t16_l2b1.csp` and `matmul_int8_32_t16_l2b2.csp`.
2. **The view**: the schedule panel, its data layer and its tests (`test_viewer.py`: the schedule against
   `aflow_check.py`'s summary and the record's frames, each wait naming its gate and slot, a record without fires,
   and in the browser a tile's hover and click), and the guide (`docs/getting-started/matmul/README.md`).

## 5. Verification

```bash
build/tools/kpu-run/kpu-run --program tests/program/csp2/matmul_int8_32_t16_l2b1.csp \
    --deploy tests/program/deploy/kpu_dmm_1x1.json --level cycle-accurate --run-dir runs/l2b1 --aflow on
python3 tools/trace/aflow_check.py runs/l2b1/aflow --summary
```

Measured on the two programs (the same 2 × 2 × 2-tile int8 gemm, 16 × 16 tiles on the 64 × 64 array):

| Program | Clocks | Waits past the interval | By cause |
|---|---|---|---|
| `l2b1`, one round of L2 slots | 1241 | 891 | drain rule 444, result slot's credit 349, B's tile 98 |
| `l2b2`, two rounds | 759 | 438 | B's tile 379, drain rule 59 |

The tests:
- `test_cycle_aflow_recorder`: each fire is the Streamer's own (`records()[n].accepted`), with each gate the command
  has, at the latest of them; a chain on one residency waits on its tiles once and then on the interval alone.
- `aflow_check_selftest`: A13 and A14 each fail on a copy of a clean record that breaks them (9 cases).
- `aflow_check_waits_l2b1`, `aflow_check_waits_l2b2`: the two programs' waits are attributed as above.

## 6. Key Invariants

- A command fires in the first clock all its gates hold: `fired` is the latest gate, and `binding` names exactly the
  gates at `fired` (A13).
- A command's first row is read the clock after it fires (A14).
- Every gate is the Streamer's own state as it decided. The record never infers a cause from the timing.
- Recording changes nothing the run does: the hooks are one null test per command.

## 7. Observations and open questions

1. **The drain rule binds the single-buffered run.** Its countdown is `K + 2R − 2`, R the array's rows (64), not the
   tile's (16): 142 clocks for a 16 × 16 tile, where the results of a 16-row tile leave in fewer. It is the RTL's rule
   (`streamer.py`). Whether a tile smaller than the array could drain on its own rows is a question for the RTL, not
   a change here.
2. **A tile's wait has a cause of its own.** "B's tile was not in L2" is where this record stops. Why the tile was
   late (the BlockMover waiting on L3, the DMA, or an L2 slot's credit) is the next link, from the dflow and mflow
   records. The view links a tile gate to the dflow's events for that slot.
3. **#880** draws the same schedule for every node of a 2 × 2 and a 4 × 4 mesh, on one time axis.
