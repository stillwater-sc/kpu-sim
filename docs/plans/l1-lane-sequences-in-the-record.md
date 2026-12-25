# The L1 lane sequences in the aflow record: M6 and M7, checked and viewed (#1001)

**Date:** 2026-12-25
**Status:** In Progress. Step 1 merged (#1003); step 2 found no machine fault: each violation was a gemm rule.

## 1. Problem Statement

The M6 and M7 rungs (#937, #962) describe the resource sequences a tile takes between L2 and the array:

- L2 → Streamer → an L1 stream buffer, held;
- an L1 stream buffer → an array lane → the identity pass → the east receiver;
- the north receiver → the Combiner → L2.

Validating that the machine models these resources correctly needs the record of what each resource did on each
clock, and a view of it. Both exist:

- the aflow record (`docs/02-simulation/aflow-format.md`), with `aflow_check.py` (A1–A27);
- the occupancy page, a timeline of the L2 banks, the L2 slots, the Streamer and the L1 stream buffers;
- the PE-array page, which animates the stream buffers' cells draining into their lanes, the PEs, the receiver
  FIFOs and the edges.

The debug server serves both pages for a run recorded with `--aflow on`. But the rungs do not reach them checked:

| Rung | `aflow_check` |
|---|---|
| `m7a_collect`, `m7b_collect_relu` | PASS |
| `m6_stream` | FAIL, 1 violation (A13) |
| `m6_stream_pass` | FAIL, 1045 violations |
| `m7_pass_collect` | FAIL, 2106 violations |

Every rung's values match L-B's. What is wrong is the record or its checker, or the machine's timing:

1. **The record does not say a command's kind.** A command entry in the manifest has `vector` and `result`, but
   not `stream` or `pass`. So the checker treats every command as a gemm. A5 expects each A element to meet a B,
   and A13 expects a `drain` gate on a command that ends its tile. The machine has no drain gate for a stream or a
   pass (`streamer.hpp:528`).
2. **The fire record leaves out gates the machine applies.** A stream fires only into a free lane, and a pass waits
   for its lanes' vectors to be held. `Streamer::gates()` records the `buffer` gate for a vector command only, and
   nothing for a pass.
3. **Possible faults in the machine's timing:** A6, A8, A14 and A19 on the pass rungs. These are triaged in step 2.
4. **The east receiver is not in the record.** A pass ends there. The format, the checker and both pages know only
   the north receiver.
5. **The ladder records no aflow.** `check_records.py` runs each rung without `--aflow`.

## 2. Architecture

```
          the machine (L-CA)                       the record (aflow)               the checks and views
  ┌──────────────────────────────┐
  │ L2 banks ──► Streamer ──► L1 │  on_read, on_fire  ┌──────────────────────┐   aflow_check.py (A1–A27)
  │ stream buffers (A, B, init)  │ ─────────────────► │ manifest: commands   │ ─► + the kind's own checks
  │      │                       │                    │   kind: gemm, vector,│
  │      ▼                       │  frames            │   stream, pass       │   occupancy page (timeline)
  │ PE array: MAC, or the pass   │ ─────────────────► │ rows, lanes, pes,    │ ─► L2 banks, slots, Streamer,
  │      │             │         │                    │ edges, fires         │    L1 buffers, receivers
  │      ▼ north       ▼ east    │  receivers         │ results (north)      │
  │ north receiver  east receiver│ ─────────────────► │ + the east receiver  │   PE-array page (animated)
  │      └──► Combiner ──► L2 ◄──┘                    └──────────────────────┘ ─► buffers, lanes, PEs, both
  └──────────────────────────────┘                                                 receivers, the edges
```

## 3. Design

### 3.1 The command's kind

A command entry gains `stream` and `pass`, beside `vector`:

```json
{"id": 0, "a_lanes": 1, "b_lanes": 0, "init_lanes": 0, "last": true, "vector": false, "stream": true, "pass": false,
 "result": false, "result_tile": null, "operands": {"a": {"slot": 0}}}
```

A record written before #962 has no stream and no pass, so a missing key reads as false. The format doc says so,
and the version stays 7. At most one of `vector`, `stream` and `pass` is true, and a gemm has none of them.

### 3.2 The gates a command has

The checker derives a command's gates from its entry, so the derivation must be the machine's rule, kind by kind:

```python
# WRONG: drain for every command that ends its tile, buffer for a vector command only
if flags["last"] and not flags["vector"]:
    have.add("drain")
if flags["vector"]:
    have.add("buffer")

# CORRECT: streamer.hpp's rule. No drain for a vector, a stream or a pass. A buffer gate for a vector (room in the
# vector buffer) and for a stream (a free lane). A pass's lanes, held, are its "a" gate.
if flags["last"] and not (flags["vector"] or flags["stream"] or flags["pass"]):
    have.add("drain")
if flags["vector"] or flags["stream"]:
    have.add("buffer")
```

The Streamer records each gate it applies, at the first clock that gate held for the head command:

```cpp
// WRONG: a stream waits on lane_free(c), and the record never says when it held
if (c.vector) f.buffer = *buffer_at_;

// CORRECT: the first clock the head command's buffer gate held, for a vector or a stream
if (c.vector || c.stream) f.buffer = *buffer_at_;
```

`buffer_at_` is set where the gate is evaluated (`streamer.hpp:532`), for a vector or a stream. A pass's gate is
the clock its lanes' vectors were all held. Step 2 adds it with the pass's checks.

### 3.3 The checks of a stream and a pass

Step 2 decides these from the triage. The candidates:

- **A held stream:** its row is written into its lane and streams nothing until a pass or a gemm takes it. The lane
  frames show it full and still.
- **A pass:** each A element moves east one PE a clock, unchanged, and leaves the east edge into the east receiver.
  A5 (A meets B) and the MAC checks do not apply to a pass's elements. The record already marks them
  (`pe_array.hpp:433`, `pass`).

### 3.4 The east receiver

The east receiver gets its own stream, `node<n>.east`, recorded like `results`: each row in, whole, and written.
A pass's vector leaves the east edge, so the edges stream gains the east edge's index. The PE-array page draws the
east receiver to the east of the array, as it draws the north one above. The occupancy page gives it a lane beside
the north receiver's.

## 4. Implementation Steps

1. **The command's kind, and the stream's gate** (closes the `m6_stream` A13):
   - `include/sw/kpu/cycle/record/aflow_recorder.hpp`: write `stream` and `pass` into the command entry.
   - `include/sw/kpu/cycle/compute/streamer.hpp`: track and record `buffer_at_` for a stream.
   - `tools/trace/aflow_check.py`: read the kind, absent as false. Apply the machine's gate rule. Refuse an entry
     with more than one of `vector`, `stream` and `pass`.
   - `docs/02-simulation/aflow-format.md`: the two keys and the gate rule.
   - Tests: `m6_stream` recorded passes `aflow_check`. A record with `stream` edited to false fails A13, and an
     entry with both `stream` and `vector` is refused.
2. **The pass's triage.** Take `m6_stream_pass`'s violations simplest first: the stream's A13, then A14, A8, A6,
   A19, A5. For each one, decide whether the machine or the checker is wrong, from the machine's rule and the
   program. Fix the side that is wrong, with a test that fails without the fix. Record the pass's gate, and add the
   checks of §3.3.
3. **The east receiver:** the stream, the edges' east index, and their checks, then both pages' lanes
   (`aflow_recorder.hpp`, `combiner.hpp`, `aflow_check.py`, `array_data.js`, `array/index.html`,
   `occupancy/aflow_lanes.js`, `occupancy/index.html`).
4. **The ladder:**
   - `check_records.py` runs each rung with `--aflow on` and requires `aflow_check` to pass, with a record twin
     for each check step 1 and step 2 add.
   - `test_viewer_aflow.py` and the array page's test run on `m6_stream_pass` and `m7_pass_collect`. Step 2
     found the array page's data layer reading a pass as a gemm too: 8 of its 53 tests fail on the pass rungs. Its
     value view calls a pass's element a useful product with an accumulator, its buffers' contents assume a row
     streams from its write, and its receiver tests expect the north receiver's results. Each is fixed here, the
     held lane drawn full and still until its pass starts it.
   - `docs/02-simulation/the-movement-ladder.md`'s debug-server table gains the occupancy and PE-array pages, with
     what to look for on each rung.

## 5. Verification

```bash
# each rung recorded and checked (step 4 makes this ctest ladder_records)
for r in m6_stream m6_stream_pass m7a_collect m7b_collect_relu m7_pass_collect; do
  build/tools/kpu-run/kpu-run --program tests/program/ladder/$r.dcsp \
      --deploy tests/program/deploy/kpu_dmm_1x1.json --run-dir runs/$r --aflow on
  python3 tools/trace/aflow_check.py runs/$r/aflow      # PASS, for every rung
done
cd build && ctest -R "ladder|aflow|occupancy|viewer"
python3 tools/debug-server/kpu_debug_server.py --root runs   # each rung's PE-array page plays its sequence
```

After step 1, `m6_stream` passes. After step 2, `m6_stream_pass` does. After step 3, the east receiver is drawn.
After step 4, every rung passes in CI.

## 6. Key Invariants

- **The checker derives a command's gates by the machine's own rule.** A gate the machine applies is recorded at
  the clock it held, and a gate it does not apply is not expected.
- **A gemm's checks apply to gemm commands only.** A stream's and a pass's elements have checks of their own.
- **A record from before #962 reads as it did:** no stream, no pass, the same violations.
- **Every rung's record passes `aflow_check` in CI.** A rung that fails it is a finding, in the machine or in the
  checker, never a skip.
- **The views draw what the record holds, and compute nothing.** The east receiver's lane is the record's stream.
