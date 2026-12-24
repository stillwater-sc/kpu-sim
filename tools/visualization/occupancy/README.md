# Resource occupancy viewer (#390)

A timed domain-flow record on one clock axis.

- **Process lanes:** one lane per process instance, with that instance's transactions: each DMA
  engine, BlockMover, Streamer and compute tile.
- **Slot lanes:** one lane per L3 and L2 slot, showing the tiles it holds, from the transaction
  that fills the slot to the credit that frees it.
- **Overlay:** a second record of the same program, joined event by event on the shared identity
  key (`docs/plans/shared-tile-flow-record.md` §5.3), as `tools/trace/dflow_diff.py` joins them.
  The first divergence is one click away.

```bash
# two version-6 records of one program, L-CA's and L-T1's (the checked-in records: tests/fixtures/v6)
(cd build && ctest -R v6_fixtures_extract)
python3 tools/visualization/occupancy/pack.py build/tests/v6_fixtures/timed_linear_lca.dflow \
    --overlay build/tests/v6_fixtures/timed_linear_lt1.dflow -o view.html
```

A `csp 2` program's run directory holds a timed record too, its `dflow/` (version 7, from the mesh machine's run). The
debug server links it here (`index.html?bundle=<its url>`):

```bash
build/tools/kpu-run/kpu-run --program p.dcsp --deploy tests/program/deploy/kpu_dmm_2x2.json --run-dir runs/p
python3 tools/debug-server/kpu_debug_server.py --root runs
```

Version 7 changes three things. Lanes are the run's blocks, times are picoseconds, and each node's L3 and L2 slots have
their own lanes. Its events carry their steps' slots, but it records no credits, so a holding ends at the end of the
last transaction that reads its tile out of the slot, or at the slot's next landing, whichever comes first. A read
goes to the residency it consumes, the latest landing of its tile that had landed by the time the read ended: a
feed's event starts while it waits, before the load it reads has landed. A feed's
event runs on past its read, into L2. A tile nothing reads out again is held until the slot's next landing, or to the
end. A call's operands are like that: a stream names no single slot. A version-7 record joins only another version-7
record.

Or open `index.html` and choose a bundle folder, then an overlay. The records can be a run's `dflow/` (version 7), the
RTL's, `tools/trace/dflow_rtl_sample.py`'s, or the checked-in version-6 records of kpu-sim's retired flat levels
(`tests/fixtures/v6`).
An L-B record has no time, and is refused.

## A run's aflow, beside its dflow (#390 step 3)

A run directory recorded with `--aflow on` holds `aflow/` beside `dflow/`: L-CA's own resources, per access. The page
reads it when it opens the dflow through the debug server (`?bundle=<run>/dflow/` finds `<run>/aflow/`), or from the
**aflow** folder picker, and adds its lanes on the dflow's picosecond axis:

- **L2 bank lanes,** one per bank: each access over the L2 clock it was served in, coloured by its client (a write
  outlined). Before it, a hairline marks the time it was queued, from its request: its turn or its data. A thick stub
  marks the clocks it stalled on its bank, red for a Streamer read, which the array cannot absorb.
- **L2 slot lanes from the record** (version 7): each slot's states, OWNED (filling), READY and READING, from the
  slot-pool operation that entered each one. A teal tick is the tile-ready token, a red tick the credit returned. These
  replace the holdings the page derives from the dflow for that node's L2, which a version-6 aflow keeps.
- **L1 stream-buffer lanes,** one per buffer, each side folded into one lane. Click its name, or **Unfold L1**, to
  open it. An A or B lane shows each vector's write by the Streamer and its stream into the array. The init rows show
  their streams. A receiver column shows each result word in, and **receivers out** each row the Combiner reads out.
- **The Streamer lane**, one per node, from the record's fires: each command from its fire to its last element out of
  L1. A thick stub before it is the clocks it waited past the array's pace, `max(order, interval)`, on its gates. A
  click names its rows, its tiles, each gate's clock, and the gates it waited on. A command lights for every tile its
  rows move.
- **The array page, at a clock, and back.** Served by the debug server, a click on any aflow lane's interval links
  to the array page at its clock, on its node. The array page's **occupancy** link opens this page at its clock:
  `?ps=<picoseconds>` centres the view there, a fiftieth of the run wide, and marks it. A packed or a picked page
  has no folder to link to, so it shows no link.
- **The invariants panel.** `pack.py --check` runs the checkers on the packed records and embeds their reports:
  `dflow_mesh_check.py` on a version-7 A (`dflow_check.py` on a version-6 one) and `aflow_check.py` on its aflow. The
  panel lists the violations each checker keeps (20 an invariant) and counts the rest, and a click opens the view
  at the clock it names (`clock` and `domain`, on its node's
  clocks) or at the start of the event it names (`event`), centred there and marked. A violation that names neither
  is listed with nothing to open, as is a version-6 record's (`dflow_check.py` names steps and residencies, not
  events). A clock past the run opens the whole run. A checker that cannot read its record is named in the panel,
  never shown as a pass. An aflow pass with invariants it could not check (A19 with no schedule map, A20-A25 on a node
  whose L2 was not observed) says "PASS on what it checked" and names each, with the checker's reason.

  ```bash
  python3 tools/visualization/occupancy/pack.py runs/p/dflow --aflow runs/p/aflow --check -o p.html
  ```
- **B's aflow over A's** (#390 step 6b). `pack.py --aflow-b <b>/aflow` embeds a second run's aflow beside A's, along
  with `aflow_diff.py`'s join of the two (`--json --pairs`). Each matched B item is outlined on A's lane at B's time:
  a bank access, a slot state and a Streamer command. Each node's first divergence in each stream (banks, slots, fires) is outlined in red; a slot's signal or release is a tick. **aflow
  divergence** frames the earliest divergence, A's item and B's outline together. An inspector gives B's time, or
  says B has no item joined to it. The page computes no join of its own. A pair of records that `aflow_diff.py`
  cannot join is refused when packing.

  ```bash
  python3 tools/visualization/occupancy/pack.py runs/a/dflow --aflow runs/a/aflow --aflow-b runs/b/aflow -o ab.html
  ```

- **The bank causes** (#390 step 5). With the checkers' report, from `pack.py --check` or from the debug server's
  `/api/check`, the page reads `aflow_check.py --summary`'s causes and computes none of its own. A Streamer command's
  inspector names the bank wait behind its bubble: the fill or writeback window, the client queue and port, the L2
  stall clocks, and the KPU clocks of its wait credited to them under the margin rule. On the bank lanes, a stall
  credited to a bubble is drawn thicker, in orange, and a hidden one faintly. A Streamer read's stall stays red. A
  page with no report draws the stalls without causes and says so in its notes. Both the packed page and the served
  one run the checkers through `tools/trace/check_report.py`.
- **Selecting a tile** lights it on these lanes too. The manifest's `tiles` names the L2's tile keys as the dflow names
  its tiles, and a stream buffer's vector is its bank read's tile.

The record is read through the array view's data layer (`../array/array_data.js`) and `aflow_lanes.js`; `pack.py`
inlines both. `pack.py --aflow` packs a run's aflow beside its dflow, in one file with no server:

```bash
python3 tools/visualization/occupancy/pack.py runs/p/dflow --aflow runs/p/aflow -o p.html
```

It embeds the streams these lanes read: the rows, the L2's bank accesses and slot operations, and the receivers'
results, words and FIFOs. The PE, lane and edge frames, and the rows' words, are the array page's and nearly all of the
record, so they are left out, and the page's notes say so. A packed bias run is 421 KiB, against its aflow's 13 MB.
`--aflow` needs a version-7 A, timed in picoseconds; `pack.py` refuses it beside a version-6 record.

## What it shows

- **Process lanes.** Each transaction (DMA, BLOCK_MOVE, STREAM, COMPUTE, DRAIN) is drawn as a bar
  on its process's lane over `[cycle, end)`. A joined overlay event is drawn as an outline on the
  same lane, with the first divergence in red.
- **Slot lanes.** Only a layer the record addresses by slot gets slot lanes: not a
  word-addressed L3, and not the RTL's L2 rows. The rule:
  - each transaction that lands a tile in a slot (its destination address) opens a holding at its
    end;
  - a credit that frees the slot (its source address) closes the open holding of its own tile
    there, or else the oldest open one;
  - a holding still open at the record's end is held to the end.
- **An ambiguous overlay is refused.** If two events of one record share an identity once a layer's
  addresses are left out, the page refuses the join rather than match either, as `dflow_diff.py`
  does.
- **Selecting a tile** (from the menu, or by clicking one of its bars) lights its whole life:
  every transaction and slot holding of that tile.
- **The inspector** gives the clicked event's fields and, with an overlay, the joined event's
  start and duration deltas.
- **The record's own `not_modelled` notes** are listed beneath the lanes.

## Not yet

These come with the levels that model them, and the record's intervals for them:

- the Streamer's lane, the links to the array page at a clock, and the invariants panel (#390 step 4);
- the bubbles' causes reaching the banks (#390 step 5);
- the fabric's edges.

## Tests

```bash
python3 tools/visualization/occupancy/test_viewer.py <a.dflow> <b.dflow> [more.dflow ...] --lb <lb.dflow>
```

The page's data layer runs in Node and is checked against `dflow_check`'s reading of the same
records:

- every transaction is on one lane, its process's;
- every slot holding runs from a landing to the credit that frees it, and no slot is held twice
  at once;
- a record joins itself completely;
- the overlay's join matches `dflow_diff.py`'s.

`pack.py` is tested too. The page is loaded in a headless Chromium, if Playwright has one.

```bash
python3 tools/visualization/occupancy/test_viewer_aflow.py <run dir> [<run dir> ...]   # each with aflow/ and dflow/
```

The aflow lanes run in Node against `aflow_check.py`'s reading of the same record. The checks:

- every bank access is on its bank's lane, over its served clock, with its queued time and its stalls;
- every slot state runs from its operation to the next, with the tokens and credits;
- every stream-buffer access is on its buffer's lane;
- every tile the L2 names is a dflow tile.

The page is also served as the debug server serves it, and unfolded and folded in Chromium.
