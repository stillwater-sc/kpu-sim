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

- L2 bank lanes and bank conflicts (#401, slice 1's second PR);
- L1 stream buffers and the Streamer's sequencer (#389);
- the fabric's edges, the result buffers and the accumulator (#385, #389);
- the invariants panel (credit conservation per slot, drain collisions, bubbles).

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
