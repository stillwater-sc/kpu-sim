# Tile-flow viewer

Step 1 of the tile-flow debugger (#286; `docs/plans/tile-flow-debugger.md`): where every tile
was, and when, on the physical floorplan and as station swimlanes.

```bash
# a program bound to a 2x2 mesh, and its run: tflow/ is L-T1's record (version 7, each node's stations)
kpu-csp-gen --algo matmul --distributed --size 64 --tile 16 --target tests/program/deploy/kpu_dmm_2x2.json -o p1.dcsp
kpu-run --program p1.dcsp --deploy tests/program/deploy/kpu_dmm_2x2.json --run-dir runs/p1

# check it, then look at it
python3 tools/trace/tflow_check.py runs/p1/tflow
python3 tools/visualization/tileflow/pack.py runs/p1/tflow -o run.html
```

The debug server links a run's `tflow/` here (`index.html?bundle=<its url>`). Records of versions 3 to 6, which
kpu-sim's retired flat path wrote (the one-format migration, M3d-2b), still open; the checked-in ones are in
`tests/fixtures/v6`, and `bind.py` derives a spatial binding for them against a floorplan (`kpu-floorplan --json`).

Open `run.html` in a browser. It needs no server and no other file. Alternatively, open
`index.html` and choose the bundle folder (and floorplan) with the file pickers.

**Zoom (swimlanes and the occupancy strip share one time window):** drag across the swimlanes
or scroll the wheel over them to zoom in around the pointer; scroll the other way, press
**Zoom out** (or `-`) to double the window, **Back** (or Backspace) to return to the previous
view, and **Whole run** (or `0`) to see everything. Click to move the cursor.

At L-T1 the viewer draws L3 and the movers as pooled fills, because the record holds a pool
occupancy, not a per-tile one. L2 and L1 are hatched as not modelled. It does not check
invariants: that is `tflow_check.py`'s job.

**Version 6 (L2 staging and the fabric; `docs/plans/l2-reuse-and-fabric-pipeline-view.md` step 4).**
After the L3 slot rows, the swimlanes draw:
- one row per L2 slot of a program that stages (`stage ... in l2 { }`). Each staged copy is drawn
  from its stage Move's credit to its `L2Release`, and hovering it shows the tile and how many
  Feeds read it. In such a program L2 is modelled, with the program's slots as its capacity. A
  transient copy, fed once, holds no L2 credit and is not drawn;
- two rows per compute tile: `<cf>/in`, the chains' operands entering `[in0, in1)`, and
  `<cf>/out`, their results leaving `[in1, out1)`. Hovering names the chain and its phase (fill,
  steady, tail). These are L-T1's output-stationary phases, uncalibrated.

A version-6 record of a staged program is checked in, `csp_staged.tflow` in `tests/fixtures/v6`:

```bash
(cd build && ctest -R v6_fixtures_extract)
python3 tools/trace/tflow_check.py build/tests/v6_fixtures/csp_staged.tflow   # TF1-TF14
python3 tools/visualization/tileflow/pack.py build/tests/v6_fixtures/csp_staged.tflow -o staged.html
```

The same program run today (`kpu-csp-gen ... --stage-a`, then `kpu-run --run-dir`) writes a version-7 record, whose
stations are each node's L3, L2, L1 and compute tile.

**The L1 stations (#962).** A program that states its L1 stations (a `stream`, a `pass`, a call into a receiver, a
`collect`) has its node's L1 modelled: one swimlane row per station it names (`l1[0]/a:5`, an input lane;
`l1[0]/east`, a receiver), a lane holding its vector from its stream to its pass and a receiver its tile from its call
to its collect. Each `collect` is the Combiner's move (hop `cmb:l1->l2`), on its own `combiner` mover row; each
`stream` is the Streamer's. Where a call names L2 operands, its Streamer is implicit and its operand lanes are not
drawn; a receiver the call names (`gemm(l2[0]:0, l2[0]:1) ... at l1[0].north`) still has its row. At L-T2 the
resource rows list each lane (`l1lane`, written by the Streamer only) and receiver (`l1receiver`, read by the Combiner
only), one port each: an L1 stream buffer is one-way.

**L-T2's resource rows (#286).** A run that times the program at L-T2 also writes `lt2.tflow/`: the same version-7
record timed at L-T2, plus every resource of the deployment and each transaction it performed. Opened here, it adds a
**Resource transactions** panel under the swimlanes: one row per resource (DRAM, DMA engines, L3 banks, BlockMovers,
NoC links, L2 banks, Streamers, compute tiles; the NoC links are those the program's hops cross, since L-T2 has a link
only once a program hops over it), each pixel coloured by the verb that held it most (read, write, push)
and as strong as the share of the resource's ports in use; more in flight than ports is red (a bug: TF15). Hover for
the transactions at a cycle (tile, block, action, leg, how long it waited for another leg); click for the resource's
utilization. These rows are the record's, not derived.

```bash
python3 tools/trace/tflow_check.py runs/p1/lt2.tflow        # TF1-TF17
python3 tools/visualization/tileflow/pack.py runs/p1/lt2.tflow -o lt2.html
```

**Per-resource rows need a binding.** The L-T1 executor pools L3 and binds moves to lanes,
not places. `bind.py` derives the places by stated policies:
- a DRAM layout of the tensors;
- the DMA engine of each transfer, by address-interleaved memory controller;
- the home L3 tile of each tile;
- the BlockMover of each move;
- the NoC route of each burst.

With a binding the swimlanes are organized as DRAM traffic, memory controllers, DMA engines,
L3 tiles, compute tiles, NoC ports and NoC hubs, and a DRAM address map appears above them.
Every derived row says so. The timing is the executor's; only the place is derived.
`test_bind.py` checks a binding's consistency.
