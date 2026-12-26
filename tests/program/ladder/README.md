# The movement ladder (#937)

Single-transformation programs: each moves one tile one step on the KPU and nothing else, with what every level
should observe written down in advance. Every validation facility can then be shown working on a case small enough
to reason about by hand, before it is trusted on a prefill (the debug ladder: simplest first, find the first rung
that diverges).

`tests/cycle/test_movement_ladder.cpp` runs every rung here at L-B, L-T1, L-T2 and L-CA. Its ctest is
`test_movement_ladder`. The guide, with how to read a rung's run in the debug server, is
`docs/02-simulation/the-movement-ladder.md`. The procedure to verify every rung, step by step, is
`docs/02-simulation/verifying-the-movement-ladder.md`.

## The rungs

| Rung | File | Transformation | Mesh |
|---|---|---|---|
| M1 | `m1_load` | DRAM -> one L3 slot | 1x1 |
| M1 | `m1_load_2x2` | DRAM -> another node's L3 slot, on memory controller 1 | 2x2 |
| M2 | `m2_store` | L3 slot -> DRAM: a push to the DMA engine, then its store | 1x1 |
| M3 | `m3_push_east` | L3 tile -> its east neighbour's L3, over one NoC link | 2x2 |
| M3b | `m3b_push_two_hops` | L3 -> L3 two hops away: two pushes in XY order, one link each (D2: a send mover reaches only its neighbour) | 2x2 |
| M4 | `m4_feed` | L3 slot -> one L2 slot, the A-side BlockMover's write into an L2 bank | 1x1 |
| M4b | `m4b_feed_permuted` | L3 slot -> L2 slot, the rows in a pivot's order: the mover holds its side operand, the pivot, before it writes | 1x1 |
| M5 | `m5_drain` | L2 slot -> L3 slot, the drain mover | 1x1 |
| C1 | `c1_round_trip` | DRAM -> L3 -> L2 -> L3 -> DRAM, M1, M4, M5 and M2 in turn: the stored tile is the input's | 1x1 |
| C2 | `c2_push_then_feed` | L3 -> a neighbour's L3 -> its L2, M3 then M4 | 2x2 |
| M6 | `m6_stream` | one L2 row -> one L1 stream buffer, the Streamer's stream into A lane 5, held (read through the backdoor) | 1x1 |
| M6 | `m6_stream_pass` | the same stream, then the identity pass into the east receiver and the Combiner's collect into L2 | 1x1 |
| M7a | `m7a_collect` | a gemm's result from the north receiver -> one L2 slot, written directly | 1x1 |
| M7b | `m7b_collect_relu` | the same collect through ReLU | 1x1 |
| M7 | `m7_pass_collect` | DRAM -> L3 -> L2 -> two L1 lanes -> pass -> ReLU -> L2 -> L3 -> DRAM | 1x1 |

C1 and C2 are compositions. Each step's observations are its rung's, and the composition shows they hold together,
not only alone.

M4b's pivot is a program input, an int32 vector tile of 16 entries: entry d is the row swapped with row d, from d to
15. `distributed_inputs` makes an input that a feed permutes by a valid pivot (a pattern that swaps some rows and
keeps others). The sidecar states the held tile as A's rows in the order the swaps give, worked out by hand:

```json
"l2[0]:2": {"tile": "S[0,0]", "rows_of": "A[0,0]", "order": [4, 13, 8, 5, 0, 3, 2, 1, 12, 15, 10, 7, 6, 11, 14, 9]}
```

Every rung is also checked by `csp-check` (D0–D4): a rung is a sound program on its deck.

## L-T2's schedule

A sidecar's `lt2` paths say which resources a leg's blocks cross, not when. Its `lt2_timed` section says when:

```json
"lt2_timed": {
  "makespan": 11,
  "legs": [{"leg": "load", "tile": "A[0,0]", "start": 0, "finish": 11}],
  "transactions": [["load", "A[0,0]", "memory[0]", "read", 0, 0, 3.7501], ...]
}
```

A transaction is its leg, tile, resource, verb, block, start and finish, in KPU cycles, in the run's order: leg by
leg (a leg's side operands first), hop by hop, block by block. `test_movement_ladder` checks the makespan and the
legs' spans exactly, and each time within 1e-3 cycle.

The sections are worked out from the decks' rates and the plan's rules (`docs/plans/lt2-resource-transactional.md`
§3.3), not read from a run. `lt2_by_hand.py` states the rules again, apart from `distributed_resource.hpp`, and
writes them (`--write`); without it, it checks that each sidecar's section is the rules' (ctest
`ladder_lt2_by_hand`). A disagreement between it and the run is a finding in one of the two. Its docstring lists the
rules and the rates, and the one assumption beyond the plan: a leg starts when the leg it waits for finishes, with no
command latency.

What the times catch that the paths do not: a schedule on one DRAM channel (every rung fails), hops run one after
another rather than pipelined (every rung), and a permuted tile written before its pivot is read (M4b only).

## The negative twins

Each rung has a broken variant, `<rung>_twin_<what>.dcsp`, which the facility that should catch it must refuse, by
the rule it breaks. A checker that passes the broken twin checks nothing.

| Twin | Broken how | Refused by |
|---|---|---|
| `m1_load_twin_full` | a load into slot 16 of a 16-slot L3 | csp-check D4 |
| `m2_store_twin_no_push` | a store on a channel no mover pushes on | csp-check D3 |
| `m3_push_twin_diagonal` | an east send mover pushing to the diagonal node | csp-check D2 |
| `m3b_twin_reads_short` | a staging slot that declares 2 reads, and is read once | csp-check D4 |
| `m4_feed_twin_wrong_slot` | a feed from a slot the load did not fill | csp-check D4 |
| `m4b_twin_pivot_unloaded` | a permuted feed whose pivot slot nothing fills | csp-check D4 |
| `m5_drain_twin_other_node` | a drain into another node's L3 | the reader (the program's structure) |
| `m6_stream_twin_lane_outside` | a stream into A lane 64 of a 64-row array | csp-check D4 |
| `m6_stream_twin_row_outside` | a stream of row 16 of a 16-row tile | the reader |
| `m6_stream_pass_twin_reads_twice` | a lane that declares 2 reads: an L1 station streams its contents once | the reader |
| `m7a_collect_twin_wrong_receiver` | a collect from the east receiver, which nothing fills | csp-check D4 |
| `m7b_collect_relu_twin_held_receiver` | a gemm that holds the north receiver to the end, read by the collect | csp-check D4 |
| `m7b_collect_relu_twin_stage_order` | ReLU before a scale: the stages out of the Combiner's order | the reader |
| `m7_pass_collect_twin_collect_lane` | a collect from an L1 lane, which is no receiver | the reader |

A twin's sidecar names its refuser and the rule, and a piece of the message:

```json
{"rung": "M4", "twin_of": "m4_feed", "deck": "kpu_dmm_1x1.json",
 "refused": {"by": "csp-check", "rule": "D4", "message": "l3[0]:2"}}
```

`by` is `csp-check` (`check_distributed`, which must report the rule with the message in it) or `parse` (the reader,
which must throw with the message in it; `rule` is empty).

## The sweep

A rung generated across a table, instead of a file a case: `test_movement_ladder`'s second test case runs M1, a
load, into every node and every slot of the 1x1, 2x2 and 4x4 decks (336 cases). Its expectations come from three
rules, stated in the test and not read from the code under test:

| Rule | Expected |
|---|---|
| A DMA engine reaches the mesh only at an edge node (D2) | an interior node's load (the 4x4's nodes 5, 6, 9 and 10) is refused: "has no edge port" |
| An L3 slot s is in bank s % banks | L-T2's write is to `l3[n].bank[s % 4]` |
| `dma[c, e]` reads memory controller c | L-T2's path starts at `memory[c] read` |

Every accepted case holds the input tile in its slot at L-B, and nothing else. It takes one load leg at L-T1, and
four 64-byte blocks `memory[c] -> dma[c, e] -> l3[n].bank[s % 4]` at L-T2. It runs at L-CA with L-B's values.
Breaking the bank rule in the test fails all 272 accepted cases; breaking the edge rule fails 32.

M6 and M7 (#962) state their tiles in the forms below, worked out by hand:

```json
"l1[0].a:5": {"tile": "A[0,0] row 3", "vector_of": "A[0,0]", "row": 3}
"l2[0]:2":   {"tile": "C[0,0]", "product_of": ["A[0,0]", "B[0,0]"], "relu": true}
"stored":    [{"tile": "Y[0,0]", "rows_of": "A[0,0]", "order": [3, 9], "relu": true}]
```

- **`vector_of`:** one row (`row`) or column (`col`) of a tile, as an L1 lane holds it.
- **`product_of`:** the product of two tiles, each element its sum in the held tile's number system.
- **`relu`:** each element's max with 0, in the held tile's number system.
- **An L1 station** (`l1[n].a:m`, `l1[n].north`) is read only through the harness's backdoor (#962's decision 2a). A
  rung that names one in `lb` says `"observed": "backdoor"`, and its `lca.backdoor_lanes` counts the lanes L-CA
  compares with L-B's that way.

## The machine records

`check_records.py` runs each rung with `kpu-run --run-dir --aflow on` (ctest `ladder_records`):
- **Every record passes its checker:**
  - `tflow/` and `lt2.tflow/` with `tflow_check.py`, TF1–TF17;
  - `dflow/` and `lb.dflow` with `dflow_check.py`;
  - each DMA engine's `mem*.mflow` with `mflow_check.py`, M1–M11;
  - node 0's PE-array dataflow, `aflow/`, with `aflow_check.py`, A0–A29 (#1001 step 4). The rungs before M6 stream
    nothing into the array, so their aflow carries no schedule map, and A19 is reported as not checked on them.
- **Each L3 residency's address is as stated, in both tile-flow records:** its tile, module, slot and bank. The
  bank is the slot's in the deck's interleave (slot % banks).
- **Each DMA engine's DRAM traffic is as stated:** its loads and stores, and the bytes it read and wrote. An engine
  the sidecar does not name moved nothing.
- **Each record twin fails its checker by exactly the rules it states.** A twin is a copy of one record with
  fields edited.

| Rung | Record | Edit | Fails |
|---|---|---|---|
| M3 | `tflow` | `l3[1]:6`'s bank set to 3; it is bank 2 of 4 | TF12 |
| M3 | `lt2.tflow` | the load's first block moved to the end of the run | TF17, and TF16: the blocks behind it now come first |
| M2 | `mem.mflow` | the store's DRAM checked against a tRCD no ACT-to-CAS gap meets | M5 |
| M7 | `lb.dflow` | the collect step's process set to the Streamer | E8: a collect is the Combiner's |
| M7 | `dflow` | L-CA's first stream step's process set to the Combiner | E8: a stream is the Streamer's |
| M7 | `lb.dflow` | the collect step's kind set past the record's eight | E1 |
| M6 | `aflow` | the stream's command entry without `stream` | A13: a stream's fire gates on its L1 buffer, not the drain |
| M7 | `aflow` | a held A row's first element a clock early | A8: a held stream row streams the clock after its pass fires |
| M7 | `aflow` | the first element out of the east edge one more in value | A28: it holds the row's last PE's value |
| M7 | `aflow` | the first east row written a clock early | A29: it is written no earlier than it is whole |

E8 (`dflow_mesh_check.py`, #962) is the rule M7's twins break: every step's process is its kind's, a stream the
Streamer's and a collect the Combiner's. Before it, a record naming a collect the Streamer's passed.

The records check found that a csp 2 tile-flow record declared one L3 bank and placed every residency in bank 0.
Its own L-T2 transactions used the slot's bank of the deck's 4, so `l3[1]:6` was bank 0 in one table and bank 2 in
the other. The record now takes the deck's banks.

A rung's `records` section:

```json
"records": {
  "l3": ["A[0,0] @ l3[0]:0 bank 0", "A[0,0] @ l3[1]:6 bank 2"],
  "mflow": {"mc[0]/dma[0]": {"loads": 1, "stores": 0, "read": 256, "written": 0}},
  "twins": [{"record": "tflow", "rule": "TF12", "message": "says bank 3",
             "edits": [{"table": "residency", "column": "bank", "row": 1, "value": 3}]}]
}
```

- **`l3`:** every L3 residency of the run, one string each.
- **`mflow`:** each engine that touched DRAM, by the end of its device name.
- **`twins`:** each edit is one of:
  - a table's cell (`table`, `column`, `row`, `value`; `"makespan"` is the record's);
  - a manifest field (`manifest`, its path dotted, a list's item by its index: `nodes.0.commands.0.stream`, and
    `value`);
  - a field of one record of an aflow stream (`stream`, `field`, `value`): the `nth` (from 0) of the records whose
    fields are as `where` gives them, on node 0 or `node`. `value` is a number, or `{"add": n}` to the field's own;
    `nth` and `n` are whole numbers, `nth` 0 or more.
    Only fixed-width streams: `rows`, `edges`, `fires`, `results`, `rwords`, `banks`, `slots`, `east`.
  An edit the record cannot take, or a twin of a record the run does not write, is a failure of the rung, named as
  the sidecar's. `ladder_records_selftest` (`test_check_records.py`) checks that each is reported, and that a rung that
  raises fails alone.
  - `rule` must be reported, with `message` in it.
  - `also` lists the other rules the edit breaks. The checker must report exactly these.

## A rung's sidecar: `<rung>.expect.json`

Written by hand from the architecture, never read back from a run (the user's decision, 2026-12-20). A level that
disagrees with it is a finding: in that level, or in the reasoning behind the expectation.

```json
{
  "rung": "M1",
  "transformation": "DRAM -> one L3 slot",
  "deck": "kpu_dmm_1x1.json",
  "lb": {
    "held":   {"l3[0]:5": "A[0,0]"},
    "free":   ["l3[0]:0", "l2[0]:0"],
    "stored": []
  },
  "lt1": [{"leg": "load", "process": "dma[0, 0]", "tile": "A[0,0]", "slot": "l3[0]:5"}],
  "lt2": [{"leg": "load", "tile": "A[0,0]", "blocks": 4,
           "path": ["memory[0] read", "dma[0, 0] write", "l3[0].bank[1] write"]}],
  "lca": {"ok": true}
}
```

- **`deck`:** a deck in `tests/program/deploy/`.
- **`lb.held`:** each slot that holds a tile at the end, and which tile. Its words must be the input tile's: a move
  changes no value. Inputs come from `distributed_inputs(p, 3)`.
- **`lb.free`:** slots that must be free at the end. These include a moved tile's earlier slots, and slots the
  program never names.
- **`lb.stored`:** tiles in DRAM at the end, equal to the input's.
- **`lt1`:** L-T1's legs, in its order. Each gives the leg (`load`, `feed`, `drain`, `push`, `hop`, `store`, ...), the
  process, the tile, and the slot it fills (`null` for none).
- **`lt2`:** L-T2's legs, in its order. Each gives the leg, the tile, its 64-byte blocks, and the path every block
  takes: resource and verb, in ADR 0002 §3.3's vocabulary (`distributed_resource.hpp`). A slot's bank is the slot
  mod the deck's banks; a 16 x 16 int8 tile is 256 bytes, 4 blocks.
- **`lca.ok`:** whether the machine runs it to the end with L-B's values.
- **`lca.backdoor_lanes`:** for a rung observed through the backdoor, the L1 lanes held to the end, each compared with
  L-B's through it.
