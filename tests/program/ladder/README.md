# The movement ladder (#937)

Single-transformation programs: each moves one tile one step on the KPU and nothing else, with what every level
should observe written down in advance. Every validation facility can then be shown working on a case small enough
to reason about by hand, before it is trusted on a prefill (the debug ladder: simplest first, find the first rung
that diverges).

`tests/cycle/test_movement_ladder.cpp` runs every rung here at L-B, L-T1, L-T2 and L-CA. Its ctest is
`test_movement_ladder`.

## The rungs

| Rung | File | Transformation | Mesh |
|---|---|---|---|
| M1 | `m1_load` | DRAM -> one L3 slot | 1x1 |
| M1 | `m1_load_2x2` | DRAM -> another node's L3 slot, on memory controller 1 | 2x2 |
| M2 | `m2_store` | L3 slot -> DRAM: a push to the DMA engine, then its store | 1x1 |
| M3 | `m3_push_east` | L3 tile -> its east neighbour's L3, over one NoC link | 2x2 |
| M3b | `m3b_push_two_hops` | L3 -> L3 two hops away: two pushes in XY order, one link each (D2: a send mover reaches only its neighbour) | 2x2 |
| M4 | `m4_feed` | L3 slot -> one L2 slot, the A-side BlockMover's write into an L2 bank | 1x1 |
| M5 | `m5_drain` | L2 slot -> L3 slot, the drain mover | 1x1 |

Every rung is also checked by `csp-check` (D0–D4): a rung is a sound program on its deck.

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
| `m5_drain_twin_other_node` | a drain into another node's L3 | the reader (the program's structure) |

A twin's sidecar names its refuser and the rule, and a piece of the message:

```json
{"rung": "M4", "twin_of": "m4_feed", "deck": "kpu_dmm_1x1.json",
 "refused": {"by": "csp-check", "rule": "D4", "message": "l3[0]:2"}}
```

`by` is `csp-check` (`check_distributed`, which must report the rule with the message in it) or `parse` (the reader,
which must throw with the message in it; `rule` is empty).

Not yet:
- **M4b**, a permuted or epilogue feed.
- **The compositions:** a round trip, and L3 -> L3 -> L2.
- **Twins in the records:** a tile-flow record with a slot edited (TF12), an L-T2 transaction past its leg (TF17),
  a DRAM timing edit (M5).
- **The machine records' expectations.**
- **M6/M7**, a Streamer's L2 row into one L1 stream buffer, and a drain-out. They wait until L1 is modelled (#389, #390; the user's decision, 2026-12-20).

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
