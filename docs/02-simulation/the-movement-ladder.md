# The movement ladder

The movement ladder (#937) is a set of programs that each move one tile one step, with what every level should
observe written down beforehand. Use it to show a validation facility works on a case you can check by hand, before
you trust it on a program too large to reason about. When a large run goes wrong, it tells you which single
movement to look at first: the first rung that diverges.

The programs, their sidecars and the sidecar format are in `tests/program/ladder/` (its README). This guide covers
what each rung proves, how to run one, and how to read its run in the debug server.
[How to verify the movement ladder](verifying-the-movement-ladder.md) is the procedure: every rung checked against its
sidecar, simplest first, with the commands and what each must print.

## What each rung proves

| Rung | Moves | Proves |
|---|---|---|
| M1 | DRAM -> an L3 slot | A DMA engine writes a tile into the slot the program names, in the slot's bank (slot % banks), from its own memory controller. Only edge nodes take a load (D2). |
| M2 | an L3 slot -> DRAM | A push to the DMA engine frees the slot, and the store writes the tile back unchanged. |
| M3 | an L3 slot -> a neighbour's L3 | A send mover crosses one NoC link, into the neighbour's slot and bank. |
| M3b | L3 -> L3 two hops away | Two one-link pushes in XY order. A send mover reaches only its neighbour (D2). |
| M4 | an L3 slot -> an L2 slot | A feed mover writes its own compute tile's L2, in the L2 slot's bank. |
| M4b | an L3 slot -> an L2 slot, permuted | The mover holds its side operand, the pivot, before it writes; the rows land in the pivot's order. |
| M5 | an L2 slot -> an L3 slot | The drain mover writes its own node's L3. |
| C1 | DRAM -> L3 -> L2 -> L3 -> DRAM | M1, M4, M5 and M2 compose: the stored tile is the input. |
| C2 | L3 -> L3 -> L2 | M3 and M4 compose, across nodes. |
| M6 | one L2 row -> one L1 stream buffer | The Streamer reads one L2 row into one A lane, which holds the vector. No path of the machine's reads a held lane: it is observed only through the harness's backdoor (#962's decision 2a), at L-B and at L-CA. |
| M6, by the program | an L2 row -> an L1 lane -> the identity pass -> the east receiver -> L2 | The same stream, observed through the machine's own path: the pass carries the vector across the PE array unchanged, and the Combiner writes it into L2, bit for bit. |
| M7a | the north receiver -> an L2 slot | The Combiner collects a gemm's result from the north receiving buffer and writes it directly: C = AB, each element its int32 sum. |
| M7b | the north receiver -> ReLU -> an L2 slot | The same collect, transformed: the Combiner applies ReLU as it writes. |
| M7 | DRAM -> L3 -> L2 -> two L1 lanes -> pass -> ReLU -> L2 -> L3 -> DRAM | M1, M4, two M6 streams, the pass, M7b's collect, M5 and M2 compose: the stored tile is the input's two rows, through ReLU. |

Every rung is checked at each level:
- **L-B:** which slots hold which tile at the end, with the words the sidecar works out by hand from the inputs: the
  input's for a move, a row of it for a stream, a product for a gemm, through ReLU for a collect with it. No other
  slot holds anything. An L1 station is read only through the backdoor, and a rung that reads one says so.
- **L-T1:** its legs, in order, each with its process and slot.
- **L-T2:** each leg's 64-byte blocks, and each block's path of resources and verbs; and the schedule: each leg's
  span and every transaction's start and finish, worked out by hand from the decks' rates.
- **L-CA:** the machine runs it, with L-B's values. A lane held to the end is compared with L-B's through the
  backdoor, one log line each side.
- **The records:** every record passes its checker; each L3 residency's address and each DMA engine's DRAM traffic
  are as stated.

Each rung also has a negative twin, a variant that breaks one rule. The facility that should catch it must refuse it
by that rule. Some twins are of the records rather than the program: a record with one field edited must fail its
checker by exactly the rules the sidecar states. If a checker passes a broken twin, it checks nothing.

M1 is also swept: a load into every node and slot of the 1x1, 2x2 and 4x4, 336 cases, checked against the rules for
edge nodes, banks and memory controllers.

## Run the ladder

```bash
ctest --test-dir build -R 'test_movement_ladder|ladder_records' --output-on-failure
```

`test_movement_ladder` runs every rung at every level, each twin, and the sweep. `ladder_records` runs each rung
with `kpu-run --run-dir --aflow on` and checks the records, its PE-array dataflow among them.

To look at one rung's run yourself:

```bash
build/tools/kpu-run/kpu-run --program tests/program/ladder/m3_push_east.dcsp \
    --deploy tests/program/deploy/kpu_dmm_2x2.json --run-dir runs/ladder/m3_push_east --aflow on
python3 tools/debug-server/kpu_debug_server.py --root runs
```

`kpu-run` prints each level's outcome, and writes its records into the run directory. The server serves them to a
browser (`tools/debug-server/README.md`).

## Read a rung's run in the debug server

A rung's run is small enough that every record fits on one screen. Each view shows the rung's one movement, and you
can check it against the sidecar by eye:

| Record | View | What to look for |
|---|---|---|
| `tflow/` (L-T1) and `lt2.tflow/` (L-T2) | the tile-flow viewer | One swimlane row per L3 slot: the tile's residency in the slot the sidecar names. L-T2's transactions are its blocks on the resources of the sidecar's `lt2` paths. |
| `dflow/` (L-CA) and `lb.dflow` (L-B) | the domain-flow debugger | The program, step by step: after the last step, the L3 and L2 residency is the sidecar's `lb.held`. Each transaction links to the Machine view. |
| the run | the Machine view | The die, each block coloured by its use over the window: only the movement's blocks are busy (the DMA engine, the L3 bank, the mover, the NoC link). |
| `mem.mflow` (one per DMA engine) | the memory-side debugger and the DRAM views | The engine's DRAM commands: a load is one ACT and 4 RDs for 256 bytes, a store the WRs. An engine the rung does not use has none. |
| `structure.json` | the floorplan viewer | Where the blocks of the movement are on the die. |
| `aflow/` (with `--aflow on`) | the PE-array view | Node 0's array, clock by clock. M1 to M5 move nothing into it. M6's stream writes one A row into lane 5 and holds it there, whole, streaming nothing. In M6's pass and M7, the rows wait in their lanes until the pass fires. They then stream east together and leave each row's east edge C clocks later, into the east receiver east of the array. The Combiner writes each row into the L2 once it is whole. A pass makes no product, so no PE holds an accumulator for it. M7a and M7b run a gemm: its results pass north into the receiving buffer, and the Combiner writes them into L2 slot 2, through ReLU in M7b. |
| `dflow/` with `aflow/` beside it | the occupancy view | The same clocks as lanes. The L2's banks show each access, and its slots each state. The L1 stream buffers show each row read, written and streamed: a stream's row is drawn held until its pass starts it. The Streamer's lane shows a bar per command, a pass's from its fire to the last element out of the rows it starts. The receivers show the north receiver's words and rows out, and the east receiver's rows held from their first element in to the Combiner's write. |

If a view disagrees with the sidecar, that is a finding. It is in the level, or in the reasoning behind the
expectation. The ladder found these this way:
- a tile-flow record put every L3 residency in bank 0, while its own L-T2 transactions used the slot's bank (#958);
- a hand-written sidecar (C2's) named a push between L3s `push` at L-T1. The level, like M3's sidecar, says `hop`:
  the expectation was wrong;
- M7's sidecar stated the store of Y, a 2 x 16 int8 tile, as 32 bytes written. The DMA engine writes whole 64-byte
  blocks, and L-T2 counts the store as one block, so the record's 64 bytes are right: the expectation was wrong;
- M7a's hand-timed collect read its 16 blocks out of L1 a quarter cycle each, one after another. L-T2 read two at a
  time: it took an L1's ports as interchangeable, so a collect's reads used the Streamer's port too. The level was
  wrong. An L1 stream buffer is tied to one one-directional link of the array's, so it is not double-ported: each
  lane and each receiver is now its own resource with one port, a lane only written by the Streamer and a receiver
  only read by the Combiner. The leg spans agree either way (the L2 bank's write governs a collect), and only the
  transactions show it;
- M6's stream failed its aflow check, A13: the checker gave a stream the drain's gate, where the machine gates a
  stream on its L1 buffer. The checker was wrong (#1003);
- M6's pass and M7's aflow recorded each pass element as a product, with the accumulator open after it, so the
  PE-array view showed a pass as a gemm. The machine made no product: the recorder was wrong (#1010). A5 now refuses
  an accumulator of a pass's command.

## Not yet

- **A pass of B lanes** into the south receiver, and a receiver held to the end: L-CA refuses both by name (#962).
- **A generator:** `kpu-csp-gen --algo move`, which would write a rung and its expected observations. The sweep
  generates its programs in the test instead.
