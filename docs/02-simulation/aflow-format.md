# The PE-array dataflow record: `aflow`, format `kpu-aflow` version 8

**Tracking:** #836. **Design:** `docs/plans/pe-array-dataflow-view.md`. **Writer:**
`include/sw/kpu/cycle/record/aflow_recorder.hpp`. **Tests:** `tests/cycle/test_cycle_aflow_recorder.cpp`.

`aflow` records, for an L-CA node, the transaction that turns a wide L2 row into one element a clock (the L1
stream buffers) and every storage location of the PE array, clock by clock. Only L-CA has that state, so only an
L-CA machine run writes it. The record copies the components' own state where they hold it; it never rebuilds it
from a formula.

**Version 2** adds the values, for the value view: each PE location's and edge element's 32-bit word, and each
written row's words (a new `words` stream). The readers (`aflow_check.py`, `check_run_dir.py`, the PE-array view)
read version 1 too, with no values.

**Version 3** (#879, the array schedule view) adds each Streamer command's **fire**: the clock it fired, and the first
clock each of the conditions it waits on held. A command fires in the first clock all of them hold, so the ones that
held last are what it waited on, and every bubble between two commands names its cause (a tile not yet in L2, the
result slot's credit, the drain rule, the L1 credit). The readers read versions 1 and 2 too, with no fires.

**Version 4** (#891 step 5, `docs/plans/result-path.md` §3.5) adds the **result side**: the Combiner's receiving L1
stream buffer, where each column's results are steered by their phase bit into one of two FIFOs and assembled into
rows for the L2. It adds three streams:
- `results`: each array result row's first word in, the clock it was whole, and its write;
- `rwords`: every result word into a phase FIFO, with the tile and row the receiver gave it;
- `fifos`: the FIFOs' occupancy.

So the interleave of two tiles' results, each row's assembly and its wait for the L2 are in the record. The readers
read versions 1 to 3 too, with no result side.

**Version 5** (`docs/plans/block-algebra-programs.md` §3.1) has version 4's streams and widths, and stream buffers
as deep as the array's sides: an A stream buffer holds R elements and a B one C. One L2 read writes one **vector**
into one buffer, which streams it out one element a clock. A command consumes a sequence of tiles, so an A or B row
is one vector, a tile's row (A) or column (B): a command's lane is written with one row a tile, in turn (a partial
tile's may be shorter), and an element's `k` (in the pes and edges streams) is its place in the lane's stream for the
command. The manifest's `a_lane_depth` and `b_lane_depth` replace `lane_capacity`. The readers read versions 1 to 4
too, where an A or B row holds the lane's elements of the command's every tile.

**Version 6** (#390, `docs/plans/resource-occupancy-per-clock.md` §3.1) adds the **L2's banks**: a `banks` stream
with every access a bank port served, in L2 clocks, and the clocks it waited for its bank's port; the manifest's `l2`
(the L2's geometry and clock) and `bank_stats` (the L2's own counters, which the stream sums to). So a bank conflict
names the access that waited, its client and its tile, not only a count. The readers read versions 1 to 5 too, with
no banks. The L1 stream buffers' accesses need no new stream: each is already a record (a row's write and stream, a
result word in, a result row out).

**Version 8** (#1001 step 3) adds the **east receiver**: an `east` stream with each row a pass hands out of the
array's east edge (its first element in, whole, and written into the L2's crossing), and the edges stream's east edge,
`4`, each pass element leaving it. So an identity pass's path, from its held lanes through the array into the east
receiver and out to L2, is in the record end to end. The readers read versions 1 to 7 too.

**Version 7** (#390 step 2) adds the **L2's slots**: a `slots` stream with every slot-pool operation, where the L2 makes
it (acquire, signal, take, done, release, reacquire), with the slot's state before and after and its tile; and the
`l2` entry's clock phases, so an L2 clock and a KPU clock are joined in picoseconds. So a slot's FILLING, READY and
READING spans, its tile-ready token and its credit's return are the L2's own, not inferred from its reads. The
readers read versions 1 to 6 too.

## Taking one

```bash
build/tools/kpu-run/kpu-run --program runs/matmul/one_tile.csp \
    --deploy tests/program/deploy/kpu_dmm_1x1.json --run-dir runs/matmul/one_tile --aflow on
```

`--aflow` needs `--run-dir`, and writes `aflow/` there; `run.json` names it as the artifact `aflow`. Its value is
`on` (node 0, the whole run, a 256 MB cap) or comma-separated keys:

| Key | Meaning | Default |
|---|---|---|
| `node=<n>` | a node to record; repeat it for more (`node=0,node=3`) | node 0 |
| `from=<clock>`, `to=<clock>` | the KPU clocks `[from, to)` recorded | the whole run |
| `cap=<MB>` | the record's size limit, in MiB | 256 |

A node not in the program's mesh is refused (exit 2). A node in the mesh that does not compute has no PE array, and
a node with more than 65535 Streamer commands does not fit the record's u16 command field: kpu-run says so in its
summary and records the others. A recording that reaches its cap stops at that clock, and
the manifest says `truncated_at`; the run goes on, and kpu-run's summary says `TRUNCATED`. A run without `--aflow`
writes no `aflow/`, removes an earlier run's, and runs exactly as it would have: the hooks are one null test per
component per clock.

**Sizes, measured:** the matmul guide's one-tile run (a 16 × 16 tile on the 64 × 64 array, 287 clocks) records
0.9 MB; its 2 × 2 mesh run with bias (`--m 32 --n 64 --k 48 --tile 16 --init bias`, 1321 clocks) 6.4 MB for node
0 and 25.8 MB for all four nodes. The pes stream is most of it. Version 2's values add about a third to version 1's
(0.7, 4.9 and 19.5 MB).

## The bundle

```
aflow/
├── manifest.json     format kpu-aflow, version 2
├── node<n>.rows      each L2 row's transaction
├── node<n>.lanes     each clock: every L1 stream buffer's state
├── node<n>.pes       each clock: every occupied PE location
├── node<n>.edges     each element crossing the array's edges
├── node<n>.words     each written row's words (version 2)
├── node<n>.fires     each Streamer command's fire, and what it waited on (version 3)
├── node<n>.results   each array result row in the receiving buffer: in, whole, written (version 4)
├── node<n>.rwords    each result word into a phase FIFO (version 4)
├── node<n>.fifos     each clock the phase FIFOs hold anything: every column's two occupancies (version 4)
├── node<n>.banks     each L2 bank access, as a port served it (version 6)
├── node<n>.slots     each L2 slot-pool operation, the slot's state before and after (version 7)
└── node<n>.east      each row a pass hands into the east receiver: in, whole, written (version 8)
```

It is written into `aflow.tmp/` and renamed, so a reader never sees half a record. Every stream is little-endian
and fixed-width (the u16s are not aligned), so a browser reads it with a `DataView`.

### manifest.json

```jsonc
{
  "format": "kpu-aflow", "version": 7,
  "producer": "kpu-run 0.11.0",
  "clock": { "domain": "kpu", "period_ps": 1000.0 },
  "window": { "from": 0, "to": null },      // to: null is the whole run
  "cap_bytes": 268435456,
  "end": 287,                               // the KPU clock the run stopped at
  "truncated_at": null,                     // or the clock the cap was reached at
  "tiles": { "1": "C[0,0]", "5": "A[0,0]" }, // a mesh run's tile keys by name (see below); absent if the run names none
  "failure": "...",                         // present only when the run stopped on one (an L1Fault, say)
  "incomplete": "...",                      // present only when the recording stopped short of its cap, and why
  "nodes": [ {
      "node": 0,
      "block": "dmm1x1/cf[0]/array",        // the structure record's pe_array block
      "array": "node0.array",               // the array component's name, the one a fault message gives
      "rows": 64, "cols": 64,               // R and C: the array, and the A and B stream buffers
      "a_lane_depth": 64, "b_lane_depth": 64,   // version 5: the elements a stream buffer holds, one vector: R and C
                                            //   (lane_capacity before version 5: one L2 row's)
      "read_delay": 32,                     // D: the Streamer's read pipeline, from a read to its write
      "schedule": { "tau": [1, 1, 1],       // the array's space-time map (#917): point x = (i, j, k) runs at tau.x,
                    "u": [0, 0, 1] },       //   u the axis it projects out (output-stationary); absent before #917
      "values": { "element": "int8",        // the number systems of the values (version 2), as universal_dtypes
                  "accumulator": "int32" }, //   names them: int8 into int32, or fp32 into fp32
      "commands": [ { "id": 0, "k": 16, "a_lanes": 16, "b_lanes": 16, "init_lanes": 0,
                      "first": true, "last": true, "vector": false, "result": true,
                      "stream": false, "pass": false,   // #962's stream (one row held in a lane) and pass (#1001);
                                                        //   absent before #962, read as false; at most one of
                                                        //   vector, stream and pass (a gemm has none)
                      // a stream only: "side": "A", "lane": 5, the lane it holds its row in; a pass only: "lane":
                      //   its first lane, its lanes [lane, lane + a_lanes) (#1001 step 2)
                      "step": 41,              // its program step: the dflow's STREAM event's (null: none)
                      // version 3: the L2 slots its operands are read from, and its result's (null: none); the
                      // tiles themselves are named by its step, the program's call
                      "operands": { "a": { "slot": 0 }, "b": { "slot": 1 } },
                      "result_tile": { "slot": 2, "merge": false } } ],
      // version 4: the receiving buffer (null when the node's Combiner was not observed): each phase FIFO's depth,
      // and the result tiles a phase holds at once
      "receiver": { "fifo_depth": 64, "phase_tiles": 3 },
      // version 6: the L2 (null when it was not observed), and its counters at the run's end, one entry per bank
      "l2": { "period_ps": 4000.0, "period": [4000, 1], "phase_ps": 0, "kpu_period": [1000, 1], "kpu_phase_ps": 0,
              "slots": 8, "rows_per_slot": 256, "banks": 4, "row_bytes": 64, "read_latency": 4,
              "read_ports": 2, "write_ports": 1, "movers": 4, "bank_skew": false },
      // a grouped L2 (cycle/compute/l2.hpp's BANK GROUPS) adds its map, both or neither:
      //   "group": 4, "slot_groups": [0, 0, 1, 1, 2, 2, 3, 3]   (banks a group; each slot's group)
      "bank_stats": [ { "bank": 0, "reads": 148, "writes": 148, "stalls": 0,
                        "waited": [0, 0, 0, 0, 0, 0, 0] } ],   // by client, the banks stream's order (below)
      "counts": { "rows": 32, "pes_frames": 109, "lanes_frames": 32, "edges": 1536, "words": 512, "fires": 1,
                  "results": 16, "rwords": 1024, "fifos_frames": 40, "banks": 1184, "slots": 800 },
      "streams": { "rows": "node0.rows", "lanes": "node0.lanes", "pes": "node0.pes", "edges": "node0.edges",
                   "words": "node0.words", "fires": "node0.fires", "results": "node0.results",
                   "rwords": "node0.rwords", "fifos": "node0.fifos", "banks": "node0.banks",
                   "slots": "node0.slots" }
  } ]
}
```

A command is the node's Streamer command, numbered from 0 in the order it fires; `commands[i]` describes command
`i` everywhere in the streams. Its `step` is its program step, the one the run's `dflow` record gives its `STREAM`
(or `VECTOR`) event: node n's command c is its c-th call in L-B's executed order (`machine_command_steps`). The steps
rise with the ids (`aflow_check.py` A0). A command with no call to join names `null`, and a record written before
the steps (#836's `STREAM` link) has no `step` at all; a reader takes both as no step. The field is optional, so the
version stays 1. The domain-flow debugger links a `STREAM` event to the PE-array view by it, and the view links back.

### node\<n\>.rows: the L1 stream-buffer transaction, 36 bytes a row (32 in version 1)

```
u32 issued      the clock the Streamer read the row from L2
u32 returned    the clock it came back (0xFFFFFFFF, here and in the next three: not by the record's end, the run
                or the recording having stopped first)
u32 written     the clock it was written, whole, into its stream buffer (or onto the init links, or the vector buffer)
u32 first_out   the clock its first element left the stream buffer; an init row: its write clock
u32 last_out    the clock its last element left; an init row: its write clock
u8  side        'A', 'B', 'I' (an init row) or 'V' (a vector command's row, into the L1 vector buffer)
u16 lane        the stream buffer (A, B), the init's row (I), or the operand's row (V)
u16 command
u16 l2_slot, l2_row    where in L2 it was read. An A or B row: lane m's vector v of a command whose operand starts at
                the slot's row r is row r + v·D + m, D the side's lane depth (one vector an L2 row,
                block-algebra-programs.md step 1b); runs before step 1b read r + m for every vector
u16 elements    the elements written (A, B: one vector, at most the side's depth), the init words (I), the vector
                row's words (V)
u8  flags       bit 0 first, 1 last (the reduction chain's), 2 init (A and B of a command with an init),
                3 negate, 4 seamless, 5 copy; bits 6-7 a vector row's lane of the vector buffer (0 A, 1 B, 2 C)
u32 words_at    (version 2) its first word in node<n>.words; 0xFFFFFFFF: none (a vector row, whose bytes are the
                Combiner's, or a row not written by the record's end). An A, B or init row written has `elements` words
```

A lane's A or B rows of one command are its vectors, one a tile, in the tiles' order (version 5): a row's first
element is element k0 of the lane's stream, k0 the elements of the lane's earlier rows of the command. Its words are elements k0 to
k0 + elements - 1, and a lanes frame's `streamed_k` is the element's place in its row.

Rows are in the order the Streamer read them, and are recorded whole for the run, whatever the clock window, until
the cap stops the recording.

- **The slack** of a row is `written − returned`: the clocks it waited in the read pipeline. The narrowest over
  the run is `read_delay − max_round_trip()`.
- **The stagger:** lane m of a command is read at `a + 1 + lead + m` (a, the clock the command fired) and written
  at `issued + D`, so lane m is written one clock after lane m − 1. The lead is 0, except for A and B of a command
  with an init: its init rows are read first, at `a + 1 + m`, and A's and B's wait R clocks more (`Streamer::fire`),
  so every init lands before its reduction starts.
- **The stream:** an A or B row's first element leaves at `written + 1` and its last at `written + elements`.
- **Seamless:** the row was written in the clock its stream buffer's previous row's last element left: the lane
  streamed with no bubble.
- **A copy** is a repeated init row's lane after the first (a bias row, #759): it reads nothing from L2 and loads
  the row lane 0 read. Its `returned` is its `issued`.

### A stream's row and its pass (#1001)

A stream's row is written into its lane as any row is, and then **held**: the lane keeps it whole, its command the
stream's, streaming nothing (`streamed_k` none), and the row's `first_out` and `last_out` are none. A pass starts the
rows its lanes hold the clock after it fires, all together: from then each lane names the pass's command and streams
one element a clock, element k entering the west edge at `fired + 2 + k` under the pass's command. A stream's row no
pass takes stays held to the end. The checker joins each pass to the row a stream wrote into each of its lanes last,
by its fire (A6, A8 and A14), and leaves a pass's elements out of the gemm's checks: they meet no B (A5) and enter by
the pass's fire, not the schedule map (A19). A pass's element is no product: the PE keeps its accumulator as it was,
so the record names no accumulator of the pass's command (A5, #1001 step 4), and a sum held there stays (A12). A
record made before that step names one for each of the pass's elements, a MAC, and fails A5.

### node\<n\>.lanes: the stream buffers, one frame per clock they hold or move anything

```
frame := u32 clock, lane[R + C]            the A buffers 0..R-1, then the B buffers 0..C-1
lane  := u16 left, u16 command, u8 credit, u8 loaded_this_clock, u16 streamed_k (0xFFFF: none)
```

Taken at the end of the clock, after its loads and the credits' return. A clock with no frame has every buffer
empty and idle. A write shows `left` jumping to the row's length with `loaded_this_clock` set; each clock after
it, `left` falls by one and `streamed_k` names the element that left. The elements still in a buffer are
`[length − left, length)`. `credit` is the lane's credit (`left ≤ 1`).

### node\<n\>.pes: the PE array, one frame per clock any PE holds anything

```
frame := u32 clock, u32 count, entry[count]
entry := u16 row, u16 col, u8 loc, u8 flags, u16 command, u16 k, u16 origin_row, u32 value (version 2)
```

A frame holds the registers **as the PEs compute on them in that clock**: an A entry at PE(i, j) in clock t is a
MAC at t, the clock `PEArray::macs()` logs. Entries are in row-major order and, within a PE, in `loc` order. A
clock with no frame has every PE empty.

| loc | Location | L-CA state | command, k, origin_row |
|---|---|---|---|
| 0 | consolidator slot A | `PE::a` | A's element |
| 1 | consolidator slot B | `PE::b` | B's element |
| 2 | consolidator slot C-in | `PE::pending`: an init latched, waiting for its reduction's first product | its command; origin_row its row |
| 3 | init register | `PE::init`: an init climbing north through the PE | its command; origin_row the row it is for |
| 4 | accumulator | live from a reduction's first product through its last (**derived**: L-CA's accumulator has no valid bit) | the reduction's command and the last k accumulated |
| 5 | north register | `PE::c_up`: a result passing north | its command; origin_row the PE row it launched from |

Flags: bit 0 first, 1 last, 2 init, 3 negate (A's and B's markers, and the MAC's on an accumulator entry), 4
padded (a product or result of a column past the tile). On an accumulator entry, bits 5-6 are the PE's ALU class in
the clock (#547): 0 useful, 1 padded, 2 draining, 3 waiting. An empty cell is waiting; a cell with a north entry
and no A is draining.

**The value** (version 2) is the location's 32-bit word, read with the manifest's `values`:

| loc | value |
|---|---|
| A, B | the element's bits as its row holds them, `element` wide (an int8's low byte, not sign-extended; an fp32's word) |
| C-in, init | the init word, an `accumulator` |
| accumulator | its word **after** this clock's product; between products, the partial sum it holds |
| north | the result's word, an `accumulator` |

So a reduction's partial sums are its accumulator entries in clock order, and its result is the last one's value,
the word that then passes north and leaves the north edge. On the clock an exception leaves the array, a PE the
array had not yet reached reports the sum it held.

### node\<n\>.edges: the array's edges, 16 bytes an event (12 in version 1)

```
u32 clock, u8 edge, u16 index, u16 command, u16 k_or_row, u8 flags, u32 value (version 2)
edge: 0 west (A in), 1 north-in (B in), 2 south-in (an init in), 3 north-out (a result out, to the Combiner),
      4 east-out (a pass's element out, to the east receiver; version 8)
index: the row (west, east-out) or the column
k_or_row: the element's k (west, north-in, east-out); the PE row an init is for (south-in) or a result came from
          (north-out)
flags: as a pes entry's
value: the element's bits as its row holds them (west, north-in, east-out), the init word (south-in), the result
       (north-out)
```

A pass's element leaves row i's east edge in the clock it is A at PE(i, C − 1): element k of a pass that fired at F
enters the west edge at F + 2 + k and leaves the east edge at F + 2 + k + C.

### node\<n\>.words: the rows' words, 4 bytes each (version 2)

Each written A, B or init row's words, in the order the rows were written, little-endian u32s: row r's are
`words[words_at, words_at + elements)`. An A or B row's are its elements' bits (`element` wide, zero-extended);
an init row's are its accumulator words, word j for column j. The elements still in a stream buffer are its row's
words `[length − left, length)`: the view prints a buffer's cells from them.

Recorded where the array pops its links and pushes its results. Element k of a row enters its edge at
`written + 2 + k`: it leaves the stream buffer at `written + 1 + k` and crosses a link of one clock.

### node\<n\>.fires: each command's fire, 44 bytes a command (version 3)

```
u32 fired      the clock the command fired; its first row is read at fired + 1
u32 order      the clock after the previous command fired (0 for the first): one command a clock, in order
u32 interval   the previous command's fire + its lead + I, the L1 credit (0 for the first); I as Streamer::fire
               keeps it: max(K, h, w, w' + c), with h and w its A and B lanes, c a second halo's lanes and
               w' = max(h, w); and with an init at least h + w − R + 1, R the array's rows
u32 a, b, init, halo   the clock each operand's tile-ready token reached the Streamer: its tile was in L2
u32 slot       the clock the result slot's credit came back (its Release), or a merge's partial was staged
u32 drain      the clock from which the drain rule let a reduction-ending command go: no reduction still draining
               ends an even gap of 2..2h - 2 before it, h that tile's rows (#890)
u32 buffer     the first clock, as the head command, its L1 buffer gate held: a vector command's room in the L1
               vector buffer for all its rows, or a stream's free lane, one with nothing left to stream (#1001)
u16 command
u16 binding    bit i: gate i (order, interval, a, b, init, halo, slot, drain, buffer) held at `fired`;
               bit 15: the slot gate is a merge's staged partial, not a credit
```

A gate the command does not have is `0xFFFFFFFF`: no B (a sum), no init, no halo, no result tile, not the end of a
reduction (no drain rule), neither a vector command nor a stream (no buffer). Only a gemm ends a reduction: a vector
command, a stream and a pass have no drain rule, as the Streamer applies none to them (#1001). A pass reads no
tile: its `a` gate is the first clock, as the head command, its lanes all held a stream's row, and it joins no slot
(A27). Each clock is the Streamer's own state as it held it:
the token's arrival, the credit's return, the interval, and the reductions still draining that it keeps. None is inferred from the
timing afterwards. Fires are recorded whole, whatever the clock window, as the rows are, until the cap stops the
recording.

**What a command waited on.** It fired in the first clock all its gates held, so `fired` is the latest of them, and
`binding` names the ones that held last. Its **wait** is `fired − max(order, interval)`: the clocks it waited past the
array's own pace. On a pipelined tile sequence, that wait is the bubble between this command's tile and the one
before it, and its binding gates are the bubble's cause. `aflow_check.py --summary` totals the waits by cause.

### node\<n\>.results: each array result row in the receiving buffer, 20 bytes a row (version 4)

```
u32 first_in   the clock its first word entered a phase FIFO
u32 whole      the clock its tile's last column's word came in: every column then holds it (0xFFFFFFFF: not yet)
u32 written    the clock it was written into the L2's crossing (0xFFFFFFFF: not, when the run stopped)
u16 command    its tile's command
u16 row        its row of the tile
u16 slot       the L2 slot it is written into
u8  phase      its phase, the parity of its reduction's end (result-path.md §3.2)
u8  flags      bit 0: a merge, added to the slot's partial before the write
```

A row's **wait** is `written − whole`: the clocks it was whole and not yet written. It waits behind an older tile's
rows (one row a clock goes to the L2, the older tile's first), for a merge's partial, or for room in the crossing
into the L2. A vector command's rows come from the L1 vector buffer, not the array, and have no entry. Result rows
are recorded whole, whatever the clock window, as the rows are.

### node\<n\>.rwords: each result word into a phase FIFO, 12 bytes a word (version 4)

```
u32 clock      the clock it reached the receiver
u16 col        its column
u16 command    the command of the tile the receiver steered it to
u16 row        the row of that tile, the column's own count
u8  phase      its phase bit
u8  flags      bit 0: padded, a column past its tile's: counted by the column and dropped, never held
```

The command and row are what the receiver gave the word: its phase bit chose the FIFO, and the column's count the
row. They are checked against the word's shadow command and row, which the receiver never reads to steer
(`combiner.hpp`). Words are recorded whole, whatever the clock window.

### node\<n\>.fifos: the phase FIFOs, one frame per clock they hold anything (version 4)

```
u32 clock
then, per column j, per phase p (p fastest): u16 the words column j's phase-p FIFO holds at the end of the clock
```

A frame is written each clock the FIFOs hold a word, and the first clock they hold none again. A clock with no
frame held nothing. Frames are recorded in the clock window.

### node\<n\>.banks: each L2 bank access, 38 bytes (version 6)

```
u32 requested   the L2 clock its request landed on its link: it joined its queue
u32 served      the L2 clock a bank port served it
u32 stalls      the clocks it stood at its queue's head with its bank's ports taken: its bank conflicts, the clocks
                BankStats counts (the rest of served - requested: its tile not yet Ready, its pipeline held, or a
                request ahead of it in its queue)
u32 last_stall  the last of those clocks (0xFFFFFFFF: none)
u16 bank
u8  kind        0 read, 1 write
u8  client      the L2's Waiter: 0 streamer read, 1 writeback read, 2 partial read, 3 panel read, 4 result write,
                5 mover write, 6 panel write
u16 port        the BlockMover port of a Move's write or a Writeback's read; else 0
u16 slot, row   the row in its slot
u32 request     the requester's id for it (its L2RowRead's or L2RowWrite's, low 32 bits): each requester's own count
u8  matrix      the tile it names: its matrix (0 A, 1 B, 2 C) ...
u8  flags       bit 0 first, 1 last (a read: its consumer's first and last row), 2 merge (a write), 3 partial (a read)
u16 ti, tj, tk  ... and its indices (0xFFFF: past the u16)
```

Accesses are in the order the L2 served them, and are recorded whole, whatever the clock window, as the rows are,
until the cap stops the recording; the cap and `truncated_at` are counted in KPU clocks, the KPU clock an access's L2
clock falls in. Their clocks are the L2's (`l2.period_ps`). A Streamer read names no command: the L2 does not know
it. The Streamer's reads are its rows that are not copies, in order, so the k-th Streamer access is the k-th such row,
and the row names its command.

### node\<n\>.slots: each L2 slot-pool operation, 16 bytes (version 7)

```
u32 clock       the L2 clock it was made in
u16 slot
u8  from, to    the slot's state before and after: 0 FREE, 1 OWNED (filling), 2 READY, 3 READING
u8  op          0 acquire (a producer's first row: FREE -> OWNED)
                1 signal (its last row, the tile-ready token: OWNED -> READY)
                2 take (a consumer's first read: READY or READING -> READING)
                3 done (a consumer's last row leaving: READING -> READING, or READY with no reader left)
                4 release (the program's Release, its credit sent upstream: READY -> FREE)
                5 reacquire (a merge's first row, the tile kept: READY -> OWNED)
u8  matrix      the tile the operation names: its matrix ...
u16 ti, tj, tk  ... and its indices (0xFFFF: past the u16)
```

Operations are in the order the L2 made them, recorded whole as the accesses are. A slot is FREE when the run starts.
Its state in any clock is the `to` of its last operation, so the view draws each slot's spans from the stream alone:
OWNED from its acquire to its signal (the tile filling), READY to the first take, READING to the last done, and the
credit's return at the release.

`l2.period` and `l2.kpu_period` are the L2's and the KPU's periods exactly, `[num, den]` picoseconds, and `l2.phase_ps`
and `l2.kpu_phase_ps` their phases: edge n of a clock is `phase + floor(n · num / den)`, as `cycle::Domain` computes it,
so A25 joins an L2 clock to a KPU clock exactly (the rounded `period_ps` would put an edge of a 1000/3 ps clock a
picosecond early). No operation is in an L2 clock past the run's end (A0).

### node\<n\>.east: each east receiver row, 24 bytes (version 8)

```
u32 first_in   the clock its first element came into the receiver (the clock after it left the east edge)
u32 whole      the clock its last came in: it holds the pass's k elements
u32 written    the clock the Combiner wrote it into the L2's crossing (0xFFFFFFFF: not by the run's end)
u16 command    its pass
u16 lane       the receiver's row: the array row it left by, one of the pass's lanes
u16 row        its row of the pass's tile: lane less the pass's first lane
u16 slot       its result's L2 slot
u16 elements   the pass's k
u8  flags      bit 0: the Combiner writes it with ReLU
u8  pad
```

A pass's tile row m is the receiver's row `pass.lane + m` (`combiner.hpp`). Rows are recorded whole, whatever the
clock window, as the result rows are, in the order their first elements came in. The Combiner writes one row a clock
into the L2's crossing, east or north (A26).

### The tile keys: `tiles`

A mesh run's L2 names a tile by the run's key for it: a bank access's or slot operation's `matrix` is 0 and its `ti` is
the key, `tj` and `tk` 0. The manifest's `tiles` maps each key (as a string) to the tile's name, `operand[ti,tj]`, as
the run's dflow names its tiles, so a reader joins the two records by name (the occupancy page lights a tile's bank
accesses and slot states with the rest of its life). A run that keys no tiles writes no `tiles`, and a reader takes
the record's own fields as the tile's identity.

## Checking it

```bash
python3 tools/trace/aflow_check.py runs/matmul/one_tile/aflow --summary
```

`tools/trace/aflow_check.py` holds the record to the orientation below and to conservation (A0-A9: every element's
path, operands that meet, the stream buffers' credit, every row's schedule), exiting 0, 1 (violations) or 2 (the
record cannot be read). `--summary` gives each node's narrowest slack, seamless writes and bubbles. On a version-2
record it also checks the values (A10-A12): each element keeps its value along its path, each row's words reach its
edge, and each accumulator entry is the MAC of what its PE held, in the manifest's number systems (int8 into int32
with wrap, fp32 into fp32 fused, with one rounding). A pair it cannot compute is named in the summary, not checked.
On a version-3 record it checks the fires (A13-A14): one fire per command in order, each at the latest of exactly
the gates its command has, its binding bits the gates that held at its clock, and each in a clock the run executed (on a
run that failed, the clock it failed in included: it ran up to the component that threw); and each command's first row
read the clock after its fire. `--summary` adds the commands' waits past their interval, by the gates that bound them:

```
    8 fires; 8 waited past their interval, 891 clocks: drain 4 (444), slot 3 (349), b 1 (98)
```

On a version-4 record it checks the receiving buffer (A15-A17):
- **A15:** each result row is whole in the clock its tile's last column's word came, with one word from each
  column, and it is written no earlier; a tile's rows are written in row order.
- **A16:** each FIFO holds what it held the clock before, plus the words in, less the words out, and never more than
  the depth.
- **A17:** a column's words of one phase belong to one tile at a time, in row order, with the tiles in program
  order. Every word's clock, column and phase have one parity: the phase bit agrees with the clock.

`--summary` adds the receiver:

```
    receiver: 256 result rows (4096 words, phases [0, 1]); 16 waited for the L2, at most 9 clocks; FIFOs held at most 12 of 16
```

On a version-5 record it checks the depth (A18): the manifest's depths are the array's R and C, and no A or B row
holds more than its side's depth.

It also checks the L1 stream buffers' ports (A26, #390 step 3). Each buffer has one port in and one port out, and
each is one-way (#975), so every access on a port is a record of its own (`docs/plans/resource-occupancy-per-clock.md`
§3.1):
- **An A, B or init lane's in-port,** the Streamer's write, takes one vector a clock. It takes one only once the vector
  before it has streamed out, since the lane holds one vector. The exception is a seamless write (flag bit 4), which
  can land in the clock that vector's last element leaves.
- **A lane's out-port** streams one vector at a time.
- **A receiver column's in-port,** from the array, takes one word a clock.
- **The receivers' out-port,** the Combiner's read into the L2 crossing, takes one row a clock.

A26 is numbered after the L2's invariants, A20-A25, though it holds a version-5 record.

On a record that names its array's map (each node's `schedule`, written from #917 on;
`docs/plans/space-time-schedule.md`) it checks the map (A19): every element crossing the west edge (A, on row i) or
the north edge (B, on column j) does so at tau.x of its boundary point, x = (i, 0, k) or (0, j, k), plus one offset per
command, shared by all its elements on both edges:

```
clock = offset + tau_i * i + tau_k * k    (west)
clock = offset + tau_j * j + tau_k * k    (north)
```

The offset is the command's most common one, so an element off it is named with the clock the map gives it:

```
  A19  node 0: command 3: A lane 2's element 0 entered the west edge at clock 412, not 411 (offset 409 + tau.x = 1 x 2 + 1 x 0, tau = (1, 1, 1))
```

The map must hold C (u = (0, 0, 1)), the only kind under which A and B cross those edges. A record without the map
(one written before #917) is not checked for A19, and the checker says so rather than passing it:

```
  checked A0 A1 ... A18
  not checked: A19: the record carries no schedule map (each node's manifest schedule, tau and u, written from #917 on)
```

`--json` lists it under `not_checked`.

On a version-6 record it checks the banks (A20-A23):
- **A20:** no bank serves more reads in an L2 clock than `read_ports`, nor more writes than `write_ports`.
- **A21:** each access's stalls fit its wait, its last stall one of its clocks, and each bank's reads, writes and
  stalls by client sum to `bank_stats`: equal on a whole record, no more than them on one that stopped short.
- **A22:** each access is a row of the L2, in its row's bank (`(slot · rows_per_slot + row [+ slot]) mod banks`, or
  with bank groups `slot_groups[slot] · group + row mod group`), of a client of its kind, and only a Move's write or a
  Writeback's read names a BlockMover port.
- **A23:** in the clock an access last waited, its bank's ports of its kind were all taken: a Streamer read's by
  Streamer reads only, a result write's by result writes only (they go first).

On an L2 in bank groups (the manifest's `group` and `slot_groups`; Design B of `docs/plans/l2-bank-architecture.md`),
it checks two more, the plan's §3.4 bar (A30-A31). They are named as checked only when every node's L2 is grouped:
an L2 without groups has nothing for them to hold.
- **A30:** each gemm's A slot and B slot, as its manifest entry names them, are in different bank groups. The run
  refuses such a program before it starts (`l2_bank_refusal`); A30 checks the record says the same.
- **A31:** every Streamer read and every BlockMover fill (a Move's write) is served in the L2 clock it was
  requested in. The operand path never waits for a bank. The result path's reads (a partial, a Writeback) may
  queue at their group's banks, and are not held to it.

On a version-7 record it checks the slots (A24-A25):
- **A24:** every operation is one of the six, of a slot of the L2, from the state its slot's last operation left it
  in (FREE at the start), naming the tile its acquire named; and every bank access is of a slot holding its tile in
  its clock, OWNED for a write and READY or READING for a read.
- **A25:** the Streamer's bank reads are its rows that read L2 (not copies), in order, slot and row alike. Each
  landed in L2 strictly after the KPU clock it was issued, and came back to the Streamer strictly after it left the
  L2's read pipeline (`served + read_latency`).

With fires too, it checks the gates' joins (A27, #390 step 5):
- **A27:** each fire's operand gate (a, b, init, halo) held strictly after its operand slot's last residency change
  (an acquire, signal, release or reacquire), and that change was a signal: the slot held a READY tile, not one
  refilling. Its result-slot gate, when the slot had been acquired before it, held strictly after the slot's last
  residency change, and that change was a release. A slot that was never held needs no release, and a merge's staged
  partial (binding bit 15) is excepted. Each command's operands and result name a slot of the L2 (else the record is
  unreadable, exit 2). The clocks are joined in picoseconds. The token's and the credit's own latency
  is not in the record, so A27 holds their order, not their distance.

A node whose L2 was not observed (`l2: null`) is reported as not checked for them. `--summary` adds the banks, the
slots, and the bank waits as a bubble's cause:

```
    banks: 832 accesses (448 reads, 384 writes) on 4 banks; 44 bank-conflict clocks: mover write 36, partial read 8
    slots: 124 operations (acquire 20, signal 24, take 28, done 28, release 20, reacquire 4); held at the end: none
    bank waits: 44 L2 stall clocks (176 KPU clocks); 72 of them are 4 bubble(s)' cause (b 4 (72)), 104 hidden
```

**The bank waits** are credited by the margin rule (`docs/plans/resource-occupancy-per-clock.md` §3.6). Take a fire
that waited past its pace on a single binding gate. If that gate is an operand's, the gate waited on the tile's
fill: the writes into its slot from its acquire to its signal. If it is the result slot's, the gate waited on the
slot's writeback: the reads out of it from its last signal to its release. The fire is credited the stalls of the
queue (client and BlockMover port) that served that window's last access, up to the gate's margin over the
command's next-latest gate. An access is credited to one bubble at most. Every other stall clock is hidden:
a tied gate's (removing it frees nothing), a non-binding gate's, an access no gate waited on (a result write
behind the Combiner's time), or a clock past the margin. `--json --summary` gives each node's `causes`:
`{bubbles: [{command, gate, slot, wait, margin_ps, client, port, accesses, stalls, credited_ps}], stalls,
stalls_ps, credited_ps, hidden_ps, kpu_period_ps}`, with `accesses` the indices into the node's banks stream.

A version-8 record has the east receiver, and two more (#1001 step 3):
- **A28:** a pass's element leaves its row's east edge in the clock it is A at the row's last PE, holding its value
  there, and every pass element there leaves it. Only a pass's elements leave by the east edge, each once (a second
  event of one element is out of shape, A0).
- **A29:** each east row is a pass's. Its receiver row is one of the pass's lanes, its tile row that lane less the
  pass's first, it holds the pass's k elements, and it is for its result's slot; it is recorded once. Its first
  element comes in the clock after it left the east edge, and the row is whole the clock after its last did, in
  order. It is written no earlier, and a pass's rows are written in row order from row 0. Every element that left the
  east edge has its row. A clock the run failed in, or the recording stopped in, is recorded only up to that point,
  so a row, its first element in or its last, due in that clock or after, is not required.

A node whose Combiner was not observed (its manifest's `receiver` is `null`) records no east rows, and is reported as
not checked for A29. A version-7 record has neither, and an east edge event in one is out of shape (A0).

**`--json`** reports `{bundle, passed, checked, not_checked, total, violations}`. Each violation is
`{invariant, node, message, clock, domain}`. `clock` and `domain` are the first clock its message names: `"l2"` for
"L2 clock n", `"kpu"` for "clock n", "KPU clock n" or a bare "at n" (a row "read at n"), and both `null` when it names
none ("words at n" is an offset in the words stream, not a clock). The occupancy page's invariants panel opens the
clock, on the violation's node's clocks (#390 step 4c). `dflow_mesh_check.py --json` gives each of its violations the
first event row its message names, `event` (or `null`), and the panel opens that event's start.

## Comparing two runs

```bash
python3 tools/trace/aflow_diff.py runs/a/aflow runs/b/aflow [--json] [--tolerance-ps N] [--show K]
```

`tools/trace/aflow_diff.py` joins two records of one program node by node, on identity, never on position (#390
step 6). Each pair might be two kpu-sim runs on different decks, or kpu-sim's run and the RTL's, which writes this
format:

| Stream | Its identity, the n-th item with it |
|---|---|
| `banks` | client, kind, slot, row and tile, in service order |
| `slots` | slot, operation and tile |
| `fires` | command |

- **A tile** is identified by its name when the manifest's `tiles` names its key. A run's key is the run's own number,
  so two runs can key one tile differently. Otherwise a tile is identified by its matrix and indices.
- **Bank and port** are where the L2's layout puts an access. A matched access whose bank or port differs is reported
  as placed differently, and it is still compared in time.
- **Times** are compared in picoseconds. Each record's clocks are converted by its own `l2` periods and phases, so the
  two runs need not share a clock.

The report gives, for each node and stream:
- the items only one record has;
- the first divergence: the earliest matched item, in A's time, whose times differ by more than the tolerance;
- the largest divergence;
- the accesses placed differently.

With `--pairs`, the `--json` report also gives each stream's matched pairs as `[A's index, B's index]`. The indices
are places in each record's stream, in file order, and `first_pair` is the first divergence's pair. The occupancy
page's overlay of B on A draws these pairs (`pack.py --aflow-b`).

The tool exits 0 when the two records are the same within the tolerance, 1 when they differ, and 2 when a record
cannot be read. It is a debugging tool, as `dflow_diff.py` is, with one use in CI: `tests/fixtures/aflow_spec/`
holds kpu-sim's record of an 8 × 8 × 16 matmul, the record the RTL's must reproduce, and `aflow_diff_spec`
requires a fresh run of its program to be the same as it. An RTL record is compared against the same spec.

## Viewing it

On the debug server, a run's `aflow` artifact links to the PE-array view (`tools/visualization/array/`), and so
does the Machine view's card for a `pe_array` block. It reads versions 1 to 8, and draws each side's stream buffers at their depth. The view has these panels on one clock:
- **The L1 stream-buffer schedule:** each L2 row's read, wait (its slack), parallel write and element stream, a
  row per lane. It shows the writes' staircase, the narrowest slack and the bubbles.
- **The array:** each PE's six locations, with the stream buffers filling and emptying at the west and north
  edges, the init words entering south and the results leaving north.
- **The values** (a version-2 record): `values` prints each slot's number, read in the manifest's number systems,
  where it fits (zoom in), and each stream buffer's elements. A PE's hover gives its slots' values and its
  accumulator's partial sums back to the reduction's first product (its latest 64, marked when cut); a buffer's, its elements still to stream; the
  panel's footer, the results leaving north. A version-1 record opens with `values` off.
- **The receiving buffer** (a version-4 record), above the array's north edge: each column's two phase FIFOs side by
  side, phase 0 on the left, a cell per result word in its tile's colour, the oldest on top. Two tiles interleaving
  on a column are two colours, one a phase. A marker above the strip shows each row written into the L2 that clock,
  across its tile's columns. A column's hover lists its FIFOs tile by tile, and the rows written. The array schedule
  adds each tile's **rows-written** span under its tile, in its colour, from its first row's write to its last; its
  hover counts the rows that waited whole for the L2.
- **The east receiver** (a version-8 record, #1001), east of the array: a row of cells per array row, a cell per
  element of a pass's row in its command's colour, the first in on the left. A marker between the array and the strip
  shows each element leaving the east edge that clock, and one at the strip's east end each row the Combiner writes
  into the L2. A row's hover names the pass rows it holds (their tile row, elements in of k, slot and ReLU), the row
  written, and the elements leaving the edge with their values.

The occupancy page (`tools/visualization/occupancy/`) draws a version-8 record's east receiver as an L1 group,
`l1[n] east receiver`: a lane per array row a pass hands it, each pass row held from its first element in to the
Combiner's write of it, and an `east out` lane with each row written, named by its result write's tile.

A run that stopped on a fault opens at its clock, the PE it names outlined on the node whose array raised it (the
manifest's `array`, the name the fault message gives). A link that names a clock (`t=`, or `ps=` from the Machine
view's card, the window's start) opens there instead. A link to a node or block the record does not hold says so.
- **A bounded recording:** the opening clock is clamped to the clocks recorded. A recording that reached its window's
  end (`to`) or its cap (`truncated_at`) before the fault opens at its last recorded clock, and outlines no PE there:
  the record holds no frame of the fault's clock.
- **A record made before #845** has no `array` in its manifest. The view cannot tell which node's array raised the
  fault, so it outlines the PE the failure names on every node.

## The orientation it records

A enters at the **west** edge and moves east; B enters at the **north** edge and moves south; inits enter at the
**south** edge and climb north; results leave at the **north** edge (#835). On the rig of
`test_cycle_aflow_recorder.cpp` the test measures the RTL's clocks from the record: PE(i, j) holds A and B of
element k at `s + 1 + i + j + k`, s the clock row 0's element 0 enters the west edge, and column j carries row i's
result out at `s + K + j + 2i`.

## What is not in the record

- **The Combiner's vector side and merges.** Version 4 records the array's results through the receiving buffer.
  A vector tile's rows, and a merge's partial reads, are not followed.
- **A vector row's words.** Its bytes go to the Combiner, which the record does not follow.
