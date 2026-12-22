# Streamer and Combiner instructions in csp 2

**Date:** 2026-12-21
**Status:** Design
**Issue:** #962. It is the precondition for #937's M6/M7. Related: #775 (the explicit Streamer), #427 (the Combiner), #389 (L1 credits), #284 (the backdoor).

## 1. Problem Statement

#937's ladder tests each data movement on its own. Two of its rungs cannot be written:

- **M6:** one particular L2 row into one particular L1 stream buffer.
- **M7:** a result collected from the array's receiving stream buffer by the Combiner, then written to L2 directly or through a stage (an activation).

csp 2 cannot express either movement:

- **The Streamer is implicit** (D1 of `parametric-domain-flow-program.md`). A `call`'s L2 operands are its Streamer's reads, and L-CA derives the commands from the call (`cycle/compute/streamer.hpp`). No program can name an L2 row or an L1 lane.
- **The Combiner is implicit.** A call's result goes straight into an L2 slot, and its vector work is an epilogue on the call (`call gemm(...) ... then relu`). The collection from the receiving buffer and the write into L2 are not actions of their own.

The machine already has the stations: the L1 lanes (`l1_lanes.hpp`), the north receiving stream buffer and the Combiner (`combiner.hpp`). What is missing is the program's way to address them.

### The user's decisions (#962, 2026-12-21)

1. The actions are `stream` and `collect`, on the processes `str[n]` and `cmb[n]`.
2. M6 is observed in two ways:
   - a. through the **backdoor**: a harness-only read of an L1 lane (L-B's values, L-CA's lane buffer). It is test infrastructure, never a program action (#284);
   - b. **programmatically**, through an **identity array program**: a pure propagation with no transformation. The lane's vector crosses the array into a receiving stream buffer, and a Combiner collect writes it back to L2. These identity idioms also go into the chip's BIST.
3. M7 collects from a receiving buffer, which the array fills on whichever edge its recurrence drives:
   - a. a one-tile computation whose result is the identity (a gemm with B = I) into the north receiver;
   - b. a collect after M6's streams, with the array's pass-through as the identity (into the east receiver).

   The `call ... then ...` epilogue stays. It describes the connected components acting as a collective: the array, the receiver and the Combiner in one action.
4. The Streamer instruction is optional. A call with L2 operands keeps its implicit Streamer, and a program states a `stream` only where it means to.

## 2. Architecture

```
                         str[n]                        cf[n]                         cmb[n]
   l2[n]:s  ─row r──▶  stream  ─▶ l1[n].a:m ─west─▶  call pass  ─east─▶ l1[n].east ─▶ collect ─[stages]─▶ l2[n]:s2
  (residency)           (one L2 read,   (one vector,     (PE row m carries the       (receiving      (Combiner,
                         one lane load)  one credit)       vector east, unchanged)     buffer)         cmb's channel)

   l2[n]:a, l2[n]:b ───── implicit Streamer ────▶  call gemm  ─north─▶ l1[n].north ─▶ collect ─[stages]─▶ l2[n]:s2

   backdoor (harness only, never a program action): read l1[n].a:m, l1[n].east, ... at any level
```

**Credits.** Each L1 station has a single writer, and its credit is the station's own, so it names no channel:

- an A or B lane is written only by its node's `str`, and holds one vector (`l1_lanes.hpp`: one credit, `left <= 1`);
- a receiver is written only by its node's `cf`.

The Combiner's write into L2 fills an L2 slot, so it waits for that slot's credit through a channel that `cmb[n]` owns. This is the channel rule every slot follows.

## 3. Design

### 3.1 The stations: a third slot pool

```cpp
// distributed.hpp: SlotRef gains the L1 pool. A station is a lane (a:m, b:m) or a receiver (north, east, south).
struct SlotRef {
    enum class Pool : std::uint8_t { L3, L2, L1 } pool = Pool::L3;
    enum class Station : std::uint8_t { None, A, B, North, East, South } station = Station::None;   // L1 only
    Dim node = 0;
    std::uint32_t slot = 0;                // L3/L2: the slot; an L1 lane: m
    // to_string: l3[0]:5 | l2[0]:2 | l1[0].a:5 | l1[0].b:3 | l1[0].north | l1[0].east | l1[0].south
};
```

With a pool of its own, an L1 station is a residency like any other in L-B's value store (`action_values.hpp`'s `slots_`). The machinery is reused, not written twice:

- the destination wait ("still holds");
- the source wait ("holds nothing yet");
- `reads n` and the credit returning on the last read;
- `check_end`.

**WRONG:** a second map of L1 contents, beside `slots_`, with its own credit logic. That is a second model of the same rule.
**CORRECT:** one residency map. Every `pool == L3 ? "l3" : "l2"` ternary becomes a switch that names L1, so an L1 station is never printed or recorded as `l2`.

### 3.2 The actions

```
stream A[0,0] row 3 from l2[0]:2 to l1[0].a:5 reads 1;      // str[0]: one L2 row into one lane
stream B[0,0] col 7 from l2[0]:1 to l1[0].b:2 reads 0;      // a lane held to the end: read by the backdoor only
call pass(l1[0].a:5) to Y[0,0] at l1[0].east reads 1;       // cf[0]: the identity; lanes in, the receiver out
call pass(l1[0].a:0..16) to Y[0,0] at l1[0].east reads 1;   //   a range of lanes, hi excluded, as a loop's
call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l1[0].north reads 1;   // implicit Streamer; its result into the receiver
collect C[0,0] from l1[0].north to l2[0]:4 reads 1 via cc;              // cmb[0]: written directly
collect C[0,0] from l1[0].north to l2[0]:4 reads 1 via cc then relu;    //   or through the Combiner's stages
```

```cpp
struct MeshAction {
    enum class Kind : std::uint8_t { Load, Push, Feed, Drain, Store, Call, Stream, Collect } kind;
    // Stream: `from` the L2 residency, `to` the lane; `vector` names the tile's row (or column) it moves.
    struct Vector { bool column = false; std::uint32_t index = 0; };
    std::optional<Vector> vector;
    // Collect: `from` the receiver, `to` the L2 slot, `epilogue` its stages (the Combiner's order).
};
enum class Role : std::uint8_t { ..., Streamer /* str */, Combiner /* cmb */ };
```

**What a stream moves.** A stream names the tile's vector, not a raw L2 address:

- `row r` is the tile's row r;
- `col c` is its column c.

L2 is pre-arranged by the BlockMover that fed it (`l2_program.hpp`): `bm.a` and `bm.x`, and the Combiner's results, lay a tile out by rows (DenseRows), and `bm.b` by columns (DenseColumns). So a `row` stream reads a row-arranged residency, and a `col` stream a column-arranged one. That L2 row is one vector, which is then exactly one Streamer read (#941: an L2 row is R or C elements). A vector longer than its lane's depth is refused (D4): R elements for an A lane, C for a B lane.

**What a pass computes.** Lane `i` of the list becomes row `i` of the result tile, bit for bit. The result's operand has the source's number system, its tile is (lanes) x (the vector's length), and no arithmetic touches it:

- an A lane's vector leaves the east edge;
- a B lane's vector leaves the south edge.

One pass reads one side's lanes: east for A, south for B.

**What a collect computes.** It takes the receiver's tile, applies its stages, and writes the tile into the L2 slot:

- with no stages, the result is bit for bit the receiver's;
- the stages follow `EpilogueStage`'s rules and the Combiner's order (`validate_structure` already states them for a call; the check is shared, not copied);
- a stage's operands (a bias row) are the collect's `then add(b[0] at l2[0]:6)`, from its own node's L2.

**Reads.**

- A lane's residency serves one read or none (`reads 0`, held to the end for the backdoor). A lane streams its vector into the array once, as a parallel-to-serial stage, so it cannot be read twice.
- A receiver's residency is collected once, or held to the end.
- A stream is one read of its L2 residency, so streaming a tile's 16 rows takes `reads 16` on its feed. The reuse is stated (`reuse-is-deliberate`).

### 3.3 The refusals

The structure (`validate_structure`), each refusal named by its rule:

- a `stream` runs only in `str`, a `collect` only in `cmb`, and a `pass` only in `cf`;
- each action stays on its own node: a stream's L2 source and lane, and a collect's receiver and L2 slot;
- a `stream`'s source is L2 and its destination a lane; a `collect`'s source is a receiver and its destination L2;
- the reads: a lane's are 0 or 1, and a stream names no channel;
- a `pass` reads lanes of one side and writes the matching receiver (A to east, B to south);
- a `gemm` writes `north`, or an L2 slot as today. A gemm whose operands are lanes is refused for now: #775 and #395 bring it;
- a call into a receiver names no channel and has no epilogue. Its stages belong to the `collect`.

The checker (`distributed_check.hpp`):

- **D1:** `str[n]` and `cmb[n]` exist on the device. Each node has one of each, from `compute_tile.streamers` and the Combiner.
- **D4:**
  - a lane index below R (A) or C (B);
  - a stream's vector inside its tile, and no longer than the lane's depth;
  - the stream's `row` or `col` matching its residency's arrangement (rows from bm.a, bm.x and results; columns from bm.b).

### 3.4 Every level

| Level | stream | pass | gemm to north | collect |
|---|---|---|---|---|
| L-B | the vector's values into the lane | the lanes' vectors as the tile's rows | the gemm's values into the receiver | the stages, into L2 |
| L-T1 | one move under the lane's credit | one compute | as a call today | one move under the L2 slot's credit |
| L-T2 | `l2 bank read -> str write -> lane write` | `cf push` for its compute: the array reads its lanes and writes its receiver inside the push | as today, with no drain-out | `receiver read -> cmb write -> l2 bank write` |
| L-CA | an L2 read into a lane that HOLDS its vector until its pass starts | a PE recurrence that carries A east (B south) unchanged, with an east (south) receiving buffer | the call's Streamer command, its result row path ending in the receiver | the Combiner's write of the receiver's rows into the slot, with its stages |

The lane's hold at L-CA is new, but it follows from decision 4:

- **The implicit path:** a call's Streamer reads and its lanes' streaming are one command, as today.
- **An explicit `stream`:** it loads its lane and the lane waits, holding its credit, until its consumer (a `pass`) starts it. A lane loaded with `reads 0` holds its vector to the end, and that is what the backdoor reads.

The tile-op trace records a collect's stages as their ops (`BIAS_ADD`, `ACTIVATION`, …). A stream and a pass move data and compute nothing, so the compute-schedule analyses skip them, as they do the `L3_*` ops.

### 3.5 The backdoor read (decision 2a)

A harness-only interface (#284's invariants): `csp::backdoor::l1(values, station)` at L-B, and `L1Lanes::backdoor_vector(lane)` at L-CA.

- No program action reaches them, and the parser has no word for them.
- A test that uses one records it, so a rung observed only through the backdoor says so in its sidecar.

## 4. Implementation Steps

Each step is one PR, merged before the next starts.

1. **This plan** (docs only).
2. **The language:**
   - `SlotRef`'s L1 pool, the roles `str` and `cmb`, and the kinds `Stream` and `Collect`;
   - the reader and printer (`lang/distributed_text.hpp`), with `pass` and the lane range;
   - `validate_structure` and the checker's D1/D4;
   - every switch on `Pool` or `Kind` made total, so an L1 station is never labelled `l2`;
   - tests: round trips, and each refusal named.
3. **L-B and the backdoor:**
   - `action_values.hpp` runs `stream`, `pass`, a gemm into `north` and `collect`;
   - `check_end` covers L1;
   - `csp::backdoor::l1`;
   - the tile-op trace's collect stages;
   - tests: M6's and M7's values by hand, against the backdoor, and the stages' values against the call epilogue's.
4. **L-T1, L-T2 and the records:**
   - `distributed_transactional.hpp`, and `distributed_resource.hpp`'s legs with `l1[n]` and `cmb[n]` in the vocabulary;
   - the tile-flow record's L1 stations, and `tflow_check.py`'s rules for them;
   - coverage.
5. **L-CA, M7a:** a gemm into `north` and its `collect` lower to one Streamer command whose result slot and stages are the collect's (`run_distributed.hpp`). It is checked against L-B.
6. **L-CA, M6 and M7b:**
   - explicit streams, and the lanes' hold;
   - the pass recurrence on the PE array (`pe_array.hpp`): an A element marked `pass` makes no MAC and leaves the east edge;
   - the east receiving buffer, and the Combiner collecting from it;
   - `L1Lanes::backdoor_vector`.

   It is checked against L-B, and every lane fault is named.
7. **#937's rungs:**
   - `m6_stream` (backdoor), `m6_stream_pass` (programmatic), `m7a_collect`, `m7b_collect_relu` and `m7_pass_collect`;
   - each with a sidecar `.expect.json` and a negative twin, in `ladder_records` and `test_movement_ladder.cpp`;
   - the guide (`docs/02-simulation/the-movement-ladder.md`), the README and the CHANGELOG.
8. **The viewer, in lock step** (#962's last item; #390 is the per-clock view):
   - L-T2: each L1 stream buffer its own one-port, one-way resource (`l1lane`, `l1receiver`);
   - the tile-flow record: the stations' holds (`l1_residency`), the node's L1 modelled, a collect the Combiner's
     transit (hop 8, `cmb:l1->l2`), a row per station in the pyramid, and `tflow_check.py`'s TF18;
   - L-CA's `.dflow`: a stream's command joined to its stream step, a pass's to its call, and the Combiner's write of a
     receiver's tile to its collect, with `dflow_mesh_check.py`'s E5 holding each to its edge;
   - the tile-flow view's station rows and Combiner row, and the domain-flow view's L1 residency.

## 5. Verification

- `ctest -R "csp|distributed|ladder"` in `build/` (gcc) and `build_clang/`, then the full suites before each push.
- Each new refusal has a test that names its rule and message. Each twin is refused by its rule (`csp-check`, L-B, or a record checker).
- Values:
  - a stream, a pass and a direct collect are bit-for-bit L-B's at every level (they repeat the same data, with no computation);
  - a collect with stages, or a gemm, is within the tile bound (`tile_check.hpp`).
- `ladder_records`: every rung's records match its sidecar.

## 6. Key Invariants

- A stream moves one vector, one L2 read, into one lane that holds at most one vector. A lane is read at most once.
- Only `str[n]` writes `l1[n]`'s lanes, only `cf[n]` writes its receivers, and only `cmb[n]` collects from them.
- An L1 stream buffer is one-way, with one port (the user's rule, 2026-12-22): a lane takes only the Streamer's
  writes and feeds the array; a receiver takes only the array's results and gives them to the Combiner. At L-T2 each
  station is its own resource, and `make_hop` refuses a read of a lane or a write into a receiver.
- The identity is bit exact: a pass's result is its lanes' vectors, and a direct collect's is its receiver's tile.
- A call with L2 operands keeps its implicit Streamer, and `call ... then ...` keeps meaning what it does today.
- No program reaches the backdoor. A rung observed only through it says so in its sidecar.
