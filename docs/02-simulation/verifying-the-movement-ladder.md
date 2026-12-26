# How to verify the movement ladder

This how-to checks every rung of the movement ladder, M1 to M7, against what its sidecar states. Use it:
- after a change to a level (L-B, L-T1, L-T2, L-CA), a record or its checker, or a view;
- before you trust a large program's run.

A rung that fails is a finding about one movement, so you know where to look.

What each rung proves is in [the movement ladder](the-movement-ladder.md). The programs, their sidecars
(`<rung>.expect.json`) and the sidecar format are in `tests/program/ladder/README.md`. This page is the procedure.

The procedure has five steps, each a stronger check than the one before:

| Step | Checks | Time |
|---|---|---|
| 1. The whole ladder | every rung at every level, every twin, the sweep, the records, and the views of the pass rungs | ~30 s |
| 2. Rung by rung | one rung's levels, run and records, simplest first, to find the first that diverges | seconds a rung |
| 3. The negative twins | each broken program is refused, by the rule it breaks | seconds |
| 4. The sweep | M1 into every node and slot of three decks | ~1 s |
| 5. The views | a rung's run, by eye, in the debug server | minutes a rung |

Step 1 is enough to show the ladder holds. Steps 2 to 5 are for when step 1 fails, or when you want to see a
rung for yourself.

## Before you start

Build the tree, and put Node on the `PATH`. Without Node, the viewers' data-layer tests skip instead of running:

```bash
cmake --preset release -B build && cmake --build build -j8
export PATH=<your node 22 bin directory>:$PATH
```

The commands below run from the repository root. They write runs into `runs/`; any directory will do.

## Step 1: the whole ladder

```bash
ctest --test-dir build -R 'test_movement_ladder|ladder_|tflow_check_l1_selftest|array_view_m|occupancy_aflow_m' \
      --output-on-failure
```

You should see 11 tests pass:

| Test | What it checks |
|---|---|
| `test_movement_ladder` | Each rung at L-B, L-T1, L-T2 and L-CA against its sidecar. Each negative twin refused by its rule. The M1 sweep. A tile is compared by its bits. |
| `ladder_lt2_by_hand` | Each sidecar's L-T2 schedule is the one worked out by hand from the decks' rates (`lt2_by_hand.py`). |
| `ladder_records` | Each rung run with `kpu-run --run-dir --aflow on`: every record passes its checker, the L3 residencies and DRAM traffic are as stated, and each record twin fails its checker by exactly the rules it states. |
| `ladder_records_selftest` | `check_records.py` itself: a malformed sidecar edit is reported for its twin, and a rung that fails does not stop the others. |
| `tflow_check_l1_selftest` | The L1 stations' rules of the tile-flow checker, on M7's L-T2 record broken one way at a time. |
| `kpu_run_aflow_m6_stream_pass`, `kpu_run_aflow_m7_pass_collect` | The two pass rungs' runs, for the view tests below. |
| `array_view_m6_stream_pass`, `array_view_m7_pass_collect` | The PE-array page's data layer, its whole suite, on each pass rung. |
| `occupancy_aflow_m6_stream_pass`, `occupancy_aflow_m7_pass_collect` | The occupancy page's data layer, its whole suite, on each pass rung. |

If all 11 pass, the ladder holds and you are done. If one fails, its output names the rung and the observation, and
step 2 takes you to it.

## Step 2: rung by rung, simplest first

Check the rungs in this order. Each one uses only movements that the rungs above it have already shown. The first
rung that fails is the one to debug: a later rung that fails as well usually fails because of it.

| Order | Rung | Deck | At the end, L-B holds | L-T1's legs | L-T2's makespan | DRAM traffic (`mc[c]/dma[e]`) |
|---|---|---|---|---|---|---|
| 1 | `m1_load` | 1x1 | `l3[0]:5` | load | 11 | 1 load, 256 B read |
| 2 | `m1_load_2x2` | 2x2 | `l3[3]:2` | load, on `dma[1, 0]` | 11 | `mc[1]`: 1 load, 256 B read |
| 3 | `m2_store` | 1x1 | nothing; the tile is in DRAM | load, push, store | 27 | 1 load, 1 store, 256 B each way |
| 4 | `m3_push_east` | 2x2 | `l3[1]:6` | load, hop | 18 | 1 load, 256 B read |
| 5 | `m3b_push_two_hops` | 2x2 | `l3[3]:7` | load, hop, hop | 25 | 1 load, 256 B read |
| 6 | `m4_feed` | 1x1 | `l2[0]:2` | load, feed | 77 | 1 load, 256 B read |
| 7 | `m4b_feed_permuted` | 1x1 | `l2[0]:2`, A's rows in the pivot's order | load, load (the pivot), feed | 85 | 2 loads, 320 B read |
| 8 | `m5_drain` | 1x1 | `l3[0]:6` | load, feed, drain | 143 | 1 load, 256 B read |
| 9 | `c1_round_trip` | 1x1 | nothing; DRAM holds the input | load, feed, drain, push, store | 159 | 1 load, 1 store, 256 B each way |
| 10 | `c2_push_then_feed` | 2x2 | `l2[1]:3` | load, hop, feed | 84 | 1 load, 256 B read |
| 11 | `m6_stream` | 1x1 | `l1[0].a:5`, A's row 3, through the backdoor | load, feed, lane | 82 | 1 load, 256 B read |
| 12 | `m6_stream_pass` | 1x1 | `l2[0]:1` | load, feed, lane, compute (the pass), collect | 151 | 1 load, 256 B read |
| 13 | `m7a_collect` | 1x1 | `l2[0]:2`, C = AB | load and feed A and B, stream both, compute, collect | 334 | 2 loads, 512 B read |
| 14 | `m7b_collect_relu` | 1x1 | `l2[0]:2`, ReLU(AB) | as M7a | 334 | 2 loads, 512 B read |
| 15 | `m7_pass_collect` | 1x1 | nothing; DRAM holds Y, A's rows 3 and 9 through ReLU | load, feed, two lanes, compute, collect, drain, push, store | 179 | 1 load, 1 store, 256 B read, 64 B written |

The decks are `tests/program/deploy/kpu_dmm_1x1.json` and `kpu_dmm_2x2.json`. Each sidecar names its own in
`deck`. The table is a summary: the sidecar is the statement, and the tests check against it.

For one rung (here `m4_feed`), run these four checks.

**a. The four levels against the sidecar.** The rung's section of the ladder test:

```bash
build/tests/cycle/test_movement_ladder "The movement ladder: each rung*" -c m4_feed
```

It should end with `All tests passed`. A failure prints the observation and what the sidecar states.

**b. The run itself.** `kpu-run` runs every level and prints each one's outcome:

```bash
build/tools/kpu-run/kpu-run --program tests/program/ladder/m4_feed.dcsp \
    --deploy tests/program/deploy/kpu_dmm_1x1.json --run-dir runs/ladder/m4_feed --aflow on
```

It exits 0, and these lines must say what they say here:

| Line | Must say |
|---|---|
| `L-CA` | `every tile the machine left in L3, L2 and DRAM matches L-B's`. A rung that holds an L1 lane to the end (M6's stream) also says `the 1 L1 lane(s) a stream holds to the end match L-B's, read through the harness's backdoor`. |
| the tile-op trace | `L-B's tile-op trace (n ops) replays to L-B's values`. The M6 and M7 rungs say instead that the trace is not made: the tile-op trace moves whole tiles, and a stream moves one vector. That is expected. |
| the laws | `the operational laws hold on all n components and links` |
| `aflow` | `n node, x MB` for a rung that uses the PE array. M1 to M5 say `node 0 does not compute: it has no PE array, not recorded`, which is expected: they move nothing into the array. |
| `L-T1` | its makespan, then `L-T1's values, applied in its timed order, match L-B's in every slot and in DRAM` |
| `L-T2` | `makespan n cycles`, with n the table's, then `L-T2's values, applied in its timed order, match L-B's in every slot and in DRAM` |

**c. The records.** Every record the run wrote passes its checker. Each L3 residency's address and each DMA engine's
DRAM traffic are as the sidecar states. Each record twin fails its checker by exactly the rules it states:

```bash
python3 tests/program/ladder/check_records.py build/tools/kpu-run/kpu-run runs/ladder-records m4_feed
```

It prints `ok   m4_feed` and `1 of 1 rungs' records as stated`. To check one record yourself, run its checker. Each
one exits 0 when the record passes, 1 when it breaks a rule (the rules are listed), and 2 when it cannot read it:

```bash
python3 tools/trace/tflow_check.py runs/ladder/m4_feed/tflow        # L-T1's tile flow (TF1-TF17)
python3 tools/trace/tflow_check.py runs/ladder/m4_feed/lt2.tflow    # L-T2's
python3 tools/trace/dflow_check.py runs/ladder/m4_feed/dflow        # L-CA's domain flow; lb.dflow is L-B's
python3 tools/trace/mflow_check.py runs/ladder/m4_feed/mem.mflow    # the DMA engine's DRAM commands (M1-M11)
python3 tools/trace/aflow_check.py runs/ladder/m4_feed/aflow        # the PE array, clock by clock (A0-A29)
```

These rungs also have record twins, each a copy of one record with a field edited (`records.twins` in the sidecar):

| Rung | Record | Fails |
|---|---|---|
| M2 | `mem.mflow` | M5 |
| M3 | `tflow`, `lt2.tflow` | TF12, TF17 |
| M6 | `aflow` | A13 |
| M7 | `lb.dflow`, `dflow`, `aflow` | E8 and E1; E8; A8, A28 and A29 |

**d. The program.** The rung is a sound program on its deck, and L-B runs it:

```bash
build/tools/csp-check/kpu-csp-check --distributed tests/program/ladder/m4_feed.dcsp \
    --deploy tests/program/deploy/kpu_dmm_1x1.json --run
```

It prints `D0-D4 pass` and `D5 pass: L-B ran ...`.

## Step 3: the negative twins

Each rung has a broken variant, `<rung>_twin_<what>.dcsp`, and its sidecar says what must refuse it. A checker that
passes a broken twin checks nothing. `test_movement_ladder` checks every twin. To check them yourself:

```bash
for f in tests/program/ladder/*twin*.dcsp; do
  n=$(basename "$f" .dcsp)
  deck=$(python3 -c "import json; print(json.load(open('tests/program/ladder/$n.expect.json'))['deck'])")
  build/tools/csp-check/kpu-csp-check --distributed "$f" --deploy "tests/program/deploy/$deck" > /dev/null 2>&1
  echo "$n: $?"
done
```

There are 14 twins:

| Refused by | Exit | Twins |
|---|---|---|
| `csp-check`, by a rule (D2, D3 or D4), with the message in the output | 1 | `m1_load_twin_full` (D4), `m2_store_twin_no_push` (D3), `m3_push_twin_diagonal` (D2), `m3b_twin_reads_short` (D4), `m4_feed_twin_wrong_slot` (D4), `m4b_twin_pivot_unloaded` (D4), `m6_stream_twin_lane_outside` (D4), `m7a_collect_twin_wrong_receiver` (D4), `m7b_collect_relu_twin_held_receiver` (D4) |
| the reader, as it parses the program | 2 | `m5_drain_twin_other_node`, `m6_stream_pass_twin_reads_twice`, `m6_stream_twin_row_outside`, `m7b_collect_relu_twin_stage_order`, `m7_pass_collect_twin_collect_lane` |

Each twin's sidecar has a `refused` section, which names the rule and a piece of the message that must be in the
output. `kpu-run` refuses a twin as well, and exits 1.

## Step 4: the sweep

M1 is also run across a table: a load into every node and every slot of the 1x1, 2x2 and 4x4 decks, 336 cases.
Their expectations come from three rules stated in the test, not read from the code under test:
- a DMA engine reaches the mesh only at an edge node;
- slot s is in bank s % 4;
- `dma[c, e]` reads memory controller c.

```bash
build/tests/cycle/test_movement_ladder "The movement ladder's sweep*"
```

It ends with `All tests passed (6240 assertions in 1 test case)`. The 4x4's interior nodes (5, 6, 9 and 10) are
refused with "has no edge port", and the other 272 cases run at every level.

## Step 5: the views

To check a rung by eye, serve its run directory and open the views in a browser:

```bash
python3 tools/debug-server/kpu_debug_server.py --root runs --port 8080
```

What to look for, record by record and rung by rung, is in the table in
[the movement ladder](the-movement-ladder.md#read-a-rungs-run-in-the-debug-server). In short:
- the tile-flow viewer shows the tile in the slot the sidecar names;
- the Machine view shows only the movement's blocks busy;
- the memory-side views show a load as one ACT and 4 RDs for 256 bytes;
- the PE-array view shows M6's row held in lane 5, and the pass rungs' rows streaming east into the east receiver,
  with no accumulator;
- the occupancy view shows each L2 bank access, each slot's state, each L1 lane's rows and both receivers on the
  same clocks.

## When a rung fails

1. **Find the first rung that fails, in step 2's order.** Fix it first. Run the ladder again before you look at
   the next.
2. **Say which side is wrong: the level or the expectation.** A sidecar is written by hand from the architecture,
   never read back from a run, so either can be wrong. The ladder has found both:
   - **The expectation was wrong:** M7's store is 64 bytes written, not 32, because a DMA engine writes whole
     64-byte blocks.
   - **The level was wrong:** a tile-flow record put every L3 residency in bank 0 (#958).
   - **The checker was wrong:** M6's stream failed A13 (#1003).
   - **The recorder was wrong:** a pass was recorded as products (#1010).

   The guide lists every finding so far.
3. **Fix the root cause, never the symptom.** Don't edit a sidecar to match a run unless you have reasoned out that
   the sidecar was wrong. Say why in the commit.
4. **Keep the finding.** A level's bug gets a regression test that fails without the fix. A checker's gets a twin,
   or a self-test, that the old checker passes and the new one refuses.

## A checklist

- [ ] Step 1: 11 of 11 tests pass.
- [ ] Step 2, for each of the 15 rungs: the ladder test's section passes; `kpu-run` exits 0 and its lines say what
      they should; `check_records.py` prints `ok`; `csp-check --run` passes D0-D5.
- [ ] Step 3: the 9 D-rule twins exit 1 and the 5 parse twins exit 2.
- [ ] Step 4: the sweep passes all 6240 assertions.
- [ ] Step 5, for the rungs you changed: each view shows what the guide's table says.
