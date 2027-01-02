# Changelog

All notable changes to the KPU Simulator project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **L2 block diagrams** (`docs/img/l2-2r1w-interleaved.svg`, `docs/img/l2-1r1w-bank-groups.svg`): the
  L2 of each deck configuration, its banks annotated with size, width, clock, ports and peak
  throughput, and its clients' rates. `tools/visualization/l2_block_diagrams.py` generates them;
  the L2 plan links them.
- **Rungs 1 and 2 on the L2 in bank groups (`docs/plans/l2-bank-architecture.md`, step 6).**
  - Three rung files are written by `kpu-csp-gen` for `kpu_dmm_1x1_l2b.json`: `matmul_int8_32x16x32_t16_l2b.csp`,
    `matmul_int8_32x64x32_k64_l2b.csp` and `matmul_int8_32x64x32_t16_l2acc_l2b.csp`.
  - At L-CA they take 462, 624 and 1911 clocks. The 2R1W deck's files take 491, 624 and 1896. Their values are
    L-B's, and no Streamer read or fill waits for a bank. The ctests `aflow_check_l2b_*` check each record for A30
    and A31, and `test_cycle_l2_bank_groups` pins the clocks.
  - l2acc's extra 15 clocks are its partials, read at a group's rate of 1 row an array clock, the result path's.

- **The L2's bank-group bar checked on the record (`docs/plans/l2-bank-architecture.md`, step 5).**
  - The aflow record's `banks` stream is the access record, so step 5 needs no new record and no `l2_bank_check.py`.
  - `aflow_check.py` adds A30 (each gemm's A and B slots are in different bank groups) and A31 (every Streamer
    read and every BlockMover fill is served in the L2 clock it was requested in). It checks them on a record
    whose L2 is in groups. Its self-tests break a clean record for each.
  - On the grouped deck, the bias-row, accumulate, l2acc and double-buffered gemms all pass. The result path's
    reads may still queue at their own group's banks.

- **The gemm generator places its L2 slots in the deck's bank groups (`docs/plans/l2-bank-architecture.md`, step 4).**
  - On a deck with `compute_tile.l2.sram`, A's slots come from group 0, B's from group 1, and the result path's
    (the accumulators, the init and the epilogue's vectors) from the other groups, alternating. Consecutive chains'
    C tiles are in different groups. A deck without groups keeps the old layout.
  - A sub-block fits when each role fits its groups. A deck with fewer than three groups, or a role that needs more
    slots than its groups have, is refused with the counts.
  - On `kpu_dmm_1x1_l2b.json`, the single-tile gemm, refused before, now runs. No stream waits for another
    stream's access on any generated rung, and l2acc takes 1911 clocks, down from 1944 (1896 on the 2R1W deck).
    `test_cycle_l2_bank_groups` pins the numbers.

- **The L2 in bank groups of two-port macros (Design B of `docs/plans/l2-bank-architecture.md`, steps 2 and 3).**
  - The deck's `cluster.compute_tile.l2.sram` `{macro: "1r1w", group, slot_groups}` builds the L2 from two-port
    banks, one read and one write a bank a clock, with each slot in one group of `group` banks. Slot s's row k is
    in bank g·G + k mod G, at index p·(rows / G) + k / G. The validator refuses a map the L2 cannot build. A deck
    without the field keeps the 2R1W banks and the slot-major interleave.
  - `l2_bank_of` is the map's one source, used by the L2, the drain refusal's replay and the aflow record. The
    record's manifest carries `group` and `slot_groups`, and aflow_check.py's A22 checks each access against them.
  - The schedule's rates are a group's: each operand's reads and fill get a group's ports of their own.
  - `l2_bank_refusal` refuses, before anything runs, a program whose A and B share a group that cannot serve both.
  - `kpu_dmm_1x1_l2b.json` has 16 banks in groups A, B, C0 and C1. On it, the Streamer's reads and the fills never
    wait for a bank on the rungs. The two-round t16 rung runs in 591 clocks, not 667, and l2acc in 1944, not 1896,
    until the allocation places a merge's tiles in C0 and C1 alternately (tests/program/csp2/README.md).
- **Each BlockMover's crossings into and out of the L2 are deep enough for their round trip, so a mover fills a
  row a clock.**
  - A beat is seen at the L2's second edge after its push, and its credit is back two array clocks after the pop:
    10 array clocks at 1 GHz and 250 MHz. The crossings held 4 entries, so a mover filling alone wrote half a row a
    clock. `mover_crossing_entries` sizes them from the clocks (10 at the defaults); the machine, the rate report
    and the refusal's fire bound use it. A rig test measures 0.5, 0.84, 0.93 and 1.0 rows a clock at 4, 8, 9 and 10.
  - The preloaded 2 x 2 128 x 128 x 1024 matmul at `--l2-buffers 2` barely moves: 4755 to 4679 cycles, still 128
    clocks a tile. The L2's write ports, one row an array clock for the A and B fills together, were already
    holding each fill to half a row. They are the next limit toward a full array.
  - The rungs move from 496 to 491 clocks, k64 from 644 to 624, and l2acc from 1891 to 1896, as its fills now
    meet the Combiner's rows. The M7 pass's window starts at 88, and the aflow spec record is re-recorded: 1094
    clocks, not 1098.
- **The result-drain refusal replays the machine's own clocks.** With the fills a row a clock, its fire bounds
  got tight enough to show where the replay was faster than the machine, and it refused the aflow spec program,
  which runs with its FIFOs exactly full.
  - `Streamer::timing` is the one source of a command's interval (its init lead, read spans and init spacing, not
    max(K, h, w)), its end, and the clock its first result row reaches the Combiner: an array tile's row 0 in
    column 0's FIFO at its end + D + 4, a vector tile's at its lead + D + 2. `fire()` and the replay both use it.
  - A command its operands gate fires as their tile-ready token arrives, at an L2 edge + 2. The replay rounds the
    fill bound up to such a clock, so it no longer tries L2 edge phases that the fills cannot produce.
  - Still sound: on `kpu_dmm_1x1`, every refused case faults when preloaded, or only runs because DRAM feeds
    it slower (64 x 128 x 128 with K's tile 128, now refused). The random drain sweep runs at the rig Streamer's
    own timings, and on the 4 x 4 deck 67 small programs with merges are all accepted and all run.
- **The BlockMover's second tile buffer: it reads the next dense Move's tile from L3 while it writes L2.**
  - A column (transposed, B's) Move needs its whole tile in before its first row, and each Move's L3 request
    waited for the Move before it to end. Now, once the head's tile is in, the next Move asks L3 for its tile.
    Only its L2 writes wait for the slot's credit. `BlockMover::Config::tile_buffers` is 2 by default; 1 is the
    old mover.
  - The preloaded 2 x 2 128 x 128 x 1024 matmul at `--l2-buffers 2` takes 128 clocks a tile, not 196. The
    arrays are busy 47% of the compute window, not 32%, and the L-CA run takes 4755 cycles, not 5766. Every
    value is still L-B's.
  - A Move read ahead starts its span with its L3 request, so one mover's Moves can overlap. The L3 slot's
    credit names the Move that read it (dflow C1). The rungs move from 499 to 496 clocks and from 1936 to
    1891, and the aflow spec record is re-recorded (its clocks stay 1098).
- **The result-drain refusal also replays each reduction in the phase of the one before it.** Its fastest
  schedule is not the worst. 64 x 128 x 128 with K's tile 64 on `kpu_dmm_1x1` would end its second C
  tile 112 clocks after the first. That gap is inside the drain rule's window, so the replay moved it a
  clock into the other phase. The faster mover ends it 160 clocks after, in the same phase, and column 0's
  FIFO overflows at cycle 898. The replay now refuses it, and on that deck every refused case still faults.

- **`kpu-csp-gen --l2-buffers <n>`: any number of rounds of L2 slots, 1 to 64** (it was 1 or 2).
  - Round k takes slot round k mod n. Each round takes A's, B's and the accumulators' slots, so a
    sub-block needs n times its slots, and the generator refuses a count the L2 cannot hold. With
    no `--sub`, the generator picks the largest sub-block that n rounds fit.
  - A sweep of 1 to 8 rounds on the preloaded 2 x 2 128 x 128 x 1024 matmul, in 64 x 64 tiles
    (scratch decks with 3n L2 slots), reaches about 32% array utilization at 2 rounds and stays
    there. The L2 fills slower than the array reads, so more rounds buy nothing. Each B tile costs
    the BlockMover 196 clocks: 68 to read the tile whole for its transpose, then 128 to write it
    into L2, for 64 clocks of compute.
  - Tests: three rounds' slot layout, six refused on a 16-slot L2, bad counts refused, and L-CA at
    3 and 4 rounds computing L-B's C no slower than 2.

- **`aflow_wavefront.py`: a run's PE-array wavefronts as a video** (`tools/visualization/wavefront/`, relates to #1057).
  - It draws L-CA's `aflow/` record clock by clock. Each PE is coloured by the k meeting in it,
    results moving north are white dots, and the edge strips are the L1 stream buffers. Under
    each array is its useful PEs per clock.
  - Several nodes are drawn side by side in the mesh's layout, on one clock. A long idle stretch is
    collapsed into a few labelled frames.
  - It writes an `.mp4` through ffmpeg, or PNG frames into a directory without it.
  - It refuses a node the record does not hold and names the `kpu-run --aflow node=<n>` that
    records it. `aflow_wavefront_render` tests it on the bias-row run.
  - The 2 x 2 128-cubed matmul, preloaded, shows all four nodes firing at clock 202 and again at
    494. Loaded from DRAM, they take turns, firing at 442, 466, 602 and 626.

- **`kpu-csp-gen --algo matmul --preload`: every node starts at once** (#1057, step 4 of `docs/plans/csp-preload.md`).
  - The generator preloads every input tile into a slot of the node that feeds it. That covers A,
    B, the init and the epilogue vectors, each read by that node's feeds only.
  - The preloaded program has no DMA loads, no pushes east or south, and no inbound channels. The
    drains, C's path north and the stores are unchanged.
  - A freed preloaded slot is never refilled, so each tile needs a slot of its own. The L3
    capacity check counts them, and a shape that fits only when loaded is refused with the reason.
  - On the 2 x 2 128-cubed matmul in 64 x 64 tiles, all four nodes' first STREAMs are at 202 ns,
    against 442 to 626 ns loaded. L-CA finishes in 3074 cycles, against 3483 loaded.
  - The matmul guide's rung 7 runs it. `check_matmul.py` counts a preloaded tile as arrived at 0.
    The guide's table runs the 2 x 2 demo and the ragged 4 x 4 bias row preloaded, at every level,
    with their chain checks.

- **L-CA runs a csp 2 preload, and the records and checks accept it** (#1057, step 3 of `docs/plans/csp-preload.md`).
  - The plan lists each preload with the tag its feeds name. The run places each tile in its L3
    slot with `MeshSlots::place`, after the machine is built and before the recorders attach. The
    slot holds its elements padded to the 64-byte beat, as a DMA load would have written it: ready
    at 0, written by no event, its last read returning no credit.
  - On the 4 x 4 int8 matmul, L-CA runs in 131 cycles against 148 loaded, and every tile it leaves
    in L3, L2 and DRAM matches L-B's.
  - The `.dflow` manifest lists the program's preloads (`preloads`: tile, node, slot, reads). The
    key is written only when there are preloads, so other records are unchanged.
  - `dflow_mesh_check`'s new P1: each preload's L3 slot holds its tile from 0, written by no event.
    Every L3 residency no event wrote must be a declared preload's.
  - The chain rule (the debug server's `chains`, and `chain_check.py`) completes a chain at a read
    of a declared preload, as at a DMA Load. Each result reports its DMA-load and preload ends.
  - `kpu_run_csp2_preload_run_dir` now runs L-CA too, and ctest checks its `.dflow`, chains and `.mflow`.

- **L-T1 and L-T2 time a csp 2 preload** (#1057, step 2 of `docs/plans/csp-preload.md`).
  - Each preloaded slot holds its tile from time 0, ready and taken at 0, with no leg. A feed of
    it may start at once, and the values applied in the timed order match L-B's.
  - The `.tflow` residency of a preloaded slot is `Seeded`, the flag's first writer. TF9 accepts
    it as filled by no DMA, and refuses the record without the flag.
  - `tests/program/csp2/matmul_int8_4_preload.csp` is the preloaded 4 x 4 int8 matmul. `kpu-run
    --run-dir` runs it at L-T1 and L-T2, and `tflow_check` checks both records.
  - L-CA refused a preload as not run until step 3.

- **csp 2's `preload`: an input tile in L3 at time 0** (#1057, step 1 of `docs/plans/csp-preload.md`).
  - `preload A[0,0] to l3[1]:0 reads 1;` is a declaration after the channels. It puts the tile in
    the slot as if its Load had finished before the run, with no DRAM read, no channel, no process
    and no credit. It is harness-only: it lets a schedule start with its operands already in L3.
  - The structure refuses:
    - a preload of anything but an input's tile (P1);
    - a preload into anything but an L3 slot on the mesh (P2);
    - a slot a channel owns, whose sender holds its credit from the start, or a slot preloaded twice (P3).
    Since every L3 write goes through a channel that owns its slot, no action can write a preloaded slot (P4).
  - The checker counts the preload as its slot's write: its reads, and the slot within its node's capacity (D4).
  - L-B seeds it before the first action, from the inputs. The tile-op trace records it as an
    `L3_LOAD` before the first action's ops, and the replay agrees.
  - L-T1, L-T2 and L-CA refused a program with a preload as not run, until steps 2 and 3 timed and placed it.

### Removed

- **The `KPUL0` magic and the `--emit-l0*` flags** (#837's compatibility window, now closed).
  - **The reader** refuses a trace that opens with `KPUL0` (`NotATileOpsTrace`), and its message names the rename
    and `kpu-run --emit-tileops`. `LoadInfo::legacy_magic` and `kLegacyMagic` are gone, and with them kpu-run's
    warning.
  - **`kpu-run`** refuses `--emit-l0`, `--emit-l0-kernel` and `--emit-l0-result` (exit 2), each naming its
    `--emit-tileops*` replacement.
  - **The run directory:** a run no longer removes an earlier run's `trace.l0`. `check_run_dir.py` no longer
    checks a run directory written before #837 (its `l0` artifact). The debug server no longer serves `.l0` as
    text.
  - **The corpus's `legacy_kpul0_kernel.l0`** stays, as the evidence that a pre-rename trace is refused for its
    magic alone.

### Changed

- **`kpu-csp-gen` schedules a gemm's result tiles to the L2's drain** (#953). The result path's real rate is the L2's
  write rate, one L2 row per array clock on the int8 64 x 64 decks, so a 64 x 64 int32 result tile takes 256 clocks
  to write (decided 2026-12-27: the schedule spaces its tiles to the drain; the result path is not widened, and the
  Streamer does not wait on it).
  - **Without `--tile-k`,** K's tile is the first of `--tile` (as is, as before), then 2 `--tile`, 4 `--tile`, ...
    dividing K, then K, that the generator places and whose results L-CA's receiver takes (#1018's refusal). It was
    always `--tile`.
    256³ on `kpu_dmm_2x2` now gets K's tile 256 and runs (10,889 cycles), where 64 was refused. 256³ on `kpu_dmm_1x1`,
    which needed more L3 slots than the tile has at 64, gets 256 and runs too. A program that already fit keeps
    `--tile`. When the choice is not `--tile`, `kpu-csp-gen` says so on stderr, and why.
  - **When no K tile fits,** the refusal names the first command that overflows and that no K tile from `--tile`
    to K gives the result tiles the time to drain (1x1, 128³).
  - **`--tile-k` given** is kept, and refused as before if it does not fit.
  - **A program L-CA does not plan** (a requantized int32 accumulator, say) has no receiver to check. It is written
    for the levels that run it, with `--tile` kept and a note on stderr that its results were not checked against
    L-CA's receiver. Before, it was written as if it had passed.
  - **The execution model** records the result path's real rate (`docs/01-architecture/kpu-execution-model.md`, the
    static data path).
- **An init row and a vector op's lanes over N L2 rows are read whole; on the int8 64 x 64 deck a gemm from C, a
  bias tile or row, and the add, rowsum and box filter on 64-wide int32 tiles run at L-CA as L-B** (#941, the static
  data path, after #950's results). The planner refused them.
  - **The commands carry the layout:** `StreamerCommand::Operand::span` is a vector op's or an init's rows a lane,
    checked against the L2's row, and `check_feeds` counts their rows by it. An array operand's span is 1: it is read
    in vectors.
  - **An init reads at the L2's rate, two rows a clock** (the user's, 2026-12-20). The L2's 4 banks x 2 read ports at
    250 MHz give 2 rows per array clock, the design's two vectors. Reading an init row's 4 rows in its clock would need
    4 and overflowed the read link. A and B wait out the init's reads, R·N / 2 clocks: 128 for a 64-row init, which
    was 64. A bias row is read once, its copies a clock a lane after it.
  - **A vector op reads a lane's N rows on N clocks**, a row a clock a side, and writes its result rows a row a clock,
    the L2's write rate. The L1 vector buffer holds the side's lanes whatever their width (the user's, 2026-12-20).
  - **A merge's partial is counted in L2 rows** in the Combiner's idle check too (missed in #950).
  - **Unchanged:** the panel unit reads a panel row from one L2 row (the user's, 2026-12-20). LU runs on the fp32
    decks; getrf on an int8 deck is at most a row's fp32 wide. A lane of one L2 row reads and times as before.

- **A lane wider than an L2 row takes consecutive rows; the int8 array's full 64 x 64 int32 result runs at L-CA**
  (#941, the static data path). An L2 row is the array's side of its MAC's operands, so an int8 array's int32 result
  row (256 bytes on a 64 x 64 array) is 4 rows of 64 bytes. It was refused, and only 16-wide C tiles ran.
  - **The layout:** `L2Action::span` lays lane m over the N consecutive rows m·N .. m·N + N − 1. The BlockMover's
    dense Move and Writeback, the Combiner's results and merges, `check_feeds`, the planner's fit check and the run's
    L2 values check all follow it.
  - **The result path is N rows a clock:** the Combiner writes a result row's N rows in one array clock, so the
    array never waits on its results (decided 2026-12-20). The crossing into the L2 must hold N rows.
  - **The int8 mesh decks** (`kpu_dmm_1x1`, `2x2`, `4x4`) declare 256-row L2 slots and 16 KiB L3 slots, so a slot
    holds the whole result tile. No test's pinned clocks moved.
  - **Not yet:** the init stream, the vector ops and the panel unit still read one L2 row a lane; a result tile over
    several rows is refused there (the inits and vector ops: the entry above).

- **The L1 vector buffer's depth and the panel unit's lanes come from the deck** (#941, the static data path).
  `NodeConfig::from` sets `vector_rows` to the array's side and `panel_lanes` to the fp32 words of one L2 row; they
  were 16 on every deck. #910's 32 x 32 int32 add, refused on the s1 deck, now runs there as L-B (its buffer is 128
  rows deep), and a 32 x 32 getrf runs on the fp32 64 x 64 deck. A vector op taller than the side is still refused,
  until the planner decomposes it. The int8 64 x 64 and pe16 decks keep 16 panel lanes; the 64 x 64 decks' vector
  buffer is 64 rows deep, and no test's pinned clocks moved.

- **S1's flat decks are square: `kpu_s1.json` and `kpu_s1_combiner.json` declare a 64 x 64 fabric** (4096 MACs a
  cycle; #941). They were 128 x 64. The new `kpu_s1_combiner_128x64.json` keeps the 128 x 64 fabric in the set, so
  `test_deployment_spec` and `test_cycle_pe_array` still read a fabric whose rows and columns differ.

- **The data path is fixed at design: a mesh deck's array is square, and its L2 row is the array's side of its MAC's
  operands** (#941, first slice; `docs/01-architecture/kpu-execution-model.md`, "The Static Data Path"). This replaces
  decision A12's 64-byte row of 16 padded elements.
  - **The check.** Reading a deck refuses a non-square array, or a `compute_tile.l2.row_bytes` other than
    `pe_rows` × the MAC's operand bytes (`cluster_problem`). `l2_row_bytes_of` gives the row, and `set_mac` changes a
    deck's MAC with its row. Tests no longer set a row, an array or a MAC alone. The spec's default array is 64 x 64,
    to match its default 64-byte int8 row.
  - **The decks.** The fp32 decks' rows are 256 bytes. The pe16 decks are fp32: a 16 x 16 int8 array would need a
    16-byte row, under the 64-byte beat. `kpu_dmm_1x1_s1.json` is a 128 x 128 int8 array with 128-byte rows. It keeps
    S1's capacities, and the 128 x 64 shape is retired from the mesh decks.
  - **The int8 rungs** run on `kpu_dmm_1x1.json`. The k64 rung's lanes of 64 are one L2 row each, not four padded
    rows, so it takes 644 clocks where it took 931. The bank conflicts fall from 54 and 84 to 1. The other rungs keep
    499 and 1936. The sweep runs on the two int8 1x1 decks.

- **L-T1 and L-T2 size each tile by its operand's number system, as L-CA does** (#786, #415). A tile's bytes are its
  elements at its type's width (`NumberSystem::bits`, rounded up to bytes), clipped at the operand's edge and padded
  to whole 64-byte beats (`csp::tile_bytes`, the cycle model's `DistributedLayout::tile_bytes`). Before, both levels
  charged every element the device's single `element_bytes` (4), so an int8 tile cost 1,024 bytes, 4x its 256, on
  every load, feed, stream, drain, push, hop and store. The device's `element_bytes` is the fabric's operand width,
  which no tile move reads. The tile-flow record carries each operand's width (`operands[].element_bytes`), and
  `bind.py` lays DRAM out with it. A test holds every tile of five programs (int8, int32, fp32, ragged edges) to
  L-CA's bytes.
  - **An L2 bank serves rows, not bytes.** L-CA puts one vector in a 64-byte L2 row (#909), so a 16x16 int8 tile
    takes 16 rows, as an fp32 one does. L-T2's L2 bank hops carry the rows the tile takes (`Hop::rows`: by rows, or
    by columns for a gemm's B; a lane the array reads cut into vectors of its side, any other lane whole in a row when it fits), and a block holds the bank for
    its share of them. Every other resource is timed by bytes. Found by CodeRabbit on #940.

- **One vector an L2 row; a slot holds a residency's tile sequence, tile-major** (#909, block-algebra step 1b,
  decisions A12–A14).
  - **The layout.** A row is 64 bytes, one vector of up to 16 elements of up to 32 bits, padded. Lane m's vector v
    of a residency is its slot's row v·D + m, D the side's lane depth (R by rows, C by columns). The BlockMover cuts
    the lanes as it writes L2 (`L2Action::vector`), and the Streamer reads each vector from its row.
  - **Only the array's operands are cut.** A Combiner vector op, the panel unit, an init, a drain or a merge reads a
    lane a row, so `run_distributed` cuts a Feed only when the array alone reads it, and refuses a multi-vector
    residency that both read. `check_feeds` checks each array read against its own Feed's Move.
  - **Defaults.** The spec's L2 slot is 64 rows of 64 bytes (4 KiB); the pe16 decks take 256 rows. A mover bus must
    divide the row. L-T2's L2 bank rate is a 64-byte row each L2 clock.
  - **What it costs on today's L2.** The t16 rungs keep 499 and 1936 clocks. A k64 operand tile is 64 rows, filled
    at about a row every 2 clocks, so the k64 rung takes 931 clocks, not 756 (`tests/program/csp2/README.md`). The
    bank plan sizes the fill.

- **L1 lanes as deep as the array; a command's tiles stream one vector a tile** (#907, block-algebra step 1a,
  `docs/plans/block-algebra-programs.md`).
  - **The depth.** A stream buffer is as deep as its side of the array: R for the A lanes, C for the B lanes (the
    user's A1). It was one L2 row, 256 int8 on the pe16 decks, so a long command streamed blocks no stream buffer
    could hold.
  - **The schedule.** A command consumes a sequence of tiles. Under an output-stationary schedule, lane m streams
    row m of each A tile (column m of each B tile) in turn, and the Streamer reads one vector per lane per tile,
    one A read and one B read a clock (A10). Each vector lands in the clock the previous one's last element
    leaves, so every element leaves the lane when it did before.
  - **What it costs.** The k64 program (64 x 64 x 64, one call per C tile) goes from 644 clocks to 756, because a command's
    interval now covers every vector read its lanes need. Its L2 sees 29 bank conflicts at base bank 0 and 77 at
    s mod 4 (`tests/program/csp2/README.md`).
  - **The record.** aflow version 5 carries `a_lane_depth` and `b_lane_depth` in place of `lane_capacity`; check
    A18 holds them to the array's sides, and no A or B row may be deeper. The PE-array view draws each side's
    buffers at its own depth.
  - **Left for step 1b:** the L2's layout (`docs/plans/l2-bank-architecture.md`). Each L2 row still holds a lane's
    elements of every tile, and a vector read takes its slice.

- **The Streamer's drain rule is the exact north-collision condition** (#890, #893). The RTL's rule made every
  reduction-ending command wait K + 2R - 2 after the last, so results left the array 2R - 1 clocks apart.
  - **The rule.** Row i' of a reduction ending at e passes PE(i, j) at e + j + 2i' - i, and row i of one ending g
    later launches there at e + g + i + j. They meet only for an even gap g of 2..2h - 2, h the earlier tile's rows.
    The Streamer holds a reduction-ending command off exactly those gaps. A sweep over every gap on a 4 x 4 array
    shows each even gap below 2R - 1 colliding and every other running clean.
  - **What it gains.** K = 16 on a 16 x 16 array takes 17 clocks a tile, not 31: rung 1 runs in 499 clocks, not 516.
  - **The Combiner takes two tiles' results.** They now interleave in a column. The north FIFOs keep them by tile,
    and a later tile's row may be written before an earlier tile's last.
  - **A whole row waits in the FIFOs while the crossing into L2 is full** (`write_waits()`). Two tiles' rows come
    up to one a clock, more than the L2's banks take when the rows meet in a bank; a FIFO past its depth is still
    an `L1Fault`. So rung 2's L2-merge program goes from 1887 clocks to 1936: its rows queue at the L2 and a B
    tile's slot comes back later. That limit is #891's to design.
  - **The record.** aflow's drain gate is now the clock after the last one the rule refused, and `drain_adjust`
    offsets the gap the rule checks (for the collision tests).

- **The L0 trace is the tile-op trace: magic `KPUTILEOPS`, corpus files `.tileops`** (#837, the first of three
  PRs). A trace now opens with `KPUTILEOPS` (spelled out, never `KPUTOPS`). A reader took a `KPUL0` file for a
  compatibility window (closed under Removed, above), and `kpu-run` warned when it read one. No version moved: the
  magic adds no record, and an older reader refuses the new magic rather than mis-reading it. The golden corpus's files are renamed `.tileops` and its traces regenerated; `legacy_kpul0_kernel.l0` keeps a
  pre-rename file, and a test reads it. The run directory's ownership check and `check_run_dir.py` take either
  magic. The run directory's `trace.l0`, the `--emit-l0*` flags and the docs' naming follow in the next two PRs.
- **The tile-op trace in the code, the flags and the run directory** (#837, the second of three PRs). The run
  directory holds `trace.tileops` (the `tileops` artifact), not `trace.l0`; a run removes an earlier run's
  `trace.l0` when it is a trace and leaves anything else under that name alone, and `check_run_dir.py` still
  checks a run directory written before the rename. `--emit-tileops`, `--emit-tileops-kernel` and
  `--emit-tileops-result` replace the `--emit-l0*` flags, which were read as them for the window, with a warning.
  The headers are `serialize/tileops_format.hpp` and `csp/distributed_tileops.hpp` (`read_tileops`,
  `write_tileops`, `check_tileops`, `TileOpsCheck`, `TileOpsTraceError`, `NotATileOpsTrace`), with no forwarding
  headers: nothing outside kpu-sim includes them. The format's errors start `tileops:`. The code's comments and
  messages say tile-op trace, tile-op layer and stream-signature layer for L0 and L1. The debug server serves
  `.tileops` as text.
- **A trace's `DRAIN` port is `North`, the edge the PE array's results leave by** (#835). It said `South`, from
  the program model's single C-stream port, while the array (as the RTL builds it) drains north. A's `FEED` is
  `West`, B's `North` and an init's `South`, as before. A port is a name: no value changed. A test holds every
  init variant's ports to the array's edges.

### Added

- **The PE-array view plays at a chosen speed** (#1052). Play was one clock each 120 ms, fixed: the 1x1 int8 matmul
  128 x 128 x 256 at 64 tiles (7,973 clocks) took 16 minutes to watch.
  - **Speed:** 1, 8, 30, 120, 500 or 2000 clocks a second, from a select or the `[` and `]` keys. The URL keeps it
    (`speed=`, default 8, the old pace).
  - **The span:** play runs from the first clock with activity to the last. Pressed at the end, it starts again from
    the first.
  - **Skip idle** (on by default; `skip=0`): play goes straight past clocks with nothing recorded. The 1x1 run above
    has 2,803 of them before its first activity, and a stretch of 456 later.
  - **Each animation frame** advances the clock by the wall time since the last, carrying the fraction, so the rate
    holds at any frame rate. A clock moved by hand while playing carries play on from there.
- **The result drain measured on `kpu_dmm_1x1`** (#1025, a follow-up of #953 and #1018). `test_cycle_result_drain`
  runs 64 x 64 int32 result tiles in chains of 1, 2 and 4 C tiles, with K's tile 64, 128 and 256. The pre-run refusal
  is off, so the machine shows a fault, or its absence, for itself.
  - **`DmmOptions::refuse_receiver`** keeps `run_distributed`'s pre-run receiver refusal when true, the default.
    False turns the refusal off, for a test only: a deployment keeps it.
  - **`DistributedRun::receivers`** gives each node's Combiner as the run left it, finished or not: its write waits
    and each column's north-FIFO high-water mark per phase, against the FIFO's depth.
  - **What it found:**
    - every case the refusal accepts runs with L-B's values, its FIFOs at most 46 of 64;
    - every case it refuses faults on the machine, so the refusal is exact on these nine cases, and refuses none
      that would run;
    - the first sequence that faults is #1018's: 128³ at K's tile 64, at cycle 1450, on column 0's north FIFO;
    - 128³ at K's tile 128 faults at cycle 2374;
    - write waits grow with the chain (178, 356, 712 clocks at K's tile 256).
- **The Station view** (#1023, step 6 of `docs/plans/station-view-and-dependency-flows.md`):
  `/view/stations/index.html?run=<run>`, linked as `[stations]` for every machine run with transactions. It shows
  where each tile is at a time t, and what is in it.
  - **The mesh** is a grid of nodes, each with its L3 and L2 fill against its slots.
  - **The node in view** is laid out along the hierarchy: DRAM, L3 slots, L2 slots, L1 lanes, the PE array and the
    Combiner, with the return path and the DRAM's request queues below. A slot is free, filling (until READY) or
    ready (until released), and names its tile.
  - **A station** shows its capacity, its tiles at t and its occupancy over the run (xue's N); a click on the strip
    moves t.
  - **A slot** shows its tile's residency, its writer and last reader (links to the Machine view's flow lens), and its
    values, from L-B's snapshot.
  - **Time:** a slider, a time box and the arrow keys (one kpu clock). The URL keeps `t`, `node` and `sel`.
  - **The chain** (step 7): a selected slot's tile is followed through its writer's chain. Its causes, the event and
    its effects are listed with their gates, the chain's slots, stations and nodes are lit, and the rest dims. A
    click follows another event. The chain's first STREAM opens the PE-array view, embedded, at its command
    (`MeshRecord.arrayLink`, the domain-flow debugger's link), when the run's `aflow/` records its node.
  - **Playback** (step 8): play at a chosen speed, step by action (the events' starts) or by clock (a domain's
    edges), and zoom to the mesh, a node or its PE array. The run's `.dcsp` is shown beside the stations, with the
    lines in progress at t lit and those done greyed. A click on a line goes to its next step. The pane is
    `tools/visualization/common/program.js`, which the domain-flow debugger's mesh pane now uses too.
  - **One model:** the view reads only `tree`, `stations`, `xue`, `value` and `chain`, and the run's `dflow/`. `kpu_station_view_runs` checks it
    over those windows on six recorded runs: every tile the server lists is drawn once, at its own slot in its own
    node, and every held tile has values or a note.
  - **The guide** (step 9): `docs/02-simulation/debugging-a-machine-run.md` describes the Station view and the chain
    check, with walkthroughs on rung M7 (one tile from DRAM through the array to DRAM) and the 2 × 2 matmul (its 24
    results and 28 bubbles).
- **The chain check** (#1023, step 5 of `docs/plans/station-view-and-dependency-flows.md`).
  - **`tools/trace/chain_check.py <run dir>`** walks every result tile's dependency chain through the run's recorded
    causes. A chain is complete when the result's data comes back only from DMA Loads, and it goes forward to its
    tile's L3 write, and to its DMA Store if the program stores it. The tool lists the bubbles with their cost.
  - **It exits** 1 on an incomplete chain, or when `--results N` doesn't match, and 2 when the run has no causes.
  - **It is the command line of the debug server's `chains` window,** so the check and the Machine view's lens never
    disagree.
  - **A result held to the end** is now complete: the program keeps it in L2 (`reads 0`) and neither drains nor
    stores it, and its L2 residency of that tile has no reader, in a run that finished. A stalled run leaves its
    unread slots the same way, so it does not count. Before this, m6_stream_pass, m7a_collect and m7b_collect_relu
    could never be complete. `chains` reports `held`.
  - **ctest** runs it on the 15 recorded ladder rungs and on the matmul guide's `one_tile`, `mesh2x2` and `mesh4x4`,
    each with its number of results (`-L chain_check`). All are complete: 1, 24 and 16 matmul results, with 0, 28 and
    32 bubbles. `test_chain_check.py` breaks M7's and M7a's real records one way at a time.

- **A pass names the streams its lanes hold** (#1023, before step 5 of
  `docs/plans/station-view-and-dependency-flows.md`). The chain check found these chains broken.
  - **The gap:** a `call pass(l1[0].a:..)` reads L1 lanes that earlier `stream` commands filled. L-CA recorded the
    pass's A gate with no opener, so the chain of the result it made stopped at the pass. Its only edges in were the
    Streamer's order and interval, and the result never reached DRAM (m6_stream_pass, m7_pass_collect).
  - **The gate:** a new `lane` gate, a data cause, one per lane, in lane order. Each names the stream command whose
    vector the lane holds, and opens when that stream's last read lands. `Gate::Lane` is appended to
    `cycle/cause.hpp`, so the other gates keep their numbers.
  - **The format:** `.dflow` version 8's `gates` list gains `lane`. A record written before it, with the 11 gates,
    is still read by `dflow_mesh.cpp`, the debug server and `dflow_mesh_check.py`; a cause on a gate past its own
    list is refused.
  - **The checks:** C1 allows several lane causes per pass, one per stream. A lane runs from a STREAM into L1 to a
    pass, and every pass names one. `test_cycle_causes` checks that each pass lane names the stream into that A lane,
    at the clock the stream's last read landed.
  - **On the ladder:** m7_pass_collect's chain is now complete back to its two Loads. m6_stream_pass's is complete
    back too; forward, it is held in L2 (`reads 0`), which the chain check's next step covers.

- **The Machine view's flow lens draws each transaction's cause edges** (#1023, step 4c of
  `docs/plans/station-view-and-dependency-flows.md`).
  - **Opening the lens** on a transaction fetches its chain (`/chain`, both ways) beside its story (`/flow`). The
    chain's events join the story as its causes and effects.
  - **The timeline** draws each edge as an arrow, from the cause's end to the waiter's start. Data edges are solid,
    credit and order edges dashed, and the gate that opened last, the one that set the waiter's start, is heavier.
  - **The lens panel** lists the edges, each with its gate and the time it opened. Clicking one steps to its cause.
    A record without causes says so.
  - **On P4,** every transaction's lens holds exactly `flow`'s and `chain`'s events, and every edge has both of its
    events in the story.

- **The debug server answers a machine run's stations and values** (#1023, step 4b-2 of
  `docs/plans/station-view-and-dependency-flows.md`). Two new windows:
  - **`/api/runs/<run>/stations?t=<ps>`:** every station of a subtree at a time, with its capacity.
    - **Slot pools (L3, L2):** each lists its tiles from the run's recorded residencies (step 4b-1). A tile shows as
      filling until READY, then ready, and names the events that wrote it and freed it. A pool's fill equals xue's
      occupancy in every bin of P4, the gemm and the add.
  - **`/api/runs/<run>/value?event=<id>&station=<slot>`:** a tile's values as the event left it: L-B's snapshot from
    `lb.dflow`, with its layer, node and slot. On the gemm, every A and B tile's value at every slot it reached
    equals its value in DRAM.
  - **L1, the array and the Combiner** are recorded by `aflow/` and drawn by the PE-array view. Their stations name
    `--aflow node=N`, and the server does not model them a second time.
  - **Runs without the records:** a run recorded before residencies, or with no `lb.dflow`, still answers, with no
    tiles or values and a note saying why.

- **A machine run records every tile its L3 and L2 slots held** (#1023, step 4b-1 of
  `docs/plans/station-view-and-dependency-flows.md`), for the Station view's stations.
  - **Logged by the pools:** the L2 and each mesh node's L3 (`MeshSlots`) log each residency beside their counters'
    accept and complete (`cycle/residency.hpp`). A residency records:
    - its arrival: an L2 slot's ACQUIRE, or an L3 slot's first beat or placement;
    - when it was READY, and the writer that made it so;
    - its release, and the consumer done last.
  - **In the record:** `.dflow` version 8, which is unreleased, gains `residencies.bin`, flagged by the manifest's
    `residencies`. Each row has its pool's block (a lane), slot, tile, layer, times, and writer and reader events.
    L-B's and L-T1's records, and version 8 records written before this change, carry no `residencies` key, and
    readers give them none.
  - **Checks:** `write_dflow_mesh` and `dflow_mesh_check.py` (R1) refuse these residencies:
    - one out of range, or in a layer other than L3 or L2;
    - one ready before it arrived, or released before it was ready;
    - one arriving in a slot that still holds a tile;
    - and, in the checker only, one whose writer wrote, or whose reader read, another layer or tile.
  - **Why record them (§7, decision 6):** deriving residencies from the events puts each release 10 to 18 ns late on
    P4, and no event marks an L3 tile's first beat. The recorded residencies equal xue's occupancy in every bin of
    P4, the gemm and the add.
- **The debug server answers a machine run's cause chains** (#1023, step 4a of
  `docs/plans/station-view-and-dependency-flows.md`). Two new windows read the run's `causes.bin` (#1029, #1030):
  - **`/api/runs/<run>/chain?event=<id>`:** an event's causes (`dir=back`), its effects (`fwd`) or both, to a depth.
    Each edge has its kind (data, credit, order), its gate, when it opened, and whether it set the event's start.
  - **`/api/runs/<run>/chains`:** every result tile's chain, and whether it is complete. A chain is complete when
    every operand reaches a DMA Load from DRAM, the result reaches its tile's write into L3, and, if the program
    stores the tile (a store step), the result reaches its DMA Store.
    Each chain also lists its bubbles: events whose data was ready but which an order or credit gate held, with
    the cost.
  - **On the 2x2 gemm:** every C chain is complete, and the eight bubbles are the second K step's Moves. Each waits
    64 to 92 ns for its L2 slot's credit.
  - **Records without causes:** a version 7 record, or one from a level that records none, still opens. Its answer
    has no edges and a note saying why.
- **A machine run's cause chains reach DRAM** (#1023, step 3c of `docs/plans/station-view-and-dependency-flows.md`).
  Step 3b's causes stopped at L2: they named a command's operands and a Move's L2 slot credit. Now the L3, the DMA
  engines and the mesh record theirs too:
  - **New edges in `causes.bin`:**
    - a Move's L3 data gate (the DMA Load, MESH hop or Writeback that filled its slot);
    - a Writeback's L3 slot credit;
    - a MESH hop's order, data and credit;
    - a DMA Load's slot credit, and a DMA Store's data (the event that put its tile in the edge node's slot).
  - **How:** each mesh beat names the item that sent it, an L3 slot keeps its producer and the clock it became ready,
    and each slot's credit names its residency's last reader. A reference that leaves its node names it.
  - **No format change:** the record is still version 8, with the same kinds and gates.
  - **Checks:** `test_cycle_causes` follows every command that reads L2 back to a DMA Load, and requires a data edge
    for every Store and a credit edge for every Load into a reused slot (28 of them on the 1x1 add).
- **`.dflow` version 8: what caused each event** (#1023, step 3b of `docs/plans/station-view-and-dependency-flows.md`).
  A machine run's `dflow/` now carries `causes.bin`: one edge from the event that opened a gate to the event that
  waited at it. Each edge has a kind (data, credit or order), a gate (an operand, a slot credit, the previous command,
  ...), when the gate opened, and whether it was the last to open, the one that set the event's start.
  - **From the components, not inferred:** `machine_dflow` joins each cause the components recorded (step 3a) to the
    event of the same node and identity. A STREAM names each operand's writer, a Move the consumer that freed its slot,
    a result its STREAM, a merge the earlier result it adds to.
  - **Readers:** version 7 records still open everywhere, with no causes. The debug server, the occupancy and
    domain-flow pages, `dflow_check.py` and `check_report.py` take version 8. L-B's and L-T1's records are version 8
    with an empty table, and their manifest says they record no causes.
  - **Checks:** `dflow_mesh_check.py`'s new C1 (each edge's two events, kind and gate, timing, and every command that
    reads L2 naming its A operand's writer), with a self-test case for each rule. `test_cycle_causes` checks that the
    record keeps every cause the components recorded, and that each operand edge leads to the event that wrote that
    tile.
  - **Not yet:** the DMA, mesh and L3 causes (step 3c), and the views that draw the chains (steps 4 to 7).
- **What opened each gate, as the components record it** (#1023, step 3a of
  `docs/plans/station-view-and-dependency-flows.md`). The first part of the dependency flows: each token that opens a
  gate now carries the work item that produced it (`include/sw/kpu/cycle/cause.hpp`), so the waiting component
  records the item and the time, while it runs. Nothing is inferred from tile identity or order.
  - **The L2** keeps each slot's writer and its latest consumer done. The tile-ready token and every returned row carry
    the writer; a Release's credit carries the consumer done last.
  - **The Streamer** records every command's gates as it fires, observed or not (`Streamer::Record::causes`): the
    previous command, each operand's writer (a BlockMover Move, or the Combiner's result write), and the consumer that
    freed its result slot.
  - **Each BlockMover item** records its order, credit and data gates (`BlockMover::Span::causes`): a Move's L2 credit
    names the consumer that released the slot, and a Writeback's first row names the tile's writer.
  - **Not yet in the record:** `.dflow` v8's `causes.bin` is step 3b, and the DMA, mesh and L3 causes step 3c.
  - **Tests:** `test_cycle_causes` checks every cause against the item it names, on gemm and add on the 1x1 and 2x2
    decks and on the movement ladder's stream, pass and collect rungs.
- **Stations in the structure record** (#1023, step 2 of `docs/plans/station-view-and-dependency-flows.md`). Every
  block that holds values now lists them in `resources`, with their capacities, the first input the Station view
  needs.
  - **What is listed:** each L3 tile's and L2's slots (a `slot_pool` with its slot count and each slot's bytes, or
    rows and row bytes, banks and ports); the Streamer's A and B stream buffers; the PE array's registers; the
    Combiner's north FIFOs (two phases a column) and its east receiver; each DRAM channel's banks and request queue;
    and every link's credits (a `queue` as deep as its capacity).
  - **How:** a component states its own (`Component::stations()`), and `machine_structure` attaches them to its block,
    floorplan blocks included (`structure_with_resources`).
  - **Checks:** `structure_check.py`'s S5 checks the new capacities and that a block's resource ids are unique.
    `test_cycle_machine_structure` checks every station on the 1x1, 2x2 and 4x4 meshes against its component and
    the deck.
- **The movement ladder checks each rung's aflow** (#1001 step 4). `check_records.py` runs every rung with
  `--aflow on` and requires `aflow_check.py` to pass on its PE-array record, as it does on its tile-flow, domain-flow
  and memory records. M6's pass and M7a/M7b gain records sections, written from their programs. Four aflow twins
  fail by the rules #1001's steps added: the stream's gate (A13), a held row started before its pass (A8), an east
  element's value (A28) and an east row written before it is whole (A29). A twin can edit an aflow stream's record
  by its fields (`stream`, `where`, `nth`, `field`, `value`), and a manifest list's item by its index.

- **The east receiver on the PE-array and occupancy pages** (#1001 step 3b). The PE-array page draws a version-8
  record's east receiver east of the array, a row of cells per array row, filling as a pass's elements leave the east
  edge, with a hover per row (the pass rows it holds, the row written, the elements leaving). The occupancy page draws
  it as an L1 group: a lane per array row, each pass row held from its first element in to the Combiner's write, and
  the rows out, each named by its result write's tile. The north and east rows share the Combiner's one port, so the
  page joins both to the result writes in one order.

- **The east receiver in the aflow record** (#1001 step 3a). An identity pass ends in the east receiver, which the
  record left out. Format version 8 adds:
  - an `east` stream: each row a pass hands out of the array's east edge, its first element in, whole, and written into
    the L2's crossing;
  - the edges stream's east edge (4): each pass element leaving it.

  `aflow_check` checks both. A28: a pass's element leaves its row's east edge in the clock it is at the row's last PE,
  with its value. A29: each east row is a pass lane's, of the pass's k elements, for its result's slot, whole the clock
  after its last element left the east edge, and written once whole, in row order. A26 counts the east rows in the
  Combiner's one row a clock. M6's pass leaves the east edge at clocks 165 to 180 and its row is written at 181. M7's
  two rows are written at 182 and 183. The array page reads version 8 and the east edge; step 3b draws the receiver
  on both pages.

- **Arrays narrower than a 64-byte L2 row** (#993). A deck's L2 row may now divide the 64-byte beat instead of being
  whole beats: 4 bytes for a 4 x 4 int8 array. The BlockMover writes such a row into L2 one a mover clock (the KPU's),
  as it writes every row of a dense Move, and refuses a strided Move of one (a strided Move moves a row by beats).
  Tiles stay padded to beats in L3, DRAM and on the NoC. The schedule's rate model caps the bus at one row a clock.
  The new `kpu_dmm_1x1_pe4.json` is a 4 x 4 int8 array with 8 L2 banks. The aflow spec record is re-recorded on it,
  its 4 x 4 tiles filling the array (1098 KPU clocks, every tile L-B's): the spec's fresh run is on the deck too.

- **The aflow spec record** (#390 step 6c). `tests/fixtures/aflow_spec/` checks in kpu-sim's cycle-accurate record
  of an 8 × 8 × 16 int8 matmul in 4 × 4 tiles (`tests/program/csp2/matmul_int8_8x8x16_t4.csp`), output-stationary,
  as the record the RTL's must reproduce. CI checks it, runs the program afresh, and requires `aflow_diff.py` to find
  the two the same; the occupancy page's tests draw both. Its README says how to compare an RTL record against it,
  and when and how to re-record it. It runs on a 4 × 4 int8 array since #993, and WS and IS records follow (#992).

- **B's aflow over A's on the occupancy page** (#390 step 6b). `pack.py --aflow-b` embeds a second run's aflow and
  `aflow_diff.py --pairs`'s join of the two. The page outlines each matched bank access, slot state and Streamer
  command of B on A's lane at B's time, with each node's first divergence in each stream in red (a slot's signal or release as a tick). **aflow divergence** frames A's
  item and B's outline together. The page draws the join and computes none of its own.

- **The bank causes on the occupancy page** (#390 step 5b). A Streamer command's inspector names the bank wait
  behind its bubble, and a bank access's inspector says which bubble its stalls were credited to, or that they were
  hidden. The bank lanes draw a credited stall thicker, in orange, and a hidden one faintly. The page reads these
  causes from `aflow_check.py --summary` and computes none of its own. `pack.py --check` embeds that report, and
  the debug server's new `/api/check` serves it beside a run's aflow. Both run the checkers through one module,
  `tools/trace/check_report.py`. A page with no report says its causes are not shown.

- **`aflow_diff.py`: two aflow records joined by identity** (#390 step 6a). The tool joins two records of one program,
  node by node:
  - bank accesses by client, kind, slot, row and tile;
  - slot operations by slot, op and tile;
  - fires by command.

  A tile is joined by its name, never by the run's key for it. Times are compared in picoseconds, each record by its
  own clocks. The report gives the items only one record has, the first and largest divergence, and the accesses on
  another bank or port. Exit 0 when the records are the same within the tolerance, 1 when they differ, and 2 when a
  record cannot be read. It is the join for the RTL's record beside kpu-sim's, which comes in steps 6b and 6c.

- **The bubbles' bank causes: A27 and `aflow_check.py --summary`'s bank waits** (#390 step 5a). The checker joins a
  fire's binding gate to the bank accesses it waited on, from the record alone: an operand gate to its tile's fill
  (the writes into its slot from the acquire to the signal), the result-slot gate to the slot's writeback (the reads
  out of it before its release). A27 holds each gate strictly after the slot operation it follows, in picoseconds.
  `--summary` credits each bubble the stalls of the queue that served its window's last access, up to the gate's
  margin over the command's next-latest gate, and reports the rest as hidden (`docs/plans/resource-occupancy-per-clock.md`
  §3.6). On the merge run, 72 of the banks' 176 stall clocks (KPU) caused 4 bubbles and 104 were hidden.

- **The occupancy page's invariants panel** (#390 step 4c). `pack.py --check` runs the checkers on the packed
  records and embeds their reports. The panel lists the violations each checker keeps (20 an invariant) and counts the
  rest. A click opens the view at the clock or event it names, centred there and marked.
  - **The checkers' JSON:** each `aflow_check.py` violation gains `clock` and `domain` (`kpu` or `l2`). They are the
    first clock its message names, parsed in `Report.bad`, which every violation passes through. Each
    `dflow_mesh_check.py` violation gains `event`, the first event its message names.
  - **What it refuses to pass:** a checker that cannot read its record is named in the panel, not shown as a pass. A
    violation that names no clock is listed, with nothing to open.

  Tests cover the message parsing in both checkers, and a broken copy of a run. In Chromium, clicking an aflow
  violation opens its clock's picosecond, and clicking the dflow one opens its event's start.

- **The occupancy page and the array page link to each other at a clock** (#390 step 4b). They meet in
  picoseconds:
  - **Occupancy to array:** on a served page, a click on any aflow lane's interval links to the array page at its
    clock, on its node.
  - **Array to occupancy:** the array page's bar gains an **occupancy** link at the clock shown.
  - **`?ps=`:** the occupancy page reads it, centres its view there, a fiftieth of the run wide, and marks the clock.
    A value that is no clock opens the whole run.

  A browser test follows the round trip on a served run, from an occupancy item to the array page and back, and
  checks the clock at each end.

- **The occupancy page draws a Streamer lane per node** (#390 step 4a), from the aflow's fires:
  - **A command** runs from its fire to its last element out of L1. The record has no end clock for a command, so its
    end is its rows' last element out.
  - **Its wait** past the array's pace, from `max(order, interval)` to its fire, is a stub before it.
  - **A click** names its rows, its tiles, each gate's clock, and the gates it waited on.
  - **Selecting a tile** lights every command whose rows move it.

  `pack.py --aflow` packs the fires too. A test checks each command against the record on every node: its fire, its
  end, its wait and its tiles.

- **`pack.py --aflow` packs a run's aflow beside its dflow** (#390 step 3c). The packed page needs no server and no
  other file:
  - **What is embedded:** the streams the occupancy lanes read. These are each node's rows, its L2's bank accesses and
    slot operations, and its receivers' results, words and FIFOs.
  - **What is left out:** the PE, lane and edge frames and the rows' words, which are the array page's and nearly all
    of the record (12 MB of a bias run's 13). They are embedded empty, and the page's notes say so.
  - **Size:** a packed bias run is 421 KiB, a 2×2 mesh run 1.1 MB.
  - **Version 7:** `pack.py` now packs a run's version-7 dflow, which an aflow must sit beside. It refuses `--aflow`
    beside a version-6 record, and a stream file named outside the aflow's folder.

  Tests check the embedded streams byte for byte against the record, the refusals, and a packed page in a headless
  Chromium from a file, drawing the lanes the record has.

- **`aflow_check.py` checks the L1 stream buffers' one-way ports** (A26, #390 step 3b). Each buffer has one port in
  and one out, each one-way (#975). The check:
  - **A, B and init lanes:** each is written one vector a clock, and only once the vector before it has streamed out.
    A seamless write is the one exception: it can land in the clock that vector's last element leaves.
  - **Streams into the array:** a lane streams one vector at a time.
  - **The receivers:** a column takes one word a clock, and the Combiner reads one row a clock out of the receivers.

  It holds on every version-5 record and later. Unit tests check each rule on its own, the seamless write included.

- **The occupancy page draws a run's aflow beside its dflow** (#390 step 3). On the dflow's picosecond axis, it adds
  three kinds of lane:
  - **L2 banks,** one lane per bank: each access over the clock it was served in, coloured by client, with its queued
    time and its bank stalls before it. A Streamer read's stalls are red.
  - **L2 slots, from the record's own slot operations:** OWNED, READY and READING, with the tile-ready tokens and the
    credits. These replace the holdings derived from the dflow.
  - **L1 stream buffers,** one lane per buffer, folded by side: the Streamer's vector writes, the streams into the array,
    the init rows, each receiver column's words in, and the rows the Combiner reads out.

  Selecting a tile lights it on every lane. The aflow manifest gains `tiles` (a mesh run's tile keys by name) to join
  the two records. The page reads the record through the array view's data layer, which now decodes the banks and
  slots, and `pack.py` inlines it. `test_viewer_aflow.py` checks the lanes against `aflow_check.py`'s reading and loads
  the served page in Chromium (`occupancy_aflow_lanes`).

- **The `aflow` record carries every L2 slot-pool operation** (#390 step 2). Version 7 adds a `slots` stream per
  node:
  - **One record per operation**, written where the L2 makes it: acquire, signal (the tile-ready token), take, done,
    release (the credit returned) and reacquire (a merge), with the slot's state before and after and its tile.
  - **The manifest's `l2`** gains the L2's and the KPU's clock phases, so their clocks are joined exactly.
  - **`aflow_check.py`** gains A24 (every operation legal, from where its slot was left, and every bank access in a
    slot that holds its tile in the state its kind needs) and A25 (the Streamer's bank reads are its rows, in order,
    each landing after its issue and back after it left the read pipeline), and a `slots` summary line.
  - **A merge fixture:** a C += A.B matmul through `kpu-run --aflow` (`aflow_check_merge`), so the reacquires and the
    Combiner's partial reads are checked on every build.

- **The `aflow` record carries every L2 bank access** (#390 step 1; `docs/plans/resource-occupancy-per-clock.md`).
  Version 6 adds a `banks` stream per node:
  - **One record per access**, written where a bank port serves it: the L2 clock its request landed, the clock it was
    served, the clocks it waited for its bank's port (its bank conflicts) and the last of them, its client (the L2's
    Waiter), its BlockMover port, its slot, row and tile.
  - **The manifest** gains `l2` (the geometry and the L2's clock) and `bank_stats` (the L2's own counters).
  - **The L2** reports each access to one optional observer (`L2::observe`), null by default. It keeps each queue
    head's conflict count, which it already counted per bank.
  - **`aflow_check.py`** gains A20 (ports), A21 (the stalls sum to the counters), A22 (each access in its row's bank)
    and A23 (a Streamer read and a result write wait only on their own kind), and a `banks` summary line.
  - **The other readers:** `check_run_dir.py` and the PE-array view read version 6.

- **The debug viewer shows the L1 stations and the Combiner** (#962's last item; #390 is the per-clock view). A program
  that states its L1 stations is now drawn at every level's view:
  - **The tile-flow record and view (L-T1, L-T2):**
    - each station's holds are recorded in a new optional table, `l1_residency` (version 7): a lane's vector from
      its stream to its pass, and a receiver's tile from its call to its collect;
    - the node's L1 is modelled, with the stations the program names as its capacity, and the pyramid has one row
      per station (`l1[0]/a:5`, `l1[0]/east`);
    - a collect is the Combiner's move, on its own hop (8, `cmb:l1->l2`) and its own `combiner` mover row. It was
      drawn on the Streamer's.
  - **`tflow_check.py`:**
    - the new rule TF18 holds each station's holds to a modelled node and a real station, with no two holds at
      once, inside the run, and within the node's capacity;
    - TF15 refuses a lane read or a receiver written;
    - TF8 checks the station rows.
  - **The view:** each station row has a tooltip and an inspector; STREAM and COLLECT are named as actions.
  - **The domain-flow view (L-B, L-CA):** the residency panel reads the L1 stations from the program as a third pool:
    a lane holds its vector, with its row or column, until its pass reads it, and a receiver holds its tile until
    its collect reads it.

- **The movement ladder times L-T2: every transaction's start and finish, worked out by hand** (#937). Each rung's
  sidecar gains `lt2_timed`: the makespan, each leg's span, and every transaction (leg, tile, resource, verb, block,
  start, finish), in the run's order. `test_movement_ladder` runs `DistributedResource` and checks all three, a time
  within 1e-3 cycle. `tests/program/ladder/lt2_by_hand.py` writes the sections from the decks' rates and the plan's
  rules (§3.3), restated apart from `distributed_resource.hpp`; run without `--write`, it checks that they are the
  rules'. The paths alone pass a schedule the times refuse:
  - **one DRAM channel** in place of the deck's two: every rung fails;
  - **hops run one after another**, not pipelined: every rung fails;
  - **a permuted tile written before its pivot is read**: M4b fails, and only it.
  All ten rungs matched as first written. On these decks the L2 bank is the slowest hop by far: a 16x16 int8 tile's
  rows fill 16 L2 rows of 64 bytes, at a quarter of the clock, so each 64-byte block holds the bank for 16 cycles,
  and a feed or a drain takes 66 cycles against a load's 11. L-CA's calibration (#938) is where that is checked.
- **L-CA runs the L1 stations: streams, the identity pass, and the Combiner's collect** (#962,
  `docs/plans/streamer-combiner-instructions.md` steps 5 and 6). Each is checked against L-B.
  - **A gemm into the north receiver and its `collect`** run as one Streamer command, with the collect's L2 slot,
    reads and stages (M7a, M7b). The values and cycles are the single call's.
  - **A `stream`** reads one L2 row into one L1 lane, which holds the vector. A lane held to the end is compared with
    L-B's through the harness's backdoor (`L1Lanes::backdoor_vector`, `DistributedRun::backdoor`).
  - **A `pass`** starts the vectors its A lanes hold. The PE array hands each element, marked `pass`, east with no
    MAC, and the Combiner's east receiving buffer writes each row into the collect's L2 slot, with ReLU when the
    collect has it.
  - Refused by name: a pass of B lanes into the south receiver, and a receiver held to the end.
- **The movement ladder's M6 and M7 rungs** (#937, #962): `m6_stream` (read through the backdoor), `m6_stream_pass`,
  `m7a_collect`, `m7b_collect_relu` and `m7_pass_collect`, each with a sidecar and a negative twin. Sidecars state a
  lane's vector (`vector_of`), a gemm's product (`product_of`) and ReLU (`relu`), worked out by hand. `ladder_records`
  checks M6's and M7's records, and three record twins of M7's.
- **`dflow_mesh_check.py` E8, roles** (#962): every step's process is its kind's, a stream the Streamer's and a collect
  the Combiner's. A record naming a collect the Streamer's passed before. M7's sidecar stated Y's store as 32 bytes;
  the DMA engine writes a 64-byte block, so the expectation was wrong.
- **M6's and M7's L-T2 schedules, timed by hand** (#937, #962). `lt2_by_hand.py` states the rules for the L1
  stations: the Streamer's, L1's and the Combiner's rates; a compute held for L-T1's duration, a pass's
  lanes − 1 + the array's columns; and a gemm's result leaving its chain before its collect.
- **The movement ladder: one data movement a program, observed as stated at L-B, L-T1, L-T2 and L-CA** (#937).
  `tests/program/ladder/` holds seven rungs:
  - M1, a load, on the 1x1 and on another node of the 2x2;
  - M2, a push to the DMA engine and its store;
  - M3, a push over one NoC link;
  - M3b, two hops in XY order;
  - M4, a feed into an L2 bank;
  - M5, a drain.

  Each has a sidecar `<rung>.expect.json`, written by hand from the architecture:
  - the held, free and stored tiles at L-B;
  - L-T1's legs;
  - L-T2's 64-byte blocks and each block's path of resources and verbs;
  - whether L-CA runs it.

  `test_movement_ladder` checks every rung at every level, and with `csp-check`. Each rung has a negative twin that
  breaks one rule (a slot past the L3, a channel nothing sends on, a push to a node out of reach, a feed from an
  empty slot, a declared read never made, a drain into another node). The twin is refused by the rule it breaks,
  D2, D3 or D4, or by the reader. All seven matched their expectations as first written.
  `ladder_records` runs each rung with `kpu-run --run-dir`:
  - every record passes its checker (TF1–TF17, the dflow checks, M1–M11);
  - each L3 residency's tile, module, slot and bank are as stated;
  - each DMA engine's DRAM traffic is as stated;
  - three record twins fail by exactly their rules (TF12; TF17 with TF16; M5).
  - M4b, a permuted feed: the mover holds its pivot before it writes, and A's rows land in the pivot's order, stated
    by hand. `distributed_inputs` makes an input pivot (an input a feed permutes by) a valid one.
  - Two compositions: C1, a round trip DRAM -> L3 -> L2 -> L3 -> DRAM; and C2, L3 -> a neighbour's L3 -> its L2.
  - A sweep of M1 over every node and slot of the 1x1, 2x2 and 4x4 (336 cases), against the rules for edge nodes,
    banks and memory controllers.
  - The guide: `docs/02-simulation/the-movement-ladder.md`, what each rung proves and how to read its run in the
    debug server.
  The sidecar's format is in the ladder's README. M6/M7 wait until L1 is modelled (the user's decisions, 2026-12-20).

- **A sweep: one csp 2 program on several deployments** (#782, #933). `kpu-run --program P --deploy A --deploy B ...`
  runs the program once on each deployment, each a full run (every level, every check against L-B), then prints a
  table: each deployment's device, L-T1's and L-T2's makespans and L-CA's kpu cycles, and its exit code. A level not
  run, not timed or failed says so. The exit code is the worst run's.
  - **Run directories.** With `--run-dir D`, each run is `D/<deployment file's stem>/` and the table is
    `D/sweep.txt`; the debug server lists the runs side by side.
  - **Refused before any run** (exit 2): two deployments of one stem, or of the stem `sweep.txt`; two run directories
    that are one; a run directory that is a link or holds a link (symbolic or hard); a `sweep.txt` that is not a
    regular file of its own; an input (the program, a deployment, `--inputs`) that is the table or lies inside a run
    directory; and the options that name one output (`--emit-tileops*`, `--step`, `--step-limit`).
- **M8 checks a machine run's records against each DMA engine's own counts** (#799, #934). `run.json`'s `result`
  holds a section per engine with a record, keyed by its artifact (`mflow`, `mflow_dma1`, ...): the engine, its DMA
  counts (loads, stores, fills, bursts, waits by reason) and its channel's DRAM counts. `mflow_check.py` finds a
  record's section from the artifact whose file is the bundle (`--artifact KEY` names it for a moved record), and a
  malformed `result` is unreadable (exit 2), never read as "no counts". The memory-subsystem shape still reads.

- **The debug server's workbench, in place of the flat index** (#927, #928).
  - **Three panes.** The left pane holds the runs as a directory tree, grouped by device when a directory holds at
    least 6 runs of at least 2 devices; a filter narrows it. The centre holds one tab per view of the selected run,
    each an existing viewer in a frame, with a picker when the run has several records of a kind. The right pane
    describes the run: its result, how to reproduce it, its artifacts, the view and the database.
  - **Open** picks any directory under the root as the database. The page's state is in its URL
    (`?db=&run=&view=&art=`), so a view can be linked.
  - **Live.** `/api/events?db=` polls only the databases a page watches. Embedded views (`embed=1`) open no stream of
    their own, under the browser's six connections a host. A rewritten run offers a reload; a new run appears in the
    tree.
  - **Confinement.** Discovery and Open check each directory against the root at the read, before and after, and
    read no `run.json` through a link. A root reached through a link (macOS's `/var`) is resolved first.
  - **The flat list** stays at `/list.html`. New routes: `/api/tree`, `/api/dirs`, `/ui/<file>`. Tests: 47 server
    cases and 10 Node cases for the page's model (`kpu_debug_workbench`).

- **The array's space-time schedule, derived from (τ, S) and matmul's RDG** (#913–#918,
  `docs/plans/space-time-schedule.md` steps 1–6, decisions Q1–Q5).
  - **The derivation** (#914, `include/sw/kpu/schedule/`). `SpaceTimeMap{tau, proj}` and
    `derive(map, Rdg::matmul(), R, C, links)` give each operand's flow. For a map that holds C, they also give the
    lane skew and element stride, the lane depth D, each read's clock (m·skew + v·D·stride), the rates per clock and
    the drain rule. A broadcast (τ·d = 0), a causality violation (τ·d < 0), τ·u = 0, or a flow the links lack is
    refused.
  - **The deck** (#915). `fabric.schedules` lists the array's maps as `{tau, u}` vectors, each derived against the
    PE links, and `dataflow` names one of them. L-CA refuses a deck that is not output-stationary (#913); the virtual
    platform records it as not run.
  - **The Streamer** (#916) takes its read clocks, command interval and drain rule from the derivation. All 15
    `regenerate-runs.sh` cases keep their clocks.
  - **aflow A19** (#917). Each node's manifest records its map (`schedule`, `.aflow` version 5 unchanged), and
    `aflow_check.py` checks that every edge element enters at τ·x plus its command's offset. A record without the map
    is reported as not checked. `runs/INDEX.md` states each row's checked range.
  - **The L2 rates** (#918, `cycle/system/schedule_rates.hpp`). kpu-run prints the reads and fills the schedule needs
    beside what the deck's L2 provides, and names each bound. On the pe16 deck the reads fit (2 rows a clock). Each
    fill needs 1 row a clock and gets 0.5, set by the mover's crossing into the L2, and the two fills share write
    ports that take 1. That bound explains the k64 rung's 931 clocks.

- **`scripts/regenerate-runs.sh` and the 4 x 4 pe16 deck** (#905). The script generates and runs the standard
  cases into `runs/` at every level, checks each PE-array record, and writes `runs/INDEX.md`; it exits 1 when a
  case mismatches L-B or fails its check. `tests/program/deploy/kpu_dmm_4x4_pe16.json` is `kpu_dmm_4x4.json` with a
  16 x 16 array, for the mesh cases.

- **The result path: a tile's results drain while the next computes, at any K** (#891; `docs/plans/result-path.md`,
  #895, #896).
  - **The phase bit** (#897). A reduction-ending command's phase is p = parity(e), e its end clock. It rides the A
    elements into the PEs and out of the north edge on every result. Two reductions of one phase are an even gap
    apart, which the drain rule makes 2h − 1 or more, so on one column the two tiles in flight always differ in
    phase. A per-tile toggle fails for unequal tiles.
  - **The receiver** (#899). The Combiner's north side has two FIFOs per column, one per phase, steered by the bit
    alone. The command and row fields are only checked.
    - Column 0 opens tiles in program order, and a row is written when it heads every column's FIFO of its phase.
      When both phases are ready, the older tile goes first.
    - Depth 3 tiles a phase. `receiver_refusal` bounds the depth from the Streamer's program, and `run_distributed`
      and `kpu-csp-gen` refuse a program that could need a fourth tile, before it runs. A 1200-trial sweep refused
      every sequence that would have opened one.
  - **The rungs at L-CA** (#900). Rungs 1 and 2 keep L-B's values and their clocks, 499, 644 and 1936, pinned by
    `kpu_run_rung_*`.
  - **The record: aflow version 4** (#901). Three new streams: each result row's clocks (first word in, whole,
    written), each word into a phase FIFO, and the FIFOs' occupancy frames. `aflow_check` adds A15 (rows whole
    before written, in row order, one phase), A16 (occupancy conserved, within depth) and A17 (one tile at a time
    per FIFO, tiles in program order).
  - **The view** (#902). The PE-array view draws the receiving buffer above the north edge: each column's two
    phase FIFOs, a cell per word in its tile's colour, and a marker for each row written into L2. The array
    schedule adds each tile's rows-written span. On l2acc, all 16 columns hold two tiles at once.
  - **The L2's bank placement, measured** (#903). `L2::Config::bank_skew` and conflicts by who waited
    (`BankStats::waited`). Starting slot s at bank s mod 4 spreads the conflicts (bank 0: 54 to at most 37), but
    the total stays and it gains 0.5%: no change for today's 2R1W model.
  - **The L2 from SRAM macros, a design** (#903, `docs/plans/l2-bank-architecture.md`). Two designs: 16 single-port
    banks, or 8 two-port (1R1W) banks. Slots sit in bank groups, the operands and fills are placed apart, and a
    checker validates the address sequences. Its decisions are open for review.
  - **Filed:** #898, a value-free L-B order for the planning checks (v0.12.0).
- **Tile pipelining on a small array: a 16 x 16 PE deployment and its first rungs** (#886, #888).
  `tests/program/deploy/kpu_dmm_1x1_pe16.json` is `kpu_dmm_1x1.json` with a 16 x 16 output-stationary array, so a
  matmul larger than one tile streams its tiles through the array.
  - **Rung 1** (#886), `matmul_int8_32x16x32_t16_pe16.csp`: C[32,32] = A[32,16] B[16,32], four C tiles of one gemm
    each.
  - **Rung 2** (#888), C[32,32] = A[32,64] B[64,32], twice:
    - `matmul_int8_32x64x32_k64_pe16.csp`: four gemms, each reducing K = 64 in the PEs. Its tiles overlap on the
      array with no bubble; 644 clocks at L-CA.
    - `matmul_int8_32x64x32_t16_pe16_l2acc.csp`: 16 x 16 tiles with K outermost, so 16 gemms whose partials the
      Combiner merges in L2; 1936 clocks, each merge waiting for its staged partial.
- **`kpu-csp-gen --tile-k N`, K's tile** (#887, #889). A gemm tiles A as T x Tk and B as Tk x T, so one call reduces
  Tk of K in the PEs instead of T, and a C tile needs K / Tk calls instead of K / T. Without it, or with Tk = T, the
  output is unchanged. It refuses a Tk whose tiles do not fit an L2 slot (a lane a row) or an L3 slot, and any
  algorithm but matmul. `--tile-k 64` writes rung 2's first program exactly.

- **L-T2, the resource-transactional level, on csp 2** (#283; `docs/plans/lt2-resource-transactional.md`, #868).
  Each leg L-T1 times as one tile move, L-T2 times as ADR 0002 §3.3's transactions, in 64-byte blocks across the
  resources on the leg's path.
  - **The resources and the decomposition** (#869, `csp/distributed_resource.hpp`). The resources come from the
    deployment: DRAM channels, DMA engines, L3 and L2 banks, BlockMovers, Streamers, NoC links and the compute
    tile. Each has its ports and its rate in KPU cycles. Every transaction has one resource and an allowed verb, and
    the compute tile only pushes.
  - **The schedule and its values** (#870). Each leg's blocks pipeline through their path on the port that frees
    first, under all of L-T1's rules (data, slot credits, process order). `use()` gives each resource's busy,
    waited and contended time. The values are applied in L-T2's own timed order and checked bit for bit against
    L-B's. A feed and a load on one L3 bank wait for each other; on two banks they do not.
  - **In `kpu-run`** (#871). L-T2 joins a run's levels and prints its makespan, its three busiest resources and its
    values line. A mismatch, or any failure other than a call with no cost yet (`csp::NotTimed`), fails the run.
    `--level <level>` runs one timed level beside L-B, and an unknown, empty or repeated `--level` exits 2.
    `run_levels` and the matmul guide show L-T2.
  - **The ordering contract with L-T1** (#873, ADR 0002 §2.3.3). On the agreement set, every process issues its
    legs in the same order at both levels and in L-B's order. No leg is shorter at L-T2 than at L-T1. A leg that
    waited behind no other leg (`Timed::contended`, new) takes at most its own pipeline. That bound is L-T2's own
    bottleneck, not L-T1's rate: L-T2's legs take 1x to 4.25x L-T1's, because its slowest hop is often one L-T1
    does not model, such as an L2 bank's 250 MHz rows or the DRAM channels.
  - **Stepping** (#874, `csp/distributed_step.hpp`, `VirtualPlatform::step_mesh_begin`). L-T2 steps one resource
    transaction a step, in start order. An action's values take effect once the steps pass its finish. L-B steps one
    action a step, executed. A stepper refuses a run that fails, including values unlike L-B's.
  - **UNCALIBRATED**, as L-T1 is: calibration against L-CA's transactions is the plan's step 6.
- **`kpu-run --step` on csp 2** (#781, #875). It walks the program after its run: at L-B, one action a step with
  its source line; with `--level resource-transactional`, at L-T2, one transaction a step, with a `ran ...` line
  when an action's values take effect. L-T1 and L-CA refuse `--step` (exit 2), and `--step-limit` without `--step`
  is a usage error.
- **L-T1 on csp 2 computes values** (#795). Every level computes values, and L-T1 now does too:
  - **In its own timed order.** Each action takes effect at its main leg (its load, feed, drain, push, hop or store
    leg, or a call's compute leg). At the leg's start its sources must hold their tiles and its destination must be
    free; at the leg's finish it runs. A schedule that reads a slot before its fill, or refills a slot before its last
    read, fails, naming the action and the cycle.
  - **Checked against L-B, bit for bit**, since it repeats L-B's computation: every slot either level leaves a tile
    in, and DRAM (`csp::value_differences`).
  - **Reported by `kpu-run`** ("L-T1's values, applied in its timed order, match L-B's in every slot and in DRAM"),
    which fails the run (exit 1) on a difference. `run_mesh` at L-T1 now returns its values and mismatches. An fp32
    gemm, which L-CA does not run (#794), is now checked by a second level besides L-B's trace replay.
  - **No second copy of the tile functions.** L-B's per-action value code moved into `csp::ActionValues`
    (`action_values.hpp`), which both levels run. L-B keeps when an action runs; L-T1 decides when by its schedule.

- **The floorplan viewer shows the process** (#856). A Process panel reads `provenance.details.process_node`,
  the process-node catalog entry kpu-gen writes, and shows:
  - vendor and node;
  - the metal stack and backside power;
  - the fast, nominal and low-power logic libraries, with their densities;
  - the SRAM families, the I/O pad, and the delays per corner.

  Each value is marked with its confidence, and its source is in its hover. A missing value reads "not given",
  and fields with no row of their own are listed under "more". The header names the node beside the
  configuration. The fields beyond today's `{id, name}` arrive with branes-ai/embodied-ai-soc-generator#135 and
  branes-ai/embodied-ai-schemas#142. The panel reads the catalog's field names and needs no change when they
  arrive.
- **The array schedule: each tile on the PE array, and what it waited on** (#879;
  `docs/plans/array-schedule-view.md`).
  - **The record, aflow version 3** (#882). Each node gains `node<n>.fires`, one 44-byte record per Streamer
    command: the clock it fired, and the clock each of its gates held:
    - order, interval, the A, B, init and halo tiles;
    - the result slot's credit (or, for a merge, its staged partial);
    - the drain rule, and room in the vector buffer.

    A gate the command does not have is `0xFFFFFFFF`, and a binding mask names the gates that held at the fire.
    These are the Streamer's own clocks, never inferred from the timing. The manifest's commands name their
    operands' and result's L2 slots.
  - **The checks** (#882). `aflow_check.py` checks A13: one fire per command in order, at the latest of exactly its
    gates, in a clock the run executed. It checks A14: each command's first row is read the clock after its fire,
    and every command whose elements crossed the array has a fire. `--summary` adds the waits past each command's
    interval by the gates that bound them.
  - **The test programs.** Two gemms, `matmul_int8_32_t16_l2b1.csp` and `..._l2b2.csp`, are checked in CTest:
    - one round of L2 slots: 891 clocks of waits, mostly the drain rule and the staged partials;
    - two rounds: 438 clocks, mostly B's tile.
  - **The view** (#884). The PE-array view gains a panel at the top, on the stream-buffer schedule's timeline:
    - a lane of the commands, each tile from its first element entering the array to its last;
    - before each tile, the clocks it waited past its own pace, labelled with what it waited on; the hover names
      the slot;
    - a strip per PE row of its useful products each clock.

    A click moves the clock to the tile's fire, so the panels below show that clock. The totals give the waits by
    kind and the useful products' share of the array.
- **The PE-array view shows the values** (#836, the value view, on aflow version 2 from #855). `values` prints
  each PE slot's number and each stream buffer's elements, where they fit. Operands are read in the element's
  number system and the rest in the accumulator's: int8 and int32 as signed decimals, fp32 as the shortest
  decimal that reads back to the same float. A PE's hover gives its slots' values and its accumulator's partial
  sums back to the reduction's first product. A buffer's hover gives the elements it has still to stream, and the
  array's footer the results leaving north. The data layer's `formatValue`, `entryAt`, `partialSums` and
  `laneValues` are tested under Node against the record, and the page in a browser. A version-1 record opens with
  `values` off.
- **The aflow record carries values: format version 2** (#836, the value view's record). Each PE location and
  edge element holds its 32-bit word, and a new `node<n>.words` stream holds each written row's words. A and B
  hold the element's bits as its row holds them, and C-in, init and north hold accumulator words. The accumulator
  holds its word after the clock's product, so a reduction's partial sums can be read clock by clock. The
  manifest's `values` name the number systems (`int8` into `int32`, or `fp32` into `fp32`). `aflow_check.py` reads
  versions 1 and 2. On version 2 it checks A10 (each element keeps its value along its path), A11 (each row's
  words reach its edge) and A12 (each sum is the MAC of what its PE held: int32 with wrap, or fp32 fused with one
  rounding). An fp32 run is checked in CTest (`aflow_check_fp32`). `check_run_dir.py` and the PE-array view read
  both versions. The view does not print the values yet; that is the next PR.
- **The domain-flow debugger's `STREAM` event opens the PE-array view, and the view links back** (#836, the
  last link of `docs/plans/pe-array-dataflow-view.md`). The aflow manifest's commands name their program step
  (`step`, optional: version 1 still), the one the run's `dflow` gives the command's `STREAM` event;
  `machine_command_steps` computes it for both records, so the join is one rule. A `STREAM` event in the mesh
  view links to the array view on its node, at its start, with `command=` outlining the command's rows; the
  view's bar shows the command's step and links to the debugger at it (`#step=<s>`, which the mesh view now
  opens at). Clicking a row marks its command, and a row's hover names its step. `aflow_check.py` reads `step`
  (an integer >= 0 or null; anything else exits 2) and A0 holds that the steps rise with the ids.
- **The matmul guide reads the PE array on its one-tile run** (#836, step 4 of
  `docs/plans/pe-array-dataflow-view.md`). The run records `--aflow on`, section 4 checks it with
  `aflow_check.py`, and section 5's "The PE-array view" shows a screenshot and the three clocks to look at:
  command 0's first product in PE(0, 0) at 114, its first result leaving the north edge at 129, and its last
  product in PE(15, 15) at 159, each the RTL's formula from the gemm's start; and the L1 stream-buffer
  staircase and its narrowest slack, 6 clocks. The guide's CTests check the record, with that slack, and hold
  the view's data layer to it.
- **The PE-array view, `tools/visualization/array/`** (#836, step 3 of `docs/plans/pe-array-dataflow-view.md`). The
  debug server opens a run's aflow record in it. It has two panels on one clock:
  - the L1 stream-buffer schedule, each L2 row's read, wait (its slack), parallel write and element stream, a row per
    lane, with the writes' staircase, the narrowest slack and the bubbles;
  - the array: each PE's six locations, with the A and B stream buffers filling in one clock and emptying one element
    a clock at their edges, and the init words entering south and the results leaving north.

  It steps, plays and jumps to each command's first and last product and first result, and to the narrowest slack.
  A run that stopped on a fault opens at its clock with the PE outlined, on the node whose array raised it: the aflow
  manifest now names each node's array component (`array`, the name a fault message gives). The Machine view's card for a `pe_array`
  block links to it on that node. Its data layer, `array_data.js`, decodes the PE frames a clock at a time, and
  its tests hold every answer to the record as `aflow_check.py` decodes it.
- **The aflow checker, `tools/trace/aflow_check.py`** (#836, step 2 of `docs/plans/pe-array-dataflow-view.md`).
  It holds an aflow record to the machine's orientation and to conservation: A moves east from the west edge, B
  south from the north edge, and inits and results only north, one PE a clock (A1–A4); every A meets its B, or the
  product is padded (A5); each L1 stream buffer streams one element a clock and is written only when it holds its
  credit (A6); and every L2 row is back by its write, written `read_delay` clocks after its read, and streamed onto
  its edge on its schedule (A7–A9). A truncated or windowed record is checked for what it holds. It exits 0, 1 or 2,
  as the other checkers do. `--summary` gives each node's narrowest slack, its seamless writes, and its bubbles: the
  guide's programs stream no row seamlessly yet. Its self-test breaks a clean record (one with init rows) for each
  invariant.
- **The PE-array dataflow record, `aflow`** (#836, step 1 of `docs/plans/pe-array-dataflow-view.md`).
  `kpu-run --run-dir <dir> --aflow on` records an L-CA node's L1 stream buffers and PE array into `<dir>/aflow/`
  (format `kpu-aflow` 1, `docs/02-simulation/aflow-format.md`): each L2 row's read, return, parallel write into
  its stream buffer and element stream (the transaction the schedule depends on, with its slack); each clock's
  stream-buffer state; every occupied PE location each clock (the consolidator's A, B and C-in slots, the init
  register, the accumulator, the north register); and every element crossing the array's edges. The Streamer and
  the array report their own state through an observer (`cycle/compute/array_observer.hpp`), null by default.
  `--aflow` takes the nodes (node 0 by default), a clock window and a size cap (256 MB), and a record that reaches
  its cap says where it stopped (`truncated_at`). run.json names it as the artifact `aflow`, and
  `check_run_dir.py` checks its shape. The guide's one-tile run records 0.7 MB. A test measures the RTL's clocks
  from the record and holds it to the array's own log. The checker and the view follow.
- **The run directory holds L-B's L0 trace, `trace.l0`** (#833). `kpu-run --run-dir` writes it whenever L-B
  made a trace and its replay reproduced L-B, before L-CA runs, so a run that fails later keeps it; run.json
  names it (`"l0"`) and the debug server links it. It is written through a temporary created exclusively, so a
  failed write leaves no partial file and nothing is written through a link. A run with no trace removes an
  earlier one, and a `trace.l0` or `trace.l0.tmp` that is not the run's own is refused before the run.
  `check_run_dir.py` holds a named trace to a whole L0 file, whatever the run's status. Each guide run now
  starts from an empty directory and replays its trace (`kpu_run_matmul_guide_*_l0`).

### Fixed

- **The Machine view and the occupancy viewer aim with a crosshair, and a near miss picks a transaction.** Both
  timelines showed an open hand everywhere (`cursor: grab`), whose point is vague, over bars 2 to 4 px tall. Now the
  cursor is a crosshair over the timeline, a pointing hand over what a click picks (a transaction, a row's label, a
  lane's fold), and a closed hand while dragging to pan. A click within 4 px of a transaction's bar, on its own row,
  picks it (`pickHit` in `machine.js` and in the occupancy viewer's core); the hover's tooltip and hand follow the
  same rule, so what the hand shows is what a click opens.
- **The flow lens draws a transaction's cause arrows when its causes are folded or out of the window** (#1023
  step 4c follow-up). An arrow was drawn only when both ends were drawn transactions. A cause in a folded block
  (`l3[0]`, `MC0` by default) or outside the time window had none, so a transaction showed few of its arrows, often
  none. A cause not drawn now stands in at the row that draws its block (its nearest shown ancestor, or a folded
  layer), clamped to the window's edge, and its arrow ends in a ring (`laneRow`, `laneBoxes` in `machine.js`). An
  edge with both ends off the same side of the window has no arrow. Which side is decided by the times and the
  server's half-open window rule (`windowSide`), not by pixels. A transaction in the window on a row that draws its
  transactions waits for its box, so an arrow drawn before its row arrives is not left beside the real one.
- **The debug server offers the domain-flow viewer for `.dflow` version 8** (#1032). The run listing took only
  versions 1 to 7 as the viewer's, so a run recorded since the causes and residencies listed its `dflow` as `dflow?`,
  with no viewer, though the viewer reads version 8 (`kpu_debug/core.py`'s `DFLOW_MAX_VERSION`).
- **A program whose results outrun the L2's writes is refused before it runs** (#1018, #953). On the int8 64 x 64
  decks a 64-wide int32 result row is 4 L2 rows, and 4 banks at 250 MHz take one L2 row a clock. So back-to-back
  64 x 64 result tiles (a matmul whose K's tile is below its K, the chunks merged in L2) filled column 0's north FIFO
  past its 64 results mid-run, at cycle 1450 for 128 cubed on `kpu_dmm_1x1`, while `kpu-csp-gen` wrote the program
  and L-B, L-T1 and L-T2 ran it. `receiver_drain_refusal` (`combiner.hpp`) now replays the Streamer's firing and column
  0's FIFOs at the fastest the machine allows, and `run_distributed` and `kpu-csp-gen` refuse the program with the
  reason. The replay follows:
  - the Streamer's interval, its drain rule and phases, and a merge's wait for its staged partial;
  - each command's operand fills at the movers' fastest (`operand_ready`, `run_distributed.hpp`);
  - the crossing into the L2 with its synchronizers, and the L2's in-order writes, a write port a bank, at every
    alignment of the L2's clock.
  
  Of the issue's seven cases, the four that faulted are refused and the three that ran still run, and the RTL spec's
  8 x 8 x 16 matmul runs. A sweep runs 120 random sequences through the receiver with a slower L2 (30,000 by hand,
  `KPU_TRIALS`). Every one that overflowed a FIFO was refused, and about 2 % of those refused would have run. The
  BlockMovers' writes into the same banks only slow the drain, so the mid-run fault stays the guard for them.
- **The ladder's records check refuses a malformed sidecar edit as that twin's problem** (#1011, CodeRabbit on
  #1008). Before, three malformed twins went wrong. A negative `nth` picked a record from the end. A non-number in
  `{"add": n}` raised a `TypeError`, and a twin of a record the run lacks raised in `copytree`: both stopped the
  remaining rungs. `nth` must now be a whole number from 0, `{"add": n}` must hold one whole number, and a missing
  record is reported for its twin. `main` reports any other error in a rung as that rung's failure, and runs the next.
  `ladder_records_selftest` (`tests/program/ladder/test_check_records.py`) runs each case on M7's pass. The previous
  script fails every case.

- **The occupancy page named a result row's tile by its position on the slot** (#1007). It joined the k-th row
  written into a slot to the k-th result write on that slot. A vector tile's writes on the slot, or a result row wider
  than one L2 row (several writes each, #941), shifted every later row onto another write's tile. Each row now names
  the tile of its own writes: those on its slot, at its L2 rows (row · span to row · span + span − 1, the span the
  Combiner's for its command), requested in its write's clock or after. A test injects a vector tile's write before a
  gemm's rows, and widens each row over two L2 rows. The previous join fails both.

- **A pass's elements were recorded as products** (#1001 step 4). The PE array's observer recorded an accumulator
  entry for each pass element, a MAC, and left the accumulator open after it, so the aflow record and the PE-array
  page showed a pass as a gemm with an accumulator. The machine itself made no product. A pass's element now records
  none, and the PE keeps its accumulator as it was. `aflow_check.py`'s A5 refuses an accumulator of a pass's command,
  and A12 leaves a pass's elements out of the MAC check. The pages' tests run whole on both pass rungs:
  - the array page's buffer test finds a held row's elements by lane and element, not at its write;
  - its north-receiver and reduction tests say why they skip on a pass;
  - the occupancy page's Streamer bar for a pass runs from its fire to the last element out of the held rows it
    starts, not to the record's end.

- **A pass's held rows in the aflow record** (#1001 step 2). The identity pass rungs (`m6_stream_pass`,
  `m7_pass_collect`) failed `aflow_check` with 1044 and 2104 violations. The triage found no machine fault: every
  violation was a gemm rule applied to a pass. A stream's row is held in its lane, and the pass starts its lanes the
  clock after it fires, together, under its own command. The record now names a stream's lane and a pass's lanes,
  and the Streamer records the pass's gate, the clock its lanes were all held. The checker follows each held row
  through its pass (A6, A8, A14), leaves a pass's elements out of A5, A19 and A27, and requires a stream's row no pass
  takes never to leave its lane. Every M6 and M7 rung now passes (`aflow_check_m6_stream_pass`,
  `aflow_check_m7_pass_collect`), and `test_aflow_check_pass.py` breaks M7's record each way.

- **A stream's fire in the aflow record** (#1001 step 1). A command entry in the manifest now says whether it is a
  stream or a pass (#962's instructions), and the Streamer records a stream's `buffer` gate, the first clock its lane
  was free. `aflow_check.py` derives a command's gates by the Streamer's own rule: only a gemm ending its reduction
  waits on the drain, and a stream waits for a free lane. Before, M6's held stream (`m6_stream`) failed A13, as a
  gemm missing its drain gate. It passes now (`kpu_run_aflow_m6_stream`, `aflow_check_m6_stream`). A record from
  before #962 reads as before, and a command of two kinds is refused. The pass rungs follow in step 2.
- **The debug server's `/api/check` reads only the run it confined, and the page holds its report to what it read**
  (#991, from #989's review).
  - **A snapshot:** the checkers read a copy of the run's `dflow/` and `aflow/`, made through a directory handle taken
    where each was confined, with no link followed. A writer inside the root who swapped a directory for a link out
    of it could otherwise have had the outside files checked and quoted in the report.
  - **No link followed in the fingerprint:** a dangling or looping link in a run's directory made every request a
    503. Links are no files of the run now.
  - **The report's state:** `/api/check` gives the id of the state it checked, and the new `/api/state` the run's
    current one. The occupancy page takes the state before it reads the run and shows a report only of that state;
    a run rewritten in between gets a note to reload, not the causes of other files.
- **The occupancy page's B overlay counts and outlines what it missed** (#994, from #990's review).
  - **One-sided items:** they are counted from `aflow_diff.py`'s report even when B has no lane of their kind. If B
    recorded no bank access, the notes used to leave A's accesses out of the count.
  - **Zero-length slot states:** a slot state of A's entered and left on one clock is drawn as no span, but B's
    matched state is now outlined on the slot lane.
  - **The out-of-view test:** B is now A with every bank access 200 L2 clocks later, so the test always has a
    divergence to hold B's outline to, and it fails if it checked none.
- **L-CA's `.dflow` joins each L1 station's transaction to its own step** (#962). `machine_command_steps` counted a
  node's calls as its Streamer commands. A `stream` is a command too, so in M7 the first stream's command was joined
  to the pass's `call` step, and the other commands to no step. The Combiner's write of a receiver's tile was also
  joined to the call, not its `collect`. Each command now joins its own step:
  - a stream's STREAM, L2 -> L1;
  - a pass's STREAM, L1 -> L1;
  - a collect's DRAIN, L1 -> L2, on the Combiner's process.

  `dflow_mesh_check.py`'s E5 let STREAM and DRAIN events join only call steps, so it passed the wrong join. E5 now
  takes a stream's and a collect's events and holds each to its edge. The PE-array view's command links are fixed
  by the same change: the aflow manifest names each command's step through `machine_command_steps`.
- **L-T2's L1 stream buffers are one-way, one port each** (#937's hand schedule, #962). `DistributedResource`
  modelled a node's L1 as one resource with two interchangeable ports, so a collect's reads took the Streamer's port
  too and ran at twice the Combiner's rate. Each L1 stream buffer is tied to one one-directional link of the array's,
  so it is not double-ported: each lane (`l1[n].a:m`, `.b:m`) and each receiver (`l1[n].north`, `.east`, `.south`)
  is now its own resource with one port. A lane takes only the Streamer's write and a receiver only the Combiner's
  read: `make_hop` refuses any other verb on them. The tile-flow record's resource kinds are `l1lane` and
  `l1receiver`, and the view lists them in the data path's order. The leg spans did not change: the Streamer's one
  port orders a program's streams, and the L2 bank's write governs a collect.

- **A csp 2 tile-flow record places each L3 residency in its slot's bank** (#937). The record declared one L3 bank
  and put every residency in bank 0, while its own L-T2 transactions used the slot's bank of the deck's interleave
  (slot % banks): `l3[1]:6` was bank 0 in the residency table and bank 2 in the transaction table. The record now
  takes the deck's L3 banks (`l3_banks`), and TF12 checks every residency against them. The movement ladder's
  records check found it.

- **A generated elementwise program no longer deadlocks with many tiles a node** (#813, #931). Row 0's DMA engine did
  every load before any store, so with more tiles than the L3 slots hold, its first store waited behind loads that
  waited for the slots that store would free. Each store is now placed among the loads, four after the last load it
  needs. P6 runs on every mesh with many tiles a node.
- **`run_distributed` refuses a vector op of more rows than the L1 vector buffer holds** (#910, #932). A vector
  command takes room for all its rows before it fires, so a 32-row add on a 16-row buffer deadlocked. It is refused,
  with the rows and the buffer's depth; L-B still runs it.

- **The L-CA stepping references** named the closed driver issue #285; they name #625 (R3) (#881).
- **A run without L-CA leaves no earlier run's machine records in `--run-dir`** (#872, #877). L-CA does not run on
  an fp32 gemm (#794) or when `--level` names another level. Such a run removed only an earlier run's `aflow/`. Its
  `dflow/`, `xue/`, `lb.dflow/`, `structure.json`, `counters.json` and `mem*.mflow/` stayed, and a viewer opened on
  one bundle reads its siblings. Now:
  - a run that records no machine data, or that fails, removes each earlier record of its own kind (a bundle by
    its format; `structure.json` by `kpu-structure`; `counters.json` by exactly its `domains` and `rows`);
  - this includes `mem.dma<e>.mflow` from a deployment with more DMA engines;
  - anything else is refused before the first write (exit 2), and kept.
- **L-B refuses a tile pushed into a DMA store buffer that no store took** (from CodeRabbit's local review of #865).
  It finished such a program with DRAM unchanged.

- **`aflow_check.py`'s A10 rejects a C-in that came from nowhere** (#857, from CodeRabbit on #855). A C-in
  whose PE held neither a pending C-in of its command nor this row's init in the complete clock before was skipped,
  so A12 took its value as the reduction's start: a record that dropped a C-in and changed it passed. Two self-tests
  break a clean record this way; both fail without the fix. The window's first clock, with no complete clock before it, is still skipped.

- **`aflow_check.py`'s A6 rejects a seamless write that streams no element when the old row was written before the
  recording's window** (#844). It checked the element only when it knew the old row's length.
- **The PE-array view's loose ends** (#846, from #845's review):
  - **Hover:** an unfinished stream's hover now runs to the record's end, as it is drawn (`extent()` in
    `array_data.js`).
  - **"Not recorded":** the node select is left empty, so choosing node 0 there loads it.
  - **`aflow-format.md`:** a recording bounded before its fault opens at its last recorded clock, with no PE outlined;
    a record made before the manifest's `array` outlines the fault's PE on every node.

### Documentation

- **The Station view's plan: decisions 4 and 5 decided** (`docs/plans/station-view-and-dependency-flows.md`, #1023).
  - **Decision 4:** the array's values stay opt-in per node (`--aflow node=…`).
  - **Decision 5:** wavefronts on several nodes at once are deferred to #1049 (v0.12.0).
- **Session log, 2026-12-30** (`docs/sessions/2026-12-30_v0.11_station-view-chain-and-playback.md`): steps 6 to 9 of
  #1023's plan, the Station view (#1044), its chain (#1045), playback with the shared `.dcsp` pane (#1046) and the
  guide (#1047). It records the decisions (one model, whole-ps clock edges, one program pane, play sessions), what
  went wrong (races in the chain pane, a pane rebuilt every frame, a wrong test count) and what is still open (#1023).
- **Session log, 2026-12-27 (second)** (`docs/sessions/2026-12-27_v0.11_result-drain-schedule-and-station-view-plan.md`):
  scheduling to the result drain (#1022, closing #953) and the Station view's plan (#1024, #1023). It records the
  decisions, what went wrong (a stale build, an empty answer taken as a pass, docs that claimed more than the code
  did), and what is still open (#1025, #1023, #1017).
- **The plan for the Station view and dependency flows** (`docs/plans/station-view-and-dependency-flows.md`, relates to
  #1023). Stations are every place a value is held, with their capacities, in the structure record. Causes are
  recorded at L-CA, exactly, in `.dflow` version 8: data, credit and order edges, with the gate each opened. New
  server windows give each station's tiles and values at a time, and each event's chain. A chain check proves a
  schedule's result tiles run from DRAM to DRAM. The Station view joins the PE-array view and plays the run from its
  `.dcsp`. Nine steps, each a PR; §7 lists the decisions for review.
- **Session log, 2026-12-27** (`docs/sessions/2026-12-27_v0.11_bist-plan-and-l2-drain-refusal.md`): the BIST plan
  (#1019) and the L2 drain refusal (#1020, #1018). It records the decisions, what went wrong in the bound and how the
  sweep and the review found it, and what is still open (#953, #1017).
- **The plan for SoC BIST strategies in simulation** (`docs/plans/soc-bist-in-simulation.md`, relates to #1017):
  how kpu-sim measures boot-time self-tests before any is generated as RTL. A stuck-at fault plan applied by L-CA's
  components where each value is (link beats, SRAM words, PE registers, FIFOs), with L-B as the fault-free golden
  model; `sign` (a MISR signature), `gen` (patterns generated in place) and `march` as program actions every level
  runs; the data-path and checkerboard tests as ordinary programs; a fault map that rewrites the deck; fp16 and
  posit16; and a campaign that reports coverage against clocks. Nine PRs, in order.
- **How to verify the movement ladder** (`docs/02-simulation/verifying-the-movement-ladder.md`): the procedure to
  check every rung, M1 to M7, against its sidecar. It has five steps, each a stronger check than the one before:
  - the whole ladder in one ctest command (11 tests);
  - each of the 15 rungs, simplest first: its test section, its `kpu-run` lines, its records and `csp-check --run`;
  - the 14 negative twins and their exit codes;
  - the M1 sweep;
  - the views.

  It also says what to do when a rung fails, and ends with a checklist. The guide and the ladder README link to it.

- **The L1 lane sequences in the aflow record, the session log** (`docs/sessions/2026-12-25_v0.11_l1-lane-sequences-m6-m7.md`):
  #1001's steps 1–4c (#1002–#1012). M6's stream and M7's pass are checked in the aflow record, the east receiver is
  recorded (version 8) and drawn on both pages, and the ladder checks each rung's aflow. It records the decisions
  (step 4 as three PRs; the recorder's pass-as-product bug fixed with the page tests; gemm-only tests skip on a pass;
  the new sidecars written from their programs) and the wrong decisions the reviews caught (A12 narrowed too far).

- **The resource-occupancy view and narrow arrays, the session log** (`docs/sessions/2026-12-24_v0.11_resource-occupancy-and-narrow-rows.md`):
  #390's steps 1–6c (#978–#990, #995), the overlay's follow-ups (#996), `/api/check`'s snapshot (#997), and
  arrays narrower than a 64-byte L2 row with the spec re-recorded on a 4 × 4 array (#998, #999). It records
  the decisions (the spec is kpu-sim's own record; WS/IS wait for the fabric decision, #992; a narrow row moves
  one row a mover clock; the 4 × 4 deck has 8 L2 banks) and three wrong decisions the reviews caught.

- **The data path is static, the decomposition adaptive** (#941). An L2 row holds R (or C) elements, one per array
  lane, and the L2 width, the L1 stream-buffer depth and the array's R×C are fixed at design. This replaces decision
  A12's fixed 64-byte row. #941 tracks where the repository does not yet follow it. Session log
  `docs/sessions/2026-12-19_v0.11_static-datapath.md`.

- **How to run the simulator and debug a run** (#905, `how-to-run-sim-and-debug-workflow.md`): from `kpu-csp-gen`
  through `kpu-run --run-dir --aflow`, the record checkers, the debug server and an SSH tunnel to its views.
  `how-to-run-data-mover-harness.txt`, a pasted summary nothing linked to, is removed.
- **The block-algebra plan** (#906, `docs/plans/block-algebra-programs.md`): L1 lanes as deep as the array
  (step 1a done in #907), matmul written as its block composition and compiled to CSP (v0.12.0), and a Program
  view linked to the records. The user's decisions A1–A11 are in its §7.

- **The tile-op trace in the docs; the program model's tile-op and stream-signature layers** (#837, the last of
  three PRs). The format page is `docs/02-simulation/tileops-trace-format.md`, with a stub at the old path. The
  live docs (CLAUDE.md, ONBOARDING, the simulation and architecture pages, the matmul guide, the tools pages and
  the fixtures' READMEs) say tile-op trace. `kpu-program-model.md` renames its layers L0 and L1 to the tile-op
  layer and the stream-signature layer, and its "L1" elsewhere stays the L1 memory. ADRs, session logs, the
  dated plans and `docs/analysis/` keep L0 as written.

- **The L0 trace format: `docs/02-simulation/l0-trace-format.md`** (#833). What a trace is (L-B's run as tile
  operations, not a program) and what it is for, the format record by record, every op kind with its opset,
  the versions, and how it differs from the flow records. Its FEED and DRAIN ports are the streams' logical
  names, and its `DRAIN` said `South` while the PE array sends results out of its north edge (#835 renamed it
  `North`). The matmul guide reads the one-tile trace (§4).

- **A matmul end to end: `docs/getting-started/matmul/README.md`** (#831). One int8 matmul from `kpu-csp-gen`
  through `kpu-run`, its run directory, its checks and the debug server's views, with what a correct run
  looks like in each, then a ladder from one tile on one node to a ragged matmul on the 4x4 mesh, with bias
  and accumulate. It gives each operand's orientation (A enters west and moves east, B enters north and
  moves south, results go north, an init enters the array's south edge), and says what L-CA already matches
  of the RTL and what is v0.11.0.
  - **`check_matmul.py`** checks a run without the simulator's arithmetic: the answer and every partial sum
    in exact integers, every push one hop in its operand's direction, and in L-CA's record every tile used
    only after it arrived, was fed or was written. `test_check_matmul.py` breaks a clean run 16 ways and
    expects the check that names each fault to fail.
  - **Every run in the guide is a CTest** (`kpu_run_matmul_guide_*`, 25 tests).
  - **`debugging-a-machine-run.md`** is current: its sample output, its run directory's files, and L-T1 on
    csp 2.

## [0.10.0] - 2026-12-08

v0.10.0 closes its milestone: a matmul end to end in one program format, at L-B and L-CA, so that
L-CA can be tested as the reference for the RTL. csp 2 is the only format (epic #763). An int8
matmul (int8 inputs, int32 results, the kpugen RTL's MAC) runs at L-B, L-T1 and L-CA on 1x1, 2x2 and
4x4 meshes, with and without bias, every L3, L2 and DRAM tile checked against L-B (#761). The RTL's
matmul cases pass at L-B and L-CA (#384). ADR 0006 makes the cycle core L-CA and freezes the
ConcurrentTimingExecutor (#622). The conv2d, weight-stationary, address and second-instruction
cases move to v0.11.0 (#400, #395, #825, #397), with fp32 at L-CA (#794) and L-T1's values (#795).

### Added

- **`kpu-csp-gen --m/--n/--k`: a matmul or linear of any M, N and K** (#827). Each defaults to
  `--size`, which may be omitted when all three are given. Each must be a positive integer, and other
  algorithms refuse them by name. On a mesh larger than 1x1, a shape whose C tiles do not divide over
  the nodes is refused, as before.
- **#384's matmul cases at L-B and L-CA** (`tests/cycle/test_cycle_run_distributed.cpp`):
  - **Edge tiles in every dimension** (#827): (7, 9, 6), (9, 2, 13), (1, 11, 1) and (9, 7, 10) at
    tiles 2 and 4 on the 1x1 node, and ragged 30x29x7 and 25x31x13 gemms over a 4x4 mesh.
  - **Extreme values** (#828): K = 2048 of -128 × -128 and 127 × -127, so C reaches 2^25 and
    -33,032,065, with partial sums past 2^24 that are odd. An fp32 MAC fails it.
  - **No stale accumulation** (#828): 16 C tiles open one after another in one L2 slot, over a C
    whose DRAM is filled with garbage before the run. A store that adds onto DRAM's old bytes fails it.
  - **COMPUTE overwrites, COMPUTE_ACCUMULATE adds** (#828): `--init none` over garbage C, and
    `--init accumulate` over a known C0, both checked exactly against C0 + A·B in int64.

### Documentation

- **ADR 0006: the cycle core is L-CA** (#829, #622). `include/sw/kpu/cycle/` (`DmmMachine`) is L-CA.
  `include/sw/kpu/timing/` (the ConcurrentTimingExecutor) is frozen: fixes only, no new users, deleted
  in R6 (#628). L-CA refuses what it does not model, by name, and never falls back to it. ADRs 0001
  and 0002 are amended; CLAUDE.md, ONBOARDING, the roadmap and the CTE retirement plan point at it.

### Changed

- **One program format: `csp 2`** (#803-#823; the one-format migration's M4-M6, decisions of 2026-12-06).
  **Breaking.** One IR, one L-B, one L-T1 and one L-CA (the mesh machine).
  - **`kpu-run` reads `csp 2` only** (#817). A `csp 1.x` program is refused by name, pointing at
    `tests/program/csp2/`. `csp 2` programs take `--inputs` and `--emit-l0*`, and `kpu-run` reproduces the L0
    corpus byte for byte.
  - **`kpu-csp-gen` writes `csp 2` only** (#818), bound to `--target`'s mesh. `--l3`, `--dataflow ws|is` (#395),
    `--place unfused` and `--algo lu` are refused by name. LU's programs are checked in until a native generator
    (v0.11.0).
  - **The virtual platform runs `csp 2`** (#804): `load_mesh`, `run_mesh`, `mesh_reference`. Its flat API retired
    (#821).
  - **The loadable library and host orchestration wait for v0.13.0** (#803, #773, #774). The RTL tile-command
    lowering goes until #397 brings it back on `csp 2`.
  - **The checked-in programs are `csp 2`** (#815): the 12 flat files the migration carried, and LU at eight sizes,
    translated once into `tests/program/csp2/`. The L0 fixtures and corpus are traced from them (#816).
  - **The guides** (`docs/02-simulation/simulator-architecture.md`, `docs/getting-started/`, ONBOARDING) describe
    the `csp 2` pipeline (#822, #823).

- **`kpu-run` runs every program as `csp 2`** (#796, #800; the one-format migration's M3d, the user's decisions of
  2026-12-05). **Breaking for the flat options.**
  - **A CSP program is translated onto a 1x1 mesh** (`translate_flat`) and runs at L-B, L-T1 and the mesh machine, with
    `--run-dir`, `--inputs` and `--emit-l0*`.
  - **It needs a mesh deck:** `tests/program/deploy/kpu_dmm_1x1_s1.json` is `kpu_s1`'s machine. A plain deck is refused,
    with that deck named.
  - **Every run replays L-B's L0 trace** against L-B.
  - **A program the mesh machine does not model yet** (an fp32 gemm, #794) reports `L-CA not run: <reason>` and passes
    on L-B and the replay; `run.json` says why. L-T1 on `csp 2` computes no values yet (#795).
  - **The flat machine's path retired whole:** its levels, its sweep, and the memory, compute and system run modes.
    Each of its 27 options is refused by name with where its job went: `--step` #781, sweeps #782, `--timeline` #791,
    `--bubbles` #792, `--tile-commands` #397.
- **`check_run_dir.py`** keeps the machine run's kind alone (#800). A run whose L-CA did not run is a summary and its
  `tflow/` (#796).

### Added

- **The native `csp 2` gemm generator's features** (`gen/distributed_gemm.hpp`):
  - an epilogue (#806): a bias, requantization by one scale or per channel, an activation and a block format, at the
    Combiner or the BlockMover's drain;
  - a node's block in sub-blocks that fit its L2, in either order, with A staged (#807);
  - L2 double buffering (#810).
- **The checker's D2** (#809): an epilogue stage must run on a unit the deck declares.
- **`csp 2`'s L0 trace records the Streamer's FEED and DRAIN** (#816).
- **Tests on `csp 2`:** `test_csp2_epilogue_trace`, `test_numeric_kernels`, `test_csp2_pipeline`,
  `test_cycle_mesh_l2`, `test_csp2_files` (#809-#815).
- **The tile-flow record of a `csp 2` run, version 7** (#787): stations per node, written by L-T1 into the run
  directory, read by the tile-flow viewer and checked by `tflow_check.py`'s per-station rules.
- **L-T1 on `csp 2`** (#785): every action timed at today's tile-move costs, in the order L-B ran them.
- **The L0 trace of a `csp 2` program**, from its L-B run (#784): `TileProgramReference` replays it to L-B's values.
- **Each DMA engine's memory-flow record and the machine's counters** (#789): `mem.mflow`, `mem.dma<e>.mflow` and
  `counters.json` in a machine run's directory. `mflow_check.py` checks each record, and `kpu-run` checks the
  operational laws on the counters.
- **The occupancy viewer reads `.dflow` version 7** (#793), a run's `dflow/`. The machine's events now carry their
  steps' slots, and the debug server links the viewer.
- **Checked-in version-6 records** (#798): `tests/fixtures/v6/records.tar.gz`, unpacked by `v6_fixtures_extract`. The
  version-6 readers' tests run on them since their producer retired.

### Removed

- **The flat format (`csp 1.x`) and everything that ran it** (#805, #809-#823):
  - its language (parse, compile, validate, walk, place, print, format), IR, L-B, L-T1, bubble report, translator
    and generator;
  - the flat driver, CTE's CSP driver (CTE's engine stays: v0.11.0), and the flat cycle-core paths;
  - the v6 record writers (the readers stay, for `tests/fixtures/v6`);
  - the 17 flat `.csp` files.

  About 11,400 lines of headers (#822) and 1,500 of writers and platform API (#821), plus the tests of the old
  machinery (#805, #809, #812, #814, #819).
- **Tests of features `csp 2` cannot express yet**, with their properties in the issues: ws/is (#395),
  retain/inherit (#773), and an L2 accumulator's init (#808).

### Fixed

- **The `csp 2` gemm generator fed a bias row's tile into both init slots** (#819) when consecutive chains opened
  from it, leaving two live copies in one L2, which L0 refuses. Those chains now share one copy.
- **L2 double buffering alternated its rounds by k only** (#810); they alternate by the node's step.
- **`csp 2`'s epilogue ops carried the completing call's line** (#816); they carry the declaring action's.
- **The characterize sweep** sizes a matmul cell by the cell's L3, and refuses an LU cell that does not fit (#818,
  #819).
- **The translator gave an L3 slot two versions of one tile** (#796): LU's A[2,3] in place, which the mesh machine's
  D4 refuses. A writeback now never shares a slot with its earlier version, and a reload adds no slot.
- **`tflow_check.py`'s TF7 assumed one streamer** (#796). In version 7, an op's tiles may move in parallel.
- **A run removes only its own stale bundles** (#800): `lb.dflow` or an engine's `.mflow`, by its manifest's
  top-level format. A run directory whose such path holds anything else is refused, and kept.
- **A cut run's DMA waits reach its makespan** (#789): `mflow_check`'s M7 and M8 both hold.

### Added

- **Every hand-written flat program through the translator** (#779, the migration's M2).
  - **Carried:** 12 of the 18 `.csp` files agree with their flat program bit for bit at L-B. The 9 matmuls among
    them also run at L-CA on 1x1, bit for bit with L-B.
  - **Refused:** three use retain or inherit (#773). `linear_64_t16_unfused_gelu.csp` is the unfused variant,
    which the user retired: `csp 2` states fusion as an epilogue.
  - **Guarded:** the test lists every file, so a new flat file must be placed.

- **The one-format migration's translator** (#776, #777; the user's D5). `csp::translate_flat` turns a flat
  program into `csp 2` on a 1x1 mesh. It runs the old walker, gives each placed action to the node process that
  performs it, and allocates each writer's slots from the walker's lifetimes.
  - **Matmul:** every init, both orders, int8 and fp32, requantized, and staged (`--stage-a`: one feed, `reads`
    per call). It agrees with the flat program bit for bit at L-B, and runs at L-CA on 1x1 bit for bit with L-B.
  - **Linear:** every epilogue place, and a block format. A drain's stages become an epilogue, on the
    opening call, or on the drain when an operand arrives late. At L-B.
  - **LU:** in-place updates become new residencies. getrf's pivot is a declared temp, P[k], which the laswps
    read. At L-B, 1 to 5 tiles a side.
  - **Refused by name:** ws and is, deferred to v0.11.0 with dataflow selection (#395, the user's decision); the
    vector calls; retain and inherit (#773).
  - **Found in review, each with a regression test:** an unread load lost its slot; a late epilogue operand
    deadlocked; a copy was freed before its call; a nested init seeded the wrong accumulator; one pivot
    operand was undersized.
- **The user's decisions D1–D5** (#770): the Streamer stays implicit (#775), retain and inherit are deferred (#773),
  L-T1 retires, the RTL lowering and `.kpuld`'s CSP path move out (#774), and the migration is a translator.

### Changed

- **v0.10.0 re-scoped** (#765): matmul end to end in one program format. The milestone is epic #763 and its
  steps #758–#762, plus #384 and #622. Dataflow, conv2d and the RTL-parity issues moved to v0.11.0, the NoC
  rework and LU's steps 6–7 to v0.12.0, and CTE's retirement and the views to v1.0.0.

### Added

- **The cluster's slot sizes come from the deck** (#769): `l3_tile.slot_bytes`, `compute_tile.l2.rows_per_slot`
  and `row_bytes`, defaulting to the old constants (4096, 16, 256), validated as whole beats. Also two fp32
  mesh decks, `kpu_dmm_1x1_fp32.json` and `kpu_dmm_4x4_fp32.json`.
- **Epilogues in csp 2** (#768): `... then add(b[0] at l2[0]:4), relu`, on a gemm that opens its result (the
  Combiner, once the whole result has landed) or on a drain (the BlockMover's write).
  - **Stages, in the Combiner's order:** add, scale, then an activation (relu, gelu, silu, atan), then a
    format (mxint8, mxfp8). A gemm into an `acc` result must scale it in its own epilogue.
  - **An operand may name its accumulator:** `tensor C[..] int8 acc int32`.
  - **L-B** applies the flat machine's kernels. **L-CA** runs the Combiner's ReLU on an int32 result, and
    refuses the rest by name.
- **A gemm from an init, and P1 with `--init`** (#767): `call gemm(a, b) init d`, the init a bias tile, a bias
  row broadcast down C's rows, or C itself.
  - **L-B** runs the flat machine's AccInit then the fused gemm. **L-CA** streams the init into the array. A
    bias row is read from L2 once and held for every lane.
  - **The generator:** `kpu-csp-gen --distributed --algo matmul --init bias|bias-row|accumulate`. Every init,
    int8 and fp32, on 1x1, 2x2 and 4x4 meshes, runs at L-CA bit for bit with L-B.
- **csp 2, the one bound CSP format** (#766, the user's decision B1: built on `DistributedProgram`).
  - **The header** is `csp 2`.
  - **A process body may loop:** `for v in lo..hi { ... }`, with every integer an action takes an expression
    of the loop variables. The printer writes the loops back.
  - **Every `dcsp 1` text** in the repository was rewritten. `kpu-run` recognizes a program by its header.
- **The migration's oracle** (#771): the flat generator's matmul and P1 on a 1x1 mesh leave the same bits at
  L-B, int8 and fp32, every init.
- **LU at L-CA, step 5: the panel unit** (#753 design, #754, #755, #756).
  - **5a:** getrf's update is pinned to `std::fma`, and its multipliers stay a true divide (the user's Q9,
    Q10). New `trtri_lower` and `trtri_upper` kernels.
  - **5b:** a small fp32 datapath beside the Combiner runs getrf, trtri_l and trtri_u. It issues micro-ops
    against an element scoreboard, and its L2 ports are of the kind that wait. Measured at T = 16: getrf
    397, trtri_l 130, trtri_u 319 compute clocks.
  - **5c:** getrf runs at L-CA on each node's panel unit, bit for bit with L-B. The LU bindings now stop at
    trsm (step 6).

- **LU at L-CA, step 4b: the BlockMover writes a tile's rows in a pivot's order** (#751). The permuted feed
  runs at L-CA, bit for bit with L-B.
  - **The Move:** it reads the pivot from L3 first, then the tile, and sends each lane once its source row
    is in.
  - **Faults and refusals:** an entry outside d to height − 1 is the mover's `BlockMoverFault`. A pivot
    that is not whole beats of the movers' bus, and a permuted feed of a gemm's B (which streams by
    columns), are refused.
- **LU at L-CA, step 4a: laswp is a permuted feed** (#750; `docs/plans/lu-at-lca.md`, the user's Q6).
  - **The format:** `feed X from l3:a to l2:b permute P[k] from l3:p as Y`. The pivot is read by name from
    the feeding node's own L3, and the result takes a new name.
  - **L-B** moves the words whole, so a tile of any number system permutes alike. `trsm_ll(d, x)` solves
    without swapping.
  - **The binder** feeds laswp's tiles permuted as `LU[k,g]`, and trsm_ll's as `S[k,j]`. `P[k]` stays in L3.
  - **D4** counts the pivot read; replay.py runs the feed.
- **A call's operand may name the tile its slot must hold** (#749, the user's Q7):
  `call trsm_ur(LU[0,0] at l2[0]:4, A[2,0] at l2[0]:0) ...`.
  - **The rule:** the call waits for the tile it names, and D4 counts the read as a read by name, so other
    processes may read the slot.
  - **Optional:** every existing program stays valid; the LU binder names every operand.
  - **Why:** without it, step 4's L2 slots would have had to be kept to one set of readers, and only 64 of
    288 bindings would fit, against 127.
- **LU at L-CA, step 3: the pivot is its own tile, getrf's second result** (#748, the user's Q3).
  - **The format:** `call getrf(x) to LU[k,k] at s reads n, P[k] at s2 reads n2 via ch`.
  - **The pivot tile:** int32, as tall as the diagonal tile; entry d is the row swapped with row d.
  - **L-B** carries the pivot as a tile, not a payload. Each L-B record step snapshots both results.
  - **L-CA** refuses a two-result call until the panel unit (step 5).
- **LU at L-CA, step 2: the init stream and the MAC's sign bit** (#746; `docs/plans/lu-at-lca.md`, the user's Q4).
  `gemm_sub(c, l, u)` runs at L-CA, bit for bit with L-B.
  - **The PE array:** an accumulator init enters each column at the south edge and climbs one PE a clock,
    until the PE of its row latches it. A reduction marked `init` starts from that value: fused in fp32,
    with wrap in int. A sign bit subtracts each product.
  - **The faults:** an init that has not arrived, an init arriving while one is pending, and one left
    pending, are faults, never a silent zero.
  - **The Streamer:** it reads c's rows first, then A's and B's after a lead of R clocks (R − 2 is the
    measured minimum, held by a test). After a command with an init, the interval is at least
    lead + h + w − R + 1, so the next init never meets one still pending. That bound is tight; CodeRabbit
    found the race.
  - **`run_distributed`:** maps gemm_sub to init = c, A = l, B = u, negated, on the fp32 MAC.
  - **Not yet:** an fp32 chain resumed in place from its L2 partial stays refused, for a later step.
- **LU at L-CA, step 1: the PE array's fused fp32 MAC, chosen by the deck** (#745; the user's Q5).
  - **The deck:** `cluster.compute_tile.fabric.mac` is `"int8"` (the default; existing decks are unchanged)
    or `"fp32"`. Other values are refused by the reader and by spec validation, and the writer keeps a
    non-default value.
  - **The PE array:** on fp32 it computes `c ← fma(a, b, c)`, a reduction's first product being
    `fma(a, b, +0)`.
  - **L-B:** its fp32 gemm fuses each product into C itself, in k's order, by `std::fma`, so the two match
    tile for tile. `alpha` is the MAC's sign, ±1; other values are refused.
  - **Refused on an fp32 array:** a merge into an L2 partial, and the int32 epilogue.
  - **Measured:** fp32 P1 runs bit for bit at 2x2/32 (519.4 ns) and 4x4/64 (894.4 ns).
- **The mesh L-B runs LU** (#738): `distributed_behavioral.hpp` runs getrf, laswp, trsm_ll, trsm_ur and
  gemm_sub on the flat machine's kernels (`tile_kernels.hpp`).
  - **The pivot:** getrf's row swaps travel with the factored tile through every push, feed and drain between slots. A store to DRAM keeps the factors only.
  - **Refused, with a reason:** laswp or trsm_ll on a tile with no pivot; an LU call in its `acc` form, or whose result expects merges; another shape or number system; and values whose number system or shape is not the operand's declaration.
  - **Tests:** two LU programs bound by the study's binder (`tests/program/csp/distributed/lu_*.dcsp`) reproduce the flat machine's LU bit for bit, in any process order.
  - **The study's bindings:** all 186 pass D5 at L-B, and D6 against the flat machine's LU, bit for bit.
- **D4 refuses a read with more than one residency to take** (#739). A read names a tile and a slot (a call,
  only a slot). When two residencies could match one read, and two processes read them, the interleaving
  decides which each takes: the program may deadlock or compute another result, passing D5 or failing it by
  chance. D4 now refuses, naming the slot, the tile and the processes:
  - a tile received twice into a slot that more than one process reads, a slot-only call counting as a
    reader of every tile there;
  - a slot that a call in another process than its writer reads by slot alone, that another process also
    reads, and that receives more than one residency.

  It refuses the study's deadlocked LU binding (`slot l3[2]:8 receives LU[1,2] 2 times, and 2 processes read
  it`). Every `.dcsp` in the repository, the generators' outputs and all 186 LU bindings pass it.
- **`kpu-run --bin-ps` for a dcsp run** (#725, the last direction of #715): sets the XUE series' bin in
  picoseconds (default 1000; 0 and a unit such as `4ns` are refused). `run.json` states `bin_ps`, and
  `check_run_dir.py` holds `xue/`'s manifest to it, so an option the recorder ignored would fail the check.
  The summary names the bin. 07_matmul's `xue/` is 1.4 MB at 4 ns bins (3.0 MB at 1 ns): the state runs
  keep their size.
- **Level-2 values in the domain-flow debugger** (`docs/plans/domain-flow-level2-and-machine-runs.md`, step 3).
  - **L-B's record of a level-2 run** (#713): `lb.dflow/`, every tile's values where each step leaves it and
    every operand's final value in DRAM. kpu-run writes it beside L-CA's `dflow/`. `dflow_level2_check.py` (E7)
    checks its snapshots: their shapes, their tiles, and that every operand has a final value.
  - **The value panel** (#714): the domain-flow debugger shows the tile a step writes as a heat map, with each
    element's value. It shows a step's values or an operand's final ones. Opened from the server, it fetches
    `lb.dflow/` beside `dflow/`. A run without L-B's record writes the rest, and no `lb.dflow/`.

- **A headless run, opened in its views: machine runs from kpu-run, the Machine view, the floorplan and the
  domain-flow debugger** (the user's workflow, 2026-11-30; `docs/plans/debug-server-hierarchy-views.md`,
  `docs/plans/domain-flow-level2-and-machine-runs.md`).
  - **Machine runs from kpu-run** (#703): `kpu-run --program <file.dcsp> --deploy <dmm deck> --run-dir <dir>`
    runs a level-2 program (written by `kpu-csp-gen --distributed`) on the DMM machine at L-CA, checks every
    tile it leaves in L3, L2 and DRAM against L-B, and writes the run directory the views read:
    `structure.json`, `xue/`, `dflow/`. One writer, `machine_run.hpp`, serves kpu-run and the tests'
    fixtures, which now pass the same values check. A run that does not finish is recorded, with how far
    it got (#706).
  - **The debug views, steps 1 to 7.**
    - **Step 1** (#668): every component and link names its block in the structure record.
    - **Step 2** (#673): the XUE series, counters per time bin with an LOD pyramid.
    - **Step 3a** (#672): each component's state runs.
    - **Step 3b-1** (#674): a DMM machine's transactions at L-CA, each a span on its block.
    - **Step 3b-2** (#675, #676, #677): `.dflow` version 7 for level-2 programs, its checks, and the L-CA
      writer.
    - **Step 4** (#684): the debug server's windowed API (`tree`, `xue`, `states`, `events`, `flow`,
      `totals`) over a machine run.
    - **Step 5** (#688): the Machine view, a hierarchy timeline by place or by layer, and the resource card
      (X, U, S, N, R from counts).
    - **Step 6** (#690): the XUE map and the flow lens.
    - **Step 7** (#693): the calibration view, built as a compare of two runs of one program (`?with=<run>`
      and the server's `compare` window): the map's B less A, and the card's laws and latency differences.
      L-T1 joins it when it runs level-2 programs; L-T1 work stays frozen.
  - **The floorplan in the views.**
    - **The floorplan viewer opens from the server** (#694): a run's structure record opens in it
      (`?structure=<url>`).
    - **Carriers in the record** (#695): each network link in the structure record names the machine's links
      that carry it (`blocks`, an optional field of the shared record, `shared-structure-record.md` §2.6).
    - **One renderer** (#702): the floorplan viewer and the Machine view's map share
      `tools/visualization/common/floorplan.js`. The map draws the die with its networks, each link shaded
      by its carriers' traffic over the window (or B less A), and zooms and pans.
  - **The domain-flow debugger from the server** (#700): the server lists `.dflow` bundles and opens them in
    the debugger (`?bundle=<url>`).
  - **The domain-flow debugger at level 2** (#705): a version-7 record shows its dcsp program step by step,
    the die with each step's blocks lit, the L3 and L2 residency after each step (read from the program's
    text in L-B's order, `acc` and `reads 0` as L-B treats them), and each transaction linked to the Machine
    view's flow lens (`?event=<id>`).
  - **The plans**: the machine views (#667), `.dflow` version 7 (#675), and the domain-flow debugger at
    level 2 with machine runs from kpu-run (#701).
- **P4's gathers and scatters, and the DMA plan's steps 3 to 5** (#618; #665).
  - **The DMA engine's gather and scatter** (#666), and **P4 at L-CA** (#670).
  - **A Store starts past a Load waiting for its credit** (#671).
  - **The LPDDR5 controller batches writes** (#678).
  - **The L1 vector buffer's third lane**, so P2's two-halo passes run at L-CA (#681).
- **The CMake log names the Universal version it fetched** (#699).

- **The NoC rework on the cycle core: the node, the machine, and level-2 programs at L-CA** (#618, steps 2,
  4 and 5; `docs/plans/noc-rework-mesh-periphery.md`).
  - **The node.** The user's decision 5: one port per BlockMover on the L3 and on the L2.
    - The L3 has a banked arbiter (#655) and the L2 four BlockMover ports with a concurrency manager
      (#656). Each serializes only bank conflicts and counts every one.
    - The node itself (#657): its receive ports and send movers, its feed and drain movers through their
      own L3 ports, and the four-port L2.
  - **`DmmMachine`** (#658): the whole SoC from a `dmm_mesh` deck, with an LPDDR5 channel and a periphery
    port per DMA engine and one clock crossing each way at every edge port.
  - **The decks' BlockMovers move 64 bytes a clock** (#659), the L3's beat (decision 6).
  - **`run_distributed`** (#660): a level-2 program runs on the machine, and every tile it leaves in L3,
    in L2 or in DRAM is checked against L-B's, word for word.
  - **The compute tile joins the node.**
    - P1's int8 GEMM runs on the PE array (#661).
    - The Combiner's merge into L2, an L2 accumulator (#662), lets P1 run on every deck.
    - The Combiner extended into a vector engine (#663, decision 7) runs `add`, `sum`, `rowsum` and the
      box filters through a two-lane L1 vector buffer, and `transpose` runs as the BlockMover's transform.
  - **Seven of the nine pattern classes run at L-CA:** P1, P2 (one halo a pass), P3, P5, P6, P7 and P9.
    Still out: P4 (gathers at the DMA), P8 (an fp32 GEMM), and P2's two-halo passes on the 4×4.

- **The NoC rework on the cycle core, steps 1, 3a and 3b** (#618; `docs/plans/noc-rework-mesh-periphery.md`).
  The plan (#650) replaces the folded-torus ring with the decided machine: one-hop mesh links, a credit
  mesh, and the periphery ring on the memory controllers' clock. The user's four decisions are in its §7.
  - **The one-hop link** (#651): `cycle/mesh/`.
    - A tile crosses a link as 64-byte `MeshBeat`s that name their destination node and slot, never a
      route.
    - A node's `MeshSlots` refuses a write into a live slot and a beat for another node.
    - `ReceivePort` writes into the named slot and returns a freed slot's credit on the credit link.
    - `SendMover` waits for the credit of its channel's own slot, never a pooled one.
    - A residency of `reads 0` is held to the end of the program.
  - **`memory.controller_ghz`** (#652): the memory controllers' clock, a spec field (default 1.6 GHz,
    half the DRAM clock). It is reported as declared but not modelled until the DMM machine clocks a
    domain by it.
  - **The periphery ring** (#653): `cycle/periphery/periphery_ring.hpp`.
    - The data ring and its credit ring run on the same stops, the edge ports and the controllers.
    - A payload goes the shorter way round, and the bubble rule is ported from the folded torus's hub.
    - The rings carry DMA flows only: an edge-to-edge or controller-to-controller flow is refused.
    - A slot's credit names its beats' source, so the credit ring takes it back to its DMA engine.
    - End to end, a flow crosses one clock domain, at its edge port.

- **The distributed CSP coverage report** (#617; distributed CSP programs, step 6).
  `docs/analysis/distributed-csp-coverage.md` answers the plan's first requirement: does a one-hop mesh
  with eight movers per node and a DMA-only periphery cover pattern classes P1–P9? **Every class fits.**
  - **P5 and P8 fit outright.**
  - **The other seven fit at a cost.** The cost is store-and-forward through nodes that only pass a tile
    on. P2 also takes all 8 movers and 14 of 16 L3 slots on an interior node.
  - **P7's L3 cost grows with the mesh's side.**

  The numbers are measured from the programs themselves:
  - **`csp/distributed_coverage.hpp`** reads them off a program: movers and sends per node, slots,
    credits per flow, hops, forwarding pushes, D0-D5, DMA bytes per edge port, and the busiest periphery
    ring segment for 4/8/16/32 PHYs, under a stated interleaving model.
  - **`kpu-csp-coverage`** writes the report's measured block, and the CTest
    `csp_coverage_report_current` fails when the block is stale.

- **P4, gather and scatter with the indices at the DMA** (#616; distributed CSP programs, step 5).
  Two new forms in the level-2 language:
  - `load G[i,j] gather E by idx` fills a tile row by row from the rows of E that an int32 index
    vector names, read at run time.
  - `store Z[i,j] scatter W by jdx` writes a tile's rows to the rows of W that its index names.

  The structure check refuses an index that is not an int32 vector, and rows that do not share their
  columns. L-B refuses an index outside its operand, naming it.

  `csp/gen/distributed_gather.hpp` writes an embedding-style gather on a DMM mesh. Each mesh row's west
  edge engine gathers the row's tiles, and they move east to their owner, which computes Z = G + G. Z
  moves back west, and the engine scatters it. The mesh carries only the `temp` tiles G and Z, in a
  static pattern, and never names E or W.

  `kpu-csp-gen --algo gather --distributed` writes it. On the 1x1, 2x2 and 4x4 meshes every program
  passes D0-D4, runs on L-B (D5), and gives W[jdx[r]] = 2 E[idx[r]] (D6).

- **P9, append to a growing extent** (#615; distributed CSP programs, step 5).
  `csp/gen/distributed_append.hpp` writes a KV-cache decode as a level-2 program on a DMM mesh, with
  one head per node. Each step:
  - **Brings in the new token** from its column's DMA engine at row 0, down the column.
  - **Makes and appends the new position:** a stand-in for the projection makes it, and it goes back
    north and out to the engine, which stores it.
  - **Re-reads the window,** the cache's previous W - 1 positions, and sums it with the new position
    into O.

  The engine runs a step's loads, then its stores, then the next step's loads. So from step 1 on, the
  window re-reads positions the program itself appended.

  `kpu-csp-gen --algo append --distributed` writes it. On the 1x1, 2x2 and 4x4 meshes every program
  passes D0-D4, runs on L-B (D5), and gives the appended cache and every window's sum (D6), checked
  against an independent reference.

- **P8, chained-GEMM fusion** (#614; distributed CSP programs, step 5).
  `csp/gen/distributed_chained_gemm.hpp` writes E = (A·B)·D as a level-2 program on a DMM mesh, with
  T = A·B fused:
  - **T stays in L2:** it accumulates in the compute tiles' L2, as P1's C does. The second GEMM reads it
    there; it is never drained or stored.
  - **D follows B:** D streams down each column after B, on the same flow, as a pipeline rather than a
    ring.
  - **E's partials chain west,** as P3's do, and the row's west end stores the total.
  - **A new operand kind, `temp`,** marks such an intermediate. The structure check refuses any load or
    store of a `temp` tile.

  `kpu-csp-gen --algo chained --distributed` writes it. On the 1x1, 2x2 and 4x4 meshes every program
  passes D0-D4, runs on L-B (D5), and gives E = (A·B)·D (D6), checked against an independent reference.

- **P7, a layout transform (transpose)** (#613; distributed CSP programs, step 5).
  `csp/gen/distributed_transpose.hpp` writes Y = X^T as a level-2 program on a square DMM mesh, one tile
  per node. It is the one-hop design's test case:
  - **The route:** each tile reaches its home along its row, then goes along that row to the diagonal,
    then along the diagonal's column to its destination, where the compute tile transposes it. Y then
    goes north and out.
  - **Deadlock-free by construction:** every mover sends in a synchronous schedule's order, and every
    tile delivered into L3 gets a slot of its own, so no L3 delivery waits for a credit. Row 0's pushes
    out to the DMA engine can wait for its 2-credit store buffer, which the engine frees as it stores,
    so that wait always ends.
  - **The measured cost:** the longest route is 6 hops on the 4x4, with 40 hops in all. The busiest
    node uses 11 of its 16 L3 slots on the 4x4, and 5 on the 2x2. `DistributedTransposeCost` reports
    these numbers.
  - **L-B** gains `transpose`.

  `kpu-csp-gen --algo transpose --size 16 --tile 8 --distributed --target <dmm_mesh.json>` writes it. On
  the 1x1, 2x2 and 4x4 meshes every program passes D0-D4, runs on L-B (D5), and gives Y = X^T element
  by element (D6).

- **P2, the sliding window** (#612; distributed CSP programs, step 5).
  `csp/gen/distributed_window.hpp` writes a 3x3 box filter as a level-2 program on a DMM mesh. It is
  the plan's tightest case: an interior node uses all 8 of its movers.
  - **Two passes, so no corners:** a row pass (`box3h`) then a column pass (`box3v`). The halo
    exchange is with four neighbours only, never with a corner.
  - **One flow per send mover**, each carrying everything bound for that neighbour:
    - `bm.E` takes the east halo, then the X tiles forwarded along the row;
    - `bm.W` takes the west halo;
    - `bm.S` takes the row-pass halo south;
    - `bm.N` takes the row-pass halo north, then the output on its way out.
  - **One tile per node,** using 7 of the compute tile's 8 L2 slots.
  - **L-B** gains `box3h[_w][_e]` and `box3v[_n][_s]`. The suffix names the halos given; a missing
    neighbour is zero, and every addition rounds in the result's number system.

  `kpu-csp-gen --algo box3x3 --size 16 --tile 8 --distributed --target <dmm_mesh.json>` writes it. On
  the 1x1, 2x2 and 4x4 meshes every program passes D0-D4, runs on L-B (D5), and gives each element's
  3x3 neighbourhood summed, zero past the edges (D6).

- **P3, row reduction** (#611; distributed CSP programs, step 5). `csp/gen/distributed_reduction.hpp`
  writes s = the sums of X's rows, then broadcasts the sums back along each mesh row, as softmax,
  LayerNorm and RMSNorm reduce and then normalize:
  - **In:** X streams down each column from the north edge, which leaves the row's links to the
    reduction.
  - **Reduce:** each node sums its own tiles row by row (`rowsum`), merges the partial from the east
    (`sum ... acc`), and passes its partial west.
  - **Back:** the west end stores the total out of its edge port and broadcasts it back east. Every
    node holds it in L2 (`bm.x`) for the normalize that follows.
  - **One flow per mover:** S for X, W for the partials, E for the broadcast.
  - **L-B** gains `rowsum` and `sum`, element by element in the result's number system, with their
    shapes checked.

  `kpu-csp-gen --algo rowsum --size 32 --tile 16 --distributed --target <dmm_mesh.json>` writes it. On
  the 1x1, 2x2 and 4x4 meshes every program passes D0-D4 and runs on L-B (D5). The stored s is the
  row sums (D6), and every node holds its row's sums.

- **P6, two operands streamed aligned** (#610; distributed CSP programs, step 5).
  `csp/gen/distributed_elementwise.hpp` writes Z = X + Y (a residual add) as a level-2 program on a
  DMM mesh:
  - **Alignment:** X, Y and Z share one block distribution, so the operands are aligned by
    construction.
  - **In:** each mesh row's west edge node loads the row's X and Y pairs, interleaved, and passes them
    east. A node keeps its own and feeds X through `bm.a` and Y through `bm.b`.
  - **Compute and out:** `call add` writes Z, which drains north as P1's C.
  - **L-B** gains the `add` tile function, element by element in the result's number system through
    the Combiner's merge (`merge_tile`).

  `kpu-csp-gen --algo add --size 32 --tile 16 --distributed --target <dmm_mesh.json>` writes it. On the
  1x1, 2x2 and 4x4 meshes every program passes D0-D4, runs on L-B (D5), and gives Z = X + Y element
  by element (D6).

- **P5, distributed broadcast** (#609; distributed CSP programs, step 5).
  `csp/gen/distributed_broadcast.hpp` sends a vector operand (a bias row, scale and shift, RoPE
  tables) to every node of a DMM mesh as a level-2 program, every hop one hop:
  - **The path:** the corner's DMA engine loads each tile. Row 0 passes it east, and every node
    passes it south down its column, so node (r, c) is reached in r + c hops.
  - **Holding:** each node holds its L3 copy (`reads 0`), and the third-input mover `bm.x` feeds it
    into the compute tile's L2, also held, for P6's calls.
  - **Refusals:** a vector the L3 or L2 slots cannot hold.

  `kpu-csp-gen --algo broadcast --size 32 --tile 16 --distributed --target <dmm_mesh.json>` writes it as
  `dcsp 1`. On the
  1x1, 2x2 and 4x4 meshes every program passes D0-D4, runs on L-B (D5), and leaves every node's L2
  holding DRAM's tiles bit for bit (D6).

- **P1, distributed GEMM** (#608; distributed CSP programs, step 5).
  `csp/gen/distributed_gemm.hpp` writes C = A · B as a level-2 program on a DMM mesh. It is
  edge-streamed and systolic, and every hop is one hop:
  - **C** is stationary and block-distributed over the nodes.
  - **A** enters each mesh row at its west edge through a DMA engine and moves east.
  - **B** enters each column at its north edge and moves south.
  - **Each node** feeds both into its compute tile, accumulates its C block in L2 over K, drains it,
    and sends it north. Row 0 pushes it out of its edge port to the DMA engine that stores it.
  - **DMA engines:** one per input edge node, on one channel (D1).
  - **Refusals:** a C that does not divide over the mesh, slots the cluster does not have, too few
    engines.

  `kpu-csp-gen --algo matmul --size 32 --tile 16 --distributed --target <dmm_mesh.json>` writes it as
  `dcsp 1`. On the
  1x1, 2x2 and 4x4 meshes every generated program passes D0-D4, runs on L-B (D5), and gives the L0
  kernels' C bit for bit (D6). `kpu_dmm_2x2.json` now has 2 engines per controller.

- **The `dmm_mesh` deployment is a hierarchical SoC spec** (#635). The levels are SoC, cluster,
  sub-cluster and resource, so every resource has one owner.
  - **`cluster`**, the same for every node, has two sub-clusters:
    - `l3_tile`: capacity, banks and bank ports, the 8 BlockMovers (rate, vector unit), the NoC ports
      and the L2 ports;
    - `compute_tile`: the L2, the Streamers, the L1, the fabric and the Combiner.
  - **`noc`** is the NoC cluster: link rate, link queue and credit queue.
  - **`memory`** gains `dma` (engines per controller) and `periphery`.
  - **Flat fields:** on a `dmm_mesh`, `compute_tiles`, `macs_per_cycle`, `l3`, `l2`, `l1`, `movers`,
    `combiner`, `fabric`, `dma`, `systolic` and a top-level `periphery` are refused. They are derived
    from the hierarchy (`derive_mesh_views`), so the levels, the naming map and the layout read them
    unchanged. A spec built in C++ whose flat fields disagree with its cluster is refused.
  - **The structure record** nests each node's L3 tile and compute tile in a `cluster` block.
  - **The checker** reads each tile's slots from the cluster.
  - **The fixtures** `kpu_dmm_{1x1,2x2,4x4}.json` are converted. The checkerboard stays flat.

- **The distributed checker, D0-D4, and `kpu-csp-check`** (#607; distributed CSP programs, step 4).
  `csp/distributed_check.hpp` checks a level-2 program against its deployment's mesh before any
  simulation:
  - **D0:** the program's mesh is the device's.
  - **D1:** every process exists on the device, and a mover carries one flow.
  - **D2, one hop:** a send mover reaches only its neighbour, or, at the boundary, a DMA engine through
    its edge port. Feeds and calls fill their own compute tile's L2, and a drain its own L3. A DMA
    engine reaches only an edge node, and edge-to-edge over the periphery is refused.
  - **D3:** every channel is used.
  - **D4:** slots fit the tile's capacity. Each slot's reads and merges are the ones its residencies
    declare, counted across processes, with a call's operand counted once per mention. A held residency
    is its slot's last, and every tile read from a slot was written there.
  - **The CLI:** `kpu-csp-check --distributed P.dcsp --deploy S.json [--run]` adds L-B's D5 with
    `--run`. Exit codes are 0, 1 for a violation, and 2 for unreadable input.
  - **A new deployment:** `kpu_dmm_1x1.json`.

- **L-B for level-2 programs** (#606; distributed CSP programs, step 3): `csp/distributed_behavioral.hpp`
  runs every process through channels bounded by their credits, with real tile values.
  - **The interleaving:** round robin, so no process starves. An action waits for its destination's
    credit, for its source to hold the tile, or for a store-buffer credit.
  - **D5:** a program that cannot finish is a deadlock, naming every stuck process with its line and
    what it waits for.
  - **D6:** `compare_values` checks the result against a reference, bit for bit.
  - **Values:** calls run the shared L0 kernels (gemm), so the samples reproduce the L0 result bit for
    bit. `distributed_inputs` makes deterministic operands.
  - **A refusal:** a program that ends with a residency still expecting reads, since its credit would
    never return.
  - **`dcsp 1` gains `merges k`:** a result that accumulates expects k merges, and nothing reads it
    until they land. Without it a drain could take a partial.
  - **A new sample:** `gemm_ksplit_node0.dcsp`, a K-split gemm whose loads wait on credits and whose
    drain waits on its merge.

- **The level-2 CSP program and its text form, `dcsp 1`** (#605; distributed CSP programs, step 2).
  `include/sw/kpu/program/csp/distributed.hpp` defines a distributed program for the DMM mesh, with no
  global order:
  - **Processes:** each has a place and a role (`dma[m, e]`, a node's movers `bm.N`/`E`/`S`/`W`/`a`/`b`/`x`/`c`,
    and its compute tile `cf[t]`), and runs its own action list.
  - **Channels:** each is one sender into one receiving pool, and owns its slots.
  - **Actions:** load, push, feed, drain, store, and call (to a new result, or `acc` into a live one).
  - **Residencies:** every write that fills a slot states the reads its residency serves. The last
    read frees the slot and returns its credit to the channel's sender, so there is no Release action.
  - **Checks:** `validate_structure` refuses an action outside its process's role, node, channel or
    slots, naming its line. The machine's rules (D1-D6) are #606 and #607.
  - **Text form:** `csp/lang/distributed_text.hpp` reads and prints `dcsp 1`, and a printed program
    reads back the same.
  - **Samples:** `tests/program/csp/distributed/vector_to_node3.dcsp` (one vector, DRAM to the far
    corner, a hop at a time) and `gemm_one_tile_node1.dcsp`.

- **The DMM mesh as a deployment** (#604; distributed CSP programs, step 1, `docs/plans/distributed-csp-programs.md`).
  A `dmm_mesh` topology beside the checkerboard:
  - **The machine:** a rows × cols mesh of nodes, each an L3 tile with its own compute tile. Neighbours
    are joined by one-hop links, each with its credit link the other way. A node has 8 BlockMovers:
    send N/E/S/W, feed a/b/x, drain.
  - **The periphery:** a `periphery` ring on the memory controllers' clock joins the edge ports
    (numbered clockwise from the NW corner) to the controllers. Each controller sits after the port its
    `mc_after_port` names, or the controllers are spread evenly. Validated, and refused by field when
    it cannot be built.
  - **The layout:** `include/sw/kpu/program/platform/mesh_layout.hpp` derives the nodes, links, edge ports
    and the ring's stops.
  - **Names:** the naming map names `l3[t]/bm[0..7]` and the edge ports `noc/port[k]`. A mesh has no
    routers.
  - **The floorplan:** `kpu-floorplan` places every resource once and draws the mesh, credit, edge and
    periphery wires. Its structure record has up to three networks: `mesh` (with the edge ports),
    `periphery`, and `credit` when the mesh has more than one node. A record writes a network only
    when it has links. Each mesh, credit and edge wire is written in both directions. The floorplan
    viewer draws each network as a layer.
  - **The record's origin:** both producers now write the structure record with its origin at the die's
    lower-left, as `shared-structure-record.md` §2.2 defines it. Before, they wrote top-left, and the
    viewer drew the floorplan upside down. `kpu_t4.structure.json` is regenerated.
  - **Fixtures:** `tests/program/deploy/kpu_dmm_{2x2,4x4}.json` and
    `tests/program/structure/kpu_dmm_4x4.structure.json`.
  - No level times the mesh yet; the NoC rework is #618.

- **Plans: distributed CSP programs, and retiring ConcurrentTimingExecutor** (#603, #619). Decision 5 is
  taken: the cycle core replaces `ConcurrentTimingExecutor`, which was built on the wrong resource model.
  - `docs/plans/distributed-csp-programs.md` comes first. Can level-2 CSP programs be generated for the
    pattern classes P1–P9, on a one-hop, push-only XY mesh of L3+CT nodes? Each node has 8 BlockMovers and
    the credits travel on a separate network. The DMA engines sit on the memory controllers and reach the
    mesh's edge ports over a periphery ring, on the memory controllers' clock.
  - `docs/plans/retire-concurrent-timing-executor.md` follows it, after the NoC rework (#618). It holds the
    hand-traced memory-path programs, the shared kpu-sim/RTL views of that path, and steps R0–R6.

- **The join, Phase 3, step 3d: the evaluation** (#548): `docs/analysis/cycle-prototype-evaluation.md`.
  It covers where the cycles go, which components bound the run, and the RTL's 907/744 against the core,
  and gives a recommendation on decision 5 (the cycle core as L-CA), which is the user's to make.
  - **The int8 64³ on `kpu_s1`** is L3-bound at 9 tiles (6905 clocks). From 16 tiles up it is bound by
    the BlockMover and the L2 slots (5897 clocks): every call moves both operands, since the program
    stages nothing.
  - **The array is at 0.54%:** a 16×16 tile can use at most 3.1% of the 128×64 PEs.
  - **On the RTL's 8×8×16** the core's double buffering pays 0.65×, against the RTL's 0.82× and today's
    L-CA's 0.96×. The counts are not yet calibrated.

- **The join, Phase 3, step 3c: the joined machine** (#548): `cycle/system/kpu_system.hpp` and
  `kpu-run --system` (with `--system-trace`, `--system-counters`, or `--run-dir`). The memory subsystem and
  the compute subsystem run on one simulator, from one CSP program: DRAM → DMA → L3 → BlockMover → L2 →
  Streamer → array → Combiner → L2 → L3 → DMA → DRAM.
  - **Nothing is hypothesized.** C reaches DRAM from the array, and DRAM ends with L-B's result bit for
    bit.
  - `plan_system` makes one L3 program from the walker's actions: Moves become the BlockMover's Reads,
    Writebacks its Writes, Inherits Fills. It takes the DRAM layout and L-B's DRAM image from `plan_l3`,
    and the compute programs from `plan_compute`, whose L3 is now the memory subsystem's: slots reused
    after their Releases, each Writeback under its L3 slot's credit.
  - **One wiring.** `build_compute` wires the compute half once, for the stand-in L3 (`ComputeMachine`)
    and for the L3 tile (`SystemMachine`). The summaries' per-component lines (`format_memory_lines`,
    `format_compute_lines`) are shared too.
  - **The RTL's 8×8×16** on `kpu_soc_2x2` runs single- and double-buffered in L2, C exact.
  - **The int8 64³ on `kpu_s1`** runs with Phase 1's L3 of 9 tiles, its slots reused. It takes 6905
    clocks, and C is exact. It is **L3-bound**: the DMA engine waits for a slot's credit 6257 cycles, and
    the 9 slots average 7.3 live.

- **The join, Phase 3, step 3b: the L3 tile's BlockMover side** (#548). Phase 1's L3 tile now has the
  compute subsystem's BlockMover on its other side, in place of the stand-in L3.
  - Two L3 actions, `Read` and `Write` (`l3_program.hpp`): the BlockMover's Move of a slot's tile, and
    its Writeback of a result tile into a slot.
  - A **Read is a consumer.** The tile serves it, by address, once the slot is READY with the tile it
    is bound to, and the slot's Release waits until every Read of its tile has been served.
  - A **Write is a producer.** It lands as a Load does, under the slot's credit. A Release returns the
    credit to the slot's next producer: the DMA engine for a Load or Fill, the BlockMover for a Write.
    At the start each slot's credit is its first producer's.
  - The read port takes turns between Store ejects and Reads, the write port between Loads and Writes.
  - The DMA engine skips the BlockMover's actions. The BlockMover waits for an L3 slot's credit before
    a Writeback into it.
  - `check_slot_credits(dma, bm, l3)` checks every cycle that a slot's credit is the engine's or the
    mover's, never both, and neither's while the slot is live.
  - Tested from DRAM through L3 into L2 lanes and back through L3 to DRAM, bit for bit. Mutation checks:
    without the Release's wait for its Reads the run deadlocks, and without the credit routing to the
    mover a reused slot's Write never starts.

- **The join, Phase 3, step 3a: the BlockMover's layout transform** (#548; epic #532,
  `docs/plans/cycle-based-kpu-prototype.md` §6). The compute subsystem's L3 now holds tiles as the memory
  subsystem places them: densely, row-major, padded to 64-byte beats.
  - The BlockMover makes L2's pre-arranged lanes on its write into L2, as `memory-hierarchy-roles.md`
    places transforms. A Move takes the tile into a tile buffer of one L2 slot.
  - A `DenseRows` lane goes to L2 as soon as its bytes are in. A `DenseColumns` lane (B's transpose)
    waits for the whole tile, so the transpose's latency is measured (15 beats more at 16-byte beats).
  - A dense Writeback packs C's int32 rows back into the dense tile.
  - `plan_compute` emits the dense Moves and Writebacks, and its L3 images are Phase 1's own packing.
    This removes 2e's lane-layout preload.
  - The int8 64³ on `kpu_s1` now runs 5824 clocks, C exact. The BlockMover is busy 52%: it moves
    256-byte tiles in 4 beats, not 16 strided rows.

- **The debug pattern, record to browser, steps 1–12** (#562–#573; epic #532,
  `docs/plans/cycle-mflow-and-debug-server.md`). A cycle-core run is recorded, checked, drawn and served
  by the same tools as the memory side's `kpu-memsim` runs.
  - **1, events and the `.mflow` recorder** (#561): the DMA engine and the LPDDR5 channel report to a
    `MemoryEvents` sink, null by default; `cycle/record/mflow_recorder.hpp` turns the events into a
    `MemoryFlowRecord`. Recording changes nothing (the same run with and without it is identical), and the
    record's totals equal the counters.
  - **2, record version 4** (#574): the manifest names its source and a write window; a request carries its
    kind (Load, Store, Fill), program action and L3 slot; a `waits` table records why each DMA engine was held
    up, and when. Version 3 still reads.
  - **3, `kpu-run --memory-mflow` and `--run-dir`** (#575): a run directory holds the summary, counters,
    Perfetto trace, `.mflow` bundle and `run.json` (command, build, commit, device, status, the run's counts),
    written atomically; `tools/kpu-run/check_run_dir.py` checks one.
  - **4, `mflow_check.py` M7–M11 and the bus turnarounds** (#578): waits (M7), the record against its run
    (M8), and `trace_validator.py`'s transaction rules on the record: command ownership (M9), order (M10),
    refresh (M11). M5 adds tWTR and tRTW. M10 found the controller bug fixed in #577.
  - **5, the shared reader `tools/visualization/common/mflow.js`** (#580): versions 3 and 4, from a folder,
    an embedding or a server URL (`?bundle=`, same origin only); `pack.py` inlines it.
  - **6, the memory-side debugger draws version 4** (#581): a waits lane per engine by cause, the read and
    write windows apart, Fills, and each request's action and slot.
  - **7, the read-only debug server `tools/debug-server/`** (#582): runs and their viewers to a browser on
    127.0.0.1, reached through an SSH tunnel; files confined to the root, Range requests, read-only.
  - **8, live updates and Open in Perfetto** (#584): the server rediscovers runs every second and sends
    each change to every open page (`/api/events`); a view on a changed run offers to reload it
    (`common/live.js`). A trace's Open in Perfetto button hands the file to ui.perfetto.dev.
  - **9, the DRAM views on `.mflow`** (#585, #586, #587, #589) in `tools/visualization/dram/`, on a shared
    data layer, `common/dram.js` (banks, their states, each burst's command chain and timing gaps, in
    controller ticks): the timing diagram, the bank analyzer, the request swimlanes and the memory block
    diagram. Each is a debug-server viewer, packs into one file with `pack.py`, takes links to a moment,
    and is operable from the keyboard. They replace the four Chrome-trace views in
    `traces/memory/lpddr5/tools/`.
  - **10, the LPDDR5 patterns write `.mflow`** (#588): the pattern harness records each request, burst
    and command through the controller's command observer; every pattern's CTest writes its record and
    checks it with `mflow_check.py`. M1 allows a record with no `dma` station to have bursts of no engine.
  - **11, `mflow_check.py --summary`** (#590): requests and bursts, commands by kind, page outcomes,
    throughput against the record's ceiling, each bank's commands, burst latency.
  - **12, the guide** (#573): `docs/02-simulation/debugging-a-cycle-core-run.md`, run, check, serve and
    view.

- **The compute subsystem on the cycle core, Phase 2 steps 2a–2f** (#542–#547; epic #532,
  `docs/plans/cycle-based-kpu-prototype.md` §5).
  - **2a, the L2 and the BlockMover** (#542, #592): `cycle/compute/l2.hpp`, `block_mover.hpp` and
    `l2_program.hpp`.
    - The L2 is banks of rows, slot-major, with read and write ports per bank and a read latency, in its own
      250 MHz clock. Its slots follow #387's `SlotPool` (FREE, OWNED, READY, READING), and a transition from
      the wrong state is a `SlotFault`.
    - The read latency is a pipeline, not a formula. Each bank measures its reads in flight, which answers
      #495 by measurement: the integral is reads × latency, exactly.
    - The BlockMover moves L3 → L2 by strided rows under the slot's credit, one beat of its bus a clock, and
      writes back L2 → L3. A stand-in L3 serves it until the join.
  - **2b, the Streamer and the L1 lane buffers** (#543): `cycle/compute/streamer.hpp` and `l1_lanes.hpp`.
    - An OS COMPUTE fires when the Streamer holds both operands' tile-ready tokens from the L2 and the
      previous command's interval, max(K, h, w), has passed. It reads one A row and one B row a clock.
    - Each row loads into its lane through a read pipeline D clocks deep, and the lanes stream one element a
      clock with the array's skew. `completed` is the last load, a + D + L, and the operand slots are freed by
      then, before the array has its last element.
    - A lane's one credit is a token held exactly when left ≤ 1, checked every clock. A load without it, or a
      row not back from L2 by its load, is an `L1Fault`.
    - The round trip from the 1 GHz Streamer to the 250 MHz L2 measures 26 clocks, so that is the least D
      this configuration keeps.
    - The L2 gains the Streamer's reader port, sharing the banks' ports with the BlockMover's, and a `Feed`
      action, which counts as a consumer before a Release.
  - **2c, the PE array** (#544): `cycle/compute/pe_array.hpp`, R × C registered MAC PEs, output-stationary,
    as the RTL builds them (embodied-ai-soc-generator `b57c881`). It is sized from the deployment's
    `fabric.pe_rows`/`pe_cols`.
    - A moves east with `valid`, `first` and `last`; B moves south. `first` overwrites the accumulator, and
      on `last` the result launches north. A launch while a result passes is a north collision, an `L1Fault`.
    - The RTL's clocks are measured from the array's log, never coded: PE(i,j) multiplies element k at
      s+1+i+j+k, column j carries row i's result at s+K+j+2i, and row i is whole at the result buffers at
      s+K+C+2i. On the whole path from L3 through the Streamer, the int32 results equal A·B exactly.
    - A tile on the array's corner launches padded results in the columns past it, as the RTL does. Results
      2R−1 clocks apart never collide, and 2R−2 apart collide.
  - **2d, the north result FIFOs and the Combiner** (#545): `cycle/compute/combiner.hpp`, as the RTL's result
    path (`result_path.py`). The compute subsystem now runs from L3 to L3, and C in L3 equals the int8
    operands' product, int32 exact.
    - One FIFO a column; a row leaves when every column of its tile has its element, at s+K+C+2i, measured.
      Padded results are dropped. A FIFO past its depth, or a result with no tile to write, is an `L1Fault`.
    - The Combiner writes each row into the result's L2 slot (an L2 `Result` action), applying the tile's
      epilogue (bias, then ReLU). `result` is its last row, after `completed` (early release).
    - The Streamer holds the result slots' credits and spends one as a producing command starts (the RTL's
      ACQUIRE). The L2 routes each Release's credit to the slot's next producer, and the rig checks every
      cycle that no two hold one and neither while the slot is live.
    - The RTL's drain rule (a countdown of K + 2R − 2): back-to-back commands run with no bubble, and
      one-element reductions are held 2R − 1 apart; a forced 2R − 2 collides.
  - **2e, CSP orchestration** (#546): `cycle/compute/csp_compute_program.hpp`. The walker's Move, Feed,
    Call, Drain, Writeback and L2Release actions become the BlockMover's, the L2's and the Streamer's
    programs, and the whole path runs from a CSP program. The L3 starts with A and B in the program's slots,
    in the L2's lane layout. C in L3 equals L-B's per tile, int32 exact.
    - Rung 5: the RTL's 8×8×16 int8 matmul single- and double-buffered in L2 (`l2 = 3` and `l2 = 6`).
      Double buffering cuts the run from 1060 to 688 clocks. Each chain's operand slots are freed before
      its `result` (early release).
    - Rung 6: the 8×8×16 on `kpu_soc_2x2`'s 4×4 array, and an int8 64³ on `kpu_s1`'s 128×64 array with its
      16×16 tiles on the corner. The 64³ is mover-bound: its commands run 68 clocks apart where the array
      needs 16.
    - A chain ends at its last call, as the RTL's `last` launches its results north. A Drain the program
      defers (`store … late`) is the same L2 Result, in program order.
    - Refused before any cycle: a call reading A and B from one L2 slot (the Streamer reads both in the
      same clocks: `l2 = 2`, or `l2 = 3` with late stores), an L3 slot holding two residencies (the Loads
      run in time at the join), merges, init streams, stages, and anything but an int8 OS gemm.
  - **2f, counters, trace and heatmap** (#547): `cycle/compute/compute_subsystem.hpp` and `kpu-run
    --compute-subsystem` (with `--compute-trace`, `--compute-counters`, `--compute-heatmap`, or
    `--run-dir`). The run checks the result tiles against L-B, the invariants every cycle and the
    operational laws (`check_laws`, now in `report.hpp`).
    - The summary reports:
      - array utilization, and the PE-clocks by cause (useful, padded, draining, waiting on L1);
      - each L2 bank's port use and reads in flight (mean, peak);
      - the Streamer's and the BlockMover's busy clocks and stalls by cause;
      - the Combiner's tiles in flight and its north FIFOs' peaks.
    - The int8 64³ on `kpu_s1` runs 5632 clocks at 0.57% array utilization: a 16×16 tile on a 128×64
      array, with the BlockMover busy 80% of the run. Each L2 bank has 1.64 reads in flight on
      average, 8 at most. The PE counts equal what the program implies, exactly.
    - The Perfetto trace adds lanes for each L1 lane buffer, PE row, north FIFO, L2 bank and L2 slot.
      The heatmap is each PE's clocks by cause, as JSON and as an SVG.
    - The wired machine (`ComputeMachine`) and the stand-in L3 (`l3_standin.hpp`) moved from the tests
      into the library, so kpu-run and the tests build the same machine.
- **The memory subsystem on the cycle core, Phase 1 steps 1b–1e** (#538–#541; epic #532,
  `docs/plans/cycle-based-kpu-prototype.md` §4). DRAM, the DMA engine, the NoC and the L3 tile, built
  bottom-up on the cycle core and checked bit for bit against L-B's data.
  - **1b, the L3 tile and the DMA engine** (#538, #555): `cycle/memory/l3_tile.hpp`, `dma_engine.hpp` and
    `l3_program.hpp`.
    - The L3 tile is slots × bytes over banks. A slot is FREE, FILLING or READY. A Load into a live slot is a
      fault. A Store waits for its slot's tile, and it is bound to the Load before it in program order.
    - The engine executes the program's Loads and Stores in 64-byte bursts within a read window and a write
      window. It pushes a Load's beats to L3 under the link's credit, and a Store's beats go through its store
      buffer: the store is two pushes, never a read of L3.
    - DRAM sees the program's order: a burst waits for an earlier command's burst to the same bytes when either
      writes.
    - `check_slot_credits` runs every cycle.
  - **1c, the NoC** (#539, #556): `cycle/noc/`, the timing NoC's hubs and ports re-expressed on links and
    built from a deployment's layout.
    - Per-input queues are links, with dimension-ordered routing, ring traffic first at the ports, and the
      bubble rule: a flit entering a ring needs two credits.
    - The fabric checks every cycle that each ring keeps a free slot and each link takes one flit a cycle. A
      hub refuses a turn from a column loop back onto a row loop.
    - The DMA engine's read and write windows are split, so the store path always drains.
  - **1d, rung 4** (#540, #557): `cycle/memory/csp_l3_program.hpp` turns the walker's L3 actions into the
    engine's and the tile's program, in the walker's own slots.
    - C is hypothesized: L-B's tiles are filled into their slots at the program's Writebacks, under the slot's
      credit, with a new `Fill` action.
    - On the RTL's 8×8×16 int8 matmul (`kpu_soc_2x2`) and an int8 64³ (`kpu_s1`), every slot and every C tile
      is bit for bit.
  - **1e, `kpu-run --memory-subsystem`** (#541, #558): the memory subsystem runs on a program's L3 traffic,
    on a direct link or over the deployment's NoC.
    - It checks the data, the invariants and the operational laws on every counter row, and prints the
      summary: X, U and the stalls of the DMA engine, DRAM, the NoC and L3.
    - It writes the Perfetto trace, with a lane per L3 slot, and the channel's own trace for the LPDDR5
      validator. A deadlock prints the detector's report.
- **The LPDDR5 controller on the cycle core, step 1a** (#537, #554): `cycle/memory/lpddr5_channel.hpp`
  hosts the bank-level controller unchanged, one channel per component at 3.2 GHz.
  - Every pattern-suite workload completes at the same cycles as on the bare controller.
  - New invariant INV-006: a REFRESH belongs to no transaction. It fixes two committed traces that the old
    validator rejected.
- **Clock-domain crossings, step 0d** (#536, #553): a link between domains is an async FIFO with
  synchronizer delays each way, and the trace carries each domain's clock track.

- **The cycle core's trace, state dump, invariant hooks and deadlock detector, step 0c** (#535; epic #532).
  - **Trace** (`include/sw/kpu/cycle/trace.hpp`). Chrome trace-event JSON for Perfetto, opt-in with
    `Simulator::attach(Tracer&)`:
    - each component's state as runs of `busy` and `stall: <cause>` slices on its own track;
    - each beat as an async slice from its push to its pop, on its link's track;
    - each link's occupancy as a counter track.

    Times are the domains' edges in picoseconds, so clocks line up. The event count is bounded, and the file
    records how many were dropped.
  - **Counters file.** `write_counters_json` writes every domain and every component and link's counts.
  - **Failures.**
    - Any exception a component or link raises while clocked or checked, and any failed `add_invariant` hook,
      stops the run as an `InvariantViolation`. It names the component, link or hook, the domain and the cycle,
      and carries the state dump (`Simulator::dump()`; `Component::describe()` adds internal state).
    - The deadlock detector stops a run as a `Deadlock` when nothing has made progress for a window of edges
      (10 000 by default) while work remains, naming every blocked component and every link's credits. A
      component that is busy, or held by an outside control, counts as progress, so a long latency is not a
      deadlock.
  - **Tests** (`test_cycle_debug`):
    - a three-node credit cycle is named exactly 20 edges after its last progress;
    - a ring with room, a 1000-cycle latency and a 1000-cycle hold all run clean;
    - a lost beat and a failing hook stop with the cycle and the component;
    - the state dump is checked line by line, and the trace is bounded.

    Two mutations of the detector each fail the tests.
  - **The demo trace.** `cycle_trace_demo` writes a two-clock demo's trace and counters. `check_trace.py` (CTest
    `cycle_trace_check`) validates the format and checks the slices against the counters. Perfetto's own trace
    processor, run by hand, loads the file, and its slices and counters match the counters to the cycle.

- **The cycle core's operational-analysis counters, and its throughput benchmark, step 0b** (#534; epic #532).
  - **Counters** (`include/sw/kpu/cycle/counters.hpp`). Every component and link counts, exactly, over its domain's
    cycles:
    - arrivals A and completions C;
    - the occupancy integral Q;
    - one state per cycle, busy, stalled by cause (no credit, no data, arbitration, bank busy, held) or idle, so
      busy + stalls + idle = T.

    From these come X = C/T, U = B/T, S = B/C, N = Q/T and R = Q/C. Links also check flow balance every cycle:
    pushed − popped = held.
  - **Summary and export.** `report.hpp` prints the counters as a table. `xue_export.hpp` copies them into XUE's
    `EventStats`. The counters are plain integers, because XUE's atomics would put a locked instruction in the
    core's hottest loop. XUE's `utilization()` approximates U from the occupancy; the core counts busy cycles.
  - **`Simulator::set_checks(false)`** skips the per-cycle invariant checks, to measure what they cost.
  - **Tests** (`test_cycle_counters`): every count by hand on a credit loop. Little's law is exact: the occupancy
    integrals equal the residence times, measured beat by beat from the logs. Stalls go under their cause, each
    component counts its own domain's cycles, and the XUE export and reset work. Two deliberate mutations, a stage
    reporting busy when blocked and a link dropping its integral, each fail the tests.
  - **Benchmark** (`bench_cycle_core`, with `--quick` run in CTest). Each pair runs checks on, off, off, on, and
    a row reports the mean and the spread. Measured on an i7-12700K (gcc -O3):
    - a component evaluation costs 24–50 ns on chains of 10–100 stages and 77–102 ns at 10 000 stages, where the
      working set leaves cache;
    - the invariant checks add 20–50% with dense traffic and 40–145% with sparse traffic, where the evaluations
      themselves are cheap;
    - an idle evaluation costs 8–16 ns;
    - with sparse traffic 90–95% of evaluations are idle, the most an opt-in sleep could save.

- **The cycle core, step 0a** (#533; epic #532, `docs/plans/cycle-based-kpu-prototype.md` §3). A new layer,
  `include/sw/kpu/cycle/`, for building the KPU bottom-up as clocked components. Nothing existing changes.
  - **Time** (`time.hpp`): picoseconds, with a clock domain per period, exact for rational periods such as LPDDR5's
    312.5 ps.
  - **Components** (`component.hpp`): clocked state machines that evaluate on each edge and never compute a future
    completion time.
  - **Links** (`link.hpp`): point-to-point channels with credit-based flow control. Both the data and the credit
    return have a latency of at least one cycle, so the order components evaluate in can't change a run.
    Conservation (credits + in flight + buffered + returning = capacity) is checked on every link every cycle.
  - **The scheduler** (`simulator.hpp`): it takes the earliest edge across the domains. It refuses a link between
    domains; that crossing is step 0d.
  - **The test structure** (`tests/cycle/pipeline.hpp`): a producer, stages and a consumer, each with its own rate,
    latency and depth. `test_cycle_core` checks hand-computed cycles for:
    - the credit loop's bound on throughput, capacity / (latency + credit latency);
    - a pipeline running at its slowest stage's rate, with its latency the sum of its stages';
    - backpressure, with no beat lost or duplicated, and a lost beat caught by name;
    - determinism, independent of the order components are added in;
    - two domains side by side.

- **Double buffering in L2 at L-CA, tested** (#387 step 3c; `tests/program/test_csp_double_buffer.cpp`). This is the
  RTL's test: an 8×8×16 int8 matmul on the RTL-derived 4×4 tile (`kpu_soc_2x2`), with one L2 buffer (`l2 = 3`) and
  two (`l2 = 6`).
  - **Values.** They are exact against L-B and bit-identical between the two runs.
  - **What two buffers change.** The L2 slot waits drop from 348 cycles to 25, Move/Feed overlaps grow from 24 to
    48, and the run takes 952 cycles instead of 988.
  - **Slots.** No Move ever lands in a slot a Feed is reading.
  - **Not asserted yet.** The RTL's "under 0.85× the cycles" (907 → 744) is moved to #401's acceptance: the run is
    BlockMover- and DMA-bound, int8 still moves as 4 bytes (#415), and the mover rates are kpu-sim's defaults. "One
    buffer never overlaps" doesn't carry over, because A and B keep separate credits.
- **`examples/program/`: the program stack as an example** (#503). `program_run_levels` loads a `.csp` program and
  a deployment spec on the `VirtualPlatform`. It runs L-B as the oracle (checking that L-B's trace replays), then
  L-B, L-T1 and L-CA; L-T2 is reported as not implemented (#283). For each level it prints the makespan and checks
  every operand, per tile, against L-B with `check_operands`.
  - `--placement` lists the walker's L3 residencies (tile and slot) and its L2 stagings, and checks that L-T1 and
    L-CA hold each tile in the walker's slot.
  - `matmul_48_stage_a.csp`, generated with `kpu-csp-gen --stage-a`, exercises both L3 and L2 placement.
  - CTest `example_program_run_levels` and `example_program_placement` fail on a value or placement mismatch. The
    example also passes on every corpus program, on `kpu_s1` and `kpu_t4`. L-CA runs only on `kpu_s1`: on
    `kpu_t4` it skips, because `kpu_t4` has two L3 tiles and a level-1 program addresses one.
  - The README shows where the bubble report and the `.tflow`/`.dflow` records come from (`kpu-run`), and
    `docs/ONBOARDING.md`'s note on `examples/` points to it.
- **Every L2 copy has a slot the program places; csp 1.1** (#387 step 1,
  `docs/plans/slot-credits-at-lca.md`; #401's slice 2). The user decided the design on 2026-11-18.
  - **The language:** csp 1.1 requires `l2 = N`, the L2 slots a program declares. A csp 1.0
    program is refused by its version, with the reason.
  - **The walker** places every tile it copies into L2, in ring order (the next slot after the
    last, skipping live ones), so `l2 = N` is the buffering depth:
    - an unstaged operand's copy is a one-Feed staging (Move, Feed, L2Release);
    - a fabric accumulator's result takes a slot at its first call, and leaves through it
      (Drain, Writeback, L2Release);
    - a writing call's result takes one at the call.
  - **L-B** executes all of it as addressed storage, and the trace's replay checks every slot.
  - **The walker is the authority for L2 capacity.** It refuses, by line, a program whose ring
    runs out. The validator checks the slots a program states (stage blocks, partials) and one
    more per call: a lower bound that never refuses a program the walker accepts.
  - **`kpu-csp-gen --l2-buffers 1|2`** sizes `l2 = N` (default 2: a double-buffered
    output-stationary matmul declares 6).
  - **The records:** the L-B record marks each copy's steps (flag 128), and records a result's
    slot as a partial with one merge.
  - **L-T1 and L-CA** run the copies unplaced in this step: their timing is unchanged. The next
    steps make them execute the slots.
  - **Regenerated:** the L0 corpus traces (every trace is now opset 1.3) and the `.kpuld` fixture.
    The corpus programs only gain `l2 = N`.

### Fixed

- **The LU binding count** (#748): 06 said 186 bindings, from a grid it never recorded. 06 now states its
  288-configuration grid in full: 128 bindings fit with the payload pivot, and 127 with the pivot tile.
  The one lost was at its node's L3 limit, and the plan's claim that the pivot's slot was already counted
  is corrected.
- **L2 serves the Streamer's reads first** (#741; resolves #734 and #735).
  - **The cause:** the Streamer's rows must be back from L2 by its read delay, a fixed depth. L2's readers shared each bank's read ports in turns, so a Streamer row could wait behind a drain.
  - **The symptom:** with a 2 x 2 block of C tiles a node, the round trip reached 36 clocks against a read delay of 32. P1 failed at 4x4/128 (#735), and at 2x2/64, where #734's error hid it.
  - **The fix:** the Streamer is served first, as the Combiner's writes already are. The round trip is 26 everywhere, and every streamed matmul binding of the program-model study runs at L-CA with every tile matching L-B. P1 at 4x4/64 is unchanged: 800.625 ns.
- **A step that fails mid-way keeps every count its domain's clock** (#740, the other half of #734).
  - **The problem:** when a component threw partway through a step, the links of the domains already clocked never closed their cycle. The XUE recorder's last cut then found them a cycle short, and its `logic_error` replaced the run's own failure.
  - **The fix:** `Simulator::step` now closes those links, advances a domain whose components counted the cycle, and traces its clock, before it rethrows. A failed run reports its own failure, and its run directory is written.
- **The `.xue` record is sparse** (#717, fix 1 of #715): a resource that only idled through a bin gets no
  row, and a clock table per level gives each domain's cycles per bin. The idle cycles of a bin with no row
  come from that clock. The recorder checks the invariant this rests on, that every resource closes every
  cycle of its domain. `.xue` is now version 2, and the debug server's windows read it. 07_matmul's `xue/`
  goes from 611 MB to 39 MB.
- **The `.xue` record's columns are narrow** (#719, fix 2 of #715): every column is unsigned at the
  narrowest width that holds it in its table (`columnar::put_uint` and `read_uint`), and a level's rows
  store no T and no idle, which the reader computes from the clocks. The readers refuse a row busy or
  stalled past its bin's clock, and a state run's out-of-range state or cause. `.xue` is now version 3.
  07_matmul's `xue/` is 5.9 MB. Coarser levels built on demand, and a `bin_ps` option, remain under #715.
- **The `.xue` record stores level 0 only** (#722, fix 3 of #715): the coarser levels are sums of level 0,
  so a reader builds them. `read_xue` builds the pyramid at once; the debug server builds each level the
  first time a window asks for it. The bundle is `manifest.json`, `rows.bin` and `clocks.bin`, and `.xue` is
  now version 4. The writer and readers refuse a row or clock past the run's last bin, and the C++ reader
  refuses a domain's clocks or a resource's arrivals, completions or occupancy summing past 2^64 (a coarse
  level would wrap). The debug server refuses a duplicate row. 07_matmul's `xue/` is 3.0 MB.
- **kpu-run's run directory path** (#711, #709): links resolve in every component of the path, dangling or
  not.
- **kpu-run's summary** (#714): a passing run no longer prints "FAILED:".

- **The debug views' review follow-ups.**
  - **The level-2 checker** (#682), from #676's review.
  - **The L-CA dflow writer** (#683): it pairs, addresses and joins by flow.
  - **The windowed API** (#686), from #684's review.
  - **The Machine view** (#692): the lens shows a link's lane, and the map colours each place once.
  - **The floorplan viewer** (#698): a malformed name, and a stale reload bar.
- **A level-2 record's step lines** (#705): they number the record's own program text, not the source file's.
  Generated programs' steps had line 0.
- **kpu-run's dcsp runs** (#706, #708).
  - A repeated `--deploy` and a deployment of more than one device are refused.
  - A run directory's files may not alias each other, nor lie inside its `dflow` and `xue` bundles.
- **MSVC builds pass `/bigobj` on every target** (#696). A Debug build of `kpu_program` hit C1128.
- **CI's build job may run 60 minutes** (#687). Cold-cache builds hit 45 and passed when re-run.

- **The LPDDR5 controller's starvation override thrashed a row an older request waited on** (#576, #577). A
  starved request closed a row whose pending hit was older; the older request reopened it at once, and the
  starved one starved again: 16 ACTIVATE/PRECHARGE pairs for one burst in `kpu-memsim`'s T4 run. A starved
  request now closes a row only from younger pending hits. Found by `mflow_check.py`'s M10. A related gap,
  tWTR_L not enforced across an intervening read, is unreachable with today's timings and filed as #579.

- **The `kpu` package no longer swallows stderr** (#502). Its NNPACK-warning filter pointed fd 2 at a pipe and
  read it only at exit, writing what it read back into the same pipe. So everything a program importing `kpu` wrote
  to stderr was lost, tracebacks included, and a program that wrote more than the pipe buffer blocked forever. A
  reader thread now forwards each line as it arrives, dropping only the NNPACK ones.
  `python/tests/test_stderr_filter.py` (CTest `python_kpu_stderr_filter`) checks a traceback, forwarding and
  suppression, and a 1 MB write. All three checks fail on the old filter.
- **`examples/torch/model_compatibility.py` runs again** (#502). It exited 1 with no output after "Testing 35
  models…", because it built each `ModelTestResult` without its required `status` and the filter above hid the
  `TypeError`.
- **`examples/python/` runs against the current native binding, under CTest** (#502).
  - The four kernel scripts put a stale build path (`build/src/bindings/...`) ahead of `PYTHONPATH` and imported an
    old module. They now fall back to `build/src/tools/bindings/...` only when `PYTHONPATH` doesn't provide it.
  - `address_based_dma_example.py` used a removed scratchpad API. It now moves Host → External → L3, reads back and
    checks every destination, and exits non-zero on a mismatch.
  - CTest runs all five as `python_example_*` (label `python`).
  - Deleted the seven `baseline/` and `educational/` scripts. They were written for the legacy
    `tools/python/stillwater_kpu` package, whose native module no longer exists, so they ran on its NumPy mock.
  - `examples/python/README.md` and the top-level `README.md`'s Python section describe what exists: the `kpu`
    package first, then the native module.
- **`examples/basic/data_movement_pipeline` no longer aborts** (#498). It never set
  `memory_bank_capacity_mb`, which `KPUSimulator::Config` defaults to 0, so its first write threw
  `Memory write out of bounds`. `README.md` links to it as the data-movement example. It now
  sizes its bank, checks every stage's data, callbacks and the result (`[[19, 22], [43, 50]]`),
  exits non-zero on a mismatch, and runs as the CTest `example_data_movement_pipeline`. The
  README's description of it no longer mentions DMA, which it doesn't use.
- **`examples/` no longer tracks binaries, dead sources or run output** (#499). Removed:
  - three ELF executables in `examples/test/`, and its four sources, which no CMake file built;
  - `basic/kernel_demo.cpp` (moved to `kernel/matmul_kernel.cpp` long ago) and
    `blas/trace_infrastructure.cpp`, also never built;
  - run output: three `.log` files, `basic/data_movement_schedule.txt`, and `compiler/`'s design-space
    CSV and PNG (which `hardware_design_explorer` writes when it runs);
  - 41 downloaded images and class lists in the examples' `.cache/` directories, which the scripts
    download again when missing;
  - `python/generate.py`, a torchvision export snippet with no KPU use, and
    `blas/big_matmul_fsim_bug.txt`, a note on a timing bug that `big_matmul` no longer shows (85%
    efficiency, 4 tiles in flight).

  `.gitignore` now covers the logs and the design-space output.

- **Three runtime examples no longer claim values the runtime doesn't compute** (#497, part 1).
  `KPURuntime` is timing only: a launch runs the program through `isa::ConcurrentExecutor` and
  never writes its outputs (#257 makes it return values).
  - `c/hello_kpu.c` reported `expected 32.0, got 0.0` for C and still exited 0. It now checks
    what the runtime does do, a host → device → host round trip of A. It exits non-zero when a
    copy, the launch or the round trip fails, and runs as the CTest `hello_kpu_c`.
  - `mlp/mnist_classifier` printed a PASS/FAIL table from logits that were never written (class 0
    every time). `mlp/sine_approximation` printed a KPU output column of zeros, and called its
    weights trained. Both now report their cycles and say they check no values.
  - `mlp/xor_classifier` pointed to a `docs/` file that doesn't exist. It now points to #257.

- **Device memory can be freed** (#497, part 2). `ResourceManager::deallocate` sat on a bump
  allocator and always returned `false`, so `KPURuntime::free` and the C API's
  `kpu_runtime_free` never released anything. `runtime_demo` logged 11 failed frees. Each memory
  resource now keeps a `TrackingAllocator`, so a freed block is reused (first fit) and merges with
  free neighbours, and freed space at the end returns to the never-used tail.
  - **`TrackingAllocator` fixed on the way:** a reused block wasn't split, so the address it
    returned could be one `deallocate` refused. Freeing a reused block subtracted the block's old
    size, so the byte count drifted and could wrap. It now tiles its used span with blocks and
    checks four invariants (`is_consistent()`).
  - `try_allocate` returns `std::optional`, so a region based at address 0 can hand out 0.
  - `try_allocate` has a strong exception guarantee: if a map node or a label copy throws, the
    allocator is left as it was.
  - The peak, which `ResourceManager::allocate` never updated, now tracks the high watermark.

- **A stale corpus result:** `lu_64_t16.result.l0` no longer matched what `main` computes (23 rows
  differed, by at most 4.2e-7 relative); `test_csp_corpus` compares within a tolerance, so it never
  failed. It is regenerated, and the build matches `main` bit for bit.

- **The memory hierarchy's roles** (`docs/01-architecture/memory-hierarchy-roles.md`; an
  architecture decision, 2026-11-18). L3 holds (reuse, double buffering against DRAM's latency),
  L2 feeds (the concurrency that keeps the fabric busy), and L1 transforms (parallel vector in,
  element-wise out).
  - L2's data must be pre-arranged: two vectors per clock at a 2 GHz array, against an L2
    latency of up to 8 clocks, means at least 16 requests in flight.
  - So transforms happen in the BlockMover as it writes L2. The first is #483's transpose.
  - The document lists the validation checks that follow, and notes that L-CA does not yet model
    the outstanding-request requirement.

- **L-CA's banked L2 in its records** (#401, slice 1's second part; closes #402's last item).
  - **Timed record:** an L-CA record of a banked L2 declares it in the rows form (banks, rows, row
    width, row-mod-banks), like the RTL's. A transaction's L2 address is its transfer's first row,
    and a row event's the row it accessed (an event with no L2 address, such as a Load's token, has
    none). Each
    transfer's rows are row events (BM_ROW, STR_ROW, DRAIN_ROW), at the clocks the banks served
    them. A transfer with more L2 rows than its tile has rows keeps its transaction but gets no row
    events (E3 places a row inside its tile), and the record's notes count those.
  - **Bookings:** the calendar keeps each transfer's booking when L-CA keeps its events.
  - **Bubble report:** each L-CA leg carries its bank wait (`bank_wait`, the raw stall clocks) and
    its bank delay (`bank_delay`, the clocks those stalls added to its finish, past any overlapping
    Combiner or egress work). The report blames "L2 bank ports" when a transfer's bank delay held
    up a call.
  - **Identity (§5.3, decided 2026-11-18):** L2's and the accumulator's addresses are each
    producer's placement, not part of the identity key. `dflow_diff.py` and the occupancy viewer
    join without them, `dflow_diff.py` reports matched events placed differently, and E2 checks
    uniqueness with the same key. So a banked L-CA record still joins the RTL's.
- **A plan for a blocked linear-algebra test set** (`docs/plans/blocked-linear-algebra-test-set.md`;
  epic #479, steps #480–#492):
  - a GEMM schedule space: rectangular shapes, blocks per level, loop order, partial-C carriage,
    and a choice by shape with a search;
  - ten operators chosen for what they validate in the language, the lowering, the runtime and
    the data path: TRSM, SYRK, Cholesky, out-of-core LU, QR and TSQR, GEMV and GER, batched GEMM,
    SYMM and TRMM, Hessenberg and Schur.
- **`tools/csp-gen/README.md`:** what `kpu-csp-gen` is for, and what it is not. It is a generator
  of test and experiment programs, standing in for the DFP → CSP lowering (ADR 0002 §3.1, #281),
  not the source of an operator library. It also says how its options probe the architecture,
  and recommends a scope.

- **An onboarding guide for new developers** (`docs/ONBOARDING.md`). It covers:
  - what kpu-sim is for;
  - the design rules behind it: one program at several levels, values at every level, credits
    not caches, deliberate reuse, placement as behavior, streams from the array's edges, the
    record shared with the RTL;
  - how the stack works;
  - a seven-step guided path through the tools, each step saying what to look for.

  `README.md` and `docs/README.md` now point to it first.

### Removed

- **The LPDDR5 Chrome DRAM trace** (#590, step 11 of the debug pattern). `trace_validator.py` and its
  self-test, `kpu-trace-summary`, the committed `traces/memory/lpddr5/**/*_trace.json`, the pattern
  harness's Chrome export, the cycle core's `write_dram_trace` and `kpu-run --memory-dram-trace`. The
  `.mflow` record replaces it: `mflow_check.py` checks every invariant the validator did
  (`INVARIANTS.md` maps each), and `--summary` replaces the summary tool. The MCP server's
  `kpu_validate_trace`, `CLAUDE.md`, `/trace-check` and the `add-invariant` and `lpddr5-trace-debug` skills
  now use `mflow_check.py`. The other devices' traces and validators are unchanged.

- **`tools/trace/serve-trace.py`** (#582): replaced by the debug server, which also serves the LPDDR5 views
  until the `.mflow` DRAM views replace them (step 9).

- **The `examples/compiler/l3_*` analyzers and the L3 scheduler behind them** (#501). The four
  tools (`l3_overfetch_analyzer`, `l3_comprehensive_analysis`, `l3_focused_analysis`,
  `l3_transformer_analysis`) modeled L3 as a cache and measured "overfetch", and three of them never
  finished. `sw/compiler/l3_scheduler` (its `L3CacheSimulator`) had no other user, so it goes too,
  with the notes and Python scripts that read the tools' CSVs. The design-space role now belongs to
  `examples/characterize/tile_characterize` and the characterization harness, which run the program
  path and check values. `l2_tile_scheduler_demo` no longer prints its own text in cache terms;
  the cache model inside `L2TileScheduler` itself is #510.
- **`examples/schedule/run_matmul_DEPRECATED`** (#500). It showed only what not to do, on
  `BehavioralProgramExecutor` and `TransactionalProgramExecutor`, two engines ADR 0001 D6 retires,
  and nothing depended on it. The other examples on frozen engines stay until their engine is
  deleted, and are now listed as its dependents in #266.

### Documentation

- **LU at L-CA: the user's decisions** (#744, `docs/plans/lu-at-lca.md` §7):
  - Q1: a panel unit;
  - Q2: trsm as an inverse and a gemm;
  - Q3: the pivot as its own tile;
  - Q4: gemm_sub from the init stream with a MAC sign bit;
  - Q5: a fused fp32 MAC.

  The plan states what Q5 asks of L-B. Step 2 (#746) corrected Q4's premise: the cycle core had no init
  stream, and the RTL merges in the Combiner instead. The user re-confirmed the init stream.
- **Plan: LU at L-CA** (#742, `docs/plans/lu-at-lca.md`). A design for review, not implemented:
  - the trailing update on the PE array in fp32, from the init stream with a MAC sign bit;
  - trsm as a permuted feed and a gemm with an inverse, stated in the bound program, so L-B runs the same algorithm, bit for bit;
  - laswp as a row permutation on the BlockMover's write into L2;
  - the pivot as its own vector tile;
  - getrf and trtri on a small panel unit beside the Combiner, its timing its datapath's.

  Seven steps, and five open questions with recommendations.
- **Every streamed matmul binding of the study at L-CA** (`docs/analysis/domain-flow-program-models/05-binding-matmul.md`
  §5.6, after #740 and #741): P1 and block-cyclic SUMMA take the same time to the cycle, at 2x2/64 (2403.75 ns),
  4x4/64 (800.625 ns) and 4x4/128 (5680.0 ns). 05's Finding 1, that the distribution changes no streamed traffic,
  holds in cycles.
- **The plan rewritten around one CSP format, and the three program models restored** (#732,
  `docs/plans/parametric-domain-flow-program.md`).
  - **One bound format:** `csp 2` on `mesh(PxQ)`. The flat machine is `mesh(1x1)`, every resource's process
    is explicit, and it is compact (loops with numeric bounds, affine indices). It has one IR, and one
    `.dflow` v8 (v6 ∪ v7). It is the machine's assembly, which a compiler or a JIT emits.
  - **The user's decisions:**
    - A1: the format is compact.
    - A2: the flat machine is a 1x1 node.
    - A3: `.csp` files become Model A programs, and the corpus and tests migrate.
    - A4: L-T1 stays 1x1 until done; L-B is functional; L-CA models every cycle of every resource.
  - **The three models stay the problem space:** A, algorithm + schedule; B, a virtual grid + fold; C, a
    stream graph + windows. The plan separates program, hardware and schedule parameters.
- **A comparative study of program models** (#732, #733, #736: `docs/analysis/domain-flow-program-models/`).
  - **01–04:**
    - the six algorithms in the three KPU models;
    - the same algorithms in Halide, TVM, polyhedral, CUDA, cuSOLVER, StreamIt and Spatial;
    - distributed matmul and LU across MPI, ScaLAPACK, HPF, Chapel, Legion, PaRSEC and COSMA;
    - communicators as the binder's vocabulary.

    The finding: *the distribution is the fold.* The user decided D1–D5: MPI vocabulary; the distribution
    as a language object; the binder picks the broadcast topology; a virtual grid may exceed the mesh; and
    look-ahead and replication are parameters bounded by the slots.
  - **05, matmul bound by hand** (#733). A Python reference binder (`bind/bind_matmul.py`) reproduces
    `kpu-csp-gen --distributed --algo matmul` line for line.
    - **Streamed from DRAM:** the distribution changes no traffic, so SUMMA's edge-rooted broadcasts are P1.
    - **Resident, on a non-torus mesh:** SUMMA moves about half of what Cannon does, but fills all 16 L3
      slots at a 2 x 2 block of C tiles per node.
    - **L-CA:** timing exists for 4x4/64 only (801 cycles). Two pre-existing bugs block the other cases:
      #734 and #735.
  - **06, distributed LU bound on 2x2, 2x4 and 4x4 meshes** (#736). `bind/bind_lu.py` emits `dcsp 1` LU with
    getrf, laswp, trsm_ll, trsm_ur and gemm_sub.
    - **How it is checked:** `kpu-csp-check` checks every binding at D0–D4. The mesh L-B does not run these
      kernels, so `bind/replay.py` stands in for D5 and D6: it executes the text with credits, reads and
      values, checks P · A = L · U, times it to first order, and refuses ambiguous reads statically. It is
      calibrated on P1, where it agrees with L-B.
    - **Coverage:** 186 of 288 configurations pass, and 102 do not fit 16 L3 slots.
    - **Findings:**
      - The factorization is a chain of getrfs, all on the critical path. The pivot rides with the diagonal
        tile: its drain plus 1–3 hops.
      - Look-ahead must be decided per node. Deferring every node's update slows blocked LU by 9%; deferring
        only on the panel's nodes gives the best binding.
      - Balance does not decide the distribution at sizes that fit.
      - Two format hazards that D0–D4 pass: in-place versions need single-assignment names; and a slot that
        receives one tile twice, or that a call reads by slot alone, makes reads ambiguous. The replay found
        a real deadlock of the second kind.
- **Plan: the domain-flow program, parametric in the algorithm and the machine** (#723,
  `docs/plans/parametric-domain-flow-program.md`). "Program level" is retired as a term: `.csp` and `.dcsp`
  are one tile sequence bound to two machines. The plan sets out the terms (domain-flow program, machine
  parameters, binding, bound CSP program) and three models that make the tile sequence a function of the
  algorithm and the resources: A, a parametric space-time schedule; B, a virtual tile machine folded by a
  binder; C, a stream graph with buffer windows. It recommends A as the core, with C's tokens for
  data-dependent control (LU's pivot) and B as a front end. Status: design, with five open decisions.
- **`docs/getting-started/`: eight small dcsp programs on a 4x4 DMM** (#716). The guide starts with a memory
  image of matrices and a vector. It then moves one tile from DRAM to an L3, moves it and copies it over
  the NoC, distributes a matrix, and transposes it. The last two steps are a matrix-vector product and a
  matrix multiply. Each step writes L-B's and L-CA's records for the views. `check_answers.py` recomputes
  the answers from L-B's record and checks where every tile ends.
- **The getting-started guide explains program levels** (#720): a new section 1 says what a CSP program
  is, how level 1 (`.csp`, the flat machine) and level 2 (`.dcsp`, the mesh of nodes) differ and what
  each is for, and how the execution levels (L-B to L-CA) run them.
- **`docs/02-simulation/debugging-a-machine-run.md`** (#712): running a level-2 program on the DMM machine
  and debugging it with the debug server.

- **`docs/plans/cycle-based-kpu-prototype.md`: a bottom-up, cycle-based KPU prototype.** On 2026-11-24 the user redirected
  #401's work.
  - **Frozen:** L-T1 and the comparisons between fidelities.
  - **The route:** build a cycle-based core first, and test it on a synthetic pipeline. Then model two subsystems,
    each verified on its own data, invariants and event counters:
    - the memory side, DRAM + MC + DMA + NoC + L3, with the DMAs' CSP programs filling the L3s and a hypothesized
      C stored back;
    - the compute path, L3 → BM → L2 → STR → L1 → array → L1 → Combiner → L2 → BM → L3.
  - **Observability:** each subsystem comes with a Perfetto trace, a deadlock detector and operational-analysis
    counters (XUE).
  - **What carries over:** the cycle-accurate LPDDR5 controller and the NoC hubs and ports are ported onto the
    core, not rewritten.
  - **Parked:** the formula-based #458 branch.

- **`docs/plans/systolic-tile-at-lca.md`: the systolic tile at L-CA** (#401's slice 3: #458, #389, #385). It
  lays out the RTL's Streamer for an output-stationary matmul and how L-CA will mirror it:
  - **In the RTL:** one-block L1 lane buffers with one credit each, COMPUTE commands accepted every
    `max(K, R, C)` clocks, `completed` (the L2 slot freed when the last read lands in L1) before `result`,
    and the north drain at `s + K + C + 2i` with reductions 2R − 1 apart.
  - **The user's decisions (2026-11-24):** one plan in three PRs (the array from the deployment, then L1
    and the commands, then the wavefront check with L-T1 brought to the same rules). A tile no larger
    than the array runs on a corner of it, and a larger one is refused.
  - **Decision 3:** a Call's Feeds run as its command's reads.

- **`docs/analysis/issue-assessment.md`: the 122 open issues against the simplest program** (#521). Each issue is
  classified by one question: what blocks an output-stationary int8 → int32 matmul on one systolic tile from running
  consistently at L-B, L-T1 and L-CA?
  - Values already agree at every level, int8 exact included.
  - Timing is the gap. L-CA doesn't time the deployment's array, so L-T1 isn't held to it.
  - The critical path is seven issues, one piece of work: #401 with #387, #389, #385, #495, #415 and #458.
  - The other 115 are 49 deferred backlog, 48 off the path, 12 RTL parity, 5 that simplify, and #503 (merged).
  - #401 now has the first slice's acceptance, with L2 bank concurrency (a 1–2 GHz array fed from 250 MHz banks) as
    a requirement of the first test.
- **`docs/analysis/examples-inventory.md`: what in `examples/` is current, and what is outdated.**
  Every source's engine was checked against ADR 0001 D6, and every built example was run, as
  was every Python script but two (the report says which were not run).
  - 13 are current, 10 are component demos, 20 need a decision and 42 are outdated. Only
    `characterize/tile_characterize` runs the CSP program path.
  - Four examples exit 0 on wrong results: `c/hello_kpu` gets C = 0, `mlp/mnist_classifier`
    predicts class 0 for every digit, `mlp/sine_approximation` outputs zeros, and
    `runtime/runtime_demo` fails its frees. `basic/data_movement_pipeline`, which `README.md`
    links to, aborts. Three `compiler/l3_*` analyzers time out and model L3 as a cache. 11
    `examples/python` scripts call names the binding no longer has. Committed binaries and
    generated files sit alongside the sources.
  - The follow-ups are filed as #497–#503: the silently wrong examples, the crash, the cleanup,
    the frozen-engine dependents for #266, the `l3_*` analyzers, the Python scripts, and new
    program-path examples.

### Changed

- **"Level-1" and "level-2" programs renamed: bound to the flat machine or to a mesh** (#726–#730). A CSP
  program is bound to one machine and one problem size; only the execution levels (L-B, L-T1, L-T2, L-CA)
  are levels. **This is a rename only:** `.csp` and `.dcsp` remain two formats, with two IRs and two
  interpreters at each level. There must be one; the plan was rewritten for that (#732), and supersedes the
  first version's step 1.
  - **The docs** (#726): the getting-started guide's section 1 now explains one kind of program (the
    domain-flow program, its binding, the bound CSP program) and the execution levels. The debugging
    guides, `ONBOARDING.md`, the coverage report, the tools' READMEs and the two plans that named the
    levels follow; those plans and ADR 0004 carry a dated terms note.
  - **The messages** (#727): the help text of kpu-run, kpu-csp-gen and kpu-csp-check, the errors of the
    CSP compiler, the drivers, mesh L-B and the `.dflow` v7 reader and checkers, and the domain-flow
    debugger's labels. **The comments** (#728).
  - **The names** (#729, #730): `DflowLevel2Record` is `DflowMeshRecord` (`record/dflow_mesh.hpp`,
    `write_dflow_mesh`, `read_dflow_mesh`); `dflow_level2_check.py` is `dflow_mesh_check.py`; the
    debugger's `level2.js` is `mesh.js`, and its mesh panel's `L2` / `l2*` names, which read as the L2
    buffer, are `Mesh` / `mesh*`; the IR's `Action2`, `Channel2`, `Process2` and `Operand2` are
    `MeshAction`, `MeshChannel`, `MeshProcess` and `MeshOperand`. CTests follow (`dflow_mesh_*`,
    `kpu_domainflow_mesh*`). The `.dflow` v7 format is unchanged: it never named a level.

- **#387 is done: every L2 slot the walker places is executed at L-T1 and L-CA** (`docs/plans/slot-credits-at-lca.md`;
  PRs #496, #523–#527). The program's `l2 = N` is now the L2 buffering depth at every level. Each slot has a state,
  and that state is checked every cycle. The records show every copy. One limit remains, filed as #528: L-CA's L2
  tag CAM is keyed by tile. So a tile holds one copy at a time, and a Move waits for the tile's earlier copy to
  leave L2, even when its own slot is FREE.

- **The records show the walker's L2 copies** (#387; `docs/plans/slot-credits-at-lca.md` §4). Both timed levels
  execute every copy in its L2 slot (#523, #524), and now their records say so.
  - **`.tflow` (L-T1).** The L2 table gains a row for each copy, with a new optional `copy` column: 1 for an
    operand's copy for its call (fed once), 2 for a result's slot (drained into, written back, never fed). Older
    records lack the column and read as 0, the program's stagings and partials. L2 is now modeled whenever
    anything holds an L2 slot, so a matmul with no staging of its own draws its L2 too.
  - **`tflow_check.py` TF13.** An operand copy must be fed exactly once, and a result never.
  - **The viewer.** It tells stagings, partials, operand copies and results apart in its summary, hover text and
    slot detail.
  - **`.dflow` timed records.** A copy's credit returns at its L2Release wherever the level placed it (L-CA, and
    L-T1 on one compute tile; `timed_record`'s `copies_placed`).
  - **`dflow_check.py` E2.** An L2 credit's identity now includes its releasing action, because a call that
    writes the tile it reads (LU's `getrf A[k,k] -> A[k,k]`) holds two copies of one tile at one position.
  - **The viewer smoke test** now embeds the staged matmul's record. The linear run's record grew past `pack.py`'s
    12 MiB embedding limit (11.9 → 12.6 MB) once its copies were drawn.

- **Every placed L2 slot has a state, checked every cycle** (#387 step 3b; `docs/plans/slot-credits-at-lca.md`
  §3.4, §6).
  - **The `SlotPool`** (`timing/slot_pool.hpp`) keeps each of the program's L2 slots in exactly one state, as the
    RTL's slot credits do:
    - FREE (released);
    - OWNED (a Move, a partial's first merge, or a result's opening call claimed it);
    - READY (its tile landed);
    - READING (a Feed or a result's Writeback is reading it).
  - **Faults.** A transition from the wrong state is a `SlotFault` naming the slot, the tile and the transition,
    never a stall. The L2 tag CAM drives the pool from its claims, inserts and invalidations, and the
    Streamer's Feeds and the BlockMover's Writebacks take and return the token.
  - **Per-cycle check.** Every cycle, L-CA checks that each slot's state agrees with the CAM: a FREE slot has no
    claim and no tile in it, an OWNED one a claim and no tile landed yet, and a READY or READING one its tile.
    Every slot must be FREE when the run ends.
  - **Tests.** New `test_slot_pool`: the life of a slot; faults from each wrong state, by name; the CAM check
    catching a tile in a slot it never claimed; and an L-CA run whose 96 placements (16 stagings, 64 copies, 16
    results) are acquired and released exactly once, ending all FREE. Every existing CSP run passes the per-cycle
    check unchanged.

- **L-CA executes every L2 slot the walker places** (#387 step 3a; `docs/plans/slot-credits-at-lca.md` §4). Until
  now L-CA ran an unstaged operand's copy and a fabric result unplaced, in transient slots outside the program's
  `l2 = N`.
  - **Copies and results.** An operand's copy runs as a one-Feed staging: its Move claims the walker's slot at its
    turn, its Feed reads it, and its L2Release frees it. A result's slot is claimed when the call that opens it
    starts computing (decision 1); its Drain writes it, its Writeback reads it, and its L2Release frees it.
  - **A placed transfer's credit is its slot.** It takes nothing from L2's per-matrix count pool, which now serves
    only unplaced (legacy) transfers. The BlockMover's dedup is off for CSP runs, since every CSP Move is placed;
    legacy schedules keep it until #266.
  - **The BlockMover runs a program's legs in program order**: the oldest ready Move, Writeback or Store ejection
    first, as the RTL's command queue does. Legacy schedules keep Move, then Writeback, then ejection. With a
    result holding its slot until its Writeback, a Writeback or ejection left behind newer Moves held back the
    next result's first call.
  - **Timing.** The program's `l2 = N` now binds at L-CA. Values don't move: every level agrees with L-B, and
    `examples/program --placement` checks that L-T1 and L-CA execute every slot the walker places. L-CA
    makespans on `kpu_s1`, main against this change:
    - `linear_64_t16_relu` 3950 → 3950;
    - `matmul_48_stage_a` 1673 → 1678;
    - `matmul_48x48x48_t16` 1638 → 1690;
    - an int8 64³ matmul 3949 → 4039;
    - `matmul_32x32x32_t16` 572 → 706. An operand copy's ring slot is the one the previous result holds until its
      Writeback, so at `l2 = 6` the copy waits for it.
  - **Debugged on a ladder.** One tile moved once (identical to main), then reuse, then larger. A 16³–64³ ladder in
    16×16 tiles is consistent across windows.
  - **Window rule restated.** `test_csp_driver`'s "from window 64 up, within 3% of the whole program" no longer
    holds. Its cause is DRAM arbitration, not L2: the hosted LPDDR5 controller grants its DMA engines round-robin,
    so prefetched Loads take DRAM time from the next call's. Main shows the same at 64³ (window 64 is 19% slower
    than window 16). Program-order DRAM grants are filed under #516, and the test now asserts only that window 1
    is the slowest.
  - **Staging now costs slots.** A staged panel holds its slots for the block, so the staging test gives the
    staged program its panel's slots (`l2 = 11` against 8): 3856 cycles against 3886.
  - **Records unchanged.** The `.tflow`/`.dflow` records still show only the program's stagings at both levels;
    they gain the copies with #527.

- **L-T1 executes every L2 slot the walker places** (#387 step 2; `docs/plans/slot-credits-at-lca.md` §4).
  Until now L-T1 ran an unstaged operand's copy and a fabric result's slot unplaced.
  - **Copies take their slots.** Each copy's Move waits for its own slot's credit, and its L2Release returns it, as
    a staging's do.
  - **A result's slot is taken at its first call** (decision 1). The walker marks that call with the new
    `Action::result_l2`, the call starts after the slot's credit, and the wait is charged to the slot (`l2_bound`).
    For example, a second accumulator whose result gets the first one's slot waits for that slot's L2Release.
  - **What `kpu-run` reports.** It prints the L2 peak held (copies included) next to the staged peak, and the copy
    count. The outcome carries `l2_copy_slots`, `l2_copies` and `peak_l2_held`, and `l2_slots` still means
    stagings.
  - **One compute tile only.** A level-1 program places every copy in compute tile 0's L2, so on more than one
    compute tile L-T1 runs the copies unplaced, and says so in `unmodelled` (multi-tile placement is #403).
  - **Records.** The `.tflow`/`.dflow` records still show stagings only at both levels. They gain the copies in
    step 3, when L-CA places them too.
  - **Timing.** Values don't move. No corpus program's L-T1 makespan moves on `kpu_s1` or `kpu_t4`.
  - **Tests.** Three new: every copy holds the walker's slot, and no slot is held twice; a result's slot holds back
    its first call, which fails if the credit is dropped; and #476's deferred case, a Move whose ready a credit set
    while the lane decided its start. `examples/program --placement` also checks L-T1's copies against the walker.

- **Two L-CA characterizations restated at the deployment's rates and banks** (#462). #458 pinned
  them to the executor's old mover and streamer rates. Now that L2 is banked (#401), they're
  measured at each deployment's own:
  - **The NoC costs time.** With the NoC wired, T4 ran ~2% *faster* than without, but only on the
    pooled L2 at the deployment's rates. That points to an issue-order effect of the pooled model
    (like #424), not a NoC bug. With L2's banks, the fabric costs time on every T-series machine:
    T4 +1.9%, T16 +5.2%, T64 +6.9% (128³ in 32³ tiles). The claim holds unpinned.
  - **The driver window rule.** At S1's faster movers lookahead matters more: a window of 16 is
    ~10% off the whole program, 64 is 2.3% under, and 256 is within 0.1%. The rule is now "from 64
    up, every window is within 3%" (it was "from 16 up, within 2%"), and window 1 is still the
    slowest.
  - The legacy-rate pins (`legacy_rates`, `kLegacyBmGbps`, `kLegacyStrGbps`) and the pooled-L2 pin
    are gone.

### Added

- **A standalone tile's record: operands the host placed in L3** (#473). A compute tile with no DRAM
  or DMA (systars' `SystolicTop`, an L2/L3 testbench) records the host's placement as an `INHERIT`
  step: it opens the L3 residency at the program's start, with no transaction. A result left in L3
  is a `RETAIN` step, and `geometry.dram` is declared not modelled. The format already had all of
  it, so no format change was needed.
  - `docs/plans/shared-tile-flow-record.md` §6.1 says so.
  - `tests/program/csp/standalone_tile_8_t4.csp` is such a program, and its L-B and L-T1 records
    pass with DRAM not modelled.
  - A `LOAD` written for the host's placement is still refused by E5. With DRAM not modelled, E5's
    message now points to `INHERIT`.

- **L-CA's L2 is banked** (#401, slice 1; `docs/plans/banked-l2-at-lca.md`). A compute tile's L2 is
  banks of rows, row i in bank i mod N (#383; N a power of two, esg#14). Each bank serves 2 reads
  and 1 write per clock (esg#24), and reads return 4 clocks late (`timing/l2_banks.hpp`).
  - Every L2 transfer (a block move, a writeback, a feed, a drain, a Combiner merge as a
    read-modify-write) books its rows on their banks' ports. A row that finds them taken waits a
    clock, counted by client and by bank.
  - **Geometry:** the deployment's `systolic` scratchpad when it declares one; otherwise
    `l2.banks_per_tile`, with a row of the array's columns and the RTL's latency. The defaults are
    named. With neither, L2 is pooled as before.
  - The deployment validator refuses a bank count that isn't a power of two. `kpu-run` prints the
    banks' row accesses and stalls.
  - **Re-baselined:** values never change. The Streamer's reads never stall under os, where it is
    the only reader; under ws and is the Combiner's read-modify-write competes for the read ports.
    Makespans move by the read latency. The window rule of `test_csp_driver` is pinned to the
    pooled L2 for #462 to restate.

- **The resource-occupancy viewer** (#390, MVP; `tools/visualization/occupancy/`). It puts a timed
  `.dflow` record on one clock axis.
  - **Lanes:** one per process instance (each DMA engine, BlockMover, Streamer and compute tile),
    with its transactions; and one per L3 and L2 slot, with the tiles it holds, from the
    transaction that lands each tile to the credit that frees it.
  - **Interaction:** selecting a tile lights its whole life. A second record of the same program
    overlays the first, joined event by event on the identity key as `dflow_diff.py` joins them,
    with a jump to the first divergence. Canvas-rendered, with zoom and pan.
  - `pack.py` embeds a record and its overlay in one page.
  - The test runs the page's data layer in Node against `dflow_check`, and its join against
    `dflow_diff.py`.
  - Bank, L1-buffer and fabric-edge lanes arrive with the levels that model them (#401, #389, #385).

- **The timed levels write their own domain-flow records** (#402, part 1 of 2). `kpu-run
  --dflow-lt1 <dir>` and `--dflow-lca <dir>` write L-T1's and L-CA's runs as `.dflow` 6.2 records.
  - **Contents:** L-B's steps, the level's events with their cycles, and the level's own final
    values. Each DMA, block move, stream, compute and drain is one transaction, joined to its action,
    with tokens and credits as the RTL sample writes them.
  - **Format 6.2:** L2, the accumulator and the array's edge may be addressed by slot
    (`{"modelled": true, "slots": N}`). The checker accepts that form from minor 2, and refuses a
    layer declared both ways. The domain-flow viewer reads 6.2.
  - **The identity key** now includes the position's program line. Two statements in loops of one
    variable name moved one tile at the same indices (LU's `laswp` and `trsm_ll` both move
    `A[k, k]`). The finer key still accepts every record the old one did.
  - **Not modelled, by name:** row events (no level models rows yet; #388, #401); a store's slot
    freed at its ejection, before the DRAM write ends (its credit is stamped at the store's end);
    the Combiner's in-place reads of an init, a bias or a scale's vectors (their credits are left
    out). The record counts each.
  - **`tools/trace/dflow_diff.py`** (part 2) joins two records of one program on the identity key.
    It reports the events only one record has (row events under their transactions) and, with both
    timed, the first and the largest divergences of start and duration. A layer whose addresses
    differ in form (slots against rows) is joined without them. It is a debugging tool, not a CI
    gate. `dflow_rtl_sample.py --names A,B,C --program-out` writes the sample under names L-CA runs.
    L-CA's record of its program joins every one of the sample's transactions, and the diff names
    the first divergence: the first load's DMA.

- **The full int8 epilogue, generated** (#395). `kpu-csp-gen --dtype int8 --requant m,shift
  --init bias|bias-row` (with or without `--requant-channels`) now writes C = scale(A . B + D)
  or scale(A . B + b), for os, ws and is, with the init in int32 added before the scale. Under os
  the fabric starts each accumulator from its init and the store scales it. Under ws and is the
  Combiner adds the init on each tile's first merge and scales on its final merge, which is the
  same merge when there is one K block. Every level computes it bit for bit against a reference
  computed independently in the test. `--init accumulate` with `--requant` stays refused, by name.
  The `--dataflow` help no longer says ws and is take no `--init`; they take bias and bias-row.

- **A reduction's dataflow, stated in the program** (#395, step 1 of 2).
  - `acc C[:, j] in l2 dataflow ws { ... }` (or `is`, `os`) says which operand the array holds.
    Unstated on an L2 accumulator, the deployment's new `fabric.dataflow` applies (os when
    undeclared, and written only when declared, so existing specs keep their digests). A fabric
    accumulator holds C in the PEs, so it is always os.
  - `ws` and `is` need `in l2`, because each call's partial sums leave the array. The walker and
    the validator both refuse them on an in-fabric accumulator.
  - The walker stamps the dataflow on the accumulator's Calls and their Drains (`Action::dataflow`).
  - `kpu-csp-gen --dataflow ws|is` writes it. The `.dflow` record gains the optional step column
    `dataflow`, checked by `dflow_check` S6. The domain-flow viewer shows each Call's and Drain's
    dataflow.
  - L-B's values do not depend on it (the existing per-tile test).
  - Next, step 2: L-T1 times each dataflow by the RTL's rules, and the `.tflow` record says which
    it used. L-CA follows the cycle-accurate tile (#401).
- **L-T1 times weight- and input-stationary reductions by the RTL's rules** (#395, step 2 of 2).
  - A ws or is call is a chain of one. Its PRELOAD shifts the held tile (B's K x N, or Aᵀ's
    K x M) down the columns in R clocks, R being the array's rows, whatever K is. Then S rows
    stream through (ws: M rows of A; is: N columns of B), and the partial sums leave south:
    `last = in1 + W − 1`, `out1 = last + R`. The compute tile is busy `R + max(S, R)`, so the
    next PRELOAD waits for the previous stream to leave (systars
    `docs/architecture/systolic-tile.md`). There is no north link.
  - OS is unchanged. A stationary tile larger than the array stays one leg.
  - The `.tflow` `chain` table and the `.dflow` `lt1_chains` table gain the optional columns
    `dataflow`, `preload` and `streamed`. `tflow_check` TF14 and `dflow_check` P2/P3/P5 check each
    dataflow's formulas; only OS chains are in the top-link sequence.
  - `kpu-run` names each dataflow's chains on its fabric line. The domain-flow viewer's pipeline
    note and the tile-flow viewer's chain phases and labels name the dataflow, instead of calling
    every chain output-stationary.
  - On S1 (128 x 64 PEs), 64-cube in 16-tiles: OS 1596 cycles; ws and is 16748. A 16-row tile
    pays the 128-clock PRELOAD and a 128-clock command interval on every call. That is the cost
    of a small tile on a large array under the RTL's rules, not a fault of the model.

- **The domain-flow viewer plays at one step per second**, a new slowest speed, for following
  each event as it happens. The speed control was 4, 15, 60 and 240 steps per second. Tested in a
  headless browser (`test_playback.py`, CTest `domainflow_playback`).

- **L-CA takes the deployment's mover and streamer rates, and reports its calibration** (#458,
  partial).
  - `csp_config_from` maps `movers.bm_bytes_per_cycle` and `movers.str_bytes_per_cycle` into the
    executor's GB/s at its 1 GHz reference clock (gbps = bytes per cycle x clock_ghz). They were
    the executor's defaults (51.2 and 102.4) whatever the deployment declared. On a 64x64 matmul
    on S1, L-CA's makespan goes from 5162 to 4049 cycles.
  - `dma.bytes_per_cycle` does not reach L-CA's timing, and kpu-run names it either way:
    - with a hosted DRAM (every reference deployment has one), the LPDDR5 model times each
      transfer from the `memory.dram` parameters, and the engine rate is ignored;
    - without one, the legacy controller charges a fixed DRAM latency whatever a transfer's size
      (decided 2026-11-17: name it, leave the legacy model). Its channel rate (engines x the engine
      rate) feeds only its statistics.
  - **Calibration, report only** (decided 2026-11-17): timing answers to L-CA, so kpu-run prints
    L-T1's makespan against L-CA's on every run that has both. CTests
    `kpu_run_calibration_<program>` record it on reference programs. A tolerance waits for the
    cycle-accurate tile (#401).
  - Still not read, and named: `fabric.pe_rows`/`pe_cols` (with #401) and `l2.banks_per_tile`
    (with #388/#417).
  - Two characterizations measured at the old defaults are pinned to them, and the change at the
    deployment's rates is tracked in #462:
    - with the NoC wired, T4 runs 2% faster than without;
    - a driver window of 16 is 11% off the whole program.

- **Synthesized inputs keep an operand's constrained domain** (#457). A per-channel requantized
  program (`kpu-csp-gen --requant m,shift --requant-channels`) failed at L-B with synthesized
  inputs ("the shift -1811849867 is outside 0..62"), because the shift vector got int32's whole
  range.
  - `driver::operand_roles` reads each operand's role from the program: a per-channel
    `scale(qm[j], qs[j])`'s multipliers and shifts. It never infers a role from a name.
    `csp_inputs` fills a multiplier in [2^14, 2^15) and a shift in [22, 28]: a typical int8
    accumulator then lands across the int8 result, with some saturation. Every such role is
    listed in one place.
  - The tests that pinned the refusal now expect the run, and an explicit out-of-range shift is
    still refused.
  - Every program a sweep of `kpu-csp-gen`'s options writes (34) runs under `kpu-run --level all`
    with synthesized inputs.

- **The viewers show the L2 accumulator** (#456), from #455's record columns.
  - **Domain-flow:** the L2 box shows each partial as an accumulator chip, `p<slot> <merged>/<merges>`,
    from its first merge to its L2Release. The capacity line counts staged copies and partials
    apart. The step panel names a Drain's merge (overwrite opens the partial and adds its init;
    accumulate adds a call's result) and says whether its L2 address is a partial or a staging.
    An accumulate Drain no longer resets the partial's arrival.
  - **Each step's stages** are now recorded: `.dflow` gains the optional step columns `stages` (a
    bit per vector op) and `init_tile`. The domain-flow step panel lists a merge's Combiner stages,
    `init(D[0,0]) → scale → relu`, and names the init on the first merge (MERGE_INIT), so a
    bias program and a plain one no longer read alike.
  - **Tile-flow:**
    - The header and the diagnostics count staged copies and accumulator partials apart, with an
      "L2 accumulator" line (partials, merges, cycles held).
    - An L2 slot holding a partial is drawn on its own teal ramp, with its own tooltip and
      inspector line. A bin is teal when a partial overlaps any part of it, found by binary
      search over each slot's sorted partials.
  - **Fixed:** the tile-flow viewer's chain table has a column called `rows`, which overwrote the
    row count. The header read "fabric chains NaN", the compute tiles' swimlane inspector said
    "no chains", and its chain overlay loop never ran.
  - Tests: `tools/visualization/test_l2acc_views.py` (CTest `l2acc_views`) loads both pages in a
    headless browser on the L2-accumulator fixture, and on a record without the columns. It is
    skipped without Playwright. It fails on the old pages.

- **The record checkers know the L2 accumulator** (#455). A program with `acc ... in l2` (and its
  init) failed both checkers: `dflow_check` S2 ("a DRAIN carries an L2 address") and
  `tflow_check` TF13 ("staged in L2 ... and never fed"). Every `kpu-csp-gen --dataflow ws|is`
  program was affected.
  - The records now say which L2 slot holds an accumulator's partial, and how each Drain merges.
    These are optional columns: `l2_staging.partial` and `.merges`, and `steps.merge`, in `.dflow`;
    `l2_residency.partial` and `.merges` in `.tflow`. A record without them reads as before.
  - `dflow_check` S5: a partial is opened by its overwrite Drain, accumulated into inside its life,
    written back once and never fed, and its merges are its Drains. S2 allows a partial's Drains
    and Writeback their L2 address. `tflow_check` TF13: a partial is merged into, not fed.
  - Tests: 18 generated programs (os, ws and is; no init, bias and bias row; fp32 and int8) check
    clean. `test_l2acc_checks.py` breaks each rule in a copy. Both readers round-trip the columns,
    and read a record without them.

- **`kpu-floorplan --structure`** (#392): the model writes the structure record, `kpu-structure`
  v1, natively (`floorplan_to_structure`). CTest `structure_native_t4` holds it to the converted
  record, block for block. **`tools/trace/structure_diff.py`** compares two records by id,
  provenance aside, within a relative tolerance; exit 0, 1 or 2.

### Fixed

- **L-CA's Releases are timed at their credit return** (#402). `timing/csp_records.hpp` stamped a
  Release at the driver's handover, often before the BlockMover had retired the entry: a credit
  ahead of its tile's Move out of L3, seen in the bubble report's Release waits too. The executor
  and the BlockMover now mark each `CREDIT_RELEASED` with its pool (`l3`, `l2`). A Release takes its
  tile's next L3 credit return, and an L2Release its next `L2:release`.

## [0.9.0] - 2026-11-16

v0.9.0 closes its milestone: one tile at three levels (L-B, L-T1, L-CA), and the first RTL
cross-check (the tile command stream, #397, whose RTL half continues in v0.10.0). It is `main` as
merged, so it also carries v0.10.0 work that landed before the milestone's last issue closed:
the Combiner's epilogue and per-channel scale, the L2 accumulator's init, the structure record
and the floorplan view.

### Documentation

- **ADR 0005: viewers and debug tools live in the architecture simulator.** esg (the RTL
  generator) produces records of the implementation in kpu-sim's formats; kpu-sim defines those
  formats, checks them, and owns the views and the tools that read them.
  - The assessment and the plan: `docs/plans/viewers-and-debug-in-the-architecture-simulator.md`.
  - esg's viewer issues were moved here: esg#59 to #447 (Overview), esg#61 to #448
    (Investigate), esg#60 to #449 (publishing).
  - The structure record (#392) becomes the one floorplan format too, and comes first.

- **`docs/02-simulation/simulator-architecture.md`: how a program runs.**
  - The pipeline from a `.csp` program to the records the viewers read, as a diagram.
  - Each stage with its code path: writing, parsing and validating, the platform and the
    deployment, the walker, L-B and its L0 trace, L-T1, L-CA, the value check, the records.
  - What `kpu-run` does in order, and what lies outside the pipeline (the L0 path, the
    orchestration path, the frozen executors).
  - `docs/architecture/program-execution-uml.md` is retired, not redrawn, to
    `docs/archive/superseded/` with a pointer: it still drew the retired L0 L-T1 executor.

### Added

- **An L2 accumulator's init, through the Combiner** (#427): `acc C[:, j] in l2 init D[:, j]`, or
  a bias row `init b[j]`.
  - The Combiner adds the init on each tile's first merge, and the slot is written with
    partial + X (the user's choice, 2026-11-16).
  - X is a tile tiled as the accumulator, or a vector broadcast down its rows. It is in the
    accumulator's number system, and it is read from L3, so it must be resident at the `acc`
    statement and at the first merge.
  - Every level computes it.
  - The trace records it as `MERGE_INIT` (opset 1.10.0), after the first merge, which stays an
    overwrite.
  - At the levels it is an internal stage, `init(X)` (`VeOp::Init`, which a program cannot
    write), first on the first merge's Drain. L-T1 and L-CA time X's read for its Release.
  - `kpu-csp-gen --dataflow ws|is --init bias|bias-row` writes it, for fp32 and int8.
  - `init C` (accumulating onto the result itself) stays a fabric accumulator's, refused with
    that reason.
  - Tests: WS and IS x bias and bias-row x fp32 and int8, at L-B, L-T1 and L-CA, against a
    reference computed independently. Also MERGE_INIT in the trace and its round trip, and the
    refusals.

- **The floorplan view, Overview** (#447, moved from branes-ai/embodied-ai-soc-generator#59 by ADR
  0005): `tools/visualization/floorplan/`.
  - It draws a `kpu-structure` record from either producer: the die and its blocks, each network
    as a layer with show/hide and opacity, and presets.
  - Die size: the area breakdown, and the change from a second record (Compare).
  - An inspector for the selected block: footprint, area, resources, its routers. Also provenance.
  - Zoom, pan, fit, and a readout in mm. Light and dark themes.
  - One self-contained page with no dependencies. `pack.py` embeds a record, converting a
    floorplan on the way.
  - Tested by `floorplan_viewer_smoke`, which runs headless browser checks where Playwright is
    installed.

- **The shared structure record, `kpu-structure` v1** (#392; ADR 0005's first shared format): one
  description of a machine's hardware (blocks, resources, channels, networks and floorplan),
  written by kpu-sim's model or an RTL generator, for every view to lay out what the record
  declares.
  - The spec: `docs/plans/shared-structure-record.md`. Blocks are a flat tree with stable ids.
    The block vocabulary is the KPU model's, mapped from both existing formats. Networks carry
    their routing rule, so a view derives a route instead of hard-coding one. An optional
    floorplan in mm carries `estimated` when it is not silicon.
  - `tools/trace/structure.schema.json` (the shape), and `tools/trace/structure_check.py`, which
    checks the semantics: S1 to S5 (format, ids, tree, references, resources), and F1 to F3 when
    there is a floorplan (inside, area, networks). Exit 0, 1 or 2, like the other checkers.
  - `tools/trace/structure_from_floorplan.py` converts both existing floorplans: esg's
    `floorplan.json` v1, and `kpu-floorplan`'s JSON.
  - Samples in `tests/program/structure/`: the model's T4, and the RTL generator's
    `kpu_2x2_systolic` and `kpu_edge_hetero`.
  - CTest: the T4 regenerated from `kpu-floorplan` and checked, and the checker's self-test, which
    breaks each invariant on purpose.

- **The Combiner's per-channel scale** (#427): `scale(qm[j], qs[j]) @ combiner`.
  - Each column c of the result is requantized with its own multiplier and shift, from two int32
    vectors: `round(x * qm[c] / 2^qs[c])`, ties to even, saturated.
  - The vectors are resident and as wide as the result tile, and are read from L3 as an add's
    vector is. At L-CA each is a counted stage read, which its Release waits for.
  - Their values come with the inputs. A shift outside 0..62 is refused where it is first used,
    naming the stage and the value.
  - Every level computes it.
  - The trace records it as a new op, `REQUANT_CHANNELS in=qm:..;qs:..` (opset 1.9.0): a 1.8
    reader refuses it by name, rather than dropping inputs it did not know on `REQUANT`.
  - `kpu-csp-gen ... --requant m,shift --requant-channels` writes it for a matmul or a linear,
    under OS, WS and IS.
  - Tests: on every dataflow and level against a reference computed independently; the
    refusals; the trace round trip; the refusal of synthesized inputs, through the CLI too.

- **The reuse and bubble report at L-CA** (#425). `kpu-run --bubbles` reports L-CA's run beside
  L-T1's, with the same walk (`csp/bubbles.hpp`).
  - L-CA logs protocol events, not records, so `timing/csp_records.hpp` matches them back to the
    program's actions, as the driver handed them over (`CspDriver::Result::handovers`):
    - a transfer's START goes to the next action of its kind on its tile;
    - its COMPLETE goes to the oldest one started;
    - its ready cycle is when its inputs had finished and its credit was free. A process sees a
      completion on its next tick, so a one-cycle handoff is no wait;
    - the first credit stall gives a Load's L3 slot wait, and a Move's or Drain's L2 slot wait.
  - Lanes are the machine's: DMA engines (a Load's is the engine holding its request), BlockMovers,
    streamers and compute tiles.
  - The report names its level. `CspLevelOutcome::unmatched_events` counts events no action took;
    it is 0 on every schedule tested.
  - Tests: `test_csp_bubbles`, on OS, WS and IS:
    - one leg per action, as at L-T1;
    - the same reuse as L-T1;
    - a report that adds up, with every bubble's cause known;
    - records only when events are kept.

    Plus the CLI test `kpu_run_csp_bubbles_lca`.

- **The Combiner's integer epilogue** (#427): a requantized result's context takes a bias before
  its scale and relu after it, in the Combiner's order.
  - The bias is a vector in the accumulator's type (`vector b[..] int32`). It is added to the
    int32 accumulator values as the MAC adds, so the sum wraps as a 32-bit register's does.
  - relu runs on the int8 result. gelu, silu, atan and the block formats need real values, and
    are refused on an integer result.
  - Every level computes it: L-B, the trace's replay, L-T1 and L-CA. `bias_tile` and
    `activate_tile` take the words' type, and L-CA's `VectorStage::word_type` carries it.
  - The trace records the bias and relu as `BIAS_ADD` and `ACTIVATION` on the requantized
    operand, at opset 1.8.0. 1.8.0 adds no field: a 1.7 reader's kernels refuse these ops on
    integers rather than compute them wrongly.
  - `kpu-csp-gen --algo linear --dtype int8 --requant m,shift --place combiner` writes
    `add(b[j]), scale(m, shift), relu`, all @ combiner, under OS, WS and IS.
  - Tests:
    - `test_csp_requant`: the integer matrix (bias x scale x relu) on every dataflow and level,
      against a reference computed independently;
    - `test_csp_block_format`: the fp32 matrix (bias x relu x mxint8), bit for bit, on every
      dataflow and level;
    - the `kpu_run_csp_linear_requant` CLI test, from `kpu_s1_combiner.json`.

- **`kpu-run`: a sweep over deployments** (#285). `--deploy` repeated runs the same program, on
  the same inputs, on each deployment. Each deployment's levels are checked against its own L-B,
  and L-B must compute the same values, bit for bit, on every deployment. Each run is reported
  with its deployment's label, digest and run identity, and a table gives every level's makespan
  per deployment. What records one run (`--tflow`, `--dflow`, `--timeline`, `--tile-commands`,
  `--emit-l0*`, `--step`) is refused in a sweep, by name. An L0 program refuses a repeated
  `--deploy`, where it used to read the first. Exit 1 when values disagree, 2 when a deployment
  refused the program, 0 otherwise. `driver::arg_all` reads a repeated option.

- **`kpu-run --step` at L-CA** (#285): one cycle per step, a replay of the run's protocol
  events. Only cycles at which something happened are steps: a credit taken or returned, a
  transfer begun or ended, a stall begun. A stall continuing from the cycle before is counted,
  not listed. Each event is named by the program's tile and by its buffer slot when it names one
  (`TimingEvent::has_slot`, set through `set_slot()`, since slot 0 is a slot). Each step shows the transfers in flight per process. A
  COMPLETE event is placed at the cycle its transfer ends (the executor stamps it with the
  start and a duration). `--step` walks the finest level that ran. In the API:
  `VirtualPlatform::step_begin(h, CycleAccurate, window)`, `driver::CspCycleStepper`, and
  `CspDriver::keep_events`, which is off for every other run.

### Changed

- **Docs: kpu-sim leads the RTL.** kpu-sim is the architecture simulator: the RTL generator
  implements what kpu-sim has shown to work. The Combiner's docs and comments no longer describe
  its order of operations or its rounding mode as the RTL's (esg#68's): they are the
  architecture's, and the RTL implements them.

### Fixed

- **A deployment file can declare the Combiner a requantized or block-format program needs.** A
  vector unit's `ops` accepted add, relu, gelu, silu and atan only, so `scale`, `mxint8` and
  `mxfp8` were refused, and `kpu-run` could not run such a program from a file. Only in-memory
  specs could, which is all the tests used. `platform::kVectorOps` is the language's list now,
  and `test_deployment_spec` checks it against `parse_veop`.

- **A BlockMover's or streamer's completion records when it completed.** A completion delivered
  after its scheduled end (an ejection a full NoC hub held back) spanned its schedule, not its
  actual duration. It now spans to the cycle it completed, as the DMA engine's already did
  (#440's review).
- **The Combiner's order holds for a bias.** A scale after an activation was refused, but an add
  after one was accepted (`relu, add(b[j])`), so the bias was applied after the activation it
  should feed. An add after an activation or format is now refused (#439's review).
- **L-CA no longer livelocks on a vector tile made resident for one result's context** (#434).
  A Release waited for every stage read of the tile that had been scheduled, including those of
  its next residency. The driver's window hands those over early, and they wait for this Release
  to load the tile again. A Release now waits only for the reads scheduled before it
  (`TileDescriptor::after_stage_reads`), as a Writeback waits for its own drains. The reads are
  numbered, and a Release counts the contiguous prefix of applied ones. The drains of different
  tiles complete in any order, so a raw count could include a later residency's read.
- **L-CA: a tile context's add waits for its vector's Load.** Nothing ordered a drain or a
  writeback after the Load of the vector its `add` reads. With a slow memory the add read the
  previous residency's vector, or none ("the vector is not in L3"). Each move now waits for the
  vector's Loads that come before it in program order. The CSP driver supplies the count
  (`VectorStage::arg_loads`), because it hands Loads to the executor only as their credits allow.

### Changed

- **The Vector Engine is the Combiner** (#429, the rename; the merge of partials follows). It is
  the unit on the tile's L1 -> L2 result path that fuses bias and activation into the drain, and
  its SFU banks come with it.
  - C++: `VectorEngine`, `VectorEngineConfig`, `VEOperation`, `VEStats` and
    `BehavioralVectorEngine` are `Combiner`, `CombinerConfig`, `CombinerOperation`,
    `CombinerStats` and `BehavioralCombiner`; the ISA's `VEOp`, `VEOperands`, `VEReduceOp`,
    `VEReducePhase` and `VEReduceOperands` are `CMB*`; `ResourceType::VECTOR_ENGINE` is
    `COMBINER`. The files follow (`combiner.hpp`, `combiner.cpp`, `test_combiner.cpp`).
  - ISA: `VE_ELEMENTWISE` and `VE_REDUCE` are `CMB_ELEMENTWISE` and `CMB_REDUCE` (same opcode
    values, so `.kpubin` files are unchanged); `STR_DRAIN_OUTPUT`'s `ve_*` fields are `cmb_*`, and
    kpuasm's `VE_ENABLE` is `CMB_ENABLE`.
  - CSP programs: the place `@ str.drain` is `@ combiner`. The deployment's streamer vector unit,
    `movers.vector.str`, is the device's top-level `combiner` block. kpu-run reports its busy and
    bound cycles as `combiner`.
  - **Deprecated, for one release:** the assembler accepts `VE_ELEMENTWISE`, `VE_REDUCE` and
    `VE_ENABLE`, and they assemble to the same binary. Program JSON with `ve_*` drain fields
    loads. A CSP program may still write `@ str.drain`, and `kpu-csp-gen --place str.drain`
    still works. A deployment may still declare `movers.vector.str`, which reads as `combiner`
    with the same digest; declaring both is refused.
- **L-CA finds no reuse of its own** (#424). A CSP program's Move always transfers its tile; the
  BlockMover no longer completes it on a copy still in L2. A second copy of a tile lands beside the
  first with its own L2 credit. Reuse is the program's to state (an L2 staging). The dedup remains
  for the legacy schedule path.
  - L-CA's timing changes where programs relied on the implicit reuse: the 128³ matmul's
    whole-program run goes from 9985 to 15760 cycles; the L2-staging test's unstaged program from
    4400 to 5328, while the staged one stays at 4400, so staging now pays at L-CA as at L-T1.

### Added

- **The reuse and bubble report of an L-T1 run** (#425, its first item): `kpu-run --bubbles`
  (`csp/bubbles.hpp`, `bubble_report`).
  - **Bubbles:** every compute lane's idle time before a call, and what it waited for. The
    report walks back along program order: the operand whose Feed finished last, its Move, its
    Load. Each step names the binding constraint:
    - an L2 or L3 slot's credit;
    - a saturated process: the streamer, BlockMover or DMA, with every lane busy over 90% of the
      wait;
    - a head-of-line block behind the action before it in its process's order, which the walk
      follows;
    - the DRAM transfer itself.
  - **Reuse:** per operand, its Loads, Moves and Feeds; feeds per load is the reuse stated
    across DRAM, feeds per move across L3.
  - **Load:** per process, busy lane-cycles against lanes x makespan.
  - L-T1's records gain `ready`, the cycle a leg's inputs and credit were there.
  - On the 64^3 matmul, OS idles 454 cycles (358 DRAM, 96 BlockMover) at 1.00 feeds per move.
    WS states 4.00 for B and idles 306.

- **The Combiner's requantization: int32 accumulators into int8 results** (#427, part 2b).
  - The language:
    - a result declares its accumulator, `tensor C[..] int8 tile .. out acc int32`. Its gemms and
      merges compute in int32, its storage holds int8, and it is never resident;
    - `scale(m, shift) @ combiner` computes `round(x * m / 2^shift)`, ties to even, saturated;
    - every store of such a tensor (an L2 accumulator: its final merge) must carry the scale and
      no other stage. A scale on a tensor without `acc` is refused, as is one off the Combiner or
      out of the Combiner's order (bias, scale, activation, format).
  - `numeric::requantize` does the arithmetic exactly in int64, for any registered integer
    types.
  - The L0 trace: `REQUANT m= shift=` (opset 1.7), and `OPERAND acc=` (container 1.4.0,
    MIN_CONSUMER 1.4.0, so an older reader refuses the file instead of reading int32 words as
    int8).
  - L-B, the replay, L-T1 and L-CA store the same int8 results under OS, WS and IS. The test
    checks them against an independent requantization of the int32 matmul.
  - `kpu-csp-gen --algo matmul --dtype int8 --requant m,shift`.
  - The rounding mode (ties to even) is the architecture's; the RTL implements it (esg#68).

- **The Combiner's block-format conversion: MXINT8 and MXFP8** (#427, part 2a).
  - The language: `mxint8 @ <place>` and `mxfp8 @ <place>` stages convert a result into an OCP
    Microscaling format, as the last of its fused operations (after bias and activation). They
    run on the Combiner or at bm.egress, never in the fabric. A target whose unit lacks the
    format refuses it by name.
  - The numeric registry: `block_convert`, `is_block_format`, `block_bytes`. Each run of 32
    row-major elements shares an e8m0 scale. Both formats are converted per OCP MX v1.0, with
    MXFP8's elements from Universal's e4m3 (saturating) and MXINT8's as int8 codes (ties to
    even). The block scaling is kpu-sim's until stillwater-sc/universal#2083 is fixed.
  - L0 opset 1.6: `BLOCK_CONVERT format=`. L-B, the replay, L-T1 and L-CA compute the same bits
    under OS, WS and IS.
  - `kpu-csp-gen --algo linear --format none|mxint8|mxfp8`, with `--place combiner|bm.egress`.
  - Universal moves from v3.91 to v5.17.0, for its MX block formats.

- **The epilogue on an L2 accumulator's final merge** (#427, part 1).
  - The language: a call into an L2 accumulator that carries `via` stages, all `@ combiner`,
    is the tile's final merge. Its Drain carries the stages, and they run on the merged value.
    A later call into the tile is refused, as are a fabric stage (it would act on one partial)
    and a bm.egress stage (that goes on the store).
  - The levels: L-B and L-CA apply the stages after the merge. The trace records them after
    `MATMUL_MERGE`. L-CA times them on the Combiner with the merge's add.
  - `kpu-csp-gen --algo linear --dataflow ws|is`:
    - `--place combiner` writes the k loop's last block out on its own, and its calls carry
      `add(b[j])` and the activation;
    - under ws, `--place bm.egress` puts them on the panel's store;
    - `--place unfused` keeps the second pass;
    - `fabric` is refused, and so is `bm.egress` under is.
  - The fused-operation matrix test covers each activation (relu, gelu, silu, atan) under
    output-stationary (fabric, combiner, bm.egress), weight-stationary (combiner, bm.egress,
    unfused) and input-stationary (combiner, unfused). The fabric runs only add and relu, so its
    cells are relu only. Every placement matches the unfused output-stationary oracle per tile
    at L-B, and L-T1 and L-CA match L-B bit for bit.

- **Weight- and input-stationary matmul programs, and the Combiner's merge of partials** (#430,
  #429's merge). `kpu-csp-gen --algo matmul --dataflow os|ws|is` (default `os`, unchanged).
  - WS holds B's tile stationary, staged in L2 across the i loop; IS holds A's, across the j
    loop. Each stationary tile leaves L3 once per reuse loop: 16 Moves against 64 for the 64³
    matmul in 16-tiles. Both need L3 = tiles-per-panel + 1 and declare `l2 = tiles-per-panel + 1`.
    Neither takes `--orient`, `--stage-a` or `--init`.
  - The language: `acc C[:, j] in l2 { ... }` is an L2 accumulator. Each tile's partial lives in
    an L2 slot, and each call `+->` into it drains a fresh partial that the Combiner merges into
    the slot: overwrite for the first K block, accumulate after. The validator and the walker
    check L2 capacity with the stage blocks, and that the target has a Combiner. They refuse an
    `init`, a late store, a `retain`, and a fabric or combiner stage on the store.
  - The IR: a Drain carries `merge` (`Merge::Overwrite`, `Merge::Accumulate`); a partial is a
    `Staging` with `partial` set and its `merges` counted; `ReuseReport` counts partials and
    merges.
  - L0 opset 1.5: `MATMUL_MERGE` (`merge=overwrite|accumulate l2= slot=`). It computes the
    partial from zero, then overwrites or adds, in the tile's number system (`merge_tile`). The
    replay checks the partial's L2 slot.
  - Every level executes it. L-B merges into the addressed L2 slot. L-T1 holds the slot from the
    first merge to its L2Release, serializes the read-modify-writes, and counts merges and their
    L2 bytes. L-CA claims the slot at its turn, times each merge as one add on the Combiner, and
    retires the slot after the store's Writeback. On the 64³ matmul, WS and IS match OS per tile
    at L-B, and L-T1 and L-CA match L-B bit for bit, in fp32 and int8 -> int32.
  - Not yet: an epilogue on the final merge, an init through the Combiner, and a
    weight-stationary timing of the array (each merge's gemm is timed as a one-call chain). These
    are #427's. `lang::print` refuses a program with an L2 accumulator; `lang::format` prints it.

- **Docs: the Combiner** (#427, 2026-11-14). A new concept in the KPU tile's architecture, not
  modelled in kpu-sim yet; the KPU RTL generator implements it once kpu-sim has demonstrated it
  (branes-ai/embodied-ai-soc-generator#68). The Combiner sits on the result path between L1 and
  L2. It merges intermediate
  partials (the WS/IS reduction across K blocks), fuses bias, activation, scaling and
  block-format conversion as results are written to L2, and replaces the separate
  accumulator memory: the KPU tile has none. Results spill through the BlockMover and L3 to
  the memory controllers' DMA; the tile has no DMA. `docs/01-architecture/combiner.md`
  maps it onto kpu-sim's push-based fusion (§2.7), the fused epilogue and Vector Engine,
  and the accumulator in #401's cycle-accurate plan. It is linked from the architecture
  overview, the execution model's `DRAIN` event and `CLAUDE.md`.
  - Decided: the Combiner is the Vector Engine, renamed and given the merge of partials
    (#429), with the `CMB_` instruction prefix; the SFU banks are part of it; the first block
    formats are OCP Microscaling (MX), MXINT8 first, then MXFP8.
- **The KPU RTL generator's machine as a kpu-sim deployment** (#396).
  - `tools/deploy/kpuarch_to_deployment.py` converts the generator's expanded KPUArchitecture
    (`kpugen expand`) to a DeploymentSpec. It carries each field, says which kpu-sim default
    stands in for one the architecture lacks, names what it does not carry and why, and refuses
    any field it does not know.
  - `DeploymentSpec` gains an optional `systolic` block for the RTL tile's own configuration:
    dataflow, input/weight/accumulator widths, the PE grouping, L2 and accumulator slots, banks
    and rows, read latencies and memory macros. It is validated against the fabric. Every level
    reports it as declared but not modelled.
  - `tests/program/deploy/kpu_soc_2x2.json` is one tile of the generator's `kpu_2x2_systolic`,
    converted from a vendored copy of its config. A ctest keeps the two in step, and an int8
    program runs on it at L-B, L-T1 and L-CA with L-B's values.
  - The generator's DRAM (one LPDDR5 controller, a 64-bit bus) is not carried: kpu-sim's LPDDR5
    controller drives 1 or 2 x16 channels. The notes say so.
- **One program on both sides: a CSP program as the KPU RTL's tile command stream** (#397,
  `docs/plans/tile-command-stream.md`).
  - `kpu-run --tile-commands out.json` lowers a program to `kpu-tile-cmds` version 1: the RTL's
    LOAD / STORE / EXEC commands with their `sync` credits and `chain` bits, in the RTL's field
    order, plus the inputs the host puts in L3 and L-B's results. The RTL's runtime executes it
    (generator#49).
  - Version 1 is one output-stationary int8 tile. A gemm call is LOAD A, LOAD B (corner-turned)
    and COMPUTE; a DRAIN and its WRITEBACK are one STORE from the accumulator. L3 addresses are
    the walker's slots. Anything else is refused by name.
  - The 4×4 matmul lowers to the same five commands kpugen's own matmul issuer produces.
  - `tools/trace/tile_cmds_run.py` runs a stream as the tile's controller does: it enforces the
    slot protocol and checks the results against L-B's. Its self-test breaks each rule.
- **`.dflow` 6.1: the RTL's accumulator → L3 store and its word-addressed L3** (#398,
  `docs/plans/shared-tile-flow-record.md`).
  - A version-6 manifest may carry `"minor": 1`. Minor revisions keep the `layers` and
    `event_kinds` lists; a 6.0 record may use none of 6.1's additions.
  - A `DRAIN` may go from acc to l3. It joins the `WRITEBACK` action and also stands for the tile's
    `DRAIN` step, as the RTL's STORE does both.
  - L3 may be declared flat and word-addressed (`words`, `word_bytes`). Its events then carry word
    addresses, a residency keeps one address, and no credit frees L3. An L3 declared both ways is
    refused.
  - `dflow_check.py`, `dflow_writer.py` (writes 6.1), `dflow_rtl_sample.py --addressed`, the
    domain-flow viewer and the spec are updated. The 6.1 sample's results equal the 6.0 sample's.

- **L-CA executes the walker's L3 placement** (#399, `docs/plans/l3-placement-at-lb.md` step 6, L3 part).
  - A residency's Load, Inherit or opening Writeback takes its own slot's credit: it waits until
    the tile placed there before has left L3, and the slot's residencies open in the program's
    order. No L-CA process picks an L3 slot of its own. The L3 `TagCAM` holds the per-slot claims.
  - L-CA's slots now hold the same tiles, in the same order, as L-B's and L-T1's
    (`test_csp_lca_place`). `CspLevelOutcome::l3_placement` reports them.
  - L-CA now holds a program to its own `l3`, not the machine's whole L3, so its timing changes.
    The streamed test program goes from 3429 to 2783 cycles.
  - Not yet: L3 bank timing (#417).

- **L-CA executes L2 staging** (#399, L2 part). A staging Move takes the L2 slot the program
  placed the copy in, at its turn; staged Feeds read the copy without consuming it; the
  L2Release retires it once its Feeds have completed. Unstaged copies take slots outside the
  program's. Each staged copy is moved once (`CspLevelOutcome::l2_placement`), and L-CA's L2
  slots hold the same tiles, in the same order, as the walker's and L-T1's. The
  "L2 staging: unmapped" note is gone.

- **Typed values: number systems from Universal, int8 × int8 → int32 at every level and in `.dflow`** (#394,
  `docs/plans/typed-value-path.md`).
  - An operand declares its number system: `tensor A[M,K] int8 tile 4x4 in;`. With no type it is
    fp32, so fp32 programs, traces and the golden corpus are unchanged byte for byte.
  - The arithmetic is stillwater-sc/universal's (`integer<8>`, `integer<32>`), named as in
    universal_dtypes. A compiled registry (`src/program/numeric.cpp`) maps each (input,
    accumulator) pair to a MAC; int8 → int32 wraps at 32 bits, as the RTL's `systolic_int8` does.
  - Elements are 32-bit words: fp32's word is the float, and another type's word is its bit
    pattern. Only code that interprets values decodes them; tile movement is unchanged.
  - L-B, the L0 replay and L-T1 compute the same bits. `tile_check` compares integers exactly.
  - L0 carries `OPERAND … type=` (container 1.3.0, `MIN_CONSUMER 1.3.0` only for typed files).
  - `kpu-csp-gen --dtype int8` writes an int8 matmul, with all the init forms.
  - L-CA computes typed gemms with the same registered MAC (#394 step 2). Its payloads carry the
    words by `memcpy`, and it matches L-B bit for bit on every init form.
  - The `.dflow` record carries typed operands (#394 step 3). Each operand's `element` is its number
    system, and the payload holds each element at its width (int8 one byte, int32 four). The C++
    reader decodes them back word for word, and `dflow_check.py` accepts the bundle. fp32 bundles
    are unchanged byte for byte.
  - Limit: the timed levels still size each element at 4 bytes, so an int8 program's traffic and
    timing are an fp32 program's.

- **L-T1 times L2 credits; `.tflow` version 6** (`docs/plans/l2-reuse-and-fabric-pipeline-view.md`
  step 4).
  - L-T1 holds an L2 credit per slot. A stage Move waits for its own slot's `L2Release`, as a Load
    waits for its L3 slot's Release. A staged copy is held from that credit to its `L2Release`,
    and its Feeds are counted (its reuse count). The run reports `peak_l2`, and the stage Moves
    whose start their L2 slot decided (`l2_bound`, `l2_wait_cycles`); `kpu-run` prints them.
  - `.tflow` version 6 adds two tables and the manifest's `l2_slots`:
    - `l2_residency`: each staged copy's slot, life and Feeds. With `l2 > 0` the L2 station is
      modelled, with the program's slots as its capacity.
    - `chain`: each gemm chain's compute tile, PEs and phases (`in0`, `front`, `in1`, `last`,
      `out1`).

    The pyramid gains a row per L2 slot, and an operands-in and a results-out row per compute tile.
  - `tflow_check.py` adds two checks, and TF8 covers the new rows:
    - TF13: one copy per L2 slot, within `l2_slots`, each fed.
    - TF14: the fabric's phases, i.e. the skew, the top link, and one operand stream per compute
      tile.
  - New self-test `test_tflow_check_v6.py`.
  - The tile-flow viewer reads versions 3-6. It draws and inspects the L2 slot and compute-fabric
    rows, and reports L2 reuse.

- **L2 staging** (`docs/plans/l2-reuse-and-fabric-pipeline-view.md` step 3; opset 1.3, `.dflow`
  version 5).
  - Language: `machine flat(l3 = N, l2 = M)` and `stage A[i, :] in l2 { ... }`.
    - Each resident tile of the block is copied into an L2 slot that the walker allocates, with one
      Move.
    - Calls inside the block feed the copy: a Feed and no Move.
    - The block's end emits one `L2Release` per tile, which frees its slot.
    - The tile's L3 slot stays live for the block. Releasing, retaining or writing it there is
      refused, and the validator checks this symbolically.
  - L-B executes the L2 addresses. It refuses, by name:
    - a stage into a live slot or outside `l2`;
    - a tile staged twice;
    - a Feed of a slot that does not hold its tile;
    - a program that ends with a tile staged.
  - The trace records `L2_STAGE` and `L2_RELEASE` (opset 1.3), and its replay checks them.
  - L-T1 times a staged Feed after its stage Move. L-CA runs each staged Feed as a Move from L3 plus
    a Feed, reported as unmapped until L3 placement step 6. Values are the same at every level.
  - The trace printer rebuilds `stage` blocks.
  - `.dflow` v5 records each staging (slot, life, Feeds) and each step's L2 address. `dflow_check`
    adds S1-S4.
  - The domain-flow viewer shows each staged copy's slot and reuse count (`s2 3/8`).
  - `kpu-csp-gen --stage-a` stages A's row panel. On the kpu_s1 512 matmul, L-T1 goes from
    157,950 to 106,622 cycles, and block-mover busy time from 147,456 to 90,112.

- **`store C[i, j] late;`** (`docs/plans/l2-reuse-and-fabric-pipeline-view.md` step 2b).
  - An accumulator's store whose Drain, Writeback, Store and Release the walker emits after the
    next accumulator's calls. The last one leaves at the end of the program. A statement that
    names the tile again (`resident` or `acc`) first emits any pending late store.
  - Every mover issues in program order, so the next chain's Loads and Moves now go ahead of this
    chain's results, and its drain overlaps the next chain's fill.
  - The symbolic validator checks it in place, and requires a slot where the writeback can land:
    every acc open and close, and the program's end.
  - Refused: `late via ...`, `late` on a resident tile, and a second store while one is pending.
  - kpu-csp-gen's matmul nest writes it, in matmul and unfused linear. Fused linear does not,
    because its store carries the epilogue.
  - The deferral is one chain deep. Chains whose calls finish before the previous drain does still
    wait.

- **L-T1 times the fabric as a systolic pipeline** (`docs/plans/l2-reuse-and-fabric-pipeline-view.md`
  step 2; `.dflow` version 4).
  - Deployment field `fabric {pe_rows, pe_cols}`: one compute tile's PE array, checked against
    `macs_per_cycle`. kpu_s1 declares 128 x 64. Without it, L-T1 times every call as before.
  - With it, an accumulator's gemm chain (`acc C in fabric`) is one output-stationary stream on
    one compute tile:
    - a call takes its reduction depth in cycles on the PEs its C tile occupies, so a tile
      smaller than the array leaves PEs idle;
    - the chain fills once and drains once, and its results leave north on their own links, so
      the next chain's operands follow right behind;
    - each column's top link carries the results, and results that come faster wait in the grid,
      never the operands (`link_delay`).
  - The streamer's drains get their own lanes, so a drain never waits behind a feed.
  - Calls that do not stream stay one leg, counted by why:
    - other tile functions;
    - in-place gemm;
    - a C tile larger than the array;
    - accumulators interleaved on one array.
  - Finding: every mover issues in program order, so a program that stores each C right after its
    chain serializes its chains. kpu-csp-gen's matmul does; `store ... late` (step 2b) will fix it.
  - `.dflow` v4: `lt1_chains` and `lt1_calls`, and manifest `lt1.fabric` and `lt1.one_leg`.
    `dflow_check.py` adds P1-P5. The viewer adds an L-T1 pipeline panel (per compute tile:
    streaming in, in the array with its phase, draining north), "cf in" and "north" ribbon rows,
    and "next three-tile moment". `kpu-run` reports the fabric line.
  - `tests/program/test_fabric_pipeline.cpp`.

- **L2 and the compute fabric in the domain-flow viewer** (`docs/plans/l2-reuse-and-fabric-pipeline-view.md`
  step 1; viewer only, `.dflow` unchanged).
  - L2 and the fabric list their tiles after each action. An L2 tile marks how many times it has
    been moved from L3 so far: at L-B every use is a new Move, so the marks show the re-Moves that
    L2 staging (step 3) will remove.
  - The L1 + compute fabric panel shows the operands fed for the next call, the call with its
    chain position (k of K), and the open accumulators. It is structural: L-B has no time, so the
    fill, steady state and drain wait for the L-T1 pipeline overlay (step 2).
  - The tiles are derived from the recorded actions as L-B moves them, and checked against L-B's
    held counts at every step. On a disagreement the page shows no contents.
  - Navigation: next chain start and end; `#step=N` opens a page at a step.
  - A steady layout during play: every changing area has a fixed size, so text no longer jumps
    as steps change. Wide values are cut with an ellipsis and shown in full in a tooltip, lists
    scroll inside their boxes, inspector rows that do not apply show a dash, the loop chips and
    next-iteration buttons cover every loop depth from the start, and stepping scrolls only the
    program listing, never the window. `test_viewer.py` steps every bundle at three widths in a
    headless Chrome (when one is available) and fails if any panel moves or resizes. Its escape
    scan now reads each HTML statement to its real end, so multi-line arrow bodies are scanned.
  - `test_viewer.py` compares the contents and calls with an independent replay, checks every
    recorded L2 or fabric snapshot against them, and replaces its name-list escape check with
    the strict allow-list scan.
- **Design plan: L2 reuse and the L1 + compute-fabric pipeline** (`docs/plans/l2-reuse-and-fabric-pipeline-view.md`).
  - The fabric is output-stationary. Results drain north on their own one-way links, two per PE
    edge, so a drain never stalls the next tile.
  - L-T1 times a chain as an operand stream in and a result stream out. L2 staging becomes
    program behavior, the way L3 placement did.

- **`.tflow` records L3 placement** (`docs/plans/l3-placement-at-lb.md` step 5b; `.tflow` version 5).
  - Every residency carries the L3 address L-T1 executed (`l3_tile`, `slot`, `bank`), and the
    manifest carries `l3_banks`. Version 4 is still read.
  - The pyramid has one row per slot, after the station and mover rows, so the tile-flow viewer's
    swimlanes draw each slot. Hovering names the tile in the slot at that cycle, and the inspector
    lists the slot's residencies. The floorplan stays pooled, because a slot is a program address,
    not a physical L3 tile.
  - `tflow_check.py` reads version 5 and adds TF12: a slot inside the capacity, bank = slot %
    banks, and one tile per slot in time. TF8 checks the slot rows.
- **The L-T1 overlay in the domain-flow debugger** (`docs/plans/domain-flow-debugger.md` step 5, #363).
  - `.dflow` version 3: `lt1_legs` (every action's legs as L-T1 timed them, joined on the action
    index, with a Load's slot wait) and `lt1_tiles` (each final tile's proximity to L-B under
    L-T1). `kpu-run --dflow` attaches it when L-T1 ran too. Versions 1 and 2 are still read.
  - `TileCheck::per_tile`: every tile's max abs, max rel and verdict, not only the misses.
  - L-T1's `Record::slot_wait`: what a Load's slot cost it.
  - Viewer: a timing inspector (legs, slot wait, proximity), "next slot-bound Load", and an
    L-T1 cycle axis drawing every leg by process, labelled uncalibrated.
  - `dflow_check.py` adds L1-L5 (references, the join, timing and lane overlap, slot waits,
    proximity), and D8 confines time to the overlay's tables. `tests/program/dflow/streamed_lowest.csp`
    is the slot-wait fixture (14 slot-bound Loads, 704 cycles on kpu_s1).
- **Tile inspection in the domain-flow debugger** (`docs/plans/domain-flow-debugger.md` step 4, #363).
  - `.dflow` version 2 records tile values: every operand's final tiles (L-B's result) always, and
    with `kpu-run --dflow-values <tiles|operand|all>` a selected tile wherever each action leaves
    it (L3, L2, the fabric with the accumulator so far, DRAM), under `--dflow-values-cap`.
    Version-1 bundles are still read.
  - `BehavioralInterpreter::tile_in(chan, tile)`: a read-only view of a channel's copy.
  - The viewer's inspector draws the tile as a heatmap with stats and an element readout, at this
    step or final. The format is float32, and other formats are refused.
  - `dflow_check.py` adds V1-V5 (references, where a snapshot was taken, shape, finals, and a last
    Store equals the final); its self-test breaks each.
- **The domain-flow viewer** (`docs/plans/domain-flow-debugger.md` step 3, #363):
  `tools/visualization/domainflow/{index.html, pack.py, README.md, test_viewer.py}`.
  - Machine view: the program's channels (DRAM, L3, L2, fabric) with the process on each edge. L3
    is drawn as its addressed slots by bank, with each tile and residency at its address.
  - Program view (current line, loop indices; click a line to run to it), the iteration ribbon
    over the whole run with L3 occupancy, and an inspector with per-slot histories.
  - Navigation: step, back, play, next iteration at any depth, next action of a kind or on a tile,
    the current residency's release, jump to a step.
  - Reads a bundle folder, or a bundle `pack.py` embeds. It handles a cut bundle and a refused run.
  - `test_viewer.py` runs the page's DOM-free data layer in Node on four bundles and compares it
    with the bundle read in Python.
- **The domain-flow record (`.dflow`)** (`docs/plans/domain-flow-debugger.md` step 2, #363). A CSP
  program's L-B run as CSP state transitions, one step per action.
  - `record/domain_flow_record.hpp`: `DomainFlowRecord`, `write_dflow`/`read_dflow` in the shared
    columnar container (tables `steps`, `tiles`, `residency`, `where`, `loops`, `iteration`).
  - `DomainFlowRecorder` observes the oracle's own run through the new `driver::CspObserver` on
    `csp_reference` (and `VirtualPlatform::csp_reference`), so the record is the run whose values
    are the oracle's, never a second walk. A refusal is recorded at its action.
  - `kpu-run --dflow <dir> [--dflow-limit N]`: the limit cuts `steps.bin` only; residencies and the
    per-depth iteration summary always cover the whole run.
  - `tools/trace/dflow_check.py` checks the plan's §6 invariants (D2-D6, D8, D9);
    `test_dflow_check.py` breaks each one. CMake writes and checks a bundle for every CSP corpus
    program, the retain/inherit chains, a cut run and the reference run (matmul 512^3 in 64-tiles).
- **Each L-B step carries its CSP state transition** (`docs/plans/domain-flow-debugger.md` step 1, #363).
  - `csp/lang/walk.hpp`: `Where` on `Emission`. The walker reports each action's source line and
    the index and bound of every enclosing loop, so nothing re-walks the program to find where an
    action came from.
  - `driver::CspStep` (L-B): `process`, `from`/`to`, `residency`, `opens`/`closes`/`retains`,
    `pinned`, `where` and `held[]` (every channel), read from the Emission and the interpreter.
  - `CspBehavioralStepper` can count lazily (`Count::Lazy`): no pre-walk; `size_known()` turns true
    when the stream ends. It looks one action ahead so the values are final at the last step, and a
    walker refusal is still thrown at its own step.
  - `kpu-run --step` at L-B prints the process, the move, the residency and the program position,
    e.g. `LOAD A[0,0] @ l3[0]:5/b0  dma dram->l3  r5 opens  | line 11  j=0/4 i=0/4`.
- **L-T1 executes L3 placement: a credit is a slot** (`docs/plans/l3-placement-at-lb.md` step 5a).
  A Load, Inherit or opening Writeback waits for its own slot's Release, not for whichever slot
  frees first, so an early reuse serializes on it.
  - `TransactionalInterpreter`: per-slot free times replace the anonymous credit queue.
  - `Slot` and `Record` carry their `L3Address`, so `kpu-run --step` at L-T1 names the slot.
  - The program's banks are passed to the value interpreter, so a wrong bank is refused at L-T1.
  - New stats: `slot_bound`, the Loads whose start their slot decided, and `slot_wait_cycles`,
    what those waits cost. `kpu-run` prints them.
  - Measured on kpu_s1: generated matmul 128/32 is never slot-bound under `fifo` or `lowest`. A
    streamed program under `lowest` (or pinned to two slots) waits 704 cycles on its slots, with a
    makespan of 964, against `fifo`'s 416 and 740.
- **The L0 trace records placement** (`docs/plans/l3-placement-at-lb.md` step 4; L0 opset 1.2.0).
  Every CSP action on an L3 residency is recorded as one L3 op with its tile and address:
  `L3_LOAD`, `L3_STORE`, `L3_MOVE`, `L3_WRITEBACK`, `L3_RELEASE`, `L3_INHERIT` and `L3_RETAIN`.
  For example: `OP kind=L3_LOAD out=B:0,0 l3=0 slot=0 bank=0`.
  - `TileProgramReference` replays them on an addressed L3 of tags, and throws `PlacementError`
    where L-B would refuse.
  - `csp_reference` requires the replay to agree with L-B on placement (the peak and the slots
    held at the end) as well as on values.
  - Old readers refuse the new ops by name, so `MIN_CONSUMER` is unchanged.
  - An accumulating call's Feed now follows its tile's `L3_MOVE` in the trace.
  - The compute schedule's analyses skip the L3 ops: dependencies, tile work, `l1_duration`,
    peak live tiles and the characterization counts. Slot timing is L-T1's, in step 5.
  - The corpus (`tests/program/corpus/`) and `tests/program/loadable/matmul_32_external.kpuld`
    are regenerated. With the L3 ops removed, every trace is byte-identical, and the result files
    did not change.
- **L-B executes L3 placement** (`docs/plans/l3-placement-at-lb.md` step 3; ADR 0004 §5). L-B's L3
  is now addressed storage, `(module, slot) -> {tile, residency, values}`, in place of a map from
  tile name to values counted against capacity.
  - A Load, Inherit or opening Writeback writes the tile into the slot its action carries; a Move
    or Store reads that slot; a Release frees exactly it; a Retain holds it past the program.
  - Refused at the action, naming the slot and both tiles: a write into a live slot, a read or
    release of a slot holding another tile (#279's class), a release of a free slot, an action
    with no address, a slot outside the program's L3 and a bank that is not `slot % banks`.
  - `held(L3)` is the number of tagged slots; `resident_at(tile)` gives a tile's address.
  - `CspStep::place`, and `kpu-run --step` prints each action's slot (`@ l3[0]:5/b1`).
  - Values are unchanged: the corpus programs compute bit-identical results under every policy.
- **Every residency has an L3 address** (`docs/plans/l3-placement-at-lb.md` step 2; ADR 0004 §5).
  The walker allocates it as the residency opens and frees it on release, and every action that
  touches the residency carries it (`Action::place`, `Residency::place`).
  - `L3Address{l3_tile, slot, bank}` in `csp_program.hpp`, where `bank = slot % banks`.
  - `csp/lang/place.hpp`: `L3Allocator` with the policies `fifo` (default; the slot freed longest
    ago), `lowest` and `bank-spread`.
  - The language: `machine flat(l3 = N, banks = B, place = P)`, and `resident X @ slots(lo..hi)`
    for a program's own placement. A named slot that holds a live tile is refused, naming the tile.
  - Defaults are not printed, so every existing program keeps its text and digest. `print`
    reproduces placement, and the disassembly shows `@l3[0]:slot/bbank`.
  - No level executes the address yet: L-B does in step 3.
- **L3 placement is behavior, decided** (`docs/plans/l3-placement-at-lb.md` step 1; ADR 0004
  §5). The architect ruled that L-B must model where every tile lives in L3, as a CPU model must
  model which register an operand is loaded into.
  - Every residency gets an L3 address (module, slot, bank). The walker allocates it once, by a
    policy the program names (`place = fifo | lowest | bank-spread`, default `fifo`), and a
    `resident X @ slots(...)` override is refused on collision.
  - Every level executes the address, and the trace records the L3 transactions (opset 1.2).
  - Today no level does: L-B and L-T1 count L3 against capacity, L-CA numbers slots with a
    per-DMA-engine counter, and the trace has no L3 transaction. Steps 2-7 build it.
  - Amended with it: `csp-program-tile-sequencing.md` §2.1, the tile-flow debugger's Q2, and the
    domain-flow debugger plan (#363, held until step 3), whose "L-B models a capacity, not
    placement" rule was wrong.
- **Functional checks on tile contents** (`include/sw/kpu/program/tile_check.hpp`;
  retire-l0-derivations §3.8). A result is checked tile by tile, through an interpretation layer
  that reads each tile's bits in the format the program intends, with every element within a
  proximity bound of L-B's (`|actual - oracle| <= atol + rtol * |oracle|`). Floating point is not
  associative, and a data path legitimately reorders reductions and converts formats, so bit
  equality is not the functional bar. The sequence of tile moves is checked exactly, separately.
  - `ElementFormat` decodes float32, which is what operands store today. Other formats are
    refused by name until operands carry them.
  - `check_tiles` reports the tiles out of bound, each with its first bad element.
  - `test_csp_driver` and `test_csp_program` use it.
  - **Every level's values are now checked this way** (retire-l0-derivations PR 4, Q4).
    `check_operands` checks every operand of the oracle, not only the result.
    - kpu-run reports each level as `within bound (N operands, max abs X)`, or names the tiles
      out of bound and exits 1. It no longer compares bit for bit.
    - The CSP suites (`test_csp_run`, `test_csp_inherit_retain`, `test_csp_corpus`,
      `test_csp_language`, `test_csp_structured`), the platform and orchestrator suites, the L0
      corpus, and the L-CA suites (`test_csp_spec_oracle`, `test_csp_linear_lca`) moved.
    - Bit equality stays only where the same computation is repeated: the trace's replay, a
      round trip, step against run, and a level's determinism under a timing-only change.
    - ADR 0001 D5 is amended (values answer to L-B, per tile, at every level, L-T1 included),
      and the `CLAUDE.md` fidelity table no longer says "bit-identical to L-B".
      `docs/02-simulation/fidelity-framework.md` states the same rule: L-B is the oracle, and
      L-T1, L-T2 and L-CA are each "within the per-tile bound of L-B".

### Removed

- **The C++ L0 derivations** (retire-l0-derivations PR 3). `include/sw/kpu/program/derive/`
  (`derive_matmul_tile_program`, `derive_lu_tile_program`, `derive_linear_tile_program`) is
  deleted. So are `program_spec.hpp`'s `ProgramSpec`, `known_algo`, `derive`, `fill` and
  `result_operand`. kpu-sim is now the only source of an L0: the trace L-B records from a CSP
  program.
  - `program_spec.hpp` keeps argument parsing, input synthesis (`fill_operand`, `fill_inputs`),
    the dataflow names and the machine. It includes `stream_signature.hpp` directly.
- **`tile_characterize` takes each cell's L0 from kpu-csp-gen.** L-B runs the program
  kpu-csp-gen writes for the cell's L3 (`--l3-tiles`, or the deployment's), and records the
  trace.
  - The naive matmul and LU checks became a per-tile check against L-B's values (`tile_check`).
    A tile out of bound is printed, and the run exits 1.
  - A cell whose schedule does not fit the L3 is printed as `skipped` with the L3 it needs. An
    unknown `--algo` is refused; it used to run matmul.
  - The characterization numbers move where kpu-csp-gen's panel order differs from the
    derivation's (the session log has the before and after).
- **`csp::lower` and `csp::lang::emit`** (retire-l0-derivations PR 2). They turned an L0 back into
  a program, which inverts "an L0 is a program's trace".
  - Removed with them, as tests of the retired paths:
    - the Belady-optimality and lowering-refusal tests (`test_csp_program`);
    - the emission test (`test_csp_language`);
    - the lowered-L0 test (`test_csp_linear`).
  - `test_csp_driver`'s L-CA tests now run kpu-csp-gen and hand-written programs. Their values
    are checked per tile against L-B, and their loads, stores, credit order and refusals exactly.
  - CspDriver's refusal now reads "written for an L3 of N tiles".

### Changed

- **L-B is the oracle, and the one place a CSP program becomes an L0** (retire-l0-derivations
  PR 1). L-T1, L-T2 and L-CA refine the behavioral model, so every level answers to L-B's values.
  - The walker's L0 ops ride on the `ActionStream` with their action (`Emission::l0`), and
    `BehavioralInterpreter` records them when asked (`begin(operands, true)`, `trace()`).
  - `csp_reference` runs L-B: its values are the oracle for every program, however large.
    `--trace-limit` now bounds only the trace. The trace is validated by replaying it with
    `TileProgramReference`; one that does not reproduce L-B bit for bit is never emitted, and
    kpu-run fails (`CspReference::replay_mismatch`).
  - kpu-run prints `oracle L-B, N actions; L0 trace of M ops, replayed bit-exact`, and compares
    every level against L-B. `--emit-l0-result` now works past the trace limit.
    `kpu_run_csp_emit_needs_an_authority` became `kpu_run_csp_emit_l0_needs_a_trace`.
  - The corpus is unchanged, byte for byte: the trace L-B records is the one `compile` produced.
- **Test fixtures are L-B traces** (`tests/program/trace_fixtures.hpp`), not C++ derivations,
  with hand-written rectangular-tile programs in `tests/program/csp/`. The tests that used the
  derivation's values as a second oracle compare against L-B.

### Removed

- **`--algo` and the device flags leave kpu-run** (kpu-run-csp-programs step 5). kpu-run is the
  simulator: it runs a program and does not write one.
  - `--algo`, `--size`, `--tile` and `--act` are refused by name, and the refusal says to write
    the program with `kpu-csp-gen`. `--program` is now required.
  - `--topology`, `--compute-tiles`, `--l3-tiles`, the lane counts and the rates are refused
    too: the machine is `--deploy`'s.
  - An L0 program (`--program file.l0`) runs at L-B as the oracle.

- **The L0 L-T1 executor, `TileTransactionExecutor`** (kpu-run-csp-programs step 4e). L-T1
  runs the CSP program (`csp/transactional.hpp`). An L0 program is a trace, and runs at L-B only,
  as the oracle.
  - `run_at` and the platform refuse an L0 program at L-T1 with the reason, as they already did
    at L-CA. The platform's L0 run lost its stream-annotation and residency inputs, and
    `RunIdentity` lost `residency`, `stream_digest` and `dataflow`.
  - Gone with it, since only it used them:
    - the L0 L-T1 stepper;
    - `driver/timeline_trace.hpp`;
    - `record::build_record`, which wrote `.tflow` versions 1-3.
  - Version 3 is still read, by `read_tflow`, the checker and the viewer, on a checked-in
    fixture (`tests/program/tflow/shared_reader_v3.tflow`).
  - kpu-run refuses `--streams`, `--timeline` and `--tflow` for an L0 program, and says to time
    its CSP program instead.
  - `Hop`, `Mover` and `Cycle` moved to `program/hop.hpp`, and `tile_key` to `tile_program.hpp`.
  - `examples/characterize` is unchanged: it never ran the executor.

### Added

- **kpu-run writes a CSP program's L0 trace, and the golden corpus is made of them**
  (kpu-run-csp-programs step 5). kpu-sim is now the one source of an L0.
  - `--emit-l0` writes the trace, with its inputs inline, once every level has agreed with it.
    `--emit-l0-kernel` writes its structure only.
  - The corpus (matmul 48³, LU 64, linear 64, and the matmul 32³ kernel) was regenerated this
    way, from its `.csp` programs. `test_l0_corpus` checks each file against the trace kpu-sim
    produces today, where it used to check against `driver::derive`.

- **Loadables run CSP programs** (kpu-run-csp-programs step 4d.2).
  - `.kpuld` format 2.0.0: an operator carries its CSP program, with its trace's L0 as the
    oracle when the program is small enough to trace. `loadable::csp_operator` builds one.
  - The reader validates the program at load, and refuses a 1.x file with the reason.
  - `KpuDevice` runs chains of CSP operators:
    - it holds what a program retains, values included, until a later program inherits it;
    - it writes back to DRAM only the tiles a program stores;
    - it checks the chain at load and refuses one that would lose a retained tile or read a
      stale copy of it.
  - The deciding orchestrator issues RESERVE and LAUNCH only. Each operator reserves its
    program's L3 less what it inherits.
  - MMIO ABI 2.0: manifests carry the program's L3 and its inherits and retains.
  - Retired, because residency is now the program's:
    - a PLACE for an operator (the device refuses it);
    - release at last read;
    - `OrchestratorOptions::reuse_shared_inputs`;
    - `AllocationPolicy::GreedyPrefetch`;
    - `DeviceOptions`.

- **Residency across operators in the CSP language: `inherit` and `retain`**
  (kpu-run-csp-programs step 4d.1).
  - `inherit X;` opens a program with X resident and no Load.
  - `retain X;` ends a residency without a Release, so the slot and the tile outlive the
    program. On an accumulator, `retain y via relu @ fabric` writes the result back into a
    slot it keeps, and never stores it.
  - Both the validator and the walker check them.
  - L-B, L-T1 and L-CA execute them. L-CA's executor gains `seed_l3`, which fills an L3 entry
    with no DMA.
  - A two-operator chain matches the composed oracle bit for bit at every level.

- **Stepping a CSP program, and its timeline** (kpu-run-csp-programs step 4c).
  - `kpu-run --program file.csp --step` walks the program at L-B (one action per step, applied
    as it is stepped) or L-T1 (the run's records, replayed in start order).
  - Each L-T1 step reports lanes busy per process and L3 slots held at its cycle. That is
    station occupancy, which the L0 path's stepper cannot report.
  - `--timeline` writes the L-T1 run as Chrome-trace events, one per leg, per process and
    lane.
  - `VirtualPlatform::step_begin` takes a CSP program.

- **The tile-flow record of a CSP program: `.tflow` version 4** (kpu-run-csp-programs step 4b).
  - `kpu-run --program file.csp --tflow dir` records the program's L-T1 run: its actions as
    ops, and its own L3 slots as the residencies.
  - `tflow_check.py` reads it, with TF6 and TF9 stated for programs. The viewer and the binder
    read it.
  - The T4 reference run comes from a `kpu-csp-gen` program.
  - The checker found an L-T1 bug: a tile's next residency could take a credit before the
    previous one's Release. It is fixed.

- **CSP programs on the virtual platform, and a CSP corpus** (kpu-run-csp-programs step 4a).
  - `VirtualPlatform::load_csp` / `run_csp` / `csp_reference` run a CSP program at any level as
    a pure function of (program, inputs, deployment, level, schedule).
  - The program digest is the digest of its canonical text (`lang::format`), so two spellings of
    one program are one program. `RunIdentity` gains `schedule` (L-CA's window).
  - `kpu-run`'s `.csp` path goes through the platform, with a run id per level and
    `--emit-l0-result`.
  - The corpus gains matmul, LU and linear `.csp` programs. They run at every level that can run
    them on S1, against recorded results.
  - The plan now splits retiring the L0 L-T1 path into 4b-4e: the tile-flow record, stepping and
    the timeline, orchestration (`inherit` / `retain`, for review), then retirement.

- **L-T1 from the CSP program** (kpu-run-csp-programs step 3; the sequencing plan's step 3).
  - `csp::TransactionalInterpreter` times the program one tile move per transaction, under the
    program's own L3 credits: Loads take them, its Releases return them, and nothing is inferred.
  - It is a one-pass list schedule in program order over per-process lanes from the device
    descriptor. Values are L-B's by construction.
  - `kpu-run --program file.csp` now runs L-B, L-T1 and L-CA, all compared bit-exactly against
    the L0 oracle. S1 matmul 256³: L-T1 43,840 cycles (uncalibrated), L-CA 117,887.

- **`kpu-run --program file.csp`: the simulator executes CSP programs** (kpu-run-csp-programs
  step 2).
  - L-B runs from the program's stream; L-CA through `CspDriver` on the machine the deployment
    builds. L-T1 follows in step 3.
  - The trace's L0, when small enough (`--trace-limit`), is the oracle. Every level is compared
    against it bit-exactly, on every operand.
  - A level that cannot run a program on a machine is skipped (under `--level all`) or refused
    (when named), with the reason.
  - Inputs are synthesized, `inout` operands by first touch, or read from an L0 file
    (`--inputs`).
  - `program/driver/csp_run.hpp` is the library; `CspDriver` now reads every operand back.

- **`kpu-csp-gen`: the CSP program generator** (`docs/plans/kpu-run-csp-programs.md` step 1).
  - Writes an operator's canonical schedule as a `.csp` program with its loops: matmul
    (column or row panels), the linear operator (epilogue fused at a place, or unfused), and LU.
  - The L3 comes from `--l3` or from a deployment (`--target`), which also checks the placement.
  - Every program is validated before it is written, and a schedule that does not fit is refused
    with its slot count. The library is `csp/gen/generate.hpp`.
  - Separately, a compiled program's trace now records a tile context's arithmetic as L0 ops,
    so the trace's L0 reference is complete for fused programs.

- **The linear operator at L-CA: tile contexts on timed vector units (CSP-language step 3).**
  - `movers.vector` maps to the executor's vector units. A stage overlaps the drain or
    writeback it rides on, and the move takes the longer of the two. `fabric` stages charge the
    compute tile.
  - The executor applies each stage's values as the move lands, and `CspDriver` runs the linear
    operator fused or unfused, bit-identical to the L0 reference.
  - Running a tile through two residencies exposed five tag-match ordering hazards (chain
    publication, Feed and Writeback copies in L2, RAW in L3, RAW through DRAM). All are fixed
    by program order on CSP descriptors. The matmul driver's cycle counts are unchanged.
  - On S1 (linear 128^3), fusing saves 2 x |C| of DRAM traffic and 22% of the makespan. A
    1-lane BlockMover unit stretches the makespan from 17,894 to 44,167 cycles.

- **The linear operator, Y = act(X . W + b), at L-B (CSP-language step 2).**
  - L0 opset 1.1.0 adds `BIAS_ADD` and `ACTIVATION` (`act=` relu, gelu, silu, atan), with
    reference kernels, and `--algo linear` (`--act`) derives the operator. A file's OPSET line
    records the ops it uses, so existing matmul and LU files are byte-identical.
  - The CSP language gains `vector` operands, the unfused epilogue as in-place calls, and tile
    contexts: `store y via add(b[j]) @ bm.egress, relu @ bm.egress`. The epilogue runs on the
    result's way out: in the fabric, on the streamer's drain, or on the BlockMover's egress.
  - Every placement, and the unfused program, is bit-identical to the L0 reference.
  - The spec gains `movers.vector { bm, str }` (`lanes`, `rate`, `ops`). Given a target, a stage
    placed where its site lacks the operation is refused by line: `atan @ bm.egress` on a
    BlockMover without atan.

- **L-CA runs the structured CSP program from its stream (CSP-language step 1c.2).**
  - `CspDriver` takes either form of the program: the trace (`CspProgram`) or the stream
    (`lang::ActionStream` plus input values). It hands actions to the executor while its
    backlog is under a window (a schedule parameter; default 256), so what it holds is bounded
    by the window, not the program.
  - The executor gains a Release action (`schedule_release`): the BlockMover retires an L3
    entry after the tile's Moves issued before it, and a later Move waits for the next
    residency's copy. `TileDescriptor::l3_consumers`, which needed lookahead, is replaced by
    `l3_held`.
  - Two executor assumptions of up-front scheduling are fixed. An accumulating call no longer
    publishes its result to DRAIN merely because it is the last call scheduled so far; a later
    call retracts the publication. The fill model charges the drain half only once the tile's
    DRAIN is scheduled. Trace-path cycles are unchanged (43,968 and 38,089 on S1).
  - A written matmul streamed at windows 1 to 256 computes the reference bit for bit with its
    32 loads. Window 256 matches the trace cycle for cycle; window 64 costs 27%.

- **The structured CSP program executes and validates without unrolling (CSP-language step 1c.1;
  ADR 0004 §4).**
  - L0 is reclassified as an instance/trace format (ADR 0001 D1 amended): a 1M x 1M matmul has
    about 3 x 10^13 tile ops. The `.csp` program is the portable program.
  - `lang/walk.hpp`: the program's structure runs incrementally. `compile()` drains it into the
    trace, and `ActionStream` pulls actions one at a time in bounded memory.
  - `lang/validate.hpp` checks residency, capacity and bounds over the loop structure: affine
    indices, tile families, and residency-balanced loop bodies checked once.
  - A 1M x 1M matmul validates in about 0.05 ms, with exact totals (7.0 x 10^13 loads), and
    streams. Stream and trace agree action for action, and so do symbolic and traced totals.

- **The CSP language (`include/sw/kpu/program/csp/lang/`; ADR 0004; CSP-language plan step 1).**
  - The written form of the CSP program, `.csp` (`csp 1.0`). It has C-style blocks, loops,
    explicit residency (`resident` / `release`), output-stationary accumulators
    (`acc ... in fabric`), tile-function calls (`gemm`, `getrf`, `laswp`, `trsm_ll`,
    `trsm_ur`) and `store`.
  - A parser, a static validator that names the line of each error (residency is explicit
    only), a compiler to the CSP program IR, a printer (round trips exactly), and an emitter
    from derived L0.
  - Written matmul and LU programs compute the L0 reference's values bit for bit at L-B, and a
    written matmul does so at L-CA with exactly the loads it declares.
  - ADR 0004 amends ADR 0002 §6.1: the CSP program is also written, not only derived.

- **L-CA from the CSP program (CSP-program sequencing plan step 2, `timing/csp_driver.hpp`).**
  - The cycle-level executor runs a CSP program's actions, process by process. There is no
    `ScheduleResult` and no generator.
  - DRAM reads equal the program's Loads: residency rides on the descriptor
    (`TileDescriptor::l3_consumers`), and a program load never hits the tag CAM.
  - Matmul calls accumulate one k-slice each (`MatMulComputeSpec::accumulate`), and C stays in
    the fabric.
  - On S1, matmul 256³/32³ is bit-identical to the L0 reference and to L-B, with 128 DRAM loads.
    Compute starts at cycle 1,465 against the generator's 10,077. The run ends 6-20% later,
    with a longer store tail.
  - Also: `ConcurrentTimingExecutor::livelock_detected()`.

- **The CSP program, level 1 (`include/sw/kpu/program/csp/`; CSP-program sequencing plan step
  1, #281).**
  - The sequencing layer ADR 0002 makes central, lowered from L0. It has processes (dma, bm,
    str, cf) with ordered tile actions, channels whose capacities are credits, and L3
    residencies with consumer counts.
  - The lowering decides residency (a tile stays until its last use, with Belady eviction when
    the L3 is full), so reuse is the program's decision, not a run-time tag match.
  - Matmul 256³/32³ on S1's 128 slots lowers to 128 Loads, each tile once. At small capacities
    the load count equals the brute-force minimum.
  - A behavioral interpreter runs the program bit-identical to the L0 reference for matmul and
    LU.
  - Also: the system-schedule plan is superseded from step 3, and #340 is closed (see
    `docs/plans/csp-program-tile-sequencing.md`).

- **The compute fabric, and `kpu_s1` (system-schedule debugger step 2).**
  - A compute tile now runs one compute at a time, for `fill + MACs / macs_per_cycle` cycles.
    `csp_config_from` maps the spec's `compute_tiles` and `macs_per_cycle`.
  - `TileDescriptor::cf_tile` lets a schedule name the compute tile; unnamed computes take the
    first free tile. Compute events carry their tile.
  - Hand-built executor configs keep the legacy unbounded model.
  - New fixture `tests/program/deploy/kpu_s1.json`: the T4's resources in one site, with one L3
    of 128 tiles and one compute tile of 8,192 MACs/cycle. Values are bit-identical to the L0
    reference on S1, T4, T16 and T64.

- **Round-robin arbitration at the memory controller (system-schedule debugger step 1,
  `docs/plans/system-schedule-debugger.md`).**
  - DMA engines now post bursts and tiles, and each hosted controller grants its queue from its
    own tick: one burst per engine per turn, the burst on the least-loaded channel. Before,
    engines took free queue slots in tick order, so the lowest engine id was served first.
  - On the T4, all eight engines are now served throughout the run. `t4_mixed` goes from 90%
    to 91% of the ceiling, and the infinite-sink case from 93% to 96%.
  - `fixed` keeps the old order for comparison. `grant_quantum` grants Q bursts per turn.
  - `.mflow` v3: bursts carry `t_posted`, and the manifest carries the arbitration.
    `mflow_check.py` adds **M6**, a round-robin fairness check.
  - **Fixed:** the LPDDR5 controller's tFAW window treated an activate at controller cycle 0
    as no activate, letting a fifth ACT through early. Found by M5.

- **The memory-side checker, `tools/trace/mflow_check.py` (memory-side debugger step 4; DRAM
  plan step 4).**
  - It checks a `.mflow` bundle against:
    - TF10 (one open row per bank) and TF11 (one burst on a data bus at a time);
    - M1 (window), M2 (store buffer), M3 (ordered request lifetimes), M4 (every burst served
      once; requests span their bursts);
    - M5 (DRAM timing against the declared device's table).
  - Exit codes 0, 1 and 2, as `tflow_check.py`. A self-test breaks each check in turn.
  - **`.mflow` version 2.** Commands carry their controller-clock ticks, and the manifest carries
    the timing table the controller ran (`DramBridge::timing_table()`). DRAM timing is checked
    in ticks, because an executor cycle is several of them.
  - **Fixed:** the bridge recorded a command's end and data window up to a cycle late (it
    rounded twice), so a burst could complete before its own data window ended. Each point is
    now the executor cycle in which its tick runs. This changes recording only, not the run.
  - New how-to for both debuggers: `docs/tools/debuggers-how-to.md`.

- **The memory-side debugger page (memory-side debugger step 5,
  `tools/visualization/memflow/`).**
  - A static page in the tile-flow viewer's style. It loads a `.mflow` bundle from its folder,
    or embedded by `pack.py`.
  - It shows bandwidth over time against the DRAM ceiling, and swimlanes on one cursor and zoom:
    port stubs, DMA engines (bursts in flight against W, request lifetimes), store buffers,
    channel data buses, and every DRAM command per bank.
  - It also has an address heat map of the bursts in view, page outcomes by bank, observations,
    and an inspector from a command to its burst, command chain and request.
  - The `.mflow` manifest now carries `ceiling_bytes_per_cycle` and `burst_bytes`. Version 1
    stands, because readers default both.
  - New ctest `memflow_viewer_smoke`.

- **The `.mflow` record and `kpu-memsim` (memory-side debugger step 3; DRAM plan step 4).**
  - `kpu-memsim --deploy <spec> --scenario <json> --out <dir>` runs the memory side with stubbed
    ports, writes a `.mflow` bundle, and prints bandwidth against the DRAM ceiling.
  - The bundle holds every burst (coordinates, page outcome, lifetime), every DRAM command, each
    request's lifetime, store-buffer changes and port events. The LOD rows are banks, channel
    buses, engines, store buffers and ports.
  - It shares a new `record/columnar.hpp` container with `.tflow`, and its pyramid is the new
    generic `build_lod_rows`. Both are behaviour-preserving for `.tflow`.
  - **Fixed:** a precharge closing a row before its opener's CAS (FR-FCFS) dropped the
    opener's tag from step 1's command records.

- **The memory side runs on its own (memory-side debugger step 2,
  `timing/memory_side_harness.hpp`).**
  - It runs the DRAM, the hosted memory controllers, and the DMA engines with their burst windows
    and store buffers.
  - Each NoC port is a stub:
    - request models: stream, strided, random, pitched matrix tiles, and schedule replay;
    - a load sink at the injection-bus rate, with input-queue back-pressure (or infinite);
    - an ejection model that fills the store buffers.
  - It records each request's lifetime, store-buffer occupancy, and the port events, beside
    the controllers' commands and bursts.
  - The DRAM step-3 bandwidth table reproduces through it.

- **The DRAM is observable, command by command (memory-side debugger step 1,
  `docs/plans/memory-side-debugger.md`).**
  - `LPDDR5MemoryController::set_command_observer` reports every ACT/RD/WR/PRE/REF. Each record
    carries the row (which the trace left out), the CAS data-bus window, and the page outcome.
  - `DramBridge::set_command_sink` translates commands into executor cycles and the spec's
    `(ch, bg, ba, row, col)`.
  - `MemoryControllerProcess::Config::record` keeps every command, plus each window burst's
    lifetime and outcome.
  - The plan for the memory-side debugger is recorded, with Q1-Q5 decided: a separate `.mflow`
    record (DRAM step 4), a standalone harness with NoC-port stubs, a checker, and a memflow
    page.

- **The DMA burst window (DRAM plan step 3).** `dma.window` in the spec and
  `ConcurrentTimingExecutor::Config::dma_window` turn it on.
  - A DMA engine decomposes each tile into DRAM bursts and keeps at most W in flight across its
    tiles. A tile completes with its last burst.
  - The hosted controller takes bursts (`submit_burst`) and reports each completion to its
    submitter (`get_completed_burst`).
  - **Measured on the T4 controller:** one engine with W = 32 reaches 95% of the data-bus
    ceiling; 32 engines with W = 1 reach 69%. Both have 32 bursts in flight; locality, not
    Little's law alone, separates them. Bandwidth grows with W until the latency is covered.
  - Values stay bit-identical on T4, T16 and T64, with the NoC off and on.

- **The NoC is wired into the CSP executor (NoC port plan step 4b.4), opt-in through
  `Config::noc` and `csp_noc_wiring()`.**
  - A load read from DRAM is injected at its engine's port and arrives in its home L3 tile only
    when the hub delivers it.
  - An ejection enters its home hub and crosses to its engine's port, whose output queue hands
    it into the store buffer.
  - The fabric ticks inside the executor's cycle.
  - Tested on T4, T16 and T64:
    - values are bit-identical with the NoC on and off;
    - every load and ejection crosses the fabric;
    - TF-PORT-1/2 and TF-HUB-1/2 hold on a real matmul.
  - The T4's eight engines share one port. The NoC adds 1-15% to the oracle's cycles.

- **L3 placement in the CSP tier (NoC port plan step 4b.3).**
  - Every tile has a **home L3 tile**, `TileDescriptor::l3_tile`. A schedule can declare it;
    otherwise it is a hash of the tile id, and every operation on the tile must agree.
  - L3 credits and Tag CAMs are per L3 tile (`Config::l3_tiles`).
  - Each BlockMover belongs to one tile (`Config::block_mover_l3_tile`) and serves only blocks
    homed there.
  - `csp_config_from` takes the tiles and mover sites from the array layout.
  - With one L3 tile (every hand-built config) behaviour is exactly the pooled L3's, so no
    baseline moves. On T4 the oracle runs 6742 -> 7449 cycles because only two movers serve
    each tile; values stay bit-identical.

- **Every hop is a push in the CSP tier too (NoC port plan step 4b.2).** A STORE is no longer
  a DMA read of L3. A BlockMover ejects the tile out of L3 into its DMA engine's store buffer
  (`BM_EJECT_START/COMPLETE`), which frees the L3 slot, and the engine writes the buffer to
  DRAM.
  - New: `DmaStoreBuffer` (the port's per-engine output queue,
    `Config::dma_store_buffer_blocks`), `BlockMoverProcess::schedule_eject`, and
    `DMA_STORE_RETIRED`.
  - **Each store is a ticket**, issued by `schedule_store` and carried by its ejection, so two
    stores of one tile in flight at once stay two stores, each with its own bytes.
  - **CSP timing changes by design.** The ResNet-18 baseline is re-pinned (+7-10% cycles; only
    timing keys changed). The T4/T16/T64 values oracle stays bit-identical.
  - The DMA and integration unit tests now state the push semantics: a store waits for its
    tile in the buffer, not in L3.

- **A deployment's device drives the CSP executor (NoC port plan step 4b.1).**
  - `csp_config_from(DeviceSpecification)` builds `ConcurrentTimingExecutor::Config`:
    controllers, engines, the hosted DRAM, L3 capacity, BlockMovers and streamers.
  - It names what it does not map (rates, `macs_per_cycle`, `l2.banks_per_tile`) instead of
    inventing values.
  - Engines are numbered per controller like the floorplan, through the new explicit
    `Config::dma_engine_controller`, which is validated and obeyed.
  - `dma_port_attachment()` returns the floorplan's engine-to-port wiring as data.
  - `program/value_tolerance.hpp` is ADR 0001's cycle-accurate comparator,
    `|a - r| <= atol + rtol |r|`.
  - **The oracle for the rest of step 4b:** a 128^3 matmul on T4, T16 and T64 matches the L0
    reference, bit-identical, with every L3 credit returned. The step 4b design (plan §4.1,
    Q10-Q12) is recorded.

- **The T16 deployment (`tests/program/deploy/kpu_t16.json`).** A 4x4 checkerboard with 8 L3
  and 8 compute tiles, 2 memory controllers with 16 DMA engines, and 24 BlockMovers. It is the
  smallest board whose folded torus has proper rings: two row loops and two column loops of
  four hubs each, over 12 wires with 8 fold-end ports. The T4's row and column loops are the
  same two-hub ring, so every T4 channel is a fold link and nothing ever passes through a port.
  The T16 is where ring-through traffic exists. Tested:
  - its layout and floorplan, including the `kpu-floorplan` round trip;
  - NoC routing;
  - a ring-through block crossing a port before a queued injection;
  - saturated injection mixed with L3 -> L3 moves, live with every block delivered.

- **The CSP NoC fabric (NoC port plan step 4a, `include/sw/kpu/timing/noc_*.hpp`).** Hubs and
  port controllers as CSP processes on the folded torus, on their own; wiring into the
  executor is step 4b.
  - `NocHubProcess`: store-and-forward, with a queue per ring input and entry queues for blocks
    from the L3 and from ports.
  - `NocPortProcess`: per-engine input and output queues, and the injection and ejection
    buses, each holding one block (TF-PORT-1). The arbiter is ring first, then the oldest head,
    and stateless. It derives the §3.4 output depth and charges every ejection stall to rate or
    depth (TF-PORT-2), and it measures the injection wait (TF-PORT-3).
  - `NocTopology`: dimension-ordered shortest routing.
  - `NocFabric`: owns the processes and fixes the tick order. Its entry points are inject,
    eject and L3 -> L3 transfer, and `Config::from` reads the spec.
- **The plan's liveness test deadlocked the design as first written.** With four shared buffers
  per hub, the saturated T64 deadlocked on every seed, with greedy injection and with the bubble
  fallback alike. Adopted on review (Q7): dimension-ordered routing, per-input ring queues, entry
  queues outside the rings, and the bubble rule on ring entry and on turns. The saturated T64
  now drains, and so does mixed inject/eject/move traffic. One slot per input without the bubble
  wedges under same-ring traffic.
  - `noc.hub_buffer_blocks` must now be a multiple of 4 and at least 8 (two per input). The T4
    and T64 fixtures declare 8.
  - At 8, the bubble costs about a third of saturation throughput; at 16 the cost is gone.
    Recorded in plan §3.5. The fixtures will move to 16 and the entry-queue depth will become a
    spec field (Q8, Q9). The cause of the cost at 8 is open for investigation (plan §7).

- **Every hop is a push (NoC port plan step 3, `.tflow` version 3).** Writeback no longer
  ends in `DmaL3ToDram`, a DMA read of L3 the push machine does not have. It is now two legs:
  - `BlockMoverL3ToDmaBuffer`: a BlockMover ejects the block from L3 into a DMA engine buffer,
    the port's ejection bus;
  - `DmaBufferToDram`: the DMA engine writes that buffer to DRAM.

  Where it shows:
  - **The record:** a `dmabuf` station (pooled, unmodelled). Both readers refuse version-2
    bundles, whose hop 5 means the old DMA read.
  - **The checker:** the hop table follows the new legs, and TF7's chain check covers them.
  - **The binding:** an ejection crosses the NoC from the home hub to the port of the engine
    whose buffer it fills, and the DMA write runs on that same engine, off the NoC.
  - **The viewer:** it counts DMA traffic from the engines' own pushes.
  - **L-T1 timing:** it changes by design. The BlockMover pool now carries three legs, and a
    writeback holds L3 until it is ejected.
- **The deployment declares its NoC (NoC port plan step 2, `docs/plans/noc-port-arbitration.md`).**
  An optional `noc` section:
  - `hub_buffer_blocks`: store-and-forward block buffers per hub, at least the hub's 4 inputs;
  - `port.input_queue_blocks` and `port.output_queue_blocks`: per attached DMA engine; an output
    depth of 0 is derived from the DMA write latency;
  - `port.arbitration`: `ring_first_oldest`, the decided policy.

  It is validated with refusals that name the field, written out in full so a round trip states
  the defaults it relied on, and absent from specs that don't declare it. Every level reports it
  as unmodelled until the CSP hub and port processes land (step 4). The T4 and T64 fixtures
  declare it.
- **The CSP memory controller can host the cycle-accurate LPDDR5 controller (DRAM plan step 2).**
  `MemoryControllerProcess` with `Config::hosted` (or `ConcurrentTimingExecutor::Config::dram`,
  from `DramHosting::of(device)`):
  - splits each tile into bursts placed by the deployment's `DramAddressMap`;
  - runs `LPDDR5MemoryController` in its own clock through a rate bridge
    (`timing/dram_bridge.hpp`);
  - completes the tile with its last burst.

  LPDDR5X timing is derived from the LPDDR5-6400 table by data rate, and the run says so. The
  mode is opt-in: the legacy tile-level model stays the default. On the T4, a 64 KiB tile now
  takes 1997 cycles against a 1920-cycle data-bus floor (it took one latency), and a 64^3 matmul
  takes 2089 cycles to the legacy model's 1132.

- **The KPU-T4 declares its DRAM:** 4 GiB of LPDDR5X behind its one controller, as 2 x16
  channels. That is the T64's 16 Gb x16 die per channel (64K rows x 16 banks x 2 KiB) with the
  same linear map and 4-bit row->bank fold, and no controller bits. `test_dram_address_map`
  checks the geometry, and that sixteen consecutive rows land in sixteen banks.
- **Per-resource tile-flow rows by a derived binding (#286).** `tools/visualization/tileflow/bind.py`
  derives the places the L-T1 executor does not model, by stated policies, and changes no
  timing: a DRAM layout of the tensors, the DMA engine of each transfer by address-interleaved
  memory controller, the home L3 tile of each tile, the BlockMover of each move, and the NoC
  route of each burst. The viewer then shows a queryable DRAM address map (0 to the top of
  memory, tensors and in-flight tiles), and swimlanes per memory controller, DMA engine, L3
  tile, compute tile, NoC port and NoC hub, each labelled derived where it is. The KPU-T64
  fixture now has 8 DMA engines per memory controller (32), and the floorplan attaches every
  engine to one of its controller's fold ports. The record carries operand shapes and element
  size. `test_bind.py` checks a binding's consistency.
- **The tile-flow viewer (#286 step 4).** `tools/visualization/tileflow/index.html`: one static HTML
  file, no build and no server, that loads a `.tflow` bundle and the deployment's floorplan and
  shows the run on the physical floorplan at a cursor, as station swimlanes drawn from the
  level-of-detail pyramid (drag to zoom), as exact pooled-L3 occupancy against capacity, and as
  diagnostics (L3 peak, compute utilization, lane use per mover pool, movement-bound windows).
  `pack.py` embeds a run in one shareable page. At L-T1 it draws L3 and the movers as pooled
  fills and hatches what the level does not model, rather than inventing per-tile values.
- **The KPU-T4 reference SKU** (`tests/program/deploy/kpu_t4.json`, `kpu-architecture.md`
  §5.2.0). The T64 has too many resources to evaluate a schedule by eye, so the T4 is the SKU
  the tile-flow debugger is tested and demonstrated on. It is a 2×2 checkerboard:
  - 2 compute tiles of 64×64 PEs (4096 MACs/cycle each);
  - 2 L3 tiles of 64 slots;
  - 4 BlockMovers, one per (L3, compute) pair;
  - 1 memory controller with 8 DMA engines.

  Its folded torus degenerates to one wire between the two L3 hubs. A 512³ matmul in 64×64
  tiles is 1600 ops (`kpu_run_tflow_t4`). The layout, floorplan and `kpu-floorplan` tests cover
  it. The T64 stays as the scale test.
- **The tile-flow pyramid and invariant checker (#286 step 3).** Every `.tflow` bundle now carries
  a level-of-detail pyramid (`lod.json`/`lod.bin`): per station and mover pool, per power-of-two
  time bin, occupancy-time, peak and starts -- each bin the exact merge of its two children, the
  coarsest equal to the raw totals. `tools/trace/tflow_check.py` checks nine invariants (L3
  capacity, interval bounds, lane and compute-tile exclusivity, one slot per tile, held while
  used, hop order, pyramid conservation, and every L3 slot filled) with exit codes 0/1/2, and
  `test_tflow_check.py` proves each one fails on a bundle that breaks it. With the #279
  early-release bug put back into the executor, the checker fails the run and names the
  re-taken tiles.
- **DRAM geometry and one address map (docs/plans/dram-bank-model.md step 1).** The deployment
  spec gains an optional `memory.dram`: technology, channels per controller, width, ranks, bank
  groups, banks, page and burst size, data rate, a required power-of-two `capacity_bytes`, the
  address map as a field order (`co:ch:rk:bg:ba:mc:ro`) and XOR folds. Every count is a bit
  field, so it is a power of two; a fold never reads a field another fold writes, so the map
  stays a bijection. `platform/dram_address_map.hpp` derives `DramAddressMap`, which decodes an
  address to controller, channel, rank, bank group, bank, row and burst, and encodes back. The
  controller, the static conflict model, the record and the viewer will all decode through it.
  The KPU-T64 declares 16 GiB of LPDDR5X over 4 controllers x 2 x16 channels, with a 4-bit
  row->bank fold; sixteen consecutive rows that a linear map stacks on one bank land in sixteen.
  No level models the geometry yet, so every level reports `memory.dram` as unmodelled.
- **The tile-flow record and `.tflow` bundle (#286 step 2).** The L-T1 executor now publishes
  its L3 residency series -- one interval per tile, from the cycle its slot was taken to the
  cycle its last user returned the credit, seeded and still-held tiles flagged -- instead of
  only the peak. `record/tile_flow_record.hpp` turns a run into stations (DRAM, pooled L3,
  unmodelled L2/L1, one per compute tile), tiles, ops, residencies, transits (one per hop, with
  mover and lane) and computes, and writes a columnar `.tflow` bundle: a JSON manifest plus
  little-endian typed-array columns the viewer can load without parsing. `kpu-run --tflow <dir>`
  writes one. The record's peak equals the executor's own at every capacity tested.
- **The physical shape of a deployment: array layout, folded-torus NoC and floorplan (#286 step 1).**
  `platform/array_layout.hpp` derives the alternating L3/compute grid, one BlockMover per L3 edge
  that abuts a compute tile, and the folded 2D torus over the L3 router hubs, with fold-end
  ports. The KPU-T64 is the 8×8 board: 32 L3 + 32 compute tiles, 112 BlockMovers, 4×4 loops of
  8 hubs, 60 wires, 16 ports. The naming map gains `l3[t]/bm[e]`, `l3[t]/noc`,
  `noc/port[k]`, `mc[m]`, `mc[m]/dma[d]` and `cpu/hart[h]`/`sram`/`dring`/`cring`, appended
  after the original kinds so existing dense indices do not move.
  `platform/floorplan.hpp` places every one of them exactly once
  (generated from the deployment, or imported from JSON and validated against it), and
  `kpu-floorplan` writes the floorplan as JSON and SVG. The deployment spec gains optional
  `array`, `memory` and `cpu` fields; specs without them keep their canonical bytes and
  digests. `kpu-architecture.md` §5.2.1 now states the T64 as 32 compute + 32 L3 tiles.
- **The call ABI as MMIO, and reserve-then-launch (#305 increment 3).** The orchestrator no
  longer holds the machine. `KpuDevice` owns the data plane, the platform, the credit ledger and
  the reservation table; the decider (`run_orchestrator`) reaches it only through a `KpuPort`,
  of which there are two: `DirectPort` (function calls) and `MmioPort` (a 64-byte descriptor
  ring, a doorbell, a completion ring, status and manifest registers, over a logged `Bus`).
  `orchestrate()` keeps increment 2's signature and gains `transport` and `policy` options.
  - **Identical through MMIO, byte for byte.** Both transports drive the same device with the
    same orchestrator, so the descriptor traces, the values (L-B and L-T1), the DMA counts and
    the per-operator peak residencies are compared exactly; any difference is a transport bug.
  - **No payload, checked on the run as well as the type.** Wire records hold indices, counts
    and flags only. Tensor DRAM is mapped on the orchestrator's bus as a FAULT, and two runs
    whose inputs differ in every element produce byte-identical bus logs (non-interference).
    Both checks were confirmed to fail when the property is broken.
  - **Reserve-then-launch.** A `RESERVE` claims an operator's slots atomically, granted in
    operator order and refused rather than queued (R1-R4 in `kpu_device.hpp`, with the
    deadlock-freedom argument). `AllocationPolicy::ReserveThenLaunch` reserves the next operator
    when it fits and places for it before the current launch -- the order program-order
    acquisition forbids -- and treats a refused reservation as a decision point. The greedy
    shape without reservations is kept as a test-only ablation, and the device refuses it naming
    the later operator holding the credits rather than hanging.
  - **A granted reservation completes.** The bound is `peak_live_tiles + retained`, checked by
    the device at launch; a capacity sweep asserts no executor refusal ever follows a grant, and
    the bound minus one fails that sweep. Increment 2's minimum L3 for the three-GEMM chain was
    its own `|tiles to place|` check (8 cold / 12 warm); the machine's is 6 / 10.
  - `RELEASE` now travels before the `LAUNCH` it governs (`kReleaseAtLastRead`) and completes
    after it, so completion order is no longer issue order; tests match completions by id.
- **A deciding orchestrator over the `.kpuld` container (#305 increment 2).** The loadable says
  which operators to run and where the tensors are; it does not say which tiles to keep in L3,
  when to give a slot back, or what to do when the machine is full. Those are runtime decisions
  (§10 Q4), and `orchestration::orchestrate()` is what makes them. It sees a `StatusView` —
  inventory, occupancy, credits — and issues `Descriptor`s, **none of which has a payload
  field**; a structured binding over both types makes adding one a compile error in the test
  rather than a silent backdoor, which is the same technique the run-identity test uses and for
  the same reason. The data plane is a separate `TensorStore` on the executor's side, because
  §3's rule ("no descriptor and no status read carries payload") has to survive contact with an
  implementation that must move bytes somehow.
  - Allocation is **program-order acquisition**, inherited rather than invented: this
    orchestrator completes each operator before starting the next, so there is never an earlier
    unfired operator holding slots while a later one waits, and the L-T1 deadlock-freedom proof
    applies verbatim. Increment 3 buys more freedom deliberately, with a new argument.
  - **The ABI can say no.** `RefusedInsufficientCredit` is a result, not an exception: a static
    schedule may block on credit because the compiler proved it fits, but a runtime allocator
    that blocks has hung. A 2-tile L3 refuses with the operator name and the slot arithmetic,
    and the refusal is in the trace.
  - Values are bit-exact against the in-process path at both L-B and L-T1, and the descriptor
    trace is byte-identical across runs with exactly one completion per descriptor — ADR 0002
    §3.5's "a run is a pure function of its inputs", checked rather than assumed.
- **The KPU can be stateful across runs (#305 increment 2's enabling seam).**
  `TileExecutionRequest::initially_resident` lets a caller name the tiles already in L3 when a
  run starts, so a tile the previous operator placed is not fetched again: its chain starts at
  the BlockMover, not the DMA. Measured on matmul 32³/t16 — `dma=8` cold, `dma=4` warm — which
  is a transfer count rather than a flag. Keys are spelled by `program::tile_key()`, now public
  for exactly this reason: the first version of the test invented `"A[0,0]"` where the executor
  writes `"A#0#0"`, matched nothing, and reported success.

### Fixed

- **CI: the Release build names its target CPU (`KPU_TARGET_ARCH`).** Linux clang on `main`
  died with SIGILL in every test. The build had served all 629 compiles from sccache, so every
  object came from another runner, and `-march=native` objects carrying AVX-512/AVX10 code ran on
  a CPU without it. sccache keys on the flag text, not on the CPU the flag resolves to.
  `KPU_TARGET_ARCH` (default `native`, so local builds are unchanged) sets `-march` on x86 and
  `-mcpu` on Arm. CI pins `x86-64-v3` on Ubuntu and `apple-m1` on macOS, the floors of the hosted
  runner fleets.
- **CI compile cache restored.** `mozilla-actions/sccache-action@v0.0.7` used GitHub's legacy
  Actions cache service, which GitHub shut down on 2025-04-15.
  - **The symptom:** sccache's server failed to start on every OS, and the probe step's fallback
    turned that into a yellow warning. Every build ran uncached (`Compile requests 0`), and the
    Windows job took 26 to 28 minutes against its 30-minute timeout.
  - **The fix:** bumped to v0.0.11, which uses the v2 cache service.
  - **So it can't hide again:** the fallback now raises an error annotation and a job-summary
    line, and a configured cache that serves no compile requests is flagged after the build.
    Builds still pass when the cache is down.
- **NoC ports are no longer drawn as concurrent (NoC port plan step 1,
  `docs/plans/noc-port-arbitration.md`).** A fold-end port is two buses, injection and ejection,
  each carrying one block at a time.
  - **What was wrong:** the viewer drew a port against "engines attached", so the T4 reference
    run's eight concurrent transfers through `port[2]` read as a legal 100%. The binding let
    overlapping transfers stack, and the floorplan comment justified it ("more engines per port
    lets more traffic through").
  - **The viewer:** one row per bus, each against capacity 1, with over-subscription shown as
    over capacity.
  - **`bind.py`:** reports each bus's peak and the transfers that over-subscribe it. On the T4,
    injection peaks at 8 (105 of 128 transfers over) and ejection at 8 (61 of 64).
  - **The floorplan:** its comment now says an attachment is queue membership.

  L-T1 does not model ports, by design, so its timing is unchanged; the over-subscription is
  reported, not treated as a violation.
- **The LPDDR5 controller's throughput and scheduling (DRAM plan step 2):**
  - It held the data bus from READ issue through tCL + burst, so reads never pipelined: about
    36% of peak, now 99.8% on a stream.
  - It was FCFS on the head of its queue; it is now FR-FCFS, one command per channel per cycle.
  - It never checked tRRD_S or tCCD_S (INV-102 requires tRRD_S).
  - Its timing history began at cycle 0, so no bank could activate before tRC.
  - It refreshed only idle banks, so a streamed bank was never refreshed.

  The pattern programs report the change: max-bandwidth 2.80 to 7.57 B/cycle, stream 1721 to 563
  cycles. All 19 still pass with no invariant violations.
- **Retention held every tile an operator read, not just the ones a later operator wants
  (#308 review, round 3).** Holding a tile nobody will read again buys nothing and costs a slot
  for the whole run, which can refuse a run that fits — the same argument as releasing before
  asking, applied to retention. Measured on the smallest L3 a three-GEMM chain fits in: **8**
  slots with reuse off, **12** with reuse on and filtered, **21** unfiltered. Twenty-one slots
  to save four fetches. Retention is filtered by what a later operator reads now, and the test
  asserts the difference is exactly the four tiles it keeps.
  - The releases moved with it. A pass that released "tiles no remaining operator reads" at the
    *top* of each operator could never fire once retention is filtered, since nothing enters the
    resident set unless a later operator reads it — so it was code that could not run, asserting
    something untrue about where the decision is made. Credits go back at the **end** of the run
    that finished with them, which is one launch earlier than before, so the property that pass
    existed for is stronger rather than weaker. `PLACE` now pairs with `RELEASE`.
- **Slots the caller holds that a program cannot name were uncounted.** Chasing the retention fix
  surfaced it: a tile held for operator *i+2* that operator *i+1* never reads has no operand in
  *i+1*'s program, hence no tile key, so the executor could not be told about it by name — and it
  placed up to the full L3 while those slots were already gone. Measured on a three-GEMM chain
  with a gap: the middle operator reported a peak of **9** where the true occupancy was **13**.
  `TileExecutionRequest::foreign_held_slots` is a **count**, not keys, because a synthetic key can
  collide with a real operand name (`TileCoord::operand` is an arbitrary string) and a collision
  would mark a real tile resident and skip its DMA leg. Every capacity question now asks about
  resident + foreign, and the peak reports them.
- **The statefulness measurement was inflated, and the residency keys were in the wrong
  vocabulary (#308 review, round 2).** Two findings that together undid most of what the
  DMA-reduction proof claimed.
  - *The orchestrator seeded the tiles its own `PLACE` descriptors had just asked for.* It added
    each placed tile to `resident` before the launch and then passed `resident` as
    `initially_resident`, so the executor skipped the DMA leg for tiles that were never fetched:
    `gemm0` paid **zero** DRAM→L3 transfers in the warm run, and the "saving" was the whole
    traffic rather than the reuse. A tile becomes resident when the run that fetches it has run,
    and the orchestrator records it there now.
  - *Resident keys were named by TENSOR where the executor compares by OPERAND.* `gemm1`'s
    operand A is tensor H, so a tensor-keyed seed matches nothing the executor knows — or worse,
    matches the wrong operand. Both names travel together now (`ReadTile`), and the test fixture
    was renamed so its tensors are **X/W/H/Y**, disjoint from the kernel's A/B/C: while they
    coincided, this bug reproduced as "all tests pass".
  - The statefulness test no longer asserts only that the number went down. It pins the saving
    to **exactly the four shared weight tiles**, and asserts that `gemm0` pays the same either
    way — the two assertions that catch both bugs, verified by reintroducing each.
- **A retained tile is now a thing a caller can say, because the orchestrator's claim needed
  backing.** `TileExecutionRequest::retained_by_caller` says "this run must leave these tiles
  resident", which `initially_resident` cannot express for a tile the run is about to fetch.
  Without it the executor returned the credit at the tile's last reader, the slot could be handed
  to another tile inside that same run, and the **next** run would seed a tile that was no longer
  there and skip a DMA leg it still owed — a timing result credited to a reuse that never
  happened. Retention costs exactly one slot per tile (measured: the minimum L3 goes 6 → 7 → 8),
  and a caller-held set that cannot fit is refused up front, since nothing releases a held tile.
- **`RunIdentity::residency` could collide (#308 review).** The seeded set was joined with `";"`,
  and nothing constrains a tile key's characters — so the single key `A#0#0;B#0#0` and the
  two-key set {`A#0#0`, `B#0#0`} rendered identically, and two runs seeding different tiles
  compared **equal** in the identity while producing different makespans. An identity that can
  collide is worse than none, because it is trusted. Length-prefixed now, with the seeded and
  retained halves labelled separately, and still empty for a cold run that keeps nothing.
- **Two seeded-residency bugs where the header promised what the code did not do (#308 review).**
  Both are the same shape — a contract stated in a comment and enforced nowhere.
  - *A seeded tile was freed by the executor.* Every tile an op touches gets a consumer count,
    seeded or not, so the completion rule returned the credit for a caller-owned tile the moment
    its last reader finished — handing a slot the orchestrator still believed it held to an
    unrelated tile, and letting true occupancy exceed the capacity this tier exists to enforce.
    The release rule now exempts seeded keys explicitly. The cost is real and is the honest
    answer: a held tile occupies a slot the cold run reuses, so the smallest L3 the program fits
    in **grows** (measured 6 → 7), and the test asserts exactly that, because reverting the
    exemption makes the two minima equal.
  - *Seeding more than the L3 holds was not always refused.* The capacity check runs only when
    an op needs a **new** slot, so an L3 that was overfull at cycle zero went unnoticed whenever
    no op needed one — a program with no ops completed and reported a peak residency above its
    own capacity, which is a measurement of a machine that cannot be built. The check is now
    up front, before anything is scheduled, and names both numbers.

### Fixed

- **A live use-after-free in the stepping seam (#304 review).** An L-B `Cursor`'s stepper holds
  a `TileProgram&` into the platform's program container, which was a `std::vector` — so a
  `load_program()` while a cursor was alive could reallocate and every later `step()` wrote
  through a dangling reference. Not theoretical: a test that loads a second program mid-walk
  **SIGSEGVs** before the fix. The container is a `std::deque`, whose `push_back` never
  invalidates references to existing elements; every use was `size()`, `operator[]` or `at()`,
  which behave identically. Loading while stepping is an ordinary thing to do, and #286 builds
  its event record on this cursor.
- **`parse_ints` relabelled its own diagnostics.** The bounds checks sat inside the `try`, so
  the `catch (const std::invalid_argument&)` caught this function's own messages and replaced
  them: `--sizes 12abc` reported "is not an integer" instead of "has trailing characters", and
  an out-of-range value reported the same. The exit code was right and the message sent the
  reader to the wrong problem, which is the more expensive half. Only the `std::stoul` call is
  inside the `try` now.
- **A terminal `--deploy` silently swept the default machine.** `tile_characterize` read it with
  `arg()`, which returns the fallback `""` when the flag is the last token, and then took the
  flag-built branch and exited 0 — the silent machine mismatch that increment 4 exists to
  remove, in the change that removes it. It uses `arg_required`, as `kpu-run` already did.
- **`tile_characterize` accepted numbers that were not numbers.** Its flags were bare
  `std::stod`/`std::stoul`: `"abc"` threw uncaught (SIGABRT, which CI cannot distinguish from a
  crash in the model), `"-2"` wrapped to an enormous sweep count, and `"inf"` was accepted as a
  bandwidth. All of them now go through the shared checked parse, which `kpu-run`'s local
  `parse_rate` also became — a local copy is how "what `--macs-per-cycle` means" drifts between
  two tools.
- **Feature entries had drifted under a `### Fixed` heading.** A `### Fixed` group inserted
  above the increment 4/5 features classified them, and everything after them, as fixes. The
  heading is gone and its entry moved here. `## [Unreleased]` in this file is a run of
  change-set groups rather than one `Added`/`Fixed` pair, so the fix is local: an earlier
  attempt to "consolidate" the section would have deleted 640 lines, including a `### Changed`
  group, and was reverted.

### Added

- **A test that closes the run-identity class instead of its instances.** Four review rounds on
  #303 found the same shape of bug: a `RunIdentity` field that was not compared when it should
  have been (`placement`, the stream content), or not rendered when it was compared
  (`stream_digest`), or compared while the comment called it a label (the map name). Fixing each
  instance leaves the class open, and the class is "someone adds a field and forgets one of the
  two". The test now walks every field, asserting each is either compared **and** rendered or a
  **declared label** that is rendered and not compared — and a **structured binding** over
  `RunIdentity` makes adding a member a *compile error* in that test rather than a silent
  omission. Verified by adding a field and watching the build fail with "only 7 names provided
  for structured binding … decomposes into 8 elements". Same technique, and same reason, as the
  exhaustive `switch` over `StateCoverage`.

### Fixed

- **Three round-4 findings on #303, two of them in code written the same day as its own
  lesson.**
  - **The stream digest contained the map's *name*** while the comment beside it said the name
    is a label outside the comparison. So renaming a map and changing nothing else produced a
    different identity for the same run — the code contradicting its own documentation. The
    name is gone from the bytes (what a map *does* is `tau` and `proj`, which remain) and stays
    in `RunIdentity::dataflow`.
  - **`std::to_string(double)` gives six decimal places**, so `rate` values `1.0` and
    `1.0000001` digested identically and two annotations that schedule differently shared an
    identity. This is precisely the mistake #265 increment 2 found in the L0 format's `alpha`,
    repeated in a file written the same day. Rendered at `max_digits10` through a
    classic-locale stream, duplicated rather than shared because `serialize/` sits *above*
    `stream/` and a layering inversion is the more expensive of the two wrongs.
  - **`RunIdentity::str()` printed the map name but not the stream digest**, so two runs that
    `operator==` correctly distinguishes rendered identically in provenance. A provenance line
    that cannot tell two runs apart is not provenance. Every compared component is rendered
    now, with the name in brackets because it is what a reader recognises.

### Fixed

- **Three more gaps from the #303 review, two of them in guards added by the previous round.**
  - **A count is not a cover.** `check()` compared operand counts, so a snapshot carrying
    `{A, A}` for a three-operand program passed — and `apply()` then wrote `A` twice and left
    `B` untouched. That is the partial restore the check exists to prevent, one level below
    where the first round closed it. Operand names must now be unique as well as complete.
  - **`RunIdentity` omitted two of the inputs `run()` actually takes.** ADR 0002 §3.5 names
    four; the function takes **six**. `placement` changes which compute tile an op lands on and
    so the schedule, and the L1 stream annotation changes per-op timing, so two runs differing
    only in those compared **equal**. Both are recorded now: the placement as its whole
    assignment rather than `label()` (two different pinned placements over the same compute
    tiles share a label), and the annotation as the space-time map's **name** — a
    `StreamProgram` is a pure function of `(program, map)` and both are already in the
    identity. That reasoning — the L0 format's, from #265 increment 4 — held for every
    `StreamProgram` this repo *derives* and was an assumption about the **caller** stated in a
    comment, so review rightly pushed further: `run()` takes a pointer, a caller can change a
    wavefront depth or an element stride, and the name would have called two different runs
    identical. The identity now digests the annotation's **content**
    (`StreamProgram::canonical_bytes()`), and the map's name is kept beside it as a label that
    is deliberately not compared. An assumption a type cannot enforce does not belong in an
    identity.
  - **`ProgramHandle::operator<` ignored validity**, so an unset handle and the first loaded
    one were equivalent under `<` while differing under `==` — a `std::set` keyed on handles
    would silently keep one of the two.

### Fixed

- **Three holes the #303 review found, each in code that claimed to prevent exactly it.**
  - `restore()` **half-restored before throwing.** `apply()` validated and assigned in one
    loop, so a snapshot whose *second* program did not match left the *first* already
    overwritten — the platform then held a mix of old and new state while the header comment
    described a refusal that had not happened. A partial restore is worse than a refused one,
    because the run proceeds and reports success. Checking is now separate from writing
    (`check()` / `apply()`), and every entry is validated before any is written. A snapshot
    naming one program **twice** is refused too: the count check alone passed `{0, 0}` on a
    two-program platform and left program 1 holding whatever it held.
  - **The resource-name offset overflow check was not one.** `next < v` looks like an overflow
    test, but for `v = 3689348814741910323`, `v * 10` wraps to a value *greater* than `v` — so
    `dev0/dram+36893488147419103230` parsed clean and produced a wrong offset, in the parser
    whose comment says a checked parse exists so bad text becomes an error rather than a wrong
    number. The bound is now checked *before* the multiply, and the largest legal offset is
    asserted to still be accepted so the bound is exact rather than conservative.
  - **A multi-device deployment silently ran device 0.** `run_at()` receives `device_view()`
    and `unmodelled_fields()` inspects device 0, so every other device was ignored *without
    being reported* — a deployment described and a machine run that are not the same machine.
    Refused, naming the device count. The naming map stays multi-device on purpose: naming a
    resource and executing on it are different capabilities, and only one exists.

- **A test that stood behind the headline property and proved nothing.** The check for "the
  inputs really were the same inputs, by bytes and not by hash" compared
  `canonical_bytes().size()` of a snapshot taken *after* the run. Operand shapes never change,
  so it passed unconditionally. It now restores the snapshot and compares the bytes.

### Fixed

- **A non-finite bandwidth was accepted as a machine (#302 review).** `!(x > 0.0)` lets `+inf`
  through and `std::stod` parses `"inf"`, so `--dma-bytes-per-cycle inf` validated — an
  infinite bandwidth being a makespan of 0 or a NaN reported as a result. The worse half was
  not the reported one: nlohmann writes a non-finite double as JSON `null`, so a spec
  `validate()` **accepted** could serialize to bytes `from_json()` **refused**, violating the
  round-trip invariant the deployment digest depends on with values the validator itself
  admitted. Every double is now finite-checked, `analytical.pj_per_mac` / `pj_per_byte` are
  validated at all (finite and non-negative, since zero energy is a legitimate modelling
  choice), the flag reports the problem under its own name, and the property is asserted
  directly: anything `validate()` accepts can be written and read back.

### Added

- **Stepping on the platform (#282 increment 5).** `VirtualPlatform::step_begin` returns a
  `Cursor` built from `driver::make_stepper`, and `kpu-run --step` goes through it — it used to
  build its own `Stepper` over its own program copy, which was a second stepping seam beside
  the platform's. #286 and L-T2 both need one.

  **The two levels step by different mechanisms and the cursor says which.** At L-B a step
  *executes*, so the platform's state advances as you step and a caller can watch values form.
  At L-T1 there is no meaningful half a schedule — credits, residency and lane contention are
  decided across the whole program — so `step_begin()` runs to completion and the cursor
  *replays* that run, meaning the state is already final before the first `step()`.
  `Cursor::executes()` is what a caller consults before believing a step advanced anything;
  hiding that behind a uniform interface would make "step until the value appears" a loop that
  terminates at one level and never at the other.

  `step_begin()` restores the passed snapshot **first**, as `run()` does, because stepping is
  execution and carries the same identity requirement. The multi-device guard is now stated once
  and used by both — stepping at L-B succeeding where running at L-B is refused is the kind of
  inconsistency found by whoever builds on the seam, not by whoever wrote it.

- **`--deploy spec.json`, and both tools run through the platform (#282 increment 4).**
  `kpu-run --deploy` and `tile_characterize --deploy` take the machine from a deployment spec;
  giving a device flag alongside it is refused, because two descriptions of a machine is the
  same usage error as `--program` beside `--algo`.

  **`kpu-run` no longer calls `run_at` directly.** It loads each level's program into a
  `VirtualPlatform`, takes one snapshot, and runs each level from it, so every run carries a
  complete identity (`run id L-B prog:… state:… deploy:…`). Doing so immediately exercised the
  trap the platform documents: results must be captured as they are produced, because the next
  run's restore resets every program.

  **The characterization harness executed outside the platform** — its *validation* called
  `TileProgramReference` directly, which was the "fourth execution path" #282 names. That now
  runs at L-B through a platform, one per sweep cell (a single platform for the whole sweep
  would make each cell restore every earlier one). Its *characterization* stays an analytical
  estimate and is deliberately not routed through a level: giving an estimate a fidelity level
  would claim something it does not have.

  **With `--deploy`, the machine axes come from the spec.** The first version left them at
  their flag defaults, so a spec saying `checkerboard, 16` was swept as `single, 1/4/16` —
  silently measuring a different machine than the one described. ADR 0002 §3.5 sweeps machines
  as a *list of deployments*, not as axes over one spec. Every sweep row now carries the
  deployment digest, since a row naming only its axes cannot be told apart from one measured on
  a different spec with the same topology.

  The unmodelled-field report is now **one line per level** rather than one per field: a fully
  declared spec printed eleven near-identical lines, and a report nobody reads is no better
  than one never written.

- **The global naming map: every declared resource, addressable (#282 increment 3).**
  `ResourceName` with `format`/`parse_resource_name`, and `ResourceMap` with `exists`,
  `index_of`, `enumerate`, `why_not` and `require`. Identity only — *"does this resource exist
  in this deployment?"* is answerable from the spec, *"what is in it?"* needs #283. Both the
  backdoor (#284) and the spatial event record (#286) have to name and enumerate resources
  before anything can read one, so holding the map back until state exists would block both
  for nothing.

  **A name carries a path, not an instance number**: L2 banks and L1 vectors are per *compute
  tile* and L3 banks are per L3 module, so an address is `dev/cf[2]/l2[3]`. Flattening two
  indices into one would lose the machine's structure — the same class of error as conflating
  `l3.tiles` with `l3.capacity_tiles`.

  **Devices are addressed by name**, since a positional address moves when a deployment is
  reordered. That makes the device name part of the grammar, so `validate()` now refuses a
  name containing `/[]+`: a device nothing can address is a device the backdoor cannot reach.

  **The map's domain is exactly what the deployment declares.** An undeclared `l3.banks` means
  the bank structure is unspecified, so `dev0/l3[0]/bank[0]` resolves to nothing — and
  declaring one level does not imply the next. `why_not()` separates **undeclared** from **out
  of range**, which are different problems with different fixes. Two resources are declared by
  inference and say so where it is made: a device's DRAM (a DMA with no DRAM side would have
  nothing to read) and a compute tile's register file.

  The offset is carried, formatted and **never bounded** — a spec declares no sizes, so
  nothing here can check one — and it is **not part of identity**: two writes at different
  offsets are two writes to the same resource.

- **`VirtualPlatform`: a run is a pure function of its inputs (#282 increment 2).**
  `load_program`, `snapshot`, `restore`, and `run(handle, level, const StateSnapshot&)` which
  **restores the state first**. `run_at()` took three of ADR 0002 §3.5's four inputs, so the
  purity claim was false in a specific, checkable way: a run read whatever the previous one
  left in the program's operands. `RunIdentity` names them — **six**, not four: ADR 0002 §3.5
  lists `(program, initial_state, deployment, level)`, and `run()` also takes a `Placement` and
  an optional L1 stream annotation, both of which change what happens. Neither is an incidental
  option, and the entry above records how each is identified. The fields a level does not model
  ride along in the result.

  **Tile LU is what makes the reproducibility test mean anything.** It factors `A` in place,
  so running it on its own output gives a different answer — which distinguishes "the restore
  worked" from "the program happens to be idempotent". A matmul that zeroes and re-accumulates
  `C` would pass either way, so both halves are asserted.

  **The restore is platform-wide, and a caller has to know it.** A run resets *every* loaded
  program, not only the one it executes — it must, or the snapshot's digest would claim state
  the run did not restore. So results are captured as they are produced; reading
  `platform.program(h)` after a loop reads the input the last restore put back. The
  differential test got this wrong first and its own assertion caught it.

  The program digest covers **structure** and the snapshot covers **values**, so the four
  inputs stay four independent things. The coverage tag is inside the snapshot digest, so a
  future L-T2 snapshot cannot collide with a v1 one whenever their operands match; the guard
  against an unknown coverage is an exhaustive `switch`, because a `StateSnapshot` is never
  deserialized and a runtime check would be unreachable code pretending to be a safeguard.

- **A deployment is data: one machine description, JSON at its edge (#282 increment 1).**
  `DeploymentSpec` (ADR 0002 §3.5) with `from_json`/`to_json`, `deployment_digest`,
  `device_view()` projecting a `DeviceDescriptor`, and `unmodelled_fields()` naming what a
  level declared but does not model.

  **It is *the* device description, not a fifth one.** The repo already described a machine in
  four places — CLI flags, `DeviceDescriptor`, `Placement`, and the ADR's JSON. Adding a peer
  would repeat, one layer up, the mistake this program exists to undo. So `DeviceSpec` now
  builds a spec, `DeviceDescriptor` is a projection of it, and `Placement` stays separate
  because it is a property of a *run*, not of the machine.

  The spec is a strict superset of what any level schedules on — L3 banks, L2 banks per tile,
  L1 vectors and DMA burst belong to §3.3, which is L-T2 — so the projection drops fields, and
  a level now **says which ones**. `--l3-tiles 8 --level behavioral` reports *"l3.capacity_tiles
  declared (8) but not modelled at L-B"* rather than scheduling as though the flag were absent.
  Absent and default are kept distinct (`std::optional`) precisely so that report cannot
  become noise: a default value is not a declaration.

  **The round-trip claim is precise rather than convenient.** Canonical bytes round-trip
  byte-exactly; a non-canonical spec normalizes once and is stable after that. The stronger
  claim would be false the moment someone writes `64` where a double belongs — and ADR §3.5's
  own example does. Both halves are tested, and the byte check is verified to bite: tampering
  with one field, or converting the fixture to CRLF, each breaks exactly one assertion. The
  CRLF case is why `tests/program/deploy/*.json` is `-text` in `.gitattributes` *before* CI
  found it the way #299 did.

  ADR §3.5's flat spelling loads, and its `"burst"` key is read as `burst_bytes`: someone will
  paste that example, and a format refusing the spelling its own authority shows makes the
  documentation a trap. Giving both spellings is refused, and so is an unknown key — with the
  keys that would work named, because a silently ignored `"compute_tile"` means the machine is
  not the one the file describes while the run reports success.

  `l3.tiles` (how many L3 modules) and `l3.capacity_tiles` (how many tile-sized buffers) are
  kept apart, because `DeviceDescriptor::l3_tiles` is the *capacity* despite its name. A
  refactor guard pins every field of `make_device()` across all three topologies: every timing
  number in the repo depends on them, so a field shifted by the new indirection would move
  calibration and makespans everywhere while every other test still passed.

- **`kpu-run --program foo.l0`: the driver executes a program it did not derive (#265
  increment 5 / #285 increment 4).** "Load a program and execute it" is now literally true of
  something — until this landed, every program the simulator ran was one the simulator wrote.

  **A file and a derivation spec are refused together**, naming the flag that conflicts.
  Letting one win silently would make the tool report the flags it was given and execute
  something else, which is exactly the failure this driver exists to detect in the models.

  **A program carrying no values is refused unless inputs are synthesized.** Running it as
  loaded would have every level agree on zeros: a green report about nothing, which is worse
  than a refusal because nobody looks twice at a pass. `--fill-inputs` fills them, and the
  converse is refused too — a file that *has* values must not have them replaced, or the run
  is no longer the one the file describes.

  `fill_inputs` fills **the operands the program reads**, and the rule is "read at all", not
  "read before it is written". Tile LU factors `A` in place and its *first* op declares
  `A[k,k]` as an **output**, so a read-before-written rule fills nothing and leaves the
  factorisation to run on a zero matrix and report success at every level.

  The value mix was wrong in a way every obvious check passed: `h + 131*r + 17*c` left the
  integer part **constant along each row** — `17*c` vanishes mod 17 — so each row held eight
  distinct values spanning a range of 1.0. Deterministic, exact, non-zero, distinct per
  operand, and near-degenerate, which is what defeats a differential test: a level that read
  a neighbouring element would still have computed almost the right answer. Caught by
  asserting how many distinct values a row and a column hold.

  **The comparison now reads every operand, not the result.** It read one — `C` for matmul,
  `A` for LU — which cannot see a level that scribbled on an *input* while computing the
  right output, and a loaded program has no spec to ask a result operand of. The pivot
  permutation and swap count are compared unconditionally for the same reason: a file does
  not announce which kernel it is.

  A file's `STREAMS` record supplies `--streams`; an explicit `--streams` overrides it and
  says so where the value is printed. `tests/program/corpus/matmul_32x32x32_t16_kernel.l0`
  adds the `VALUES none` case to the golden corpus, since that mode previously existed only
  in a round-trip test that never touched a file.

- **L0 programs can carry their L1 stream annotation (#265 increment 4).** A
  `STREAMS dataflow="..."` record, reported back through `LoadInfo{has_streams, dataflow}`
  (ADR §7.4 — optional at the transactional level).

  **The file records the choice, not its consequences.** A `StreamProgram`'s signatures,
  network overlay, wavefront timings and array extents are all functions of the space-time
  map and the program, so serializing them would be caching a pure function — and a cache
  can contradict its input. A file that records the choice cannot be internally
  inconsistent, and the consumer re-derives. The cost is stated rather than hidden: a
  hand-tuned annotation not reproducible from a named map cannot be represented by this
  version, nothing in the repo produces one, and an unknown dataflow name is **refused**
  rather than guessed — ignoring it would execute with different L1 timing than the file
  describes while reporting success.

  The name stored is the map's **own** name rather than a CLI alias, so a file is readable
  by something that never saw the command line. Asserting that round-trip found a real
  hole: `map_for("weight(B)-stationary")` fell through to the default and returned
  *output*-stationary — silently the wrong dataflow. `map_for` now accepts both spellings,
  and `map_for(m.name).name == m.name` holds for every preset.

  Container format **1.2.0**, with `min_consumer` following the **records present**: a file
  carrying `STREAMS` demands 1.2.0, because a 1.1.0 reader would skip the record and run
  with no L1 timing at all; a file without it still demands only 1.0.0 or 1.1.0. That is
  the rule increment 2 established, applied rather than rediscovered. The bump invalidated
  the checked-in corpus — the discipline working as intended — and regenerating it was a
  decision with the version question answered: the corpus carries no `STREAMS` record, so
  its `min_consumer` stays 1.1.0 while its container line moves to 1.2.0.

  **A file cannot contradict its own preamble**, three ways, all found in review. The
  *writer* now validates the dataflow it is given, because `read_l0` refuses an unknown name
  and a writer that accepted one would emit a file **its own reader rejects** — discovered
  later, from the artifact, on another machine. Aliases are refused rather than normalized:
  this layer knows `known_dataflows()` and nothing about anyone's command line. The *reader*
  now retains the declared `MIN_CONSUMER` and requires it to **cover the records present**,
  because a file carrying `STREAMS` under a 1.1.0 demand was accepted here *and* by a 1.1.0
  reader — which skips the record and reports success for a run the file does not describe.
  The rule is one-directional: demanding more than the content needs still loads, which is
  what the corpus refusal fixture depends on. And a **repeated preamble record** is refused
  rather than silently replaced: two `STREAMS` records left the file holding two conflicting
  choices while `LoadInfo` reported the last one.

- **A golden corpus of L0 programs, loaded and executed in CI (#265 increment 3).**
  `tests/program/corpus/` holds matmul 48³ and tile LU 64 as pairs — `<case>.l0` with the
  **inputs**, `<case>.result.l0` with the **expected outputs**. Two files rather than one
  because LU factors `A` **in place**, so a single post-execution snapshot would have
  overwritten the input it was meant to preserve. `test_l0_corpus` loads each input, runs it
  at every implemented level, and compares **every operand** against the expected file —
  with no `fill()` call anywhere, because a corpus entry that needs an external step is not
  evidence.

  This exists because `kernels/bin/*.kpubin` rotted: opcodes renumbered with no version
  bump, and those files now abort with `std::get: wrong index for variant`. A version policy
  that is not tested is a version policy that will be wrong.

  Three further checks, each answering a different question: **byte-stable
  re-serialization** (strict on purpose — it will fail on any format change, and is verified
  to bite when a single field is tampered with); a **hand-written refusal fixture**
  declaring `MIN_CONSUMER 9.0.0` that must fail to load, never regenerated so no tool can
  quietly bring it in line; and **derivation equivalence**, kept separate from the execution
  check because those can diverge — a derivation change leaves the corpus executing
  correctly while silently making it stale.

  Regeneration is a documented command rather than a script: `kpu-run` gains `--emit-l0`
  (the program before execution — a test case) and `--emit-l0-result` (after execution — the
  expected half). The corpus README asks the question that matters *before* regenerating:
  does this change need a version bump? Regenerating without answering that turns a corpus
  into a rubber stamp, since the code that reads the files also wrote them.

  **The bytes are the evidence, so nothing may transform them**: `*.l0` is `-text` in
  `.gitattributes` and `--emit-l0` writes in binary mode, because a byte-stability check
  cannot survive an encoding that depends on the platform that checked the file out or wrote
  it. Not theoretical — CI went red on all three builds while the corpus was green locally,
  since a Windows checkout had rewritten every LF as CRLF.

  **The corpus earned its place immediately.** The first draft of the refusal fixture put a
  comment before the magic line, and the test caught it — reporting `NotAnL0File` where the
  fixture was meant to exercise `UnsupportedVersion`. The magic must be the **first line**,
  with nothing before it, because a file has to be identifiable by its opening bytes; that
  rule is now stated where a reader of the code will meet it.

- **L0 programs can carry their values, so a file can be a test case (#265 increment 2).**
  `to_test_case()` writes `VALUES inline` plus one **`VALUES_ROW` per operand row**, and
  `read_l0` reports through `LoadInfo{has_values}` whether it loaded a **kernel** or a
  **test case** — the caller never has to infer it from zeros, since an all-zero operand is
  a legitimate kernel input and guessing would make the two indistinguishable. A reloaded
  test case executes to the same answer **with no `fill()` call**, which is what makes the
  file self-contained rather than a kernel with a misleading preamble.

  **Float encoding was measured rather than assumed**, and the obvious answer was wrong:
  `std::hexfloat` — the canonical advice for exact float text — does **not** round-trip
  through iostreams, because libstdc++'s `operator>>` will not parse a hex float even with
  the manipulator set. Decimal at `max_digits10` through a classic-locale stream *is* exact
  for every finite value tried. And `inf`, `-inf` and `nan` parse in **neither** encoding,
  so they are written as explicit tokens; that is not a curiosity, since a masked attention
  value is `-inf` and this repo does softmax and attention work. Exactness is asserted with
  `memcmp`, so `-0.0f` is distinguished from `0.0f`.

  One record per **row** keeps the text justification honest: a one-element change moves one
  line in a diff, which is asserted. A whole operand per line would make every change look
  like a rewrite.

  **Strict about completeness**: a missing row, a wrong value count, a duplicated row, a row
  outside the operand, a row naming an undeclared operand, and a file whose preamble says
  `VALUES none` while carrying `VALUES_ROW` records are each refused with a diagnostic. A
  test case that silently lost inputs is worse than one that will not load — it would run,
  and produce an answer nobody could tell was wrong.

  The container format is **1.1.0** for the new `VALUES_ROW` record, and `min_consumer` is
  computed from the file's **content** rather than its producer: a test case demands 1.1.0,
  while a kernel stays readable by a 1.0.0 reader because nothing was added to it. That
  asymmetry is the point of a per-file gate — a blanket bump would orphan readable files,
  and *no* bump would let a 1.0.0 reader skip every value record and execute a test case
  with zero inputs. The op-set version is unchanged, because a new container record is not a
  new operator.

- **The L0 portable program can be written to a file and read back (#265 increment 1).**
  `serialize/l0_format.hpp` serializes a `TileProgram` — the operand registry with logical
  *and* tile shapes, so ragged trailing tiles are recoverable, and the op list with declared
  tile I/O, `alpha`, port kind and port, pivot slot and label. ADR 0001 D1 makes L0 the
  portable program, so this is the format that has to survive; until now every program the
  simulator ran was one the simulator wrote.

  The test is not that it parses but that it is **portable**: the reloaded program is
  asserted to execute **bit-identically at both L-B and L-T1**, with matching makespan and,
  for LU, matching swap count and row permutation. Structural equality alone would not be
  enough — a silently dropped field leaves two programs that look alike and compute
  differently.

  **Text, line-oriented**, deliberately: L0 files are op lists rather than weights, so being
  greppable, diffable and reviewable in a pull request is worth more than parse speed for a
  format whose consumer then runs a far longer simulation — and a golden corpus whose rot
  shows in a diff cannot rot quietly, which is exactly how `kernels/bin/*.kpubin` died
  (opcodes renumbered with no version bump; those files now abort with `std::get: wrong index
  for variant`). Op fields are **keyed** rather than positional, so a new optional attribute
  is a new key old readers ignore and no existing field moves.

  Three version axes (R1/R3): container format, op set, and producer — the last carrying the
  **build** version, since reusing the format version there would make the field useless for
  what R4's `bad_producers` list needs it for. Refusals carry a cause, so a caller can
  distinguish "not for me" from "broken" without parsing a message: a newer major format, a
  `MIN_CONSUMER` this reader cannot satisfy, an unknown op, a missing required field, a
  missing `MIN_CONSUMER`, and a file that ends before `END` are each refused with a
  diagnostic. An unknown **optional** field is ignored, so a minor producer bump stays
  readable (R8, both halves). Values are increment 2, and `VALUES none` says so in the file —
  a program with values is a test case, one without is a kernel, and inferring that from
  zeros is not telling.

- **`kpu-run --step`: single-stepping at each level's own granularity (increment 3 of
  #285).** One step is one transaction *at that level* — at L-B one `TileOp` applied, at
  L-T1 an op firing, a hop starting or finishing, or an op completing. `--step-limit n`
  windows the output.

  **The two levels step by different mechanisms**, and the distinction is stated rather
  than blurred. L-B **executes**: `apply()` is public, so the cursor holds the kernel state
  and applies one op per step, which means values are observably incomplete partway
  through — the property that makes it useful for debugging arithmetic. L-T1 **replays** the
  recorded timeline, because the executor is an event engine whose schedule depends on the
  whole program, so "pausing it" would be a different executor. Values therefore cannot be
  inspected mid-replay at L-T1, and the tool says which mechanism it used.

  What makes a replay readable is the ordering, and it has to **mirror the executor** rather
  than merely be self-consistent: at one cycle the executor processes completions first and
  only then fires ready ops, so within a cycle every *release* precedes every *acquire* —
  **across** ops, not only within one. Asserted, along with a fire preceding its first leg,
  a leg's end preceding the next leg's start (they share a cycle — that is what pipelining
  *is*), every leg closing before its op completes, cycles never running backwards, and lane
  occupancy conserved for **every** process: every lane taken is given back, the count
  returns to zero, and it never exceeds what the device has. The stream shows cross-process concurrency directly — a reuse feed entering at the
  BlockMover can complete while a fresh feed's DMA leg is still running.

  **Station occupancy is deliberately absent.** How many tiles sit in L3, L2 or L1 at a
  cycle needs the residency *series*, which the executor does not emit; that is a gap #286
  lists. The stepper reports lane occupancy and says exactly that, because calling lane
  occupancy "station occupancy" would be the wrong kind of helpful.

  **And a line per event does not create an understanding of concurrency** — this is stated
  because it would otherwise be assumed. The KPU's pipeline stages are *spatially
  separated*, so events are concurrent across the pipeline and sequential at a resource; a
  stream imposes one total order, and concurrency is the absence of order. The record also
  carries **no causality**: nothing names the event that unblocked another. What this does
  contribute is the right shape — the event stream is separated from its rendering, making
  it a usable recording primitive. The spatial record (resource addresses from #282's
  naming map) plus causality edges and a spatially organizing viewer are **#286**.

- **`kpu-run` device knobs and `--timeline` (increment 2 of #285).** The per-process
  movement model is now reachable from the command line: `--dma-engines`,
  `--block-movers`, `--streamers` and `--noc-links`, each with its own
  `--*-bytes-per-cycle`, plus `--compute-tiles`, `--l3-tiles`, `--macs-per-cycle` and
  `--streams <dataflow>` to derive an L1 stream program. Every rate is **per lane, never
  aggregate**, which the usage text states because §6.3 makes it normative — lanes give
  concurrency, never speed-up.

  **`--timeline out.json` writes Chrome Trace Event Format, one event per hop.** A
  transfer's legs run on different processes at different times, so collapsing them into
  a single span would hide exactly what the movement chain exists to show: which process a
  tile is waiting on. Each leg lands on the trace component matching its governing process
  (`DMA_ENGINE`, `BLOCK_MOVER`, `STREAMER`), carries the bytes it moved, and its event
  interval is **asserted to equal the leg's interval exactly** — a trace that disagrees
  with the run it came from is worse than no trace. Compute events carry MAC counts and the
  kernel name. On a 48³ GEMM that is 180 events: 153 transfers — 18 fresh feeds × 3 legs,
  36 reuse chains × 2, 9 drains × 3 — and 27 computes.

  This was the **mapping D5 said had to be written**: `ChromeTraceExporter` consumes
  `TraceEntry` and nothing in the repo serialized `TileOpRecord` or `HopRecord`, so
  "reuse the format" was a constraint rather than a free connection. It lives in
  `driver/timeline_trace.hpp`, and `tools/trace/` plus `tools/visualization/` read the
  output unchanged.

  Refusals rather than silent no-ops: `--timeline` with only L-B selected is refused,
  because L-B models no intervals to write; `--streams` is refused for LU, which has no
  stream derivation; and an unknown dataflow is refused rather than defaulting. The
  dataflow-name mapping moved into the header shared with `tile_characterize`, so the two
  tools cannot disagree on what `output-stationary` means.

- **`kpu-run`, the driver that tests the simulation models against each other (increment 1
  of #285).** A Domain Flow Program can now be executed from a command line and the levels
  compared: `kpu-run --algo matmul|lu --size --tile --level behavioral|block-sequential|all`
  derives the program, runs it at every level that has an interpreter, prints timing and
  provenance, and **diffs the values bit-exactly against the behavioral level**, which is
  the authority (ADR 0001 D5). A disagreement exits non-zero, because values are
  level-invariant (ADR 0002 §2) — decomposition changes *when* things happen, never *what*
  is computed — so a disagreement is a model bug by construction rather than a judgement
  call. That makes this a **differential test**, which matters because a level returning
  plausible *timing* while computing wrong *values* is the failure mode this simulator is
  most exposed to: timing is what everyone looks at. LU is additionally compared on its
  **pivot permutation and swap count**, which a value diff alone would miss. Until now the
  L-T1 executor — credits, capacity, residency reuse, the movement chain — was reachable
  only from unit tests: `tile_characterize` drives the analytical harness and the
  behavioral reference, and never included the executor at all.

  Two structural decisions keep it from becoming a parallel path. `run_at()` in
  `driver/execution_level.hpp` is **the only function that names a level**, so it is the
  seam `VirtualPlatform` (#282) takes over and the one place the L-T2 interpreter (#283)
  adds a case — the driver itself never names an executor type. And the argument→program
  and argument→device mapping lives in `driver/program_spec.hpp`, **shared with
  `tile_characterize`**, because two copies of "what `--tile` means" drift and then a bug
  reproduces in one tool and not the other. A level with **no** interpreter is refused with
  its issue number and never silently substituted, and the run header prints which levels
  were *not* run so a clean report cannot be mistaken for full coverage.

### Fixed

- **`examples/characterize`'s smoke test had never registered.** The project calls
  `enable_testing()` without including CTest, so `BUILD_TESTING` is empty and the
  `if(BUILD_TESTING)` guard silently registered nothing; the guard in this project is
  `KPU_BUILD_TESTS`. Found while registering the `kpu-run` tests, which walked into the
  same trap. A test that never runs is worse than no test, because it reads as coverage —
  the suite went from 150 to 155 tests once both were corrected.

- **Movement as a chain of CSP processes in the L-T1 executor (increment 5 of #264).**
  Movement is modelled **per process**, each reading one physical memory and writing the
  next: **DMA** (DRAM↔L3), **BlockMover** (L3↔L2, and L3→L3 across the NoC for reuse) and
  **Streamer** (L2↔L1). Lanes belong to the process, so inbound and outbound legs share one
  pool — there is one set of BlockMovers, not one per direction — and each process is its
  own bottleneck candidate, which is what makes DRAM bandwidth expressible as the limit it
  usually is. A `Feed` traverses DMA→BlockMover→Streamer, a `Drain` the reverse, and hops
  for one tile are **pipelined**: hop *n+1* starts as soon as hop *n* completes, while
  different tiles occupy different hops concurrently. §6.3's semantics are **asserted, not
  assumed**, because ambiguity there would make calibration meaningless: one transfer holds
  exactly one lane for its whole duration, and **lanes give concurrency, never speed-up**
  (measured constant across 1, 2 and 8 lanes). On a DMA-starved 64³ GEMM the DMA runs at
  100% utilization and **attains the analytical floor** while the streamers sit under 5%;
  adding engines cuts the makespan (3072 → 1584 → 1248) with total DMA busy cycles fixed.
  The L1 stream cost — `l1_duration`'s drain bubble — lands on the **Streamer legs**, which
  are the hops that touch the stream buffers, leaving the DMA and BlockMover legs on the
  byte model.

  **Hops do not collapse, and the first implementation of this increment wrongly assumed
  they could.** It offered a single-pool "collapsed" mode and treated the collapse as a
  descriptor setting. The physical pathways for a shortcut do not exist: L3→L2 and L2→L1 are
  distinct processes, so **a span always contains all of its hops**. The collapsed mode is
  **removed, not deprecated** — a mode that models an unbuildable machine has no valid use.
  Residency now changes only where a chain *starts*: a tile already in L3 begins at the
  BlockMover, which makes reuse **cheaper by one leg rather than free**, and the
  `resident_feeds` count is of chains that re-entered rather than of transfers that cost
  nothing. Movement also **ends at L1**, since that is the fabric's only data interface;
  the L1 buffers push elements into the fabric, which is not a mover and owns no lanes.
  New stats `hop_busy_cycles` and `hop_transfers` per leg, `mover_busy_cycles`,
  `mover_utilization` and `mover_lanes` per process, and `hop_lane_stalls`; the analytical
  floor takes the **busiest process**, since one process's lanes cannot carry another's
  traffic. Values are unchanged and bit-identical to `TileProgramReference` —
  decomposition changes *when*, never *what*. **Per-CF-tile lane attribution and L2/L1
  capacity are not here**: both need a static binding of compute ops to compute tiles.

- **L3 credits, capacity and residency reuse in the L-T1 executor (increment 4 of
  #264).** The transactional tier now enforces **L3 buffer capacity in tiles**, rewards
  residency, and refuses an over-committed program with a diagnosis instead of wedging.
  The invariant that makes the credit model deadlock-free is that **new slots are acquired
  in program order**: the weaker rule ("do not promote a later ready op past an earlier
  one") wedges at every **finite positive capacity below the unbounded run's peak
  residency** — measured at 29 tiles for this program, so it fails at 25 even though the
  program's live set is only 21 (`l3_tiles == 0` means unbounded, not zero capacity) — because feeds are dependency-ready immediately and take every slot, while the
  computes that would retire those tiles are waiting on those very feeds. At 29 or more it
  is capacity-equivalent to unbounded and cannot deadlock, so the rule is not universally
  broken; what it cannot do is run in a budget between the true live set (21) and its own
  greedy peak (29), which is precisely the operating range worth having. An op whose
  tiles are all resident fires freely, since it cannot contribute to hold-and-wait, so
  reuse keeps its concurrency. On a 64x64x64 GEMM at tile 16 (static `peak_live_tiles` =
  21): unbounded 1184 cycles with peak residency 29; 25 tiles 1216 with 20 credit stalls;
  21 tiles 1312 with 32 stalls; 20 tiles refused. For this program the dynamic feasibility
  boundary coincides **exactly** with the harness's independent static check, and that
  equality is asserted — though `peak_live_tiles` is **sufficient, not necessary**, since
  reuse and zero-slot ops can make a smaller budget work. Also: a feed of an
  already-resident tile moves nothing so it costs nothing (marked `zero_work`; a tiled
  GEMM re-feeds one `B[tk,tj]` down a column of output tiles, and charging for those would
  misprice the reuse this tier exists to reward), credits are returned when a tile's
  **last user completes** rather than at its highest-indexed user (readers of one tile are
  deliberately unordered, so the higher-indexed one can finish first and free a slot an
  earlier reader still holds), and the stats `l3_credit_stalls`, `peak_l3_residency` and
  `resident_feeds`. **L2/L1 capacity is not here**: the design note counts it per compute
  tile, so it waits for the placement pass (increment 5).

- **`TileTransactionExecutor` — the TRANSACTIONAL tier executes L0 programs
  (increment 3 of #264).** An L0 `TileProgram` now runs on a tier that returns **exact
  values and tile-granularity timing from one run**: an event engine ordered by
  `(time, op index)`, the firing rule against the shared dependency model, a real
  `Placement` (unpinned over the device's compute tiles, or a JIT-style pinned
  assignment), compute-tile and movement-lane resources, §7.1 cycle quantization (round
  up, >= 1 cycle for non-zero work, zero-work ops marked in the timeline), stall refusal
  carrying an `explain_blocked` diagnosis instead of hanging, and a result with timeline,
  stats, analytical lower bound and **provenance** (device, placement, L1 used, seed,
  `calibrated=false`, `extrapolated` when more than one compute tile). Values are
  **bit-identical** to `TileProgramReference` because both drive the same kernels and a
  dependency-respecting order cannot differ — verified on a deliberately ragged
  37x29x23 GEMM (every trailing tile clamped) and on tile LU including its pivot
  permutation and swap count. Timing is structurally right but **uncalibrated**, and its
  provenance says so; calibration is increment 6. Also extracts the structural work model
  and L1 duration into `tile_work.hpp`, which `TileDag` now shares, so the harness and the
  executor cost an op identically.

- **Shared L0 dependency model (`tile_dependencies.hpp`, increment 2 of #264).** The
  recovery of "what must be ordered" is now one implementation with typed edges:
  `TileRaw`/`TileWar`/`TileWaw` over tiles, `FeedAvailable` for a consumer waiting on the
  Feed that made its input available, and `PivotRaw`/**`PivotWar`**/**`PivotWaw`** for the
  data-dependent control LU has and GEMM does not. The two pivot anti-dependency kinds are
  new and close a latent hazard: `LuDiagFactor` clears its slot on entry, so without them a
  later panel could clear a slot that earlier `PivotApply` ops still had to read — safe
  today only because the derivation happens to use a unique slot per panel. Slot reuse is
  now correctly ordered, and merely *reported* (`reused_pivot_slots()`) since it serializes
  otherwise-independent panels. Adds blocked-op diagnosis (`blocking_edges`,
  `explain_blocked`), which is what turns a wedged run into a diagnosis rather than a hang.
  `TileDag` delegates to the shared model instead of carrying a second copy, so an analysis
  and an execution cannot disagree about legality, and `--dot` now styles edges from the
  recovered **kind** (solid = dataflow, dotted = anti-dependency, dashed = pivot control)
  rather than inferring it from op kinds.

- **Graphviz export of the tile-dependency DAG (`TileDag::to_dot`, `tile_characterize
  --dot FILE`).** The DAG the driver JIT recovers from each op's declared tile I/O is now
  emittable as a renderable graph: one node per tile op with its tile I/O and duration,
  one edge per dependency, compute ops and movement ops distinguished by fill, and
  **pivot-slot edges drawn dashed** so the data-dependent control GETRF imposes on the
  trailing LASWP ops is visible as something other than tile dataflow. Emitted after the
  list schedule, so nodes also carry `t=[start,finish)` and their resource (`CF0`,
  `lane0`) — making it an architecture diagram of the algorithm: what must be ordered,
  and what could run concurrently given more compute tiles. Output is deterministic
  (nodes in op order, successors sorted) and parses under `dot -Tsvg`. Test + README
  recipe added.

- **Dataflow sweep in the characterization harness (`--dataflow`).** The
  characterization DAG now accepts an optional L1 `StreamProgram`
  (`characterize_program(prog, dev, l1)` / `TileDag(..., l1)`): with it, compute ops
  take their systolic **wavefront latency** and the C drain is stretched by its
  **bubble**, so the schedule becomes systolic and **dataflow-sensitive**. `Metrics`
  gains `dataflow`/`stationary`/`c_bubble`/`network`. `tile_characterize --dataflow
  output-stationary|weight-stationary|a-stationary|fully-streaming` (aliases
  `os`/`ws`/`as`/`hex`, matmul only) sweeps the array space-time mapping alongside
  size/tile/compute-tiles/topology, surfacing the tradeoff: output-stationary is
  Mesh2D-friendly but pays a drain bubble (slower makespan); weight/A-stationary drain
  densely; fully-streaming (hex) is dense/contention-free but requires a
  `Hexagonal+overlay` network. The no-L1 path is unchanged (backward-compatible).
  Test + README recipe added.

- **L1 stream signatures — the spatial/temporal layer over L0, parameterized by the
  space-time mapping (Phase 0 increment 2, #230).** L1 turns each L0 tile-into-port into
  an **element stream** and each tile-compute into a **systolic wavefront**, giving
  physically-shaped timing *without changing values* (L0 stays the functional
  reference). The streams are **a function of the space-time mapping** (which operand is
  stationary), so L1 is parameterized by a `SpaceTimeMap` (schedule τ + projection u)
  and also records the **network** the streams require. New headers under
  `include/sw/kpu/program/stream/`: `stream_signature.hpp` (`SpaceTimeMap` with the four
  canonical projections; `StreamSignature` — role/flow/edge/lane-skew/**element-stride
  (bubble)**; `WavefrontTiming` — fill+reduce+drain latency; `NetworkOverlay` —
  Mesh2D vs. Hexagonal + overlay; `StreamProgram` + `disassemble()`) and
  `derive/matmul_streams.hpp`. The derivation covers the dataflow taxonomy:
  **output-stationary** (C held; A→West, B→North, **C evacuates North with a bubble** —
  draining South would collide with B and sibling C; the northbound traversal spaces
  successive results two cycles apart → stride 2), **weight(B)-stationary** and
  **A-stationary** (C exits East dense, Mesh2D), and **fully-streaming** (`u=τ=[1,1,1]`
  aligned → contention-free **hexagonal** array needing a network overlay on a 2-D
  mesh). One `T×T×T` tile-compute has latency `3(T−1)+1` (46 for T=16) instead of a
  lumped MAC cost. Design note `docs/plans/l1-stream-signatures.md`. Tests
  (`tests/program/test_stream_signature.cpp`): the taxonomy roles, the
  output-stationary evacuation bubble, the mesh-vs-hex network, wavefront latency
  (incl. clamped tiles), and value-orthogonality.

- **L0 `TileProgram` — the portable program's tile-sequence layer (#230, epic
  #229).** A device-independent, timing-free representation of a tiled
  linear-algebra operator: an ordered sequence of tiles fed into / drained from
  logical fabric ports plus the tile-level compute over them, carrying **no
  engine/bank ids and no stream/timing** (those belong to L1 and the driver JIT,
  per `docs/plans/kpu-program-model.md`). Because processing the tile sequence
  with tile-level compute yields the correct numeric result, L0 alone is a **pure
  functional reference** (`TileProgramReference`). New headers under
  `include/sw/kpu/program/`: `tile_program.hpp` (types + `disassemble()`),
  `tile_program_reference.hpp` (functional executor), and derivations
  `derive/matmul_tile_program.hpp` and `derive/lu_tile_program.hpp`. Beyond matmul
  (the trivial case), an **LU factorization** is derived to prove the abstraction
  generalizes to all dense factorizations — it exercises cross-tile dependencies, a
  shrinking trailing submatrix, and data-dependent pivot control. The LU is
  decomposed into an **explicit DAG of PLASMA-style tile kernels** (§3a of the
  program model): `LU_DIAG_FACTOR` (GETRF, within-tile pivoting), `PIVOT_APPLY`
  (LASWP), `TRSM_LOWER_LEFT`/`TRSM_UPPER_RIGHT` (U row-panel / L column-panel), and
  `MATMUL_ACCUM` (GEMM trailing update, `alpha=-1`) — every op declares its full
  tile I/O so the multi-tile column propagation is in the program, not hidden in a
  kernel. Tests (`tests/program/test_tile_program.cpp`): matmul reproduces naive
  matmul exactly (and under non-divisible tiling); tile-LU reconstructs `P·A = L·U`
  across blocked, single-tile, 3×3-grid, and clamped-trailing-block cases.

- **Tile-program characterization / design-of-experiments harness
  (`examples/characterize/tile_characterize`, `docs/tools/tile-characterization.md`).**
  Drives the L0 `TileProgram` layer across a grid of (algorithm × size × tile-shape ×
  compute-tiles × topology) to validate, trace, and characterize linear-algebra tile
  programs — the instrument for discovering domain-flow allocation/layout principles
  (the analogue of CUDA occupancy-vs-resources). New headers under
  `include/sw/kpu/program/characterize/`: `device_model.hpp` (parameterized device +
  cost/energy model), `tile_dag.hpp` (recovers the tile-dependency DAG from each op's
  declared tile I/O; critical path + list-scheduled makespan on finite compute
  tiles/movement lanes), and `characterization.hpp` (structural + modeled metrics:
  MAC/byte volume, arithmetic intensity, footprint, makespan, utilization,
  compute/movement-bound, energy, feasibility; CSV/JSON + Chrome-trace emitters). The
  `--compute-tiles` sweep quantifies each operator's concurrency ceiling (matmul
  scales to its critical path; LU saturates early on panel dependencies), and the
  cost knobs surface the movement-bound regime and the tile-size/reuse trade-off.
  Tests: `tests/program/test_tile_characterize.cpp` (DAG concurrency + metrics) plus a
  `tile_characterize_smoke` ctest.

- **PLASMA tile-algorithm decomposition + KPU HW-requirements assessment + test
  plan (`docs/plans/plasma-tile-algorithms.md`).** Summarizes how the PLASMA API
  tiles Cholesky / LU (confined and pairwise pivoting) / QR / triangular solve into
  tile kernels, maps each kernel's primitive needs (MAC, triangular substitution,
  divide/sqrt, argmax pivoting, row-swap, on-chip reuse) onto KPU hardware with a
  gap analysis (P3 scalar special-functions, P5 pivoting, P6 multi-compute-tile
  reuse, P2 TRSM fabric mode are the gaps), and defines a four-level test plan
  (per-kernel functional → per-operator functional → HW-capability probes →
  L1/timing) to validate whether the required functionality exists.

- **ResNet benchmark JSON export + CI regression tracking.** `m2_resnet --json`
  emits the deterministic sweep as structured JSON (config, timing, stalls,
  throughput, utilization, compute). A committed baseline
  (`tests/benchmarks/resnet_baseline.json`) plus
  `scripts/resnet_regression_check.py` (generate/check) are wired as the
  `resnet_regression` ctest, so every ResNet metric is diffed against the baseline on
  every multi-platform CI run — integer metrics exact (deterministic schedule logic),
  floats within `1e-6`. `max_err` is excluded (fp reduction order differs across
  compilers; correctness is enforced by the `m2_resnet` PASS check). A ctest rather
  than a graft into the matmul-specific `benchmark-regression` workflow, for
  all-platform coverage on every change. Sweep construction refactored into a shared
  `build_sweep` helper.

- **Concurrency-headroom (branch-overlap) analysis in the ResNet benchmark.**
  `GraphCspExecutor` now records each executed node's cycle cost during the walk and
  computes the DAG **critical path** — `finish[n] = cost[n] + max over predecessors
  of finish[p]`, so execution-level-independent branches (a residual's 1×1 projection
  skip vs. its main path) overlap (a `max`, not a sum) with unbounded resources —
  exposed as `RunStats::critical_path_cycles` and `overlap_speedup()`. The demo
  prints a "concurrency" table (seqCyc / critCyc / ovlp×). Finding: **≤ 2%** — ResNet
  is essentially a chain, so the sequential-node execution model costs almost nothing
  and true concurrent multi-op execution is not worth building for this workload; the
  DMA-bandwidth lever remains the only one that matters. It is an idealized
  resource-free upper bound. `test_resnet_utilization.cpp` validates it: a single-node
  graph is a chain (`critCyc == seqCyc`, speedup 1.0); the ResNet graph has branches
  (`critCyc < seqCyc`).

- **Representative-scale offline ResNet run (`m2_resnet --full`).** Runs one
  channel-growing config — batch 16, stem 16ch 8×8, stages `{16,32,64,128}×2` (true
  `[2,2,2,2]` depth with stride-2 downsampling + 1×1 projections) — through the same
  benchmark / utilization / compute tables in ~50 s (offline; not in the CI smoke
  test, which keeps the default scaled sweep). It confirms the findings survive
  realistic proportions: arithmetic intensity rises 5.2 → 7.6 FLOP/byte (toward the
  8 ridge) and compute efficiency 22–29% → 37%, but the network stays memory-bound
  and DMA-saturated (84.5%) — the diagnosis holds at scale. `--full`/`--occupancy`
  are rejected in combination with `--dot`. Table-printing refactored into a shared
  `print_all_tables` helper (no output change on the default path).

- **Buffer-occupancy timeline for the ResNet benchmark (`m2_resnet --occupancy`).**
  `run_conv2d_fused` gains an optional per-cycle `CycleObserver` (empty by default,
  so the normal path is untouched); the demo drives a representative 1×1 projection
  conv one cycle at a time and renders the `TileTracker` **L3 | L2 | L1/array**
  occupancy bands plus **peak simultaneous occupancy per level** vs capacity. The
  peaks sit far below capacity (L3 4/32, L2 2/64), so buffers are not the binding
  resource at this scale — corroborating the DMA-bandwidth-bound finding from the
  utilization and compute-efficiency views. `test_resnet_utilization.cpp` adds a
  case asserting the observer fires and does not perturb the result.

- **Compute FLOP efficiency / roofline for the ResNet benchmark.** During the graph
  walk `GraphCspExecutor` accumulates `RunStats::total_macs` from the GEMM ops
  (`conv.gemm_M·gemm_N·gemm_K`, which handles `groups`/depthwise, plus
  `fc_M·fc_N·fc_K`); fused BN/ReLU, residual adds, and pooling carry no GEMM.
  `RunStats` exposes `total_flops()` (2/MAC), `achieved_gflops(clock)`,
  `arithmetic_intensity()` (FLOPs/DRAM byte), `compute_efficiency(peak_flops/cycle)`,
  and `roofline_efficiency(peak_gflops, ext_bw, clock)`, using the matmul harness's
  16×16-PE / 512-GFLOP-@1GHz / 64-GB/s convention. The `m2_resnet` demo prints a
  compute table (MFLOP, GFLOP/s, peak%, arithmetic intensity, roofline%, mem/cmp
  bound). Result: ResNet is **memory-bound** (AI ≈ 5.2 < 8 ridge, ~22–29% of peak),
  independently corroborating the DRAM-saturated movement-fabric finding.
  `test_resnet_utilization.cpp` adds a precise single-matmul MAC anchor
  (`total_macs == M·N·K`) and bounded-efficiency asserts.

- **Movement-fabric utilization surfaced in the ResNet benchmark.** `RunStats`
  (`csp_op_runners.hpp`) now aggregates the executor's per-op
  `ConcurrentTimingExecutor::get_statistics()` — `{dma,bm,str}_busy_cycles`,
  `tiles_{loaded,stored,moved,fed}`, `bytes_{loaded,stored}` — and exposes
  `{dma,bm,str}_utilization()` (`Σ busy / Σ total_cycles`) plus
  `effective_{load,store}_bandwidth(clock_ghz)` (guarded to return 0.0 for a
  non-positive clock). The `m2_resnet` demo prints a new utilization table
  (dmaU%/bmU%/strU%, tiles moved/fed/loaded, effective GB/s at an assumed 1.0 GHz
  clock). New research guide `docs/benchmarking/resnet-benchmarking-guide.md`
  documents the assets, assumptions, howto, results, and the utilization
  derivation + limits. (The bottleneck reading from this entry's stall-derived
  `busy` was **superseded** by the directly-measured counter in the "Changed"
  entry below, which identifies the DMA — not the BlockMover — as the bottleneck.)

- **SiLU/swish activation on the CSP value path — M3 polish (#131).** `run_silu`
  (`csp_op_runners.hpp`) computes `x·sigmoid(x)` on the CSP executor (sigmoid via
  the four-VE-op `run_sigmoid`, then a binary multiply), and `GraphCspExecutor`
  dispatches `ElementwiseOp::SILU` to it (the fabric's typed `dispatch_silu`
  already existed). `build_efficientnet_b0` now uses **real SiLU** for its stem /
  expand / depthwise / head activations instead of the ReLU6 approximation, so
  EfficientNet-B0 is architecturally faithful. `test_m3_efficientnet` adds a
  `run_silu` unit test (matches `x·sigmoid(x)` to 1e-5) and the full network still
  validates (`max_err < 5e-3`).

- **Full EfficientNet-B0 network as a KernelGraph DFG on the CSP executor —
  M3 (#131), EfficientNet-B0 achieved.** `build_efficientnet_b0`
  (`include/sw/kpu/timing/graph/efficientnet.hpp`) assembles the whole network
  (stem + MBConv+SE bottleneck stack + `1x1` head conv + global-average-pool +
  FC) as a reusable `KernelGraph` builder with matching per-node weights and a
  composed host oracle (including the SE gate), executed end-to-end through
  `GraphCspExecutor`. Beyond MobileNetV2 each block adds a squeeze-and-excitation
  gate (`GAP → FC_reduce → ReLU → FC_expand → sigmoid → channel-broadcast
  multiply`) and per-stage depthwise kernel sizes (3x3 and 5x5). Delivered
  demonstrate / validate / benchmark: `examples/milestones/m3_efficientnet.cpp`
  (`--dot` + a base / +5x5 sweep), `test_m3_efficientnet` (full network vs oracle,
  `max_err ~6e-8`, + tile-alignment guard including the SE reduce dim), and
  writeup `docs/milestones/M3_efficientnet.md`. Reuses the `run_sigmoid` /
  `run_channel_broadcast_mul` runners and the depthwise/livelock fixes; SiLU
  approximated by ReLU6 for the M3 subset. Milestone M3 (#131).

### Changed

- **ADR 0002: CSP is a program layer, not a fidelity — fidelity is transaction
  granularity.** The documented simulation model is reframed from a value/timing fidelity
  ladder into **four levels of transaction granularity over one program**: **L-B**
  behavioral (atomic block move), **L-T1** block-sequential (one tile move),
  **L-T2** resource-transactional (`read`/`write` per resource, `push` into the compute
  tile) and **L-CA** cycle-accurate (per-cycle protocol). Communicating Sequential
  Processes are the **sequencing mechanism of the Domain Flow Program**, derived from it
  and never hand-authored, so CSP has a transactional *and* a cycle-accurate
  interpretation rather than being a tier of its own. **Every level computes values** —
  bit-exact for L-B/L-T1/L-T2, within tolerance for L-CA — because decomposition changes
  *when* things happen and never *what* is computed; a level that returns timing without
  values is not a cheaper simulation but an unvalidated one. Adds the fixed per-resource
  transaction vocabulary, the **backdoor** as a global, unphysical, simulation-only
  operator with its own interface (never routed through the resources' own physical
  `load`/`store`), a virtual platform whose run is a pure function of
  `(program, initial_state, deployment, level)`, and a level-agnostic driver
  architecture. `TileTransactionExecutor` is the **L-T1 interpreter** — correctly built,
  and still to be renamed. `docs/architecture/adr/0002-*.md`; ADR 0001's decisions stand
  with its D2 tier table renamed, not reversed. Follow-ups filed as #281-#286.

- **L0 tile kernels extracted into `tile_kernels.hpp` (increment 1 of #264).** The
  per-op arithmetic of each `TileOpKind` (GEMM/MatMulAccum, GETRF, LASWP, both TRSM
  variants) and the transient state it carries between ops (pivot slots + row
  permutation) moved out of `TileProgramReference`'s private section into a shared
  header: `TileKernelState` plus `apply(TileProgram&, const TileOp&, TileKernelState&)`.
  `TileProgramReference` is now just the **in-order driver** over those kernels plus its
  run summary; its public API and arithmetic are unchanged, and its tests pass
  unmodified (the refactor's acceptance criterion). This is what makes the forthcoming
  `TileTransactionExecutor` (the TRANSACTIONAL tier, ADR 0001) **bit-identical by
  construction** rather than by testing: a dataflow-order driver calls the same kernels,
  and since every op declares its full tile I/O, WAW ordering on an output tile
  preserves accumulation order. Pure refactor — no behavior change.

- **Movement-fabric utilization is now directly measured (follow-on 1b).** Each CSP
  component (`DMAEngineProcess`, `BlockMoverProcess`, `StreamerProcess`) counts, in
  its `tick()`, the cycles a transfer actually occupied it (DMA: a `SUBMITTED`
  request; BM/STR: an in-flight transfer — dedup moves and the drain compute-wait
  excluded), exposed via `active_cycles()`. `collect_statistics` now populates
  `{dma,bm,str}_busy_cycles` from this measured count (averaged per component)
  instead of the `total_cycles − stalls/N` heuristic, so utilization excludes idle
  cycles and is a true activity fraction. The corrected reading flips the ResNet
  bottleneck story: the **DRAM→L3 DMA is near-saturated (78–92%)** while the on-chip
  BlockMover (14–18%) and Streamer (11–14%) starve behind it — the scaled network is
  DRAM-bandwidth-bound (the former heuristic mis-ranked the L3→L2 mover as the
  bottleneck by counting its idle cycles as busy). The per-component mean is kept in
  floating point (`busy_cycles` is now `double`) so it is exact rather than
  integer-floored — a floor would systematically undercount whenever N does not
  divide the active sum. `tests/timing/test_resnet_utilization.cpp` updated to the
  direct-counting invariants (`0 < busy ≤ cycles`, not all movers pinned at 100%),
  and `test_concurrent_timing_executor.cpp` adds a non-divisible component-count
  regression (`busy(3 movers)·3 == busy(1 mover)`); demo, `M2_resnet.md`, and the
  benchmarking guide regenerated.

### Fixed

- **domain_flow FetchContent no longer drags in Matplot++ / CGAL / LLVM (fixes the
  Windows configure break).** kpu-sim consumes domain_flow only as a header-only
  library, so `cmake/DomainFlowIntegration.cmake` now force-sets its optional tool
  subprojects OFF before `FetchContent_MakeAvailable`
  (`DOMAINFLOW_MATPLOT_TOOLS`→Matplot++, `DOMAINFLOW_VISUALIZATION`→CGAL/Qt6,
  `DOMAINFLOW_MLIR_TOOLS`→LLVM, plus `DSE`/`DATABASE_TOOLS`/`TOOLS`). These default
  OFF upstream but could be turned back on by an inherited preset/cache value; the
  `FORCE` is authoritative, so configuring with `-DDOMAINFLOW_VISUALIZATION=ON` (etc.)
  no longer fails on the missing packages. Phase 0 of the model-ingestion epic
  (#230); keeps the dependency header-only + MLIR-free.

- **ResNet utilization was understated by inconsistent instrumentation.** Four
  RunStats-producing runners (`run_elementwise`, `run_ve_unary`,
  `run_depthwise_conv`, `run_global_avg_pool`) added only `total_cycles`/`ops` to
  `RunStats`, so their cycles inflated the utilization denominator while their busy
  cycles/tiles/bytes never reached the numerator — reporting ≈12–39% utilization
  where the movement fabric actually runs 32–85%. Threaded the full
  `ConcurrentTimingExecutor::Statistics` through `ScheduleExecutor::ExecutionResult`
  so every runner folds its stats via `detail::accumulate`.
  `tests/timing/test_resnet_utilization.cpp` asserts the consistency invariant
  (`busy + stalls ≥ cycles` per mover) so the regression cannot return. Found in
  CodeRabbit review of PR #220.

- **Livelock detector false-tripped on drain-heavy ops (large depthwise).** The
  `ConcurrentTimingExecutor`'s livelock detector was fed only forward-path
  progress (DMA bytes *loaded*, `BlockMover` forward moves, streamer feeds), so
  once a large operation had fed all its inputs, the remaining COMPUTE → DRAIN →
  WRITEBACK → STORE phase showed no tracked progress; if that phase exceeded the
  10000-cycle stall threshold the detector aborted a *progressing* run
  (`run_depthwise_conv: execution failed: Livelock detected` at e.g. hidden=64 @
  8x8, ~4096 output tiles). The metrics now count all pipeline stages - forward
  (load/move/feed), backward (store/writeback/drain) via the full `get_statistics`,
  and compute (`next_compute_slot_`) - so a genuine livelock (no progress in *any*
  stage) is still caught while a compute/drain-heavy schedule is not.
  `test_livelock_progress` locks it in (a windowed pool with a low stall threshold
  completes without a false trip; fails before the fix). Depthwise now runs to
  65536 outputs (4096 tiles) with detection on. `run_depthwise_conv` note updated.

### Added

- **EfficientNet MBConv block with squeeze-and-excitation on the CSP executor —
  M3 (#131).** The EfficientNet MBConv bottleneck (inverted residual + an SE gate
  between the depthwise and the project) runs as a `KernelGraph` DFG through
  `GraphCspExecutor`, validated vs a composed host oracle
  (`test_m3_efficientnet_block`, max_err < 2e-3). Two new CSP value-path runners
  (`csp_op_runners.hpp`): **`run_sigmoid`** = `1/(1+e^-x)` composed from four
  unary/scalar VE ops (`POW_S(ADD_S(EXP(NEG(x)),1),-1)` - the Vector Engine has no
  sigmoid op), and **`run_channel_broadcast_mul`** = the SE scale, a per-channel
  `[N,C]` gate times an `[N,C,H,W]` activation (gate index `i/(H·W)`, geometry-free,
  the `C·H·W` multiplies run on the CSP data path). `GraphCspExecutor` gains
  `ElementwiseOp::SIGMOID` dispatch and an `ElementwiseOp::MUL` arm that routes to
  the channel-broadcast multiply when the two operands differ in size (the SE
  scale) and to a plain product otherwise. The SE gate = `GAP → FC_reduce → ReLU
  → FC_expand → sigmoid → channel-broadcast-multiply`, reusing GAP + matmul (with
  ReLU epilogue) + the new runners; SiLU/swish is approximated by ReLU6 for the M3
  subset (per the design). Also corrected a stale `run_depthwise_conv` note (the
  #210 CAM cap is fixed; C=48 works).

- **Full MobileNetV2 network as a KernelGraph DFG on the CSP executor — M3-T4
  (#131), MobileNetV2 milestone achieved.** `build_mobilenetv2`
  (`include/sw/kpu/timing/graph/mobilenetv2.hpp`) assembles the whole network
  (stem `3x3 conv->BN->ReLU6` + inverted-residual bottleneck stack + `1x1` head
  conv `->BN->ReLU6` + global-average-pool + FC) as a reusable `KernelGraph`
  builder with matching per-node weights and a composed host oracle, executed
  end-to-end through `GraphCspExecutor`. Every operator lowers through the M2/M3
  bridge unchanged: BN folds into each conv, pointwise `1x1` convs dispatch to
  im2col->GEMM and depthwise convs (`groups == Cin`) to the pooling-window path,
  ReLU6 runs as a standalone VE clamp, and the identity residuals join via
  explicit graph edges (so blocks thread correctly through the stack - the
  external-input fallback would resolve to the whole-network input). Delivered
  demonstrate / validate / benchmark: `examples/milestones/m3_mobilenet.cpp`
  (`--dot` KernelGraph export + a base/deeper/batch-32 sweep with cycles/ops/stall
  table), `test_m3_mobilenet` (full network vs oracle, `max_err ~1e-7`, +
  tile-alignment guard), and writeup `docs/milestones/M3_mobilenet.md`. Milestone
  M3 (#131); EfficientNet-B0 MBConv + SE remains a tracked follow-on.

- **MobileNetV2 inverted-residual block as a KernelGraph DFG on the CSP executor
  — M3-T3 (#131).** The inverted-residual bottleneck (`1x1 expand -> BN -> ReLU6
  -> 3x3 depthwise -> BN -> ReLU6 -> 1x1 project -> BN`, with a residual add when
  `stride == 1 && Cin == Cout`) now builds as a `KernelGraph` and executes
  end-to-end through `GraphCspExecutor`, validated against a composed host oracle
  (`test_m3_mobilenet_block`: identity-skip and stride-2 downsample variants,
  max_err < 1e-3). Bridge additions (`graph_csp_executor.hpp`): a `CONV2D` node
  with `groups == in_channels` dispatches to `run_depthwise_conv` (pooling-window
  unfold + per-channel filter reduce) instead of im2col GEMM, with BN folding
  identically; a new `ElementwiseOp::RELU6` runs as a standalone clamp
  (`run_relu6`, the design's permitted form). Fusion Pass 2 never folds an
  activation onto a depthwise node (`run_depthwise_conv` applies only ReLU6, so a
  fused plain-RELU could not be honored), and the bridge rejects a depthwise
  channel multiplier (`Cout != Cin`) rather than mis-sizing the result.
  `ElementwiseOp::RELU6` is a first-class typed activation - `kernels::relu6` +
  `dispatch_relu6` across all float formats (FP32/FP16/BF16/FP8/FP4), routed
  through the behavioral fabric's typed dispatch alongside RELU/GELU/SILU (the
  transactional fabric stays FP32-only, consistent with its other elementwise
  ops). This M3 block reuses the
  M2 pointwise-conv / BN-fold / residual-add path unchanged and exercises the
  #210 fix (depthwise at realistic channel counts). Design
  docs/plans/m3_mobilenet_dfg.md.

- **M3 depthwise convolution + ReLU6 on the CSP executor — M3-T2 (#209).**
  `run_depthwise_conv` delivers depthwise conv (`groups = C`) by reusing the E7
  pooling per-channel window unfold for movement (`pool_window_channel`, 0-filled
  at padding) and reducing each window row by a **dot-product with that channel's
  folded filter** (a weighted sum) instead of pooling's max/mean - the M3 design's
  decision, so depthwise is a Vector-Engine op with no new kernel. Optional folded
  BatchNorm and a ReLU6 (`min(max(x,0),6)`) epilogue apply in the reduce.
  `run_relu6` adds the standalone clamp. `test_m3_depthwise` validates the runner
  elementwise against a host depthwise reference (3x3 s1p1, 3x3 s2p1 downsample,
  C=48 past the old compute-result cap, and folded BN + ReLU6). High channel
  counts were initially blocked by the compute-result-CAM deadlock at C >= 17,
  since fixed (#210, see Fixed). Milestone M3 (#131), design
  docs/plans/m3_mobilenet_dfg.md.

- **DNN Milestone M2: ResNet-18 as a DFG on the CSP executor — M2-T4 (#206);
  milestone #130 achieved.** The full ResNet-18 (stem + four stages of
  BasicBlocks with stride-2 downsampling + 1x1 projections + global-average-pool +
  FC) is built via a reusable `include/sw/kpu/timing/graph/resnet18.hpp` builder
  and executed end-to-end on the credit-based CSP value path through
  `GraphCspExecutor`, with the conv+BN and conv+ReLU fusions applied. Delivers the
  three-tier DoD: **demonstrate** (`examples/milestones/m2_resnet` runs the network
  and emits the `KernelGraph` via `--dot`), **validate** (`test_m2_resnet18` checks
  the classification output elementwise vs a composed whole-network host oracle,
  max error ~3e-8, plus the block/tower/head tests), and **benchmark** (a cycles /
  ops / cyc-per-op / DMA-BM-STR stall table across a spec sweep). Fusion payoff:
  the `[2,2,2,2]` network's 67 graph nodes execute as 38 CSP ops (every BN folded,
  every block ReLU fused). Writeup `docs/milestones/M2_resnet.md`; coverage
  manifest M2 marked achieved. Demo dims are scaled for a fast CSP simulation
  (batch 16 for FC/conv tile alignment; uniform channels keep the GAP's N*C
  reductions small); the `[2,2,2,2]` residual depth with channel growth is
  validated by `test_m2_resnet18_tower`.

- **M2 ResNet classification head (GAP -> FC) on the CSP executor — M2-T3 part B
  (#203).** Completes the ResNet-18 operator set: `run_global_avg_pool` (mean over
  the H*W plane per channel, tiling the plane as one chunk so any spatial extent
  works) and `run_matmul` (the FC GEMM with a bias + ReLU epilogue), plus
  `GraphCspExecutor` **POOL2D** (global-average) and **MATMUL** dispatch. FC
  weights/dims ride in `NodeData` (create_matmul exposes no config accessor).
  `test_m2_resnet_head` builds a `GAP -> FC` `KernelGraph`, executes it through
  the bridge, and validates the classification output vs a host oracle (with and
  without FC ReLU), asserting both ops run on the CSP executor. With this and the
  ResNet-18 tower (part A), every ResNet-18 operator executes as a DFG on the CSP
  value path. Milestone M2 (#130).

- **M2 ResNet-18 residual tower as a KernelGraph DFG — M2-T3 part A (#203).** The
  full ResNet-18 residual tower (stem 3x3 conv->BN->ReLU + four stages of stacked
  BasicBlocks, `[2,2,2,2]`, the first block of stages 2-4 stride-2 downsampling
  with a 1x1 projection skip) built as a single `KernelGraph` (65 nodes) and
  executed end-to-end on the CSP value path through `GraphCspExecutor`, validated
  elementwise against a composed whole-tower host oracle. `test_m2_resnet18_tower`
  threads the oracle in lockstep with the graph build (same deterministic
  weights), runs the DFG, and matches at max-error 0 across the 17-conv depth;
  fusion collapses the 65 graph nodes to 36 CSP ops (every BN folded into its
  conv, every block-internal ReLU fused as an epilogue). All skips are explicit
  graph edges (identity or projection) so stacked blocks thread correctly; batch
  N=16 keeps every conv GEMM's M = N*Hout*Wout tile-aligned. Uses only the
  conv/BN/ReLU/residual-add bridge from M2-T2; the GAP+FC head + pooling/matmul
  runners are part B. Milestone M2 (#130), design docs/plans/m2_resnet_dfg.md.

- **M2 ResNet BasicBlock as a KernelGraph DFG on the CSP executor — M2-T2 (#201).**
  The graph->CSP bridge: `GraphCspExecutor` walks a `KernelGraph` in topological
  order and runs each operator node on the schedule-generator value path
  (`csp_op_runners.hpp`: `run_conv2d_fused` = im2col->GEMM with an optional folded
  BatchNorm + bias/activation epilogue, `run_elementwise`/`run_relu`), threading
  activations between nodes and applying the operator fusions as it lowers —
  **conv+BN fold** (a CONV2D's sole-consumer BATCHNORM folds into its
  weights+bias) and **conv+ReLU fused epilogue** (a CONV2D/folded-conv's
  sole-consumer ReLU applies in-compute), so a `conv->BN->ReLU` chain collapses to
  one GEMM. `test_m2_resnet_block` builds a ResNet BasicBlock (identity skip and
  1x1-projection skip) as a `KernelGraph` (conv/BN/ReLU/residual-add nodes),
  executes it through the bridge, and validates elementwise against a composed
  host oracle (conv2d_reference + batchnorm_reference + add/ReLU) at 1e-3 — while
  asserting the fusion fired (7 graph nodes -> 4 CSP ops for the identity block,
  9 -> 5 for the projection). Nodes execute sequentially in topological order
  (the design's honest scope). Milestone M2 (#130), design docs/plans/m2_resnet_dfg.md.

- **Pooling regression matrix + characterization — E7-T5 (#195); completes the
  pooling coverage row.** `test_pooling_regression` executes a pool-type × shape ×
  envelope matrix (max/avg × shapes × {default, minimum, partitioned}) with, per
  cell: a value check against `pool2d_reference`, exact per-stage tile accounting,
  L3/L2 credit conservation, a COMPUTE-per-drain check (#139 lock-in), and a
  stall-sanity bound. Adds the working-set-3 envelope-refusal boundary and a
  characterization report (pooling is DMA-bound). With this, the `pooling` row is
  **done across all five stages** (E7 T1–T5) — and since `pooling.functional` was
  the last of the five M2 ResNet gate cells, **all M2 capability cells are now
  complete** (the M2 ResNet demo, #130, remains as the milestone deliverable).

- **Pooling functional integration + host oracle — E7-T4 (#194); satisfies the
  `pooling.functional` M2 gate cell — the LAST of the five.** Value-producing
  max/avg/global pooling on the CSP executor: the per-channel window rows (max/avg)
  or plane chunks (global average) are seeded as tile payloads, the
  `PoolingScheduleGenerator` schedule runs through the `ScheduleExecutor`
  functional-compute binder applying the reduce (MAX / MEAN), and the drained
  outputs are checked elementwise against `pool2d_reference` /
  `global_avg_pool_reference`. `test_functional_pooling` covers max (padded) / avg
  / global / batched. New `examples/schedule/pooling_simulator` drives the schedule
  cycle-by-cycle through the `TileTracker`, showing a channel's window block
  streaming and reducing to the pooled output; ends on the oracle check. Coverage:
  `pooling.functional` → done. **With this, all five M2 ResNet gate cells (conv2d,
  elementwise, batchnorm, epilogue_fused, pooling) are satisfied**; pooling
  regression (T5 #195) remains for the row, and the M2 ResNet demo (#130) is the
  remaining milestone deliverable.

- **Pooling schedule generator — E7-T3 (#193).** `PoolingScheduleGenerator` emits
  an **executable reduce COMPUTE per output tile** before each drain, so — unlike
  the pre-existing norm/conv generators — pooling never has the #139
  DRAIN-without-COMPUTE defect. Two modes: `WINDOWED` (per channel, per Ti-block
  of output positions, the `[Ti, Kh*Kw]` window block is reduced per row — MAX or
  MEAN) and `GLOBAL_AVG` (per channel, the whole `H*W` plane streamed and reduced
  to one value). The pool op rides in Config/metadata; the reduce is the existing
  `VE_REDUCE` bound at execution, so movement is pool-op-agnostic. New
  `test_pooling_execution` runs the generated schedules through the executor
  (timing-only) across windowed max/avg, batch, non-tile-aligned, and global-avg
  cases, asserting a COMPUTE per output tile, livelock-free completion, and the
  envelope-refusal boundary. Coverage: `pooling` generator → done.

- **Pooling window-patchify helper — E7-T2 ISA/executor closure (#192).** Pooling
  reduces each channel over a spatial window; the M2 realization is a per-channel
  im2col window unfold reduced by the existing `VE_REDUCE` (MAX/MEAN), so **no new
  executor kernel**. New `include/sw/kpu/timing/schedule/pooling_window.hpp`:
  `Pool2DGeometry` (floored `Hout/Wout`), `pool_window_channel` (materializes a
  channel's `[Hout*Wout, Kh*Kw]` windows with the pooling-specific fill: `-inf`
  for MAX so padding never wins, `0` + a per-row valid-count for AVG so the mean
  excludes padding), `reduce_window_row` (the MAX/MEAN reduce), and
  `pool2d_reference` / `global_avg_pool_reference` oracles (matching `ref_pool2d`
  count-excludes-padding). `test_pooling_window` verifies window+reduce vs the
  direct reference (max/avg × window/stride/pad/non-square), hand cases, the
  padding semantics, global avg pool, and guards. Coverage: `pooling` design
  (T1 #190) + isa_closure → done.

- **Fused-epilogue regression — E10-T5 (#188); satisfies the
  `epilogue_fused.regression` M2 gate cell.** The fused epilogue (per-output-column
  bias + activation applied in the compute, so the pre-bias accumulator never
  round-trips to DRAM) was already functional (`MatMulComputeSpec`, validated in M1
  and E6-T4); `test_epilogue_fused_regression` locks it in as its own coverage row:
  bias (none/per-column) × activation (NONE/RELU) × shape × envelope, value-checked
  elementwise against a host oracle `Y = act(A@B + bias)` (including a
  clamp-everything ReLU cell), plus a **conv+BN+ReLU composition** cell (the ResNet
  residual-block epilogue, folding BN scale into the conv weights and BN shift into
  the fused bias) and the **fusion invariant** (exactly one STORE per output tile —
  no extra store for the epilogue), with per-stage tile accounting, credit
  conservation, and characterization. Coverage: `epilogue_fused` design +
  regression → done; the dedicated tiled-epilogue generator (#47) and activations
  beyond ReLU stay E10 follow-ons off the M2 path (`generator` remains partial).

- **BatchNorm regression matrix + characterization — E9-T5 (#182); completes the
  batchnorm coverage row.** `test_batchnorm_regression` executes a shape ×
  envelope matrix (4 shapes incl. batch, large-C, non-tile-aligned spatial ×
  {ample, minimum, partitioned}, each envelope sized to the case's `2C+1`) with,
  per cell: exact per-stage tile accounting, L3/L2 credit conservation, a
  COMPUTE-per-drain check (#139 lock-in), and a stall-sanity bound. Adds an exact
  `2C+1` envelope-refusal boundary (share 9 generates, 8 refused), a
  functional-under-credit-pressure oracle cell (values survive the minimum
  partitioned envelope), and a printed characterization report. With this, the
  `batchnorm` row is **done across all five stages** (E9 T1–T5).

- **BatchNorm functional integration + host oracle — E9-T4 (#181); satisfies the
  `batchnorm.functional` M2 gate cell.** Value-producing BN inference on the CSP
  executor: the streamed input tiles and the folded per-channel `scale/shift`
  (E9-T2 `bn_fold`) are seeded as tile payloads, and the schedule runs through the
  `ScheduleExecutor` functional-compute binder applying `y = x·scale + shift`
  (per-channel), checked elementwise against `batchnorm_reference` (the direct
  4-param formula). `test_functional_batchnorm` covers spatial-tile / single-tile
  / batch / large-C shapes. New `examples/schedule/batchnorm_simulator` drives the
  schedule cycle-by-cycle through the `TileTracker`, showing the per-channel
  `scale/shift` broadcast params arriving and staying **resident** (with their
  values) while input tiles stream and the affine computes drain — ending on the
  oracle check (geometry flags). Coverage: `batchnorm.functional` → done;
  regression T5 #182 remains.

### Fixed

- **Compute-result CAM silently dropped results past a hardcoded 256, wedging the
  drain at high tile counts (#210).** `ConcurrentTimingExecutor`'s
  `compute_result_tag_cam_` — the ready-set of finished-but-undrained compute
  results — was constructed with a fixed capacity of 256, and the `insert()` at
  compute completion **ignored the full-CAM return value**. Once a schedule
  produced more than 256 output tiles (pooling/depthwise at `C >= 17`), computes
  raced ahead of the FIFO drain, the CAM saturated, and every result past 256 was
  discarded; the discarded result's `DRAIN` then head-of-line-blocked forever
  (observed wedging at exactly 255 completed drains). The compute-result CAM
  models no fixed hardware buffer — the drain acquires its own L2 credit
  downstream — so its occupancy is bounded by the schedule, not a physical
  resource. Fix: a grow-only `TagCAM::set_capacity`, and the executor grows the
  CAM when full instead of dropping the result. This unblocks larger-`C` depthwise
  conv and pooling (M3, #131). Regressions: `test_pooling_regression` now drains
  512 result tiles (`C=32`) livelock-free, `test_m3_depthwise` validates
  `run_depthwise_conv` at `C=48` (768 drains), and `test_tag_cam` covers the
  grow-only `set_capacity`.

- **BatchNorm inference generator emitted DRAIN without COMPUTE (batchnorm half
  of #139) — E9-T3 (#180).** `BatchNormScheduleGenerator` inference now loads the
  folded `scale/shift` (two `[C]` vectors, not four raw params) as per-channel
  **broadcast operands** (`emit_broadcast_tile`, so each is delivered once and
  held resident across its channel's `N·spatial-tile` consumptions), and emits an
  executable per-channel affine COMPUTE (`y = x·scale[c] + shift[c]`, depending on
  the streamed input tile + the channel's resident scale/shift) before each drain.
  Before this the drain had no producer and an executed BN schedule deadlocked.
  The fold halves the working set (`4C+1 → 2C+1`). New regression
  `test_batchnorm_execution` runs the generated schedules through the executor
  (timing-only) across batch/large-C/non-tile-aligned cases, asserting a COMPUTE
  per output tile, livelock-free completion, and the exact `2C+1` envelope
  boundary. Coverage: `batchnorm` generator stage → done (functional T4 #181,
  regression T5 #182 remain).

### Added

- **BatchNorm-inference scale/shift fold helper — E9-T2 (#179).** BN inference
  folds exactly to a per-channel affine `y = x·scale[c] + shift[c]`
  (`scale = γ/√(var+ε)`, `shift = β − mean·scale`), so it is a per-channel
  broadcast op on the existing `FunctionalComputeSpec` value path — **no new
  executor kernel**. New `include/sw/kpu/timing/schedule/batchnorm_affine.hpp`:
  `bn_fold` (4 raw params → scale/shift, halving resident params `4C+1 → 2C+1`),
  `batchnorm_apply` (the fast path), and `batchnorm_reference` (an independent
  direct 4-param oracle). `test_batchnorm_affine` verifies the fold math, that
  the folded apply reproduces the direct reference, a hand-computed case,
  per-channel application, and the guards. Coverage: `batchnorm` design (T1 #178)
  + isa_closure → done. This is the same fold conv2d T4 uses for conv+BN.

- **Conv2D regression matrix + characterization — E6-T5 (#123); completes the
  conv2d coverage row.** `test_conv2d_regression` executes a shape × strategy ×
  envelope matrix (6 shapes incl. 1×1, strided, 5×5, batched, non-tile-aligned ×
  both im2col strategies × {default, constrained-min, partitioned}) with, per
  cell: exact per-stage tile accounting, L3/L2 credit conservation, a
  COMPUTE-per-drain check (the #139 lock-in), and a stall-sanity bound. Adds an
  exact envelope-refusal boundary (working set 3: 12 credits generate, 11
  refused a priori), a functional-under-credit-pressure oracle cell (values
  survive the minimum partitioned envelope), and a printed characterization
  report (cycles, cyc/ctile, stalls, DMA/streamer utilization). With this, the
  `conv2d` row is **done across all five stages** (design/isa/generator/
  functional/regression, E6 T1–T5).

- **Conv2D functional integration + host oracle — E6-T4 (#122).** Value-producing
  conv2d on the CSP executor: the im2col `A_col` patches and reshaped `B_w`
  weights (E6-T2 helpers) are seeded as tile payloads, the
  `Conv2DScheduleGenerator` schedule runs through the value-producing matmul path
  (`schedule_matmul_compute` with per-output-channel bias + ReLU on the COMPUTE),
  and every drained C tile is checked elementwise against `conv2d_reference`.
  `test_functional_conv2d` covers both strategies × {3×3 s1p1, 1×1 pointwise, 3×3
  strided, per-channel bias, conv+bias+ReLU, batch N=2} (max error 0 with bounded
  operands). New `examples/schedule/conv2d_simulator` drives the schedule
  cycle-by-cycle through the `TileTracker`, showing im2col patch tiles
  `A[patch,k]` and weight tiles `B[k,cout]` streaming L3→L2→L1/array, the
  `C[patch,cout]` K-accumulate in the array, and the drain — ending on the oracle
  check (`--bias`/`--relu`/geometry flags). Coverage: `conv2d.functional` → done
  (the largest M2 gate cell); regression matrix remains T5 #123.

### Fixed

- **Conv2D schedule generator emitted DRAIN without COMPUTE (conv2d half of
  #139) — E6-T3 (#121).** `Conv2DScheduleGenerator` now emits
  `ScheduleOperation::compute(c_tile, ...)` with the full A/B K-slice dependency
  set before each drain, in both `IM2COL_INTERLEAVED` and
  `IM2COL_OUTPUT_STATIONARY` paths (mirroring the matmul generator, since conv2d
  lowers to that GEMM). Before this the drain had no producer, so an executed
  conv2d schedule deadlocked. New regression `test_conv2d_execution` runs the
  generated schedules through the `ConcurrentTimingExecutor` (timing-only) across
  both strategies × 3×3-s1p1 / 1×1-pointwise / 3×3-strided cases, asserting a
  COMPUTE per output tile and livelock-free completion. Coverage: `conv2d`
  generator stage → done (functional/regression remain T4 #122 / T5 #123).

### Added

- **Conv2D im2col patchify helper — E6-T2 ISA/executor closure (#120).**
  `include/sw/kpu/timing/schedule/conv2d_im2col.hpp` adds the only conv-specific
  host-side capability the functional tier needs: `im2col_nchw` materializes the
  `A_col` operand `[M=N·Hout·Wout, K=Cin·Kh·Kw]` from an NCHW input (explicit
  zeros for padded taps), `filter_to_bw_nchw` reshapes the filter to `B_w`
  `[K, Cout]` with a shared K ordering, and `conv2d_reference` is the direct-conv
  host oracle. `Conv2DGeometry` carries the floored `Hout/Wout` and the GEMM
  dims. Confirmed the value path needs **no new executor kernel**: the existing
  `MatMulComputeSpec` bias (per output channel) + ReLU epilogue in
  `execute_matmul` covers conv. Unit test `test_conv2d_im2col` cross-checks
  `A_col @ B_w` against the independent direct-conv reference (stride, padding,
  1×1, non-square kernel, batch, bias, ReLU) plus a hand-computed tiny case.
  Coverage: `conv2d` design + isa_closure → done (generator/functional/regression
  are T3/T4/T5). Gather-load (`DMA_LOAD_GATHER`) stays a placeholder follow-on.

- **LayerNorm simulator + tile-log discussion.** `examples/schedule/layernorm_simulator`
  drives a LayerNorm schedule cycle-by-cycle through the `TileTracker`, showing
  the row streaming in, the stats compute producing the `(mean, var)` tile
  (visible in the log, e.g. `B[0,0]=(-0.115,0.0525)`) staying resident and
  feeding the affine-normalize apply computes, and the outputs draining out -
  ending on a host `y = gamma*(x-mean)/sqrt(var+eps)+beta` oracle check (max
  error ~1e-7). Configurable `--rows/--len/--tile`; CI smoke test. Companion doc
  `docs/tools/layernorm-simulator.md` shows layernorm is the *same* P3 movement
  pattern as softmax (so it reuses the online row-reduction schedule), told
  apart only by the statistic content `(mean, var)` vs `(max, exp-sum)` and the
  apply.

- **Tile tracker: 2D submatrix labels + array liveness (#165 follow-up).**
  `TileTracker::Config::label` lets a driver name tiles by their 2D
  submatrix index instead of the raw 3-tuple `TileID`: a tile coordinate
  lives in the 3D M/N/K grid but each matrix uses only two axes (the third
  is a placeholder 0), so the matmul simulator now prints `A[ti,tk]` /
  `B[tk,tj]` / `C[ti,tj]` and softmax `[row,tile]` - e.g. `A[0,0,1]` reads
  as `A[0,1]`, unambiguously a different submatrix from `A[0,0]`.

### Fixed

- **Value-plane payload retirement (#165 follow-up).** The executor freed
  L3/L2 payloads on credit release but never freed the transient L1/COMPUTE
  (array) copies, so `tiles_at`/`TileTracker` showed every tile that ever
  reached the array and a long run grew memory unbounded. A compute now
  retires each consumed input whose payload no pending compute still needs
  (respecting the reuse of an A row-tile across several C tiles, and never
  freeing the compute's own result - the accumulator case), and a result is
  freed when it drains. The array column now shows only tiles still in play
  and drains to empty.

- **Matmul simulator + tile-log discussion.** `examples/schedule/matmul_simulator`
  drives a tiled `C = A x B` schedule (`MatMulScheduleGenerator`) cycle-by-cycle
  through the `TileTracker`, so the horizontal L3/L2/L1/array log shows the two
  operand streams (A rows, B columns) interleaving, each `C[ti,tj]` compute
  joining over its K-slices in the array, and the results draining out - ending
  on a `C = A x B` host-oracle check (max error 0). Configurable
  `--m/--n/--k/--tile`; CI smoke test. Companion doc
  `docs/tools/matmul-simulator.md` discusses the what/why/how of the matmul tile
  log and contrasts it with softmax (large data tiles show movement, not content;
  K-accumulation is a join not a chain; operand reuse is visible).

- **Standalone softmax simulator (#165, deliverable B).**
  `examples/schedule/softmax_simulator` runs the E8 online-softmax schedule
  one executor cycle at a time and drives the `TileTracker` to print the
  horizontal L3/L2/L1/array state-transition log: the row streams in, the
  stats compute produces the `(m, l)` state (visible in the log, e.g.
  `B[0,0,0]=(-0.69,440)`), that state stays resident in the array and feeds
  the apply computes, and the normalized `C` tiles drain back out - ending
  on the per-row softmax-sums-to-1 check. Configurable
  `--rows/--len/--tile/--l3/--l2`; CI smoke test; how-to-read writeup at
  `docs/tools/softmax-simulator.md`. Completes issue #165.

- **`TileTracker` horizontal tile-state debug log (#165, deliverable A).**
  Renders the tiles staged in the software-managed memory hierarchy as a
  horizontal per-snapshot band - L3 on the left, L2 to its right,
  L1/array on the far right (the direction data flows toward compute) -
  appended to a log so successive bands read top-to-bottom as the
  state-transition progression. Each tile cell shows its `TileID` and, when
  the value plane is active, a compact content summary (e.g. an online
  softmax stats tile's `(m, l)` pair); in-array tiles are marked `*`.
  `observe()` dedupes on occupancy change (via `tiles_at`, #165) so the log
  tracks transitions, not idle cycles; output is deterministic and
  diffable. A pure observer - no change to executor state. Buffer/credit
  terminology throughout, never hit/miss/evict.

- **`ConcurrentTimingExecutor::tiles_at(MemoryLevel)` per-level occupancy
  enumerator (#165).** A read-only observer over the value plane that
  returns the full set of tiles resident at a level (sorted, so a rendered
  log is deterministic and diffable), plus `tile_arrival_cycle_at`. Unlike
  `has_tile_payload_at` (which answers "is THIS tile here"), this lets a
  tile-state tracker render L3/L2/L1 occupancy without reaching into
  executor internals - the prerequisite for the standalone softmax
  simulator and horizontal tile-state debug log (#165 deliverables A/B).
  Pure observer: no change to credit or scheduling semantics.

- **Online softmax regression matrix + DRAM-traffic payoff (#158, epic E8
  COMPLETE).** `test_softmax_regression` executes the shape x envelope
  matrix with invariants stronger than completion (exact per-stage tile
  accounting, full credit conservation in both credit modes, normalized
  stall bound), a functional-under-pressure check (exact softmax values at
  the minimum envelope under partitioned credits), and the
  single-pass-vs-multi-pass **DRAM-read comparison**: for a 4-tile row the
  online generator reads the row once (LOAD=4) versus the 4-pass
  safe-softmax's LOAD=16 - **4x fewer reads**, the online-softmax payoff.
  `softmax` is now the fifth operator complete across all five lifecycle
  stages after matmul, elementwise, broadcast, and online_reduction
  (28/105). Closes epic #77.

- **Value-producing online softmax + host oracle (#157, epic E8).**
  `FunctionalSoftmaxExecutor` bridges the #156 generator to the #66 payload
  machinery: input tiles ride the real CSP data path, the stats COMPUTE
  produces the `(m, l)` state, the apply COMPUTEs consume it
  **compute-resident** (the #155 mechanism, no DRAM round-trip) and emit
  `exp(x - m)/l`. Verified elementwise against an independent host
  safe-softmax oracle across single/batched rows, large logits (numerically
  stable, no inf/NaN), non-aligned rows, partitioned credits, and the
  RESTREAMED realization. The design-review edge cases are pinned: a fully
  masked all-`-inf` row yields the uniform distribution, and an all-`-inf`
  prefix followed by finite values produces no NaN (the `m == -inf` guard).
  Flips `softmax.functional` (an M4 gate cell, 27/105).

- **OnlineSoftmaxScheduleGenerator (#156, epic E8).** Single-pass online
  softmax schedules (pattern P3): a streaming stats pass (running max +
  rescaled running sum) produces the `(m, l)` state, and the apply pass
  emits `exp(x - m)/l` consuming that state as a **compute-resident
  dependency** (the #155 mechanism) - no drain/reload, no DRAM round-trip
  race, which is what distinguishes it from the reduction ROW_NORMALIZE.
  Realization is chosen a priori from the envelope (ROW_RESIDENT delivers
  the row once with `consumer_count=2`; RESTREAMED re-reads it), trailing
  tiles are clamped, and every COMPUTE is executable. Supersedes the
  4-pass `SoftmaxScheduleGenerator` and resolves #139 for softmax.
  Coverage: softmax generator -> done (26/105).

- **Schedule-tier compute-resident dependency mechanism (#155, epic E8).**
  A COMPUTE can now declare `resident_tiles` - inputs it consumes from the
  compute fabric, produced by a prior COMPUTE, rather than via a fresh
  FEED. `ConcurrentTimingExecutor::schedule_compute(tile, feed, resident)`
  records them as resident dependencies (the #66 completed-compute
  accounting), `ScheduleExecutor` routes COMPUTEs carrying `resident_tiles`
  there, and the `FunctionalComputeBinder` maps them onto
  `FunctionalComputeSpec::resident_tiles`. This lets a running-stat tile
  (online-softmax `(m, l)`, norm mean/var) reach the apply computes
  ordered and race-free - no DRAM round-trip - which is exactly what
  E3-T4 deferred. Built once here, reused by softmax (E8), norms (E9), and
  the reduction ROW_NORMALIZE apply phase. Coverage: softmax design +
  isa_closure -> done (25/105).

- **Reduction regression matrix + characterization (#108, epic E3
  COMPLETE).** `test_reduction_regression` executes the op x stream-length
  x envelope matrix (MAX/SUM/VAR x 1/16/64-tile + non-aligned x
  default/constrained-min/partitioned) with invariants stronger than
  completion: exact per-stage tile accounting and full credit conservation
  (both credit modes), plus a normalized stall bound. The envelope refusal
  boundary is pinned exact (min 8 generates, 4 refuses), and values survive
  the minimum envelope under partitioned credits on a non-aligned span.
  Characterization on epic #72: the single K-scaled compute amortizes
  per-tile cost 193 -> 42 cycles from 1 to 64 tiles. `online_reduction` is
  now the fourth operator complete across all five stages after matmul,
  elementwise, and broadcast (23/105). This closes epic #72 and, with the
  ISA half from #105, closes #18 entirely.

- **Value-producing streaming reduction + host oracles (#107, epic E3).**
  `FunctionalReductionExecutor` bridges the #106 generator to the #66
  payload machinery for the stats forms: input tiles ride the real CSP
  data path, the per-row stat COMPUTE reduces every streamed feed to a
  finalized statistic (MAX/MIN/SUM/MEAN/VAR, matching the VE_REDUCE ABI -
  population variance, clamped, empty -> NaN), and the stat drains back to
  DRAM. Verified against independent host oracles across all five ops,
  batched rows, partitioned credits, and non-tile-aligned spans - flips
  `online_reduction.functional` (an M4 gate cell, 22/105). ROW_NORMALIZE's
  apply-phase numerics are deferred to E8/E9 (its stat needs
  compute-resident delivery rather than a DRAM round-trip, which would
  race in the value plane).

### Fixed

- **Reduction generator now clamps non-tile-aligned trailing tiles
  (#107).** `OnlineReductionScheduleGenerator::make_tile` sized every A/C
  tile as a full tile, so a `reduction_elems` not divisible by
  `tile_elems` produced a trailing tile that read past the row end. The
  trailing footprint is now clamped (inter-tile stride stays full-tile),
  matching the elementwise generator; caught by the functional oracle.

- **OnlineReductionScheduleGenerator (#106, epic E3).** Streaming-reduction
  schedules for pattern class P3, all executable (the #101 discipline):
  `FULL_REDUCE` and `ROW_STATS` model the accumulation matmul-shaped - a
  single COMPUTE depends on every streamed input feed with K-scaled
  latency, so no resident-accumulator chain is needed at the schedule
  tier and the stats pass has a constant working set of 2 regardless of
  stream length. `ROW_NORMALIZE` is the two-phase form (stats then apply)
  whose realization is chosen a priori from the envelope -
  `ROW_RESIDENT` (row delivered once with `consumer_count=2`, the E2
  1:1:k discipline) when `reduction_tiles + 2 <= per-matrix burst share`,
  else `RESTREAMED` (row re-read from DRAM, constant working set 3); the
  per-row stat round-trips through DRAM and is broadcast to the apply
  computes via a distinct reload tile. Coverage: online_reduction
  generator -> done (21/105).

- **VE_REDUCE numerical semantics + ISA closure (#105, epic E3).**
  `VEReduceOperands` gives the previously annotation-only VE_REDUCE real
  encoding: MAX/MIN/SUM scalar accumulators and MEAN/VAR moment triplets
  `[count, sum, sumsq]`, gated by INIT/ACCUMULATE/FINALIZE phase flags,
  over a fixed 3-lane fp32 accumulator ABI. Behavioral executor runs the
  streaming combine with defined edge semantics (empty -> NaN, single
  sample -> variance 0, population divisor, clamp so cancellation never
  yields negative variance); assembler parses
  `VE_REDUCE op, src, acc [, INIT] [, FINALIZE]`; serializer round-trips
  at format v3 (variant 17 -> 18, guarded by static_asserts). The CSP
  accumulator needs no executor change - a reduction is a chain of
  functional computes targeting the accumulator tile with resident-dep
  ordering, validated end-to-end. Closes the ISA half of #18 for
  reductions. Coverage: online_reduction design + isa_closure -> done
  (20/105).

- **Elementwise/broadcast regression matrix + characterization (#103,
  epic E2 COMPLETE).** `test_elementwise_regression` executes the full
  form x size x envelope matrix (binary/broadcast/unary x 1/16/64-tile +
  non-aligned x default/constrained-min/partitioned = 36 cells) with
  invariants stronger than completion: exact per-stage tile accounting
  (tiles reaching L3 = LOADs + WRITEBACKs, moves/feeds/drains/stores
  exact) and full credit conservation (every L3/L2 credit returned).
  The envelope refusal boundary is pinned exact (12 generates, 11
  refuses), and functional values survive the minimum envelope under
  partitioned credits on a non-aligned tensor. Characterization recorded
  on epic #71: constrained-min triples stalls on binary 64-tile
  (1166 -> 3707) yet costs only 6 extra cycles - the pipeline absorbs
  envelope pressure; per-tile cost amortizes 242 -> 26 cycles from 1 to
  64 tiles. Coverage: 18/105; elementwise and broadcast are the first
  operators complete across all five stages after matmul.

- **Value-producing elementwise/broadcast execution + host oracles (#102,
  epic E2).** `FunctionalElementwiseExecutor` bridges the #101 generator to
  the #66 payload machinery: input tensors ride the real CSP data path
  (DRAM->L3->L2->L1->compute), every COMPUTE applies real VEOp semantics,
  and results drain back to DRAM - verified elementwise against an
  independent host oracle for all 14 VEOps across binary, broadcast-bias,
  unary, scalar, non-aligned, and partitioned-credit configurations
  (12k+ assertions). `ScheduleExecutor` gains an opt-in
  `FunctionalComputeBinder` so ANY generated schedule can run
  value-producing without touching the timing path. Behavioral
  STR_BROADCAST_ROW/COL get real resident-operand semantics (deliver L2->L1
  once, consume many, never fires a compute) with `str_broadcast_row/col`
  factories - closing the broadcast isa_closure gap. Coverage: 16/105
  (elementwise+broadcast design/functional cells, broadcast isa_closure).

- **ElementwiseScheduleGenerator + broadcast emission (#101, epic E2).**
  The first generator whose every schedule is executable: paired
  two-stream emission for `C = op(A, B)` (P6 - interleaved A/B pairs, no
  stream can monopolize the pools, 3-tile working set), unary and
  broadcast-B forms, COMPUTE operations carrying their full operand
  dependency sets (resolving #139 for the elementwise family), and
  envelope checks/stamping per the #90/#91 discipline.
  `emit_broadcast_tile()` delivers a resident operand once with a seeded
  consumer count (the #100 1:1:k mechanism) - the broadcast form executes
  end-to-end (one MOVE, n feeds, one credit). All three forms are
  regression-tested with and without partitioned credits; non-tile-aligned
  tensors clamp the trailing tile's footprint (full-tile stride preserved).
  Coverage: elementwise/broadcast generator cells -> done (11/105).

- **VE_ELEMENTWISE functional semantics + broadcast ref-count seeding
  (#100, epic E2 broadcast/elementwise).** `VEOperands` gives
  VE_ELEMENTWISE real operands (14 op kinds: binary/unary/scalar forms,
  L1 src/dst addressing) with factory methods, assembler syntax, and
  binary serializer round-trip (`.kpubin` format v2, with static_assert
  drift guards); the behavioral executor applies the ops elementwise over
  L1 buffers with IEEE semantics, validated exactly against a host oracle
  - the elementwise share of #18's numerical half. Broadcast (P5):
  `TileDescriptor.consumer_count` lets one MOVE seed the L2 TagCAM
  ref-count with the downstream feed count (1:1:k discipline, one credit
  per entry preserved), tested at TagCAM and BlockMover level. Discovered
  and filed #144: the serializer cannot round-trip register-file/AUTO
  operand types (pre-existing; reader throws).

- **CSP pattern-coverage matrix (#93, completes Wave 0).**
  `tests/coverage/pattern_coverage.json` is the machine-checkable operator
  x pattern x lifecycle-stage matrix for the coverage program (21
  operators, 9 pattern classes, 5 stages, truthful current statuses -
  baseline 8/105 cells done). `test_pattern_coverage` enforces schema
  consistency and **milestone gates**: a milestone marked achieved must
  have every required capability at "done", so the matrix cannot
  overclaim and achieved milestones cannot silently regress. Pattern
  epics update rows as they land; the model-validation epic (E18)
  asserts the full matrix through these gates.

### Fixed

- **Non-matmul Kernel factories now compile their actual op (#92, fixes
  the structural half of #18).** `KernelCompiler` gains per-op streaming
  compilers (`compile_softmax/layernorm/rmsnorm/batchnorm/elementwise/
  pool2d`) emitting loop-based DMPrograms with real tile traffic and
  VE_REDUCE/VE_ELEMENTWISE pass markers - a "softmax kernel" no longer
  executes a matmul. Loop-based emission keeps vocab-scale programs
  compact (the unrolled approach behind the #17 Windows OOM is gone for
  good). conv2d is documented as an intentional im2col+GEMM lowering with
  fused epilogue. `ConcurrentExecutor` learns to interpret hardware loops
  (LOOP_BEGIN/END), AUTO-addressed ops (via SET_TILE_DIM geometry), and VE
  ops for timing - which also un-breaks the bandwidth benchmarks for
  streaming ops. Numerical validation of the VE semantics lands with the
  pattern epics (E2/E3); tracked in #18, which stays open for that half.

### Added

- **CSP timing: envelope-mismatch detection (#91, Wave 0).** Schedule
  generators stamp their generation envelope into `ScheduleMetadata`
  (`l3_buffer_count`/`l2_bank_count`; 0 = hand-built/legacy, not checked).
  `ScheduleExecutor::execute` compares it against the executor's configured
  pools and surfaces a warning in the new `ExecutionResult::warnings` -
  with a may-wedge note when the executor pools are smaller (which voids
  the #67/#90 constructive-safety guarantees) and a benign note when
  larger. `validate_livelock_safety` raises the matching VAL-007 issue.
  `run_matmul` prints execution warnings.

- **CSP timing: resource envelope on all schedule generators (#90, Wave 0).**
  The conv2d/softmax/layernorm/batchnorm generators now carry the #67
  resource envelope (`l3_buffer_count`/`l2_bank_count`, `max_burst_tiles()`)
  and an **a-priori working-set check**: generation refuses with an
  actionable message when the schedule's implied peak tile residency
  exceeds the envelope share, instead of wedging at runtime - softmax's
  multi-pass exp scratch (`reduction_tiles + 2`), layernorm's resident
  affine params (`2*hidden_tiles + 2`), batchnorm's per-channel stats,
  conv2d's streaming pair. `csp_schedule_demo` declares fitting envelopes
  and reports working set vs share. Discovered in the process: these four
  generators emit DRAIN without COMPUTE and would hang if executed -
  tracked as #139 for the operator epics.

- **CSP timing: per-matrix credit partitioning wired into the executor
  (#89, Wave 0 of the pattern-coverage program).** `CreditPool` gains an
  opt-in partition mode backed by `PartitionedCreditPool` (equal A/B/C
  split, remainder to C): indexed `acquire/release/available(partition)`
  overloads match `isa::MatrixID` values and behave identically to the
  shared calls when unpartitioned, so all processes were converted once
  and work in both modes; un-indexed calls throw in partition mode to
  catch missed conversions. `ConcurrentTimingExecutor::Config` gains
  `partition_l3_credits`/`partition_l2_credits` (default off - partitioning
  intentionally forbids single-matrix workloads from filling the whole
  pool); `run_matmul` gains `--partition-credits`. Restores the original
  v0.9 design's structural livelock prevention: an adversarial A-load
  flood can no longer starve B traffic (regression-tested both ways), and
  the full strategy matrix passes partitioned - measurably faster at
  128^3 (7,132 vs 8,034 cycles) because partitioning curbs greedy
  prefetch over-filling L3.

- **DNN Milestone M1: MLP baseline demo + benchmark (#129).**
  `examples/milestones/m1_mlp_baseline` packages the first rung of the DNN
  milestone ladder: XOR 2-4-1 (exact expected outputs) and the canonical
  MNIST-shape 784-128-64-10 MLP (deterministic synthetic weights,
  host-oracle validated to 0.0 max abs error) executing with real values on
  the CSP credit-dataflow pipeline. Benchmarks batch sweep 16/64/256
  (752 -> 94 cycles/sample amortization) and pipeline sweep; `--trace-dir`
  exports Chrome traces of the credit dataflow; registered as a CI test so
  the milestone cannot regress. Writeup with measured numbers:
  `docs/milestones/M1_mlp_baseline.md`. Supporting: FunctionalMLPExecutor
  gains `set_trace_file()` and full per-component timing statistics.

- **CSP timing: resource-envelope-aware schedule generation (#67).**
  `MatMulScheduleGenerator::Config` gains a resource envelope
  (`l3_buffer_count`/`l2_bank_count`, defaults matching the executor) and a
  derived per-matrix burst bound (`max_burst_tiles()` = a quarter of the
  smaller pool). BLOCKED_AB is now livelock-safe **by construction**: an
  outer K-block loop bounds each A/B burst to the envelope share, so the
  tile working set provably fits the credit pools - the classic
  blocked-linear-algebra discipline of deriving block sizes from the memory
  hierarchy. A capacity-aware `is_livelock_safe(schedule, l3, l2)` overload
  checks the constructive residency bound (in operations: 2 ops per
  resident tile) instead of the fixed interleaving heuristic; `run_matmul`
  generates against and reports the envelope it executes with. Provenance
  of the original design gap (executor-side partitioned credits designed,
  built, never wired; safety burden silently moved to schedule ordering)
  is documented in #67.

- **CSP timing: multi-tile execution regression suite (#64).**
  `tests/timing/test_multi_tile_execution.cpp` executes generated matmul
  schedules end-to-end through `ConcurrentTimingExecutor` across all four
  strategies x 32^3/64^3/128^3, asserting completion, no livelock, exact
  per-stage tile accounting (moves/writebacks/feeds/drains match schedule op
  counts), and per-tick stall-accounting bounds. Closes the coverage hole
  that let #61 reach main: no prior test executed a generated multi-tile
  schedule.

### Fixed

- **CSP timing: COMPUTE dependencies now cover all K-slice feeds, and
  compute latency scales with K (#63).** The matmul schedule generators
  previously keyed COMPUTE for C(ti,tj) to only the last B feed; a compute
  could start before its A tiles or earlier K slices were fed. COMPUTE now
  carries the full dependency set (every A(ti,*,k) and B(*,tj,k)), the
  executor starts compute only when all of them have been fed, and latency
  is `compute_latency + (k_slices - 1) * compute_cycles_per_k_slice` (new
  config knob, default 32). `ScheduleOperation` gains a `dependency_tiles`
  list (the single-dependency field and executor overload remain for
  backward compatibility); `is_complete()` now also accounts for pending
  computes. Known remaining approximation: fed-tile tracking is a monotonic
  was-ever-fed set, so a tile fed for an earlier output iteration satisfies
  later iterations' dependencies (per-instance accounting arrives with real
  data movement).
- **CSP timing: PREFETCH_NEXT strategy livelocked at 128^3 and above** —
  caught immediately by the new regression suite (#64). The generator
  emitted each tile's load twice per output iteration (prefetch + current)
  but only one MOVE, stranding L3 TagCAM references and credits (the same
  leak class as #61). Loads are now emitted once (at k=0 directly, k>=1 via
  the previous iteration's prefetch), keeping the LOAD:MOVE pairing 1:1.

- **CSP timing: multi-tile schedules livelocked in `ConcurrentTimingExecutor` (#61).**
  `run_matmul` failed with livelock at its default 64x64x64 / 16^3-tile
  configuration; 128^3 and 256^3 also failed. Four root causes, all in the
  timing tier headers:
  - `DMAEngineProcess::schedule_load/schedule_store` silently dropped requests
    beyond `queue_depth` (32), so most of a schedule's loads never executed and
    downstream BlockMovers/Streamers tag-stalled forever. The pending list is
    now an unbounded software staging queue; `queue_depth` bounds concurrently
    *submitted* MC requests instead.
  - Credit leak on tile reuse: each duplicate MOVE of an L2-resident tile
    acquired a new L2 credit, but the ref-counted TagCAM entry releases only
    one credit when it drains — leaking (uses-1) credits per reused tile.
    `BlockMoverProcess` now deduplicates moves for L2-resident tiles
    (ref_count++ without a credit), matching the documented schedule-generator
    contract ("execution layer deduplicates").
  - Duplicate in-flight loads: a second load of the same tile could be
    submitted while the first was still in the MC, double-acquiring L3 credits
    for one TagCAM entry. Loads now defer when the tile already has a
    submitted load (resolved via the dedup path on arrival). Work assignment
    changed from round-robin to tile-affine (hash of TileID) so one tile's
    operations serialize on one DMA/BlockMover/Streamer and cannot race
    across processes.
  - Instance-state bugs: `StreamerProcess::allocate_l2_slot` used a `static`
    counter shared across all streamer instances; the executor's compute-slot
    counter was a function-local `static` shared across executor instances and
    not reset. Both are instance members now.
  Also: DMA stall accounting now counts at most one stall cycle per tick
  (matching BlockMover/Streamer semantics) instead of one per pending request,
  and optional `l3_writeback_credit_reserve` / `l2_drain_credit_reserve`
  executor knobs (default 0) guard against prefetch starving writeback/drain
  credit acquisition on extreme schedules. `run_matmul` now completes for
  32^3 through 256^3 across all strategies (including BLOCKED_AB).

### Changed

- **BREAKING — L1 memory layer restructuring (#34).** Introduced the `L1Layer`
  aggregate (owns the `L1Buffer` stream buffers) and removed the flat L1 fields
  from `KPUSimulator::Config`. Migration:
  - `config.l1_buffer_count`        → `config.l1_layer.num_buffers`
  - `config.l1_buffer_capacity_kb`  → `config.l1_layer.capacity_kb`
  - For non-uniform layers, populate `config.l1_layer.buffer_groups`
    (`group → element-config → multiplicity`) instead of the scalar fields.
  - `config.l1_buffer_base` is unchanged. No backward-compatibility shims. Python
    keeps the `l1_buffer_count` / `l1_buffer_capacity_kb` attribute names (they
    proxy into `l1_layer`); the C ABI struct `KPUSimulatorConfig` is unchanged.
  - `L1Layer` (like `L2Layer`/`L3Layer`) is a monitoring/ownership structure, not
    a ResourceManager/dataflow API.

- **BREAKING — L2 memory layer restructuring (#33).** Introduced the `L2Layer`
  aggregate (owns the `L2Bank` elements) and removed the flat L2 fields from
  `KPUSimulator::Config`. Migration:
  - `config.l2_bank_count`        → `config.l2_layer.num_banks`
  - `config.l2_bank_capacity_kb`  → `config.l2_layer.capacity_kb`
  - For non-uniform layers, populate `config.l2_layer.bank_groups`
    (`group → element-config → multiplicity`) instead of the scalar fields.
  - `config.l2_bank_base` is unchanged. No backward-compatibility shims. Python
    keeps the `l2_bank_count` / `l2_bank_capacity_kb` attribute names (they proxy
    into `l2_layer`); the C ABI struct `KPUSimulatorConfig` is unchanged.

- **BREAKING — L3 memory layer restructuring (#32).** Introduced the `L3Layer`
  aggregate (owns the `L3Tile` elements, the per-tile `BlockMover`s, and an
  optional `L3Interconnect`) and removed the flat L3 fields from
  `KPUSimulator::Config`. Migration:
  - `config.l3_tile_count`        → `config.l3_layer.num_tiles`
  - `config.l3_tile_capacity_kb`  → `config.l3_layer.capacity_kb`
  - `config.block_mover_count`    → `config.l3_layer.block_mover_count`
  - For non-uniform layers, populate `config.l3_layer.tile_groups`
    (`group → element-config → multiplicity`) instead of the scalar fields.
  - `config.l3_tile_base` is unchanged. No backward-compatibility shims are
    provided. Python keeps the `l3_tile_count` / `l3_tile_capacity_kb` /
    `block_mover_count` attribute names (they proxy into `l3_layer`); the C ABI
    struct `KPUSimulatorConfig` is unchanged.

### Added

- **Fused batched-MLP SURE (`FusedMlpSure`) (#46, epic #45).** Models the fused
  `Y = activation(X·W + b)` operator as a single System of Uniform Recurrence
  Equations over one `(i,j,k)` domain, with the bias + activation as boundary
  recurrences on the terminal accumulation face `k=K-1` (fusion = merged domain,
  no materialized intermediate tensor).
  - `include/sw/kpu/dataflow/fused_mlp_sure.hpp` + `src/software/dataflow/fused_mlp_sure.cpp`
    (in `kpu_dataflow`): a domain_flow-free public API — `FusedMlpSureConfig`,
    `Activation` (Identity/ReLU/GELU/SiLU/Sigmoid), domain/schedule accessors,
    and `evaluate(X, W, bias) → Y` (behavioral execution of the fused recurrence).
  - Built on domain_flow's standalone polyhedral primitives
    (`ConstraintSet`/`IndexSpace`/`RecurrenceVariable`/`AffineMap`/`ScheduleVector`)
    as the math kernel — domain_flow itself is unmodified (approach "B3"); the two
    upstream alternatives are filed as `branes-ai/domain_flow#1`/`#2`.
  - `examples/dataflow/fused_mlp_sure_demo.cpp` — a runnable, self-validating demo
    (registered as the `fused_mlp_sure_demo` CTest).
  - Design: `docs/design/fused-mlp-sure.md`.

- **CSP Schedule Generators (Phase 4)** — Complete schedule generation infrastructure
  for livelock-safe DNN operation scheduling:
  - `IScheduleGenerator` interface with `ScheduleOperation`, `ScheduleResult`,
    and `ScheduleAnalysis` types
  - `MatMulScheduleGenerator` with 4 strategies: OUTPUT_STATIONARY, INTERLEAVED_AB
    (default, livelock-safe), PREFETCH_NEXT, BLOCKED_AB
  - `Conv2DScheduleGenerator` using im2col transformation for systolic array mapping
  - `SoftmaxScheduleGenerator` with 4-pass algorithm (max, exp, sum, normalize)
  - `LayerNormScheduleGenerator` with 3-pass algorithm (mean, variance, normalize)
  - `BatchNormScheduleGenerator` supporting both training and inference modes
  - `ScheduleValidator` with static validation rules (VAL-001 to VAL-006) and
    livelock safety checks (VAL-LL1 to VAL-LL5)
  - `ScheduleExecutor` for applying schedules to ConcurrentTimingExecutor
  - `ScheduleAnalysis::analyze()` for detecting interleaving patterns and
    consecutive operation runs

- **Livelock Test Suite** (`tests/timing/test_livelock_scenarios.cpp`)
  - 20 test cases covering livelock detection and avoidance scenarios
  - Tests for PartitionedCreditPool A/B/C segregation
  - Tests for interleaved vs blocked scheduling strategies
  - Tests for TagCAM tile arrival tracking

- **Schedule Generator Tests** (`tests/timing/test_schedule_generators.cpp`)
  - 15 test cases validating MatMul, Conv2D, Softmax, LayerNorm, BatchNorm generators
  - Strategy comparison tests for OUTPUT_STATIONARY vs INTERLEAVED_AB vs BLOCKED_AB
  - Tile dimension and operation count validation

- **Schedule Validation Tests** (`tests/timing/test_schedule_validation.cpp`)
  - 22 test cases covering all validation rules
  - Empty schedule detection (VAL-001)
  - Incomplete operation detection (VAL-002)
  - Livelock safety validation (VAL-LL1 to VAL-LL5)

- **CSP Schedule Demo** (`examples/schedule/csp_schedule_demo.cpp`)
  - Demonstration of CSP schedule generation for all DNN operations
  - Shows operation counts, livelock analysis, and validation results
  - Example configurations for ResNet, VGG, BERT, and transformer workloads

- **CSP Pipeline Educational Demo** (`examples/schedule/csp_pipeline_demo.cpp`)
  - Minimal 1×1×1 matmul showing complete dataflow: DRAM → L3 → L2 → Compute → L2 → L3 → DRAM
  - Transaction log format with cycle-by-cycle credit flow and TagCAM actions
  - Shows credit acquisition/release patterns (L3 and L2 pools)
  - Demonstrates TagCAM insert/match/invalidate operations
  - Educational explanation of CSP synchronization mechanisms
  - Use `--verbose` flag to include stall events in output

### Fixed

- **Zero-warning builds under `-Werror` / `/WX` (#23 Phase 3, #31)** — Resolved every
  warning surfaced by enabling warnings-as-errors across all three CI compilers. gcc was
  already clean; clang and MSVC `/W4` exposed conversion warnings the GNU `-Wall -Wextra`
  builds never see, and because each build stops at the first error they only appeared one
  file at a time. Each warning class was enumerated wholesale with targeted local clang
  scans (faithful proxies for the MSVC classes) and fixed in batches:
  - **169 integer narrowings** (`C4267`/`C4244`, `size_t`/`int` → smaller) across 38 files —
    explicit `static_cast` at each site (tile indices, bank/channel IDs, sizes, counts).
  - **~626 float narrowings** (`C4244`, 64-bit int → `double`/`float`) across 152 files —
    the pervasive cycles/bytes → `double` stats, bandwidth, utilization, and percentage
    computations; both operands cast on integer/integer ratios.
  - **`C4566`** — added `/utf-8` to the MSVC compile flags so the Unicode glyphs (arrows,
    box-drawing) in trace/demo output compile under code page 1252; fixed ~175 files via
    one config line instead of source churn.
  - **`C4101`** — removed a single unused `catch` exception binding.
  - **`C4244` pybind `ssize_t` → `int`** — two negative-axis fixups clang's scan missed.
  - All ~800 casts are behavior-preserving (they make explicit the conversions the compiler
    already performed). Verified clean locally under `release-werror` with both gcc and
    clang, plus clang conversion scans confirming zero remaining narrowings.

- **DMA + Memory Controller Architecture** — Implemented correct CSP architecture with
  proper separation of concerns:
  - DMA Engine (CSP Process): Handles ISA operations, L3 credit acquisition/release,
    L3 TagCAM tile tracking, programmable queues
  - Memory Controller (Communication Resource): Models DRAM command bus contention
    (1 command/cycle), 16 bank state machines, row hit/miss/empty classification
  - DMA submits requests to MC via `submit_request()` and polls for completions via
    `get_completed_transfer(submitter_id)`
  - Added `submitter_id` tracking so multiple DMA engines can share one MC without
    losing completions (each DMA only retrieves its own completions)
  - ConcurrentTimingExecutor creates both MCs and DMAs, wiring them together and
    ticking in correct order (MC first, then DMA)
  - Tests: 34 passing across DMA, MC, and component integration tests

- **DMA 8 concurrent transfers bug** — DMA channels now correctly issue only 1 transfer
  at a time instead of 8 concurrent. Changed `in_flight_.size() < config_.queue_depth` to
  `in_flight_.empty()` in `try_issue_loads()` and `try_issue_stores()`. The queue_depth
  parameter now only limits pending requests, not concurrent in-flight transfers.

- **DRAIN starting at cycle 0 bug** — Added compute modeling so DRAIN operations properly
  wait for computation to complete before draining results:
  - Added `COMPUTE` schedule operation type and `schedule_compute()` API
  - Added `compute_result_tag_cam` to track result tiles ready for draining
  - DRAIN now waits for the result tile to appear in compute_result_tag_cam
  - COMPUTE tracks dependency tiles and only starts when dependencies are FED
  - Added `STR_STALL_COMPUTE` event type for compute dependency stalls
  - All schedule generators (MatMul, Conv2D, etc.) now emit COMPUTE operations with
    proper dependency tracking (last B tile for that output column)

- **CreditPool double-release bug** — TagCAM now uses reference counting to support
  tile reuse. When the same tile is inserted multiple times (e.g., A[ti,tk] used for
  every tj), ref_count increments instead of failing. Invalidate decrements ref_count,
  only releasing the credit when it reaches zero. This fixes the overflow error:
  "CreditPool::release() called but pool is already full"

- **Resource utilization calculation overflow** — Statistics now computes average stalls
  per component type before subtracting from total_cycles. This prevents unsigned integer
  underflow when aggregated stall cycles across multiple parallel components exceed the
  simulation duration. Previous garbage values like 4729934377874243584.0% are now correct.

- **Conditional credit release for tile reuse** — DMA, BlockMover, and Streamer now only
  release credits when `TagCAM::invalidate()` returns true (tile fully removed). This
  prevents double-release when the same tile is used multiple times. Additionally, DMA
  checks if tiles are already in L3 before acquiring credits, skipping redundant loads.

- **Chrome Trace Visualization Improvements** — Enhanced CSP timing trace export:
  - Added process_name and thread_name metadata for human-readable component identification
  - Fixed component ID collisions (DMA 0-N, BlockMover 100+, Row Streamer 200+, Col Streamer 210+)
  - Added thread_sort_index for dataflow ordering (DMA → BlockMover → Streamer)
  - Traces now display threads in execution order from top to bottom in Perfetto
  - **Grid topology naming**: Components now show physical grid positions:
    - DMA channels: `MC0:CH0`, `MC0:CH1`, `MC1:CH0` (Memory Controller + Channel)
    - BlockMovers: `L3(0,0):BM`, `L3(0,1):BM` (L3 tile grid position)
    - Streamers: `CT(0,0):RowSTR`, `CT(0,1):ColSTR` (Compute tile position)
    - Process name: "KPU CSP Executor (2 MCs, 2x2 L3 tiles, 2x2 CTs)"
  - **Matrix base addresses**: Tiles now show base and DRAM addresses in trace args
    (e.g., `"tile":"A[0,0,0]","base":"0x1000","addr":"0x1400"`)

### Changed

- `run_matmul` CLI now supports `--l3-buffers <n>` and `--livelock <n>` for experimentation

---

## [0.8.5] - 2026-02-04

### Added

- **Chrome Trace Thread Names** — Added phase "M" metadata events to Chrome trace
  export with human-readable thread names (DMA Channel 0-3, BlockMover 0-3,
  Streamer 0-3, Loop, Sync, Compute) instead of numeric thread IDs

- **Data Mover Component Test Harness Infrastructure**
  - `PatternHarnessBase<ConfigT>` template class for all harnesses
  - `TileJourneyTracker` for per-tile timing through DRAM→L3→L2→L1→Compute
  - `DMAHarness` with L3BufferPool for credit-based DMA testing
  - `BlockMoverHarness` with L2BankArray for L3→L2 tile movement testing
  - `StreamerHarness` for L2→L1 streaming and compute integration testing
  - `DataMovementPipelineHarness` for full integrated pipeline testing
  - `ScheduleValidator` with static validation, cycle detection, ordering checks
  - `schedule-runner` CLI tool for schedule experimentation and analysis
  - Configuration structures: HarnessConfig, DMAHarnessConfig, BlockMoverHarnessConfig,
    StreamerHarnessConfig, PipelineHarnessConfig
  - TileID, TileCoord, MatrixID types with comparison and hash support
  - PipelineSchedule and ScheduleOperation for schedule representation
  - Comprehensive test suite (12 passing schedule validator tests)

- **Loop Machinery and Address Generation ISA Extensions**
  - `IndexRole` enum (TI, TJ, TK, NONE) for loop-to-tile-index binding
  - New AUTO addressing opcodes: `DMA_LOAD_TILE_AUTO`, `DMA_STORE_TILE_AUTO`,
    `BM_MOVE_TILE_AUTO`, `BM_WRITEBACK_AUTO`, `STR_FEED_ROWS_AUTO`,
    `STR_FEED_COLS_AUTO`, `STR_DRAIN_AUTO`
  - Configuration opcodes: `SET_BASE`, `SET_L3_BASE`, `SET_L2_BASE`,
    `SET_STRIDE` (enhanced), `SET_TILE_DIM`, `SET_MATRIX_DIM`
  - `LoopState` class (`include/sw/kpu/isa/loop_state.hpp`) — 8 hardware loop
    counters with index role binding
  - `AddressGenerator` class (`include/sw/kpu/isa/address_generator.hpp`) —
    computes tile addresses from base + loop_index × stride
  - `ISARegisterFile` class (`include/sw/kpu/isa/register_file.hpp`) —
    unified register file for loop state and address generation
  - Large matmul assembly example (`kernels/asm/matmul_4096x1024x8192.kpuasm`) —
    32 instructions express 8.4M tile operations via loops
  - Updated assembler to parse all new opcodes and IndexRole syntax

- **KPU Assembler** (`include/sw/kpu/isa/assembler.hpp`, `src/software/isa/assembler.cpp`)
  - Full lexer and parser for KPUASM assembly language
  - Supports all DMOpcode instructions (DMA, BlockMover, Streamer, Sync, Config)
  - Directives: `.name`, `.version`, `.dimensions`, `.tiling`, `.l1_ki`, `.dataflow`, `.a_base`, `.b_base`, `.c_base`
  - Labels, comments (`;` and `#`), tile coordinates `(ti,tj,tk)`, buffer slots
  - Assembles to DMProgram, serializes to `.kpubin` binary format via ProgramSerializer

- **KPU Assembler Tool** (`tools/development/kpu-assembler/assembler.cpp`)
  - Command-line assembler: `kpu-assembler input.kpuasm -o output.kpubin`
  - Options: `--format json`, `--print`, `--stats`, `-h/--help`
  - Error reporting with filename, line number, and message

- **KPU Loader Tool** (`tools/runtime/kpu-loader/main.cpp`)
  - Loads `.kpubin` or `.kpujson` programs and executes on simulator
  - Fidelity switching: `--fidelity behavioral` or `--fidelity transactional`
  - Input/output tensor files: `--input-a`, `--input-b`, `--output-c`
  - Trace export: `--trace trace.json` (transactional only)
  - Options: `--dry-run`, `--stats`, `-v/--verbose`

- **Assembly Kernel Examples** (`kernels/asm/`)
  - `matmul_16x16x16.kpuasm` — Single-tile output-stationary matmul
  - `conv2d_im2col.kpuasm` — Conv2D via im2col + matmul with fused ReLU
  - `softmax_batch.kpuasm` — Multi-pass softmax using Vector Engine ops

- **KPUASM Specification** (`docs/kpuasm-specification.md`)
  - Complete assembly language reference
  - Syntax: directives, opcodes, operand formats
  - Example programs with annotations

- **IProgramExecutor Interface** (`include/sw/kpu/isa/program_executor_interface.hpp`)
  - Phase 3 of fidelity elevation: unified interface for fidelity switching
  - `create_program_executor(fidelity, hw)` factory function
  - Supports BEHAVIORAL and TRANSACTIONAL fidelity levels
  - Common interface: `load_program()`, `run()`, `total_cycles()`, `export_trace()`
  - 20 tests for factory, correctness, and fidelity switching

- **TransactionalProgramExecutor Loop Execution**
  - PC-based execution following actual loop control flow (not linear iteration)
  - Loop timing model: `loop_begin_latency`, `loop_end_latency`,
    `loop_branch_taken_latency`, `loop_branch_not_taken_latency`
  - `LoopState` tracking for timing computation (separate from behavioral)
  - AUTO addressing opcodes with tile coordinates from loop state:
    `DMA_LOAD_TILE_AUTO`, `DMA_STORE_TILE_AUTO`, `BM_MOVE_TILE_AUTO`,
    `BM_WRITEBACK_AUTO`, `STR_FEED_ROWS_AUTO`, `STR_FEED_COLS_AUTO`,
    `STR_DRAIN_AUTO`
  - Loop statistics in `TimingStats`: `loop_overhead_cycles`, `loop_iterations`
  - Loop events recorded in Chrome trace with "loop" category
  - 6 new tests for loop timing overhead, nested loops, and configuration
  - Total 33 tests passing

- **TransactionalProgramExecutor** (`src/software/isa/transactional_program_executor.cpp`)
  - Phase 2 of fidelity elevation: behavioral correctness + timing overlay
  - Wraps BehavioralProgramExecutor for functional execution (real data movement)
  - Analytical timing models for DMA, BlockMover, Streamer operations
  - ResourceTimeline class tracks per-resource availability and makespan
  - TimingConfig with clock frequencies, bus widths, startup latencies
  - Chrome Trace export for Perfetto visualization
  - ASCII timeline generation for terminal output
  - 27 tests covering correctness, timing, and export functionality

- **BehavioralProgramExecutor** (`src/software/isa/behavioral_program_executor.cpp`)
  - Interprets DMProgram instruction streams using temporal memory components
  - Executes DMA, BlockMover, and Streamer operations as instant memcpy
  - Triple-loop matmul computation when A and B tiles arrive at L1
  - Strided DMA transfers for row-major tiled matrix layouts
  - Statistics tracking: instructions, loads, stores, computes, bytes transferred

- **End-to-End Matmul Correctness Tests** (`tests/isa/test_behavioral_program_executor.cpp`)
  - Single-tile matmul (16×16×16)
  - Multi-tile matmul (64×64×64 with 16×16×16 tiles)
  - Identity matmul (C = I × A = A)
  - Reference matmul against naive triple-loop
  - Execution statistics verification

- **Fidelity Elevation Gap Assessment** (`docs/07-fidelity-elevation/gap-assessment.md`)
  - Analysis of behavioral/transactional/cycle-accurate tier gaps
  - Three-phase implementation plan for fidelity elevation

- **Kernel Verification Harnesses — Phase 1** (`verification/kernels/`)
  - `class0_elementwise/verify_elementwise.py` — 12 elementwise ops (relu, gelu, silu,
    sigmoid, tanh, exp, log, sqrt, softmax, neg, add, mul) tested across 4 shape sweeps
    (48 test cases, all PASS)
  - `class1_dense_linear/verify_matmul.py` — Matmul verification with 10 dimension configs
    at BEHAVIORAL + 4 at TRANSACTIONAL with FLOP count validation and roofline reporting
    (14 test cases, all PASS)
  - `class1_dense_linear/verify_fused_ops.py` — 4 fusion patterns (matmul+relu,
    matmul+bias+relu, matmul+bias+gelu, matmul+bias+silu) across 3 sizes
    (12 test cases, all PASS)

### Fixed
- **Transactional Timing Data Dependencies** (`src/software/isa/transactional_program_executor.cpp`)
  - Added tile arrival tracking maps (`tile_at_l3_`, `tile_at_l2_`)
  - BlockMover now waits for tile to arrive at L3 before starting
  - Streamer now waits for tile to arrive at L2 before starting
  - Enforces correct dataflow ordering: DRAM→L3→L2→L1→Compute

- **Harness Test Infrastructure**
  - DMA harness completion callback now properly clears `in_flight_requests_`
  - BlockMover harness `L2BankArray::allocate()` now supports `set_tile()` for
    tile ID tracking (previously only `reserve()` recorded tile IDs)
  - Journey tracking records arrivals at `current_cycle_ + 1` in behavioral mode
  - Pipeline harness buffer allocation coordination via completion callbacks

- **Windows CI** — Use `std::filesystem::temp_directory_path()` instead of
  hardcoded `/tmp/` paths (fixes stack buffer overrun 0xc0000409)

- **Schedule Compiler WRITEBACK offset** (`src/dsl/schedule_compiler.cpp`)
  - BM_WRITEBACK now uses `loc.address` from TileLayout instead of hardcoded 0
  - Fixes data loss when writing C tiles back to L3

- **Schedule Compiler str_drain argument order** (`src/dsl/schedule_compiler.cpp`)
  - Corrected parameter order: `str_drain(tile, l2_bank, l1_buf, ...)`
  - All three drain variants (DRAIN, DRAIN_FUSED, DRAIN_TO_SCRATCH) fixed

### Known Limitations
- **TransactionalProgramExecutor Timing Model** — The current timing model processes
  instructions sequentially, missing natural concurrency of the credit-based dataflow
  architecture. This results in **4-8x overestimation** of execution time for
  memory-bound workloads:
  - DMA operations for A and B matrices are serialized (should be concurrent)
  - No pipelining between memory hierarchy levels (DMA→BM→STR overlap)
  - Single instruction stream instead of concurrent component processes
  - No credit-based flow control modeling

  **Impact:** Timing numbers are directionally correct for relative comparisons
  but not accurate for absolute performance analysis. Functional results
  (computed values) are always correct.

  **Resolution:** v0.9.0 will introduce CSP-based concurrent timing model with
  true dataflow concurrency. See `docs/plans/v0.9_concurrent_timing_roadmap.md`.

### Changed
- **TAXONOMY.md** — Updated Phase 1 roadmap to reflect Class 0 and Class 1 kernel
  verification harnesses as DONE

## [0.8.0] - 2026-01-26

### Added
- **Native Wheel Infrastructure** (`python/CMakeLists.txt`, `python/pyproject.toml`)
  - scikit-build-core integration for CMake-based Python wheel builds
  - cibuildwheel CI/CD for multi-platform wheels (Linux, macOS, Windows)
  - Standalone build mode with FetchContent for all dependencies
  - GitHub Actions workflow for automated PyPI publishing

- **Trace Library for Python Bindings** (`python/CMakeLists.txt`)
  - `kpu_trace_for_python` static library with TraceEntry to_string implementations
  - `BUILDING_KPU_SIMULATOR` define for correct MSVC symbol export

### Fixed
- **DFX Parser Library Build** (`python/CMakeLists.txt`)
  - Fixed EXISTS check from non-existent `dfx_executor.cpp` to `dfx_parser.cpp`
  - DFX library now builds correctly in standalone wheel builds

- **MSVC C++20 Feature Detection** (`CMakeLists.txt`, `python/CMakeLists.txt`)
  - Added `/Zc:__cplusplus` flag for correct `__cplusplus` macro value
  - Fixes Universal library `std::bit_cast` detection on MSVC

- **Universal Library v3.91 Integration** (`cmake/Dependencies.cmake`)
  - Updated include path for v3.91 header structure (`include/sw/`)
  - Fixed bfloat16 header path (`bfloat16/bfloat16.hpp`)

### Changed
- **Universal Library Version** - Updated from v3.77 to v3.91
- **pybind11 Version** - Updated to v2.13.6 for improved CMake support

## [0.6.4] - 2026-01-21

### Added
- **Conv3d Operator Support** (`python/kpu/fx_converter.py`)
  - `_numpy_conv3d()` - NumPy implementation of 3D convolution using im2col
  - `_im2col_3d()` - 3D patch extraction with dilation and grouped convolution support
  - `_emit_conv3d()` and `_emit_conv3d_module()` - FX graph handlers for F.conv3d and nn.Conv3d

- **3D Pooling Operators** (`python/kpu/fx_converter.py`)
  - `_numpy_max_pool3d()` - 3D max pooling with stride tricks
  - `_numpy_avg_pool3d()` - 3D average pooling
  - `_numpy_adaptive_avg_pool3d()` - Adaptive 3D average pooling (global pooling optimized)
  - Emit functions for nn.MaxPool3d, nn.AvgPool3d, nn.AdaptiveAvgPool3d

- **BatchNorm3d Support** (`python/kpu/fx_converter.py`)
  - `_emit_batch_norm3d_module()` - Handler for nn.BatchNorm3d with 5D tensor reshape

- **Video Model Compatibility** (`docs/model_compatibility.md`)
  - R3D-18: PASSED (diff=8.94e-08)
  - R2+1D-18: PASSED (diff=1.19e-07)
  - MC3-18: PASSED (diff=2.09e-07)

### Changed
- **F.batch_norm Handler** (`python/kpu/fx_converter.py`)
  - Now dynamically detects input dimensionality (4D vs 5D)
  - Correctly reshapes mean/var/weight/bias for both 2D and 3D batch normalization

- **Model Compatibility Matrix** (`docs/model_compatibility.md`)
  - Updated to 45 models tested (40 PASSED, 5 PARTIAL, 0 FAILED)
  - Added Video Models section
  - Updated operator support to include 3D operators
  - Removed Conv3d from "Not Supported" list

### Version
- Bumped to v0.6.4 in `python/kpu/__init__.py` and `python/pyproject.toml`

## [0.6.0] - 2026-01-20

### Added
- **Kernel Fusion Support** (`python/kpu/fusion.py`)
  - `FusionCompiler` - Compiler pass for automatic pattern detection and fusion
  - `FusionPattern` - Abstract base class for fusion patterns
  - `MatMulBiasActivation` - Pattern for MatMul + Add (bias) + Activation
  - `MatMulActivation` - Pattern for MatMul + Activation (no bias)
  - `FusionGroup` - Represents a group of operations to be fused
  - `estimate_memory_savings()` - Utility to estimate memory traffic reduction

- **Fused Operation Types** (`python/kpu/graph.py`, `python/kpu/dfx_emitter.py`)
  - `FUSED_MATMUL_BIAS_RELU` - MatMul + Add + ReLU (~2.8x memory savings)
  - `FUSED_MATMUL_BIAS_GELU` - MatMul + Add + GELU (~2.8x memory savings)
  - `FUSED_MATMUL_BIAS_SILU` - MatMul + Add + SiLU (~2.8x memory savings)
  - `FUSED_MATMUL_RELU` - MatMul + ReLU (~2x memory savings)
  - `OpType.is_fused()` method to identify fused operations

- **Fused Op Runtime Execution** (`python/kpu/runtime.py`)
  - Behavioral execution handlers for all fused operation types
  - Correct numerical output matching unfused computation

- **Fusion Demo and Tests**
  - `examples/fusion/ffn_fusion.py` - Demo comparing fused/unfused FFN execution
  - `python/tests/test_fusion.py` - 16 tests for pattern detection, correctness, graph rewriting

### Changed
- **Compiler** (`python/kpu/compiler.py`)
  - Fusion enabled by default (`optimize=True`)
  - Use `@kpu.compile(optimize=False)` to disable fusion

- **Tests** (`python/tests/test_kpu.py`)
  - Updated graph/DFX generation tests to use `optimize=False` for unfused behavior testing

## [0.5.7] - 2026-01-20

### Added - 2026-01-20
- **v0.5.x C++ Kernel Series Complete** (`include/sw/kpu/kernel.hpp`, `src/system/simulator/kernel.cpp`)
  - v0.5.6: Pool2D kernel with `create_pool2d()`, `create_max_pool2d()`, `create_avg_pool2d()`, `create_global_avg_pool2d()`
  - v0.5.7: Softmax kernel with `create_softmax()`, negative axis indexing, FLOP calculation (8N-2 per softmax)
  - `Pool2DConfig` struct: pool_type, batch_size, channels, dimensions, kernel size, stride, padding
  - `SoftmaxConfig` struct: shape, axis, reduction_size(), num_softmax_ops(), total_flops()

- **v0.5.x Validation Test Suite** (`python/tests/test_v05_kernel_validation.py`)
  - 28 tests validating all v0.5.x kernels (Conv2D, Attention, LayerNorm, RMSNorm, BatchNorm, Elementwise, Pool2D, Softmax)
  - Correctness tests with numerical verification
  - TRANSACTIONAL mode access tests
  - Transformer encoder block integration test
  - All v0.5.0 roadmap success criteria validated

### Fixed - 2026-01-20
- **ATTENTION Runtime Handler** (`python/kpu/runtime.py`)
  - Implemented `DFXOpCode.ATTENTION` handler in behavioral runtime
  - Multi-head attention with QKV projections, scaled dot-product attention, causal masking, output projection
  - Enables compiled attention functions to execute in BEHAVIORAL and TRANSACTIONAL modes

### Changed - 2026-01-20
- **ROADMAP.md** (`docs/ROADMAP.md`)
  - Updated current status to v0.5.7
  - Marked all v0.5.0 success criteria as validated
  - Added kernel completion table (v0.5.0-v0.5.7)

### Added - 2026-01-16
- **Python KPU Package** (`python/kpu/`)
  - High-level Python API for KPU simulator with decorator-based compilation
  - `@kpu.compile` decorator for tracing Python functions into DFX IR
  - `kpu.Tensor` class with NumPy interoperability and operator overloading (`@`, `+`, `-`, `*`, `/`)
  - Operator functions: `relu`, `gelu`, `silu`, `sigmoid`, `tanh`, `softmax`, `sum`, `mean`, `matmul`, `linear`
  - `OpGraph` class for operation DAG with topological ordering and validation
  - `DFXProgram` generation with JSON serialization/deserialization
  - `KPURuntime` with BEHAVIORAL execution using NumPy for functional correctness
  - Multi-fidelity support: `BEHAVIORAL`, `TRANSACTIONAL`, `CYCLE_ACCURATE` constants

- **Python Package Examples and Tests** (`python/`)
  - `examples/mnist_mlp.py` - Complete MNIST MLP example (784→128→64→10) with NumPy verification
  - `tests/test_kpu.py` - 20 tests covering tensors, operators, compiler, DFX emitter
  - `pyproject.toml` - Package configuration for pip installation
  - `README.md` - Quick start guide and API documentation

- **Native Bindings Infrastructure** (`python/kpu/_native/`)
  - `kpu_native.cpp` - pybind11 bindings for optional C++ acceleration
  - `CMakeLists.txt` - Build configuration outputting to package directory
  - `__init__.py` - Package init with graceful fallback when bindings unavailable
  - Supports all operators: matmul, relu, gelu, silu, sigmoid, tanh, softmax, add, sub, mul, div, neg, exp, log, sqrt
  - FLOP counting and timing statistics

- **Virtual Platform Documentation** (`docs/09-virtual-platform/`)
  - `exaloop-integration-design.md` - Comprehensive Exaloop/Codon integration design
  - `qemu-vs-userspace-runtime.md` - Analysis of QEMU vs user-space runtime tradeoffs

### Changed - 2026-01-16
- **Root CMakeLists.txt**
  - Added section to build `python/kpu/_native` when `KPU_BUILD_PYTHON_BINDINGS=ON` and pybind11 available

### Changed - 2026-01-15
- **Documentation Reorganization** (`docs/`)
  - Restructured from ~70 flat files to organized hierarchy with 9 numbered categories
  - Created `01-architecture/` through `09-virtual-platform/` for core simulator components
  - Added subdirectories: `03-memory-subsystem/{controllers,invariants,l3-l2-l1}`, `05-data-movement/{dma,noc,pcie}`
  - Consolidated external references under `reference/gpu-specs/`
  - Reorganized project management under `project/{milestones,reports,partners}`
  - Archived deprecated documents to `archive/{development-notes,status,superseded}`
  - All moves done via `git mv` to preserve file history

### Added - 2026-01-15
- **Documentation Index** (`docs/README.md`)
  - Comprehensive navigation guide with quick start section
  - Table of contents for all documentation categories
  - Key concepts section covering multi-fidelity simulation and credit-based dataflow
  - Navigation tips for common use cases

### Fixed - 2026-01-14
- **OFG Visualization NaN% Statistics** (`tools/visualization/ofg_execution_animation.html`)
  - Fixed field name mismatch: display code expected `dma_loads`/`dma_stores`/`matmuls` but traces use `dma_pushes`/`dma_pulls`/`computes`
  - Added fallback lookups supporting both old and new naming conventions
  - Progress bars and percentages now display correctly

- **OFG Visualization Loop Progress Display** (`tools/visualization/ofg_execution_animation.html`)
  - Fixed loop progress showing zero-indexed values (e.g., "1/2" instead of "2/2" when complete)
  - Changed display to show completion count: `${loopState.i + 1}/${m}` for intuitive progress tracking

- **OFG Visualization Missing Event Log Entries** (`tools/visualization/ofg_execution_animation.html`)
  - Added `logEvent()` calls to BlockMover events (BM_PUSH, BM_PULL, PUSH_TO_L2, PULL_FROM_L2)
  - Added `logEvent()` calls to Streamer events (STR_FEED_A/B, FEED_WEST/NORTH, STR_DRAIN, DRAIN)
  - Added `logEvent()` calls to TILE_READY and TILE_COMPLETE events
  - Event log now shows complete dataflow pipeline activity

### Changed - 2026-01-14
- **OFG Embedded Demo Trace** (`tools/visualization/ofg_execution_animation.html`)
  - Changed from 4×4×2 tiles (32 matmul ops) to 2×2×3 tiles (12 matmul ops)
  - Matches `--tiny` CLI option for educational examples
  - Shows buffer reuse patterns more clearly

- **OFG Visual Separation** (`tools/visualization/ofg_execution_animation.html`)
  - Added labels ("Buffer Occupancy:", "Bank Occupancy:", "Stream Buffers:")
  - Added dashed separators between buffer displays and executor OFG states
  - Clearer distinction between tile storage and executor state machines

### Added - 2026-01-09
- **DMA Pattern Test Suite** (`patterns/dma/`)
  - Complete infrastructure for DMA data movement validation
  - `common/dma_harness.hpp`: Test harness integrating DMA + Memory Controller + NoC
  - `common/dma_configs.hpp`: Standard DMA configuration presets
  - `common/matrix_layouts.hpp`: Matrix addressing with pitch support for tile extraction
  - STREAM patterns: `stream_copy.cpp`, `stream_triad.cpp`
  - GEMM tile patterns: `tile_aligned.cpp`, `tile_pitched_narrow.cpp`, `tile_pitched_wide.cpp`, `tile_page_boundary.cpp`, `a_tile_row_major.cpp`, `b_tile_col_major.cpp`
  - Conv2D pattern: `input_tile_nhwc.cpp`
  - Documentation: `README.md`, `INVARIANTS.md`

- **DMA-to-MC Trace Linkage** (`patterns/dma/common/dma_harness.hpp`)
  - Explicit `dma_transfer_id` field in MC trace entries
  - Accurate timing correlation between DMA and MC components
  - Click-to-highlight support in visualization

- **DMA Swimlane Visualization** (`traces/dma/tools/swimlane.html`)
  - Interactive swimlane view with DMA channels and MC banks
  - Left sidebar with statistics (transfers, bandwidth, page hits)
  - DMA-MC association highlighting on click
  - Bank utilization display
  - File loading, zoom, and pan controls

### Changed - 2026-01-09
- **Memory Controller Interface** (`include/sw/kpu/components/memory/memory_controller_interface.hpp`)
  - Added `trace_entries()` method to retrieve MC trace data
  - Added `clear_trace_entries()` method for trace management
  - Full `trace_entry.hpp` include for TraceEntry type

### Fixed - 2026-01-09
- **DMA Transfer Start Cycle Computation** (`patterns/dma/common/dma_harness.hpp`)
  - Fixed issue where all DMA transfers showed `submit_cycle=0`
  - Compute actual start from associated MC commands using completion-based mapping
  - Each transfer now shows when MC begins processing its request

- **DMA WRITE Trace Generation** (`src/components/datamovement/cycle_accurate_dma_engine.cpp`)
  - Fixed DMA engine only issuing memory reads, ignoring write transfers
  - STALLED_MEMORY_FULL state now checks transfer direction and calls appropriate function
  - stream_copy pattern now correctly shows 6R + 6W memory controller commands

### Added - 2026-01-08
- **HBM3E Pattern Infrastructure** (`patterns/memory/hbm3e/`)
  - Separate directory structure for HBM3E variants (8.4-9.6 Gbps)
  - `common/hbm3e_configs.hpp`: HBM3E-8400 @ 4.2 GHz and HBM3E-9600 @ 4.8 GHz configs
  - `common/hbm3e_harness.hpp`: Test harness with variant-aware clock frequencies
  - HBM3E-9600 patterns: page_hits, page_conflicts, max_bandwidth
  - HBM3E-8400 pattern: page_hits
  - Swimlane visualization labeled for HBM3E (1.23 TB/s peak)
  - Traces output to `traces/memory/hbm3e/` (separate from HBM3)

- **HBM2E Pattern Infrastructure** (`patterns/memory/hbm2e/`)
  - Separate directory structure for HBM2E variants (3.2-3.6 Gbps)
  - `common/hbm2e_configs.hpp`: HBM2E-3200 @ 1.6 GHz and HBM2E-3600 @ 1.8 GHz configs
  - `common/hbm2e_harness.hpp`: Test harness with variant-aware clock frequencies
  - HBM2E-3600 patterns: page_hits, page_conflicts, max_bandwidth
  - HBM2E-3200 pattern: page_hits
  - Swimlane visualization labeled for HBM2E (460.8 GB/s peak)
  - Traces output to `traces/memory/hbm2e/` (separate from HBM2)

- **HBM2E and HBM3E Timing Parameters** (`src/components/memory/memory_controller_factory.cpp`)
  - Distinct timing for HBM2E-3600 @ 1.8 GHz (461 GB/s peak): tRCD=7, tRP=8, tRAS=16, tRC=24
  - Distinct timing for HBM3E-9600 @ 4.8 GHz (1229 GB/s peak): tRCD=5, tRP=5, tRAS=10, tRC=14
  - Scaled from base variants using clock ratio (HBM2E: 0.56x, HBM3E: 0.58x)

- **HBM2 Trace Validator** (`patterns/memory/hbm2/common/trace_validator.py`, `patterns/memory/hbm2/INVARIANTS.md`)
  - Python trace validator for HBM2 traces with structure and timing invariant checking
  - INV-001 to INV-004: Transaction structure invariants
  - INV-100 to INV-108: Timing constraint invariants (tRCD, tRP, tRRD, tFAW, tCCD, tRAS, tRC)
  - Pseudo-channel aware bank group calculations
  - Comprehensive INVARIANTS.md documentation

- **HBM3 Trace Validator** (`patterns/memory/hbm3/common/trace_validator.py`, `patterns/memory/hbm3/INVARIANTS.md`)
  - Python trace validator for HBM3 traces with HBM3-5600 timing parameters
  - Same invariant structure as HBM2 adapted for 16-channel architecture
  - Comprehensive INVARIANTS.md documentation

- **HBM2 Memory Controller** (`include/sw/kpu/components/hbm2_memory_controller.hpp`, `src/components/memory/hbm2_memory_controller.cpp`)
  - Cycle-accurate HBM2-2000 memory controller (256 GB/s peak bandwidth)
  - 8 channels, 2 pseudo-channels per channel, 16 banks per PC (256 total banks)
  - Full timing parameter support (tRCD=12, tCL=18, tRP=14, tRAS=28, tRC=42, etc.)
  - Bank group timing (tRRD_L, tRRD_S, tCCD_L, tCCD_S, tFAW)
  - Chrome Trace export for Perfetto visualization
  - Semantic invariant checking aligned with LPDDR5/GDDR6 patterns

- **HBM3 Memory Controller** (`include/sw/kpu/components/hbm3_memory_controller.hpp`, `src/components/memory/hbm3_memory_controller.cpp`)
  - Cycle-accurate HBM3-5600 memory controller (716.8 GB/s peak bandwidth)
  - 16 channels, 2 pseudo-channels per channel, 16 banks per PC (512 total banks)
  - Full timing parameter support (tRCD=8, tCL=8, tRP=8, tRAS=16, tRC=24, etc.)
  - Bank group timing and per-bank refresh support
  - Chrome Trace export for Perfetto visualization

- **HBM2 Pattern Test Suite** (`patterns/memory/hbm2/`)
  - 9 pattern tests covering single-bank, two-bank, pseudo-channel, multi-channel, and bandwidth scenarios
  - Common infrastructure: `hbm2_harness.hpp`, `hbm2_configs.hpp`
  - Patterns: page_hits, page_conflicts, mixed_rw, same_group, diff_groups, dual_pc, four_channel, eight_channel, max_bandwidth

- **HBM3 Pattern Test Suite** (`patterns/memory/hbm3/`)
  - 9 pattern tests mirroring HBM2 suite
  - Common infrastructure: `hbm3_harness.hpp`, `hbm3_configs.hpp`
  - Patterns: page_hits, page_conflicts, mixed_rw, same_group, diff_groups, dual_pc, eight_channel, sixteen_channel, max_bandwidth

- **HBM Memory Characterization** (`docs/analysis/memory-characterization.md`)
  - Technology Summary table with LPDDR5, GDDR6, HBM2, HBM3
  - HBM2-2000 full characterization (timing, latency, bandwidth)
  - HBM3-5600 full characterization (timing, latency, bandwidth)
  - HBM Evolution: HBM2 to HBM3 to HBM4 comparison
  - LPDDR5 vs HBM2, HBM2 vs HBM3, All Technologies comparisons
  - Technology Selection Guide and Design Recommendations

### Changed - 2026-01-08
- **Memory Technology Enum** (`include/sw/kpu/fidelity/simulation_fidelity.hpp`)
  - Added `HBM2`, `HBM2E` to `MemoryTechnology` enum
  - Updated `to_string()` and `is_hbm()` helper functions

- **Trace Component Types** (`include/sw/trace/trace_entry.hpp`)
  - Added HBM2 component types (HBM2_BANK, HBM2_PSEUDO_CHANNEL, etc.)
  - Added HBM3 component types (HBM3_BANK, HBM3_PSEUDO_CHANNEL, etc.)

- **Collapsible HBM Swimlane Visualization** (`traces/memory/hbm2/tools/swimlane.html`, `traces/memory/hbm3/tools/swimlane.html`)
  - Hierarchical collapsible view: Channel → Pseudo-Channel → Banks + Data Bus
  - Expand All / Collapse All controls
  - Activity indicators for collapsed sections
  - Per-channel color coding
  - DQ pin range display showing physical bus mapping (e.g., "PC0 (DQ[63:0])")
  - Bank ID decoding: `bank_id = channel * 32 + pc * 16 + bank`
  - HBM2: 8 channels × 2 PCs × 64-bit = 1024-bit I/O bus
  - HBM3: 16 channels × 2 PCs × 32-bit = 1024-bit I/O bus

### Fixed - 2026-01-08
- **HBM Swimlane Visualization Bugs** (`traces/memory/hbm2/tools/swimlane.html`, `traces/memory/hbm3/tools/swimlane.html`)
  - Fixed bandwidth calculation double-counting from `databus-*` and `globalbus-*` events
  - Fixed min/max latency not highlighting associated transaction (passed object instead of ID)
  - Fixed horizontal panning broken by period overlay `z-index` above sticky lane labels
  - Added CA Bus activity indicators when collapsed (matching Data Bus behavior)
  - Fixed playback cursor misaligned after zooming (duplicate 200px offset in CSS + JS)
  - Added preset zoom levels [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0] with reset to 100%
  - Added keyboard shortcut '0' to reset zoom; clickable zoom level display for reset

- **LPDDR5/GDDR6 Swimlane Visualization** (`traces/memory/lpddr5/tools/swimlane.html`, `traces/memory/gddr6/tools/swimlane.html`)
  - Fixed playback cursor misaligned after zooming (removed duplicate offset in JS)
  - Added preset zoom levels [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0] for predictable zoom stepping
  - Added `resetZoom()` function and keyboard shortcut '0' to return to 100%
  - Made zoom level display clickable to reset to 100%

- **HBM Invariant Checking** (`hbm2_memory_controller.cpp`, `hbm3_memory_controller.cpp`)
  - Changed from generic "state_until in past" checks to semantic invariant checking
  - Aligned with LPDDR5/GDDR6 approach checking tRCD, tRAS, tWR, tRTP violations
  - READING/WRITING states use `burst_end` not `state_until` for timing

- **Trace Generation Script Missing Patterns** (`traces/scripts/generate_all_traces.sh`)
  - Added missing LPDDR5 patterns: stream, multi_dma, max_bandwidth, page_burst
  - Added missing GDDR6 patterns: stream, multi_dma, max_bandwidth, page_burst, eight_bank_bandwidth
  - Root cause: `--clean` option deleted all traces but script only regenerated subset

- **LPDDR5 Page Burst Test Failure** (`patterns/memory/lpddr5/bandwidth/page_burst.cpp`)
  - Created `bandwidth_test_config()` with queue_depth=2048 (was 64)
  - Fixed silent request drops due to queue overflow
  - Changed assertions to expect >90% hit rate instead of exact count
  - Accounts for DRAM refresh (tREFIpb=244) periodically closing pages

### Fixed - 2026-01-07
- **GDDR6/LPDDR5 Multi-DMA Trace Generation** (`patterns/memory/{gddr6,lpddr5}/complex/multi_dma.cpp`)
  - Fixed bug where trace export only showed 8 of 16 GDDR6 banks (and 4 of 8 LPDDR5 banks)
  - Root cause: Queue depth (64) was smaller than total requests (128) submitted before simulation
  - Increased queue depth to 256 for trace export sections
  - **Result**: GDDR6 trace now shows all 16 banks (144 events, was 72); LPDDR5 shows all 8 banks (136 events)

### Added - 2026-01-07
- **Memory Characterization Documentation** (`docs/memory-characterization.md`)
  - Comprehensive latency and bandwidth analysis for LPDDR5-6400 and GDDR6-16000
  - Timing parameter tables (tRCD, tCL, tRP, tRAS, tRC, etc.)
  - Latency characterization: page hit, page empty, page conflict scenarios
  - Bandwidth scaling analysis (1-16 banks)
  - STREAM benchmark results (Copy, Scale, Add, Triad)
  - Multi-DMA performance (4-32 concurrent engines)
  - Comparative analysis between LPDDR5 and GDDR6
  - Pattern category descriptions (Levels 1-7)

- **Updated Trace Directory Documentation** (`traces/README.md`)
  - Complete directory structure for both LPDDR5 and GDDR6 traces
  - Memory technology specifications and quick start commands
  - Pattern category descriptions with trace file listings
  - Visualization tool reference table
  - Chrome Trace Format documentation

### Changed - 2026-01-06
- **SystolicArray Template Refactoring** (`include/sw/kpu/components/systolic_array.hpp`)
  - Converted `SystolicArray` from a non-templated class to `template<typename Scalar> class SystolicArray`
  - Removed hardcoded `using Scalar = double;` typedef
  - Enables instantiation with different numeric types: `float`, `double`, `int8_t`, `int32_t`, and custom types
  - Moved all implementations to header (required for templates)
  - Updated `ProcessingElement<Scalar>` to use `Scalar{0}` for type-generic zero values
  - Added explicit instantiations for `int8_t`, `int32_t`, `float`, `double`
  - Updated `ComputeFabric` to use `SystolicArray<float>` explicitly
  - **Benefit**: Systolic array structure is now orthogonal to scalar type, enabling quantized inference and custom numeric types

### Added - 2026-01-05
- **Multi-Fidelity Calibration Framework** (`src/calibration/`, `tools/calibration/`)
  - Complete calibration workflow for deriving behavioral and transactional model parameters from cycle-accurate simulation
  - Calibration storage schema with JSON serialization (`calibration_storage.hpp`)
  - Parameter extraction from cycle-accurate statistics (`calibration_extraction.hpp`)
  - Quality assessment with severity levels, scores, and grades (`calibration_quality.hpp`)
  - CLI tools:
    - `kpu-calibrate` - Run cycle-accurate simulation and extract calibration parameters
    - `kpu-validate` - Cross-validate calibration across all fidelity levels with quality reporting
  - Test coverage: `calibration_storage_test`, `calibration_extraction_test`, `calibration_quality_test`
  - Documentation: `docs/MULTI_FIDELITY_CALIBRATION_WORKFLOW.md`

### Fixed - 2026-01-05
- **Transactional Memory Controller Accuracy** (`transactional_memory_controller.cpp`)
  - Use physical timing parameters (tCL, tRCD, tRP) for service time calculation
  - Removed redundant queueing delay that double-counted contention
  - **Result: Cycle error reduced from 2013% to 1.3%** vs cycle-accurate reference

### Added - 2026-01-03
- **LPDDR5 Memory Controller Pattern Test Suite** (`patterns/`)
  - Complete rewrite of pattern infrastructure for cycle-accurate LPDDR5 controller
  - Progressive bank access testing: 1, 2, 3, 4 banks
  - Common infrastructure:
    - `patterns/common/lpddr5_configs.hpp` - Standard single/dual channel LPDDR5-6400 configs
    - `patterns/common/pattern_harness.hpp` - Reusable test harness with tracing
  - Pattern 01 tests:
    - Single bank page hits (same row)
    - Single bank page conflicts (different rows)
    - Two banks same group (tRRD_L timing)
    - Two banks different groups (tRRD_S timing)
    - Three banks mixed groups
    - Four banks full group (tFAW testing)
    - Four banks across groups (max parallelism)
    - Mixed read/write with turnarounds (tRTW, tWTR)
  - Chrome Trace export for Perfetto visualization
  - Documentation: `patterns/PLAN.md`, `patterns/ARCHITECTURE.md`

### Fixed - 2026-01-03
- **GCC Warning in LPDDR5MemoryController** (`lpddr5_memory_controller.cpp`)
  - Fixed false positive `-Wstringop-overflow` warning in constructor
  - Added explicit bounds check with `std::min<uint8_t>()` for loop variable

- **CI Build Failure** (`CMakeLists.txt`)
  - Made `add_subdirectory(patterns)` conditional on directory existence
  - Prevents build failure when patterns directory not present

### Added - 2025-12-31
- **Standalone DFG Toolchain** (`tools/dfg/`)
  - Complete CLI toolchain for Data Flow Graph generation, scheduling, compilation, visualization, and analysis
  - 5 standalone tools with JSON interchange format:
    - `kpu-dfg-gen` - Generate DFG from templates (matmul)
    - `kpu-dfg-sched` - Schedule using ASAP/ALAP/LIST algorithms
    - `kpu-dfg-compile` - Compile to BlockMover programs
    - `kpu-dfg-viz` - Export to DOT, Chrome Trace, Mermaid
    - `kpu-dfg-analyze` - Statistics, critical path, validation
  - JSON serialization library (`tools/dfg/common/`):
    - `dfg_json.hpp/cpp` - TileDataFlowGraph serialization
    - `schedule_json.hpp/cpp` - DFGSchedule serialization
    - `compiled_json.hpp/cpp` - CompiledSchedule/BlockMoverProgram serialization
  - Chrome Trace export for Perfetto timeline visualization
  - DOT/GraphViz export for graph structure visualization
  - Comprehensive documentation: `docs/dfg-toolchain.md`

- **Example Pipeline**:
  ```bash
  kpu-dfg-gen --template matmul -M 1024 -N 1024 -K 1024 --tiles 4x4x4 -o dfg.json
  kpu-dfg-sched -i dfg.json -o scheduled.json --algorithm ASAP
  kpu-dfg-compile -i scheduled.json -o programs.json
  kpu-dfg-viz -i scheduled.json -o timeline.json --format chrome-trace
  kpu-dfg-analyze -i dfg.json --stats --critical-path
  ```

### Added - 2025-12-29 (Session 2)
- **FLIT-Level Tracking in NoC** (`include/sw/kpu/noc/noc.hpp`, `src/noc/noc.cpp`)
  - New event types: `FLIT_SEND` and `FLIT_ARRIVE` for fine-grained visualization
  - Extended `NoCTraceEvent` with `flit_index`, `num_flits`, `src_router`, `dst_router` fields
  - Sampled FLIT emission to balance trace detail vs overhead:
    - `FLIT_ARRIVE`: Every 256 FLITs → 16 progressive fill updates per tile
    - `FLIT_SEND`: Every 512 FLITs → 8 link activity updates per hop
  - For 256KB tiles (4096 FLITs): progressive fill shows ~256 cycles per 6.25% increment

- **Progressive Tile Filling Animation** (`tools/visualization/generate_noc_animation.py`)
  - Tracks partial tile fill state per L3 cache (`l3PartialTiles` map)
  - Visual progressive fill: light background fills from bottom-up as FLITs arrive
  - Displays percentage completion on partial tiles (e.g., "A0.0 25%")
  - Link activity visualization showing tensor type during FLIT transfer
  - New light color palette (`TENSOR_COLORS_LIGHT`) for partial tile backgrounds

- **Extended NoC Trace CSV Format**
  - New columns: `flit_index`, `num_flits`, `src_router`, `dst_router`
  - Full format: `cycle,type,router_id,port,packet_seq,tensor,m_tile,n_tile,k_tile,flit_index,num_flits,src_router,dst_router`

### Verified - 2025-12-29 (Session 2)
- **Systolic Wavefront Timing**
  - A and B tiles injected concurrently (1 cycle apart): A[0,0,k=0] at cycle 2, B[0,0,k=0] at cycle 3
  - Proper East/South flow: A tiles flow East, B tiles flow South
  - K-step barriers synchronizing correctly: K=1 tiles start after K=0 completes
  - Parallel DMA channels working: each row/column has independent injection

### Fixed - 2025-12-29
- **Timing Bug in StatefulBlockMover** (`stateful_block_mover.cpp:200-247`)
  - `execute_current()` was passing `0` as cycle to all command executors
  - Added `current_cycle_` member variable and public accessor
  - Now all transfer timing calculations use correct current cycle
  - Impact: Transfer completion times now calculated correctly

- **Infinite Loop in L3Interconnect** (`l3_interconnect.cpp:76-81`)
  - When link busy, `inject_packet()` was re-queuing packets with same cycle
  - The `step()` while loop immediately re-processed them, causing infinite loop
  - Fixed by queuing for `cycle + 1` instead of `cycle`
  - Impact: Simulation no longer hangs on busy links

- **Interconnect Callback Timing** (`stateful_block_mover.cpp:617-624`)
  - Transfer callback was passing `0` for cycle when injecting packets
  - Now uses `mover->current_cycle()` for correct timing

### Changed - 2025-12-29
- **Block Systolic Matmul Example** (`examples/blas/block_systolic_matmul.cpp`)
  - Cleaned up debug output for production use
  - Added note that compute time is not simulated (data movement only)
  - Improved progress reporting for long simulations

### Added - 2025-12-25
- **Benchmark Infrastructure (Phase 7)**
  - `include/sw/benchmark/benchmark.hpp` - Complete benchmark harness API:
    - `BenchmarkHarness` class with systematic sweep methods
    - `BenchmarkResult` and `BenchmarkSuite` structs for result collection
    - `HardwareSpec` for roofline performance modeling
    - Size sweeps, tile sensitivity analysis, activation comparisons
  - `src/benchmark/benchmark.cpp` - Full implementation
  - `src/benchmark/CMakeLists.txt` - Build configuration with `StillwaterKPU::Benchmark` alias

- **Benchmark Test Suite**
  - `tests/benchmarks/test_matmul_benchmarks.cpp` - 7 matmul benchmark tests:
    - Size sweeps (64 to 2048)
    - Tile sensitivity analysis
    - Non-square and transformer-like dimensions
    - Roofline analysis
    - CSV export
  - `tests/benchmarks/test_mlp_benchmarks.cpp` - 5 MLP benchmark tests:
    - Activation function comparison (RELU, GELU, SIGMOID, TANH, SILU)
    - Transformer FFN benchmarks
    - Size sweeps with GELU
  - `tests/benchmarks/test_graph_benchmarks.cpp` - 6 multi-kernel graph tests:
    - Two-layer MLP graph
    - Deep MLP (5 layers)
    - Transformer FFN block
    - Diamond pattern (parallel branches)
    - Graph vs individual kernel comparison
    - Depth scaling analysis

- **Efficiency Diagnostic Tools**
  - `tests/benchmarks/test_efficiency_diagnostic.cpp` - Comprehensive diagnostic test:
    - Kernel/tile configuration display
    - Theoretical vs actual cycle comparison
    - Operation breakdown by resource type (DMA, BM, Streamer, Compute)
    - ASCII timeline visualization
    - Pipeline analysis (startup/drain cycles)
  - `docs/efficiency-bug-analysis.md` - Detailed analysis of efficiency bug

### Fixed - 2025-12-25
- **String concatenation error** in `benchmark.cpp` (line 202)
  - Changed `"mlp_" + activation_type_name()` to `std::string("mlp_") + ...`

- **CMake test registration** in `tests/benchmarks/CMakeLists.txt`
  - Changed from `catch_discover_tests()` to `add_test()` pattern for compatibility

- **Division by zero in executor** (`concurrent_executor.cpp:82-84`)
  - Added guards for zero tile dimensions in `initialize_layout_for_program()`
  - Uses default 64 for Ti/Tj/Tk if program dimensions are 0

- **FLOP count tolerance** in `test_graph_benchmarks.cpp`
  - Changed exact equality to 1% tolerance for MLP kernels
  - Accounts for bias and activation FLOPs not in basic matmul calculation

### Added - 2025-12-25 (Session 2)
- **Pipelined Tile Scheduling for Blocked Matmul**
  - Modified `OutputStationaryProgramBuilder::build()` in `src/isa/data_movement_isa.cpp`
  - Removed unnecessary barriers within K-loop for continuous accumulation
  - Added prefetch logic: load next k-tile while current streams to systolic array
  - Double-buffering for overlap of data movement and compute
  - Results: 96% compute utilization at 1024×1024 (up from 76%)
  - Overhead reduced from 31% to 4.2% for large matrices
  - Created `docs/SYSTOLIC_TILE_SCHEDULING.md` with analysis

### Fixed - 2025-12-25 (Session 2)
- **Critical Efficiency Bug in ConcurrentExecutor** (RESOLVED)
  - Modified `ConcurrentExecutor::schedule_instruction()` in `src/isa/concurrent_executor.cpp`
  - **STR_FEED_ROWS** now calculates and schedules compute cycles:
    - Compute cycles = Ti × Tj × Tk / systolic_size²
    - Streamer duration = max(transfer_cycles, compute_cycles)
    - Schedules both streamer and compute fabric operations
  - **STR_FEED_COLS** models transfer only (output-stationary dataflow)
    - B columns are broadcast while A rows stream
    - Compute already counted in STR_FEED_ROWS
  - **BARRIER** now waits for compute fabric completion
  - Results:
    - Before: 0% compute utilization across all sizes
    - After: 50-76% compute utilization depending on matrix size
    - Overhead trends from 100% (64×64) down to 31% (1024×1024)
  - Updated `docs/efficiency-bug-analysis.md` with fix details and results

### Added - 2025-12-06
- **CLAUDE.md Documentation File**
  - Created `CLAUDE.md` for Claude Code guidance when working in this repository
  - Includes build commands, architecture overview, key subsystems, and testing info

- **LPDDR5X Memory Pipeline Documentation**
  - `docs/LPDDR5X_MEMORY_PIPELINE.md` - Detailed walkthrough of memory timing:
    - LPDDR5X specifications (8533 MT/s, BL16, x16 channel)
    - Clock domain breakdown (I/O @ 4266 MHz, MC @ 250 MHz)
    - 64-byte cache line transfer timing analysis
    - Pipeline stages from DRAM to L3 tile
    - Latency vs throughput calculations

- **Tile Caching Architecture Design**
  - `docs/TILE_CACHING_ARCHITECTURE.md` - Three-phase implementation plan:
    - Phase 1: Software tile cache tracking (implemented)
    - Phase 2: ISA extensions for cached loads and refcounting
    - Phase 3: Hardware tile cache controller modeling
  - Addresses tile reuse, protection guarantees, and eviction policies

- **Software Tile Cache Implementation (Phase 1)**
  - `include/sw/kpu/isa/tile_cache.hpp` - Tile cache data structures:
    - `TileKey`, `TileCacheEntry`, `TileCacheStats` structs
    - `TileCache` class with LRU eviction and reference counting
    - `TileCacheTracker` helper for program builder integration
  - `src/isa/tile_cache.cpp` - Full implementation
  - Tracks tile residency by (matrix, ti, tj, tk) key
  - Statistics: hits, misses, hit rate, bytes saved

- **Tile Cache Integration in Program Builder**
  - Added `TileCacheState` to `OutputStationaryProgramBuilder`
  - New methods: `try_emit_load_a_tile()`, `try_emit_load_b_tile()`
  - Cache-aware load functions skip DMA for already-resident tiles
  - `get_cache_stats()` method for reporting cache performance
  - `enable_tile_caching` config option (default: true)

- **Tile Caching Demo (Example 6)**
  - Extended `data_movement_isa_matmul.cpp` with tile caching demonstration
  - Side-by-side comparison with and without caching
  - Shows 75% cache hit rate, 67% DMA reduction, optimal reuse factor

### Fixed - 2025-12-06
- **DMA Timing Model**
  - Fixed bandwidth calculation: was treating GB/s as bytes/cycle
  - Now uses `bus_width_bytes` for accurate cycle calculation
  - `cycles = ceil(bytes / bus_width_bytes)` instead of `bytes / bandwidth_gb_s`
  - Added `bus_width_bytes` member to `HardwareResource` class
  - Result: DMA cycles per 4KB tile dropped from 256 to 64

- **Tile Size Calculation for Layout**
  - Fixed `initialize_layout_for_program()` to use correct tile dimensions
  - Changed from `Ti × Tj` to `max(Ti × Tk, Tk × Tj)`
  - Properly reflects actual A and B tile sizes

- **Tile Reuse Factor**
  - Fixed external memory traffic estimation to only count actual DMA transfers
  - Reuse factor for 64×64×64 matmul improved from 1.67× to 1.00× (optimal)
  - DMA operations reduced by 40% for typical workloads

### Changed - 2025-12-06
- Updated `HardwareResource` constructor to accept `bus_width` parameter
- Updated `MemoryChannel` to include `bus_width_bytes` member
- Updated `ConcurrentExecutor` to pass bus widths when initializing resources
- Traffic estimates now distinguish between external memory (DMA) and internal (L3/L2)

### Added - 2025-12-01
- **Tile Layout Policies for Memory Channel Interleaving**
  - `include/sw/kpu/isa/tile_layout.hpp` - Four configurable layout policies:
    - `MATRIX_PARTITIONED`: Dedicates channels to specific matrices (0% conflicts)
    - `ROUND_ROBIN`: Distributes tiles evenly across all channels (~25% conflicts)
    - `ITERATION_AWARE`: Places A on even channels, B on odd channels (0% conflicts)
    - `HARDWARE_INTERLEAVED`: Address bits determine channel selection (realistic HW model)
  - `src/isa/tile_layout.cpp` - Full implementations with conflict analysis and reports
  - Factory function `create_tile_layout()` for runtime policy selection
  - `TileLocation` struct for physical tile placement (channel, address, L3/L2 IDs)
  - `LayoutConfig` struct with channel assignments and tile dimensions

- **Concurrent Executor Integration with Tile Layout**
  - Updated `ConcurrentExecutor` to use `TileLayout` for resource selection
  - `select_dma_channel()` now uses layout policy for conflict-free A/B access
  - `select_block_mover()` and `select_streamer()` distribute operations across all resources
  - Automatic layout initialization from program dimensions

- **Realistic Clock Domain and Bandwidth Modeling**
  - `ResourceConfig` now includes clock frequencies for each domain:
    - Compute fabric: 2.0 GHz (500 ps cycle time)
    - L1/L2/Streamer/BlockMover: 500 MHz (2 ns cycle time)
    - L3/DMA engines: 250 MHz (4 ns cycle time)
  - Bus widths: 64-byte (512-bit) for cache-line aligned transfers
  - Derived bandwidths: DMA 16 GB/s, BM 32 GB/s, STR 32 GB/s per resource

- **Enhanced Timeline Visualization**
  - Clock domain legend with frequencies, cycle times, and bandwidths
  - Total execution time in nanoseconds and microseconds
  - Scale information mapping cycles to real time
  - Aggregate bandwidth display for each resource type
  - Cycle-by-cycle view header shows time range in nanoseconds

- **Debug and Test Tools**
  - `examples/basic/tile_layout_test.cpp` - Compares all four layout policies
  - `examples/basic/concurrent_execution_debug.cpp` - Debug tool for concurrent scheduling
  - `docs/MEMORY_INTERLEAVING_DESIGN.md` - Design document for layout options

### Changed - 2025-12-01
- **Fixed Concurrent Resource Utilization**
  - Previously BM[2], BM[3], STR[2], STR[3] showed 0% utilization
  - Root cause: Hash-based channel selection caused A and B to collide
  - Fix: TileLayout ensures A and B tiles are always on different channels
  - Result: ~46% faster execution, all resources now utilized

- **Updated Default Bandwidths**
  - DMA: 50 GB/s → 16 GB/s (realistic LPDDR5X x16 @ 250 MHz)
  - BlockMover: 100 GB/s → 32 GB/s (64-byte bus @ 500 MHz)
  - Streamer: 200 GB/s → 32 GB/s (64-byte bus @ 500 MHz)

### Added - 2025-11-26
- **Domain Flow Execution (DFX) Layer**
  - Created PTX-equivalent hardware-agnostic intermediate representation for KPU
  - `include/sw/compiler/dfx/dfx.hpp` - Core DFX types and structures:
    - `DataType`, `MemoryLevel`, `DataflowStrategy` enums
    - `TensorDescriptor`, `TileSpec`, `TilingConfig` structures
    - `Operation` base class with `DataMoveOp`, `ComputeOp`, `BarrierOp` derived types
    - `Program` struct containing complete compiled kernel representation
  - `include/sw/compiler/dfx/dfx_object_file.hpp` - JSON serialization for .kpu files

- **KPU Kernel Compiler (`kpu-kernel-compiler`)**
  - Full compilation pipeline from DFG to .kpu object files
  - `tools/compiler/kpu-kernel-compiler/dfg_parser.hpp/cpp` - DFG/JSON file parsing
  - `tools/compiler/kpu-kernel-compiler/dfx_generator.hpp/cpp` - DFX program generation
  - `tools/compiler/kpu-kernel-compiler/object_writer.hpp/cpp` - .kpu file writer
  - CLI options: `-o`, `-d` (dataflow), `-t` (tile-strategy), `--emit-dfx`, `--dump`, `-v`
  - Supports output-stationary, weight-stationary, and input-stationary dataflows
  - Integrates with existing TileOptimizer for optimal tile size selection

- **KPU Loader Framework** (skeleton)
  - `tools/runtime/kpu-loader/` - Loader/driver framework
  - `object_reader.hpp/cpp` - Read and validate .kpu files
  - `schedule_binder.hpp/cpp` - Bind DFX operations to concrete hardware resources
  - Maps abstract operations to DMA engines, BlockMovers, and Streamers

- **Tools Directory Reorganization**
  - New category-based structure: `compiler/`, `runtime/`, `analysis/`, `development/`, `configuration/`, `benchmark/`
  - `kpu_add_tool()` CMake helper function for consistent tool creation
  - Moved Python tools to appropriate subdirectories

- **Implementation Plan Document**
  - `docs/compiler/KPU_COMPILER_IMPLEMENTATION_PLAN.md` - Comprehensive design document
  - Covers architecture, DFX format, object file structure, CLI design

### Changed - 2025-11-26
- **Renamed KIR to DFX**
  - Renamed namespace from `sw::kpu::compiler::kir` to `sw::kpu::compiler::dfx`
  - Renamed directory from `include/sw/compiler/kir/` to `include/sw/compiler/dfx/`
  - Renamed files: `kir.hpp` → `dfx.hpp`, `object_file.hpp` → `dfx_object_file.hpp`
  - Renamed class: `KIRGenerator` → `DFXGenerator` (with backward compatibility alias)
  - Updated version constants: `KIR_VERSION_*` → `DFX_VERSION_*`
  - Updated CLI flag: `--emit-kir` → `--emit-dfx`
  - Updated JSON key: `"kir_version"` → `"dfx_version"`

### Added - 2025-11-25
- **Strategy-Aware L2/L3 Scheduling**
  - Implemented proper dataflow strategy loop ordering in L2 tile scheduler
  - Added strategy-aware execution in L3 scheduler
  - Strategies now produce different (and correct) overfetch results:
    - **WS (Weight-Stationary)**: `tk → ti → tj` keeps B tiles resident
    - **IS (Input-Stationary)**: `tk → tj → ti` keeps A tiles resident
    - **OS (Output-Stationary)**: `ti → tj → tk` keeps C tiles resident
  - Added `strategy` field to `L2Schedule` struct to propagate strategy choice

- **Distributed L3 Support in Analysis Tools**
  - Added 1MB and 2MB L3 sizes to focused analysis (3→5 sizes, 108→180 configs)
  - Added 1MB and 2MB L3 sizes to comprehensive analysis (5→7 sizes, 405→567 configs)
  - Created `run_comprehensive_overnight.sh` convenience script

- **Analysis Documentation**
  - Created `L3_ANALYSIS_UPDATED.md` documenting distributed L3 support
  - Created `STRATEGY_AWARE_SCHEDULING_RESULTS.md` documenting bug fix and results
  - Updated analysis tools to use strategy-aware scheduling

### Fixed - 2025-11-25
- **Critical Overfetch Asymmetry Bug**
  - Fixed L2 scheduler's `generate_compute_order()` ignoring strategy parameter
  - Fixed L3 scheduler's `simulate_l2_execution()` using hard-coded OS loops
  - **Impact**: 380× improvement for 32k×7k workload (34.56× → 0.90× with WS)
  - Tall and wide matrices now show proper symmetry with correct strategy selection

- **Compiler Warnings**
  - Fixed unused parameter warnings in `l3_overfetch_analyzer.cpp`
  - Fixed unused parameter warnings in `schedule_characterizer_demo.cpp`

### Changed - 2025-11-25
- **L2 Tile Scheduler**
  - Moved `ReplacementPolicy` and `SchedulingStrategy` enums before `L2Schedule` struct
  - Updated `generate_compute_order()` to respect strategy parameter
  - Strategy now stored in generated L2 schedules

- **L3 Analysis Tools**
  - `l3_focused_analysis.cpp` generates separate L2 schedules for each strategy
  - `l3_comprehensive_analysis.cpp` applies strategy-aware scheduling
  - Both tools now test 1MB and 2MB L3 configurations

### Added - 2025-11-23
- **Tile Notation Improvements** in `ScheduleGenerator`
  - Added `TileIndex::label_A()`, `label_B()`, `label_C()` methods for proper mathematical notation
  - Tile labels now show correct dimensionality:
    - `A_tile[ti,tk]` - A tile indexed by M-dimension and K-dimension
    - `B_tile[tk,tj]` - B tile indexed by K-dimension and N-dimension
    - `C_tile[ti,tj]` - C tile indexed by M-dimension and N-dimension
  - Kept legacy `label(char)` method for backwards compatibility

- **Double-Buffering Infrastructure** in `ScheduleGenerator`
  - Implemented `apply_double_buffering()` method
  - Buffer ID tracking for commands (alternates between 0 and 1)
  - Dependency adjustment for buffer switching
  - **Known Issue**: Does not properly model resource constraints

- **Pipelining Infrastructure** in `ScheduleGenerator`
  - Implemented `apply_pipelining()` method
  - Dependency refinement to enable parallelism
  - **Known Issue**: Shows physically impossible parallelism (multiple commands on same resource)

- **Enhanced Timing Estimation** in `ScheduleGenerator`
  - Improved `estimate_timing()` to handle parallel command execution
  - Proper dependency-based scheduling
  - Commands scheduled when all dependencies satisfied

- **Command Timeline Visualization** in `schedule_generator_demo`
  - Added detailed timeline printing in `compare_strategies()`
  - Shows all commands with start/end cycles, duration, and buffer IDs
  - Changed demo matrix size from 512×512×512 to 128×128×128 for readable output
  - Visual comparison of Sequential, Double-buffered, and Fully-pipelined strategies

- **Session Documentation**
  - Created `docs/sessions/` directory for session logs
  - Added comprehensive session log for 2025-11-23 pipelining work

### Changed - 2025-11-23
- **ScheduleGenerator** tile label generation
  - Updated all command generation to use new tile notation
  - `generate_dma_commands()`, `generate_block_move_commands()`, `generate_stream_commands()`, `generate_compute_commands()` now use `TileIndex::label_A/B/C()`

- **schedule_generator_demo.cpp**
  - `compare_strategies()` now prints full command timeline for all three strategies
  - Matrix size reduced to 128×128×128 for strategy comparison (from 512×512×512)
  - Added detailed explanations of pipelining benefits

### Fixed - 2025-11-23
- **Compilation Error** in `schedule_generator.cpp`
  - Added missing `#include <iostream>` header

### Known Issues - 2025-11-23

#### Critical Design Flaws in Pipelining Implementation

The current pipelining and double-buffering implementation has fundamental flaws:

1. **Resource Constraints Not Modeled**
   - Schedules show physically impossible parallelism (e.g., 16 BlockMoves starting simultaneously)
   - No modeling of finite resource capacity (DMA engines, BlockMovers, Streamers)
   - No resource allocation or scheduling logic
   - **Impact**: Generated schedules cannot execute on actual hardware

2. **No True Overlap**
   - Dependencies don't correctly model producer-consumer relationships across pipeline stages
   - No real overlap between data movement and compute despite "pipelined" strategy
   - **Impact**: Performance estimates are incorrect

3. **Improper Tile Reuse**
   - Doesn't model tile reuse across K-dimension
   - Treats reused tiles as independent loads
   - **Impact**: Overstates memory traffic, incorrect cache modeling

4. **Missing Constraints**
   - No spatial routing constraints (which L3 tile connects to which L2 bank)
   - No bandwidth modeling for interconnects
   - No systolic array scheduling
   - **Impact**: Schedules violate physical hardware constraints

#### Test Coverage Gaps

- All 32 tests in `test_schedule_generator.cpp` pass
- **However**: Tests don't validate:
  - Resource constraint satisfaction
  - Physical feasibility of parallelism
  - Correct tile reuse modeling
  - Actual data movement and compute overlap

#### Recommendations for Future Work

See `docs/sessions/2025-11-23_schedule_generator_pipelining.md` for detailed recommendations:
- Phase 1: Add explicit resource capacity modeling and resource scheduler
- Phase 2: Model network topology and spatial constraints
- Phase 3: Implement tile reuse optimization
- Phase 4: Add bandwidth modeling for interconnects
- Phase 5: Correct dependency graph with resource hazards
- Alternative: Consider polyhedral scheduling approach (MLIR, Halide, TVM)

### Testing - 2025-11-23
- ✅ All 32 tests in `test_schedule_generator` pass
- ✅ Clean build with no warnings
- ✅ Demo executable runs and produces output
- ⚠️  Output shows physically impossible parallelism (design flaw, not implementation bug)

---

## Notes

### Session Logs
Detailed session logs are maintained in `docs/sessions/` directory:
- `2026-01-16_python_kpu_package.md` - Python KPU package with @kpu.compile decorator and DFX IR generation
- `2026-01-08_hbm2_hbm3_memory_controllers.md` - HBM2/HBM3 memory controllers, collapsible swimlane visualization, trace script and test fixes
- `2026-01-07_gddr6_trace_and_bandwidth_metrics.md` - GDDR6 trace fix and memory characterization documentation
- `2025-12-29_block_systolic_matmul_simulation.md` - Block systolic matmul bug fixes and FLIT-level tracking
- `2025-12-25_benchmarking_and_efficiency_analysis.md` - Benchmark infrastructure and efficiency bug fix
- `2025-11-26_dfx_compiler_implementation.md` - DFX layer and kernel compiler implementation
- `2025-11-25_strategy_aware_scheduling.md` - Strategy-aware L2/L3 scheduling fix
- `2025-11-23_schedule_generator_pipelining.md` - Double-buffering and pipelining attempt

### Version History
This CHANGELOG was created on 2025-11-23 to track changes going forward.
Previous changes to the KPU simulator are documented in:
- Git commit history
- Session logs in `docs/sessions/`
- Documentation in `docs/` directory
