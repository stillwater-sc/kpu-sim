# The Station View: Values at Rest, Tiles in Motion, and What Caused What

**Date:** 2026-12-27
**Status:** Implemented (steps 1–9, 2026-12-30). §7 decisions 1–3 decided by the user 2026-12-27, 6 on 2026-12-28, and 4 and 5 on 2026-12-30, as recommended
**Issue:** #1023 (v0.11.0)
**Builds on:**
- `debug-server-hierarchy-views.md`: the Machine view, its windows and the flow lens. Its "not yet" items are the
  cause edges (step 6) and the occupancy against capacity (step 5). This plan does both.
- `shared-tile-flow-record.md`: `.dflow`, whose CREDIT and TOKEN semantics (§216–219, §547–552) were planned and
  never written by L-CA.
- `aflow-format.md`: the PE-array record. Its `fires` stream holds each command's gates; its `slots` stream holds
  each L2 slot's operations.
- `the-movement-ladder.md` and `verifying-the-movement-ladder.md`: the programs this is tested on.

## 1. Problem Statement

The debug server's views answer "how busy was it" and "what was this transaction". They do not yet answer the
questions a person asks while validating a transaction test, or while learning the machine:

1. **Where is the tile, and what is in it?** At a time t: which stations hold which tiles, how full each station
   is against its capacity, and the values of the tile at a station.
2. **What caused this, and what did it cause?** A BlockMover's push into L2 enables a Streamer command. The command
   starts a wavefront, and the wavefront ends in result rows. The rows fill a result tile, and the tile drains to L3
   and is stored to DRAM. Each link in that chain is a dependency, but no record states it. A schedule works when
   every result tile's chain is complete. Today a person checks that by hand, transaction by transaction.
3. **How does the array respond?** The PE-array view animates the array, but it is a separate page, and it is not
   joined to the tile flows that start a wavefront or to the result flows a wavefront starts.
4. **What does the machine do, as the program says it?** There is no view that plays a run on its own clock with the
   `.dcsp` line of each action shown. Such a view is the one to show new engineers and other people.

### What exists, from the inventory (2026-12-27)

| Need | What exists | The gap |
|---|---|---|
| Stations | `structure.json` has a block per component and per link (`machine_structure.hpp:44–91`); its schema allows `resources` (slot_pool, queue, stream_buffer, result_buffer) | no writer emits `resources`, so no slot, FIFO or stream buffer is a station, and no capacity is stated |
| Occupancy | `xue/` counts a resource's occupancy per bin | a count, naming no tiles |
| Values | `lb.dflow/` snapshots each tile at each step (the layer, node and slot it is in), and every final tile in DRAM (`distributed_record.hpp:111–190`) | not joined to L-CA's time or stations; L1 stations have no snapshots |
| Values in L1 and the array | `aflow/`'s `words`, `pes`, `rwords` | one node, the PE-array page only |
| Transactions | `dflow/` v7: DMA, MESH, BLOCK_MOVE, STREAM, VECTOR, COMBINE, DRAIN, each with its step, tile, lane and ps (`machine_dflow.hpp:101–273`) | `parent` is never set; a STREAM names only its A tile (`machine_transactions.hpp:109`) |
| Causes | L-CA knows them while it runs: the BlockMover pops a credit (`block_mover.hpp:177–190`), the Streamer records the clock each gate held (`AflowFire`, `array_observer.hpp:101–108`), the L2 records each slot operation with its tile (`l2.hpp:166–180`) | none reaches `dflow/`; the gates and slot operations reach `aflow/` only, for one node |
| Playback | the PE-array view (play, clock slider), the domain-flow debugger (play by step, the `.dcsp` text with the current line, station boxes with residency and values), the tile-flow viewer (L-T1) | the domain-flow debugger is the nearest, but it is step-indexed, not timed, and has no machine resources |

## 2. Architecture

```
  kpu-run --run-dir (L-B, then L-CA)
      │
      ├── structure.json  ──── + stations: every slot, buffer, FIFO and crossing, with its capacity   (step 2)
      ├── dflow/ (v8)     ──── + causes.bin: each event's causes (data, credit, order), exact, from L-CA (step 3)
      │                       + a STREAM's every operand tile
      ├── lb.dflow/       ──── values per tile per step (unchanged)
      ├── aflow/          ──── the array, per clock, for the nodes asked (unchanged)
      └── xue/            ──── counts (unchanged)
                │
                ▼
  kpu_debug_server.py  (MachineRun, machine.py)
      ├── windows today: tree, xue, states, events, flow, totals, compare
      └── + stations?t=      the tiles each station holds at t, and its fill against capacity       (step 4)
          + value?event=&station=   the tile's values there: L-B's snapshot, joined to L-CA's time and place
          + chain?event=     the causes and effects of an event, to any depth, forward and backward     (step 5)
          + chains           every result tile's chain, and the ones that are not complete (the check)
                │
                ▼
  /view/stations/   the Station view                                                               (steps 6–8)
      ┌────────────────────────────────────────────────────────────────────────────────────────┐
      │ .dcsp text, current line lit │  DRAM ─► L3 slots ─► L2 slots ─► L1 lanes ─► [array] ─►   │
      │                              │   ▲                                            Combiner  │
      │                              │   └──── DMA store ◄── L3 slots ◄── drain ◄── L2 slots ◄─┘ │
      │                              │  per node; the mesh as a grid of nodes; fill bars         │
      ├──────────────────────────────┴────────────────────────────────────────────────────────┤
      │ ◄◄  ►  ►►  step: action │ clock     t ═══════●══════════════════  speed     zoom: mesh ▸ node ▸ array │
      ├────────────────────────────────────────────────────────────────────────────────────────┤
      │ the selected station or tile: what it holds, its values, its chain (causes ◄ ● ► effects)  │
      └────────────────────────────────────────────────────────────────────────────────────────┘
            zoom into [array] ──► the PE-array view, embedded, at the same clock and command
```

**One model, several drawings.** The Station view draws the server's windows. It does not compute occupancy or
causes itself. The Machine view's flow lens draws the same `chain` window, so the two cannot disagree.

## 3. Design

### 3.1 Stations

A station is a place a value is held. Each is a `resources` entry in `structure.json`, under the component block
that owns it, with its capacity:

| Station | Owner block | Capacity | Holds |
|---|---|---|---|
| DRAM | the DRAM channel | the tensor's tiles | tiles |
| L3 slot | an L3 tile | 1 tile, `slot_bytes` | a tile |
| L2 slot | a compute tile's L2 | 1 tile, `rows_per_slot` rows | a tile, filling row by row |
| L1 stream buffer | the Streamer | a lane's depth | a vector |
| PE registers | the PE array | R x C | the wavefront (drawn by the PE-array view) |
| Combiner phase FIFO | the Combiner | `fifo_depth` a column | result words |
| East receiver | the Combiner | its rows | result rows |
| A crossing (link) | the link block | its credits | beats or rows in flight |

```cpp
// WRONG: a component with no stations. "The L2 holds 3 tiles" does not say against what capacity, or which slot.
{ "id": "dmm1x1/cf[0]/l2", "kind": "l2" }

// CORRECT (as built in step 2): the component's stations, in the record's resource vocabulary, with their
// capacities. A pool states its slots and each slot's capacity; slot n of a pool is station `<block>/slots[n]`, so
// the view names each slot without the record listing them one by one.
{ "id": "dmm1x1/cf[0]/l2", "kind": "l2", "resources": [
    { "id": "slots", "kind": "slot_pool", "slots": 8, "rows_per_slot": 256, "row_bytes": 64,
      "banks": 4, "read_ports": 2, "write_ports": 1 } ] }
```

**As built (step 2):**

| Block | Resource id | Kind | Its capacity |
|---|---|---|---|
| a DRAM channel | `dram`, `requests` | memory, queue | its banks; the controller's queue depth |
| an L3 tile | `slots` | slot_pool | slots, slot_bytes, banks |
| an L2 | `slots` | slot_pool | slots, rows_per_slot, row_bytes, banks, read and write ports |
| the Streamer | `a_lanes`, `b_lanes` | stream_buffer | count (lanes), depth (a lane's elements) |
| the PE array | `pes` | pe_grid | rows, cols, operand_bits |
| the Combiner | `north`, and `east` when the array's east edge feeds it | result_buffer | count (phase FIFOs: 2 a column; east rows), depth |
| every link | `credits` | queue | depth: the link's capacity, the credits its sender holds |

A component states its own (`Component::stations()`), and `machine_structure` attaches them to its block, so a new
component's stations need no change to the writer.

**Occupancy is derived from the events, not recorded twice.** A tile enters a station when the event that writes it
ends (a BLOCK_MOVE into an L2 slot). It leaves when its release completes (the slot's last reader is done). The
server computes this from `dflow/` and the slot operations, so `xue/`'s count and the Station view's tiles must
agree: a check (§5).

### 3.2 Causes: recorded at L-CA, exactly

**Decision 1 (§7, decided 2026-12-27): record the causes, rather than derive them in the viewer.** L-CA knows each cause at the clock it
happens. A viewer would have to guess from tile identity and order, and the guess is wrong exactly when the schedule
is wrong, which is what the view exists to show.

`.dflow` version 8 adds `causes.bin`. Each row is one edge from an event to an event that waited for it:

```cpp
struct Cause {
    std::uint64_t from;     // the event that enabled
    std::uint64_t to;       // the event that waited
    std::uint8_t  kind;     // Data (a tile arrived), Credit (a slot or buffer was released), Order (the program's
                            // order on one engine, or the Streamer's interval and drain rule)
    std::uint8_t  gate;     // which of the waiting event's gates: a, b, init, halo, slot, drain, buffer, credit,
                            // data, lane (a pass's held L1 lanes, step 5)
    std::uint8_t  last;     // 1: this gate opened last, so it set the event's start
    Picoseconds   at;       // when the gate opened
};
```

Where each edge comes from:

| Waiting event | Gate | Enabled by | Source in L-CA |
|---|---|---|---|
| BLOCK_MOVE into L2 | credit | the release of the slot it fills (a STREAM's last read, or a DRAIN) | the BlockMover's credit pop (`block_mover.hpp:177–190`) and the L2's `on_slot` |
| BLOCK_MOVE into L2 | data | the tile's arrival in L3 (a DMA or a MESH hop) | the BlockMover's Span: tile and started |
| STREAM | a, b, init, halo | the BLOCK_MOVE that made each operand ready in L2 | `AflowFire`'s gates, for every node (today only aflow's) |
| STREAM | slot, drain, interval | the previous command's result tile and the drain rule | `AflowFire` |
| STREAM (a pass) | lane, once a lane | the STREAM into L1 whose vector the lane holds, as its last read landed | the Streamer's program (which stream holds each lane) and its Record (`completed`) |
| COMBINE | data | the STREAM whose results it wrote | the Combiner's Record (command) |
| DRAIN (writeback) | data, credit | the COMBINE that made the tile whole, and the L3 slot's credit | the BlockMover's Span |
| MESH, DMA store | data, credit | the DRAIN or the hop before it, and the receiving slot's credit | SendMover and ReceivePort Spans, DmaEngine Span |

```cpp
// WRONG: infer a STREAM's cause as "the latest BLOCK_MOVE of the same tile before it". With tile reuse, double
// buffering or a late fill, the latest move is not always the one the command read, and a missing fill looks valid.

// CORRECT: the Streamer records which gate held and which event opened it, while it runs.
fire.a_opened_by = l2.ready_event(slot_a, tile_a);   // the BLOCK_MOVE whose last row made tile_a READY in slot_a
```

**A STREAM names every operand.** Today a STREAM event has only its A tile. Version 8 records A, B, the init and the
halo, each as a Data cause. A view must be able to follow either operand back to DRAM.

**Credits go up, data goes down.** A Data edge follows the tile downstream. A Credit edge points from the consumer
that released the buffer to the producer that waited for it. The view draws them in different colours, and never
calls either a request.

### 3.3 Values at a station

A tile's values do not depend on the level (ADR 0002), so the values come from L-B's `lb.dflow` snapshots. L-CA
supplies the time and the place:

- the L-CA event that put the tile at a station joins to its step (`action`, as today);
- L-B's snapshot for that step, layer, node and slot holds the values;
- `value?event=&station=` returns them in the program's format (the reader is `dflow_mesh.cpp`'s, already used by the
  domain-flow debugger).

For L1, the array and the Combiner, which L-B does not snapshot, the values come from `aflow/` (`words`, `pes`,
`rwords`), for the nodes the run recorded. A station without values says so, and names the flag that would record
them (`--aflow node=…`). It never shows a blank.

### 3.4 The chain and its check

`chain?event=&dir=back|fwd|both&depth=` walks `causes.bin`. A result tile's **complete chain**:

- **Backward:** every operand tile reaches DRAM, or an input the program declares. Since #1057 that includes a
  tile the program preloads into L3 (`preload A[0,0] to l3[1]:0 reads 1;`): the chain starts at a read of it, when the
  record's manifest lists it (`preloads`) and its L3 residency was written by no event and arrived at 0.
- **Forward:** every result tile reaches L3, and DRAM if the program stores it.
- **No gate held for something other than its cause:** if an event's last gate is Order or Credit, it waited on the
  machine, not on its data. That is a bubble, and it is reported with its cost in clocks.

`tools/trace/chain_check.py <run>` reports each incomplete chain and each bubble. It runs in ctest on the movement
ladder and the 1x1, 2x2 and 4x4 int8 matmuls. This is the check that "the system-level schedule works".

### 3.5 The Station view

A new page, `/view/stations/`, registered in `core.py`'s `VIEWERS`, plain JS on canvas like the other views:

- **Layout:** a node as the hierarchy laid out left to right (DRAM, L3, L2, L1, array, Combiner), with the return
  path below it. The mesh is a grid of nodes. This is a schematic, not the floorplan.
- **At time t:** each station drawn with its fill against its capacity, and its tiles named. A tile moving between
  stations is drawn on its crossing for the duration of its event.
- **Click a station:** what it holds, the values (§3.3), and its occupancy over the run.
- **Click a tile or an event:** its chain (§3.4), with causes to the left and effects to the right. The rest of the
  machine dims, as in the Machine view's lens.
- **Links:** to the Machine view (`?run=&event=`), to the domain-flow debugger (the step), and into the array.

### 3.6 The array, joined

The PE-array view already plays `aflow/` by clock and takes `?command=`. The Station view embeds it for the node in
view, at the same clock:

- the STREAM that starts a wavefront opens the array at its command's fire clock;
- the wavefront's result rows (`results`, `rwords`) light the Combiner's FIFOs and the COMBINE they start;
- the result tile's chain continues in the Station view.

No second array model. The view embeds the existing page and shares its data module (`array_data.js`).

### 3.7 Playback from the `.dcsp`

- **The clock is L-CA's,** in ps, with the actions of the `.dcsp` as its marks (each event's step's `line`).
- **Play, pause and speed.** Step by action jumps to the next event's start, and by clock to the next edge of the
  domain in view (kpu, l2).
- **Zoom:** the mesh, then a node, then its array.
- The current `.dcsp` line is lit, as in the domain-flow debugger. Both views share one module for the program
  pane, so the two do not drift apart.
- **A URL holds the state** (`?run=&t=&zoom=&sel=`), so a demo can be linked to the moment it shows.

## 4. Implementation Steps

Each step is one PR, with its record's checker and its view's tests in the same PR. The views stay in lock step
with their records.

1. **This plan** (docs only).
2. **Stations in the structure record.**
   - `machine_structure.hpp` emits `resources` for each L3 slot, L2 slot, stream buffer, phase FIFO, east receiver
     and link credit, with its capacity.
   - `structure.schema.json`'s checks cover them.
   - The capacities are what `debug-server-hierarchy-views.md` step 5's occupancy-against-capacity plot was missing;
     the plot itself comes with step 4's windows.
   - **Built** (#1023's step 2 PR): one resource per pool, not per slot (above); the DRAM channel's banks and
     request queue too; `structure_check.py`'s S5 checks the ids and the new capacities.
3. **Causes in `.dflow` v8**, in three PRs:
   - **3a, the components record them** (built; `include/sw/kpu/cycle/cause.hpp`). Each token that opens a gate
     carries the item that produced it (an `EventRef`: a unit on the node, and its own count of its items). The L2
     keeps each slot's writer and its latest consumer done. Its tile-ready token and the rows a read returns carry the
     writer, and a Release's credit carries the consumer done last. The Streamer records every command's gates as it
     fires, observed or not (decision 3), with the writer of each operand and the consumer that freed its result slot
     (`Streamer::Record::causes`). Each BlockMover item records its order, credit and data gates
     (`BlockMover::Span::causes`). The Combiner's rows name their command. `test_cycle_causes` checks every cause
     against the item it names, on gemm and add on 1x1 and 2x2 and on the ladder's L1-station rungs.
   - **3b, the record** (built). `causes.bin` (§3.2), with a STREAM's every operand tile as a Data cause.
     - `machine_dflow.hpp` joins each `EventRef` to the event of the same node and identity, and writes the edges. A
       RESULT's Data cause is its STREAM, by its command. A gate is `last` when it opened in the clock its event
       started.
     - `dflow_mesh.hpp/.cpp` write v8 and read v7 and v8. The manifest's `causes` says whether the level records
       them: L-CA does; L-B and L-T1 write an empty table, and say so. Every reader of v7 takes v8: the debug server,
       the occupancy and domain-flow pages, `dflow_check.py` and `check_report.py`.
     - `dflow_mesh_check.py`'s C1: the lists verbatim; every cause names two events; its kind's gates only; a gate
       once per event; `from` starts no later than `at`, and `at` is no later than `to` ends; a `last` gate's `at`
       is the event's start; and every STREAM or VECTOR that reads L2 names the writer of its A operand. (A command's
       other operands are checked against the program in `test_cycle_causes`: the record does not say how many a
       command has.)
   - **3c, the rest of the chain** (built). The mesh node's L3 (`MeshSlots`), the DMA engines and ports, and the
     mesh's send movers, receive ports and mover ports carry causes too. Then a result tile's chain reaches DRAM.
     - **What they record:** a Move's data gate (its L3 slot READY: the DMA Load, MESH hop or Writeback that filled
       it), a Writeback's L3 credit, a send's order, data and credit, a DMA Load's credit and a DMA Store's data.
     - **The tokens:** each mesh beat names the item that sent it, and the slot keeps it as its residency's producer
       with the clock it became READY. Each finished read names its reader, and the last one goes up in the slot's
       credit.
     - **Across nodes:** an `EventRef` that leaves its node names it (`EventRef::node`; a DMA engine's names the
       periphery), and two units join: Send and Dma.
     - **A Store's push** makes no event: the engine's DMA is the Store's. So a Store's data cause, which names the
       push, is the push's own data cause, and a credit or order cause naming a push has no edge.
     - **No format change:** the gates are version 8's. `test_cycle_causes` follows every command that reads L2 back
       along data edges to a DMA Load, and requires a data edge for every Store and a credit edge for every Load into
       a slot a Load used before. The single-tile system's `L3Tile` is not in the mesh record, and records none.
4. **The server's windows.** `stations`, `value`, `chain`, `chains` in `machine.py`, with tests in
   `test_machine_windows.py`. The Machine view's flow lens draws `chain`'s cause edges. In three PRs:
   - **4a, the causes** (built): `chain` and `chains`. `chains` is §3.4's definition: a result is a DRAIN or COMBINE
     into L2; it is complete when its data edges, walked back, end only at DMA Loads from DRAM, and, forward, reach its
     tile's write into L3 and, when the program stores the tile, its DMA Store. A bubble is an event whose last gate is order or credit, after all its
     data gates opened: its cost is the wait after its data was ready. On the 2x2 gemm, all four C chains are
     complete, with eight bubbles: each node's second K step's Moves wait 64 to 92 ns for their L2 slots' credits.
   - **4b, the stations,** in two PRs (§7 decision 6):
     - **4b-1, the residencies** (built): each L3 and L2 slot pool logs every tile it held, beside its counters'
       accept and complete (`cycle/residency.hpp`): its arrival (an L2 slot's ACQUIRE, an L3 slot's first beat), when
       it was READY and by which writer, and its release and the consumer done last. `.dflow` version 8, unreleased,
       gains them as `residencies.bin` (manifest `residencies`; a record without the key has none), and
       `dflow_mesh_check.py` checks them (R1). The live residencies are the pool's occupancy: on P4, the gemm and the
       add they equal xue's `occupancy_end` in every bin (8324 bins, 82 residencies), and every writer and reader
       joins to its event.
     - **4b-2, the windows** (built): `stations?t=` lists each station of a subtree at t. A slot pool's tiles come
       from the residencies, filling until READY, and its fill is xue's occupancy in every bin of P4, the gemm and
       the add. `value?event=&station=` gives L-B's snapshot of the event's tile at its step, at the slot it wrote or
       the slot named. On the gemm, every A and B tile's value at every L3 and L2 slot it reached equals its final in
       DRAM. L1, the array and the Combiner are aflow's, drawn by the PE-array view: their stations say so and name
       `--aflow node=N`, and the server models none of them.
   - **4c, the lens** (built): the Machine view's flow lens fetches `chain` (both ways) with `flow`. The chain's
     events join the story as causes and effects, after its parents and children. The timeline draws each edge as an
     arrow, from the cause's end to the waiter's start: data solid, credit and order dashed, the last gate heavier. The
     panel lists the edges, and a click steps to an edge's cause. `machine.js`'s `lensChain` and `causeArrows` are
     tested under Node. On P4, every event's story holds exactly `flow`'s and `chain`'s events, with every edge's two
     events in it.
5. **The chain check** (built). `tools/trace/chain_check.py <run dir> [--results N] [--json] [--verbose]` is the
   command line of the server's `chains` window, so the check and the lens agree. It exits 1 on an incomplete chain
   or a wrong number of results, and 2 when the run has no causes. ctest runs it on the 15 recorded ladder rungs and
   on the matmul guide's `one_tile`, `mesh2x2` and `mesh4x4` (1, 24 and 16 results, all complete; 0, 28 and 32
   bubbles). Its self-test breaks M7's and M7a's records: the lane causes dropped, the Store's data dropped, the held
   result read, no causes, and no run.
   Running `chains` on every rung found two gaps first. Each is fixed before the check:
   - **A pass's lanes** (built). A `call pass` named no opener for its held lanes, so its result's chain stopped at
     it. Each lane is now a `lane` data cause from the stream command whose vector it holds. That is the gate list's
     one addition, appended, so a record from before it is still read.
   - **A result held to the end** (`reads 0`, built): the program keeps it in L2 for the harness's backdoor read, so it
     never reaches L3. It completes forward at its slot when the run finished, the program neither drains nor stores
     its tile, and its L2 residency of that tile has no reader and no release.
6. **The Station view: stations, occupancy, values** (built), with a time slider and no animation yet.
   `/view/stations/?run=` lays out the mesh as a grid of nodes, each with its L3 and L2 fill at t, and the node in view
   along the hierarchy. A slot is free, filling or ready and names its tile. A station shows its capacity, its tiles at
   t and its occupancy over the run (xue's N). A slot adds its tile's values, L-B's snapshot as its writer left it.
   The periphery's stations (DRAM, its request queues) are drawn beside every node. Its logic, `stations.js`, is
   tested under Node (`kpu_station_view`), and over the server's windows of the ladder's M1 2x2, M7 and M7a and the
   matmul guide's three runs (`kpu_station_view_runs`). At every residency's arrival and READY, every event's start
   and end, and between them, every tile the server lists is drawn once, at its own slot in its own node, and every
   held tile has values or a note.
7. **The Station view: chains, and the array** (built). A selected slot's tile is followed through its writer's
   `chain`: causes, the event and effects, each with its edges' gates. The chain's slots, stations and nodes are lit and
   the rest dims. A click follows another event, moving t inside it. The chain's first STREAM opens the PE-array view,
   embedded, at its command and start, by the domain-flow debugger's own `MeshRecord.arrayLink`, so there is no second
   array model and no second join. `kpu_station_view_runs` checks each result's chain on the six runs: the window's
   events exactly, every slot its events wrote or read lit, and every STREAM on a node `aflow/` records joined to its
   own command there (M7, M7a and the one-tile matmul).
8. **Playback** (built): play, speed, step by action or clock, zoom, and the shared `.dcsp` pane. The marks are the
   events' starts, from the run's `dflow/` as `MeshRecord.parse` reads it. A clock step goes to the next edge of the
   domain chosen. Zoom shows the mesh, the node, or its PE array embedded at t. The program pane is
   `common/program.js`, which the domain-flow debugger now draws its mesh pane from too. By step it lights the step's
   line and greys the earlier ones; by time it lights the steps in progress at t. `kpu_station_view_runs` checks the
   marks against the server's events, a full walk both ways, and the lines lit at every event's start and end.
   `kpu_domainflow_mesh_p4` checks the debugger's pane at every step and its line clicks.
9. **Docs** (built). `debugging-a-machine-run.md` (the Station view, and the chain check), and a walkthrough on M7
   (`m7_pass_collect.dcsp`: DRAM to DRAM through the east receiver) and on a 2x2 matmul.

**The order:** steps 2 and 3 are independent; 4 needs both, and 6 to 8 need 4. Step 5 can go in with 4.

## 5. Verification

```bash
# Records: a ladder rung and a matmul, with the array recorded for node 0
build/tools/kpu-run/kpu-run --program tests/program/ladder/m7_pass_collect.dcsp \
    --deploy tests/program/deploy/kpu_dmm_1x1.json --run-dir runs/ladder/m7 --aflow on
python3 tools/trace/dflow_check.py runs/ladder/m7/dflow          # v8: the causes are well formed
python3 tools/trace/chain_check.py runs/ladder/m7                 # every chain complete; bubbles listed

# All rungs and the views
ctest --test-dir build -R 'test_movement_ladder|ladder_|chain_check|station_view|test_machine_windows'

# By eye
python3 tools/debug-server/kpu_debug_server.py --root runs --port 8080
#   /view/stations/?run=ladder/m7  → play: the tile leaves DRAM, fills an L3 slot and an L2 slot, streams into two
#   L1 lanes, passes the array, reaches the east receiver, is ReLU'd, and returns to DRAM; every station's values
#   match L-B's
```

**Expected:**
- **On every rung,** the chain check passes, and each station's tiles at t match the L2's slot operations and
  `xue/`'s occupancy.
- **On the 2x2 matmul,** every C tile's chain runs back to A's and B's tiles in DRAM and forward to C in DRAM.
- **On a program #1018 refuses,** run with the check disabled so that it overflows: the chain shows the
  overflowing command's results waiting on the drain.

## 6. Key Invariants

1. **One source per fact.**
   - Values come from L-B, and time and place from L-CA.
   - Causes are recorded once, in `causes.bin`.
   - Occupancy is derived from events, and checked against `xue/`.
2. **Every cause is exact.** It names the event that opened the gate, recorded when it opened, and never one inferred
   from order or tile identity.
3. **Credits up, data down.** Every Credit edge runs from a consumer's release to the producer that waited for it,
   and every Data edge from a tile's producer to its consumer. There is no request edge.
4. **No blank values.** A station without values says why, and names the flag that records them.
5. **The views agree.** The Machine view's lens and the Station view's chain draw the same `chain` window, and the
   Station view embeds the PE-array view rather than redrawing the array.
6. **Old records still open.** v7 records open in every view, with no causes drawn and a note saying the record
   predates them.

## 7. Decisions for review

1. **Record the causes at L-CA (v8), or derive them in the server from v7. Decided 2026-12-27: record.**
   - Deriving needs no format change.
   - But it is wrong whenever reuse, double buffering or a late fill breaks the "latest move of the same tile" rule,
     and those are the cases the view is for.
   - The information exists in L-CA today. It is only not written.
2. **One new view, or extend the domain-flow debugger. Decided 2026-12-27: a new Station view, sharing the program
   pane with the domain-flow debugger.**
   - The domain-flow debugger is step-indexed L-B, and the Station view is timed L-CA.
   - Merging them would make one page with two clocks.
3. **The Streamer's gates for every node.** Today they are recorded only with `--aflow`, for the nodes named.
   Recording them always costs a few words per command. **Decided 2026-12-27: always.** The chain check needs them
   on every node.
4. **The array's values off node 0.** `aflow/` records the nodes asked for, at about 6 MB a node on 2x2. The Station
   view's array zoom is for the nodes recorded, and says so for the others. **Decided 2026-12-30: opt-in**
   (`kpu-run --aflow node=…`).
   - **Why:** the record grows with the nodes and the run's length, and the chain check, the bubbles and the L3 and
     L2 values need no `aflow/`.
   - **The cost:** a node's array is seen only in a run that recorded it, so a demo names its nodes when it is
     recorded.
5. **Wavefronts on several nodes at once:** a follow-up, not v0.11.0. **Decided 2026-12-30: deferred to #1049
   (v0.12.0).** It needs `aflow/` on each node shown (decision 4), and a mesh-of-arrays pane on `array_data.js`.
6. **The stations' tiles: recorded, or derived from the events. Decided 2026-12-28: record.**
   - Deriving them from the events needs no format change: a tile enters at its write's end and leaves at its last
     reader's.
   - But it cannot agree with xue/: on P4 such a release lands 10 to 18 ns after the slot's real one, and no event
     records an L3 tile's first beat. §3.1's rule (the Station view's tiles and xue's counts agree) fails, as
     decision 1's "latest move" rule fails for the causes.
   - The pools know each residency as they run. Step 4b-1 records them, and step 4b-2 reads them.
