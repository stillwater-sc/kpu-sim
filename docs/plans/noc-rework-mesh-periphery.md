# NoC rework on the cycle core: one-hop mesh links, a credit mesh and the periphery ring

**Date:** 2026-11-28
**Status:** Design accepted 2026-11-28; implementation started (step 1)
**Issue:** #618. It follows epic #603, whose coverage report (`docs/analysis/distributed-csp-coverage.md`)
decided the allocation.

## 1. Problem Statement

The cycle core (L-CA, the timing authority) has one NoC: the checkerboard's folded-torus ring
(`include/sw/kpu/cycle/noc/`). The machine the user decided on 2026-11-27 is not that ring.

**The ring is the wrong shape.**
- `NocHub` routes flits through every tile between source and destination, row first, then column.
- `NocPort` injects DMA traffic at the fold ends, in the KPU clock domain.

**The decided machine** (`docs/plans/distributed-csp-programs.md` §1, §2, §7):
- **The mesh.**
  - The mesh is an XY grid of nodes, and it is push only.
  - Each node has one-hop links to its four neighbours: 4 out and 4 in, all concurrent.
  - There are no routers inside the mesh.
- **Credits** travel on a separate credit mesh, over the same adjacencies reversed.
- **Eight BlockMovers per L3 tile:**
  - 4 send movers, one per link;
  - feed a and feed b, the two input operands;
  - feed x, the third input;
  - the drain, the result.
- **The DMA engines** belong to the memory controllers and run on the controllers' clock.
- **The periphery ring** runs on the memory controllers' clock. It joins the DMA engines to the mesh's edge
  ports, with one clock crossing at each edge port, and carries DMA flows only.

**What the cycle core does today** (the #618 survey, 2026-11-28):
- **Who drives the ring.** Only DmaEngine ↔ L3Tile traffic uses it, and only through
  `run_memory_subsystem`. `run_system` refuses a device with a NoC.
- **No L3 → L3 traffic exists.** `L3Tile` has one load input, one eject output and one BlockMover side, and
  the system has one BlockMover.
- **It ignores the dmm_mesh spec.** Nothing in `cycle/` reads `cluster.l3_tile`, `mesh_noc`, `periphery`
  or `MeshLayout`.
- **Level-2 programs (`dcsp 1`) run only at L-B.**
  - So the periphery and the mesh are timed by no level (`execution_level.hpp:162`).
  - The nine generators' programs have values, but no timing.

This plan builds the decided NoC on the cycle core and runs level-2 programs on it. It then retires the
cycle core's folded torus.

**Out of scope:** flits, wormhole routing and a crossbar router. The coverage report's "When the NoC moves
to flits" expects them once tiles are broken into flits. §3.1 keeps the link's unit compatible with that
step.

## 2. Architecture

```
   mc[0] domain (memory-controller clock)                          kpu domain (1 GHz)
   ─────────────────────────────────────                           ──────────────────
   PHY ─ LPDDR5 ch ─ MC ─ DMA[0,e] ──┐
                                     ▼
   ══ periphery ring: stops = edge ports + controllers (MeshLayout::periphery) ══════
          │ data ring (bubble rule)       ▲ credit ring
          ▼                               │
     EdgePort k  ───── crossing<MeshBeat> ──►  rx_W of node(r,0)          (one crossing per edge flow)
                 ◄──── crossing<SlotCredit> ──  slot's credit, when its reads are done

   node(r,c) = L3 tile + compute tile
   ┌─────────────────────────────────────────────────────────────────────────┐
   │  rx_N rx_E rx_S rx_W ──► L3 slots (named by the program) ──► bm_N bm_E bm_S bm_W ──► links out │
   │                                 │  ▲                                                  │
   │                    bm_a bm_b bm_x  bm_c                                               │
   │                                 ▼  │                                                  │
   │                    CT: L2 ─ Streamer ─ L1 ─ PE array ─ Combiner  (l2 domain)          │
   └─────────────────────────────────────────────────────────────────────────┘
        mesh link E: Link<MeshBeat>      node(r,c) ──► node(r,c+1)
        credit link: Link<SlotCredit>    node(r,c+1) ──► node(r,c)    (same adjacency, reversed)
```

**Reading it:**
- **A mesh link** is a `Link<MeshBeat>` between two neighbours. Its receiver is the neighbour's receive
  port, which writes the beat into the L3 slot the beat names.
- **Forwarding** is a send mover's CSP at the next node, stated in the program. The mesh itself never
  forwards.
- **A credit** goes from a slot's consumer back to its one producer, on that adjacency's credit link.
  Across the periphery it goes back on the credit ring to the DMA engine.
- **The periphery ring** is the one routed fabric. Its stops are `MeshLayout::stops()`, edge
  ports and controllers, in clockwise order. It routes the shorter way, and it keeps the folded torus's
  bubble rule, which keeps a ring moving.

## 3. Design

### 3.1 The beat on a link

A mesh or periphery transfer is a tile, sent as 64-byte beats (`mesh_noc.link_bytes_per_cycle`, one beat
per cycle per link). Each beat names its destination slot.

```cpp
// cycle/mesh/mesh_beat.hpp
struct MeshBeat {
    std::uint32_t node;        // destination node (the periphery routes on it; a mesh link checks it)
    std::uint32_t slot;        // the L3 slot the program's channel owns
    TileKey tile;              // operand, ti, tj: the tag the receive port's CAM matches
    std::uint32_t beat, beats; // index within the tile, and the tile's count
    Payload data;              // the values: every level computes values
};
```

- **A slot's tile is ready when its last beat lands** (`TILE_READY`), so a send mover forwards only whole
  tiles. That is store-and-forward between nodes, and its beats still stream over each hop.
- **A beat carries its destination, not a route.** When flits arrive, a router can be put in front of the
  receive ports without changing what a beat says. That is the forward-looking section's crossbar.

**WRONG**, a mesh link that routes:

```cpp
if (beat.node != my_node) out[next_hop(beat.node)].push(beat);   // a router in the mesh: not decided
```

**CORRECT**, a link whose receiver is its neighbour:

```cpp
assert(beat.node == my_node);          // the program put it on the link to this node
l3.write(beat.slot, beat);             // under the credit this node granted for that slot
```

### 3.2 The node

`L3Node` assembles one node, as `MeshLayout` and `cluster` describe it.

- **Its L3** is `MeshSlots`, `cluster.l3_tile.capacity_tiles` slots in `cluster.l3_tile.banks` banks.
  - Every mover that reads it, and every receive port, has a port of its own (§7, decision 5).
  - A slot lives in one bank, bank = slot mod banks. So the A, B, C and D tiles a node streams at once are
    in four banks when the program places them in four slots that map to different banks.
  - Each cycle an arbiter sorts the ports' requests over the banks. A bank serves
    `cluster.l3_tile.bank_ports` of them, and only the requests beyond that wait.
  - Every waiting request-cycle is counted on its bank as a bank conflict.
  - A port's number is its role, never its construction order, so the arbiter's rotating priority does not
    depend on how the node was built.
- **Its receive ports** `rx_N` … `rx_W` are not movers. Each takes one beat per cycle from its link and
  writes it to the named slot.
  - The slot must be free. A write into a live slot is refused, as L3 placement already refuses
    (ADR 0004 §5).
- **Its send movers** `bm_N` … `bm_W`: each owns its outgoing link and runs one CSP, the program's process
  for that role.
  - Per tile it waits for the tile in its source slot and for the destination slot's credit, then pushes
    the tile's beats at `block_movers.bytes_per_cycle`.
  - An edge node's send mover on the edge side pushes onto the periphery at its edge port.
- **Its feed and drain movers** `bm_a`, `bm_b`, `bm_x` and `bm_c` are today's `BlockMover` (L3 ↔ L2), one
  instance per role. Each has its own read port into the L3, and its own port into the L2.
- **Its L2** gets the same structure (§7, decision 5): four BlockMover ports and a concurrency manager
  that sorts each clock's requests over the banks. Only requests that meet in a bank are serialized, and
  every conflict is counted.
- **Its credits.** A slot's credit is returned when its residency's last read is done (`reads n`), to the
  slot's one producer, over the credit link, never the data link.

**WRONG**, a pooled credit:

```cpp
if (l3.free_slots() > 0) push(tile);          // any slot: a pooled L3 (never the model)
```

**CORRECT**, the program's own slot:

```cpp
if (credit_for(channel, slot)) push(tile);    // the slot the channel owns, freed by its consumer's reads
```

### 3.3 The periphery ring

`PeripheryRing` is built from `MeshLayout::stops()` and `DeviceSpecification::periphery`. It lives in
the memory controllers' clock domain.

- **Its stops** are edge ports and controllers, in clockwise order, with `mc_after_port` placing the
  controllers. Each stop's input queue holds `queue_blocks` beats.
- **Routing.** A beat goes the shorter way to the edge port of its destination node, on that node's side.
- **The bubble rule** is ported from `NocHub`. Entering the ring needs 2 credits, continuing needs 1.
- **Arbitration** is greedy and oldest first, as today's hub. That keeps `noc-port-arbitration.md`'s
  decision.
- **Credits** ride a separate credit ring on the same stops (§7, decision 2).
- **What it carries.** Only DMA flows: a controller's stop and an edge port, either way. An edge-to-edge
  beat is refused, as check D2 refuses it in the program.
- **The clock crossing** is at the edge port. `sim.crossing<MeshBeat>` goes onto the node's receive port,
  and `sim.crossing<SlotCredit>` brings credits back. It is the flow's only crossing.

### 3.4 The DMA engine

Today's `DmaEngine` moves into its controller's domain, `mc[m]`, clocked at `memory.controller_ghz`
(§7, decision 1).

- **A Load** names its engine (`dma[m,e]`, as the program does) and its destination, an edge node's slot.
  It waits for that slot's credit, which arrives on the credit ring, and then injects at its controller's
  stop.
- **A Store** takes the drained beats that an edge node's send mover pushed out of its edge port.
- **Separate read and write windows** stay, so the store path always drains.

### 3.5 The machine and the runner

**`DmmMachine`** (`cycle/system/dmm_machine.hpp`) builds the whole SoC from a `dmm_mesh`
`DeviceSpecification`:
- one LPDDR5 channel and its DMA engines per controller;
- the periphery ring;
- one `L3Node` per mesh node, each with its compute subsystem;
- a data link and a credit link per directed adjacency (`MeshLayout::links()`).

Any other topology is refused, with the reason.

**`run_distributed`** (`cycle/system/run_distributed.hpp`) runs a level-2 program on a `DmmMachine`:
- Each of the program's processes becomes its mover's or engine's CSP, in the program's order. The cycle
  core never reorders a process, never picks an engine and never picks a slot.
- It returns the run's timing, counters and every operand's tiles. The values are checked per tile
  against L-B (`tile_check.hpp`, `check_operands`).
- A program that the machine cannot honour is refused before the run, by D0–D4 and the spec. Examples: a
  slot past capacity, or an engine with no route.

```cpp
const auto lb = DistributedBehavioral{}.run(p, inputs);           // the oracle
const auto ca = run_distributed(p, device, inputs, options);      // L-CA: the timing authority
CHECK(check_operands(p, lb.values, ca.values).empty());           // values within the tile bound
CHECK(ca.deadlock.empty());                                       // the simulator's detector
```

### 3.6 Trace

The `.mflow` record's `hops` table is written today by `NocHub` and `NocPort`. It gets the new hops:
- `mesh.link[(r,c)E] beat=k slot=s`
- `rx[(r,c)W] tile=… ready`
- `periphery.stop[k] in=… out=…`
- `edge[k] crossing`

`tools/trace/mflow_check.py` gains the checks:
- each beat rides only one-hop mesh links;
- each slot write is under a granted credit;
- each periphery beat is a DMA flow.

The retirement plan's track A golden rungs (A2: over the periphery to an edge node; A3: forwarded by the
edge's send mover) take these event names.

## 4. Implementation Steps

Each step is one PR (one concern, under ~20 files), with its own tests. #618 is referenced, never closed,
until the last step.

1. **The mesh link and the credit link.**
   - **New file:** `cycle/mesh/mesh_beat.hpp`, the beat and `SlotCredit`.
   - **Test:** `tests/cycle/test_cycle_mesh_link.cpp` on two hand-wired nodes:
     - one tile's beats cross a link and land in the named slot, with their values;
     - the credit comes back on the credit link;
     - 4 links in and 4 out of one node all run concurrently, one beat per cycle each;
     - a write into a live slot is refused.
2. **The node,** in three PRs (§7, decision 5).
   - **2a, the L3's arbiter.** `MeshSlots` gains its banks, one port per mover and receive port, and the
     arbiter with its conflict counters.
     - **Tests:** four tiles in four banks read at once with no conflict; the same four in two banks take
       turns; a node's eight streams conflict-free in eight banks, and counted when they share four.
     - (Step 1 already built the 1×3 chain: forwarding through a middle slot, with its credit.)
   - **2b, the L2's four ports.** `cycle/compute/l2.hpp` gains one port per BlockMover and a concurrency
     manager that serializes only bank conflicts, counted per bank. The single-tile system keeps one port,
     with the same timing.
   - **2c, the node.** `cycle/mesh/l3_node.hpp` assembles the node from `cluster`: its L3, the receive
     ports, the four send movers, the four feed/drain BlockMovers, and the four-port L2.
     - Each BlockMover reaches the L3 through its own `MoverPort` (`cycle/mesh/mover_port.hpp`): a feed
       reads on its read port, and the drain writes on its write port and takes the slot's credit back.
     - The compute tile's Streamer, array and Combiner join the node in step 5, with the first program
       that computes. A level-2 program's feeds and drains are what 2c moves.
3. **The periphery ring and the memory-controller domain.**
   - **New file:** `cycle/periphery/periphery_ring.hpp`, with the data ring, the credit ring, the bubble
     rule ported from `noc_hub.hpp`, and the edge-port crossings.
   - **`memory.controller_ghz`** joins the spec (parsed, validated, written), and **`DmaEngine`** runs in
     the `mc` domain at it.
   - **Tests:**
     - the shorter way round;
     - the bubble rule under saturation;
     - one crossing per flow;
     - an edge-to-edge beat refused;
     - determinism.
4. **`DmmMachine`**, built from `kpu_dmm_{1x1,2x2,4x4}.json`. It refuses the other topologies.
5. **`run_distributed`**, starting from the simplest program (debug ladder), in two parts:
   - **5a, the moves** (`cycle/system/run_distributed.hpp`): `plan_distributed` turns each process into
     its component's program, in its own order. A node's L2 list takes L-B's execution order
     (`DistributedBehavioral::executed()`), since the program has none across processes.
     `run_distributed` runs the machine and checks every slot L-B leaves holding a tile, L3 and L2, and
     every stored tile, word for word. P5 runs on 1×1, 2×2 and 4×4, and a hand-written round trip
     goes load → feed → drain → store.
   - **5b, the calls.** The compute tile (Streamer, array, Combiner) joins the node.
     - **First, P1's GEMM:** the PE array's own function, int8 × int8 → int32, a chain over K in the array.
       It runs on the 2×2 and 4×4 decks. On the 1×1 deck one node interleaves its chains, which needs the
       Combiner's merge into L2 (not built at L-CA): refused.
     - **The Combiner's merge into L2** (an L2 accumulator, `docs/01-architecture/combiner.md`): an `acc`
       into another result than the array's open chain starts a chain of its own, whose result the
       Combiner adds into the partial in that slot. It reads the partial's rows from L2 through its own
       read port (no program consumer), and the merge's first row REACQUIREs the slot (READY -> OWNED,
       the tile kept), its last SIGNALs it. P1 then runs on the 1×1 deck too.
     - **Then the other tile functions, on a vector engine** (§7, decision 7).
     - Gathers and scatters, and an engine with two receive channels, come later.

   Each class gets a CTest and `kpu-csp-check --distributed --cycle`.
6. **Trace.** The new hops go into `mflow_recorder.hpp` and `mflow_check.py`'s new checks, with a
   self-test that breaks a clean record. The retirement plan's track A rungs A2 and A3 are rewritten on
   these names.
7. **Retire the cycle core's folded torus.** This deletes `cycle/noc/`:
   - `test_cycle_noc` goes;
   - the T4 cases in `test_cycle_memory_subsystem` and `test_cycle_mflow_recorder` and the CTests
     `cycle_mflow_check_t4` and `kpu_run_memory_subsystem_t4` move onto the 2×2 dmm deck;
   - `run_memory_subsystem` drops the NoC path;
   - `kpu-run --memory-subsystem` takes a dmm deck.

   **Kept:** the `timing/` ring (`timing/noc_*`), which the ConcurrentTimingExecutor uses, retires with
   it. The checkerboard stays flat, as decided.
8. **Docs.**
   - `docs/01-architecture/kpu-architecture.md` §NoC: the mesh and the periphery replace the folded torus.
   - `execution_level.hpp`: the periphery is timed by L-CA.
   - `retire-concurrent-timing-executor.md`: the ring-specific items (survey list).
   - CHANGELOG and the session log.

## 5. Verification

```bash
cmake --build build -j$JOBS && cmake --build build_clang -j$JOBS
export PATH=~/.nvm/versions/node/v22.23.4/bin:$PATH
cd build && ctest -R 'cycle_mesh|cycle_node|periphery|dmm_machine|run_distributed' --output-on-failure
ctest --output-on-failure            # the full suite, gcc then clang
python3 tools/trace/mflow_check.py build/<dmm run>.mflow --summary   # exit 0
```

**Expected outcomes:**
- **Values.** All nine classes on 1×1, 2×2 and 4×4 give L-B's values per tile at L-CA, and no run
  deadlocks.
- **Concurrency.** A node's four links run at once: a 4-way exchange takes the cycles of one link's
  transfer, not four.
- **Timing.** A DMA flow to the far side of the chip shows its periphery hops and one crossing, and its
  latency grows with the ring distance.
- **The trace.** `mflow_check.py` is clean on every run's record, and fails on its self-test's broken
  records.

## 6. Key Invariants

- **Push only.** Nothing on the mesh or the periphery is a request or a response.
- **Every push waits for its destination slot's credit.** That slot is the one the program's channel owns,
  never a pooled one.
- **A credit returns only to the slot's one producer,** only on a credit link or the credit ring, and only
  when the residency's last read is done.
- **A mesh link's receiver is its neighbour.** No beat passes through a node without landing in its L3.
  Forwarding is always a send mover's stated CSP.
- **The periphery carries DMA flows only.** Each flow crosses one clock domain, at its edge port.
- **The cycle core executes the program's choices.** It never picks an engine, a slot, a route on the mesh
  or an order within a process.
- **Values answer to L-B.** Every tile of every operand is within the tile bound of L-B's.

## 7. Decisions

**Decided 2026-11-28 (the user):**
1. **The memory controllers' clock is a spec field under `memory`:** `memory.controller_ghz`, with a
   default of 1.6 GHz, half the DRAM clock. Every controller's `mc` domain runs at it. A run option
   does not set it.
2. **Periphery credits travel on a separate credit ring,** on the same stops and routed the same way, as
   credits on the mesh travel on a network of their own.
3. **The cycle core refuses a checkerboard of more than one tile once step 7 lands.** T1, a direct link,
   stays. The T4 tests move onto the 2×2 dmm deck.
4. **The receive port takes whole tiles,** stored and forwarded at each node. That is what the programs
   state and what the coverage report measures. Cut-through waits for the flit model.
5. **One port per BlockMover, on the L2 and on the L3.**
   - **The L2** has an arbiter with four ports, one for each BlockMover, and a concurrency manager. The
     manager looks at each clock's requests and sorts them over the banks, serializing only those with
     bank conflicts. A counter tracks every bank conflict.
   - **The L3** has the same: a read arbiter with one port per mover running a CSP that reads the L3 and
     pushes on. Its bank concurrency lets the A, B, C and D tiles be read at once, and only a bank
     conflict serializes them.
6. **The decks' BlockMovers move 64 bytes a clock,** the L3's beat. The decks had declared 128, but the L3
   serves one 64-byte beat per bank port per clock, and a mover's port keeps one request in flight, so a
   128-byte mover was held to 64. The cycle core still takes a wider declared bus (whole 64-byte beats
   dividing the L2's row) and splits it into L3 accesses.

7. **The tile functions other than the int8 GEMM run on the Combiner, extended into a vector engine**
   (the user, 2026-11-28).
   - The Streamer reads the operands' rows into an L1 buffer that feeds the Combiner instead of the
     array, and the Combiner computes the function and writes the result into L2. The L2 protocol
     (Feeds, Results) is unchanged.
   - The buffer has two lanes, so a binary op (`add`) streams both operands at once.
   - The box filters' vertical passes use a two-row line buffer in the Combiner.
   - `transpose` is a BlockMover transform on the way into L2, not a Combiner op.
   - The Combiner's merge into L2 comes first.