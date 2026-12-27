# SoC BIST strategies in simulation: fault injection, test patterns, signatures and the fault map

**Date:** 2026-12-26
**Status:** Design

Tracking issue: #1017. Background: `docs/plans/typed-value-path.md` (the number systems, from Universal),
`docs/plans/l2-bank-architecture.md` (the L2's SRAM macros), `docs/02-simulation/the-movement-ladder.md` (one
movement per program, checked at every level), and `docs/02-simulation/debugging-a-machine-run.md`.

## 1. Problem Statement

A KPU should test itself at boot. It should test its memories, its compute tiles' data paths, its BlockMovers and
its NoC. Then it should configure itself around the faults it finds. The RTL generator already has a memory BIST:
March C- on every SRAM macro, with one engine per compute site and one for the command buffer. The compute,
BlockMover and NoC tests are not designed yet. There are many ways to build them, and each one costs area, boot
time and generator state.

kpu-sim leads the RTL, so it should measure these strategies before any of them is generated. Today it cannot:
- **No faults.** Every level models a fault-free machine. A test's coverage cannot be measured without a fault to
  detect.
- **No signatures.** A run is checked tile by tile against L-B's values (`tile_check.hpp`). The machine at boot has
  no L-B: it has a signature register and a golden value.
- **No generated patterns.** Every operand comes from DRAM through a DMA engine. A BIST generates its matrices in
  place: in an L3 cell, or straight into an L2.
- **No fault map.** A deck's nodes are all good. There is no way to say "node 3's BlockMover is bad" and get a
  configuration that avoids it.

**What is wrong to do here:** write a BIST as a C++ test of a component, with its own model of what the component
computes. A BIST is a program the machine runs. It belongs in the program format, run by every level, with its
values computed by L-B like any other program's. A test that only the cycle core can run is unvalidated in the
same way as a timing-only level.

## 2. Architecture

The machine stays the machine. A fault is a defect injected into one L-CA component, a pattern is a program
action, and a signature is a value that L-B computes, so every level can check it.

```
   BIST program (csp 2, .dcsp)                       fault list (JSON)
   ─ gen  A ← walking_one  into l3[n]:s    ─┐          ─ { block, field, bit, stuck } ...
   ─ load / feed / stream / gemm / drain    │                    │
   ─ sign Y → sig[n]                        │                    ▼
                                            ▼          ┌──────────────────────┐
                                   ┌───────────────┐   │ L-CA, one fault each │──► signature, clocks
                                   │ L-B (oracle)  │   │  (DmmMachine with a  │
                                   │  values and   │   │   FaultPlan applied) │
                                   │  golden sig   │   └──────────┬───────────┘
                                   └───────┬───────┘              │
                                           │   golden ≠ measured ─┴─► detected
                                           ▼
                                  campaign report:  coverage (detected / injected) per fault class,
                                                    clocks, generator state  ─►  per-strategy table
                                                                                  │
                                           fault map (JSON) ◄─ detected faults ───┘
                                                │
                                                ▼
                                     deck rewrite: the site mapped out, ranks onto the good sites
```

Where faults go, by component (all in `include/sw/kpu/cycle/`):

```
  DRAM ── DMA engine ── L3 cell (l3_tile) ═══ BlockMover (block_mover, send_mover) ═══ NoC (noc_fabric, links)
                              ║
                              ╚══► L2 banks (l2) ── Streamer (streamer) ── L1 lanes (l1_lanes) ── PE array (pe_array)
                                                                                                     │
                                         L2 banks ◄── Combiner (combiner: FIFOs, receivers) ◄────────┘

  fault sites:  ═══ a link's beat bytes (MeshBeat::bytes, the L2 and L1 crossings)
                 ── a register or storage cell of a component: an SRAM bit, a PE register, a FIFO entry
```

## 3. Design

### 3.1 The fault model

A fault is a **stuck-at** on one bit of one place, applied to every value that passes through it or is stored in it.
It is named by a block of the structure record (`structure.json`), so the fault list, the fault map and the
floorplan viewer use one set of names:

```cpp
// include/sw/kpu/cycle/fault/fault_plan.hpp
struct FaultSite {
    std::string block;        // a structure.json block id: "node0.l2.bank2", "node1.bm.E", "link.mesh.0-1"
    FaultField field;         // Storage (an SRAM word), Register (a PE's a/b/acc), Link (a beat's bytes), Fifo
    std::uint32_t index = 0;  // which word, register or byte lane within the block
    std::uint8_t bit = 0;
    bool stuck_at_one = false;
};

struct FaultPlan {            // empty: the fault-free machine, and every run today
    std::vector<FaultSite> faults;
};
```

- **Applied where the value is.** Each component applies its own sites:
  - a link masks a beat's bytes as it crosses;
  - an SRAM bank masks the word on its write and its read, so a March test sees the fault as a real cell would;
  - the PE array masks a register on its clock edge.
  
  There is no global hook that rewrites values after the fact.
- **One fault per run** in a campaign, as stuck-at coverage is usually counted. Several faults in one plan are
  allowed, for the fault map's tests.
- **The fault-free run is unchanged.** An empty plan must leave every record byte for byte as it is today. The
  ladder and the matmul corpus are the regression test.
- **A fault list is generated** from the structure record and the deck (`tools/bist/fault_list.py`): every bit of
  every listed field, or a seeded sample of them. Sampling is how a campaign stays affordable on 64 x 64 arrays.

**WRONG:** model a fault by perturbing L-B's values, or by editing a tile in DRAM before the run. Both fault the
data, not the machine, and both are detected by any test at all.

**CORRECT:** the machine carries the defect, and L-B stays fault-free. L-B is the golden model that the BIST's
signature is computed from.

### 3.2 Signatures

A BIST checks results with a **MISR**, a multiple-input signature register that folds every result word into a
fixed-width signature. The signature is a program value:

```text
sign Y[0,0] from l3[0]:2 into sig[0];      # fold the tile's words, in row order, into node 0's MISR
```

- L-B computes it from its own values. That is the golden signature.
- L-CA computes it from what the machine left in the slot, through the same MISR polynomial.
- `kpu-run` reports both. A mismatch is a detected fault, or (with an empty plan) a bug in a level.
- The MISR's width and polynomial are deck parameters of the BIST unit, decided in step 2. They are not chosen per
  program.

The signature is only checkable if the arithmetic is **bit exact**: the multiply, the accumulator's width and
rounding, and the order of accumulation. For int8 → int32 it is: the accumulator wraps modulo 2³² as Universal's
`integer<32>` does. For fp16 and posit16, see §3.6.

### 3.3 Generated patterns

A pattern is generated in place by a new action, `gen`. It writes a tile into an L3 slot or an L2 slot, with no DRAM
traffic:

```text
gen A[0,0] identity      into l3[0]:0 reads 1;
gen B[0,0] walking_one 5 into l2[0]:1 reads 1;   # a one in column 5
gen B[1,0] lfsr 0xACE1   into l3[0]:1 reads 1;
```

- **The patterns** (#1017's list): identity and permutation (each A value passes through every PE of its row),
  walking one (each partial-sum path), all ones and alternating (the adders' carry chains), ramp and checkerboard
  (addressing), and LFSR from a seed.
- **Every level runs `gen`.** L-B computes the tile's values from the pattern's definition, which is written once, in
  `include/sw/kpu/program/patterns.hpp`. L-T1 and L-T2 time it as a write into the slot. L-CA runs it on the
  pattern generator of the L3 cell or the compute tile, at a stated rate.
- **The generator's state** (an LFSR's width, a counter's) is part of the cost a campaign reports.
- **L3's transforms** (a transpose or reshape on the BlockMover's write into L2, `memory-hierarchy-roles.md`) make
  more patterns from one generated tile, at no extra generator state.

### 3.4 The memory tests

The March tests (C- first, as the RTL has) run on the SRAMs. A March element is a sweep over the addresses, up or
down, of reads and writes of a value and its complement:

```text
march l3[0] c_minus;      # every bank of node 0's L3 cell
march l2[0] c_minus;      # every bank of node 0's L2, the Combiner's banks with it
```

- L-B's result is "pass", since L-B has no faults. L-CA runs the sweep on the banks, at each bank's clock, with the
  faults of the plan applied to the cells.
- A detected fault names its bank and address. That is the fault map's entry.
- The L3 cell's test and the tile's test share nothing, so they run concurrently. Phase 1's clocks are the longer of
  the two, which the campaign checks.

### 3.5 The site's data path and the checkerboard

These need no new machinery beyond §3.1 to §3.3. They are ordinary programs over generated operands:
- **Phase 2:** generate A and B into a known-good L3 cell, run a gemm through the BlockMover, the Streamer, the
  fabric and the Combiner, store the result back to L3, and sign it. `kpu-csp-gen --algo bist-datapath` writes
  them, one program per pattern.
- **Phase 3:** a shift program in each direction, a push from every node to its neighbour, covers every router port
  and link under XY routing (the push-only mesh: 4 send and 4 receive ports a node). The cross-site comparison
  runs one pattern on every site and compares their signatures with each other, so it needs no golden value. The
  odd one out is the faulty site.

### 3.6 fp16 and posit16

The question is whether fp16 or posit16 PEs are feasible. If they are, the BIST must generate and sign values in
those formats. Each format needs:
- **Generation.**
  - A raw LFSR word is a valid posit16 except NaR (0x8000), which the generator skips.
  - An fp16 word needs its exponent field constrained: no NaN or Inf, and subnormals by choice.
  - Exact-arithmetic patterns (small integers, powers of two, sums that never round) need no golden value at all.
- **Bit-exact PE arithmetic,** so that a signature computed by kpu-sim can be baked into the RTL. The typed value
  path already gives each operand its Universal type. The accumulator's format (fp32, or a wider fixed-point
  register, since a posit16 quire is too wide a PE) is this step's decision. The order of accumulation is fixed by
  the systolic schedule.
- **The edge decode and encode.** Posits could be decoded once, in the Streamer, travel unpacked through the array as
  sign, scale and fraction, and be encoded in the Combiner. The BIST must then test the decoders and encoders too.
  This step models that path as a study before it touches the machine's value path.

### 3.7 The fault map and the configuration it drives

```json
{ "kpu-fault-map": 1,
  "deck": "kpu_dmm_2x2",
  "sites": [ { "node": 3, "block": "node3.bm.E", "status": "faulty", "found_by": "checkerboard east" } ],
  "links": [ { "block": "link.mesh.2-3", "status": "good" } ] }
```

- `tools/bist/configure.py` reads the deck and the fault map, and writes a deck with the faulty site mapped out: the
  site is removed from the ranks' placement, and a spare site takes its rank where the deck has one.
- `kpu-run` then refuses any program that places a residency on a mapped-out site, by name.
- The granularity of repair (a whole site, or a spare row or column of PEs) is one of #1017's open questions. This
  plan starts with whole sites, the coarsest, and leaves finer repair to a decision.

### 3.8 The campaign

`tools/bist/campaign.py` runs a BIST program at L-CA once per fault in a list, in parallel within the build-load
policy, and reports, per fault class (link, SRAM, PE register, FIFO, mover, router):
- the coverage: detected / injected;
- the clocks of the fault-free run;
- the generator state.

The result is the table that chooses what goes into the RTL: coverage against clocks, per strategy.

## 4. Implementation Steps

Each step is one PR, in this order. Each relates to #1017; none closes it until the last.

1. **The fault plan at L-CA.** `include/sw/kpu/cycle/fault/fault_plan.hpp`; the sites applied in `link.hpp` (beats),
   `l2.hpp` and `l3_tile.hpp` (SRAM words), `pe_array.hpp` (registers) and `combiner.hpp` (FIFOs);
   `kpu-run --faults <json>`. A test that a stuck-at on a PE's accumulator makes `kpu-run` report the tile that
   differs from L-B's, and that an empty plan leaves the ladder's records unchanged.
2. **Signatures.** The `sign` action in the csp 2 grammar and its checker (`csp-check`), the MISR in
   `include/sw/kpu/program/signature.hpp` used by L-B and L-CA, and `kpu-run`'s report of the golden and measured
   signatures. A ladder-style rung: load, sign, with its sidecar.
3. **Generated patterns.** The `gen` action at every level, `patterns.hpp`, and rungs for each pattern with
   hand-written sidecars.
4. **Phase 2 and the campaign.** `kpu-csp-gen --algo bist-datapath`, `tools/bist/fault_list.py` and
   `tools/bist/campaign.py`, and the first coverage table on `kpu_dmm_1x1`.
5. **Phase 1: the March tests.** The `march` action, on the L3 cell's and the L2's banks, run concurrently, with
   Phase 1's clocks reported.
6. **Phase 3: the checkerboard.** The shift programs, and the cross-site comparison.
7. **The fault map.** The format, `tools/bist/configure.py`, and `kpu-run`'s refusal of a mapped-out site.
8. **fp16 and posit16.** The generators, the accumulator decision, bit-exact signatures, and the edge decode and
   encode study.
9. **The strategies compared.** Coverage against clocks per strategy, recorded in `docs/01-architecture/`, for the
   RTL generator to choose from.

## 5. Verification

- **The fault-free machine is unchanged:**
  `ctest --test-dir build -R 'test_movement_ladder|ladder_' --output-on-failure` passes with the same records.
- **A fault is seen:** `kpu-run --faults one_pe_stuck.json` on `tests/program/ladder/m7a_collect.dcsp` reports
  `node0 Y[0,0] differs from L-B's`, and (after step 2) a measured signature that differs from the golden.
- **A fault outside the test's path is not seen:** a stuck-at on a BlockMover the program does not use leaves the
  signature equal. A campaign that reported 100 % here would be counting wrongly.
- **The campaign's coverage is reproducible:** the same seed and fault list give the same table.
- **The fault map round-trips:** a deck written by `configure.py` runs every ladder rung that avoids the mapped-out
  site, and `kpu-run` refuses, by name, each rung that uses it.

## 6. Key Invariants

- **An empty fault plan changes nothing.** Every record of every existing run is byte for byte as before.
- **L-B is fault-free.** It is the golden model. A fault exists only in L-CA's components.
- **Every BIST action runs at every level,** with its values computed by L-B. No BIST is a test-only model of a
  component.
- **A fault is applied where its value is,** by the component that holds or carries it, never by rewriting a result.
- **A signature is compared only where the arithmetic is bit exact.** Otherwise the format's BIST is not checkable,
  and the campaign says so, by name, instead of reporting a coverage.
- **A fault map names blocks of the structure record,** so the fault list, the map and the floorplan viewer agree.

## 7. Open questions (from #1017)

- The granularity of repair: a whole site, or a spare row or column of PEs?
- Golden signatures: baked into the RTL at generation time, or supplied by the host at boot?
- The accumulator for fp16 and posit16 PEs: fp32, or a wider fixed-point register?
- The MISR's width and polynomial (step 2).
