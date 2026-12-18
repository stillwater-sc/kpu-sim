# The array's space-time schedule: τ and S as the source of the Streamer's timing

**Date:** 2026-12-17
**Status:** Design; Q1–Q5 decided by the user on 2026-12-17 (§7)

**Related:**
- ADR 0002 §2.1: the Domain Flow Program, "the recurrence / SURE over an index space with an affine schedule", is the
  source of truth, and the CSP program is derived from it.
- `docs/plans/block-algebra-programs.md`: §3.1 (the lane depth, A1) and §3.2 (the block program). This plan is
  the inner schedule that §3.2's outer schedule (the loop order, the tiles, the residencies) sits on.
- `docs/plans/parametric-domain-flow-program.md` §3.2 (Model A: algorithm and schedule, separated).
- `docs/plans/l2-bank-architecture.md` §2.1 (the L2's clients and their rates).
- `include/sw/kpu/program/stream/stream_signature.hpp` (`SpaceTimeMap`: τ and a projection u, with the os, ws, is
  and hexagonal presets; today it reaches no level).

## 1. Problem Statement

A matmul on the array is a system of uniform recurrence equations (SURE) over the index space x = (i, j, k):

```
a(i, j, k) = a(i, j-1, k)                          dependence d_a = (0, 1, 0)
b(i, j, k) = b(i-1, j, k)                          dependence d_b = (1, 0, 0)
c(i, j, k) = c(i, j, k-1) + a(i, j, k) · b(i, j, k)   dependence d_c = (0, 0, 1)
```

The three vectors are its reduced dependence graph (RDG). A **schedule vector τ** gives each point its clock,
t(x) = τ·x, and a **projection** gives it its PE: S x, where S is a 2 x 3 matrix whose null space is the projection
direction u. Together, τ and S fix everything the array's edges must deliver: which operand stays in place, which
way each one flows, when each element must enter at which edge, and how fast each lane is consumed.

The project uses exactly one (τ, S) and never names it:

1. **The schedule is constants in the cycle model.** `pe_array.hpp`: PE(i, j) multiplies element k at
   s + 1 + i + j + k. That is τ = (1, 1, 1) with u = (0, 0, 1), output-stationary. `streamer.hpp`: element k of lane m
   leaves at a + 2 + D + m + k, "and the lanes' stagger is the array's skew". The same τ, as a formula, with nothing
   saying so.
2. **The deck names a choice that nothing reads.** `cluster.compute_tile.fabric.dataflow` accepts `os`, `ws` or `is`
   (`deployment_spec.hpp`), and nothing under `include/sw/kpu/cycle/` or `csp/` reads it. **A `ws` deck runs
   output-stationary at L-CA, with no refusal.**
3. **The one place τ exists reaches no level.** `SpaceTimeMap` (`stream_signature.hpp`) carries τ and u, finds the
   stationary operand and the network a map needs, and belongs to the stream-signature layer. The cycle core never
   includes it.
4. **What follows from τ is measured or decided by hand instead of derived.**
   - The lane depth (decision A1, "as deep as the ingress pipeline").
   - The Streamer's read pattern (lane m's vector v at a + 1 + m + v·d).
   - The drain rule (#890's even gaps).
   - The fill rate each operand needs: step 1b found it by running. The k64 rung went from 756 to 931 clocks
     because today's L2 fills about one row every 2 clocks, where the schedule needs one a clock per operand (§3.4).
   Each of these is right for τ = (1, 1, 1), u = (0, 0, 1), and none is checked against it. A second map would need
   each worked out again by hand.

The CSP program sequences tiles: which tile is where, and when. It does not need to carry τ. The machine executing a
CSP call does: **the Streamer's schedule is the projection of the call's SURE under (τ, S)**, and the model should
derive it, state it, and check it.

## 2. Architecture

```
   ALGORITHM (SURE)                 SCHEDULE                       MACHINE
   ────────────────                 ────────                       ───────
   index space x = (i, j, k)        τ  : x ↦ clock                 the deck's fabric: R x C PEs, links
   RDG { d_a, d_b, d_c }            S  : x ↦ PE (null space u)     (which flows the PE links allow)
          │                               │                                 │
          └───────────────┬───────────────┘                                 │
                          ▼                                                 │
            ┌──────────────────────────────┐        checked against         │
            │ SCHEDULE DERIVATION          │◄───────────────────────────────┘
            │  validity: τ·d ≥ 1 for all d │   (a map the links cannot carry is refused)
            │            τ·u ≠ 0           │
            │  per operand: stationary or  │
            │    flow S·d, one hop per τ·d │
            │  per edge: entry clock τ·x   │
            │    at the boundary points    │
            │  lane skew, element stride,  │
            │    lane depth, read pattern  │
            │  rates: vectors / clock per  │
            │    side, fill rate per op    │
            │  result drain: collision gaps│
            └──────────────┬───────────────┘
                           │  a ScheduleDerivation (one per map and array shape)
          ┌────────────────┼──────────────────────────┬───────────────────────────┐
          ▼                ▼                          ▼                           ▼
     Streamer         PE array                   L-CA check                  requirements report
     (its skew,       (unchanged: its            (every edge element         (the L2 read and fill
      stride, read     registers make the         enters at τ·x + c;         rates the schedule needs,
      pattern, drain   schedule, as now)          an aflow invariant)        against what the deck's
      rule: derived,                                                         L2 provides: a fill
      not constants)                                                         bound named before a run)
```

## 3. Design

### 3.1 Validity of a map

A map (τ, S) is valid for a SURE when:

- **Causality:** τ·d ≥ 1 for every d in the RDG, so a value is produced before it is used, one hop a clock at most.
  τ·d = 0 means the value reaches every point along d in the same clock: a broadcast, which the PE links do not
  provide and the map must declare. The fused-MLP demo (`fused_mlp_sure.cpp`) uses τ = (0, 0, 1), so
  τ·d_X = τ·d_W = 0 and both operands are broadcasts. That is fine for its wavefront print, but the array cannot run
  it, and the check below names it.
- **No conflicts:** τ·u ≠ 0, so two points on one PE never share a clock.
- **Links:** for each operand, S·d is a step the PE links carry (zero: stationary; ±e1, ±e2: one hop). Today's links
  are A west→east, B north→south, results south→north (`pe_array.hpp`). So the os map is the only one the RTL's
  array can run, and ws and is need different links (§7, Q2: os first).

### 3.2 What the map gives each operand

For os, τ = (1, 1, 1), u = (0, 0, 1), S = [[1,0,0],[0,1,0]]:

| | d | S·d | τ·d | role | enters at | entry clock (boundary point) |
|---|---|---|---|---|---|---|
| a | (0,1,0) | (0, 1): east | 1 | streams, one PE a clock | west edge, row i | τ·(i, 0, k) = i + k |
| b | (1,0,0) | (1, 0): south | 1 | streams, one PE a clock | north edge, column j | τ·(0, j, k) = j + k |
| c | (0,0,1) | (0, 0) | 1 | stationary, accumulates a clock | none | starts at τ·(i, j, 0), ends at τ·(i, j, n−1) |

Which reads, in the machine's terms:

- **Lane skew = the τ component across the lanes.** Lane m of the A side (row m) starts τ_i·m = m clocks after
  lane 0, and lane m of the B side τ_j·m = m. This is `streamer.hpp`'s "+ m".
- **Element stride = τ_k.** A lane emits one element every τ_k = 1 clock. This is its "+ k".
- **The stationary operand is the one with S·d = 0:** C for os. With u = (1, 0, 0) it would be B (ws); with
  u = (0, 1, 0), A (is). This is `SpaceTimeMap::stationary_operand()`.

### 3.3 What the map gives the L1 and the L2 reads

A lane of depth D holds D elements, so it needs one vector every D·τ_k clocks. Lane m's vector v is due at
m·τ_lane + v·D·τ_k (τ_lane = τ_i on the A side, τ_j on the B side), plus the read pipeline. Over the R lanes of a
side, the reads land at clocks m + v·D, m < R. Two results follow from that:

- **D = R makes the reads a bijection onto the clocks:** exactly one A read a clock, with no gap and no two reads
  in one clock. This derives decision A1 (the row side's lanes R deep, the column side's C deep). A1 is the depth at
  which τ's skew tiles the read slots, not a choice.
- **A side's read rate = R / (D·τ_k) vectors a clock:** one for os with D = R, and the same for B with C.

Written generally, `ScheduleDerivation` gives each side its lane depth, its read clocks and its vectors per clock,
from τ, S and the array shape. The Streamer takes these instead of its constants. For os the values are today's,
so every clock count is unchanged (§5).

### 3.4 What the map requires of the L2 and the BlockMovers

Under double buffering, an operand's next tile must be in its slot by the time the current tile's last vector is
read. A tile of L lanes and nv vectors a lane is (nv − 1)·D + L rows (step 1b), and the Streamer reads it in
nv·D·τ_k clocks. **So each operand needs a fill rate of at least one row per τ_k clock**, about one row an array
clock for os, and two operands need two. That is `l2-bank-architecture.md` §2.1's "≤ 4 a SRAM clock per operand"
(4 array clocks to an SRAM clock), derived rather than assumed.

The requirements report puts the derived rate next to the deck's. Today's L2 fills each operand at about one row
every 2 clocks: a 64-row Move took 130 to 150 clocks, through the mover's crossing and one write port a bank. So the
report would name the k64 rung **fill-bound before it runs**: each operand needs 1 row a clock, and gets about 0.5.
Step 1b found the same by measuring (931 clocks, not 756).

### 3.5 The result drain

A reduction ending at e launches row i's result at PE(i, j) at e + i + j, and results move north one PE a clock.
#890's drain rule (no even gap from 2 to 2h − 2 between two reductions' ends) is the condition that two such
wavefronts never meet on a north link. It follows from τ and the result path's direction. The derivation states it,
so the Streamer takes it from there, not from a comment. The result path is not part of the SURE (it collects c), so
its direction is the machine's, fixed by the links.

### 3.6 Where τ and S live

```
WRONG    the Streamer's "+ m" and "+ k", the drain rule's "2h − 2", and the deck's "os", each written alone
WRONG    "os" in the deck, read by nothing, while L-CA runs one map whatever the deck says
CORRECT  the deck states the maps its array runs, as (τ, u), and the level refuses any other
CORRECT  a call runs under one map; the Streamer's timing, the checks and the report are derived from it
```

As decided (§7, Q1 and Q4):

- **The deck** states the maps its array supports, as vectors: `fabric.schedules: [{"tau": [1,1,1], "u": [0,0,1]}]`,
  with `dataflow: "os"` kept as a name for that entry. The deck is checked against the links (§3.1).
- **The program** chooses a map per array call when the deck offers more than one, and the outer schedule
  (block-algebra §3.2, Model A's `schedule`) names it. Today the deck offers only os, so no program writes one.
- **The code** has one `SpaceTimeMap` (τ, S, u), promoted from `stream_signature.hpp` to a header both the program
  model and the cycle core include, and one `ScheduleDerivation` built from a map, the SURE's RDG and the array
  shape.

```cpp
struct Rdg { std::vector<Vec3> deps; };                        // matmul: {d_a, d_b, d_c}
struct SpaceTimeMap { Vec3 tau, u; Mat23 S; };                 // promoted from stream_signature.hpp
struct ScheduleDerivation {                                    // pure functions of (map, rdg, array R x C)
    char stationary;                                           // 'C' for os
    std::array<Flow, 3> flow;                                  // per operand: edge, direction, hops a clock
    Cycle lane_skew(char side) const;                          // τ component across the side's lanes
    Cycle element_stride() const;                              // τ_k
    std::uint32_t lane_depth(char side) const;                 // R or C: the depth that tiles the read slots
    Cycle read_clock(char side, std::uint32_t lane, std::uint32_t vector) const;
    double reads_per_clock(char side) const;                   // vectors a clock
    double fill_rows_per_clock(char side) const;               // the double-buffer requirement, §3.4
    bool drain_collides(Cycle gap, std::uint32_t rows) const;  // §3.5
    Cycle entry_clock(char side, std::uint32_t lane, std::uint64_t element) const;   // τ·x at the boundary
};
// Refuses, naming it: τ·d < 1 for a d (a broadcast); τ·u == 0; a flow S·d the deck's links do not carry.
ScheduleDerivation derive(const SpaceTimeMap&, const Rdg&, std::uint32_t R, std::uint32_t C, const Links&);
```

## 4. Implementation Steps

Each step is a PR of its own. Steps 1–4 change no clock. Steps 1–6 land before the L2 bank plan (Q5).

1. **Refuse what L-CA does not run.** L-CA refuses a deck whose `fabric.dataflow` is not `os`, naming it
   (`run_distributed.hpp`, `NodeConfig::from`). This closes the silent run of §1.2, and its test uses a `ws` deck.
2. **The derivation.** Promote `SpaceTimeMap` to `include/sw/kpu/schedule/space_time_map.hpp`, and add `Rdg`,
   `derive()` and `ScheduleDerivation`. Unit tests:
   - os gives today's numbers: skew 1, stride 1, depth R and C, one read a clock a side, the drain's even gaps;
   - ws and is give their stationary operands and flows;
   - τ = (0, 0, 1) is refused as a broadcast, naming d_a;
   - τ·u = 0 is refused.
   `stream_signature.hpp` includes the promoted header and keeps its behaviour (Q4). The RDG is matmul's,
   hard-coded (Q3).
3. **The deck's maps, as vectors (Q1).** `cluster.compute_tile.fabric.schedules: [{"tau": [1,1,1], "u": [0,0,1]}]`,
   read, written and validated with the deck (`deployment_spec.hpp`, `deployment_json.cpp`). A deck without it gets
   the os entry, so no checked-in deck changes. `dataflow` names an entry and must agree with its vectors. Validation
   runs `derive()`, so a broadcast, τ·u = 0, or a flow the links lack is refused when the deck is read. L-CA runs a
   deck whose one map is os, and refuses any other (Q2; step 1's check becomes this one).
4. **The Streamer takes its timing from the derivation.** `Streamer::Config` carries a `ScheduleDerivation`; its read
   clocks, lane depths, interval and drain rule are its calls, and the constants go. Every cycle test, rung pin and
   `scripts/regenerate-runs.sh` case keeps its clocks exactly.
5. **The L-CA check.** A new array-record invariant (A19 in `tools/trace/aflow_check.py`): every element crossing the
   west and north edges does so at the derivation's `entry_clock` plus the command's offset, one offset per command
   for all its elements. A skew off by a clock is reported against τ, not only as the array's own "A and B must meet"
   fault.
6. **The requirements report.** `kpu-run` prints, per run, the schedule's read and fill rates beside the deck's L2
   rates, and names a fill or read bound before the run ("A fill: needs 1 row a clock, the L2 provides 0.5"). The
   bank plan's §2.1 cites the derivation.
7. **A map per call** (later, once a deck offers more than one map, which needs ws or is links): the binder's check
   that a call's map is one the deck offers, and Model A's `schedule` naming it.

## 5. Verification

```bash
cmake --build --preset release
cd build && ctest --output-on-failure
scripts/regenerate-runs.sh
python3 tools/trace/aflow_check.py runs/<case>/<node>.aflow    # A0–A19
```

Expected:
- Steps 1–4 move no clock: 499, 931 and 1936 on the rungs, and every `regenerate-runs.sh` case as before.
- A deck whose `fabric.schedules` gives τ = (0, 0, 1) is refused when read, naming the broadcast dependence; one whose
  `dataflow` disagrees with its vectors is refused (step 3).
- A `ws` deck is refused at L-CA, naming the map (step 1).
- τ = (0, 0, 1) is refused, naming the broadcast dependence (step 2).
- A19 passes on every case, and fails on a Streamer whose skew is changed by one clock, naming the lane (step 5).
- The report names the k64 rung fill-bound (each operand needs 1 row a clock, and gets about 0.5), as step 1b
  measured (step 6).

## 6. Key Invariants

- **One schedule, stated once.** Every timing the Streamer applies (lane skew, element stride, lane depth, read
  clocks, interval, drain rule) is a function of (τ, S), the RDG and the array shape. None is a constant of its own.
- **Every edge element enters at τ·x plus its command's offset**, and the L-CA record checks it.
- **A map runs only where it is valid:** τ·d ≥ 1 for every dependence (or a broadcast the links provide), τ·u ≠ 0,
  and every flow S·d a link the deck has.
- **The deck's map is the one that runs.** A level that cannot run the deck's map refuses it; none runs another
  quietly.
- **Machine terms stay machine terms.** τ and S are over the algorithm's index space. The machine sees their
  projections (lanes, vectors, skews, rates); the index k names the reduction only in the SURE and the schedule,
  never a lane or an L2 size.

## 7. Decisions

Decided by the user on 2026-12-17. The user answered them as A1–A5. They are numbered Q1–Q5 here, so they are not
confused with `block-algebra-programs.md`'s A1–A14.

| # | Question | Decision |
|---|---|---|
| Q1 | Where the map is stated | **In the deck, as vectors.** `fabric.schedules` lists the maps the array runs as (τ, u); `dataflow` stays as a name for an entry (step 3). A call chooses one only once a deck offers several, named by the outer schedule (Model A); until then the CSP text carries no map |
| Q2 | Which maps the array supports | **Output-stationary first.** L-CA runs os and refuses any other map (step 1). ws and is need other PE links (B or A held, C flowing), a fabric decision for later |
| Q3 | Where the RDG comes from | **Hard-coded for matmul** (gemm and gemm_sub share it) in step 2. `domain_flow`'s `RecurrenceVariable` / `AffineMap` supply it once Model A's front end builds the SURE |
| Q4 | Promote `SpaceTimeMap` or write a new type | **Reuse `SpaceTimeMap`.** It moves to a header the cycle core can include; the stream-signature layer keeps using it |
| Q5 | Order against the bank plan | **Before the L2 bank plan.** Steps 1–6 land first, so the bank plan sizes its groups from §3.4's derived fill and read rates, not §2.1's assumed ones |
