# The L2's bank architecture: SRAM macros, bank groups and contention-free placement

**Date:** 2026-12-16
**Status:** In Progress (Design B decided 2027-01-01; steps 2 to 6 built: the allocation, the record's checks and the rungs)

Relates to #891 (step 4 measured the current model; this plan replaces that model with physical SRAMs).
Background: `docs/plans/banked-l2-at-lca.md` (the current bank model), `docs/01-architecture/memory-hierarchy-roles.md`
(L2 feeds the fabric: pre-arranged, with enough requests in flight), `docs/plans/result-path.md` §3.4.

## 1. Problem Statement

The L2 has no architecture diagram, and the model it does have is not built from SRAMs.

**What L-CA models today** (`include/sw/kpu/cycle/compute/l2.hpp`, the 1×1 pe16 deck):
- 4 banks, each with **2 read ports and 1 write port**, at 250 MHz, serving a 1 GHz array.
- That is 8 row reads and 4 row writes per L2 clock: exactly 2 reads and 1 write per array clock.
- Placement is slot-major: global row n = P·s + k goes in bank n mod 4, P the slot's rows (a multiple of 4). So
  **every slot starts at bank 0**, and row k of every tile is in bank k mod 4.
- **One vector an L2 row** (`block-algebra-programs.md` step 1b, A12–A14): a row is 64 bytes, and lane m's vector v
  of a residency is its slot's row v·D + m. A k64 int8 tile is 64 rows, and the fill path above takes them at about
  2 KPU clocks a row (each mover's crossing, the 4 write ports shared by both fills): the k64 rung waits for its
  tiles, 931 clocks where it took 756. §2.1's fill rates are what this plan's groups provide.

**What is wrong with it:**
1. **A 2R1W bank is not a macro we would build.** A 250 MHz SRAM macro is single-port (1RW) or two-port (1R1W).
   The model's third port hides the contention the real L2 would have.
2. **The operands meet in a bank by construction.** Row k of A and row k of B are always in the same bank. Today the
   second read port absorbs this, which is why #891 step 4 measured no Streamer read conflicts. With real macros the
   same placement conflicts on every Streamer read.
3. **Reads and fills are not separated.** The BlockMover's write of the next tile can land in a bank the Streamer is
   reading. The plan must make the double or triple buffer a bank (or port) separation, not an accident of timing.
4. **Nothing shows the address sequences.** No record or check says which bank and port each access used in each
   SRAM clock, so "no contention" cannot be validated.

**The requirement.** The array consumes **two vectors per array clock**: one A row and one B row, each an L2 row in
the layout the BlockMover wrote (the transform happens on the write into L2, never on the Feed). With the SRAM at
250 MHz and the array at 1 GHz, that is a ratio of 4, so:

```
Streamer reads  = 2 vectors / array clock × 4 array clocks / SRAM clock = 8 row reads per SRAM clock
```

Per operand, 4 reads per SRAM clock. So **a bank group of 4 banks per operand stream** is the minimum.

## 2. Architecture

### 2.1 The clients and their rates (per SRAM clock, at the peak)

```
  client                  access           peak / SRAM clock   when
  ──────────────────────  ───────────────  ─────────────────   ─────────────────────────────────────────
  Streamer, A rows        read             4                   every clock a command streams
  Streamer, B rows        read             4                   every clock a command streams
  BlockMover, next A      write (fill)     ≤ 4                 while the next A tile arrives (no reuse: 4)
  BlockMover, next B      write (fill)     ≤ 4                 while the next B tile arrives (no reuse: 4)
  Combiner, result rows   write            ≤ 4                 one row / array clock while results leave
  Combiner, partial       read (staged)    ≤ 4                 before a merging command fires
  BlockMover, drain C     read (writeback) ≤ 4                 after a C tile is final
```

The Streamer's and the fills' rates are derived, not assumed: they are the array's schedule's
(`docs/plans/space-time-schedule.md` §3.3–§3.4; `schedule::ScheduleDerivation::reads_per_clock` and
`fill_rows_per_clock`). Under output-stationary, τ = (1, 1, 1), each side reads one vector an array clock, and each
operand's next tile, with no reuse, needs one row an array clock: 4 a 250 MHz SRAM clock. `kpu-run` prints them beside
the deck's L2 for every run (`cycle/system/schedule_rates.hpp`, #918). Today's L2 fills an operand at 0.5 rows an array
clock, set by the BlockMover's crossing (4 entries every 2 SRAM clocks), so every pe16 rung is named fill-bound.

The operand path (the first four rows) is the user's double/triple-buffer pair: **the Streamer reads the current
buffer while the BlockMover fills the next one.** Its peak is 8 reads + 8 writes = 16 accesses per SRAM clock. The
result path (the last three rows) is its own pair: the Combiner writes the current C buffer while the drain reads
the previous one.

### 2.2 Design A: 16 single-port (1RW) banks

Each bank serves **one access per SRAM clock**, read or write. Four groups of four banks. Each operand has two
slots in two different groups, so the slot being read and the slot being filled never share a bank.

```
                    1 GHz (array)                                     250 MHz (SRAM)
                                         ┌──────────────────────────────────────────────────────────────┐
  BlockMover A ──► fill next A ─────────►│ G2: banks 8..11      (A1, being filled)    4 writes / clock  │
  BlockMover B ──► fill next B ─────────►│ G3: banks 12..15     (B1, being filled)    4 writes / clock  │
                                         │                                                              │
  Streamer ◄──── A rows (2 / clk total) ◄│ G0: banks 0..3       (A0, being read)      4 reads / clock   │
  Streamer ◄──── B rows ────────────────◄│ G1: banks 4..7       (B0, being read)      4 reads / clock   │
                                         └──────────────────────────────────────────────────────────────┘
                     command c:      Streamer reads G0, G1     BlockMover fills G2, G3
                     command c + 1:  Streamer reads G2, G3     BlockMover fills G0, G1   (the buffers swap)

  every bank: exactly one access a clock at the peak; 16 accesses of 16
```

**What it gives:** double-buffered A and B at full rate, with reads and fills on disjoint banks.

**What it does not give:**
- **No room for the result path.** All 16 banks are used at the peak, so C needs its own groups (§3.5).
- **Triple buffering needs 3 groups per operand.** The three slots rotate (read i, wait i+1, fill i+2), so every
  pair of slots is at some point "read" and "fill" together. All three must be in different groups. For A and B,
  that is 6 groups (24 banks).

### 2.3 Design B: 8 two-port (1R1W) banks

Each bank serves **one read and one write per SRAM clock**, at different addresses. Two groups of four banks, one
per operand. Every slot of an operand is in that operand's group, at different indices. The Streamer uses the
read ports and the BlockMover uses the write ports.

```
                    1 GHz (array)                                     250 MHz (SRAM)
                                         ┌──────────────────────────────────────────────────────────────┐
                                         │ G0: banks 0..3   A0 │ A1 │ A2 ...    R port: Streamer A       │
  Streamer ◄──── A rows ────────────────◄│  R ►──────────────────────────────   4 reads / clock          │
  BlockMover A ──► fill next A ─────────►│  W ◄──────────────────────────────   W port: BlockMover A     │
                                         │                                      4 writes / clock         │
                                         ├──────────────────────────────────────────────────────────────┤
  Streamer ◄──── B rows ────────────────◄│ G1: banks 4..7   B0 │ B1 │ B2 ...    R port: Streamer B       │
  BlockMover B ──► fill next B ─────────►│                                      W port: BlockMover B     │
                                         └──────────────────────────────────────────────────────────────┘
  every bank: one read and one write a clock at the peak; 8 reads + 8 writes of 8 + 8
```

**Reads and fills share banks here, by construction.** The Streamer needs all 8 read ports every clock, so the fill
has to go into the same 8 banks. The separation is by **port and address**: the read port reads the current slot,
and the write port writes the next one. That is what a 1R1W macro is for. The point of "not hitting the same bank"
is that no two accesses compete for one port in one clock, and that holds here.

**What it gives:**
- double- and triple-buffered A and B at full rate, with half the banks of Design A;
- triple buffering costs only capacity (a third slot in the group), not banks.

**What it does not give:** room for the result path. All 8 read ports and all 8 write ports are used at the peak,
so C needs its own group (§3.5).

### 2.4 Side by side

```
                         Design A: 16 × 1RW              Design B: 8 × 1R1W
  operand groups         4 (A0, B0, A1, B1)               2 (A, B)
  read/fill separation   by bank (group)                  by port (and slot address)
  double buffering       yes                              yes
  triple buffering       24 banks (6 groups)              yes, capacity only
  result path (§3.5)     + 8 banks (2 groups) = 24        + 4 banks (1 group) = 12
  macro count, total     24                               12
```

The two L2 configurations the decks build, as block diagrams with each bank's size, width, clock,
ports and peak throughput (generated by `tools/visualization/l2_block_diagrams.py`):

- the default deck, 4 two-read-port banks interleaved: [`docs/img/l2-2r1w-interleaved.svg`](../img/l2-2r1w-interleaved.svg)
- the bank-group deck, Design B as built (16 × 1R1W in groups A, B, C0, C1): [`docs/img/l2-1r1w-bank-groups.svg`](../img/l2-1r1w-bank-groups.svg)

## 3. Design

### 3.1 The bank map: slots belong to groups

A slot is placed in **one group**, and its rows go **round-robin over that group's G banks**. G = 4: the per-operand
read rate. Any 4 consecutive rows of a slot then hit 4 different banks, so the Streamer's 4 rows of an operand in one
SRAM clock never meet, whatever row they start at.

```
slot s in group g, slot position p within its group (p = 0, 1, ...), row k of R rows (R = 16):
    bank(s, k)  = g · G + (k mod G)
    index(s, k) = p · (R / G) + k / G          // R must be a multiple of G
```

```cpp
// WRONG (today): slot-major interleave over all the banks. Every slot starts at bank 0, so row k of A and row k of
// B are in one bank, and the BlockMover's fill can land in a bank the Streamer is reading.
std::uint32_t bank(std::uint32_t slot, std::uint32_t row) const {
    return (slot * rows_per_slot + row) % banks;
}

// CORRECT: a slot belongs to a group; its rows go round-robin over the group's banks.
struct L2BankArch {
    enum class Macro { OneRW, OneROneW };   // 1RW: one access a clock; 1R1W: one read and one write a clock
    Macro macro;
    std::uint32_t banks;                    // 16 (1RW) or 8 (1R1W), plus the result path's (§3.5)
    std::uint32_t group;                    // G = 4: one operand stream's reads per SRAM clock
};
struct SlotPlace { std::uint32_t group, position; };   // the slot's group and its place in it

std::uint32_t bank(const SlotPlace& p, std::uint32_t row) const { return p.group * arch.group + row % arch.group; }
std::uint32_t index(const SlotPlace& p, std::uint32_t row) const {
    return p.position * (rows_per_slot / arch.group) + row / arch.group;
}
```

The deployment declares the macro, the banks and the group size. It also declares each slot's group, because the
slot-to-group map is fixed hardware. The program does not change the map; it chooses slots from it (§3.2).

### 3.2 The allocation rule: which slot a residency gets

The program already chooses each residency's L2 slot. These rules constrain that choice, with C getting its own
groups (§3.5):

**Design A (1RW, separation by bank):**
1. **The operands are in different groups.** A command's A slot and B slot never share a group.
2. **The fill is in a different group from every slot being read.** While command c reads A in group g, the next A
   is filled into a group ≠ g.
3. **Two fills in flight are in different groups.** Filling the next A and the next B into one free group would
   put both streams on the same four single-port banks. So each operand has its own pair of groups: A in G0 and G2,
   B in G1 and G3. Every stream in flight (two reads and two fills) then has a group of its own. Alternating A0/A1
   and B0/B1 on successive tiles satisfies rules 1 to 3.
4. **A reused tile stays where it is.** A reuse is stated in the program's data movement (no implicit reuse): the
   residency keeps its slot, and the alternation continues with the next new tile.

**Design B (1R1W, separation by port):**
1. **The operands are in different groups.** A in G0, B in G1, every slot of the operand in its group. That also
   keeps the two fills apart: A's fill uses G0's write ports and B's uses G1's.
2. **No other rule.** The Streamer uses only read ports and the BlockMover only write ports, so any slot in the
   operand's group works for the fill, and triple buffering is a third slot in the group.

```cpp
// WRONG: the next A tile into any free slot. With Design A it can be the group being read, and with either design
// it can be B's group.
const std::uint32_t slot = first_free_slot();

// CORRECT: the next tile into a free slot of the operand's fill group, which the rule picks. If none is free, the
// BlockMover waits for that slot's credit (the Streamer's Release), not for any slot's credit.
const std::uint32_t slot = free_slot_in(fill_group(operand, reading_group(operand)));
```

**The credits do the timing.** A fill into slot A1 starts only when A1's credit returns, which happens when the
Streamer has released A1's previous tile. So a bank is never written while it is still being read, without
polling. This is the credit-up, data-down rule, now with a bank group per slot.

### 3.3 The address sequences: one command, steady state

One command c streams a 16-row A tile and a 16-row B tile over 16 array clocks, which is 4 SRAM clocks. Rows
4t to 4t+3 of each operand are read in SRAM clock t. Meanwhile the BlockMover fills the next A and B at the peak
(no reuse).

**Design A** (A0 = G0 position 0, B0 = G1 position 0, A1 = G2 position 0, B1 = G3 position 0):

```
SRAM clock  bank:  0    1    2    3  │  4    5    6    7  │  8    9    10   11 │  12   13   14   15
   t=0            rA0  rA1  rA2  rA3 │ rB0  rB1  rB2  rB3 │ wA0  wA1  wA2  wA3 │ wB0  wB1  wB2  wB3
   t=1            rA4  rA5  rA6  rA7 │ rB4  rB5  rB6  rB7 │ wA4  wA5  wA6  wA7 │ wB4  wB5  wB6  wB7
   t=2            rA8  ...           │ rB8  ...           │ wA8  ...           │ wB8  ...
   t=3            rA12 ...      rA15 │ rB12 ...      rB15 │ wA12 ...      wA15 │ wB12 ...      wB15
                  index of rAk = k/4 in bank k mod 4      index of wAk = k/4 in bank 8 + k mod 4

   r = Streamer read of the current tile, w = BlockMover write of the next; one access per bank per clock
   command c + 1: the same table with G0 ↔ G2 and G1 ↔ G3
```

**Design B** (A0, A1 in G0 at positions 0 and 1; B0, B1 in G1):

```
SRAM clock  bank:  0          1          2          3        │  4          5          6          7
   t=0       R:   A0 r0      A0 r1      A0 r2      A0 r3      │ B0 r0      B0 r1      B0 r2      B0 r3
             W:   A1 r0      A1 r1      A1 r2      A1 r3      │ B1 r0      B1 r1      B1 r2      B1 r3
   t=1       R:   A0 r4 ...                                   │ B0 r4 ...
             W:   A1 r4 ...                                   │ B1 r4 ...
   ...
   A0 row k: index k/4;  A1 row k: index 4 + k/4   (same bank, other address, other port)
```

**The edge cases the checker must cover:**
- **A fill that runs behind or ahead of the read.** Its rows enter a different SRAM clock, but in Design A they are
  still in other banks, and in Design B on the other port. So the steady-state tables hold whatever the phase
  between read and fill.
- **A short operand** (K < 16, or h ≠ w). Fewer than 4 rows a clock: fewer accesses, never more.
- **The Streamer's read-ahead.** The Streamer keeps at least 16 requests in flight (read delay 32 array clocks). It
  issues rows in order, and any 4 consecutive rows of a slot hit 4 different banks. So the 250 MHz arbiter can serve
  4 rows of each operand every clock.
- **Reads across a command boundary.** Each operand's reads form one queue, so the last rows of command c and the
  first rows of command c+1 can share an SRAM clock. The rule that covers every boundary, at any SRAM-clock phase:
  **each operand's read stream walks its group's banks round-robin by issue slot, without a break.** Number the
  stream's issue slots n = 0, 1, 2, ..., one an array clock, counting empty slots (the padding below) as well as
  reads. The read in slot n is in bank g·G + (n mod G). The G issue slots of one SRAM clock are G consecutive
  slots, so the reads among them (G or fewer) are in different banks, wherever the SRAM clock's edges fall. A bank
  can repeat between consecutive reads around a padding gap: a 6-row tile's rows 4 and 5, then the next tile's
  rows 0 and 1, use banks 0, 1, 0, 1. Those reads are then in different SRAM clocks. Full tiles keep the walk unbroken: 16 rows end at bank G−1, and the next tile's row 0 is at bank 0. A tile
  of R rows with R mod G ≠ 0 would break it, for example 6 rows ending at bank 1 followed by row 0 at bank 0. Such a
  tile's reads are padded to a multiple of G: the Streamer leaves G − (R mod G) issue slots empty after its last
  row. That costs at most G−1 array clocks a short tile and never a bank wait. Design A has the same rule for a
  reused slot read by consecutive commands. Reads of the other group (the double buffer's swap) cannot meet the
  previous command's banks at all.

### 3.4 Validating no contention

Each L2 access is recorded as (requested clock, served clock, bank, index, port kind, client, slot, row): the SRAM
clock the request reached the L2 and the clock a port served it, the bank and index the L2 actually used. The
checks come in two kinds.

**Placement, from the program, whatever the timing.** A placement that is safe only because a fill happened to
arrive late is still wrong:

1. **The slots respect their groups.** Each slot is in the group the deployment gives it.
2. **Concurrent streams are in different groups.** For each command, take its A and B slots (the reads) and the
   fills that can be in flight during it: the Moves between the previous command's Release of the slot and this
   command's last read. Design A: all of them are in different groups. Design B: the two operands are in different
   groups. This is `l2_bank_refusal(plan)` (step 4), checked again on the record by the slots each access names.

**Accesses, from the record, clock by clock:**

3. **Per clock, per bank, per port: no more accesses than the macro allows.** 1RW: one access in total. 1R1W: one
   read and one write.
4. **Every access is where its slot and row say.** Its recorded bank and index equal §3.1's `bank(s, k)` and
   `index(s, k)`, which catches a wrong map in the L2 and not only in the formula.
5. **Every operand row the Streamer requested is served in the SRAM clock it was requested in.** Served equals
   requested: no bank wait on the feed path, which the Streamer's fixed read delay depends on.

The L-CA model counts conflicts in `BankStats::waited` by client (#891 step 4). **The pass bar is zero waits for the
Streamer's reads and the BlockMover's fills** on every rung, under both designs.

### 3.5 The result path: C needs its own banks

At the peak the operand path uses all of either design, so the result buffers cannot share those banks or ports
without contention. C has its own pair:
- The Combiner writes the current C slot at up to 1 row per array clock, which is 4 per SRAM clock.
- The drain (the BlockMover's Writeback) reads the previous C slot.
- A merge's partial is staged **before** its command fires (the Combiner reads it whole first), so it does not
  overlap that command's result writes into the same slot.

**Design A:** 2 more groups (8 banks), C0 and C1. The Combiner writes one while the drain or a staged partial reads
the other. A merge reads its partial from the slot it then writes, but at a different time, so the group is
written only after its partial read has ended. Total: 24 banks.

**Design B:** 1 more group (4 banks). The Combiner uses the write ports, and the drain and staged partials use the
read ports. A drain and a partial read in the same clock would compete for the read ports. The allocation keeps
them apart in time, or the deployment adds a second C group. Total: 12 banks (16 with a second C group).

This is decision 2 (§7).

## 4. Implementation Steps

1. **The architecture doc.** `docs/01-architecture/l2-banks.md`: the diagrams of §2 and the rules of §3, once this
   plan is decided. Link it from `memory-hierarchy-roles.md` and `kpu-architecture.md`.
2. **The deployment's L2 macro.**
   - `compute_tile.l2.sram`, in `include/sw/kpu/program/platform/deployment_spec.hpp` and
     `deployment_json.hpp`: `{ "macro": "1rw" | "1r1w", "banks", "group", "slot_groups": [...] }`.
   - The validator checks that each group can serve the read rate: `group × ports ≥ vectors per array clock ×
     (array GHz / SRAM GHz) / operands`, and that `rows_per_slot` is a multiple of `group`.
   - New decks: `tests/program/deploy/kpu_dmm_1x1_pe16_l2a.json` (16 + 8 × 1RW) and `..._l2b.json` (8 + 4 × 1R1W).
   - The current 2R1W model stays as the default until the rungs pass under both new decks.
3. **The L2's ports and map.** `include/sw/kpu/cycle/compute/l2.hpp`:
   - The macro's ports: 1RW is one access a bank a clock, read or write; 1R1W is one read and one write.
   - `bank()` and `index()` from the slot's group (§3.1), replacing `bank_skew`.
   - `BankStats::waited` stays as the conflict count by client.
4. **The allocation.** The L2 slot choice in csp-gen's emitter (`tools/csp-gen`, and the gemm generator in
   `include/sw/kpu/program/csp/gen/`) follows §3.2.
   - A planning check in `include/sw/kpu/cycle/system/run_distributed.hpp`, `l2_bank_refusal(plan)`, refuses a
     program whose operands share a group, or (Design A) whose fill group is a group being read. csp-gen runs it, as
     it runs `receiver_refusal`.
5. **The access record.** Decided in step 5's PR: the aflow record's `banks` stream (version 6, #390) is the record.
   It already holds each access as the L2's observer reports it (requested and served clock, bank, port kind,
   client, slot, row), with the group map in the manifest. So there is no second record and no `l2_bank_check.py`:
   `tools/trace/aflow_check.py` checks §3.4 on it.
   - Invariant 1 and 4's bank: A22, with `slot_groups`. Invariant 3: A20.
   - Invariant 2: A30, each gemm's A and B slots in different groups.
   - Invariant 5 and the pass bar: A31, every Streamer read and every fill served in the clock it was requested in.
   - Invariant 4's index is not in the record. `test_cycle_l2_bank_groups` checks the L2's index map (every
     (bank, index) once).
   - The self-tests (`test_aflow_check.py`) break a clean record for each.
6. **The rungs under both designs.** Rungs 1 and 2 (`tests/program/csp2/`) at L-CA on both decks: values match L-B,
   zero Streamer and fill waits, and their clocks recorded in the README.
   Built for Design B, the design decided: `tests/program/csp2/*_l2b.csp`, each written for
   `kpu_dmm_1x1_l2b.json`, pass A30 and A31 on their records, and the README records their clocks beside the 2R1W
   deck's (491 → 462, 624 → 624, 1896 → 1911). l2acc's 15 clocks are its partials read at a group's rate, 1 row an
   array clock, the result path's. Design A has no deck, since it was not chosen.
7. **The view.** An L2 bank lane per bank, read and write port, per SRAM clock, in the PE-array view or the
   tile-flow view: the tables of §3.3 drawn from the record.

## 5. Verification

All from the repository's root.

```bash
# The map and the macros: each slot's rows in its group, round-robin; the ports per macro
(cd build && ctest -R test_cycle_l2_bank --output-on-failure)

# The allocation refuses a program whose operands share a group, or (1RW) whose concurrent streams share a group
(cd build && ctest -R "csp_gen.*bank|run_distributed.*bank" --output-on-failure)

# Every rung on both decks: L-B's values, zero feed and fill waits, each record checked
for deck in l2a l2b; do
  for rung in matmul_int8_32x16x32_t16_pe16 matmul_int8_32x64x32_k64_pe16 matmul_int8_32x64x32_t16_pe16_l2acc; do
    ./build/tools/kpu-run/run --program tests/program/csp2/$rung.csp \
        --deploy tests/program/deploy/kpu_dmm_1x1_pe16_$deck.json --level cycle-accurate --run-dir build/runs/$deck/$rung \
        --aflow on &&
    python3 tools/trace/aflow_check.py build/runs/$deck/$rung/aflow || echo "FAILED: $rung on $deck"
  done
done   # every record PASS with A30 and A31 checked, no FAILED line (step 5: the record is aflow's banks stream)
```

**Expected outcomes:**
- On every rung and both decks, the Streamer's reads and the BlockMover's fills wait **0** SRAM clocks for a bank.
- The values match L-B's.
- The clocks are at most today's (499, 644 and 1936). A conflict-free feed cannot be slower, so a higher count is a
  bug to find.
- The checker's self-tests fail each invariant on a broken record.

## 6. Key Invariants

1. **A slot belongs to one group.** Its row k is in bank `g·G + k mod G`, at index `p·R/G + k/G`. No two rows of any
   slots share a bank row.
2. **The operands of a command are in different groups.**
3. **Design A: every stream in flight has a group of its own.** A command's two reads and the fills in flight
   during it are in four different groups, by placement and not by timing.
4. **Design B: a bank's read port serves only reads, and its write port only writes,** one each per clock.
5. **The Streamer never waits for a bank.** Its reads are served in the SRAM clock they are requested in. Each
   operand's stream walks its group's banks round-robin by issue slot, padding included, across command boundaries
   too, so the reads of one SRAM clock are in different banks (§3.3).
6. **A fill starts on its slot's credit,** which the Streamer's Release returns. The credit separates a slot's write
   from its reads in time, and the group separates them in space.
7. **Every level computes L-B's values.** A placement moves rows between banks and never changes a value.

## 7. Decisions for review

1. **Which design becomes the default deck:** A (24 × 1RW) or B (12 × 1R1W). **Recommendation: B.** It needs half
   the macros, and triple buffering costs capacity rather than banks. The 1R1W macro's area per bit is the price;
   the RTL team's macro data should settle it.
2. **The result path's banks:** its own groups (§3.5, as recommended), or shared with the operand groups when fills
   are below their peak. Sharing saves banks but brings contention back whenever the fill is at its peak (no reuse).
3. **The power-of-two bank count** (esg#14). 24 and 12 are not powers of two. Group addressing does not need one
   (the bank is the group's base plus k mod G), but the rule exists for the RTL's decoder. Keep it (32 or 16 banks),
   or relax it for grouped L2s.
4. **Triple buffering in Design A:** 6 operand groups (24 banks before C), or triple-buffer only the operand that
   is not reused.
