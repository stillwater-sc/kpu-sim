# Checked-in csp 2 programs

The programs the one-format migration carries, in the one program format, `csp 2`
(docs/plans/parametric-domain-flow-program.md §4.1, M5-3a). Each was translated once from its
`csp 1.1` original by `csp::translate_flat`, and opens with a comment naming that original. The originals and the
translator were deleted with the flat format (M6-4, M6-5); these files are the programs now.

| File | Original (deleted) |
|---|---|
| `matmul_48_stage_a.csp` | `examples/program/matmul_48_stage_a.csp` |
| `linear_64_t16_relu.csp`, `lu_64_t16.csp`, `matmul_32x32x32_t16.csp`, `matmul_48x48x48_t16.csp` | `tests/program/corpus/` |
| `matmul_6x4x8_t2x2x4.csp`, `matmul_7x5x6_t3x2x4.csp` (rectangular tiles), `matmul_int8_16_t4_bias_row.csp` | `tests/program/csp/` |
| `streamed_lowest.csp` | `tests/program/dflow/` |
| `matmul_int8_4.csp`, `matmul_int8_8_t4.csp`, `matmul_int8_nested_acc.csp` | `tests/program/tilecmd/` |
| `lu_4_t2.csp`, `lu_4_t4.csp`, `lu_6_t2.csp`, `lu_6_t4.csp`, `lu_32_t16.csp`, `lu_48_t16.csp`, `lu_64_t32.csp` | `kpu-csp-gen --algo lu` (the flat generator, now retired), at the trace fixtures' sizes |

`matmul_int8_4_preload.csp` is `matmul_int8_4.csp` with its operands preloaded (#1057): `preload A[0,0] to l3[0]:0
reads 1;` and B's, no load channel and no loads, so the DMA engine only stores C. Written by hand.

Two files are written by `kpu-csp-gen`, not translated: `matmul_int8_32_t16_l2b1.csp` and
`matmul_int8_32_t16_l2b2.csp` (#879), the same 2 x 2 x 2-tile int8 gemm with one round of L2 slots and with two.
The array schedule view's tests run them at L-CA, and each names the command it writes it with.

`matmul_int8_32x16x32_t16_pe16.csp` is the first rung of tile pipelining on the array: C[32,32] = A[32,16] B[16,32] as
four 16 x 16 output tiles, one gemm each. It was written for `deploy/kpu_dmm_1x1_pe16.json` when that deck was a
16 x 16 int8 array, so the tile and the array were the same size and the four tiles streamed through the whole array
one after another. Written by `kpu-csp-gen`, with the command in its header. Since #941 a 16 x 16 array is fp32 (its
L2 row is the array's side of its operands, 16 x 4 bytes), and the int8 rungs run on `deploy/kpu_dmm_1x1.json`, a
64 x 64 int8 array whose 64-byte L2 row holds a lane of 64: see the end of this section.

Rung 2 is C[32,32] = A[32,64] B[64,32] on the same array, twice:
- `matmul_int8_32x64x32_k64_pe16.csp`: four gemms, one per C tile, each reducing K = 64 in the PEs (A tiled 16 x 64,
  B 64 x 16), written by `kpu-csp-gen --tile-k 64` (#887).
- `matmul_int8_32x64x32_t16_pe16_l2acc.csp`, written by `kpu-csp-gen`: 16 x 16 tiles with the K loop outermost, so
  each of 16 gemms' partials leaves the array and the Combiner merges k = 1..3 into its L2 slot.

At L-CA the first took 931 clocks on the 16 x 16 array (644 before the lanes were as deep as the array, 756 before
one vector an L2 row: see below), and takes 644 on the 64 x 64 one; the second takes 1936,
each merge waiting about 128 clocks for its staged partial. (Rung 1 takes 499, its tiles 17 clocks apart under the
exact drain rule, #890. That rule let the second's first four tiles interleave their results, and their rows queue
at the L2's banks, which take about three a bank clock when two tiles' rows meet. So its B tile's slot came back
later, and it took 1936 where the RTL's rule gave 1887.)

With the receiver steering results by their phase bit (#891 step 2), all three keep L-B's values and their clocks,
499, 644 and 1936: the bit changes what steers a result, not when it moves. `kpu_run_rung_*` (tools/kpu-run) pins each.

With the L1 lanes as deep as the array (`docs/plans/block-algebra-programs.md` §3.1, step 1a), each k64 command's
sequence of 4 tiles streams into each lane as 4 vectors of 16, one a tile, one L2 read each, 16 clocks apart, where
it was one read of the whole row. So the k64 rung's operand tiles stay in their L2 slots until their last vector is
read, 48 clocks later than before, and with two slots an operand the next tile's Move waits for them: 756 clocks,
not 644. Its Writebacks and the Streamer's reads also meet at the banks for longer (the table below). The t16 rungs'
commands consume one tile each, one vector a lane, and keep their clocks.

With one vector an L2 row (step 1b, decisions A12 and A13), lane m's vector v is the slot's row 16v + m, a 64-byte
row holding 16 int8 elements and zeros. A t16 tile is still 16 rows, and the t16 rungs keep their clocks. A k64
operand tile, 16 lanes of 4 vectors, is now 64 rows where it was 16, so the BlockMover writes 4 times as many rows
to fill it. Today's L2 takes them at about 2 KPU clocks a row: each mover's crossing into the 250 MHz L2, and 4
banks of one write port each, shared by the A and B fills. The second command waits for its tiles (each Move about
130 clocks), and the rung takes 931 clocks, not 756. A deeper crossing alone gives 876, the fills then waiting at the
banks. The fill rate is the bank plan's to size (`docs/plans/l2-bank-architecture.md` §2.1: up to 4 fills an SRAM
clock per operand, in bank groups of their own); 1b keeps today's banks (A14).

On the 64 x 64 int8 array (#941: the L2 row is the array's side of its operands, 64 bytes of int8), a k64 lane of
64 elements is one vector and one row, so the operand tile is 16 rows again, and the rung takes 644 clocks: the
fills no longer wait. The t16 rungs keep their clocks, 499 and 1936. The paragraphs above are the 16 x 16 history.

With the BlockMover's second tile buffer (`include/sw/kpu/cycle/compute/block_mover.hpp`), a mover reads the next
Move's tile from L3 while it writes the current one's rows into L2, so a Move no longer waits for the one before it to
end before its L3 read starts. Rung 1 took 496 clocks, not 499, and l2acc 1891, not 1936. The k64 rung kept 644.
Every rung keeps L-B's values.

Each mover's crossing into the L2 now has as many entries as its round trip holds (`mover_crossing_entries` in
`block_mover.hpp`). A row waits up to 2 L2 edges (8 KPU clocks) to be seen and its credit 2 KPU clocks to come back,
so it takes 10 entries, where 4 held a mover to half a row a clock. A mover filling alone now writes a row a clock, and
the L2's write ports, one row a clock for both fills, are what bound A and B together. Rung 1 takes 491 clocks, k64
624 and l2acc 1896. On l2acc the faster fills meet the Combiner's rows at the banks more often, and it is 5 clocks
slower.

The L2's bank placement, measured on the rungs (#891 step 4; `docs/plans/result-path.md` §3.4;
`test_cycle_l2_bank_placement` pins the numbers). Every L2 slot starts at bank 0 today: slot s's row k is in bank
k mod 4. The other placement starts slot s at bank s mod 4. The values are L-B's both ways. Bank conflicts are L2
clocks a request waited for its bank's port; write waits are KPU clocks a whole row waited in the receiver's FIFOs.

| program | base bank | KPU clocks | bank conflicts (banks 0-3) | of them, result rows | Combiner write waits |
|---|---|---|---|---|---|
| rung 1 (`32x16x32_t16_pe16`) | 0 | 491 | 31 (7 3 3 18) | 20 | 17 |
| | s mod 4 | 491 | 34 (2 3 8 21) | 19 | 15 |
| rung 2, k64 | 0 | 624 | 2 (0 2 0 0) | 0 | 0 |
| | s mod 4 | 624 | 2 (1 0 1 0) | 0 | 0 |
| rung 2, l2acc | 0 | 1896 | 130 (47 18 35 30) | 20 | 17 |
| | s mod 4 | 1891 | 126 (30 13 29 54) | 19 | 15 |

On l2acc, the base-0 conflicts are mostly the BlockMover's writes (90), and bank 0 holds 47 of the 130. The skew
spreads them over the banks, but the total barely falls. The result rows' conflicts barely move (20 to 19): two
tiles' rows reach the L2 at up to one a KPU clock, which is the L2's whole write capacity (4 banks, 1 write port
each, at 250 MHz). Whichever bank a row goes to, it meets another write there. The skew leaves rung 1 at 491 clocks
and gains 5 on l2acc (0.3%), so the measurement does not ask for a placement change. The cost that remains is the write
capacity at the interleave's peak, which the plan keeps fixed (decision 3).

On k64 (one vector an L2 row), both placements leave 2 conflicts, both the Writebacks' reads (bank 1 at base 0,
banks 0 and 2 at s mod 4). The Streamer's A and B reads and the BlockMover's writes wait for no bank, and the run
keeps its read delay (no L1Fault).

This measures today's model: 4 banks with 2 read ports and 1 write port each. The second read port is why the
Streamer's A and B rows never conflict, even though row k of each is in bank k mod 4. Such a bank is not a 250 MHz
macro we would build. `docs/plans/l2-bank-architecture.md` designs the L2 from real macros: 16 single-port banks,
or 8 two-port (1R1W) banks. There, a slot belongs to a bank group, and the operands and their fills are placed
apart.

Design B is decided (2027-01-01) and its L2 is built: `kpu_dmm_1x1_l2b.json` has 16 two-port banks, one read and
one write a bank a clock, in groups of 4. Slots 0-1 are group A, 2-3 group B, 4-5 group C0 and 6-7 group C1, so
slot s's row k is in bank 4·(s / 2) + k mod 4. These rungs already put A in slots 0-1, B in 2-3 and C in 4-7.
`test_cycle_l2_bank_groups` pins the numbers, and the values are L-B's on both decks:

| program | KPU clocks, 4 x 2R1W | KPU clocks, 16 x 1R1W in groups | bank conflicts, 4 x 2R1W | bank conflicts, in groups |
|---------|---------------------:|--------------------------------:|--------------------------|---------------------------|
| 8x8x16 t4 | 1057 | 1065 | 9: mover writes 9 | 2: partial reads 2 |
| 32 t16 l2b2 | 667 | 591 | 89: mover writes 87, writeback reads 2 | 4: writeback reads 4 |
| k64 | 624 | 624 | 2: writeback reads 2 | 4: writeback reads 4 |
| l2acc | 1896 | 1944 | 130: mover writes 90, result writes 20, partial reads 15, writeback reads 5 | 61: partial reads 40, result writes 16, writeback reads 5 |

In groups, no Streamer read and no fill waits for a bank on any rung: the plan's bar for the operand path
(§3.4). l2b2 is 76 clocks faster, because its two fills no longer share 4 write ports. The conflicts left are
all on the result path. C's slots 4-5 are both in C0, so a merge's partial read, the Combiner's writes and a
Writeback can meet in one group of one read port a bank. That is why l2acc is 48 clocks slower. Placing a merge's
tiles in C0 and C1 alternately is the allocation's job (the plan's step 4). A program whose A and B share a group
(the single-tile rungs put A in slot 0 and B in slot 1) is refused before it runs, because one group serves 1 of
the 2 rows an array clock the two operands need.

The generator now does that allocation (the plan's step 4). On a deck with groups, `kpu-csp-gen` takes A's slots
from group A, B's from group B, and the accumulators from C0 and C1 alternately (slots 4, 6, 5, 7), with the
init and the epilogue's vectors after them. The same gemms, each written for its deck:

| gemm | KPU clocks, 4 x 2R1W | KPU clocks, 16 x 1R1W in groups | bank conflicts in groups | on another stream's access |
|------|---------------------:|--------------------------------:|--------------------------|---------------------------:|
| 4, tile 4 | 148 | 144 | 0 | 0 |
| 32, tile 16, `--l2-buffers 1` | 867 | 824 | 16: writeback reads 4, partial reads 12 | 0 |
| 32, tile 16, `--l2-buffers 2` | 667 | 591 | 4: writeback reads 4 | 0 |
| k64 | 624 | 624 | 4: writeback reads 4 | 0 |
| l2acc | 1896 | 1911 | 40: writeback reads 4, partial reads 36 | 0 |

No stream waits for another stream's access. The l2acc file above, with C in slots 4-7 in order, had 12 such waits.
The conflicts left are each read's own rows: a partial or a Writeback asks for a tile's 16 rows at once, and its
group's 4 banks serve them 4 a clock. That rate is why l2acc is still 15 clocks slower than on 2R1W banks, whose 8
read ports serve a partial in half the clocks. `test_cycle_l2_bank_groups` pins these numbers.

Rungs 1 and 2 on the grouped deck (the plan's step 6) are three files, each written by `kpu-csp-gen --target
tests/program/deploy/kpu_dmm_1x1_l2b.json`: `matmul_int8_32x16x32_t16_l2b.csp`, `matmul_int8_32x64x32_k64_l2b.csp`
and `matmul_int8_32x64x32_t16_l2acc_l2b.csp`. Each is its `_pe16` file's gemm, with the slots chosen from the
groups. At L-CA:

| rung | file written for 4 x 2R1W, on it | file written for the groups, on them | Streamer and fill waits, in groups |
|------|---------------------------------:|-------------------------------------:|-----------------------------------:|
| 1 | 491 | 462 | 0 |
| 2, k64 | 624 | 624 | 0 |
| 2, l2acc | 1896 | 1911 | 0 |

Every level computes L-B's values on each. Each grouped run's aflow record passes `aflow_check.py` with A30 (each
gemm's A and B in different groups) and A31 (no Streamer read or fill waits for a bank): the ctests
`aflow_check_l2b_*`. `test_cycle_l2_bank_groups` pins the clocks.

Rung 1 is 29 clocks faster in groups, because its fills and the Combiner's result writes no longer meet at 4
banks. l2acc is bound by its merge chain, not by the feed. Its commands wait 1386 of its 1911 clocks for their
result slot, because each merge needs the previous k's partial back in L2 and then read whole. A group reads a
partial at 4 rows an SRAM clock, which is 1 row an array clock, the result path's rate. The 2R1W banks read it at 8,
but only because each bank has two read ports, which no 250 MHz macro has. That is the 15 clocks: with a second
read port a bank in groups (measured, not a deck: no such macro), l2acc takes 1816, faster than on the 2R1W banks,
since its fills no longer wait there either. k64, which
reduces K in the PEs, is the fix for that program, and it takes 624 clocks on both decks.

Everything else the generator makes, it now makes natively as csp 2, except LU. LU stays as these files until a
native csp 2 LU generator (v0.11.0; decided 2026-12-06).

`test_csp2_files` checks every file:
- it reads, prints back the same program, passes the checker on `kpu_dmm_1x1_s1.json` (D0-D4), and its tile-op trace
  replays to L-B's values.

Until M6-1, it also checked each was exactly its original's translation, computing the original's values word for
word. Edit these files as csp 2.
