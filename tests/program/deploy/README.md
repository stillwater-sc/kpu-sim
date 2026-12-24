# Deployment spec fixtures

Checked-in `.json` deployment specs that CI **loads** (#282 increment 1).

| File | Role |
|---|---|
| `canonical_single.json` | the **canonical** form of the default single-device deployment; compared **byte for byte** |
| `adr_checkerboard16.json` | ADR 0002 §3.5's example **verbatim**, in its flat spelling |
| `two_devices.json` | a **two-device** deployment: the naming map spans it, `run()` refuses it |
| `kpu_s1_combiner.json` | S1 with a **Combiner** that runs every vector operation, the scale and the block formats among them: what a requantized or block-format program needs from a file (#427) |
| `kpu_s1_combiner_128x64.json` | `kpu_s1_combiner.json` on S1's original **128 x 64** fabric (8192 MACs a cycle). `kpu_s1.json` and `kpu_s1_combiner.json` are square, 64 x 64, as #941 requires of the default; this deck keeps a fabric whose rows and columns differ, so a reader that swaps them is caught (`test_deployment_spec`, `test_cycle_pe_array`). The mesh decks refuse a non-square array, so it stays a flat deck |
| `kpu_dmm_1x1.json`, `kpu_dmm_2x2.json`, `kpu_dmm_4x4.json` | **DMM meshes**, written as the **hierarchical SoC spec** (#604, #635; `docs/plans/distributed-csp-programs.md`). The levels are SoC, cluster, sub-cluster and resource. A `cluster` (one per node, the same for every node) is an `l3_tile` and a `compute_tile`. The `l3_tile` holds the capacity, the banks and their ports, and the 8 BlockMovers that drive the NoC and the L2 traffic, plus the NoC and L2 ports. The `compute_tile` holds the L2, the Streamers, the L1, the fabric and the Combiner. `noc` is the NoC cluster. `memory` carries the controllers, the DRAM, the DMA engines and the periphery ring. The flat fields (`compute_tiles`, `l3`, `movers`, ...) are derived from the hierarchy and refused when written. The 1x1 has one controller; the 2x2 spreads its 2 controllers evenly, with 2 DMA engines each (P1 takes one engine per input edge node, #608); the 4x4 places its 8 with `mc_after_port` |
| `kpu_dmm_1x1_pe16.json`, `kpu_dmm_4x4_pe16.json` | `kpu_dmm_1x1.json` and `kpu_dmm_4x4.json` with a **16 x 16 fp32 PE array**: a 16 x 16 tile fills the array. Their L2 row is the array's side of fp32 operands, 64 bytes, and their slots are **256 rows** (the default is 64), so a long K sequence's vectors fit a slot. They were int8 until #941 tied the row to the array: a 16 x 16 int8 array would need 16-byte rows, under the 64-byte beat, so the int8 rungs (`csp2/matmul_int8_32x16x32_t16_pe16.csp` and the rest) run on `kpu_dmm_1x1.json` |
| `kpu_dmm_1x1_pe4.json` | `kpu_dmm_1x1.json` with a **4 x 4 int8 PE array** (#993): its L2 row is the array's side of int8 operands, **4 bytes**, a sixteenth of the 64-byte beat, which the BlockMover writes one row a mover clock (the KPU's). Its L2 has **8 banks**, so it drains the int32 result rows (4 L2 rows each) of short K passes; with 4, the Combiner's result FIFO overflows. `csp2/matmul_int8_8x8x16_t4.csp` runs on it at L-CA (`kpu_run_aflow_pe4`) |
| `kpu_dmm_1x1_s1.json` | one node with S1's capacities (128 L3 slots, 16 L2 slots, 2 Streamers) on a **128 x 128 int8 array**, its L2 row 128 bytes. #941 made a mesh's array square (its side the L1 stream buffers' depth). S1's flat decks are 64 x 64 since then; its original 128 x 64 fabric is `kpu_s1_combiner_128x64.json` |
| `kpu_dmm_1x1.json`, `kpu_dmm_2x2.json`, `kpu_dmm_4x4.json`: their slots | **256 L2 rows** of 64 bytes and **16 KiB L3 slots** (#941): a slot holds the 64 x 64 int8 array's whole int32 result tile, each 256-byte result row over 4 consecutive L2 rows. The row stays the array's side of int8 operands |
| `kpu_dmm_1x1_fp32.json`, `kpu_dmm_4x4_fp32.json` | the 64 x 64 decks with an fp32 MAC: their L2 row is 256 bytes, 64 fp32 operands (#941) |

**The data path is fixed at design** (#941, `docs/01-architecture/kpu-execution-model.md`, "The Static Data Path"):
a mesh deck's array is square, and its L2 row (`compute_tile.l2.row_bytes`) is the array's side of its MAC's
operands. Reading a deck refuses any other row. To run another number system, `set_mac` moves the row with the MAC;
no test sets a row on its own.

## Why two, and why they are checked differently

`canonical_single.json` is the format's own output, so it is compared byte for byte. That
check is deliberately strict and will fail on any change to the canonical form — which is
the point: a deployment digest is part of a run's identity (design note §4), so the bytes
have to be a stable function of the spec. It also pins the **default machine**, so a drifting
default is caught here rather than as a moved makespan somewhere else.

`adr_checkerboard16.json` is the ADR's example, unmodified. It is **not** byte-compared,
because it cannot be: `"engines": 4` is an integer literal where `bytes_per_cycle` is a
double, and no single writer reproduces both spellings. What is asserted instead is that it
**loads**, that it means the machine the ADR describes, and that normalizing it is
**idempotent** — rewritten once, stable thereafter.

Keeping it verbatim is the point of having it: someone will paste §3.5's example, and a
format that refused the spelling its own authority document shows would make the
documentation a trap. Its flat form (no `"devices"` array) and its `"burst"` key are both
accepted for that reason and canonicalized on the way out.

## Why a two-device fixture exists when nothing can run it

The naming map is multi-device **on purpose** — the backdoor (#284) needs every resource
addressable across devices, and retrofitting a device axis later is a format migration. But
multi-device *execution* does not exist, and `VirtualPlatform::run()` refuses it rather than
scheduling device 0 and ignoring the rest: `device_view()` and `unmodelled_fields()` both look
at device 0, so a silent run would be a deployment described and a machine run that are not the
same machine.

So this fixture is exercised from both sides: the map resolves every resource on both devices,
and `kpu-run --deploy two_devices.json` exits 2 with the device count in the message. Naming a
resource and executing on it are different capabilities, and the fixture is where that
distinction is checked rather than asserted in prose.

## The fabric

`fabric: {pe_rows, pe_cols}` is ONE compute tile's systolic array, and `pe_rows * pe_cols` must
equal `macs_per_cycle` (one MAC per PE per cycle). It is not `array`, which is the grid of compute
tiles. `kpu_s1.json` and `kpu_s1_combiner.json` declare 64 x 64 (128 x 64 from 2026-10-16 until #941 made the
default array square); `kpu_s1_combiner_128x64.json` keeps 128 x 64; the other fixtures declare none, so
L-T1 times their calls as one leg each, as before
(`docs/plans/l2-reuse-and-fabric-pipeline-view.md` step 2).

## The bytes are the evidence

`tests/program/deploy/*.json` is marked `-text` in `.gitattributes`, so git never converts
line endings here. Without it a Windows checkout rewrites every LF as CRLF and the
byte-comparison fails there and nowhere else — the failure that cost `#299` several CI
rounds on the trace corpus (then the L0 corpus). Verified by converting the fixture locally and watching exactly
that assertion break.

## Regenerating

`canonical_single.json` is `to_json(DeploymentSpec{})`. Before regenerating, answer the same
question the tile-op trace corpus asks: **is the change to the canonical form intentional?** A
regenerated fixture always passes, because the code that writes it is the code that reads it.
