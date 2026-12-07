# Version-6 record fixtures

`records.tar.gz` holds 26 version-6 records, 19 `.dflow` and 7 `.tflow`. They are the inputs of the
version-6 readers' tests:
- `dflow_check` and `dflow_diff`;
- `tflow_check` versions 4 to 6;
- the version-6 code of the domain-flow, occupancy and tile-flow viewers;
- the debug server's domain-flow links.

Each directory whose tests read the records unpacks its own copy (`extract_v6.cmake`), so a ctest run in that
directory includes its setup:

| Directory | Setup test | Copy | Fixture |
|---|---|---|---|
| `tests/` | `v6_fixtures_extract` | `<build>/tests/v6_fixtures/` | `v6_records` |
| `tools/kpu-run` | `v6_fixtures_extract_kpu_run` | `<build>/tools/kpu-run/v6_fixtures/` | `v6_records_kpu_run` |
| `tools/debug-server` | `v6_fixtures_extract_debug_server` | `<build>/tools/debug-server/v6_fixtures/` | `v6_records_debug_server` |

## Why they are checked in

`kpu-run`'s flat path was kpu-sim's only producer of version-6 records. It retires in the one-format
migration's M3d-2b (`docs/plans/parametric-domain-flow-program.md` §4.1), and every program now runs as `csp 2`,
which writes version 7. The readers stay: the RTL writes version-6 `.dflow`, and a reader's version-6 support
retires on purpose, with its tests, and not because its producer went away. Decided 2026-12-06.

As plain files, the records would add 250 MB to every working tree: the `.tflow` level-of-detail pyramids
(`lod.bin`) are most of it. Compressed, they come to 3.4 MB.

## Where they came from

`kpu-run` wrote them at `b1d804b3`, the merge of M3d-2a, by the tests in `tools/kpu-run/CMakeLists.txt` that
produced them then. The programs are the corpus's and `tests/program/csp/`, or programs `kpu-csp-gen` wrote. The
deployments are `tests/program/deploy/`. Those flat programs were deleted with the flat format (the one-format
migration, M6-5); the carried ones are in `tests/program/csp2/`, translated, and git history holds the originals.

| Record | Program, deployment, options |
|---|---|
| `csp_matmul_48x48x48_t16.dflow`, `csp_lu_64_t16.dflow` | corpus program, `--level behavioral --dflow` |
| `csp_linear_64_t16_relu.dflow` | `linear_64_t16_relu.csp`, `kpu_s1.json`, `--level block-sequential --dflow-values all --dflow` |
| `csp_matmul_relu_retain_32_t16.dflow`, `csp_bias_inherit_32_t16.dflow` | `tests/program/csp/<name>.csp`, `kpu_s1.json`, `--level behavioral --dflow` |
| `csp_matmul_relu_retain_32_t16.tflow`, `csp_bias_inherit_32_t16.tflow` | the same programs, `kpu_s1.json`, `--tflow` |
| `csp_matmul_int8.dflow` | `matmul_int8_16_t4_bias_row.csp`, `kpu_s1.json`, `--level block-sequential --dflow-values all --dflow` |
| `csp_reference.dflow` | `kpu-csp-gen --algo matmul --size 512 --tile 64 --l3 17`, `kpu_s1.json`, `--level block-sequential --dflow` |
| `csp_staged.dflow`, `csp_staged.tflow` | `kpu-csp-gen --algo matmul --size 256 --tile 64 --l3 17 --stage-a`, `kpu_s1.json`, `--level block-sequential` |
| `csp_l2acc.dflow`, `csp_l2acc.tflow` | `kpu-csp-gen --algo matmul --size 64 --tile 16 --l3 16 --dataflow ws --init bias`, `kpu_s1_combiner.json`, `--level block-sequential` |
| `timed_l2acc_lt1.dflow`, `timed_l2acc_lca.dflow` | the same L2-accumulator program, `kpu_s1_combiner.json`, `--level all --dflow-lt1 --dflow-lca` |
| `timed_linear_lt1.dflow`, `timed_linear_lca.dflow` | `linear_64_t16_relu.csp`, `kpu_s1.json`, `--level all --dflow-lt1 --dflow-lca` |
| `timed_lu_lt1.dflow` | `lu_64_t16.csp`, `kpu_s1.json`, `--level block-sequential --dflow-lt1` |
| `timed_sample_lca.dflow` | `tools/trace/dflow_rtl_sample.py --program-out`'s program, `kpu_s1.json`, `--level all --dflow-lca` |
| `standalone_lb.dflow`, `standalone_lt1.dflow` | `standalone_tile_8_t4.csp`, `kpu_s1.json`, `--level block-sequential --dflow --dflow-lt1` |
| `csp_cut.dflow` | `matmul_48x48x48_t16.csp`, `--level behavioral --dflow --dflow-limit 50` (a record cut at 50 steps) |
| `csp_streamed.dflow` | `tests/program/dflow/streamed_lowest.csp`, `kpu_s1.json`, `--level block-sequential --dflow --dflow-values C[0,0]` (with L-T1's overlay) |
| `csp_t4.tflow` | `kpu-csp-gen --algo matmul --size 512 --tile 64`, `kpu_t4.json`, `--level block-sequential --tflow` |
| `csp_t64.tflow` | `kpu-csp-gen --algo matmul --size 128 --tile 32`, `kpu_t64.json`, `--tflow` |
| `csp_linear.tflow` | `linear_64_t16_relu.csp`, `kpu_s1.json`, `--tflow` |

## Changing them

Do not regenerate them: their producer is gone. A reader that changes how it reads version 6 is tested against
these records as they are. When a reader's version-6 support retires, its tests go, and so do the records only
those tests read.
