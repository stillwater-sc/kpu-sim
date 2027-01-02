# The aflow spec record

`os_8x8x16_t4.tar.gz` holds kpu-sim's cycle-accurate record of one program, `os_8x8x16_t4/aflow/` and its
`dflow/`. It is the record the RTL's must reproduce (#390 step 6c). kpu-sim leads the RTL: the architecture
simulator proves the machine first, and the RTL implements it. So until kpugen writes an aflow, kpu-sim's own
record is the reference, not a hand-written imitation of an RTL record. Decided 2026-12-23.

## What it records

| | |
|---|---|
| Program | `tests/program/csp2/matmul_int8_8x8x16_t4.csp`: C[8,8] int32 = A[8,16] · B[16,8], int8, in 4 × 4 tiles |
| Deployment | `tests/program/deploy/kpu_dmm_1x1_pe4.json`: one node, a 4 × 4 int8 array, output-stationary, 4-byte L2 rows and 8 L2 banks |
| Run | `kpu-run --level cycle-accurate --aflow on`: 1094 KPU clocks, every tile L-B's |
| Checks | `aflow_check.py` and `dflow_check.py` pass |
| Producer | `kpu-run 0.10.0-dev179+e9d06ab4`, re-recorded for the BlockMovers' crossings into and out of the L2, sized for their round trip (10 entries, were 4): C[0,0]'s writeback reads its rows from the L2 up to 12 ns sooner, and the run ends in 1094 clocks, not 1098 |

The 4 × 4 tiles fill the 4 × 4 array. Its L2 row is its side of int8 operands, 4 bytes, a sixteenth of the
64-byte beat: the BlockMover writes it one row a mover clock (#993). The first record, before #993, ran the
tiles on the 64 × 64 array, as a 4 × 4 int8 array could not be configured then. kpu-sim's cycle-accurate
machine runs output-stationary schedules only, so the record is OS. Weight- and input-stationary records follow in #992.

## How it is used

`tools/kpu-run/CMakeLists.txt` unpacks it (`aflow_spec_extract`, with `tests/fixtures/v6/extract_v6.cmake`) and:
- checks it (`aflow_check_spec`);
- runs the program afresh (`kpu_run_aflow_spec_fresh`) and joins the two (`aflow_diff_spec`). `aflow_diff.py`
  exits 0 only when they are the same to the picosecond;
- draws both on the occupancy page (`occupancy_aflow_spec`), the spec and the fresh run overlaid.

To compare an RTL record against the spec:

```bash
python3 tools/trace/aflow_diff.py <build>/tools/kpu-run/aflow_spec/os_8x8x16_t4/aflow <rtl>/aflow
python3 tools/visualization/occupancy/pack.py <build>/tools/kpu-run/aflow_spec/os_8x8x16_t4/dflow \
    --aflow <build>/tools/kpu-run/aflow_spec/os_8x8x16_t4/aflow --aflow-b <rtl>/aflow -o spec_vs_rtl.html
```

## When `aflow_diff_spec` fails

The machine has changed what this program does, or when it does it. If the change was not intended, it is a
bug: fix the machine, not the spec. If it was intended (a timing change in the cycle core), re-record the spec
in the same PR and say in the PR why the spec moved:

```bash
build/tools/kpu-run/kpu-run --program tests/program/csp2/matmul_int8_8x8x16_t4.csp \
    --deploy tests/program/deploy/kpu_dmm_1x1_pe4.json --level cycle-accurate --run-dir <tmp>/os_8x8x16_t4 --aflow on
tar --sort=name --mtime='2026-12-23 00:00Z' --owner=0 --group=0 --numeric-owner -C <tmp> \
    -cf - os_8x8x16_t4/dflow os_8x8x16_t4/aflow | gzip -n -9 > tests/fixtures/aflow_spec/os_8x8x16_t4.tar.gz
```

Then update the producer and the clock count above. The same command run twice writes the same bytes, except
the producer string in the manifest, which names the build's commit.
