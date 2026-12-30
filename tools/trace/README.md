# KPU Record Checkers

Python checkers for the simulator's records, standard library only. Each exits **0** when every
invariant holds, **1** when one is violated (parse the violations and fix the root cause), and
**2** when the record cannot be read (there are no violations to parse: fix the recording or the
path). Each has a self-test that breaks a clean record and sees every check fail.

| Checker | Record | Self-test |
|---------|--------|-----------|
| `mflow_check.py` | `.mflow`, the memory side: bursts, DRAM commands, requests, buffers, waits | `test_mflow_check.py` |
| `tflow_check.py` | `.tflow`, the tile flow | `test_tflow_check*.py` |
| `dflow_check.py` | `.dflow`, the domain flow (`dflow_diff.py` joins two) | `test_dflow_check*.py` |
| `structure_check.py` | the structure record (`structure_diff.py` compares two) | `test_structure_check.py` |
| `aflow_check.py` | `aflow/`, the PE-array dataflow: the L1 stream buffers' rows and every PE register, each clock | `test_aflow_check.py` |
| `chain_check.py` | a machine run (`--run-dir`): every result tile's dependency chain, from `dflow/`'s causes | `test_chain_check.py` |

## chain_check.py

A machine run's `dflow/` records what opened each transaction's gates (`causes.bin`, #1023). The checker walks every
result tile's chain through them, with the debug server's `chains` window (`tools/debug-server/kpu_debug/machine.py`),
so the check and the Machine view's lens agree. A result (a DRAIN or COMBINE into L2) is complete when its data,
walked back, reaches only DMA Loads from DRAM, and, forward, its tile's L3 write, and its DMA Store if the program
stores it. A result the program holds in L2 to the end (`reads 0`, no drain or store, in a run that finished) is
complete at its slot.
Bubbles, events that waited on an order or credit gate with their data ready, are listed with their cost, but are not
violations.

```bash
python3 tools/trace/chain_check.py <run dir> [--results N] [--json] [--verbose]
```

`--results N` fails a run with another number of results, so a lost result cannot pass as no chain to check. A run
with no causes (a `.dflow` 7, or a level that records none) exits 2. ctest runs it on every ladder rung and on the
matmul guide's `one_tile`, `mesh2x2` and `mesh4x4` (`-L chain_check`).

## aflow_check.py

A `kpu-run --run-dir <dir> --aflow ...` machine run writes `<dir>/aflow/` (`docs/02-simulation/aflow-format.md`). The
checker holds it to the machine's orientation and to conservation: A moves east from the west edge, B south from the
north edge, inits and results only north (A1-A4); every A meets its B (A5); each stream buffer streams one element a
clock and is written only with its credit (A6); and every L2 row is back by its write, written `read_delay` clocks
after its read, and streamed onto its edge on its schedule (A7-A9). The docstring states each check. A truncated or
windowed record is checked for what it holds.

```bash
python3 tools/trace/aflow_check.py <dir>/aflow [--summary] [--json] [--verbose]
```

`--summary` reports each node's narrowest slack, over every row that read L2: the recorded write clock less the
return clock (`written - returned`, the clocks a row waited once back). While the write schedule holds (A7) that is
`read_delay` less the row's round trip; a late write shows as more slack, and as an A7 violation. It also reports the
seamless writes and the bubbles (clocks a lane sat empty between two of its rows).

## mflow_check.py

The LPDDR5 patterns, `kpu-memsim --out` and a `kpu-run --run-dir` machine run (each DMA engine's
`mem.mflow`, `mem.dma<e>.mflow`) write `.mflow` bundles. A machine run writes an engine's record only when its recorder
can (a gather's or scatter's rows have no `.mflow` form yet): its `run.json` names the ones it wrote. The checker's docstring lists every check (TF10, TF11, M1–M11);
`patterns/memory/lpddr5/INVARIANTS.md` maps the LPDDR5 invariants to them.

```bash
python3 tools/trace/mflow_check.py <bundle.mflow> [--summary] [--json] [--verbose] [--run run.json]
```

`--summary` reports what the run did. It replaces `kpu-trace-summary`, which read the retired
LPDDR5 Chrome trace:

```text
$ python3 tools/trace/mflow_check.py build/patterns/memory/lpddr5/page_conflicts.mflow --summary
mflow_check: build/patterns/memory/lpddr5/page_conflicts.mflow (lpddr5, makespan 187, 4 bursts, 11 commands)
  run: 187 cycles; 4 requests (4 loads, 0 stores, 0 fills), 4 bursts (4 reads, 0 writes)
  commands: 11 (4 ACT, 4 RD, 0 WR, 3 PRE, 0 REF)
  pages: 0 hits, 1 empty, 3 conflicts; hit rate 0.0%; 1.0 RD/WR per ACT
  bytes: 256 (256 read, 0 written); 1.37 bytes/cycle; 17.1% of the 8.00 ceiling
  burst latency (cycles, posted to done): min 36.0, mean 111.0, p50 86.0, p95 186.0, max 186.0
  banks: 1 active
    mc0/ch0/bg0/ba0      ######################################## 11 commands
  checked TF10 TF11 M1 M2 M3 M4 M6 M5 M7 M9 M10 M11
  PASS
```

With `--json`, the summary is the report's `summary` object.

## Viewing records from a laptop

The debug server, `tools/debug-server/`, lists every run and record under a root and links each
`.mflow` bundle to the memory-side debugger and the DRAM views (`tools/visualization/dram/`):

```bash
python3 tools/debug-server/kpu_debug_server.py --root build/patterns/memory/lpddr5
# laptop: ssh -L 8080:localhost:8080 <server>, then open http://localhost:8080
```

It listens on loopback only and is reached through an SSH tunnel. See
`tools/debug-server/README.md`.

## See Also

- `traces/README.md` - the trace and record directory
- `patterns/memory/lpddr5/INVARIANTS.md` - the LPDDR5 invariants and the checks that enforce them
- `docs/plans/cycle-mflow-and-debug-server.md` - the `.mflow` record, its views and the server
