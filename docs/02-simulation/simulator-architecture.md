# The Simulator's Architecture: How a Program Runs

**Status:** current as of 2026-12-07 (v0.10 development, after the one-format migration's M6). It describes the code
on `main`. When a stage below changes, update its section.

> **One program format, `csp 2`.** Every program is a `csp 2` program bound to a mesh. The flat format (`csp 1.x`), its
> walker, its levels and CTE's L-CA retired in the one-format migration (`docs/plans/parametric-domain-flow-program.md`
> §4.1). The version-6 records in §3.8 are still read, and no longer written; the checked-in ones are in
> `tests/fixtures/v6`.

**Scope:** the path a CSP program takes through kpu-sim, from its source to the records the
viewers read. It names the code path of each stage. The *machine* being simulated, the KPU, is
described in `docs/01-architecture/` (`kpu-execution-model.md`, `kpu-architecture.md`,
`combiner.md`). The *decisions* behind this structure are the ADRs in `docs/architecture/adr/`,
ADR 0002 above all.

## 1. The one idea

**One program, executed at several levels of detail.**

- A program is a **CSP program**: communicating sequential processes, written in the CSP
  language (`.csp`, `docs/plans/csp-language.md`). It states every data movement and the reuse
  it relies on.
- **CSP is the program layer, not a fidelity** (ADR 0002). Each level is an *interpreter* of the
  same program. What a level changes is how finely it decomposes a transaction:

  | Level | Interpreter | A transaction is | Computes values |
  |---|---|---|---|
  | **L-B** behavioral | `csp::DistributedBehavioral` | a whole move, atomic | yes, and it is the oracle |
  | **L-T1** block-sequential | `csp::DistributedTransactional` | one tile move, timed under its own slot's credit | yes, in its timed order (#795) |
  | **L-T2** resource-transactional | `csp::DistributedResource` | per-resource reads and writes of 64-byte blocks; a push into the compute tile | yes, in its timed order (#283) |
  | **L-CA** cycle-accurate | the mesh machine (`cycle::run_distributed`) | protocol events, cycle by cycle | yes |

- **Values answer to L-B; timing answers to L-CA.** Every level computes values, and every
  level's values are checked against L-B's, tile by tile.
- **Placement is behavior** (ADR 0004 §5). The program names each residency's L3 and L2 slot, and
  every level executes those slots. No level allocates a slot of its own.
- **Reuse is stated, never supplied.** A level that found reuse the program did not state would
  hide the bubbles the program has (#424).

## 2. The pipeline

```mermaid
flowchart TD
    gen["kpu-csp-gen<br/>csp/gen/distributed_*.hpp"] -->|"csp 2 text"| parse
    src["csp 2 written by hand,<br/>or checked in (tests/program/csp2)"] --> parse
    parse["read<br/>csp/lang/distributed_text.hpp"] --> check["check against the deck (D0-D4)<br/>csp/distributed_check.hpp"]
    deploy["deployment spec (JSON, dmm_mesh)<br/>platform/deployment_json.hpp"] --> check
    check --> vp["VirtualPlatform<br/>platform/virtual_platform.hpp"]
    vp --> lb["L-B: DistributedBehavioral<br/>csp/distributed_behavioral.hpp"]
    lb -->|"the order it ran the actions"| lt1["L-T1: DistributedTransactional<br/>csp/distributed_transactional.hpp"]
    vp --> lca["L-CA: the mesh machine<br/>cycle/system/run_distributed.hpp, cycle/mesh/"]
    lb --> trace["tile-op trace, replayed<br/>csp/distributed_tileops.hpp<br/>tile_program_reference.hpp"]
    lb --> cmp{"values vs L-B, per tile<br/>tile_check.hpp"}
    lca --> cmp
    cmp --> out["kpu-run's report<br/>tools/kpu-run/kpu_run.cpp"]
    lt1 --> tflow[".tflow v7<br/>record/tile_flow_record.hpp"]
    lca --> recs["dflow/, mem.mflow/, counters.json, xue/<br/>cycle/system/machine_run.hpp"]
    lb --> lbdflow["lb.dflow/<br/>csp/distributed_record.hpp"]
    tflow --> viewers["the debug server and viewers<br/>tools/debug-server/, tools/visualization/"]
    recs --> viewers
    lbdflow --> viewers
```

The driver is `kpu-run` (`tools/kpu-run/kpu_run.cpp`). It is thin: it parses the options,
reads the program and the deployment, and calls the levels. It runs programs and never writes one.

## 3. The stages and their code

### 3.1 Writing a program

- **`kpu-csp-gen`** (`tools/csp-gen/`, library `include/sw/kpu/program/csp/gen/distributed_*.hpp`) writes `csp 2`
  programs bound to a `--target` deck's mesh: matmul and linear (`distributed_gemm.hpp`: an init, an epilogue at the
  Combiner or the BlockMover's drain, requantization, a block format, a node's sub-blocks, staged A, double-buffered
  L2), and the mesh primitives. Its one dataflow is output-stationary; ws and is are #395, LU's generator v0.11.0.
- LU's programs are checked in (`tests/program/csp2/lu_*.csp`), with the files the migration carried.
- A program can also be written by hand. The format: `docs/plans/distributed-csp-programs.md`.

### 3.2 Reading and checking

- **`csp/distributed.hpp`**: the program, `DistributedProgram`. Its processes (a DMA engine, a BlockMover's role, a
  compute fabric, each at a node), its channels (with the slots or credits they carry), its tensors, and each
  process's actions: `Load` (DRAM to L3), `Push` (L3 to another node's L3, or to DRAM), `Feed` (L3 to L2), `Call` (the
  fabric: a tile function, with its init, epilogue and merges), `Drain` (L2 to L3), and `Store`. Every action names
  its slots. `validate_structure` checks it alone.
- **`csp/lang/distributed_text.hpp`**: the text, read (`parse_distributed`) and printed (`print_distributed`); the
  round trip is tested. A syntax error names its line (`lang/lex.hpp`). A `csp 1.x` header is refused as the retired
  flat format.
- **`csp/distributed_check.hpp`**: the program against a deployment (D0-D4): its mesh, each node's slots, its
  channels, and that each epilogue stage runs on a unit the device declares.
- `csp::distributed_inputs` makes synthesized inputs, each operand in its domain (a per-channel scale's, an
  operand factored in place strictly dominant).

### 3.3 The platform and the deployment

- **The deployment** (`platform/deployment_spec.hpp`, read by `platform/deployment_json.hpp`) is the machine: a
  `dmm_mesh` of nodes, each an L3 tile and a compute tile, its DMA engines, BlockMovers, L2, fabric, Combiner, memory
  controllers and DRAM. Its canonical bytes have a digest, which is part of every run's identity.
- **`platform/virtual_platform.hpp`**, `VirtualPlatform`, holds programs and runs them:
  - `load_mesh(program, inputs)` checks the program alone and against the device, and holds it with its inputs;
  - `run_mesh(handle, level)` runs one level and returns its values (L-B), makespan (L-T1, L-CA), and any L-CA
    mismatch, refusal or "not run", with a `RunIdentity` (program, inputs, deployment, level): the run's provenance;
  - `mesh_reference(handle)` is L-B's run, its tile-op trace and the trace's replay (`check_tileops`).
- A tile-op trace (`load_program`, `run`, `step_begin`) is not a program; it runs at L-B only (§5).

### 3.4 L-B, the oracle

- **`csp/distributed_behavioral.hpp`**, `DistributedBehavioral`, runs every process's actions on addressed storage:
  each node's L3 slots, its L2 slots and its fabric's open chains. A process's next action runs when its slots and
  channels allow: an action that reads a slot its producer has not filled yet, or writes one still holding a tile,
  waits (`wait_reason`) while the other processes advance. That is credit-based execution, not an error. A run fails
  when no process can advance (a deadlock, reported with each process's wait) or when it ends with a slot still
  expecting reads. It records the order it ran the actions (`executed()`).
- A Call computes with the tile-op kernels (`tile_kernels.hpp`: gemm on the registered MAC, bias, activation, merge,
  block conversion, requantization, the LU kernels). Number systems come from the registry (`numeric.hpp`, on
  Universal): fp32, int8, int32, and the MX block formats.
- **The tile-op trace** (`csp/distributed_tileops.hpp`; the L0 trace before #837). L-B's run, as tile ops: every load, feed, call, drain and store, with
  the slots L-B filled. `check_tileops` replays it with `TileProgramReference` (`tile_program_reference.hpp`), and the
  replay must reproduce L-B before the trace may be written (`kpu-run --emit-tileops`). `serialize/tileops_format.hpp` writes
  and reads it, with an opset version (`OPSET tile 1.x`) that says which ops it uses. A program with no tile-op form (a
  copy read after its tile was recomputed, say) has no trace, and says why. **L-B is the one place a CSP program
  becomes a tile-op trace.**

### 3.5 L-T1, the tile-sequential timing

- **`csp/distributed_transactional.hpp`**, `DistributedTransactional`, times each action as one tile move at the
  device's rates, in the order L-B ran them: a load waits for its slot's credit, a push for its NoC link, a feed for
  its L2 slot, and a fabric's chain is timed as a systolic stream.
- It computes no values yet (#795). Its timing is uncalibrated, and it says so.
- Its record is the tile-flow record, version 7 (`record/tile_flow_record.hpp`, `build_csp2_record`): stations per
  node, a row per slot.

### 3.6 L-CA, the mesh machine

- **`cycle/system/run_distributed.hpp`** runs a `csp 2` program on the mesh machine (`cycle/mesh/`), cycle by
  cycle: each node's DMA engines, BlockMovers, L3 and L2 with their slot credits, the compute tile (the Streamer, the
  PE array, the Combiner), and the NoC between nodes. Its components are the cycle core's (`cycle/`).
- Every tile it leaves in L3, L2 and DRAM is checked against L-B's, and the operational laws on its counters hold.
- A program it does not model yet (an fp32 gemm, #794; an epilogue) is not run, and says why: "not run" is not a
  failure. A refusal by its checks, or a deadlock, is.
- `cycle/system/machine_run.hpp` writes its records (§3.8).

### 3.7 Checking the values

- **`tile_check.hpp`**, `check_operands`: every operand, every tile, read in its own number
  system. Integers are compared exactly. fp32 must lie within `|a - o| <= 1e-6 + 1e-4 |o|` of
  L-B's, because a data path may order a reduction differently.
- Bit equality is the bar only where the same computation is repeated: the trace's replay, a
  round trip, step against run, and L-B across deployments in a sweep.
- `kpu-run` exits 1 when a level disagrees. Only the trace files (`--emit-tileops`, `--emit-tileops-kernel`,
  `--emit-tileops-result`) wait for the levels to agree. A file that looks like an expected output must
  never come from a run that disagreed. The records (`--run-dir`) are written as the run goes, so a
  run that disagreed can leave them; its exit status says which it was.

### 3.8 The records and the viewers

`kpu-run --run-dir d` writes them, and the debug server (`tools/debug-server/`) opens each in its views.

| Record | Written by | Read by |
|---|---|---|
| `tflow/`, the tile-flow record v7: where every tile was and when, a row per slot of each node | `record/tile_flow_record.hpp` (`build_csp2_record`), from L-T1 | `tools/visualization/tileflow/`, `tools/trace/tflow_check.py` |
| `dflow/`, the domain-flow record v7: the mesh machine's steps joined to its transactions | `record/dflow_mesh.hpp`, from L-CA | `tools/visualization/domainflow/` |
| `lb.dflow/`: L-B's run, every tile's values | `csp/distributed_record.hpp` | the same |
| `mem.mflow/` (and `mem.dma<e>.mflow/`): each DMA engine's memory flow | `cycle/system/machine_run.hpp` | `tools/trace/mflow_check.py`, the memflow viewer |
| `counters.json`, `xue/`, `structure.json`, `run.json`, `summary.txt` | `cycle/system/machine_run.hpp` | the debug server |
| `.dflow` v6, `.tflow` v4-6: the flat format's records | no longer written (M6-3); `read_dflow`, `read_tflow` read them | `tests/fixtures/v6` |

Stepping (`--step`) is back on `csp 2`: L-B an action a step, L-T2 a resource transaction a step (#781, #283).
Retired with the flat format and coming back on `csp 2`: the L-T1 timeline (`--timeline`, #791), the bubble report (`--bubbles`, #792), and the RTL tile-command lowering (`--tile-commands`, D4, #397).

## 4. What `kpu-run` does, in order

`kpu-run --program p.csp --deploy m.json [--run-dir d]`. The program is `csp 2`; a `csp 1.x` program is refused by
name. In `run_dcsp_program`:

1. Read the program and the deployment, and refuse a deployment that is not a mesh (`dmm_mesh`):
   `tests/program/deploy/kpu_dmm_1x1_s1.json` is kpu_s1's machine. The flat machine's own options are refused, by
   name, with where their job went.
2. Make the inputs: synthesized (`distributed_inputs`), or read from a tile-op trace's values (`--inputs`).
3. L-T1: time every action at the tile-move costs, in the order L-B runs them (`DistributedTransactional`), and build its
   tile-flow record (`.tflow` version 7).
4. L-B and its tile-op trace (`check_tileops`): L-B runs the program, its trace is made (`distributed_tileops`), and the trace's replay
   (`TileProgramReference`) must reproduce L-B. A program with no tile-op form has no trace, and says so.
5. L-CA, the mesh machine (`run_machine`): every tile it leaves in L3, L2 and DRAM against L-B's, the operational laws on
   its counters, and its records. A program it does not model yet (an fp32 gemm, #794) is not run, and says why.
6. With `--emit-tileops*`, write L-B's trace and values, once every level that ran agreed.
7. With `--run-dir`, write the records (§3.8).

## 5. Outside this pipeline

- **A tile-op trace from a file** (`kpu-run --program p.tileops`, `run_tileops_program`) runs at L-B only.
  It is a trace, the oracle CSP runs answer to, not a program the timed levels execute.
- **The orchestration and loadable path** (ADR 0003; `.kpuld`): removed in the one-format migration's M4, since its
  operators carried flat CSP programs. It comes back on `csp 2` with the host orchestration in v0.13.0 (#773, #774);
  its schema, `schemas/kpu_loadable.fbs`, and its golden files, `tests/program/loadable/`, stay.
- **Frozen or retiring:** the DMProgram executors and `include/sw/kpu/models/dataflow/` (ADR 0001
  D6, #266) move tile identity and credit state but never values. Do not use them as a template.
  `TileTransactionExecutor`, the trace's L-T1 executor, retired in kpu-run-csp-programs step 4e.
- **CTE** (`timing/concurrent_timing_executor.hpp`, its processes, credit pools and tag CAM) still runs the schedule
  and graph runners and `kpu-memsim`. Its CSP driver retired with the flat format (M6-4), and the engine follows in
  `docs/plans/retire-concurrent-timing-executor.md` (v0.11.0).
- **The memory-side models** (`patterns/memory/`, LPDDR5) are characterized cycle-accurately on
  their own, with their trace validator and invariants (`patterns/memory/lpddr5/INVARIANTS.md`).

## 6. Where to read next

| To understand | Read |
|---|---|
| Why the levels are interpreters of one program | ADR 0002 (`docs/architecture/adr/0002-csp-interpretations-and-virtual-platform.md`) |
| The program contract and the oracle | ADR 0001, D5 and §7.5 |
| The CSP language as a language, and placement as behavior | ADR 0004 |
| The program format, `csp 2` | `docs/plans/distributed-csp-programs.md` |
| The one-format migration | `docs/plans/parametric-domain-flow-program.md` §4.1 |
| How kpu-run came to run CSP programs, step by step | `docs/plans/kpu-run-csp-programs.md` |
| The machine's credit model | `docs/01-architecture/kpu-execution-model.md` |
| The Combiner | `docs/01-architecture/combiner.md` |
| The levels, and what each answers | `docs/02-simulation/fidelity-framework.md` |
| The hardware components' classes | `docs/architecture/class-diagram.md` |
