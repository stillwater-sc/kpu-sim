# Program-Stack Examples

These examples show how kpu-sim runs a program. A CSP program (`.csp`) states the data movement:
what is resident in L3, the order tiles meet the fabric, and what is staged in L2. Every
fidelity level executes that one program:

| Level | Decomposes a transaction into | Role |
|---|---|---|
| L-B behavioral | a whole move, atomic | computes the values: **the oracle** |
| L-T1 block-sequential | one tile move, at the tile-move costs | timing, fast; its values, in its timed order, checked against L-B |
| L-T2 resource-transactional | read/write per resource, push into the compute tile | timing per resource; its values, in its timed order, checked against L-B |
| L-CA cycle-accurate | the mesh machine, per cycle | **the timing reference** |

Every level must compute L-B's values. A level that times a program without computing it is
unvalidated, not cheaper.

## `program_run_levels`

```bash
build/examples/program/program_run_levels                    # a corpus matmul on the s1 mesh node
build/examples/program/program_run_levels --program tests/program/csp2/matmul_int8_8_t4.csp
build/examples/program/program_run_levels --program <file.csp> --deploy <spec.json>
```

**Why.** This is the smallest complete use of the program API, in about 150 lines of
`run_levels.cpp`. It does what `kpu-run` does, without the tool's options or records.

**What.** It reads a `csp 2` program, the one program format, and a deployment (a mesh:
`tests/program/deploy/kpu_dmm_1x1_s1.json` is one node with S1's capacities), and loads the program on the `VirtualPlatform`
(`load_mesh`), which checks it against the deployment. Then:
- **The oracle** (`mesh_reference`): L-B runs it, its tile-op trace is made, and the trace's replay must reproduce L-B.
- **Every level** (`run_mesh`): L-B's values; L-T1's makespan, and its values, applied in its timed order and
  checked against L-B's in every slot and in DRAM; L-T2's, the same with each tile move timed as 64-byte blocks on
  the deployment's resources; and the mesh machine (L-CA), every tile it leaves in L3, L2 and DRAM
  checked against L-B's. A program the machine does not model yet (an fp32 gemm, #794) is not run,
  and the example says why.

A program's slots are its own in `csp 2`: every level executes the slots the program names (ADR 0004 §5).

**Output** (the int8 matmul):

```text
behavioral              values: the oracle
block-sequential        makespan 97 cycles; its values, in its timed order, are L-B's
resource-transactional  makespan 171 cycles; its values, in its timed order, are L-B's
cycle-accurate          makespan 1025 KPU cycles; every tile it left is L-B's

every level that checks values agrees with L-B
```

L-T1 and L-T2 are uncalibrated, and L-CA is the timing reference, so their makespans differ.

`example_program_run_levels` (the corpus matmul) and `example_program_int8` (the int8 matmul at every level) run it in
ctest.

## Where the records come from

`kpu-run` runs the same program and writes what a run leaves behind:

```bash
P=tests/program/csp2/matmul_48_stage_a.csp; D=tests/program/deploy/kpu_dmm_1x1_s1.json
build/tools/kpu-run/kpu-run --program $P --deploy $D --run-dir runs/mm   # run.json, summary.txt, tflow/ (L-T1)
```

The run directory holds every record the run wrote, and the debug server opens each in its view. This program is
fp32, which the mesh machine does not run yet (#794), so its run writes L-T1's `tflow/` and no machine records; an int8
program (`tests/program/csp2/matmul_int8_8_t4.csp`) also writes `dflow/`, `lb.dflow/`, `xue/`, `structure.json`,
`counters.json` and `mem.mflow/`.
`docs/ONBOARDING.md` §4 walks through reading them. The bubble report, which says why each compute lane
sat idle and what reuse each operand's program states, is #792 on `csp 2` (v0.11.0).
