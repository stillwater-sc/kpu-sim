# Onboarding: the KPU Simulator

This guide is for a developer joining kpu-sim. It covers three things:

1. **What the simulator is for**, and the ideas that shape it.
2. **How the stack works**, from a program to a checked, timed, recorded run.
3. **A guided path through examples**, about an afternoon's work, each step saying what to look
   for.

It points to the detailed documents rather than repeating them. When this guide and a linked
document disagree, the linked document is right; please fix this guide.

---

## 1. What kpu-sim is for

The KPU (Knowledge Processing Unit) is a **domain-flow machine**: a nearest-neighbor compute fabric
fed by a hierarchy of buffers (L3, L2, L1), in which data moves by credit, not by request. kpu-sim is
its **architecture simulator**. It exists to prove that the machine works, what features would be
beneficial, which computer arithmetic would benefit execution, and how fast the engine can solve
application execution, before it is built:

- It decides the architecture. The RTL (the hardware implementation) implements what kpu-sim
  has demonstrated. kpu-sim is the experimental state space exploration tool to evaluate which
  features are useful. Once features are proven to be valuable, RTL implementation can then
  leverage the kpu-sim as a verification reference.
- It runs real programs and computes their real values at every level of detail, so a design
  change is judged both on whether the answers are still right and on what it does to time.
- It is a computer arithmetic laboratory. Number systems come from the
  [Universal](https://github.com/stillwater-sc/universal) library through one registry
  (`include/sw/kpu/program/numeric.hpp`), so a new format is a registry row, not a new code
  path.

## 2. The ideas behind it

Here are the ideas a newcomer is most likely to trip over, because they differ from how CPUs,
GPUs and most simulators work. Each one is a design rule; code that breaks one is a bug, even
when its tests pass.

### 2.1 One program, interpreted at several levels of detail

There is **one program**, a CSP program (communicating sequential processes, written in the CSP
language as a `.csp` file). Every simulation level is an **interpreter** of that same program.
The levels differ only in how finely they break up a transaction (ADR 0002):

| Level | Name | A transaction is | Speed |
|---|---|---|---|
| **L-B** | behavioral | one whole move, atomic | fastest |
| **L-T1** | block-sequential | one tile move, timed under its slot's credit | fast |
| **L-T2** | resource-transactional | per-resource reads and writes, 64-byte blocks; a push into the compute tile | fast |
| **L-CA** | cycle-accurate | protocol events, clock by clock | the baseline |

CSP is the *program layer*, not one of the levels. There is no "CSP model" to compare against
the others.

### 2.2 Every level computes values

Decomposition changes *when* things happen, never *what* is computed. Each modeling level must
model execution and return values to guarantee that the functionality of the machine is tested.
Spatial/Temporal machines like the KPU use timing and spatial organization to order computation.
Bugs in placement and timing will lead to incorrect execution and result values will carry that
evidence.

A set of simple rules govern the modeling:

- **Values answer to L-B**, the behavioral level, which is the oracle.
- **Timing answers to L-CA**, the cycle-accurate level.
- Every level's values are checked against L-B's, tile by tile and for every operand (an input a
  level overwrote is a bug too), within `|a − o| ≤ atol + rtol·|o|`. Bit equality is the bar
  only where the same computation is repeated: a replay, a round trip.

### 2.3 Credits up, data down: buffers, not caches

The KPU is a **credit-based dataflow** machine. A producer pushes a tile downstream only when the
consumer has given it a credit (free space); the consumer returns the credit when it is done.

- L3, L2 and L1 are **buffers, not caches**. There are no hits, misses, evictions or refetches,
  and nothing is fetched on demand. Code and trace events never use cache words.
- Components match out-of-order arrivals with a tag CAM, not by address lookup.

Read [`docs/01-architecture/kpu-execution-model.md`](01-architecture/kpu-execution-model.md)
before writing any KPU code. Its rules are mandatory.

### 2.4 Reuse is deliberate

Any reuse of data (an operand staged in L2 across a loop, a stationary operand held across `k`
steps) **must be stated in the program's data movement**. No level, executor or RTL tile may
discover reuse on its own. Reuse found on the fly hides the bubbles the program really has, and
the timing stops being the program's. When a program lacks reuse it needs, the simulator should
show the bubbles, not quietly fill them.

### 2.5 Placement is behavior

Where each tile lives (its L3 slot and bank, its L2 slot) is chosen **once**, by the walker that
expands the program, and recorded. Every level executes those addresses; no level allocates a
slot of its own (ADR 0004 §5). A pooled, anonymous L3 is never the intended model.

### 2.6 Everything streams from the array's edges

The compute fabric has only nearest-neighbour connections. Every input, including an
accumulator's initial value, a bias or the existing `C` of `C += A·B`, is streamed in from the
array's edge and propagated through it. There are no global writes into the array: a bus to every
accumulator would cost too much power and area. The design problem is pipelining those streams.

### 2.7 One record format, shared with the RTL

kpu-sim and the RTL write the same **domain-flow record** (`.dflow`,
[`docs/plans/shared-tile-flow-record.md`](plans/shared-tile-flow-record.md)): every transaction,
token and credit, with its cycle. Records from any level, or from the RTL, are checked by the
same checker, open in the same viewers, and join event by event with `dflow_diff.py`. That join
is how the RTL is held to the architecture.

### 2.8 kpu-sim writes the traces

L-B is the one place a CSP program becomes a tile-op trace (the program's low-level operation
list). No C++ code writes a trace by hand, and the golden corpus in `tests/program/corpus/` is
`kpu-run`'s output, kept only after every level agreed with it.

## 3. How the stack works

Read [`docs/02-simulation/simulator-architecture.md`](02-simulation/simulator-architecture.md)
next: it walks a program through every stage, with the code for each. In short:

```text
 kpu-csp-gen ──► csp 2 program ──► read ──► check against the deck (D0-D4) ──┐
 (or by hand,                                                                ▼
  tests/program/csp2)   deployment spec (.json: a dmm_mesh) ──────► VirtualPlatform
                                                                             │
                                 ┌──────────────────────┼────────────────────┐
                                 ▼                      ▼                    ▼
                                L-B  ── its order ──►  L-T1                 L-CA
                            (the oracle)           (tile timing)     (the mesh machine)
                                 │                                           │
                                 └──────── values checked against L-B ───────┘
                                 │                      │                    │
                        tile-op trace, lb.dflow/        tflow/ (v7)      dflow/, mem.mflow/,
                                                                    counters.json, xue/
```

`--step` walks a `csp 2` program after its run: at L-B an action a step, executed, or with
`--level resource-transactional` at L-T2 a resource transaction a step (#781, #283). The L-T1 timeline (#791) and the
bubble report (#792) retired with the flat format and come back on `csp 2` in v0.11.0.

The pieces you will touch most:

| Piece | Where |
|---|---|
| The driver, `kpu-run` | `tools/kpu-run/kpu_run.cpp` (thin: options, then the platform) |
| The program generator, `kpu-csp-gen` | `tools/csp-gen/`, `include/sw/kpu/program/csp/gen/` |
| `csp 2`: its IR, reader and printer, and checker | `include/sw/kpu/program/csp/distributed.hpp`, `csp/lang/distributed_text.hpp`, `csp/distributed_check.hpp` |
| L-B and L-T1 | `include/sw/kpu/program/csp/distributed_behavioral.hpp`, `distributed_transactional.hpp` |
| L-CA: the mesh machine | `include/sw/kpu/cycle/system/run_distributed.hpp`, `include/sw/kpu/cycle/mesh/` |
| The machines (deployment specs) | `tests/program/deploy/*.json` |
| Records, checkers and the diff | `include/sw/kpu/program/record/`, `tools/trace/` |
| Viewers | `tools/visualization/{domainflow,occupancy,tileflow,memflow}/` |

Two terms you will meet constantly:

- **The Combiner** is the tile's result-path unit between L1 and L2. It merges partial results
  and applies fused epilogues: bias, activation, scaling, format conversion. The tile has no
  separate accumulator memory and no DMA of its own
  ([`docs/01-architecture/combiner.md`](01-architecture/combiner.md)).
- **A dataflow** names the operand that stays put in the fabric: `os` (output-stationary, `C`
  stays), `ws` (weight-stationary, `B`'s tile stays), `is` (input-stationary, `A`'s tile
  stays). The choice decides where partials live and what reuse the program must state.

## 4. A guided path through examples

For programs bound to a mesh (`.dcsp`) on a 4 x 4 DMM, see
[Getting started: eight small programs](getting-started/README.md). It goes from one tile in DRAM to a
distributed matrix multiply, with both execution levels' records opened in the debug views.
[Matmul end to end](getting-started/matmul/README.md) then takes one generated int8 matmul from
`kpu-csp-gen` through `kpu-run`, its checks and the views, and says what a correct run looks like.

Every command below runs from the repository root. The paths assume the `release` preset's
build directory, `build/`.

### Step 0: build and test

```bash
cmake --preset release && cmake --build --preset release
ctest --test-dir build --output-on-failure
```

Install Node and put it on your `PATH` first: the viewers' data-layer tests run
under Node and skip silently without it. On Windows, use the `windows-msvc` presets; see
[`how-to-build.md`](../how-to-build.md). There is no `release` *test* preset; the test presets
are `default`, `unit`, `integration` and `performance`.

### Step 1: run one program at every level

```bash
build/tools/kpu-run/kpu-run --program tests/program/csp2/matmul_int8_8_t4.csp \
    --deploy tests/program/deploy/kpu_dmm_1x1_s1.json --run-dir runs/mm8
```

Look for:
- **The program and the machine.** Open the `.csp` file: its tensors, its channels (each a sender, a
  destination and the slots it fills), and a process per mover. Each process lists its actions in order:
  `load` (DRAM into an L3 slot), `feed` (L3 into L2), `call gemm` (an accumulator chain, `merges` and `acc`),
  `drain` (L2 back to L3), `push` and `store`. That is the program's own data movement. Open
  `kpu_dmm_1x1_s1.json`: `kpu_s1`'s machine as a 1x1 mesh, with its L3 and compute tiles, DMA
  engines, block movers, streamers and DRAM.
- **"csp 2".** The program is `csp 2`, the one program format: processes, channels and slots
  (`docs/plans/parametric-domain-flow-program.md`). Every level executes that one program. The programs in
  `tests/program/csp2/` were translated once from the retired flat format (`csp 1.x`), which `kpu-run` refuses.
- **One line per level.** L-CA is the mesh machine, cycle by cycle: its time in ns and KPU cycles.
  L-T1 moves whole tiles and reports a makespan, uncalibrated. L-B computes the values and reports
  no time.
- **"every tile the machine left ... matches L-B's"** and **"replays to L-B's values".** The machine's
  tiles against L-B's, and L-B's tile-op trace replayed against L-B. These are the lines that must never
  regress.
- **"the operational laws hold".** Every component's and link's counters obey flow balance, U = XS and
  N = XR.

Now run the corpus's fp32 matmul, into a run directory of its own:

```bash
build/tools/kpu-run/kpu-run --program tests/program/csp2/matmul_48x48x48_t16.csp \
    --deploy tests/program/deploy/kpu_dmm_1x1_s1.json --run-dir runs/mm48_fp32
```

The mesh machine computes int8 gemm so far, so the run says `L-CA not run:`, gives the reason
(#794), and passes on L-B and the replay. Its run directory holds its summary and L-T1's record
alone.

### Step 2: check the records

The run directory holds every record the run wrote, under fixed names: `run.json` names them.

```bash
python3 tools/kpu-run/check_run_dir.py runs/mm8 --status ok
python3 tools/trace/dflow_mesh_check.py runs/mm8/dflow --structure runs/mm8/structure.json
python3 tools/trace/tflow_check.py runs/mm8/tflow
python3 tools/trace/mflow_check.py runs/mm8/mem.mflow --summary
```

- **`dflow/`** is L-CA's domain-flow record, one event per transaction, on the machine's blocks;
  **`lb.dflow/`** is L-B's, with every tile's values.
- **`tflow/`** is L-T1's tile-flow record.
- **`mem.mflow/`** is the DMA engine's memory flow: every burst and DRAM command. Each other engine
  has its own `mem.dma<e>.mflow/`.
- **`counters.json`** holds the machine's counters, and **`xue/`** and **`structure.json`** are the
  Machine view's input.

Each checker prints `OK` or `PASS`. Its rule codes are documented at the top of the file.

### Step 3: look at them

```bash
python3 tools/debug-server/kpu_debug_server.py --root runs
```

Open the address it prints (through an SSH tunnel from a laptop: `tools/debug-server/README.md`).
Each run lists its records, each with the views that read it:
- **The Machine view** shows the run on the machine's floorplan, block by block, over time.
- **The domain-flow viewer** steps through L-B's run (`lb.dflow`) one action at a time: the machine,
  the program line, and the slots. Watch a load fill a slot, and its last read return its credit.
- **The tile-flow viewer** (`tflow`) shows L-T1's whole-tile moves per node: L3, L2, the compute
  tile, and the transits between them.
- **The occupancy viewer** puts L-CA's run (`dflow`) on one clock axis, with a lane per machine
  block and per L3 and L2 slot.
- **The memory-side views** (`mem.mflow`) show the memory-flow debugger, DRAM timing, banks,
  swimlanes and the block diagram.

Each viewer's `README.md` explains every panel.

### Step 4: compare two levels

The level-to-level diff reads version-6 records. kpu-sim's flat machine wrote them until it retired
(the one-format migration's M3d-2b); the RTL still writes them, and the checked-in records the tests
read are in `tests/fixtures/v6`. Unpack them and diff L-T1's record of the linear program against
L-CA's:

```bash
(cd build && ctest -R v6_fixtures_extract)
python3 tools/trace/dflow_diff.py build/tests/v6_fixtures/timed_linear_lt1.dflow build/tests/v6_fixtures/timed_linear_lca.dflow
```

The diff joins the two records event by event on what each event *is* (kind, process, tile,
layers, program line, loop indices), not on when it happened, then reports what only one
record has and where the timing first diverges. The same tool joins a kpu-sim record with the
RTL's. Exit status 1 here is expected: the levels are meant to differ in time.

### Step 5: write your own program, and run it

```bash
build/tools/csp-gen/kpu-csp-gen --algo matmul --distributed --size 32 --tile 8 \
    --target tests/program/deploy/kpu_dmm_1x1_s1.json -o mm.csp
build/tools/kpu-run/kpu-run --program mm.csp --deploy tests/program/deploy/kpu_dmm_1x1_s1.json \
    --run-dir runs/mm
build/tools/csp-gen/kpu-csp-gen --algo matmul --distributed --size 64 --tile 16 \
    --target tests/program/deploy/kpu_dmm_2x2.json -o p1.dcsp
build/tools/kpu-run/kpu-run --program p1.dcsp --deploy tests/program/deploy/kpu_dmm_2x2.json \
    --run-dir runs/p1
```

`kpu-csp-gen --help` lists the operators (`matmul`, `linear`, and the mesh primitives) and the options: accumulator
initialization, number type, the epilogue and its placement, requantization, and a node's sub-blocks. Every
program it writes is `csp 2`, bound to the `--target` deck's mesh (`--distributed` is accepted, and no longer
needed).

Look for:
- **The two programs.** Both are `csp 2`, the one program format: processes, channels and slots, on the 1x1
  mesh's one node (`mm.csp`) and on each of the 2x2 mesh's nodes (`p1.dcsp`). The flat format (`csp 1.x`) retired,
  and `kpu-run` refuses it.
- **The runs' views.** Open both run directories in the debug server (Step 3). In the tile-flow
  view, the 2x2 run moves tiles between nodes (its transits through the NoC); in the Machine
  view, each node's blocks are busy in turn.

### Step 6: read a test, then change something

- `tests/program/test_csp2_tileops_trace.cpp` runs `csp 2` programs at L-B, the native gemm's variants
  and every checked-in file in `tests/program/csp2`, and replays each one's tile-op trace to L-B's values.
- `tests/cycle/test_cycle_machine_dflow.cpp` runs programs on the mesh machine and checks its
  records: the steps joined to the machine's transactions, each DMA engine's memory flow, the
  counters' laws.
- A good first change: run `p1.dcsp` on `kpu_dmm_4x4.json` (generate it with
  `--target tests/program/deploy/kpu_dmm_4x4.json`) and explain the makespan's difference from the
  2x2's in the tile-flow and Machine views.

### About `examples/`

The program path above, as code: [`examples/program/`](../examples/program/README.md).
`program_run_levels` parses a `csp 2` program directly and loads it on the virtual platform (`load_mesh`), which
checks it against the deployment. It runs the program at every level, and checks L-B's tile-op trace against L-B and the
mesh machine's tiles against L-B's. Read `run_levels.cpp` to see the platform API.

The rest of `examples/` (basic, behavioral, blas, …) predates the CSP program stack. It
exercises the hardware components' APIs directly, not the program path. Use it to learn a
component's interface, not as a model of how programs run.

## 5. How we work

- **Read before you write.** Section 2's rules, the execution model, and for trace work
  `patterns/memory/lpddr5/INVARIANTS.md`.
- **Validate before you call it done.** Build and test with gcc *and* clang; run the record
  checkers on any record you produce. A crashing or failing test is a bug to fix, never one to
  skip.
- **Plans and decisions.** Designs live in `docs/plans/`, decisions in
  `docs/architecture/adr/`, and each working session's log in `docs/sessions/`.
- **The release train.** Milestones are releases toward v1.0 (`docs/ROADMAP.md`).
- **Changes land as pull requests.** Every change goes through CI and a review, with a
  `CHANGELOG.md` entry.

## 6. Where to read next

| To understand | Read |
|---|---|
| How a program runs, stage by stage | [`02-simulation/simulator-architecture.md`](02-simulation/simulator-architecture.md) |
| The credit model (mandatory) | [`01-architecture/kpu-execution-model.md`](01-architecture/kpu-execution-model.md) |
| Why the levels interpret one program | [ADR 0002](architecture/adr/0002-csp-interpretations-and-virtual-platform.md) |
| The program contract, and how values are compared | [ADR 0001](architecture/adr/0001-program-contract-and-transactional-engine.md), D5 and §7.5 |
| CSP as a language; placement as behavior | [ADR 0004](architecture/adr/0004-csp-program-is-a-language.md) |
| The language reference | [`plans/csp-language.md`](plans/csp-language.md) |
| Why the viewers live here | [ADR 0005](architecture/adr/0005-viewers-and-debug-tools-live-in-the-architecture-simulator.md) |
| Why L-CA is the cycle core, and `timing/` is frozen | [ADR 0006](architecture/adr/0006-cycle-core-is-l-ca.md) |
| The record shared with the RTL | [`plans/shared-tile-flow-record.md`](plans/shared-tile-flow-record.md) |
| The levels, and what each answers | [`02-simulation/fidelity-framework.md`](02-simulation/fidelity-framework.md) |
| The Combiner | [`01-architecture/combiner.md`](01-architecture/combiner.md) |
| The whole documentation tree | [`README.md`](README.md) |
