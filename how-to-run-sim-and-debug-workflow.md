# How to run the simulator and debug a run

A program goes through four steps, from its generation to its views on your laptop:

```
  1. kpu-csp-gen         2. kpu-run                3. kpu-debug-server        4. ssh tunnel + browser
  ───────────────        ─────────────────────     ───────────────────────    ───────────────────────
  an operator and a  ──► the program on a deck ──► serves runs/ on        ──► your laptop's
  deck → a csp 2         at every level, checked    127.0.0.1:<port>           localhost:<port>
  program (.csp)         against L-B → runs/<name>/  (read-only)               → the views
```

The simulator runs on a headless Linux server, and you view its runs from a Windows, macOS or Linux laptop. Every
command below runs from the repository's root on the server, unless it says it runs on your laptop.

`scripts/regenerate-runs.sh` does steps 1 and 2 for a fixed set of cases (§5).

## 0. Build

```bash
cmake --preset release && cmake --build --preset release      # how-to-build.md has the other platforms
```

This guide uses these programs:
- `build/tools/csp-gen/kpu-csp-gen`: writes a program;
- `build/tools/kpu-run/kpu-run`: runs it;
- `tools/debug-server/kpu_debug_server.py`: serves the runs. It needs Python 3.9 or later and no packages.

## 1. Write the program: `kpu-csp-gen`

`kpu-csp-gen` writes an operator's schedule on a deployment as a csp 2 program. It validates the program before
writing it: a schedule that does not fit the deployment is refused, with the reason.

```bash
mkdir -p runs/programs
build/tools/csp-gen/kpu-csp-gen --algo matmul --size 96 --tile 16 --tile-k 96 --dtype int8 \
    --target tests/program/deploy/kpu_dmm_1x1_pe16.json -o runs/programs/mm96.csp
```

**The options that matter most:**

| Option | What |
|---|---|
| `--algo` | the operator: `matmul`, `linear`, `broadcast`, `add`, `rowsum`, `box3x3`, `transpose`, `chained`, `append`, `gather` |
| `--size N`, or `--m --n --k` | the shape: square, or C is M × N with a reduction K long |
| `--tile T` | T × T tiles |
| `--tile-k Tk` | matmul: K's tile. `--tile-k K` reduces the whole K in the PEs. The default (`--tile`) accumulates K in L2, which merges each C tile's partials |
| `--target <deck.json>` | the deployment: its mesh, L3 and L2 slots, and array |
| `--dtype int8 \| fp32` | A's and B's number system; C is int32 with int8 |
| `--init`, `--act`, `--requant`, `--format` | the epilogue: bias, activation, requantization, a block format |

`kpu-csp-gen --help` lists every option. The checked-in programs are in `tests/program/csp2/`, and its `README.md`
says what each one tests.

**The decks** (`tests/program/deploy/`) for tile pipelining:

| Deck | Machine |
|---|---|
| `kpu_dmm_1x1_pe16.json` | one node, a 16 × 16 output-stationary array, 16 L3 slots, 8 L2 slots |
| `kpu_dmm_4x4_pe16.json` | a 4 × 4 mesh of those nodes |
| `kpu_dmm_1x1.json`, `kpu_dmm_2x2.json`, `kpu_dmm_4x4.json` | the same meshes with a 64 × 64 array |

**What fits on one node.** With K reduced in the PEs, a node holds all of A's and B's tiles plus 2 C slots in its
16 L3 slots. So 112³ is the largest square int8 matmul with 16 × 16 tiles on `kpu_dmm_1x1_pe16.json`. A larger one
needs the 4 × 4 mesh: 128³ runs there.

## 2. Run it: `kpu-run`

```bash
build/tools/kpu-run/kpu-run --program runs/programs/mm96.csp \
    --deploy tests/program/deploy/kpu_dmm_1x1_pe16.json \
    --run-dir runs/mm96 --aflow on
```

- **Every level runs by default:** L-B (the behavioral oracle), L-T1, L-T2 and L-CA (cycle-accurate). Each
  timed level's values are checked against L-B's, tile by tile. `--level cycle-accurate` runs L-CA alone, which is
  faster on big programs, but writes no `tflow/`, so the run has no tile-flow view.
- **`--run-dir <dir>`** writes the run's records, under fixed names, for the debug server's views. Put each run in
  its own directory under the directory the server serves (`runs/` here).
- **`--aflow on`** records node 0's PE array, clock by clock, for the PE-array view. `--aflow node=0,node=5,node=15`
  records several nodes, and `from=<clock>,to=<clock>` a window. The default cap is 256 MB, which `cap=<MB>`
  changes.

**What it prints.** `summary.txt` holds the same text. For example:

```
  L-CA  4186.250 ns, 4187 kpu cycles, ...
  every tile the machine left in L3, L2 and DRAM matches L-B's
  L-T1  makespan ... cycles ...   L-T1's values, applied in its timed order, match L-B's ...
  L-T2  makespan ... cycles ...   L-T2's values ... match L-B's ...
```

kpu-run exits non-zero when any level's values differ from L-B's, or a run fails.

**What `runs/<name>/` holds:**

| File | What | Its view |
|---|---|---|
| `run.json`, `summary.txt` | what ran, how it ended, the levels' results | the run's row in the run list |
| `structure.json` | the die's block tree and floorplan | floorplan |
| `dflow/`, `lb.dflow/` | the program's steps and the machine's transactions; L-B's steps and values | domain-flow debugger, occupancy |
| `aflow/` | the PE array, clock by clock (with `--aflow`) | PE array |
| `tflow/` | L-T1's tile flow | tile flow |
| `mem.mflow/` | the memory side: DMA, controller, DRAM | memory flow, DRAM timing, bank analyzer, swimlanes, block diagram |
| `xue/`, `counters.json` | utilization series and every component's counters | Machine view |
| `trace.tileops` | L-B's tile-op trace, inputs inline | (`kpu-run --program` input) |

**Check the records.** kpu-run's checks are the values. These tools check the records' invariants:

```bash
python3 tools/trace/aflow_check.py runs/mm96/aflow --summary   # PE array: A0-A17, then fires, waits, receiver
python3 tools/trace/mflow_check.py runs/mm96/mem.mflow --summary
python3 tools/kpu-run/check_run_dir.py runs/mm96               # every artifact run.json names is there
```

`aflow_check`'s summary is the quickest read on pipelining. It says how many commands fired, how many waited past
their interval, and on what:
- `b`: waiting for a B tile;
- `slot`: waiting for a result slot's credit;
- `drain`: waiting for the drain rule.

It also reports the receiving buffer's rows and phases. Each tool exits 1 on a violation and 2 on a record it
cannot read.

## 3. Serve the runs: `kpu-debug-server`

```bash
python3 tools/debug-server/kpu_debug_server.py --root runs --port 8765
```

- **It serves every run under `--root`**, newest first, with links to the views each artifact opens in. It watches
  the directory, so a run written while it is up appears without a restart (`/api/events` pushes it to an open
  page).
- **It is read-only, and listens on 127.0.0.1 only.** The SSH tunnel provides the authentication and the
  encryption.
- **The port** defaults to 8080. Use the same port in the tunnel (§4).

**To keep it running after you log out:**

```bash
nohup python3 tools/debug-server/kpu_debug_server.py --root runs --port 8765 > runs/server.log 2>&1 &
# or in a tmux session: tmux new -s debug 'python3 tools/debug-server/kpu_debug_server.py --root runs --port 8765'
```

**Is it up, and does it see a run?**

```bash
curl -s localhost:8765/api/runs | python3 -c "import json,sys; print([r['id'] for r in json.load(sys.stdin)['runs']])"
```

## 4. Open it on your laptop: the SSH tunnel

The tunnel forwards a port on your laptop to the server's loopback port. Run it **on your laptop**:

| Laptop | Command |
|---|---|
| **macOS, Linux** | `ssh -N -L 8765:localhost:8765 <user>@<server>` |
| **Windows 10/11** | the same command in PowerShell or Windows Terminal (OpenSSH ships with Windows) |
| **VS Code, Remote-SSH** | connect to the server, open the **Ports** panel, **Forward a Port**, enter `8765` |

Then open <http://localhost:8765> in a browser on your laptop.

- **`-N`** opens the tunnel with no shell. Leave it running while you browse, and stop it with Ctrl-C.
- **If 8765 is taken on your laptop,** forward another local port: `-L 9000:localhost:8765`, then open
  <http://localhost:9000>.
- **To keep it in your SSH config** (`~/.ssh/config` on the laptop), so `ssh -N kpu-debug` opens it:

  ```
  Host kpu-debug
      HostName <server>
      User <user>
      LocalForward 8765 localhost:8765
  ```

## 5. Regenerate the standard runs: `scripts/regenerate-runs.sh`

The script does steps 1 and 2 for every case:
- the tile-pipelining rungs (`tests/program/csp2/`);
- square matmuls from 48³ to 112³ on one 16 × 16 node, with K in the PEs;
- 32 × 32 × 256 with K in L2 and with K in the PEs;
- 64³ and 128³ on the 4 × 4 mesh, at K tiles of 16 to 128, recording nodes 0, 5 and 15.

```bash
scripts/regenerate-runs.sh --list             # the cases: name, deck, program
scripts/regenerate-runs.sh                    # all of them into runs/ (about 45 s)
scripts/regenerate-runs.sh 'pe16_mm*'         # only the cases whose names match
scripts/regenerate-runs.sh --root ~/runs      # somewhere else
LEVEL=cycle-accurate scripts/regenerate-runs.sh   # L-CA only
```

**Each case:**
- generates its program into `runs/programs/<name>.csp`, or uses the checked-in file;
- runs it into `runs/<name>/`, replacing only that directory;
- checks the PE-array record into `runs/<name>/aflow_check.txt`.

`runs/INDEX.md` gets one row per case: L-CA's clocks, the values, the record's check, and node 0's fires and waits.
A partial rerun keeps the other rows. The script exits 1 when any case mismatches L-B or fails its check. A server
already serving `runs/` picks the runs up as they are written.

To add a case, add a line to the `CASES` list in the script:
`name | deck | aflow spec | file:<program>` or `gen:<kpu-csp-gen options>`.

## 6. Which view answers what

Each run's row in the run list links its views. For a run named `<run>`:

| Question | View | URL (after `http://localhost:8765`) |
|---|---|---|
| Do the tiles pipeline on the array? What did each wait on? | PE array: the array schedule, the L1 stream buffers, the PEs, the receiving buffer | `/view/array/index.html?bundle=/files/<run>/aflow/` |
| Where does the time go, across the machine? | Machine view | `/view/machine/index.html?run=<run>` |
| Which program step ran when, and what did it move? | domain-flow debugger | `/view/domainflow/index.html?bundle=/files/<run>/dflow/` |
| How full are the L3 and L2 slots? | occupancy | `/view/occupancy/index.html?bundle=/files/<run>/dflow/` |
| How do the tiles flow at L-T1? | tile flow | `/view/tileflow/index.html?bundle=/files/<run>/tflow/` |
| What did DRAM do? | memory flow, DRAM timing, bank analyzer | `/view/memflow/index.html?bundle=/files/<run>/mem.mflow/` |
| Where is each block on the die? | floorplan | `/view/floorplan/index.html?structure=/files/<run>/structure.json` |

The PE-array view takes more parameters:
- `&node=<n>`: a recorded node of a mesh run;
- `&t=<clock>`: the clock to open at;
- `&command=<c>`: a command to mark.

The walkthroughs are `docs/02-simulation/debugging-a-machine-run.md` (a program on the mesh) and
`docs/02-simulation/debugging-a-cycle-core-run.md` (the memory and compute subsystems). The record formats are in
`docs/02-simulation/aflow-format.md`.

## 7. When something goes wrong

| Symptom | Cause, and what to do |
|---|---|
| `kpu-csp-gen: ... a node needs N L3 slots, and the tile has 16` | The schedule does not fit the node. Use `--tile-k K` (K in the PEs needs fewer slots), a smaller size, or the 4 × 4 mesh deck |
| `kpu-csp-gen: ... a compute tile needs N L2 slots ... and it has 8` | The sub-block is too big for L2: a smaller `--sub` |
| kpu-run exits non-zero, `mismatch` in its output | A level's values differ from L-B's: a bug to report, with the program and the deck |
| `run_distributed: ... refused` | L-CA's planning refused the program before it ran: the reason names the limit (for example, a result tile that would be a fourth in its receiver phase) |
| A run does not appear in the browser | Is it under the server's `--root`, with a `run.json`? `python3 tools/kpu-run/check_run_dir.py runs/<run>` |
| The browser cannot connect | Is the tunnel running, and is the port the same in `-L` and in the server's `--port`? `curl localhost:<port>/api/runs` on the server checks the server |
| `bind: Address already in use` from ssh | That local port is taken on your laptop: forward another (`-L 9000:localhost:8765`) |
| The PE-array view says the record reached its cap | Record a window (`--aflow from=<c>,to=<c>`) or raise the cap (`cap=<MB>`) |
