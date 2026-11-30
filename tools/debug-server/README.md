# kpu-debug-server

Serves the runs under a directory, and the viewers that read them, to a browser. It's built for a headless Linux machine whose runs you view from a Windows or macOS laptop.

It's read-only, and listens on `127.0.0.1` only. You reach it through an SSH tunnel, which provides both the authentication and the encryption. The plan is `docs/plans/cycle-mflow-and-debug-server.md` §3.6. A full server, which can start runs and is reachable from cloud services behind OAuth, is planned separately in `docs/plans/kpu-debug-server-full.md`.

## Run it on the server

```bash
# A run directory per experiment: summary, counters, Perfetto trace, .mflow bundle, run.json
kpu-run --program mm.csp --deploy tests/program/deploy/kpu_s1.json \
        --memory-subsystem --run-dir ~/runs/2026-11-25-mm64

# Serve every run under ~/runs
python3 tools/debug-server/kpu_debug_server.py --root ~/runs            # --port 8080 by default
```

It needs Python 3.9 or later and no packages. It prints the URL and the tunnel command to use.

## Open it from a laptop

| Laptop | How |
|---|---|
| **macOS, Linux** | `ssh -L 8080:localhost:8080 <server>`, then open <http://localhost:8080> |
| **Windows 10/11** | The same command in PowerShell or Windows Terminal: OpenSSH ships with Windows. Then open <http://localhost:8080> |
| **VS Code (Remote-SSH)** | Connect to the server, open the **Ports** panel, choose **Forward a Port** and enter `8080`. VS Code then opens the forwarded address |

To keep a tunnel open in the background without a shell, use `ssh -N -L 8080:localhost:8080 <server>`. If port 8080 is taken on either end, pick another with `--port`, and use the same number on both sides of `-L`.

## What it serves

| Route | What |
|---|---|
| `/` | The runs, newest first: status, device, start time, and each artifact with links to the viewers that read it |
| `/api/runs` | The same list, as JSON |
| `/api/events` | Server-sent events: `run-added`, `run-changed` and `run-removed`, each with its run as JSON |
| `/files/<path>` | A file under the root, confined to it. Range requests are honoured |
| `/view/<viewer>/` | A viewer, plus `/view/common/` for the scripts the viewers share |
| `/api/runs/<run>/<window>` | A machine run's windows (below) |

**What counts as a run:**
- **A run directory:** a directory holding a `run.json` written by `kpu-run --run-dir`. Its artifacts are the files the manifest names.
- **A bare artifact:** any `.mflow` or `.tflow` bundle, or Chrome/Perfetto trace `.json`, found elsewhere under the root. Each is listed as a run of its own.
- **Not followed:** symlinks.

**Which viewers open what:**
- **`.mflow` bundles** open in the memory-side debugger (`/view/memflow/index.html?bundle=...`) and the DRAM views: the timing diagram (`/view/dram-timing/timing.html?bundle=...`), the bank analyzer (`/view/dram-bank/bank_analyzer.html?bundle=...`), the request swimlanes (`/view/dram-swim/swimlane.html?bundle=...`) and the memory block diagram (`/view/dram-block/blockdiagram.html?bundle=...`).
- **A Chrome/Perfetto trace** has no browser view of its own: its **Open in Perfetto** button sends it to Perfetto. (The LPDDR5 controller's Chrome DRAM trace is retired; its views read the `.mflow` record.)
- **The other viewers** (tile flow, occupancy, floorplan, domain flow) are served as pages that open their own files.

## Machine runs: the windowed API

A **machine run** is a run directory whose `run.json` names three artifacts:
- `structure`: the structure record, with the block tree;
- `xue`: the `.xue` series, with each resource's counts per bin, the pyramid, and the state runs;
- `dflow`: the `.dflow` version 7 transactions, on lanes named by blocks.

No browser loads such a run whole. The server answers windows of it instead (`kpu_debug/machine.py`, `docs/plans/debug-server-hierarchy-views.md` §3.5). `<run>` is the run's id from `/api/runs`, and it may contain slashes. Times are picoseconds, and a window is `[t0, t1)`; it defaults to the whole run.

| Window | What |
|---|---|
| `tree` | Every block, with its subtree's run totals |
| `xue?node=&t0=&t1=&bins=` | A subtree's series over the window, at the coarsest pyramid level giving at least `bins` bins. The window is widened to whole bins |
| `states?node=&t0=&t1=&limit=` | The state runs of the subtree's components that overlap the window |
| `events?node=&t0=&t1=&kind=&limit=` | The transactions on the subtree's lanes that overlap the window, by start time |
| `flow?event=` | One transaction's chain: its ancestors and children, its step with the program line, and the other events of that step |

**What the windows return:**
- **Counts, never rates.** A rolled-up bin sums its resources' counts: cycles, arrivals, completions, busy, idle, the five stalls and the occupancy integral. A view computes X, U, S, N and R from them, so the operational laws hold for any window and any subtree. Components and links are summed separately.
- **Status codes:** a malformed query is 400, an unknown run 404, and a run that can't be read 422, each with a JSON `error`.

## Live updates

The server rediscovers the runs under the root every second. It polls modification times, so it needs no inotify and works on any filesystem. Each change goes to every open page as an event:
- **The index:** a new or rewritten run appears in the list, highlighted, without a reload.
- **A view of a run** (the memory-side debugger, opened from the index): when that run is rewritten, a bar offers **Reload**. The view never reloads itself, so the cursor and the zoom stay until you choose. While `kpu-run` is still rewriting the run (`run.json` says `running`), there is no bar yet; it appears when the run finishes.

A run directory changes when its `run.json` does, and a bare bundle when its `manifest.json` does.

## Open in Perfetto

Each Perfetto or Chrome trace in the index has an **Open in Perfetto** button. ui.perfetto.dev runs in your laptop's browser, where it can't reach the server, so the button does the handover:
1. It opens ui.perfetto.dev in a new tab.
2. It fetches the trace from the server, through the tunnel.
3. It gives the trace to that tab with Perfetto's `postMessage` protocol, once the tab has answered.

The trace goes only to the tab the click opened, and only to Perfetto's origin. If nothing opens, allow pop-ups for `localhost`.

## Safety

- **Loopback only:** there is no option to bind another address. It's meant to be reached only through an SSH tunnel.
- **Read-only:** GET and HEAD only; any other method gets 405.
- **Confined paths:** every path resolves inside the root, or inside a viewer's directory, after symlinks and `..` are resolved. Anything else gets 404.
- **No markup injection:** the index escapes every name it lists, so a directory name can't become markup.

## Tests

`python3 tools/debug-server/test_kpu_debug_server.py`, also run by CTest as `kpu_debug_server`.

`python3 tools/debug-server/test_machine_windows.py [<P4 run directory>]` tests the windowed API on a hand-built machine run, and on the recorded P4 run when one is given. CTest runs it as `kpu_debug_server_machine`, and as `kpu_debug_server_machine_p4` on `build/tests/cycle/machine_run_p4`, which `test_cycle_machine_dflow` writes.
