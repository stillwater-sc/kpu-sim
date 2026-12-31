# kpu-debug-server

Serves the runs under a directory, and the viewers that read them, to a browser. It's built for a headless Linux machine whose runs you view from a Windows or macOS laptop.

It's read-only, and listens on `127.0.0.1` only. You reach it through an SSH tunnel, which provides both the authentication and the encryption. The plan is `docs/plans/cycle-mflow-and-debug-server.md` §3.6. A full server, which can start runs and is reachable from cloud services behind OAuth, is planned separately in `docs/plans/kpu-debug-server-full.md`.

The walkthroughs, from a run to its views: `docs/02-simulation/debugging-a-cycle-core-run.md` (the memory and compute subsystems, `.mflow`) and `docs/02-simulation/debugging-a-machine-run.md` (a program bound to a mesh, on the DMM machine: the Machine view, the floorplan viewer and the domain-flow debugger).

## Run it on the server

```bash
# A run directory per experiment: the summary, run.json, and every record the run wrote
kpu-run --program mm.csp --deploy tests/program/deploy/kpu_dmm_1x1_s1.json \
        --run-dir ~/runs/2026-11-25-mm64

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

## The workbench

`/` is the workbench (#927), in three panes:

- **Left: the runs.** The runs of a database are shown as a tree.
  - **Opening a database:** **Open** (the button that names the database) picks any directory under `--root`. The server stays confined to the root.
  - **The tree:** it follows the directories on disk. A directory holding 6 runs or more, on more than one device, groups them by device. Each run shows its status and its KPU clocks.
  - **Finding a run:** type in the filter to match a run's name, device, program or status. The arrow keys step through the runs shown.
- **Centre: the views.** Selecting a run shows its views as tabs, one in the viewport at a time.
  - **Tabs:** the first is the run's summary. Each other tab is an existing viewer page, embedded unchanged, so each still opens on its own ("open on its own").
  - **Records:** a viewer that reads several of the run's records (each DMA engine's `.mflow`, or L-B's and L-CA's `.dflow`) has a record picker.
  - **Switching:** a view is loaded when its tab is first shown, and kept while the run stays selected. Switching tabs keeps each view's cursor and zoom.
- **Right: information.** This pane shows:
  - the run: status, kind, device, program, start, build and git;
  - its result: KPU clocks and the value, law and replay errors;
  - the command that wrote it, to reproduce it;
  - its artifacts, with the views of each (a click opens one) and Open in Perfetto for a trace;
  - the view shown, the database, and every viewer the server hosts.

**The URL** holds the state: `/?db=<dir>&run=<run id>&view=<viewer>&art=<artifact>`. A link or a reload comes back to the same view.

**Layout:** the panes resize by dragging their edges. ☰ and ℹ (or Alt+1 and Alt+3) hide and show the side panes. The browser remembers the widths, the folders opened and the last database.

**Live:** the workbench follows `/api/events`. When a run of its database is added, changed or removed, the tree refreshes. When the selected run is rewritten, a bar offers to reload its views. The embedded views open no event stream of their own: the shell marks them `embed=1`, and `live.js` then does not watch. Each view would otherwise hold one of the browser's 6 connections to a host.

## What it serves

| Route | What |
|---|---|
| `/` | The workbench (above), from `tools/debug-server/ui/` |
| `/ui/<file>` | The workbench's scripts and stylesheet, confined to `ui/` |
| `/list.html` | The runs as one flat list, newest first: status, device, start time, and each artifact with links to the viewers that read it |
| `/api/runs` | The flat list, as JSON |
| `/api/tree?db=<dir>` | A database's runs (`runs`, by id, ids relative to the root) and their tree (`tree`), with the viewers' titles. `<dir>` is relative to the root, empty for the root. A directory outside the root, reached through a link, or missing gets 404 |
| `/api/dirs?path=<dir>` | The directories directly under one, for Open: each with its path and whether it is a run directory. Hidden directories and links are left out |
| `/api/events` | Server-sent events: `run-added`, `run-changed` and `run-removed`, each with its run as JSON |
| `/files/<path>` | A file under the root, confined to it. Range requests are honoured |
| `/api/check?bundle=/files/<run>/dflow/` | The checkers' reports on a run's dflow and on the aflow beside it (`tools/trace/check_report.py`, as `pack.py --check` embeds them), for the occupancy page's invariants panel and bank causes. A run's files are checked once per state, and again after they change. A check whose checker could not run (a timeout, a crash) is not kept: it runs again on the next request. The checkers read a snapshot of the run's `dflow/` and `aflow/`, copied through handles taken where they were confined, with no link followed: a directory swapped for a link out of the root is never read, and a link in a run's directory is no file of it. The report carries `state`, the id of the state it checked. 503 when the run changes while it is copied; 404 when no dflow is under the root at that path |
| `/api/state?bundle=/files/<run>/dflow/` | `{"state": id}`: the id of the run's state, as `/api/check` gives it. The occupancy page takes it before it reads the run's files, and shows the checkers' report only if it is of that state: a run rewritten in between gets a note to reload, not another state's causes. 503 while a file goes; 404 as `/api/check` |
| `/view/<viewer>/` | A viewer, plus `/view/common/` for the scripts the viewers share |
| `/api/runs/<run>/<window>` | A machine run's windows (below) |

**What counts as a run:**
- **A run directory:** a directory holding a `run.json` written by `kpu-run --run-dir`. Its artifacts are the files the manifest names.
- **A bare artifact:** any `.mflow`, `.tflow`, `.dflow` or aflow bundle, or Chrome/Perfetto trace `.json`, found elsewhere under the root. Each is listed as a run of its own.
- **Not followed:** symlinks.

**Which viewers open what:**
- **`.mflow` bundles** open in the memory-side debugger (`/view/memflow/index.html?bundle=...`) and the DRAM views: the timing diagram (`/view/dram-timing/timing.html?bundle=...`), the bank analyzer (`/view/dram-bank/bank_analyzer.html?bundle=...`), the request swimlanes (`/view/dram-swim/swimlane.html?bundle=...`) and the memory block diagram (`/view/dram-block/blockdiagram.html?bundle=...`).
- **A Chrome/Perfetto trace** has no browser view of its own: its **Open in Perfetto** button sends it to Perfetto. (The LPDDR5 controller's Chrome DRAM trace is retired; its views read the `.mflow` record.)
- **A structure record** (a run's `structure` artifact, `kpu-structure`) opens in the floorplan viewer (`/view/floorplan/index.html?structure=...`): the die, its blocks and its networks, from either producer.
- **A machine run** (below) opens as a whole in the Machine view (`/view/machine/index.html?run=<run>`), linked from its row as `[machine view]`. The Machine view links the run's other views (its floorplan) under its title.
- **The Station view** (`/view/stations/index.html?run=<run>[&t=&node=&sel=&ev=&zoom=]`, `docs/plans/station-view-and-dependency-flows.md` step 6), linked as `[stations]` for a machine run with transactions (`dflow/`): where each tile is at a time t, and what is in it. The mesh is a grid of nodes, each with its L3 and L2 fill against its slots. A node is laid out along the hierarchy (DRAM, L3 slots, L2 slots, L1 lanes, the PE array, the Combiner) with the return path below and the DRAM's request queues apart. Each slot is free, filling (until READY) or ready (until released), and names its tile. Click a station for its capacity, the tiles it holds at t and its occupancy over the run (xue's N; click the strip to move t). Click a slot for its tile's residency, its writer and last reader (each a link to the Machine view's flow lens), and its values, L-B's snapshot as the writer left it. The slider, the time box and the arrow keys (by action or by clock, as **Playback** below says) move t, and the URL keeps the moment (`ev=` too, the event followed, and `zoom=`).
  - **The chain** (step 7). A selected slot's tile is followed through its writer's `chain` (both ways), in a pane below: its causes on the left, nearest first, the event, and its effects on the right, each with the gates its edges opened (credit and order in italics, the last gate in bold). The chain's slots, stations and nodes are lit and the rest dims, as in the Machine view's lens, which draws the same window. Click an event to follow it: t moves inside it and its node is shown.
  - **The array, joined** (step 7, plan §3.6). The chain's first STREAM opens the PE-array view below, embedded, on its node at its command and its start (the domain-flow debugger's own link, `MeshRecord.arrayLink`), when the run's `aflow/` records that node. Otherwise the pane names `kpu-run --aflow node=N`. The L1, array and Combiner stations link to the PE-array view at t.
  - **Playback** (step 8, plan §3.7). The clock is L-CA's, in ps. Play runs t forward at the speed chosen, from 1 ns to 10 µs of the run a second, one stations request at a time, so play never queues behind the server. The step buttons and the arrow keys step by action (to the next or the last event's start, the program's actions as the machine began them) or by clock (to the next or the last edge of the domain chosen: kpu, l2, ...). Shift and an arrow key take ten steps, Home and End go to the ends, and space plays. The panel's windows wait until play stops.
  - **Zoom:** the mesh alone, a node (the default), or the node's PE array, the PE-array view embedded at t. `zoom=` in the URL keeps it.
  - **The program** (step 8). The run's `.dcsp`, beside the stations, read from its `dflow/` (`MeshRecord.parse`). The lines of the steps in progress at t (from their first event's start to their last's end) are lit, and those done are greyed. Click a line to go to its next step's start. The domain-flow debugger draws its mesh program pane from the same module, `tools/visualization/common/program.js`, so the two panes cannot drift apart.
  - **What it reads:** only `tree`, `stations`, `xue`, `value` and `chain`, the run's `dflow/` (the program and the events' marks) and its `aflow/` manifest.
- **A `.dflow` bundle** (a run's `dflow` and `lb.dflow` artifacts, or a bundle listed on its own: the RTL's, or the checked-in version-6 records in `tests/fixtures/v6`) opens in the domain-flow debugger (`/view/domainflow/index.html?bundle=...`), for the versions it reads (1 to 8). A mesh program's record (version 7, or 8 with its causes and residencies: a machine run's) shows its dcsp program, the die with each step's transactions lit, the L3 and L2 residency after each step, and links each transaction to the Machine view (`?run=<run>&event=<id>`, which opens the flow lens on it).
- **A `.tflow` bundle** (a run's `tflow` artifact) opens in the tile-flow viewer, and a timed `.dflow` (a run's `dflow`) in the occupancy viewer too.
- **An aflow bundle** (a run's `aflow` artifact, `kpu-run --aflow`) opens in the PE-array view (`/view/array/index.html?bundle=...`, plus `node=`, `block=`, `t=` or `ps=`): an L-CA node's L1 stream-buffer schedule and its PE registers, clock by clock, and (a version-2 record) the values they hold. **Play** (#1052) runs from the first clock with activity to the last, at the speed chosen: 1 to 2000 clocks a second (`speed=`, default 8; `[` and `]` change it). With **skip idle** on (the default; `skip=0` turns it off), play goes straight past clocks with nothing recorded. Its binary streams are served as `application/octet-stream`. The Machine view's card for a `pe_array` block links to it, on that node, from the window's start. A `STREAM` event in the domain-flow debugger links to it too (`array`, beside `machine view`): on its node, at its start, with `command=` marking its command's rows; and the view's bar links back to the debugger at that command's step (`#step=<s>`, which the mesh view opens at).

## Machine runs: the windowed API

A **machine run** is a run directory whose `run.json` names three artifacts:
- `structure`: the structure record, with the block tree;
- `xue`: the `.xue` series, with each resource's counts per bin, the pyramid, and the state runs;
- `dflow`: the `.dflow` version 7 or 8 transactions, on lanes named by blocks. Version 8 adds `causes.bin`: what
  opened each event's gates (#1023).

No browser loads such a run whole. The server answers windows of it instead (`kpu_debug/machine.py`, `docs/plans/debug-server-hierarchy-views.md` §3.5). `<run>` is the run's id from `/api/runs`, and it may contain slashes. Times are picoseconds, and a window is `[t0, t1)`; it defaults to the whole run.

| Window | What |
|---|---|
| `tree` | Every block, with its subtree's run totals |
| `xue?node=&t0=&t1=&bins=` | A subtree's series over the window, at the coarsest pyramid level giving at least `bins` bins. The window is widened to whole bins |
| `states?node=&t0=&t1=&limit=` | The state runs of the subtree's components that overlap the window |
| `events?node=&t0=&t1=&kind=&limit=` | The transactions on the subtree's lanes that overlap the window, by start time |
| `flow?event=` | One transaction's chain: its ancestors and children, its step with the program line, the other events of that step, and its tile's transactions by time. Each event names its tile (`tile_name`, such as `G[1,0]`) |
| `totals?t0=&t1=&bins=` | Every block's subtree counts over the window, components and links apart, in one reply: the XUE map's colours. The level is chosen as `xue` chooses it (default 256 bins), and the window is widened to whole bins |
| `compare?with=<run>&node=&own=&limit=` | Two runs of one program, this one A and `with` B: their transactions joined by identity (kind, program step, tile, row, beat, and the count of earlier ones alike; not the lane or the addresses, which are each run's placement), as pairs with both runs' times, and the transactions only one run has, by kind too. `node` keeps those on the subtree's lanes in either run. Runs of different programs (another program text) are not joined: `same_program` is false and `why` says so |

| `chain?event=&dir=&depth=&limit=` | An event's cause edges (`causes.bin`, #1023): `dir=back` walks to what opened its gates and theirs, `fwd` to what it opened, `both` (the default) each way, to `depth` hops (default 64), at most `limit` edges. Each edge is `{from, to, kind, gate, at_ps, last}`: data, credit or order; its gate (`a`, `credit`, `order`, ...); when it opened; and whether it was the last to open, the one that set its event's start. Each event reached has `hops`, negative going back |
| `chains?limit=` | Every result tile's chain (a DRAIN or COMBINE into L2), incomplete ones first. **Complete** when every operand walked back reaches a DMA Load from DRAM, the result reaches its tile's write into L3, and a result the program stores (a store step of its tile) reaches its DMA Store. `missing` names where a chain stops short: going back (`dir: back`) at an event no data edge reaches that is not a DMA Load from DRAM, or forward (`dir: fwd`) at the events its data edges end at, when they reach no L3 write or no Store. A **bubble** is an event whose data was ready, held by an order or credit gate: it carries the gate, the event that opened it, and `cost_ps`, the wait after its data was ready |

A record with no causes (version 7, or a level that records none: L-B, L-T1) still answers `chain` and `chains`, with no edges, `causes: false` and a `note` saying why.

| Route | What |
|---|---|
| `stations?t=&node=` | Every station of the subtree's components at `t` ps (#1023 step 4b), with its capacity from `structure.json`. A slot pool (L3, L2) lists the tiles it holds, from the run's recorded residencies (`residencies.bin`): each with its station (`<block>/slots[n]`), tile, `state` (`filling` until it is READY, then `ready`), its arrive, ready and release times, and the events that wrote it and freed it. A pool's `fill` is its occupancy, the count xue/ records. A stream buffer, the PE registers or a Combiner FIFO says that `aflow/` records it, for the nodes asked (`--aflow node=N`); links are left out |
| `value?event=&station=` | A tile's values as an event left it: L-B's snapshot (`lb.dflow`) of the tile at the event's step, or its latest before, with its place (layer, node, slot), element type and rows. With no station, the event's own tile, at the slot it wrote; with a slot station, the slot's first tile in arrival order of those the event wrote or freed, or else the tile it held as the event ended: where the event frees one tile and the next takes the slot as it ends, the freed one is shown. fp32, int8 and int32 are decoded, as the domain-flow debugger decodes them; other types are `null`. An L1, array or Combiner station has no L-B values, and says where they are recorded |

A residency keeps its last READY and writer: an L2 tile merged into (a Combiner's REACQUIRE) shows as filling, by the merge, from its first READY until the merge's, not ready by its first writer (#1034). A run recorded before the residencies (or by a level without them) answers `stations` with `tiles: null` for its pools and a `note`; a run with no `lb.dflow`, or whose L-B steps are not its own, answers `value` with `values: null` and a `note`.

`xue`, `states` and `events` also take `own=1`: the node's own resources and lane only, not its subtree's. The Machine view uses it for an open block's own row, so its children's rows don't count the same resources again.

**The Machine view** (`tools/visualization/machine/`, plan step 5) reads only these windows:
- **The hierarchy timeline.** The block tree's rows, by place (the tree) or by layer (DRAM channels, DMA engines, L3 tiles, BlockMovers, L2, ... in the pipeline's order). A folded row is its subtree rolled up: the strip's height is U, and the colour above it is the dominant stall cause. A row with no children, in a narrow enough window, shows its state runs and its transactions. Drag to pan, ctrl or cmd and the wheel to zoom, and click a label to fold.
- **The XUE map** (step 6). The die's floorplan, drawn as the floorplan viewer draws it (`tools/visualization/common/floorplan.js`, which both share), or a treemap when the record has none. Each block is coloured by U, X, N or one stall cause's share over the window shown, scaled to the largest shown or against 100%. The record's networks (the mesh, its credit network, the periphery ring) are drawn over the blocks, each link shaded and thickened by the U of the links that carry it (the link's `blocks`, `shared-structure-record.md` §2.6). The map zooms (wheel, + and −) and pans (drag). Above it, the time brush shows the whole run; drag across it to choose a window. Clicking a block selects it in the timeline and the card.
- **The flow lens** (step 6). Click a transaction in the timeline: its parents, children, program step and tile's other transactions light up, and everything else dims, in the timeline and on the map, where its path is drawn across the blocks. The lens panel steps along it (`[` and `]`), zooming the timeline to each step.
- **The resource card.** For the selected row over the window shown: X, U, S, N and R, components and links apart; busy, each stall and idle as shares; the transactions' latency histogram; and the children, sortable by any column.
- **Two runs** (step 7, plan §3.6). `?run=<A>&with=<B>`, or "Compare with" above the map: two runs of one program, two levels or one level timed two ways. The map colours each block by B less A over the whole runs, on a diverging ramp. The card adds the selected row's X, U, S, N and R in both runs and their difference, its joined transactions' latency differences as a histogram, the mean latency by kind, and the transactions only one run has. The timeline shows run A. The test pair is P4 with the L2 at 250 and at 500 MHz (`machine_run_p4`, `machine_run_p4_l2fast`).

**What the windows return:**
- **Counts, never rates.** A rolled-up bin sums its resources' counts: cycles, arrivals, completions, busy, idle, the five stalls and the occupancy integral. A view computes X, U, S, N and R from them, so the operational laws hold for any window and any subtree. Components and links are summed separately.
- **Status codes:** a malformed query is 400, an unknown run 404, and a run that can't be read 422, each with a JSON `error`.

## Live updates

The server rediscovers the runs under the root every second. It polls modification times, so it needs no inotify and works on any filesystem. Each change goes to every open page as an event:
- **The workbench:** its tree refreshes, and a rewritten selected run offers a reload of its views (above).
- **The flat list:** a new or rewritten run appears in the list, highlighted, without a reload.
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

`python3 tools/debug-server/test_workbench.py` tests the workbench's model (`ui/model.js`: the tabs, the URL's state, the tree's filter) and `live.js`'s embedded check under Node. CTest runs it as `kpu_debug_workbench`. Put Node on `PATH`, or the checks skip.

`python3 tools/debug-server/test_machine_windows.py [<P4 run directory>]` tests the windowed API on a hand-built machine run, and on the recorded P4 run when one is given. CTest runs it as `kpu_debug_server_machine`, and as `kpu_debug_server_machine_p4` on `build/tests/cycle/machine_run_p4`, which `test_cycle_machine_dflow` writes.

`python3 tools/visualization/stations/test_viewer.py [<runs root> <run id> ...]` tests the Station view's logic under Node, and with recorded runs, over the server's windows of them at every residency's arrival and READY, every event's start and end, and between them. Every tile the server lists is drawn once, at its own slot, in its own node. The mesh's bars hold every listed tile. Every station is laid out, a node's own in one node and the periphery's beside every node. Every held tile has values or a note. The playback's action marks are the server's events' starts, once each; stepping forward and back visits every one in order, and the program's lit lines at every event's start and end are the steps in progress by the server's events. Each result's chain (from `chains`) lists exactly the window's events, nearest first; it lights every slot its events wrote or read, live at t; and every chain STREAM on a node the run's `aflow/` records joins its own command there. CTest runs it as `kpu_station_view`, and as `kpu_station_view_runs` on the movement ladder's M1 2x2, M7 and M7a and the matmul guide's one-tile, 2x2 and 4x4 runs.

`python3 tools/visualization/machine/test_viewer.py [<P4 run directory>]` tests the Machine view's logic under Node, and with a run directory, over the server's windows of it: the card's numbers equal the server's counts, and an open block's rows add up to its folded row. CTest runs it as `kpu_machine_view` and `kpu_machine_view_p4`. Put Node on `PATH`, or the Node checks skip.
