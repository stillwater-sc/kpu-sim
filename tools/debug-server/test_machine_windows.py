#!/usr/bin/env python3
"""
Tests for the debug server's windowed API (docs/plans/debug-server-hierarchy-views.md §3.5, step 4;
kpu_debug/machine.py), on a hand-built machine run with known counts, and, when its directory is
given, on a recorded P4 run (tests/cycle/test_cycle_machine_dflow.cpp writes machine_run_p4).

The plan's two invariants for the server (§6):
- a window's rolled-up counts equal the sum of its resources' bins, at every pyramid level;
- a narrow window returns exactly the spans and runs inside it.
And: a malformed run is refused (422) field by field, never a traceback, and nothing outside the root
is read.

Usage: python3 test_machine_windows.py [<P4 run directory>] [-v]

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import http.client
import json
import shutil
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kpu_debug import machine  # noqa: E402
from kpu_debug.server import HOST, make_server  # noqa: E402

P4 = None   # the recorded P4 run's directory, from the command line
COUNTS = machine.COUNTS
FMT = {"u8": "B", "u16": "H", "u32": "I", "u64": "Q"}


def write_table(d, name, cols):
    """A columnar table (columnar.hpp): each column little-endian, padded to 8 bytes. `cols` is
    [(name, dtype, values)]."""
    blob, out, rows = bytearray(), [], len(cols[0][2]) if cols else 0
    for c, dtype, values in cols:
        out.append({"name": c, "dtype": dtype, "offset": len(blob)})
        blob += struct.pack("<" + FMT[dtype] * len(values), *values)
        blob += bytes(-len(blob) % 8)
    (d / f"{name}.bin").write_bytes(bytes(blob))
    return {"file": f"{name}.bin", "rows": rows, "columns": out}


# The hand-built run: a die with one cluster, which holds a component `x` and its link `x/l`, and a
# second component `y` beside the cluster. Bins of 100 ps; the run ends at 399 ps.
BLOCKS = [{"id": "d", "kind": "die"}, {"id": "d/c", "kind": "cluster", "parent": "d"},
          {"id": "d/c/x", "kind": "block_mover", "parent": "d/c"}, {"id": "d/c/x/l", "kind": "link", "parent": "d/c/x"},
          {"id": "d/y", "kind": "dma_engine", "parent": "d"}]
RESOURCES = [{"block": "d/c/x", "name": "x", "domain": 0, "link": False},
             {"block": "d/c/x/l", "name": "x.l", "domain": 0, "link": True},
             {"block": "d/y", "name": "y", "domain": 0, "link": False}]
# Level 0: (resource, bin) -> counts, sparse (#715): a resource has no row in a bin it only idled
# through. Every row's cycles are its busy + idle + stalls, and its domain's clock: one cycle a bin.
CLOCK0 = {(0, b): 1 for b in range(4)}
LEVEL0 = {(0, 0): dict(cycles=1, busy=1), (0, 1): dict(cycles=1, busy=1, arrivals=1),
          (0, 3): dict(cycles=1, idle=1, completions=1, occupancy=3),
          (1, 1): dict(cycles=1, busy=1, occupancy=1), (2, 2): dict(cycles=1, stall1=1)}


def clock_table(d, clk):
    keys = sorted(clk)
    return write_table(d, "clocks", [("domain", "u32", [x for x, _ in keys]), ("bin", "u64", [b for _, b in keys]),
                                     ("cycles", "u64", [clk[x] for x in keys])])


def rows_table(d, rows):
    """Version 4: level 0 only (the reader builds the coarser levels), with no T and no idle (the reader
    takes them from the clocks), and the columns at mixed widths, as the writer's narrowest-fit gives them.
    occupancy_end is each row's resource and bin, so a coarser row's shows which row it took."""
    keys = sorted(rows)
    cols = [("resource", "u8", [r for r, _ in keys]), ("bin", "u16", [b for _, b in keys])]
    cols += [(c, "u32" if c == "occupancy" else "u8", [rows[x].get(c, 0) for x in keys]) for c in machine.ROW_COUNTS]
    cols.append(("occupancy_end", "u64", [10 * r + b for r, b in keys]))
    return write_table(d, "rows", cols)


STATES = [(0, 0, 200, 2, 1, 0), (0, 200, 300, 1, 2, 1), (0, 300, 400, 1, 0, 0), (2, 0, 400, 4, 0, 0)]


def build_run(root, name="hand", tweak=None, events=None, text=None, causes=None, causes_recorded=True, steps=None):
    """The hand-built machine run under root/name. `tweak(paths)` corrupts it after it is written.
    `events(E)` edits its events before they are written, and `text` replaces its program's text. With `causes` (a
    list of {from, to, kind, gate, last, at}, kinds and gates by name) its dflow is version 8 (#1023), and with
    `causes_recorded` false its level says it records none. `steps` replaces its steps: (kind, process, tile, line)
    each, kinds by index into step_kinds."""
    d = root / name
    d.mkdir(parents=True)
    (d / "structure.json").write_text(json.dumps({"format": "kpu-structure", "blocks": BLOCKS}))
    x = d / "xue"
    x.mkdir()
    states = write_table(x, "states", [("resource", "u32", [s[0] for s in STATES]), ("from_ps", "u64", [s[1] for s in STATES]),
                                       ("to_ps", "u64", [s[2] for s in STATES]), ("cycles", "u64", [s[3] for s in STATES]),
                                       ("state", "u8", [s[4] for s in STATES]), ("cause", "u8", [s[5] for s in STATES])])
    (x / "manifest.json").write_text(json.dumps({
        "format": "kpu-xue", "version": 4, "bin_ps": 100, "end_ps": 399,
        "stalls": ["no credit", "no data", "arbitration", "bank busy", "held"],
        "domains": [{"name": "kpu", "period_ps": 100.0}], "resources": RESOURCES,
        "rows": rows_table(x, LEVEL0), "clocks": clock_table(x, CLOCK0),
        "states": states, "states_from_ps": 0, "states_to_ps": 0}))
    f = d / "dflow"
    f.mkdir()
    # Events: a DMA on y's lane [0, 150) with a DMA_ROW child [10, 20); a BLOCK_MOVE on x's lane
    # [200, 300); an instant on x's lane at 300. Lanes: 0 = d/y, 1 = d/c/x.
    E = [dict(id=0, parent=machine.NONE64, action=0, lane=0, kind=0, cycle=0, end=150),
         dict(id=1, parent=0, action=machine.NONE64, lane=0, kind=13, cycle=10, end=20, row=0),
         dict(id=2, parent=machine.NONE64, action=1, lane=1, kind=1, cycle=200, end=300),
         dict(id=3, parent=machine.NONE64, action=1, lane=1, kind=7, cycle=300, end=300, row=1)]
    if events:
        E = events([dict(e) for e in E])
    col = lambda k, dflt: [e.get(k, dflt) for e in E]   # noqa: E731
    events = write_table(f, "events", [
        ("id", "u64", col("id", 0)), ("parent", "u64", col("parent", 0)), ("action", "u64", col("action", 0)),
        ("src_addr", "u64", col("src_addr", machine.NONE64)), ("dst_addr", "u64", col("dst_addr", machine.NONE64)),
        ("tile", "u32", col("tile", 0)), ("lane", "u32", col("lane", 0)), ("row", "u32", col("row", machine.NONE32)),
        ("beat", "u32", col("beat", machine.NONE32)), ("kind", "u8", col("kind", 0)), ("process", "u8", col("process", 0)),
        ("src", "u8", col("src", 0)), ("dst", "u8", col("dst", 1)), ("cycle", "u64", col("cycle", 0)),
        ("end", "u64", col("end", 0))])
    sts = steps or [(0, 0, 0, 2), (2, 1, 0, 3)]
    steps = write_table(f, "steps", [("kind", "u8", [x[0] for x in sts]), ("process", "u8", [x[1] for x in sts]),
                                     ("node", "u32", [0] * len(sts)), ("tile", "u32", [x[2] for x in sts]),
                                     ("line", "u32", [x[3] for x in sts])])
    tiles = write_table(f, "tiles", [("operand", "u32", [0, 0]), ("ti", "u32", [0, 1]), ("tj", "u32", [0, 0])])
    v8 = {}
    if causes is not None:
        cc = lambda k: [c[k] for c in causes]   # noqa: E731
        v8 = {"causes": causes_recorded, "cause_kinds": machine.CAUSE_KINDS, "gates": machine.GATES}
        tables8 = {"causes": write_table(f, "causes", [
            ("from", "u64", cc("from")), ("to", "u64", cc("to")),
            ("kind", "u8", [machine.CAUSE_KINDS.index(c["kind"]) for c in causes]),
            ("gate", "u8", [machine.GATES.index(c["gate"]) for c in causes]),
            ("last", "u8", cc("last")), ("at", "u64", cc("at"))])}
    (f / "manifest.json").write_text(json.dumps({
        **v8,
        "format": "kpu-dflow", "version": 8 if causes is not None else 7, "level": "L-CA",
        "program": {"form": "dcsp", "name": "hand",
                                                         "text": text or "csp 2\n  load X[0,0] to l3[0]:0;\n  feed X[0,0];\n"},
        "layers": ["dram", "l3", "l2", "acc", "l1", "vec"],
        "event_kinds": ["DMA", "BLOCK_MOVE", "STREAM", "COMPUTE", "DRAIN", "CREDIT", "TOKEN", "BM_ROW", "STR_ROW",
                        "DRAIN_ROW", "MESH", "VECTOR", "COMBINE", "DMA_ROW", "INDEX"],
        "step_kinds": ["load", "push", "feed", "drain", "store", "call"],
        "lanes": [{"block": "d/y"}, {"block": "d/c/x"}], "operands": [{"name": "X"}],
        "tables": {"events": events, "steps": steps, "tiles": tiles, **(tables8 if causes is not None else {})}}))
    (d / "run.json").write_text(json.dumps({"format": "kpu-run", "version": 1, "kind": "dmm", "status": "ok",
                                            "started": "2026-11-30T00:00:00Z", "result": {"finished": True},
                                            "artifacts": {"structure": "structure.json", "xue": "xue", "dflow": "dflow"}}))
    if tweak:
        tweak(d)
    return d


def patch_json(p, f):
    m = json.loads(p.read_text())
    f(m)
    p.write_text(json.dumps(m))


# ---------------------------------------------------------------------- the invariants, on any run
def under(run, node, block):
    """Whether `block` is `node` or below it, from the structure's parents alone (not machine.py's walk)."""
    if node in (None, ""):
        return True
    parent = {b["id"]: b["parent"] for b in run.blocks}
    seen = set()
    while block is not None and block not in seen:
        if block == node:
            return True
        seen.add(block)
        block = parent.get(block)
    return False


def subtree_resources(run, node):
    """The subtree's components and links: a resource is in it when its block is under `node`."""
    rs = [i for i, r in enumerate(run.resources) if under(run, node, r["block"])]
    return {i for i in rs if not run.resources[i]["link"]}, {i for i in rs if run.resources[i]["link"]}


def level0_clock(run):
    """The level-0 clocks, (domain, bin) -> cycles, from the table as read (not machine.py's index)."""
    c = run.clock_tables[0]
    return {(c["domain"][i], c["bin"][i]): c["cycles"][i] for i in range(c["_rows"])}


def check_rollup(test, run, node):
    """At every level: the rolled-up series equal the subtree's level-0 bins summed independently, T
    from the level-0 clocks (every resource, a row or none) and idle T less busy and the stalls."""
    comps, links = subtree_resources(run, node)
    L0 = run.level(0)
    clock = level0_clock(run)
    for k in range(run.n_levels):
        w = run.bin_ps << k
        nb = (run.end_ps + 1 + w - 1) // w
        x = run.xue({"node": node, "bins": str(nb)})
        test.assertEqual(x["level"], k, f"bins={nb} picks level {k}")
        want = {part: {c: [0] * nb for c in COUNTS} for part in ("components", "links")}
        for i in range(L0["_rows"]):
            r = L0["resource"][i]
            part = "components" if r in comps else "links" if r in links else None
            if part is None or L0["bin"][i] >> k >= nb:
                continue
            for c in machine.ROW_COUNTS:
                want[part][c][L0["bin"][i] >> k] += L0[c][i]
        for part, rs in (("components", comps), ("links", links)):
            w_ = want[part]
            for r in rs:
                for (dom, b), n in clock.items():
                    if dom == run.resources[r]["domain"] and b >> k < nb:
                        w_["cycles"][b >> k] += n
            w_["idle"] = [w_["cycles"][j] - w_["busy"][j] - sum(w_[s][j] for s in machine.STALLS) for j in range(nb)]
        for part in ("components", "links"):
            test.assertEqual(x[part], want[part], f"{node} level {k} {part}")


def check_windows(test, run, node, t0, t1):
    """A window's state runs and events are exactly the ones that overlap it."""
    comps, _ = subtree_resources(run, node)
    if run.states is not None:
        S = run.states
        want = sorted([S["resource"][i], S["from_ps"][i], S["to_ps"][i], S["cycles"][i], S["state"][i], S["cause"][i]]
                      for i in range(S["_rows"]) if S["resource"][i] in set(comps)
                      and S["from_ps"][i] < t1 and S["to_ps"][i] > t0)
        got = run.states_window({"node": node, "t0": str(t0), "t1": str(t1)})["rows"]
        test.assertEqual(sorted(got), want, f"states of {node} in [{t0}, {t1})")
    if run.dflow is not None:
        ev = run.dflow["events"]
        lanes = {i for i, b in enumerate(run.dflow["lanes"]) if under(run, node, b)}
        want = sorted(ev["id"][e] for e in range(run.dflow["n"]) if ev["lane"][e] in lanes
                      and ev["cycle"][e] < t1 and (ev["end"][e] > t0 or (ev["end"][e] == ev["cycle"][e] >= t0)))
        got = sorted(e["id"] for e in run.events({"node": node, "t0": str(t0), "t1": str(t1)})["events"])
        test.assertEqual(got, want, f"events of {node} in [{t0}, {t1})")


def check_totals(test, run, t0, t1, bins):
    """The map's window: every block's totals equal its subtree's xue series over the same window
    and bins, summed (xue is checked against the level-0 bins by check_rollup)."""
    t = run.totals({"t0": str(t0), "t1": str(t1), "bins": str(bins)})
    for b in run.blocks:
        x = run.xue({"node": b["id"], "t0": str(t0), "t1": str(t1), "bins": str(bins)})
        test.assertEqual((t["t0_ps"], t["t1_ps"], t["level"]), (x["t0_ps"], x["t1_ps"], x["level"]))
        for part, n in (("components", x["n_components"]), ("links", x["n_links"])):
            want = [sum(x[part][c]) for c in COUNTS] if n else None
            test.assertEqual(t["blocks"][b["id"]][part], want, (b["id"], part, t0, t1, bins))
    return t


class HandBuiltTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="kpu-machine-"))
        build_run(cls.tmp)
        cls.mrun = machine.open_run(cls.tmp, "hand")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_the_coarser_levels_are_built_from_level_0_when_a_window_asks(self):
        # #715, fix 3: the bundle holds level 0 only; level k is built the first time a window needs it.
        build_run(self.tmp, "lazy")
        self.assertEqual({p.name for p in (self.tmp / "lazy" / "xue").iterdir()},
                         {"manifest.json", "rows.bin", "clocks.bin", "states.bin"})
        run = machine.open_run(self.tmp, "lazy")
        self.assertEqual((run.n_levels, set(run._levels)), (3, {0}))   # bins 0..3: 4, 2, 1
        self.assertEqual(run.xue({"bins": "2"})["level"], 1)
        self.assertEqual(set(run._levels), {0, 1})
        L1 = run.level(1)
        self.assertEqual((list(L1["resource"]), list(L1["bin"])), ([0, 0, 1, 2], [0, 1, 0, 1]))
        self.assertEqual((list(L1["busy"]), list(L1["arrivals"]), list(L1["completions"]), list(L1["occupancy"]),
                          list(L1["stall1"])), ([2, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 3, 1, 0], [0, 0, 0, 1]))
        self.assertEqual(list(L1["occupancy_end"]), [1, 3, 11, 22])   # the later row's: (0, 1), (0, 3), (1, 1), (2, 2)
        self.assertEqual(run.clock_index(1), {0: ([0, 1], [0, 2, 4])})
        self.assertIs(run.level(1), L1)   # kept, not built again
        run.tree()                         # the top level: the run's totals
        self.assertEqual(set(run._levels), {0, 1, 2})
        L2 = run.level(2)
        self.assertEqual((list(L2["resource"]), list(L2["bin"]), list(L2["busy"])), ([0, 1, 2], [0, 0, 0], [2, 1, 0]))
        self.assertEqual(run.clock_index(2), {0: ([0], [0, 4])})

    def test_the_tree_rolls_up_each_subtree_components_and_links_apart(self):
        t = self.mrun.tree()
        by = {b["id"]: b for b in t["blocks"]}
        self.assertEqual(t["roots"], ["d"])
        self.assertEqual(by["d"]["components"]["busy"], 2)       # x's two busy bins; y stalls
        self.assertEqual(by["d"]["components"]["stall1"], 1)
        self.assertEqual(by["d"]["components"]["cycles"], 8)     # x's and y's 4 cycles each, rows or none (#715)
        self.assertEqual(by["d"]["components"]["idle"], 5)       # 8 less 2 busy and 1 stalled
        self.assertEqual(by["d"]["links"]["occupancy"], 1)       # x/l's
        self.assertEqual(by["d/c"]["components"]["cycles"], 4)   # x alone: bin 2 has no row, and counts idle
        self.assertIsNone(by["d/y"]["links"])
        self.assertEqual(by["d/c/x/l"]["resources"], ["x.l"])

    def test_the_tree_gives_the_span_the_state_runs_cover(self):
        self.assertEqual(self.mrun.tree()["states_span"], [0, 400])   # to = 0: the run's end

    def test_the_series_is_dense_and_picks_the_coarsest_level_with_enough_bins(self):
        x = self.mrun.xue({"node": "d/c", "bins": "2"})            # 4 base bins: level 1 gives 2
        self.assertEqual((x["level"], x["bin_width_ps"], x["first_bin"]), (1, 200, 0))
        self.assertEqual(x["components"]["busy"], [2, 0])
        self.assertEqual(x["components"]["occupancy"], [0, 3])
        x = self.mrun.xue({"node": "d", "t0": "150", "t1": "250", "bins": "100"})   # finer than level 0 can: level 0
        self.assertEqual((x["level"], x["t0_ps"], x["t1_ps"]), (0, 100, 300))     # widened to whole bins
        self.assertEqual(x["components"]["busy"], [1, 0])
        self.assertEqual(x["components"]["stall1"], [0, 1])

    def test_the_rollup_equals_the_resources_bins_at_every_level(self):
        for node in (None, "d", "d/c", "d/c/x", "d/c/x/l", "d/y"):
            check_rollup(self, self.mrun, node)

    def test_a_window_returns_exactly_what_overlaps_it(self):
        for node in (None, "d/c", "d/y"):
            for t0, t1 in ((0, 400), (150, 250), (199, 201), (300, 301), (299, 300), (20, 21)):
                check_windows(self, self.mrun, node, t0, t1)
        e = self.mrun.events({"node": "d/c/x", "t0": "300", "t1": "301"})["events"]
        self.assertEqual([x["kind"] for x in e], ["BM_ROW"])     # the instant at 300; the move ended at 300

    def test_states_are_the_subtree_components(self):
        s = self.mrun.states_window({"node": "d/c", "t0": "250", "t1": "350"})
        self.assertEqual(s["rows"], [[0, 200, 300, 1, 2, 1], [0, 300, 400, 1, 0, 0]])
        self.assertEqual(s["resources"][0]["name"], "x")
        s = self.mrun.states_window({"t0": "0", "t1": "400", "limit": "2"})
        self.assertTrue(s["truncated"])
        self.assertEqual(len(s["rows"]), 2)

    def test_a_flow_is_the_chain_its_step_and_the_step_s_other_events(self):
        f = self.mrun.flow({"event": "1"})
        self.assertEqual([a["id"] for a in f["ancestors"]], [0])
        self.assertIsNone(f["step"])
        f = self.mrun.flow({"event": "0"})
        self.assertEqual([c["id"] for c in f["children"]], [1])
        self.assertEqual(f["step"]["kind"], "load")
        self.assertEqual(f["step"]["text"], "load X[0,0] to l3[0]:0;")
        f = self.mrun.flow({"event": "2"})
        self.assertEqual([j["id"] for j in f["joined"]], [3])

    def test_totals_are_every_block_s_subtree_over_the_window(self):
        for t0, t1, bins in ((0, 400, 4), (0, 400, 1), (150, 250, 100), (100, 200, 1), (300, 301, 1)):
            check_totals(self, self.mrun, t0, t1, bins)
        t = self.mrun.totals({"t0": "0", "t1": "400", "bins": "4"})
        self.assertEqual(t["blocks"]["d"]["components"][COUNTS.index("busy")], 2)
        self.assertEqual(t["blocks"]["d/c/x/l"]["components"], None)       # a link's block: links only
        self.assertEqual(t["blocks"]["d/c/x/l"]["links"][COUNTS.index("occupancy")], 1)
        with self.assertRaises(machine.BadQuery):
            self.mrun.totals({"t0": "5", "t1": "5"})

    def test_a_flow_names_its_tile_and_lists_the_tile_s_transactions(self):
        f = self.mrun.flow({"event": "2"})
        self.assertEqual(f["event"]["tile_name"], "X[0,0]")
        self.assertEqual([e["id"] for e in f["tile_events"]], [0, 1, 2, 3])   # by start
        self.assertFalse(f["tile_truncated"])

    def test_own_covers_the_node_s_own_resources_and_lane_only(self):
        # d/c/x owns the component x; its child d/c/x/l owns the link x.l. d/c owns nothing.
        x = self.mrun.xue({"node": "d/c/x", "own": "1", "bins": "4"})
        self.assertEqual((x["own"], x["n_components"], x["n_links"]), (True, 1, 0))
        self.assertEqual(x["components"]["busy"], [1, 1, 0, 0])
        self.assertEqual(x["links"]["occupancy"], [0, 0, 0, 0])         # the child's link is left out
        whole = self.mrun.xue({"node": "d/c/x", "bins": "4"})
        self.assertEqual((whole["own"], whole["n_links"]), (False, 1))
        self.assertEqual(whole["links"]["occupancy"], [0, 1, 0, 0])
        empty = self.mrun.xue({"node": "d/c", "own": "1", "bins": "4"})
        self.assertEqual((empty["n_components"], empty["n_links"]), (0, 0))
        self.assertEqual(self.mrun.states_window({"node": "d/c", "own": "1"})["rows"], [])
        self.assertEqual(self.mrun.states_window({"node": "d/c/x", "own": "1"})["rows"],
                         self.mrun.states_window({"node": "d/c"})["rows"])
        self.assertEqual(self.mrun.events({"node": "d/c", "own": "1"})["events"], [])
        mine = self.mrun.events({"node": "d/c/x", "own": "1"})["events"]
        self.assertEqual(mine, self.mrun.events({"node": "d/c"})["events"])
        self.assertTrue(mine and all(e["lane"] == "d/c/x" for e in mine))
        self.assertEqual(self.mrun.xue({"node": "d/c", "own": "0"})["own"], False)

    def test_malformed_queries_are_refused(self):
        for q in ({"own": "1"}, {"node": "d", "own": "yes"}, {"node": "d", "own": "2"}):
            for window in (self.mrun.xue, self.mrun.states_window, self.mrun.events):
                with self.assertRaises(machine.BadQuery, msg=(window.__name__, q)):
                    window(q)
        for q in ({"t0": "x"}, {"t0": "-1"}, {"t0": "5", "t1": "5"}, {"bins": "0"}, {"node": "nope"},
                  {"bins": str(machine.MAX_BINS + 1)}):
            with self.assertRaises(machine.BadQuery, msg=q):
                self.mrun.xue(q)
        with self.assertRaises(machine.BadQuery):
            self.mrun.events({"kind": "CACHE"})
        with self.assertRaises(machine.BadQuery):
            self.mrun.flow({"event": "99"})
        with self.assertRaises(machine.BadQuery):
            self.mrun.flow({})


# Each corruption of the hand-built run, and that it is refused as unreadable.
MALFORMED = {
    "a list xue manifest": lambda d: (d / "xue" / "manifest.json").write_text("[]"),
    "no xue artifact": lambda d: patch_json(d / "run.json", lambda m: m["artifacts"].pop("xue")),
    "an artifact outside the run": lambda d: patch_json(d / "run.json", lambda m: m["artifacts"].update(xue="../..")),
    "a structure without blocks": lambda d: (d / "structure.json").write_text('{"blocks": 5}'),
    "a duplicate block": lambda d: patch_json(d / "structure.json", lambda m: m["blocks"].append({"id": "d"})),
    "a column past its file": lambda d: patch_json(d / "xue" / "manifest.json",
                                                   lambda m: m["rows"]["columns"][2].update(offset=10 ** 6)),
    "a table file outside the bundle": lambda d: patch_json(d / "xue" / "manifest.json",
                                                            lambda m: m["rows"].update(file="../structure.json")),
    "a resource out of range": lambda d: patch_json(d / "xue" / "manifest.json", lambda m: m["resources"].pop()),
    "a resource of no domain": lambda d: patch_json(d / "xue" / "manifest.json", lambda m: m["resources"][0].update(domain=3)),
    "bin_ps zero": lambda d: patch_json(d / "xue" / "manifest.json", lambda m: m.update(bin_ps=0)),
    "a version 2 xue": lambda d: patch_json(d / "xue" / "manifest.json", lambda m: m.update(version=2)),
    # #715, fix 3: version 3 stored every level; version 4 stores level 0, and every bin is in the run.
    "a version 3 xue": lambda d: patch_json(d / "xue" / "manifest.json", lambda m: m.update(version=3)),
    "a row past the run's last bin": lambda d: patch_cells(d, lambda m: m["rows"], 4, bin=4),
    "a clock past the run's last bin": lambda d: patch_cells(d, lambda m: m["clocks"], 3, bin=4),
    # #722's review: two rows of one bin, each within its clock, would sum past it in a coarser level.
    "a duplicate row key": lambda d: patch_cells(d, lambda m: m["rows"], 1, bin=0),
    "a run cut short of its rows": lambda d: patch_json(d / "xue" / "manifest.json", lambda m: m.update(end_ps=299)),
    "a signed count column": lambda d: patch_json(d / "xue" / "manifest.json",
                                                  lambda m: m["rows"]["columns"][2].update(dtype="i32")),
    "no clocks": lambda d: patch_json(d / "xue" / "manifest.json", lambda m: m.pop("clocks")),
    "no rows": lambda d: patch_json(d / "xue" / "manifest.json", lambda m: m.pop("rows")),
    "clocks a list": lambda d: patch_json(d / "xue" / "manifest.json", lambda m: m.update(clocks=[m["clocks"]])),
    "rows a list": lambda d: patch_json(d / "xue" / "manifest.json", lambda m: m.update(rows=[m["rows"]])),
    "rows a string": lambda d: patch_json(d / "xue" / "manifest.json", lambda m: m["rows"].update(rows="5")),
    "a dflow lane without a block": lambda d: patch_json(d / "dflow" / "manifest.json", lambda m: m["lanes"].append(5)),
    "an event on no lane": lambda d: patch_json(d / "dflow" / "manifest.json", lambda m: m["lanes"].pop()),
    "a dflow of version 6": lambda d: patch_json(d / "dflow" / "manifest.json", lambda m: m.update(version=6)),
    # The local review's: a cycle of parents made every walk of the tree endless; a NUL raised ValueError.
    "a block its own parent": lambda d: patch_json(d / "structure.json", lambda m: m["blocks"][2].update(parent="d/c/x")),
    "two blocks each other's parent": lambda d: patch_json(d / "structure.json", lambda m: (
        m["blocks"][1].update(parent="d/c/x"), m["blocks"][2].update(parent="d/c"))),
    "a NUL in an artifact": lambda d: patch_json(d / "run.json", lambda m: m["artifacts"].update(xue="x\u0000ue")),
    # #685: a dtype that is not a string; state runs that overlap, or run backwards; a run.json that
    # is not JSON, or not an object.
    "a list dtype": lambda d: patch_json(d / "xue" / "manifest.json",
                                         lambda m: m["rows"]["columns"][2].update(dtype=[])),
    "overlapping state runs": lambda d: patch_states(d, 0, to_ps=250),
    "a backward state run": lambda d: patch_states(d, 1, to_ps=150),
    # #719's review: any width is read, but only states 0-2 and the five causes; and a row's counts fit its clock.
    "a state of 3": lambda d: patch_states(d, 0, state=3),
    "a cause of 5": lambda d: patch_states(d, 1, cause=5),
    "a row busy past its clock": lambda d: patch_cells(d, lambda m: m["rows"], 0, busy=2),
    "a row stalled past its clock": lambda d: patch_cells(d, lambda m: m["rows"], 4, stall0=1),
    "a run.json that is not JSON": lambda d: (d / "run.json").write_text("{"),
    "a run.json that is a list": lambda d: (d / "run.json").write_text("[]"),
    # #688's review: the recorded state span reaches the view, so it must be integers.
    "a state span that is a string": lambda d: patch_json(d / "xue" / "manifest.json", lambda m: m.update(states_to_ps="9")),
    "a negative state span": lambda d: patch_json(d / "xue" / "manifest.json", lambda m: m.update(states_from_ps=-1)),
}


def patch_cells(d, table, row, **cols):
    """Overwrite one row's cells of an xue table (`table(manifest)` picks it), each at its column's width."""
    t = table(json.loads((d / "xue" / "manifest.json").read_text()))
    p = d / "xue" / t["file"]
    b = bytearray(p.read_bytes())
    for c in t["columns"]:
        if c["name"] in cols:
            w = struct.calcsize(FMT[c["dtype"]])
            b[c["offset"] + row * w: c["offset"] + (row + 1) * w] = struct.pack("<" + FMT[c["dtype"]], cols[c["name"]])
    p.write_bytes(bytes(b))


def patch_states(d, row, **cols):
    patch_cells(d, lambda m: m["states"], row, **cols)


class MalformedTest(unittest.TestCase):
    def test_each_malformed_run_is_unreadable_never_a_traceback(self):
        tmp = Path(tempfile.mkdtemp(prefix="kpu-machine-bad-"))
        try:
            for i, (what, tweak) in enumerate(MALFORMED.items()):
                with self.subTest(what):
                    build_run(tmp, f"bad{i}", tweak)
                    with self.assertRaises(machine.Unreadable):
                        machine.open_run(tmp, f"bad{i}")
            with self.subTest("unsorted rows"):
                def unsort(d):
                    p = d / "xue" / "rows.bin"
                    b = bytearray(p.read_bytes())
                    b[0:4], b[4:8] = struct.pack("<I", 2), struct.pack("<I", 0)   # resource column: 2, 0, ...
                    p.write_bytes(bytes(b))
                build_run(tmp, "unsorted", unsort)
                with self.assertRaises(machine.Unreadable):
                    machine.open_run(tmp, "unsorted")
            for bad_id in ("../x", "/etc", "a\0b", "nope"):
                self.assertIsNone(machine.open_run(tmp, bad_id), bad_id)
            # #685: a cached failure raises a fresh exception each time, so no traceback accumulates.
            errors = []
            for _ in range(2):
                try:
                    machine.open_run(tmp, "bad0")
                except machine.Unreadable as e:
                    errors.append(e)
            self.assertEqual(len(errors), 2)
            self.assertIsNot(errors[0], errors[1])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


    def test_a_bin_past_the_run_s_last_is_named(self):
        # #715, fix 3: every bin is in the run, so the top level is one bin.
        tmp = Path(tempfile.mkdtemp(prefix="kpu-machine-bad-"))
        try:
            for i, (tweak, msg) in enumerate((
                    (lambda d: patch_cells(d, lambda m: m["rows"], 4, bin=4), r"rows: row 4 in bin 4, past the run's last, 3"),
                    (lambda d: patch_cells(d, lambda m: m["clocks"], 3, bin=4),
                     r"clocks: row 3 in bin 4, past the run's last, 3"))):
                build_run(tmp, f"late{i}", tweak)
                with self.assertRaisesRegex(machine.Unreadable, msg):
                    machine.open_run(tmp, f"late{i}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class CacheTest(unittest.TestCase):
    def test_concurrent_first_requests_read_a_run_once_and_the_cache_is_bounded(self):
        tmp = Path(tempfile.mkdtemp(prefix="kpu-machine-cache-"))
        reads, real = [], machine.MachineRun.__init__

        def counted(self_, d, m):
            reads.append(d)
            real(self_, d, m)
        try:
            for i in range(machine.CACHED_RUNS + 2):
                build_run(tmp, f"r{i}")
            machine.MachineRun.__init__ = counted
            ts = [threading.Thread(target=machine.open_run, args=(tmp, "r0")) for _ in range(8)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(len(reads), 1)   # eight requests, one read
            for i in range(machine.CACHED_RUNS + 2):
                machine.open_run(tmp, f"r{i}")
            self.assertLessEqual(len(machine._cache), machine.CACHED_RUNS)
            self.assertNotIn(str((tmp / "r0").resolve()), machine._cache)   # the least recently used went
        finally:
            machine.MachineRun.__init__ = real
            machine._cache.clear()
            shutil.rmtree(tmp, ignore_errors=True)


def with_event(E, **e):
    return E + [dict({"parent": machine.NONE64, "action": 0, "lane": 0, "kind": 0}, **e)]


class CompareTest(unittest.TestCase):
    """Two runs of one program side by side (§3.6, step 7): transactions joined by identity."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="kpu-machine-cmp-"))
        build_run(cls.tmp, "hand")
        build_run(cls.tmp, "same")
        # The BLOCK_MOVE 50 ps longer; the DMA moved to x's lane (another place, the same transaction).
        build_run(cls.tmp, "slow", events=lambda E: [dict(e, end=350) if e["id"] == 2 else
                                                     dict(e, lane=1) if e["id"] == 0 else e for e in E])
        # A second DMA of the load's step: the first one's twin, which run A does not have.
        build_run(cls.tmp, "extra", events=lambda E: with_event(E, id=4, cycle=160, end=190))
        build_run(cls.tmp, "other", text="csp 2\n  load X[0,0] to l3[1]:0;\n  feed X[0,0];\n")
        cls.runs = {n: machine.open_run(cls.tmp, n) for n in ("hand", "same", "slow", "extra", "other")}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def cmp(self, b, **q):
        return machine.compare(self.runs["hand"], self.runs[b], {k: str(v) for k, v in q.items()})

    def test_a_run_joins_itself_event_for_event(self):
        c = self.cmp("same")
        self.assertTrue(c["same_program"])
        self.assertEqual((c["matched"], c["only_a"], c["only_b"]), (4, 0, 0))
        for p in c["pairs"]:
            self.assertEqual(p["a"], p["b"])
        self.assertEqual([p["a"]["t0_ps"] for p in c["pairs"]], [0, 10, 200, 300])   # by A's start
        self.assertEqual(c["by_kind"]["DMA"], {"matched": 1, "only_a": 0, "only_b": 0, "a_ps": 150, "b_ps": 150})

    def test_the_times_differ_and_the_place_is_not_the_identity(self):
        c = self.cmp("slow")
        self.assertEqual((c["matched"], c["only_a"], c["only_b"]), (4, 0, 0))
        bm = next(p for p in c["pairs"] if p["kind"] == "BLOCK_MOVE")
        self.assertEqual((bm["a"]["t1_ps"], bm["b"]["t1_ps"]), (300, 350))
        self.assertEqual(c["by_kind"]["BLOCK_MOVE"]["b_ps"] - c["by_kind"]["BLOCK_MOVE"]["a_ps"], 50)
        dma = next(p for p in c["pairs"] if p["kind"] == "DMA")
        self.assertEqual((dma["a"]["lane"], dma["b"]["lane"]), ("d/y", "d/c/x"))

    def test_a_transaction_only_one_run_has(self):
        c = self.cmp("extra")
        self.assertEqual((c["matched"], c["only_a"], c["only_b"]), (4, 0, 1))
        self.assertEqual([e["id"] for e in c["only"]["b"]], [4])
        self.assertEqual(c["by_kind"]["DMA"]["only_b"], 1)
        back = machine.compare(self.runs["extra"], self.runs["hand"], {})
        self.assertEqual((back["only_a"], back["only_b"]), (1, 0))

    def test_a_node_keeps_the_transactions_on_its_lanes_in_either_run(self):
        self.assertEqual(self.cmp("extra", node="d/y")["only_b"], 1)
        self.assertEqual(self.cmp("extra", node="d/c")["only_b"], 0)
        self.assertEqual(self.cmp("same", node="d/c")["matched"], 2)   # the BLOCK_MOVE and its row event
        # The DMA is on y's lane in A and x's in B: under either node.
        self.assertIn("DMA", [p["kind"] for p in self.cmp("slow", node="d/c")["pairs"]])
        self.assertIn("DMA", [p["kind"] for p in self.cmp("slow", node="d/y")["pairs"]])
        self.assertEqual(self.cmp("same", node="d/c", own=1)["matched"], 0)   # d/c's own lanes: none
        with self.assertRaises(machine.BadQuery):
            self.cmp("same", node="d/nothing")
        with self.assertRaises(machine.BadQuery):
            self.cmp("same", own=1)

    def test_different_programs_are_not_joined(self):
        c = self.cmp("other")
        self.assertFalse(c["same_program"])
        self.assertIn("different programs", c["why"])
        self.assertIsNone(c["pairs"])

    def test_the_limit_bounds_each_list_and_says_so(self):
        c = self.cmp("same", limit=2)
        self.assertEqual((len(c["pairs"]), c["matched"], c["truncated"]), (2, 4, True))
        self.assertFalse(self.cmp("same")["truncated"])


class HttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="kpu-machine-http-"))
        build_run(cls.tmp / "runs", "nested/hand")
        build_run(cls.tmp / "runs", "twin")
        build_run(cls.tmp / "runs", "broken", lambda d: (d / "xue" / "manifest.json").write_text("{"))
        build_run(cls.tmp / "runs", "chain", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS, causes=CHAIN_CAUSES)
        station_run(cls.tmp / "runs", "stations")
        build_run(cls.tmp / "runs", "untimed", lambda d: patch_json(d / "run.json", lambda m: m["artifacts"].pop("dflow")))
        cls.srv = make_server(cls.tmp / "runs", port=0, poll=3600)   # a poll of 0 would rescan in a tight loop
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def get(self, path, method="GET"):
        c = http.client.HTTPConnection(HOST, self.port, timeout=10)
        c.request(method, path)
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, r.getheader("Content-Type"), body

    def test_each_endpoint_answers_json(self):
        for path in ("tree", "xue?node=d/c&bins=2", "states?node=d/c&t0=0&t1=400", "events?t0=0&t1=400&kind=DMA",
                     "flow?event=0", "compare?with=twin", "chain?event=0", "chains"):
            status, ctype, body = self.get(f"/api/runs/nested/hand/{path}")
            self.assertEqual(status, 200, path)
            self.assertEqual(ctype, "application/json")
            json.loads(body)
        _, _, body = self.get("/api/runs/nested/hand/xue?node=d/c&bins=2")
        self.assertEqual(json.loads(body)["components"]["busy"], [2, 0])
        # The cause windows (#1023 step 4), on a version 8 run.
        status, _, body = self.get("/api/runs/chain/chain?event=4&dir=back&depth=1")
        self.assertEqual((status, len(json.loads(body)["edges"])), (200, 2))
        _, _, body = self.get("/api/runs/chain/chains")
        self.assertEqual(json.loads(body)["complete"], 1)
        # The station windows (#1023 step 4b).
        status, _, body = self.get("/api/runs/stations/stations?t=250")
        self.assertEqual((status, json.loads(body)["residencies"]), (200, True))
        status, _, body = self.get("/api/runs/stations/value?event=2")
        self.assertEqual((status, json.loads(body)["values"]), (200, [[-1, 2], [3, -4]]))
        status, _, _ = self.get("/api/runs/stations/value?event=2&station=d/c/l2/slots")
        self.assertEqual(status, 400)

    def test_errors_are_json_with_their_status(self):
        for path, want in (("/api/runs/nested/hand/xue?t0=x", 400), ("/api/runs/nope/tree", 404),
                           ("/api/runs/nested/hand/nothing", 404), ("/api/runs/broken/tree", 422),
                           ("/api/runs/../../tree", 404), ("/api/runs/nested/%2e%2e/%2e%2e/tree", 404),
                           ("/api/runs/nested/hand/compare", 400), ("/api/runs/nested/hand/compare?with=nope", 400),
                           ("/api/runs/nested/hand/compare?with=../x", 400), ("/api/runs/nope/compare?with=twin", 404),
                           ("/api/runs/chain/chain", 400), ("/api/runs/chain/chain?event=4&dir=up", 400)):
            status, ctype, body = self.get(path)
            self.assertEqual(status, want, path)
            self.assertEqual(ctype, "application/json", path)   # a 404 too (#685)
            self.assertIn("error", json.loads(body))

    def test_head_sends_headers_only(self):
        status, _, body = self.get("/api/runs/nested/hand/tree", method="HEAD")
        self.assertEqual((status, body), (200, b""))

    def test_a_machine_run_opens_in_the_machine_view(self):
        # Step 5: the run (not one artifact) has the view; the index links it; the page and its
        # module are served. With its transactions (dflow/), it opens in the Station view too (#1023 step 6).
        _, _, body = self.get("/api/runs")
        runs = {r["id"]: r for r in json.loads(body)["runs"]}
        href = "/view/machine/index.html?run=nested/hand"
        stations = "/view/stations/index.html?run=nested/hand"
        views = [{"viewer": "machine", "href": href}, {"viewer": "stations", "href": stations}]
        self.assertEqual(runs["nested/hand"]["views"], views)
        # Its structure record opens in the floorplan viewer, by URL, and its .dflow (version 7, level
        # 2) in the domain-flow debugger.
        arts = {a["name"]: a for a in runs["nested/hand"]["artifacts"]}
        self.assertEqual(arts["dflow"]["views"],
                         [{"viewer": "domainflow", "href": "/view/domainflow/index.html?bundle=/files/nested/hand/dflow/"}])
        self.assertEqual(arts["structure"]["views"],
                         [{"viewer": "floorplan",
                           "href": "/view/floorplan/index.html?structure=/files/nested/hand/structure.json"}])
        _, _, page = self.get("/list.html")   # the flat list (the workbench, /, reads /api/tree)
        self.assertIn(f'href="{href}"', page.decode("utf-8"))
        # The workbench's tree carries the run with its machine view (#927).
        _, _, tree = self.get("/api/tree?db=nested")
        self.assertEqual(json.loads(tree)["runs"]["nested/hand"]["views"], views)
        # A run without its transactions (no dflow/) has no stations to draw: the Machine view only.
        self.assertEqual(runs["untimed"]["views"], [{"viewer": "machine", "href": "/view/machine/index.html?run=untimed"}])
        for path in (href, "/view/machine/machine.js", "/view/common/live.js", stations, "/view/stations/stations.js"):
            status, _, body = self.get(path)
            self.assertEqual(status, 200, path)
            self.assertTrue(body, path)


# A result's chain (#1023 step 4): X[0,0] loaded (0, with its row 1), moved into L2 (2, its row 3), streamed (4), its
# result X[1,0] drained into L2 (5), written back to L3 (6) and stored (7). Kinds and layers as the hand run's manifest.
# Its steps: X[0,0]'s load (0), the feed (1), and X[1,0]'s store (2), which the Store (7) carries out.
CHAIN_STEPS = [(0, 0, 0, 2), (2, 1, 0, 3), (4, 0, 1, 3)]
CHAIN_EVENTS = [
    dict(id=0, parent=machine.NONE64, action=0, lane=0, kind=0, src=0, dst=1, tile=0, cycle=0, end=150),
    dict(id=1, parent=0, action=machine.NONE64, lane=0, kind=13, src=0, dst=1, tile=0, cycle=10, end=20, row=0),
    dict(id=2, parent=machine.NONE64, action=1, lane=1, kind=1, src=1, dst=2, tile=0, cycle=200, end=300),
    dict(id=3, parent=2, action=machine.NONE64, lane=1, kind=7, src=1, dst=2, tile=0, cycle=300, end=300, row=1),
    dict(id=4, parent=machine.NONE64, action=1, lane=1, kind=2, src=2, dst=4, tile=0, cycle=310, end=400),
    dict(id=5, parent=machine.NONE64, action=1, lane=1, kind=4, src=3, dst=2, tile=1, cycle=350, end=450),
    dict(id=6, parent=machine.NONE64, action=1, lane=1, kind=1, src=2, dst=1, tile=1, cycle=460, end=500),
    dict(id=7, parent=machine.NONE64, action=2, lane=0, kind=0, src=1, dst=0, tile=1, cycle=470, end=600)]
# The Move's credit set its start, and its L3 data came after it started, as a real Move's do: no bubble (it did not
# wait on the machine with its data ready). The STREAM's A operand was ready at 300 but its order gate held it to 310:
# a 10 ps bubble. The rest opened as their waiters started, or in them.
CHAIN_CAUSES = [
    dict(**{"from": 1}, to=2, kind="credit", gate="credit", last=1, at=200),
    dict(**{"from": 0}, to=2, kind="data", gate="data", last=0, at=250),
    dict(**{"from": 2}, to=4, kind="data", gate="a", last=0, at=300),
    dict(**{"from": 1}, to=4, kind="order", gate="order", last=1, at=310),
    dict(**{"from": 4}, to=5, kind="data", gate="data", last=1, at=350),
    dict(**{"from": 5}, to=6, kind="data", gate="data", last=1, at=460),
    dict(**{"from": 6}, to=7, kind="data", gate="data", last=0, at=500)]


# ---------------------------------------------------------------------- the stations (#1023 step 4b)
# The chain run's pools: an L3 tile `d/l3` (4 slots) and an L2 `d/c/l2` (2 slots), lanes 2 and 3; a Streamer's stream
# buffers and a DRAM channel, whose contents L-B does not snapshot. The residencies, as the pools would keep them:
#   0: X[0,0] in L3 slot 1, [10, 300), ready at 150, written by DMA 0, freed by BLOCK_MOVE 2
#   1: X[0,0] in L2 slot 0, [200, 400), ready at 300, written by BLOCK_MOVE 2, freed by STREAM 4
#   2: X[1,0] in L2 slot 1, [350, 500), ready at 450, written by DRAIN 5, freed by the writeback 6
#   3: X[1,0] in L3 slot 1 again, from 460, ready at 500, written by the writeback 6, held to the end
STATION_BLOCKS = [
    {"id": "d/l3", "kind": "l3_tile", "parent": "d", "resources": [{"id": "slots", "kind": "slot_pool", "slots": 4,
                                                                     "slot_bytes": 4}]},
    {"id": "d/c/l2", "kind": "l2", "parent": "d/c", "resources": [{"id": "slots", "kind": "slot_pool", "slots": 2,
                                                                   "rows_per_slot": 2, "row_bytes": 2}]},
    {"id": "d/c/st", "kind": "streamer", "parent": "d/c", "resources": [{"id": "a_lanes", "kind": "stream_buffer",
                                                                         "count": 2, "depth": 2}]},
    {"id": "d/q", "kind": "dram_channel", "parent": "d", "resources": [{"id": "dram", "kind": "memory", "banks": 4}]}]
N = machine.NONE64
RESIDENCIES = [dict(lane=2, slot=1, tile=0, layer=1, arrive=10, ready=150, release=300, writer=0, reader=2),
               dict(lane=3, slot=0, tile=0, layer=2, arrive=200, ready=300, release=400, writer=2, reader=4),
               dict(lane=3, slot=1, tile=1, layer=2, arrive=350, ready=450, release=500, writer=5, reader=6),
               dict(lane=2, slot=1, tile=1, layer=1, arrive=460, ready=500, release=N, writer=6, reader=N)]
# L-B's record of the chain run's three steps: X int8, 2 x 2 tiles. X[0,0] = [[-1, 2], [3, -4]] where step 0 left it
# (L3 slot 1) and step 1 (L2 slot 0), and in DRAM at the end; X[1,0] = [[5, 6], [7, 8]] in DRAM at the end only.
X00, X10 = [-1, 2, 3, -4], [5, 6, 7, 8]
LB_SNAPSHOTS = [dict(step=N, tile=0, layer=0, node=machine.NONE32, slot=machine.NONE32, v=X00),
                dict(step=N, tile=1, layer=0, node=machine.NONE32, slot=machine.NONE32, v=X10),
                dict(step=0, tile=0, layer=1, node=0, slot=1, v=X00),
                dict(step=1, tile=0, layer=2, node=0, slot=0, v=X00)]


def add_stations(d, residencies=RESIDENCIES, recorded=True, lb=LB_SNAPSHOTS, lb_steps=None, element="int8", role=0,
                 level="L-CA", width=2, height=2):
    """The chain run, with step 4b's stations: the pools' blocks, the residencies (none: no key), L-B's record. The
    link d/c/x/l states its credits, as every link does."""
    def blocks(m):
        m["blocks"].extend(STATION_BLOCKS)
        next(b for b in m["blocks"] if b["id"] == "d/c/x/l")["resources"] = [{"id": "credits", "kind": "queue", "depth": 2}]
    patch_json(d / "structure.json", blocks)
    f = d / "dflow"

    def dflow(m):
        m["lanes"] += [{"block": "d/l3"}, {"block": "d/c/l2"}]
        m["operands"] = [{"name": "X", "element": element}]
        m["level"] = level
        if residencies is not None:
            m["residencies"] = recorded
            if recorded:
                rc = lambda k, t: (k, t, [r[k] for r in residencies])   # noqa: E731
                m["tables"]["residencies"] = write_table(f, "residencies", [
                    rc("lane", "u32"), rc("slot", "u32"), rc("tile", "u32"), rc("layer", "u8"), rc("arrive", "u64"),
                    rc("ready", "u64"), rc("release", "u64"), rc("writer", "u64"), rc("reader", "u64")])
    patch_json(f / "manifest.json", dflow)
    if lb is None:
        return
    g = d / "lb.dflow"
    g.mkdir()
    sts = lb_steps or CHAIN_STEPS
    payload, first = bytearray(), []
    for x in lb:
        first.append(len(payload))
        payload += struct.pack(f"<{len(x['v'])}b", *x["v"])
    sc = lambda k: [x[k] for x in lb]   # noqa: E731
    (g / "manifest.json").write_text(json.dumps({
        "format": "kpu-dflow", "version": 8, "level": "L-B", "layers": ["dram", "l3", "l2", "acc", "l1", "vec"],
        "operands": [{"name": "X", "element": element, "rows": 4, "cols": 2, "tile_rows": 2, "tile_cols": 2}],
        "values": {"format": "per-operand", "expected": False, "cut_at": None},
        "tables": {
            "steps": write_table(g, "steps", [("kind", "u8", [x[0] for x in sts]), ("process", "u8", [x[1] for x in sts]),
                                              ("node", "u32", [0] * len(sts)), ("tile", "u32", [x[2] for x in sts]),
                                              ("line", "u32", [x[3] for x in sts])]),
            "tiles": write_table(g, "tiles", [("operand", "u32", [0, 0]), ("ti", "u32", [0, 1]), ("tj", "u32", [0, 0])]),
            "snapshots": write_table(g, "snapshots", [
                ("step", "u64", sc("step")), ("first", "u64", first), ("tile", "u32", sc("tile")),
                ("height", "u32", [height] * len(lb)), ("width", "u32", [width] * len(lb)), ("role", "u8", [role] * len(lb)),
                ("layer", "u8", sc("layer")), ("node", "u32", sc("node")), ("slot", "u32", sc("slot"))]),
            "elements": write_table(g, "elements", [("b", "u8", list(payload))])}}))
    patch_json(d / "run.json", lambda m: m["artifacts"].update(lb_dflow="lb.dflow"))


def station_run(root, name, **kw):
    return build_run(root, name, events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS,
                     causes=CHAIN_CAUSES, tweak=lambda d: add_stations(d, **kw))


class StationTest(unittest.TestCase):
    """The station windows (#1023 step 4b): stations and value, on the chain run with known residencies and values."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="kpu-stations-"))
        station_run(cls.tmp, "st")
        cls.mrun = machine.open_run(cls.tmp, "st")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def held(self, t, node=None):
        s = self.mrun.stations({"t": str(t), **({"node": node} if node else {})})
        return {st["block"]: [(x["slot"], x["tile_name"], x["state"]) for x in st["tiles"]]
                for st in s["stations"] if st["kind"] == "slot_pool"}

    def test_a_pool_holds_its_tiles_from_arrival_to_release_filling_until_ready(self):
        self.assertEqual(self.held(0), {"d/l3": [], "d/c/l2": []})
        self.assertEqual(self.held(10), {"d/l3": [(1, "X[0,0]", "filling")], "d/c/l2": []})
        self.assertEqual(self.held(250), {"d/l3": [(1, "X[0,0]", "ready")], "d/c/l2": [(0, "X[0,0]", "filling")]})
        # released at 300: the slot is free in the clock its release frees it
        self.assertEqual(self.held(300), {"d/l3": [], "d/c/l2": [(0, "X[0,0]", "ready")]})
        self.assertEqual(self.held(460), {"d/l3": [(1, "X[1,0]", "filling")], "d/c/l2": [(1, "X[1,0]", "ready")]})
        self.assertEqual(self.held(10 ** 9), {"d/l3": [(1, "X[1,0]", "ready")], "d/c/l2": []})   # held to the end

    def test_a_held_tile_names_its_station_times_and_events(self):
        s = self.mrun.stations({"t": "250"})
        l2 = next(st for st in s["stations"] if st["block"] == "d/c/l2")
        self.assertEqual((l2["fill"], l2["capacity"]), (1, {"slots": 2, "rows_per_slot": 2, "row_bytes": 2}))
        self.assertEqual(l2["tiles"][0], {"slot": 0, "station": "d/c/l2/slots[0]", "tile": 0, "tile_name": "X[0,0]",
                                          "state": "filling", "arrive_ps": 200, "ready_ps": 300, "release_ps": 400,
                                          "writer": 2, "reader": 4})
        last = next(st for st in self.mrun.stations({"t": "600"})["stations"] if st["block"] == "d/l3")["tiles"][0]
        self.assertEqual((last["release_ps"], last["reader"]), (None, None))

    def test_the_other_stations_say_where_their_contents_are_recorded(self):
        s = self.mrun.stations({"t": "0"})
        kinds = {st["kind"]: st for st in s["stations"]}
        self.assertIn("--aflow node=N", kinds["stream_buffer"]["note"])
        self.assertIsNone(kinds["stream_buffer"]["tiles"])
        self.assertIn("DRAM", kinds["memory"]["note"])
        self.assertNotIn("d/c/x/l", {st["block"] for st in s["stations"]})   # a link's credits are xue's
        self.assertEqual({st["block"] for st in self.mrun.stations({"t": "0", "node": "d/c"})["stations"]},
                         {"d/c/l2", "d/c/st"})

    def test_stations_needs_a_time(self):
        for q in ({}, {"t": "x"}, {"t": "-1"}, {"t": "0", "node": "nope"}):
            with self.assertRaises(machine.BadQuery, msg=q):
                self.mrun.stations(q)

    def test_a_value_is_l_b_s_snapshot_of_the_tile_where_the_event_left_it(self):
        v = self.mrun.value({"event": "2"})   # the Move into L2 slot 0: step 1's snapshot
        self.assertEqual((v["station"], v["step"], v["tile_name"], v["snapshot"], v["element"], v["source"]),
                         ("d/c/l2/slots[0]", 1, "X[0,0]", {"step": 1, "layer": "l2", "node": 0, "slot": 0}, "int8",
                          "lb.dflow"))
        self.assertEqual(v["values"], [[-1, 2], [3, -4]])
        v = self.mrun.value({"event": "0"})   # the Load into L3 slot 1: step 0's
        self.assertEqual((v["station"], v["snapshot"]["layer"], v["values"]), ("d/l3/slots[1]", "l3", [[-1, 2], [3, -4]]))

    def test_a_slot_station_gives_the_tile_it_held_as_the_event_ended(self):
        v = self.mrun.value({"event": "4", "station": "d/c/l2/slots[0]"})   # the STREAM that freed it
        self.assertEqual((v["tile_name"], v["values"]), ("X[0,0]", [[-1, 2], [3, -4]]))
        v = self.mrun.value({"event": "7", "station": "d/c/l2/slots[1]"})   # freed at 500, before the Store ended
        self.assertIsNone(v["values"])
        self.assertIn("held no tile", v["note"])

    def test_a_tile_with_no_snapshot_says_so(self):
        v = self.mrun.value({"event": "5"})   # X[1,0]'s DRAIN, in step 1: L-B left no X[1,0] snapshot by then
        self.assertEqual((v["station"], v["tile_name"], v["values"]), ("d/c/l2/slots[1]", "X[1,0]", None))
        self.assertIn("no snapshot of X[1,0]", v["note"])

    def test_a_pool_the_structure_omits_is_still_a_station_its_values_answer(self):
        def drop(d):
            add_stations(d)
            patch_json(d / "structure.json",
                       lambda m: next(b for b in m["blocks"] if b["id"] == "d/c/l2").update(resources=[]))
        build_run(self.tmp, "nopool", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS,
                  causes=CHAIN_CAUSES, tweak=drop)
        r = machine.open_run(self.tmp, "nopool")
        st = next(x for x in r.stations({"t": "250"})["stations"] if x["block"] == "d/c/l2")
        self.assertEqual((st["capacity"], st["tiles"][0]["station"]), (None, "d/c/l2/slots[0]"))
        self.assertEqual(r.value({"event": "2", "station": "d/c/l2/slots[0]"})["values"], [[-1, 2], [3, -4]])
        with self.assertRaises(machine.BadQuery):   # a block with no residencies still has no such station
            r.value({"event": "2", "station": "d/c/st/slots[0]"})

    def test_an_l1_array_or_combiner_station_names_the_flag_that_records_it(self):
        v = self.mrun.value({"event": "4", "station": "d/c/st/a_lanes"})
        self.assertIsNone(v["values"])
        self.assertIn("--aflow node=N", v["note"])

    def test_a_value_query_names_an_event_and_a_station_that_exist(self):
        for q in ({}, {"event": "99"}, {"event": "2", "station": "no-slash"}, {"event": "2", "station": "nope/slots[0]"},
                  {"event": "2", "station": "d/c/l2/banks[0]"}, {"event": "2", "station": "d/c/l2/slots"},
                  {"event": "2", "station": "d/c/l2/slots[" + "9" * 4301 + "]"}):   # past int()'s digit limit
            with self.assertRaises(machine.BadQuery, msg=q):
                self.mrun.value(q)

    def test_without_residencies_or_l_b_s_record_the_windows_say_why(self):
        for name, kw, want in (("old", dict(residencies=None), "predates residencies"),
                               ("lb", dict(recorded=False), "records no residencies"),
                               ("lt1", dict(residencies=None, level="L-T1"), "its level (L-T1) records no residencies")):
            station_run(self.tmp, name, **kw)
            r = machine.open_run(self.tmp, name)
            s = r.stations({"t": "250"})
            self.assertEqual((s["residencies"], s["note"] is not None), (False, True))
            self.assertIn(want, next(st for st in s["stations"] if st["kind"] == "slot_pool")["note"])
            self.assertIn(want, r.value({"event": "4", "station": "d/c/l2/slots[0]"})["note"])
        station_run(self.tmp, "nolb", lb=None)
        self.assertIn("no L-B record", machine.open_run(self.tmp, "nolb").value({"event": "2"})["note"])
        station_run(self.tmp, "other", lb_steps=[(0, 0, 0, 2), (2, 1, 1, 3), (4, 0, 1, 3)])   # step 1 of another tile
        self.assertIn("do not join", machine.open_run(self.tmp, "other").value({"event": "2"})["note"])
        station_run(self.tmp, "fp8", element="fp8_e4m3")   # an element this reader does not decode
        v = machine.open_run(self.tmp, "fp8").value({"event": "2"})
        self.assertEqual((v["values"], v["element"]), ([[None, None], [None, None]], "fp8_e4m3"))
        self.assertIn("not decoded", v["note"])

    def test_a_malformed_l_b_record_is_unreadable_every_time(self):
        for name, kw, edit in (("lb_role", dict(role=1), None), ("lb_flat", dict(width=0), None),
                               ("lb_narrow", dict(width=1), None),   # 2x1 of a 2x2 tile: in extent, not its tile
                               ("lb_untiled", {}, lambda m: m["operands"][0].pop("tile_rows")),
                               ("lb_outside", {}, lambda m: m["operands"][0].update(rows=2)),   # X[1,0] past it
                               ("lb_edge", {}, lambda m: m["operands"][0].update(rows=3)),   # X[1,0] is 1x2, not 2x2
                               ("lb_short", {}, lambda m: m["tables"]["elements"].update(rows=10))):
            station_run(self.tmp, name, **kw)
            if edit:
                patch_json(self.tmp / name / "lb.dflow" / "manifest.json", edit)
            r = machine.open_run(self.tmp, name)
            for _ in range(2):   # read once, refused the same way each time
                with self.assertRaises(machine.Unreadable, msg=name) as cm:
                    r.value({"event": "2"})
            if name == "lb_outside":   # named as past its operand, not as a shape of none
                self.assertIn("outside its operand", str(cm.exception))

    def test_malformed_residencies_are_unreadable(self):
        def bad(i, **kw):
            return [dict(r, **kw) if k == i else dict(r) for k, r in enumerate(RESIDENCIES)]
        for name, res in (("lane", bad(0, lane=9)), ("tile", bad(0, tile=5)), ("layer", bad(1, layer=0)),
                          ("writer", bad(1, writer=99)), ("reader", bad(1, reader=99)),
                          ("ready", bad(1, ready=100)), ("release", bad(1, release=250)),
                          ("overlap", bad(3, arrive=299)), ("after_held", RESIDENCIES + [dict(RESIDENCIES[3], arrive=900)])):
            station_run(self.tmp, f"bad_{name}", residencies=res)
            with self.assertRaises(machine.Unreadable, msg=name):
                machine.open_run(self.tmp, f"bad_{name}")
        station_run(self.tmp, "taken_as_freed", residencies=bad(3, arrive=300))   # freed at 300, taken at 300
        r = machine.open_run(self.tmp, "taken_as_freed")
        # The Move that freed L3 slot 1 as X[1,0] took it: the slot's value at the Move is the tile it read.
        self.assertEqual(r.value({"event": "2", "station": "d/l3/slots[1]"})["tile_name"], "X[0,0]")
        self.assertEqual(r.value({"event": "6", "station": "d/l3/slots[1]"})["tile_name"], "X[1,0]")
        # The file's order is not the slot's: the reader orders a slot's residencies by arrival.
        station_run(self.tmp, "reversed", residencies=list(reversed(bad(3, arrive=300))))
        r = machine.open_run(self.tmp, "reversed")
        self.assertEqual(r.value({"event": "2", "station": "d/l3/slots[1]"})["tile_name"], "X[0,0]")
        # A flag that is not a boolean, with its table there to read.
        build_run(self.tmp, "bad_flag", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS,
                  causes=CHAIN_CAUSES, tweak=lambda d: (add_stations(d), patch_json(
                      d / "dflow" / "manifest.json", lambda m: m.update(residencies=1))))
        with self.assertRaises(machine.Unreadable):
            machine.open_run(self.tmp, "bad_flag")
        # Residencies from a level that says it records none.
        build_run(self.tmp, "bad_unrecorded", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS,
                  causes=CHAIN_CAUSES, tweak=lambda d: (add_stations(d), patch_json(
                      d / "dflow" / "manifest.json", lambda m: m.update(residencies=False))))
        with self.assertRaises(machine.Unreadable):
            machine.open_run(self.tmp, "bad_unrecorded")
        build_run(self.tmp, "bad_resources", tweak=lambda d: patch_json(
            d / "structure.json", lambda m: m["blocks"][0].update(resources={"id": "x"})))
        with self.assertRaises(machine.Unreadable):
            machine.open_run(self.tmp, "bad_resources")


class ChainTest(unittest.TestCase):
    """The cause windows (#1023 step 4): chain and chains, on hand-built version 8 runs with known edges."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="kpu-chain-"))
        build_run(cls.tmp, "chain", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS, causes=CHAIN_CAUSES)
        cls.mrun = machine.open_run(cls.tmp, "chain")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def edges(self, c):
        return sorted((e["from"], e["to"], e["gate"]) for e in c["edges"])

    def test_a_chain_walks_back_to_what_opened_its_gates(self):
        c = self.mrun.chain({"event": "4", "dir": "back"})
        self.assertTrue(c["causes"])
        self.assertEqual(self.edges(c), [(0, 2, "data"), (1, 2, "credit"), (1, 4, "order"), (2, 4, "a")])
        self.assertEqual({e["id"]: e["hops"] for e in c["events"]}, {4: 0, 2: -1, 1: -1, 0: -2})
        held = next(e for e in c["edges"] if e["gate"] == "order")
        self.assertEqual((held["kind"], held["at_ps"], held["last"]), ("order", 310, True))

    def test_a_chain_walks_forward_to_what_it_opened_and_both_ways(self):
        self.assertEqual(self.edges(self.mrun.chain({"event": "4", "dir": "fwd"})),
                         [(4, 5, "data"), (5, 6, "data"), (6, 7, "data")])
        self.assertEqual(len(self.mrun.chain({"event": "4"})["edges"]), 7)   # both, the default

    def test_depth_and_limit_bound_a_chain(self):
        c = self.mrun.chain({"event": "4", "dir": "back", "depth": "1"})
        self.assertEqual(self.edges(c), [(1, 4, "order"), (2, 4, "a")])
        self.assertFalse(c["truncated"])
        c = self.mrun.chain({"event": "4", "limit": "2"})
        self.assertEqual((len(c["edges"]), c["truncated"]), (2, True))
        # Every event listed is the start or an end of a returned edge (the cut both ways drops the others).
        ends = {4} | {x[k] for x in c["edges"] for k in ("from", "to")}
        self.assertEqual({x["id"] for x in c["events"]}, ends)

    def test_both_ways_walks_each_direction_on_its_own(self):
        # A loop through the STREAM (4 -> 5 -> 2 -> 4, a record the producer does not refuse): going back from 4
        # visits 5 and the edge 5 -> 2, which must not stop the forward walk reaching 5's effects, 6 and 7.
        causes = CHAIN_CAUSES + [dict(**{"from": 5}, to=2, kind="credit", gate="credit", last=0, at=180)]
        build_run(self.tmp, "cycle", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS, causes=causes)
        run = machine.open_run(self.tmp, "cycle")
        fwd = {x["id"] for x in run.chain({"event": "4", "dir": "fwd"})["events"]}
        back = {x["id"] for x in run.chain({"event": "4", "dir": "back"})["events"]}
        both = run.chain({"event": "4"})
        self.assertEqual({x["id"] for x in both["events"]}, fwd | back)
        self.assertTrue({5, 6, 7} <= fwd, fwd)
        self.assertEqual(len(both["edges"]), len({(x["from"], x["to"], x["gate"]) for x in both["edges"]}))

    def test_a_chain_s_queries_are_checked(self):
        for q in ({}, {"event": "99"}, {"event": "4", "dir": "up"}, {"event": "4", "depth": "0"}):
            with self.assertRaises(machine.BadQuery, msg=q):
                self.mrun.chain(q)

    def test_a_complete_chain_with_its_bubble(self):
        c = self.mrun.chains({})
        self.assertEqual((c["complete"], c["incomplete"], c["bubbles"]), (1, 0, 1))
        r = c["results"][0]
        self.assertEqual((r["event"]["id"], r["stored"], r["reaches_l3"], r["reaches_dram"], r["missing"]),
                         (5, True, True, True, []))
        self.assertEqual(r["bubbles"], [{"event": 4, "kind": "order", "gate": "order", "by": 1, "cost_ps": 10}])

    def test_a_chain_that_stops_short_is_incomplete(self):
        # Back: the Move names no producer, so the chain ends at it, not at DRAM. Forward: the store has no data edge.
        # And forward: the writeback has no data edge, so the result never reaches L3 (nor DRAM).
        for name, drop, why in (("no_l3_cause", (0, 2), "missing"), ("no_store_cause", (6, 7), "reaches_dram"),
                                ("no_writeback_cause", (5, 6), "reaches_l3")):
            build_run(self.tmp, name, events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS,
                      causes=[c for c in CHAIN_CAUSES if (c["from"], c["to"]) != drop])
            c = machine.open_run(self.tmp, name).chains({})
            self.assertEqual((c["complete"], c["incomplete"]), (0, 1), name)
            r = c["results"][0]
            stops = [(e["id"], e["dir"]) for e in r["missing"]]
            if why == "missing":
                self.assertEqual(stops, [(2, "back")])
            elif why == "reaches_dram":   # it stops at the writeback
                self.assertEqual((r["stored"], r["reaches_l3"], r["reaches_dram"], stops), (True, True, False, [(6, "fwd")]))
            else:   # it stops at the result itself
                self.assertEqual((r["reaches_l3"], r["reaches_dram"], stops), (False, False, [(5, "fwd")]))

    def test_a_chain_whose_data_loops_back_without_an_end_is_incomplete(self):
        # The result's data comes from the writeback (6), whose data comes from it (5): no DMA Load is reached, and the
        # loop's events are where it stops.
        causes = [c for c in CHAIN_CAUSES if c["to"] != 5] + [dict(**{"from": 6}, to=5, kind="data", gate="data",
                                                                    last=1, at=350)]
        build_run(self.tmp, "loop", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS, causes=causes)
        r = machine.open_run(self.tmp, "loop").chains({})["results"][0]
        self.assertEqual((r["complete"], [(e["id"], e["dir"]) for e in r["missing"]]), (False, [(5, "back"), (6, "back")]))

    def test_a_looping_operand_branch_is_incomplete_beside_a_loaded_one(self):
        # The STREAM (4) has its A from the loaded Move (2) and a second data gate from a loop, 8 <-> 9, no Load in it.
        def more(E):
            return [dict(e) for e in CHAIN_EVENTS] + [
                dict(id=8, parent=machine.NONE64, action=1, lane=1, kind=1, src=1, dst=2, tile=0, cycle=200, end=210),
                dict(id=9, parent=machine.NONE64, action=1, lane=1, kind=1, src=1, dst=2, tile=0, cycle=220, end=230)]
        causes = CHAIN_CAUSES + [dict(**{"from": 8}, to=4, kind="data", gate="b", last=0, at=230),
                                 dict(**{"from": 9}, to=8, kind="data", gate="data", last=0, at=205),
                                 dict(**{"from": 8}, to=9, kind="data", gate="data", last=1, at=220)]
        build_run(self.tmp, "branch_loop", events=more, causes=causes, steps=CHAIN_STEPS)
        r = machine.open_run(self.tmp, "branch_loop").chains({})["results"][0]
        self.assertFalse(r["complete"])
        self.assertEqual({e["id"] for e in r["missing"] if e["dir"] == "back"}, {8, 9})

    def test_an_untiled_result_is_not_complete(self):
        def untile(E):
            E = [dict(e) for e in CHAIN_EVENTS]
            for x in (5, 6, 7):
                E[x]["tile"] = machine.NONE32
            return E
        build_run(self.tmp, "untiled", events=untile, causes=CHAIN_CAUSES, steps=CHAIN_STEPS)
        r = machine.open_run(self.tmp, "untiled").chains({})["results"][0]
        self.assertEqual((r["complete"], r["reaches_l3"], r["reaches_dram"]), (False, False, False))

    def test_the_bubble_total_counts_each_wait_once(self):
        # Two results (5 and 8, X[1,0] and X[0,0]) whose chains both pass the held STREAM (4): one bubble.
        def more(E):
            return [dict(e) for e in CHAIN_EVENTS] + [
                dict(id=8, parent=machine.NONE64, action=1, lane=1, kind=4, src=3, dst=2, tile=0, cycle=410, end=420),
                dict(id=9, parent=machine.NONE64, action=1, lane=1, kind=1, src=2, dst=1, tile=0, cycle=430, end=440)]
        causes = CHAIN_CAUSES + [dict(**{"from": 4}, to=8, kind="data", gate="data", last=1, at=410),
                                 dict(**{"from": 8}, to=9, kind="data", gate="data", last=1, at=430)]
        build_run(self.tmp, "shared", events=more, causes=causes, steps=CHAIN_STEPS)
        c = machine.open_run(self.tmp, "shared").chains({})
        self.assertEqual((len(c["results"]), c["complete"], c["bubbles"]), (2, 2, 1))
        self.assertEqual([len(r["bubbles"]) for r in c["results"]], [1, 1])

    def test_a_stored_result_whose_store_the_record_lacks_is_incomplete(self):
        # The program stores X[1,0] (its store step), but the record has no Store event: not complete at L3 alone.
        build_run(self.tmp, "store_lost", events=lambda E: [dict(e) for e in CHAIN_EVENTS[:7]], steps=CHAIN_STEPS,
                  causes=[c for c in CHAIN_CAUSES if c["to"] != 7])
        r = machine.open_run(self.tmp, "store_lost").chains({})["results"][0]
        self.assertEqual((r["complete"], r["stored"], r["reaches_l3"], r["reaches_dram"]), (False, True, True, False))
        self.assertEqual([(e["id"], e["dir"]) for e in r["missing"]], [(6, "fwd")])

    def test_an_unstored_result_need_only_reach_l3(self):
        # The program has no store step for X[1,0].
        build_run(self.tmp, "unstored", events=lambda E: [dict(e) for e in CHAIN_EVENTS[:7]], steps=CHAIN_STEPS[:2],
                  causes=[c for c in CHAIN_CAUSES if c["to"] != 7])
        r = machine.open_run(self.tmp, "unstored").chains({})["results"][0]
        self.assertEqual((r["complete"], r["stored"], r["reaches_l3"]), (True, False, True))
        # ... and is incomplete when it does not.
        build_run(self.tmp, "unstored_no_l3", events=lambda E: [dict(e) for e in CHAIN_EVENTS[:7]], steps=CHAIN_STEPS[:2],
                  causes=[c for c in CHAIN_CAUSES if c["to"] not in (6, 7)])
        r = machine.open_run(self.tmp, "unstored_no_l3").chains({})["results"][0]
        self.assertEqual((r["complete"], r["stored"], r["reaches_l3"]), (False, False, False))
        self.assertEqual([(e["id"], e["dir"]) for e in r["missing"]], [(5, "fwd")])

    def test_another_tile_s_writeback_and_store_do_not_complete_a_chain(self):
        # The result's data goes on (8) into another tile, X[0,0], written to L3 (9) and stored (10); its own
        # writeback (6) and Store (7) have no data edge. Reaching X[0,0]'s does not complete X[1,0]'s chain.
        def more(E):
            return [dict(e) for e in CHAIN_EVENTS] + [
                dict(id=8, parent=machine.NONE64, action=1, lane=1, kind=11, src=2, dst=2, tile=0, cycle=460, end=470),
                dict(id=9, parent=machine.NONE64, action=1, lane=1, kind=1, src=2, dst=1, tile=0, cycle=480, end=500),
                dict(id=10, parent=machine.NONE64, action=0, lane=0, kind=0, src=1, dst=0, tile=0, cycle=510, end=600)]
        causes = [c for c in CHAIN_CAUSES if c["to"] not in (6, 7)] + [
            dict(**{"from": 5}, to=8, kind="data", gate="a", last=1, at=460),
            dict(**{"from": 8}, to=9, kind="data", gate="data", last=1, at=480),
            dict(**{"from": 9}, to=10, kind="data", gate="data", last=1, at=510)]
        build_run(self.tmp, "other_tile", events=more, causes=causes, steps=CHAIN_STEPS)
        r = machine.open_run(self.tmp, "other_tile").chains({})["results"][0]
        self.assertEqual((r["event"]["id"], r["complete"], r["reaches_l3"], r["reaches_dram"]), (5, False, False, False))

    def test_a_record_without_causes_opens_and_says_why(self):
        build_run(self.tmp, "v7")
        build_run(self.tmp, "none", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS, causes=[], causes_recorded=False)
        for name, note in (("v7", "version 7"), ("none", "records no causes")):
            run = machine.open_run(self.tmp, name)
            c = run.chain({"event": "0"})
            self.assertEqual((c["causes"], c["edges"], c["events"]), (False, [], []), name)
            self.assertIn(note, c["note"])
            cs = run.chains({})
            self.assertEqual((cs["causes"], cs["results"]), (False, []), name)
            self.assertIn(note, cs["note"])

    def test_malformed_causes_are_unreadable(self):
        def gates(d):   # two short: neither this list nor the one before `lane`
            patch_json(d / "dflow" / "manifest.json", lambda m: m.update(gates=m["gates"][:-2]))
        build_run(self.tmp, "bad_gates", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS, causes=CHAIN_CAUSES, tweak=gates)
        # A lane cause in a record whose gates are from before `lane`: a gate past its own list.
        def before_lane(d):
            patch_json(d / "dflow" / "manifest.json", lambda m: m.update(gates=m["gates"][:-1]))
        build_run(self.tmp, "bad_lane", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS,
                  causes=CHAIN_CAUSES + [dict(**{"from": 2}, to=4, kind="data", gate="lane", last=0, at=300)],
                  tweak=before_lane)
        build_run(self.tmp, "bad_from", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS,
                  causes=CHAIN_CAUSES + [dict(**{"from": 99}, to=2, kind="data", gate="data", last=0, at=250)])
        # last set where the edge opened before its event started, and clear where it set the start (dflow_mesh.cpp).
        for name, i, last in (("bad_last_set", 1, 1), ("bad_last_clear", 0, 0)):
            cs = [dict(c) for c in CHAIN_CAUSES]
            cs[i]["last"] = last
            build_run(self.tmp, name, events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS, causes=cs)
        # An event its own cause, and causes from a level that says it records none (dflow_mesh.cpp refuses both).
        build_run(self.tmp, "bad_self", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS,
                  causes=CHAIN_CAUSES + [dict(**{"from": 5}, to=5, kind="data", gate="data", last=0, at=400)])
        build_run(self.tmp, "bad_unrecorded", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS,
                  causes=CHAIN_CAUSES, causes_recorded=False)
        for name in ("bad_gates", "bad_lane", "bad_from", "bad_last_set", "bad_last_clear", "bad_self", "bad_unrecorded"):
            with self.assertRaises(machine.Unreadable, msg=name):
                machine.open_run(self.tmp, name)

    def test_a_record_from_before_the_lane_gate_opens(self):
        def before_lane(d):
            patch_json(d / "dflow" / "manifest.json", lambda m: m.update(gates=m["gates"][:-1]))
        build_run(self.tmp, "before_lane", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS,
                  causes=CHAIN_CAUSES, tweak=before_lane)
        self.assertEqual(machine.open_run(self.tmp, "before_lane").chains({})["complete"], 1)

    def test_a_pass_s_lane_edges_carry_its_chain_back(self):
        # The STREAM (4) names its A operand only as a lane (step 5's pass): its chain still reaches the Load.
        causes = [dict(c, gate="lane") if (c["from"], c["to"]) == (2, 4) else c for c in CHAIN_CAUSES]
        build_run(self.tmp, "lane", events=lambda E: [dict(e) for e in CHAIN_EVENTS], steps=CHAIN_STEPS, causes=causes)
        run = machine.open_run(self.tmp, "lane")
        self.assertEqual(run.chains({})["complete"], 1)
        self.assertIn(("lane", 2), {(e["gate"], e["from"]) for e in run.chain({"event": "4", "dir": "back"})["edges"]})

    def test_a_result_held_to_the_end_completes_forward(self):
        # X[1,0] stays in L2 slot 1 to the end, read by no one (`reads 0`): no writeback, no Store, no drain or store
        # step. Its chain is complete at its slot.
        held = [dict(r) for r in RESIDENCIES[:3]]
        held[2].update(release=machine.NONE64, reader=machine.NONE64)
        def run(name, steps, residencies, events=6, finished=True):
            def tweak(d):
                add_stations(d, residencies=residencies, lb=None)
                patch_json(d / "run.json", lambda m: m.update(result={"finished": finished}))
            build_run(self.tmp, name, events=lambda E: [dict(e) for e in CHAIN_EVENTS[:events]], steps=steps,
                      causes=[c for c in CHAIN_CAUSES if c["to"] < events], tweak=tweak)
            return machine.open_run(self.tmp, name).chains({})["results"][0]
        r = run("held", CHAIN_STEPS[:2], held)
        self.assertEqual((r["complete"], r["held"], r["reaches_l3"], r["missing"]), (True, True, False, []))
        # Not held, each a chain that stops short at the result: the program drains the tile (a drain the record lost),
        # or stores it; or the residency was released; or the record has no residencies. And (CodeRabbit on #1043) the
        # residency is in L3, or of another tile, or never READY; or the run stalled, which leaves its unread slots
        # unreleased too.
        def variant(**kw):
            v = [dict(x) for x in held]
            v[2].update(**kw)
            return v
        for name, steps, res, done in (("held_drained", CHAIN_STEPS[:2] + [(3, 1, 1, 3)], held, True),
                                       ("held_stored", CHAIN_STEPS, held, True),
                                       ("held_released", CHAIN_STEPS[:2], variant(release=500), True),
                                       ("held_unrecorded", CHAIN_STEPS[:2], None, True),
                                       ("held_in_l3", CHAIN_STEPS[:2], variant(layer=1), True),
                                       ("held_other_tile", CHAIN_STEPS[:2], variant(tile=0, slot=1), True),
                                       ("held_stalled", CHAIN_STEPS[:2], held, False),
                                       ("held_never_ready", CHAIN_STEPS[:2], variant(ready=machine.NONE64), True)):
            r = run(name, steps, res, finished=done)
            self.assertEqual((r["complete"], r["held"], [(e["id"], e["dir"]) for e in r["missing"]]),
                             (False, False, [(5, "fwd")]), name)


class P4Test(unittest.TestCase):
    """The recorded P4 run (2x2): the invariants on a real machine's records."""

    @classmethod
    def setUpClass(cls):
        if P4 is None:
            raise unittest.SkipTest("no P4 run directory given")
        cls.mrun = machine.open_run(P4.parent, P4.name)

    def test_the_rollup_at_every_level(self):
        for node in (None, "dmm2x2/l3[0]", "dmm2x2/mc[0]/dma[0]", "dmm2x2/l3[0]/bm[4]"):
            check_rollup(self, self.mrun, node)

    def test_the_tree_totals_are_the_whole_run(self):
        t = self.mrun.tree()
        root = next(b for b in t["blocks"] if b["id"] == t["roots"][0])
        whole = self.mrun.xue({"bins": "1"})
        self.assertEqual(root["components"], {c: sum(v) for c, v in whole["components"].items()})

    def test_narrow_windows(self):
        end = self.mrun.end_ps
        for node in (None, "dmm2x2/l3[0]", "dmm2x2/mc[0]/dma[0]"):
            for t0, t1 in ((0, end + 1), (end // 3, end // 3 + 1000), (end // 2, end // 2 + 1), (end - 5000, end)):
                check_windows(self, self.mrun, node, t0, t1)

    def test_the_map_s_totals(self):
        end = self.mrun.end_ps
        check_totals(self, self.mrun, end // 4, end // 2, 16)
        t = self.mrun.totals({"bins": "1"})
        whole = {b["id"]: b for b in self.mrun.tree()["blocks"]}
        for bid, v in t["blocks"].items():   # the whole run: the tree's totals
            want = whole[bid]["components"]
            self.assertEqual(v["components"], [want[c] for c in COUNTS] if want else None, bid)

    def test_the_same_program_timed_differently_joins_one_for_one(self):
        # machine_run_p4_l2fast: P4 with its L2 at 500 MHz, beside machine_run_p4.
        if not (P4.parent / "machine_run_p4_l2fast" / "run.json").is_file():
            self.skipTest("no machine_run_p4_l2fast beside the P4 run")
        fast = machine.open_run(P4.parent, "machine_run_p4_l2fast")
        c = machine.compare(self.mrun, fast, {})
        n = self.mrun.dflow["n"]
        self.assertEqual((c["same_program"], c["matched"], c["only_a"], c["only_b"]), (True, n, 0, 0))
        a = {e["id"]: e for e in self.mrun.events({})["events"]}
        b = {e["id"]: e for e in fast.events({})["events"]}
        for p in c["pairs"]:
            self.assertEqual(p["a"], a[p["a"]["id"]])
            self.assertEqual(p["b"], b[p["b"]["id"]])
            self.assertEqual((p["a"]["kind"], p["a"]["tile_name"], p["a"]["action"]),
                             (p["b"]["kind"], p["b"]["tile_name"], p["b"]["action"]))
        self.assertNotEqual(c["end_ps"][0], c["end_ps"][1])
        self.assertTrue(any(p["a"]["t1_ps"] - p["a"]["t0_ps"] != p["b"]["t1_ps"] - p["b"]["t0_ps"] for p in c["pairs"]))

    def test_the_recorded_gemm_s_chains_are_complete(self):
        # machine_run_gemm (a 2x2 gemm, beside the P4 run): every C tile's chain reaches A's and B's tiles in DRAM, and
        # C in DRAM, by the causes the machine recorded (#1023 step 4).
        if not (P4.parent / "machine_run_gemm" / "run.json").is_file():
            self.skipTest("no machine_run_gemm beside the P4 run")
        gemm = machine.open_run(P4.parent, "machine_run_gemm")
        c = gemm.chains({})
        self.assertTrue(c["causes"])
        self.assertGreater(c["complete"], 0)
        self.assertEqual(c["incomplete"], 0, [r["missing"] or r for r in c["results"] if not r["complete"]][:2])
        for r in c["results"]:
            self.assertTrue(r["stored"] and r["reaches_dram"] and r["back_events"] > 3, r["event"])
        # A chain back from a result names its command and, through it, the Moves that fed it.
        back = gemm.chain({"event": str(c["results"][0]["event"]["id"]), "dir": "back"})
        kinds = {e["kind"] for e in back["events"]}
        self.assertTrue({"STREAM", "BLOCK_MOVE", "DMA"} <= kinds, kinds)

    def test_the_stations_fill_is_xue_s_occupancy_in_every_bin(self):
        # #1023 step 4b: the recorded residencies live at each bin's last picosecond are each pool's occupancy_end, on
        # P4, the gemm and the add (each beside the P4 run when recorded).
        runs = [self.mrun] + [machine.open_run(P4.parent, n) for n in ("machine_run_gemm", "machine_run_add")
                              if (P4.parent / n / "run.json").is_file() and P4.parent / n != P4]
        for name, run in zip(["the P4 run", "machine_run_gemm", "machine_run_add"], runs):
            self.assertIsNotNone(run.residencies, run.residencies_note)
            L0 = run.level(0)
            pools = {st["block"] for st in run.stations({"t": "0"})["stations"] if st["kind"] == "slot_pool"}
            self.assertTrue(pools, name)
            used = 0   # the pools that held a tile (P4 runs on two of its four nodes)
            for block in sorted(pools):
                res = next(i for i in run.own[run.block_at[block]] if not run.resources[i]["link"])
                end = {L0["bin"][i]: L0["occupancy_end"][i] for i in range(len(L0["bin"])) if L0["resource"][i] == res}
                held, seen = 0, 0
                for b in range(run.end_ps // run.bin_ps + 1):
                    held = end.get(b, held)
                    st = run.stations({"t": str((b + 1) * run.bin_ps - 1), "node": block})["stations"]
                    fill = next(x["fill"] for x in st if x["block"] == block and x["kind"] == "slot_pool")
                    self.assertEqual(fill, held, (name, block, b))
                    seen += held
                used += seen > 0
            self.assertGreaterEqual(used, 4, name)   # two nodes' L3 and L2, at least

    def test_an_input_tile_s_value_at_every_station_is_its_value_in_dram(self):
        # #1023 step 4b: an input operand's tiles are never written, so wherever an event put one, L-B's snapshot there
        # is its final, in DRAM.
        if not (P4.parent / "machine_run_gemm" / "run.json").is_file():
            self.skipTest("no machine_run_gemm beside the P4 run")
        gemm = machine.open_run(P4.parent, "machine_run_gemm")
        V, note = gemm._lb_record()
        self.assertIsNotNone(V, note)
        n = 0
        for r in gemm.residencies:
            name = gemm._tile_name(r["tile"])
            if not name.startswith(("A[", "B[")) or r["writer"] == machine.NONE64:
                continue
            v = gemm.value({"event": str(gemm.dflow["events"]["id"][r["writer"]])})
            self.assertEqual((v["tile_name"], v["station"]), (name, gemm._station_of(r["lane"], r["slot"])))
            fin, w = V["finals"][name], machine.ELEMENT_BYTES[V["finals"][name]["type"]]
            at = lambda i, j: fin["first"] + (i * fin["cols"] + j) * w   # noqa: E731
            want = [[machine._decode(bytes(V["bytes"][at(i, j):at(i, j) + w]), fin["type"]) for j in range(fin["cols"])]
                    for i in range(fin["rows"])]
            self.assertEqual(v["values"], want, name)
            self.assertNotEqual(v["snapshot"]["layer"], "dram", name)   # the station's snapshot, not the final
            n += 1
        self.assertGreater(n, 8)
        st = next(x for x in gemm.stations({"t": "0"})["stations"] if x["kind"] == "pe_grid")
        self.assertIn("--aflow", gemm.value({"event": "0", "station": f"{st['block']}/{st['id']}"})["note"])

    def test_flows_name_their_tiles(self):
        f = self.mrun.flow({"event": "0"})
        self.assertRegex(f["event"]["tile_name"] or "", r"^\w+\[\d+,\d+\]$")
        self.assertIn(0, [e["id"] for e in f["tile_events"]])
        starts = [e["t0_ps"] for e in f["tile_events"]]
        self.assertEqual(starts, sorted(starts))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if args:
        P4 = Path(args[0]).resolve()
    unittest.main(argv=[sys.argv[0]] + [a for a in sys.argv[1:] if a.startswith("-")])
