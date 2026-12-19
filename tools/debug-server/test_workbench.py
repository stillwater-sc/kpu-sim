#!/usr/bin/env python3
"""
Tests for the debug server's workbench (#927): its model (tools/debug-server/ui/model.js), which tabs a
run has, the state the URL carries and the tree's filter, run under Node; and live.js's embedded check,
which keeps an embedded view from opening an event stream of its own. The server's side (the tree and
the directories, confined to the root) is in test_kpu_debug_server.py.

    python3 test_workbench.py

Node.js is needed (put it on PATH); without it the tests skip.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2026 Stillwater Supercomputing, Inc.
"""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE / "ui" / "model.js"
LIVE = HERE.parents[1] / "tools" / "visualization" / "common" / "live.js"


def node(source, data=None):
    """Run `source` under Node with `W` the model, `L` live.js and `D` the JSON `data`; its stdout as JSON."""
    exe = shutil.which("node")
    if not exe:
        raise unittest.SkipTest("Node.js not on PATH")
    with tempfile.TemporaryDirectory(prefix="workbench-js-") as tmp:
        d = Path(tmp) / "d.json"
        d.write_text(json.dumps(data), encoding="utf-8")
        js = Path(tmp) / "t.js"
        js.write_text("const W = require(%s);\nconst L = require(%s);\n"
                      "const D = JSON.parse(require('fs').readFileSync(%s, 'utf8'));\n%s\n"
                      % (json.dumps(str(MODEL)), json.dumps(str(LIVE)), json.dumps(str(d)), source), encoding="utf-8")
        p = subprocess.run([exe, str(js)], capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(p.stderr)
    return json.loads(p.stdout)


def out(expr):
    return "process.stdout.write(JSON.stringify(%s));" % expr


VIEWERS = {"memflow": {"title": "Memory-side debugger"}, "dram-timing": {"title": "DRAM timing diagram"},
           "domainflow": {"title": "Domain-flow viewer"}, "machine": {"title": "Machine view"},
           "array": {"title": "PE-array view"}, "occupancy": {"title": "Occupancy viewer"}}

# A machine run as /api/tree lists it: two DMA engines' records, L-B's and L-CA's dflow, a summary.
RUN = {"id": "runs/pe16", "status": "ok", "device": "dmm1x1_pe16", "program": "matmul",
       "views": [{"viewer": "machine", "href": "/view/machine/index.html?run=runs/pe16"}],
       "artifacts": [
           {"name": "summary", "kind": "summary", "url": "/files/runs/pe16/summary.txt", "views": []},
           {"name": "mflow_dma1", "kind": "mflow", "url": "/files/runs/pe16/mem.dma1.mflow/",
            "views": [{"viewer": "memflow", "href": "/view/memflow/index.html?bundle=/files/runs/pe16/mem.dma1.mflow/"},
                      {"viewer": "dram-timing", "href": "/view/dram-timing/timing.html?bundle=/files/runs/pe16/mem.dma1.mflow/"}]},
           {"name": "mflow", "kind": "mflow", "url": "/files/runs/pe16/mem.mflow/",
            "views": [{"viewer": "memflow", "href": "/view/memflow/index.html?bundle=/files/runs/pe16/mem.mflow/"},
                      {"viewer": "dram-timing", "href": "/view/dram-timing/timing.html?bundle=/files/runs/pe16/mem.mflow/"}]},
           {"name": "lb_dflow", "kind": "dflow", "url": "/files/runs/pe16/lb.dflow/",
            "views": [{"viewer": "domainflow", "href": "/view/domainflow/index.html?bundle=/files/runs/pe16/lb.dflow/"}]},
           {"name": "dflow", "kind": "dflow", "url": "/files/runs/pe16/dflow/",
            "views": [{"viewer": "domainflow", "href": "/view/domainflow/index.html?bundle=/files/runs/pe16/dflow/"},
                      {"viewer": "occupancy", "href": "/view/occupancy/index.html?bundle=/files/runs/pe16/dflow/"}]},
           {"name": "aflow", "kind": "aflow", "url": "/files/runs/pe16/aflow/",
            "views": [{"viewer": "array", "href": "/view/array/index.html?bundle=/files/runs/pe16/aflow/"}]},
           {"name": "trace", "kind": "trace", "url": "/files/runs/pe16/trace.json", "views": []}]}

TREE = {"name": "runs", "path": "runs", "kind": "dir", "runs": ["runs/notes"], "dirs": [
    {"name": "dmm1x1_pe16", "path": "runs", "kind": "group", "dirs": [], "runs": ["runs/pe16", "runs/pe16_mm48"]},
    {"name": "dmm4x4_pe16", "path": "runs", "kind": "group", "dirs": [], "runs": ["runs/mesh4"]},
    {"name": "old", "path": "runs/old", "kind": "dir", "dirs": [], "runs": ["runs/old/pe16os"]}]}
RUNS = {"runs/pe16": {"device": "dmm1x1_pe16", "program": "matmul", "status": "ok"},
        "runs/pe16_mm48": {"device": "dmm1x1_pe16", "program": "matmul", "status": "failed"},
        "runs/mesh4": {"device": "dmm4x4_pe16", "program": "matmul", "status": "ok"},
        "runs/old/pe16os": {"device": None, "status": "ok"},
        "runs/notes": {"device": None, "kind": "trace"}}


class Tabs(unittest.TestCase):
    def test_one_tab_a_viewer_in_the_workbench_order(self):
        tabs = node(out("W.tabsFor(D.run, D.viewers).map(t => [t.id, t.title, t.kind, t.choices.map(c => c.artifact)])"),
                    {"run": RUN, "viewers": VIEWERS})
        self.assertEqual(tabs, [
            ["summary", "Summary", "summary", ["summary"]],
            ["machine", "Machine view", "view", [None]],
            ["domainflow", "Domain-flow viewer", "view", ["dflow", "lb_dflow"]],   # L-CA's first, by name
            ["array", "PE-array view", "view", ["aflow"]],
            ["occupancy", "Occupancy viewer", "view", ["dflow"]],
            ["memflow", "Memory-side debugger", "view", ["mflow", "mflow_dma1"]],   # engine 0 first
            ["dram-timing", "DRAM timing diagram", "view", ["mflow", "mflow_dma1"]]])

    def test_a_trace_has_no_tab_and_a_bare_bundle_has_its_viewer(self):
        bare = {"id": "x.mflow", "views": [], "artifacts": [
            {"name": "x.mflow", "kind": "mflow", "url": "/files/x.mflow/",
             "views": [{"viewer": "memflow", "href": "/view/memflow/index.html?bundle=/files/x.mflow/"}]}]}
        self.assertEqual(node(out("W.tabsFor(D.run, D.viewers).map(t => t.id)"), {"run": bare, "viewers": VIEWERS}),
                         ["memflow"])
        self.assertEqual(node(out("W.tabsFor(null, D.viewers)"), {"viewers": VIEWERS}), [])
        # A viewer the server does not title is named by its id, after the ones the workbench orders.
        other = {"id": "o", "views": [], "artifacts": [
            {"name": "s", "kind": "structure", "url": "/files/o/s.json",
             "views": [{"viewer": "zz-new", "href": "/view/zz-new/index.html?structure=/files/o/s.json"}]},
            {"name": "summary", "kind": "summary", "url": "/files/o/summary.txt", "views": []}]}
        self.assertEqual(node(out("W.tabsFor(D.run, D.viewers).map(t => [t.id, t.title])"), {"run": other, "viewers": VIEWERS}),
                         [["summary", "Summary"], ["zz-new", "zz-new"]])

    def test_the_tab_and_record_shown(self):
        r = node(out("""(() => { const t = W.tabsFor(D.run, D.viewers); return [
            W.pickTab(t, "memflow").id, W.pickTab(t, "tileflow").id, W.pickTab(t, "").id,
            W.pickChoice(W.pickTab(t, "memflow"), "mflow_dma1").href,
            W.pickChoice(W.pickTab(t, "memflow"), "gone").artifact,
            W.pickTab([], "x"), W.pickChoice(null, "x")]; })()"""), {"run": RUN, "viewers": VIEWERS})
        self.assertEqual(r, ["memflow", "summary", "summary",
                             "/view/memflow/index.html?bundle=/files/runs/pe16/mem.dma1.mflow/", "mflow", None, None])
        # A run with no summary shows its first view.
        self.assertEqual(node(out("W.pickTab([{id: 'array'}, {id: 'memflow'}], 'tileflow').id")), "array")


class State(unittest.TestCase):
    def test_the_url_carries_the_database_run_view_and_record(self):
        r = node(out("""[W.parseState("?db=runs&run=runs%2Fpe16&view=memflow&art=mflow_dma1"),
                         W.formatState({db: "runs", run: "runs/pe16 x", view: "", art: ""}),
                         W.formatState({db: "", run: "", view: "", art: ""}),
                         W.parseState("")]"""))
        self.assertEqual(r[0], {"db": "runs", "run": "runs/pe16", "view": "memflow", "art": "mflow_dma1"})
        self.assertEqual(r[1], "?db=runs&run=runs%2Fpe16+x")
        self.assertEqual(r[2], "?db=")   # the root, named: told apart from a URL with no db
        self.assertEqual(r[3], {"db": "", "run": "", "view": "", "art": ""})

    def test_an_embedded_view_is_marked(self):
        r = node(out("""[W.embedHref("/view/memflow/index.html?bundle=/files/a%20b/m.mflow/"),
                         W.embedHref("/view/array/index.html?bundle=/files/x/aflow/&node=0#t=5"),
                         W.embedHref("/view/machine/index.html?run=runs/pe16&embed=1"),
                         W.embedHref("/view/floorplan/index.html")]"""))
        # The server's URL as it is, embed=1 appended before the fragment; once only.
        self.assertEqual(r, ["/view/memflow/index.html?bundle=/files/a%20b/m.mflow/&embed=1",
                             "/view/array/index.html?bundle=/files/x/aflow/&node=0&embed=1#t=5",
                             "/view/machine/index.html?run=runs/pe16&embed=1",
                             "/view/floorplan/index.html?embed=1"])

    def test_live_js_does_not_watch_when_embedded(self):
        r = node(out("""[L.embedded("?bundle=/files/x/&embed=1"), L.embedded("?bundle=/files/x/"),
                         L.embedded("?embed=0"), L.embedded("")]"""))
        self.assertEqual(r, [True, False, False, False])

    def test_a_run_belongs_to_its_database(self):
        r = node(out("""[W.inDatabase("runs/pe16", "runs"), W.inDatabase("runs2/pe16", "runs"),
                         W.inDatabase("runs/pe16", ""), W.inDatabase("runs", "runs"), W.leaf("runs/a/b"), W.leaf("b")]"""))
        self.assertEqual(r, [True, False, True, True, "b", "b"])


class Tree(unittest.TestCase):
    def test_the_filter_keeps_the_matching_runs_and_their_folders(self):
        r = node(out("""[["failed", "PE16_MM", "dmm4x4", "pe16os", "nothing", "  "].map(t => {
            const f = W.filterTree(D.tree, D.runs, t);
            return W.visibleRuns(f); }), W.filterTree(D.tree, D.runs, "") === D.tree]"""), {"tree": TREE, "runs": RUNS})
        self.assertEqual(r[0], [["runs/pe16_mm48"], ["runs/pe16_mm48"], ["runs/mesh4"], ["runs/old/pe16os"], [],
                                ["runs/pe16", "runs/pe16_mm48", "runs/mesh4", "runs/old/pe16os", "runs/notes"]])
        self.assertTrue(r[1])

    def test_the_arrow_keys_step_through_the_open_folders(self):
        r = node(out("""[W.visibleRuns(D.tree),
                         W.visibleRuns(D.tree, n => W.folderKey(n) !== W.folderKey({kind: "group", path: "runs", name: "dmm1x1_pe16"})),
                         W.folderKey({kind: "group", path: "lab", name: "s1"}), W.folderKey({kind: "dir", path: "lab#s1"}),
                         W.folderKey({kind: "dir", path: "runs/old"})]"""),
                 {"tree": TREE})
        self.assertEqual(r[0], ["runs/pe16", "runs/pe16_mm48", "runs/mesh4", "runs/old/pe16os", "runs/notes"])
        self.assertEqual(r[1], ["runs/mesh4", "runs/old/pe16os", "runs/notes"])
        # A group and a directory never share a key, whatever the directory is named.
        self.assertNotEqual(r[2], r[3])
        # Nor do the runs naming no device and a device that shares their group's label.
        k = node(out("""[W.folderKey({kind: "group", path: "lab", name: "(no device)", unassigned: true}),
                         W.folderKey({kind: "group", path: "lab", name: "(no device)"})]"""))
        self.assertNotEqual(k[0], k[1])
        self.assertEqual(r[4], '["dir","runs/old"]')

    def test_the_page_scripts_parse(self):
        # The DOM scripts cannot run under Node, but they must parse.
        exe = shutil.which("node")
        if not exe:
            self.skipTest("Node.js not on PATH")
        for f in ("workbench.js", "perfetto.js", "model.js"):
            p = subprocess.run([exe, "--check", str(HERE / "ui" / f)], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, f + ": " + p.stderr)


if __name__ == "__main__":
    unittest.main()
