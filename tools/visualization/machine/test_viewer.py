#!/usr/bin/env python3
"""
Tests for the Machine view (docs/plans/debug-server-hierarchy-views.md step 5): its logic,
machine.js, run under Node, and the page's script syntax-checked.

Usage: python3 test_viewer.py [<machine run directory>]

With a run directory (tests/cycle/test_cycle_machine_dflow.cpp writes machine_run_p4), the view's
logic is also run over the debug server's own windows of that run, served over HTTP as the page
reads them:
  - every block with resources has exactly one row, by place fully open, and by layer;
  - the card's numbers equal the server's counts, summed here independently;
  - an open block's own row and its children's rows add up to its folded row: nothing counted twice.

Node.js is needed (put it on PATH); without it the tests skip.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import http.client
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
MODULE = HERE / "machine.js"
PAGE = HERE / "index.html"
sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
from kpu_debug.server import HOST, make_server  # noqa: E402

RUN = None
COUNTS = ["cycles", "arrivals", "completions", "busy", "idle", "stall0", "stall1", "stall2", "stall3", "stall4",
          "occupancy"]


def node(source, data=None):
    """Run `source` under Node with `M` the module and `D` the JSON `data`; its stdout as JSON."""
    exe = shutil.which("node")
    if not exe:
        raise unittest.SkipTest("Node.js not on PATH")
    with tempfile.TemporaryDirectory(prefix="machine-view-") as tmp:
        d = Path(tmp) / "d.json"
        d.write_text(json.dumps(data), encoding="utf-8")
        js = Path(tmp) / "t.js"
        js.write_text("const M = require(%s);\nconst D = JSON.parse(require('fs').readFileSync(%s, 'utf8'));\n%s\n"
                      % (json.dumps(str(MODULE)), json.dumps(str(d)), source), encoding="utf-8")
        p = subprocess.run([exe, str(js)], capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(p.stderr)
    return json.loads(p.stdout)


def out(expr):
    return "process.stdout.write(JSON.stringify(%s));" % expr


# A small tree: a die with a cluster (a mover x that owns a resource and has a link child, and a
# streamer s), a DMA engine y beside the cluster, and a block with no resources anywhere under it.
TREE = {"bin_ps": 100, "end_ps": 399, "stalls": ["no credit", "no data", "arbitration", "bank busy", "held"],
        "domains": [{"name": "kpu", "period_ps": 100.0}],
        "blocks": [{"id": "m/die", "kind": "die", "parent": None, "resources": []},
                   {"id": "m/c", "kind": "cluster", "parent": "m/die", "resources": []},
                   {"id": "m/c/bm[10]", "kind": "block_mover", "parent": "m/c", "resources": ["x10"]},
                   {"id": "m/c/bm[2]", "kind": "block_mover", "parent": "m/c", "resources": ["x2"]},
                   {"id": "m/c/bm[2]/l", "kind": "link", "parent": "m/c/bm[2]", "resources": ["x2.l"]},
                   {"id": "m/c/s", "kind": "streamer", "parent": "m/c", "resources": ["s"]},
                   {"id": "m/y", "kind": "dma_engine", "parent": "m/die", "resources": ["y"]},
                   {"id": "m/empty", "kind": "io", "parent": "m/die", "resources": []}]}


def counts(**kw):
    return {c: kw.get(c, 0) for c in COUNTS}


class LogicTest(unittest.TestCase):
    def test_the_page_script_parses_and_loads_its_module(self):
        page = PAGE.read_text(encoding="utf-8")
        self.assertIn('<script src="machine.js"></script>', page)
        self.assertIn('<script src="../common/live.js"></script>', page)
        scripts = re.findall(r"<script>(.*?)</script>", page, re.S)
        self.assertEqual(len(scripts), 1)
        exe = shutil.which("node")
        if not exe:
            self.skipTest("Node.js not on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in (("page.js", scripts[0]), ("machine.js", MODULE.read_text(encoding="utf-8"))):
                f = Path(tmp) / name
                f.write_text(text, encoding="utf-8")
                p = subprocess.run([exe, "--check", str(f)], capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, name + ": " + p.stderr)
        # KPU terms: buffers and credits, never a cache's.
        for word in ("cache hit", "cache miss", "evict"):
            self.assertNotIn(word, page.lower())

    def test_a_tree_it_cannot_walk_is_refused(self):
        bad = {"cycle": [{"id": "a", "parent": "b"}, {"id": "b", "parent": "a"}],
               "duplicate": [{"id": "a", "parent": None}, {"id": "a", "parent": None}],
               "no id": [{"parent": None}]}
        got = node("const r = {};\nfor (const [k, b] of Object.entries(D)) { try { M.tree({ blocks: b }); r[k] = null; }"
                   " catch (e) { r[k] = e.message; } }\n" + out("r"), bad)
        for k, v in got.items():
            self.assertIsNotNone(v, k)

    def test_a_block_whose_parent_is_absent_is_a_root_as_the_server_says(self):
        # #688's review: the view refused a tree the server serves.
        got = node(out("M.tree({ blocks: [{ id: 'd/c', parent: 'd' }, { id: 'd/c/x', parent: 'd/c' }] }).roots"))
        self.assertEqual(got, ["d/c"])

    def test_rows_by_place_fold_and_give_an_open_block_its_own_row(self):
        got = node("const T = M.tree(D), keys = rs => rs.map(r => r.key);\n" + out(
            "{ folded: keys(M.rowsByPlace(T, new Set())),"
            "  top: keys(M.rowsByPlace(T, new Set(['m/die']))),"
            "  open: keys(M.rowsByPlace(T, new Set(['m/die', 'm/c', 'm/c/bm[2]']))),"
            "  links: keys(M.rowsByPlace(T, new Set(['m/die', 'm/c', 'm/c/bm[2]']), { links: true })),"
            "  depth: M.rowsByPlace(T, new Set(['m/die', 'm/c'])).map(r => r.depth) }"), TREE)
        self.assertEqual(got["folded"], ["m/die"])
        # m/empty holds no resource: no row. The record's order is kept by place.
        self.assertEqual(got["top"], ["m/die", "m/c", "m/y"])
        # bm[2]'s only child is a link: with links hidden it has no children to open, and no own row.
        self.assertEqual(got["open"], ["m/die", "m/c", "m/c/bm[10]", "m/c/bm[2]", "m/c/s", "m/y"])
        self.assertEqual(got["links"], ["m/die", "m/c", "m/c/bm[10]", "m/c/bm[2]", "m/c/bm[2]#self",
                                        "m/c/bm[2]/l", "m/c/s", "m/y"])
        self.assertEqual(got["depth"], [0, 1, 2, 2, 2, 1])

    def test_rows_by_layer_follow_the_pipeline_and_sort_naturally(self):
        got = node("const T = M.tree(D);\n" + out(
            "{ folded: M.rowsByLayer(T, new Set()).map(r => [r.key, r.members]),"
            "  open: M.rowsByLayer(T, new Set(['layer:block_mover'])).map(r => [r.key, r.self, r.depth]),"
            "  links: M.layers(T, { links: true }).map(g => g.kind),"
            "  q: M.queries(M.rowsByLayer(T, new Set())[1]) }"), TREE)
        self.assertEqual(got["folded"], [["layer:dma_engine", ["m/y"]],
                                         ["layer:block_mover", ["m/c/bm[2]", "m/c/bm[10]"]],
                                         ["layer:streamer", ["m/c/s"]]])
        self.assertEqual(got["open"], [["layer:dma_engine", False, 0], ["layer:block_mover", False, 0],
                                       ["layer:block_mover/m/c/bm[2]", True, 1],
                                       ["layer:block_mover/m/c/bm[10]", True, 1], ["layer:streamer", False, 0]])
        self.assertEqual(got["links"], ["dma_engine", "block_mover", "streamer", "link"])
        # A layer's row is its members' own windows, summed.
        self.assertEqual(got["q"], [{"node": "m/c/bm[2]", "own": True}, {"node": "m/c/bm[10]", "own": True}])

    def test_the_laws_come_from_counts(self):
        c = counts(cycles=200, arrivals=9, completions=10, busy=150, idle=20, stall1=20, stall3=10, occupancy=400)
        got = node(out("[M.laws(D.c), M.dominant(D.c), M.laws(D.z), M.dominant(D.z)]"), {"c": c, "z": counts()})
        L, dom, Z, zdom = got
        self.assertEqual((L["X"], L["U"], L["S"], L["N"], L["R"]), (0.05, 0.75, 15, 2, 40))
        self.assertAlmostEqual(L["N"], L["X"] * L["R"])          # Little's law, from the counts
        self.assertAlmostEqual(L["busy"] + L["idle"] + L["stalled"], 1)
        self.assertEqual(L["stall"], [0, 0.1, 0, 0.05, 0])
        self.assertEqual(dom, 1)
        self.assertEqual((Z["U"], Z["X"], Z["R"], zdom), (None, None, None, -1))

    def test_a_window_s_value_is_its_summed_counts_never_a_mean_of_rates(self):
        # Two bins: U 1.0 over 1 cycle and U 0 over 99. The mean of rates says 0.5; the counts say 0.01.
        resp = {"components": {c: [0, 0] for c in COUNTS}}
        resp["components"]["cycles"] = [1, 99]
        resp["components"]["busy"] = [1, 0]
        resp["components"]["idle"] = [0, 99]
        got = node(out("M.laws(M.total(D)).U"), resp)
        self.assertEqual(got, 0.01)

    def test_a_link_only_child_is_measured_by_its_links(self):
        # #688's review: link children showed dashes (their components' null counts).
        z = {c: [0] for c in COUNTS}
        comp = {"n_components": 1, "n_links": 1, "components": {**z, "busy": [3], "cycles": [4]}, "links": {**z, "busy": [9], "cycles": [9]}}
        link = {"n_components": 0, "n_links": 1, "components": z, "links": {**z, "busy": [2], "cycles": [8]}}
        none = {"n_components": 0, "n_links": 0, "components": z, "links": z}
        got = node(out("[M.childCounts(D.c), M.childCounts(D.l), M.childCounts(D.n)].map(c => c && M.laws(c).U)"),
                   {"c": comp, "l": link, "n": none})
        self.assertEqual(got, [0.75, 0.25, None])

    def test_strips_and_summed_series(self):
        a = {"t0_ps": 0, "bin_width_ps": 100, "components": {c: [0, 0, 0] for c in COUNTS}}
        a["components"].update(cycles=[4, 4, 0], busy=[1, 0, 0], stall2=[2, 0, 0], stall0=[1, 0, 0], idle=[0, 4, 0])
        b = json.loads(json.dumps(a))
        b["components"]["busy"] = [3, 4, 0]
        b["components"]["stall2"] = [0, 0, 0]
        b["components"]["stall0"] = [0, 0, 0]
        b["components"]["idle"] = [0, 0, 0]
        short = {"components": {c: [0] for c in COUNTS}}
        got = node(out("{ a: M.strip(D.a), sum: M.strip(M.addSeries([D.a, D.b])),"
                       "  bad: (() => { try { M.addSeries([D.a, D.short]); return null; } catch (e) { return e.message; } })() }"),
                   {"a": a, "b": b, "short": short})
        self.assertEqual(got["a"][0], {"u": 0.25, "cause": 2, "stalled": 0.5, "counted": True})
        self.assertEqual(got["a"][2]["counted"], False)
        self.assertEqual(got["sum"][0], {"u": 0.5, "cause": 2, "stalled": 0.25, "counted": True})
        self.assertEqual(got["sum"][1]["u"], 0.5)
        self.assertIsNotNone(got["bad"])

    def test_the_window_stays_in_the_run_and_zoom_keeps_its_point(self):
        got = node(out("{ z: M.zoom([0, 1000], 250, 0.5, 1000, 10), out: M.zoom([0, 1000], 500, 4, 1000, 10),"
                       "  min: M.zoom([400, 500], 450, 0.01, 1000, 10), pan: M.pan([0, 100], -50, 1000, 10),"
                       "  end: M.pan([800, 1000], 500, 1000, 10), x: M.axis(100, 300, 400).x(200),"
                       "  t: M.axis(100, 300, 400).t(100) }"))
        self.assertEqual(got["z"], [125, 625])         # 250 stays at a quarter of the window
        self.assertEqual(got["out"], [0, 1000])        # never wider than the run
        self.assertEqual(got["min"][1] - got["min"][0], 10)
        self.assertEqual(got["pan"], [0, 100])
        self.assertEqual(got["end"], [800, 1000])
        self.assertEqual((got["x"], got["t"]), (200, 150))

    def test_a_run_shorter_than_the_minimum_span_is_shown_whole(self):
        # The local review's: min > end let the window run past the run's end.
        got = node(out("[M.zoom([0, 50], 25, 0.5, 50, 400), M.pan([0, 50], 30, 50, 400), M.clampWindow(10, 20, 50, 400)]"))
        self.assertEqual(got, [[0, 50], [0, 50], [0, 50]])

    def test_a_window_outside_the_recorded_states_draws_the_strip(self):
        # #688's review: a run with state runs over part of it drew blank rows outside that part.
        T = {"bin_ps": 100, "resp": {"has_states": True, "has_events": True, "states_span": [1000, 5000]}}
        got = node(out("[[1000, 2000], [500, 2000], [4000, 6000], [0, 900]].map(w => M.drawsDetail({ id: 'a', kids: false }, w, D, 4000))"), T)
        self.assertEqual(got, [True, False, False, False])

    def test_a_run_with_no_states_or_events_draws_strips_at_every_zoom(self):
        # The local review's: such a run's leaf rows took the detail branch and drew nothing.
        T = lambda s, e: {"bin_ps": 100, "resp": {"has_states": s, "has_events": e}}
        leaf, folded = {"id": "a", "kids": False}, {"id": "a", "kids": True}
        got = node(out("[M.drawsDetail(D.leaf, [0, 1000], D.none, 4000), M.drawsDetail(D.leaf, [0, 1000], D.st, 4000),"
                       " M.drawsDetail(D.leaf, [0, 1000], D.ev, 4000), M.drawsDetail(D.leaf, [0, 1e9], D.st, 4000),"
                       " M.drawsDetail(D.folded, [0, 1000], D.st, 4000),"
                       " M.drawsDetail({ ...D.folded, self: true }, [0, 1000], D.st, 4000),"
                       " M.drawsDetail({ members: ['a'] }, [0, 1000], D.st, 4000)]"),
                   {"leaf": leaf, "folded": folded, "none": T(False, False), "st": T(True, False), "ev": T(False, True)})
        self.assertEqual(got, [False, True, True, False, False, True, False])

    def test_a_link_s_row_keeps_its_strip(self):
        # The local review's: a link-only leaf took the detail branch and drew nothing (no state runs).
        got = node("const T = M.tree(D); T.resp.has_states = true;\n" + out(
            "[M.drawsDetail({ id: 'm/c/bm[2]/l', kids: false }, [0, 100], T, 4000),"
            " M.drawsDetail({ id: 'm/c/s', kids: false }, [0, 100], T, 4000)]"), TREE)
        self.assertEqual(got, [False, True])

    def test_every_transaction_stays_inside_its_row(self):
        # The local review's: past five sub-lanes, lanes fell below the row's clip, undrawn and unpointable.
        got = node(out("[2, 6, 40].map(n => { const L = M.laneLayout(n, 12, 2);"
                       " return { shown: L.shown, folded: L.folded, h: L.h,"
                       "   bottom: Math.max(...Array.from({ length: n }, (_, k) => (L.lane(k) + 1) * L.h)) }; })"))
        self.assertEqual(got[0], {"shown": 2, "folded": 0, "h": 6, "bottom": 12})
        for g in got[1:]:
            self.assertEqual(g["shown"], 6)
            self.assertLessEqual(g["bottom"], 12)
        self.assertEqual((got[1]["folded"], got[2]["folded"]), (0, 34))

    def test_a_pan_never_waits_behind_the_windows_it_left(self):
        # The local review's: a paint's queued requests ran before the current window's. Now a later
        # paint drops them (rejected with STALE, their cache entries gone); the card's are kept.
        got = node("""
const sent = [], pending = [];
const R = M.requests(url => new Promise(res => { sent.push(url); pending.push(() => res({ url })); }), 1);
const out = {};
const p0 = R.get('w0/a', true);            // sent at once (the one slot)
const p1 = R.get('w0/b', true);            // queued
const p2 = R.get('w0/c', true);            // queued, asked again by the next paint
const card = R.get('w0/card', false);      // queued, the card's
R.next();
R.get('w0/c', true);
const p3 = R.get('w1/a', true);
const settled = {};
for (const [k, p] of Object.entries({ p0, p1, p2, card, p3 }))
  p.then(v => { settled[k] = 'ok'; }, e => { settled[k] = e === M.STALE ? 'stale' : e.message; });
(async () => {
  for (let i = 0; i < 10; i++) { await new Promise(r => setTimeout(r, 0)); if (pending.length) pending.shift()(); }
  await new Promise(r => setTimeout(r, 0));
  const again = R.get('w0/b', true);       // a dropped URL is asked afresh, not the stale promise
  again.then(() => {}, () => {});
  await new Promise(r => setTimeout(r, 0));
  process.stdout.write(JSON.stringify({ sent, settled, fresh: again !== p1 }));
})();""")
        self.assertEqual(got["sent"], ["w0/a", "w0/c", "w0/card", "w1/a", "w0/b"])
        self.assertEqual(got["settled"], {"p0": "ok", "p1": "stale", "p2": "ok", "card": "ok", "p3": "ok"})
        self.assertTrue(got["fresh"])

    def test_rulers_tick_at_one_two_five(self):
        got = node(out("[M.ticks(0, 100000, 1000, 10), M.ticks(0, 100000, 4000, 10), M.ticks(5, 5, 1000, 10)]"))
        self.assertEqual(got[0]["step"], 10)
        self.assertEqual([t["cycle"] for t in got[0]["ticks"]][:3], [0, 10, 20])
        self.assertEqual(got[1]["step"], 5)            # 25 l2 cycles over 10 ticks: 2.5, so 5
        self.assertEqual(got[2]["ticks"], [])

    def test_transactions_pack_into_lanes_that_never_overlap(self):
        ev = [{"id": 1, "t0_ps": 0, "t1_ps": 100}, {"id": 2, "t0_ps": 50, "t1_ps": 150}, {"id": 3, "t0_ps": 100, "t1_ps": 200},
              {"id": 4, "t0_ps": 120, "t1_ps": 120}, {"id": 5, "t0_ps": 120, "t1_ps": 120}]
        got = node(out("M.packLanes(D)"), ev)
        lane = {p["e"]["id"]: p["lane"] for p in got["placed"]}
        self.assertEqual(lane[1], 0)
        self.assertEqual(lane[2], 1)
        self.assertEqual(lane[3], 0)                   # starts as 1 ends
        self.assertNotEqual(lane[4], lane[5])          # two instants at one time do not share a lane
        for a in ev:
            for b in ev:
                if a["id"] < b["id"] and lane[a["id"]] == lane[b["id"]]:
                    ea, eb = max(a["t1_ps"], a["t0_ps"] + 1), max(b["t1_ps"], b["t0_ps"] + 1)
                    self.assertTrue(ea <= b["t0_ps"] or eb <= a["t0_ps"], (a, b))

    def test_the_card_asks_for_bins_that_cover_its_window_closely(self):
        got = node(out("[M.cardBins([0, 500], 100), M.cardBins([1000, 9000], 1000), M.cardBins([0, 1e12], 1000),"
                       " M.cardBins([0, 1], 1000)]"))
        self.assertEqual(got, [7, 10, 4096, 3])
        # #688's review: a narrow window straddling a boundary asked for one bin, and the coarsest
        # level's one bin is the whole run. The server's level choice, ported: the window must stay
        # within its base bins plus the two it straddles.
        def level(t0, t1, want, bin_ps=1000, levels=4):
            for k in range(levels - 1, -1, -1):
                w = bin_ps << k
                if (t1 + w - 1) // w - t0 // w >= want:
                    return k
            return 0
        for t0, t1 in ((3800, 4200), (0, 500), (999, 1001), (1000, 9000), (2500, 7600)):
            bins = node(out("M.cardBins([%d, %d], 1000)" % (t0, t1)))
            self.assertEqual(level(t0, t1, bins), 0, (t0, t1, bins))

    def test_the_card_s_transactions_cover_the_window_it_shows(self):
        # The local review's: the histogram asked for [150, 250) while the card showed [100, 300).
        got = node(out("[M.covered([{ t0_ps: 100, t1_ps: 300 }]), M.covered([{ t0_ps: 100, t1_ps: 300 }, { t0_ps: 0, t1_ps: 200 }])]"))
        self.assertEqual(got, [[100, 300], [0, 300]])

    def test_an_option_s_value_is_not_taken_for_the_run(self):
        # The local review's: "-k histogram" made "histogram" the run directory and dropped it from -k.
        self.assertEqual(split_args(["-k", "histogram"]), (None, ["-k", "histogram"]))
        self.assertEqual(split_args([str(HERE), "-v"]), (str(HERE), ["-v"]))
        self.assertEqual(split_args([]), (None, []))

    def test_the_latency_histogram_buckets_by_powers_of_two(self):
        ev = [{"t0_ps": 0, "t1_ps": d} for d in (0, 500, 1000, 1999, 2000, 7000)]
        got = node(out("M.histogram(D, 1000)"), ev)
        self.assertEqual([(b["lo"], b["hi"], b["n"]) for b in got], [(0, 1, 2), (1, 2, 2), (2, 4, 1), (4, 8, 1)])

    def test_the_children_table_sorts_by_any_column_nulls_last(self):
        cs = {"m/c": counts(cycles=10, busy=2, stall4=5), "m/y": counts(cycles=10, busy=8)}
        got = node("const T = M.tree(D.t);\nconst f = id => D.c[id] || null;\n" + out(
            "{ U: M.childTable(T, 'm/die', f, 'U').map(r => r.id), held: M.childTable(T, 'm/die', f, 'stall4').map(r => r.id),"
            "  none: M.childTable(T, 'm/c', () => null, 'U').map(r => r.id) }"), {"t": TREE, "c": cs})
        self.assertEqual(got["U"], ["m/y", "m/c"])
        self.assertEqual(got["held"], ["m/c", "m/y"])
        self.assertEqual(got["none"], ["m/c/bm[2]", "m/c/bm[10]", "m/c/s"])   # all null: natural order


class RunTest(unittest.TestCase):
    """The view's logic over the debug server's own windows of a recorded run, over HTTP."""

    @classmethod
    def setUpClass(cls):
        if RUN is None:
            raise unittest.SkipTest("no run directory given")
        run = Path(RUN).resolve()
        cls.id = run.name
        cls.srv = make_server(run.parent, port=0, poll=3600)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.tree = cls.get("tree")

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    @classmethod
    def get(cls, endpoint, **q):
        qs = "&".join(f"{k}={quote(str(v), safe='')}" for k, v in q.items())
        c = http.client.HTTPConnection(HOST, cls.srv.server_address[1], timeout=60)
        c.request("GET", f"/api/runs/{quote(cls.id)}/{endpoint}?{qs}")
        r = c.getresponse()
        body = json.loads(r.read())
        c.close()
        if r.status != 200:
            raise AssertionError(f"{endpoint} {q}: {r.status} {body}")
        return body

    def test_every_block_with_resources_has_one_row_in_each_order(self):
        got = node("const T = M.tree(D);\nconst all = new Set(T.order);\n" + out(
            "{ place: M.rowsByPlace(T, all).map(r => [r.id, r.self, r.kids]),"
            "  layer: M.rowsByLayer(T, new Set(M.layers(T).map(g => 'layer:' + g.kind))).filter(r => r.id).map(r => r.id) }"),
            self.tree)
        owners = sorted(b["id"] for b in self.tree["blocks"] if b["resources"] and b["kind"] != "link")
        # By place, fully open: a block with resources is drawn exactly once on its own (a leaf row, or
        # an open block's own row), and no row holds a link.
        own_rows = sorted(i for i, s, k in got["place"] if s or not k)
        self.assertEqual(own_rows, owners)
        self.assertEqual(sorted(got["layer"]), owners)

    def card(self, row, t0, t1):
        """The card's component counts and laws for a row, as the page computes them, and the same
        counts summed here from the server's series directly."""
        got = node(out("{ qs: M.queries(D.row), bins: M.cardBins([D.t0, D.t1], D.bin_ps) }"),
                   {"row": row, "t0": t0, "t1": t1, "bin_ps": self.tree["bin_ps"]})
        resps = [self.get("xue", node=q["node"], own=int(q["own"]), t0=t0, t1=t1, bins=got["bins"]) for q in got["qs"]]
        for r in resps:   # the card covers its window, not a coarse bin around it
            span, slack = t1 - t0, 2 * r["bin_width_ps"]
            self.assertLessEqual(r["t0_ps"], t0)
            self.assertGreaterEqual(r["t1_ps"], t1)
            self.assertLessEqual(r["t1_ps"] - r["t0_ps"], span + slack)
            self.assertLessEqual(slack, max(2 * self.tree["bin_ps"], 2 * span / 4096 * 2))
        view = node(out("{ counts: M.add(...D.map(r => M.total(r, 'components'))), laws: M.laws(M.add(...D.map(r => M.total(r, 'components')))) }"),
                    resps)
        mine = {c: sum(sum(r["components"][c]) for r in resps) for c in COUNTS}
        return view, mine

    def test_the_card_s_numbers_equal_the_server_s(self):
        end = self.tree["end_ps"] + 1
        blocks = [b for b in self.tree["blocks"] if b["components"]]
        picks = [blocks[0]]   # the root, and the first block of each kind the drill-down passes through
        for kind in ("cluster", "l3_tile", "dma_engine", "block_mover", "streamer", "combiner"):
            picks += [b for b in blocks if b["kind"] == kind][:1]
        self.assertEqual(len(picks), 7)
        for b in picks:
            for t0, t1 in ((0, end), (end // 4, end // 2), (1000, 9000), (3800, 4200)):
                view, mine = self.card({"id": b["id"], "self": False, "kids": True}, t0, t1)
                self.assertEqual(view["counts"], mine, (b["id"], t0, t1))
                L = view["laws"]
                if mine["cycles"]:
                    self.assertAlmostEqual(L["U"], mine["busy"] / mine["cycles"])
                if mine["completions"]:
                    self.assertAlmostEqual(L["N"], L["X"] * L["R"])
        # The whole run's card equals the tree's totals for that block.
        whole = {b["id"]: b["components"] for b in self.tree["blocks"]}
        for b in picks:
            view, _ = self.card({"id": b["id"], "self": False, "kids": True}, 0, end)
            self.assertEqual(view["counts"], whole[b["id"]], b["id"])

    def test_a_layer_s_card_sums_its_members(self):
        end = self.tree["end_ps"] + 1
        members = [b["id"] for b in self.tree["blocks"] if b["kind"] == "block_mover"]
        self.assertTrue(members)
        view, mine = self.card({"members": members}, 0, end)
        self.assertEqual(view["counts"], mine)
        whole = {c: 0 for c in COUNTS}
        for b in self.tree["blocks"]:
            if b["kind"] == "block_mover":
                own = self.get("xue", node=b["id"], own=1, bins=4096)
                for c in COUNTS:
                    whole[c] += sum(own["components"][c])
        self.assertEqual(view["counts"], whole)

    def test_an_open_block_s_rows_add_up_to_its_folded_row(self):
        # Nothing counted twice: an open block's own row plus its children's rows (by place, links
        # shown, so every resource is in some row) equal its folded row, bin by bin.
        end = self.tree["end_ps"] + 1
        kids = {}
        for b in self.tree["blocks"]:
            kids.setdefault(b["parent"], []).append(b["id"])
        for b in self.tree["blocks"]:
            if not b["resources"] or not kids.get(b["id"]):
                continue
            folded = self.get("xue", node=b["id"], t0=0, t1=end, bins=64)
            parts = [self.get("xue", node=b["id"], own=1, t0=0, t1=end, bins=64)]
            parts += [self.get("xue", node=k, t0=0, t1=end, bins=64) for k in kids[b["id"]]]
            for part in ("components", "links"):
                summed = node(out("M.addSeries(D, %s)[%s]" % (json.dumps(part), json.dumps(part))), parts)
                self.assertEqual(summed, folded[part], (b["id"], part))
            return   # one such block (an L3 tile) is enough; the server's own tests cover the rest
        self.fail("no block with resources and children")


def split_args(argv):
    """The run directory (the first argument, when it is one) and the arguments left for unittest,
    unchanged: an option's value (-k histogram) is never taken for the run directory."""
    if argv and not argv[0].startswith("-") and Path(argv[0]).is_dir():
        return argv[0], argv[1:]
    return None, argv


if __name__ == "__main__":
    RUN, rest = split_args(sys.argv[1:])
    unittest.main(argv=[sys.argv[0]] + rest)
