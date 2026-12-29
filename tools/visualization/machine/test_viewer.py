#!/usr/bin/env python3
"""
Tests for the Machine view (docs/plans/debug-server-hierarchy-views.md step 5): its logic,
machine.js, run under Node, and the page's script syntax-checked.

Usage: python3 test_viewer.py [<machine run directory> [<another run of its program>]]

With a run directory (tests/cycle/test_cycle_machine_dflow.cpp writes machine_run_p4), the view's
logic is also run over the debug server's own windows of that run, served over HTTP as the page
reads them:
  - every block with resources has exactly one row, by place fully open, and by layer;
  - the card's numbers equal the server's counts, summed here independently;
  - an open block's own row and its children's rows add up to its folded row: nothing counted twice.
With a second run of the same program beside it (machine_run_p4_l2fast), the two-run view (step 7):
  - the card's A and B columns equal each run's tree totals, and the map's B less A equals theirs;
  - the latency differences count every joined transaction once, each the pair's own.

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
OTHER = None   # a second run of RUN's program, beside it: the two-run view's tests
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
# Rects (step 6's map): the die 10 x 4 mm; the cluster its left half; bm[10] and bm[2] inside the
# cluster; y up. The streamer, the DMA engine and the empty block have none, or a malformed one.
RECTS = {"m/die": [0, 0, 10, 4], "m/c": [0, 0, 5, 4], "m/c/bm[10]": [1, 1, 1, 1], "m/c/bm[2]": [3, 2, 1, 1],
         "m/c/bm[2]/l": [3, 2, 0.5, 0.5], "m/y": [6, 0, "x", 1], "m/empty": [7, 1, 0, 1]}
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
        self.assertEqual(split_args(["-k", "histogram"]), (None, None, ["-k", "histogram"]))
        self.assertEqual(split_args([str(HERE), "-v"]), (str(HERE), None, ["-v"]))
        self.assertEqual(split_args([str(HERE), str(HERE.parent), "-k", "x"]), (str(HERE), str(HERE.parent), ["-k", "x"]))
        self.assertEqual(split_args([]), (None, None, []))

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


def with_rects():
    t = json.loads(json.dumps(TREE))
    for b in t["blocks"]:
        if b["id"] in RECTS:
            b["rect"] = RECTS[b["id"]]
    return t


class MapLensTest(unittest.TestCase):
    """Step 6: the XUE map and the flow lens."""

    def test_a_block_is_revealed_by_place_or_by_its_layer(self):
        got = node("const T = M.tree(D);\n" + out(
            "[M.revealKeys(T, 'm/c/bm[2]', 'place'), M.revealKeys(T, 'm/c/bm[2]', 'layer'),"
            " M.revealKeys(T, 'm/c', 'layer'), M.revealKeys(T, 'nope', 'place')]"), TREE)
        self.assertEqual(got[0], {"open": ["m/c", "m/die"], "key": "m/c/bm[2]"})
        self.assertEqual(got[1], {"open": ["layer:block_mover"], "key": "layer:block_mover/m/c/bm[2]"})
        self.assertEqual(got[2]["key"], None)      # it owns nothing: no row by layer
        self.assertEqual(got[3]["key"], None)

    def test_the_lens_opens_an_owner_s_own_row(self):
        # #690's review: stepping to a transaction on a block with children opened only its ancestors;
        # the block's row stayed a folded strip, and the transaction was not drawn.
        got = node("const T = M.tree(D);\n" + out(
            "[M.revealKeys(T, 'm/c/bm[2]', 'place', { own: true, links: true }),"
            " M.revealKeys(T, 'm/c/bm[2]', 'place', { own: true }),"
            " M.revealKeys(T, 'm/c/s', 'place', { own: true }),"
            " M.rowsByPlace(T, new Set(['m/die', 'm/c', 'm/c/bm[2]']), { links: true }).some(r => r.key === 'm/c/bm[2]#self')]"), TREE)
        self.assertEqual(got[0], {"open": ["m/c", "m/die", "m/c/bm[2]"], "key": "m/c/bm[2]#self"})
        self.assertEqual(got[1], {"open": ["m/c", "m/die"], "key": "m/c/bm[2]"})   # links hidden: a leaf
        self.assertEqual(got[2], {"open": ["m/c", "m/die"], "key": "m/c/s"})       # a leaf: its row
        self.assertTrue(got[3])

    def test_the_lens_shows_links_to_reveal_a_link_lane(self):
        # #691: stepping onto a link lane with links hidden selected a row that wasn't drawn.
        got = node("const T = M.tree(D), r = {};\n"
                   "for (const order of ['place', 'layer']) {\n"
                   "  const k = M.revealKeys(T, 'm/c/bm[2]/l', order, { own: true, links: false });\n"
                   "  const shown = !!k.links;\n"
                   "  const rows = order === 'place' ? M.rowsByPlace(T, new Set(k.open), { links: shown })\n"
                   "    : M.rowsByLayer(T, new Set(k.open), { links: shown });\n"
                   "  r[order] = { links: k.links || false, row: rows.some(x => x.key === k.key) }; }\n"
                   "r.plain = M.revealKeys(T, 'm/c/s', 'place', { links: false }).links || false;\n" + out("r"), TREE)
        self.assertEqual(got["place"], {"links": True, "row": True})
        self.assertEqual(got["layer"], {"links": True, "row": True})
        self.assertFalse(got["plain"])   # a block that is no link leaves links as they are

    def test_a_drawn_block_under_a_rectless_block_leaves_its_ancestors_unfilled(self):
        # #691: filled looked at immediate children only, so the cluster stayed filled over bm[2]
        # when the block between them (here bm[2]'s parent, made rect-less) had no rect.
        t = with_rects()
        t["blocks"].append({"id": "m/c/g", "kind": "group", "parent": "m/c", "resources": []})
        for b in t["blocks"]:
            if b["id"] == "m/c/bm[2]":
                b["parent"] = "m/c/g"
            if b["id"] == "m/c/bm[10]":
                b.pop("rect")   # so the cluster's only drawn block is bm[2], under the rect-less group
        got = node("const T = M.tree(D);\n" + out("M.mapBlocks(T, 9).blocks.map(b => [b.id, b.filled])"), t)
        self.assertEqual(dict(map(tuple, got)), {"m/die": False, "m/c": False, "m/c/bm[2]": True})

    def test_a_block_under_an_absent_parent_is_revealed(self):
        # #690's review: the ancestor walk read .parent of undefined at a parent the tree lacks.
        got = node(out("M.revealKeys(M.tree({ blocks: [{ id: 'd/c', parent: 'd' }, { id: 'd/c/x', parent: 'd/c', resources: ['x'] }] }),"
                       " 'd/c/x', 'place')"))
        self.assertEqual(got, {"open": ["d/c"], "key": "d/c/x"})

    def test_the_map_asks_for_the_card_s_bins(self):
        # #690's review: the map asked for 256 bins and the card for cardBins; on a partial window of
        # a long run they took different levels, covered different whole bins, and could disagree.
        page = PAGE.read_text(encoding="utf-8")
        reqs = re.findall(r'api\("(xue|totals)", \{[^}]*\}', page)
        self.assertIn("totals", reqs)
        windowed = [m.group(0) for m in re.finditer(r'api\("totals", \{[^}]*\}', page) if "t0: w[0]" in m.group(0)]
        self.assertTrue(windowed)
        for m in windowed:   # the map over the window (two runs' whole-run totals are no window)
            self.assertIn("bins: M.cardBins(w, S.T.bin_ps)", m)
        # And the server picks the same level for the same bins (cardBins over a long run's window).
        def level(t0, t1, want, bin_ps=100, levels=10):
            for k in range(levels - 1, -1, -1):
                w = bin_ps << k
                if (t1 + w - 1) // w - t0 // w >= want:
                    return k
            return 0
        t0, t1 = 100, 60100
        bins = node(out("M.cardBins([%d, %d], 100)" % (t0, t1)))
        self.assertEqual(level(t0, t1, bins), 0)       # the card's level: exact to the base bin
        self.assertGreater(level(t0, t1, 256), 0)      # what 256 bins took: coarser, widened past the window

    def test_stall_names_reach_the_page_escaped(self):
        # #690's review (Major): a stall name from the record went into the map's SVG unescaped.
        page = PAGE.read_text(encoding="utf-8")
        uses = re.findall(r"(.{0,12})statLabel\(\)", page)
        self.assertTrue(uses)
        for before in uses:
            # Or the floorplan map's title hook, whose text Floorplan.svg escapes (test_floorplan_js.py).
            self.assertTrue(before.endswith(("svgEsc(", "esc(", "plan.svg */ ")) or before.endswith("function "), before)
        # Every stall name the page writes into markup goes through esc().
        for m in re.finditer(r"S\.T\.stalls\[[^\]]+\]", page):
            line = page[page.rfind("\n", 0, m.start()) + 1:page.find("\n", m.end())]
            if "innerHTML" in line or "'<" in line or '"<' in line:
                self.assertTrue("esc(" in line or "seg(" in line, line)
        # seg() writes its title argument escaped.
        seg = re.search(r"const seg = .*", page).group(0)
        self.assertIn("esc(t)", seg)

    def test_a_drilled_block_is_a_row_in_the_timeline(self):
        # The map's click selects the block in the timeline: after revealKeys, its row exists.
        got = node("const T = M.tree(D), r = [];\n"
                   "for (const id of T.order) for (const order of ['place', 'layer']) {\n"
                   "  const k = M.revealKeys(T, id, order); if (k.key === null) continue;\n"
                   "  const rows = order === 'place' ? M.rowsByPlace(T, new Set(k.open), { links: true })"
                   " : M.rowsByLayer(T, new Set(k.open), { links: true });\n"
                   "  r.push([id, order, rows.some(x => x.key === k.key)]); }\n" + out("r"), TREE)
        missing = [(i, o) for i, o, ok in got if not ok]
        # A block with no resource under it (m/empty) has no row by place either: the only exception.
        self.assertEqual(missing, [("m/empty", "place")])

    def test_statistics_come_from_the_window_s_counts(self):
        c = [100, 5, 4, 30, 50, 10, 0, 0, 0, 10, 200]   # COUNTS order
        got = node(out("['U', 'X', 'N', 'stall0', 'stall4'].map(k => M.statValue(D.c, k)).concat("
                       "[M.statValue(D.z, 'U'), M.statValue(null, 'U'), M.isShare('U'), M.isShare('N'),"
                       " (() => { try { M.statValue(D.c, 'Q'); return null; } catch (e) { return 'threw'; } })()])"),
                   {"c": c, "z": [0] * 11})
        self.assertEqual(got, [0.3, 0.04, 2, 0.1, 0.1, None, None, True, False, "threw"])

    def test_the_colour_ramp(self):
        got = node(out("[M.ramp('#000000', '#ffffff', 0), M.ramp('#000000', '#ffffff', 1), M.ramp('#000000', '#ffffff', 0.5),"
                       " M.ramp('#102030', '#102030', 7), M.ramp('#000000', '#ffffff', null)]"))
        self.assertEqual(got, ["#000000", "#ffffff", "#808080", "#102030", None])

    def test_the_map_draws_drawable_rects_and_colours_each_place_once(self):
        got = node("const T = M.tree(D);\n" + out(
            "{ d2: M.mapBlocks(T, 2), d1: M.mapBlocks(T, 1), bad: [[1,2,3], [0,0,0,1], [0,0,NaN,1], [0,0,1,1]].map(r => M.rectOf({ rect: r })) }"),
            with_rects())
        self.assertEqual([(b["id"], b["filled"]) for b in got["d2"]["blocks"]],
                         [("m/die", False), ("m/c", False), ("m/c/bm[10]", True), ("m/c/bm[2]", True)])   # no link, no bad rect
        self.assertEqual(got["d2"]["frame"], [0, 0, 10, 4])
        self.assertEqual([(b["id"], b["filled"]) for b in got["d1"]["blocks"]], [("m/die", False), ("m/c", True)])
        self.assertEqual(got["bad"], [None, None, None, [0, 0, 1, 1]])

    def test_the_map_fits_the_frame_y_up(self):
        got = node(out("(() => { const f = M.fit([0, 0, 10, 4], 200, 200, 0); return [f.s, f.box([0, 0, 10, 4]), f.box([0, 3, 1, 1])]; })()"))
        s, die, top = got
        self.assertEqual(s, 20)
        self.assertEqual(die, [0, 60, 200, 80])     # centred vertically
        self.assertEqual(top, [0, 60, 20, 20])      # y = 3 is the top row: y up

    def test_the_treemap_nests_and_never_overlaps(self):
        sizes = {"m/c/bm[10]": 30, "m/c/bm[2]": 10, "m/c/s": 0, "m/y": 60}
        got = node("const T = M.tree(D.t);\n" + out("M.treemap(T, id => D.s[id] || 0, 400, 300, 9)"),
                   {"t": TREE, "s": sizes})
        self.assertNotIn("m/c/bm[2]/l", got)                     # links are left out
        inside = lambda a, b: a[0] >= b[0] - 1e-9 and a[1] >= b[1] - 1e-9 and a[0] + a[2] <= b[0] + b[2] + 1e-9 \
            and a[1] + a[3] <= b[1] + b[3] + 1e-9
        parent = {b["id"]: b["parent"] for b in TREE["blocks"]}
        for i, r in got.items():
            self.assertTrue(all(v >= 0 for v in r), i)
            if parent[i] in got:
                self.assertTrue(inside(r, got[parent[i]]), i)
        sib = [got[k] for k in ("m/c/bm[10]", "m/c/bm[2]", "m/c/s")]
        for a in range(3):
            for b in range(a + 1, 3):
                x, y = sib[a], sib[b]
                self.assertTrue(x[0] + x[2] <= y[0] + 1e-9 or y[0] + y[2] <= x[0] + 1e-9 or
                                x[1] + x[3] <= y[1] + 1e-9 or y[1] + y[3] <= x[1] + 1e-9)
        self.assertAlmostEqual(got["m/c/bm[10]"][2] * got["m/c/bm[10]"][3] / (got["m/c/bm[2]"][2] * got["m/c/bm[2]"][3]), 3)
        tiny = node("const T = M.tree(D);\n" + out("Object.values(M.treemap(T, () => 1, 20, 20, 9))"), TREE)
        self.assertTrue(all(v >= 0 for r in tiny for v in r))   # a small map never goes negative

    def test_the_lens_chain_takes_each_event_once_by_time(self):
        ev = lambda i, t, lane="a": {"id": i, "t0_ps": t, "t1_ps": t + 5, "lane": lane}
        f = {"event": ev(5, 50), "ancestors": [ev(1, 0)], "children": [ev(6, 60), ev(7, 55)],
             "joined": [ev(8, 40), ev(6, 60)], "tile_events": [ev(1, 0), ev(5, 50), ev(9, 90), ev(8, 40)]}
        got = node(out("M.lensChain(D).map(e => [e.id, e.role])"), f)
        self.assertEqual(got, [[1, "ancestor"], [8, "step"], [5, "selected"], [7, "child"], [6, "child"], [9, "tile"]])

    def test_the_lens_takes_its_causes_and_effects_after_its_family(self):
        # #1023 step 4c: /chain's events join the story as causes (hops back) and effects (forward); an event that is
        # already a parent or child keeps that role, and the selected event (hops 0) stays selected.
        ev = lambda i, t, **k: {"id": i, "t0_ps": t, "t1_ps": t + 5, "lane": "a", **k}
        f = {"event": ev(5, 50), "ancestors": [ev(1, 0)], "children": [ev(6, 60)], "joined": [ev(2, 20)], "tile_events": [ev(3, 30)]}
        c = {"events": [ev(5, 50, hops=0), ev(1, 0, hops=-1), ev(2, 20, hops=-2), ev(4, 10, hops=-1), ev(7, 70, hops=1)],
             "edges": []}
        got = node(out("M.lensChain(D.f, D.c).map(e => [e.id, e.role])"), {"f": f, "c": c})
        self.assertEqual(got, [[1, "ancestor"], [4, "cause"], [2, "cause"], [3, "tile"], [5, "selected"], [6, "child"],
                               [7, "effect"]])
        self.assertEqual(node(out("M.lensChain(D).map(e => e.role)"), f), ["ancestor", "step", "tile", "selected", "child"])

    def test_cause_arrows_join_drawn_events_once_each(self):
        # An arrow from the cause's box end to the waiter's box start, at each box's middle: an edge with either event
        # undrawn, or already drawn, or from an event to itself, has none.
        boxes = {1: {"x0": 0, "x1": 10, "y0": 0, "y1": 4}, 2: {"x0": 30, "x1": 40, "y0": 20, "y1": 24},
                 3: {"x0": 5, "x1": 8, "y0": 40, "y1": 50}}
        edges = [{"from": 1, "to": 2, "kind": "data", "gate": "a", "last": False},
                 {"from": 3, "to": 2, "kind": "credit", "gate": "credit", "last": True},
                 {"from": 1, "to": 9, "kind": "data", "gate": "data", "last": True},
                 {"from": 2, "to": 2, "kind": "order", "gate": "order", "last": False},
                 {"from": 1, "to": 3, "kind": "data", "gate": "data", "last": False}]
        got = node(out("M.causeArrows(D.edges, new Map(Object.entries(D.boxes).map(([k, v]) => [Number(k), v])), new Set(['1>3:data']))"),
                   {"edges": edges, "boxes": boxes})
        self.assertEqual(got, [{"key": "1>2:a", "from": 1, "to": 2, "x0": 10, "y0": 2, "x1": 30, "y1": 22, "kind": "data",
                                "gate": "a", "last": False},
                               {"key": "3>2:credit", "from": 3, "to": 2, "x0": 8, "y0": 45, "x1": 30, "y1": 22,
                                "kind": "credit", "gate": "credit", "last": True}])
        self.assertEqual(node(out("M.causeArrows(undefined, new Map(), null)")), [])

    def test_a_folded_lane_is_drawn_by_its_nearest_shown_ancestor(self):
        # By place: the lane's own row (an open owner's "self" row, not its header), else its nearest ancestor's; by layer: the open member's row, else the folded
        # layer row whose members hold it or an ancestor of it. A lane no row draws is -1. `own`: the row is the lane's,
        # not an ancestor's or a layer's.
        tree = {"blocks": [{"id": "m", "parent": None}, {"id": "m/l3", "parent": "m"}, {"id": "m/l3/bm", "parent": "m/l3"},
                           {"id": "m/cf", "parent": "m"}, {"id": "m/cf/s", "parent": "m/cf"}]}
        js = ("const T = {byId: new Map(D.t.blocks.map(b => [b.id, b]))};"
              + out("D.cases.map(([rows, lane]) => M.laneRow(T, rows, lane))"))
        place = [{"id": "m"}, {"id": "m/l3"}, {"id": "m/cf"}, {"id": "m/cf", "self": True}, {"id": "m/cf/s"}]
        folded = [{"id": None, "members": ["m/l3"], "open": False}, {"id": None, "members": ["m/cf/s"], "open": True},
                  {"id": "m/cf/s"}]
        cases = [[place, "m/l3/bm"], [place, "m/cf/s"], [place, "m/cf"], [place, "x/y"], [[{"id": "m/cf"}], "m/l3/bm"],
                 [folded, "m/l3/bm"], [folded, "m/cf/s"], [[], "m"], [[{"id": None, "members": ["m/l3/bm"], "open": False}], "m/l3/bm"]]
        self.assertEqual(node(js, {"t": tree, "cases": cases}),
                         [{"i": 1, "own": False}, {"i": 4, "own": True}, {"i": 3, "own": True}, {"i": -1, "own": False},
                          {"i": -1, "own": False}, {"i": 0, "own": False}, {"i": 2, "own": True}, {"i": -1, "own": False},
                          {"i": 0, "own": False}])

    def test_an_undrawn_chain_event_stands_in_on_its_row_clamped_to_the_track(self):
        # Drawn boxes are kept; an undrawn event stands in at its row's middle over its time, clamped to [lo, hi], with
        # side -1 / 1 when wholly before / after the window; an event no row draws (or with no lane) has no box, nor one
        # in the window on its own row (`own`: its row draws it when its window arrives).
        chain = [{"id": 8, "lane": "own", "t0_ps": 50, "t1_ps": 60}, {"id": 9, "lane": "own", "t0_ps": 300, "t1_ps": 310},
                 {"id": 1, "lane": "a", "t0_ps": 0, "t1_ps": 10}, {"id": 2, "lane": "a", "t0_ps": 50, "t1_ps": 60},
                 {"id": 3, "lane": "b", "t0_ps": 90, "t1_ps": 400}, {"id": 4, "lane": "c", "t0_ps": 300, "t1_ps": 310},
                 {"id": 5, "lane": "gone", "t0_ps": 60, "t1_ps": 70}, {"id": 6, "lane": None, "t0_ps": 60, "t1_ps": 70},
                 {"id": 7, "lane": "a", "t0_ps": 70, "t1_ps": 80}]
        js = ("const rows = {a: [20, 40], b: [40, 60], c: [60, 80], own: [80, 100, true]};"
              " const got = M.laneBoxes(D.chain, new Map([[7, {x0: 1, x1: 2, y0: 3, y1: 4}]]), l => rows[l] || null,"
              " t => t, 20, 200, [20, 200]);" + out("[...got.entries()].sort((p, q) => p[0] - q[0])"))
        self.assertEqual(node(js, {"chain": chain}), [
            [1, {"x0": 20, "x1": 20, "y0": 29, "y1": 31, "stand": True, "side": -1}],
            [2, {"x0": 50, "x1": 60, "y0": 29, "y1": 31, "stand": True, "side": 0}],
            [3, {"x0": 90, "x1": 200, "y0": 49, "y1": 51, "stand": True, "side": 0}],
            [4, {"x0": 200, "x1": 200, "y0": 69, "y1": 71, "stand": True, "side": 1}],
            [7, {"x0": 1, "x1": 2, "y0": 3, "y1": 4}],
            [9, {"x0": 200, "x1": 200, "y0": 89, "y1": 91, "stand": True, "side": 1}]])

    def test_an_event_s_side_of_the_window_is_the_server_s_half_open_rule(self):
        # [w0, w1) as machine.py's _overlaps: ending at w0 is before it, unless an instant there; starting at w1 is
        # after it. Decided by the times, so an own-row event at an edge still gets its stand-in.
        evs = [[0, 10], [0, 20], [20, 20], [10, 10], [19, 21], [100, 200], [200, 210], [199, 199], [200, 200], [250, 260]]
        got = node(out("D.map(([a, b]) => M.windowSide({t0_ps: a, t1_ps: b}, [20, 200]))"), evs)
        self.assertEqual(got, [-1, -1, 0, -1, 0, 0, 1, 0, 1, 1])
        js = ("const got = M.laneBoxes(D, new Map(), () => [0, 20, true], t => t, 20, 200, [20, 200]);"
              + out("[...got.keys()]"))
        self.assertEqual(node(js, [{"id": 1, "lane": "a", "t0_ps": 0, "t1_ps": 20}, {"id": 2, "lane": "a", "t0_ps": 200,
                                                                                    "t1_ps": 210},
                                   {"id": 3, "lane": "a", "t0_ps": 20, "t1_ps": 20}]), [1, 2])

    def test_no_arrow_joins_two_stand_ins_on_one_side_of_the_window(self):
        # Two ends both left of the window (or both right) would run along its edge: no arrow. Opposite sides, or one
        # end inside, keep theirs.
        boxes = {1: {"x0": 0, "x1": 0, "y0": 0, "y1": 2, "side": -1}, 2: {"x0": 0, "x1": 0, "y0": 10, "y1": 12, "side": -1},
                 3: {"x0": 50, "x1": 50, "y0": 20, "y1": 22, "side": 1}, 4: {"x0": 20, "x1": 30, "y0": 30, "y1": 32, "side": 0}}
        edges = [{"from": a, "to": b, "kind": "data", "gate": "data", "last": False} for a, b in ((1, 2), (1, 3), (1, 4), (4, 3))]
        got = node(out("M.causeArrows(D.edges, new Map(Object.entries(D.boxes).map(([k, v]) => [Number(k), v])), null)"
                       ".map(a => a.key)"), {"edges": edges, "boxes": boxes})
        self.assertEqual(got, ["1>3:data", "1>4:data", "4>3:data"])

    def test_a_click_picks_a_transaction_under_or_near_it_on_its_row(self):
        # Under the pointer, a transaction wins over a state run painted later; else the nearest transaction on the
        # pointer's row within the slop (4 px here), the later painted of equals; else what is under it, the later painted;
        # else null.
        # A transaction on another row is never picked by nearness.
        hits = [{"kind": "state", "row": "r", "x0": 0, "x1": 100, "y0": 0, "y1": 7, "n": "state"},
                {"kind": "event", "row": "r", "x0": 20, "x1": 22, "y0": 10, "y1": 13, "n": "thin"},
                {"kind": "event", "row": "r", "x0": 40, "x1": 60, "y0": 10, "y1": 13, "n": "first"},
                {"kind": "event", "row": "r", "x0": 40, "x1": 60, "y0": 10, "y1": 13, "n": "later"},
                {"kind": "event", "row": "s", "x0": 20, "x1": 22, "y0": 22, "y1": 25, "n": "other row"},
                {"kind": "state", "row": "r", "x0": 0, "x1": 100, "y0": 10, "y1": 13, "n": "over"},
                {"kind": "label", "row": "r", "x0": -50, "x1": 0, "y0": 0, "y1": 20, "n": "label"},
                {"kind": "bin", "row": "r", "x0": 70, "x1": 90, "y0": 0, "y1": 7, "n": "bin"}]
        at = [[21, 11, "r"], [24, 11, "r"], [25, 11, "r"], [26, 11, "r"], [21, 16, "r"], [21, 17, "r"], [50, 11, "r"],
              [50, 15, "r"], [80, 3, "r"], [60, 3, "r"], [21, 19, "r"], [21, 26, "s"], [21, 19, None], [-10, 5, "r"], [200, 50, None]]
        got = node(out("D.at.map(([x, y, row]) => { const h = M.pickHit(D.hits, x, y, 4, row); return h ? h.n : null; })"),
                   {"hits": hits, "at": at})
        self.assertEqual(got, ["thin", "thin", "thin", "over", "thin", None, "later", "later", "bin", "state", None, "other row",
                               None, "label", None])
        # A zero slop (the label column's) picks only what is under the pointer: a bar 1 px away is not picked.
        got = node(out("D.at.map(([x, y]) => { const h = M.pickHit(D.hits, x, y, 0, 'r'); return h ? h.n : null; })"),
                   {"hits": hits, "at": [[22, 11], [21, 11], [19, 11]]})
        self.assertEqual(got, ["over", "thin", "over"])

    def test_an_arrow_s_head_points_along_its_last_run(self):
        # Horizontal into the waiter, either way; vertical when cause and waiter share an x on different rows.
        got = node(out("[{x0: 0, y0: 0, x1: 10, y1: 20}, {x0: 10, y0: 0, x1: 0, y1: 20}, {x0: 7, y0: 0, x1: 7, y1: 20},"
                       " {x0: 7, y0: 20, x1: 7, y1: 0}, {x0: 7, y0: 5, x1: 7, y1: 5}].map(a => M.arrowHead(a))"))
        self.assertEqual(got, [[[10, 20], [5, 17], [5, 23]], [[0, 20], [5, 17], [5, 23]], [[7, 20], [4, 15], [10, 15]],
                               [[7, 0], [4, 5], [10, 5]], [[7, 5], [2, 2], [2, 8]]])

    def test_the_lens_path_crosses_the_blocks_in_time_order(self):
        chain = [{"id": 1, "lane": "a"}, {"id": 2, "lane": "a"}, {"id": 3, "lane": "gone"}, {"id": 4, "lane": "b"},
                 {"id": 5, "lane": "a"}]
        got = node(out("M.lensPath(D, id => id !== 'gone')"), chain)
        self.assertEqual(got, [{"id": "a", "events": [1, 2]}, {"id": "b", "events": [4]}, {"id": "a", "events": [5]}])

    def test_stepping_shows_the_event_with_room_on_each_side(self):
        got = node(out("[M.focusWindow({ t0_ps: 100, t1_ps: 200 }, 1000, 10), M.focusWindow({ t0_ps: 0, t1_ps: 0 }, 1000, 40),"
                       " M.focusWindow({ t0_ps: 950, t1_ps: 1000 }, 1000, 10)]"))
        self.assertEqual(got, [[0, 300], [0, 40], [850, 1000]])   # the span kept, moved inside the run


def pair(a, b, kind="DMA", ida=0, idb=0):
    """A joined transaction: its latency a in run A and b in run B (picoseconds, from 0)."""
    return {"kind": kind, "a": {"id": ida, "t0_ps": 0, "t1_ps": a}, "b": {"id": idb, "t0_ps": 0, "t1_ps": b}}


class CompareLogicTest(unittest.TestCase):
    """The two-run view's logic (step 7, §3.6)."""

    def test_the_laws_in_both_runs_and_b_less_a(self):
        got = node(out("M.compareLaws(D.a, D.b)"), {"a": counts(cycles=10, busy=5, completions=2, occupancy=4),
                                                      "b": counts(cycles=10, busy=8, completions=4, occupancy=4)})
        by = {x["key"]: x for x in got}
        self.assertEqual((by["U"]["a"], by["U"]["b"]), (0.5, 0.8))
        self.assertAlmostEqual(by["U"]["d"], 0.3)
        self.assertAlmostEqual(by["X"]["d"], 0.2)
        self.assertEqual(by["S"]["d"], 2.0 - 2.5)
        none = node(out("M.compareLaws(D.a, null)"), {"a": counts(cycles=10, busy=5)})
        self.assertEqual([x["d"] for x in none], [None] * 5)   # a block B lacks: no difference

    def test_a_statistic_s_change_needs_both_runs_to_count(self):
        got = node(out("[M.diffValue(D.a, D.b, 'U'), M.diffValue(D.a, D.z, 'U'), M.diffValue(null, D.b, 'U'),"
                       " M.diffValue(D.a, D.b, 'stall1')]"),
                   {"a": counts(cycles=4, busy=1), "b": counts(cycles=8, busy=6, stall1=2), "z": counts()})
        self.assertEqual(got, [0.5, None, None, 0.25])

    def test_the_diverging_ramp(self):
        got = node(out("[-1, -0.5, 0, 0.5, 1, 3, null].map(t => M.diverge('#0000ff', '#ffffff', '#ff0000', t))"))
        self.assertEqual(got, ["#0000ff", "#8080ff", "#ffffff", "#ff8080", "#ff0000", "#ff0000", None])

    def test_latency_differences_bucket_by_sign_and_powers_of_two(self):
        # Differences in cycles of 100 ps: -5, -0.5, 0, 0.5, +1, +3, +3.
        ps = [pair(1000, 500), pair(100, 50), pair(100, 100), pair(100, 150), pair(100, 200), pair(0, 300), pair(100, 400)]
        got = node(out("M.diffHistogram(D, 100)"), ps)
        self.assertEqual([[b["lo"], b["hi"], b["n"]] for b in got],
                         [[-8, -4, 1], [-4, -2, 0], [-2, -1, 0], [-1, 1, 3], [1, 2, 1], [2, 4, 2]])
        self.assertEqual(sum(b["n"] for b in got), len(ps))   # every pair once
        self.assertEqual(node(out("M.diffHistogram([], 100)")), [])

    def test_a_difference_on_a_power_of_two_falls_in_the_interval_its_bucket_names(self):
        # Local review: -1 fell in [-2, -1), which leaves it out. Each bucket's interval holds its own
        # differences, at the boundaries and between them, on both sides.
        ds = [-4, -3, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3, 4]
        got = node("const H = M.diffHistogram(D.map(d => ({ a: { t0_ps: 0, t1_ps: 1000 }, b: { t0_ps: 0, t1_ps: 1000 + 100 * d } })), 100);\n"
                   + out("H.map(b => [b.interval, b.n])"), ds)
        self.assertEqual(got, [["(-8, -4]", 1], ["(-4, -2]", 2], ["(-2, -1]", 2], ["(-1, 1)", 2], ["[1, 2)", 2], ["[2, 4)", 2],
                               ["[4, 8)", 1]])   # mirrored: -4 where +4 is, -1 where +1 is

    def test_run_b_failing_leaves_run_a_s_card(self):
        # Local review: a failed compare request threw into the card's catch, which replaced the whole
        # card (run A's numbers too) with the error. Run B's part catches its own failure.
        page = PAGE.read_text(encoding="utf-8")
        self.assertRegex(page, r"compareCard\(row, qs\)\.catch\(e => \(\{ error: e\.message \}\)\)")
        self.assertIn("if (c.error) return h +", page)

    def test_mean_latency_by_kind(self):
        got = node(out("M.byKind(D, 100)"), [pair(100, 300), pair(300, 300), pair(200, 100, kind="MESH")])
        self.assertEqual(got, [{"kind": "DMA", "n": 2, "a": 2, "b": 3}, {"kind": "MESH", "n": 1, "a": 2, "b": 1}])

    def test_a_layer_s_members_replies_count_each_transaction_once(self):
        # Members x and y: the pair (1, 1) has A's lane under x and B's under y, so both replies hold it.
        x = {"pairs": [pair(1, 2, ida=1, idb=1), pair(1, 2, ida=2, idb=2)], "only": {"a": [{"id": 7}], "b": []}, "truncated": False}
        y = {"pairs": [pair(1, 2, ida=1, idb=1)], "only": {"a": [{"id": 7}], "b": [{"id": 9}]}, "truncated": True}
        got = node(out("(r => ({ pairs: r.pairs.map(p => [p.a.id, p.b.id]), a: r.onlyA.map(e => e.id), b: r.onlyB.map(e => e.id),"
                       " t: r.truncated }))(M.mergeCompare(D))"), [x, y])
        self.assertEqual(got, {"pairs": [[1, 1], [2, 2]], "a": [7], "b": [9], "t": True})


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

    def test_the_map_colours_equal_the_card_s_numbers(self):
        # The whole run: the map's /totals and the card's /xue cover the same counts.
        end = self.tree["end_ps"] + 1
        tot = self.get("totals", t0=0, t1=end, bins=256)
        for b in self.tree["blocks"][:60]:
            if not b["components"]:
                continue
            view, mine = self.card({"id": b["id"], "self": False, "kids": True}, 0, end)
            got = node(out("M.statValue(D, 'U')"), tot["blocks"][b["id"]]["components"])
            self.assertAlmostEqual(got, view["laws"]["U"], msg=b["id"])

    def test_the_map_and_the_card_agree_on_a_partial_window(self):
        # The map's /totals and the card's /xue, both with cardBins, cover the same whole bins. (P4
        # has only 346 base bins, so 256 bins also lands on level 0 here: the page's request is
        # checked by MapLensTest.test_the_map_asks_for_the_card_s_bins.)
        end = self.tree["end_ps"] + 1
        for t0, t1 in ((100, end - 100), (3800, 4200), (end // 3, end // 3 + 9000)):
            bins = node(out("M.cardBins([%d, %d], %d)" % (t0, t1, self.tree["bin_ps"])))
            tot = self.get("totals", t0=t0, t1=t1, bins=bins)
            for b in [b for b in self.tree["blocks"] if b["components"]][:25]:
                view, _ = self.card({"id": b["id"], "self": False, "kids": True}, t0, t1)
                self.assertEqual(tot["blocks"][b["id"]]["components"], [view["counts"][c] for c in COUNTS], (b["id"], t0, t1))

    def test_the_lens_lights_exactly_the_chain_the_record_gives(self):
        evs = self.get("events", limit=100000)["events"]
        self.assertTrue(evs)
        for e in evs:
            f = self.get("flow", event=e["id"])
            chain = node(out("M.lensChain(D).map(x => [x.id, x.role, x.t0_ps])"), f)
            want = {x["id"] for part in ("ancestors", "children", "joined", "tile_events") for x in f[part]} | {e["id"]}
            self.assertEqual({c[0] for c in chain}, want, e["id"])
            self.assertEqual(len(chain), len(want))
            self.assertEqual([c[0] for c in chain if c[1] == "selected"], [e["id"]])
            self.assertEqual([c[2] for c in chain], sorted(c[2] for c in chain))
            if e["tile"] is not None:   # every transaction of its tile is in its story
                self.assertTrue({x["id"] for x in evs if x["tile"] == e["tile"]} <= want, e["id"])

    def test_the_lens_draws_every_cause_edge_the_record_gives(self):
        # #1023 step 4c: with /chain, the story is /flow's events and the chain's, each once, and every edge has both
        # its events in it, so the timeline can draw it. P4's record (version 8) carries causes: some lens has edges.
        evs = self.get("events", limit=100000)["events"]
        edges = 0
        for e in evs:
            f, c = self.get("flow", event=e["id"]), self.get("chain", event=e["id"], dir="both", limit=2000)
            self.assertTrue(c["causes"], c["note"])
            chain = node(out("M.lensChain(D.f, D.c).map(x => [x.id, x.role])"), {"f": f, "c": c})
            want = ({x["id"] for part in ("ancestors", "children", "joined", "tile_events") for x in f[part]} |
                    {x["id"] for x in c["events"]} | {e["id"]})
            self.assertEqual(sorted(x[0] for x in chain), sorted(want), e["id"])
            roles = dict(chain)
            self.assertEqual(roles[e["id"]], "selected")
            for x in c["events"]:   # a cause or effect, unless the family or the selected event claimed it first
                if roles[x["id"]] in ("cause", "effect"):
                    self.assertEqual(roles[x["id"]], "cause" if x["hops"] < 0 else "effect", (e["id"], x))
            for g in c["edges"]:
                self.assertTrue(g["from"] in roles and g["to"] in roles, (e["id"], g))
            edges += len(c["edges"])
        self.assertGreater(edges, 0)

    def test_every_map_block_drills_to_a_timeline_row(self):
        got = node("const T = M.tree(D), r = [];\n"
                   "for (const b of M.mapBlocks(T, 99).blocks) {\n"
                   "  const k = M.revealKeys(T, b.id, 'place');\n"
                   "  r.push([b.id, M.live(T).has(b.id), M.rowsByPlace(T, new Set(k.open)).some(x => x.key === k.key)]); }\n"
                   + out("r"), self.tree)
        self.assertTrue(got)
        for bid, live, shown in got:
            self.assertEqual(shown, live, bid)   # a block with resources under it is always reachable

    def test_a_floorplan_link_s_traffic_is_its_carriers_counts(self):
        # Step 2b: the map shades each network link by its carriers' counts (/totals through
        # Floorplan.linkTraffic); they equal each carrier's own window from /xue, summed.
        rec = json.loads((Path(RUN) / "structure.json").read_text(encoding="utf-8"))
        links = [ln for n in rec.get("networks", []) for ln in n.get("links", []) if ln.get("blocks")]
        if not links:
            self.skipTest("the run's record names no carriers")
        end = self.tree["end_ps"] + 1
        tot = self.get("totals", t0=0, t1=end, bins=1)
        fp = HERE.parent / "common" / "floorplan.js"
        got = node("const F = require(%s);\n" % json.dumps(str(fp)) +
                   out("D.links.map(l => F.linkTraffic(l, D.tot.blocks))"), {"links": links, "tot": tot})
        busy_somewhere = False
        for ln, t in zip(links, got):
            want = {"cycles": 0, "busy": 0, "completions": 0, "occupancy": 0}
            for b in ln["blocks"]:
                x = self.get("xue", node=b, own=1, t0=0, t1=end, bins=1)
                for c in want:
                    want[c] += sum(x["links"][c])
            self.assertEqual({c: t[c] for c in want}, want, ln["id"])
            self.assertEqual(t["carriers"], len(ln["blocks"]), ln["id"])
            busy_somewhere = busy_somewhere or want["busy"] > 0
        self.assertTrue(busy_somewhere)   # P4's gathers cross the ring: some link carried traffic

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


class CompareRunTest(unittest.TestCase):
    """The two-run view over the server's windows of two recorded runs of one program, over HTTP."""

    @classmethod
    def setUpClass(cls):
        if RUN is None or OTHER is None:
            raise unittest.SkipTest("no second run directory given")
        a, b = Path(RUN).resolve(), Path(OTHER).resolve()
        if a.parent != b.parent:
            raise unittest.SkipTest("the two runs are not under one root")
        cls.a, cls.b = a.name, b.name
        cls.srv = make_server(a.parent, port=0, poll=3600)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.ta, cls.tb = cls.get(cls.a, "tree"), cls.get(cls.b, "tree")

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    @classmethod
    def get(cls, run, endpoint, **q):
        qs = "&".join(f"{k}={quote(str(v), safe='')}" for k, v in q.items())
        c = http.client.HTTPConnection(HOST, cls.srv.server_address[1], timeout=60)
        c.request("GET", f"/api/runs/{quote(run)}/{endpoint}?{qs}")
        r = c.getresponse()
        body = json.loads(r.read())
        c.close()
        if r.status != 200:
            raise AssertionError(f"{run} {endpoint} {q}: {r.status} {body}")
        return body

    def test_the_card_s_two_columns_are_each_run_s_totals(self):
        whole_a = {b["id"]: b["components"] for b in self.ta["blocks"]}
        whole_b = {b["id"]: b["components"] for b in self.tb["blocks"]}
        picked = [b["id"] for b in self.ta["blocks"] if b["components"]][:40]
        self.assertTrue(picked)
        for bid in picked:
            ra = self.get(self.a, "xue", node=bid, t0=0, t1=self.ta["end_ps"] + 1, bins=1)
            rb = self.get(self.b, "xue", node=bid, t0=0, t1=self.tb["end_ps"] + 1, bins=1)
            got = node(out("M.compareLaws(M.total(D.a, 'components'), M.total(D.b, 'components'))"), {"a": ra, "b": rb})
            want = node(out("M.compareLaws(D.a, D.b)"), {"a": whole_a[bid], "b": whole_b[bid]})
            self.assertEqual(got, want, bid)

    def test_the_map_s_b_less_a_is_the_two_runs_totals(self):
        ta = self.get(self.a, "totals", t0=0, t1=self.ta["end_ps"] + 1, bins=1)
        tb = self.get(self.b, "totals", t0=0, t1=self.tb["end_ps"] + 1, bins=1)
        whole_a = {b["id"]: b["components"] for b in self.ta["blocks"]}
        whole_b = {b["id"]: b["components"] for b in self.tb["blocks"]}
        ids = [i for i, v in ta["blocks"].items() if v["components"]]
        got = node(out("D.ids.map(i => M.diffValue(D.a[i].components, D.b[i].components, 'U'))"),
                   {"ids": ids, "a": ta["blocks"], "b": tb["blocks"]})
        for i, d in zip(ids, got):
            ua = whole_a[i]["busy"] / whole_a[i]["cycles"] if whole_a[i]["cycles"] else None
            ub = whole_b[i]["busy"] / whole_b[i]["cycles"] if whole_b[i]["cycles"] else None
            if ua is None or ub is None:
                self.assertIsNone(d, i)
            else:
                self.assertAlmostEqual(d, ub - ua, msg=i)
        self.assertTrue(any(d for d in got))   # the two timings differ somewhere

    def test_every_joined_transaction_is_counted_once_with_its_own_latencies(self):
        c = self.get(self.a, "compare", **{"with": self.b})
        self.assertTrue(c["same_program"])
        per = next(d["period_ps"] for d in self.ta["domains"] if d["name"] == "kpu")
        hist = node(out("M.diffHistogram(D.p, D.per)"), {"p": c["pairs"], "per": per})
        self.assertEqual(sum(b["n"] for b in hist), c["matched"])
        ea = {e["id"]: e for e in self.get(self.a, "events")["events"]}
        eb = {e["id"]: e for e in self.get(self.b, "events")["events"]}
        for p in c["pairs"]:
            self.assertEqual(p["a"], ea[p["a"]["id"]])
            self.assertEqual(p["b"], eb[p["b"]["id"]])
        # The rows a layer's card asks for, merged: every transaction on the layer's lanes, once.
        movers = [b["id"] for b in self.ta["blocks"] if b["kind"] == "block_mover"]
        reps = [self.get(self.a, "compare", **{"with": self.b, "node": m, "own": 1}) for m in movers]
        merged = node(out("M.mergeCompare(D).pairs.length"), reps)
        lanes = {e["id"] for e in ea.values() if e["lane"] in movers}
        self.assertEqual(merged, len(lanes))


def split_args(argv):
    """The run directories (the first one or two arguments, when they are directories) and the
    arguments left for unittest, unchanged: an option's value (-k histogram) is never taken for a run
    directory. The second is another run of the first's program, for the two-run view."""
    runs = []
    while argv and len(runs) < 2 and not argv[0].startswith("-") and Path(argv[0]).is_dir():
        runs.append(argv[0])
        argv = argv[1:]
    return (runs[0] if runs else None), (runs[1] if len(runs) > 1 else None), argv


if __name__ == "__main__":
    RUN, OTHER, rest = split_args(sys.argv[1:])
    unittest.main(argv=[sys.argv[0]] + rest)
