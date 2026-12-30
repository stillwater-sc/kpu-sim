#!/usr/bin/env python3
"""
Tests for the Station view (docs/plans/station-view-and-dependency-flows.md step 6): its logic, stations.js, run
under Node, and the page's script syntax-checked.

Usage: python3 test_viewer.py [<runs root> <run id> ...]

With a runs root and run ids (a kpu-run --run-dir run with residencies: the movement ladder's, the matmul guide's),
the view's logic is also run over the debug server's own windows of each run, served over HTTP as the page reads
them, at the start, the end and every residency's arrival, READY and release, and between them:
  - every residency the server lists live at t is drawn once, in its own node's column, at its own slot, and no slot
    shows a tile the server does not list (one model: the view adds and drops nothing);
  - the mesh's fill bars are the nodes' L3 and L2 pools' tiles, summed: every listed tile in exactly one bar;
  - every station of the die is in exactly one node's layout, or the periphery's, or apart (a queue);
  - every held tile's values, asked as the page asks them, are values or a note: never a blank.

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
MODULE = HERE / "stations.js"
PAGE = HERE / "index.html"
sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
from kpu_debug.server import HOST, make_server  # noqa: E402

ROOT = None
RUNS = []


def node(source, data=None):
    """Run `source` under Node with `S` the module and `D` the JSON `data`; its stdout as JSON."""
    exe = shutil.which("node")
    if not exe:
        raise unittest.SkipTest("Node.js not on PATH")
    with tempfile.TemporaryDirectory(prefix="station-view-") as tmp:
        d = Path(tmp) / "d.json"
        d.write_text(json.dumps(data), encoding="utf-8")
        js = Path(tmp) / "t.js"
        js.write_text("const S = require(%s);\nconst D = JSON.parse(require('fs').readFileSync(%s, 'utf8'));\n%s\n"
                      % (json.dumps(str(MODULE)), json.dumps(str(d)), source), encoding="utf-8")
        p = subprocess.run([exe, str(js)], capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(p.stderr)
    return json.loads(p.stdout)


def out(expr):
    return "process.stdout.write(JSON.stringify(%s));" % expr


# A 2x2 mesh, as the structure record lays it out: cluster[0] and [1] on top (the larger y), [2] and [3] below. Each
# cluster's L3 tile and compute tile are its children in the tree, with ids not under the cluster's.
def block(i, kind, parent, rect=None):
    b = {"id": i, "kind": kind, "parent": parent, "resources": []}
    if rect:
        b["rect"] = rect
    return b


TREE = {"end_ps": 10000, "blocks": [block("m/die", "die", None), block("m/array", "array", "m/die")]}
for k, (x, y) in enumerate([(0, 1), (2, 1), (0, 0), (2, 0)]):
    TREE["blocks"] += [block(f"m/cluster[{k}]", "cluster", "m/array", [x, y, 2, 1]),
                       block(f"m/l3[{k}]", "l3_tile", f"m/cluster[{k}]"),
                       block(f"m/cf[{k}]", "compute_tile", f"m/cluster[{k}]"),
                       block(f"m/cf[{k}]/l2", "l2", f"m/cf[{k}]")]
TREE["blocks"].append(block("m/mc[0]/dma[0]/channel", "dram_channel", "m/die"))


def res(slot, name, state="ready", writer=1):
    return {"slot": slot, "tile": slot, "tile_name": name, "state": state, "arrive_ps": 0, "ready_ps": 10,
            "release_ps": None, "writer": writer, "reader": None}


def pool(blk, kind, slots, tiles):
    return {"block": blk, "block_kind": kind, "id": "slots", "kind": "slot_pool", "capacity": {"slots": slots},
            "tiles": tiles, "fill": len(tiles), "note": None}


STATIONS = {"t_ps": 5, "stations": [
    pool("m/l3[0]", "l3_tile", 4, [res(0, "A[0,0]"), res(2, "B[0,0]", "filling")]),
    pool("m/cf[0]/l2", "l2", 2, [res(1, "A[0,0]")]),
    pool("m/l3[3]", "l3_tile", 4, [res(3, "C[1,1]")]),
    pool("m/cf[3]/l2", "l2", 2, []),
    {"block": "m/cf[0]/streamer", "block_kind": "streamer", "id": "a_lanes", "kind": "stream_buffer",
     "capacity": {"count": 4, "depth": 4}, "tiles": None, "note": "aflow"},
    {"block": "m/mc[0]/dma[0]/channel", "block_kind": "dram_channel", "id": "dram", "kind": "memory",
     "capacity": {"banks": 16}, "tiles": None, "note": "tensors"},
    {"block": "m/mc[0]/dma[0]/channel", "block_kind": "dram_channel", "id": "requests", "kind": "queue",
     "capacity": {"depth": 64}, "tiles": None, "note": "a queue"}]}


class Logic(unittest.TestCase):
    def test_the_page_script_parses_and_loads_its_module(self):
        html = PAGE.read_text(encoding="utf-8")
        self.assertIn('<script src="stations.js"></script>', html)
        scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
        self.assertEqual(len(scripts), 1)
        exe = shutil.which("node")
        if not exe:
            raise unittest.SkipTest("Node.js not on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            for i, src in enumerate(scripts + [MODULE.read_text(encoding="utf-8")]):
                f = Path(tmp) / f"s{i}.js"
                f.write_text(src, encoding="utf-8")
                p = subprocess.run([exe, "--check", str(f)], capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stderr)

    def test_the_nodes_take_their_places_from_the_clusters_rects(self):
        got = node(out("S.nodes(D)"), TREE)
        self.assertEqual((got["cols"], got["rows"]), (2, 2))
        self.assertEqual([(n["id"], n["col"], n["row"], n["l3"], n["cf"]) for n in got["nodes"]],
                         [("m/cluster[0]", 0, 0, "m/l3[0]", "m/cf[0]"), ("m/cluster[1]", 1, 0, "m/l3[1]", "m/cf[1]"),
                          ("m/cluster[2]", 0, 1, "m/l3[2]", "m/cf[2]"), ("m/cluster[3]", 1, 1, "m/l3[3]", "m/cf[3]")])

    def test_without_rects_the_nodes_fill_a_square_grid_in_natural_order(self):
        t = {"blocks": [block(f"m/cluster[{k}]", "cluster", None) for k in (10, 2, 0, 1, 3)]}
        got = node(out("S.nodes(D).nodes.map(n => [n.id, n.col, n.row])"), t)
        self.assertEqual(got, [["m/cluster[0]", 0, 0], ["m/cluster[1]", 1, 0], ["m/cluster[2]", 2, 0],
                               ["m/cluster[3]", 0, 1], ["m/cluster[10]", 1, 1]])
        # one cluster without a rect: none is placed by rect
        t2 = json.loads(json.dumps(TREE))
        del t2["blocks"][2]["rect"]
        got = node(out("S.nodes(D).nodes.map(n => [n.col, n.row])"), t2)
        self.assertEqual(got, [[0, 0], [1, 0], [0, 1], [1, 1]])

    def test_a_tree_without_blocks_is_refused(self):
        got = node("try { S.nodes({}); process.stdout.write('null'); } catch (e) { " + out("e.message") + " }")
        self.assertIn("no blocks", got)

    def test_a_block_s_node_is_its_cluster_by_id_or_by_its_tiles(self):
        got = node("const M = S.nodes(D);\n" + out(
            "['m/cluster[1]', 'm/l3[1]', 'm/l3[1]/bm[0]', 'm/cf[3]/l2', 'm/cf[30]', 'm/mc[0]/dma[0]/channel']"
            ".map(b => { const n = S.nodeOf(M, b); return n && n.id; })"), TREE)
        self.assertEqual(got, ["m/cluster[1]", "m/cluster[1]", "m/cluster[1]", "m/cluster[3]", None, None])

    def test_a_node_s_columns_hold_its_own_stations_and_the_periphery_s_dram(self):
        got = node("const M = S.nodes(D.t);\n" + out(
            "['m/cluster[0]', 'm/cluster[3]', 'm/cluster[1]'].map(n => { const c = S.columns(D.s, M, n);"
            " return [c.columns.map(x => [x.key, x.stations.map(s => s.block + '/' + s.id)]), c.others.map(s => s.id)]; })"),
            {"t": TREE, "s": STATIONS})
        dram = ["m/mc[0]/dma[0]/channel/dram"]
        self.assertEqual(got[0][0], [["dram", dram], ["l3", ["m/l3[0]/slots"]], ["l2", ["m/cf[0]/l2/slots"]],
                                     ["l1", ["m/cf[0]/streamer/a_lanes"]], ["array", []], ["combiner", []]])
        self.assertEqual(got[0][1], ["requests"])   # the periphery's queue, beside every node
        self.assertEqual(got[1][1], ["requests"])
        self.assertEqual(got[1][0][1:], [["l3", ["m/l3[3]/slots"]], ["l2", ["m/cf[3]/l2/slots"]], ["l1", []],
                                         ["array", []], ["combiner", []]])   # cluster[0]'s streamer is not here
        self.assertEqual(got[2][0][1:3], [["l3", []], ["l2", []]])

    def test_slots_show_their_tiles_and_free_slots_and_keep_what_overflows(self):
        p = pool("x", "l2", 3, [res(2, "A"), res(0, "B", "filling"), res(2, "C"), res(5, "D")])
        got = node(out("S.cells(D).map(c => [c.slot, c.tile && c.tile.tile_name, c.over])"), p)
        self.assertEqual(got, [[0, "B", False], [1, None, False], [2, "A", False], [2, "C", True], [5, "D", True]])
        # no stated capacity: a cell per tile, none over
        p2 = dict(p, capacity=None)
        got = node(out("S.cells(D).map(c => [c.slot, c.over])"), p2)
        self.assertEqual(got, [[2, False], [0, False], [2, False], [5, False]])
        got = node(out("[S.cells(D.q), S.fill(D.q), S.fill(D.p)]"), {"q": STATIONS["stations"][4], "p": p})
        self.assertEqual(got[:2], [None, None])
        self.assertEqual(got[2], {"held": 4, "ready": 3, "filling": 1, "capacity": 3, "frac": 4 / 3})

    def test_a_pool_with_no_residencies_has_no_fill(self):
        p = dict(pool("x", "l2", 3, []), tiles=None, note="the record predates residencies")
        self.assertIsNone(node(out("S.fill(D)"), p))

    def test_the_mesh_s_bars_sum_each_node_s_pools(self):
        got = node("const M = S.nodes(D.t);\n" + out("[...S.meshFill(D.s, M)]"), {"t": TREE, "s": STATIONS})
        self.assertEqual(dict(got), {
            "m/cluster[0]": {"l3": {"held": 2, "capacity": 4}, "l2": {"held": 1, "capacity": 2}},
            "m/cluster[1]": {"l3": {"held": 0, "capacity": 0}, "l2": {"held": 0, "capacity": 0}},
            "m/cluster[2]": {"l3": {"held": 0, "capacity": 0}, "l2": {"held": 0, "capacity": 0}},
            "m/cluster[3]": {"l3": {"held": 1, "capacity": 4}, "l2": {"held": 0, "capacity": 2}}})

    def test_occupancy_is_xue_s_n_and_an_uncounted_bin_is_null(self):
        x = {"t0_ps": 0, "bin_width_ps": 100, "first_bin": 2,
             "components": {"cycles": [4, 0, 4], "occupancy": [8, 0, 2]}}
        got = node(out("[S.occupancy(D), S.occupancy({}), S.occupancy(null)]"), x)
        self.assertEqual(got[0], {"t0": 0, "bin": 100, "first": 2, "n": [2, None, 0.5], "peak": 2})
        self.assertEqual(got[1:], [None, None])

    def test_values_are_clipped_and_ranged_and_a_missing_value_keeps_its_note(self):
        v = {"tile_name": "A[0,0]", "element": "int8", "station": "s", "step": 1, "snapshot": {"step": 1},
             "values": [[i * 3 + j - 4 for j in range(3)] for i in range(3)], "note": None}
        got = node(out("[S.valueGrid(D.v, 2), S.valueGrid(D.n), S.valueGrid(null)]"),
                   {"v": v, "n": {"tile_name": "C", "values": None, "note": "aflow/ records it"}})
        self.assertEqual(got[0]["values"], [[-4, -3], [-1, 0]])
        self.assertEqual((got[0]["rows"], got[0]["cols"], got[0]["clipped"], got[0]["lo"], got[0]["hi"]),
                         (3, 3, True, -4, 0))
        self.assertEqual(got[1], {"values": None, "note": "aflow/ records it", "tile": "C"})
        self.assertEqual(got[2]["note"], "no values")

    def test_a_tile_s_values_are_asked_by_its_writer_else_its_reader(self):
        got = node(out("[S.valueEvent({writer: 3, reader: 5}), S.valueEvent({writer: null, reader: 5}),"
                       " S.valueEvent({writer: 0, reader: null}), S.valueEvent({writer: null, reader: null}), S.valueEvent(null)]"))
        self.assertEqual(got, [3, 5, 0, None, None])

    def test_the_url_holds_the_moment_and_t_stays_in_the_run(self):
        got = node(out("[S.parseState('?run=a/b&t=120&node=m%2Fcluster%5B1%5D&sel=x'), S.parseState('?run=a&t=-3'),"
                       " S.stateQuery({run: 'a/b', t: 0, node: null, sel: 'm/l2/slots[1]'}),"
                       " [S.clampT(-5, 100), S.clampT(150, 100), S.clampT(42.6, 100), S.clampT('x', 100)]]"))
        self.assertEqual(got[0], {"run": "a/b", "t": 120, "node": "m/cluster[1]", "sel": "x"})
        self.assertEqual(got[1]["t"], None)
        self.assertEqual(got[2], "?run=a%2Fb&t=0&sel=m%2Fl2%2Fslots%5B1%5D")
        self.assertEqual(got[3], [0, 100, 43, 0])

    def test_a_selection_finds_its_station_and_slot(self):
        got = node("const M = S.nodes(D.t), C = S.columns(D.s, M, 'm/cluster[0]');\n" + out(
            "['m/cf[0]/l2/slots[1]', 'm/l3[0]/slots', 'm/mc[0]/dma[0]/channel/requests', 'm/l3[3]/slots[0]', 'nonsense', null]"
            ".map(s => { const f = S.findStation(C, s); return f && [f.station.block, f.station.id, f.slot]; })"),
            {"t": TREE, "s": STATIONS})
        self.assertEqual(got, [["m/cf[0]/l2", "slots", 1], ["m/l3[0]", "slots", None],
                               ["m/mc[0]/dma[0]/channel", "requests", None], None, None, None])


class Served(unittest.TestCase):
    """The view's logic over the server's own windows of recorded runs."""

    @classmethod
    def setUpClass(cls):
        if ROOT is None:
            raise unittest.SkipTest("no runs root given")
        if not shutil.which("node"):
            raise unittest.SkipTest("Node.js not on PATH")
        cls.srv = make_server(Path(ROOT), 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def get(self, run, endpoint, **q):
        c = http.client.HTTPConnection(HOST, self.port, timeout=60)
        qs = "&".join(f"{k}={quote(str(v), safe='')}" for k, v in q.items())
        c.request("GET", "/api/runs/" + quote(run, safe="/") + "/" + endpoint + "?" + qs)
        r = c.getresponse()
        body = json.loads(r.read())
        self.assertEqual(r.status, 200, body)
        return body

    def test_every_listed_tile_is_drawn_once_where_it_is(self):
        for run in RUNS:
            with self.subTest(run=run):
                tree = self.get(run, "tree")
                parent = {b["id"]: b["parent"] for b in tree["blocks"]}
                kind = {b["id"]: b["kind"] for b in tree["blocks"]}

                def cluster(b):
                    while b is not None and kind.get(b) != "cluster":
                        b = parent.get(b)
                    return b
                owner = {b: cluster(b) for b in parent}
                st0 = self.get(run, "stations", t=0)
                self.assertTrue(st0["residencies"], f"{run}: record it again, with residencies")
                # every residency's arrival, READY and release, and a time between each
                times = {0, tree["end_ps"]}
                probe = self.get(run, "stations", t=tree["end_ps"])
                for s in probe["stations"]:
                    for r in s["tiles"] or []:
                        times |= {r["arrive_ps"], r["ready_ps"] or 0}
                # residencies released before the end are not live at the end: take them from the events' tiles
                ev = self.get(run, "events", node=tree["roots"][0], t0=0, t1=tree["end_ps"] + 1, limit=200000)
                for e in ev["events"]:
                    times |= {e["t0_ps"], e["t1_ps"]}
                times = sorted(t for t in times if 0 <= t <= tree["end_ps"])
                times = sorted(set(times) | {(a + b) // 2 for a, b in zip(times, times[1:])})
                if len(times) > 160:   # a long run: an even sample, the ends kept
                    k = len(times) / 160
                    times = sorted({times[int(i * k)] for i in range(160)} | {0, tree["end_ps"]})
                resps = [self.get(run, "stations", t=t) for t in times]
                got = node("""
const M = S.nodes(D.tree), res = [];
for (const r of D.resps) {
  const drawn = [];
  for (const n of M.nodes) {
    const C = S.columns(r, M, n.id);
    for (const c of C.columns) for (const s of c.stations) {
      const cs = S.cells(s);
      if (cs) for (const x of cs) if (x.tile) drawn.push([s.block, x.slot, x.tile.tile, x.tile.arrive_ps, n.id, x.over]);
    }
  }
  const where = {};   // a station -> the nodes whose layouts hold it
  for (const n of M.nodes) {
    const C = S.columns(r, M, n.id);
    for (const c of C.columns.concat([{ stations: C.others }])) for (const s of c.stations)
      (where[s.block + '/' + s.id] = where[s.block + '/' + s.id] || []).push(n.id);
  }
  const F = [...S.meshFill(r, M).values()].reduce((a, f) => a + f.l3.held + f.l2.held, 0);
  res.push({ drawn, where, fill: F, nodes: M.nodes.map(n => n.id) });
}
""" + out("res"), {"tree": tree, "resps": resps})
                for t, r, g in zip(times, resps, got):
                    listed = []
                    for s in r["stations"]:
                        for x in s["tiles"] or []:
                            listed.append((s["block"], x["slot"], x["tile"], x["arrive_ps"]))
                    drawn = [tuple(d[:4]) for d in g["drawn"]]
                    self.assertEqual(sorted(drawn), sorted(listed), f"{run} at t={t}: the slots drawn are the server's")
                    self.assertFalse(any(d[5] for d in g["drawn"]), f"{run} at t={t}: a tile past its pool's slots")
                    self.assertEqual(g["fill"], len(listed), f"{run} at t={t}: the mesh's bars")
                    # a node's own station (its block under a cluster, by the tree's parents) in its node's layout
                    # only; the periphery's in every node's
                    for s in r["stations"]:
                        k = s["block"] + "/" + s["id"]
                        w = g["where"].get(k, [])
                        self.assertEqual(len(w), len(set(w)), f"{run} at t={t}: {k} twice in a layout")
                        own = owner.get(s["block"])
                        self.assertEqual(sorted(w), [own] if own else sorted(g["nodes"]),
                                         f"{run} at t={t}: {k} is in the layouts of {w}")
                    self.assertEqual(set(g["where"]), {s["block"] + "/" + s["id"] for s in r["stations"]},
                                     f"{run} at t={t}: a station laid out that the server does not list")
                    # a drawn tile is in its own node's layout only
                    for d in g["drawn"]:
                        self.assertEqual(g["where"][d[0] + "/slots"], [d[4]], d)


    def test_every_held_tile_has_values_or_says_why(self):
        for run in RUNS:
            with self.subTest(run=run):
                tree = self.get(run, "tree")
                seen, n_values = set(), 0
                ev = self.get(run, "events", node=tree["roots"][0], t0=0, t1=tree["end_ps"] + 1, limit=200000)
                for t in sorted({e["t1_ps"] for e in ev["events"]})[:: max(1, len(ev["events"]) // 60)]:
                    for s in self.get(run, "stations", t=t)["stations"]:
                        for x in s["tiles"] or []:
                            key = (s["block"], x["slot"], x["arrive_ps"])
                            if key in seen:
                                continue
                            seen.add(key)
                            e = node(out("S.valueEvent(D)"), x)
                            self.assertIsNotNone(e, f"{run}: {key} names no writer and no reader")
                            v = self.get(run, "value", event=e, station=f"{s['block']}/{s['id']}[{x['slot']}]")
                            g = node(out("S.valueGrid(D)"), v)
                            self.assertTrue(g["values"] or g["note"], f"{run}: {key}: a blank")
                            if g["values"]:
                                n_values += 1
                                self.assertEqual(v["tile_name"], x["tile_name"], f"{run}: {key}: another tile's values")
                self.assertGreater(len(seen), 0, f"{run}: no tile held")
                self.assertGreater(n_values, 0, f"{run}: no tile's values")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args:
        if len(args) < 2:   # a root alone would serve nothing to check, and pass
            sys.exit("usage: test_viewer.py [<runs root> <run id> ...]: name at least one run under the root")
        ROOT, RUNS = args[0], args[1:]
    unittest.main(argv=sys.argv[:1], verbosity=2)
