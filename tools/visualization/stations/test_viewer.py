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
MESH = HERE.parent / "domainflow" / "mesh.js"   # MeshRecord.arrayLink, the page's link into the PE-array view
PROGRAM = HERE.parent / "common" / "program.js"   # the program pane the Station view and the debugger share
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
        js.write_text("const S = require(%s), MR = require(%s), PP = require(%s);\n"
                      "const D = JSON.parse(require('fs').readFileSync(%s, 'utf8'));\n"
                      "const readBundle = dir => { const fs = require('fs'), path = require('path');"
                      " const files = { 'manifest.json': fs.readFileSync(path.join(dir, 'manifest.json'), 'utf8') };"
                      " for (const t of Object.values(JSON.parse(files['manifest.json']).tables || {}))"
                      " { const b = fs.readFileSync(path.join(dir, t.file));"
                      " files[t.file] = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); } return files; };\n%s\n"
                      % (json.dumps(str(MODULE)), json.dumps(str(MESH)), json.dumps(str(PROGRAM)), json.dumps(str(d)), source),
                      encoding="utf-8")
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
        self.assertEqual(got[0], {"run": "a/b", "t": 120, "node": "m/cluster[1]", "sel": "x", "ev": None, "zoom": "node"})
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


def ev(i, kind, lane, t0, hops, tile="A[0,0]", action=1):
    return {"id": i, "kind": kind, "lane": lane, "t0_ps": t0, "t1_ps": t0 + 10, "tile_name": tile, "action": action,
            "hops": hops}


# A chain on cluster[0]: a DMA load (2 hops back), its BlockMover into L2 (1 back), the STREAM (the event), the
# Combiner's COMBINE (1 forward) and a STREAM on cluster[3] it fed (2 forward).
CHAIN = {"event": {k: v for k, v in ev(5, "STREAM", "m/cf[0]/streamer", 50, 0).items() if k != "hops"},
         "causes": True, "note": None, "truncated": False,
         "events": [ev(0, "DMA", "m/mc[0]/dma[0]", 0, -2), ev(2, "BLOCK_MOVE", "m/l3[0]/bm[4]", 20, -1),
                    ev(5, "STREAM", "m/cf[0]/streamer", 50, 0), ev(6, "COMBINE", "m/cf[0]/combiner", 70, 1),
                    ev(9, "STREAM", "m/cf[3]/streamer", 30, 2), ev(8, "BLOCK_MOVE", "m/l3[3]/bm[1]", 90, 2)],
         "edges": [{"from": 0, "to": 2, "kind": "data", "gate": "data", "at_ps": 10, "last": True},
                   {"from": 2, "to": 5, "kind": "data", "gate": "a", "at_ps": 30, "last": True},
                   {"from": 4, "to": 5, "kind": "credit", "gate": "slot", "at_ps": 20, "last": False},
                   {"from": 5, "to": 6, "kind": "data", "gate": "data", "at_ps": 60, "last": True}]}


class Chain(unittest.TestCase):
    def test_the_chain_lists_causes_and_effects_nearest_first_with_their_edges(self):
        got = node(out("S.chainView(D)"), CHAIN)
        self.assertEqual(got["event"]["event"]["id"], 5)
        self.assertEqual([r["event"]["id"] for r in got["causes"]], [2, 0])
        self.assertEqual([r["event"]["id"] for r in got["effects"]], [6, 9, 8])   # one hop, then by start
        self.assertEqual([(c["from"], c["gate"]) for c in got["event"]["edges"]], [(2, "a"), (4, "slot")])
        self.assertEqual(sorted(got["ids"]), [0, 2, 5, 6, 8, 9])
        self.assertTrue(got["recorded"])
        none = node(out("[S.chainView(null), S.chainView({event: {id: 1}, causes: false, note: 'old'})]"))
        self.assertIsNone(none[0])
        self.assertEqual((none[1]["recorded"], none[1]["note"], none[1]["causes"]), (False, "old", []))

    def test_the_chain_lights_its_slots_lanes_and_array_and_its_nodes(self):
        st = json.loads(json.dumps(STATIONS))
        st["stations"][0]["tiles"][0]["writer"] = 0          # l3[0] slot 0: written by the chain's DMA
        st["stations"][1]["tiles"][0].update(writer=99, reader=5)   # l2 slot 1: read by the chain's STREAM
        st["stations"][2]["tiles"][0]["writer"] = 77         # l3[3] slot 3: not the chain's
        st["stations"] += [
            {"block": "m/cf[0]/array", "block_kind": "pe_array", "id": "pes", "kind": "pe_grid", "tiles": None},
            {"block": "m/cf[1]/array", "block_kind": "pe_array", "id": "pes", "kind": "pe_grid", "tiles": None},
            {"block": "m/cf[0]/combiner", "block_kind": "combiner", "id": "north", "kind": "result_buffer", "tiles": None},
            {"block": "m/mc[0]/dma[0]/channel", "block_kind": "dram_channel", "id": "dram", "kind": "memory", "tiles": None}]
        # the first DRAM station (mc[0]/dma[0]/channel, its own dram) is the DMA lane's channel too
        got = node("const M = S.nodes(D.t), C = S.chainView(D.c), L = S.lit(C, D.s, M);\n" +
                   out("[[...L.stations].sort(), [...L.nodes].sort()]"), {"t": TREE, "s": st, "c": CHAIN})
        self.assertEqual(got[0], sorted(["m/l3[0]/slots", "m/l3[0]/slots[0]", "m/cf[0]/l2/slots", "m/cf[0]/l2/slots[1]",
                                         "m/cf[0]/streamer/a_lanes", "m/cf[0]/array/pes", "m/cf[0]/combiner/north",
                                         "m/mc[0]/dma[0]/channel/dram", "m/mc[0]/dma[0]/channel/requests"]))
        self.assertEqual(got[1], ["m/cluster[0]", "m/cluster[3]"])
        self.assertEqual(node(out("S.lit(null, D, null).stations.size"), STATIONS), 0)

    def test_the_panel_follows_the_event_named_else_the_tile_s_writer(self):
        got = node(out("[S.focusEvent(4, {writer: 1}), S.focusEvent(null, {writer: 1, reader: 2}),"
                       " S.focusEvent(null, {writer: null, reader: 2}), S.focusEvent(null, null), S.focusEvent(0, null)]"))
        self.assertEqual(got, [4, 1, 2, None, 0])

    def test_the_url_keeps_the_event_followed(self):
        got = node(out("[S.parseState('?run=a&ev=12').ev, S.parseState('?run=a&ev=x').ev,"
                       " S.stateQuery({run: 'a', t: 5, ev: 12}), S.stateQuery({run: 'a', t: 5, ev: null})]"))
        self.assertEqual(got, [12, None, "?run=a&t=5&ev=12", "?run=a&t=5"])


# A program of 6 lines and 5 steps: steps 0-2 on lines 2-4, a loop body (line 5) twice (steps 3, 4), and line 6 a
# step no event carries out. Events: [start, end) by step.
REC = {"n": 6, "lines": ["prog p", "load A", "move A", "stream A", "  call pass", "store Y"],
       "steps": {"line": [2, 3, 4, 5, 5, 6]},
       "events": {"rows": 7, "action": [0, 1, 1, 2, 3, 4, 99], "cycle": [0, 10, 30, 40, 60, 80, 5],
                  "end": [20, 25, 50, 70, 70, 90, 6]}}


class Program(unittest.TestCase):
    def test_the_pane_lights_its_lines_and_greys_the_done_ones(self):
        got = node(out("PP.render(['a', '', '<b>'], new Set([2]), new Set([1, 2]))"))
        self.assertEqual(got, '<span class="ln done" data-line="1">a</span><span class="ln cur" data-line="2"> </span>'
                              '<span class="ln" data-line="3">&lt;b&gt;</span>')

    def test_by_step_the_lines_before_are_done_and_a_line_goes_to_its_next_step(self):
        got = node(out("[[...PP.doneBefore(D, 3)].sort(), PP.nextAtLine(D, 3, 5), PP.nextAtLine(D, 4, 5),"
                       " PP.nextAtLine(D, 0, 2), PP.nextAtLine(D, 0, 1)]"), REC)
        self.assertEqual(got, [[2, 3, 4], 4, 3, 0, -1])

    def test_by_time_the_steps_in_progress_are_lit(self):
        got = node("const sp = PP.stepSpans(D);\n" + out(
            "{ sp, at: [0, 15, 22, 45, 60, 75, 85, 95].map(t => { const L = PP.linesAt(D, sp, t);"
            " return [t, [...L.cur].sort(), [...L.done].sort()]; }) }"), REC)
        self.assertEqual(got["sp"], {"t0": [0, 10, 40, 60, 80, None], "t1": [20, 50, 70, 70, 90, None]})
        self.assertEqual(got["at"], [
            [0, [2], []], [15, [2, 3], []], [22, [3], [2]], [45, [3, 4], [2]],
            [60, [4, 5], [2, 3]],             # line 5's first iteration running
            [75, [], [2, 3, 4, 5]], [85, [5], [2, 3, 4]],   # its second: lit again, not done
            [95, [], [2, 3, 4, 5]]])          # line 6 runs no event: done only once a later step started (none)

    def test_a_line_goes_to_its_next_step_s_start_after_t(self):
        got = node("const sp = PP.stepSpans(D);\n" + out(
            "[PP.stepAtLine(D, sp, 0, 5), PP.stepAtLine(D, sp, 60, 5), PP.stepAtLine(D, sp, 90, 5),"
            " PP.stepAtLine(D, sp, 0, 6), PP.stepAtLine(D, sp, 0, 1)]"), REC)
        self.assertEqual(got, [{"step": 3, "t0": 60}, {"step": 4, "t0": 80}, {"step": 3, "t0": 60}, None, None])


class Playback(unittest.TestCase):
    def test_the_marks_are_the_events_starts_once_each_and_step_both_ways(self):
        got = node("const m = S.marks(D);\n" + out(
            "[m, [-1, 0, 5, 10, 79, 80, 90].map(t => [S.nextMark(m, t), S.prevMark(m, t)])]"), REC)
        self.assertEqual(got[0], [0, 5, 10, 30, 40, 60, 80])
        self.assertEqual(got[1], [[0, None], [5, None], [10, 0], [30, 5], [80, 60], [None, 60], [None, 80]])
        self.assertEqual(node(out("S.marks({events: {rows: 0}})")), [])

    def test_a_clock_step_lands_on_the_domain_s_edges(self):
        got = node(out("[[0, 999, 1000, 1500].map(t => [S.nextEdge(t, 1000), S.prevEdge(t, 1000)]),"
                       " [0, 312, 313, 625].map(t => [S.nextEdge(t, 312.5), S.prevEdge(t, 312.5)])]"))
        self.assertEqual(got, [[[1000, 0], [1000, 0], [2000, 0], [2000, 1000]],
                               # a period of 312.5 ps: the edges land on whole ps (313, 625, 938), and every step moves
                               [[313, 0], [313, 0], [625, 0], [938, 313]]])
        # a walk by a period that is not whole ps: every step moves, both ways, and lands on whole ps
        walk = node(out("(() => { const p = 333.33, f = [], b = []; for (let t = 0; t < 10000; ) { const x = S.nextEdge(t, p);"
                        " f.push(x); t = x; } for (let t = 10000; t > 0; ) { const x = S.prevEdge(t, p); b.push(x); t = x; }"
                        " return [f, b]; })()"))
        self.assertTrue(all(b > a for a, b in zip([0] + walk[0], walk[0])), walk[0][:8])
        self.assertTrue(all(b < a for a, b in zip([10000] + walk[1], walk[1])), walk[1][:8])
        self.assertTrue(all(float(x).is_integer() for x in walk[0] + walk[1]))
        self.assertEqual(walk[0][-1], 10000)   # 30 x 333.33 = 9999.9, which lands on 10000
        self.assertEqual(len(walk[0]), 30)

    def test_play_advances_at_its_speed_and_stops_at_the_end(self):
        got = node(out("[S.advance(100, 500, 1e4, 1e6), S.advance(999000, 500, 1e4, 1e6), S.advance(0, 16, 1e3, 1e6)]"))
        self.assertEqual(got, [{"t": 5100, "done": False}, {"t": 1e6, "done": True}, {"t": 16, "done": False}])

    def test_the_url_keeps_the_zoom_and_refuses_another(self):
        got = node(out("[S.parseState('?run=a&zoom=array').zoom, S.parseState('?run=a&zoom=die').zoom,"
                       " S.parseState('?run=a').zoom, S.stateQuery({run: 'a', zoom: 'mesh'}), S.stateQuery({run: 'a', zoom: 'node'})]"))
        self.assertEqual(got, ["array", "node", "node", "?run=a&zoom=mesh", "?run=a"])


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


    def manifest(self, run):
        c = http.client.HTTPConnection(HOST, self.port, timeout=60)
        c.request("GET", "/files/" + quote(run, safe="/") + "/aflow/manifest.json")
        r = c.getresponse()
        body = r.read()
        return json.loads(body) if r.status == 200 else None

    def test_each_result_s_chain_lights_what_it_ran_on_and_joins_the_array(self):
        n_streams = n_linked = 0
        for run in RUNS:
            with self.subTest(run=run):
                tree = self.get(run, "tree")
                results = self.get(run, "chains", limit=12)["results"]
                aflow = self.manifest(run)
                for res in results[:12]:
                    eid = res["event"]["id"]
                    ch = self.get(run, "chain", event=eid, dir="both")
                    e = ch["event"]
                    t = max(e["t0_ps"], e["t1_ps"] - 1)   # as the page moves t to a followed event
                    st = self.get(run, "stations", t=t)
                    got = node("const M = S.nodes(D.tree), C = S.chainView(D.ch), L = S.lit(C, D.st, M);\n"
                               "const evs = [C.event, ...C.causes, ...C.effects].map(r => r.event);\n"
                               "const links = evs.filter(e => e.kind === 'STREAM').map(e => { const n = S.nodeOf(M, e.lane);"
                               " return [e.id, e.action, n && n.index, D.af && n ? MR.arrayLink(D.af, '/files/x/aflow/', n.index, e.action, e.t0_ps) : null]; });\n"
                               + out("{ C, lit: [...L.stations], nodes: [...L.nodes], links }"),
                               {"tree": tree, "ch": ch, "st": st, "af": aflow})
                    C = got["C"]
                    ids = {r["event"]["id"] for r in [C["event"]] + C["causes"] + C["effects"]}
                    self.assertEqual(ids, {x["id"] for x in ch["events"]} | {eid}, f"{run}: {eid}: the chain's events")
                    self.assertTrue(all(r["hops"] < 0 for r in C["causes"]) and all(r["hops"] > 0 for r in C["effects"]))
                    hops = [abs(r["hops"]) for r in C["causes"]]
                    self.assertEqual(hops, sorted(hops), f"{run}: {eid}: causes nearest first")
                    for r in [C["event"]] + C["causes"] + C["effects"]:
                        for c in r["edges"]:
                            self.assertEqual(c["to"], r["event"]["id"])
                    # every slot the chain wrote or read, live at t, is lit, and nothing else of the pools is
                    want = set()
                    for s in st["stations"]:
                        for x in s["tiles"] or []:
                            if x["writer"] in ids or x["reader"] in ids:
                                want |= {s["block"] + "/" + s["id"], f"{s['block']}/{s['id']}[{x['slot']}]"}
                    pools = {s["block"] + "/" + s["id"] for s in st["stations"] if s["kind"] == "slot_pool"}
                    got_pools = {k for k in got["lit"] if re.sub(r"\[\d+\]$", "", k) in pools}
                    self.assertEqual(got_pools, want, f"{run}: {eid} at t={t}: the slots lit")
                    # the nodes lit are the chain's events' nodes
                    self.assertTrue(got["nodes"], f"{run}: {eid}: no node lit")
                    # a STREAM on a node the aflow records joins its own command (the array, §3.6)
                    for sid, action, idx, link in got["links"]:
                        n_streams += 1
                        recorded = aflow and any(x.get("node") == idx for x in aflow["nodes"])
                        if not recorded:
                            self.assertIsNone(link)
                            continue
                        n = next(x for x in aflow["nodes"] if x.get("node") == idx)
                        c = next((x for x in n["commands"] if x.get("step") == action), None)
                        self.assertIsNotNone(c, f"{run}: STREAM {sid} (step {action}) has no command in aflow/")
                        self.assertIn(f"&node={idx}&", link)
                        self.assertTrue(link.endswith(f"&command={c['id']}"), link)
                        n_linked += 1
        self.assertGreater(n_streams, 0, "no STREAM in any chain")
        if any(self.manifest(r) for r in RUNS):
            self.assertGreater(n_linked, 0, "no STREAM joined to the array")

    def test_playback_and_the_program_agree_with_the_server_s_events(self):
        for run in RUNS:
            with self.subTest(run=run):
                tree = self.get(run, "tree")
                evs = self.get(run, "events", node=tree["roots"][0], t0=0, t1=tree["end_ps"] + 1, limit=1000000)["events"]
                dflow = str(Path(ROOT) / run / "dflow")
                ts = sorted({e["t0_ps"] for e in evs} | {e["t1_ps"] for e in evs})   # every event's start and end
                got = node("const R = MR.parse(readBundle(D.dir)), m = S.marks(R), sp = PP.stepSpans(R);\n"
                           # each step must move the right way, so a walk ends within the marks' count
                           "const walk = []; for (let t = 0; walk.length <= m.length; ) { const x = S.nextMark(m, t); if (x === null) break;"
                           " if (!(x > t)) throw new Error('nextMark did not move forward from ' + t); walk.push(x); t = x; }\n"
                           "const back = []; for (let t = D.end; back.length <= m.length; ) { const x = S.prevMark(m, t); if (x === null) break;"
                           " if (!(x < t)) throw new Error('prevMark did not move back from ' + t); back.push(x); t = x; }\n"
                           "const at = D.ts.map(t => { const L = PP.linesAt(R, sp, t); return [[...L.cur].sort((a, b) => a - b), [...L.done].sort((a, b) => a - b)]; });\n"
                           "const lineOf = Array.from({ length: R.n }, (_, s) => R.steps.line[s]);\n"
                           + out("{ m, walk, back, at, lineOf, n: R.n }"),
                           {"dir": dflow, "end": tree["end_ps"],
                            "ts": ts})
                starts = sorted({e["t0_ps"] for e in evs})
                # the marks are the server's events' starts, once each; a walk forward visits them all, and back
                self.assertEqual(got["m"], starts, f"{run}: the action marks")
                self.assertEqual(got["walk"], [t for t in starts if t > 0], f"{run}: stepping forward by action")
                self.assertEqual(got["back"], [t for t in reversed(starts) if t < tree["end_ps"]], f"{run}: stepping back")
                # a step is in progress from its first event's start to its last's end, by the server's events
                span = {}
                for e in evs:
                    if e["action"] is None:
                        continue
                    a, b = span.get(e["action"], (e["t0_ps"], e["t1_ps"]))
                    span[e["action"]] = (min(a, e["t0_ps"]), max(b, e["t1_ps"]))
                self.assertEqual(len(got["at"]), len(ts))
                for t, (cur, done) in zip(ts, got["at"]):
                    want = sorted({got["lineOf"][s] for s, (a, b) in span.items()
                                   if a <= t and (t < b or (a == b == t))})
                    self.assertEqual(cur, want, f"{run} at t={t}: the lines lit")
                    self.assertFalse(set(cur) & set(done), f"{run} at t={t}: a line lit and done")
                self.assertTrue(any(c for c, _ in got["at"]), f"{run}: no line ever lit")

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


try:
    from playwright.sync_api import sync_playwright
except ImportError:   # the browser checks are skipped
    sync_playwright = None

# The page keeps its state in its closure: the browser checks read it through a hook added to the page as served.
HOOK = ("const S = {", "const S = window.S = {")


@unittest.skipIf(sync_playwright is None, "Playwright is not installed: the browser checks are skipped")
class Browser(unittest.TestCase):
    """The chain's focus in the page: what a change of selection does to a chain request still pending (#1045)."""

    @classmethod
    def setUpClass(cls):
        if ROOT is None:
            raise unittest.SkipTest("no runs root given")
        cls.srv = make_server(Path(ROOT), 0)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.pw = sync_playwright().start()
        try:
            cls.browser = cls.pw.chromium.launch()
        except Exception as e:
            cls.pw.stop(); cls.srv.shutdown(); cls.srv.server_close()
            raise unittest.SkipTest(f"Chromium is not installed for Playwright: {e}")

    @classmethod
    def tearDownClass(cls):
        cls.browser.close(); cls.pw.stop()
        cls.srv.shutdown(); cls.srv.server_close()

    def open(self, run, t, slow_chain=False):
        if run not in RUNS:
            self.skipTest(f"{run} is not among the runs given")
        page = self.browser.new_page(viewport={"width": 1600, "height": 1000})
        self.addCleanup(page.close)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        self.addCleanup(lambda: self.assertEqual(errors, []))

        def hook(route):
            r = route.fetch()
            route.fulfill(response=r, body=r.text().replace(*HOOK, 1))
        page.route(re.compile(r"/view/stations/index\.html"), hook)
        if slow_chain:   # the chain answers late, so a click can come while it is pending
            page.route(re.compile(r"/api/runs/.*/chain\?"), lambda r: (page.wait_for_timeout(800), r.continue_()))
        page.goto(f"http://{HOST}:{self.srv.server_address[1]}/view/stations/index.html?run={quote(run, safe='')}&t={t}")
        page.wait_for_function("window.S && window.S.resp && window.S.hitsNode && window.S.hitsNode.length")
        return page

    def click(self, page, canvas, h):
        x, y = page.eval_on_selector("#" + canvas, "e => { const r = e.getBoundingClientRect(); return [r.left, r.top]; }")
        page.mouse.click(x + h["x"] + h["w"] / 2, y + h["y"] + h["h"] / 2)

    def hits(self, page, which):
        return page.evaluate("S.%s.map(h => ({x: h.x, y: h.y, w: h.w, h: h.h, sel: h.sel || null, node: h.node || null}))" % which)

    def test_an_empty_slot_clicked_while_a_chain_is_pending_keeps_the_pane_hidden(self):
        page = self.open("ladder/m7_pass_collect", 90000, slow_chain=True)
        hits = {h["sel"]: h for h in self.hits(page, "hitsNode") if h["sel"]}
        self.click(page, "node", hits["dmm1x1/cf[0]/l2/slots[0]"])   # holds A[0,0] at 90 ns: its chain is asked
        page.wait_for_timeout(100)
        self.click(page, "node", hits["dmm1x1/cf[0]/l2/slots[5]"])   # free: no chain
        page.wait_for_timeout(1500)                                   # the first chain's answer arrives
        self.assertTrue(page.is_hidden("#chainpane"))
        self.assertIsNone(page.evaluate("S.chainFor"))

    def test_a_slot_s_chain_stays_lit_when_another_node_is_opened(self):
        page = self.open("matmul_guide/mesh2x2", 150000)
        for h in self.hits(page, "hitsNode"):
            if h["sel"] and "/l2/slots[" in h["sel"]:
                self.click(page, "node", h)
                page.wait_for_timeout(800)
                if page.is_visible("#chainpane"):
                    break
        followed = page.evaluate("S.chainFor")
        self.assertIsNotNone(followed, "no L2 slot held a tile at 150 ns")
        here = page.evaluate("S.node")
        self.click(page, "mesh", next(h for h in self.hits(page, "hitsMesh") if h["node"] != here))
        page.wait_for_timeout(1200)
        self.assertNotEqual(page.evaluate("S.node"), here)
        self.assertEqual(page.evaluate("S.chainFor"), followed)
        self.assertTrue(page.is_visible("#chainpane"))
        self.assertIn("ev=%d" % followed, page.url)

    def test_a_line_clicked_during_play_pauses_at_its_next_step(self):
        page = self.open("matmul_guide/mesh2x2", 0)
        page.wait_for_function("document.querySelectorAll('#program .ln').length > 0")
        page.select_option("#speed", "1000")   # slow: the frames go on while the line is clicked
        page.click("#play")
        page.wait_for_timeout(1500)
        self.assertTrue(page.evaluate("S.playing"))
        line = page.evaluate("S.R.steps.line[S.R.n - 1]")   # the program's last step's line
        page.click(f'#program .ln[data-line="{line}"]')
        page.wait_for_timeout(800)
        self.assertFalse(page.evaluate("S.playing"))
        want = page.evaluate(f"ProgramPane.stepAtLine(S.R, S.spans, 0, {line}).t0")
        self.assertEqual(page.evaluate("S.t"), want)
        self.assertIn(line, page.eval_on_selector_all("#program .ln.cur", "e => e.map(x => +x.dataset.line)"))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args:
        if len(args) < 2:   # a root alone would serve nothing to check, and pass
            sys.exit("usage: test_viewer.py [<runs root> <run id> ...]: name at least one run under the root")
        ROOT, RUNS = args[0], args[1:]
    unittest.main(argv=sys.argv[:1], verbosity=2)
