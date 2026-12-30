#!/usr/bin/env python3
"""
Tests for the domain-flow debugger on mesh programs (docs/plans/domain-flow-level2-and-machine-runs.md
step 2): mesh.js under Node, and, given a machine run directory (machine_run_p4), the record read
whole and the page on it, served by the debug server (when Playwright is installed).

    python3 test_mesh.py [<machine run directory> [<a version-6 .dflow bundle>]]

Node.js is needed (put it on PATH); without it the logic tests skip.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE = HERE / "mesh.js"
RUN = None

try:
    from playwright.sync_api import sync_playwright
except ImportError:                                   # the browser check is optional
    sync_playwright = None

# Reads a bundle directory into the files mesh.parse takes.
READ = """
const fs = require("fs"), path = require("path");
function bundle(d) {
  const files = { "manifest.json": fs.readFileSync(path.join(d, "manifest.json"), "utf8") };
  for (const t of Object.values(JSON.parse(files["manifest.json"]).tables)) {
    const b = fs.readFileSync(path.join(d, t.file));
    files[t.file] = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
  }
  return files;
}
"""


def node(source, data=None):
    exe = shutil.which("node")
    if not exe:
        raise unittest.SkipTest("Node.js not on PATH")
    with tempfile.TemporaryDirectory(prefix="dflow-l2-") as tmp:
        d = Path(tmp) / "d.json"
        d.write_text(json.dumps(data), encoding="utf-8")
        js = Path(tmp) / "t.js"
        js.write_text("const L = require(%s);\nconst D = JSON.parse(require('fs').readFileSync(%s, 'utf8'));\n%s\n%s\n"
                      % (json.dumps(str(MODULE)), json.dumps(str(d)), READ, source), encoding="utf-8")
        p = subprocess.run([exe, str(js)], capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(p.stderr)
    return json.loads(p.stdout)


def out(expr):
    return "process.stdout.write(JSON.stringify(%s));" % expr


class ArrayLinkTest(unittest.TestCase):
    """#836: a STREAM event links to the PE-array view on its node, at its start, marking the command whose step it is."""

    AFLOW = {"format": "kpu-aflow", "nodes": [{"node": 0, "commands": [{"id": 0, "step": 7}, {"id": 1, "step": 12}]},
                                              {"node": 2, "commands": [{"id": 0}]}]}

    def test_the_link_names_the_node_the_clock_and_the_command(self):
        got = node(out("[L.arrayLink(D, '/files/r/aflow/', 0, 12, 1500.7), L.arrayLink(D, '/files/r/aflow/', 0, 9, 0),"
                       " L.arrayLink(D, '/files/r/aflow/', 2, 3, 10), L.arrayLink(D, '/files/r/aflow/', 1, 7, 0),"
                       " L.arrayLink(null, '/files/r/aflow/', 0, 7, 0), L.arrayLink(D, '/files/a&b/aflow/', 0, 7, -5)]"),
                   self.AFLOW)
        self.assertEqual(got[0], "/view/array/index.html?bundle=/files/r/aflow/&node=0&ps=1500&command=1")
        self.assertEqual(got[1], "/view/array/index.html?bundle=/files/r/aflow/&node=0&ps=0")   # no command at that step
        self.assertEqual(got[2], "/view/array/index.html?bundle=/files/r/aflow/&node=2&ps=10")  # a record before the steps
        self.assertEqual(got[3:5], [None, None])   # a node not recorded, or no record: no link
        self.assertEqual(got[5], "/view/array/index.html?bundle=/files/a%26b/aflow/&node=0&ps=0&command=0")

    def test_a_step_in_the_hash(self):
        got = node(out("['#step=41', '#x=1&step=3', '#step=', '', '#steps=4'].map(L.stepOfHash)"))
        self.assertEqual(got, [41, 3, None, None, None])


class SlotsTest(unittest.TestCase):
    """An action's line says which slot it writes, how many reads release it, and what it reads."""

    def test_each_action_s_slots(self):
        lines = ["load G[0,0] gather E by idx to l3[0]:0 reads 1 via in0;",
                 "feed G[0,0] from l3[0]:0 to l2[0]:0 reads 2 via fa0;",
                 "call add(l2[0]:0, l2[0]:0) to Z[0,0] at l2[0]:2 reads 1 via cc0;",
                 "push Z[0,0] from l3[0]:4 to dma[0, 0] via st0;",
                 "push G[1,0] from l3[0]:2 to l3[1]:0 reads 3 via g0to1;   // to l3[9]:9 is a comment",
                 "store Z[0,0] scatter W by jdx via st0;"]
        got = node(out("D.map(l => L.slotsOf(l))"), lines)
        s = lambda p, n, k: {"pool": p, "node": n, "slot": k}   # noqa: E731
        self.assertEqual(got[0], {"verb": "load", "write": s("l3", 0, 0), "acc": None, "reads": 1, "from": []})
        self.assertEqual(got[1], {"verb": "feed", "write": s("l2", 0, 0), "acc": None, "reads": 2, "from": [s("l3", 0, 0)]})
        self.assertEqual(got[2], {"verb": "call", "write": s("l2", 0, 2), "acc": None, "reads": 1, "from": [s("l2", 0, 0), s("l2", 0, 0)]})
        self.assertEqual(got[3], {"verb": "push", "write": None, "acc": None, "reads": 1, "from": [s("l3", 0, 4)]})
        self.assertEqual(got[4], {"verb": "push", "write": s("l3", 1, 0), "acc": None, "reads": 3, "from": [s("l3", 0, 2)]})
        self.assertEqual(got[5], {"verb": "store", "write": None, "acc": None, "reads": 1, "from": []})

    def test_the_l1_stations_slots_and_residency(self):
        # #962: a stream writes a lane (and names its vector), a pass reads its lanes (a half-open range) and writes a
        # receiver, a gemm writes north, and a collect reads a receiver. The lanes and the receiver are a third pool,
        # l1, listed after L3 and L2; a lane held to the end (reads 0) stays.
        lines = ["stream A[0,0] row 3 from l2[0]:0 to l1[0].a:5 reads 1;",
                 "stream A[0,0] col 2 from l2[0]:1 to l1[0].b:0 reads 0;",
                 "call pass(l1[0].a:5..6) to Y[0,0] at l1[0].east reads 1;",
                 "collect Y[0,0] from l1[0].east to l2[0]:2 reads 1 via cy then relu;",
                 "call gemm(l2[0]:0, l2[0]:1) to C[0,0] at l1[0].north reads 1;"]
        got = node(out("D.map(l => L.slotsOf(l))"), lines)
        s = lambda p, n, k: {"pool": p, "node": n, "slot": k}   # noqa: E731
        self.assertEqual(got[0], {"verb": "stream", "write": s("l1", 0, "a:5"), "acc": None, "reads": 1,
                                  "from": [s("l2", 0, 0)], "vector": "row 3"})
        self.assertEqual(got[1]["write"], s("l1", 0, "b:0"))
        self.assertEqual(got[1]["vector"], "col 2")
        self.assertEqual(got[2], {"verb": "call", "write": s("l1", 0, "east"), "acc": None, "reads": 1,
                                  "from": [s("l1", 0, "a:5")]})
        self.assertEqual(got[3], {"verb": "collect", "write": s("l2", 0, 2), "acc": None, "reads": 1,
                                  "from": [s("l1", 0, "east")]})
        self.assertEqual(got[4]["write"], s("l1", 0, "north"))
        # The residency: after the pass, lane 5 is read and freed, lane b:0 held, the receiver filled; after the
        # collect, the receiver is freed and L2 slot 2 holds the result.
        program = """
const R = { n: 4, slots: D.slice(0, 4).map(l => L.slotsOf(l)), steps: { tile: [0, 0, 1, 1] },
            tiles: { rows: 2, operand: [0, 1], ti: [0, 0], tj: [0, 0] }, operands: [{ name: "A" }, { name: "Y" }] };
""" + out("[2, 3].map(s => { const r = L.residency(R, s); return [L.residencyRows(r), r.problems]; })")
        (after_pass, p2), (after_collect, p3) = node(program, lines)
        # The fragment loads nothing into L2, so the two streams' reads are the only disagreements: none at L1.
        unloaded = [{"step": 0, "what": "reads l2[0]:0, which holds nothing"},
                    {"step": 1, "what": "reads l2[0]:1, which holds nothing"}]
        self.assertEqual((p2, p3), (unloaded, unloaded))
        self.assertEqual([(r["pool"], [(x["slot"], x["tile"], x["held"]) for x in r["slots"]]) for r in after_pass],
                         [("l1", [("b:0", "A[0,0] col 2", True), ("east", "Y[0,0]", False)])])
        self.assertEqual([(r["pool"], [x["slot"] for x in r["slots"]]) for r in after_collect],
                         [("l2", [2]), ("l1", ["b:0"])])

    def test_residency_follows_writes_and_reads_and_says_where_they_disagree(self):
        # A hand-built record's steps: residency() reads only R.slots, R.steps.tile and the tiles.
        src = """
const R = { n: 4, slots: D.lines.map(l => L.slotsOf(l)), steps: { tile: [0, 0, 1, 1] },
            tiles: { rows: 2, operand: [0, 1], ti: [0, 0], tj: [0, 0] }, operands: [{ name: "G" }, { name: "Z" }] };
""" + out("[0, 1, 2, 3].map(s => { const r = L.residency(R, s); return [L.residencyRows(r), r.problems]; })")
        got = node(src, {"lines": ["load G[0,0] to l3[0]:0 reads 1;", "feed G[0,0] from l3[0]:0 to l2[0]:0 reads 2;",
                                   "call f(l2[0]:0) to Z[0,0] at l2[0]:2 reads 1;", "call f(l2[0]:0, l2[0]:0) to Z[0,0] at l2[0]:2;"]})
        self.assertEqual(got[0][0], [{"node": 0, "pool": "l3", "slots": [{"slot": 0, "tile": "G[0,0]", "left": 1, "held": False, "since": 0}]}])
        self.assertEqual(got[1][0], [{"node": 0, "pool": "l2", "slots": [{"slot": 0, "tile": "G[0,0]", "left": 2, "held": False, "since": 1}]}])
        self.assertEqual(got[2][0], [{"node": 0, "pool": "l2", "slots": [{"slot": 0, "tile": "G[0,0]", "left": 1, "held": False, "since": 1},
                                                                        {"slot": 2, "tile": "Z[0,0]", "left": 1, "held": False, "since": 2}]}])
        # Step 3 reads l2[0]:0 twice, which has one read left, and writes l2[0]:2 while it is held.
        self.assertEqual([p["step"] for p in got[3][1]], [3, 3])
        self.assertIn("holds nothing", got[3][1][0]["what"])
        self.assertIn("still holds Z[0,0]", got[3][1][1]["what"])

    def test_an_accumulating_call_merges_into_its_result_and_reads_only_its_operands(self):
        # #705's review (Major): `acc l2[0]:2` was read as a read of the result, which freed it.
        got = node(out("L.slotsOf(D)"), "call add(l2[0]:0, l2[0]:1) acc l2[0]:2 reads 1 via cc0;")
        s = lambda p, n, k: {"pool": p, "node": n, "slot": k}   # noqa: E731
        self.assertEqual(got, {"verb": "call", "write": None, "acc": s("l2", 0, 2), "reads": 1,
                               "from": [s("l2", 0, 0), s("l2", 0, 1)]})
        src = """
const R = { n: 5, slots: D.lines.map(l => L.slotsOf(l)), steps: { tile: [0, 1, 2, 2, 2] },
            tiles: { rows: 3, operand: [0, 0, 1], ti: [0, 1, 0], tj: [0, 0, 0] }, operands: [{ name: "X" }, { name: "Z" }] };
""" + out("[L.residencyRows(L.residency(R, 4)), L.residency(R, 4).problems]")
        got = node(src, {"lines": ["load X[0,0] to l2[0]:0 reads 2;", "load X[1,0] to l2[0]:1 reads 2;",
                                   "call add(l2[0]:0, l2[0]:1) to Z[0,0] at l2[0]:2 reads 1;",
                                   "call add(l2[0]:0, l2[0]:1) acc l2[0]:2;", "call add(l2[0]:5, l2[0]:5) acc l2[0]:9;"]})
        # The result keeps its tile and its one read; the operands' second reads freed them.
        self.assertEqual(got[0], [{"node": 0, "pool": "l2", "slots": [{"slot": 2, "tile": "Z[0,0]", "left": 1, "held": False, "since": 2}]}])
        # The last call reads two empty slots and accumulates into an empty one: all three said.
        self.assertEqual([p["what"] for p in got[1]], ["reads l2[0]:5, which holds nothing", "reads l2[0]:5, which holds nothing",
                                                       "accumulates into l2[0]:9, which holds nothing"])

    def test_a_slot_written_with_reads_0_is_held_through_every_read(self):
        # #705's review: `reads 0` holds the tile (L-B's rule); the first read freed it.
        src = """
const R = { n: 3, slots: D.lines.map(l => L.slotsOf(l)), steps: { tile: [0, 0, 0] },
            tiles: { rows: 1, operand: [0], ti: [0], tj: [0] }, operands: [{ name: "B" }] };
""" + out("[L.residencyRows(L.residency(R, 2)), L.residency(R, 2).problems]")
        got = node(src, {"lines": ["load B[0,0] to l3[0]:0 reads 0;", "feed B[0,0] from l3[0]:0 to l2[0]:0 reads 1;",
                                   "feed B[0,0] from l3[0]:0 to l2[0]:1 reads 1;"]})
        rows = {(r["pool"], r["node"]): r["slots"] for r in got[0]}
        self.assertEqual(rows[("l3", 0)], [{"slot": 0, "tile": "B[0,0]", "left": 0, "held": True, "since": 0}])
        self.assertEqual(got[1], [])

    def test_elements_decode_in_their_number_system(self):
        got = node(out("[L.decode(new Uint8Array([0xFF]), 0, 'int8'), L.decode(new Uint8Array([0xFE, 0xFF, 0xFF, 0xFF]), 0, 'int32'),"
                       " L.decode(new Uint8Array([0, 0, 0xC0, 0x3F]), 0, 'fp32'), L.decode(new Uint8Array([0, 0]), 0, 'fp16')]"))
        self.assertEqual(got, [-1, -2, 1.5, None])   # a system this reader does not decode: null, never a guess

    def test_a_non_finite_element_is_marked_not_coloured(self):
        got = node(out("[NaN, Infinity, -Infinity, 1, 0, 2].map(v => L.heatColor(v, 0, 2))"))
        self.assertEqual(got[:3], ["#999"] * 3)
        self.assertEqual(got[3:], ["hsl(212, 70%, 63%)", "hsl(212, 70%, 96%)", "hsl(212, 70%, 30%)"])

    def test_a_step_shows_its_tile_where_it_left_it_or_the_latest_before(self):
        # Steps 0 and 2 leave tile 0 somewhere; step 1 leaves nothing (a push into a DMA engine); step 3 is
        # past the cap. Each snapshot's bytes are one int8.
        src = """
const snap = (step, first) => ({ step, tile: 0, rows: 1, cols: 1, layer: 1, node: 0, slot: 0, first, type: 'int8' });
const V = { bytes: new Uint8Array([5, 7, 9]), cutAt: 3, byStep: new Map([[0, snap(0, 0)], [2, snap(2, 1)]]),
            finals: new Map([[0, snap(null, 2)]]), byTile: new Map([[0, [snap(0, 0), snap(2, 1)]]]) };
const R = { n: 4, values: V, steps: { tile: [0, 0, 0, 0] } };
""" + out("[0, 1, 2, 3].map(s => { const x = L.valueAt(R, s); return x && [x.step, L.elements(V, x).data[0]]; })"
              ".concat([[L.finalOf(R, 0).step, L.elements(V, L.finalOf(R, 0)).data[0]]])")
        got = node(src)
        self.assertEqual(got, [[0, 5], [0, 5], [2, 7], [2, 7], [None, 9]])
        # The local review: step 3, past the cap, shows step 2's value, and is capped (the page says the cap
        # stopped the record, not that the step left the tile alone); steps 1 and 2 are not.
        self.assertEqual(node(src.split("process.stdout.write")[0] + out("[0, 1, 2, 3].map(s => L.capped(R, s))")),
                         [False, False, False, True])

    def test_values_are_taken_from_another_record_only_when_its_steps_are_these(self):
        src = """
const mk = (kinds, tiles, values) => ({ n: kinds.length, level: 'X', steps: { kind: kinds, node: kinds.map(() => 0), tile: tiles },
  tiles: { rows: 2, operand: [0, 0], ti: [0, 1], tj: [0, 0] }, operands: [{ name: 'A' }], values });
const V = { snaps: [{ step: 0, tile: 1, rows: 1, cols: 1, first: 0, type: 'int8' }], byStep: new Map(), finals: new Map(), byTile: new Map(), bytes: new Uint8Array([3]) };
const lb = mk([0, 2], [1, 1], V);
// The same steps, its tiles interned the other way round: A[1,0] is tile 0 here.
const ca = mk([0, 2], [0, 0], null); ca.tiles = { rows: 2, operand: [0, 0], ti: [1, 0], tj: [0, 0] };
const other = mk([0, 3], [0, 0], null); other.tiles = ca.tiles;
""" + out("[L.adoptValues(ca, lb), ca.values.byStep.get(0).tile, L.tileName(ca, ca.values.byStep.get(0).tile), L.adoptValues(other, lb), other.values]")
        got = node(src)
        self.assertEqual(got, [True, 0, "A[1,0]", False, None])

    def test_a_record_of_another_version_is_refused(self):
        got = node("try { L.parse({ 'manifest.json': JSON.stringify({ format: 'kpu-dflow', version: 6 }) }); "
                   + out("null") + " } catch (e) { " + out("e.message") + " }")
        self.assertIn("version 7", got)


class RunTest(unittest.TestCase):
    """A machine run's .dflow 7 record (machine_run_p4), read whole."""

    @classmethod
    def setUpClass(cls):
        if RUN is None:
            raise unittest.SkipTest("no machine run directory given")
        cls.dflow = Path(RUN) / "dflow"

    def test_every_step_reads_its_own_action_and_the_residency_never_disagrees(self):
        got = node("const R = L.parse(bundle(D.d));\n" + out(
            "{ n: R.n, steps: Array.from({ length: R.n }, (_, s) => { const st = L.step(R, s), r = L.residency(R, s);"
            "  return { kind: st.kind, verb: R.slots[s].verb, problems: r.problems.length, lit: L.litBlocks(R, s),"
            "           events: st.events.map(e => e.lane), held: r.held.size }; }), lanes: R.lanes }"), {"d": str(self.dflow)})
        self.assertGreater(got["n"], 0)
        lanes = set(got["lanes"])
        for s, st in enumerate(got["steps"]):
            self.assertEqual(st["verb"], st["kind"], s)        # the step's line is its own action
            self.assertEqual(st["problems"], 0, s)             # the program and the record agree
            self.assertEqual(set(st["lit"]), set(st["events"]), s)
            self.assertTrue(set(st["lit"]) <= lanes, s)
        self.assertEqual(got["steps"][-1]["held"], 0)          # P4 leaves nothing in L3 or L2

    def test_a_malformed_values_section_disables_only_the_values(self):
        # #714's review: a truncated elements.bin made the whole record fail to load; now the program,
        # die and residency still load, and only the value panel is off.
        lb = Path(RUN) / "lb.dflow"
        if not (lb / "manifest.json").is_file():
            self.skipTest("no lb.dflow beside the run's dflow")
        with tempfile.TemporaryDirectory(prefix="dflow-l2-cut-") as tmp:
            cut = Path(tmp) / "lb.dflow"
            shutil.copytree(lb, cut)
            m = json.loads((cut / "manifest.json").read_text())
            el = cut / m["tables"]["elements"]["file"]
            el.write_bytes(el.read_bytes()[:1])
            # The table's own bound would refuse the short file: keep its row count consistent with it.
            m["tables"]["elements"]["rows"] = 1
            (cut / "manifest.json").write_text(json.dumps(m))
            got = node("const R = L.parse(bundle(D.d));\n" + out("{ n: R.n, values: R.values, error: typeof R.valuesError }"),
                       {"d": str(cut)})
        self.assertGreater(got["n"], 0)
        self.assertIsNone(got["values"])
        self.assertEqual(got["error"], "string")

    def test_the_machine_run_s_steps_show_l_b_s_values(self):
        # Step 3b: the L-CA record carries no values; lb.dflow beside it does, and its steps are these.
        lb = Path(RUN) / "lb.dflow"
        if not (lb / "manifest.json").is_file():
            self.skipTest("no lb.dflow beside the run's dflow")
        got = node("const R = L.parse(bundle(D.d)), B = L.parse(bundle(D.lb));\n"
                   "const took = L.adoptValues(R, B);\n" + out(
            "{ took, n: R.n, same: Array.from({ length: R.n }, (_, s) => { const a = L.valueAt(R, s), b = L.valueAt(B, s);"
            "  if (!a || !b) return a === b;"
            "  const x = L.elements(R.values, a).data, y = L.elements(B.values, b).data;"
            "  return L.tileName(R, a.tile) === L.tileName(B, b.tile) && a.step === b.step && x.length === y.length &&"
            "         x.every((v, i) => Object.is(v, y[i])); }),"
            "  shown: Array.from({ length: R.n }, (_, s) => !!L.valueAt(R, s)) }"), {"d": str(self.dflow), "lb": str(lb)})
        self.assertTrue(got["took"])
        self.assertEqual(got["same"], [True] * got["n"])
        self.assertTrue(all(got["shown"]))   # every step shows a value: its own, or its tile's latest

    @unittest.skipIf(sync_playwright is None, "Playwright is not installed: the browser check is skipped")
    def test_the_page_shows_each_step_on_the_die(self):
        sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
        from kpu_debug.server import make_server
        run = Path(RUN).resolve()
        srv = make_server(run.parent, port=0, poll=3600)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        # Each step lights its transactions' blocks, an unplaced one (a Streamer, a Combiner) by its
        # nearest placed ancestor: a call lights its compute tile.
        rec = json.loads((run / "structure.json").read_text())
        want = node("const R = L.parse(bundle(D.d));\n" + out("Array.from({ length: R.n }, (_, s) => L.placedLit(R, s, D.rec).sort())"),
                    {"d": str(self.dflow), "rec": rec})
        self.assertTrue(any(any("/cf[" in b and b.count("/") == 1 for b in lit) for lit in want))   # a call lit its tile
        # The program pane (../common/program.js, shared with the Station view, #1023 step 8): each step's line lit, the
        # lines of the steps before it greyed (and not the lit one).
        lines = node("const R = L.parse(bundle(D.d));\n" + out("Array.from({ length: R.n }, (_, s) => R.steps.line[s])"),
                     {"d": str(self.dflow)})
        try:
            with sync_playwright() as p:
                try:
                    b = p.chromium.launch()
                except Exception as e:
                    self.skipTest(f"Chromium is not installed for Playwright: {e}")
                page = b.new_page(viewport={"width": 1400, "height": 900})
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(f"http://127.0.0.1:{srv.server_address[1]}/view/domainflow/index.html?bundle=/files/{run.name}/dflow/")
                page.wait_for_timeout(1500)
                self.assertTrue(page.is_visible("#meshview"))
                self.assertTrue(page.is_visible("#meshdie"))
                for s, lit in enumerate(want):
                    page.fill("#meshscrub", str(s))
                    page.dispatch_event("#meshscrub", "input")
                    self.assertEqual(sorted(page.eval_on_selector_all("#meshdie rect.blk.lit", "e => e.map(x => x.dataset.id)")), lit, s)
                    self.assertEqual(page.eval_on_selector_all("#meshsrc .ln.cur", "e => e.map(x => +x.dataset.line)"), [lines[s]], s)
                    self.assertEqual(sorted(page.eval_on_selector_all("#meshsrc .ln.done", "e => e.map(x => +x.dataset.line)")),
                                     sorted(set(lines[:s]) - {lines[s]}), s)
                    if (run / "lb.dflow" / "manifest.json").is_file():   # step 3b: L-B's values beside it
                        self.assertTrue(page.is_visible("#meshvalbox"), s)
                        self.assertTrue(page.is_visible("#meshheat"), s)
                    hrefs = page.eval_on_selector_all("#meshev a:not(.arraylink)", "e => e.map(x => x.getAttribute('href'))")
                    for h in hrefs:
                        self.assertRegex(h, r"^/view/machine/index\.html\?run=" + run.name + r"&event=\d+$")
                # a click on a line goes to its next step, wrapping
                at = len(want) - 1
                for line in [lines[0], lines[1 % len(lines)]] + sorted(set(lines))[:6]:   # the next step's line first
                    nxt = next(x % len(lines) for x in range(at + 1, at + 1 + len(lines)) if lines[x % len(lines)] == line)
                    page.click(f'#meshsrc .ln[data-line="{line}"]')
                    self.assertEqual(page.inner_text("#meshpos"), str(nxt), line)
                    at = nxt
                self.assertEqual(errors, [])
                b.close()
        finally:
            srv.shutdown()
            srv.server_close()


V6 = None   # a version-6 bundle (csp_reference.dflow), for a flat-machine program's record after a mesh one

FETCH = """async url => {
  const get = async (n, t) => { const r = await fetch(new URL(n, url)); if (!r.ok) throw new Error(n + ' ' + r.status); return t ? r.text() : r.arrayBuffer(); };
  const files = { 'manifest.json': await get('manifest.json', true) };
  for (const t of Object.values(JSON.parse(files['manifest.json']).tables)) files[t.file] = await get(t.file);
  return files;
}"""


@unittest.skipIf(sync_playwright is None, "Playwright is not installed: the browser checks are skipped")
class SequenceTest(unittest.TestCase):
    """Records loaded one after another keep nothing of the one before (the local review of step 2):
    a served machine run, the same record outside a run, a version-6 record, a record with no steps,
    and a structure record that answers after a newer record was loaded."""

    @classmethod
    def setUpClass(cls):
        if RUN is None:
            raise unittest.SkipTest("no machine run directory given")
        cls.tmp = Path(tempfile.mkdtemp(prefix="dflow-l2-seq-"))
        # Removed after the class, and also when the setup fails (tearDownClass runs only after a setup
        # that succeeded): each run's copy of the run directory left in /tmp filled the user's quota.
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        shutil.copytree(RUN, cls.tmp / "run")
        shutil.copytree(Path(RUN) / "dflow", cls.tmp / "bare.dflow")   # no structure record beside it
        if V6:
            shutil.copytree(V6, cls.tmp / "lb.dflow")
        sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
        from kpu_debug.server import make_server
        cls.srv = make_server(cls.tmp, port=0, poll=3600)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        cls.pw = sync_playwright().start()
        try:
            cls.browser = cls.pw.chromium.launch()
        except Exception as e:
            cls.pw.stop()
            cls.srv.shutdown()
            cls.srv.server_close()
            raise unittest.SkipTest(f"Chromium is not installed for Playwright: {e}")

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.pw.stop()
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def page(self, query="", hold=None):
        page = self.browser.new_page(viewport={"width": 1400, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        held = []
        if hold:
            from urllib.parse import urlsplit
            page.route(lambda u: urlsplit(u).path == hold, lambda route: held.append(route))
        page.goto(f"{self.base}/view/domainflow/index.html{query}", wait_until="domcontentloaded")
        page.wait_for_timeout(1000)
        return page, errors, held

    def load(self, page, url, base):
        page.evaluate("async ([u, b]) => window.DflowLoad(await (" + FETCH + ")(u), b)", [self.base + url, base])
        page.wait_for_timeout(600)

    def test_a_record_outside_a_run_keeps_no_earlier_die_or_run(self):
        page, errors, _ = self.page("?bundle=/files/run/dflow/")
        self.assertTrue(page.is_visible("#meshdie"))
        page.fill("#meshscrub", "0"); page.dispatch_event("#meshscrub", "input")
        self.assertTrue(page.eval_on_selector_all("#meshev a", "e => e.length") > 0)   # linked to the Machine view
        self.load(page, "/files/bare.dflow/", "/files/bare.dflow/")
        self.assertTrue(page.is_hidden("#meshdie"))
        self.assertEqual(page.inner_html("#meshdie"), "")   # #705's review: nothing of the earlier die left in it
        self.assertEqual(page.eval_on_selector_all("#meshev a", "e => e.length"), 0)
        self.assertEqual(errors, [])
        page.close()

    def test_a_late_structure_record_is_not_drawn_under_a_newer_record(self):
        page, errors, held = self.page("?bundle=/files/run/dflow/", hold="/files/run/structure.json")
        self.assertEqual(len(held), 1)
        self.load(page, "/files/bare.dflow/", None)
        held[0].continue_()
        page.wait_for_timeout(800)
        self.assertTrue(page.is_hidden("#meshdie"))
        self.assertEqual(errors, [])
        page.close()

    def test_a_level_one_record_after_a_level_two_one_ends_its_panel(self):
        if not V6:
            self.skipTest("no version-6 bundle given")
        page, errors, _ = self.page("?bundle=/files/run/dflow/")
        self.assertTrue(page.is_visible("#meshview"))
        self.load(page, "/files/lb.dflow/", "/files/lb.dflow/")
        self.assertTrue(page.is_hidden("#meshview"))
        self.assertTrue(page.is_visible("#viewer"))
        # #705's review: a flat-machine program's record's notices and chips do not describe the mesh program's record after it.
        page.evaluate("() => { for (const id of ['cutnote', 'refusal', 'lbnote', 'lt1chip']) document.getElementById(id).hidden = false; }")
        # And back: the flat-machine viewer and its keys end when a mesh program's record loads.
        self.load(page, "/files/run/dflow/", "/files/run/dflow/")
        self.assertTrue(page.is_hidden("#viewer"))
        for nid in ("cutnote", "refusal", "lbnote", "lt1chip"):
            self.assertTrue(page.is_hidden("#" + nid), nid)
        pos = page.inner_text("#pos")
        page.keyboard.press("ArrowRight")
        self.assertEqual(page.inner_text("#pos"), pos)
        self.assertEqual(page.inner_text("#meshpos"), "1")
        self.assertEqual(errors, [])
        page.close()

    def test_a_record_with_no_steps_says_so(self):
        page, errors, _ = self.page()
        page.evaluate("async u => { const f = await (" + FETCH + ")(u); const m = JSON.parse(f['manifest.json']);"
                      " m.tables.steps.rows = 0; m.tables.events.rows = 0; f['manifest.json'] = JSON.stringify(m);"
                      " window.DflowLoad(f, null); }", self.base + "/files/bare.dflow/")
        page.wait_for_timeout(500)
        self.assertTrue(page.is_visible("#meshview"))
        self.assertIn("no actions", page.inner_text("#meshkv"))
        self.assertEqual(errors, [])
        page.close()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if args:
        RUN = args[0]
    if len(args) > 1:
        V6 = args[1]
    unittest.main(argv=[sys.argv[0]] + [a for a in sys.argv[1:] if a.startswith("-")])
