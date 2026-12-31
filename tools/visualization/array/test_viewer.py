#!/usr/bin/env python3
"""
Tests for the PE-array view (#836 step 3; docs/plans/pe-array-dataflow-view.md §3.5): its data layer, array_data.js,
run under Node against a real aflow record, and the page's script syntax-checked.

Usage: python3 test_viewer.py <aflow bundle>   (kpu_run_aflow_run_dir's: a bias-row matmul, with init rows)

Every answer the view draws from is held to the record as tools/trace/aflow_check.py decodes it, independently:
  - the node's rows, PE frames, lane frames and edges, as many as the manifest counts;
  - each clock's PE registers and stream buffers, entry for entry (a clock with no frame: empty, with credit);
  - the schedule's phases, each the row's own clocks, and its narrowest slack, seamless writes and bubbles, the
    checker's --summary numbers;
  - each command's first and last product and first result, found here from the decoded frames and edges;
  - a node picked by block, a clock from picoseconds, stepping to the next clock with activity, a fault's clock and PE.

Node.js is needed (put it on PATH); without it the tests skip.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE = HERE / "array_data.js"
PAGE = HERE / "index.html"
sys.path.insert(0, str(HERE.parents[1] / "trace"))
import aflow_check as ac  # noqa: E402

BUNDLE = None


def node(source):
    """Run `source` under Node with `A` the module and `N` node 0 of BUNDLE read through it; its stdout as JSON."""
    exe = shutil.which("node")
    if not exe:
        raise unittest.SkipTest("Node.js not on PATH")
    prelude = """
const A = require(%s), fs = require('fs'), path = require('path');
const B = %s, m = A.manifest(JSON.parse(fs.readFileSync(path.join(B, 'manifest.json'), 'utf8')));
const e0 = m.nodes[0], rd = k => fs.readFileSync(path.join(B, e0.streams[k]));
const N = A.node(m, e0, { rows: rd('rows'), lanes: rd('lanes'), pes: rd('pes'), edges: rd('edges'),
                         words: e0.streams.words ? rd('words') : undefined,
                         fires: e0.streams.fires ? rd('fires') : undefined,
                         results: e0.streams.results ? rd('results') : undefined,
                         rwords: e0.streams.rwords ? rd('rwords') : undefined,
                         fifos: e0.streams.fifos ? rd('fifos') : undefined,
                         east: e0.streams.east ? rd('east') : undefined });
const out = x => process.stdout.write(JSON.stringify(x));
""" % (json.dumps(str(MODULE)), json.dumps(str(BUNDLE)))
    with tempfile.TemporaryDirectory(prefix="array-view-") as tmp:
        js = Path(tmp) / "t.js"
        js.write_text(prelude + source, encoding="utf-8")
        p = subprocess.run([exe, str(js)], capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(p.stderr)
    return json.loads(p.stdout)


class Record:
    """Node 0 of BUNDLE, as the checker decodes it."""
    loaded = None

    @classmethod
    def get(cls):
        if cls.loaded is None:
            rec = ac.load(BUNDLE)
            n = rec["nodes"][0]
            rows, pes, lanes, edges, bad = ac.decode(n)
            assert not bad, bad
            cls.loaded = {"manifest": rec["manifest"], "meta": n["meta"], "R": n["R"], "C": n["C"], "rows": rows,
                          "pes": pes, "lanes": lanes, "edges": edges, "words": ac.decode_words(n),
                          "fires": ac._fires(n["raw"]["fires"], []) if n["L"].fires else [],
                          "results": ac._results(n["raw"]["results"], []) if n["L"].receiver else [],
                          "fifos": ac._fifos(n["raw"]["fifos"], n["C"], []) if n["L"].receiver else [],
                          "east": ac._east(n["raw"]["east"], []) if n["L"].east else []}
        return cls.loaded


class ArrayDataTest(unittest.TestCase):
    def setUp(self):
        self.r = Record.get()

    def test_the_fires_are_the_records(self):   # version 3 (#879): each command's fire and its gates, as the checker reads them
        if self.r["manifest"]["version"] < 3:
            self.skipTest("a record before version 3 carries no fires")
        got = node("out(N.fires.map(f => [f.command, f.fired, f.binding, A.GATES.map(g => f[g]), f.bound]));")
        want = [[f["command"], f["fired"], f["binding"], [f[g] for g in ac.GATES],
                 [g for i, g in enumerate(ac.GATES) if f["binding"] >> i & 1]] for f in self.r["fires"]]
        self.assertTrue(want)
        self.assertEqual(got, want)

    # The receiving buffer (version 4, #891 step 6).
    def _receiver(self):
        if self.r["manifest"]["version"] < 4:
            self.skipTest("a record before version 4 carries no receiving buffer")
        if not any(r["written"] != ac.NEVER for r in self.r["results"]):   # #1001 step 4: a pass's rows leave east
            self.skipTest("no result row leaves by the north receiver (a pass's leave by the east one, its tests' own)")

    def test_the_receiver_holds_what_its_frames_hold(self):
        # Every clock of the record: each column's two phase FIFOs, as the view builds them from the words and rows,
        # hold as many words as the record's frame says (a clock with no frame, none).
        self._receiver()
        got = node("""let bad = [], held = 0, phases = new Set();
for (let t = N.from; t <= N.to; t++) {
  const r = A.receiver(N, t);
  for (let j = 0; j < N.C; j++) {
    const f = A.fifoFrame(N, t, j);
    for (let p = 0; p < 2; p++) {
      held += r.cols[j][p].length;
      if (r.cols[j][p].length) phases.add(p);
      if (r.cols[j][p].length !== f[p] && bad.length < 5) bad.push([t, j, p, r.cols[j][p].length, f[p]]);
      // One tile at a time per phase FIFO, its rows in order: the head is the oldest row.
      const ws = r.cols[j][p];
      for (let k = 1; k < ws.length; k++)
        if (!(ws[k].command > ws[k - 1].command || (ws[k].command === ws[k - 1].command && ws[k].row === ws[k - 1].row + 1)) && bad.length < 5)
          bad.push(['order', t, j, p]);
    }
  }
}
out({bad, held, phases: [...phases]});""")
        self.assertEqual(got["bad"], [])
        self.assertGreater(got["held"], 0, "the fixture's results pass through the receiving buffer")

    def test_the_rows_written_are_the_records(self):
        self._receiver()
        got = node("const s = A.arraySchedule(N); out(s.tiles.filter(t => t.written).map(t => [t.command, t.written]));")
        want = {}
        for r in self.r["results"]:
            if r["written"] == ac.NEVER:
                continue
            w = want.setdefault(r["command"], {"first": r["written"], "last": r["written"], "rows": 0, "waited": 0, "wait": 0})
            w["first"], w["last"] = min(w["first"], r["written"]), max(w["last"], r["written"])
            w["rows"] += 1
            if r["written"] > r["whole"]:
                w["waited"] += 1
                w["wait"] = max(w["wait"], r["written"] - r["whole"])
        self.assertTrue(want)
        self.assertEqual({c: w for c, w in got}, want)

    def test_the_receivers_hover_names_its_tiles(self):
        self._receiver()
        got = node("""let t = N.from;
while (t <= N.to && !A.receiver(N, t).cols[0][0].length && !A.receiver(N, t).cols[0][1].length) t++;
const d = A.describeReceiver(N, t, 0), r = A.receiver(N, t);
out({t, d, head: (r.cols[0][0][0] || r.cols[0][1][0])});""")
        self.assertIn(f"column 0's receiving buffer at clock {got['t']}", got["d"]["title"])
        self.assertIn(f"command {got['head']['command']} rows {got['head']['row']}", " ".join(got["d"]["lines"]))

    def test_stepping_reaches_every_row_write(self):
        # Shift-stepping walks the activity clocks: every clock a row is written into the L2 is one, so the last rows,
        # written after the last result leaves the array, are reached (CodeRabbit on #891 step 6).
        self._receiver()
        got = node("const a = new Set(A.activity(N)); out(N.receiver.results.filter(r => r.written !== A.NEVER && !a.has(r.written)).length);")
        self.assertEqual(got, 0)

    def test_a_record_before_version_4_has_no_receiver(self):
        got = node("const m3 = Object.assign({}, m, {version: 3}); const N3 = A.node(m3, e0, { rows: rd('rows'), lanes: rd('lanes'),"
                   " pes: rd('pes'), edges: rd('edges') }); out({r: N3.receiver, x: A.receiver(N3, 0), d: A.describeReceiver(N3, 0, 0)});")
        self.assertEqual(got, {"r": None, "x": None, "d": None})

    def test_the_array_schedule_says_what_the_checker_says(self):   # #879: the waits, the tiles, the products
        if self.r["manifest"]["version"] < 3:
            self.skipTest("a record before version 3 carries no fires")
        got = node("const s = A.arraySchedule(N); out({waits: s.waits, tiles: s.tiles,"
                   " useful: s.rows.reduce((x, r) => x + r.useful.reduce((a, v) => a + v, 0), 0),"
                   " padded: s.rows.reduce((x, r) => x + r.padded.reduce((a, v) => a + v, 0), 0)});")
        rep = ac.check(ac.load(BUNDLE))
        self.assertEqual(rep.violations, [])
        w = rep.summary[0]["waits"]
        self.assertEqual((got["waits"]["commands"], got["waits"]["clocks"]), (w["commands"], w["clocks"]))
        self.assertEqual(sum(n for n, _ in got["waits"]["by"].values()), w["commands"])
        fires = {f["command"]: f for f in self.r["fires"]}
        for t in got["tiles"]:
            f = fires[t["command"]]
            self.assertEqual(t["fired"], f["fired"])
            self.assertEqual(t["wait"], max(0, f["fired"] - max(f["order"], f["interval"])))
            ab = [x for x in self.r["rows"] if x["command"] == t["command"] and x["side"] in "AB" and x["written"] != ac.NEVER]
            self.assertEqual(t["start"], min(x["written"] for x in ab) + 2 if ab else None)
        # The products: every A entry is one, useful with its B, padded without (A5).
        a = [e for es in self.r["pes"].values() for e in es if e["loc"] == ac.LOC_A]
        self.assertEqual(got["useful"], sum(1 for e in a if not e["flags"] & ac.F_PADDED))
        self.assertEqual(got["padded"], sum(1 for e in a if e["flags"] & ac.F_PADDED))
        self.assertGreater(got["useful"], 0)

    def test_a_wait_names_its_gate_and_slot(self):
        if self.r["manifest"]["version"] < 3:
            self.skipTest("a record before version 3 carries no fires")
        got = node("out(A.arraySchedule(N).tiles.filter(t => t.wait > 0).map(t => [t.command, t.bound, t.cause, t.kind]));")
        self.assertTrue(got, "the fixture's commands wait on their tiles")
        cmds = {c["id"]: c for c in self.r["meta"]["commands"]}
        for cid, bound, cause, kind in got:
            for g in bound:
                if g in ("a", "b", "init", "halo") and not (g == "a" and cmds[cid].get("pass")):   # a pass: its lanes
                    self.assertIn(f"(slot {cmds[cid]['operands'][g]['slot']})", cause)
            self.assertNotIn("(slot", kind)   # the totals group by the kind of gate, not by its slot
            for gate in kind.split(" and "):   # each gate's words in the cause, its slot after it (two may bind)
                self.assertIn(gate, cause)

    def test_a_pass_waits_on_its_lanes_not_a_tile(self):   # #1001: a pass reads no tile; its a gate is its lanes held
        passes = [c["id"] for c in self.r["meta"]["commands"] if c.get("pass")]
        if not passes:
            self.skipTest("the fixture has no pass (M6's and M7's do)")
        got = node("out(A.arraySchedule(N).tiles.map(t => [t.command, t.bound, t.cause]));")
        waited = [(cid, cause) for cid, bound, cause in got if cid in passes and "a" in bound]
        self.assertTrue(waited, "the pass waits on its lanes: their streams land after the interval")
        for cid, cause in waited:
            self.assertIn("its lanes' rows held", cause)
            self.assertNotIn("A's tile in L2", cause)

    def test_the_east_receiver_holds_what_the_east_edge_brought(self):   # #1001 step 3b
        if not self.r["east"]:
            self.skipTest("the fixture has no east receiver rows (M6's and M7's pass do)")
        out = sorted((e["clock"], e["index"], e["command"]) for e in self.r["edges"] if e["edge"] == ac.EAST_OUT)
        for r in self.r["east"]:
            arrive = [t + 1 for t, i, c in out if (i, c) == (r["lane"], r["command"])]
            clocks = sorted({r["first_in"], r["whole"], r["written"] - 1, r["written"]} - {ac.NEVER})
            got = node("out(%s.map(t => [t, A.east(N, t).rows[%d].filter(x => x.command === %d).map(x => [x.row, x.held, x.whole])]));"
                       % (json.dumps(clocks), r["lane"], r["command"]))
            for t, held in got:
                want = [] if r["written"] != ac.NEVER and t >= r["written"] else \
                    [[r["row"], sum(1 for a in arrive if a <= t), r["whole"] != ac.NEVER and r["whole"] <= t]]
                self.assertEqual(held, want, f"clock {t}, receiver row {r['lane']}")
            self.assertEqual(len(arrive), r["elements"], "each element left the east edge once")
            if r["written"] != ac.NEVER:
                w = node("out(A.east(N, %d).written.map(x => [x.lane, x.command]));" % r["written"])
                self.assertIn([r["lane"], r["command"]], w)

    def test_a_window_that_starts_inside_an_east_row_counts_the_elements_before_it(self):   # CodeRabbit's local review
        if not self.r["east"]:                                                                # of #1001 step 3b
            self.skipTest("the fixture has no east receiver rows")
        r = max(self.r["east"], key=lambda x: x["whole"] - x["first_in"])
        if r["whole"] - r["first_in"] < 3:
            self.skipTest("no east row filled over 3 clocks or more")
        # The window opens at w: in by then, the 3 elements that came in at first_in .. w, each the clock after it left
        # (so before w, unrecorded); t, the clock before it is whole.
        w, t = r["first_in"] + 2, r["whole"] - 1
        # The record as a window from w has it: the east edges before w unrecorded, the rows whole.
        got = node("""
N.from = %d;
for (const [key, a] of N.east.arrivals) N.east.arrivals.set(key, a.filter(x => x.at - 1 >= N.from));
const pick = t => A.east(N, t).rows[%d].filter(x => x.command === %d).map(x => [x.held, x.whole, x.unseen]);
out([pick(%d), pick(%d), A.describeEast(N, %d, %d).lines[0]]);""" % (w, r["lane"], r["command"], w, t, t, r["lane"]))
        self.assertEqual(got[0], [[3, False, False]], "the window's first clock: the 3 elements that left before it")
        self.assertEqual(got[1], [[r["elements"] - 1, False, False]], "a clock before it is whole: all but its last")
        self.assertIn(f"{r['elements'] - 1} of {r['elements']} elements", got[2])
        # A window past the row's last edge, with the row not yet whole, held a number the record does not give.
        u = node("""
N.from = %d;
for (const [key, a] of N.east.arrivals) N.east.arrivals.set(key, a.filter(x => x.at - 1 >= N.from));
const x = A.east(N, %d).rows[%d].filter(x => x.command === %d)[0];
out([x.unseen, A.describeEast(N, %d, %d).lines[0]]);""" % (r["whole"], r["whole"] - 1, r["lane"], r["command"],
                                                          r["whole"] - 1, r["lane"]))
        self.assertEqual(u[0], True)
        self.assertIn("before the recording's window, not recorded", u[1])
        # The footer names it, not a count of none (CodeRabbit on #1006).
        f = node("""
N.from = %d;
for (const [key, a] of N.east.arrivals) N.east.arrivals.set(key, a.filter(x => x.at - 1 >= N.from));
out(A.eastHeld(A.east(N, %d)));""" % (r["whole"], r["whole"] - 1))
        self.assertRegex(f, r"^\d+ held \(and \d+ rows? whose count the window did not record\)$")

    def test_stepping_stops_at_each_east_arrival_and_write(self):   # CodeRabbit on #1006
        if not self.r["east"]:
            self.skipTest("the fixture has no east receiver rows")
        want = sorted({e["clock"] + 1 for e in self.r["edges"] if e["edge"] == ac.EAST_OUT} |
                      {r["written"] for r in self.r["east"] if r["written"] != ac.NEVER})
        got = node("const a = new Set(A.activity(N)); out(%s.filter(t => t >= N.from && t <= N.to && !a.has(t)));"
                   % json.dumps(want))
        self.assertEqual(got, [], "east clocks Shift-stepping skips")
        # The east receiver's alone: every other source cleared, its clocks are still the activity's (CodeRabbit's
        # nitpick on #1006: on M6 and M7 they are other sources' clocks too).
        alone = node("N.pesClocks = []; N.laneClocks = []; N.edgesAt = new Map(); N.receiver = null;"
                     " out(A.activity(N));")
        lo, hi = node("out([N.from, N.to]);")   # read once (CodeRabbit's nitpick on #1010)
        self.assertEqual(alone, [c for c in want if lo <= c <= hi])

    def test_the_east_receivers_hover_names_its_pass_row(self):
        if not self.r["east"]:
            self.skipTest("the fixture has no east receiver rows")
        r = self.r["east"][0]   # the clock before it is whole: a row written the clock it is whole has left by its end
        t = r["whole"] - 1
        d = node("out(A.describeEast(N, %d, %d));" % (t, r["lane"]))
        self.assertEqual(d["title"], f"row {r['lane']}'s east receiver at clock {t}")
        self.assertIn(f"command {r['command']}'s tile row {r['row']}: {r['elements'] - 1} of {r['elements']} elements, "
                      f"for slot {r['slot']}", d["lines"][0])
        w = node("out(A.describeEast(N, %d, %d));" % (r["written"], r["lane"]))
        self.assertTrue(any(x.startswith("written into the L2 this clock: ") for x in w["lines"]), w)
        self.assertIsNone(node("out(A.describeEast(N, 0, -1));"))
        if self.r["manifest"]["version"] < 8:
            self.assertIsNone(node("out(A.east(N, 0));"))

    def test_a_long_window_costs_its_active_clocks_only(self):   # CodeRabbit on #879's view: no per-clock arrays
        got = node("const a = A.arraySchedule(N); N.to = N.from + 4e9; const b = A.arraySchedule(N);"
                   " out([a.rows.map(r => r.at.length), b.rows.map(r => r.at.length), b.rows.every(r => r.at.length <= N.pesClocks.length)]);")
        self.assertEqual(got[0], got[1])
        self.assertTrue(got[2])

    def test_a_merge_at_its_own_pace_names_its_staged_partial(self):   # CodeRabbit on #879's view: the merge flag kept
        got = node("const c = N.commands.find(c => c && c.result_tile); if (!c) { out(null); } else {"
                   " const t = { command: c.id, step: null, fired: 9, pace: 9, wait: 0, bound: ['slot'], merge: true, start: null, end: null };"
                   " out([A.describeTile(N, t).lines[1], A.describeTile(N, Object.assign({}, t, { merge: false })).lines[1]]); }")
        if got is None:
            self.skipTest("the fixture's commands have no result tile")
        self.assertIn("its partial staged in L2", got[0])
        self.assertIn("its result slot's credit", got[1])

    def test_a_record_without_fires_still_draws_its_rows(self):   # a version-2 record: no tiles, the products still
        got = node("N.fires = []; const s = A.arraySchedule(N); out([s.tiles.length, s.waits.clocks, s.rows.length > 0]);")
        self.assertEqual(got, [0, 0, True])

    def test_the_values_are_the_records(self):   # version 2: each location's and edge's word, each row's words
        if self.r["manifest"]["version"] < 2:
            self.skipTest("a version-1 record carries no values")
        t = max(self.r["pes"], key=lambda c: len(self.r["pes"][c]))   # the fullest clock
        got = node("const rows = N.rows.filter(r => r.words_at !== A.NEVER);"
                   " out({values: N.values, pes: A.pes(N, %d).map(e => [e.row, e.col, e.loc, e.value]),"
                   " edges: N.edges.map(e => e.value), words: rows.map(r => [r.index, A.rowWords(N, r)]),"
                   " vector: N.rows.filter(r => r.side === 'V').map(r => A.rowWords(N, r).length)});" % t)
        self.assertEqual(got["values"], self.r["meta"]["values"])
        self.assertEqual(got["pes"], [[e["row"], e["col"], e["loc"], e["value"]] for e in self.r["pes"][t]])
        self.assertEqual(got["edges"], [e["value"] for e in self.r["edges"]])
        w = self.r["words"]
        self.assertTrue(got["words"])
        for index, words in got["words"]:
            row = self.r["rows"][index]
            self.assertEqual(words, list(w[row["words_at"]:row["words_at"] + row["elements"]]))
        self.assertTrue(all(n == 0 for n in got["vector"]))

    # The value view (#836): the values as the record's number systems read them.
    def test_a_value_reads_in_its_number_system(self):
        got = node("""
const f = x => { const d = new DataView(new ArrayBuffer(4)); d.setFloat32(0, x); return d.getUint32(0); };
out([A.formatValue(0xFF, 'int8'), A.formatValue(0x7F, 'int8'), A.formatValue(0xFFFFFFFE, 'int32'),
     A.formatValue(f(0.1), 'fp32'), A.formatValue(f(-2.75), 'fp32'), A.formatValue(0x80000000, 'fp32'),
     A.formatValue(0x7FC00000, 'fp32'), A.formatValue(0xFF800000, 'fp32'), A.formatValue(f(1 / 3), 'fp32'),
     A.formatValue(5, 'posit8'), A.formatValue(null, 'int8')]);
""")
        self.assertEqual(got, ["-1", "127", "-2", "0.1", "-2.75", "-0", "NaN", "-inf", "0.33333334", "0x00000005", None])

    def _values(self):
        if self.r["manifest"]["version"] < 2:
            self.skipTest("a version-1 record carries no values")

    def test_an_entry_found_in_its_frame_is_the_records(self):
        self._values()
        t = max(self.r["pes"], key=lambda c: len(self.r["pes"][c]))
        want = self.r["pes"][t][:: max(1, len(self.r["pes"][t]) // 30)]
        got = node("out(%s.map(([i, j, l]) => A.entryAt(N, %d, i, j, l)));"
                   % (json.dumps([[e["row"], e["col"], e["loc"]] for e in want]), t))
        self.assertEqual(got, want)
        self.assertIsNone(node("out(A.entryAt(N, %d, 65535, 0, 0));" % t))

    def test_the_partial_sums_are_the_accumulators_back_to_the_reductions_first_product(self):
        self._values()
        acc = [(t, e) for t in sorted(self.r["pes"]) for e in self.r["pes"][t]
               if e["loc"] == 4 and e["flags"] & 2]   # a reduction's last product
        if not acc:
            self.skipTest("no reduction in the record: a pass makes no product (#1001 step 4)")
        t, e = acc[len(acc) // 2]
        got = node("out(A.partialSums(N, %d, %d, %d));" % (e["row"], e["col"], t))
        products = [(c, x) for c in sorted(self.r["pes"]) if c <= t for x in self.r["pes"][c]
                    if (x["row"], x["col"], x["loc"]) == (e["row"], e["col"], 4) and (x["flags"] >> 5) & 3 < 2]
        first = max(i for i, (c, x) in enumerate(products) if x["flags"] & 1)
        want = [{"clock": c, "command": x["command"], "k": x["k"], "value": x["value"], "first": bool(x["flags"] & 1)}
                for c, x in products[first:]][-64:]
        self.assertEqual(got, want)
        self.assertEqual(got[-1]["value"], e["value"])
        self.assertTrue(got[0]["first"])   # the whole reduction: it starts at its first product
        # A shorter limit keeps the latest products, and says it does not reach the first (CodeRabbit's local review).
        short = node("out(A.partialSums(N, %d, %d, %d, 2));" % (e["row"], e["col"], t))
        self.assertEqual(short, want[-2:])
        if len(want) > 2:
            self.assertFalse(short[0]["first"])

    def test_a_buffers_values_are_the_elements_it_streams_next(self):
        self._values()
        R = self.r["R"]
        west = {(e["clock"], e["index"], e["command"], e["k_or_row"]): e["value"] for e in self.r["edges"] if e["edge"] == 0}
        t, m, l = next((t, m, l) for t in sorted(self.r["lanes"]) for m, l in enumerate(self.r["lanes"][t][:R])
                       if l["left"] > 1)
        got = node("out(A.laneValues(N, %d, %d));" % (t, m))
        self.assertEqual(len(got), l["left"])
        n = next(r["elements"] for r in self.r["rows"] if r["side"] == "A" and r["lane"] == m and r["command"] == l["command"])
        # Element n - left + c enters the west edge after t: a row streams the clock after it is written, a held stream
        # row the clock after its pass fires, under the pass's command (A6; #1001 step 4). So each is the first entry
        # of its lane and element after t, not one at a clock.
        later = {}
        for (ct, i, _, k), v in sorted(west.items()):
            if ct > t:
                later.setdefault((i, k), v)
        for c, v in enumerate(got):
            self.assertEqual(v, later[(m, n - l["left"] + c)])
        self.assertEqual(node("out(A.laneValues(N, %d, 0));" % (min(self.r["pes"]) - 10**6)), [])

    def test_a_hover_gives_a_locations_value(self):
        self._values()
        t = max(self.r["pes"], key=lambda c: len(self.r["pes"][c]))
        got = node("out(A.pes(N, %d).map(e => A.describeEntry(e, N)));" % t)
        self.assertTrue(all(" = " in d for d in got), got[:3])
        self.assertTrue(all(" = " not in d for d in node("out(A.pes(N, %d).map(e => A.describeEntry(e)));" % t)))

    def test_the_node_reads_every_record_the_manifest_counts(self):
        got = node("out({rows: N.rows.length, pes: N.pesClocks.length, lanes: N.laneClocks.length, edges: N.edges.length,"
                   " R: N.R, C: N.C, D: N.D, block: N.block});")
        counts = self.r["meta"]["counts"]
        self.assertEqual((got["rows"], got["pes"], got["lanes"], got["edges"]),
                         (counts["rows"], counts["pes_frames"], counts["lanes_frames"], counts["edges"]))
        self.assertEqual((got["R"], got["C"], got["D"], got["block"]),
                         (self.r["R"], self.r["C"], self.r["meta"]["read_delay"], self.r["meta"]["block"]))

    def test_each_clocks_registers_are_the_records(self):
        clocks = sorted(self.r["pes"])
        sample = clocks[:: max(1, len(clocks) // 40)] + [clocks[-1], clocks[0] - 1]
        got = node("out(%s.map(t => A.pes(N, t)));" % json.dumps(sample))
        values = self.r["manifest"]["version"] >= 2   # a version-1 entry has no value: the view says null
        for t, entries in zip(sample, got):
            want = self.r["pes"].get(t, []) if values else [dict(e, value=None) for e in self.r["pes"].get(t, [])]
            self.assertEqual(entries, want, t)

    def test_the_grid_puts_each_entry_in_its_pe_and_slot(self):
        t = max(self.r["pes"], key=lambda t: len(self.r["pes"][t]))
        got = node("const g = A.grid(N, %d); out(g.map((c, i) => c ? [i, Object.keys(c).sort()] : null).filter(Boolean));" % t)
        want = {}
        for e in self.r["pes"][t]:
            want.setdefault(e["row"] * self.r["C"] + e["col"], []).append(ac_loc_name(e["loc"]))
        self.assertEqual({i: names for i, names in got}, {i: sorted(v) for i, v in want.items()})

    def test_each_clocks_stream_buffers_are_the_records(self):
        clocks = sorted(self.r["lanes"])
        # A clock with no frame: a gap between frames, or else the clock before the first (a record whose lanes are
        # busy on every clock from their first to their last, as the guide's one-tile run's are, has no gap).
        absent = next((t for t in range(clocks[0], clocks[-1]) if t not in self.r["lanes"]),
                      clocks[0] - 1 if clocks[0] > 0 else clocks[-1] + 1)
        sample = clocks[:: max(1, len(clocks) // 30)] + [absent]
        got = node("out(%s.map(t => A.lanes(N, t)));" % json.dumps(sample))
        for t, frame in zip(sample, got):
            if t == absent:
                self.assertTrue(all(l == {"left": 0, "command": 0, "credit": 1, "loaded": 0, "streamed_k": None}
                                    for l in frame), t)
                continue
            want = [dict(l, streamed_k=None if l["streamed_k"] == 0xFFFF else l["streamed_k"]) for l in self.r["lanes"][t]]
            self.assertEqual(frame, want, t)

    def test_each_rows_phases_are_its_own_clocks(self):
        got = node("out(N.rows.map(r => A.phases(r)));")
        N = ac.NEVER
        for w, ph in zip(self.r["rows"], got):
            p = {name: (t0, t1) for name, t0, t1 in ph}
            if w["returned"] != N and w["returned"] > w["issued"]:
                self.assertEqual(p["read"], (w["issued"], w["returned"]), w["index"])
            if w["written"] != N:
                self.assertEqual(p["write"], (w["written"], w["written"] + 1), w["index"])
                if w["written"] > w["returned"] != N:
                    self.assertEqual(p["wait"], (w["returned"], w["written"]), w["index"])
            if w["side"] in "AB" and w["first_out"] != N:
                self.assertEqual(p["stream"], (w["first_out"], w["last_out"] + 1), w["index"])
            if w["side"] == "I":
                self.assertNotIn("stream", p, w["index"])   # an init row leaves at its write

    def test_the_schedule_says_what_the_checker_says(self):
        got = node("const s = A.schedule(N); out({narrowest: s.narrowest, keys: s.lanes.map(l => l.key),"
                   " seamless: s.lanes.reduce((x, l) => x + l.seamless, 0), bubbles: s.lanes.reduce((x, l) => x + l.bubbles, 0),"
                   " clocks: s.lanes.reduce((x, l) => x + l.bubbleClocks, 0)});")
        rep = ac.check(ac.load(BUNDLE))
        self.assertEqual(rep.violations, [])
        summary = rep.summary[0]
        self.assertEqual(got["narrowest"]["slack"], summary["narrowest_slack"])
        self.assertEqual((got["seamless"], got["bubbles"], got["clocks"]),
                         (summary["seamless"], summary["bubbles"], summary["bubble_clocks"]))
        R, C = self.r["R"], self.r["C"]
        self.assertEqual(got["keys"][: R + C], [f"A{i}" for i in range(R)] + [f"B{j}" for j in range(C)])
        self.assertEqual("init" in got["keys"], any(w["side"] == "I" for w in self.r["rows"]))

    def test_the_jumps_are_each_commands_first_and_last(self):
        got = {j["command"]: j for j in node("out(A.jumps(N));")}
        want = {}
        for t, entries in self.r["pes"].items():
            at = {}
            for e in entries:
                at.setdefault((e["row"], e["col"]), {})[e["loc"]] = e
            for c in at.values():
                a, b = c.get(ac.LOC_A), c.get(ac.LOC_B)
                if a and b and a["command"] == b["command"]:
                    w = want.setdefault(a["command"], {"fp": t, "lp": t, "fr": None})
                    w["fp"], w["lp"] = min(w["fp"], t), max(w["lp"], t)
        for e in self.r["edges"]:
            if e["edge"] == ac.NORTH_OUT:
                w = want.setdefault(e["command"], {"fp": None, "lp": None, "fr": e["clock"]})
                w["fr"] = e["clock"] if w["fr"] is None else min(w["fr"], e["clock"])
        self.assertEqual(set(got), set(want))
        for c, w in want.items():
            self.assertEqual((got[c]["firstProduct"], got[c]["lastProduct"], got[c]["firstResult"]),
                             (w["fp"], w["lp"], w["fr"]), c)

    def test_a_node_by_block_and_a_clock_from_picoseconds(self):
        block = self.r["meta"]["block"]
        period = self.r["manifest"]["clock"]["period_ps"]
        got = node("out({byBlock: A.nodeFor(m, %s, null).node, byId: A.nodeFor(m, null, '0').node,"
                   " none: A.nodeFor(m, 'no/such/block', null), t: A.clockOf(N, %d), lo: A.clockOf(N, -5),"
                   " hi: A.clockOf(N, 1e18), from: N.from, to: N.to});" % (json.dumps(block), int(period * 100 + period / 2)))
        self.assertEqual((got["byBlock"], got["byId"]), (0, 0))
        self.assertIsNone(got["none"])   # a block not recorded is not replaced by node 0
        self.assertEqual(got["t"], 100)
        self.assertEqual((got["lo"], got["hi"]), (got["from"], got["to"]))
        self.assertEqual(got["to"], self.r["manifest"]["end"])

    def test_stepping_goes_to_the_next_clock_with_activity(self):
        active = sorted(set(self.r["pes"]) | set(self.r["lanes"]) | {e["clock"] for e in self.r["edges"]}
                        # the receiving buffer's (version 4): its frames, and its rows' writes
                        | {t for t, _ in self.r["fifos"]} | {r["written"] for r in self.r["results"] if r["written"] != ac.NEVER}
                        # the east receiver's (version 8): each element's arrival and each row's write (#1006)
                        | {e["clock"] + 1 for e in self.r["edges"] if e["edge"] == ac.EAST_OUT}
                        | {r["written"] for r in self.r["east"] if r["written"] != ac.NEVER})
        lo, hi = node("out([N.from, N.to]);")
        active = [c for c in active if lo <= c <= hi] if self.r["east"] else active
        # The record's own activity clocks, and stepping over a list with idle stretches (this record has none: its
        # accumulators hold from the first product on).
        got = node("const c = A.activity(N), s = [3, 4, 9, 20];"
                   " out({n: c.length, first: c[0], last: c[c.length - 1],"
                   " steps: [A.nextActive(s, 5, 1), A.nextActive(s, 5, -1), A.nextActive(s, 9, -1), A.nextActive(s, 9, 1),"
                   " A.nextActive(s, 20, 1), A.nextActive(s, 3, -1), A.nextActive(s, 0, 1)]});")
        self.assertEqual((got["n"], got["first"], got["last"]), (len(active), active[0], active[-1]))
        self.assertEqual(got["steps"], [9, 4, 4, 20, None, None, 3])

    def test_a_fault_names_its_clock_and_pe(self):
        got = node("N.failure = 'cycle::PEArray ' + (N.array || 'node0.array') + ' at cycle 1234: a north collision at PE(3,7): ...';"
                   " const f = A.fault(N); N.failure = null; out({f, none: A.fault(N)});")
        self.assertEqual((got["f"]["clock"], got["f"]["pe"]), (1234, [3, 7]))
        self.assertIsNone(got["none"])

    def test_a_manifest_it_cannot_read_is_refused(self):
        got = node("const r = []; for (const bad of [{format: 'kpu-mflow'}, {format: 'kpu-aflow', version: 9, nodes: [{rows: 4, cols: 4, read_delay: 1, streams: {}}]},"
                   " {format: 'kpu-aflow', version: 1, nodes: []}, {format: 'kpu-aflow', version: 1, nodes: [{rows: 'x'}]}])"
                   " { try { A.manifest(bad); r.push('read'); } catch (e) { r.push('refused'); } } out(r);")
        self.assertEqual(got, ["refused"] * 4)


def ac_loc_name(loc):
    return ["A", "B", "C-in", "init", "acc", "north"][loc]


class PageTest(unittest.TestCase):
    def test_the_opening_clock_is_a_clock_of_the_run(self):
        # A ?t= that is not a finite number falls through to the default; any clock is clamped into the run, so the
        # schedule's window never starts at NaN or Infinity (CodeRabbit on #836 PR 3).
        got = node("""
const J = A.jumps(N), d = A.openClock(N, null, null, null, J);
out({ d, from: N.from, to: N.to, abc: A.openClock(N, 'abc', null, null, J), inf: A.openClock(N, 'Infinity', null, null, J),
      big: A.openClock(N, '1e300', null, null, J), neg: A.openClock(N, '-5', null, null, J),
      t: A.openClock(N, '140', null, null, J), ps: A.openClock(N, null, String(150 * N.period_ps), null, J),
      fault: A.openClock(N, null, null, { clock: 77 }, J), nanps: A.openClock(N, null, 'x', null, J) });
""")
        self.assertEqual(got["abc"], got["d"])
        self.assertEqual(got["inf"], got["d"])
        self.assertEqual(got["big"], got["to"])
        self.assertEqual(got["neg"], got["from"])
        self.assertEqual((got["t"], got["ps"], got["fault"]), (140, 150, 77))
        self.assertEqual(got["nanps"], got["from"])

    def test_the_buffer_depth_reads_a_large_record(self):
        # The longest A or B row, by a loop: a spread of 200000 rows into Math.max throws RangeError in V8.
        got = node("""
const rows = []; for (let i = 0; i < 200000; i++) rows.push({ side: i % 3 ? 'A' : 'I', elements: i % 97 });
const longest = s => Math.max(1, ...N.rows.filter(r => s ? r.side === s : r.side === 'A' || r.side === 'B').map(r => r.elements));
out({ big: A.bufferDepth({ rows }), real: A.bufferDepth(N), none: A.bufferDepth({ rows: [] }),
      depths: N.laneDepth, a: A.bufferDepth(N, 'A'), b: A.bufferDepth(N, 'B'), R: N.R, C: N.C,
      rows: longest(null), rows_a: longest('A'), rows_b: longest('B'),
      old: (O => [A.bufferDepth(O, 'A'), A.bufferDepth(O, 'B'), A.bufferDepth(O)])(Object.assign({}, N, { laneDepth: null })) });
""")
        self.assertEqual(got["big"], 96)
        self.assertEqual(got["none"], 1)
        if got["depths"] is not None:   # version 5: the record's depths, the array's sides; no row deeper
            self.assertEqual((got["a"], got["b"]), (got["R"], got["C"]))
            self.assertEqual(got["real"], max(got["a"], got["b"]))
            self.assertLessEqual(got["rows"], got["real"])
        else:   # before version 5 (CodeRabbit on #907): no depths, so each side's longest row
            self.assertEqual((got["a"], got["b"], got["real"]), (got["rows_a"], got["rows_b"], got["rows"]))
        # A record without depths (versions 1 to 4), whatever the fixture's: each side's longest row.
        self.assertEqual(got["old"], [got["rows_a"], got["rows_b"], got["rows"]])

    # CodeRabbit on #845: each fails on the view before its fix.
    def test_an_unusable_t_falls_through_to_ps(self):
        got = node("const J = A.jumps(N); out(A.openClock(N, 'abc', String(150 * N.period_ps), null, J));")
        self.assertEqual(got, 150)

    def test_an_accumulators_class_is_the_recorded_name(self):
        got = node("out(A.ALU_CLASSES);")
        self.assertEqual(got, ["useful", "padded", "draining", "waiting"])   # aflow-format.md, bits 5-6

    def test_a_phase_the_recording_stopped_inside_stays_open(self):
        got = node("""const V = A.NEVER;
out({ wait: A.phases({ side: 'A', issued: 10, returned: 30, written: V, first_out: V, last_out: V }),
      stream: A.phases({ side: 'A', issued: 10, returned: 30, written: 42, first_out: 43, last_out: V }) });""")
        self.assertIn(["wait", 30, None], got["wait"])
        self.assertIn(["stream", 43, None], got["stream"])

    def test_the_hover_covers_what_is_drawn(self):
        # #846: an unfinished stream is drawn to the record's end, so its hover runs there too; a finished one stops
        # at its last element, an init row at its write, a read not back at the end.
        got = node("""const V = A.NEVER, e = r => A.extent(N, r);
out({ open: e({ side: 'A', issued: 10, returned: 30, written: 42, first_out: 43, last_out: V }),
      done: e({ side: 'A', issued: 10, returned: 30, written: 42, first_out: 43, last_out: 58 }),
      init: e({ side: 'I', issued: 10, returned: 30, written: 42, first_out: 42, last_out: 42 }),
      read: e({ side: 'B', issued: 10, returned: V, written: V, first_out: V, last_out: V }),
      none: e({ side: 'B', issued: V, returned: V, written: V, first_out: V, last_out: V }), to: N.to });""")
        self.assertEqual(got["open"], [10, got["to"] + 1])
        self.assertEqual(got["done"], [10, 59])
        self.assertEqual(got["init"], [10, 43])
        self.assertEqual(got["read"], [10, got["to"] + 1])
        self.assertIsNone(got["none"])

    def test_the_page_hovers_a_rows_extent(self):
        page = PAGE.read_text(encoding="utf-8")
        self.assertIn("AD.extent(N, r)", page)
        # Overlapping hits on one lane (the next row's read under a stream): the row drawn last, on top, answers.
        self.assertIn("S.hits.findLast(", page)
        self.assertNotIn("S.hits.find(", page)

    def test_not_recorded_leaves_no_node_chosen(self):
        # #846: the select must not show a node it has not loaded, or choosing that node fires no onchange.
        page = PAGE.read_text(encoding="utf-8")
        branch = page[page.index("if (!pick)"):]
        branch = branch[:branch.index("return;")]
        self.assertIn('$("node").value = ""', branch)

    def test_a_node_not_recorded_is_not_replaced_by_another(self):
        got = node("""out({ block: A.nodeFor(m, 'dmm/cf[9]/array', null), id: A.nodeFor(m, null, '9'),
      none: A.nodeFor(m, null, null).node, mine: A.nodeFor(m, m.nodes[0].block, null).node });""")
        self.assertIsNone(got["block"])
        self.assertIsNone(got["id"])
        self.assertEqual((got["none"], got["mine"]), (0, 0))

    def test_a_fault_outlines_its_pe_on_its_own_node_only(self):
        got = node("""const f = 'cycle::PEArray n3.array at cycle 77: PE(3,7) starts before its init has reached it';
const mk = arr => Object.assign({}, N, { array: arr, failure: f });
out({ other: A.fault(mk('n0.array')), own: A.fault(mk('n3.array')), legacy: A.fault(mk(null)) });""")
        self.assertIsNone(got["other"]["pe"])
        self.assertEqual(got["other"]["clock"], 77)   # the run's failure, still said on every node
        self.assertEqual(got["own"]["pe"], [3, 7])
        self.assertEqual(got["legacy"]["pe"], [3, 7])   # a record without the array's name keeps the old reading

    # #836's STREAM link: each command names its program step, and the view links back to the domain-flow debugger.
    def test_each_command_names_its_step(self):
        cmds = Record.get()["meta"]["commands"]
        got = node("out({steps: N.commands.map(c => A.commandStep(N, c.id)), none: A.commandStep(N, 65535),"
                   " title: A.describeRow(N, N.rows[0]).title, cmd0: N.rows[0].command});")
        self.assertEqual(got["steps"], [c["step"] for c in cmds])
        self.assertTrue(all(isinstance(x, int) for x in got["steps"]), "the fixture's commands name their steps")
        self.assertIsNone(got["none"])
        step = next(c["step"] for c in cmds if c["id"] == got["cmd0"])
        self.assertIn("command %d (step %d)" % (got["cmd0"], step), got["title"])

    def test_a_record_without_steps_names_none(self):
        got = node("N.commands = N.commands.map(c => { const d = Object.assign({}, c); delete d.step; return d; });"
                   " N.commands[0] && (N.commands[0].step = null);"
                   " out({s: A.commandStep(N, 0), title: A.describeRow(N, N.rows[0]).title});")
        self.assertIsNone(got["s"])
        self.assertNotIn("step", got["title"])

    def test_the_command_parameter_is_a_command_id_or_nothing(self):
        got = node("out(['3', '0', '', null, '-1', '1.5', 'x', '99999999999999999999'].map(A.commandParam));")
        self.assertEqual(got, [3, 0, None, None, None, None, None, None])

    def test_the_link_back_is_the_runs_dflow_at_the_step(self):
        got = node("out([A.dflowHref('/files/2026-12-10-a/aflow/', 41), A.dflowHref('/files/runs/x/aflow', 0),"
                   " A.dflowHref('/files/r/aflow/', null), A.dflowHref('/elsewhere/aflow/', 3),"
                   " A.dflowHref('/files/a&b/aflow/', 2)]);")
        self.assertEqual(got[0], "/view/domainflow/index.html?bundle=/files/2026-12-10-a/dflow/#step=41")
        self.assertEqual(got[1], "/view/domainflow/index.html?bundle=/files/runs/x/dflow/#step=0")
        self.assertEqual(got[2:4], [None, None])   # no step, or a bundle that is not a run's: no link
        self.assertEqual(got[4], "/view/domainflow/index.html?bundle=/files/a%26b/dflow/#step=2")   # a query-safe run

    def test_the_occupancy_link_is_the_runs_dflow_at_the_clock(self):   # #390 step 4b
        got = node("out([A.occupancyHref('/files/2026-12-10-a/aflow/', 41000), A.occupancyHref('/files/runs/x/aflow', 0),"
                   " A.occupancyHref('/files/r/aflow/', NaN), A.occupancyHref('/elsewhere/aflow/', 3),"
                   " A.occupancyHref('/files/a&b/aflow/', 2.6), A.occupancyHref(undefined, 5)]);")
        self.assertEqual(got[0], "/view/occupancy/index.html?bundle=/files/2026-12-10-a/dflow/&ps=41000")
        self.assertEqual(got[1], "/view/occupancy/index.html?bundle=/files/runs/x/dflow/&ps=0")
        self.assertEqual(got[2:4], [None, None])   # no clock, or a bundle that is not a run's: no link
        self.assertEqual(got[4], "/view/occupancy/index.html?bundle=/files/a%26b/dflow/&ps=3")   # a query-safe run
        self.assertIsNone(got[5])

    def test_the_marked_command_is_its_nodes_and_drawn_only_in_view(self):
        # CodeRabbit on #853: a selection names its node, and a marked row outside the view draws no outline.
        page = PAGE.read_text(encoding="utf-8")
        self.assertIn("S.cmdNode === S.N.node", page)
        self.assertIn("S.cmdNode = S.N.node", page)
        self.assertIn("ext[1] >= S.v0 && ext[0] <= S.v1", page)
        self.assertNotIn("r.command === S.cmd", page)   # drawn through marked(), never the bare id

    def test_the_page_drops_a_stale_node_load(self):
        page = (HERE / "index.html").read_text(encoding="utf-8")
        body = page[page.index("async function openNode"):]
        body = body[:body.index("\nfunction ")] if "\nfunction " in body else body
        self.assertIn("mine !== loading", body)

    def test_the_page_spreads_no_record_into_a_call(self):
        page = (HERE / "index.html").read_text(encoding="utf-8")
        self.assertNotRegex(page, r"Math\.(max|min)\([^)]*\.\.\.\s*N\.")

    def test_the_pages_script_parses(self):
        exe = shutil.which("node")
        if not exe:
            raise unittest.SkipTest("Node.js not on PATH")
        page = PAGE.read_text(encoding="utf-8")
        scripts = re.findall(r"<script>(.*?)</script>", page, re.S)
        self.assertEqual(len(scripts), 1)
        with tempfile.TemporaryDirectory(prefix="array-page-") as tmp:
            js = Path(tmp) / "page.js"
            js.write_text(scripts[0], encoding="utf-8")
            p = subprocess.run([exe, "--check", str(js)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('<script src="array_data.js"></script>', page)

    def test_record_text_reaches_the_page_escaped(self):
        # The record's strings (a block id, a failure) reach innerHTML only through esc(); everything else set as
        # HTML is the page's own markup or numbers.
        page = PAGE.read_text(encoding="utf-8")
        for m in re.finditer(r"innerHTML = (.*?);\n", page, re.S):
            expr = m.group(1)
            for raw in re.findall(r"\+ ([A-Za-z_][\w.]*(?:\([^)]*\))?) \+", expr):
                self.assertTrue(raw.startswith("esc(") or raw in {"t"}, (raw, expr[:120]))


class PlaybackTest(unittest.TestCase):
    """#1052: play at a chosen speed, from the first clock with activity to the last, skipping idle stretches."""

    def test_the_speeds_and_their_steps(self):
        got = node("""out({ speeds: A.SPEEDS, d: A.DEFAULT_SPEED, s: ['2000', 'x', '7', null, '1', 500].map(A.speedOf),
      up: [1, 8, 30, 120, 500, 2000].map(v => A.nextSpeed(v, 1)), down: [1, 8, 30, 120, 500, 2000].map(v => A.nextSpeed(v, -1)) });""")
        self.assertEqual(got["speeds"], [1, 8, 30, 120, 500, 2000])
        self.assertEqual(got["d"], 8)
        self.assertEqual(got["s"], [2000, 8, 8, 8, 1, 500])
        self.assertEqual(got["up"], [8, 30, 120, 500, 2000, 2000])
        self.assertEqual(got["down"], [1, 1, 8, 30, 120, 500])

    def test_play_runs_from_the_first_activity_to_the_last(self):
        got = node("""const act = A.activity(N), s = A.playSpan(act, N);
out({ s, first: act[0], last: act[act.length - 1], none: A.playSpan([], N), from: N.from, to: N.to,
      before: A.playStart(act, N, N.from - 1), at_last: A.playStart(act, N, s.last), inside: A.playStart(act, N, s.first + 1),
      done: A.advance(act, s.last - 0.5, 1000, 2000, s.last, false),
      rate: A.advance(act, s.first, 500, 120, 1e9, false), frac: A.advance(act, s.first, 10, 30, 1e9, false) });""")
        self.assertEqual(got["s"], {"first": got["first"], "last": got["last"]})
        self.assertEqual(got["none"], {"first": got["from"], "last": got["to"]})
        self.assertEqual(got["before"], got["first"])
        self.assertEqual(got["at_last"], got["first"])   # at the end, play starts again from the first
        self.assertEqual(got["inside"], got["first"] + 1)
        self.assertEqual(got["done"], {"p": got["last"], "t": got["last"], "done": True})
        self.assertEqual(got["rate"]["t"], got["first"] + 60)   # 120 clocks a second for half a second
        self.assertAlmostEqual(got["frac"]["p"], got["first"] + 0.3)   # a fraction carried to the next frame
        self.assertEqual(got["frac"]["t"], got["first"])

    def test_skip_goes_past_an_idle_stretch_and_only_then(self):
        got = node("""const act = A.activity(N);
let gap = null;
for (let i = 1; i < act.length; i++) if (act[i] - act[i - 1] > 3) { gap = [act[i - 1], act[i]]; break; }
const last = act[act.length - 1];
const play = (speed, skip) => { let p = act[0], frames = 0, ts = [], a; do { a = A.advance(act, p, 1000 / 60, speed, last, skip); p = a.p; ts.push(a.t); frames++; } while (!a.done && frames < 1e6); return { frames, ts }; };
const on = play(30, true), off = play(30, false);
out({ gap, last, skipped: gap && A.advance(act, gap[0], 100, 30, last, true), kept: gap && A.advance(act, gap[0], 100, 30, last, false),
      on: on.frames, off: off.frames, end: on.ts[on.ts.length - 1], mono: on.ts.every((t, i) => !i || t >= on.ts[i - 1]) });""")
        self.assertEqual(got["end"], got["last"])
        self.assertTrue(got["mono"])
        self.assertLessEqual(got["on"], got["off"])
        if got["gap"] is None:
            self.skipTest("the record has no idle stretch longer than 3 clocks")
        g0, g1 = got["gap"]
        self.assertEqual(got["skipped"]["t"], g1)   # a landing inside the stretch goes on to its end
        self.assertEqual(got["kept"]["t"], g0 + 3)   # without skip it stays where the clock lands, 3 clocks on
        self.assertLess(got["on"], got["off"])

    def test_skip_looks_at_the_clock_it_lands_on(self):
        # CodeRabbit's local review: a frame that crosses clock 1 (active) and lands on idle clock 3 goes on to 100;
        # one that lands on an active clock stays there.
        got = node("""const c = [0, 1, 3, 100];
out({ idle: A.advance([0, 1, 100], 0, 100, 30, 1000, true).t, active: A.advance(c, 0, 100, 30, 1000, true).t,
      off: A.advance([0, 1, 100], 0, 100, 30, 1000, false).t, end: A.advance([0, 1], 0, 100, 30, 1000, true).t });""")
        self.assertEqual(got, {"idle": 100, "active": 3, "off": 3, "end": 3})

    def test_a_skip_keeps_the_fraction(self):
        # CodeRabbit on #1054: 1.5 lands on idle clock 1 and goes on to 2.5, not 2, so the rate is kept across skips.
        got = node("out(A.advance([0, 2, 4], 0, 50, 30, 1000, true));")
        self.assertAlmostEqual(got["p"], 2.5)
        self.assertEqual((got["t"], got["done"]), (2, False))

    def test_every_speed_advances_at_its_rate_and_finishes(self):
        # CodeRabbit on #1054: each of the six speeds, on the record, by simulated wall time: a second advances the
        # clock by the speed (skip off), and play at 60 frames a second ends at the last clock with activity, in about
        # span / speed seconds without skip, and no more with it.
        got = node("""const act = A.activity(N), s = A.playSpan(act, N);
out({ s, speeds: A.SPEEDS.map(v => {
  const one = A.advance(act, s.first, 1000, v, 1e9, false);
  const play = skip => { let p = s.first, f = 0, a; do { a = A.advance(act, p, 1000 / 60, v, s.last, skip); p = a.p; f++; } while (!a.done && f < 1e7); return { f, t: a.t, done: a.done }; };
  return { v, one: one.t, off: play(false), on: play(true) };
}) });""")
        first, last = got["s"]["first"], got["s"]["last"]
        self.assertEqual([x["v"] for x in got["speeds"]], [1, 8, 30, 120, 500, 2000])
        for x in got["speeds"]:
            v = x["v"]
            self.assertEqual(x["one"], first + v, x)
            for mode in ("off", "on"):
                self.assertTrue(x[mode]["done"], (v, mode))
                self.assertEqual(x[mode]["t"], last, (v, mode))
            self.assertAlmostEqual(x["off"]["f"] / 60, (last - first) / v, delta=2 / 60 + 1e-9)
            self.assertLessEqual(x["on"]["f"], x["off"]["f"])

    def test_the_page_plays_by_frame_not_by_a_fixed_timer(self):
        page = PAGE.read_text(encoding="utf-8")
        body = page[page.index("function togglePlay"):]
        body = body[:body.index("\nfunction ")]
        self.assertIn("requestAnimationFrame", body)
        self.assertIn("AD.advance(", body)
        self.assertNotIn("setInterval", page)


try:
    from playwright.sync_api import sync_playwright
except ImportError:   # the browser check is optional
    sync_playwright = None


@unittest.skipIf(sync_playwright is None, "Playwright is not installed: the browser check is skipped")
class StreamLinkTest(unittest.TestCase):
    """#836: the domain-flow debugger's STREAM event opens this view on its command, and the view links back to the
    debugger at that command's step, on the run the fixture's aflow bundle belongs to (its dflow beside it)."""

    def test_a_stream_event_and_the_view_link_each_other(self):
        run = BUNDLE.parent
        if not (run / "dflow" / "manifest.json").is_file():
            self.skipTest("the aflow bundle is not in a run directory with a dflow record")
        sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
        from kpu_debug.server import make_server
        man = json.loads((BUNDLE / "manifest.json").read_text())
        n0 = man["nodes"][0]
        streams = [c for c in n0["commands"] if not c["vector"]]
        if not streams:
            self.skipTest("the record has no stream command")
        cmd = next((c for c in streams if c["id"] > 0), streams[0])   # past command 0 when there is one: an id carried
        srv = make_server(run.parent, port=0, poll=3600)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            with sync_playwright() as p:
                try:
                    b = p.chromium.launch()
                except Exception as e:
                    self.skipTest(f"Chromium is not installed for Playwright: {e}")
                page = b.new_page(viewport={"width": 1400, "height": 900})
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(f"{base}/view/domainflow/index.html?bundle=/files/{run.name}/dflow/#step={cmd['step']}")
                page.wait_for_selector("#meshev a.arraylink", timeout=10000)
                self.assertEqual(page.text_content("#meshpos"), str(cmd["step"]))   # the deep link's step
                hrefs = page.eval_on_selector_all("#meshev a.arraylink", "e => e.map(x => x.getAttribute('href'))")
                self.assertEqual(len(hrefs), 1, hrefs)
                self.assertRegex(hrefs[0], r"^/view/array/index\.html\?bundle=/files/" + re.escape(run.name) +
                                 r"/aflow/&node=%d&ps=\d+&command=%d$" % (n0["node"], cmd["id"]))
                page.click("#meshev a.arraylink")
                page.wait_for_selector("#dflowlink", timeout=10000)
                self.assertIn("command %d · step %d" % (cmd["id"], cmd["step"]), page.text_content("#cmd"))
                back = page.get_attribute("#dflowlink", "href")
                self.assertEqual(back, f"/view/domainflow/index.html?bundle=/files/{run.name}/dflow/#step={cmd['step']}")
                self.assertEqual(errors, [])
                b.close()
        finally:
            srv.shutdown()
            srv.server_close()


@unittest.skipIf(sync_playwright is None, "Playwright is not installed: the browser check is skipped")
class ValueViewTest(unittest.TestCase):
    """#836's value view in the page: the values toggle prints each slot's number, and a PE's hover gives its
    accumulator's partial sums, on the fixture's run served by the debug server."""

    def test_the_values_print_and_the_hover_sums(self):
        man = json.loads((BUNDLE / "manifest.json").read_text())
        if man["version"] < 2:
            self.skipTest("a version-1 record carries no values")
        r = Record.get()
        t, e = next(((t, e) for t in sorted(r["pes"]) for e in r["pes"][t]
                     if e["loc"] == 4 and (e["flags"] >> 5) & 3 < 2 and not e["flags"] & 1), (None, None))   # a product
        if e is None:                                                                                         # past the first
            self.skipTest("no product past a reduction's first in the record: a pass makes none (#1001 step 4)")
        run = BUNDLE.parent
        sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
        from kpu_debug.server import make_server
        srv = make_server(run.parent, port=0, poll=3600)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            with sync_playwright() as p:
                try:
                    b = p.chromium.launch()
                except Exception as ex:
                    self.skipTest(f"Chromium is not installed for Playwright: {ex}")
                page = b.new_page(viewport={"width": 1600, "height": 1000})
                errors = []
                page.on("pageerror", lambda x: errors.append(str(x)))
                page.goto(f"{base}/view/array/index.html?bundle=/files/{run.name}/{BUNDLE.name}/&t={t}")
                page.wait_for_function("() => typeof S !== 'undefined' && S.N && S.cellHits", timeout=10000)
                self.assertFalse(page.is_disabled("#showV"))
                page.evaluate("() => { $('zoom').value = 64; $('showV').checked = true; drawArray(); }")
                page.locator("#array").scroll_into_view_if_needed()   # below the two schedules (#879)
                box = page.locator("#array").bounding_box()
                left, top, s = page.evaluate("() => [S.cellHits.left, S.cellHits.top, S.cellHits.s]")
                page.mouse.move(box["x"] + left + e["col"] * s + s / 2, box["y"] + top + e["row"] * s + s / 2)
                tip = page.text_content("#tip")
                self.assertIn("PE(%d,%d) at clock %d" % (e["row"], e["col"], t), tip)
                self.assertIn("acc = ", tip)
                self.assertIn("partial sums: ", tip)
                # A result leaving north: its marker's hover gives its value (CodeRabbit on #858: the footer lists a few).
                o = next((x for x in r["edges"] if x["edge"] == 3), None)
                if o is not None:
                    page.evaluate("t => setClock(t)", o["clock"])
                    page.evaluate("() => { $('showV').checked = true; drawArray(); }")
                    # the markers sit under the receiving buffer (version 4), at y0
                    left, s, y0 = page.evaluate("() => [S.cellHits.left, S.cellHits.s, S.cellHits.y0 || 0]")
                    page.mouse.move(box["x"] + left + o["index"] * s + s / 2, box["y"] + y0 + 3)
                    tip = page.text_content("#tip")
                    self.assertIn("column %d at clock %d: results leaving north" % (o["index"], o["clock"]), tip)
                    self.assertIn("C(%d,%d), command %d = " % (o["k_or_row"], o["index"], o["command"]), tip)
                self.assertEqual(errors, [])
                b.close()
        finally:
            srv.shutdown()
            srv.server_close()


def S_RECEIVER(bundle):
    """Whether the bundle's node 0 records its receiving buffer (version 4, a Combiner observed) and a result row passes
    through it (a pass's leave by the east receiver, #1001 step 4)."""
    m = json.loads((bundle / "manifest.json").read_text())
    if m["version"] < 4 or m["nodes"][0].get("receiver") is None:
        return False
    results = bundle / m["nodes"][0]["streams"]["results"]
    return results.exists() and results.stat().st_size > 0


class ReceiverPageTest(unittest.TestCase):
    """#891 step 6: the receiving buffer in the page, above the north edge: drawn, and its hover naming a column's
    tiles, on the fixture's run served by the debug server."""

    def test_the_strip_is_drawn_and_hovers(self):
        if sync_playwright is None:
            self.skipTest("Playwright is not installed: the browser check is skipped")
        if not S_RECEIVER(BUNDLE):
            self.skipTest("a record without a receiving buffer")
        run = BUNDLE.parent
        sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
        from kpu_debug.server import make_server
        srv = make_server(run.parent, port=0, poll=3600)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            with sync_playwright() as p:
                try:
                    b = p.chromium.launch()
                except Exception as ex:
                    self.skipTest(f"Chromium is not installed for Playwright: {ex}")
                page = b.new_page(viewport={"width": 1600, "height": 1000})
                errors = []
                page.on("pageerror", lambda x: errors.append(str(x)))
                page.goto(f"{base}/view/array/index.html?bundle=/files/{run.name}/{BUNDLE.name}/")
                page.wait_for_function("() => typeof S !== 'undefined' && S.N && S.asched", timeout=10000)
                # The first clock column 0 holds a word: move there, and hover its FIFOs.
                t = page.evaluate("() => { let t = S.N.from; while (t <= S.N.to && !AD.receiver(S.N, t).cols[0].some(x => x.length)) t++;"
                                  " setClock(t); return t; }")
                self.assertIn("receiving buffer: ", page.text_content("#arrayStats"))
                hits = page.evaluate("() => S.cellHits")
                box = page.locator("#array").bounding_box()
                page.mouse.move(box["x"] + hits["left"] + 2, box["y"] + 8)
                tip = page.text_content("#tip")
                self.assertIn(f"column 0's receiving buffer at clock {t}", tip)
                self.assertIn("phase 0", tip)
                # The array schedule draws each tile's rows-written span.
                drawn = page.evaluate("() => { const t = S.asched.tiles.find(x => x.written); S.v0 = t.written.first - 20;"
                                      " S.v1 = t.written.last + 20; drawTimelines();"
                                      " return S.ahits.some(h => h.t.command === t.command && h.h === 6); }")
                self.assertTrue(drawn, "a rows-written span is drawn, and hovers as its tile")
                self.assertEqual(errors, [])
                b.close()
        finally:
            srv.shutdown()
            srv.server_close()


class EastPageTest(unittest.TestCase):
    """#1001 step 3b: the east receiver in the page, east of the array: drawn, and its hover naming a row's pass, on the
    fixture's run served by the debug server."""

    def test_the_east_receiver_is_drawn_and_hovers(self):
        if sync_playwright is None:
            self.skipTest("Playwright is not installed: the browser check is skipped")
        east = Record.get()["east"]
        if not east:
            self.skipTest("a record without east receiver rows")
        r = east[0]
        run = BUNDLE.parent
        sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
        from kpu_debug.server import make_server
        srv = make_server(run.parent, port=0, poll=3600)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            with sync_playwright() as p:
                try:
                    b = p.chromium.launch()
                except Exception as ex:
                    self.skipTest(f"Chromium is not installed for Playwright: {ex}")
                page = b.new_page(viewport={"width": 1600, "height": 1000})
                errors = []
                page.on("pageerror", lambda x: errors.append(str(x)))
                page.goto(f"{base}/view/array/index.html?bundle=/files/{run.name}/{BUNDLE.name}/")
                page.wait_for_function("() => typeof S !== 'undefined' && S.N && S.asched", timeout=10000)
                t = r["whole"] - 1   # all but its last element in
                page.evaluate(f"() => setClock({t})")
                self.assertIn("east receiver: ", page.text_content("#arrayStats"))
                self.assertRegex(page.text_content("#arrayStats"), r"east receiver: \d+ elements leaving the east edge, [1-9]\d* held")
                hits = page.evaluate("() => S.cellHits")
                self.assertIsNotNone(hits["eLeft"])
                box = page.locator("#array").bounding_box()
                page.mouse.move(box["x"] + hits["eLeft"] + 2, box["y"] + hits["top"] + r["lane"] * hits["s"] + hits["s"] / 2)
                tip = page.text_content("#tip")
                self.assertIn(f"row {r['lane']}'s east receiver at clock {t}", tip)
                self.assertIn(f"command {r['command']}'s tile row {r['row']}: {r['elements'] - 1} of {r['elements']}", tip)
                self.assertEqual(errors, [])
                b.close()
        finally:
            srv.shutdown()
            srv.server_close()


@unittest.skipIf(sync_playwright is None, "Playwright is not installed: the browser check is skipped")
class ArrayScheduleTest(unittest.TestCase):
    """#879's array schedule in the page: its totals, a tile's hover naming what it waited on, and a click that moves
    the clock to the tile's fire and marks its command, on the fixture's run served by the debug server."""

    def test_a_tile_says_what_it_waited_on_and_a_click_goes_to_its_fire(self):
        if json.loads((BUNDLE / "manifest.json").read_text())["version"] < 3:
            self.skipTest("a record before version 3 carries no fires")
        run = BUNDLE.parent
        sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
        from kpu_debug.server import make_server
        srv = make_server(run.parent, port=0, poll=3600)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            with sync_playwright() as p:
                try:
                    b = p.chromium.launch()
                except Exception as ex:
                    self.skipTest(f"Chromium is not installed for Playwright: {ex}")
                page = b.new_page(viewport={"width": 1600, "height": 1000})
                errors = []
                page.on("pageerror", lambda x: errors.append(str(x)))
                page.goto(f"{base}/view/array/index.html?bundle=/files/{run.name}/{BUNDLE.name}/")
                page.wait_for_function("() => typeof S !== 'undefined' && S.N && S.asched", timeout=10000)
                stats = page.text_content("#aschedStats")
                self.assertIn("waited past their pace", stats)
                self.assertIn("useful products: ", stats)
                # The first waiting tile, in view: hover its wait, then click it.
                t = page.evaluate("() => { const t = S.asched.tiles.find(x => x.wait > 0); S.v0 = t.pace - 20;"
                                  " S.v1 = t.fired + 200; drawTimelines(); return t; }")
                h = page.evaluate("c => S.ahits.find(x => x.t.command === c && x.x1 > x.x0 + 2)", t["command"])
                self.assertIsNotNone(h, "the tile's wait is drawn")
                # A wait and a tile never share a band: a later wait drawn over an earlier tile does not take its hover.
                bands = page.evaluate("() => S.ahits.map(x => [x.y, x.h])")
                # the wait, the tile, and (version 4) the rows written into the L2, when in view: one band each
                got_bands = {(y, hh) for y, hh in bands}
                self.assertTrue({(18, 11), (29, 11)} <= got_bands <= {(18, 11), (29, 11), (40, 6)}, bands)
                box = page.locator("#asched").bounding_box()
                page.mouse.move(box["x"] + (h["x0"] + h["x1"]) / 2, box["y"] + h["y"] + h["h"] / 2)
                tip = page.text_content("#tip")
                self.assertIn(f"command {t['command']}", tip)
                self.assertIn(f"waited {t['wait']} clocks", tip)
                self.assertIn(t["cause"], tip)
                page.mouse.click(box["x"] + (h["x0"] + h["x1"]) / 2, box["y"] + h["y"] + h["h"] / 2)
                self.assertEqual(page.evaluate("() => [S.t, marked()]"), [t["fired"], t["command"]])
                self.assertIn("the longest wait", page.inner_html("#jump"))
                self.assertEqual(errors, [])
                b.close()
        finally:
            srv.shutdown()
            srv.server_close()


@unittest.skipIf(sync_playwright is None, "Playwright is not installed: the browser check is skipped")
class PlaybackPageTest(unittest.TestCase):
    """#1052 in the page: the speed from the URL and the keys, kept in the URL; play at about its rate; play stops at
    the last clock with activity."""

    def test_the_page_plays_at_its_speed_and_stops_at_the_last_activity(self):
        run = BUNDLE.parent
        sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
        from kpu_debug.server import make_server
        srv = make_server(run.parent, port=0, poll=3600)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            with sync_playwright() as p:
                try:
                    b = p.chromium.launch()
                except Exception as ex:
                    self.skipTest(f"Chromium is not installed for Playwright: {ex}")
                page = b.new_page(viewport={"width": 1400, "height": 900})
                errors = []
                page.on("pageerror", lambda x: errors.append(str(x)))
                page.goto(f"{base}/view/array/index.html?bundle=/files/{run.name}/{BUNDLE.name}/&speed=500")
                page.wait_for_function("() => typeof S !== 'undefined' && S.N && S.act.length", timeout=10000)
                self.assertEqual(page.input_value("#speed"), "500")
                page.keyboard.press("]")
                self.assertEqual(page.evaluate("() => [S.speed, new URLSearchParams(location.search).get('speed')]"),
                                 [2000, "2000"])
                page.keyboard.press("]")   # held at the top
                self.assertEqual(page.evaluate("() => S.speed"), 2000)
                page.keyboard.press("[")
                self.assertEqual(page.evaluate("() => S.speed"), 500)
                self.assertIn("/aflow/", page.evaluate("() => location.search"))   # the bundle kept
                page.uncheck("#skip")
                self.assertEqual(page.evaluate("() => new URLSearchParams(location.search).get('skip')"), "0")
                span = page.evaluate("() => AD.playSpan(S.act, S.N)")
                if span["last"] - span["first"] < 60:
                    self.skipTest("the record's active span is too short to time")
                # The rate: 30 clocks a second, without skip, timed over about a second of the page's own clock.
                page.select_option("#speed", "30")
                page.evaluate("() => { setClock(AD.playSpan(S.act, S.N).first, true); }")
                t0 = page.evaluate("() => { togglePlay(); window.__w = performance.now(); return S.t; }")
                page.wait_for_timeout(1000)
                t1, ms = page.evaluate("() => [S.t, performance.now() - window.__w]")
                rate = (t1 - t0) / (ms / 1000)
                self.assertGreater(rate, 30 * 0.6, (t0, t1, ms))
                self.assertLess(rate, 30 * 1.4, (t0, t1, ms))
                # At the top speed, with skip, play reaches the last clock with activity and stops there.
                page.select_option("#speed", "2000")
                page.check("#skip")
                page.wait_for_function("() => S.playing === null", timeout=60000)
                self.assertEqual(page.evaluate("() => S.t"), span["last"])
                self.assertEqual(page.text_content("#play"), "▶")
                self.assertEqual(errors, [])
                b.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    BUNDLE = Path(sys.argv.pop(1)).resolve()
    unittest.main()
