#!/usr/bin/env python3
"""
Self-test of the occupancy page's aflow lanes (#390 step 3): a run directory's aflow/ beside its dflow/. The lanes
(aflow_lanes.js, over the array view's data layer) run in Node, against this script's own reading of the same files
(tools/trace/aflow_check.py's decoders).

Usage: python3 test_viewer_aflow.py <run dir> [<run dir> ...]   (each with aflow/ and dflow/: kpu-run --run-dir --aflow on)

Exits 0 with a skip when Node is not on PATH.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import json
import math
import re
import struct
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "trace"))
import aflow_check as ac  # noqa: E402

NODE = shutil.which("node")
RUNS = []

HARNESS = r"""
const fs = require("fs"), path = require("path");
const AD = require(process.argv[2]), OA = require(process.argv[3]);
eval(fs.readFileSync(process.argv[4], "utf8"));
const C = globalThis.OccCore, run = process.argv[5], drop = process.argv[6] || "";
function dflow(dir) {
  const txt = fs.readFileSync(path.join(dir, "manifest.json"), "utf8"), m = JSON.parse(txt), out = { "manifest.json": txt };
  for (const t of Object.values(m.tables)) { const b = fs.readFileSync(path.join(dir, t.file)); out[t.file] = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); }
  return out;
}
const R = C.parse(dflow(path.join(run, "dflow")));
const names = new Map();
for (let t = 0; t < R.tiles; t++) names.set(R.tileName(t), t);
const dir = path.join(run, "aflow"), m = JSON.parse(fs.readFileSync(path.join(dir, "manifest.json"), "utf8"));
if (drop === "slots") { m.version = 6; for (const n of m.nodes) delete n.streams.slots; }
if (drop === "tiles") delete m.tiles;
if (drop === "cut") {   // a record its cap stopped half way: inside a command, so one is left short of its rows
  // Half the run can fall between two commands (the 4 x 4 spec: command 9 ends at 547, 10 starts at 584), so the
  // cut is the middle of the first A or B command still streaming at half the run, or the next one after it; if every
  // one has ended by then (M7's stream and pass end at 104 of 210), the middle of the last one to end.
  const m0 = JSON.parse(JSON.stringify(m)), half = Math.floor(m.end / 2);
  AD.manifest(m0);
  const e0 = m0.nodes[0], b0 = {};
  for (const [k, f] of Object.entries(e0.streams)) b0[k] = fs.readFileSync(path.join(dir, f));
  const span = new Map();
  for (const r of AD.node(m0, e0, b0).rows) {
    if ((r.side !== "A" && r.side !== "B") || r.issued === AD.NEVER || r.last_out === AD.NEVER) continue;
    const s = span.get(r.command) || [r.issued, r.last_out];
    span.set(r.command, [Math.min(s[0], r.issued), Math.max(s[1], r.last_out)]);
  }
  const at = [...span.values()].filter(s => s[1] >= half).sort((x, y) => x[0] - y[0])[0];
  const last = [...span.values()].sort((x, y) => y[1] - x[1])[0];
  m.truncated_at = at ? Math.max(half, Math.floor((at[0] + at[1]) / 2))
                      : last ? Math.floor((last[0] + last[1]) / 2) : half;
}
if (drop === "window") m.window = { from: 0, to: Math.floor(m.end / 2) };   // frames for half the run, the rest whole
AD.manifest(m);
const nodes = m.nodes.map(e => {
  const bufs = {};
  for (const [k, f] of Object.entries(e.streams)) bufs[k] = fs.readFileSync(path.join(dir, f));
  return AD.node(m, e, bufs);
});
if (drop === "window" || drop === "held")   // a slot still held at the run's end: its last Release dropped
  for (const N of nodes) if (N.slots && N.slots.length) {
    const i = N.slots.map(o => o.op).lastIndexOf(4);
    if (i >= 0) N.slots.splice(i, 1);
  }
let cutRow = null;
if (drop === "cut") {   // a vector still streaming where the record stops: its first element out, its last not
  cutRow = nodes[0].rows.find(r => r.side === "A" && r.first_out !== AD.NEVER && r.first_out < m.truncated_at && r.last_out >= m.truncated_at) || null;
  if (cutRow) cutRow.last_out = AD.NEVER;
  // and the rows the Streamer had not issued by the cut, which the recorder never appends (aflow_recorder.hpp)
  for (const N of nodes) N.rows = N.rows.filter(r => r.issued === AD.NEVER || r.issued < m.truncated_at);
  // and a kept row's clocks past it: the recorder records nothing after the cut (CodeRabbit on #984)
  for (const N of nodes) for (const r of N.rows)
    for (const k of ["returned", "written", "first_out", "last_out"]) if (r[k] !== AD.NEVER && r[k] >= m.truncated_at) r[k] = AD.NEVER;
  // and the fires past it (CodeRabbit on #984): a fire after the cut is not recorded either
  for (const N of nodes) if (N.fires) N.fires = N.fires.filter(f => f.fired === AD.NEVER || f.fired < m.truncated_at);
  for (const N of nodes) if (N.l2) {   // and what a cap leaves out: the L2's records past the cut
    const l2c = OA.clock(N.l2.period, N.l2.period_ps, N.l2.phase_ps), kpu = OA.clock(N.l2.kpu_period, m.clock.period_ps, N.l2.kpu_phase_ps);
    const stop = kpu(m.truncated_at);
    if (N.slots) N.slots = N.slots.filter(o => l2c(o.clock) < stop);
    if (N.banks) N.banks = N.banks.filter(a => l2c(a.served) < stop);
  }
}
const L = OA.lanes(m, nodes, n => names.has(n) ? names.get(n) : -1);
const pick = it => ({ from: it.from, to: it.to, wait: it.wait ?? null, stall: it.stall ?? null, tile: it.tile, state: it.state ?? null,
                      access: typeof it.access === "string" ? it.access : null, client: it.client ?? null, cut: !!it.cut,
                      row: it.row ? it.row.index : null, copy: it.row ? !!(it.row.flags & 32) : null,
                      index: it.access && typeof it.access === "object" ? it.access.index : it.op ? it.op.index : null,
                      command: it.fire ? it.fire.command : null, tiles: it.tiles ?? null, waited: it.waited ?? null,
                      last: it.last ?? null, east: it.east ? [it.east.command, it.east.lane, it.east.row] : null,
                      result: it.result ? [it.result.slot, it.result.row] : null });
process.stdout.write(JSON.stringify({
  tiles: R.tiles, slotNodes: [...L.slotNodes], notes: L.notes, truncated_at: m.truncated_at ?? null,
  cutRow: cutRow ? cutRow.index : null, cutNode: cutRow ? nodes[0].node : null,
  named: [OA.tileNamer({ tiles: { "65535": "X[9,9]", "7": "A[0,1]" } })({ matrix: 0, ti: 0xFFFF, tj: 0, tk: 0 }),
          OA.tileNamer({ tiles: { "7": "A[0,1]" } })({ matrix: 0, ti: 7, tj: 0, tk: 0 })],
  lanes: L.lanes.map(l => ({ name: l.name, kind: l.kind, node: l.node, group: !!l.group, member: l.member || null, bank: l.bank ?? null,
                             slot: l.slot ?? null, items: l.items.map(pick),
                             marks: (l.marks || []).map(k => ({ at: k.at, mark: k.mark, tile: k.tile })) })) }));
"""


def lanes(run, drop=""):
    with tempfile.TemporaryDirectory() as td:
        h = Path(td) / "h.js"
        h.write_text(HARNESS, encoding="utf-8")
        core = Path(td) / "core.js"
        page = (HERE / "index.html").read_text(encoding="utf-8")
        m = re.search(r'<script id="occ-core">(.*?)</script>', page, re.S)
        assert m, "index.html has no occ-core script"
        core.write_text(m.group(1), encoding="utf-8")
        p = subprocess.run([NODE, str(h), str(HERE.parent / "array" / "array_data.js"), str(HERE / "aflow_lanes.js"),
                            str(core), str(run), drop], capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr
        return json.loads(p.stdout)


def record(run):
    """The record and each node's (node, its accesses, its slot operations): every node, not node 0 alone."""
    rec = ac.load(Path(run) / "aflow")
    return rec, [(n, ac._banks(n["raw"]["banks"], []) if n["L"].banks else [],
                  ac._records(n["raw"]["slots"], [], ac.SLOT, ac.SLOT_KEYS, "slots") if n["L"].slots else [])
                 for n in rec["nodes"]]


@unittest.skipUnless(NODE, "node is not on PATH: the page's data layer is not run")
class AflowLanes(unittest.TestCase):
    def each(self):
        for run in RUNS:
            with self.subTest(run=str(run)):
                yield run

    def test_a_command_is_whole_only_when_its_a_and_b_rows_are(self):   # CodeRabbit on #984
        # init_lanes 1 over 2 L2 rows (span 2, not in the manifest), A 1 lane, k 2, depth 1: 2 init rows and 2 A rows.
        # A cut that keeps 3 rows (the init's 2 and one A) leaves the command unfinished, though 3 = lanes + vectors.
        js = r"""
const OA = require(process.argv[1]);
const c = { id: 0, k: 2, a_lanes: 1, b_lanes: 0, init_lanes: 1, vector: false, operands: { a: {}, init: {} } };
const d = { A: 1, B: 1 }, row = s => ({ side: s });
const out = {
  cut: OA.commandComplete(c, d, [row("I"), row("I"), row("A")]),
  whole: OA.commandComplete(c, d, [row("I"), row("I"), row("A"), row("A")]),
  vector: OA.commandComplete({ ...c, vector: true }, d, [row("A"), row("A")]),
  halo: OA.commandComplete({ ...c, operands: { a: {}, halo: {} } }, d, [row("A"), row("A")]),
  initOnly: OA.commandComplete({ ...c, a_lanes: 0 }, d, [row("I")]),
  b: OA.commandComplete({ ...c, b_lanes: 1 }, d, [row("A"), row("A"), row("B")]),
};
process.stdout.write(JSON.stringify(out));
"""
        p = subprocess.run([NODE, "-e", js, str(HERE / "aflow_lanes.js")], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), {"cut": False, "whole": True, "vector": False, "halo": False,
                                                "initOnly": False, "b": False})

    def test_a_key_past_the_u16_names_no_tile(self):   # CodeRabbit's local review of #390 step 3a
        out = lanes(RUNS[0])
        self.assertEqual(out["named"], ["A#65535,0,0", "A[0,1]"])

    def test_every_bank_access_is_on_its_bank_lane_over_its_served_clock(self):
        for run in self.each():
            rec, nodes = record(run)
            out = lanes(run)
            for n, acc, _ in nodes:
                if n["l2"] is None:
                    continue
                l2 = n["l2"]
                banks = {l["bank"]: l for l in out["lanes"] if l["kind"] == "bank" and l["node"] == n["node"]}
                self.assertEqual(sorted(banks), list(range(l2["banks"])))
                got = sorted((it["index"], b, it["from"], it["to"], it["wait"], it["stall"]) for b, l in banks.items()
                             for it in l["items"])
                edge = lambda c: ac._edge(c, l2["period"], l2["phase_ps"])
                stall = lambda a: [edge(max(a["requested"], a["last_stall"] - a["stalls"] + 1)), edge(a["last_stall"] + 1)] \
                    if a["stalls"] else None
                want = sorted((i, a["bank"], edge(a["served"]), edge(a["served"] + 1),
                               edge(a["requested"]) if a["requested"] < a["served"] else None, stall(a))
                              for i, a in enumerate(acc))
                self.assertEqual(got, want)
                # a stall is inside the time it was queued, and ends by its service
                for _, _, f, _, w, s in got:
                    if s:
                        self.assertTrue(w is not None and w <= s[0] < s[1] <= f)

    def test_every_tile_the_l2_names_is_a_dflow_tile(self):
        for run in self.each():
            out = lanes(run)
            items = [it for l in out["lanes"] if l["kind"] in ("bank", "slotstate") for it in l["items"]]
            self.assertTrue(items)
            self.assertEqual([it for it in items if not 0 <= it["tile"] < out["tiles"]], [])
            # without the manifest's names, none joins (the record's own fields name no dflow tile)
            bare = lanes(run, "tiles")
            self.assertTrue(all(it["tile"] == -1 for l in bare["lanes"] if l["kind"] == "bank" for it in l["items"]))

    def test_each_slot_state_runs_from_its_operation_to_the_next(self):
        for run in self.each():
            rec, nodes = record(run)
            out = lanes(run)
            self.assertEqual(sorted(out["slotNodes"]), sorted(n["node"] for n, _, _ in nodes if n["l2"] and n["L"].slots))
            for n, _, ops in nodes:
                if not (n["l2"] and n["L"].slots):
                    continue
                l2 = n["l2"]
                edge = lambda c: ac._edge(c, l2["period"], l2["phase_ps"])
                m = rec["manifest"]
                stop = min(x for x in (m["end"], m.get("truncated_at")) if x is not None)   # the window bounds frames only
                end = ac._edge(stop, l2["kpu_period"], l2["kpu_phase_ps"])
                by = {}
                for o in ops:
                    by.setdefault(o["slot"], []).append(o)
                slots = {l["slot"]: l for l in out["lanes"] if l["kind"] == "slotstate" and l["node"] == n["node"]}
                self.assertEqual(sorted(slots), sorted(by))
                for s, seq in by.items():
                    want = []
                    for i, o in enumerate(seq):
                        a, b = edge(o["clock"]), edge(seq[i + 1]["clock"]) if i + 1 < len(seq) else end
                        if o["to"] != ac.FREE and b > a:
                            want.append((a, b, o["to"]))
                    self.assertEqual([(it["from"], it["to"], it["state"]) for it in slots[s]["items"]], want)
                    marks = [(edge(o["clock"]), "token" if o["op"] == 1 else "credit") for o in seq if o["op"] in (1, 4)]
                    self.assertEqual([(k["at"], k["mark"]) for k in slots[s]["marks"]], marks)
                    # a slot holds one tile at a time: no two spans overlap
                    spans = [(it["from"], it["to"]) for it in slots[s]["items"]]
                    self.assertTrue(all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1)))

    def test_a_record_its_cap_stopped_says_so_and_draws_nothing_past_it(self):   # CodeRabbit on #981
        for run in self.each():
            rec, nodes = record(run)
            out = lanes(run, "cut")
            cut = out["truncated_at"]
            self.assertTrue(any(f"stops at KPU clock {cut}" in x for x in out["notes"]), out["notes"])
            n = nodes[0][0]
            stop = ac._edge(cut, n["l2"]["kpu_period"], n["l2"]["kpu_phase_ps"])
            spans = [it for l in out["lanes"] if l["kind"] == "slotstate" for it in l["items"]]
            self.assertTrue(spans)
            self.assertTrue(all(it["to"] <= stop for it in spans), "a slot state runs on past the record's end")
            # a command whose rows the cut left out is unfinished, drawn to it (CodeRabbit's local review of 4a)
            shortened = []
            for n, _, _ in nodes:
                rows = ac._rows(n["raw"]["rows"], [], n["L"])
                # short: a row the cut left out, or a kept row whose last element the record does not reach
                short_of = set()
                for r in rows:
                    end = r["last_out"] if r["last_out"] != ac.NEVER else r["written"] if r["side"] == "I" else ac.NEVER
                    if r["issued"] != ac.NEVER and r["issued"] >= cut or end == ac.NEVER or end >= cut:
                        short_of.add(r["command"])
                st = [it for l in out["lanes"] if l["kind"] == "streamer" and l["node"] == n["node"] for it in l["items"]]
                short = [it for it in st if it["command"] in short_of]
                for it in short:
                    self.assertTrue(it["cut"], it)
                    self.assertIsNone(it["last"])
                    self.assertGreaterEqual(it["to"], stop)   # to the record's end, not its last recorded row
                # and no command bar runs past the record's end (CodeRabbit on #984)
                self.assertTrue(all(it["to"] <= stop for it in st), [it for it in st if it["to"] > stop])
                shortened.extend(short)
            self.assertTrue(shortened, "the cut left no command short of its rows: the check above tested nothing")
            # a vector still streaming at the cut is drawn to it, marked so
            if out["cutRow"] is not None:
                cuts = [it for l in out["lanes"] if l["kind"] == "l1" and l["member"] and l["node"] == out["cutNode"]
                        for it in l["items"]
                        if it["row"] == out["cutRow"] and it["access"] == "stream"]
                self.assertEqual(len(cuts), 1)
                self.assertTrue(cuts[0]["cut"])
                self.assertEqual(cuts[0]["to"], stop)

    def test_a_window_short_of_the_run_leaves_the_lanes_whole(self):   # CodeRabbit on #981
        for run in self.each():
            rec, nodes = record(run)
            whole = lanes(run, "held")
            short = lanes(run, "window")
            held = [it for l in whole["lanes"] if l["kind"] == "slotstate" for it in l["items"] if it["state"] == 2]
            self.assertTrue(held, "no slot is held to the end")
            self.assertEqual([len(l["items"]) for l in short["lanes"]], [len(l["items"]) for l in whole["lanes"]])
            self.assertEqual([it["to"] for l in short["lanes"] for it in l["items"]],
                             [it["to"] for l in whole["lanes"] for it in l["items"]])

    def test_copied_init_rows_name_their_tile(self):   # CodeRabbit on #981
        for run in self.each():
            out = lanes(run)
            copies = [it for l in out["lanes"] if l["kind"] == "l1" and l["member"] for it in l["items"] if it["copy"]]
            if not copies:
                continue
            self.assertTrue(all(it["tile"] >= 0 for it in copies))

    def test_a_version_6_record_has_bank_lanes_and_no_slot_lanes(self):
        for run in self.each():
            out = lanes(run, "slots")
            self.assertEqual(out["slotNodes"], [])
            self.assertFalse([l for l in out["lanes"] if l["kind"] == "slotstate"])
            self.assertTrue([l for l in out["lanes"] if l["kind"] == "bank"])

    def test_every_stream_buffer_access_is_on_its_buffers_lane(self):
        for run in self.each():
            rec, nodes = record(run)
            out = lanes(run)
            for n, _, _ in nodes:
                self.stream_buffers(rec, n, out)

    def stream_buffers(self, rec, n, out):
        P = f"l1[{n['node']}]"
        rows = ac._rows(n["raw"]["rows"], [], n["L"])
        period = n["l2"]["kpu_period"] if n["l2"] else [round(rec["manifest"]["clock"]["period_ps"]), 1]
        kpu = lambda c: ac._edge(c, period, n["l2"]["kpu_phase_ps"] if n["l2"] else 0)
        l1 = {l["name"]: l for l in out["lanes"] if l["kind"] == "l1" and l["node"] == n["node"]}
        for side, label in (("A", "A"), ("B", "B"), ("I", "init")):
            mine = [w for w in rows if w["side"] == side]
            if not mine:
                continue
            group = l1[f"{P} {'init rows' if side == 'I' else side + ' lanes'}"]
            total = 0
            for lane in sorted({w["lane"] for w in mine}):
                ln = l1[f"{P} {label} lane {lane}"]
                want = []
                for w in (w for w in mine if w["lane"] == lane):
                    if w["written"] != ac.NEVER:
                        want.append(("write", kpu(w["written"]), kpu(w["written"] + 1)))
                    if w["first_out"] != ac.NEVER and w["last_out"] != ac.NEVER:
                        want.append(("stream", kpu(w["first_out"]), kpu(w["last_out"] + 1)))
                self.assertEqual([(it["access"], it["from"], it["to"]) for it in ln["items"]], want)
                self.assertEqual(ln["member"], group["name"])
                total += len(want)
            self.assertTrue(group["group"])
            self.assertEqual(len(group["items"]), total)
        # every row names its tile when the L2 was observed: a row that read L2 its read's, a copy its source's
        if n["l2"]:
            for side in ("A", "B", "init"):
                for lane in (l for l in l1.values() if l["member"] == f"{P} {'init rows' if side == 'init' else side + ' lanes'}"):
                    self.assertTrue(all(it["tile"] >= 0 for it in lane["items"]), lane["name"])

    def test_every_streamer_command_runs_from_its_fire_to_its_last_element_out(self):   # #390 step 4a
        for run in self.each():
            rec, nodes = record(run)
            out = lanes(run)
            for n, _, _ in nodes:
                rows = ac._rows(n["raw"]["rows"], [], n["L"])
                fires = [f for f in (ac._fires(n["raw"]["fires"], []) if n["L"].fires else []) if f["fired"] != ac.NEVER]
                st = [l for l in out["lanes"] if l["kind"] == "streamer" and l["node"] == n["node"]]
                if not fires:
                    self.assertEqual(st, [])
                    continue
                self.assertEqual(len(st), 1)
                items = st[0]["items"]
                self.assertEqual([it["command"] for it in items], [f["command"] for f in fires])
                # the viewer's clock (aflow_lanes.js clock): the L2's KPU period, or with no L2 observed the
                # manifest's clock, floor(n * period_ps) (CodeRabbit on #984)
                ps = rec["manifest"]["clock"]["period_ps"]
                kp = lambda c: (ac._edge(c, n["l2"]["kpu_period"], n["l2"]["kpu_phase_ps"]) if n["l2"]
                                else math.floor(c * ps))
                # every dflow tile a command's rows name, from the L1 lanes the same rows are drawn on
                l1tiles = {}
                for l in out["lanes"]:
                    if l["kind"] == "l1" and l["member"] and l["node"] == n["node"]:
                        for it in l["items"]:
                            if it["row"] is not None and it["tile"] >= 0:
                                l1tiles.setdefault(it["row"], it["tile"])
                cmds = {c.get("id"): c for c in n["meta"].get("commands") or [] if isinstance(c, dict)}
                for f, it in zip(fires, items):
                    c = cmds.get(f["command"], {})
                    if c.get("pass"):   # its rows: the held stream rows it starts, the clock after its fire (#1001 step 4)
                        mine = [r for r in rows if r["side"] == "A" and c["lane"] <= r["lane"] < c["lane"] + c["a_lanes"]
                                and r["first_out"] == f["fired"] + 1]
                    else:
                        mine = [r for r in rows if r["command"] == f["command"]]
                    last = max(r["last_out"] if r["last_out"] != ac.NEVER else r["written"] for r in mine)
                    self.assertEqual((it["from"], it["to"], it["last"]), (kp(f["fired"]), kp(last + 1), kp(last)), f)
                    self.assertFalse(it["cut"])   # a whole record: every command's rows are in it
                    pace = max(f["order"], f["interval"])
                    self.assertEqual(it["waited"], max(0, f["fired"] - pace))
                    self.assertEqual(it["stall"], [kp(pace), kp(f["fired"])] if f["fired"] > pace else None)
                    want = {l1tiles[r["index"]] for r in mine if r["index"] in l1tiles}
                    self.assertEqual(set(it["tiles"]), want)
                    self.assertTrue(want, f"command {f['command']} names no tile")

    def test_every_receiver_word_and_result_row_is_on_its_lane(self):
        for run in self.each():
            rec, nodes = record(run)
            out = lanes(run)
            for n, _, _ in nodes:
                if not n["L"].receiver or not n["meta"].get("receiver"):
                    continue
                P = f"l1[{n['node']}]"
                words = [w for w in ac._records(n["raw"]["rwords"], [], ac.RWORD, ac.RWORD_KEYS, "rwords")
                         if not w["flags"] & 1]
                results = [r for r in ac._records(n["raw"]["results"], [], ac.RESULT, ac.RESULT_KEYS, "results")
                           if r["written"] != ac.NEVER]
                l1 = {l["name"]: l for l in out["lanes"] if l["kind"] == "l1" and l["node"] == n["node"]}
                cols = [l for l in l1.values() if l["name"].startswith(f"{P} receiver col ")]
                self.assertEqual(sum(len(l["items"]) for l in cols), len(words))
                self.assertEqual(len(l1[f"{P} receivers out"]["items"]), len(results))
                self.assertEqual(len(l1[f"{P} receivers"]["items"]), len(words) + len(results))
                if n["l2"]:
                    self.assertTrue(all(it["tile"] >= 0 for it in l1[f"{P} receivers out"]["items"]))

    def test_each_result_row_names_the_tile_of_its_own_writes(self):   # #1007
        # The first gemm command written into a slot: its rows' writes are the slot's first rows x span result writes
        # by request (the Combiner's span, `combiner.hpp`). Two edits must not move its rows off their writes' tile: a
        # vector tile's write on the slot before them, and each row widened to twice its L2 rows, the later half of
        # the rows writing another tile. The other commands' rows on the slot are not asserted.
        key = lambda a: (a["matrix"], a["ti"], a["tj"], a["tk"])

        def span(n, rb):
            return 1 if 4 * n <= rb or rb < 4 else -(-n // (rb // 4))
        seen = wide_seen = False
        for run in self.each():
            rec, _ = record(run)
            n = rec["nodes"][0]
            if not (n["L"].banks and n["L"].receiver and n["meta"].get("receiver") and n["meta"].get("l2")):
                continue
            results = sorted((r for r in ac._records(n["raw"]["results"], [], ac.RESULT, ac.RESULT_KEYS, "results")
                              if r["written"] != ac.NEVER), key=lambda r: r["written"])
            if not results:
                continue
            s0, c0 = results[0]["slot"], results[0]["command"]
            rows = [r for r in results if r["slot"] == s0 and r["command"] == c0]
            cmd = next((c for c in n["meta"].get("commands", []) if c.get("id") == c0), None)
            rb = n["meta"]["l2"]["row_bytes"]
            if cmd is None or cmd.get("vector") or cmd.get("pass") or len(rows) < 2:
                continue
            sp = span(cmd["b_lanes"], rb)
            banks = ac._banks(n["raw"]["banks"], [])
            ours = sorted((a for a in banks if a["client"] == 4 and a["slot"] == s0), key=lambda a: a["request"])[:len(rows) * sp]
            other = next((a for a in banks if a["client"] == 5 and ours and key(a) != key(ours[0])), None)
            if len(ours) < len(rows) * sp or len({key(a) for a in ours}) != 1 or other is None:
                continue
            seen = True
            own, P = key(ours[0]), f"l1[{n['node']}]"
            edited = []

            def tiles_out(out):
                # each of the command's rows: the first row out at its slot and row (the command is the slot's first)
                items = sorted(next(l for l in out["lanes"] if l["name"] == f"{P} receivers out")["items"], key=lambda it: it["from"])
                return {r["row"]: next(it["tile"] for it in items if it["result"] == [s0, r["row"]]) for r in rows}

            def tile_index(out, k):   # the page's index of tile k: a bank item's, its access found by its index
                return next(it["tile"] for l in out["lanes"] if l["kind"] == "bank" for it in l["items"]
                            if key(edited[it["index"]]) == k)
            with tempfile.TemporaryDirectory() as td:
                def vector_before(recs):
                    a = dict(ours[0], requested=0, served=0, stalls=0, last_stall=ac.NEVER, request=0,
                             **dict(zip(("matrix", "ti", "tj", "tk"), key(other))))
                    edited[:] = [a] + recs
                    return edited
                out = lanes(edit_banks(run, Path(td) / "v", vector_before))
                want = tile_index(out, own)
                self.assertNotEqual(want, tile_index(out, key(other)))
                self.assertEqual(tiles_out(out), {r["row"]: want for r in rows},
                                 "every row names its own writes' tile, not the vector tile's before it")

                # An L2 row that doubles the span: whole words, the span twice what it was.
                words = -(-cmd["b_lanes"] // (2 * sp))
                if span(cmd["b_lanes"], 4 * words) != 2 * sp:
                    continue
                wide_seen = True
                late = {r["row"] for r in rows[len(rows) // 2:]}
                ours_at = {(a["slot"], a["row"], a["request"]) for a in ours}

                def wide(recs):
                    outr = []
                    for a in recs:
                        if a["client"] != 4:
                            outr.append(a)
                            continue
                        ours_a = (a["slot"], a["row"], a["request"]) in ours_at
                        tile = key(other) if ours_a and a["row"] // sp in late else key(a)
                        outr += [dict(a, row=2 * a["row"] + c, request=2 * a["request"] - 1 + c,
                                      **dict(zip(("matrix", "ti", "tj", "tk"), tile))) for c in (0, 1)]
                    edited[:] = outr
                    return outr
                out = lanes(edit_banks(run, Path(td) / "w", wide, manifest=lambda nd: nd["l2"].update(row_bytes=4 * words)))
                early, later = tile_index(out, own), tile_index(out, key(other))
                self.assertEqual(tiles_out(out), {r["row"]: later if r["row"] in late else early for r in rows},
                                 "each row twice as wide names its own writes' tile")
        if not seen:
            self.skipTest("no run with a gemm command first on a slot and a mover write of another tile")
        if not wide_seen:
            self.skipTest("no run whose span can be doubled by a whole-word L2 row")

    def test_every_east_row_is_on_its_lane_from_its_first_element_to_its_write(self):   # #1001 step 3b
        seen = False
        for run in self.each():
            rec, nodes = record(run)
            out = lanes(run)
            for n, _, _ in nodes:
                east = ac._east(n["raw"]["east"], []) if n["L"].east else []
                P = f"l1[{n['node']}]"
                l1 = {l["name"]: l for l in out["lanes"] if l["kind"] == "l1" and l["node"] == n["node"]}
                if not east:
                    self.assertFalse(any(k.startswith(f"{P} east") for k in l1), "no east rows, no east lanes")
                    continue
                seen = True
                period = n["l2"]["kpu_period"] if n["l2"] else [round(rec["manifest"]["clock"]["period_ps"]), 1]
                kpu = lambda c: ac._edge(c, period, n["l2"]["kpu_phase_ps"] if n["l2"] else 0)
                for r in east:
                    lane = l1[f"{P} east row {r['lane']}"]
                    held = [it for it in lane["items"] if it["east"] == [r["command"], r["lane"], r["row"]]]
                    self.assertEqual(len(held), 1, held)
                    it = held[0]
                    self.assertEqual(it["access"], "held")
                    # from its first element in to its write, on the KPU's picosecond axis
                    self.assertEqual(it["from"], kpu(r["first_in"]))   # exact (CodeRabbit's local review of step 3b)
                    if r["written"] != ac.NEVER:
                        self.assertEqual(it["to"], kpu(r["written"]))
                        self.assertLess(it["from"], it["to"])
                written = [r for r in east if r["written"] != ac.NEVER]
                self.assertEqual(len(l1[f"{P} east out"]["items"]), len(written))
                self.assertEqual(len(l1[f"{P} east receiver"]["items"]), len(east) + len(written))
                if n["l2"]:   # each row's tile: its result write, in order on its slot
                    self.assertTrue(all(it["tile"] >= 0 for it in l1[f"{P} east out"]["items"]))
        if not seen:
            self.skipTest("no run with east receiver rows (M6's and M7's pass have them)")


def edit_banks(run, into, edit, manifest=None):
    """A copy of the run's aflow and dflow, node 0's bank accesses passed through `edit` (a list of dicts in, one out),
    and node 0's manifest through `manifest`."""
    shutil.copytree(run / "aflow", into / "aflow")
    shutil.copytree(run / "dflow", into / "dflow")
    mp = into / "aflow" / "manifest.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    f = into / "aflow" / m["nodes"][0]["streams"]["banks"]
    raw = f.read_bytes()
    recs = [dict(zip(ac.BANK_KEYS, ac.BANK.unpack_from(raw, i))) for i in range(0, len(raw), ac.BANK.size)]
    f.write_bytes(b"".join(ac.BANK.pack(*(r[k] for k in ac.BANK_KEYS)) for r in edit(recs)))
    if manifest:
        manifest(m["nodes"][0])
    n0 = m["nodes"][0]   # the manifest counts each stream's records: node 0's banks changed, no other node's
    if isinstance(n0.get("counts"), dict) and "banks" in n0["counts"]:
        n0["counts"]["banks"] = len(f.read_bytes()) // ac.BANK.size
    mp.write_text(json.dumps(m), encoding="utf-8")
    return into


def breakable(test, run, events):
    """Skip `test` on a run too small for broken(): fewer than five A rows, or fewer than `events` dflow events past
    time zero (a pass rung's, #1001 step 4: 2 rows, 8 events). The count past the checker's 20 needs 21."""
    m = json.loads((run / "aflow" / "manifest.json").read_text(encoding="utf-8"))
    size = ac.LAYOUTS[m["version"]].row.size
    b = (run / "aflow" / m["nodes"][0]["streams"]["rows"]).read_bytes()
    rows = sum(1 for i in range(len(b) // size) if b[i * size + 20] == ord("A"))
    dm = json.loads((run / "dflow" / "manifest.json").read_text(encoding="utf-8"))
    t = dm["tables"]["events"]
    col = {c["name"]: c for c in t["columns"]}
    eb = (run / "dflow" / t["file"]).read_bytes()
    late = sum(1 for i in range(t["rows"]) if struct.unpack_from("<Q", eb, col["cycle"]["offset"] + 8 * i)[0] > 0)
    if rows < 5 or late < events:
        test.skipTest(f"the run is too small to break: {rows} A rows and {late} events past time zero, not 5 and {events}")


def broken(run, into, events=1, far_slot=False):
    """A copy of the run with one fault in each record, for the invariants panel (#390 step 4c): node 0's fifth A row
    written a clock early (A6 and A8 name its clocks), and the dflow's first event past time zero ending before it
    starts (dflow_mesh_check's T names the event). `events`: how many events past time zero to break, the first one's
    row returned with its start; `far_slot`: node 0's last slot operation moved far past the run's end (A0 names its
    L2 clock)."""
    shutil.copytree(run / "aflow", into / "aflow")
    shutil.copytree(run / "dflow", into / "dflow")
    m = json.loads((into / "aflow" / "manifest.json").read_text(encoding="utf-8"))
    f = into / "aflow" / m["nodes"][0]["streams"]["rows"]
    b = bytearray(f.read_bytes())
    size = ac.LAYOUTS[m["version"]].row.size
    k = [i for i in range(len(b) // size) if b[i * size + 20] == ord("A")][4]
    struct.pack_into("<I", b, k * size + 8, struct.unpack_from("<I", b, k * size + 8)[0] - 1)
    f.write_bytes(bytes(b))
    if far_slot:
        s = into / "aflow" / m["nodes"][0]["streams"]["slots"]
        sb = bytearray(s.read_bytes())
        struct.pack_into("<I", sb, len(sb) - 16, 10 ** 8)
        s.write_bytes(bytes(sb))
    dm = json.loads((into / "dflow" / "manifest.json").read_text(encoding="utf-8"))
    t = dm["tables"]["events"]
    col = {c["name"]: c for c in t["columns"]}
    assert col["cycle"]["dtype"] == col["end"]["dtype"] == "u64"
    e = into / "dflow" / t["file"]
    eb = bytearray(e.read_bytes())
    cyc = [struct.unpack_from("<Q", eb, col["cycle"]["offset"] + 8 * i)[0] for i in range(t["rows"])]
    late = [i for i, c in enumerate(cyc) if c > 0][:events]
    ev = late[0]
    for i in late:
        struct.pack_into("<Q", eb, col["end"]["offset"] + 8 * i, cyc[i] - 1)
    e.write_bytes(bytes(eb))
    return ev, cyc[ev]


def pack(*args):
    return subprocess.run([sys.executable, str(HERE / "pack.py"), *map(str, args)], capture_output=True, text=True)


class Pack(unittest.TestCase):
    """pack.py --aflow (#390 step 3c): the occupancy streams embedded, the array page's left out, and what it refuses."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.tmp = Path(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def embedded(self, html):
        m = re.search(r"window\.OCC_EMBED = (.*?);</script>", html.read_text(encoding="utf-8"), re.S)
        return json.loads(m.group(1))

    def test_it_embeds_the_occupancy_streams_and_leaves_the_frames_out(self):
        for run in RUNS:
            with self.subTest(run=str(run)):
                out = self.tmp / "v.html"
                p = pack(run / "dflow", "--aflow", run / "aflow", "-o", out)
                self.assertEqual(p.returncode, 0, p.stderr)
                f = self.embedded(out)["f"]
                m = json.loads(f["manifest"])
                self.assertEqual(m, json.loads((run / "aflow" / "manifest.json").read_text(encoding="utf-8")))
                import base64
                for n in m["nodes"]:
                    for k, name in n["streams"].items():
                        got = base64.b64decode(f["bins"][name])
                        if k in ("rows", "banks", "slots", "results", "rwords", "fifos", "fires"):
                            self.assertEqual(got, (run / "aflow" / name).read_bytes(), name)
                        else:
                            self.assertEqual(got, b"", name)
                self.assertIn("pes", f["left_out"])
                self.assertNotIn("rows", f["left_out"])

    def test_check_embeds_the_checkers_reports(self):   # #390 step 4c
        run = RUNS[0]
        p = pack(run / "dflow", "--aflow", run / "aflow", "--check", "-o", self.tmp / "ok.html")
        self.assertEqual(p.returncode, 0, p.stderr)
        k = self.embedded(self.tmp / "ok.html")["k"]
        self.assertTrue(k["aflow"]["passed"])
        self.assertIn("A25", k["aflow"]["checked"])
        self.assertTrue(k["dflow"]["ok"])
        self.assertEqual(k["errors"], [])
        # a broken copy: its violations embedded, each with the clock or event it names
        breakable(self, run, 21)
        ev, _ = broken(run, self.tmp / "bad", events=21)
        p = pack(self.tmp / "bad" / "dflow", "--aflow", self.tmp / "bad" / "aflow", "--check", "-o", self.tmp / "bad.html")
        self.assertEqual(p.returncode, 0, p.stderr)
        k = self.embedded(self.tmp / "bad.html")["k"]
        # its summary line counts every violation, not the 20 an invariant each checker keeps (CodeRabbit on #986)
        self.assertEqual(k["dflow"]["counts"]["T"], 21)
        self.assertIn(f"checked: {k['aflow']['total'] + sum(k['dflow']['counts'].values())} violation(s)", p.stdout)
        self.assertFalse(k["aflow"]["passed"])
        self.assertTrue(any(v["clock"] is not None and v["domain"] == "kpu" for v in k["aflow"]["violations"]))
        self.assertFalse(k["dflow"]["ok"])
        self.assertIn(ev, [v["event"] for v in k["dflow"]["violations"]])
        # without --check, no reports
        p = pack(run / "dflow", "-o", self.tmp / "none.html")
        self.assertIsNone(self.embedded(self.tmp / "none.html")["k"])

    def test_a_checker_that_cannot_read_its_record_is_named_not_passed(self):
        sys.path.insert(0, str(HERE))
        import pack as P
        got, err = P.report("aflow_check.py", self.tmp)   # no manifest: the checker exits 2
        self.assertIsNone(got)
        self.assertRegex(err, r"aflow_check\.py could not check .* \(exit 2\)")
        # a dflow checker says why on stdout, as {"error"}: its reason, not "no report" (CodeRabbit on #986)
        odd = self.tmp / "nodflow"
        shutil.copytree(RUNS[0] / "dflow", odd)
        m = json.loads((odd / "manifest.json").read_text(encoding="utf-8"))
        (odd / m["tables"]["events"]["file"]).unlink()
        got, err = P.report("dflow_mesh_check.py", odd)
        self.assertIsNone(got)
        self.assertRegex(err, r"dflow_mesh_check\.py could not check .* \(exit 2\): ")
        self.assertNotIn("no report", err)
        self.assertIn(m["tables"]["events"]["file"], err)

    def test_it_uses_no_path_method_python_3_8_lacks(self):   # CodeRabbit on #983
        # Path.is_relative_to is Python 3.9's, and the project declares 3.8. Deleting the method to imitate 3.8 is no
        # test: Python 3.12's relative_to calls it. So pack.py's syntax tree must not use it; the refusal of a stream
        # linked out of its folder is tested on its own.
        import ast
        tree = ast.parse((HERE / "pack.py").read_text(encoding="utf-8"))
        used = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "is_relative_to"]
        self.assertEqual(used, [], "pack.py calls Path.is_relative_to, which Python 3.8 lacks")

    def test_it_refuses_an_aflow_beside_a_record_timed_in_cycles(self):
        run = RUNS[0]
        v6 = self.tmp / "v6"
        shutil.copytree(run / "dflow", v6)
        m = json.loads((v6 / "manifest.json").read_text(encoding="utf-8"))
        m["version"] = 6
        (v6 / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        p = pack(v6, "--aflow", run / "aflow", "-o", self.tmp / "x.html")
        self.assertEqual(p.returncode, 2)
        self.assertIn("timed in cycles", p.stderr)
        self.assertFalse((self.tmp / "x.html").exists())

    def test_it_refuses_a_folder_that_is_no_aflow_and_a_stream_outside_its_folder(self):
        run = RUNS[0]
        p = pack(run / "dflow", "--aflow", run / "dflow", "-o", self.tmp / "x.html")
        self.assertEqual((p.returncode, "not a kpu-aflow record" in p.stderr), (2, True))
        odd = self.tmp / "odd"
        shutil.copytree(run / "aflow", odd)
        m = json.loads((odd / "manifest.json").read_text(encoding="utf-8"))
        m["nodes"][0]["streams"]["rows"] = "../secret"
        (odd / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        p = pack(run / "dflow", "--aflow", odd, "-o", self.tmp / "y.html")
        self.assertEqual((p.returncode, "outside its folder" in p.stderr), (2, True), p.stderr)
        # a stream that is a link out of the folder (CodeRabbit's local review): refused, not embedded
        linked = self.tmp / "linked"
        shutil.copytree(run / "aflow", linked)
        secret = self.tmp / "secret"
        secret.write_bytes(b"not the record's")
        rows = json.loads((linked / "manifest.json").read_text(encoding="utf-8"))["nodes"][0]["streams"]["rows"]
        (linked / rows).unlink()
        (linked / rows).symlink_to(secret)
        p = pack(run / "dflow", "--aflow", linked, "-o", self.tmp / "z.html")
        self.assertEqual((p.returncode, "leads outside its folder" in p.stderr), (2, True), p.stderr)
        self.assertFalse((self.tmp / "z.html").exists())


class Page(unittest.TestCase):
    """The page in a headless Chromium (when Playwright has one), served as the debug server serves it: the viewers
    under /view/<name>/, the run under /files/, and ?bundle= naming the run's dflow/, its aflow/ found beside it."""

    def test_the_page_draws_a_runs_aflow_beside_its_dflow(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("Playwright is not installed")
        import functools
        import http.server
        import threading
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "view").mkdir()
            (root / "files").mkdir()
            (root / "view" / "occupancy").symlink_to(HERE)
            (root / "view" / "array").symlink_to(HERE.parent / "array")
            (root / "files" / "run").symlink_to(Path(RUNS[0]).resolve())
            (root / "files" / "lone").mkdir()   # an aflow/ with no dflow/ beside it
            (root / "files" / "lone" / "aflow").symlink_to((Path(RUNS[0]) / "aflow").resolve())
            quiet = type("Quiet", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(quiet, directory=str(root)))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with sync_playwright() as pw:
                    try:
                        browser = pw.chromium.launch()
                    except Exception as e:          # a Playwright with no Chromium installed
                        self.skipTest(f"no headless Chromium: {e}")
                    page = browser.new_page(viewport={"width": 1400, "height": 900})
                    errors = []
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.goto(f"http://127.0.0.1:{srv.server_port}/view/occupancy/index.html?bundle=/files/run/dflow/")
                    page.wait_for_function("document.getElementById('notes').textContent.includes('aflow version')",
                                           timeout=20000)
                    self.assertEqual(errors, [])
                    self.assertEqual(page.inner_text("#err"), "")
                    notes = page.inner_text("#notes")
                    self.assertRegex(notes, r"aflow version [78] .*: [1-9]\d* L2 bank lanes, [1-9]\d* L2 slot lanes")
                    self.assertFalse(page.is_disabled("#fold"))
                    folded = page.evaluate("parseFloat(document.getElementById('cv').style.height)")
                    page.click("#fold")
                    unfolded = page.evaluate("parseFloat(document.getElementById('cv').style.height)")
                    self.assertGreater(unfolded, folded)    # the L1 buffers' own lanes, drawn
                    self.assertEqual(page.inner_text("#fold"), "Fold L1")
                    page.click("#fold")
                    self.assertEqual(page.evaluate("parseFloat(document.getElementById('cv').style.height)"), folded)
                    self.assertEqual(errors, [])
                    # #390 step 4b: an aflow item links to the array page at its clock, on its node, and back
                    port = srv.server_port
                    it = page.evaluate("OccTest.items('streamer')")[0]
                    page.mouse.click(it["x"], it["y"])
                    href = page.get_attribute("#arraylink", "href")
                    self.assertEqual(href, f"/view/array/index.html?bundle=/files/run/aflow/&node={it['node']}&ps={round(it['from'])}")
                    page.click("#arraylink")
                    page.wait_for_selector("#occlink:not([hidden])", timeout=20000)
                    period = json.loads((Path(RUNS[0]) / "aflow" / "manifest.json").read_text())["clock"]["period_ps"]
                    clock = int(it["from"] // period)
                    self.assertEqual(page.input_value("#clock"), str(clock))
                    back = page.get_attribute("#occlink", "href")
                    self.assertEqual(back, f"/view/occupancy/index.html?bundle=/files/run/dflow/&ps={round(clock * period)}")
                    page.click("#occlink")
                    page.wait_for_function("window.OccTest && OccTest.cursor() !== null", timeout=20000)
                    self.assertEqual(page.evaluate("OccTest.cursor()"), round(clock * period))
                    v = page.evaluate("OccTest.view()")
                    self.assertAlmostEqual((v["t0"] + v["t1"]) / 2, clock * period, delta=1)
                    # a clock that is not one opens the whole run, unmarked
                    page.goto(f"http://127.0.0.1:{port}/view/occupancy/index.html?bundle=/files/run/dflow/&ps=abc")
                    page.wait_for_function("document.getElementById('notes').textContent.includes('aflow version')",
                                           timeout=20000)
                    self.assertIsNone(page.evaluate("OccTest.cursor()"))
                    self.assertEqual(page.evaluate("OccTest.view().t0"), 0)
                    # nor does a blank one, which Number() reads as 0 (CodeRabbit on #985)
                    page.goto(f"http://127.0.0.1:{port}/view/occupancy/index.html?bundle=/files/run/dflow/&ps=%20")
                    page.wait_for_function("document.getElementById('notes').textContent.includes('aflow version')",
                                           timeout=20000)
                    self.assertIsNone(page.evaluate("OccTest.cursor()"))
                    # an aflow with no dflow beside it: the array page draws it, with no occupancy link (CodeRabbit on #985)
                    page.goto(f"http://127.0.0.1:{port}/view/array/index.html?bundle=/files/lone/aflow/&node=0&ps=0")
                    page.wait_for_function("document.getElementById('clock').value !== ''", timeout=20000)
                    page.wait_for_timeout(500)
                    self.assertTrue(page.is_hidden("#occlink"))
                    self.assertEqual(errors, [])
                    page.goto(f"http://127.0.0.1:{port}/view/occupancy/index.html?bundle=/files/run/dflow/")   # back, for the rest
                    page.wait_for_function("document.getElementById('notes').textContent.includes('aflow version')",
                                           timeout=20000)
                    # an aflow that cannot be read takes the one before it off the page (CodeRabbit on #981)
                    bad = root / "bad"
                    bad.mkdir()
                    (bad / "manifest.json").write_text(json.dumps({"format": "kpu-aflow", "version": 99}), encoding="utf-8")
                    try:
                        page.set_input_files("#pickf", str(bad))
                    except Exception as e:              # a Playwright without directory uploads
                        self.skipTest(f"cannot pick a folder here: {e}")
                    page.wait_for_function("document.getElementById('err').textContent.includes('Cannot read this aflow')",
                                           timeout=10000)
                    self.assertNotIn("aflow version", page.inner_text("#notes"))
                    self.assertTrue(page.is_disabled("#fold"))
                    self.assertLess(page.evaluate("parseFloat(document.getElementById('cv').style.height)"), folded)
                    self.assertEqual(errors, [])
                    browser.close()
            finally:
                srv.shutdown()


class OverlayPage(unittest.TestCase):
    """B's aflow over A's on a packed page (pack.py --aflow-b, #390 step 6b): aflow_diff.py's join, drawn; the page joins
    nothing of its own."""

    def setUp(self):
        try:
            import playwright.sync_api  # noqa: F401
        except ImportError:
            self.skipTest("Playwright is not installed")
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)

    def page(self, a, b):
        from playwright.sync_api import sync_playwright
        out = self.tmp / f"o{len(list(self.tmp.glob('o*.html')))}.html"
        p = pack(a / "dflow", "--aflow", a / "aflow", "--aflow-b", b / "aflow", "-o", out)
        self.assertEqual(p.returncode, 0, p.stderr)
        if not getattr(self, "browser", None):   # one Playwright and one browser a test: its sync API starts once
            pw = sync_playwright().start()
            self.addCleanup(pw.stop)
            try:
                self.browser = pw.chromium.launch()
            except Exception as e:
                self.skipTest(f"no headless Chromium: {e}")
            self.addCleanup(self.browser.close)
            self.errors = []
        page = self.browser.new_page(viewport={"width": 1400, "height": 4000})   # every lane on screen, a mesh run's too
        page.on("pageerror", lambda e: self.errors.append(str(e)))
        page.goto(out.as_uri())
        page.wait_for_function("document.getElementById('notes').textContent.includes(\"B's aflow\")", timeout=30000)
        return page

    def diff(self, a, b):
        p = subprocess.run([sys.executable, str(HERE.parents[1] / "trace" / "aflow_diff.py"), str(a / "aflow"),
                            str(b / "aflow"), "--json", "--pairs"], capture_output=True, text=True)
        return json.loads(p.stdout)

    def test_a_run_over_itself_joins_every_item_and_has_no_divergence(self):
        run = RUNS[0]
        page = self.page(run, run)
        o = page.evaluate("OccTest.overlay()")
        self.assertFalse(o["differ"])
        self.assertIsNone(o["at"])
        for kind, k in o["kinds"].items():
            self.assertGreater(k["items"], 0, kind)
            self.assertEqual(k["joined"], k["items"], kind)   # every bank access, slot state and command, outlined
        self.assertTrue(page.is_hidden("#diverge"))
        self.assertIn("the same, within its tolerance", page.inner_text("#notes"))
        self.assertEqual(self.errors, [])

    def test_two_runs_draw_aflow_diffs_join_and_jump_to_its_first_divergence(self):
        if len(RUNS) < 2:
            self.skipTest("one run given")
        a, b = RUNS[0], RUNS[1]
        rep = self.diff(a, b)
        firsts = [r["first_divergence"] for n in rep["nodes"] for s, r in (n.get("streams") or {}).items()
                  if s in ("banks", "slots", "fires") and r.get("first_divergence")]
        if not firsts:
            self.skipTest("the two runs do not diverge")
        first = min(firsts, key=lambda f: f["a_ps"])
        page = self.page(a, b)
        o = page.evaluate("OccTest.overlay()")
        self.assertTrue(o["differ"])
        self.assertEqual((o["at"], o["atB"]), (first["a_ps"], first["b_ps"]))
        self.assertGreaterEqual(o["first"], 1)
        # the page joins what aflow_diff.py joined, no more: as many items outlined as it paired (within the drawn lanes)
        paired = sum(len(r.get("pairs", [])) for n in rep["nodes"] for s, r in (n.get("streams") or {}).items()
                     if s in ("banks", "fires"))
        joined = sum(k["joined"] for kind, k in o["kinds"].items() if kind in ("bank", "streamer"))
        self.assertEqual(joined, paired)
        # each outline is B's access the pair names, at its served edge in B's own record: never A's index read in B
        rb = ac.load(b / "aflow")
        bps = {}
        for n in rb["nodes"]:
            l2 = n["l2"]
            for i, x in enumerate(ac._banks(n["raw"]["banks"], [])):
                bps[(n["node"], i)] = ac._edge(x["served"], l2["period"], l2["phase_ps"])
        pairs = {(n["node"], ia): ib for n in rep["nodes"] for ia, ib in (n.get("streams") or {}).get("banks", {}).get("pairs", [])}
        for node, ia, at in o["banks"]:   # every outline at B's own time for the access the pair names
            self.assertEqual(at, bps[(node, pairs[(node, ia)])], (node, ia))
        crossed = [(node, ia) for node, ia, at in o["banks"] if pairs[(node, ia)] != ia]
        if not crossed:   # a join and a position would agree here: the check above cannot tell them apart
            self.skipTest("no bank pair of these runs joins two different indices")
        self.assertFalse(page.is_hidden("#diverge"))
        page.click("#diverge")
        v = page.evaluate("OccTest.view()")
        self.assertLessEqual(v["t0"], min(first["a_ps"], first["b_ps"]))
        self.assertGreaterEqual(v["t1"], max(first["a_ps"], first["b_ps"]))
        self.assertEqual(page.evaluate("OccTest.cursor()"), first["a_ps"])
        notes = page.inner_text("#notes")
        self.assertIn(f"first at {first['a_ps']} ps in A, {first['b_ps']} ps in B", notes)
        # a joined bank access's inspector names B's time
        # a joined bank access's inspector names B's interval; an unjoined one says B has none
        box = page.eval_on_selector("canvas", "c => { const r = c.getBoundingClientRect(); return [r.left, r.right]; }")
        joined_at = {(node, ia): at for node, ia, at in o["banks"]}
        seen = {"joined": False, "unjoined": False}
        for t0, t1 in ((0, max(bps.values()) + 1000), (min(first["a_ps"], first["b_ps"]) - 2000,
                                                       max(first["a_ps"], first["b_ps"]) + 2000)):
            page.evaluate(f"OccTest.show({t0}, {t1})")
            for i in page.evaluate("OccTest.items('bank')"):
                if not (box[0] + 200 < i["x"] < box[1] - 20) or i["access"] is None:
                    continue
                kind = "joined" if (i["node"], i["access"]) in joined_at else "unjoined"
                if seen[kind]:
                    continue
                page.mouse.click(i["x"], i["y"])
                text = page.inner_text("#inspector")
                if kind == "joined":
                    self.assertIn(f"In B: [{joined_at[(i['node'], i['access'])]}, ", text)
                else:
                    self.assertIn("B has no item joined to it", text)
                seen[kind] = True
        self.assertTrue(seen["joined"], "no joined bank access was clicked")
        self.assertEqual(self.errors, [])

    def edited(self, run, name, fn):
        """A copy of the run whose node 0's records fn edits: fn(stream, records) -> records, for banks and slots."""
        dst = self.tmp / name
        shutil.copytree(run, dst)
        m = json.loads((dst / "aflow" / "manifest.json").read_text())
        for stream, (st, keys) in {"banks": (ac.BANK, ac.BANK_KEYS), "slots": (ac.SLOT, ac.SLOT_KEYS)}.items():
            f = dst / "aflow" / m["nodes"][0]["streams"][stream]
            raw = f.read_bytes()
            recs = fn(stream, [dict(zip(keys, st.unpack_from(raw, o))) for o in range(0, len(raw), st.size)])
            f.write_bytes(b"".join(st.pack(*(r[k] for k in keys)) for r in recs))
        return dst

    def test_b_is_outlined_where_a_is_out_of_view_and_a_release_is_a_tick(self):
        a = RUNS[0]
        # B: A with every bank access 200 L2 clocks later, so its first bank divergence is always far from A's (#994)
        def later(stream, recs):
            if stream == "banks":
                for r in recs:
                    r["requested"] += 200
                    r["served"] += 200
            return recs
        b = self.edited(a, "later", later)
        rep = self.diff(a, b)
        page = self.page(a, b)
        # each node's first divergence in each stream: with only B's time in view (A's well outside), B's outline drawn
        checked = 0
        for n in rep["nodes"]:
            for stream, kind in (("banks", "bank"), ("fires", "streamer")):
                r = (n.get("streams") or {}).get(stream)
                f = r and r["first_divergence"]
                if not f or abs(f["b_ps"] - f["a_ps"]) < 20000:
                    continue
                page.evaluate(f"OccTest.show({f['b_ps'] - 5000}, {f['b_ps'] + 5000})")
                drawn = page.evaluate("OccTest.outlines()")
                self.assertIn([n["node"], kind, r["first_pair"][0], True], drawn, (n["node"], stream))
                checked += 1
        self.assertGreater(checked, 0, "no divergence far enough from A's to hold B's outline out of A's view")
        # a run over itself: every signal and release, a mark, joined too
        page = self.page(a, a)
        o = page.evaluate("OccTest.overlay()")
        self.assertGreater(o["marks"], 0)
        self.assertEqual(o["marksJoined"], o["marks"])

    def test_one_sided_items_are_counted_when_b_has_none_of_the_kind(self):
        a = RUNS[0]
        b = self.edited(a, "nobanks", lambda stream, recs: [] if stream == "banks" else recs)   # B: no bank access
        rep = self.diff(a, b)
        want = sum((r.get("only_a") or 0) + (r.get("only_b") or 0) for n in rep["nodes"]
                   for s, r in (n.get("streams") or {}).items() if s in ("banks", "slots", "fires"))
        self.assertGreater(want, 0)
        page = self.page(a, b)
        o = page.evaluate("OccTest.overlay()")
        self.assertEqual(o["oneSided"], want)   # A's accesses counted, though B has no bank lane to outline them on
        self.assertIn(f"; {want} item(s) only one of them has", page.inner_text("#notes"))
        self.assertEqual(self.errors, [])

    def test_a_slot_state_of_no_length_in_a_has_bs_outline(self):
        a = RUNS[0]
        # A: the first slot state that is left later made to be left on the clock it was entered (no span of A's)
        made = {}
        def instant(stream, recs):
            if stream != "slots":
                return recs
            by = {}
            for i, r in enumerate(recs):
                by.setdefault(r["slot"], []).append(i)
            for ix in by.values():
                for i, j in zip(ix, ix[1:]):
                    if recs[i]["to"] != 0 and recs[j]["clock"] > recs[i]["clock"]:
                        recs[j]["clock"] = recs[i]["clock"]
                        made["op"] = i
                        return recs
            return recs
        a2 = self.edited(a, "instant", instant)
        self.assertIn("op", made, "no slot state to shorten")
        page = self.page(a2, a)
        o = page.evaluate("OccTest.overlay()")
        self.assertGreaterEqual(o["instants"], 1)
        self.assertEqual(o["instantsJoined"], o["instants"])
        page.evaluate("OccTest.show(0, 1e9)")
        drawn = page.evaluate("OccTest.outlines()")
        node = json.loads((a2 / "aflow" / "manifest.json").read_text())["nodes"][0]["node"]   # the node edited
        self.assertEqual(sum(d[:3] == [node, "slotstate", made["op"]] for d in drawn), 1, "B's state not outlined once")
        self.assertEqual(self.errors, [])

    def test_a_node_only_one_record_has_is_counted_as_a_node(self):
        multi = next((r for r in RUNS if len(json.loads((r / "aflow" / "manifest.json").read_text())["nodes"]) > 1), None)
        if multi is None:
            self.skipTest("no mesh run given")
        b = self.tmp / "b"
        shutil.copytree(multi, b)
        m = json.loads((b / "aflow" / "manifest.json").read_text())
        m["nodes"].pop()
        (b / "aflow" / "manifest.json").write_text(json.dumps(m))
        page = self.page(multi, b)
        o = page.evaluate("OccTest.overlay()")
        self.assertEqual(o["nodesOnly"], 1)
        notes = page.inner_text("#notes")
        self.assertIn("; 1 node(s) only one of them has", notes)
        self.assertNotIn("item(s) only one of them has", notes)   # the node, not counted as an item
        self.assertEqual(self.errors, [])

    def test_pack_refuses_b_without_a_or_a_b_it_cannot_join(self):
        run = RUNS[0]
        p = pack(run / "dflow", "--aflow-b", run / "aflow", "-o", self.tmp / "x.html")
        self.assertEqual(p.returncode, 2)
        self.assertIn("give --aflow too", p.stderr)
        bad = self.tmp / "bad"
        shutil.copytree(run / "aflow", bad)
        m = json.loads((bad / "manifest.json").read_text())
        f = bad / m["nodes"][0]["streams"]["banks"]
        f.write_bytes(f.read_bytes() + b"\x00")   # not whole records: aflow_diff.py cannot read it
        p = pack(run / "dflow", "--aflow", run / "aflow", "--aflow-b", bad, "-o", self.tmp / "x.html")
        self.assertEqual(p.returncode, 2)
        self.assertIn("aflow_diff.py could not join", p.stderr)
        self.assertFalse((self.tmp / "x.html").exists())


def caused_run():
    """A run whose aflow has a bubble the banks caused (aflow_check's causes), and that report; else (None, None)."""
    sys.path.insert(0, str(HERE.parents[1] / "trace"))
    import check_report
    for run in RUNS:
        rep, _ = check_report.report("aflow_check.py", run / "aflow", ("--summary",))
        if rep and any(n.get("causes") and n["causes"]["bubbles"] for n in rep.get("summary") or []):
            return run, rep
    return None, None


@unittest.skipUnless(NODE, "node is not on PATH: the page's data layer is not run")
class CausePage(unittest.TestCase):
    """The bank causes on the page (#390 step 5b): from the checkers' report, packed (pack.py --check) and served (the
    debug server's /api/check), never computed in the page."""

    def browse(self, url, wait="aflow version", route=None):
        if not getattr(self, "browser", None):   # one browser a test: Playwright's sync API starts once
            from playwright.sync_api import sync_playwright
            pw = sync_playwright().start()
            self.addCleanup(pw.stop)
            try:
                self.browser = pw.chromium.launch()
            except Exception as e:
                self.skipTest(f"no headless Chromium: {e}")
            self.addCleanup(self.browser.close)
        page = self.browser.new_page(viewport={"width": 1400, "height": 900})
        page.on("pageerror", lambda e: self.errors.append(str(e)))
        if route:
            page.route(*route)
        page.goto(url)
        page.wait_for_function(f"document.getElementById('notes').textContent.includes({json.dumps(wait)})", timeout=30000)
        return page

    def setUp(self):
        try:
            import playwright.sync_api  # noqa: F401
        except ImportError:
            self.skipTest("Playwright is not installed")
        self.errors = []   # every page's, across a test's visits
        self.run_dir, self.rep = caused_run()   # the cause tests need one (ctest gives the merge run, which has 4)
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)

    def need_causes(self):
        if self.run_dir is None:
            self.skipTest("no run given has a bubble its banks caused (the merge run has)")

    def bubble(self):
        self.need_causes()
        n = next(n for n in self.rep["summary"] if n.get("causes") and n["causes"]["bubbles"])
        return n["node"], n["causes"]["bubbles"][0], n["causes"]

    def click(self, page, kind, pred):
        it = next((i for i in page.evaluate(f"OccTest.items({json.dumps(kind)})") if pred(i)), None)
        self.assertIsNotNone(it, f"no {kind} item drawn to click")
        page.mouse.click(it["x"], it["y"])
        return page.inner_text("#inspector")

    def test_a_packed_page_names_each_bubbles_bank_cause(self):
        self.need_causes()
        out = self.tmp / "c.html"
        p = pack(self.run_dir / "dflow", "--aflow", self.run_dir / "aflow", "--check", "-o", out)
        self.assertEqual(p.returncode, 0, p.stderr)
        node, b, causes = self.bubble()
        page = self.browse(out.as_uri())
        self.assertIn("Bank causes (aflow_check, the margin rule)", page.inner_text("#notes"))
        text = self.click(page, "streamer", lambda i: i["node"] == node and i["command"] == b["command"])
        self.assertIn(f"command {b['command']}", text)
        self.assertIn("Its bank cause:", text)
        self.assertIn(f"{b['stalls']} L2 stall clock(s)", text)
        self.assertIn(f"{b['credited_ps'] / causes['kpu_period_ps']:g} of its {b['wait']} clock(s) waited", text)
        # its credited access, opened at its clock so it is wide enough to click, names the bubble
        acc = next(a for a in self.rep_banks(node) if a["index"] in b["accesses"] and a["stalls"])
        page = self.browse(out.as_uri() + f"?ps={acc['ps']}")
        text = self.click(page, "bank", lambda i: i["node"] == node and i["access"] == acc["index"])
        self.assertIn(f"part of command {b['command']}'s bubble", text)
        self.assertEqual(self.errors, [])

    def test_a_hidden_stall_says_so(self):
        self.need_causes()
        out = self.tmp / "h.html"
        p = pack(self.run_dir / "dflow", "--aflow", self.run_dir / "aflow", "--check", "-o", out)
        self.assertEqual(p.returncode, 0, p.stderr)
        for n in self.rep["summary"]:
            if not n.get("causes"):
                continue
            credited = {i for b in n["causes"]["bubbles"] for i in b["accesses"]}
            hidden = next((a for a in self.rep_banks(n["node"]) if a["stalls"] and a["index"] not in credited), None)
            if hidden:
                break
        else:
            self.skipTest("no stall is hidden on this run")
        page = self.browse(out.as_uri() + f"?ps={hidden['ps']}")
        text = self.click(page, "bank", lambda i: i["node"] == n["node"] and i["access"] == hidden["index"])
        self.assertIn("Its stalls are hidden", text)

    def test_a_report_with_no_causes_is_not_called_no_report(self):
        # a report whose nodes give no causes (an L2 not observed has none): the page says the report gave none
        run = RUNS[0]
        out = self.tmp / "r.html"
        p = pack(run / "dflow", "--aflow", run / "aflow", "--check", "-o", out)
        self.assertEqual(p.returncode, 0, p.stderr)
        page = out.read_text(encoding="utf-8")
        head, _, rest = page.partition("<script>window.OCC_EMBED = ")
        payload, _, tail = rest.partition(";</script>")
        e = json.loads(payload)
        self.assertTrue(e["k"]["aflow"]["summary"])
        for n in e["k"]["aflow"]["summary"]:
            n.pop("causes", None)
        out.write_text(head + "<script>window.OCC_EMBED = " + json.dumps(e).replace("<", "\\u003c") + ";</script>" + tail,
                       encoding="utf-8")
        view = self.browse(out.as_uri())
        notes = view.inner_text("#notes")
        self.assertIn("The checker's report gives no bank causes for this aflow", notes)
        self.assertNotIn("No checker report beside this aflow", notes)
        self.assertEqual(self.errors, [])

    def test_without_a_report_the_page_says_its_causes_are_not_shown(self):
        out = self.tmp / "n.html"
        run = RUNS[0]   # any run: no report, no causes
        p = pack(run / "dflow", "--aflow", run / "aflow", "-o", out)
        self.assertEqual(p.returncode, 0, p.stderr)
        page = self.browse(out.as_uri())
        self.assertIn("No checker report beside this aflow", page.inner_text("#notes"))

    def test_the_debug_server_serves_the_report_and_the_page_draws_it(self):
        self.need_causes()
        sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
        import threading
        from kpu_debug.server import make_server
        root = self.tmp / "root"
        root.mkdir()
        for d in ("dflow", "aflow"):   # copied, not linked: the server confines its files, symlinks resolved, to the root
            shutil.copytree(self.run_dir / d, root / "run" / d)
        srv = make_server(root, 0, poll=60)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        port = srv.server_address[1]
        node, b, _ = self.bubble()
        page = self.browse(f"http://127.0.0.1:{port}/view/occupancy/index.html?bundle=/files/run/dflow/",
                           wait="Bank causes")
        self.assertFalse(page.is_hidden("#checks"))   # the invariants panel, served too
        self.assertRegex(page.inner_text("#checksum"), r"aflow (PASS|\d+ violation)")
        text = self.click(page, "streamer", lambda i: i["node"] == node and i["command"] == b["command"])
        self.assertIn("Its bank cause:", text)
        self.assertEqual(self.errors, [])

    def test_a_served_report_of_another_state_than_the_page_read_is_not_shown(self):
        self.need_causes()
        sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
        import threading
        from kpu_debug.server import make_server
        root = self.tmp / "root"
        root.mkdir()
        for d in ("dflow", "aflow"):
            shutil.copytree(self.run_dir / d, root / "run" / d)
        srv = make_server(root, 0, poll=60)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        port = srv.server_address[1]
        # the state the page took before it read the run is not the report's: as if the run was rewritten in between
        other = ("**/api/state*", lambda r: r.fulfill(status=200, content_type="application/json",
                                                     body=json.dumps({"state": "an-earlier-state"})))
        page = self.browse(f"http://127.0.0.1:{port}/view/occupancy/index.html?bundle=/files/run/dflow/",
                           wait="The run changed after this page read it", route=other)
        self.assertNotIn("Bank causes", page.inner_text("#notes"))
        self.assertTrue(page.is_hidden("#checks"))
        self.assertEqual(self.errors, [])

    def rep_banks(self, node):
        """The node's bank accesses, each with its index and its served clock in ps (the page's axis)."""
        rec = ac.load(self.run_dir / "aflow")
        n = next(x for x in rec["nodes"] if x["node"] == node)
        l2 = n["l2"]
        return [{**a, "index": i, "ps": ac._edge(a["served"], l2["period"], l2["phase_ps"])}
                for i, a in enumerate(ac._banks(n["raw"]["banks"], []))]


class PackedPage(unittest.TestCase):
    """A packed page (pack.py --aflow) in a headless Chromium, from a file: the same aflow lanes the served page draws."""

    def test_a_packed_page_draws_the_aflow_with_no_server(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("Playwright is not installed")
        run = RUNS[0]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "v.html"
            p = pack(run / "dflow", "--aflow", run / "aflow", "-o", out)
            self.assertEqual(p.returncode, 0, p.stderr)
            # what the lanes code draws from the whole record, for the counts the page's notes state
            whole = lanes(run)
            banks = sum(1 for l in whole["lanes"] if l["kind"] == "bank")
            slots = sum(1 for l in whole["lanes"] if l["kind"] == "slotstate")
            with sync_playwright() as pw:
                try:
                    browser = pw.chromium.launch()
                except Exception as e:
                    self.skipTest(f"no headless Chromium: {e}")
                page = browser.new_page(viewport={"width": 1400, "height": 900})
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(out.as_uri())
                page.wait_for_function("document.getElementById('notes').textContent.includes('aflow version')",
                                       timeout=20000)
                self.assertEqual(errors, [])
                self.assertEqual(page.inner_text("#err"), "")
                notes = page.inner_text("#notes")
                self.assertIn(f": {banks} L2 bank lanes, {slots} L2 slot lanes", notes)
                self.assertIn("Packed: the aflow's", notes)
                self.assertIn("pes", notes)
                self.assertFalse(page.is_disabled("#fold"))
                self.assertTrue(page.is_hidden("#checks"))   # no --check: no panel
                browser.close()

    def test_the_panel_lists_no_note_as_a_violation_and_names_what_was_not_checked(self):   # CodeRabbit on #986
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("Playwright is not installed")
        run = RUNS[0]
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        tmp = Path(td.name)
        out = tmp / "k.html"
        p = pack(run / "dflow", "--aflow", run / "aflow", "--check", "-o", out)
        self.assertEqual(p.returncode, 0, p.stderr)
        html = out.read_text(encoding="utf-8")
        m = re.search(r"window\.OCC_EMBED = (.*?);</script>", html, re.S)
        embed = json.loads(m.group(1))
        # 25 A1 violations on node 0: the 20 kept, and aflow_check's note of the 5 it left out
        kept = [{"invariant": "A1", "node": 0, "message": f"row {i} at {i}", "clock": i, "domain": "kpu"} for i in range(20)]
        note = {"invariant": "A1", "node": 0, "message": "... and 5 more", "clock": None, "domain": None}
        cases = {
            "capped": {"aflow": {"passed": False, "checked": ["A1"], "not_checked": [], "total": 25, "violations": kept + [note]},
                       "dflow": None, "errors": []},
            "skipped": {"aflow": {"passed": True, "checked": ["A0"], "total": 0, "violations": [],
                                  "not_checked": ["A19: the record carries no schedule map"]}, "dflow": None, "errors": []},
        }
        got = {}
        with sync_playwright() as pw:
            try:
                browser = pw.chromium.launch()
            except Exception as e:
                self.skipTest(f"no headless Chromium: {e}")
            page = browser.new_page(viewport={"width": 1400, "height": 900})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            for name, k in cases.items():
                embed["k"] = k
                f = tmp / f"{name}.html"
                f.write_text(html[:m.start(1)] + json.dumps(embed).replace("<", "\\u003c") + html[m.end(1):], encoding="utf-8")
                page.goto(f.as_uri())
                page.wait_for_function("document.getElementById('notes').textContent.includes('aflow version')",
                                       timeout=20000)
                got[name] = (page.inner_text("#checksum"), page.locator("#checklist button").count())
            self.assertEqual(errors, [])
            browser.close()
        summary, buttons = got["capped"]
        self.assertEqual(buttons, 20)                 # the note is no button
        self.assertIn("aflow 25 violation(s)", summary)
        self.assertIn("5 not listed", summary)
        summary, buttons = got["skipped"]
        self.assertEqual(buttons, 0)
        self.assertIn("PASS on what it checked", summary)
        self.assertIn("aflow not checked: A19: the record carries no schedule map", summary)

    def test_the_invariants_panel_opens_each_violations_clock(self):   # #390 step 4c
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("Playwright is not installed")
        run = RUNS[0]
        with tempfile.TemporaryDirectory() as td:
            breakable(self, run, 21)
            ev, ev_ps = broken(run, Path(td), events=21, far_slot=True)
            out = Path(td) / "v.html"
            p = pack(Path(td) / "dflow", "--aflow", Path(td) / "aflow", "--check", "-o", out)
            self.assertEqual(p.returncode, 0, p.stderr)
            k = json.loads(re.search(r"window\.OCC_EMBED = (.*?);</script>", out.read_text(encoding="utf-8"), re.S).group(1))["k"]
            first = next(v for v in k["aflow"]["violations"] if v["clock"] is not None)
            m = json.loads((Path(td) / "aflow" / "manifest.json").read_text(encoding="utf-8"))
            l2 = next(n for n in m["nodes"] if n["node"] == first["node"])["l2"]
            want = ac._edge(first["clock"], l2["kpu_period"] if first["domain"] == "kpu" else l2["period"],
                            l2["kpu_phase_ps"] if first["domain"] == "kpu" else l2["phase_ps"])
            with sync_playwright() as pw:
                try:
                    browser = pw.chromium.launch()
                except Exception as e:
                    self.skipTest(f"no headless Chromium: {e}")
                page = browser.new_page(viewport={"width": 1400, "height": 900})
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(out.as_uri())
                page.wait_for_function("document.getElementById('notes').textContent.includes('aflow version')",
                                       timeout=20000)
                self.assertFalse(page.is_hidden("#checks"))
                self.assertTrue(page.evaluate("document.getElementById('checks').open"))
                summary = page.inner_text("#checksum")
                self.assertRegex(summary, r"aflow \d+ violation\(s\).*dflow \d+ violation\(s\)")
                # the counts are the checkers' totals: 21 T violations, 20 of them kept and listed
                self.assertEqual(k["dflow"]["counts"]["T"], 21)
                self.assertEqual(len([v for v in k["dflow"]["violations"] if v["invariant"] == "T"]), 20)
                listed = [v for v in k["aflow"]["violations"] if not re.fullmatch(r"\.\.\. and \d+ more", v["message"])]
                unlisted = k["aflow"]["total"] - len(listed) + 1
                self.assertIn(f"dflow {sum(k['dflow']['counts'].values())} violation(s)", summary)
                self.assertIn(f"{unlisted} not listed", summary)
                buttons = page.query_selector_all("#checklist button")
                self.assertEqual(len(buttons), len(k["aflow"]["violations"]) + len(k["dflow"]["violations"]))
                # the first aflow violation that names a clock: the view opens there, marked
                i = k["aflow"]["violations"].index(first)
                buttons[i].click()
                self.assertEqual(page.evaluate("OccTest.cursor()"), want)
                # the dflow violation that names the broken event: its start
                j = len(k["aflow"]["violations"]) + [v["event"] for v in k["dflow"]["violations"]].index(ev)
                buttons[j].click()
                self.assertEqual(page.evaluate("OccTest.cursor()"), ev_ps)
                # one that names neither is listed, with nothing to open
                none = [n for n, v in enumerate(k["aflow"]["violations"]) if v["clock"] is None]
                if none:
                    self.assertTrue(buttons[none[0]].is_disabled())
                # one past the run's end (the slot operation's A0): the whole run, unmarked
                far = next(n for n, v in enumerate(k["aflow"]["violations"])
                           if v["invariant"] == "A0" and v["domain"] == "l2" and v["clock"] == 10 ** 8)
                buttons[far].click()
                self.assertIsNone(page.evaluate("OccTest.cursor()"))
                self.assertEqual(page.evaluate("OccTest.view().t0"), 0)
                # a replacement aflow takes the panel down: its buttons were the old aflow's clocks
                try:
                    page.set_input_files("#pickf", str(run / "aflow"))
                except Exception as e:
                    self.skipTest(f"cannot pick a folder here: {e}")
                page.wait_for_function("document.getElementById('checks').hidden", timeout=10000)
                self.assertEqual(errors, [])
                browser.close()

    def test_an_overlays_refusal_stays_when_the_aflow_loads(self):   # CodeRabbit on #983
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest("Playwright is not installed")
        run = RUNS[0]
        with tempfile.TemporaryDirectory() as td:
            v6 = Path(td) / "v6"   # a B the page cannot join to A: version 6's columns are not in it
            shutil.copytree(run / "dflow", v6)
            m = json.loads((v6 / "manifest.json").read_text(encoding="utf-8"))
            m["version"] = 6
            (v6 / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
            out = Path(td) / "v.html"
            p = pack(run / "dflow", "--overlay", v6, "--aflow", run / "aflow", "-o", out)
            self.assertEqual(p.returncode, 0, p.stderr)
            with sync_playwright() as pw:
                try:
                    browser = pw.chromium.launch()
                except Exception as e:
                    self.skipTest(f"no headless Chromium: {e}")
                page = browser.new_page(viewport={"width": 1400, "height": 900})
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(out.as_uri())
                page.wait_for_function("document.getElementById('notes').textContent.includes('aflow version')",
                                       timeout=20000)
                self.assertNotEqual(page.inner_text("#err").strip(), "", "B's refusal was cleared by the aflow's load")
                self.assertEqual(errors, [])
                browser.close()


if __name__ == "__main__":
    RUNS[:] = [Path(a) for a in sys.argv[1:] if Path(a).is_dir()]
    if not RUNS:
        sys.exit(__doc__)
    unittest.main(argv=[sys.argv[0]] + [a for a in sys.argv[1:] if not Path(a).is_dir()])
