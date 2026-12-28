#!/usr/bin/env python3
"""
Self-test of the resource-occupancy viewer on a mesh program's record (.dflow version 7: a csp 2 run's
dflow/; the one-format migration's M3d-1). Its data layer runs in Node on the record, against this
script's own reading of the same files.

Usage: python3 test_viewer_v7.py <run dir's dflow/> [<a version-6 timed .dflow>]

The version-6 record, when given, is only the other side of a join the page must refuse.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
V7 = V6 = None
NODE_SLOT = 1 << 32
TX = {0, 1, 2, 3, 4, 10, 11, 12}          # the transactions: DMA ... DRAIN, MESH, VECTOR, COMBINE
L3, L2 = 1, 2

HARNESS = r"""
const fs = require("fs"), path = require("path");
eval(fs.readFileSync(process.argv[2], "utf8"));
const C = globalThis.OccCore;
function files(dir) {
  const m = JSON.parse(fs.readFileSync(path.join(dir, "manifest.json"), "utf8")), out = { "manifest.json": fs.readFileSync(path.join(dir, "manifest.json"), "utf8") };
  for (const t of Object.values(m.tables)) { const b = fs.readFileSync(path.join(dir, t.file)); out[t.file] = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); }
  return out;
}
const out = {};
const r = C.parse(files(process.argv[3]));
out.n = r.n; out.cycles = r.cycles; out.unit = r.unit; out.level = r.level;
out.process_lanes = r.lanes.filter(l => l.kind === "process").map(l => [l.name, l.proc, l.items]);
out.slot_lanes = r.lanes.filter(l => l.kind !== "process").map(l => [l.name, l.items.map(h => [h.tile, h.from, h.to, h.ev, h.read, h.until])]);
out.notes = r.notes || [];
const J = C.join(r, r);
out.self = { matched: J.matched, onlyA: J.onlyA, onlyB: J.onlyB, first: J.first };
out.mixed = undefined;
// Versions 7 and 8 join, either way round: 8 adds only the causes (CodeRabbit on #1029).
const relabel = v => Object.assign({}, r, { m: Object.assign({}, r.m, { version: v }) });
out.cross = [[7, 8], [8, 7]].map(([a, b]) => { try { return C.join(relabel(a), relabel(b)).matched; } catch (e) { return String(e.message); } });
if (process.argv[4]) try { C.join(r, C.parse(files(process.argv[4]))); out.mixed = null; } catch (e) { out.mixed = String(e.message); }
const bad = files(process.argv[3]), m = JSON.parse(bad["manifest.json"]);
m.version = 9; bad["manifest.json"] = JSON.stringify(m);
try { C.parse(bad); out.v9 = null; } catch (e) { out.v9 = String(e.message); }
process.stdout.write(JSON.stringify(out));
"""


def core_script():
    page = (HERE / "index.html").read_text(encoding="utf-8")
    m = re.search(r'<script id="occ-core">(.*?)</script>', page, re.S)
    assert m, "index.html has no occ-core script"
    return m.group(1)


def write_bundle(d, end_ps, events):
    """A minimal version-7 bundle: one operand A of two tiles, a step per event, one lane per event's kind."""
    d.mkdir(parents=True, exist_ok=True)
    none = (1 << 64) - 1
    n = len(events)

    def table(name, cols):
        rows = len(next(iter(cols.values()))[1])
        buf, out, off = bytearray(), [], 0
        for c, (dt, vals) in cols.items():
            f = {"u64": "Q", "u32": "I", "u8": "B"}[dt]
            b = struct.pack(f"<{rows}{f}", *vals)
            out.append({"name": c, "dtype": dt, "offset": off})
            buf += b
            off += len(b)
            while off % 8:
                buf += b"\0"
                off += 1
        (d / f"{name}.bin").write_bytes(bytes(buf))
        return {"file": f"{name}.bin", "rows": rows, "columns": out}

    tables = {
        "tiles": table("tiles", {"operand": ("u32", [0, 0]), "ti": ("u32", [0, 1]), "tj": ("u32", [0, 0])}),
        "steps": table("steps", {"kind": ("u8", [0] * n), "process": ("u8", [0] * n), "node": ("u32", [0] * n),
                                 "tile": ("u32", [e[1] for e in events]), "line": ("u32", list(range(1, n + 1)))}),
        "events": table("events", {
            "id": ("u64", list(range(n))), "parent": ("u64", [none] * n), "action": ("u64", list(range(n))),
            "src_addr": ("u64", [none if e[4] is None else e[4] for e in events]),
            "dst_addr": ("u64", [none if e[5] is None else e[5] for e in events]),
            "tile": ("u32", [e[1] for e in events]), "lane": ("u32", [e[0] for e in events]),
            "row": ("u32", [0xFFFFFFFF] * n), "beat": ("u32", [0xFFFFFFFF] * n),
            "kind": ("u8", [e[0] for e in events]), "process": ("u8", [0 if e[0] == 0 else 1 for e in events]),
            "src": ("u8", [e[2] for e in events]), "dst": ("u8", [e[3] for e in events]),
            "cycle": ("u64", [e[6] for e in events]), "end": ("u64", [e[7] for e in events])}),
    }
    m = {"format": "kpu-dflow", "version": 7, "level": "L-CA", "producer": "test", "program": {"name": "early"},
         "processes": ["dma", "bm", "str", "cf"], "operands": [{"name": "A"}],
         "lanes": [{"block": "d/mc[0]/dma[0]"}, {"block": "d/l3[0]/bm[0]"}],
         "time": {"unit": "ps", "end_ps": end_ps}, "tables": tables}
    (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")


def read_events(d):
    """The record's events, read here (not by the page): {column: [values]}, and the manifest."""
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    t = m["tables"]["events"]
    buf = (d / t["file"]).read_bytes()
    fmt = {"u64": "Q", "u32": "I", "u8": "B"}
    cols = {}
    for c in t["columns"]:
        f = fmt[c["dtype"]]
        cols[c["name"]] = list(struct.unpack_from(f"<{t['rows']}{f}", buf, c["offset"]))
    return m, cols, t["rows"]


class ViewerV7(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.out = None
        if NODE:
            core = cls.tmp / "core.js"
            core.write_text(core_script(), encoding="utf-8")
            h = cls.tmp / "h.js"
            h.write_text(HARNESS, encoding="utf-8")
            p = subprocess.run([NODE, str(h), str(core), str(V7), *([str(V6)] if V6 else [])], capture_output=True, text=True)
            if p.returncode:
                raise AssertionError(f"node: {p.stderr[-2000:]}")
            cls.out = json.loads(p.stdout)
        cls.m, cls.E, cls.n = read_events(V7)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        if not NODE:
            self.skipTest("Node.js is not on PATH")

    def test_it_reads_the_record_on_its_clock(self):
        self.assertIn(self.m["version"], (7, 8))   # 8 adds the causes (#1023)
        self.assertEqual((self.out["n"], self.out["cycles"], self.out["unit"], self.out["level"]),
                         (self.n, self.m["time"]["end_ps"], "ps", self.m["level"]))

    def test_every_transaction_sits_on_its_blocks_lane(self):
        blocks = [l["block"] for l in self.m["lanes"]]
        want = {}
        for e in range(self.n):
            if self.E["kind"][e] in TX:
                want.setdefault(blocks[self.E["lane"][e]], []).append(e)
        got = {name: items for name, _, items in self.out["process_lanes"]}
        self.assertEqual(got, want)
        for name, proc, _ in self.out["process_lanes"]:
            self.assertIn(proc, self.m["processes"], name)

    def test_each_node_has_its_own_slot_lanes(self):
        names = [n for n, _ in self.out["slot_lanes"]]
        nodes = {int(re.match(r"l[23]\[(\d+)\] slot \d+$", n).group(1)) for n in names}
        self.assertGreater(len(nodes), 1, names)   # the 2x2 run uses more than one node's slots
        self.assertEqual(len(names), len(set(names)))

    def test_holdings_open_at_a_landing_and_close_at_its_tiles_last_read(self):
        E = self.E
        none = (1 << 64) - 1
        lands, reads = {}, {}
        for e in range(self.n):
            if E["kind"][e] not in TX:
                continue
            if E["dst"][e] in (L3, L2) and E["dst_addr"][e] != none:
                lands.setdefault((E["dst"][e], E["dst_addr"][e]), []).append(e)
            if E["src"][e] in (L3, L2) and E["src_addr"][e] != none:
                reads.setdefault((E["src"][e], E["src_addr"][e]), []).append(e)
        want = {}
        end = self.m["time"]["end_ps"]
        for (layer, addr), ls in lands.items():
            ls.sort(key=lambda e: (E["end"][e], e))
            name = f"{'l3' if layer == L3 else 'l2'}[{addr // NODE_SLOT}] slot {addr % NODE_SLOT}"
            last = [None] * len(ls)
            for r in reads.get((layer, addr), []):
                # the latest landing of the read's tile that had landed by the time the read ended
                for i in range(len(ls) - 1, -1, -1):
                    if E["end"][ls[i]] <= E["end"][r] and E["tile"][ls[i]] == E["tile"][r]:
                        last[i] = max(last[i] or 0, E["end"][r])
                        break
                    if E["end"][ls[i]] <= E["end"][r] and E["tile"][ls[i]] != E["tile"][r]:
                        continue
            for i, e in enumerate(ls):
                nxt = E["end"][ls[i + 1]] if i + 1 < len(ls) else float("inf")
                to = min(last[i] if last[i] is not None else float("inf"), nxt, end)
                want.setdefault(name, []).append((E["tile"][e], E["end"][e], to, e))
        got = {name: sorted((t, f, to, ev) for t, f, to, ev, _, _ in items) for name, items in self.out["slot_lanes"]}
        self.assertEqual(got, {k: sorted(v) for k, v in want.items()})

    def test_a_slot_holds_one_tile_at_a_time(self):
        for name, items in self.out["slot_lanes"]:
            iv = sorted((f, to) for _, f, to, _, _, _ in items)
            for (f0, t0), (f1, _) in zip(iv, iv[1:]):
                self.assertLessEqual(t0, f1, f"{name}: [{f0}, {t0}) overlaps the next holding from {f1}")
            for f, to in iv:
                self.assertLessEqual(f, to, name)
                self.assertLessEqual(to, self.m["time"]["end_ps"], name)

    def test_each_holding_says_what_ended_it(self):
        # The local review of M3d-1: a holding closed at the slot's next landing said "to the record's end".
        end = self.m["time"]["end_ps"]
        seen = set()
        for name, items in self.out["slot_lanes"]:
            for _, f, to, _, read, until in items:
                seen.add(until)
                self.assertIn(until, ("read", "landing", "end"), name)
                self.assertEqual(read >= 0, until == "read", name)
                if until == "end":
                    self.assertEqual(to, end, name)
                if until == "landing":
                    self.assertLess(to, end, name)
        self.assertTrue({"read", "landing"} <= seen, seen)

    def test_a_read_that_starts_before_its_landing_is_attributed_to_it(self):
        # CodeRabbit on #793: a feed's event starts while it waits, before the load it reads has landed. Load A lands
        # in l3[0] slot 3 at 100; the feed of A starts at 50 and ends at 150; load B lands there at 300.
        d = self.tmp / "early.dflow"
        write_bundle(d, end_ps=1000, events=[
            # kind, tile, src, dst, src_addr, dst_addr, cycle, end
            (0, 0, 0, L3, None, 3, 10, 100),      # DMA: A -> l3[0]:3
            (1, 0, L3, L2, 3, 0, 50, 150),        # BLOCK_MOVE: A out of l3[0]:3, from 50 (waiting) to 150
            (0, 1, 0, L3, None, 3, 200, 300),     # DMA: B -> l3[0]:3
        ])
        js = self.tmp / "early.js"
        js.write_text(core_script() + """
const fs = require("fs"), path = require("path"), dir = process.argv[2];
const m = JSON.parse(fs.readFileSync(path.join(dir, "manifest.json"), "utf8")), f = { "manifest.json": JSON.stringify(m) };
for (const t of Object.values(m.tables)) { const b = fs.readFileSync(path.join(dir, t.file)); f[t.file] = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); }
const r = globalThis.OccCore.parse(f);
process.stdout.write(JSON.stringify(r.holds.map(h => [h.tile, h.from, h.to, h.until])));""", encoding="utf-8")
        p = subprocess.run([NODE, str(js), str(d)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        # A's holding of l3[0]:3 ends at the feed's end; the feed's copy in l2[0]:0 and B are held to the end.
        self.assertEqual(sorted(json.loads(p.stdout)), [[0, 100, 150, "read"], [0, 150, 1000, "end"], [1, 300, 1000, "end"]])

    def test_the_page_says_how_it_ends_a_holding(self):
        self.assertTrue(any("no credits" in s for s in self.out["notes"]), self.out["notes"])

    def test_a_record_joins_itself_and_not_a_version_6_one(self):
        s = self.out["self"]
        self.assertEqual((s["matched"], s["onlyA"], s["onlyB"], s["first"]), (self.n, 0, 0, -1))
        if not V6:
            self.skipTest("no version-6 record given")
        self.assertIsNotNone(self.out["mixed"])
        self.assertIn("cannot be joined", self.out["mixed"])

    def test_versions_7_and_8_join_either_way(self):
        self.assertEqual(self.out["cross"], [self.n, self.n])

    def test_another_version_is_refused(self):
        self.assertIsNotNone(self.out["v9"])   # 7 and 8 are read (8 adds the causes, #1023); a later one is not
        self.assertIn("version-9", self.out["v9"])

    def test_ps_opens_a_clock_only_on_a_picosecond_axis(self):   # #390 step 4b; CodeRabbit on #985
        page = (HERE / "index.html").read_text(encoding="utf-8")
        fn = re.search(r"  function at\(ps\) \{.*?\n  \}\n", page, re.S)
        self.assertIsNotNone(fn)
        js = self.tmp / "at.js"
        js.write_text("""
let A = null, cursor = null, view = null; const draw = () => {}; const fit = () => {};
""" + fn.group(0) + """
const out = {};
for (const [k, unit, ps] of [["ps", "ps", "500"], ["blank", "ps", " "], ["empty", "ps", ""], ["past", "ps", "2000"],
                             ["cycles", "cycles", "500"]]) {
  A = { cycles: 1000, unit }; cursor = null;
  at(ps);
  out[k] = cursor;
}
process.stdout.write(JSON.stringify(out));""", encoding="utf-8")
        p = subprocess.run([NODE, str(js)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), {"ps": 500, "blank": None, "empty": None, "past": None, "cycles": None})

    def test_a_served_record_loads_and_a_pick_made_meanwhile_wins(self):
        # The debug server opens it as index.html?bundle=<url> (M3d-1). A folder picked while the served record
        # loads is the one shown, and a superseded load's failure is not reported.
        page = (HERE / "index.html").read_text(encoding="utf-8")
        fn = re.search(r"  async function openServed\(v\) \{.*?\n  \}\n", page, re.S)
        self.assertIsNotNone(fn)
        js = self.tmp / "served.js"
        js.write_text("""
const gen = { a: 0, b: 0, f: 0 }; const loaded = []; let failed = "";
const fail = m => { failed = m; };
let F = null;
const load = (files, which) => { loaded.push([Object.keys(files).sort(), which]); if (which === "a") F = null; };   // as the page   // the aflow drawn: loadAflow sets it, and openServed names its folder for the array links (#390 step 4b)
const aflows = []; const loadAflow = files => { aflows.push(Object.keys(files).sort()); F = {}; };   // the aflow beside (#390 step 3)
const ats = []; const at = ps => ats.push(ps);
const checked = []; const showChecks = k => checked.push(k);   // the checkers' report, from /api/check (#390 step 5b)
const checks = [];   // ?ps= opens the view at a clock (#390 step 4b)
const aflowManifest = JSON.stringify({ nodes: [{ streams: { rows: "node0.rows", odd: "../y.rows", deep: "a/b.rows" } }] });
const location = { href: "http://h/view/occupancy/index.html?ps=1234", origin: "http://h", search: "?ps=1234" };
const manifest = JSON.stringify({ tables: { events: { file: "events.bin" }, odd: { file: "../x.bin" } } });
let release; const gate = new Promise(r => { release = r; });
let mode = "ok";
async function fetch(url) {
  await gate;
  if (mode === "fail") return { ok: false, status: 500 };
  if (mode === "noaflow" && String(url).includes("/aflow/")) return { ok: false, status: 404 };
  if (String(url).startsWith("/api/check?")) {
    checks.push(String(url));
    return mode === "nocheck" ? { ok: false, status: 404 } : { ok: true, json: async () => ({ aflow: { summary: [] } }) };
  }
  const text = String(url).endsWith("/aflow/manifest.json") ? aflowManifest : manifest;
  return { ok: true, text: async () => text, arrayBuffer: async () => new ArrayBuffer(1) };
}
""" + fn.group(0) + """
(async () => {
  let p = openServed("/files/run/dflow/"); release(); await p;
  const first = JSON.parse(JSON.stringify(loaded)), firstAflow = JSON.parse(JSON.stringify(aflows));
  const firstAt = ats.slice(), base = F && F.base;
  const firstCheck = { asked: checks.slice(), shown: checked.slice() };
  loaded.length = 0; aflows.length = 0; checks.length = 0; checked.length = 0;
  mode = "nocheck";       // a server with no /api/check: the page shows no report, and the load still succeeds
  await openServed("/files/run/dflow/");
  const nocheck = { loaded: loaded.length, aflows: aflows.length, shown: checked.slice(), failed };
  loaded.length = 0; aflows.length = 0; checks.length = 0; checked.length = 0;
  mode = "noaflow";       // a run with no aflow/ beside its dflow/: no aflow, and no error
  await openServed("/files/run/dflow/");
  const bare = { loaded: loaded.length, aflows: aflows.length, failed, asked: checks.length };
  loaded.length = 0;
  mode = "fail";          // the next load fails (HTTP 500) ...
  p = openServed("/files/run/dflow/");
  gen.a++;                // ... after the user picks a folder
  await p;
  const superseded = failed;
  await openServed("http://elsewhere/dflow/");
  process.stdout.write(JSON.stringify({ first, firstAflow, firstAt, base, firstCheck, nocheck, bare, after: loaded, afterAflow: aflows, superseded, failed }));
})();""", encoding="utf-8")
        p = subprocess.run([NODE, str(js)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        out = json.loads(p.stdout)
        self.assertEqual(out["first"], [[["events.bin", "manifest.json"], "a"]])   # never a path outside the bundle
        # the aflow beside it, its stream files by name only (#390 step 3)
        self.assertEqual(out["firstAflow"], [["manifest.json", "node0.rows"]])
        # the page's ?ps= opens the view there, and the aflow's folder is named for the array page's links (#390 step 4b)
        self.assertEqual(out["firstAt"], ["1234"])
        self.assertEqual(out["base"], "/files/run/aflow/")
        # the checkers' report on it, from the debug server (#390 step 5b): asked for by its bundle, and shown
        self.assertEqual(out["firstCheck"], {"asked": ["/api/check?bundle=%2Ffiles%2Frun%2Fdflow%2F"],
                                             "shown": [{"aflow": {"summary": []}}]})
        # a server that has none: the page is told there is no report, and the load is not failed
        self.assertEqual(out["nocheck"], {"loaded": 1, "aflows": 1, "shown": [None], "failed": ""})
        # no aflow beside it: no report is asked for (the causes are the aflow's)
        self.assertEqual(out["bare"], {"loaded": 1, "aflows": 0, "failed": "", "asked": 0})
        self.assertEqual(out["after"], [])
        self.assertEqual(out["afterAflow"], [])
        self.assertEqual(out["superseded"], "")               # the superseded failure says nothing
        self.assertIn("this page's server", out["failed"])   # a foreign URL is refused


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    V7 = Path(sys.argv[1]).resolve()
    V6 = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
    sys.argv = sys.argv[:1]
    unittest.main(verbosity=2)
