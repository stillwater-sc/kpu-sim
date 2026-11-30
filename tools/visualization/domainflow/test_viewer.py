#!/usr/bin/env python3
"""
Headless test for the domain-flow viewer and pack.py (docs/plans/domain-flow-debugger.md step 3).

Usage: python3 test_viewer.py <bundle.dflow> [<bundle.dflow> ...]

For each bundle:
  - pack.py embeds it, and refuses a non-bundle with exit 2;
  - the viewer accepts the version the writer writes;
  - when Node.js is on PATH: both page scripts parse, and the viewer's data layer (the
    <script id="dflow-core"> block, which has no DOM) is RUN on the bundle. What it reads at sample
    steps -- each step's fields, its program position, and every L3 slot's residency -- must equal
    the bundle read independently here, through dflow_check.load. That is what the page renders.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "trace"))
import dflow_check  # noqa: E402

BUNDLES = []
NODE = shutil.which("node")


def find_chrome():
    # A headless Chrome for the layout check: $CHROME, one on PATH, or Playwright's download.
    if os.environ.get("CHROME"):
        return os.environ["CHROME"]
    for name in ("chrome-headless-shell", "chromium", "chromium-browser", "google-chrome"):
        if shutil.which(name):
            return shutil.which(name)
    found = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))
    return found[-1] if found else None


CHROME = find_chrome()

# Steps the packed page through its run (as play does, one render per step) and records every
# element's box; prints the ones whose position or size changed.
LAYOUT_PROBE = r"""<script>
addEventListener("load", () => setTimeout(() => {
  const jump = document.getElementById("jump"), n = +document.getElementById("scrub").max + 1;
  const els = [...document.querySelectorAll("#viewer [id], #viewer .panel, #viewer .station, #viewer .slot, #viewer .col, #viewer .ln")]
    .filter(e => !["ribbon", "scrub"].includes(e.id));
  const key = e => e.id || (e.className + ":" + [...e.parentNode.children].indexOf(e) + "<" + (e.parentNode.id || e.parentNode.className));
  const span = new Map(), steps = [];
  for (let s = 0; s < n; s += Math.max(1, Math.floor(n / 400))) steps.push(s);
  for (const s of steps) {
    jump.value = s; jump.dispatchEvent(new Event("change"));
    for (const e of els) {
      const r = e.getBoundingClientRect(), k = key(e), v = [r.x, r.y, r.width, r.height].map(Math.round);
      if (!span.has(k)) span.set(k, { lo: v.slice(), hi: v.slice() });
      const x = span.get(k);
      for (let i = 0; i < 4; i++) { x.lo[i] = Math.min(x.lo[i], v[i]); x.hi[i] = Math.max(x.hi[i], v[i]); }
    }
  }
  const moved = [...span].filter(([, x]) => x.lo.some((v, i) => v !== x.hi[i])).map(([k]) => k);
  const pre = document.createElement("pre");
  pre.id = "layout-result";
  pre.textContent = JSON.stringify({ steps: steps.length, moved });
  document.body.appendChild(pre);
}, 200));
</script>"""
NONE8, NONE64 = 0xFF, 0xFFFFFFFFFFFFFFFF
RES_RETAINED, HAS_PLACE, HAS_L2, STAGES = 4, 8, 32, 64

HARNESS = r"""
const fs = require("fs"), path = require("path");
const [core, dir, stepsArg] = process.argv.slice(2);
eval(fs.readFileSync(core, "utf8"));
const files = { "manifest.json": fs.readFileSync(path.join(dir, "manifest.json"), "utf8") };
for (const t of Object.values(JSON.parse(files["manifest.json"]).tables)) {
  const b = fs.readFileSync(path.join(dir, t.file));
  files[t.file] = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
}
const C = globalThis.DflowCore, R = C.parse(files), out = { n: R.n, steps: {} };
for (const s of JSON.parse(stepsArg)) {
  const slots = [];
  for (let sl = 0; sl < R.cap; sl++) slots.push(C.slotAt(R, sl, s));
  const t = R.steps.tile[s], val = v => v && { k: v.k, step: v.step, chan: v.chan, h: v.h, w: v.w, head: Array.from(v.data.slice(0, 4)), n: v.data.length,
    element: v.element, out: v.mask ? v.mask.reduce((a, x) => a + (x ? 0 : 1), 0) : 0, expected: v.expected ? Array.from(v.expected.slice(0, 4)) : null };
  out.steps[s] = { step: C.step(R, s), position: C.position(R, s), slots,
                   value: R.snap ? val(C.valueAt(R, t, s)) : null, final: R.snap ? val(C.finalOf(R, t)) : null,
                   legs: C.legs(R, s), proximity: C.proximity(R, t), nextSlotBound: C.nextSlotBound(R, s),
                   contents: C.contentsAt(R, s), call: C.callAt(R, s), last: C.lastCallAt(R, s),
                   nextChainStart: C.nextChainStart(R, s), nextChainEnd: C.nextChainEnd(R, s) };
}
out.lb = R.lb;
out.level = R.level; out.cycles = R.cycles; out.events = R.events ? R.events.rows : null;
out.minor = R.minor; out.l3Words = R.l3Words;
// Where the derivation puts a tile, at every step a snapshot recorded it in L2 or the fabric: an
// identity check (the held counts check only how many).
out.snapIn = [];
if (R.snap) {
  const want = new Set(["l2", "cf"]);
  for (let k = 0; k < R.snapshots.rows && out.snapIn.length < 400; k++) {
    const s = R.snapshots.step[k], chan = R.m.channels[R.snapshots.chan[k]].name;
    if (s < 0 || s >= R.n || !want.has(chan)) continue;
    const c = C.contentsAt(R, s), t = R.snapshots.tile[k];
    if (!c) { out.snapIn.push({ s, chan, l2: false, cf: false }); continue; }
    out.snapIn.push({ s, chan, l2: c.l2.some(e => e.tile === t), cf: c.cf.some(e => e.tile === t) });
  }
}
if (R.lt1) {
  out.atTime = {};
  // Sample cycles, and every leg's finish (where the lane that ran it falls idle, or another starts).
  const ts = new Set([0, Math.floor(R.lt1.makespan / 3), Math.floor(R.lt1.makespan / 2), R.lt1.makespan]);
  for (let g = 0; g < R.lt1_legs.rows && ts.size < 200; g += Math.max(1, Math.floor(R.lt1_legs.rows / 150))) ts.add(R.lt1_legs.finish[g]);
  for (const t of ts) out.atTime[t] = C.actionAtTime(R, t);
}
process.stdout.write(JSON.stringify(out));
"""


def page():
    return (HERE / "index.html").read_text(encoding="utf-8")


def scripts():
    p = page()
    core = re.search(r'<script id="dflow-core">(.*?)</script>', p, re.S)
    ui = [s for s in re.findall(r"<script>(.*?)</script>", p, re.S)]
    return core.group(1) if core else None, ui


class ViewerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="dflow-viewer-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def pack(self, *args):
        return subprocess.run([sys.executable, str(HERE / "pack.py"), *args], capture_output=True, text=True)

    def test_pack_embeds_each_bundle(self):
        for b in BUNDLES:
            with self.subTest(bundle=b):
                out = self.tmp / "view.html"
                p = self.pack(str(b), "-o", str(out))
                self.assertEqual(p.returncode, 0, p.stderr)
                html = out.read_text(encoding="utf-8")
                self.assertNotIn("<!--DFLOW_EMBED-->", html)
                m = re.search(r"window\.DFLOW_EMBED = (\{.*?\});</script>", html, re.S)
                self.assertIsNotNone(m)
                payload = json.loads(m.group(1).replace("<\\/", "</"))
                manifest = json.loads(payload["manifest"])
                self.assertEqual(manifest["format"], "kpu-dflow")
                for t in manifest["tables"].values():
                    self.assertIn(t["file"], payload["bins"])

    # Elements allowed to change size while stepping, because each sits inside a fixed box and
    # moves nothing else: tables inside fixed-height scroll boxes, and a heading's own text.
    LAYOUT_CONTAINED = {"leg-table", "snap-hist", "slot-hist", "tile-title"}

    @unittest.skipUnless(CHROME, "no headless Chrome (set $CHROME)")
    def test_stepping_does_not_move_the_layout(self):
        # During play every information area keeps its size and place: text that wraps differently,
        # rows that appear, or a window scroll would make the page jump at every step.
        for b in BUNDLES:
            out = self.tmp / "view.html"
            pk = self.pack(str(b), "-o", str(out))
            self.assertEqual(pk.returncode, 0, f"{b.name}: {pk.stderr}")
            html = out.read_text(encoding="utf-8")
            i = html.rindex("</body>")
            (self.tmp / "probe.html").write_text(html[:i] + LAYOUT_PROBE + html[i:], encoding="utf-8")
            for width in (1400, 1000, 600):
                with self.subTest(bundle=b.name, width=width):
                    # --headless: a full Chrome (CI runners have one on PATH) otherwise wants a
                    # display; chrome-headless-shell accepts the flag and is headless anyway.
                    p = subprocess.run([CHROME, "--headless", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                                        f"--window-size={width},1400", "--virtual-time-budget=60000", "--dump-dom",
                                        (self.tmp / "probe.html").as_uri()], capture_output=True, text=True, timeout=180)
                    m = re.search(r'<pre id="layout-result">(.*?)</pre>', p.stdout, re.S)
                    self.assertIsNotNone(m, "the layout probe did not run: " + p.stderr[-400:])
                    got = json.loads(m.group(1).replace("&quot;", '"').replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&"))
                    self.assertGreater(got["steps"], 1)
                    self.assertEqual(sorted(set(got["moved"]) - self.LAYOUT_CONTAINED), [],
                                     f"these moved or resized while stepping at {width}px")

    def test_pack_refuses_a_non_bundle(self):
        (self.tmp / "manifest.json").write_text('{"format": "kpu-tflow"}')
        p = self.pack(str(self.tmp), "-o", str(self.tmp / "x.html"))
        self.assertEqual(p.returncode, 2)
        self.assertIn("not a kpu-dflow bundle", p.stderr)
        p = self.pack(str(self.tmp / "missing"), "-o", str(self.tmp / "x.html"))
        self.assertEqual(p.returncode, 2)

    def test_viewer_reads_the_version_the_writer_writes(self):
        accepted = re.search(r"const VERSIONS = \[([\d, ]+)\]", page())
        self.assertIsNotNone(accepted)
        versions = [int(v) for v in accepted.group(1).split(",")]
        for b in BUNDLES:
            written = json.loads((Path(b) / "manifest.json").read_text(encoding="utf-8"))["version"]
            self.assertIn(written, versions)

    # Interpolations in HTML that are not escaped, each reviewed: numbers the page computes or reads
    # as checked integers, its own constants and class names, and pieces built only from escaped
    # or numeric parts. A new raw interpolation fails the scan below until it is escaped or added
    # here after review.
    REVIEWED_RAW = {
        # Numbers: record columns (typed arrays), loop counters, counts.
        "k", "k % 4", "k + 1", "sl", "at.res", "l.leg", "l.depth", "l.value", "l.hi", "pos.line",
        "st.place.slot", "st.place.bank", "v.h", "v.w", "e.moves", "K - cells", "R.tiles.operand[t] % 4",
        "r", "lineW + 2", "w", "L.lane", "Math.round(100 * f)",
        # Page constants and conditionals over them.
        "a", 'R.banks > 1 ? "s" : ""', 'live ? "live" : ""', 'R.residency.flags[at.res] & C.RES_RETAINED ? " retained" : ""',
        'now ? "<b>this step</b>" : `latest: step ${fmt(call.step)}`',
        # Built only from escaped or numeric pieces just above the statement that writes them.
        "shape", "mv", "rtxt", "ops", "cls", "extra", "close", "inc", "arr", "dr",
        'st < R.n ? esc(R.m.kinds[R.steps.kind[st]]) : ""',
        'st < R.n ? `<button data-go="${st}">go</button>` : ""',
        'reach ? `<button data-go="${X.open[r]}">go</button>` : ""',
        'l.process ? `${esc(l.process)} lane ${l.lane}` : "none (credit)"',
        # Inside a key/value pair that is escaped where it is written (esc(b)).
        "R.lt1.bound.atol", "R.lt1.bound.rtol",
    }
    SAFE_CALL = re.compile(r"^(esc|fmt|chip|list|kvHtml)\(")

    @staticmethod
    def interpolations(st):
        out, i = [], 0
        while (j := st.find("${", i)) >= 0:
            d, k = 0, j + 2
            while k < len(st) and not (st[k] == "}" and d == 0):
                d += st[k] == "{"
                d -= st[k] == "}"
                k += 1
            out.append(st[j + 2:k].strip())
            i = k + 1
        return out

    def html_statements(self):
        # Every statement that writes HTML: an innerHTML assignment, the move string (mv) and the
        # chip helper, whose results are written as HTML.
        # A statement runs to the first ';' at bracket depth 0, so a multi-line arrow body inside
        # an innerHTML assignment is scanned whole (the first ';' would stop inside it).
        html = page()
        stmts = [self.statement_at(html, m.start()) for m in re.finditer(r"innerHTML\s*=|const mv = ", html)]
        stmts += re.findall(r"function chip\(.*?\n  \}", html, re.S)
        stmts += re.findall(r"const kvHtml = .*?;\n", html, re.S)
        return stmts

    @staticmethod
    def statement_at(text, i):
        depth, j = 0, i
        while j < len(text):
            c = text[j]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            elif c == ";" and depth == 0:
                return text[i:j + 1]
            j += 1
        return text[i:]

    def test_every_bundle_string_written_as_html_is_escaped(self):
        # A packed page is shared, and a bundle is untrusted input: a name like <img onerror=...>
        # written raw would run script in the viewer. Every ${...} in a statement that writes HTML
        # must be escaped (esc, or a helper that escapes), or be a reviewed safe expression.
        stmts = self.html_statements()
        self.assertGreater(len(stmts), 10)
        for st in stmts:
            for e in self.interpolations(st):
                if self.SAFE_CALL.match(e) or e in self.REVIEWED_RAW:
                    continue
                self.fail(f"unescaped interpolation in HTML: ${{{e[:100]}}} -- escape it or review it into REVIEWED_RAW")
            for m in re.finditer(r"\+\s*([A-Za-z_][\w.]*\.(?:name|kind|tile|process|from|to|place|text|what))\s*\+", st):
                self.fail(f"{m.group(1)} concatenated unescaped in: {st[:140]}")

    def test_the_trusted_helpers_escape(self):
        # SAFE_CALL trusts chip(), list() and kvHtml() to return escaped HTML: chip writes the tile name only
        # through esc(), and list() only joins what its callback (chip) returns, plus a count.
        html = page()
        body = re.search(r"function chip\(.*?\n  \}", html, re.S).group(0)
        self.assertIn("esc(C.tileName(R, t))", body)
        self.assertNotRegex(body, r"\$\{C\.tileName")
        kv = re.search(r"const kvHtml = .*?;\n", html, re.S).group(0)
        self.assertEqual(self.interpolations(kv), ["esc(a)", "esc(b)", "esc(b)"])
        lst = re.search(r"const MAX = 40, list = .*?;\n", html, re.S).group(0)
        self.assertEqual([e for e in self.interpolations(lst)], ["v.length - MAX"])
        # Each caller's extra argument is a constant, a percentage (pct, numbers only), the moves
        # mark (numbers only), or a template whose every interpolation is escaped.
        callers = re.findall(r"chip\((?:e\.tile|op|c\.tile), (.*?), (?:touched|e\.tile|call|false)", html)
        self.assertGreaterEqual(len(callers), 6)
        for extra in callers:
            ok = re.fullmatch(r'""|pct\((?:e|c)\.frac\)|e\.moves > 1 \? .*e\.moves.*: ""|l2extra\(e\)', extra) or \
                (extra.startswith("`") and all(i.startswith("esc(") for i in self.interpolations(extra)))
            self.assertTrue(ok, f"chip extra not reviewed: {extra}")
        # l2extra: a staged copy's slot and Feeds (numbers through fmt), or the moves mark.
        l2x = re.search(r"const l2extra = .*?;\n", html, re.S).group(0)
        self.assertTrue(all(i.startswith("fmt(") or i == "e.moves" for i in self.interpolations(l2x)),
                        self.interpolations(l2x))
        pct = re.search(r"const pct = .*?;\n", html, re.S).group(0)
        self.assertEqual(self.interpolations(pct), ["Math.round(100 * f)"])

    @unittest.skipUnless(NODE, "Node.js is not on PATH")
    def test_parse_refuses_a_non_integer_geometry(self):
        core, _ = scripts()
        b = self.tmp / "hostile.dflow"
        shutil.copytree(BUNDLES[0], b)
        m = json.loads((b / "manifest.json").read_text(encoding="utf-8"))
        m["machine"]["l3"] = "17<img src=x onerror=alert(1)>"
        (b / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        (self.tmp / "core.js").write_text(core, encoding="utf-8")
        (self.tmp / "harness.js").write_text(HARNESS, encoding="utf-8")
        p = subprocess.run([NODE, str(self.tmp / "harness.js"), str(self.tmp / "core.js"), str(b), "[0]"],
                           capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("machine.l3", p.stderr)

    @unittest.skipUnless(NODE, "Node.js is not on PATH")
    def test_scripts_parse(self):
        core, ui = scripts()
        self.assertIsNotNone(core)
        for i, src in enumerate([core] + ui):
            f = self.tmp / f"s{i}.js"
            f.write_text(src, encoding="utf-8")
            p = subprocess.run([NODE, "--check", str(f)], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)

    @unittest.skipUnless(NODE, "Node.js is not on PATH")
    def test_the_page_decodes_every_element_type_as_the_checker_does(self):
        # Version 6: every byte pattern of the one-byte types, and a spread of the wider ones.
        core, _ = scripts()
        (self.tmp / "core.js").write_text(core, encoding="utf-8")
        data = {"int8": bytes(range(256)), "fp8_e4m3": bytes(range(256)), "fp8_e5m2": bytes(range(256)),
                "fp16": b"".join(struct.pack("<H", h) for h in range(0, 65536, 97)),
                "bf16": b"".join(struct.pack("<H", h) for h in range(0, 65536, 97)),
                "int32": struct.pack("<5i", 0, -1, 2**31 - 1, -2**31, 12345),
                "fp32": struct.pack("<4f", 1.5, -0.0, 3.4e38, 1e-40)}
        js = ("const fs = require('fs'); eval(fs.readFileSync(process.argv[2], 'utf8')); const C = globalThis.DflowCore;"
              "const d = JSON.parse(process.argv[3]), out = {};"
              "for (const [el, hex] of Object.entries(d)) { const b = Uint8Array.from(Buffer.from(hex, 'hex'));"
              "  out[el] = Array.from(C.decode(el, b, 0, b.length / C.ELEMENTS[el]), x => Number.isNaN(x) ? 'nan' : x === Infinity ? 'inf' : x === -Infinity ? '-inf' : x); }"
              "process.stdout.write(JSON.stringify(out));")
        (self.tmp / "decode.js").write_text(js, encoding="utf-8")
        p = subprocess.run([NODE, str(self.tmp / "decode.js"), str(self.tmp / "core.js"),
                            json.dumps({k: v.hex() for k, v in data.items()})], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        got = json.loads(p.stdout)
        tag = lambda x: "nan" if x != x else "inf" if x == float("inf") else "-inf" if x == float("-inf") else x
        for el, raw in data.items():
            # Every one of these values is exact in float32, which the page holds them as.
            # JSON may write a large float as an integer literal: read every number back as a float.
            page = [x if isinstance(x, str) else float(x) for x in got[el]]
            self.assertEqual(page, [tag(float(x)) for x in dflow_check.decode(el, raw)], el)

    @unittest.skipUnless(NODE, "Node.js is not on PATH")
    def test_the_viewer_reads_what_the_bundle_holds(self):
        core, _ = scripts()
        (self.tmp / "core.js").write_text(core, encoding="utf-8")
        (self.tmp / "harness.js").write_text(HARNESS, encoding="utf-8")
        for b in BUNDLES:
            with self.subTest(bundle=b):
                m, T = dflow_check.load(b)
                S, X, W, L = T["steps"], T["residency"], T["where"], T["loops"]
                n = S["rows"]
                self.assertGreater(n, 0)
                sample = sorted({0, 1, n // 7, n // 3, n // 2, (2 * n) // 3, n - 2, n - 1} - {-1})
                sample = [s for s in sample if 0 <= s < n]
                # And the first, a middle and the last call, and the step before each (a Feed).
                ci = [s for s in range(n) if m["kinds"][S["kind"][s]] == "CALL"]
                if ci:
                    for s in (ci[0], ci[len(ci) // 2], ci[-1]):
                        sample += [s - 1, s]
                    sample = sorted({s for s in sample if 0 <= s < n})
                derived = self.expected_contents(m, T, sample)
                p = subprocess.run([NODE, str(self.tmp / "harness.js"), str(self.tmp / "core.js"), str(b),
                                    json.dumps(sample)], capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stderr)
                got = json.loads(p.stdout)
                self.assertEqual(got["n"], n)
                ops = [o["name"] for o in m["operands"]]
                tile = lambda t: f"{ops[T['tiles']['operand'][t]]}[{T['tiles']['ti'][t]},{T['tiles']['tj'][t]}]"
                for s in sample:
                    v = got["steps"][str(s)]
                    st = v["step"]
                    # The step's fields.
                    self.assertEqual(st["action"], s)
                    self.assertEqual(st["kind"], m["kinds"][S["kind"][s]])
                    self.assertEqual(st["tile"], tile(S["tile"][s]))
                    res = S["residency"][s]
                    self.assertEqual(st["residency"], -1 if res == NONE64 else res)
                    self.assertEqual(st["process"], None if S["process"][s] == NONE8 else m["processes"][S["process"][s]])
                    self.assertEqual(st["held"], {"dram": S["held_dram"][s], "l3": S["held_l3"][s],
                                                  "l2": S["held_l2"][s], "cf": S["held_cf"][s]})
                    if S["flags"][s] & HAS_PLACE:
                        self.assertEqual(st["place"]["slot"], S["slot"][s])
                    else:
                        self.assertIsNone(st["place"])
                    # The program position.
                    w = S["where"][s]
                    self.assertEqual(v["position"]["line"], W["line"][w])
                    loops = [(m["vars"][L["var"][W["loop_first"][w] + d]], L["value"][W["loop_first"][w] + d])
                             for d in range(W["loop_count"][w])]
                    self.assertEqual([(l["var"], l["value"]) for l in v["position"]["loops"]], loops)
                    # Every L3 slot: the residency held after step s, or freed by it.
                    cap = m["machine"]["l3"]
                    want = [{"res": -1, "held": False} for _ in range(cap)]
                    for r in range(X["rows"]):
                        o, c = X["open"][r], X["close"][r]
                        if o > s:
                            continue
                        if c == NONE64 or c > s or X["flags"][r] & RES_RETAINED:
                            want[X["slot"][r]] = {"res": r, "held": True}
                        elif c == s:
                            want[X["slot"][r]] = {"res": r, "held": False}
                    self.assertEqual(v["slots"], want, f"slots after step {s}")
                    # The tile inspector: the step tile's value after step s, and its final value.
                    if m["version"] >= 2:
                        self.assertEqual((v["value"], v["final"]), self.expected_values(T, m, S["tile"][s], s))
                    # The L-T1 overlay: this action's legs, the tile's proximity, the next slot wait.
                    if m["version"] >= 3 and m["lt1"]:
                        self.assertEqual((v["legs"], v["proximity"], v["nextSlotBound"]),
                                         self.expected_lt1(T, m, S["tile"][s], s, n))
                    else:
                        self.assertEqual((v["legs"], v["proximity"], v["nextSlotBound"]), ([], None, -1))
                    # L2 and the fabric (l2-reuse-and-fabric-pipeline-view.md step 1).
                    want = derived[s]
                    self.assertEqual(v["contents"], want["contents"], f"L2 and fabric contents after step {s}")
                    self.assertEqual(v["call"], want["call"], f"the call at step {s}")
                    self.assertEqual(v["last"], want["last"], f"the latest call at step {s}")
                    self.assertEqual((v["nextChainStart"], v["nextChainEnd"]), want["next"], f"chain navigation from {s}")
                self.assertTrue(got["lb"]["ok"], got["lb"]["why"])
                # Version 6: the record's level, its cycles to result (a timed level), its events.
                v6 = m["version"] >= 6
                self.assertEqual(got["level"], m["level"] if v6 else "L-B")
                self.assertEqual(got["cycles"], m["time"]["cycles"] if v6 and m["time"] else None)
                self.assertEqual(got["events"], T["events"]["rows"] if v6 else None)
                # 6.1 (#398): the minor revision, and a word-addressed L3's size.
                self.assertEqual(got["minor"], m.get("minor", 0) if v6 else 0)
                l3 = m["geometry"]["l3"] if v6 else {}
                self.assertEqual(got["l3Words"], l3.get("words"))
                for e in got["snapIn"]:
                    self.assertTrue(e[e["chan"]], f"a snapshot has a tile in {e['chan']} after step {e['s']}; the derivation does not")
                if m["version"] >= 3 and m["lt1"]:
                    G = T["lt1_legs"]
                    for t, a in got["atTime"].items():
                        # Running at t: start <= t < finish. The latest to start; on a tie, any.
                        run = [(G["start"][g], g) for g in range(G["rows"])
                               if G["start"][g] <= int(t) < G["finish"][g] and G["action"][g] < n]
                        if not run:
                            self.assertEqual(a, -1, f"cycle {t}: nothing runs, yet the click lands on {a}")
                        else:
                            latest = max(run)[0]
                            self.assertIn(a, {G["action"][g] for st, g in run if st == latest}, f"action at cycle {t}")

    @staticmethod
    def expected_contents(m, T, sample):
        # An independent replay of the recorded actions: a step's `to` channel gains its tile, its
        # `from` channel loses it, and a Call consumes what was fed since the last call (its result
        # stays, or opens as an accumulator). A staged copy (version 5) stays in L2 when it is fed,
        # and its L2_RELEASE takes it out. An L2 accumulator's partial (#455, #456) is opened by its
        # overwrite Drain; an accumulate Drain merges into it, and does not reset its arrival.
        # Every step's counts must equal L-B's held counts.
        S = T["steps"]
        ch = [c["name"] for c in m["channels"]]
        L3, L2, CF, CALL = ch.index("l3"), ch.index("l2"), ch.index("cf"), m["kinds"].index("CALL")
        L2REL = m["kinds"].index("L2_RELEASE") if "L2_RELEASE" in m["kinds"] else -1
        feeds = {}                                      # staging -> its staged Feeds' steps
        merges = {}                                     # a partial's staging -> its Drains' steps
        merge = S.get("merge") or [0] * S["rows"]       # optional (#455): 0 none, 1 overwrite, 2 accumulate
        G2 = T.get("l2_staging") or {}
        partial = G2.get("partial") or [0] * G2.get("rows", 0)
        l2, cf, fed, moves, calls, chains, open_ = {}, {}, [], {}, [], [], {}
        snaps, wanted = {}, set(sample)
        for s in range(S["rows"]):
            t, f, to = S["tile"][s], S["from"][s], S["to"][s]
            staged = m["version"] >= 5 and S["flags"][s] & HAS_L2
            if staged and to == CF:
                feeds.setdefault(S["staging"][s], []).append(s)
            if staged and merge[s]:
                merges.setdefault(S["staging"][s], []).append(s)
            if f == L3 and to == L2:
                moves.setdefault(t, []).append(s)
            if S["kind"][s] == L2REL:
                l2.pop(t)
            if f == L2 and not staged:
                l2.pop(t)
            if f == CF:
                cf.pop(t)
            if to == L2 and not (merge[s] == 2 and t in l2):
                l2[t] = s
            if to == CF:
                cf[t] = (s, False)
                fed.append(t)
            if S["kind"][s] == CALL:
                used = [x for x in fed if x != t]
                for x in used:
                    cf.pop(x)
                fed = []
                cf.setdefault(t, (s, True))
                if t not in open_:
                    open_[t] = len(chains)
                    chains.append({"calls": [], "drain": -1})
                c = open_[t]
                chains[c]["calls"].append(len(calls))
                calls.append({"step": s, "tile": t, "operands": used, "chain": c, "pos": len(chains[c]["calls"])})
            if f == CF and t in open_:
                chains[open_.pop(t)]["drain"] = s
            assert (len(l2), len(cf)) == (S["held_l2"][s], S["held_cf"][s]), f"replay disagrees with held at {s}"
            if s in wanted:
                snaps[s] = (dict(l2), dict(cf))

        def info(k):
            c = calls[k]
            ch_ = chains[c["chain"]]
            of = len(ch_["calls"]) if ch_["drain"] >= 0 else -1
            return {"step": c["step"], "result": c["tile"], "operands": c["operands"], "chain": c["chain"], "pos": c["pos"],
                    "of": of, "opens": c["pos"] == 1, "closes": of >= 0 and c["pos"] == of, "drain": ch_["drain"]}

        out = {}
        for s in sample:
            l2s, cfs = snaps[s]
            nm = lambda t: sum(1 for x in moves.get(t, []) if x <= s)

            def st(a):
                if m["version"] < 5 or not S["flags"][a] & STAGES:
                    return None
                g = S["staging"][a]
                at = {"staging": g, "cf": S["l2_cf"][a], "slot": S["l2_slot"][a]}
                if g < len(partial) and partial[g]:
                    return {**at, "partial": True, "merged": sum(1 for x in merges.get(g, []) if x <= s),
                            "of": T["l2_staging"]["merges"][g]}
                return {**at, "fed": sum(1 for x in feeds.get(g, []) if x <= s), "of": T["l2_staging"]["feeds"][g]}
            contents = {"l2": [{"tile": t, "since": a, "moves": nm(t), "staged": st(a)}
                               for t, a in sorted(l2s.items(), key=lambda kv: kv[1])],
                        "cf": [{"tile": t, "since": a, "acc": acc} for t, (a, acc) in sorted(cfs.items(), key=lambda kv: kv[1][0])]}
            at = [k for k, c in enumerate(calls) if c["step"] == s]
            before = [k for k, c in enumerate(calls) if c["step"] <= s]
            after = [info(k) for k, c in enumerate(calls) if c["step"] > s]
            nxt = (next((c["step"] for c in after if c["opens"]), -1), next((c["step"] for c in after if c["closes"]), -1))
            out[s] = {"contents": contents, "call": info(at[0]) if at else None,
                      "last": info(before[-1]) if before else None, "next": nxt}
        return out

    def expected_lt1(self, T, m, t, s, n):
        G, Q = T["lt1_legs"], T["lt1_tiles"]
        legs = sorted((G["leg"][g], g) for g in range(G["rows"]) if G["action"][g] == s)
        out = [{"leg": G["leg"][g], "process": None if G["proc"][g] == NONE8 else m["processes"][G["proc"][g]],
                "lane": G["lane"][g], "start": G["start"][g], "finish": G["finish"][g], "slot_wait": G["slot_wait"][g]}
               for _, g in legs]
        prox = None
        for q in range(Q["rows"]):
            if Q["tile"][q] == t:
                prox = {"max_abs": Q["max_abs"][q], "max_rel": Q["max_rel"][q], "pass": Q["pass"][q] == 1}
        nxt = [G["action"][g] for g in range(G["rows"]) if G["slot_wait"][g] > 0 and s < G["action"][g] < n]
        return out, prox, min(nxt) if nxt else -1

    def expected_values(self, T, m, t, s):
        # Decoded by dflow_check (the element type, the domain), independently of the page's decoder.
        P, TL = T["snapshots"], T["tiles"]
        v6 = m["version"] >= 6
        op = TL["operand"][t]
        el = dflow_check.element_of(m, op)
        expected = {}
        if v6:
            for k in range(P["rows"]):
                if P["role"][k] == 1 and P["tile"][k] == t:
                    expected[P["step"][k]] = k
        def shown(k):
            if k is None:
                return None
            h, w = P["height"][k], P["width"][k]
            vals = dflow_check.decode(el, dflow_check.raw(m, T, k))
            out = 0
            if v6:
                o, d = m["operands"][op], m["operands"][op]["domain"]
                if d["kind"] != "dense" or d.get("pad") is not None:
                    r0, c0 = TL["ti"][t] * o["tile_rows"], TL["tj"][t] * o["tile_cols"]
                    out = sum(1 for r in range(h) for c in range(w) if not dflow_check.in_domain(d, r0 + r, c0 + c))
            x = expected.get(P["step"][k])
            return {"k": k, "step": -1 if P["step"][k] == NONE64 else P["step"][k], "chan": m["channels"][P["chan"][k]]["name"],
                    "h": h, "w": w, "head": vals[:4], "n": h * w, "element": el, "out": out,
                    "expected": dflow_check.decode(el, dflow_check.raw(m, T, x))[:4] if x is not None else None}
        at, final = None, None
        for k in range(P["rows"]):
            if P["tile"][k] != t or (v6 and P["role"][k] != 0):
                continue
            if P["step"][k] == NONE64:
                final = k
            elif P["step"][k] <= s and (at is None or P["step"][k] >= P["step"][at]):
                at = k
        return shown(at), shown(final)

    def test_the_bundles_exercise_the_inspector(self):
        # At least one bundle must carry step snapshots, or the value comparison above is vacuous.
        carried = 0
        for b in BUNDLES:
            m, T = dflow_check.load(b)
            if m["version"] >= 2:
                carried += sum(1 for k in range(T["snapshots"]["rows"]) if T["snapshots"]["step"][k] != NONE64)
        self.assertGreater(carried, 0)
        # And one must carry an L-T1 overlay with a slot wait, or the overlay comparison is vacuous.
        waits = 0
        for b in BUNDLES:
            m, T = dflow_check.load(b)
            if m["version"] >= 3 and m["lt1"]:
                waits += sum(1 for g in range(T["lt1_legs"]["rows"]) if T["lt1_legs"]["slot_wait"][g] > 0)
        self.assertGreater(waits, 0)
        # And one must be a version-6 record from a timed level, with expected values and an operand
        # whose domain leaves elements out (the RTL sample), or the v6 decoding is vacuous.
        v6 = [m for m, _ in (dflow_check.load(b) for b in BUNDLES) if m["version"] >= 6 and m["level"] != "L-B"]
        self.assertTrue(any(m["values"]["expected"] for m in v6), "no timed version-6 bundle with expected values")
        self.assertTrue(any(o["domain"]["kind"] != "dense" for m in v6 for o in m["operands"]),
                        "no timed version-6 bundle with an operand domain other than dense")


try:
    from playwright.sync_api import sync_playwright
except ImportError:                                   # the browser check is optional
    sync_playwright = None


@unittest.skipIf(sync_playwright is None, "Playwright is not installed: the browser check is skipped")
class ServedTest(unittest.TestCase):
    """The debug server opens a .dflow bundle here, as ?bundle=<url> (the runs index's link)."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
        from kpu_debug.server import make_server
        import threading
        cls.bundle = BUNDLES[0]
        cls.srv = make_server(cls.bundle.parent, port=0, poll=3600)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        cls.pw = sync_playwright().start()
        try:
            cls.browser = cls.pw.chromium.launch()
        except Exception as e:                        # Playwright without its browser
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

    def visit(self, query):
        page = self.browser.new_page(viewport={"width": 1400, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{self.base}/view/domainflow/index.html?{query}")
        page.wait_for_timeout(800)
        return page, errors

    def test_a_served_bundle_opens_by_its_url(self):
        m = json.loads((self.bundle / "manifest.json").read_text())
        page, errors = self.visit("bundle=/files/" + self.bundle.name + "/")
        self.assertTrue(page.is_hidden("#error"), page.inner_text("#error"))
        self.assertEqual(int(page.get_attribute("#scrub", "max")) + 1, m["tables"]["steps"]["rows"])
        self.assertEqual(errors, [])
        page.close()

    def test_another_origin_or_a_missing_bundle_is_refused(self):
        page, _ = self.visit("bundle=http://example.com/x.dflow/")
        self.assertIn("Not reading http://example.com", page.inner_text("#error"))
        page.close()
        page, errors = self.visit("bundle=/files/no-such.dflow/")
        self.assertIn("manifest.json: HTTP 404", page.inner_text("#error"))
        self.assertEqual(errors, [])
        page.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    while len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BUNDLES.append(Path(sys.argv.pop(1)).resolve())
    if not BUNDLES:
        print("test_viewer: give at least one .dflow bundle; with none, every bundle test would pass vacuously",
              file=sys.stderr)
        sys.exit(2)
    unittest.main()
