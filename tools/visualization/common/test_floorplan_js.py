#!/usr/bin/env python3
"""
Tests for the shared floorplan renderer (tools/visualization/common/floorplan.js), which the floorplan
viewer and the Machine view's XUE map both draw with: run under Node.

    python3 test_floorplan_js.py

Node.js is needed (put it on PATH); without it the tests skip.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE = HERE / "floorplan.js"


def node(source, data=None):
    """Run `source` under Node with `F` the module and `D` the JSON `data`; its stdout as JSON."""
    exe = shutil.which("node")
    if not exe:
        raise unittest.SkipTest("Node.js not on PATH")
    with tempfile.TemporaryDirectory(prefix="floorplan-js-") as tmp:
        d = Path(tmp) / "d.json"
        d.write_text(json.dumps(data), encoding="utf-8")
        js = Path(tmp) / "t.js"
        js.write_text("const F = require(%s);\nconst D = JSON.parse(require('fs').readFileSync(%s, 'utf8'));\n%s\n"
                      % (json.dumps(str(MODULE)), json.dumps(str(d)), source), encoding="utf-8")
        p = subprocess.run([exe, str(js)], capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(p.stderr)
    return json.loads(p.stdout)


def out(expr):
    return "process.stdout.write(JSON.stringify(%s));" % expr


# A die 10 x 4 mm with a tile on its left and a mover inside it, and a network of one link between two
# nodes, carried by two link blocks.
REC = {"format": "kpu-structure", "version": 1,
       "floorplan": {"die": {"width": 10, "height": 4}},
       "blocks": [{"id": "d", "kind": "die", "rect": [0, 0, 10, 4]},
                  {"id": "d/t", "kind": "l3_tile", "parent": "d", "rect": [1, 1, 3, 2]},
                  {"id": "d/t/m", "kind": "block_mover", "parent": "d/t", "rect": [1.5, 1.5, 1, 1]},
                  {"id": "d/u", "kind": "l3_tile", "parent": "d", "rect": [6, 1, 3, 2]},
                  {"id": "d/zero", "kind": "io", "parent": "d", "rect": [5, 0, 0, 1]},
                  {"id": "d/t/m/link[a]", "kind": "link", "parent": "d/t/m"},
                  {"id": "d/t/m/link[b]", "kind": "link", "parent": "d/t/m"}],
       "networks": [{"id": "mesh", "kind": "noc",
                     "nodes": [{"id": "d/t", "block": "d/t", "at": [2.5, 2]}, {"id": "d/u", "block": "d/u", "at": [7.5, 2]}],
                     "links": [{"id": "l0", "from": "d/t", "to": "d/u", "points": [[2.5, 2], [7.5, 2]],
                                "blocks": ["d/t/m/link[a]", "d/t/m/link[b]"]},
                               {"id": "l1", "from": "d/u", "to": "d/t", "points": [[7.5, 3], [2.5, 3]]}]}]}
CSS = "const css = n => ({ '--die': '#eee', '--k-l3': '#aaa', '--k-move': '#bbb', '--n-noc': '#00f' })[n] || '';\n"


class FloorplanJsTest(unittest.TestCase):
    def test_a_record_is_drawn_y_up_one_rect_per_placed_block(self):
        got = node(CSS + "const s = F.svg(D, { W: 10, H: 4, view: F.fit(10, 4), css, mmPerPx: 0.01 });\n" + out(
            "{ rects: [...s.matchAll(/<rect class=\"blk[^\"]*\" data-id=\"([^\"]+)\" x=\"([^\"]+)\" y=\"([^\"]+)\" width=\"([^\"]+)\" "
            "height=\"([^\"]+)\" fill=\"([^\"]+)\"/g)].map(m => [m[1], +m[2], +m[3], +m[4], +m[5], m[6]]),"
            "  paths: [...s.matchAll(/data-link=\"([^\"]+)\" d=\"([^\"]+)\"/g)].map(m => [m[1], m[2]]) }"), REC)
        # The die is not a block rect; the zero-width block is not drawn; parents before children.
        self.assertEqual([r[0] for r in got["rects"]], ["d/t", "d/u", "d/t/m"])
        self.assertEqual(got["rects"][0], ["d/t", 1, 1, 3, 2, "#aaa"])        # y up: 4 - 1 - 2 = 1
        self.assertEqual(got["rects"][2], ["d/t/m", 1.5, 1.5, 1, 1, "#bbb"])
        self.assertEqual(got["paths"], [["l0", "M2.5 2 L7.5 2"], ["l1", "M7.5 1 L2.5 1"]])

    def test_the_hooks_fill_filter_and_stroke(self):
        got = node(CSS + "const s = F.svg(D, { W: 10, H: 4, view: F.fit(10, 4), css, sel: 'd/u',"
                   " only: b => b.id !== 'd/t/m', fill: b => b.id === 'd/t' ? 'none' : undefined, cls: b => b.id === 'd/u' ? 'onpath' : '',"
                   " title: b => 'T ' + b.id, stroke: (n, l) => l.id === 'l0' ? { colour: '#f00', width: 3, title: 'busy' } : undefined });\n"
                   + out("s"), REC)
        self.assertNotIn('data-id="d/t/m"', got)
        self.assertRegex(got, r'data-id="d/t"[^>]*fill="none"><title>T d/t</title>')
        self.assertRegex(got, r'class="blk sel onpath" data-id="d/u"[^>]*fill="#aaa"')
        self.assertRegex(got, r'data-link="l0"[^>]*stroke="#f00" stroke-width="3" vector-effect="non-scaling-stroke"><title>busy</title>')
        self.assertRegex(got, r'data-link="l1" d="[^"]+">')   # the network's own colour, from its group

    def test_off_layers_are_not_drawn(self):
        got = node(CSS + "const L = F.layers(D); L['net:mesh'].on = false; L.labels.on = false;\n"
                   "const s = F.svg(D, { W: 10, H: 4, view: F.fit(10, 4), css, layers: L });\n" + out("[s.includes('data-link'), s.includes('class=\"lbl\"'), s.includes('class=\"blk')]"), REC)
        self.assertEqual(got, [False, False, True])

    def test_a_record_s_strings_are_escaped(self):
        rec = json.loads(json.dumps(REC))
        rec["blocks"][1]["id"] = 'd/<img src=x onerror=alert(1)>'
        rec["blocks"][2]["parent"] = rec["blocks"][1]["id"]
        got = node(CSS + out("F.svg(D, { W: 10, H: 4, view: F.fit(10, 4), css })"), rec)
        self.assertNotIn("<img", got)
        # The hooks' text too: a title or a link's title is escaped, whatever the caller puts in it.
        got = node(CSS + out("F.svg(D, { W: 10, H: 4, view: F.fit(10, 4), css, title: () => '<b>x</b>',"
                             " stroke: () => ({ colour: '#f00', title: '<i>y</i>' }) })"), REC)
        self.assertNotIn("<b>", got)
        self.assertNotIn("<i>", got)
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", got)

    def test_a_link_s_traffic_is_its_carriers_counts_summed(self):
        # /totals' blocks: counts in COUNTS' order (cycles, arrivals, completions, busy, idle, stalls x5, occupancy).
        tot = {"d/t/m/link[a]": {"links": [10, 3, 3, 4, 6, 0, 0, 0, 0, 0, 5]},
               "d/t/m/link[b]": {"links": [10, 1, 1, 1, 9, 0, 0, 0, 0, 0, 1]}}
        got = node(out("[F.linkTraffic(D.r.networks[0].links[0], D.t), F.linkTraffic(D.r.networks[0].links[1], D.t),"
                       " F.linkTraffic(D.r.networks[0].links[0], {})]"), {"r": REC, "t": tot})
        self.assertEqual(got[0], {"cycles": 20, "busy": 5, "completions": 4, "occupancy": 6, "carriers": 2})
        self.assertIsNone(got[1])   # no carriers named
        self.assertIsNone(got[2])   # none counted

    def test_fit_zoom_and_the_pointer(self):
        got = node(out("(() => { const v = F.fit(10, 4), z = F.zoom(v, 0.5, 5, 2);"
                       " return [v, z, F.toUser({ left: 0, top: 0, width: 200, height: 100 }, { x: 0, y: 0, w: 10, h: 4 }, 100, 50),"
                       " F.dieSize(D), F.placed(D), F.refuse({ format: 'kpu-structure', version: 2, blocks: [1] })]; })()"), REC)
        self.assertEqual(got[0], {"x": -0.2, "y": -0.2, "w": 10.4, "h": 4.4})
        self.assertAlmostEqual(got[1]["w"], 5.2)
        self.assertAlmostEqual(got[1]["x"], 5 - (5 + 0.2) * 0.5)
        self.assertEqual(got[2], [5, 2])   # the centre of a 2:1 box over a 10:4 view (letterboxed)
        self.assertEqual(got[3], {"W": 10, "H": 4})
        self.assertTrue(got[4])
        self.assertIn("this viewer reads 1", got[5])

    def test_both_views_load_the_shared_renderer(self):
        for page in (HERE.parent / "floorplan" / "index.html", HERE.parent / "machine" / "index.html"):
            self.assertRegex(page.read_text(encoding="utf-8"), re.escape('<script src="../common/floorplan.js"></script>'), page)


if __name__ == "__main__":
    unittest.main()
