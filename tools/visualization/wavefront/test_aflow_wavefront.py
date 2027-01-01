#!/usr/bin/env python3
"""Self-test of aflow_wavefront.py against a clean aflow/ record.

    test_aflow_wavefront.py <run dir or aflow bundle>

It renders the record as PNG frames (no ffmpeg needed) and checks the frames, then the refusals: a node
the record does not hold, arguments out of range, and a directory that is not a kpu-aflow bundle.
numpy and Pillow are needed; without them the test exits 77, which CTest reports as skipped.
"""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError:
    print("numpy or Pillow is missing: skipped")
    sys.exit(77)

HERE = Path(__file__).resolve().parent
RENDER = HERE / "aflow_wavefront.py"
sys.path.insert(0, str(HERE))
import aflow_wavefront as aw  # noqa: E402
BUNDLE = None
BG = (14, 17, 22)


def render(*args):
    return subprocess.run([sys.executable, str(RENDER), *map(str, args)], capture_output=True, text=True)


class Wavefront(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="wavefront-selftest-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def recorded(self):
        return [n["node"] for n in json.loads((BUNDLE / "manifest.json").read_text())["nodes"]]

    def test_frames(self):
        out = self.tmp / "frames"
        p = render(BUNDLE, "-o", out, "--every", "8", "--idle", "40")
        self.assertEqual(p.returncode, 0, p.stderr)
        frames = sorted(out.glob("frame*.png"))
        self.assertGreater(len(frames), 1)
        self.assertIn(f"{len(frames)} frames", p.stdout)
        sizes = set()
        for f in frames:
            with Image.open(f) as im:
                sizes.add(im.size)
        self.assertEqual(len(sizes), 1, "every frame has one size")
        w, h = sizes.pop()
        self.assertEqual((w % 2, h % 2), (0, 0), "even dimensions, for yuv420p")

    def test_pe_colour(self):
        # A PE with an unpadded product in some clock is drawn in its command's palette colour for its k.
        man, nodes = aw.load(BUNDLE, None)
        n = nodes[0]
        cell = 8
        p = aw.Panel(n, cell, 16, 44, (min(n.active), max(n.active)))
        checked = 0
        for clock in sorted(n.pes)[:: max(1, len(n.pes) // 8)]:
            e = n.pes[clock]
            dotted = {(int(i), int(j)) for i, j in zip(*(e[np.isin(e["loc"], (3, 5))][f] for f in ("row", "col")))}
            a = e[(e["loc"] == 0) & ((e["flags"] & 16) == 0)]
            a = [x for x in a if (int(x["row"]), int(x["col"])) not in dotted]
            if not a:
                continue
            x = a[len(a) // 2]
            img = np.zeros((600, 700, 3), dtype=np.uint8)
            p.draw(img, clock)
            pal = p.palette(int(x["command"]))
            want = tuple(int(v) for v in pal[min(int(x["k"]), len(pal) - 1)])
            px = img[p.ay + int(x["row"]) * cell + 2, p.ax + int(x["col"]) * cell + 2]   # inside the hairlines
            self.assertEqual(tuple(int(v) for v in px), want, f"PE({x['row']},{x['col']}) at clock {clock}")
            checked += 1
        self.assertGreater(checked, 0, "the record has no unpadded product to check")

    def test_frame_plan(self):
        # --idle 0: consecutive clocks are not a gap, and a gap of one clock is.
        plan = aw.frame_plan([10, 11, 12, 14], every=1, idle=0, fps=4)
        self.assertEqual([f[0] for f in plan], ["clock"] * 3 + ["idle"] * 2 + ["clock"])
        # An idle stretch draws its own first idle clock, never the next active one.
        plan = aw.frame_plan([5, 100], every=1, idle=40, fps=30)
        idle = [f for f in plan if f[0] == "idle"]
        self.assertEqual(len(idle), 15)
        self.assertEqual({f[3] for f in idle}, {6})
        # --every skips clocks, but never one asked for with --frames, nor the first after a gap.
        active = list(range(100, 200))
        drawn = {f[3] for f in aw.frame_plan(active, every=10, idle=40, fps=30, shots={137})}
        self.assertIn(137, drawn)
        self.assertNotIn(136, drawn)
        drawn = {f[3] for f in aw.frame_plan([1, 2, 3, 50, 51], every=100, idle=40, fps=30) if f[0] == "clock"}
        self.assertEqual(drawn, {1, 50})

    def test_no_stale_frames(self):
        out = self.tmp / "again"
        self.assertEqual(render(BUNDLE, "-o", out, "--every", "4").returncode, 0)
        many = len(list(out.glob("frame*.png")))
        (out / "notes.txt").write_text("kept")
        (out / "frame1.png").write_text("not the renderer's name: kept")
        Image.new("RGB", (2, 2)).save(out / "frame100000.png")   # past frame 99999, still the renderer's
        p = render(BUNDLE, "-o", out, "--every", "64")
        self.assertEqual(p.returncode, 0, p.stderr)
        few = sum(1 for f in out.glob("frame*.png") if aw.FRAME_NAME.fullmatch(f.name))
        self.assertLess(few, many)
        self.assertIn(f"{few} frames", p.stdout)
        self.assertTrue((out / "notes.txt").exists(), "a file the renderer did not write is kept")
        self.assertTrue((out / "frame1.png").exists())
        self.assertFalse((out / "frame100000.png").exists(), "a six-digit frame is the renderer's too")

    def test_output_kinds(self):
        d = self.tmp / "frames.v1"        # an existing directory, with a suffix
        d.mkdir()
        p = render(BUNDLE, "-o", d, "--every", "64")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(list(d.glob("frame*.png")))
        p = render(BUNDLE, "-o", self.tmp / "out.gif")
        self.assertEqual(p.returncode, 2)
        self.assertIn("a video", p.stderr)

    def test_dots_stay_in_their_cell(self):
        # A result or init dot changes only its own PE's cell, at every PE size.
        man, nodes = aw.load(BUNDLE, None)
        n = nodes[0]
        clock = next((t for t in sorted(n.pes) if np.isin(n.pes[t]["loc"], (3, 5)).any()), None)
        self.assertIsNotNone(clock, "the record has no dot to draw")
        e = n.pes[clock]
        dot = np.isin(e["loc"], (3, 5))
        cells = {(int(i), int(j)) for i, j in zip(e[dot]["row"], e[dot]["col"])}
        for cell in (1, 2, 3, 5):
            with self.subTest(cell=cell):
                p = aw.Panel(n, cell, 16, 44, (min(n.active), max(n.active)))
                with_dots = np.zeros((44 + p.height + 8, 16 + p.width + 8, 3), dtype=np.uint8)
                p.draw(with_dots, clock)
                n.pes[clock] = e[~dot]
                try:
                    without = np.zeros_like(with_dots)
                    p.draw(without, clock)
                finally:
                    n.pes[clock] = e
                ys, xs = np.nonzero((with_dots != without).any(axis=2))
                self.assertTrue(len(ys))
                outside = {((y - p.ay) // cell, (x - p.ax) // cell) for y, x in zip(ys, xs)} - cells
                self.assertFalse(outside, f"dots drawn over PEs {sorted(outside)[:4]}")

    def test_named_nodes(self):
        nodes = self.recorded()
        out = self.tmp / "named"
        p = render(BUNDLE, "-o", out, "--every", "64", "--nodes", ",".join(map(str, nodes)))
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_unrecorded_node_refused(self):
        missing = max(self.recorded()) + 1
        p = render(BUNDLE, "-o", self.tmp / "x", "--nodes", f"{self.recorded()[0]},{missing}")
        self.assertEqual(p.returncode, 1)
        self.assertIn(f"node(s) {missing} not recorded", p.stderr)
        self.assertFalse((self.tmp / "x").exists(), "nothing rendered")

    def test_bad_arguments_refused(self):
        for bad in (["--every", "0"], ["--fps", "0"], ["--idle", "-1"], ["--cell", "-2"],
                    ["--nodes", "0,a"], ["--frames", "x"]):
            with self.subTest(bad=bad):
                p = render(BUNDLE, "-o", self.tmp / "y", *bad)
                self.assertEqual(p.returncode, 2, p.stderr)

    def test_not_a_bundle(self):
        d = self.tmp / "other"
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"format": "kpu-tflow"}))
        p = render(d, "-o", self.tmp / "z")
        self.assertEqual(p.returncode, 1)
        self.assertIn("not a kpu-aflow bundle", p.stderr)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    arg = Path(sys.argv.pop(1))
    BUNDLE = arg / "aflow" if (arg / "aflow" / "manifest.json").exists() else arg
    unittest.main()
