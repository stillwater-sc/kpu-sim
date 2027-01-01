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
        sizes = {Image.open(f).size for f in frames}
        self.assertEqual(len(sizes), 1, "every frame has one size")
        w, h = sizes.pop()
        self.assertEqual((w % 2, h % 2), (0, 0), "even dimensions, for yuv420p")
        # Some frame draws a PE in a wavefront colour: a pixel that is neither the background nor grey.
        coloured = 0
        for f in frames:
            img = np.asarray(Image.open(f).convert("RGB")).astype(int)
            spread = img.max(axis=2) - img.min(axis=2)
            coloured = max(coloured, int((spread > 60).sum()))
        self.assertGreater(coloured, 0, "no frame shows a wavefront")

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
