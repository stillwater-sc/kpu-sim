#!/usr/bin/env python3
"""Render a machine run's PE-array wavefronts as a video, from its aflow/ record.

    aflow_wavefront.py <run dir or aflow bundle> -o out.mp4 [--nodes 0,1,2,3] [--fps 30] [--cell 6]
                       [--idle 40] [--every 1]

The view follows systars' wavefront animations (docs/wavefront-animation.md there), drawn from L-CA's own record
rather than from a model of the array:

- **Each PE** is coloured by the k meeting in it this clock: the A element's place in its lane's stream (the pes
  stream's consolidator slot A, loc 0). One colour per k, so each anti-diagonal is one colour and the front sweeps
  the array; a new command's tile starts the colours again. A product past the tile (padded) is grey.
- **Results** passing north (loc 5) are white dots; an init climbing north (loc 3) is an orange dot.
- **The edges:** the west strip is the A stream buffers and the north strip the B ones, each coloured by the element
  leaving it this clock (the lanes stream's streamed_k), dim while it holds elements and streams none.
- **Below:** the fraction of PEs doing a useful product each clock (the accumulator entry's ALU class), over the
  whole run, with the clock marked.

A clock is drawn when any node shown has a PE, lane or FIFO active. A stretch of idle clocks longer than --idle is
drawn as a few frames saying how long it was, so a run that waits on memory does not play as minutes of black.
Several nodes are drawn side by side, laid out as the mesh (a square grid), on one clock.
"""

import argparse
import json
import math
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FRAME = struct.Struct("<II")
PE_V2 = np.dtype([("row", "<u2"), ("col", "<u2"), ("loc", "u1"), ("flags", "u1"), ("command", "<u2"),
                  ("k", "<u2"), ("origin", "<u2"), ("value", "<u4")])
PE_V1 = np.dtype([("row", "<u2"), ("col", "<u2"), ("loc", "u1"), ("flags", "u1"), ("command", "<u2"),
                  ("k", "<u2"), ("origin", "<u2")])
LANE = np.dtype([("left", "<u2"), ("command", "<u2"), ("credit", "u1"), ("loaded", "u1"), ("streamed_k", "<u2")])

BG = (14, 17, 22)
GRID = (12, 14, 18)
EMPTY = (22, 26, 33)
PADDED = (70, 74, 82)
HELD = (58, 74, 112)      # an accumulator holding a partial sum, no product this clock
DOT = (245, 245, 245)
INIT = (240, 150, 60)
INK = (220, 224, 230)
INK2 = (140, 148, 160)
BUSY = (60, 170, 170)


def viridis(n):
    """n colours along viridis (colour-blind safe, as systars uses)."""
    stops = [(68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142), (38, 130, 142), (31, 158, 137),
             (53, 183, 121), (109, 205, 89), (180, 222, 44), (253, 231, 37)]
    out = []
    for i in range(n):
        x = (i / max(1, n - 1)) * (len(stops) - 1)
        a, f = int(x), x - int(x)
        b = min(a + 1, len(stops) - 1)
        out.append(tuple(int(stops[a][c] + (stops[b][c] - stops[a][c]) * f) for c in range(3)))
    return np.array(out, dtype=np.uint8)


class Node:
    def __init__(self, bundle, n, version):
        self.n = n
        self.index = n["node"]
        self.R, self.C = n["rows"], n["cols"]
        self.block = n.get("block", f"node {self.index}")
        self.ks = {c["id"]: max(1, c["k"]) for c in n.get("commands", [])}
        st = n["streams"]
        pe = PE_V2 if version >= 2 else PE_V1
        self.pes = {}
        raw = (bundle / st["pes"]).read_bytes()
        at = 0
        while at + FRAME.size <= len(raw):
            clock, count = FRAME.unpack_from(raw, at)
            at += FRAME.size
            self.pes[clock] = np.frombuffer(raw, dtype=pe, count=count, offset=at)
            at += count * pe.itemsize
        self.lanes = {}
        raw = (bundle / st["lanes"]).read_bytes()
        width = 4 + (self.R + self.C) * LANE.itemsize
        for at in range(0, len(raw) - width + 1, width):
            (clock,) = struct.unpack_from("<I", raw, at)
            self.lanes[clock] = np.frombuffer(raw, dtype=LANE, count=self.R + self.C, offset=at + 4)
        self.busy = {}
        for clock, e in self.pes.items():
            acc = e[e["loc"] == 4]
            self.busy[clock] = int(np.count_nonzero(((acc["flags"] >> 5) & 3) == 0))
        self.active = set(self.pes) | {c for c, f in self.lanes.items() if np.any(f["left"])}


def load(path, want):
    p = Path(path)
    bundle = p / "aflow" if (p / "aflow" / "manifest.json").exists() else p
    man = json.loads((bundle / "manifest.json").read_text())
    if man.get("format") != "kpu-aflow":
        sys.exit(f"{bundle}: not a kpu-aflow bundle")
    recorded = {n["node"] for n in man["nodes"]}
    if want is not None and want - recorded:
        missing = ",".join(str(n) for n in sorted(want - recorded))
        sys.exit(f"{bundle}: node(s) {missing} not recorded (recorded: {','.join(map(str, sorted(recorded)))}); "
                 f"record them with kpu-run --aflow node=<n>,node=<m>,...")
    nodes = [Node(bundle, n, man["version"]) for n in man["nodes"] if want is None or n["node"] in want]
    if not nodes:
        sys.exit(f"{bundle}: no node is recorded")
    return man, nodes


class Panel:
    """One node's array, its edge strips and its busy plot, at a fixed place in the frame."""

    STRIP = 6

    def __init__(self, node, cell, x0, y0, span):
        self.node, self.cell, self.x0, self.y0 = node, cell, x0, y0
        self.lo, self.hi = span              # the clocks the plot spans: the drawn ones
        self.ax = x0 + self.STRIP + 2           # the array's top-left
        self.ay = y0 + 18 + self.STRIP + 2
        self.w = node.C * cell
        self.h = node.R * cell
        self.plot_y = self.ay + self.h + 8
        self.plot_h = 36
        self.width = self.STRIP + 2 + self.w
        self.height = 18 + self.STRIP + 2 + self.h + 8 + self.plot_h + 4
        self.palettes = {cid: viridis(k) for cid, k in node.ks.items()}
        # The busy curve, the whole run's, drawn once.
        self.curve = np.zeros(self.w, dtype=np.float32)
        for clock, b in node.busy.items():
            if not self.lo <= clock <= self.hi:
                continue
            x = self.xof(clock)
            self.curve[x] = max(self.curve[x], b / (node.R * node.C))

    def xof(self, clock):
        return min(self.w - 1, max(0, int((clock - self.lo) * self.w / max(1, self.hi - self.lo + 1))))

    def palette(self, cid):
        pal = self.palettes.get(cid)
        if pal is None:
            pal = self.palettes.setdefault(cid, viridis(256))
        return pal

    def colour(self, cid, k):
        pal = self.palette(cid)
        return pal[min(int(k), len(pal) - 1)]

    def draw(self, img, clock):
        n, c = self.node, self.cell
        grid = np.empty((n.R, n.C, 3), dtype=np.uint8)
        grid[:] = EMPTY
        dots = []
        e = n.pes.get(clock)
        useful = 0
        if e is not None:
            acc = e[e["loc"] == 4]
            grid[acc["row"], acc["col"]] = HELD
            a = e[e["loc"] == 0]
            if len(a):
                cols = np.empty((len(a), 3), dtype=np.uint8)
                for cid in np.unique(a["command"]):
                    m = a["command"] == cid
                    pal = self.palette(int(cid))
                    cols[m] = pal[np.minimum(a["k"][m], len(pal) - 1)]
                cols[(a["flags"] & 16) != 0] = PADDED
                grid[a["row"], a["col"]] = cols
            for loc, col in ((5, DOT), (3, INIT)):
                s5 = e[e["loc"] == loc]
                dots += [(int(i), int(j), col) for i, j in zip(s5["row"], s5["col"])]
            useful = n.busy.get(clock, 0)
        big = np.repeat(np.repeat(grid, c, axis=0), c, axis=1)
        if c >= 4:   # a hairline between PEs
            big[::c, :, :] = GRID
            big[:, ::c, :] = GRID
        img[self.ay:self.ay + self.h, self.ax:self.ax + self.w] = big
        d = max(1, c // 3)
        for (i, j, col) in dots:
            y0, x0 = self.ay + i * c, self.ax + j * c            # the PE's cell, which the dot stays inside
            y, x = y0 + c // 2, x0 + c // 2
            img[max(y0, y - d):min(y0 + c, y + d + (c % 2)), max(x0, x - d):min(x0 + c, x + d + (c % 2))] = col
        # The edges: A buffers west, B buffers north.
        lanes = n.lanes.get(clock)
        sx, sy = self.ax - self.STRIP - 2, self.ay - self.STRIP - 2
        img[self.ay:self.ay + self.h, sx:sx + self.STRIP] = EMPTY
        img[sy:sy + self.STRIP, self.ax:self.ax + self.w] = EMPTY
        if lanes is not None:
            for m, lane in enumerate(lanes):
                if lane["left"] == 0 and lane["streamed_k"] == 0xFFFF:
                    continue
                col = self.colour(lane["command"], lane["streamed_k"]) if lane["streamed_k"] != 0xFFFF else HELD
                if m < n.R:
                    img[self.ay + m * c:self.ay + (m + 1) * c, sx:sx + self.STRIP] = col
                else:
                    j = m - n.R
                    img[sy:sy + self.STRIP, self.ax + j * c:self.ax + (j + 1) * c] = col
        # The busy plot.
        py, ph = self.plot_y, self.plot_h
        img[py:py + ph, self.ax:self.ax + self.w] = (20, 24, 30)
        for x in np.nonzero(self.curve)[0]:
            hgt = max(1, int(self.curve[x] * (ph - 2)))
            img[py + ph - hgt:py + ph, self.ax + x] = BUSY
        cx = self.ax + self.xof(clock)
        img[py:py + ph, cx] = INK
        return useful


VIDEO = {".mp4", ".mkv", ".mov"}
FRAME_NAME = re.compile(r"frame[0-9]{5,}\.png")


def frame_plan(active, every, idle, fps, shots=frozenset()):
    """The frames to draw, each (kind, first clock, last clock, the clock drawn), from the sorted active clocks.

    Every active clock is drawn (or every n-th, with each one asked for in shots and the first after a gap), and
    each stretch of more than `idle` clocks with no activity as fps // 2 frames of its first idle clock, so the
    arrays show the stretch's own state and not the next activity's."""
    plan = []
    prev = None
    for i, t in enumerate(active):
        if prev is not None and t - prev - 1 > idle:
            plan += [("idle", prev, t, prev + 1)] * max(1, fps // 2)
        if i % every == 0 or t in shots or (prev is not None and t - prev > 1):
            plan.append(("clock", t, t, t))
        prev = t
    return plan


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("-o", "--out", required=True,
                    help="the video (.mp4, .mkv or .mov), or a directory for PNG frames (an existing one, or a new "
                         "path without a suffix)")
    ap.add_argument("--nodes", help="the nodes to draw, comma-separated (default: every node recorded)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--cell", type=int, default=0, help="pixels a PE (default: 8 for one node, 5 for several)")
    ap.add_argument("--idle", type=int, default=40, help="an idle stretch longer than this is collapsed")
    ap.add_argument("--every", type=int, default=1, help="draw every n-th active clock")
    ap.add_argument("--title", default="")
    ap.add_argument("--frames", help="also write these clocks as PNGs (comma-separated) next to the video")
    a = ap.parse_args()
    if a.fps < 1 or a.every < 1 or a.idle < 0 or a.cell < 0:
        ap.error("--fps and --every must be at least 1, and --idle and --cell at least 0")
    try:
        want = {int(x) for x in a.nodes.split(",")} if a.nodes else None
        shots = {int(x) for x in a.frames.split(",")} if a.frames else set()
    except ValueError:
        ap.error("--nodes and --frames take comma-separated integers")
    out = Path(a.out)
    video = out.suffix.lower() in VIDEO and not out.is_dir()
    if not video and out.suffix and not out.is_dir():
        ap.error(f"-o {out}: a video ({', '.join(sorted(VIDEO))}) or a directory for PNG frames "
                 f"(a new one has no suffix)")
    man, nodes = load(a.run, want)
    end = man.get("end") or max(max(n.active, default=0) for n in nodes)
    cell = a.cell or (8 if len(nodes) == 1 else 5)
    cols = math.ceil(math.sqrt(len(nodes)))
    panels, gap, top = [], 24, 44
    pw = ph = 0
    active = sorted(set().union(*(n.active for n in nodes)))
    if not active:
        sys.exit("no clock with array activity in the nodes asked for")
    span = (active[0], active[-1])
    for i, n in enumerate(nodes):
        p = Panel(n, cell, 0, 0, span)
        pw, ph = max(pw, p.width), max(ph, p.height)
    for i, n in enumerate(nodes):
        r, c = divmod(i, cols)
        panels.append(Panel(n, cell, 16 + c * (pw + gap), top + r * (ph + gap), span))
    W = 16 + cols * (pw + gap) - gap + 16
    H = top + math.ceil(len(nodes) / cols) * (ph + gap) - gap + 64
    W = max(W, 820)   # room for the status line and the legend
    W += W % 2
    H += H % 2
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", 13)
        small = ImageFont.truetype("DejaVuSansMono.ttf", 11)
    except OSError:
        font = small = ImageFont.load_default()

    plan = frame_plan(active, a.every, a.idle, a.fps, shots)
    title = a.title or f"{man.get('producer', 'kpu-run')}: {len(nodes)} node(s), {nodes[0].R} x {nodes[0].C} PEs"
    total_pe = sum(n.R * n.C for n in nodes)
    png_dir = out if not video else None
    if png_dir:
        png_dir.mkdir(parents=True, exist_ok=True)
        for old in png_dir.glob("frame*.png"):   # an earlier render's frames (frame00000.png on), not others
            if FRAME_NAME.fullmatch(old.name):
                old.unlink()
        ff = None
    else:
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264",
                               "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out)],
                              stdin=subprocess.PIPE)
    for f, (kind, t0, t1, at) in enumerate(plan):
        img = np.empty((H, W, 3), dtype=np.uint8)
        img[:] = BG
        useful = 0
        for p in panels:
            useful += p.draw(img, at)
        pil = Image.fromarray(img)
        g = ImageDraw.Draw(pil)
        g.text((16, 6), title, fill=INK, font=font)
        if kind == "clock":
            status = f"clock {t0:>5} of {end}   useful products {100 * useful / total_pe:5.1f}% of the PEs"
        else:
            status = f"clocks {t0 + 1}-{t1 - 1}: {t1 - t0 - 1} clocks with no array activity (waiting for operands)"
        g.text((16, 24), status, fill=INK if kind == "clock" else INIT, font=font)
        for p in panels:
            g.text((p.ax, p.y0 + 2), f"node {p.node.index}", fill=INK2, font=small)
        for li, text in enumerate((
                "colour: the k meeting at each PE this clock (one colour per wavefront, purple k = 0 to yellow);",
                "blue-grey: a PE holding a partial sum; grey: padded; white dots: results moving north;",
                f"edge strips: the L1 stream buffers (A west, B north); plot: useful PEs per clock, clocks "
                f"{span[0]}-{span[1]}")):
            g.text((16, H - 50 + 15 * li), text, fill=INK2, font=small)
        if png_dir:
            pil.save(png_dir / f"frame{f:05d}.png")
        else:
            ff.stdin.write(pil.tobytes())
            if kind == "clock" and t0 in shots:
                pil.save(out.with_name(f"{out.stem}_clock{t0}.png"))
    if ff:
        ff.stdin.close()
        if ff.wait():
            sys.exit("ffmpeg failed")
    if shots and not png_dir and shots - set(active):
        print(f"--frames: clock(s) {','.join(map(str, sorted(shots - set(active))))} have no array activity in the "
              f"nodes drawn; no PNG for them", file=sys.stderr)
    print(f"{out}: {len(plan)} frames, {len(plan) / a.fps:.1f} s at {a.fps} fps, clocks {active[0]}-{active[-1]}, "
          f"{W} x {H}")


if __name__ == "__main__":
    main()
