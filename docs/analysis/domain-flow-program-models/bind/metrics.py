#!/usr/bin/env python3
"""
Count what a bound matmul (.dcsp) moves: DRAM loads and stores, mesh pushes by stream (A east, B south,
C north), feeds into L2, calls, and the L3 and L2 slots each node declares. For
docs/analysis/domain-flow-program-models/05-binding-matmul.md.

Usage: metrics.py <program.dcsp> [...]

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import re
import sys
from collections import Counter, defaultdict


def count(path):
    text = open(path).read()
    c = Counter()
    l3 = defaultdict(set)
    l2 = defaultdict(set)
    for m in re.finditer(r"channel \S+ : .+? -> (l3|l2)\[(\d+)\] slots ([\d, ]+);", text):
        pool = l3 if m.group(1) == "l3" else l2
        pool[int(m.group(2))].update(int(s) for s in m.group(3).split(","))
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("load "):
            c["dram loads"] += 1
        elif line.startswith("store "):
            c["dram stores"] += 1
        elif line.startswith("push "):
            tile = line.split()[1][0]
            if " to dma[" in line:
                c["C pushes to the edge DMA"] += 1
            else:
                c[f"{tile} mesh pushes"] += 1
                c["mesh pushes (tile-hops)"] += 1
        elif line.startswith("feed "):
            c["feeds L3->L2"] += 1
        elif line.startswith("call "):
            c["calls"] += 1
        elif line.startswith("drain "):
            c["drains L2->L3"] += 1
    c["L3 slots per node (max)"] = max(len(s) for s in l3.values())
    c["L2 slots per node (max)"] = max(len(s) for s in l2.values())
    return c


def main():
    rows = [(p.rsplit("/", 1)[-1], count(p)) for p in sys.argv[1:]]
    keys = ["dram loads", "dram stores", "A mesh pushes", "B mesh pushes", "C mesh pushes", "mesh pushes (tile-hops)",
            "C pushes to the edge DMA", "feeds L3->L2", "calls", "drains L2->L3", "L3 slots per node (max)",
            "L2 slots per node (max)"]
    print("| | " + " | ".join(n for n, _ in rows) + " |")
    print("|---|" + "---|" * len(rows))
    for k in keys:
        print(f"| {k} | " + " | ".join(str(c[k]) for _, c in rows) + " |")


if __name__ == "__main__":
    main()
