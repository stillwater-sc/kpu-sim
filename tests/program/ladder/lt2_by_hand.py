#!/usr/bin/env python3
"""The movement ladder's L-T2 schedules, worked out by hand (#937): every transaction of every rung, timed.

The sidecars' "lt2" section states each leg's path; this one states when each block crosses each resource, so a
schedule that ran the hops one after another, used one DRAM channel, or wrote a permuted tile before it held its
pivot fails where the paths alone pass. It is the plan's rules (docs/plans/lt2-resource-transactional.md §3.3) and
the decks' rates, written again here, apart from the code under test (include/sw/kpu/program/csp/
distributed_resource.hpp), so that a disagreement is a finding in one or the other:
  - a block is 64 bytes, and a transaction holds a port of its resource bytes / rate KPU cycles;
  - block b at hop h starts once block b has left hop h-1 and block b-1 has started at hop h, on the port of its
    resource that frees first;
  - an L2 bank serves the tile's L2 rows, a row's bytes each, at row_bytes x l2_ghz / kpu_ghz bytes a cycle (a
    16x16 int8 tile takes 16 rows of 64 bytes: a 64-byte block holds the bank for 16 cycles);
  - a leg's side operands (a pivot) are read first, from the leg's start, and its tile's blocks start once they are in;
  - a leg starts when the leg it waits for has finished, rounded up to a whole cycle (L-T1's rule: no command
    latency); the first at 0. Its span is its first transaction's start, rounded down, to its last's finish, rounded
    up.

The rates, from kpu_dmm_1x1.json and kpu_dmm_2x2.json (the same memory, L3, L2 and movers):
  memory     8533 MT/s x 16 bits / 8 / 1 GHz = 17.066 B a cycle, 2 ports (its channels)
  dma, L3 bank, BlockMover, NoC link: 64 B a cycle, 1 port
  L2 bank    64-byte row x 0.25 GHz / 1 GHz = 16 B a cycle, 1 port

usage: lt2_by_hand.py [--write]   (--write: rewrite the sidecars' "lt2_timed" sections; otherwise check them)
"""

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = 64
RATE = {"memory": 8533 * 16 / 8 / 1000, "dma": 64.0, "l3": 64.0, "bm": 64.0, "noc": 64.0, "l2": 64 * 0.25}
PORTS = {"memory": 2}
L2_ROW = 64


def cycles(t):
    """A time as the sidecar states it: four decimals (the test compares within 1e-3), a whole cycle as an integer."""
    t = round(t, 4)
    return int(t) if t == int(t) else t


def kind(r):
    return r.split("[")[0].split(".")[0]


class Rung:
    def __init__(self):
        self.free = {}
        self.txns = []
        self.legs = []

    def take(self, r, ready, dur):
        ports = self.free.setdefault(r, [0.0] * PORTS.get(kind(r), 1))
        i = min(range(len(ports)), key=lambda k: ports[k])
        s = max(ready, ports[i])
        ports[i] = s + dur
        return s

    def blocks(self, leg, tile, nbytes, path, t0, l2_rows):
        n = math.ceil(nbytes / B)
        left = [t0] * n
        first, last = math.inf, t0
        for r, v in path:
            prev = t0
            for b in range(n):
                nb = min(B, nbytes - b * B)
                carried = l2_rows * L2_ROW * nb / nbytes if kind(r) == "l2" else nb
                dur = carried / RATE[kind(r)]
                s = self.take(r, max(left[b], prev), dur)
                prev, left[b] = s, s + dur
                first, last = min(first, s), max(last, s + dur)
                self.txns.append([leg, tile, r, v, b, cycles(s), cycles(s + dur)])
        return first, last

    def leg(self, leg, tile, nbytes, path, t0, l2_rows=0, side=None):
        """One leg from cycle t0; side: (tile, bytes, path) read first. Returns its finish, a whole cycle."""
        first, last, start = math.inf, t0, t0
        if side:
            s, f = self.blocks(leg, side[0], side[1], side[2], t0, 0)
            first, last, start = min(first, s), max(last, f), f
        s, f = self.blocks(leg, tile, nbytes, path, start, l2_rows)
        first, last = min(first, s), max(last, f)
        span = (math.floor(first), math.ceil(last - 1e-9))
        self.legs.append({"leg": leg, "tile": tile, "start": span[0], "finish": span[1]})
        return span[1]


def load(mc, e, n, bank):
    return [(f"memory[{mc}]", "read"), (f"dma[{mc}, {e}]", "write"), (f"l3[{n}].bank[{bank}]", "write")]


def hop(n, bank, mover, m, mbank):
    return [(f"l3[{n}].bank[{bank}]", "read"), (f"{mover}[{n}]", "write"), (f"noc[{n}->{m}]", "write"),
            (f"l3[{m}].bank[{mbank}]", "write")]


def feed(n, bank, l2bank):
    return [(f"l3[{n}].bank[{bank}]", "read"), (f"bm.a[{n}]", "write"), (f"l2[{n}].bank[{l2bank}]", "write")]


def drain(n, l2bank, bank):
    return [(f"l2[{n}].bank[{l2bank}]", "read"), (f"bm.c[{n}]", "write"), (f"l3[{n}].bank[{bank}]", "write")]


def push_store(r, n, bank, t):
    t = r.leg("push", "A[0,0]", 256, [(f"l3[{n}].bank[{bank}]", "read"), (f"bm.N[{n}]", "write"), ("dma[0, 0]", "read")], t)
    return r.leg("store", "A[0,0]", 256, [("dma[0, 0]", "write"), ("memory[0]", "write")], t)


A = 256   # a 16x16 int8 tile's bytes: 4 blocks


def m1_load(r):
    r.leg("load", "A[0,0]", A, load(0, 0, 0, 1), 0)


def m1_load_2x2(r):
    r.leg("load", "A[0,0]", A, load(1, 0, 3, 2), 0)


def m2_store(r):
    push_store(r, 0, 3, r.leg("load", "A[0,0]", A, load(0, 0, 0, 3), 0))


def m3_push_east(r):
    r.leg("hop", "A[0,0]", A, hop(0, 0, "bm.E", 1, 2), r.leg("load", "A[0,0]", A, load(0, 0, 0, 0), 0))


def m3b_push_two_hops(r):
    t = r.leg("load", "A[0,0]", A, load(0, 0, 0, 0), 0)
    t = r.leg("hop", "A[0,0]", A, hop(0, 0, "bm.E", 1, 0), t)
    r.leg("hop", "A[0,0]", A, hop(1, 0, "bm.S", 3, 3), t)


def m4_feed(r):
    r.leg("feed", "A[0,0]", A, feed(0, 1, 2), r.leg("load", "A[0,0]", A, load(0, 0, 0, 1), 0), 16)


def m4b_feed_permuted(r):
    t = r.leg("load", "A[0,0]", A, load(0, 0, 0, 1), 0)
    t = r.leg("load", "P[0,0]", 64, load(0, 0, 0, 3), t)   # dma[0, 0] runs its legs in order
    r.leg("feed", "A[0,0]", A, feed(0, 1, 2), t, 16, side=("P[0,0]", 64, [("l3[0].bank[3]", "read"), ("bm.a[0]", "read")]))


def m5_drain(r):
    t = r.leg("feed", "A[0,0]", A, feed(0, 1, 2), r.leg("load", "A[0,0]", A, load(0, 0, 0, 1), 0), 16)
    r.leg("drain", "A[0,0]", A, drain(0, 2, 2), t, 16)


def c1_round_trip(r):
    t = r.leg("feed", "A[0,0]", A, feed(0, 1, 2), r.leg("load", "A[0,0]", A, load(0, 0, 0, 1), 0), 16)
    push_store(r, 0, 2, r.leg("drain", "A[0,0]", A, drain(0, 2, 2), t, 16))


def c2_push_then_feed(r):
    t = r.leg("hop", "A[0,0]", A, hop(0, 0, "bm.E", 1, 2), r.leg("load", "A[0,0]", A, load(0, 0, 0, 0), 0))
    r.leg("feed", "A[0,0]", A, feed(1, 2, 3), t, 16)


RUNGS = [m1_load, m1_load_2x2, m2_store, m3_push_east, m3b_push_two_hops, m4_feed, m4b_feed_permuted, m5_drain,
         c1_round_trip, c2_push_then_feed]


def section(r):
    legs = ",\n".join("      " + json.dumps(l) for l in r.legs)
    txns = ",\n".join("      " + json.dumps(t) for t in r.txns)
    return (f'  "lt2_timed": {{\n    "makespan": {max(l["finish"] for l in r.legs)},\n'
            f'    "legs": [\n{legs}\n    ],\n    "transactions": [\n{txns}\n    ]\n  }},\n')


def main():
    write = "--write" in sys.argv[1:]
    bad = 0
    for build in RUNGS:
        r = Rung()
        build(r)
        f = HERE / f"{build.__name__}.expect.json"
        text = f.read_text()
        new = section(r)
        old = re.search(r'  "lt2_timed": \{.*?\n  \},\n', text, re.S)
        if write:
            text = text.replace(old.group(0), new) if old else text.replace('  "lca": ', new + '  "lca": ', 1)
            json.loads(text)
            f.write_text(text)
        elif not old or old.group(0) != new:
            print(f"{f.name}: its lt2_timed section is not the rules' (run with --write)")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
