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
  - a tile, or a stream's vector, is padded to whole 64-byte beats (a 2x16 int8 tile, or a row of 16 int8, is one
    block);
  - the Streamer, an L1 station and the Combiner carry a block at the Streamer's rate, 256 B a cycle; the Streamer has
    one port, so its legs (a stated stream's lane, a call's operand streams) go one after another; each L1 stream
    buffer is its own resource with one port, and one-way: a lane (l1[n].a:m) is only written, by the Streamer, and a
    receiver (l1[n].east) only read, by the Combiner;
  - the compute tile's push in a stream takes no time of its own (the Streamer's rate governs it); a compute holds the
    compute tile for L-T1's duration: a pass lanes - 1 + the array's columns (64 on these decks), a 16x16x16 gemm its
    4096 MACs over its 16x16 chain, 16 cycles;
  - a collect starts once its receiver holds the result: a pass's at the pass's finish; a gemm's once its chain's
    last row has left the array, its compute's finish + (rows - 1) + (cols - 1) + rows (L-T1's chain model);
  - a lane read from L2 takes one L2 row; a stream of a 16x16 tile into the array reads its 16 rows; a result is
    written into L2 a row of it an L2 row (a 16x16 int32 tile 16 rows of 64 bytes, a 2x16 int8 one 2).

The rates, from kpu_dmm_1x1.json and kpu_dmm_2x2.json (the same memory, L3, L2 and movers):
  memory     8533 MT/s x 16 bits / 8 / 1 GHz = 17.066 B a cycle, 2 ports (its channels)
  dma, L3 bank, BlockMover, NoC link: 64 B a cycle, 1 port
  L2 bank    64-byte row x 0.25 GHz / 1 GHz = 16 B a cycle, 1 port
  Streamer, L1 stations, Combiner: 256 B a cycle (compute_tile.streamers.bytes_per_cycle), 1 port each

usage: lt2_by_hand.py [--write]   (--write: rewrite the sidecars' "lt2_timed" sections; otherwise check them)
"""

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = 64
RATE = {"memory": 8533 * 16 / 8 / 1000, "dma": 64.0, "l3": 64.0, "bm": 64.0, "noc": 64.0, "l2": 64 * 0.25,
        "str": 256.0, "l1": 256.0, "cmb": 256.0}
ACROSS = 64   # the array's columns on these decks (compute_tile.fabric.pe_cols): a pass's vectors cross them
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

    def take(self, r, ready, dur, verb=None):
        if kind(r) == "l1":   # one-way: a lane is written, a receiver read
            assert verb == ("read" if r.split(".")[-1] in ("north", "east", "south") else "write"), (r, verb)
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
                if kind(r) == "cf":   # the compute tile's push: the Streamer's rate governs it
                    s, dur = max(left[b], prev), 0.0
                else:
                    carried = l2_rows * L2_ROW * nb / nbytes if kind(r) == "l2" else nb
                    dur = carried / RATE[kind(r)]
                    s = self.take(r, max(left[b], prev), dur, v)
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


    def compute(self, tile, t0, dur):
        """A compute: the compute tile's one push, held for L-T1's duration. Returns its finish."""
        s = self.take("cf[0]", t0, dur)
        self.txns.append(["compute", tile, "cf[0]", "push", 0, cycles(s), cycles(s + dur)])
        span = (math.floor(s), math.ceil(s + dur - 1e-9))
        self.legs.append({"leg": "compute", "tile": tile, "start": span[0], "finish": span[1]})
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


def lane(l2bank, m):
    return [(f"l2[0].bank[{l2bank}]", "read"), ("str[0]", "write"), (f"l1[0].a:{m}", "write")]


def stream(l2bank):
    return [(f"l2[0].bank[{l2bank}]", "read"), ("str[0]", "write"), ("cf[0]", "push")]


def collect(receiver, l2bank):
    return [(f"l1[0].{receiver}", "read"), ("cmb[0]", "write"), (f"l2[0].bank[{l2bank}]", "write")]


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


def m6_stream(r):
    t = r.leg("feed", "A[0,0]", A, feed(0, 0, 0), r.leg("load", "A[0,0]", A, load(0, 0, 0, 0), 0), 16)
    r.leg("lane", "A[0,0]", B, lane(0, 5), t, 1)   # one row of A into a lane: one 64-byte beat, one L2 row


def m6_stream_pass(r):
    t = r.leg("feed", "A[0,0]", A, feed(0, 0, 0), r.leg("load", "A[0,0]", A, load(0, 0, 0, 0), 0), 16)
    t = r.leg("lane", "A[0,0]", B, lane(0, 5), t, 1)
    t = r.compute("Y[0,0]", t, 1 - 1 + ACROSS)   # one lane across the array's columns
    r.leg("collect", "Y[0,0]", B, collect("east", 1), t, 1)   # Y's one row into one L2 row


def gemm_collect(r):
    ta = r.leg("load", "A[0,0]", A, load(0, 0, 0, 0), 0)
    fa = r.leg("feed", "A[0,0]", A, feed(0, 0, 0), ta, 16)
    tb = r.leg("load", "B[0,0]", A, load(0, 0, 0, 1), ta)   # dma[0, 0] runs its legs in order
    fb = r.leg("feed", "B[0,0]", A, [("l3[0].bank[1]", "read"), ("bm.b[0]", "write"), ("l2[0].bank[1]", "write")], tb, 16)
    t = r.leg("stream", "A[0,0]", A, stream(0), fa, 16)
    t = r.leg("stream", "B[0,0]", A, stream(1), max(t, fb), 16)   # the Streamer's one port: after A's
    t = r.compute("C[0,0]", t, 4096 / (16 * 16))
    out = t + (16 - 1) + (16 - 1) + 16   # the chain's last row leaves the array
    r.leg("collect", "C[0,0]", 16 * 16 * 4, collect("north", 2), out, 16)   # an int32 16x16 result: 16 L2 rows of 64 bytes


def m7a_collect(r):
    gemm_collect(r)


def m7b_collect_relu(r):
    gemm_collect(r)   # ReLU on the Combiner's write: no time of its own, no operand


def m7_pass_collect(r):
    t = r.leg("feed", "A[0,0]", A, feed(0, 1, 0), r.leg("load", "A[0,0]", A, load(0, 0, 0, 1), 0), 16)
    t = r.leg("lane", "A[0,0]", B, lane(0, 5), t, 1)   # rows 3 and 9, into lanes 5 and 6
    t = r.leg("lane", "A[0,0]", B, lane(0, 6), t, 1)
    t = r.compute("Y[0,0]", t, 2 - 1 + ACROSS)
    t = r.leg("collect", "Y[0,0]", B, collect("east", 1), t, 2)   # a 2x16 int8 Y: one beat, two L2 rows
    t = r.leg("drain", "Y[0,0]", B, drain(0, 1, 2), t, 2)
    push_store_y(r, t)


def push_store_y(r, t):
    t = r.leg("push", "Y[0,0]", B, [("l3[0].bank[2]", "read"), ("bm.N[0]", "write"), ("dma[0, 0]", "read")], t)
    r.leg("store", "Y[0,0]", B, [("dma[0, 0]", "write"), ("memory[0]", "write")], t)


RUNGS = [m1_load, m1_load_2x2, m2_store, m3_push_east, m3b_push_two_hops, m4_feed, m4b_feed_permuted, m5_drain,
         c1_round_trip, c2_push_then_feed, m6_stream, m6_stream_pass, m7a_collect, m7b_collect_relu, m7_pass_collect]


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
