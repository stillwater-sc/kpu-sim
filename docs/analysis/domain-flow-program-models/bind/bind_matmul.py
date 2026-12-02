#!/usr/bin/env python3
"""
A reference binder for one algorithm, matmul, under two distributions, written to study binding
(docs/analysis/domain-flow-program-models/05-binding-matmul.md). It is not the compiler the plan calls
for: it binds one schedule family by hand-written rules, as the C++ generator does.

The schedule family is the edge-streamed one of csp/gen/distributed_gemm.hpp (P1): k outer; A enters
each mesh row at its west edge and moves east one hop at a time; B enters each column at its north edge
and moves south; C accumulates in the compute tile's L2, drains to L3, and moves north to the edge DMA.
The DISTRIBUTION of C's tiles over the nodes is the parameter:

    blocked       node (r, c) owns rows r*a .. r*a + a - 1 and columns c*b .. c*b + b - 1   (P1)
    block-cyclic  node (r, c) owns rows r, r + R, ... and columns c, c + C, ...           (SUMMA's)

With the blocked distribution the output must equal kpu-csp-gen --distributed --algo matmul, line for
line; that is this script's check of itself.

Usage:
    bind_matmul.py --dist blocked|cyclic --deploy kpu_dmm_2x2.json --mesh 2x2 --size 64 --tile 16 [-o out.dcsp]

The deployment's limits (L3 slots, L2 slots, memory controllers) come from --deploy, and are checked
as the generator checks them.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import argparse
import sys

import json


def deck(path):
    """The deployment's limits: L3 slots per node, L2 slots per compute tile, memory controllers, DMA engines."""
    def find(x, key):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == key:
                    yield v
                yield from find(v, key)
        elif isinstance(x, list):
            for v in x:
                yield from find(v, key)
    d = json.load(open(path))
    controllers = next(find(d, "controllers"))
    engines = controllers * next(find(d, "engines_per_controller"), 1)
    return next(find(d, "capacity_tiles")), next(find(d, "slots")), controllers, engines


def bind(dist, R, C, size, tile, limits):
    L3_SLOTS, L2_SLOTS, CONTROLLERS, ENGINES = limits
    Mt = Nt = Kt = -(-size // tile)
    if Mt % R or Nt % C:
        sys.exit(f"bind_matmul: C's {Mt}x{Nt} tiles do not divide over the {R}x{C} mesh")
    a, b = Mt // R, Nt // C
    if dist == "blocked":
        row = lambda r, ii: r * a + ii           # the owner function's inverse: node row r's ii-th tile row
        col = lambda c, jj: c * b + jj
    else:
        row = lambda r, ii: ii * R + r
        col = lambda c, jj: jj * C + c
    pa, pb, pc, pt = 2 * a, 2 * b, 2, 2
    A0, B0, C0 = 0, pa, pa + pb
    T0 = C0 + pc
    if T0 + (pt if R > 1 else 0) > L3_SLOTS or a + b + a * b > L2_SLOTS:
        sys.exit("bind_matmul: the slots do not fit the node")
    if R + C - 1 > ENGINES:                     # one DMA engine per input edge node, as the generator requires
        sys.exit(f"bind_matmul: {R + C - 1} edge nodes take a stream in, one DMA engine each, and the device has {ENGINES}")
    node = lambda r, c: r * C + c

    channels, procs, order = [], {}, []
    def act(proc, text):
        if proc not in procs:
            procs[proc] = []
            order.append(proc)
        procs[proc].append(text)
    def slots(base, n):
        return ", ".join(str(base + i) for i in range(n))

    engine = {}
    e = 0
    for r in range(R):
        for c in range(C):
            if r == 0 or c == 0:
                engine[node(r, c)] = f"dma[{e % CONTROLLERS}, {e // CONTROLLERS}]"
                e += 1
    a_in, b_in = {}, {}
    for r in range(R):
        for c in range(C):
            t = node(r, c)
            if r == 0 or c == 0:
                s = []
                if c == 0: s += list(range(A0, A0 + pa))
                if r == 0: s += list(range(B0, B0 + pb))
                channels.append(f"channel in{t} : {engine[t]} -> l3[{t}] slots {', '.join(map(str, s))};")
                if c == 0: a_in[t] = f"in{t}"
                if r == 0: b_in[t] = f"in{t}"
            if c > 0:
                w = node(r, c - 1)
                channels.append(f"channel a{w}to{t} : bm.E[{w}] -> l3[{t}] slots {slots(A0, pa)};")
                a_in[t] = f"a{w}to{t}"
            if r > 0:
                n_ = node(r - 1, c)
                channels.append(f"channel b{n_}to{t} : bm.S[{n_}] -> l3[{t}] slots {slots(B0, pb)};")
                b_in[t] = f"b{n_}to{t}"

    for r in range(R):
        for c in range(C):
            t = node(r, c)
            a_reads, b_reads = 1 + (c + 1 < C), 1 + (r + 1 < R)
            if r == 0 or c == 0:
                for k in range(Kt):
                    if c == 0:
                        for ii in range(a):
                            act(engine[t], f"load A[{row(r, ii)},{k}] to l3[{t}]:{A0 + (k * a + ii) % pa} reads {a_reads} via {a_in[t]};")
                    if r == 0:
                        for jj in range(b):
                            act(engine[t], f"load B[{k},{col(c, jj)}] to l3[{t}]:{B0 + (k * b + jj) % pb} reads {b_reads} via {b_in[t]};")
            if c + 1 < C:
                east, reads = node(r, c + 1), 1 + (c + 2 < C)
                for k in range(Kt):
                    for ii in range(a):
                        s = A0 + (k * a + ii) % pa
                        act(f"bm.E[{t}]", f"push A[{row(r, ii)},{k}] from l3[{t}]:{s} to l3[{east}]:{s} reads {reads} via {a_in[east]};")
            if r + 1 < R:
                south, reads = node(r + 1, c), 1 + (r + 2 < R)
                for k in range(Kt):
                    for jj in range(b):
                        s = B0 + (k * b + jj) % pb
                        act(f"bm.S[{t}]", f"push B[{k},{col(c, jj)}] from l3[{t}]:{s} to l3[{south}]:{s} reads {reads} via {b_in[south]};")
            channels.append(f"channel fa{t} : bm.a[{t}] -> l2[{t}] slots {slots(0, a)};")
            channels.append(f"channel fb{t} : bm.b[{t}] -> l2[{t}] slots {slots(a, b)};")
            channels.append(f"channel cc{t} : cf[{t}] -> l2[{t}] slots {slots(a + b, a * b)};")
            channels.append(f"channel dc{t} : bm.c[{t}] -> l3[{t}] slots {slots(C0, pc)};")
            for k in range(Kt):
                for ii in range(a):
                    act(f"bm.a[{t}]", f"feed A[{row(r, ii)},{k}] from l3[{t}]:{A0 + (k * a + ii) % pa} to l2[{t}]:{ii} reads {b} via fa{t};")
                for jj in range(b):
                    act(f"bm.b[{t}]", f"feed B[{k},{col(c, jj)}] from l3[{t}]:{B0 + (k * b + jj) % pb} to l2[{t}]:{a + jj} reads {a} via fb{t};")
                for ii in range(a):
                    for jj in range(b):
                        args = f"gemm(l2[{t}]:{ii}, l2[{t}]:{a + jj})"
                        if k == 0:
                            act(f"cf[{t}]", f"call {args} to C[{row(r, ii)},{col(c, jj)}] at l2[{t}]:{a + b + ii * b + jj} merges {Kt - 1} reads 1 via cc{t};")
                        else:
                            act(f"cf[{t}]", f"call {args} acc l2[{t}]:{a + b + ii * b + jj};")
            for q in range(a * b):
                act(f"bm.c[{t}]", f"drain C[{row(r, q // b)},{col(c, q % b)}] from l2[{t}]:{a + b + q} to l3[{t}]:{C0 + q % pc} reads 1 via dc{t};")

    for c in range(C):
        for r in range(R):
            t = node(r, c)
            if r == 0:
                ch = f"st{t}"
                channels.append(f"channel {ch} : bm.N[{t}] -> {engine[t]} credits 2;")
            else:
                up = node(r - 1, c)
                ch = f"c{t}to{up}"
                channels.append(f"channel {ch} : bm.N[{t}] -> l3[{up}] slots {slots(T0, pt)};")
            sent = 0
            def push(tl, frm):
                nonlocal sent
                if r > 0:
                    act(f"bm.N[{t}]", f"push {tl} from {frm} to l3[{node(r - 1, c)}]:{T0 + sent % pt} reads 1 via {ch};")
                else:
                    act(f"bm.N[{t}]", f"push {tl} from {frm} to {engine[t]} via {ch};")
                sent += 1
            for q in range(a * b):
                push(f"C[{row(r, q // b)},{col(c, q % b)}]", f"l3[{t}]:{C0 + q % pc}")
            got = 0
            for below in range(r + 1, R):
                for q in range(a * b):
                    push(f"C[{row(below, q // b)},{col(c, q % b)}]", f"l3[{t}]:{T0 + got % pt}")
                    got += 1
            if r == 0:
                for below in range(R):
                    for q in range(a * b):
                        act(engine[t], f"store C[{row(below, q // b)},{col(c, q % b)}] via {ch};")

    out = ["dcsp 1", f"program matmul machine mesh({R}x{C}) {{",
           f"  tensor A[{size},{size}] int8 tile {tile}x{tile} in;",
           f"  tensor B[{size},{size}] int8 tile {tile}x{tile} in;",
           f"  tensor C[{size},{size}] int32 tile {tile}x{tile} out;", ""]
    out += ["  " + ch for ch in channels]
    for p in order:
        out += ["", f"  process {p} {{"] + ["    " + x for x in procs[p]] + ["  }"]
    out.append("}")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dist", choices=("blocked", "cyclic"), required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--deploy", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--tile", type=int, required=True)
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    R, C = (int(x) for x in a.mesh.lower().split("x"))
    text = bind(a.dist, R, C, a.size, a.tile, deck(a.deploy))
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
