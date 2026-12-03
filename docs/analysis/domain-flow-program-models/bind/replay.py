#!/usr/bin/env python3
"""
Execute a program bound to a mesh (dcsp 1 text): its processes, credits and reads, with values and a first-order
timing. For docs/analysis/domain-flow-program-models/06-binding-lu.md.

This began as a STUDY STAND-IN for L-B's D5 (liveness) and D6 (values), before the C++ mesh L-B
(include/sw/kpu/program/csp/distributed_behavioral.hpp) ran getrf, laswp, trsm_ll, trsm_ur and gemm_sub. L-B runs
them now. The replay is kept for what L-B does not do: a first-order timing, and the static ambiguity checks below.
It is calibrated on the P1 matmul (06 §6.2).

SEMANTICS, as distributed.hpp states them:
  - a process runs its actions in order; an action waits until it can run, and never chooses
  - a write (load, push, feed, drain, call ... to) waits for its slot to be empty, and opens a residency that
    serves `reads n` reads (0: held to the end); an `acc` call merges into a live result, and a result with
    `merges k` is readable only after k merges
  - a read names its tile (push, feed, drain) and waits until its slot holds that tile; a call's operands are
    slots, read from the residency there
  - a push into a DMA engine spends one of its channel's credits; the engine's `store` returns it
If every read has one residency to take (ambiguous() below, the C++ checker's D4 rule), the processes are
deterministic, and if any order completes, every order does. The replay checks that statically (an ambiguous program
fails: whether it completes would depend on the interleaving), then fires any action that can run until none can:
all done is liveness, otherwise it names each blocked process.

TIMING (first order, for comparing bindings, not a substitute for L-CA): an action starts when its process is free,
its sources are written (merged), and its slot is empty; it takes
  a move (load, push, feed, drain, store)     tile bytes / --bytes-per-cycle (64: the deck's NoC, mover and DMA);
                                              a load's tile lands --dram-latency later (pipelined: the engine
                                              starts its next load after the transfer)
  a call                                      --t-<op> cycles (gemm, gemm_sub, trsm, getrf, laswp, add)
No contention but each process's own order is modelled (a link is one send mover's; an L3's banks are free).

VALUES: inputs are seeded random tiles. --check matmul compares C with A . B (integers, exact). --check lu compares
LU with an independent blocked LU (the diagonal tile's pivoting), and checks P . A = L . U.

Usage: replay.py program.dcsp [--check matmul|lu] [--seed 1] [--t-getrf 160 ...] [--json out.json]

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import argparse
import json
import re
import sys
from collections import defaultdict, deque

import numpy as np

SLOT = r"(l3|l2)\[(\d+)\]:(\d+)"
TILE = r"(\w+)\[(\d+)(?:,(\d+))?\]"           # a vector's tile has one index: P[k] is (P, k, 0)


def parse(text):
    tensors, channels, procs = {}, {}, []
    if m := re.search(r"machine mesh\((\d+)x(\d+)\)", text):
        tensors["__mesh__"] = int(m.group(1)) * int(m.group(2))      # nodes, for the utilisation's mean
    proc = None
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("//")[0].strip()
        if not line or line.startswith(("dcsp", "program")) or line == "}":
            if line == "}" and proc is not None:
                proc = None
            continue
        if m := re.match(r"(tensor|vector) (\w+)\[([\d,]+)\] (\w+) tile (\d+)(?:x(\d+))? (\w+)", line):
            dims = [int(x) for x in m.group(3).split(",")]
            tensors[m.group(2)] = dict(rows=dims[0], cols=dims[1] if len(dims) > 1 else 1, type=m.group(4),
                                       tr=int(m.group(5)), tc=int(m.group(6) or 1), io=m.group(7))
            continue
        if m := re.match(r"channel (\S+) : (.+?) -> dma\[(\d+), (\d+)\] credits (\d+);", line):
            channels[m.group(1)] = dict(to="dma", credits=int(m.group(5)))
            continue
        if m := re.match(r"channel (\S+) : (.+?) -> (l3|l2)\[(\d+)\] slots ([\d, ]+);", line):
            channels[m.group(1)] = dict(to=m.group(3), node=int(m.group(4)))
            continue
        if m := re.match(r"process (.+?) \{", line):
            proc = (m.group(1), [])
            procs.append(proc)
            continue
        if proc is None:
            raise SystemExit(f"replay: line {n}: not understood: {line}")
        proc[1].append(action(line, n))
    return tensors, channels, procs


def slot(m, i):
    return (m.group(i), int(m.group(i + 1)), int(m.group(i + 2)))


def tile(m, i):
    return (m.group(i), int(m.group(i + 1)), int(m.group(i + 2) or 0))


def call_args(text, n):
    """A call's operands: `l2[t]:s` (by its slot alone) or `X[i,j] at l2[t]:s` (the tile the slot must hold)."""
    args, names = [], []
    for part in re.split(r",(?![^\[]*\])", text):  # the commas between operands, not inside a tile's brackets
        part = part.strip()
        if m := re.fullmatch(rf"{TILE} at {SLOT}", part):
            names.append(tile(m, 1))
            args.append(slot(m, 4))
        elif m := re.fullmatch(SLOT, part):
            names.append(None)
            args.append(slot(m, 1))
        else:
            raise SystemExit(f"replay: line {n}: a call's operand is l2[t]:s or X[i,j] at l2[t]:s, not {part!r}")
    return args, names


def action(line, n):
    if m := re.match(rf"load {TILE} to {SLOT} reads (\d+) via (\S+);", line):
        return dict(kind="load", tile=tile(m, 1), to=slot(m, 4), reads=int(m.group(7)), line=n)
    if m := re.match(rf"(push|feed|drain) {TILE} from {SLOT} to {SLOT}(?: permute {TILE} from {SLOT} as {TILE})? "
                     rf"reads (\d+) via (\S+);", line):
        if m.group(11) and m.group(1) != "feed":     # as the format: only a feed permutes
            raise SystemExit(f"replay: line {n}: only a feed permutes, not a {m.group(1)}")
        perm = dict(perm=tile(m, 11), perm_frm=slot(m, 14), as_=tile(m, 17)) if m.group(11) else {}
        return dict(kind="move", verb=m.group(1), tile=tile(m, 2), frm=slot(m, 5), to=slot(m, 8),
                    reads=int(m.group(20)), line=n, **perm)
    if m := re.match(rf"push {TILE} from {SLOT} to dma\[\d+, \d+\] via (\S+);", line):
        return dict(kind="push_dma", tile=tile(m, 1), frm=slot(m, 4), ch=m.group(7), line=n)
    if m := re.match(rf"store {TILE} via (\S+);", line):
        return dict(kind="store", tile=tile(m, 1), ch=m.group(4), line=n)
    if m := re.match(rf"call (\w+)\(([^)]*)\) acc {SLOT};", line):
        args, names = call_args(m.group(2), n)
        return dict(kind="acc", op=m.group(1), args=args, names=names, to=slot(m, 3), line=n)
    if m := re.match(rf"call (\w+)\(([^)]*)\) to {TILE} at {SLOT}(?: merges (\d+))? reads (\d+)"
                     rf"(?:, {TILE} at {SLOT} reads (\d+))? via (\S+);", line):
        args, names = call_args(m.group(2), n)
        second = dict(tile2=tile(m, 11), to2=slot(m, 14), reads2=int(m.group(17))) if m.group(11) else {}
        return dict(kind="call", op=m.group(1), args=args, names=names, tile=tile(m, 3), to=slot(m, 6),
                    merges=int(m.group(9) or 0), reads=int(m.group(10)), line=n, **second)
    raise SystemExit(f"replay: line {n}: not an action this replay runs: {line}")


# ---- tile functions (values in float64). getrf returns two tiles, the factors and the pivot (P[d]: the row swapped
# with row d); laswp(p, x) and trsm_ll(d, p, x) read the pivot as an operand (docs/plans/lu-at-lca.md §3.3).
class Tile:
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v


def k_getrf(x):
    a = x.v.copy()
    n = a.shape[0]
    swaps = []
    for d in range(n):
        p = d + int(np.argmax(np.abs(a[d:, d])))
        swaps.append(p)
        if p != d:
            a[[d, p]] = a[[p, d]]
        a[d + 1:, d] /= a[d, d]
        a[d + 1:, d + 1:] -= np.outer(a[d + 1:, d], a[d, d + 1:])
    return Tile(a), Tile(np.array(swaps, dtype=np.float64).reshape(-1, 1))


def swap_rows(piv, v):
    if piv.v.shape != (v.shape[0], 1):   # as L-B: a pivot is a vector tile, as tall as the tile it permutes
        raise SystemExit(f"replay: a pivot of shape {piv.v.shape[0]}x{piv.v.shape[1] if piv.v.ndim > 1 else 1}, "
                         f"for a tile of {v.shape[0]} rows: a pivot is {v.shape[0]}x1")
    v = v.copy()
    for d, p in enumerate(int(x) for x in piv.v.ravel()):
        if not d <= p < v.shape[0]:      # as L-B: a getrf pivot names a row at or below its own, in the tile
            raise SystemExit(f"replay: pivot entry {d} is {p}: each is a row from {d} to {v.shape[0] - 1}")
        if p != d:
            v[[d, p]] = v[[p, d]]
    return v


def k_laswp(p, x):
    return Tile(swap_rows(p, x.v))


def k_trsm_ll(d, x):                     # x arrives swapped, by a permuted feed
    L = np.tril(d.v, -1) + np.eye(d.v.shape[0])
    return Tile(np.linalg.solve(L, x.v))


def k_trsm_ur(d, x):
    U = np.triu(d.v)
    return Tile(np.linalg.solve(U.T, x.v.T).T)


def k_gemm_sub(c, a, b):
    return Tile(c.v - a.v @ b.v)


def k_gemm(a, b):
    return Tile(a.v @ b.v)


def k_add(a, b):
    return Tile(a.v + b.v)


KERNELS = {"getrf": k_getrf, "laswp": k_laswp, "trsm_ll": k_trsm_ll, "trsm_ur": k_trsm_ur, "gemm_sub": k_gemm_sub,
           "gemm": k_gemm, "add": k_add}
COST_KEY = {"getrf": "getrf", "laswp": "laswp", "trsm_ll": "trsm", "trsm_ur": "trsm", "gemm_sub": "gemm_sub",
            "gemm": "gemm", "add": "add"}
PIVOT_ARG = {"laswp": 0}                 # which operand is the pivot tile
ELEM = {"int8": 1, "int32": 4, "fp32": 4, "fp16": 2, "bf16": 2}


class Replay:
    def __init__(self, tensors, channels, procs, seed, cost):
        self.tensors, self.channels, self.procs, self.cost = tensors, channels, procs, cost
        rng = np.random.default_rng(seed)
        self.dram = {}
        for name, t in tensors.items():
            if t["io"] in ("in", "inout"):
                ints = t["type"].startswith("int")
                full = (rng.integers(-3, 4, (t["rows"], t["cols"])) if ints else rng.standard_normal((t["rows"], t["cols"])))
                t["full"] = full.astype(np.float64)
                for i in range(-(-t["rows"] // t["tr"])):
                    for j in range(-(-t["cols"] // t["tc"])):
                        self.dram[(name, i, j)] = Tile(t["full"][i * t["tr"]:(i + 1) * t["tr"], j * t["tc"]:(j + 1) * t["tc"]].copy())
        self.out = {}
        self.slots = {}                              # slot -> residency dict
        Z = (0.0, None, None)                        # a time: (cycles, the log index that set it, why)
        self.free_t = defaultdict(lambda: Z)         # slot -> when its last residency's last read ended
        self.queues = defaultdict(deque)             # store channel -> pushed (tile, Tile, time)
        self.credits = {n: [Z] * c["credits"] for n, c in channels.items() if c["to"] == "dma"}
        self.pc = [0] * len(procs)
        self.ptime = [Z] * len(procs)
        self.log = []                                # (proc, action, start, end, predecessor index, why)

    def tile_shape(self, tl):
        """A tile's declared rows and columns (the last tile of an operand may be partial)."""
        t = self.tensors[tl[0]]
        return (min(t["tr"], t["rows"] - tl[1] * t["tr"]), min(t["tc"], t["cols"] - tl[2] * t["tc"]))

    def move_cycles(self, tname):
        t = self.tensors[tname]
        return t["tr"] * t["tc"] * ELEM.get(t["type"], 4) / self.cost["bytes_per_cycle"]

    def holds(self, s, tl):
        r = self.slots.get(s)
        return r is not None and r["tile"] == tl and r["merges"] == 0

    def readable(self, s):
        r = self.slots.get(s)
        return r is not None and r["merges"] == 0

    def take(self, s, end):
        r = self.slots[s]
        if r["reads"] == 0:                          # held to the end
            return r
        r["reads"] -= 1
        if r.get("last") is None or end >= r["last"][0]:      # the latest read to finish, whichever ran last
            r["last"] = (end, len(self.log), "credit")
        if r["reads"] == 0:
            del self.slots[s]
            if r["last"][0] >= self.free_t[s][0]:
                self.free_t[s] = r["last"]
        return r

    def put(self, s, tl, val, reads, ready, merges=0):
        self.slots[s] = dict(tile=tl, val=val, reads=reads, ready=(ready, len(self.log), "data"), merges=merges)

    def step(self, p):
        """Run process p's next action if it can run; return True if it ran."""
        name, acts = self.procs[p]
        if self.pc[p] >= len(acts):
            return False
        a = acts[self.pc[p]]
        k = a["kind"]
        waits = [(self.ptime[p][0], self.ptime[p][1], "process")]
        if k == "load":
            if a["to"] in self.slots:
                return False
            waits.append(self.free_t[a["to"]])
            start = max(w[0] for w in waits)
            end = start + self.move_cycles(a["tile"][0])            # the engine is busy for the transfer;
            self.put(a["to"], a["tile"], self.dram[a["tile"]], a["reads"], end + self.cost["dram_latency"])  # the tile lands later
        elif k == "move":
            if not self.holds(a["frm"], a["tile"]) or a["to"] in self.slots:
                return False
            if "perm" in a and not self.holds(a["perm_frm"], a["perm"]):
                return False
            src = self.slots[a["frm"]]
            waits += [src["ready"], self.free_t[a["to"]]]
            val = src["val"]
            if "perm" in a:                          # a permuted feed: laswp on the BlockMover's write
                pv = self.slots[a["perm_frm"]]
                if self.tensors[a["perm"][0]]["type"] != "int32":
                    raise SystemExit(f"replay: line {a['line']}: the feed's pivot {a['perm'][0]} is not int32")
                src_t, as_t = a["tile"], a["as_"]   # as L-B: the renamed tile is the source's shape and number system
                if (self.tile_shape(as_t) != self.tile_shape(src_t)
                        or self.tensors[as_t[0]]["type"] != self.tensors[src_t[0]]["type"]):
                    raise SystemExit(f"replay: line {a['line']}: a permuted feed writes {as_t[0]}[{as_t[1]},{as_t[2]}] with "
                                     f"{src_t[0]}[{src_t[1]},{src_t[2]}]'s shape and number system")
                waits.append(pv["ready"])
                val = Tile(swap_rows(pv["val"], val.v))
            start = max(w[0] for w in waits)
            end = start + self.move_cycles(a["tile"][0])
            self.take(a["frm"], end)
            if "perm" in a:
                self.take(a["perm_frm"], end)
            self.put(a["to"], a.get("as_", a["tile"]), val, a["reads"], end)
        elif k == "push_dma":
            if not self.holds(a["frm"], a["tile"]) or not self.credits[a["ch"]]:
                return False
            src = self.slots[a["frm"]]
            cr = min(self.credits[a["ch"]], key=lambda c: c[0])
            self.credits[a["ch"]].remove(cr)
            waits += [src["ready"], cr]
            start = max(w[0] for w in waits)
            end = start + self.move_cycles(a["tile"][0])
            self.take(a["frm"], end)
            self.queues[a["ch"]].append((a["tile"], src["val"], (end, len(self.log), "data")))
        elif k == "store":
            q = self.queues[a["ch"]]
            if not q or q[0][0] != a["tile"]:
                return False
            tl, val, ready = q.popleft()
            waits.append(ready)
            start = max(w[0] for w in waits)
            end = start + self.move_cycles(tl[0])
            self.out[tl] = val
            self.credits[a["ch"]].append((end, len(self.log), "credit"))
        elif k in ("call", "acc"):
            if not all(self.holds(s, t) if t else self.readable(s) for s, t in zip(a["args"], a["names"])):
                return False
            if k == "call" and (a["to"] in self.slots or a.get("to2") in self.slots):
                return False
            if k == "acc" and (a["to"] not in self.slots or self.slots[a["to"]]["merges"] == 0):
                return False
            need = defaultdict(int)
            for s in a["args"]:
                need[s] += 1
            if any(self.slots[s]["reads"] and self.slots[s]["reads"] < n for s, n in need.items()):
                return False
            ins = [self.slots[s] for s in a["args"]]
            waits += [r["ready"] for r in ins]
            waits.append(self.free_t[a["to"]] if k == "call" else self.slots[a["to"]]["ready"])
            if "to2" in a:
                waits.append(self.free_t[a["to2"]])
            if a["op"] not in KERNELS:
                raise SystemExit(f"replay: line {a['line']}: no tile function '{a['op']}'")
            start = max(w[0] for w in waits)
            end = start + self.cost[COST_KEY[a["op"]]]
            if a["op"] in PIVOT_ARG:             # as L-B: a pivot operand is an int32 tile, checked by its declaration
                pt = ins[PIVOT_ARG[a["op"]]]["tile"][0]
                if self.tensors[pt]["type"] != "int32":
                    raise SystemExit(f"replay: line {a['line']}: {a['op']}'s pivot {pt} is {self.tensors[pt]['type']}; a pivot is int32")
            val = KERNELS[a["op"]](*[r["val"] for r in ins])
            if ("to2" in a) != isinstance(val, tuple):
                raise SystemExit(f"replay: line {a['line']}: {a['op']} writes " + ("two results" if isinstance(val, tuple) else "one result"))
            if "to2" in a:
                val, val2 = val
            # each fresh result is its declared tile's shape: a move's cost is charged by the declaration (an acc
            # call names no tile; it merges into the live result)
            for res, tl in ([(val, a["tile"])] + ([(val2, a["tile2"])] if "to2" in a else [])) if k == "call" else []:
                want = self.tile_shape(tl)
                if res.v.shape != want:
                    raise SystemExit(f"replay: line {a['line']}: {a['op']} writes {tl[0]}'s tile as {res.v.shape[0]}x{res.v.shape[1]}, "
                                     f"and {tl[0]} declares {want[0]}x{want[1]}")
            for s in a["args"]:
                self.take(s, end)
            if k == "call":
                self.put(a["to"], a["tile"], val, a["reads"], end, a["merges"])
                if "to2" in a:
                    self.put(a["to2"], a["tile2"], val2, a["reads2"], end)
            else:
                r = self.slots[a["to"]]
                r["val"] = Tile(r["val"].v + val.v)
                r["merges"] -= 1
                r["ready"] = (end, len(self.log), "data")
        bind = max(waits, key=lambda w: w[0])
        self.ptime[p] = (end, len(self.log), "process")
        self.log.append((name, a, start, end, bind[1], bind[2]))
        self.pc[p] += 1
        return True

    def critical_path(self):
        """Walk back from the last action to finish, through the wait that set each start."""
        i = max(range(len(self.log)), key=lambda i: self.log[i][3])
        path = []
        while i is not None:
            path.append(i)
            i = self.log[i][4]
        busy, wait = defaultdict(float), defaultdict(float)
        for i in path:
            name, a, s, e, pred, why = self.log[i]
            kind = a["op"] if a["kind"] in ("call", "acc") else a.get("verb", a["kind"])
            busy[kind] += e - s
            if pred is not None:
                gap = s - self.log[pred][3]
                if gap > 0:
                    wait["dram latency" if self.log[pred][1]["kind"] == "load" else why] += gap
        return {"on the path": {k: round(v, 1) for k, v in sorted(busy.items(), key=lambda x: -x[1])},
                "waits on the path": {k: round(v, 1) for k, v in wait.items()},
                "actions on the path": len(path)}

    def run(self):
        progress = True
        while progress:
            progress = False
            for p in range(len(self.procs)):
                while self.step(p):
                    progress = True
        blocked = [(self.procs[p][0], self.procs[p][1][self.pc[p]]) for p in range(len(self.procs))
                   if self.pc[p] < len(self.procs[p][1])]
        left = {s: r for s, r in self.slots.items() if r["reads"] != 0}
        return blocked, left


def ambiguous(procs):
    """Reads that could take the wrong residency, so that whether the program completes (and with which values)
    depends on the interleaving. The rule is the C++ checker's (distributed_check.hpp, D4), plus one the C++
    structure check makes:
      - a tile received twice into one slot, which more than one process reads: by name, or by a call that reads
        the slot by slot alone (the writer's own included), which takes any residency;
      - a slot read by more than one process, which a call in another process than its writer reads by slot
        alone, and which receives more than one residency: the call takes whichever residency is there;
      - a slot written by more than one process: its residencies then arrive in an order the interleaving picks
        (the format gives each slot one channel, so one sender; the C++ structure check refuses this, and the
        replay does not run that check, so it refuses it here).
    A slot has one writer. With one reader, each read takes the residency that process's own order gives it; a
    writer reading its own slot by slot alone reads the residency it last wrote."""
    writes = defaultdict(int)
    writers = defaultdict(set)
    readers = defaultdict(set)
    tile_readers = defaultdict(set)              # (slot, tile) -> the processes that read it by name
    slot_only = defaultdict(set)                 # slot -> the processes whose calls read it by slot alone
    residencies = defaultdict(int)
    for p, acts in procs:
        for a in acts:
            if a["kind"] in ("load", "move", "call"):
                for to, tl in [(a["to"], a.get("as_", a["tile"]))] + ([(a["to2"], a["tile2"])] if "to2" in a else []):
                    writes[(to, tl)] += 1
                    writers[to].add(p)
                    residencies[to] += 1
            if a["kind"] in ("move", "push_dma"):
                readers[a["frm"]].add(p)
                tile_readers[(a["frm"], a["tile"])].add(p)
            if "perm" in a:                          # a permuted feed reads its pivot by name too
                readers[a["perm_frm"]].add(p)
                tile_readers[(a["perm_frm"], a["perm"])].add(p)
            if a["kind"] in ("call", "acc"):
                for s, t in zip(a["args"], a["names"]):
                    readers[s].add(p)
                    if t:                            # named: a read by name
                        tile_readers[(s, t)].add(p)
                    else:
                        slot_only[s].add(p)
    name = lambda s: f"{s[0]}[{s[1]}]:{s[2]}"
    by = lambda s, t: tile_readers[(s, t)] | slot_only[s]
    out = [f"{name(s)} receives {t[0]}[{t[1]},{t[2]}] {n} times, and {len(by(s, t))} processes read it: "
           + ", ".join(sorted(by(s, t)))
           for (s, t), n in sorted(writes.items()) if n > 1 and len(by(s, t)) > 1]
    out += [f"{name(s)} receives {residencies[s]} residencies, is read by a call by slot alone, and by "
            f"{len(readers[s])} processes: " + ", ".join(sorted(readers[s]))
            for s in sorted(slot_only) if len(readers[s]) > 1 and residencies[s] > 1 and slot_only[s] - writers[s]]
    out += [f"{name(s)} is written by {len(w)} processes: " + ", ".join(sorted(w))
            for s, w in sorted(writers.items()) if len(w) > 1]
    return out


def missing(out, name, t):
    """The tiles of output `name` no store wrote: a check of values must not take a zero fill for a result."""
    want = {(name, i, j) for i in range(-(-t["rows"] // t["tr"])) for j in range(-(-t["cols"] // t["tc"]))}
    return sorted(want - set(out))


def assemble(out, name, t):
    full = np.zeros((t["rows"], t["cols"]))
    for (n, i, j), v in out.items():
        if n == name:
            full[i * t["tr"]:(i + 1) * t["tr"], j * t["tc"]:(j + 1) * t["tc"]] = v.v
    return full


def reference_lu(a, T):
    """Blocked right-looking LU, the pivot search in the diagonal tile; returns the packed factors and P."""
    a = a.copy()
    n = a.shape[0]
    perm = np.arange(n)
    for k in range(0, n, T):
        e = min(k + T, n)                          # the last tile may be partial
        for d in range(k, e):                      # the diagonal tile, with its rows' swaps on the whole row
            p = d + int(np.argmax(np.abs(a[d:e, d])))
            if p != d:
                a[[d, p]] = a[[p, d]]
                perm[[d, p]] = perm[[p, d]]
            a[d + 1:e, d] /= a[d, d]
            a[d + 1:e, d + 1:e] -= np.outer(a[d + 1:e, d], a[d, d + 1:e])
        L = np.tril(a[k:e, k:e], -1) + np.eye(e - k)
        U = np.triu(a[k:e, k:e])
        a[k:e, e:] = np.linalg.solve(L, a[k:e, e:])
        a[e:, k:e] = np.linalg.solve(U.T, a[e:, k:e].T).T
        a[e:, e:] -= a[e:, k:e] @ a[k:e, e:]
    return a, perm


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("program")
    ap.add_argument("--check", choices=("matmul", "lu"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bytes-per-cycle", type=float, default=64)
    ap.add_argument("--dram-latency", type=float, default=0)
    for op, c in (("gemm", 48), ("gemm-sub", 48), ("trsm", 48), ("getrf", 160), ("laswp", 16), ("add", 16)):
        ap.add_argument(f"--t-{op}", type=float, default=c)
    ap.add_argument("--json")
    a = ap.parse_args()
    if not (np.isfinite(a.bytes_per_cycle) and a.bytes_per_cycle > 0):
        raise SystemExit(f"replay: --bytes-per-cycle must be a finite number above 0 (got {a.bytes_per_cycle})")
    costs = (a.dram_latency, a.t_gemm, a.t_gemm_sub, a.t_trsm, a.t_getrf, a.t_laswp, a.t_add)
    if not all(np.isfinite(c) and c >= 0 for c in costs):         # NaN fails both tests
        raise SystemExit("replay: a latency or a call's cycles must be a finite number, 0 or more")
    with open(a.program) as f:
        tensors, channels, procs = parse(f.read())
    nodes = tensors.pop("__mesh__", None)
    cost = dict(bytes_per_cycle=a.bytes_per_cycle, dram_latency=a.dram_latency, gemm=a.t_gemm, gemm_sub=a.t_gemm_sub,
                trsm=a.t_trsm, getrf=a.t_getrf, laswp=a.t_laswp, add=a.t_add)
    # the static check first: an ambiguous program's run depends on the interleaving, so it is not run at all
    twice = ambiguous(procs)
    if twice:
        print(json.dumps({"program": a.program, "ambiguous reads": twice[:8], "result": "FAIL"}, indent=1))
        sys.exit(1)
    r = Replay(tensors, channels, procs, a.seed, cost)
    blocked, left = r.run()
    res = {"program": a.program, "actions": len(r.log), "cost": cost}
    ok = True
    if blocked:
        ok = False
        res["liveness"] = "BLOCKED: " + "; ".join(f"{p} at line {x['line']}" for p, x in blocked[:8])
    elif left:
        ok = False
        res["liveness"] = f"{len(left)} residencies left with reads"
    else:
        res["liveness"] = "pass"
    makespan = max(x[3] for x in r.log) if r.log else 0.0     # empty: nothing could run
    res["makespan cycles"] = round(makespan, 1)
    if r.log and not blocked:
        res["critical path"] = r.critical_path()
    busy = defaultdict(float)
    for p, x, s, e, *_ in r.log:
        if x["kind"] in ("call", "acc"):
            busy[p] += e - s
    if busy:
        res["fabric busy, max node (cycles)"] = round(max(busy.values()), 1)
        if makespan > 0:                         # every node of the mesh, idle ones included
            res["fabric utilisation (mean over nodes)"] = round(sum(busy.values()) / (nodes or len(busy)) / makespan, 3)
    out_name = {"matmul": "C", "lu": "LU"}.get(a.check)
    compare = not blocked
    if out_name and compare:
        gone = missing(r.out, out_name, tensors[out_name])
        if gone:
            ok = False
            res["values"] = f"FAIL: {len(gone)} tile(s) of {out_name} never stored, e.g. " + \
                ", ".join(f"{n}[{i},{j}]" for n, i, j in gone[:4])
            compare = False
    if a.check == "matmul" and compare:
        A = tensors["A"]["full"]
        B = tensors["B"]["full"]
        C = assemble(r.out, "C", tensors["C"])
        res["values"] = "pass (exact)" if np.array_equal(C, A @ B) else "FAIL"
        ok &= res["values"].startswith("pass")
    if a.check == "lu" and compare:
        A = tensors["A"]["full"]
        T = tensors["A"]["tr"]
        got = assemble(r.out, "LU", tensors["LU"])
        ref, perm = reference_lu(A, T)
        err_ref = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
        L = np.tril(got, -1) + np.eye(A.shape[0])
        U = np.triu(got)
        err_rec = float(np.max(np.abs(L @ U - A[perm])) / np.max(np.abs(A)))
        res["values: against the reference LU (max rel)"] = f"{err_ref:.1e}"
        res["values: P.A = L.U (max rel)"] = f"{err_rec:.1e}"
        ok &= err_ref < 1e-9 and err_rec < 1e-9
        # the pivot's path: each step's getrf, and when its factored tile is in place at the last node that needs it
        steps = []
        for p, x, s, e, *_ in r.log:
            if x["kind"] == "call" and x["op"] == "getrf":
                steps.append(dict(k=x["tile"][1], getrf_start=round(s, 1), getrf_end=round(e, 1)))
        def at_last_reader(name, fallback):
            """When a tile was in place at its last reader: for each slot a feed reads it from, when it arrived in
            that slot (by a push, or the owner's own drain); a copy in another slot does not count."""
            sources = {x["frm"] for p, x, s, e, *_ in r.log if x["kind"] == "move" and x["verb"] == "feed" and x["tile"] == name}
            sources |= {x["perm_frm"] for p, x, s, e, *_ in r.log if x["kind"] == "move" and x.get("perm") == name}  # a pivot's reader
            arrived = {}
            for p, x, s, e, *_ in r.log:
                if x["kind"] == "move" and x["verb"] in ("push", "drain") and x["tile"] == name and x["to"] in sources:
                    arrived[x["to"]] = min(arrived.get(x["to"], e), e)
            return round(max(arrived.values()), 1) if arrived else fallback

        for st in steps:
            # the factored tile, and the pivot tile P[k] it travels beside (docs/plans/lu-at-lca.md §3.3)
            st["A[k,k] at the last reader"] = at_last_reader(("LU", st["k"], st["k"]), st["getrf_end"])
            st["P[k] at the last reader"] = at_last_reader(("P", st["k"], 0), st["getrf_end"])
        res["steps"] = steps
    res["result"] = "pass" if ok else "FAIL"
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
