#!/usr/bin/env python3
"""
A reference binder for distributed LU on a DMM mesh, written to study binding
(docs/analysis/domain-flow-program-models/06-binding-lu.md). Like bind_matmul.py it binds one schedule family by
hand-written rules; it is not the compiler the plan calls for.

THE ALGORITHM is the flat machine's LU (kpu-csp-gen --algo lu): right-looking, the pivot search confined to the
diagonal tile. For each step k:

    getrf    A[k,k]                         factor; its row swaps are a second result, the pivot tile P[k]
    laswp    A[k,g], g < k                  P[k]'s row swaps, on the finished L tiles to its left: a permuted feed
                                            (the BlockMover's write into L2), then a drain of LU[k,g]
    trsm_ll  A[k,j], j > k                  a permuted feed as S[k,j], then solve with L[k,k]: U's row panel
    trsm_ur  A[i,k], i > k                  solve with U[k,k]: L's column panel
    gemm_sub A[i,j] -= A[i,k] . A[k,j]      the trailing update, i, j > k

NAMES: in place on the flat machine, single assignment here. A tile's versions are A[i,j] (loaded), A<k>[i,j] (after
step k - 1's call, a temp tensor) and LU[i,j] (its last version, stored). A read names the version it reads, so no
read can take an older version still in the slot (06 §6.4).

THE BINDING:
    distribution   blocked (node (r, c) owns rows r*a .. and columns c*b ..) or cyclic (rows r, r + P, ...)
    broadcasts     each broadcast is two chains from the tile's owner (D3), one hop a push, out to the farthest
                   node that needs it; a node in between forwards it
                   - A[k,k] along its mesh row (to A[k,*]'s owners) and its mesh column (to A[*,k]'s)
                   - P[k], the pivot (an int32 vector tile, temp), along its mesh row only: each permuted feed of
                     row k reads it in its node's L3 (docs/plans/lu-at-lca.md §3.3, step 4)
                   - L tile A[i,k] along its mesh row, U tile A[k,j] down (and up) its mesh column
    loads, stores  A starts in DRAM and ends there. An edge node loads and stores through its own DMA engine; an
                   interior node's tiles pass through the nearer of its column's edge nodes, unless a broadcast
                   already left the final version there, whose copy is then stored. Loads are just in
                   time: each tile is loaded just before the step-0 call that first reads it, so the DMA's pool
                   holds a tile or two, not the node's share of A. Row k is stored once step k has finished with it.
    home           every owned tile's current version lives in its node's drain pool; its first version lives
                   in the pool of the channel that delivered it, until step 0 reads it
    order          --order panel-first sends step k's whole L panel before its update, so a node holds its share
                   of the panel (a tiles) while it updates; --order streamed sends L tile A[i,k] just before
                   row i's update, so a node holds one or two
    look-ahead     --lookahead L: each update is emitted in order of the panel that next reads its tile, and step
                   k's update must all be emitted before panel k + 1 + L (D5). L = 0 is the plain order; L = 1
                   lets panel k + 1 start before the bulk of step k's update. --defer all holds back every
                   node's update; --defer panel-nodes holds back only the nodes with work in the coming panel,
                   and every other node updates as early as it can
    buffers        every pool has at least --min-buffers slots (default 2: double buffering)

Every slot is allocated by replaying the emission order, and the pools are sized from that replay. A slot fills only
after the reads of its previous residency, in that order, so the emission order is one complete execution. A slot
never holds one tile name twice, so every read (a tile, in a slot) has exactly one residency to take. With that, the
processes are deterministic, and every execution completes. replay.py checks both independently, on the text.

Usage:
    bind_lu.py --dist blocked|cyclic --deploy kpu_dmm_2x2.json --mesh 2x2 --size 64 --tile 16 [--lookahead L]
               [--defer all|panel-nodes] [--min-buffers 2] [--order panel-first|streamed] [-o lu.dcsp]
               [--summary summary.json]

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict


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
    with open(path) as f:
        d = json.load(f)
    controllers = next(find(d, "controllers"))
    engines = controllers * next(find(d, "engines_per_controller"), 1)
    rows, cols = d["array"]["rows"], d["array"]["cols"]
    return next(find(d, "capacity_tiles")), next(find(d, "slots")), controllers, engines, rows, cols


class Res:
    """A residency: one tile version in one slot of one channel's pool, from its write to its last read."""
    __slots__ = ("id", "chan", "tile", "w", "reads", "slot")
    count = 0

    def __init__(self, chan, tile, w):
        Res.count += 1
        self.id, self.chan, self.tile, self.w, self.reads, self.slot = Res.count, chan, tile, w, [], None


class Binder:
    SIDES = {"N": (-1, 0), "S": (1, 0), "W": (0, -1), "E": (0, 1)}

    def __init__(self, dist, R, C, size, tile, limits, lookahead, min_buffers, order="panel-first", defer="all"):
        self.L3, self.L2, self.MCS, self.ENGINES = limits
        self.R, self.C, self.size, self.tile = R, C, size, tile
        if min(R, C, size, tile) <= 0:
            sys.exit(f"bind_lu: the mesh ({R}x{C}), the size ({size}) and the tile ({tile}) must be positive")
        if lookahead < 0:
            sys.exit(f"bind_lu: --lookahead is a number of panels ahead, 0 or more (got {lookahead})")
        if size % tile:
            sys.exit(f"bind_lu: {size} is not a whole number of {tile}-wide tiles; the LU tile functions take square tiles")
        self.Nt = size // tile
        if self.Nt < 2:
            sys.exit(f"bind_lu: A is one tile, so nothing reads getrf's pivot P[0]; bind two tiles or more")
        if self.Nt % R or self.Nt % C:
            sys.exit(f"bind_lu: A's {self.Nt}x{self.Nt} tiles do not divide over the {R}x{C} mesh")
        a, b = self.Nt // R, self.Nt // C
        if dist == "blocked":
            self.owner = lambda i, j: (i // a) * C + j // b
        else:
            self.owner = lambda i, j: (i % R) * C + j % C
        self.dist, self.lookahead, self.min_buffers, self.order, self.defer = dist, lookahead, min_buffers, order, defer
        self.sent = set()                        # the L tiles already broadcast
        self.actions = []            # in emission order: dicts with proc, kind, res refs, purpose
        self.chans = {}              # name -> {name, sender, to, node, res: [Res], credits}
        self.cur = {}                # (i, j) -> the tile's current version (a Res in l3)
        self.rx = {}                 # (source Res id, node) -> the copy a broadcast left at that node
        self.calls = defaultdict(Counter)        # step -> node -> calls
        self.temps = set()                       # the steps whose versions are named A<k>
        # DMA engines: one per edge node, in node order
        self.engine = {}
        e = 0
        for t in range(R * C):
            if self.edge_side(t):
                self.engine[t] = (e % self.MCS, e // self.MCS)
                e += 1
        if e > self.ENGINES:
            sys.exit(f"bind_lu: {e} edge nodes load and store, one DMA engine each, and the device has {self.ENGINES}")

    # ---- the mesh
    def rc(self, t):
        return divmod(t, self.C)

    def node(self, r, c):
        return r * self.C + c

    def edge_side(self, t):
        """The side whose port is onto the periphery, for this node's DMA flows; None for an interior node."""
        r, c = self.rc(t)
        if r == 0:
            return "N"
        if r == self.R - 1:
            return "S"
        if c == 0:
            return "W"
        if c == self.C - 1:
            return "E"
        return None

    def neighbour(self, t, side):
        r, c = self.rc(t)
        dr, dc = self.SIDES[side]
        return self.node(r + dr, c + dc)

    def side_towards(self, u, v):
        (ru, cu), (rv, cv) = self.rc(u), self.rc(v)
        return "E" if cv > cu else "W" if cv < cu else "S" if rv > ru else "N"

    def route_from_edge(self, t):
        """The nodes a tile crosses from the DMA's edge node to t, both ends included."""
        if self.edge_side(t):
            return [t]
        r, c = self.rc(t)
        r0 = 0 if r <= (self.R - 1) / 2 else self.R - 1
        step = 1 if r > r0 else -1
        return [self.node(x, c) for x in range(r0, r + step, step)]

    # ---- channels and actions
    @staticmethod
    def proc_name(role, t=None, eng=None):
        return f"dma[{eng[0]}, {eng[1]}]" if role == "dma" else f"{role}[{t}]"

    def chan(self, name, sender, to, node, credits=None):
        if name not in self.chans:
            self.chans[name] = {"name": name, "sender": sender, "to": to, "node": node, "res": [], "credits": credits}
        return self.chans[name]

    def emit(self, proc, kind, purpose=None, **kw):
        a = dict(proc=proc, kind=kind, purpose=purpose, **kw)
        self.actions.append(a)
        return len(self.actions) - 1

    def read(self, res, idx):
        res.reads.append(idx)

    def write(self, chan, tile, idx):
        r = Res(chan, tile, idx)
        chan["res"].append(r)
        return r

    @staticmethod
    def A(i, j):
        return f"A[{i},{j}]"

    def version(self, i, j, k, final):
        """The name of tile (i, j) after its call at step k: each version is written once (single assignment)."""
        if final:
            return f"LU[{i},{j}]"
        self.temps.add(k + 1)
        return f"A{k + 1}[{i},{j}]"

    def hop(self, src, u, v, tile, purpose):
        """Push tile from residency src at node u one hop to its neighbour v."""
        side = self.side_towards(u, v)
        ch = self.chan(f"{side.lower()}{u}to{v}", self.proc_name(f"bm.{side}", u), "l3", v)
        i = self.emit(self.proc_name(f"bm.{side}", u), "push", purpose, src=src, ch=ch, tile=tile)
        self.read(src, i)
        dst = self.write(ch, tile, i)
        self.actions[i]["dst"] = dst
        return dst

    def load(self, i, j):
        t = self.owner(i, j)
        route = self.route_from_edge(t)
        e = route[0]
        ch = self.chan(f"in{e}", self.proc_name("dma", eng=self.engine[e]), "l3", e)
        idx = self.emit(self.proc_name("dma", eng=self.engine[e]), "load", "load", ch=ch, tile=self.A(i, j))
        res = self.write(ch, self.A(i, j), idx)
        self.actions[idx]["dst"] = res
        for u, v in zip(route, route[1:]):
            res = self.hop(res, u, v, self.A(i, j), "load transit")
        self.cur[(i, j)] = res

    def store(self, i, j):
        t = self.owner(i, j)
        res = self.cur[(i, j)]
        route = list(reversed(self.route_from_edge(t)))
        # reuse is deliberate: if a broadcast already left this version on the way to the edge, store that copy
        for x in range(len(route) - 1, 0, -1):
            if (res.id, route[x]) in self.rx:
                res, route = self.rx[(res.id, route[x])], route[x:]
                break
        for u, v in zip(route, route[1:]):
            res = self.hop(res, u, v, res.tile, "store transit")
        e = route[-1]
        side = self.edge_side(e)
        eng = self.engine[e]
        ch = self.chan(f"st{e}", self.proc_name(f"bm.{side}", e), "dma", eng, credits=2)
        idx = self.emit(self.proc_name(f"bm.{side}", e), "push_dma", "store", src=res, ch=ch, tile=res.tile, eng=eng)
        self.read(res, idx)
        self.emit(self.proc_name("dma", eng=eng), "store", "store", ch=ch, tile=res.tile)

    def feed(self, t, role, src, tile, perm=None, as_=None):
        """A feed into L2; with perm (a pivot residency in this node's L3) its rows land in the pivot's order, and
        the result is named as_ (single assignment: new values, a new name)."""
        ch = self.chan(f"f{role}{t}", self.proc_name(f"bm.{role}", t), "l2", t)
        idx = self.emit(self.proc_name(f"bm.{role}", t), "feed", "feed", src=src, ch=ch, tile=tile, perm=perm)
        self.read(src, idx)
        if perm is not None:
            self.read(perm, idx)
        dst = self.write(ch, as_ or tile, idx)
        self.actions[idx]["dst"] = dst
        return dst

    def call(self, t, op, args, tile, k, tile2=None):
        """A call; with tile2, a second result through the same channel (getrf's pivot). Returns its result(s)."""
        ch = self.chan(f"cc{t}", self.proc_name("cf", t), "l2", t)
        idx = self.emit(self.proc_name("cf", t), "call", op, op=op, args=args, ch=ch, tile=tile)
        for a in args:
            self.read(a, idx)
        dst = self.write(ch, tile, idx)
        self.actions[idx]["dst"] = dst
        self.calls[k][t] += 1
        if tile2 is None:
            return dst
        dst2 = self.write(ch, tile2, idx)
        self.actions[idx]["dst2"] = dst2
        return dst, dst2

    def drain(self, t, src, tile):
        ch = self.chan(f"dc{t}", self.proc_name("bm.c", t), "l3", t)
        idx = self.emit(self.proc_name("bm.c", t), "drain", "drain", src=src, ch=ch, tile=tile)
        self.read(src, idx)
        dst = self.write(ch, tile, idx)
        self.actions[idx]["dst"] = dst
        return dst

    def at(self, src, t):
        """Where node t finds the version src: its own home slot, or the copy a broadcast left."""
        return src if self.owner(*self.key_of(src)) == t else self.rx[(src.id, t)]

    @staticmethod
    def key_of(res):
        """The tile's (i, j); a pivot tile P[k] is its diagonal tile's, (k, k)."""
        ix = res.tile[res.tile.index("[") + 1:-1].split(",")
        return (int(ix[0]), int(ix[0])) if len(ix) == 1 else (int(ix[0]), int(ix[1]))

    def broadcast(self, src, needers, purpose):
        """Two chains from the owner of src, along its row (needers in the same row) or column, to the farthest."""
        t = self.owner(*self.key_of(src))
        r, c = self.rc(t)
        needers = set(needers) - {t}
        for u in needers:
            assert self.rc(u)[0] == r or self.rc(u)[1] == c, "a broadcast stays in its row or its column"
        row = [u for u in needers if self.rc(u)[0] == r]
        col = [u for u in needers if self.rc(u)[1] == c]
        chains = []
        if row:
            east = max(self.rc(u)[1] for u in row)
            west = min(self.rc(u)[1] for u in row)
            if east > c:
                chains.append([self.node(r, x) for x in range(c, east + 1)])
            if west < c:
                chains.append([self.node(r, x) for x in range(c, west - 1, -1)])
        if col:
            south = max(self.rc(u)[0] for u in col)
            north = min(self.rc(u)[0] for u in col)
            if south > r:
                chains.append([self.node(x, c) for x in range(r, south + 1)])
            if north < r:
                chains.append([self.node(x, c) for x in range(r, north - 1, -1)])
        for chain in chains:
            res = src
            for u, v in zip(chain, chain[1:]):
                res = self.hop(res, u, v, src.tile, purpose)
                self.rx[(src.id, v)] = res

    # ---- the algorithm
    def mine(self, t, tiles):
        return [(i, j) for (i, j) in tiles if self.owner(i, j) == t]

    def panel(self, k):
        Nt = self.Nt
        t0 = self.owner(k, k)
        if k == 0:
            self.load(0, 0)
        x = self.feed(t0, "x", self.cur[(k, k)], self.cur[(k, k)].tile)
        out = self.version(k, k, k, True)
        f, fp = self.call(t0, "getrf", [x], out, k, f"P[{k}]")
        self.cur[(k, k)] = self.drain(t0, f, out)
        pk = self.drain(t0, fp, f"P[{k}]")
        akk = self.cur[(k, k)]
        row_tiles = [(k, j) for j in range(Nt) if j != k]
        col_tiles = [(i, k) for i in range(k + 1, Nt)]
        # A[k,k] to the trsm tiles' owners; P[k] to row k's (laswp and trsm_ll), along the mesh row
        self.broadcast(akk, {self.owner(i, j) for i, j in row_tiles + col_tiles if i > k or j > k}, "A[k,k] broadcast")
        self.broadcast(pk, {self.owner(*p) for p in row_tiles}, "P[k] broadcast")
        for t in range(self.R * self.C):
            mine = self.mine(t, row_tiles + col_tiles)
            if not mine:
                continue
            a = self.feed(t, "a", self.at(akk, t), akk.tile) if any(i > k or j > k for i, j in mine) else None
            for (i, j) in mine:
                op = "laswp" if i == k and j < k else "trsm_ll" if i == k else "trsm_ur"
                if k == 0:
                    self.load(i, j)
                out = self.version(i, j, k, op != "trsm_ur")          # an L tile's last version is its row's laswp
                src = self.cur[(i, j)]
                if op == "laswp":                                     # the swap alone: a permuted feed, then home
                    x = self.feed(t, "x", src, src.tile, self.at(pk, t), out)
                    self.cur[(i, j)] = self.drain(t, x, out)
                    continue
                if op == "trsm_ll":                                   # swapped on the feed, then solved
                    self.swapped = True
                    x = self.feed(t, "x", src, src.tile, self.at(pk, t), f"S[{i},{j}]")
                else:
                    x = self.feed(t, "x", src, src.tile)
                self.cur[(i, j)] = self.drain(t, self.call(t, op, [a, x], out, k), out)
        self.panel_src = getattr(self, "panel_src", {})
        for i in range(k + 1, Nt):
            self.panel_src[(i, k)] = self.cur[(i, k)]
            if self.order == "panel-first":
                self.send_l(i, k)
        for j in range(k + 1, Nt):
            self.broadcast(self.cur[(k, j)], {self.owner(i, j) for i in range(k + 1, Nt)}, "U panel broadcast")
        for j in range(k + 1, Nt):
            self.panel_src[(k, j)] = self.cur[(k, j)]

    def send_l(self, i, k):
        """Broadcast L tile A[i,k] along its mesh row, once."""
        if (i, k) not in self.sent:
            self.sent.add((i, k))
            self.broadcast(self.panel_src[(i, k)], {self.owner(i, j) for j in range(k + 1, self.Nt)}, "L panel broadcast")

    def update(self, k, tiles):
        if self.order == "streamed":
            return self.update_streamed(k, tiles)
        for t in range(self.R * self.C):
            mine = sorted(self.mine(t, tiles))
            if not mine:
                continue
            js = sorted({j for _, j in mine})
            ub = {j: self.feed(t, "b", self.at(self.panel_src[(k, j)], t), self.panel_src[(k, j)].tile) for j in js}
            for i in sorted({i for i, _ in mine}):
                row = [j for (ii, j) in mine if ii == i]
                if k == 0:
                    for j in row:
                        self.load(i, j)
                la = self.feed(t, "a", self.at(self.panel_src[(i, k)], t), self.panel_src[(i, k)].tile)
                for j in row:
                    x = self.feed(t, "x", self.cur[(i, j)], self.cur[(i, j)].tile)
                    out = self.version(i, j, k, False)
                    r = self.call(t, "gemm_sub", [x, la, ub[j]], out, k)
                    self.cur[(i, j)] = self.drain(t, r, out)

    def update_streamed(self, k, tiles):
        """Row by row: send L tile A[i,k], then every node updates its tiles of row i. A node feeds each U tile
        into its L2 at its first use in this pass and keeps it there to the pass's end."""
        ub = {}
        for i in sorted({i for i, _ in tiles}):
            self.send_l(i, k)
            for t in range(self.R * self.C):
                row = sorted(j for (ii, j) in self.mine(t, tiles) if ii == i)
                if not row:
                    continue
                for j in row:
                    if (t, j) not in ub:
                        ub[(t, j)] = self.feed(t, "b", self.at(self.panel_src[(k, j)], t), self.panel_src[(k, j)].tile)
                if k == 0:
                    for j in row:
                        self.load(i, j)
                la = self.feed(t, "a", self.at(self.panel_src[(i, k)], t), self.panel_src[(i, k)].tile)
                for j in row:
                    x = self.feed(t, "x", self.cur[(i, j)], self.cur[(i, j)].tile)
                    out = self.version(i, j, k, False)
                    r = self.call(t, "gemm_sub", [x, la, ub[(t, j)]], out, k)
                    self.cur[(i, j)] = self.drain(t, r, out)

    def store_row(self, k):
        for j in range(self.Nt):
            self.store(k, j)

    def bind(self):
        """Emit the program. Each step's update is split by the panel that needs each tile: tile (i, j) is next
        read by panel min(i, j). Before panel d, the binder emits every update a tile of panel d still needs, and
        every update of step d - 1 - lookahead or earlier (the window), in order of the panel that needs them and
        then of step. Lookahead 0 is the plain order: all of step k's update, then panel k + 1."""
        Nt, L = self.Nt, self.lookahead
        pending = {(k, i, j) for k in range(Nt) for i in range(k + 1, Nt) for j in range(k + 1, Nt)}
        left = Counter(k for k, _, _ in pending)           # step k's updates not yet emitted
        stored = set()

        def emit(items):
            for k, i, j in items:
                pending.discard((k, i, j))
                left[k] -= 1
            groups = []                                  # consecutive items of one deadline and step, as one pass
            for x in sorted(items, key=lambda x: (min(x[1], x[2]), x[0], x[1], x[2])):
                key = (min(x[1], x[2]), x[0])
                if not groups or groups[-1][0] != key:
                    groups.append((key, []))
                groups[-1][1].append((x[1], x[2]))
            for (d, k), tiles in groups:
                self.update(k, tiles)

        def store_done(upto):
            for r in range(upto + 1):
                if r not in stored and left[r] == 0:
                    stored.add(r)
                    self.store_row(r)

        def panel_nodes(d):
            return {self.owner(i, j) for i in range(Nt) for j in range(Nt) if i == d or (j == d and i > d)}

        self.panel(0)
        for d in range(1, Nt):
            due = [x for x in pending if min(x[1], x[2]) == d or x[0] <= d - 1 - L]
            if self.defer == "panel-nodes":
                # only a node with work in panel d defers; every other node does all it can now
                busy = panel_nodes(d)
                due += [x for x in pending if x[0] <= d - 1 and self.owner(x[1], x[2]) not in busy and x not in due]
            emit(due)
            self.panel(d)
            store_done(d - 1)
        emit(list(pending))
        store_done(Nt - 1)
        self.allocate()

    # ---- slots
    def allocate(self):
        """Per channel, give each residency a slot free at its write, in emission order; size the pool from it."""
        for ch in self.chans.values():
            if ch["to"] == "dma":
                continue
            free_at = [-1] * max(self.min_buffers, 1)    # per slot: the emission index of its residency's last read
            held = [set() for _ in free_at]               # per slot: the tile names it has held
            readers = [None] * len(free_at)               # per L2 slot: the processes that read its residencies
            for r in sorted(ch["res"], key=lambda r: r.w):
                assert r.reads, f"{r.tile} in {ch['name']} is never read"
                # a read names its tile and slot, so a slot never holds one name twice: a second copy of a tile
                # (a broadcast's, then a store's transit) would let a read take the wrong one
                # In L2 a call reads its operands by slot alone, so an L2 slot's residencies are all read by the same
                # processes: a permuted feed's laswp result (drained by bm.c) never shares a slot with a call's
                # operand (read by cf), or the call could take it (D4's ambiguity rule, #739)
                who = frozenset(self.actions[i]["proc"] for i in r.reads) if ch["to"] == "l2" else None
                ready = [s for s, f in enumerate(free_at)
                         if f < r.w and r.tile not in held[s] and readers[s] in (None, who)]
                if ready:
                    s = min(ready, key=lambda s: free_at[s])     # the least recently freed
                else:
                    free_at.append(-1)
                    held.append(set())
                    readers.append(None)
                    s = len(free_at) - 1
                free_at[s] = max(r.reads)
                held[s].add(r.tile)
                readers[s] = who
                r.slot = s
            ch["size"] = len(free_at)
        # lay each node's pools out in its L3 and L2
        self.base, use = {}, defaultdict(int)
        for ch in self.chans.values():
            if ch["to"] == "dma":
                continue
            key = (ch["to"], ch["node"])
            self.base[ch["name"]] = use[key]
            use[key] += ch["size"]
        self.use = use
        bad = [f"{p}[{n}] needs {u} slots" for (p, n), u in sorted(use.items())
               if u > (self.L3 if p == "l3" else self.L2)]
        if bad:
            sys.exit(f"bind_lu: the slots do not fit the node (L3 {self.L3}, L2 {self.L2}): " + "; ".join(bad))

    def slot(self, r):
        ch = r.chan
        return f"{ch['to']}[{ch['node']}]:{self.base[ch['name']] + r.slot}"

    # ---- text
    def text(self):
        out = ["dcsp 1", f"program lu machine mesh({self.R}x{self.C}) {{",
               f"  tensor A[{self.size},{self.size}] fp32 tile {self.tile}x{self.tile} in;"]
        out += [f"  tensor A{k}[{self.size},{self.size}] fp32 tile {self.tile}x{self.tile} temp;" for k in sorted(self.temps)]
        if getattr(self, "swapped", False):
            out.append(f"  tensor S[{self.size},{self.size}] fp32 tile {self.tile}x{self.tile} temp;")
        out += [f"  tensor LU[{self.size},{self.size}] fp32 tile {self.tile}x{self.tile} out;",
                f"  vector P[{self.size}] int32 tile {self.tile} temp;", ""]
        for ch in self.chans.values():
            if ch["to"] == "dma":
                out.append(f"  channel {ch['name']} : {ch['sender']} -> dma[{ch['node'][0]}, {ch['node'][1]}] "
                           f"credits {ch['credits']};")
            else:
                b = self.base[ch["name"]]
                slots = ", ".join(str(b + s) for s in range(ch["size"]))
                out.append(f"  channel {ch['name']} : {ch['sender']} -> {ch['to']}[{ch['node']}] slots {slots};")
        procs, order = defaultdict(list), []
        for a in self.actions:
            if a["proc"] not in procs:
                order.append(a["proc"])
            procs[a["proc"]].append(self.action_text(a))
        for p in order:
            out += ["", f"  process {p} {{"] + ["    " + x for x in procs[p]] + ["  }"]
        out.append("}")
        return "\n".join(out) + "\n"

    def action_text(self, a):
        k, ch = a["kind"], a["ch"]
        if k == "load":
            return f"load {a['tile']} to {self.slot(a['dst'])} reads {len(a['dst'].reads)} via {ch['name']};"
        if k in ("push", "feed", "drain"):
            perm = ""
            if a.get("perm") is not None:
                perm = f" permute {a['perm'].tile} from {self.slot(a['perm'])} as {a['dst'].tile}"
            return (f"{k} {a['tile']} from {self.slot(a['src'])} to {self.slot(a['dst'])}{perm} "
                    f"reads {len(a['dst'].reads)} via {ch['name']};")
        if k == "push_dma":
            return f"push {a['tile']} from {self.slot(a['src'])} to dma[{a['eng'][0]}, {a['eng'][1]}] via {ch['name']};"
        if k == "store":
            return f"store {a['tile']} via {ch['name']};"
        args = ", ".join(self.slot(x) for x in a["args"])
        second = ""
        if "dst2" in a:
            d2 = a["dst2"]
            second = f", {d2.tile} at {self.slot(d2)} reads {len(d2.reads)}"
        return (f"call {a['op']}({args}) to {a['tile']} at {self.slot(a['dst'])} reads {len(a['dst'].reads)}{second} "
                f"via {ch['name']};")

    # ---- what the binding costs
    def summary(self):
        c = Counter()
        for a in self.actions:
            if a["kind"] == "load":
                c["DRAM loads"] += 1
            elif a["kind"] == "store":
                c["DRAM stores"] += 1
            elif a["kind"] == "push":
                c[f"pushes: {a['purpose']}"] += 1
                c["mesh pushes (tile-hops)"] += 1
            elif a["kind"] == "feed":
                c["feeds L3->L2"] += 1
            elif a["kind"] == "drain":
                c["drains L2->L3"] += 1
            elif a["kind"] == "call":
                c[f"calls: {a['op']}"] += 1
        nodes = self.R * self.C
        l3 = [self.use.get(("l3", t), 0) for t in range(nodes)]
        l2 = [self.use.get(("l2", t), 0) for t in range(nodes)]
        work = [sum(self.calls[k][t] for k in self.calls) for t in range(nodes)]
        # balance: each step's busiest node bounds that step; the ideal spreads each step over every node
        per_step_max = sum(max(self.calls[k].values()) for k in self.calls)
        per_step_ideal = sum(sum(self.calls[k].values()) / nodes for k in self.calls)
        return {
            "mesh": f"{self.R}x{self.C}", "size": self.size, "tile": self.tile, "dist": self.dist,
            "lookahead": self.lookahead, "defer": self.defer, "min_buffers": self.min_buffers, "order": self.order,
            "counts": dict(sorted(c.items())),
            "L3 slots per node (max)": max(l3), "L3 slots per node": l3,
            "L2 slots per node (max)": max(l2),
            "home pool per node": [self.chans[f"dc{t}"]["size"] if f"dc{t}" in self.chans else 0 for t in range(nodes)],
            "calls per node": work,
            "balance": round(per_step_ideal / per_step_max, 3),
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dist", choices=("blocked", "cyclic"), required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--deploy", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--tile", type=int, required=True)
    ap.add_argument("--lookahead", type=int, default=0)
    ap.add_argument("--min-buffers", type=int, default=2)
    ap.add_argument("--order", choices=("panel-first", "streamed"), default="panel-first")
    ap.add_argument("--defer", choices=("all", "panel-nodes"), default="all")
    ap.add_argument("-o", "--out")
    ap.add_argument("--summary")
    a = ap.parse_args()
    R, C = (int(x) for x in a.mesh.lower().split("x"))
    limits = deck(a.deploy)
    if (R, C) != limits[4:]:
        sys.exit(f"bind_lu: --mesh {R}x{C}, but {a.deploy} is a {limits[4]}x{limits[5]} mesh")
    if a.min_buffers < 1:
        sys.exit(f"bind_lu: --min-buffers is 1 (single) or more (got {a.min_buffers})")
    b = Binder(a.dist, R, C, a.size, a.tile, limits[:4], a.lookahead, a.min_buffers, a.order, a.defer)
    b.bind()
    text = b.text()
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    if a.summary:
        with open(a.summary, "w") as f:
            json.dump(b.summary(), f, indent=1)


if __name__ == "__main__":
    main()
