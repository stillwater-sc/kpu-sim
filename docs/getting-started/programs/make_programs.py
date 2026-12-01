#!/usr/bin/env python3
"""Write the getting-started tutorial's larger level-2 programs (04 to 07) for a 4 x 4 DMM KPU.

    python3 make_programs.py            # (re)write 04_distribute.dcsp .. 07_matmul.dcsp here
    python3 make_programs.py --check    # exit 1 if a committed program differs from what this writes

Programs 00 to 03 are short and written by hand. These four are too long to write by hand, so this
script writes them, and it is written to be read: docs/getting-started/README.md walks through it.

The machine: a 4 x 4 mesh, node n = 4*r + c (row r, column c). Tile [i,j] of a 64 x 64 matrix with
16 x 16 tiles lives at node (i, j), the node in row i, column j. Every node has an L3 (16 slots), a
compute tile with an L2 (8 slots), four send movers (bm.N, bm.E, bm.S, bm.W, one hop each), the
feed movers bm.a and bm.b (L3 -> L2), the compute fabric cf (L2 -> L2) and the drain mover bm.c
(L2 -> L3). A DMA engine reaches the mesh only at an edge node.

Three facts keep every program here free of deadlock, and simple to read:

1. Every L3 residency gets its own slot (no node needs more than its 16), so no write in L3 ever
   waits for a credit. Each residency states its reads exactly: the program states its reuse.
2. A tile's route: each mover sends in the order (phase, k, hop), and a push that is a tile's h-th
   hop waits only for its (h-1)-th, which every mover sends before any h-th hop of the same phase
   and k. So a tile's hops never wait on one another in a cycle.
3. Step 6's row reduction is a chain, not a route: the sum each node sends west waits, through a
   feed, an add and a drain, for the sum from the node directly east, and the eastmost node starts
   with no incoming sum. Its pushes come last on their movers (phase 4), after every route.
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = 4                       # mesh rows and columns, and the matrices' tiles per side

MEMORY = """\
  // The memory image: the same four inputs, first and in this order, in every program, so every
  // program sees the same values (kpu-run synthesizes an input from its place in this list).
  tensor A[64,64] int8 tile 16x16 in;     // the first matrix: 4 x 4 tiles of 16 x 16
  tensor B[64,64] int8 tile 16x16 in;     // the second matrix
  tensor v[64,1] int8 tile 16x1 in;       // the vector: 4 tiles of 16
  tensor X[64,64] int32 tile 16x16 in;    // a 32-bit matrix, for the transpose
"""


def node(r, c):
    return N * r + c


def rc(n):
    return divmod(n, N)


def is_edge(n):
    r, c = rc(n)
    return r in (0, N - 1) or c in (0, N - 1)


EDGES = [n for n in range(N * N) if is_edge(n)]
STEP = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}


def neighbour(n, side):
    r, c = rc(n)
    dr, dc = STEP[side]
    return node(r + dr, c + dc)


def exit_side(n):
    """The side of an edge node that faces the periphery (its DMA port)."""
    r, c = rc(n)
    return "N" if r == 0 else "S" if r == N - 1 else "W" if c == 0 else "E"


def engine(n):
    """Each edge node gets its own DMA engine: it loads into that node and stores from it."""
    k = EDGES.index(n)
    return f"dma[{k // 2}, {k % 2}]"


def staging(n):
    """An interior node's tiles enter at the edge node beside it, then take one hop in."""
    r, c = rc(n)
    return (node(r - 1, c), "S") if r == 1 else (node(r + 1, c), "N")


class Residency:
    """A tile held in a slot: it opens with a write and is freed by its last read."""

    def __init__(self, layer, n, slot, tile):
        self.layer, self.node, self.slot, self.tile = layer, n, slot, tile
        self.reads = 0
        self.held = False          # reads 0: held to the end of the program

    def where(self):
        return f"{self.layer}[{self.node}]:{self.slot}"

    def read(self):
        self.reads += 1
        return self.where()

    def reads_text(self):
        return 0 if self.held else self.reads


class Program:
    def __init__(self, name, comment, tensors):
        self.name, self.comment, self.tensors = name, comment, tensors
        self.l3_next = {}                      # node -> its next free L3 slot (rule 1)
        self.channels = {}                     # (sender, receiver) -> slots or credits
        self.actions = []                      # (process, key, text thunk)
        self.stores = {}                       # store channel -> its tiles, in push order

    # --- slots and channels ---
    def l3(self, n, tile):
        s = self.l3_next.get(n, 0)
        if s >= 16:
            raise SystemExit(f"{self.name}: node {n} needs more than its 16 L3 slots")
        self.l3_next[n] = s + 1
        return Residency("l3", n, s, tile)

    def channel(self, sender, receiver, slot=None):
        key = (sender, receiver)
        if key not in self.channels:
            self.channels[key] = []
        if slot is not None and slot not in self.channels[key]:
            self.channels[key].append(slot)
        return self.channel_name(key)

    @staticmethod
    def channel_name(key):
        sender, receiver = key
        clean = lambda s: "".join(ch for ch in s if ch.isalnum())
        return f"{clean(sender)}_{clean(receiver)}"

    def act(self, process, key, text):
        self.actions.append((process, key, text))

    # --- the actions ---
    def load(self, tile, n, key=(0,)):
        """DRAM -> an edge node's L3, by that node's DMA engine."""
        res = self.l3(n, tile)
        ch = self.channel(engine(n), f"l3[{n}]", res.slot)
        self.act(engine(n), key, lambda: f"load {tile} to {res.where()} reads {res.reads_text()} via {ch};")
        return res

    def push(self, src, side, key):
        """One hop on the mesh: L3 -> the neighbour's L3."""
        to = neighbour(src.node, side)
        res = self.l3(to, src.tile)
        mover = f"bm.{side}[{src.node}]"
        ch = self.channel(mover, f"l3[{to}]", res.slot)
        frm = src.read()
        self.act(mover, key, lambda: f"push {src.tile} from {frm} to {res.where()} reads {res.reads_text()} via {ch};")
        return res

    def store(self, src, key):
        """An edge node's L3 -> DRAM: its outward mover pushes to its DMA engine, which stores."""
        mover = f"bm.{exit_side(src.node)}[{src.node}]"
        ch = self.channel(mover, engine(src.node))
        frm = src.read()
        self.act(mover, key, lambda: f"push {src.tile} from {frm} to {engine(src.node)} via {ch};")
        self.act(engine(src.node), (9,) + key, lambda: f"store {src.tile} via {ch};")

    def feed(self, src, mover, slot, key):
        """L3 -> the compute tile's L2, by a feed mover (bm.a or bm.b)."""
        res = Residency("l2", src.node, slot, src.tile)
        ch = self.channel(f"{mover}[{src.node}]", f"l2[{src.node}]", slot)
        frm = src.read()
        self.act(f"{mover}[{src.node}]", key,
                 lambda: f"feed {src.tile} from {frm} to {res.where()} reads {res.reads_text()} via {ch};")
        return res

    def call(self, op, args, tile, slot, key, merges=0):
        """The compute tile: a function of L2 residencies into a new one."""
        n = args[0].node
        res = Residency("l2", n, slot, tile)
        ch = self.channel(f"cf[{n}]", f"l2[{n}]", slot)
        srcs = ", ".join(a.read() for a in args)
        m = f" merges {merges}" if merges else ""
        self.act(f"cf[{n}]", key, lambda: f"call {op}({srcs}) to {tile} at {res.where()}{m} reads {res.reads_text()} via {ch};")
        return res

    def accumulate(self, op, args, into, key):
        srcs = ", ".join(a.read() for a in args)
        self.act(f"cf[{into.node}]", key, lambda: f"call {op}({srcs}) acc {into.where()};")

    def drain(self, src, key):
        """The compute tile's L2 -> its node's L3, by the drain mover bm.c."""
        res = self.l3(src.node, src.tile)
        ch = self.channel(f"bm.c[{src.node}]", f"l3[{src.node}]", res.slot)
        frm = src.read()
        self.act(f"bm.c[{src.node}]", key, lambda: f"drain {src.tile} from {frm} to {res.where()} reads {res.reads_text()} via {ch};")
        return res

    # --- the text ---
    def text(self):
        out = ["dcsp 1"] + [f"// {line}" if line else "//" for line in self.comment.strip().splitlines()]
        out.append(f"program {self.name} machine mesh({N}x{N}) {{")
        out.append(MEMORY + self.tensors.rstrip("\n"))
        out.append("")
        for key, slots in self.channels.items():
            sender, receiver = key
            what = f"credits 1" if receiver.startswith("dma") else "slots " + ", ".join(map(str, slots))
            out.append(f"  channel {self.channel_name(key)} : {sender} -> {receiver} {what};")
        procs = {}
        for process, key, text in self.actions:
            procs.setdefault(process, []).append((key, text))
        for process, acts in procs.items():
            out.append("")
            out.append(f"  process {process} {{")
            for _, text in sorted(acts, key=lambda a: a[0]):    # rule 2: (phase, k, hop)
                out.append(f"    {text()}")
            out.append("  }")
        out.append("}")
        return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------
# The steps every later program repeats
# ---------------------------------------------------------------------------------------------

def distribute(p, m="A"):
    """Matrix m, tile by tile, into the mesh: m[i,j] to node (i, j). An edge node's tile comes straight
    from its DMA engine; an interior node's enters at the edge node beside it and takes one hop in."""
    a = {}
    for i in range(N):
        for j in range(N):
            n = node(i, j)
            tile = f"{m}[{i},{j}]"
            if is_edge(n):
                a[i, j] = p.load(tile, n, key=(0, 0, 0))
            else:
                at, side = staging(n)
                a[i, j] = p.push(p.load(tile, at, key=(0, 0, 0)), side, key=(0, 0, 1))
    return a


def down_column(p, tile, c, key_k, phase=1):
    """A tile from DRAM into the top of column c, then hop by hop down it: one residency per row."""
    here = p.load(tile, node(0, c), key=(phase, key_k, 0))
    rows = [here]
    for r in range(1, N):
        here = p.push(here, "S", key=(phase, key_k, r))
        rows.append(here)
    return rows


# ---------------------------------------------------------------------------------------------
# The programs
# ---------------------------------------------------------------------------------------------

def p04_distribute():
    p = Program("distribute", """
Step 4: distribute A over the 4 x 4 DMM, one tile per node: A[i,j] to node (i, j) = 4*i + j.
Edge nodes take their tile straight from a DMA engine; the four interior nodes (5, 6, 9, 10) take
theirs one hop in from the edge node beside them. Every tile is held to the end (reads 0).
Written by make_programs.py.""", "")
    for res in distribute(p).values():
        res.held = True
    return p


def p05_transpose():
    p = Program("transpose", """
Step 5: transpose a matrix in the DMM: XT[j,i] = X[i,j]^T, at node (j, i). X is distributed as
step 4 distributes A (L-CA's transpose moves 32-bit words so far, and A is int8 for the GEMM).
X[i,j] travels along row i to the diagonal node (i, i), then along column i to node (j, i): the
mesh moves the tile, and the compute tile at its destination exchanges its rows and columns
(feed, call transpose, drain). XT stays in the DMM, held (a temp: it has no copy in DRAM).
Written by make_programs.py.""", """\
  tensor XT[64,64] int32 tile 16x16 temp; // X transposed, left in the DMM
""")
    a = distribute(p, "X")
    for (i, j), here in a.items():
        hop = 1
        while rc(here.node)[1] != i:                       # along row i to column i
            here = p.push(here, "E" if i > rc(here.node)[1] else "W", key=(1, 0, hop))
            hop += 1
        while rc(here.node)[0] != j:                       # along column i to row j
            here = p.push(here, "S" if j > rc(here.node)[0] else "N", key=(1, 0, hop))
            hop += 1
        x = p.feed(here, "bm.a", 0, key=(2, i, j))
        t = p.call("transpose", [x], f"XT[{j},{i}]", 1, key=(2, i, j))
        p.drain(t, key=(2, i, j)).held = True
    return p


def p06_matvec():
    p = Program("matvec", """
Step 6: y = A . v, with A distributed as in step 4. v[k] enters at the top of column k and moves
down it, so every node (i, k) holds A[i,k] and v[k] and computes the partial A[i,k] . v[k]. Each
row then sums its partials from east to west: node (i, 3) sends its partial west, each node adds
its own to what arrives and sends the sum on, and node (i, 0), on the west edge, stores y[i].
Written by make_programs.py.""", """\
  tensor P[64,4] int32 tile 16x1 temp;    // P[i,k] = A[i,k] . v[k], the partial at node (i, k)
  tensor S[64,4] int32 tile 16x1 temp;    // S[i,k] = P[i,k] + ... + P[i,3], the running sum
  tensor y[64,1] int32 tile 16x1 out;     // y = A . v
""")
    a = distribute(p)
    vk = {k: down_column(p, f"v[{k},0]", k, key_k=k) for k in range(N)}
    for i in range(N):
        incoming = None
        for k in range(N - 1, -1, -1):                     # east to west
            n = node(i, k)
            fa = p.feed(a[i, k], "bm.a", 0, key=(2, 0))
            fv = p.feed(vk[k][i], "bm.b", 1, key=(2, 0))
            part = p.call("gemm", [fa, fv], f"P[{i},{k}]", 2, key=(2, 0))
            if incoming is None:
                total = part                               # node (i, 3): its partial is the sum so far
            else:
                fs = p.feed(incoming, "bm.a", 3, key=(3, 0))
                total = p.call("add", [part, fs], f"y[{i},0]" if k == 0 else f"S[{i},{k}]", 4, key=(3, 0))
            out = p.drain(total, key=(4, 0))
            if k == 0:
                p.store(out, key=(5, 0))
            else:
                incoming = p.push(out, "W", key=(4, 0, k))
    return p


def p07_matmul():
    p = Program("matmul", """
Step 7: C = A . B on the DMM, with A distributed as in step 4 and C[i,j] computed at node (i, j).
C[i,j] = sum over k of A[i,k] . B[k,j], so node (i, j) needs row i of A and column j of B:
  - A[i,k], held at node (i, k), is sent along row i, east and west, to every node of the row;
  - B[k,j] enters at the top of column j and moves down it, to every node of the column.
Each node multiplies in k order, accumulating in L2 (one gemm opens C[i,j], three merge into it),
drains C[i,j] to its L3, and stores it: an interior node first sends it one hop to the edge.
Written by make_programs.py.""", """\
  tensor C[64,64] int32 tile 16x16 out;   // C = A . B
""")
    a = distribute(p)
    # Row i of A to every node of row i, from its owner (i, k), going both ways.
    arow = {}
    for i in range(N):
        for k in range(N):
            arow[i, k, k] = a[i, k]
            here = a[i, k]
            for j in range(k + 1, N):
                here = p.push(here, "E", key=(1, k, j - k))
                arow[i, j, k] = here
            here = a[i, k]
            for j in range(k - 1, -1, -1):
                here = p.push(here, "W", key=(1, k, k - j))
                arow[i, j, k] = here
    bcol = {(k, j): down_column(p, f"B[{k},{j}]", j, key_k=k) for k in range(N) for j in range(N)}
    for i in range(N):
        for j in range(N):
            c = None
            for k in range(N):
                fa = p.feed(arow[i, j, k], "bm.a", 0, key=(2, k))
                fb = p.feed(bcol[k, j][i], "bm.b", 1, key=(2, k))
                if c is None:
                    c = p.call("gemm", [fa, fb], f"C[{i},{j}]", 2, key=(2, k), merges=N - 1)
                else:
                    p.accumulate("gemm", [fa, fb], c, key=(2, k))
            out = p.drain(c, key=(3, 0))
            n = node(i, j)
            if not is_edge(n):
                at, side = staging(n)
                back = {"S": "N", "N": "S"}[side]          # one hop back out to the edge
                out = p.push(out, back, key=(4, 0, 1))
            p.store(out, key=(5, i, j))
    return p


PROGRAMS = {
    "04_distribute.dcsp": p04_distribute,
    "05_transpose.dcsp": p05_transpose,
    "06_matvec.dcsp": p06_matvec,
    "07_matmul.dcsp": p07_matmul,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed programs; write nothing")
    ap.add_argument("--out", type=Path, default=HERE, help="the directory to write into (default: this one)")
    args = ap.parse_args()
    stale = []
    for name, make in PROGRAMS.items():
        text = make().text()
        path = args.out / name
        if args.check:
            if not path.is_file() or path.read_text() != text:
                stale.append(name)
        else:
            path.write_text(text)
            print(f"wrote {path}")
    if stale:
        print("make_programs.py --check: these differ from what the script writes (run it): " + ", ".join(stale),
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
