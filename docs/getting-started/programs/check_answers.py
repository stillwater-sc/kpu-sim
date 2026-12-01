#!/usr/bin/env python3
"""Check a getting-started run's answers with plain arithmetic, from L-B's record of the run.

    python3 check_answers.py <run directory>      # the directory kpu-run --run-dir wrote

kpu-run already checks that the cycle-accurate machine (L-CA) left every tile with L-B's values. This
checks L-B itself, independently: it reads the run's lb.dflow (every tile's values, where each step
left it, and every operand's final value in DRAM) and recomputes the answers in Python:

  - every copy of an input tile, wherever a step left it, equals that tile in DRAM (moving a tile
    never changes it);
  - each step's tiles are where the program puts them: step 1's tile in an edge node's L3, steps 2
    and 3's in nodes 1 (and 0 and 4), step 4's A[i,j] in node 4i + j, and step 5's XT[j,i] in node 4j + i;
  - XT[j,i] is X[i,j] with its rows and columns exchanged (step 5);
  - y = A . v (step 6) and C = A . B (step 7), in exact integer arithmetic.

Exit 0 when every check holds, 1 when one fails, 2 when the record cannot be read.
"""

import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "trace"))
import dflow_level2_check as dflow  # noqa: E402  (the record's reader)

NONE64 = 0xFFFFFFFFFFFFFFFF
DECODE = {"int8": ("<b", 1), "int32": ("<i", 4), "fp32": ("<f", 4)}


def read(run):
    m, T = dflow.load(Path(run) / "lb.dflow")
    if not m.get("values"):
        raise dflow.Unreadable("lb.dflow carries no values")
    ops = m["operands"]
    tiles = T["tiles"]
    names = {}                                  # tile id -> (operand, ti, tj)
    for t in range(tiles["rows"]):
        names[t] = (ops[tiles["operand"][t]]["name"], tiles["ti"][t], tiles["tj"][t])
    S, b = T["snapshots"], bytes(T["elements"]["b"])
    finals, copies = {}, {}                     # (operand, ti, tj) -> matrix; -> [(node, layer, matrix)]
    for k in range(S["rows"]):
        if S["role"][k] != 0:
            continue
        name = names[S["tile"][k]]
        op = next(o for o in ops if o["name"] == name[0])
        fmt, w = DECODE[op["element"]]
        rows, cols, first = S["height"][k], S["width"][k], S["first"][k]
        mat = [[struct.unpack_from(fmt, b, first + (r * cols + c) * w)[0] for c in range(cols)] for r in range(rows)]
        if S["step"][k] == NONE64:
            finals[name] = mat
        else:
            copies.setdefault(name, []).append((S["node"][k], m["layers"][S["layer"][k]], mat))
    return m, ops, finals, copies


WRITE = re.compile(r"(\w+)\[(\d+),(\d+)\].*?\bto l3\[(\d+)\]:(\d+) reads (\d+)")
READ = re.compile(r"\bfrom l3\[(\d+)\]:(\d+)")


def live_l3(run, fails, notes):
    """The tiles in L3 at the end of the run: (operand, ti, tj) -> nodes. Replays the steps in L-B's order:
    a write into an L3 slot opens a residency with its reads (0: held), and its last read frees it, so a
    tile that moved on is not counted where it was. Each write opens where the RECORD put it (the step's
    snapshot), which must be where the program's line says (#716's review); a write with no snapshot is
    a failure, unless the record's byte cap cut it, which notes says."""
    m, T = dflow.load(Path(run) / "lb.dflow")
    lines = m["program"]["text"].splitlines()
    layers = m["layers"]
    cut = (m.get("values") or {}).get("cut_at")
    SN, TL, ops = T["snapshots"], T["tiles"], m["operands"]

    def tile_name(t):
        return (ops[TL["operand"][t]]["name"], TL["ti"][t], TL["tj"][t]) if t < TL["rows"] else None

    snap = {}                                   # step -> (layer name, node, slot), and its tile
    for k in range(SN["rows"]):
        if SN["step"][k] != NONE64 and SN["role"][k] == 0:
            snap[SN["step"][k]] = ((layers[SN["layer"][k]] if SN["layer"][k] < len(layers) else "?", SN["node"][k], SN["slot"][k]),
                                   tile_name(SN["tile"][k]))
    live = {}                                   # (node, slot) -> [(operand, ti, tj), reads left or None]
    unchecked = 0
    S = T["steps"]
    for s in range(S["rows"]):
        line = lines[S["line"][s] - 1] if 0 < S["line"][s] <= len(lines) else ""
        for n, slot in READ.findall(line):
            r = live.get((int(n), int(slot)))
            if r and r[1] is not None:
                r[1] -= 1
                if r[1] == 0:
                    del live[(int(n), int(slot))]
        w = WRITE.search(line)
        if w:
            op, ti, tj, n, slot, reads = w.groups()
            want = ("l3", int(n), int(slot))
            got = snap.get(s)
            if got is not None:
                got, held = got
                if held != (op, int(ti), int(tj)):   # #716's review: the snapshot is of this write's tile
                    fails.append(f"step {s} writes {op}[{ti},{tj}], but the record's snapshot is of "
                                 + (f"{held[0]}[{held[1]},{held[2]}]" if held else "no tile"))
                    continue
            if got is None:
                if cut is not None and s >= cut:
                    unchecked += 1              # past the byte cap: the record holds no snapshot to check
                else:
                    fails.append(f"step {s} writes {op}[{ti},{tj}] to l3[{n}]:{slot}, but the record has no snapshot of it")
                    continue
            elif got != want:
                fails.append(f"step {s} writes {op}[{ti},{tj}] to l3[{n}]:{slot}, but the record put it in {got[0]}[{got[1]}]:{got[2]}")
                want = got
            live[(want[1], want[2])] = [(op, int(ti), int(tj)), int(reads) or None]
    if unchecked:
        notes.append(f"{unchecked} write(s) past the record's byte cap are placed from the program text alone")
    out = {}
    for (n, _), (tile, _) in live.items():
        out.setdefault(tile, set()).add(n)
    return out


def tile_of(finals, op, i, j):
    return finals[(op, i, j)]


def matmul(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(len(b))) for c in range(len(b[0]))] for r in range(len(a))]


def add(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def transpose(a):
    return [list(r) for r in zip(*a)]


def check(run):
    m, ops, finals, copies = read(run)
    prog = m.get("program")
    program = prog.get("name", "?") if isinstance(prog, dict) else "?"
    names = {o["name"] for o in ops}
    inputs = {o["name"] for o in ops if o["io"] == "in"}
    fails, checked = [], []

    moved = 0
    for name, where in copies.items():
        if name[0] in inputs:
            for n, layer, mat in where:
                moved += 1
                if mat != finals[name]:
                    fails.append(f"{name[0]}[{name[1]},{name[2]}] in {layer}[{n}] differs from its DRAM value")
    checked.append(f"{moved} copies of input tiles equal DRAM")

    # A result the program must compute is declared (#716's review: without it the arithmetic was skipped).
    result = {"matvec": "y", "matmul": "C", "transpose": "XT"}.get(program)
    if result and result not in names:
        fails.append(f"{program} declares no result operand {result}")

    # Placement: where the program leaves its tiles at the end (values alone accept a tile left in the
    # wrong node, or one never placed; and a tile written to a node, then moved on, is no longer there).
    notes = []
    live = live_l3(run, fails, notes)
    checked += notes

    def in_l3(name, n):
        return n in live.get(name, set())
    edges = [n for n in range(16) if n // 4 in (0, 3) or n % 4 in (0, 3)]
    place = {
        "one_tile": lambda: [] if any(in_l3(("A", 0, 0), n) for n in edges) else ["A[0,0] is in no edge node's L3"],
        "noc_move": lambda: [f"A[0,0] is not in l3[1]"] * (not in_l3(("A", 0, 0), 1)) +
                            [f"A[0,0] is still in l3[0]: a move frees its source"] * in_l3(("A", 0, 0), 0),
        "noc_copy": lambda: [f"A[0,0] is not in l3[{n}]" for n in (0, 1, 4) if not in_l3(("A", 0, 0), n)],
        "distribute": lambda: [f"A[{i},{j}] is not in l3[{4 * i + j}]" for i in range(4) for j in range(4)
                               if not in_l3(("A", i, j), 4 * i + j)],
    }
    if program in place:
        bad = place[program]()
        fails += bad
        checked.append(f"its tiles are where {program} puts them")

    if "XT" in names:
        for i in range(4):
            for j in range(4):
                got = copies.get(("XT", j, i))
                if not got:
                    fails.append(f"XT[{j},{i}] was never written")
                elif got[-1][2] != transpose(tile_of(finals, "X", i, j)):
                    fails.append(f"XT[{j},{i}] is not X[{i},{j}] transposed")
                elif live.get(("XT", j, i)) != {4 * j + i}:
                    fails.append(f"XT[{j},{i}] ends in l3{sorted(live.get(('XT', j, i), set()))}, not l3[{4 * j + i}]")
        checked.append("XT = X^T, tile by tile")

    if "y" in names:
        for i in range(4):
            want = None
            for k in range(4):
                p = matmul(tile_of(finals, "A", i, k), tile_of(finals, "v", k, 0))
                want = p if want is None else add(want, p)
            if finals.get(("y", i, 0)) != want:
                fails.append(f"y[{i},0] != sum over k of A[{i},k] . v[k]")
        checked.append("y = A . v")

    if "C" in names:
        for i in range(4):
            for j in range(4):
                want = None
                for k in range(4):
                    p = matmul(tile_of(finals, "A", i, k), tile_of(finals, "B", k, j))
                    want = p if want is None else add(want, p)
                if finals.get(("C", i, j)) != want:
                    fails.append(f"C[{i},{j}] != sum over k of A[{i},k] . B[k,{j}]")
        checked.append("C = A . B")

    return program, checked, fails


def main(argv):
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    try:
        program, checked, fails = check(argv[1])
    except (dflow.Unreadable, KeyError, OSError, struct.error) as e:
        print(f"check_answers: {argv[1]}: cannot read the record: {e}", file=sys.stderr)
        return 2
    for f in fails:
        print(f"check_answers: {program}: {f}")
    if not fails:
        print(f"check_answers: {program}: " + "; ".join(checked))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
