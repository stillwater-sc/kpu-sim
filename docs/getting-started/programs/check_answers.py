#!/usr/bin/env python3
"""Check a getting-started run's answers with plain arithmetic, from L-B's record of the run.

    python3 check_answers.py <run directory>      # the directory kpu-run --run-dir wrote

kpu-run already checks that the cycle-accurate machine (L-CA) left every tile with L-B's values. This
checks L-B itself, independently: it reads the run's lb.dflow (every tile's values, where each step
left it, and every operand's final value in DRAM) and recomputes the answers in Python:

  - every copy of an input tile, wherever a step left it, equals that tile in DRAM (moving a tile
    never changes it);
  - XT[j,i] is X[i,j] with its rows and columns exchanged (step 5);
  - y = A . v (step 6) and C = A . B (step 7), in exact integer arithmetic.

Exit 0 when every check holds, 1 when one fails, 2 when the record cannot be read.
"""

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

    if "XT" in names:
        for i in range(4):
            for j in range(4):
                got = copies.get(("XT", j, i))
                if not got:
                    fails.append(f"XT[{j},{i}] was never written")
                elif got[-1][2] != transpose(tile_of(finals, "X", i, j)):
                    fails.append(f"XT[{j},{i}] is not X[{i},{j}] transposed")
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

    prog = m.get("program")
    return (prog.get("name", "?") if isinstance(prog, dict) else "?"), checked, fails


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
