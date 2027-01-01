#!/usr/bin/env python3
"""Check a generated matmul's run, independently of kpu-run: its answer, its partial sums, its dataflow
and the order of its transactions.

    python3 check_matmul.py <run directory> [--init none|bias|bias-row|accumulate]

The run directory is what `kpu-run --program <matmul>.csp --run-dir <dir>` wrote, for a program from
`kpu-csp-gen --algo matmul` (docs/getting-started/matmul/README.md). kpu-run has already checked that
the cycle-accurate machine (L-CA) left every tile with L-B's values. This checks the rest:

  status    run.json: the run finished, no tile differed from L-B's, the tile-op trace's replay agreed,
            and the operational laws held.
  answer    C = init + A . B, in exact integer arithmetic (Python's ints, so no width can overflow),
            from the values L-B recorded (lb.dflow) for A, B and the init. The init is what --init
            made: none (0), bias (D), bias-row (b, down the rows) or accumulate (C's old value).
            It is read from the operands the program declares; --init asserts it, and fails when
            the operands say otherwise.
  inputs    every copy of an input tile, wherever a step left it, equals that tile in DRAM.
  partials  each C tile's copies in L2 in L-B's record, one a gemm, in L-B's order, are
            init + A[i,0] . B[0,j], then
            + A[i,1] . B[1,j], and so on: K/T merges, each adding the next k, none skipped and none
            repeated, and the first starting from the init, never from an earlier tile's result.
  dataflow  every push is one hop, in the direction P1's edge-streamed schedule moves its operand: A
            enters at the mesh's west column and moves east; B enters at the north row and moves
            south; an init (D, b, or accumulate's old C) enters at the north row and moves south;
            a result C moves north and leaves from row 0. ("B south" is B's direction of travel,
            not the edge it enters at: in the PE array too, B enters at the north edge.)
  order     L-CA's record (dflow): a tile is used only after it arrived. A push or feed out of a
            node's L3 ends after the tile's arrival there; a gemm's stream starts after every
            slot it reads (A, B, an init) was fed; a merge into C starts after the previous merge
            into it ended; a C tile is drained, pushed and stored only after its last gemm wrote it,
            and stored only after it reached the L3 it leaves from. A feed that refills an L2
            slot ends after the last gemm reading the slot's previous tile fired. A gemm's DRAIN
            starts after it fired, and the last gemm into each C has one. Every step
            has its transaction (a push to the DMA engine is carried by the store's).

Exit 0 when every check holds, 1 when one fails, 2 when the run cannot be read.
"""

import json
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "trace"))
import dflow_mesh_check as dflow  # noqa: E402  (the .dflow record's reader)

NONE64 = 0xFFFFFFFFFFFFFFFF
DECODE = {"int8": ("<b", 1), "int32": ("<i", 4)}
INITS = ("none", "bias", "bias-row", "accumulate")
TILE = r"(\w+)\[(\d+)(?:,(\d+))?\]"     # a matrix tile X[i,j], or a vector's b[j] (as b[j,0])


class Unreadable(Exception):
    pass


def lb_values(run):
    """L-B's record: the operands, every tile's final value in DRAM, and its copies in step order."""
    m, T = dflow.load(Path(run) / "lb.dflow")
    if not m.get("values"):
        raise Unreadable("lb.dflow carries no values")
    ops = {o["name"]: o for o in m["operands"]}
    for o in ops.values():
        if o["element"] not in DECODE:
            raise Unreadable(f"operand {o['name']} is {o['element']}: this checker reads int8 and int32")
    tiles = T["tiles"]
    names = [(m["operands"][tiles["operand"][t]]["name"], tiles["ti"][t], tiles["tj"][t]) for t in range(tiles["rows"])]
    S, b = T["snapshots"], bytes(T["elements"]["b"])
    finals, copies = {}, {}
    for k in range(S["rows"]):
        if S["role"][k] != 0:
            continue
        name = names[S["tile"][k]]
        fmt, w = DECODE[ops[name[0]]["element"]]
        rows, cols, first = S["height"][k], S["width"][k], S["first"][k]
        mat = [[struct.unpack_from(fmt, b, first + (r * cols + c) * w)[0] for c in range(cols)] for r in range(rows)]
        if S["step"][k] == NONE64:
            finals[name] = mat
        else:
            copies.setdefault(name, []).append((S["step"][k], m["layers"][S["layer"][k]], mat))
    for c in copies.values():
        c.sort(key=lambda x: x[0])
    return ops, finals, copies


def tile_grid(op):
    return -(-op["rows"] // op["tile_rows"]), -(-op["cols"] // op["tile_cols"])


def mul(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(len(b))) for c in range(len(b[0]))] for r in range(len(a))]


def add(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def wrap32(a):
    return [[(x + 2**31) % 2**32 - 2**31 for x in r] for r in a]


def detect_init(ops):
    if "D" in ops and ops["D"]["io"] == "in":
        return "bias"
    if "b" in ops and ops["b"]["io"] == "in":
        return "bias-row"
    if ops["C"]["io"] == "inout":
        return "accumulate"
    return "none"


def check_values(ops, finals, copies, init, fails, checked):
    for need in ("A", "B", "C"):
        if need not in ops:
            raise Unreadable(f"the program declares no operand {need}: is it a matmul?")
    mt, nt = tile_grid(ops["C"])
    kt = tile_grid(ops["A"])[1]

    def tile(name, i, j):
        if (name, i, j) not in finals:
            raise Unreadable(f"lb.dflow has no final value of {name}[{i},{j}]")
        return finals[(name, i, j)]

    def init_of(i, j):
        h, w = len(tile("C", i, j)), len(tile("C", i, j)[0])
        if init == "none":
            return [[0] * w for _ in range(h)]
        if init == "bias":
            return tile("D", i, j)
        if init == "bias-row":
            return [[r[0] for r in tile("b", j, 0)] for _ in range(h)]   # b: N x 1, tiled down; b[c] on column c
        first = copies.get(("C", i, j), [])            # accumulate: C's old value, as it was loaded
        if not first or first[0][1] != "l3":
            raise Unreadable(f"C[{i},{j}]'s old value was never loaded: is this an --init accumulate run?")
        return first[0][2]

    inputs = [n for n, o in ops.items() if o["io"] == "in"]
    moved = 0
    for name, where in copies.items():
        if name[0] in inputs:
            for step, layer, mat in where:
                moved += 1
                if mat != finals.get(name):
                    fails.append(f"inputs: {name[0]}[{name[1]},{name[2]}] in {layer} at step {step} differs from DRAM")
    checked.append(f"inputs: {moved} copies of input tiles equal DRAM")

    wrong = merges = 0
    for i in range(mt):
        for j in range(nt):
            acc = init_of(i, j)
            sums = []
            for k in range(kt):
                acc = add(acc, mul(tile("A", i, k), tile("B", k, j)))
                sums.append(wrap32(acc))
            if tile("C", i, j) != sums[-1]:
                wrong += 1
                fails.append(f"answer: C[{i},{j}] != {init} + sum over k of A[{i},k] . B[k,{j}]")
            l2 = [mat for _, layer, mat in copies.get(("C", i, j), []) if layer == "l2"]
            if init == "accumulate" and l2 and l2[0] == init_of(i, j):
                l2 = l2[1:]                              # the old value, fed into L2 as the gemm's init
            merges += len(l2)
            if l2 != sums:
                at = next((t for t, (g, s) in enumerate(zip(l2, sums)) if g != s), min(len(l2), len(sums)))
                fails.append(f"partials: C[{i},{j}] has {len(l2)} partial sums in L2, {len(sums)} expected; "
                             f"the first wrong one is merge {at} (k = 0..{at})")
    form = {"none": "A . B", "bias": "D + A . B", "bias-row": "b + A . B", "accumulate": "C_old + A . B"}[init]
    checked.append(f"answer: C = {form} over {mt}x{nt} tiles of C, K in {kt} tiles"
                   + ("" if not wrong else f" ({wrong} wrong)"))
    checked.append(f"partials: {merges} partial sums, one a gemm, each init + the next k")


def la_record(run):
    m, T = dflow.load(Path(run) / "dflow")
    lines = m["program"]["text"].split("\n")
    cols = int(re.search(r"mesh\((\d+)x(\d+)\)", m["program"]["text"]).group(2))
    St = T["steps"]
    text = [lines[St["line"][s] - 1].strip() for s in range(St["rows"])]
    return m, T, text, cols


def check_dataflow(text, cols, init, fails, checked):
    computed, hops = set(), {}
    for t in text:
        c = re.match(r"call gemm.* to C\[(\d+),(\d+)\]", t)
        if c:
            computed.add((int(c.group(1)), int(c.group(2))))
        p = re.match(rf"push {TILE} from l3\[(\d+)\]:\d+ to (l3\[(\d+)\]|dma)", t)
        if not p:
            continue
        name, ti, tj, a = p.group(1), int(p.group(2)), int(p.group(3) or 0), int(p.group(4))
        if p.group(5) == "dma":                 # out of the mesh's edge port, to the DMA that stores it
            d = "north" if a < cols else None   # (P1 stores from row 0, out of its north edge)
        else:
            b = int(p.group(6))
            d = {1: "east", -1: "west", cols: "south", -cols: "north"}.get(b - a)
            if d in ("east", "west") and a // cols != b // cols:
                d = None
        role = name
        if name == "C":
            role = "C result" if (ti, tj) in computed else "C init"
        want = {"A": "east", "B": "south", "D": "south", "b": "south", "C init": "south", "C result": "north"}.get(role)
        hops.setdefault(role, {}).setdefault(d, 0)
        hops[role][d] += 1
        if d is None:
            fails.append(f"dataflow: {t} is not one hop")
        elif d != want:
            fails.append(f"dataflow: {t} moves {role} {d}, not {want}")
    checked.append("dataflow: " + ", ".join(f"{r} {'/'.join(f'{d} x{n}' for d, n in h.items())}" for r, h in sorted(hops.items())))


def check_order(m, T, text, fails, checked):
    E, K, Ti, ops = T["events"], m["event_kinds"], T["tiles"], m["operands"]
    name = lambda t: (ops[Ti["operand"][t]]["name"], Ti["ti"][t], Ti["tj"][t])
    by_step = {}
    for e in range(E["rows"]):
        if E["parent"][e] == NONE64:
            by_step.setdefault(E["action"][e], []).append(e)

    def span(s, kind, required=True):
        es = [e for e in by_step.get(s, []) if K[E["kind"][e]] == kind]
        if not es and required:
            fails.append(f"order: step {s} ({text[s]}) has no {kind} transaction in L-CA's record")
        return (min(E["cycle"][e] for e in es), max(E["end"][e] for e in es)) if es else None

    arrived = {}        # (tile, node) -> when it arrived in that node's L3 (ps)
    in_l2 = {}          # L2 slot ("l2[n]:s") -> (the tile fed into it, when that feed ended)
    last_read = {}      # L2 slot -> when the last gemm that reads its tile fired (the record has no credit
                        # return: the Streamer frees an operand slot once its rows are in L1, mid-STREAM)
    written = {}        # C tile -> when its last gemm's drain into L2 ended
    stored_from = {}    # C tile -> the node whose L3 it leaves for the DMA engine that stores it
    slot_c = {}         # L2 slot -> the C tile accumulating in it
    last_call = {}      # C tile -> (the last call into it so far, whether it drained into L2)
    n_checked = 0
    # A preloaded tile (#1057) is in its node's L3 from 0: the manifest lists it, and the run has no load for it.
    for p in m.get("preloads", []):
        arrived[(name(p["tile"]), p["node"])] = 0

    def need(t, s, when, what, after, how):
        nonlocal n_checked
        n_checked += 1
        if after is None:
            fails.append(f"order: step {s} ({t}) uses {what}, which never {how}")
        elif when < after:
            fails.append(f"order: step {s} ({t}) at {when} ps uses {what} before it {how} at {after} ps")

    for s, t in enumerate(text):
        tile = re.search(TILE, t)
        key = (tile.group(1), int(tile.group(2)), int(tile.group(3) or 0)) if tile else None
        if t.startswith("load "):
            sp, n = span(s, "DMA"), int(re.search(r"to l3\[(\d+)\]", t).group(1))
            if sp:
                arrived[(key, n)] = sp[1]
        elif t.startswith("push "):
            a = int(re.search(r"from l3\[(\d+)\]", t).group(1))
            to = re.search(r" to l3\[(\d+)\]", t)
            if not to:
                stored_from[key] = a                # out of the edge port, to the DMA that stores it
            sp = span(s, "MESH", required=bool(to))   # a push to the DMA engine is the store's DMA
            if sp:
                if key[0] == "C" and key in written:
                    need(t, s, sp[1], f"{key[0]}[{key[1]},{key[2]}]", written[key], "was written")
                need(t, s, sp[1], f"{key[0]}[{key[1]},{key[2]}] in l3[{a}]", arrived.get((key, a)), "arrived")
                if to:
                    arrived[(key, int(to.group(1)))] = sp[1]
        elif t.startswith("feed "):
            n = int(re.search(r"from l3\[(\d+)\]", t).group(1))
            sp = span(s, "BLOCK_MOVE")
            if sp:
                need(t, s, sp[1], f"{key[0]}[{key[1]},{key[2]}] in l3[{n}]", arrived.get((key, n)), "arrived")
                slot = re.search(r"to (l2\[\d+\]:\d+)", t).group(1)
                if slot in last_read:                   # a refill: after the previous tile's last read
                    old = in_l2.get(slot, (("?", 0, 0),))[0]
                    need(t, s, sp[1], f"{slot}, holding {old[0]}[{old[1]},{old[2]}],", last_read.pop(slot),
                         "was read by its last gemm")
                in_l2[slot] = (key, sp[1])
        elif t.startswith("call "):
            # A gemm inside a chain that stays in the PEs has no DRAIN of its own (rung 5 of the guide).
            st, dr = span(s, "STREAM"), span(s, "DRAIN", required=False)
            # Every slot the gemm reads (A, B, and an init) holds its tile, fed into L2, before the gemm
            # fires: the Streamer waits for each operand's tile-ready token.
            g = re.match(r"call gemm\((l2\[\d+\]:\d+), (l2\[\d+\]:\d+)\)(?: init (l2\[\d+\]:\d+))?", t)
            if not g:
                fails.append(f"order: step {s} ({t}) is a call this checker cannot read")
            if st and g:
                for slot in filter(None, g.groups()):
                    tile_in, when = in_l2.get(slot, (None, None))
                    what = f"{tile_in[0]}[{tile_in[1]},{tile_in[2]}] in {slot}" if tile_in else f"the tile in {slot}"
                    need(t, s, st[0], what, when, "was fed")
                    if tile_in:                         # a reader of a residency the record established
                        last_read[slot] = max(last_read.get(slot, 0), st[0])
            # The C tile the call writes: named by the call that opens it, then by its slot.
            opens = re.search(r" to C\[(\d+),(\d+)\] at (l2\[\d+\]:\d+)", t)
            acc = re.search(r" acc (l2\[\d+\]:\d+)", t)
            if opens:
                slot_c[opens.group(3)] = ("C", int(opens.group(1)), int(opens.group(2)))
            c_of = slot_c.get(opens.group(3) if opens else acc.group(1) if acc else None)
            if c_of:
                last_call[c_of] = (s, dr is not None)
            if dr and st:
                need(t, s, dr[0], "its own results", st[0], "fired")   # a DRAIN follows its own gemm
            c = next((name(E["tile"][e]) for e in by_step.get(s, []) if K[E["kind"][e]] == "DRAIN"), None)
            if dr and c:
                # A merge adds onto the slot's partial sum: it starts after the previous merge into C ended.
                # (The next gemm may fire before then: the Combiner merges its results as they arrive.)
                # A chain of gemms into one C, back to back on the Streamer, keeps its partial sum in the
                # PEs (output-stationary) and drains once, at its end: then no earlier merge wrote L2.
                if " acc " in t and c in written:
                    need(t, s, dr[0], f"{c[0]}[{c[1]},{c[2]}]'s partial sum", written.get(c), "was written")
                written[c] = dr[1]
        elif t.startswith("drain "):
            n = int(re.search(r"to l3\[(\d+)\]", t).group(1))
            sp = span(s, "BLOCK_MOVE")
            if sp:
                # A span starts when its process reaches the action, waiting included, so a drain is
                # checked by when it ended: after the gemm that last wrote its tile. That gemm, the last
                # of C's chain, drains its results into L2 (DRAIN), even when the earlier ones did not.
                last = last_call.get(key)
                if last and not last[1]:
                    fails.append(f"order: step {s} ({t}): C's last gemm, step {last[0]}, has no DRAIN transaction")
                need(t, s, sp[1], f"{key[0]}[{key[1]},{key[2]}]", written.get(key), "was written")
                arrived[(key, n)] = sp[1]
        elif t.startswith("store "):
            sp = span(s, "DMA")
            if sp:
                need(t, s, sp[1], f"{key[0]}[{key[1]},{key[2]}]", written.get(key), "was written")
                # and after it reached the L3 it is stored from (its drain, or its last hop north)
                a = stored_from.get(key)
                need(t, s, sp[1], f"{key[0]}[{key[1]},{key[2]}] in l3[{a}]",
                     arrived.get((key, a)) if a is not None else None, "arrived")
    checked.append(f"order: {n_checked} uses, each after its tile arrived, was fed or was written")


def check(run, init=None):
    fails, checked = [], []
    try:
        r = json.loads((Path(run) / "run.json").read_text())
    except (OSError, ValueError) as e:
        raise Unreadable(f"run.json: {e}")
    res = r.get("result", {})
    if r.get("status") != "ok" or not res.get("finished"):
        fails.append(f"status: the run's status is {r.get('status')!r}: {res.get('failure', '')}")
    for k in ("data_errors", "replay_errors", "law_errors"):
        if res.get(k, 0):
            fails.append(f"status: {res[k]} {k.replace('_', ' ')}")
    checked.append(f"status: {r.get('program')} on {r.get('device')}, {res.get('kpu_cycles')} kpu cycles at L-CA")
    ops, finals, copies = lb_values(run)
    found = detect_init(ops)
    if init and init != found:
        fails.append(f"init: --init {init} asserted, but the program's operands say {found}")
        checked.append("init: the asserted --init")
    check_values(ops, finals, copies, found, fails, checked)
    m, T, text, cols = la_record(run)
    check_dataflow(text, cols, found, fails, checked)
    check_order(m, T, text, fails, checked)
    return checked, fails


def main(argv):
    args, init = argv[1:], None
    if "--init" in args:
        i = args.index("--init")
        if i + 1 >= len(args) or args[i + 1] not in INITS:
            print(f"check_matmul: --init takes one of {', '.join(INITS)}", file=sys.stderr)
            return 2
        init = args[i + 1]
        del args[i:i + 2]
    if len(args) != 1:
        print(__doc__.strip().splitlines()[3].strip(), file=sys.stderr)
        return 2
    try:
        checked, fails = check(args[0], init)
    except (Unreadable, dflow.Unreadable, KeyError, IndexError, OSError, struct.error, AttributeError) as e:
        print(f"check_matmul: {args[0]}: cannot read the run: {e}", file=sys.stderr)
        return 2
    for c in checked:
        print(f"  ok    {c}" if not any(f.startswith(c.split(':')[0] + ":") for f in fails) else f"  FAIL  {c}")
    for f in fails[:20]:
        print(f"        {f}")
    if len(fails) > 20:
        print(f"        ... and {len(fails) - 20} more")
    print("every check holds" if not fails else f"{len(fails)} check(s) failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
