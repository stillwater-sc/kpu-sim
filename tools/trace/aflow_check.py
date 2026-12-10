#!/usr/bin/env python3
"""
PE-array dataflow record checker (#836 step 2; docs/plans/pe-array-dataflow-view.md §5.4; the format:
docs/02-simulation/aflow-format.md).

Checks an aflow bundle (written by `kpu-run --run-dir <dir> --aflow ...`) for orientation and conservation: every
element moves the way the machine moves it, and every L2 row's transaction is whole and on its schedule. The record
is L-CA's own state; this checker reads it and never re-simulates the array.

Usage:
    python3 aflow_check.py <aflow-bundle> [--json] [--summary] [--verbose]

Exit codes (the same contract as mflow_check.py, dflow_check.py and tflow_check.py):
    0  every invariant holds
    1  one or more invariants are violated -- parse them and fix the root cause
    2  the bundle could not be read -- there are no violations to parse

Invariants (per recorded node; a check that needs the clock before is skipped at the window's first clock, and
nothing at or after `truncated_at` is checked):
    A0  shape       every stream is whole; frames are in clock order, inside the window and the run; entries name a PE
                    of the array and a location 0..5, in row-major and location order, one entry per location
    A1  A east      an A element at PE(i, j) in clock t was at PE(i, j-1) in t-1, or (j = 0) entered the west edge on
                    row i in t-1: same command and element; and (j < C-1) it is at PE(i, j+1) in t+1, so an A the
                    array drops is a violation wherever it drops
    A2  B south     a B element at PE(i, j) in clock t was at PE(i-1, j) in t-1, or (i = 0) entered the north edge on
                    column j in t-1; and (i < R-1) it is at PE(i+1, j) in t+1
    A3  north only  a result passing north through PE(i, j) in t (its north register) came from PE(i+1, j) in t-1, passing
                    or launched there (its last product); an init climbing through PE(i, j) came from PE(i+1, j)'s init
                    register, or (i = R-1) entered the south edge on column j in t-1; an init is for its own row or one
                    above it; every result leaving the north edge on column j in t was PE(0, j)'s, passing or launched,
                    in t
    A4  row order   on each column, a command's results leave the north edge in row order
    A5  operands meet  every A has its B, of the same command and element, in its PE and clock, or the product is padded
                    (and then has no B)
    A6  lanes       each stream buffer's left falls by exactly one a clock while it streams, naming the element it
                    streamed (element n-left-1 of the n it was written); a buffer holding elements has a frame the
                    next clock; it is written only when it holds its credit (left <= 1 the clock before); its credit
                    is left <= 1
    A7  rows        every row is back from L2 by its write (returned <= written), and is written read_delay clocks after
                    its read; a copy (a repeated init row) reads nothing: returned = issued; a row is never left
                    unwritten past its write clock, but by a run that stopped (truncated, or on a failure)
    A8  the stream  an A or B row's elements leave its stream buffer on consecutive clocks, first at written + 1 and last
                    at written + elements (each, when the record covers that clock), and element k enters its edge (A west, B north) on its lane at
                    written + 2 + k, with the row's command
    A9  init rows   an init row's words enter the south edge at written + 1, word j on column j, each naming the row's
                    command and its row

--summary adds, per lane and over the run: the narrowest slack (written - returned), the seamless writes, and the
bubbles (clocks a lane sat empty between two of its rows).

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import argparse
import json
import struct
import sys
from collections import defaultdict
from pathlib import Path

NEVER = 0xFFFFFFFF
ROW = struct.Struct("<5IBHHHHHB")      # 32 bytes
PE = struct.Struct("<HHBBHHH")          # 12 bytes
LANE = struct.Struct("<HHBBH")          # 8 bytes
EDGE = struct.Struct("<IBHHHB")         # 12 bytes
FRAME = struct.Struct("<II")            # a pes frame's clock and count
CLOCK = struct.Struct("<I")

LOC_A, LOC_B, LOC_CIN, LOC_INIT, LOC_ACC, LOC_NORTH = range(6)
WEST, NORTH_IN, SOUTH_IN, NORTH_OUT = range(4)
F_FIRST, F_LAST, F_INIT, F_NEGATE, F_PADDED = 1, 2, 4, 8, 16
R_SEAMLESS, R_COPY = 16, 32


class Unreadable(Exception):
    pass


def _read(path):
    try:
        return Path(path).read_bytes()
    except OSError as e:
        raise Unreadable(str(e)) from e


def load(bundle):
    """The bundle: its manifest and, per node, its decoded streams. Raises Unreadable."""
    d = Path(bundle)
    try:
        man = json.loads((d / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        raise Unreadable(f"manifest.json: {e}") from e
    if not isinstance(man, dict) or man.get("format") != "kpu-aflow":
        raise Unreadable("manifest.json is not a kpu-aflow manifest")
    if man.get("version") != 1:
        raise Unreadable(f"version {man.get('version')!r}; this checker reads version 1")
    nodes = man.get("nodes")
    if not isinstance(nodes, list):
        raise Unreadable("manifest.json has no nodes list")
    win = man.get("window")
    if not isinstance(win, dict):
        raise Unreadable("manifest.json has no window")
    for where, v, may_be_null in (("window.from", win.get("from"), False), ("window.to", win.get("to"), True),
                                  ("end", man.get("end"), False), ("truncated_at", man.get("truncated_at"), True)):
        if v is None and may_be_null:
            continue
        if type(v) is not int or v < 0:
            raise Unreadable(f"manifest.json's {where} is {v!r}, not a clock (a non-negative integer)")
    out = []
    for n in nodes:
        try:
            R, C, D = int(n["rows"]), int(n["cols"]), int(n["read_delay"])
            streams = n["streams"]
            names = {k: str(streams[k]) for k in ("rows", "lanes", "pes", "edges")}
        except (KeyError, TypeError, ValueError) as e:
            raise Unreadable(f"a node entry lacks {e}") from e
        if any("/" in v or v.startswith(".") for v in names.values()):
            raise Unreadable(f"node {n.get('node')}: a stream name outside the bundle")
        raw = {k: _read(d / v) for k, v in names.items()}
        out.append({"node": n.get("node"), "R": R, "C": C, "D": D, "meta": n, "names": names, "raw": raw})
    return {"manifest": man, "nodes": out}


def decode(node):
    """A node's streams as records, plus shape problems found reading them (A0)."""
    R, C = node["R"], node["C"]
    raw, bad = node["raw"], []
    rows = []
    if len(raw["rows"]) % ROW.size:
        bad.append(f"rows is {len(raw['rows'])} bytes, not whole {ROW.size}-byte rows")
    for i in range(0, len(raw["rows"]) - ROW.size + 1, ROW.size):
        f = ROW.unpack_from(raw["rows"], i)
        rows.append(dict(zip(("issued", "returned", "written", "first_out", "last_out", "side", "lane", "command",
                              "slot", "l2_row", "elements", "flags"), f), index=len(rows)))
        rows[-1]["side"] = chr(rows[-1]["side"])
    pes, b, at = {}, raw["pes"], 0
    while at < len(b):
        if at + FRAME.size > len(b):
            bad.append(f"pes ends inside a frame header at byte {at}")
            break
        clock, count = FRAME.unpack_from(b, at)
        at += FRAME.size
        if count == 0 or at + count * PE.size > len(b):
            bad.append(f"pes frame at clock {clock} holds {count} entries, past the stream's end or none")
            break
        if clock in pes:
            bad.append(f"pes has two frames for clock {clock}")
        entries = [PE.unpack_from(b, at + k * PE.size) for k in range(count)]
        at += count * PE.size
        pes[clock] = [dict(zip(("row", "col", "loc", "flags", "command", "k", "origin"), e)) for e in entries]
    lanes, b, width = {}, raw["lanes"], CLOCK.size + (R + C) * LANE.size
    if len(b) % width:
        bad.append(f"lanes is {len(b)} bytes, not whole {width}-byte frames of {R + C} lanes")
    for at in range(0, len(b) - width + 1, width):
        (clock,) = CLOCK.unpack_from(b, at)
        if clock in lanes:
            bad.append(f"lanes has two frames for clock {clock}")
        lanes[clock] = [dict(zip(("left", "command", "credit", "loaded", "streamed_k"),
                                 LANE.unpack_from(b, at + CLOCK.size + m * LANE.size))) for m in range(R + C)]
    edges = []
    if len(raw["edges"]) % EDGE.size:
        bad.append(f"edges is {len(raw['edges'])} bytes, not whole {EDGE.size}-byte events")
    for i in range(0, len(raw["edges"]) - EDGE.size + 1, EDGE.size):
        edges.append(dict(zip(("clock", "edge", "index", "command", "k_or_row", "flags"), EDGE.unpack_from(raw["edges"], i))))
    # The order the writer keeps: frames in clock order (the stream's own order, which a dict keeps).
    for name, frames in (("pes", list(pes)), ("lanes", list(lanes))):
        if frames != sorted(frames):
            bad.append(f"{name} frames are not in clock order")
    if [e["clock"] for e in edges] != sorted(e["clock"] for e in edges):
        bad.append("edges are not in clock order")
    return rows, pes, lanes, edges, bad


class Report:
    def __init__(self):
        self.violations = []
        self.checked = []
        self.summary = []

    def bad(self, inv, node, msg):
        self.violations.append({"invariant": inv, "node": node, "message": msg})


def check(rec, limit=20):
    """Every invariant on every node. `limit`: violations kept per invariant and node (the count is exact)."""
    rep = Report()
    man = rec["manifest"]
    win = man["window"]   # its clocks are integers: load() refuses a manifest whose are not
    lo, end, to = win["from"], man["end"], win.get("to")
    # The clocks a frame may carry: the window's, up to the run's end, and none past the clock the recording stopped.
    last = end if to is None else min(end, int(to) - 1)
    if man.get("truncated_at") is not None:
        last = min(last, int(man["truncated_at"]))
    # The clocks checked: those, short of the one the recording stopped in (it may hold part of that clock).
    hi = last if man.get("truncated_at") is not None else last + 1
    rep.checked = [f"A{i}" for i in range(10)]
    whole = man.get("truncated_at") is None and not man.get("failure")   # a run that stopped on nothing
    for node in rec["nodes"]:
        _check_node(rep, node, lo, hi, last, limit, whole)
    return rep


def _check_node(rep, node, lo, hi, last, limit, whole):
    n, R, C, D = node["node"], node["R"], node["C"], node["D"]
    rows, pes, lanes, edges, shape = decode(node)
    counts = defaultdict(int)

    def bad(inv, msg):
        counts[inv] += 1
        if counts[inv] <= limit:
            rep.bad(inv, n, msg)

    def inside(t):   # a clock the record covers, and its checks may use
        return lo <= t < hi

    for s in shape:
        bad("A0", s)
    for t in list(pes) + list(lanes) + [e["clock"] for e in edges]:
        if not lo <= t <= last:
            bad("A0", f"a record at clock {t}, outside the clocks recorded ({lo} to {last})")
    for t, entries in pes.items():
        seen = set()
        last = None
        for e in entries:
            if e["row"] >= R or e["col"] >= C or e["loc"] > LOC_NORTH:
                bad("A0", f"clock {t}: an entry at PE({e['row']},{e['col']}) location {e['loc']}, outside the {R}x{C} array")
                continue
            key = (e["row"], e["col"], e["loc"])
            if key in seen:
                bad("A0", f"clock {t}: PE({e['row']},{e['col']}) has location {e['loc']} twice")
            seen.add(key)
            if last is not None and key < last:
                bad("A0", f"clock {t}: entries out of row-major, location order at PE({e['row']},{e['col']})")
            last = key

    # The register file as a map: (clock, row, col, loc) -> entry.
    reg = {}
    for t, entries in pes.items():
        for e in entries:
            if e["row"] < R and e["col"] < C and e["loc"] <= LOC_NORTH:   # the rest is A0's
                reg[(t, e["row"], e["col"], e["loc"])] = e
    ingress = defaultdict(list)   # (clock, edge, index) -> events
    for e in edges:
        ingress[(e["clock"], e["edge"], e["index"])].append(e)

    def has_edge(t, edge, index, command, k_or_row):
        return any(x["command"] == command and x["k_or_row"] == k_or_row for x in ingress.get((t, edge, index), []))

    # A1, A2: A moves east, B south, one PE a clock, from their edges.
    for (t, i, j, loc), e in reg.items():
        if loc not in (LOC_A, LOC_B) or not inside(t) or not inside(t - 1):
            continue
        if loc == LOC_A:
            src = reg.get((t - 1, i, j - 1, LOC_A)) if j > 0 else None
            ok = (src is not None and (src["command"], src["k"]) == (e["command"], e["k"])) if j > 0 else \
                has_edge(t - 1, WEST, i, e["command"], e["k"])
            if not ok:
                bad("A1", f"clock {t}: A of command {e['command']} element {e['k']} at PE({i},{j}) came from neither "
                          + (f"PE({i},{j - 1})" if j > 0 else f"the west edge on row {i}") + f" in clock {t - 1}")
        else:
            src = reg.get((t - 1, i - 1, j, LOC_B)) if i > 0 else None
            ok = (src is not None and (src["command"], src["k"]) == (e["command"], e["k"])) if i > 0 else \
                has_edge(t - 1, NORTH_IN, j, e["command"], e["k"])
            if not ok:
                bad("A2", f"clock {t}: B of command {e['command']} element {e['k']} at PE({i},{j}) came from neither "
                          + (f"PE({i - 1},{j})" if i > 0 else f"the north edge on column {j}") + f" in clock {t - 1}")

    # A1, A2 forward: every A short of the last column is in the next column a clock later, and every B short of the
    # last row in the next row, so an operand the array drops is a violation wherever it drops.
    for (t, i, j, loc), e in reg.items():
        if loc not in (LOC_A, LOC_B) or not inside(t) or not inside(t + 1):
            continue
        ni, nj = (i, j + 1) if loc == LOC_A else (i + 1, j)
        if ni >= R or nj >= C:
            continue
        nxt = reg.get((t + 1, ni, nj, loc))
        if nxt is None or (nxt["command"], nxt["k"]) != (e["command"], e["k"]):
            inv, what = ("A1", "A") if loc == LOC_A else ("A2", "B")
            bad(inv, f"clock {t}: {what} of command {e['command']} element {e['k']} at PE({i},{j}) is not at "
                     f"PE({ni},{nj}) in clock {t + 1}")

    # A3: results and inits move north only.
    def launched(t, i, j, command):   # PE(i, j)'s last product of `command` in clock t
        a = reg.get((t, i, j, LOC_ACC))
        return a is not None and a["command"] == command and a["flags"] & F_LAST and reg.get((t, i, j, LOC_A)) is not None

    for (t, i, j, loc), e in reg.items():
        if not inside(t):
            continue
        if loc == LOC_NORTH:
            if e["origin"] <= i:
                bad("A3", f"clock {t}: a result from PE row {e['origin']} passing north through row {i}")
            elif inside(t - 1) and i + 1 < R:
                below = reg.get((t - 1, i + 1, j, LOC_NORTH))
                passing = below is not None and (below["command"], below["origin"]) == (e["command"], e["origin"])
                if not passing and not (e["origin"] == i + 1 and launched(t - 1, i + 1, j, e["command"])):
                    bad("A3", f"clock {t}: PE({i},{j})'s north register holds command {e['command']}'s result from row "
                              f"{e['origin']}, which PE({i + 1},{j}) neither passed nor launched in clock {t - 1}")
            elif i + 1 >= R:
                bad("A3", f"clock {t}: a result in the bottom row's north register, PE({i},{j}), from below the array")
        elif loc == LOC_INIT:
            if e["origin"] > i:
                bad("A3", f"clock {t}: an init for row {e['origin']} at row {i}, below it: inits climb north")
            elif inside(t - 1):
                if i + 1 < R:
                    below = reg.get((t - 1, i + 1, j, LOC_INIT))
                    ok = below is not None and (below["command"], below["origin"]) == (e["command"], e["origin"])
                else:
                    ok = has_edge(t - 1, SOUTH_IN, j, e["command"], e["origin"])
                if not ok:
                    bad("A3", f"clock {t}: an init for row {e['origin']} at PE({i},{j}) came from neither "
                              + (f"PE({i + 1},{j})" if i + 1 < R else f"the south edge on column {j}") + f" in clock {t - 1}")
    for e in edges:
        if e["edge"] != NORTH_OUT or not inside(e["clock"]):
            continue
        t, j, r = e["clock"], e["index"], e["k_or_row"]
        top = reg.get((t, 0, j, LOC_NORTH))
        passing = top is not None and (top["command"], top["origin"]) == (e["command"], r)
        if not passing and not (r == 0 and launched(t, 0, j, e["command"])):
            bad("A3", f"clock {t}: column {j} drove command {e['command']}'s result from row {r} out of the north edge, "
                      f"which PE(0,{j}) neither passed nor launched")

    # A4: per column and command, results leave in row order.
    last_row = {}
    for e in edges:
        if e["edge"] != NORTH_OUT or not inside(e["clock"]):
            continue
        key = (e["index"], e["command"])
        if key in last_row and e["k_or_row"] <= last_row[key]:
            bad("A4", f"clock {e['clock']}: column {e['index']} drove command {e['command']}'s row {e['k_or_row']} out "
                      f"after its row {last_row[key]}")
        last_row[key] = e["k_or_row"]

    # A5: the operands meet.
    for (t, i, j, loc), a in reg.items():
        if loc != LOC_A or not inside(t):
            continue
        b = reg.get((t, i, j, LOC_B))
        acc = reg.get((t, i, j, LOC_ACC))
        padded = acc is not None and bool(acc["flags"] & F_PADDED)
        if padded and b is not None:
            bad("A5", f"clock {t}: PE({i},{j})'s product is padded, but B of command {b['command']} element {b['k']} is there")
        elif not padded and (b is None or (b["command"], b["k"]) != (a["command"], a["k"])):
            bad("A5", f"clock {t}: at PE({i},{j}) A of command {a['command']} element {a['k']} meets "
                      + ("no B" if b is None else f"B of command {b['command']} element {b['k']}"))

    # A6: the stream buffers.
    for m in range(R + C):
        name = (f"A lane {m}" if m < R else f"B lane {m - R}")
        prev_t, prev, load_left = None, None, None
        for t in sorted(lanes):
            if not inside(t):
                prev_t, prev, load_left = None, None, None
                continue
            # A lane holding elements streams on the next clock: a frame must follow it, without a gap.
            if prev is not None and prev["left"] > 0 and prev_t + 1 < t:
                bad("A6", f"clock {prev_t + 1}: {name} held {prev['left']} elements at clock {prev_t} and has no frame "
                          f"until clock {t}")
            l = lanes[t][m]
            if l["credit"] != (1 if l["left"] <= 1 else 0):
                bad("A6", f"clock {t}: {name} has {l['left']} elements left and {'holds' if l['credit'] else 'lacks'} its credit")
            before = prev if prev_t == t - 1 else (None if prev_t is None and t == lo else {"left": 0})
            if before is not None:
                if l["loaded"] and before["left"] > 1:
                    bad("A6", f"clock {t}: {name} was written with {before['left']} elements still to stream (no credit)")
                if not l["loaded"] and before["left"] > 0:
                    if l["left"] + 1 != before["left"]:
                        bad("A6", f"clock {t}: {name} went from {before['left']} to {l['left']} elements left while streaming")
                    elif l["streamed_k"] == 0xFFFF:
                        bad("A6", f"clock {t}: {name} streamed but names no element")
                    elif load_left is not None and l["streamed_k"] != load_left - before["left"]:
                        bad("A6", f"clock {t}: {name} streamed element {l['streamed_k']}, not element "
                                  f"{load_left - before['left']} of the {load_left} it was written")
            if l["loaded"]:
                load_left = l["left"]   # the row's elements, as written: element k streams when left falls to n-1-k
            prev_t, prev = t, l
        # A lane holding elements at its last frame streams on the next clock: a frame must follow.
        if prev is not None and prev["left"] > 0 and prev_t + 1 < hi and prev_t + 1 not in lanes:
            bad("A6", f"clock {prev_t + 1}: {name} held {prev['left']} elements at clock {prev_t} and has no frame after it")

    # A7, A8, A9: the rows.
    for w in rows:
        ident = f"row {w['index']} ({w['side']} lane {w['lane']} of command {w['command']})"
        if w["issued"] >= hi:
            continue
        written = w["written"]
        if written == NEVER:   # never written: only a run that stopped (truncated, or on a failure) leaves one
            if whole and w["issued"] + D < hi:
                bad("A7", f"{ident} read at {w['issued']} and never written, though the record runs past its write "
                          f"clock {w['issued'] + D}")
            continue
        if written >= hi:
            continue
        if w["returned"] == NEVER or w["returned"] > written:
            bad("A7", f"{ident} written at clock {written} before it was back from L2 (returned "
                      f"{'never' if w['returned'] == NEVER else w['returned']})")
        if written != w["issued"] + D:
            bad("A7", f"{ident} read at {w['issued']} and written at {written}, not {D} clocks after")
        if w["flags"] & R_COPY and w["returned"] != w["issued"]:
            bad("A7", f"{ident} is a copy, which reads nothing, but returned at {w['returned']} after its read at {w['issued']}")
        if w["side"] in "AB":
            for what, got, want in (("first", w["first_out"], written + 1), ("last", w["last_out"], written + w["elements"])):
                if (got != NEVER and got < hi and got != want) or (got == NEVER and want < hi):
                    bad("A8", f"{ident}: its {what} element left at {'no clock' if got == NEVER else got}, not "
                              f"{want} (written at {written}, {w['elements']} elements)")
            edge = WEST if w["side"] == "A" else NORTH_IN
            for k in range(w["elements"]):
                t = written + 2 + k
                if inside(t) and not has_edge(t, edge, w["lane"], w["command"], k):
                    bad("A8", f"{ident}: element {k} did not enter the {'west' if edge == WEST else 'north'} edge on lane "
                              f"{w['lane']} at clock {t}")
        elif w["side"] == "I":
            t = written + 1
            if inside(t):
                for j in range(w["elements"]):
                    if not has_edge(t, SOUTH_IN, j, w["command"], w["lane"]):
                        bad("A9", f"{ident}: word {j} did not enter the south edge on column {j} at clock {t}")
            if w["first_out"] != written or w["last_out"] != written:
                bad("A9", f"{ident}: an init row leaves at once, in its write clock {written}; the record says "
                          f"{w['first_out']} to {w['last_out']}")

    for inv, c in counts.items():
        if c > limit:
            rep.bad(inv, n, f"... and {c - limit} more")

    # The summary: per lane, the narrowest slack, seamless writes and bubbles.
    lanes_sum = {}
    for w in rows:
        if w["side"] not in "AB" or w["written"] == NEVER or w["returned"] == NEVER:
            continue
        s = lanes_sum.setdefault((w["side"], w["lane"]), {"rows": 0, "slack": None, "seamless": 0, "bubbles": 0,
                                                          "bubble_clocks": 0, "last": None})
        s["rows"] += 1
        slack = w["written"] - w["returned"]
        s["slack"] = slack if s["slack"] is None else min(s["slack"], slack)
        s["seamless"] += bool(w["flags"] & R_SEAMLESS)
        if s["last"] is not None and w["first_out"] != NEVER and w["first_out"] > s["last"] + 1:
            s["bubbles"] += 1
            s["bubble_clocks"] += w["first_out"] - s["last"] - 1
        if w["last_out"] != NEVER:
            s["last"] = w["last_out"]
    slacks = [s["slack"] for s in lanes_sum.values() if s["slack"] is not None]
    rep.summary.append({
        "node": n, "rows": len(rows), "pes_frames": len(pes), "lanes_frames": len(lanes), "edges": len(edges),
        "narrowest_slack": min(slacks) if slacks else None,
        "seamless": sum(s["seamless"] for s in lanes_sum.values()),
        "bubbles": sum(s["bubbles"] for s in lanes_sum.values()),
        "bubble_clocks": sum(s["bubble_clocks"] for s in lanes_sum.values()),
        "lanes": {f"{side}{lane}": {k: v for k, v in s.items() if k != "last"}
                  for (side, lane), s in sorted(lanes_sum.items())},
    })


def main():
    ap = argparse.ArgumentParser(description="Check an aflow bundle against the PE-array dataflow invariants.")
    ap.add_argument("bundle")
    ap.add_argument("--json", "-j", action="store_true", help="machine-readable output")
    ap.add_argument("--summary", "-s", action="store_true", help="each lane's slack, seamless writes and bubbles")
    ap.add_argument("--verbose", "-v", action="store_true", help="every violation, not the first 20 per invariant")
    args = ap.parse_args()
    try:
        rec = load(args.bundle)
    except Unreadable as e:
        print(f"aflow_check: cannot read {args.bundle}: {e}", file=sys.stderr)
        sys.exit(2)
    rep = check(rec, limit=10**9 if args.verbose else 20)
    ok = not rep.violations
    if args.json:
        out = {"bundle": args.bundle, "passed": ok, "checked": rep.checked, "violations": rep.violations}
        if args.summary:
            out["summary"] = rep.summary
        print(json.dumps(out, indent=1))
    else:
        m = rec["manifest"]
        trunc = f", truncated at clock {m['truncated_at']}" if m.get("truncated_at") is not None else ""
        print(f"aflow_check: {args.bundle} ({len(rec['nodes'])} node(s), end {m.get('end')}{trunc})")
        print(f"  checked {' '.join(rep.checked)}")
        if args.summary:
            for s in rep.summary:
                print(f"  node {s['node']}: {s['rows']} rows, narrowest slack {s['narrowest_slack']}, "
                      f"{s['seamless']} seamless writes, {s['bubbles']} bubbles ({s['bubble_clocks']} clocks)")
                if args.verbose:
                    for lane, v in s["lanes"].items():
                        print(f"    {lane}: {v['rows']} rows, slack {v['slack']}, {v['seamless']} seamless, "
                              f"{v['bubbles']} bubbles")
        for v in rep.violations:
            print(f"  {v['invariant']}  node {v['node']}: {v['message']}")
        print("  PASS" if ok else f"  FAIL: {len(rep.violations)} violation(s)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
