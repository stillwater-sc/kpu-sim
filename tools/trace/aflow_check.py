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

Invariants (per recorded node). The clocks checked are the complete ones: from the window's start, short of the
window's end, the run's end (the first clock it did not execute) and `truncated_at` (the recording may hold part of
that clock); a check that needs the clock before or after skips a clock whose neighbour is not one. Rows are recorded
whole, so their clocks are checked wherever they fall:
    A0  shape       every stream is whole, and holds as many records as the manifest counts; frames are in clock
                    order, inside the window and the run; entries name a PE of the array and a location 0..5, in
                    row-major and location order, one entry per location; an A or B row names a lane of the array;
                    the commands' program steps, where named, rise with their ids
    A1  A east      an A element at PE(i, j) in clock t was at PE(i, j-1) in t-1, or (j = 0) entered the west edge on
                    row i in t-1: same command and element; and (j < C-1) it is at PE(i, j+1) in t+1; and an A that
                    entered the west edge on row i in t-1 is at PE(i, 0) in t. An A the array drops is a violation
                    wherever it drops
    A2  B south     a B element at PE(i, j) in clock t was at PE(i-1, j) in t-1, or (i = 0) entered the north edge on
                    column j in t-1; and (i < R-1) it is at PE(i+1, j) in t+1; and a B that entered the north edge on
                    column j in t-1 is at PE(0, j) in t
    A3  north only  a result passing north through PE(i, j) in t (its north register) came from PE(i+1, j) in t-1, passing
                    or launched there (its last product: the A operand marked last, whose command it is); an init climbing through PE(i, j) came from PE(i+1, j)'s init
                    register, or (i = R-1) entered the south edge on column j in t-1; an init is for its own row or one
                    above it; every result leaving the north edge on column j in t was PE(0, j)'s, passing or launched,
                    in t. And forward: a result passing or launched at PE(i > 0, j) in t passes PE(i-1, j) in t+1, and
                    one at PE(0, j) leaves the north edge in t; an init short of its row climbs to PE(i-1, j) in t+1,
                    and an init word that entered the south edge on column j in t-1 is at PE(R-1, j) in t
    A4  row order   on each column, a command's results leave the north edge in row order
    A5  operands meet  every A has its B, of the same command and element, in its PE and clock, or the product is padded
                    (and then has no B)
    A6  lanes       each stream buffer's left falls by exactly one a clock while it streams, naming the element it
                    streamed (element n-left-1 of the n it was written; on a seamless write, the old row's last); a
                    buffer holding elements has a frame the next clock; it is written only when it holds its credit
                    (left <= 1 the clock before), and in each A or B row's write clock, holding that row's command
                    and elements; its credit is left <= 1
    A7  rows        every row is back from L2 by its write (returned <= written), and is written read_delay clocks after
                    its read (wherever that falls), and a write needs a recorded return; a copy (a repeated init row) reads nothing: returned = issued; a row is never left
                    unwritten past its write clock, when the record's complete clocks reach it
    A8  the stream  an A or B row's elements leave its stream buffer on consecutive clocks, first at written + 1 and last
                    at written + elements (a clock recorded is that clock; one not recorded is a violation when the
                    record covers it), and element k enters its edge (A west, B north) on its lane at
                    written + 2 + k, with the row's command
    A9  init rows   an init row has one word per active B column of its command (its b_lanes), and they enter the
                    south edge at written + 1, word j on column j, each naming the row's command and its row

--summary adds, per lane and over the run: the narrowest slack (written - returned, the clocks a row waited for its
write once back: read_delay less its round trip, while the write schedule holds), over every row that read L2 (an
init or vector row's too); and per A and B lane, the seamless writes and the bubbles (clocks a lane sat empty between
two of its rows).

The PE stream, the record's largest, is held as it was read and decoded a few clocks at a time, so the checker's
memory stays near the record's own size.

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


def _int(v, lo, hi):
    """`v` when it is an integer (not a bool) in [lo, hi], else None."""
    return v if type(v) is int and lo <= v <= hi else None


def _stream_name(name):
    """Whether `name` is a file of the bundle, on every platform: a bare name, no separator, drive, root or dots."""
    return isinstance(name, str) and name not in ("", ".", "..") and not any(c in name for c in "/\\:\0")


def load(bundle):
    """The bundle: its manifest and, per node, its streams' bytes. Raises Unreadable."""
    d = Path(bundle)
    try:
        man = json.loads((d / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        raise Unreadable(f"manifest.json: {e}") from e
    if not isinstance(man, dict) or man.get("format") != "kpu-aflow":
        raise Unreadable("manifest.json is not a kpu-aflow manifest")
    if _int(man.get("version"), 1, 1) is None:
        raise Unreadable(f"version {man.get('version')!r}; this checker reads version 1 (the integer)")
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
        if _int(v, 0, 2**64) is None:
            raise Unreadable(f"manifest.json's {where} is {v!r}, not a clock (a non-negative integer)")
    root = d.resolve()
    out = []
    for n in nodes:
        if not isinstance(n, dict):
            raise Unreadable(f"a node entry is {n!r}, not an object")
        # The record's u16 PE coordinates bound the array; read_delay is a u32 clock count.
        R, C, D = _int(n.get("rows"), 1, 0xFFFF), _int(n.get("cols"), 1, 0xFFFF), _int(n.get("read_delay"), 0, NEVER)
        if R is None or C is None or D is None:
            raise Unreadable(f"node {n.get('node')!r}: rows {n.get('rows')!r}, cols {n.get('cols')!r} and read_delay "
                             f"{n.get('read_delay')!r} are not the array's (integers, rows and cols 1..65535)")
        streams = n.get("streams")
        if not isinstance(streams, dict) or not all(k in streams for k in ("rows", "lanes", "pes", "edges")):
            raise Unreadable(f"node {n.get('node')!r} does not name its four streams")
        names = {k: streams[k] for k in ("rows", "lanes", "pes", "edges")}
        for k, v in names.items():
            try:
                inside = _stream_name(v) and (d / v).resolve().parent == root
            except (OSError, ValueError):
                inside = False
            if not inside:
                raise Unreadable(f"node {n.get('node')!r}: its {k} stream {v!r} is not a file of the bundle")
        commands = n.get("commands", [])
        if not isinstance(commands, list):
            raise Unreadable(f"node {n.get('node')!r}: its commands are {commands!r}, not a list")
        by_id = {}
        for c in commands:   # an id names the rows' commands; b_lanes is an init row's width
            cid = _int(c.get("id"), 0, 0xFFFE) if isinstance(c, dict) else None
            # a count, not bounded by the array: a vector command's b_lanes counts L2 rows, not columns
            width = _int(c.get("b_lanes", 0), 0, 0xFFFF) if isinstance(c, dict) else None
            if cid is None or width is None or cid in by_id:
                raise Unreadable(f"node {n.get('node')!r}: a command {c!r} needs a distinct integer id (0..65534) "
                                 f"and an integer b_lanes")
            # its program step, the dflow's (#836): absent in a record before it, null for a command with none
            step = c.get("step")
            if step is not None and _int(step, 0, 2 ** 64 - 1) is None:
                raise Unreadable(f"node {n.get('node')!r}: command {cid}'s step {step!r} is not a step (an integer >= 0, "
                                 f"or null)")
            by_id[cid] = {"b_lanes": c["b_lanes"]} if "b_lanes" in c else {}
            if step is not None:
                by_id[cid]["step"] = step
        raw = {k: _read(d / v) for k, v in names.items()}
        out.append({"node": n.get("node"), "R": R, "C": C, "D": D, "meta": n, "names": names, "raw": raw,
                    "commands": by_id})
    return {"manifest": man, "nodes": out}


ROW_KEYS = ("issued", "returned", "written", "first_out", "last_out", "side", "lane", "command", "slot", "l2_row",
            "elements", "flags")
PE_KEYS = ("row", "col", "loc", "flags", "command", "k", "origin")
LANE_KEYS = ("left", "command", "credit", "loaded", "streamed_k")
EDGE_KEYS = ("clock", "edge", "index", "command", "k_or_row", "flags")


def _rows(raw, bad):
    rows = []
    if len(raw) % ROW.size:
        bad.append(f"rows is {len(raw)} bytes, not whole {ROW.size}-byte rows")
    for i in range(0, len(raw) - ROW.size + 1, ROW.size):
        rows.append(dict(zip(ROW_KEYS, ROW.unpack_from(raw, i)), index=len(rows)))
        rows[-1]["side"] = chr(rows[-1]["side"])
    return rows


def _pes_index(raw, bad):
    """The PE stream's frames as {clock: (byte offset, entries)}, in the stream's order; nothing decoded."""
    index, at = {}, 0
    while at < len(raw):
        if at + FRAME.size > len(raw):
            bad.append(f"pes ends inside a frame header at byte {at}")
            break
        clock, count = FRAME.unpack_from(raw, at)
        at += FRAME.size
        if count == 0 or at + count * PE.size > len(raw):
            bad.append(f"pes frame at clock {clock} holds {count} entries, past the stream's end or none")
            break
        if clock in index:
            bad.append(f"pes has two frames for clock {clock}")
        else:
            index[clock] = (at, count)
        at += count * PE.size
    return index


def _pe_entries(raw, where):
    at, count = where
    return [dict(zip(PE_KEYS, PE.unpack_from(raw, at + k * PE.size))) for k in range(count)]


def _lanes_index(raw, width, bad):
    index = {}
    if len(raw) % width:
        bad.append(f"lanes is {len(raw)} bytes, not whole {width}-byte frames")
    for at in range(0, len(raw) - width + 1, width):
        (clock,) = CLOCK.unpack_from(raw, at)
        if clock in index:
            bad.append(f"lanes has two frames for clock {clock}")
        else:
            index[clock] = at
    return index


def _lane_frame(raw, at, lanes):
    return [dict(zip(LANE_KEYS, LANE.unpack_from(raw, at + CLOCK.size + m * LANE.size))) for m in range(lanes)]


def _edges(raw, bad):
    if len(raw) % EDGE.size:
        bad.append(f"edges is {len(raw)} bytes, not whole {EDGE.size}-byte events")
    return [EDGE.unpack_from(raw, i) for i in range(0, len(raw) - EDGE.size + 1, EDGE.size)]


def decode(node):
    """A node's streams, every one decoded into records (the self-test edits these), plus shape problems (A0). The
    checker itself decodes the PE and lane streams a few frames at a time."""
    raw, bad = node["raw"], []
    rows = _rows(raw["rows"], bad)
    pes = {t: _pe_entries(raw["pes"], w) for t, w in _pes_index(raw["pes"], bad).items()}
    width = CLOCK.size + (node["R"] + node["C"]) * LANE.size
    lanes = {t: _lane_frame(raw["lanes"], at, node["R"] + node["C"])
             for t, at in _lanes_index(raw["lanes"], width, bad).items()}
    edges = [dict(zip(EDGE_KEYS, e)) for e in _edges(raw["edges"], bad)]
    return rows, pes, lanes, edges, bad


class Report:
    def __init__(self):
        self.violations = []
        self.checked = []
        self.summary = []
        self.total = 0   # every violation, the ones the limit kept out of `violations` included

    def bad(self, inv, node, msg):
        self.violations.append({"invariant": inv, "node": node, "message": msg})


def check(rec, limit=20):
    """Every invariant on every node. `limit`: violations kept per invariant and node (`total` counts them all)."""
    rep = Report()
    man = rec["manifest"]
    win = man["window"]   # its clocks are integers: load() refuses a manifest whose are not
    lo, end, to, cut = win["from"], man["end"], win.get("to"), man.get("truncated_at")
    # The clocks a record may carry: the window's, up to the run's end, and none past the clock the recording stopped
    # (which may hold part of its clock: a fault's frame, or what came before the cap).
    last = min(x for x in (end, None if to is None else to - 1, cut) if x is not None)
    # The complete clocks, the ones checked: [lo, hi), short of the window's end, the run's end (the first clock it
    # did not execute) and the clock the recording stopped in.
    hi = min(x for x in (end, to, cut) if x is not None)
    rep.checked = [f"A{i}" for i in range(10)]
    for node in rec["nodes"]:
        _check_node(rep, node, lo, hi, last, limit)
    return rep


class _Frames:
    """The PE frames a few clocks at a time: each decoded into {(row, col, loc): entry} when first asked for, and
    dropped once the checks have moved past it."""

    def __init__(self, raw, index, R, C):
        self.raw, self.index, self.R, self.C = raw, index, R, C
        self.cache = {}

    def __call__(self, t):
        f = self.cache.get(t)
        if f is None:
            f = {}
            w = self.index.get(t)
            if w is not None:
                for e in _pe_entries(self.raw, w):
                    if e["row"] < self.R and e["col"] < self.C and e["loc"] <= LOC_NORTH:   # the rest is A0's
                        f[(e["row"], e["col"], e["loc"])] = e
            self.cache[t] = f
        return f

    def keep_from(self, t):
        for k in [k for k in self.cache if k < t]:
            del self.cache[k]


def _check_node(rep, node, lo, hi, last, limit):
    n, R, C, D = node["node"], node["R"], node["C"], node["D"]
    raw, shape = node["raw"], []
    rows = _rows(raw["rows"], shape)
    pes_index = _pes_index(raw["pes"], shape)
    width = CLOCK.size + (R + C) * LANE.size
    lanes_index = _lanes_index(raw["lanes"], width, shape)
    edges = _edges(raw["edges"], shape)
    counts = defaultdict(int)

    def bad(inv, msg):
        counts[inv] += 1
        rep.total += 1
        if counts[inv] <= limit:
            rep.bad(inv, n, msg)

    def inside(t):   # a complete clock: the checks use it
        return lo <= t < hi

    # A0: the shape. The streams' order, each record's clock, and every PE frame's entries (decoded once, kept not).
    for s in shape:
        bad("A0", s)
    counts_m = node["meta"].get("counts") if isinstance(node["meta"].get("counts"), dict) else {}
    commands = node["commands"]   # validated by load()
    for key, got in (("rows", len(rows)), ("pes_frames", len(pes_index)), ("lanes_frames", len(lanes_index)),
                     ("edges", len(edges))):
        if key in counts_m and counts_m[key] != got:   # a stream lost whole, or cut, though its bytes are whole
            bad("A0", f"the manifest counts {counts_m[key]} {key}; the stream holds {got}")
    prev = None   # the commands' steps: a node's commands fire in its calls' order, so their steps rise with the id
    for cid in sorted(commands):
        step = commands[cid].get("step")
        if step is None:
            continue
        if prev is not None and step <= prev[1]:
            bad("A0", f"command {cid} names step {step}, not after command {prev[0]}'s step {prev[1]}")
        prev = (cid, step)
    for name, clocks in (("pes", list(pes_index)), ("lanes", list(lanes_index)), ("edges", [e[0] for e in edges])):
        if clocks != sorted(clocks):
            bad("A0", f"{name} are not in clock order")
        for t in clocks:
            if not lo <= t <= last:
                bad("A0", f"a {name} record at clock {t}, outside the clocks recorded ({lo} to {last})")
    for t, w in pes_index.items():
        seen, prev = set(), None
        for e in _pe_entries(raw["pes"], w):
            if e["row"] >= R or e["col"] >= C or e["loc"] > LOC_NORTH:
                bad("A0", f"clock {t}: an entry at PE({e['row']},{e['col']}) location {e['loc']}, outside the {R}x{C} array")
                continue
            key = (e["row"], e["col"], e["loc"])
            if key in seen:
                bad("A0", f"clock {t}: PE({e['row']},{e['col']}) has location {e['loc']} twice")
            seen.add(key)
            if prev is not None and key < prev:
                bad("A0", f"clock {t}: entries out of row-major, location order at PE({e['row']},{e['col']})")
            prev = key

    # The edges, indexed by clock: (edge, index) -> [(command, k_or_row)].
    by_clock = defaultdict(lambda: defaultdict(list))
    for clock, edge, index, command, k_or_row, _ in edges:
        by_clock[clock][(edge, index)].append((command, k_or_row))

    def has_edge(t, edge, index, command, k_or_row):
        return (command, k_or_row) in by_clock.get(t, {}).get((edge, index), ())

    frame = _Frames(raw["pes"], pes_index, R, C)

    def same(e, x, keys=("command", "k")):
        return x is not None and all(e[k] == x[k] for k in keys)

    def launched(f, i, j, command):   # PE(i, j) launches `command`'s result in frame f: its A is the command's last
        a = f.get((i, j, LOC_A))
        return a is not None and a["command"] == command and bool(a["flags"] & F_LAST)

    # A1-A5, clock by clock over every complete clock a frame or an edge names (a frame is written only when a PE holds
    # something, so an edge's destination clock may have none, and must be visited for the ingress checks).
    clocks = sorted({t for t in pes_index if inside(t)} |
                    {c + 1 for c in by_clock if inside(c + 1)} | {c for c in by_clock if inside(c)})
    last_row = {}
    for t in clocks:
        frame.keep_from(t - 1)
        cur, prv = frame(t), (frame(t - 1) if inside(t - 1) else None)
        nxt = frame(t + 1) if inside(t + 1) else None
        ev_prev = by_clock.get(t - 1, {}) if prv is not None else {}
        for (i, j, loc), e in cur.items():
            if loc == LOC_A:
                if prv is not None:   # A1 backward
                    ok = same(e, prv.get((i, j - 1, LOC_A))) if j > 0 else has_edge(t - 1, WEST, i, e["command"], e["k"])
                    if not ok:
                        bad("A1", f"clock {t}: A of command {e['command']} element {e['k']} at PE({i},{j}) came from "
                                  f"neither " + (f"PE({i},{j - 1})" if j > 0 else f"the west edge on row {i}") +
                                  f" in clock {t - 1}")
                if nxt is not None and j + 1 < C and not same(e, nxt.get((i, j + 1, LOC_A))):   # A1 forward
                    bad("A1", f"clock {t}: A of command {e['command']} element {e['k']} at PE({i},{j}) is not at "
                              f"PE({i},{j + 1}) in clock {t + 1}")
                b, acc = cur.get((i, j, LOC_B)), cur.get((i, j, LOC_ACC))   # A5
                padded = acc is not None and bool(acc["flags"] & F_PADDED)
                if padded and b is not None:
                    bad("A5", f"clock {t}: PE({i},{j})'s product is padded, but B of command {b['command']} element "
                              f"{b['k']} is there")
                elif not padded and not same(e, b):
                    bad("A5", f"clock {t}: at PE({i},{j}) A of command {e['command']} element {e['k']} meets "
                              + ("no B" if b is None else f"B of command {b['command']} element {b['k']}"))
            elif loc == LOC_B:
                if prv is not None:   # A2 backward
                    ok = same(e, prv.get((i - 1, j, LOC_B))) if i > 0 else has_edge(t - 1, NORTH_IN, j, e["command"], e["k"])
                    if not ok:
                        bad("A2", f"clock {t}: B of command {e['command']} element {e['k']} at PE({i},{j}) came from "
                                  f"neither " + (f"PE({i - 1},{j})" if i > 0 else f"the north edge on column {j}") +
                                  f" in clock {t - 1}")
                if nxt is not None and i + 1 < R and not same(e, nxt.get((i + 1, j, LOC_B))):   # A2 forward
                    bad("A2", f"clock {t}: B of command {e['command']} element {e['k']} at PE({i},{j}) is not at "
                              f"PE({i + 1},{j}) in clock {t + 1}")
            elif loc == LOC_NORTH:   # A3: a result passing north
                if e["origin"] <= i:
                    bad("A3", f"clock {t}: a result from PE row {e['origin']} passing north through row {i}")
                elif i + 1 >= R:
                    bad("A3", f"clock {t}: a result in the bottom row's north register, PE({i},{j}), from below the array")
                elif prv is not None:
                    below = prv.get((i + 1, j, LOC_NORTH))
                    if not same(e, below, ("command", "origin")) and \
                            not (e["origin"] == i + 1 and launched(prv, i + 1, j, e["command"])):
                        bad("A3", f"clock {t}: PE({i},{j})'s north register holds command {e['command']}'s result from "
                                  f"row {e['origin']}, which PE({i + 1},{j}) neither passed nor launched in clock {t - 1}")
            elif loc == LOC_INIT:   # A3: an init climbing
                if e["origin"] > i:
                    bad("A3", f"clock {t}: an init for row {e['origin']} at row {i}, below it: inits climb north")
                else:
                    if prv is not None:
                        ok = same(e, prv.get((i + 1, j, LOC_INIT)), ("command", "origin")) if i + 1 < R else \
                            has_edge(t - 1, SOUTH_IN, j, e["command"], e["origin"])
                        if not ok:
                            bad("A3", f"clock {t}: an init for row {e['origin']} at PE({i},{j}) came from neither "
                                      + (f"PE({i + 1},{j})" if i + 1 < R else f"the south edge on column {j}")
                                      + f" in clock {t - 1}")
                    if nxt is not None and e["origin"] < i and \
                            not same(e, nxt.get((i - 1, j, LOC_INIT)), ("command", "origin")):
                        bad("A3", f"clock {t}: an init for row {e['origin']} at PE({i},{j}) did not climb to "
                                  f"PE({i - 1},{j}) in clock {t + 1}")
        # A3 forward for results: one passing or launched short of the top passes the row above a clock later; one at
        # the top leaves the north edge in its clock.
        moving = []   # from the occupied entries only: a frame holds what is there
        for (i, j, loc), e in cur.items():
            if loc == LOC_NORTH and e["origin"] > i:
                moving.append((i, j, e["command"], e["origin"]))
            elif loc == LOC_A and e["flags"] & F_LAST:
                moving.append((i, j, e["command"], i))
        for i, j, command, origin in moving:
            if i == 0:
                if not has_edge(t, NORTH_OUT, j, command, origin):
                    bad("A3", f"clock {t}: command {command}'s result from row {origin} is at the top of column {j} and "
                              f"did not leave the north edge")
            elif nxt is not None:
                x = nxt.get((i - 1, j, LOC_NORTH))
                if x is None or (x["command"], x["origin"]) != (command, origin):
                    bad("A3", f"clock {t}: command {command}'s result from row {origin} at PE({i},{j}) did not pass "
                              f"PE({i - 1},{j}) in clock {t + 1}")
        # The edges' ingress: what entered in t-1 is at its first PE in t.
        for (edge, index), evs in ev_prev.items():
            for command, k_or_row in evs:
                if edge == WEST and not same({"command": command, "k": k_or_row}, cur.get((index, 0, LOC_A))):
                    bad("A1", f"clock {t}: A of command {command} element {k_or_row} entered the west edge on row "
                              f"{index} in clock {t - 1} and is not at PE({index},0)")
                elif edge == NORTH_IN and not same({"command": command, "k": k_or_row}, cur.get((0, index, LOC_B))):
                    bad("A2", f"clock {t}: B of command {command} element {k_or_row} entered the north edge on column "
                              f"{index} in clock {t - 1} and is not at PE(0,{index})")
                elif edge == SOUTH_IN and not same({"command": command, "origin": k_or_row},
                                                   cur.get((R - 1, index, LOC_INIT)), ("command", "origin")):
                    bad("A3", f"clock {t}: an init for row {k_or_row} of command {command} entered the south edge on "
                              f"column {index} in clock {t - 1} and is not at PE({R - 1},{index})")
        # The north edge's events in t: each was PE(0, j)'s (A3), in row order per column and command (A4).
        for (edge, j), evs in by_clock.get(t, {}).items():
            if edge != NORTH_OUT:
                continue
            for command, r in evs:
                top = cur.get((0, j, LOC_NORTH))
                passing = top is not None and (top["command"], top["origin"]) == (command, r)
                if not passing and not (r == 0 and launched(cur, 0, j, command)):
                    bad("A3", f"clock {t}: column {j} drove command {command}'s result from row {r} out of the north "
                              f"edge, which PE(0,{j}) neither passed nor launched")
                key = (j, command)
                if key in last_row and r <= last_row[key]:
                    bad("A4", f"clock {t}: column {j} drove command {command}'s row {r} out after its row {last_row[key]}")
                last_row[key] = r

    # A6: the stream buffers, frame by frame over the complete clocks.
    lane_name = [f"A lane {m}" if m < R else f"B lane {m - R}" for m in range(R + C)]
    prev_t, prev, load_left = None, None, [None] * (R + C)
    written_at = defaultdict(dict)   # clock -> {lane: the row written into it}
    for w in rows:
        if w["side"] not in "AB":
            continue
        if w["lane"] >= (R if w["side"] == "A" else C):
            bad("A0", f"row {w['index']} names {w['side']} lane {w['lane']}, outside the array's "
                      f"{R if w['side'] == 'A' else C} {w['side']} lanes")
            continue
        if w["written"] != NEVER and inside(w["written"]):
            written_at[w["written"]][w["lane"] if w["side"] == "A" else R + w["lane"]] = w
    for t in sorted(t for t in lanes_index if inside(t)):
        cur = _lane_frame(raw["lanes"], lanes_index[t], R + C)
        for m, l in enumerate(cur):
            name = lane_name[m]
            if prev is not None and prev[m]["left"] > 0 and prev_t + 1 < t:
                bad("A6", f"clock {prev_t + 1}: {name} held {prev[m]['left']} elements at clock {prev_t} and has no "
                          f"frame until clock {t}")
            if l["credit"] != (1 if l["left"] <= 1 else 0):
                bad("A6", f"clock {t}: {name} has {l['left']} elements left and {'holds' if l['credit'] else 'lacks'} "
                          f"its credit")
            if prev is not None and prev_t == t - 1:
                before = prev[m]
            elif t == lo:
                before = None   # the window's first clock: the clock before is not recorded
            else:
                before = {"left": 0}   # no frame: every buffer empty that clock
            if before is not None:
                if l["loaded"]:
                    if before["left"] > 1:
                        bad("A6", f"clock {t}: {name} was written with {before['left']} elements still to stream (no credit)")
                    elif before["left"] == 1:   # a seamless write: the write clock streams the old row's last
                        if l["streamed_k"] == 0xFFFF:   # whether or not the old row's length is known (#844)
                            bad("A6", f"clock {t}: {name} was written seamlessly and streamed no element, not the old "
                                      f"row's last")
                        elif load_left[m] is not None and l["streamed_k"] != load_left[m] - 1:
                            bad("A6", f"clock {t}: {name} was written seamlessly and streamed element "
                                      f"{l['streamed_k']}, not the old row's last, element {load_left[m] - 1}")
                elif before["left"] > 0:
                    if l["command"] != before["command"]:   # a row keeps its command until the next write
                        bad("A6", f"clock {t}: {name} streamed command {before['command']}'s row and holds command "
                                  f"{l['command']}, with no write")
                    if l["left"] + 1 != before["left"]:
                        bad("A6", f"clock {t}: {name} went from {before['left']} to {l['left']} elements left while streaming")
                    elif l["streamed_k"] == 0xFFFF:
                        bad("A6", f"clock {t}: {name} streamed but names no element")
                    elif load_left[m] is not None and l["streamed_k"] != load_left[m] - before["left"]:
                        bad("A6", f"clock {t}: {name} streamed element {l['streamed_k']}, not element "
                                  f"{load_left[m] - before['left']} of the {load_left[m]} it was written")
                elif l["left"] > 0:   # empty the clock before, and no write: nothing can appear
                    bad("A6", f"clock {t}: {name} holds {l['left']} elements, empty the clock before and not written")
            if l["loaded"]:
                load_left[m] = l["left"]   # the row's elements, as written: element k streams when left falls to n-1-k
            elif before is None:
                load_left[m] = None
        for m, w in written_at.pop(t, {}).items():
            l = cur[m]
            if not l["loaded"]:
                bad("A6", f"clock {t}: a row was written into {lane_name[m]}, whose frame shows no write")
            elif (l["command"], l["left"]) != (w["command"], w["elements"]):
                bad("A6", f"clock {t}: {lane_name[m]} was written with row {w['index']} (command {w['command']}, "
                          f"{w['elements']} elements), and its frame holds command {l['command']}, {l['left']} left")
        prev_t, prev = t, cur
    for t, ms in sorted(written_at.items()):   # a write in a clock with no lane frame at all
        for m in sorted(ms):
            bad("A6", f"clock {t}: a row was written into {lane_name[m]}, and the lanes stream has no frame for it")
    if prev is not None:
        for m in range(R + C):
            if prev[m]["left"] > 0 and prev_t + 1 < hi:
                bad("A6", f"clock {prev_t + 1}: {lane_name[m]} held {prev[m]['left']} elements at clock {prev_t} and "
                          f"has no frame after it")

    # A7, A8, A9: the rows, recorded whole: a clock they record is checked wherever it falls.
    for w in rows:
        ident = f"row {w['index']} ({w['side']} lane {w['lane']} of command {w['command']})"
        written, due = w["written"], w["issued"] + D
        if written == NEVER:   # never written: only a row whose write clock the record does not reach
            if due < hi:
                bad("A7", f"{ident} read at {w['issued']} and never written, though the record runs past its write "
                          f"clock {due}")
            continue
        if written != due:
            bad("A7", f"{ident} read at {w['issued']} and written at {written}, not {D} clocks after ({due})")
        if w["returned"] == NEVER or w["returned"] > written:   # the write needs the row back, wherever it falls
            bad("A7", f"{ident} written at clock {written} before it was back from L2 (returned "
                      f"{'never' if w['returned'] == NEVER else w['returned']})")
        if w["flags"] & R_COPY and w["returned"] != w["issued"]:
            bad("A7", f"{ident} is a copy, which reads nothing, but returned at {w['returned']} after its read at "
                      f"{w['issued']}")
        if w["side"] in "AB":
            for what, got, want in (("first", w["first_out"], written + 1), ("last", w["last_out"], written + w["elements"])):
                if (got != NEVER and got != want) or (got == NEVER and want < hi):
                    bad("A8", f"{ident}: its {what} element left at {'no clock' if got == NEVER else got}, not "
                              f"{want} (written at {written}, {w['elements']} elements)")
            edge = WEST if w["side"] == "A" else NORTH_IN
            for k in range(w["elements"]):
                t = written + 2 + k
                if inside(t) and not has_edge(t, edge, w["lane"], w["command"], k):
                    bad("A8", f"{ident}: element {k} did not enter the {'west' if edge == WEST else 'north'} edge on "
                              f"lane {w['lane']} at clock {t}")
        elif w["side"] == "I":
            width = commands.get(w["command"], {}).get("b_lanes")
            if width is not None and w["elements"] != width:   # one word per active B column
                bad("A9", f"{ident}: {w['elements']} words, but its command has {width} active B columns")
            t = written + 1
            if inside(t):
                for j in range(width if width is not None else w["elements"]):
                    if not has_edge(t, SOUTH_IN, j, w["command"], w["lane"]):
                        bad("A9", f"{ident}: word {j} did not enter the south edge on column {j} at clock {t}")
            if w["first_out"] != written or w["last_out"] != written:
                bad("A9", f"{ident}: an init row leaves at once, in its write clock {written}; the record says "
                          f"{w['first_out']} to {w['last_out']}")

    for inv, c in counts.items():
        if c > limit:
            rep.bad(inv, n, f"... and {c - limit} more")

    # The summary: the narrowest slack over every row that read L2; per A and B lane, seamless writes and bubbles.
    lanes_sum, slacks = {}, []
    for w in rows:
        if w["written"] == NEVER or w["returned"] == NEVER:
            continue
        if not w["flags"] & R_COPY:
            slacks.append(w["written"] - w["returned"])
        if w["side"] not in "AB":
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
    rep.summary.append({
        "node": n, "rows": len(rows), "pes_frames": len(pes_index), "lanes_frames": len(lanes_index),
        "edges": len(edges), "narrowest_slack": min(slacks) if slacks else None,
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
        out = {"bundle": args.bundle, "passed": ok, "checked": rep.checked, "total": rep.total,
               "violations": rep.violations}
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
        shown = sum(1 for v in rep.violations if not v["message"].startswith("... and "))
        print("  PASS" if ok else f"  FAIL: {rep.total} violation(s)" +
              (f" ({shown} shown; --verbose shows every one)" if shown < rep.total else ""))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
