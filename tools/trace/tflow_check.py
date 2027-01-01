#!/usr/bin/env python3
"""
Tile-flow record checker (#286 step 3).

Checks a .tflow bundle (written by `kpu-run --tflow`) against the invariants every L-T1 run
must satisfy, so a capacity or lifetime bug becomes a failing check instead of a reviewing
problem. #279 is the precedent: a capacity model reported a healthy peak while its series
exceeded the budget, and nothing runnable caught it.

Usage:
    python3 tflow_check.py <bundle.tflow> [--json] [--verbose]

Exit codes (the same contract as mflow_check.py and dflow_check.py):
    0  every invariant holds
    1  one or more invariants are violated -- parse them and fix the root cause
    2  the bundle could not be read -- there are no violations to parse

Invariants:
    TF1  L3 capacity    resident tiles + foreign slots never exceed the L3 capacity
    TF2  intervals      0 <= t0 <= t1 <= makespan for every residency, transit and compute
    TF3  lanes          no two transits overlap on one lane of one mover pool
    TF4  compute tiles  no two computes overlap on one compute tile
    TF5  one slot       a tile's L3 residencies never overlap each other
    TF6  held while used  every compute and every transit runs while each tile its op
                        touches holds an L3 slot -- the executor's own release rule ("a slot
                        is freed when every op that touches it has completed"). An early
                        release, the #279 class, violates it. Version 4 (a CSP program's
                        record; an op is one action): every transit into or out of L3 runs
                        while its tile holds an L3 slot -- an accumulator has none, and a Feed
                        reads L2 after the program released the L3 copy.
    TF7  hop order      an op's hops do not overlap (version 7: one tile's, since an op's tiles move on their own
                        movers and streamers); each hop moves between the station kinds
                        its type names (a DMA in goes dram -> l3, ...); and a tile's hops for
                        one op form a chain, each starting where the previous one ended
    TF8  pyramid        each level of lod.bin is the exact merge of the level below, and the
                        base and coarsest levels equal the pyramid recomputed from raw events
    TF9  filled         every L3 residency is FILLED: the tile was seeded (a csp 2 preload, #1057), or a DMA delivers
                        it into the slot, or an op writes it there. A slot taken by a mere
                        reader is a tile the machine claims to hold but never received -- what
                        an early release (#279) turns into when a later reader re-takes the slot

    TF12 one tile per slot (version 5: residencies carry their L3 address) every L3 residency's
                        module is 0 (a version-5 record is the program's flat L3), its slot is
                        inside its L3's capacity, and its bank is slot % l3_banks; the residencies
                        placed in one slot of one L3 never overlap in time (a zero-length one
                        occupies no time)
    TF13 one copy per L2 slot (version 6: L2 holds anything) every staged copy is in one of the
                        program's l2_slots, held [t0, t1) inside the run and fed at least once; the
                        copies placed in one slot of one compute tile's L2 never overlap in time,
                        and no more than l2_slots are held at once. An L2 accumulator's partial
                        (#455; the optional columns partial and merges) shares the slots, and is
                        merged into at least once and never fed instead; a copy the walker
                        places (#387; the optional column copy) is fed exactly once if it is an
                        operand's (1) and never if it is a result's slot (2); version 7's copy held to the end
                        (3: `reads 0`) is fed any number of times, none included
    TF14 the fabric's phases (version 6) each chain runs on a compute tile with PEs and calls;
                        a weight- or input-stationary chain (#395; the optional columns dataflow,
                        preload, streamed) follows PRELOAD R, S rows streamed and its W columns:
                        front = in0 + R, in1 = front + S, last = in1 + W - 1, out1 = last + R, and
                        stands outside the top-link sequence (its results leave south); otherwise
                        front = in0 + skew and last = in1 + skew, with skew = (rows-1) + (cols-1);
                        on one compute tile the chains' operand streams [in0, in1) never overlap; and
                        out1 = max(last + rows, the previous chain's out1 + rows) on its compute tile
                        (the top link; last + rows for its first chain)
    TF15 ports (L-T2: the record's resources and transaction table, #286) no resource has more
                        transactions in flight than ports at any instant (half-open, ends before starts),
                        and each does what its kind can: the compute tile pushes and nothing else, every
                        other resource reads or writes (ADR 0002 §3.3); each names a resource, an action
                        and a tile of the record, a block of its blocks, inside [0, makespan]
    TF16 block order    (L-T2) each block of a leg goes hop by hop: hop h starts once hop h-1 has
                        finished, and at each hop block b starts no earlier than block b-1; every hop
                        of a movement carries each of its blocks once
    TF17 inside its leg (L-T2) each transaction runs inside its action's leg: a transit of the leg's
                        hop, or the action's compute, contains it
    TF18 L1 stations    (version 7, with l1_residency, #962) each hold is on a node whose L1 station is modelled, at a
                        station that is a lane or a receiver, of a tile of the record, inside the run; no station
                        holds two at once; and a node's L1 capacity is the stations it names

Standard library only.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import argparse
import array
import json
import sys
from bisect import bisect_right
from pathlib import Path

MOVER_NAMES = ["dma", "block-mover", "streamer", "noc", "combiner"]   # enum Mover, in order (combiner: #962)
DTYPES = {"u8": ("B", 1), "u32": ("I", 4), "f64": ("d", 8)}

# The column schema (unchanged since version 2), as write_tflow() declares it. A column declared with another
# dtype would be decoded at the wrong width and checked as garbage, or not checked at all.
SCHEMA = {
    "residency": {"tile": "u32", "station": "u32", "t0": "f64", "t1": "f64", "flags": "u8"},
    "transit": {"tile": "u32", "op": "u32", "hop": "u8", "mover": "u8", "lane": "u32",
                "t0": "f64", "t1": "f64", "src": "u32", "dst": "u32"},
    "compute": {"op": "u32", "station": "u32", "t0": "f64", "t1": "f64"},
    "op_tiles": {"kind": "u8", "offset": "u32", "tile": "u32", "written": "u8"},
}
# Version 5 adds the L3 address each residency held.
SCHEMA_V5 = {"residency": {"l3_tile": "u32", "slot": "u32", "bank": "u32"}}
# Version 6 adds two tables: each staged copy's L2 slot, and each gemm chain's phases on the fabric.
SCHEMA_V6 = {
    "l2_residency": {"tile": "u32", "cf": "u32", "slot": "u32", "t0": "f64", "t1": "f64", "feeds": "u32"},
    "chain": {"tile": "u32", "station": "u32", "rows": "u32", "cols": "u32", "calls": "u32",
              "in0": "f64", "front": "f64", "in1": "f64", "last": "f64", "out1": "f64"},
}

# enum Hop (tile_transaction_executor.hpp), by value: the station kinds each one moves between.
# Every hop is a push (version 3): writeback is a BlockMover ejecting L3 -> DMA buffer (5), then
# the DMA engine writing its buffer to DRAM (6). There is no DMA read of L3.
HOP_KINDS = [("dram", "l3"), ("l3", "l2"), ("l2", "l1"), ("l1", "l2"), ("l2", "l3"),
             ("l3", "dmabuf"), ("dmabuf", "dram"), ("l3", "l3"), ("l1", "l2")]   # 8: a collect, the Combiner's (#962)


class Unreadable(Exception):
    """The bundle cannot be read (exit 2)."""


def _count(v, what, positive=False):
    """A count or offset from a JSON file: an int, and not a bool (which Python treats as one)."""
    if type(v) is not int or v < 0 or (positive and v == 0):
        raise Unreadable(f"{what} is {v!r}, not a {'positive' if positive else 'non-negative'} integer")
    return v


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def _column(blob, table, name, rows):
    for c in table["columns"]:
        if c["name"] != name:
            continue
        code, size = DTYPES[c["dtype"]]
        off = _count(c["offset"], f"the offset of column {name}")
        rows = _count(rows, f"the row count of column {name}")
        if off > len(blob) or rows > (len(blob) - off) // size:
            raise Unreadable(f"column {name} runs past the end of its file")
        a = array.array(code)
        a.frombytes(blob[off:off + rows * size])
        if sys.byteorder != "little":
            a.byteswap()
        return a
    raise Unreadable(f"no column {name}")


def _named(rows, what):
    """A list of objects, each with a string name and kind: the shape TF8 compares row by row."""
    if not isinstance(rows, list):
        raise Unreadable(f"{what} is not a list")
    for i, x in enumerate(rows):
        if not (isinstance(x, dict) and isinstance(x.get("name"), str) and isinstance(x.get("kind"), str)):
            raise Unreadable(f"{what}[{i}] needs a string name and kind")
    return rows


# Optional columns a later writer added (#455): checked when present, absent from older records.
# L-T2's transaction table (#286): every column required.
SCHEMA_LT2 = {"transaction": {"resource": "u32", "verb": "u8", "op": "u32", "leg": "u8", "tile": "u32", "path": "u32",
                              "hop": "u8", "block": "u32", "blocks": "u32", "bytes": "u32", "side": "u8",
                              "t0": "f64", "t1": "f64", "contended": "f64"}}
VERBS = ["read", "write", "push"]                       # csp::Verb, in order
LEG_NAMES = ["load", "feed", "stream", "compute", "drain-out", "drain", "push", "hop", "store", "lane", "collect"]   # Leg, in order
LEG_COMPUTE = 3
LEG_HOP = {0: 0, 1: 1, 2: 2, 4: 3, 5: 4, 6: 5, 7: 7, 8: 6, 9: 2, 10: 8}   # a leg's transit hop (build_csp2_record)
TXN_SLACK = 1e-6   # a leg's finish is its last transaction's rounded up to a whole cycle, after taking 1e-9 off

# Version 7, optional (#962): the L1 stations' holds, in a record whose program states them.
SCHEMA_L1 = {"l1_residency": {"tile": "u32", "node": "u32", "station": "u8", "lane": "u32", "t0": "f64", "t1": "f64",
                              "reads": "u32"}}
L1_STATIONS = {1: "a", 2: "b", 3: "north", 4: "east", 5: "south"}   # SlotRef::Station


def l1_name(station, lane):
    s = L1_STATIONS.get(station, "?")
    return f"{s}:{lane}" if station in (1, 2) else s


OPTIONAL = {"l2_residency": {"partial": "u8", "merges": "u32", "copy": "u8"},
            "chain": {"dataflow": "u8", "preload": "u32", "streamed": "u32"}}


def load(path):
    d = Path(path)
    try:
        m = json.loads((d / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        raise Unreadable(f"manifest.json: {e}") from e
    if m.get("format") != "kpu-tflow":
        raise Unreadable("not a kpu-tflow bundle")
    if m.get("version") == 1:
        # Version 1 has no op_tiles.written, so TF9 cannot tell a filled slot from a re-taken
        # one. Reading it as "nothing writes" would report every result tile as unfilled.
        raise Unreadable("a version-1 bundle has no op_tiles.written column; re-record it with "
                         "this build's kpu-run --tflow")
    if m.get("version") == 2:
        # Version 2's hop 5 is the old DMA read of L3; reading it as an ejection would be wrong.
        raise Unreadable("a version-2 bundle records writeback as a DMA read (hop 5 = "
                         "dma:l3->dram); re-record it with this build's kpu-run --tflow")
    if m.get("version") not in (3, 4, 5, 6, 7):
        raise Unreadable(f"version {m.get('version')!r} is not one this checker reads (3 to 7)")
    if m.get("version") == 7 and m.get("ops") != "csp2-actions":
        # Version 7: a csp 2 program's record (the one-format migration's M3b), its stations per node.
        raise Unreadable('a version-7 bundle must say what its ops are ("ops": "csp2-actions")')
    if m.get("version") in (4, 5, 6) and m.get("ops") != "csp-actions":
        # Versions 4 to 6 are a CSP program's record: an op is one of the program's actions. A
        # bundle that does not say so cannot be read as one, or TF6 would be checked under the wrong rule.
        raise Unreadable(f'a version-{m.get("version")} bundle must say what its ops are ("ops": "csp-actions")')
    if m.get("version") in (5, 6, 7):
        # Version 5: every residency carries its L3 address; the banks make the bank checkable.
        b = m.get("l3_banks")
        if type(b) is not int or b < 1:
            raise Unreadable(f"a version-{m.get('version')} bundle must say its L3 banks (l3_banks), not {b!r}")
    if m.get("version") in (6, 7):
        n = m.get("l2_slots")
        if type(n) is not int or n < 0:
            raise Unreadable(f"a version-{m.get('version')} bundle must say its L2 slots (l2_slots), not {n!r}")
    rec = {"manifest": m}
    _named(m.get("stations"), "manifest stations")
    movers = m.get("movers", [])
    if not isinstance(movers, list) or not all(isinstance(x, dict) and isinstance(x.get("name"), str)
                                               for x in movers):
        raise Unreadable("manifest movers need a string name each")
    try:
        names = ("residency", "transit", "compute", "op_tiles") + \
                (("l2_residency", "chain") if m.get("version") in (6, 7) else ()) + \
                (("l1_residency",) if m.get("version") == 7 and "l1_residency" in (m.get("tables") or {}) else ())
        for name in names:
            t = m["tables"][name]
            blob = (d / t["file"]).read_bytes()
            rows = t["rows"]
            cols = {}
            declared = {c["name"]: c["dtype"] for c in t["columns"]}
            schema = dict(SCHEMA.get(name) or SCHEMA_V6.get(name) or SCHEMA_L1[name],
                          **(SCHEMA_V5.get(name, {}) if m.get("version") in (5, 6, 7) else {}))
            for col, dtype in schema.items():
                if declared.get(col) != dtype:
                    raise Unreadable(f"{name}.{col} is declared {declared.get(col)!r}, "
                                     f"the format says {dtype}")
            for col, dtype in OPTIONAL.get(name, {}).items():      # present only in newer records
                if col in declared and declared[col] != dtype:
                    raise Unreadable(f"{name}.{col} is declared {declared[col]!r}, the format says {dtype}")
            for c in t["columns"]:
                n = rows + 1 if (name == "op_tiles" and c["name"] == "offset") else rows
                if name == "op_tiles" and c["name"] in ("tile", "written"):
                    continue
                cols[c["name"]] = _column(blob, t, c["name"], n)
            if name == "op_tiles":
                nnz = cols["offset"][rows] if rows else 0
                cols["tile"] = _column(blob, t, "tile", nnz)
                cols["written"] = _column(blob, t, "written", nnz)
            rec[name] = cols
            rec[name + "_rows"] = rows
    except (OSError, KeyError) as e:
        raise Unreadable(f"{e}") from e
    # L-T2 (#286): the deployment's resources and the transaction table, both or neither, in a version-7 record.
    tables = m.get("tables") if isinstance(m.get("tables"), dict) else {}
    if ("resources" in m) != ("transaction" in tables) or (m.get("level") == "L-T2" and "transaction" not in tables):
        # A record that says L-T2 without them would skip TF15-TF17 and pass (CodeRabbit's local review of #286).
        raise Unreadable("an L-T2 record needs both its resources and its transaction table")
    if "transaction" in tables:
        if m.get("version") != 7:
            raise Unreadable("only a version-7 record carries L-T2's transactions")
        rs = m["resources"]
        if not isinstance(rs, list) or not all(
                isinstance(x, dict) and isinstance(x.get("name"), str) and isinstance(x.get("kind"), str)
                and type(x.get("ports")) is int and x["ports"] >= 1 for x in rs):
            raise Unreadable("manifest resources need a string name and kind and at least one port each")
        try:
            t = tables["transaction"]
            declared = {c["name"]: c["dtype"] for c in t["columns"]}
            for col, dtype in SCHEMA_LT2["transaction"].items():
                if declared.get(col) != dtype:
                    raise Unreadable(f"transaction.{col} is declared {declared.get(col)!r}, the format says {dtype}")
            blob = (d / t["file"]).read_bytes()
            rows = _count(t["rows"], "the transaction table's rows")
            rec["transaction"] = {c: _column(blob, t, c, rows) for c in SCHEMA_LT2["transaction"]}
            rec["transaction_rows"] = rows
        except (OSError, KeyError, TypeError) as e:
            raise Unreadable(f"transaction: {e!r}") from e
    lod_json = d / "lod.json"
    if lod_json.exists():
        # The pyramid is input too: a malformed lod.json is unreadable (exit 2), never a crash.
        try:
            lm = json.loads(lod_json.read_text())
            lblob = (d / lm["file"]).read_bytes()
            nrows = len(_named(lm["rows"], "lod rows"))
            levels = []
            if not isinstance(lm["levels"], list) or not lm["levels"]:
                raise Unreadable("lod has no levels")
            for lv in lm["levels"]:
                bins = _count(lv["bins"], "a pyramid level's bin count", positive=True)
                n = nrows * bins
                levels.append({
                    "k": lv["k"], "bins": bins,
                    "occ": _column(lblob, {"columns": [{"name": "occ", "dtype": "f64", "offset": lv["occ"]}]}, "occ", n),
                    "peak": _column(lblob, {"columns": [{"name": "peak", "dtype": "u32", "offset": lv["peak"]}]}, "peak", n),
                    "starts": _column(lblob, {"columns": [{"name": "starts", "dtype": "u32", "offset": lv["starts"]}]}, "starts", n),
                })
            rec["lod"] = {"rows": lm["rows"], "levels": levels}
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise Unreadable(f"lod: {e!r}") from e
    return rec


# ---------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.violations = []
        self.checked = []

    def fail(self, inv, msg, limit=20):
        if sum(1 for v in self.violations if v["invariant"] == inv) < limit:
            self.violations.append({"invariant": inv, "message": msg})

    def ran(self, inv):
        self.checked.append(inv)


def _overlaps(intervals):
    """Pairs (a, b) of overlapping half-open intervals, given (t0, t1, id) sorted by t0."""
    out = []
    end, owner = -1, None
    for t0, t1, ident in sorted(intervals):
        if t1 == t0:
            continue                        # occupies no time
        if t0 < end:
            out.append((owner, ident, t0))
        if t1 > end:
            end, owner = t1, ident
    return out


def _accumulate(iv, constant, makespan, width, bins):
    """One row's (occ, peak, starts) per bin -- a line-for-line port of accumulate() in
    src/program/tile_flow_lod.cpp, so the checker recomputes the pyramid instead of trusting it.
    Ends sort before starts at the same cycle, a zero-length interval occupies no time, and a
    zero-length run still reports its constant (foreign slots) as the peak."""
    occ, peak, starts = [0.0] * bins, [0] * bins, [0] * bins
    for a, _ in iv:
        starts[int(min(a // width, bins - 1))] += 1
    ev = sorted([(a, 1) for a, b in iv if b > a] + [(b, -1) for a, b in iv if b > a])

    def segment(a, b, level):
        if b <= a or level <= 0:
            return
        bi = int(a // width)
        while bi < bins and bi * width < b:
            lo, hi = max(a, bi * width), min(b, (bi + 1) * width)
            occ[bi] += level * (hi - lo)
            peak[bi] = max(peak[bi], level)
            bi += 1

    cur, prev, i = constant, 0, 0
    if makespan == 0:
        peak[0] = max(peak[0], constant)
    while i < len(ev):
        t = ev[i][0]
        segment(prev, min(t, makespan), cur)
        while i < len(ev) and ev[i][0] == t:
            cur += ev[i][1]
            i += 1
        prev = max(prev, min(t, makespan))
    segment(prev, makespan, cur)
    return occ, peak, starts


def check(rec):
    r = Report()
    m = rec["manifest"]
    st = m["stations"]
    tiles = m["tiles"]
    makespan = m["makespan"]
    foreign = m.get("foreign_slots", 0)
    tile_name = lambda i: f"{tiles[i][0]}[{tiles[i][1]},{tiles[i][2]}]"
    res, tr, co, ot = rec["residency"], rec["transit"], rec["compute"], rec["op_tiles"]
    nres, ntr, nco = rec["residency_rows"], rec["transit_rows"], rec["compute_rows"]

    # TF2 -------------------------------------------------------------------
    r.ran("TF2")
    for name, cols, n in (("residency", res, nres), ("transit", tr, ntr), ("compute", co, nco)):
        for i in range(n):
            t0, t1 = cols["t0"][i], cols["t1"][i]
            if not (0 <= t0 <= t1 <= makespan):
                r.fail("TF2", f"{name} {i}: [{t0}, {t1}) is not inside [0, {makespan}]")

    # TF1 -------------------------------------------------------------------
    r.ran("TF1")
    for s_index, s in enumerate(st):
        if s["kind"] != "l3":
            continue
        cap = s["capacity"]
        ev = []
        for i in range(nres):
            if res["station"][i] == s_index and res["t1"][i] > res["t0"][i]:
                ev.append((res["t0"][i], 1, i))
                ev.append((res["t1"][i], -1, i))
        ev.sort(key=lambda e: (e[0], e[1]))   # ends before starts at the same cycle
        cur = foreign
        if cap and cur > cap:
            r.fail("TF1", f"{s['name']}: {foreign} foreign slots alone exceed capacity {cap}")
        for t, delta, i in ev:
            cur += delta
            if cap and cur > cap:
                r.fail("TF1", f"{s['name']}: {cur} tiles resident at cycle {int(t)} "
                              f"(capacity {cap}); {tile_name(res['tile'][i])} took the slot over it")

    # TF3 -------------------------------------------------------------------
    r.ran("TF3")
    lanes = {}
    for i in range(ntr):
        lanes.setdefault((tr["mover"][i], tr["lane"][i]), []).append((tr["t0"][i], tr["t1"][i], i))
    for (mover, lane), ivs in lanes.items():
        for a, b, t in _overlaps(ivs):
            r.fail("TF3", f"{MOVER_NAMES[mover]} lane {lane}: transits {a} and {b} overlap at cycle {int(t)}")

    # TF4 -------------------------------------------------------------------
    r.ran("TF4")
    tiles_cf = {}
    for i in range(nco):
        tiles_cf.setdefault(co["station"][i], []).append((co["t0"][i], co["t1"][i], co["op"][i]))
    for s_index, ivs in tiles_cf.items():
        for a, b, t in _overlaps(ivs):
            r.fail("TF4", f"{st[s_index]['name']}: ops {a} and {b} compute at once at cycle {int(t)}")

    # TF5 / TF6 --------------------------------------------------------------
    # Version 7 (a csp 2 program on a mesh): a tile may be held on several nodes at once, each its own L3 station, so
    # TF5 and TF6 hold per station: one slot of a node's L3 at a time, and a move into or out of a node's L3 while
    # that node holds it.
    per_station = m.get("version") == 7
    by_tile = {}
    for i in range(nres):
        key = (res["tile"][i], res["station"][i]) if per_station else res["tile"][i]
        by_tile.setdefault(key, []).append((res["t0"][i], res["t1"][i], i))
    r.ran("TF5")
    for key, ivs in by_tile.items():
        tile = key[0] if per_station else key
        for a, b, t in _overlaps(ivs):
            r.fail("TF5", f"{tile_name(tile)} holds two L3 slots at cycle {int(t)} (residencies {a}, {b})")
    starts = {t: sorted(ivs) for t, ivs in by_tile.items()}
    keys = {t: [iv[0] for iv in ivs] for t, ivs in starts.items()}

    def held(tile, t0, t1, station=None):
        if per_station:
            tile = (tile, station)
        ivs = starts.get(tile)
        if not ivs:
            return False
        j = bisect_right(keys[tile], t0) - 1
        return j >= 0 and ivs[j][0] <= t0 and t1 <= ivs[j][1]

    r.ran("TF6")
    off, opt = ot["offset"], ot["tile"]
    def op_tiles(op):
        return opt[off[op]:off[op + 1]]
    if m.get("version") in (4, 5, 6, 7):
        # A CSP PROGRAM's record (versions 4 to 7): an op is one action, and L3 holds a tile only between
        # its program's credit and Release. An accumulator lives in the fabric with no L3 slot,
        # and a Feed reads L2 -- often after the L3 copy was released, which is the point of a
        # release. So the rule is the program's: every transit INTO or OUT OF L3 runs while its
        # tile holds an L3 slot. (A Release before its last L3 reader -- #279's class -- breaks it.)
        l3 = {i for i, s in enumerate(st) if s.get("kind") == "l3"}
        for i in range(ntr):
            if tr["src"][i] not in l3 and tr["dst"][i] not in l3:
                continue
            tile = tr["tile"][i]
            ends = [x for x in (tr["src"][i], tr["dst"][i]) if x in l3] if per_station else [None]
            # Version 7: a permuted feed carries the tile it lands, renamed, while its source L3 holds the tile it read:
            # at a source station, any tile the action reads, held there, is the source (CodeRabbit on #787).
            op = tr["op"][i]
            if per_station and op + 1 >= len(off):
                r.fail("TF6", f"transit {i} names action {op}, past the record's {len(off) - 1} actions")
                continue
            reads = [opt[j] for j in range(off[op], off[op + 1]) if not ot["written"][j]] if per_station else []
            # Only for a tile the action lands under a new name (its op writes it): an unrelated tile moved out of a
            # station that holds something else the action reads is still a violation (local review of M3b-2).
            lands = per_station and any(opt[j] == tile and ot["written"][j] for j in range(off[op], off[op + 1]))
            def through(x):
                if held(tile, tr["t0"][i], tr["t1"][i], x):
                    return True
                return (lands and x is not None and x == tr["src"][i] and
                        any(held(t, tr["t0"][i], tr["t1"][i], x) for t in reads))
            if not all(through(x) for x in ends):
                r.fail("TF6", f"action {tr['op'][i]} moves {tile_name(tile)} through L3 over "
                              f"[{int(tr['t0'][i])}, {int(tr['t1'][i])}) without it holding an L3 slot -- "
                              f"released before its last L3 reader finished")
        nco_v3 = 0
    else:
        nco_v3 = nco
    for i in range(nco_v3):
        op = co["op"][i]
        for tile in op_tiles(op):
            if not held(tile, co["t0"][i], co["t1"][i]):
                r.fail("TF6", f"op {op} computes over [{int(co['t0'][i])}, {int(co['t1'][i])}) but "
                              f"{tile_name(tile)} does not hold an L3 slot for all of it -- "
                              f"released before its last user finished")
    for i in range(ntr if m.get("version") == 3 else 0):
        op = tr["op"][i]
        for tile in op_tiles(op):
            if not held(tile, tr["t0"][i], tr["t1"][i]):
                r.fail("TF6", f"op {op} moves {tile_name(tile)} over [{int(tr['t0'][i])}, "
                              f"{int(tr['t1'][i])}) without it holding an L3 slot -- released "
                              f"before its last user finished")

    # TF7 -------------------------------------------------------------------
    r.ran("TF7")
    chains = {}
    links = {}
    for i in range(ntr):
        hop, src, dst = tr["hop"][i], tr["src"][i], tr["dst"][i]
        if hop >= len(HOP_KINDS) or src >= len(st) or dst >= len(st):
            r.fail("TF7", f"transit {i}: hop {hop} from station {src} to {dst} is out of range")
            continue
        if (st[src]["kind"], st[dst]["kind"]) != HOP_KINDS[hop]:
            r.fail("TF7", f"transit {i}: hop {hop} should move {HOP_KINDS[hop][0]} -> "
                          f"{HOP_KINDS[hop][1]}, not {st[src]['kind']} -> {st[dst]['kind']}")
        # Version 7: an op's tiles move through their own movers and streamers, so two tiles' hops may overlap (a
        # call streams its operands on two streamers at once, kpu_s1's machine; M3d-2a). One tile's never do.
        chains.setdefault((tr["op"][i], tr["tile"][i]) if per_station else tr["op"][i], []).append((tr["t0"][i], tr["t1"][i], hop))
        links.setdefault((tr["op"][i], tr["tile"][i]), []).append((tr["t0"][i], tr["t1"][i], src, dst))
    for key, hops in chains.items():
        op, of = (key[0], f" ({tile_name(key[1])})") if per_station else (key, "")
        hops.sort()
        for (a0, a1, ah), (b0, b1, bh) in zip(hops, hops[1:]):
            if b0 < a1:
                r.fail("TF7", f"op {op}{of}: hop {bh} starts at {int(b0)} before hop {ah} finishes at {int(a1)}")
    # Order, not just disjointness: DMA in, then a streamer, then a BlockMover can be disjoint
    # in time and still impossible. A tile's hops for one op must be a connected chain.
    for (op, tile), hops in links.items():
        hops.sort()
        for (_, _, _, a_dst), (b0, _, b_src, _) in zip(hops, hops[1:]):
            if b_src != a_dst:
                r.fail("TF7", f"op {op}: {tile_name(tile)} leaves {st[b_src]['name']} at "
                              f"{int(b0)}, but its previous hop delivered it to {st[a_dst]['name']}")

    # TF9 -------------------------------------------------------------------
    r.ran("TF9")
    DMA_IN, WRITEBACK, L3_TO_L3 = 0, 4, 7   # enum Hop: DmaDramToL3, BlockMoverL2ToL3, BlockMoverL3ToL3
    arrivals = {}
    for i in range(ntr):
        # Only a hop that really ends in L3 fills an L3 slot; TF7 reports the mislabelled ones.
        # Version 4 (a CSP program): a result reaches L3 by its Writeback (hop 4), not by being
        # computed there, so that hop fills a slot too.
        fills = (DMA_IN, L3_TO_L3, WRITEBACK) if m.get("version") in (4, 5, 6, 7) else (DMA_IN, L3_TO_L3)
        if tr["hop"][i] in fills and tr["dst"][i] < len(st) and \
                st[tr["dst"][i]]["kind"] == "l3":
            # Version 7: a fill lands in its node's L3 station, so it fills that station's residency only.
            key = (tr["tile"][i], tr["dst"][i]) if per_station else tr["tile"][i]
            arrivals.setdefault(key, []).append(tr["t0"][i])
    writes = {}
    wr = ot["written"]
    for i in range(nco):
        op = co["op"][i]
        for j in range(off[op], off[op + 1]):
            if wr[j]:
                writes.setdefault(opt[j], []).append(co["t0"][i])
    SEEDED = 1
    for i in range(nres):
        tile, t0, t1 = res["tile"][i], res["t0"][i], res["t1"][i]
        if res["flags"][i] & SEEDED:
            continue
        # Half-open, like the residency itself: an event at t1 belongs to whatever holds the
        # slot next. A zero-length residency is filled by an event at its one instant.
        inside = lambda ts: any(t0 <= t < t1 or t0 == t == t1 for t in ts)
        key = (tile, res["station"][i]) if per_station else tile
        # Version 7: a computed tile reaches a node's L3 only by a move into it (a drain's writeback, a hop), so only
        # an arrival at the residency's own station fills it; a compute on another node does not.
        if not (inside(arrivals.get(key, ())) or (not per_station and inside(writes.get(tile, ())))):
            r.fail("TF9", f"{tile_name(tile)} holds an L3 slot over [{int(t0)}, {int(t1)}) that "
                          f"nothing filled: no DMA delivers it and no op writes it -- its data "
                          f"was released earlier and the slot was re-taken by a reader")

    # TF12 ------------------------------------------------------------------
    if m.get("version") in (5, 6, 7):
        r.ran("TF12")
        banks = m["l3_banks"]
        by_slot = {}
        # Version 7: each node's L3 is a station of its own, in node order, and a residency's module is its node.
        l3_node = {s_i: k for k, s_i in enumerate(i for i, s in enumerate(st) if s.get("kind") == "l3")}
        for i in range(nres):
            s_i = res["station"][i]
            if s_i >= len(st) or st[s_i].get("kind") != "l3":
                continue
            slot, bank, cap = res["slot"][i], res["bank"][i], st[s_i].get("capacity", 0)
            module = l3_node.get(s_i, 0) if per_station else 0
            if res["l3_tile"][i] != module:
                r.fail("TF12", f"{tile_name(res['tile'][i])} is placed in L3 module {res['l3_tile'][i]} of station "
                               f"{st[s_i]['name']}, whose module is {module}" + ("" if per_station else
                               "; a version-5 record is the program's flat L3 (module 0)"))
                continue
            if cap and slot >= cap:
                r.fail("TF12", f"{tile_name(res['tile'][i])} is placed in slot {slot} of an L3 with {cap} slots")
                continue
            if bank != slot % banks:
                r.fail("TF12", f"{tile_name(res['tile'][i])} in slot {slot} says bank {bank}; slot {slot} is in "
                               f"bank {slot % banks} of {banks}")
            if res["t1"][i] > res["t0"][i]:                 # a zero-length residency occupies no time
                by_slot.setdefault((s_i, slot), []).append((res["t0"][i], res["t1"][i], i))
        for (s_i, slot), iv in by_slot.items():
            iv.sort()
            for (a0, a1, a), (b0, _b1, b) in zip(iv, iv[1:]):
                if b0 < a1:
                    r.fail("TF12", f"{st[s_i]['name']} slot {slot} holds {tile_name(res['tile'][a])} over "
                                   f"[{int(a0)}, {int(a1)}) and {tile_name(res['tile'][b])} from {int(b0)}: "
                                   f"two tiles in one slot")

    # TF13 ------------------------------------------------------------------
    if m.get("version") in (6, 7):
        r.ran("TF13")
        l2r, nl2 = rec["l2_residency"], rec["l2_residency_rows"]
        cap = m["l2_slots"]
        # Version 7: each compute tile's L2 is a station of its own, in node order, with its own slots.
        l2_caps = [s.get("capacity", 0) for s in st if s.get("kind") == "l2"] if per_station else []
        part = l2r.get("partial") or [0] * nl2          # #455; absent from older records, which had none
        merges = l2r.get("merges") or [0] * nl2
        copy = l2r.get("copy") or [0] * nl2             # #387: 1 an operand's copy, 2 a result; absent: none
        by_slot, ev = {}, []
        for i in range(nl2):
            who = f"{tile_name(l2r['tile'][i])}" if l2r["tile"][i] < len(tiles) else f"tile {l2r['tile'][i]}"
            t0, t1, slot = l2r["t0"][i], l2r["t1"][i], l2r["slot"][i]
            if per_station and l2r["cf"][i] >= len(l2_caps):
                # Version 7: every L2 hold names a compute tile whose L2 is a station of the record.
                r.fail("TF13", f"{who} is held in the L2 of compute tile {l2r['cf'][i]}, which the record has no "
                               f"station for ({len(l2_caps)} L2 stations)")
                continue
            slots = l2_caps[l2r["cf"][i]] if per_station else cap
            if slot >= slots:
                r.fail("TF13", f"{who} is staged in L2 slot {slot} of an L2 with {slots} slots")
                continue
            if not (0 <= t0 <= t1 <= makespan):
                r.fail("TF13", f"{who} holds L2 slot {slot} over [{t0}, {t1}), not inside [0, {makespan}]")
            if part[i]:
                if l2r["feeds"][i]:
                    r.fail("TF13", f"{who}'s partial in L2 slot {slot} is fed {l2r['feeds'][i]} times; a partial "
                                   f"is merged into, never fed")
                if merges[i] < 1:
                    r.fail("TF13", f"{who}'s partial in L2 slot {slot} is never merged into")
            elif copy[i] == 3 and per_station:
                pass   # version 7: a copy held to the end (`reads 0`), fed any number of times, none included
            elif copy[i] == 2:
                if l2r["feeds"][i]:
                    r.fail("TF13", f"{who}'s result in L2 slot {slot} is fed {l2r['feeds'][i]} times; a result "
                                   f"is drained into its slot and written back, never fed")
            elif copy[i] == 1:
                if l2r["feeds"][i] != 1:
                    r.fail("TF13", f"{who}'s copy in L2 slot {slot} is fed {l2r['feeds'][i]} times; an operand's "
                                   f"copy is fed once, by its call")
            elif l2r["feeds"][i] < 1:
                r.fail("TF13", f"{who} is staged in L2 slot {slot} and never fed")
            if t1 > t0:
                by_slot.setdefault((l2r["cf"][i], slot), []).append((t0, t1, i))
                ev += [(t0, 1, i, l2r["cf"][i]), (t1, -1, i, l2r["cf"][i])]
        for (cf, slot), iv in by_slot.items():
            iv.sort()
            for (a0, a1, a), (b0, _b1, b) in zip(iv, iv[1:]):
                if b0 < a1:
                    r.fail("TF13", f"L2 slot {slot} of compute tile {cf} holds {tile_name(l2r['tile'][a])} over "
                                   f"[{int(a0)}, {int(a1)}) and {tile_name(l2r['tile'][b])} from {int(b0)}: two "
                                   f"copies in one slot")
        ev.sort(key=lambda e: (e[0], e[1]))
        cur = {}
        for t, d, i, cf in ev:
            key = cf if per_station else 0
            cur[key] = cur.get(key, 0) + d
            limit = l2_caps[cf] if per_station and cf < len(l2_caps) else cap
            if cur[key] > limit:
                r.fail("TF13", f"{cur[key]} staged copies held at cycle {int(t)}, more than the {limit} L2 slots"
                               + (f" of compute tile {cf}" if per_station else " of the program"))

    # TF18 ------------------------------------------------------------------
    if "l1_residency" in rec:
        r.ran("TF18")
        l1r, n1 = rec["l1_residency"], rec["l1_residency_rows"]
        l1_st = [i for i, s in enumerate(st) if s.get("kind") == "l1"]
        by, named = {}, {}
        for i in range(n1):
            node, station, lane = l1r["node"][i], l1r["station"][i], l1r["lane"][i]
            where = f"L1 hold {i} ({l1_name(station, lane)} on node {node})"
            if station not in L1_STATIONS or (station > 2 and lane != 0):
                r.fail("TF18", f"{where}: station {station} lane {lane} is neither a lane nor a receiver")
                continue
            if node >= len(l1_st) or not st[l1_st[node]].get("modelled"):
                r.fail("TF18", f"{where}: node {node} has no modelled L1 station")
                continue
            if l1r["tile"][i] >= len(m.get("tiles", [])):
                r.fail("TF18", f"{where}: tile {l1r['tile'][i]} is not a tile of the record")
            t0, t1 = l1r["t0"][i], l1r["t1"][i]
            if not (0 <= t0 <= t1 <= makespan):
                r.fail("TF18", f"{where}: [{t0}, {t1}) is not inside [0, {makespan}]")
            if t1 > t0:   # an empty hold occupies no cycle, so it overlaps nothing
                by.setdefault((node, station, lane), []).append((t0, t1, i))
            named.setdefault(node, set()).add((station, lane))
        for (node, station, lane), ivs in by.items():
            ivs.sort()
            for (a0, a1, a), (b0, b1, b) in zip(ivs, ivs[1:]):
                if b0 < a1:
                    r.fail("TF18", f"{l1_name(station, lane)} on node {node} holds {a} and {b} at once, "
                                   f"from cycle {b0:g}: a station holds one vector or tile")
        for node, names in named.items():
            cap = st[l1_st[node]].get("capacity", 0)
            if cap < len(names):
                r.fail("TF18", f"node {node}'s L1 station names {cap} stations, and its holds use {len(names)}")

    # TF14 ------------------------------------------------------------------
    if m.get("version") in (6, 7):
        r.ran("TF14")
        ch, nch = rec["chain"], rec["chain_rows"]
        # #395: each chain's dataflow (1 os, 2 ws, 3 is), and a stationary one's PRELOAD and rows
        # streamed. Optional columns: absent, every chain is os.
        dfs = ch.get("dataflow") or [1] * nch
        pre = ch.get("preload") or [0] * nch
        strm = ch.get("streamed") or [0] * nch
        lanes_ch, all_ch = {}, {}
        for i in range(nch):
            s_i, rows, cols = ch["station"][i], ch["rows"][i], ch["cols"][i]
            if s_i >= len(st) or st[s_i].get("kind") != "cf":
                r.fail("TF14", f"chain {i} runs on station {s_i}, not a compute tile")
                continue
            if rows < 1 or cols < 1 or ch["calls"][i] < 1:
                r.fail("TF14", f"chain {i} has {rows}x{cols} PEs and {ch['calls'][i]} calls")
                continue
            in0, front, in1, last, out1 = (ch[k][i] for k in ("in0", "front", "in1", "last", "out1"))
            if dfs[i] not in (1, 2, 3):
                r.fail("TF14", f"chain {i}: dataflow {dfs[i]} is not os, ws or is")
                continue
            if dfs[i] != 1:
                # Weight- or input-stationary: PRELOAD R clocks (R >= the stationary tile's K rows),
                # S rows streamed, the last crossing the W columns and then the R rows, out south.
                R, S = pre[i], strm[i]
                if ch["calls"][i] != 1:
                    r.fail("TF14", f"chain {i} is stationary with {ch['calls'][i]} calls; each call is a chain of one")
                if R < rows or S < 1:
                    r.fail("TF14", f"chain {i}: a stationary chain with PRELOAD {R} for {rows} rows and {S} rows streamed")
                elif front != in0 + R or in1 != front + S or last != in1 + (cols - 1) or out1 != last + R:
                    r.fail("TF14", f"chain {i} ({'ws' if dfs[i] == 2 else 'is'}): in0 {int(in0)}, front {int(front)}, "
                                   f"in1 {int(in1)}, last {int(last)}, out1 {int(out1)} do not follow PRELOAD {R}, "
                                   f"{S} rows streamed and {cols} columns")
                if out1 > makespan:
                    r.fail("TF14", f"chain {i}: its results leave at {int(out1)}, after the run's {int(makespan)}")
                all_ch.setdefault(s_i, []).append((in0, in1, i))
                continue
            skew = (rows - 1) + (cols - 1)
            if front != in0 + skew or last != in1 + skew:
                r.fail("TF14", f"chain {i}: front {int(front)} and last {int(last)} are not in0 {int(in0)} and "
                               f"in1 {int(in1)} plus the skew {skew}")
            if not (in0 <= in1 and out1 >= last + rows and out1 <= makespan):
                r.fail("TF14", f"chain {i}: [in0 {int(in0)}, in1 {int(in1)}] and out1 {int(out1)} are out of order "
                               f"(out1 must be at least last + rows = {int(last + rows)}, within the run)")
            lanes_ch.setdefault(s_i, []).append((in0, in1, out1, rows, last, i))
            all_ch.setdefault(s_i, []).append((in0, in1, i))
        # One compute tile streams one chain's operands at a time, whatever its dataflow.
        for s_i, cs in all_ch.items():
            cs.sort()
            for (a0, a1, a), (b0, _b1, b) in zip(cs, cs[1:]):
                if b0 < a1:
                    r.fail("TF14", f"{st[s_i]['name']}: chains {a} and {b} stream operands at once from cycle {int(b0)}")
        # The top link is output-stationary's: only its chains are in this sequence.
        for s_i, cs in lanes_ch.items():
            cs.sort()
            # The top link (P5, exactly): a chain's results leave when its far PE's result has travelled
            # its rows north, or rows after the previous chain's results on this compute tile, whichever
            # is later -- out1 = max(last + rows, previous out1 + rows), and last + rows for the first.
            prev = None
            for (_0, _1, out1, rows, last, i) in cs:
                want = last + rows if prev is None else max(last + rows, prev + rows)
                if out1 != want:
                    r.fail("TF14", f"{st[s_i]['name']}: chain {i}'s results leave at {int(out1)}; the top link gives "
                                   f"{int(want)} (last {int(last)} + {rows} rows"
                                   + ("" if prev is None else f", or the previous chain's {int(prev)} + {rows}") + ")")
                prev = out1

    if "transaction" in rec:
        _check_lt2(rec, r, tile_name)

    # TF8 -------------------------------------------------------------------
    if "lod" in rec:
        r.ran("TF8")
        lod = rec["lod"]
        nrows = len(lod["rows"])
        levels = lod["levels"]
        # The rows say which raw events each one is compared against, so they are checked
        # first: a relabelled row (an l3 renamed to kind "dram", say) would otherwise be
        # compared against nothing and pass.
        want_rows = [(s["name"], s["kind"]) for s in st] + \
                    [("mover:" + mv["name"], "mover") for mv in m.get("movers", [])]
        # The k-th L2 station is compute tile k's L2 (version 7: one per node; before, compute tile 0's).
        l2_station_cf = {s_i: k for k, s_i in enumerate(i for i, s in enumerate(st) if s.get("kind") == "l2")}
        if m.get("version") in (5, 6, 7):
            # One row per L3 slot, after the stations and movers (tile_flow_lod.cpp).
            for s in st:
                if s.get("kind") == "l3":
                    want_rows += [(f"{s['name']}/slot[{k}]", "l3_slot") for k in range(s.get("capacity", 0))]
        if m.get("version") in (6, 7):
            # Then one row per L2 slot (version 7: each station's own), and two per compute tile: its chains in and out.
            for s in st:
                if s.get("kind") == "l2":
                    n_slots = s.get("capacity", 0) if m.get("version") == 7 else m["l2_slots"]
                    want_rows += [(f"{s['name']}/slot[{k}]", "l2_slot") for k in range(n_slots)]
            for s in st:
                if s.get("kind") == "cf":
                    want_rows += [(f"{s['name']}/in", "cf_in"), (f"{s['name']}/out", "cf_out")]
        # #962: then one row per L1 station a program names, by node, station and lane (tile_flow_lod.cpp).
        l1_station_of = [i for i, s in enumerate(st) if s.get("kind") == "l1"]   # node k's: the k-th
        if "l1_residency" in rec:
            l1r = rec["l1_residency"]
            named = sorted({(l1r["node"][i], l1r["station"][i], l1r["lane"][i]) for i in range(rec["l1_residency_rows"])})
            for node, station, lane in named:
                if node < len(l1_station_of):
                    want_rows.append((f"{st[l1_station_of[node]]['name']}/{l1_name(station, lane)}",
                                      "l1_lane" if station in (1, 2) else "l1_receiver"))
        got_rows = [(x["name"], x["kind"]) for x in lod["rows"]]
        if got_rows != want_rows:
            bad = next((i for i, (g, w) in enumerate(zip(got_rows, want_rows)) if g != w),
                       min(len(got_rows), len(want_rows)))
            r.fail("TF8", f"the pyramid's rows do not match the record's stations and movers: "
                          f"{len(got_rows)} rows for {len(want_rows)}, first difference at row "
                          f"{bad}")
            return r
        unknown = [mv["name"] for mv in m.get("movers", []) if mv["name"] not in MOVER_NAMES]
        if unknown:
            r.fail("TF8", f"mover pools {unknown} are not among {MOVER_NAMES}")
            return r
        for lo, hi in zip(levels, levels[1:]):
            if hi["bins"] != (lo["bins"] + 1) // 2 or hi["k"] != lo["k"] + 1:
                r.fail("TF8", f"level k={hi['k']} is not the parent of k={lo['k']}")
                continue
            for row in range(nrows):
                for b in range(hi["bins"]):
                    kids = [row * lo["bins"] + c for c in (2 * b, 2 * b + 1) if c < lo["bins"]]
                    p = row * hi["bins"] + b
                    if (hi["occ"][p] != sum(lo["occ"][c] for c in kids) or
                            hi["peak"][p] != max(lo["peak"][c] for c in kids) or
                            hi["starts"][p] != sum(lo["starts"][c] for c in kids)):
                        r.fail("TF8", f"{lod['rows'][row]['name']}: level k={hi['k']} bin {b} "
                                      f"is not the merge of its children")
        top = levels[-1]
        # The builder halves until one bin is left; a wider top would let every bin after the
        # first escape the raw-event comparison.
        if top["bins"] != 1:
            r.fail("TF8", f"the coarsest level has {top['bins']} bins, not 1")
            return r
        base = levels[0]
        width = 1 << base["k"]
        if base["bins"] != max(1, -(-makespan // width)):
            r.fail("TF8", f"the base level has {base['bins']} bins of {width} cycles for a "
                          f"{makespan}-cycle run")
            return r
        # An L1 hold outside the run (NaN included) is TF18's to report; the pyramid recompute leaves it out (#962).
        def l1_inside(i):
            return 0 <= rec["l1_residency"]["t0"][i] <= rec["l1_residency"]["t1"][i] <= makespan

        for row, info in enumerate(lod["rows"]):
            constant = 0
            if info["kind"] == "l3":
                iv = [(res["t0"][i], res["t1"][i]) for i in range(nres) if res["station"][i] == row]
                constant = foreign
            elif info["kind"] == "cf":
                iv = [(co["t0"][i], co["t1"][i]) for i in range(nco) if co["station"][i] == row]
            elif info["kind"] == "mover":
                pool = MOVER_NAMES.index(info["name"].split(":", 1)[1])
                iv = [(tr["t0"][i], tr["t1"][i]) for i in range(ntr) if tr["mover"][i] == pool]
            elif info["kind"] == "l2" and m.get("version") in (6, 7) and m["l2_slots"] > 0:
                l2r, cf = rec["l2_residency"], l2_station_cf.get(row, 0)
                iv = [(l2r["t0"][i], l2r["t1"][i]) for i in range(rec["l2_residency_rows"])
                      if not per_station or l2r["cf"][i] == cf]
            elif info["kind"] == "l2_slot":
                slot = int(info["name"][info["name"].rindex("[") + 1:-1])
                owner = info["name"][:info["name"].rindex("/slot[")]
                s_own = next((k for k, s in enumerate(st) if s["name"] == owner), -1)
                l2r, cf = rec["l2_residency"], l2_station_cf.get(s_own, 0)
                iv = [(l2r["t0"][i], l2r["t1"][i]) for i in range(rec["l2_residency_rows"])
                      if l2r["slot"][i] == slot and (not per_station or l2r["cf"][i] == cf)]
            elif info["kind"] in ("cf_in", "cf_out"):
                owner = info["name"][:info["name"].rindex("/")]
                s_own = next((k for k, s in enumerate(st) if s["name"] == owner), -1)
                ch, a, b = rec["chain"], *(("in0", "in1") if info["kind"] == "cf_in" else ("in1", "out1"))
                iv = [(ch[a][i], ch[b][i]) for i in range(rec["chain_rows"]) if ch["station"][i] == s_own]
            elif info["kind"] == "l1" and "l1_residency" in rec:   # #962: the node's stations' holds
                node = l1_station_of.index(row) if row in l1_station_of else -1
                l1r = rec["l1_residency"]
                iv = [(l1r["t0"][i], l1r["t1"][i]) for i in range(rec["l1_residency_rows"])
                      if l1r["node"][i] == node and l1_inside(i)]
            elif info["kind"] in ("l1_lane", "l1_receiver"):
                owner, _, sname = info["name"].rpartition("/")
                node = next((k for k, s_i in enumerate(l1_station_of) if st[s_i]["name"] == owner), -1)
                l1r = rec["l1_residency"]
                iv = [(l1r["t0"][i], l1r["t1"][i]) for i in range(rec["l1_residency_rows"])
                      if l1r["node"][i] == node and l1_name(l1r["station"][i], l1r["lane"][i]) == sname and l1_inside(i)]
            elif info["kind"] == "l3_slot":
                # "<station>/slot[k]": the residencies of THAT station placed in slot k.
                slot = int(info["name"][info["name"].rindex("[") + 1:-1])
                owner = info["name"][:info["name"].rindex("/slot[")]
                s_own = next((k for k, s in enumerate(st) if s["name"] == owner), -1)
                iv = [(res["t0"][i], res["t1"][i]) for i in range(nres)
                      if res["station"][i] == s_own and res["slot"][i] == slot]
            else:
                iv = []
            # Recomputed from the raw events at the base and at the top. With every merge
            # checked above, that pins every level: a value moved between sibling bins keeps
            # the merges and the total, and only the base comparison sees it.
            for name, lvl, w in (("base", base, width), ("coarsest", top, 1 << top["k"])):
                occ, peak, starts = _accumulate(iv, constant, makespan, w, lvl["bins"])
                at = row * lvl["bins"]
                for b in range(lvl["bins"]):
                    for metric, want in (("occ", occ[b]), ("peak", peak[b]), ("starts", starts[b])):
                        if lvl[metric][at + b] != want:
                            r.fail("TF8", f"{info['name']}: {name} bin {b} {metric} is "
                                          f"{lvl[metric][at + b]}, the raw events give {want}")
    return r


def _check_lt2(rec, r, tile_name):
    """TF15-TF17: L-T2's transactions (#286), against the resources and the legs of the same record."""
    m = rec["manifest"]
    rs, tx, n = m["resources"], rec["transaction"], rec["transaction_rows"]
    makespan, nops, ntiles = m["makespan"], rec["op_tiles_rows"], len(m["tiles"])
    who = lambda i: (f"transaction {i} ({rs[tx['resource'][i]]['name'] if tx['resource'][i] < len(rs) else '?'} "
                     f"{VERBS[tx['verb'][i]] if tx['verb'][i] < len(VERBS) else '?'})")

    # TF15 ------------------------------------------------------------------
    r.ran("TF15")
    good = []
    for i in range(n):
        res, verb, t0, t1 = tx["resource"][i], tx["verb"][i], tx["t0"][i], tx["t1"][i]
        if res >= len(rs):
            r.fail("TF15", f"transaction {i} names resource {res} of {len(rs)}")
            continue
        if verb >= len(VERBS) or (rs[res]["kind"] == "fabric") != (verb == 2):
            r.fail("TF15", f"{who(i)}: a {rs[res]['kind']} cannot do verb {verb}; the compute tile pushes and "
                           "nothing else, every other resource reads or writes")
        elif (rs[res]["kind"], VERBS[verb]) in (("l1lane", "read"), ("l1receiver", "write")):
            r.fail("TF15", f"{who(i)}: an L1 stream buffer is one-way (#962): a lane is only written, by the Streamer, "
                           f"and a receiver only read, by the Combiner; {rs[res]['name']} cannot {VERBS[verb]}")
        if not (0 <= t0 <= t1 <= makespan + TXN_SLACK):
            r.fail("TF15", f"{who(i)}: [{t0}, {t1}) is not inside [0, {makespan}]")
            continue
        if tx["op"][i] >= nops or tx["tile"][i] >= ntiles or tx["block"][i] >= tx["blocks"][i]:
            r.fail("TF15", f"{who(i)}: action {tx['op'][i]} of {nops}, tile {tx['tile'][i]} of {ntiles}, "
                           f"block {tx['block'][i]} of {tx['blocks'][i]}")
            continue
        if tx["leg"][i] >= len(LEG_NAMES):
            r.fail("TF15", f"{who(i)}: leg {tx['leg'][i]} is not one of {LEG_NAMES}")
            continue
        good.append(i)
    ev = {}
    for i in good:
        if tx["t1"][i] > tx["t0"][i]:      # a push the Streamer's rate governs takes no time and holds no port
            ev.setdefault(tx["resource"][i], []).extend(((tx["t0"][i], 1, i), (tx["t1"][i], -1, i)))
    for res, e in sorted(ev.items()):
        e.sort(key=lambda x: (x[0], x[1]))  # ends before starts at the same instant
        cur, ports = 0, rs[res]["ports"]
        for t, dlt, i in e:
            cur += dlt
            if cur > ports:
                r.fail("TF15", f"{rs[res]['name']}: {cur} transactions in flight at cycle {t:g} on its {ports} "
                               f"port{'s' if ports != 1 else ''} (transaction {i} starts)")
                break

    # TF16 ------------------------------------------------------------------
    r.ran("TF16")
    by_block, by_hop, hops_of, nblocks = {}, {}, {}, {}
    for i in good:
        p, b, h = tx["path"][i], tx["block"][i], tx["hop"][i]
        by_block.setdefault((p, b), []).append((h, i))
        by_hop.setdefault((p, h), []).append((b, i))
        if tx["leg"][i] != LEG_COMPUTE:     # a compute is one push, whatever its blocks
            hops_of.setdefault(p, {}).setdefault(h, []).append(b)
            nblocks.setdefault((p, h), set()).add(tx["blocks"][i])
    for (p, b), v in sorted(by_block.items()):
        v.sort()
        for (ha, a), (hb, c) in zip(v, v[1:]):
            if tx["t0"][c] < tx["t1"][a] - TXN_SLACK:
                r.fail("TF16", f"leg {p} block {b}: hop {hb} starts at {tx['t0'][c]:g}, before hop {ha} finishes at "
                               f"{tx['t1'][a]:g} ({who(c)})")
    for (p, h), v in sorted(by_hop.items()):
        v.sort()
        for (ba, a), (bb, c) in zip(v, v[1:]):
            if tx["t0"][c] < tx["t0"][a] - TXN_SLACK:
                r.fail("TF16", f"leg {p} hop {h}: block {bb} starts at {tx['t0'][c]:g}, before block {ba} at "
                               f"{tx['t0'][a]:g}")
    for p, hops in sorted(hops_of.items()):
        # A movement's blocks are its tile's, the same at every hop (CodeRabbit's local review of #286): hop 0 carrying
        # two and hop 1 one would leave block 1 with no successor, and every other check would pass.
        counts = set().union(*(nblocks[(p, h)] for h in hops))
        if len(counts) != 1:
            r.fail("TF16", f"leg {p}: its hops declare {sorted(counts)[:4]} blocks, not one count")
            continue
        want = sorted(hops)
        if want != list(range(len(want))):
            r.fail("TF16", f"leg {p}: hops {want} are not 0 to {len(want) - 1}")
            continue
        for h, bs in sorted(hops.items()):
            declared = nblocks[(p, h)]
            if len(declared) != 1:   # its rows disagree on how many blocks the leg has (CodeRabbit's local review of #286)
                r.fail("TF16", f"leg {p} hop {h}: its transactions declare {sorted(declared)[:4]} blocks, not one count")
                continue
            want = next(iter(declared))
            # Compared by count first, so a declared count far past the rows present costs nothing to refuse.
            if len(bs) != want or sorted(bs) != list(range(len(bs))):
                r.fail("TF16", f"leg {p} hop {h}: blocks {sorted(bs)[:8]} are not each of its {want} once")

    # TF17 ------------------------------------------------------------------
    r.ran("TF17")
    tr, co = rec["transit"], rec["compute"]
    # A transaction is matched against its own tile's transits of the leg's hop (an action streams several operands on
    # one hop, each over its own span: CodeRabbit on #286). A side operand's read, and a renamed move's tile (its
    # transit carries the tile it lands as), have no transit of their own tile there: those match any of the leg's.
    spans, tile_spans = {}, {}
    for i in range(rec["transit_rows"]):
        spans.setdefault((tr["op"][i], tr["hop"][i]), []).append((tr["t0"][i], tr["t1"][i]))
        tile_spans.setdefault((tr["op"][i], tr["hop"][i], tr["tile"][i]), []).append((tr["t0"][i], tr["t1"][i]))
    for i in range(rec["compute_rows"]):
        spans.setdefault((co["op"][i], "compute"), []).append((co["t0"][i], co["t1"][i]))
    for i in good:
        leg = tx["leg"][i]
        key = (tx["op"][i], "compute" if leg == LEG_COMPUTE else LEG_HOP.get(leg))
        t0, t1 = tx["t0"][i], tx["t1"][i]
        own = tile_spans.get(key + (tx["tile"][i],)) if leg != LEG_COMPUTE and not tx["side"][i] else None
        if not any(a - TXN_SLACK <= t0 and t1 <= b + TXN_SLACK for a, b in (own or spans.get(key, ()))):
            r.fail("TF17", f"{who(i)} of {tile_name(tx['tile'][i])}, action {tx['op'][i]}'s {LEG_NAMES[leg]} leg, over "
                           f"[{t0:g}, {t1:g}): no {'compute' if leg == LEG_COMPUTE else 'transit'} of that leg contains it")


def main():
    ap = argparse.ArgumentParser(description="Check a .tflow bundle against the tile-flow invariants.")
    ap.add_argument("bundle")
    ap.add_argument("--json", "-j", action="store_true", help="machine-readable output")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args()
    try:
        rec = load(args.bundle)
    except Unreadable as e:
        print(f"tflow_check: cannot read {args.bundle}: {e}", file=sys.stderr)
        sys.exit(2)
    rep = check(rec)
    ok = not rep.violations
    if args.json:
        print(json.dumps({"bundle": args.bundle, "passed": ok, "checked": rep.checked,
                          "violations": rep.violations}, indent=1))
    else:
        m = rec["manifest"]
        print(f"tflow_check: {args.bundle} ({m['level']}, {m['device_label']}, makespan {m['makespan']})")
        print(f"  checked {' '.join(rep.checked)}")
        for v in rep.violations:
            print(f"  {v['invariant']}  {v['message']}")
        print("  PASS" if ok else f"  FAIL: {len(rep.violations)} violation(s)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
