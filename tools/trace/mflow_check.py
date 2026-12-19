#!/usr/bin/env python3
"""
Memory-flow record checker (docs/plans/memory-side-debugger.md step 4; DRAM plan step 4).

Checks a .mflow bundle (written by `kpu-memsim --out`) against the invariants every run of the
memory side must satisfy, so a DRAM-timing, window or buffer bug becomes a failing check instead
of a reviewing problem.

Usage:
    python3 mflow_check.py <bundle.mflow> [--json] [--verbose] [--summary]

--summary also reports what the run did (it replaces kpu-trace-summary, which read the retired
Chrome DRAM trace): requests and bursts, commands by kind, page outcomes, bytes and throughput
against the record's ceiling, each bank's commands, and the bursts' latency.

Exit codes (the same contract as tflow_check.py and dflow_check.py):
    0  every invariant holds
    1  one or more invariants are violated -- parse them and fix the root cause
    2  the bundle could not be read -- there are no violations to parse

Invariants:
    TF10 one open row   per bank, in issue order: an ACT opens a closed bank; every RD/WR names
                        the open row; a PRE closes the open row; a REF finds the bank closed. A
                        RD/WR also names its burst's bank and row, and moves its direction.
    TF11 data bus       a channel's data bus never carries two bursts at once
    M1   window         an engine never has more than W bursts in flight (a record with no dma
                        station, an LPDDR5 pattern's, has bursts of no engine); one with a write window
                        too (version 4) never more than `window` reads nor `write_window` writes
    M2   store buffer   a store buffer never holds more than its capacity, nor stages more than
                        it holds
    M3   credit first   a request's lifetime is ordered: offered <= credit <= first burst <=
                        last burst <= retired. A load's first burst never precedes its L3 credit;
                        a store's never precedes its buffer slot
    M4   bursts         every burst completes exactly once: its times are ordered inside the run,
                        exactly one RD/WR serves it, and every request's bursts are exactly the
                        ones its bytes span, from its own engine (a Fill's: none)
    M6   round robin    with round_robin arbitration: while an engine has a burst posted and not
                        granted, no other engine of its controller is granted more than two turns
                        (2 x grant_quantum bursts) -- a fair arbiter serves every waiting engine
                        within one pass. (fixed arbitration is priority by design: not checked)
    M5   DRAM timing    against the DECLARED device's table (the manifest's dram_timing, the
                        table the controller ran, not a hard-coded LPDDR5-6400 table as the
                        retired Chrome-trace validator used): per bank tRCD, tRP, tRAS, tRC,
                        tRFCpb; per bank group tRRD_L, tCCD_L; per channel tRRD_S, tCCD_S,
                        tFAW; and the bus turnarounds: a RD waits tWTR_S after the data of the
                        channel's last WR ends, and tWTR_L after the data of its bank group's
                        last WR -- reads between them do not clear it -- and a WR after a RD
                        waits tRTW after the RD's data ends
    M7   waits          (version 4) one cause's waits on an engine never overlap; each is a
                        non-empty interval inside the run, of an engine with a dmawait station.
                        Different causes may hold at once
    M8   the run        (with the run's run.json, found beside the bundle or named by --run) the
                        record recomputes the run's own counts: bursts by direction, requests by
                        kind, wait cycles by cause, RD/WR/REF commands, page outcomes; and the
                        counters' completions of the DMA engine (requests) and the channel (bursts).
                        A machine run (#799) states each engine's counts under its record's artifact
                        key (result.mflow, result.mflow_dma<e>), and its counter rows are dma<e> and
                        dma<e>.lpddr5; a memory-subsystem run's were result.dma and result.dram, and
                        rows dma and lpddr5
    M9   ownership      every ACT, RD, WR and PRE serves a burst, on that burst's bank; an ACT opens
                        and a PRE closes its burst's row (INVARIANTS.md's INV-001, -002, -004)
    M10  order          a burst's ACTs issue before its CAS; its page is closed before its CAS only
                        for a refresh (the PRE is the bank's last command before a REF), and each
                        such close is the only reason for another ACT; at most one PRE follows its
                        CAS; a burst is a page hit exactly when no ACT serves it (INV-003). An
                        ACT/PRE pair that serves nothing is wasted: the starvation override's loop
                        (#576) was one
    M11  refresh        a REF serves no burst: it is maintenance, not a request (INV-006)

TF10, TF11 and M5 are checked on the controller's clock ticks (the k_* columns), not executor
cycles: an executor cycle is several ticks (dram_timing.ticks_per_cycle), so a constraint a tick
short would be invisible at cycle grain, and two back-to-back bursts can look overlapped.

Standard library only.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import argparse
import array
import json
import sys
from pathlib import Path

VERSION = 4
OLDEST = 3                                            # the oldest version this checker reads
LOAD, STORE, FILL = range(3)                          # enum RequestKind, in order
WAIT_REASONS = 6                                      # enum WaitReason has 6 values
NONE = 0xFFFFFFFF
DTYPES = {"u8": ("B", 1), "u32": ("I", 4), "u64": ("Q", 8), "f64": ("d", 8)}
ACT, RD, WR, PRE, REF = range(5)                      # enum CommandKind, in order
CMD = ["ACT", "RD", "WR", "PRE", "REF"]
EMPTY_OUTCOMES = 4                                    # enum Outcome has 4 values

# The column schema, as write_mflow() declares it.
SCHEMA = {
    "bursts": {"engine": "u32", "request": "u32", "row": "u32", "col": "u32", "mc": "u8",
               "channel": "u8", "rank": "u8", "bank_group": "u8", "bank": "u8", "is_load": "u8",
               "outcome": "u8", "t_posted": "f64", "t_submit": "f64", "t_cmd": "f64", "t_data0": "f64",
               "t_data1": "f64", "t_done": "f64"},
    "commands": {"row": "u32", "burst": "u32", "mc": "u8", "channel": "u8", "bank_group": "u8",
                 "bank": "u8", "kind": "u8", "t_issue": "f64", "t_end": "f64", "t_data0": "f64",
                 "t_data1": "f64", "k_issue": "u64", "k_end": "u64", "k_data0": "u64",
                 "k_data1": "u64"},
    "requests": {"address": "u64", "engine": "u32", "port": "u32", "bytes": "u32",
                 "is_load": "u8", "t_offered": "f64", "t_credit": "f64", "t_first": "f64",
                 "t_last": "f64", "t_retired": "f64"},
    "buffers": {"engine": "u32", "held": "u32", "staged": "u32", "t": "f64"},
    "ports": {"port": "u32", "engine": "u32", "request": "u32", "kind": "u8", "t": "f64"},
}
# Version 4's additions: a request's kind, program action and L3 slot; the waits table.
SCHEMA_V4 = {
    "requests": {"kind": "u8", "ticket": "u32", "slot": "u32"},
    "waits": {"engine": "u32", "reason": "u8", "t_from": "f64", "t_to": "f64"},
}
TIMING = ["tRCD", "tRP", "tRAS", "tRC", "tRFCpb", "tRRD_L", "tRRD_S", "tCCD_L", "tCCD_S", "tFAW",
          "tWTR_L", "tWTR_S", "tRTW"]
# The wait causes and page outcomes, by their names in run.json (memory_flow_record.cpp's to_string).
WAIT_NAMES = ["slot_credit", "l3_credit", "request_credit", "window", "store_buffer", "order"]
HIT, EMPTY, CONFLICT = 1, 2, 3


class Unreadable(Exception):
    """The bundle cannot be read (exit 2)."""


def _count(v, what):
    """A count or offset from a JSON file: an int, and not a bool (which Python treats as one)."""
    if type(v) is not int or v < 0:
        raise Unreadable(f"{what} is {v!r}, not a non-negative integer")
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
        if off > len(blob) or rows > (len(blob) - off) // size:
            raise Unreadable(f"column {name} runs past the end of its file")
        a = array.array(code)
        a.frombytes(blob[off:off + rows * size])
        if sys.byteorder != "little":
            a.byteswap()
        return a
    raise Unreadable(f"no column {name}")


def load(path):
    d = Path(path)
    try:
        m = json.loads((d / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        raise Unreadable(f"manifest.json: {e}") from e
    if not isinstance(m, dict) or m.get("format") != "kpu-mflow":
        raise Unreadable("not a kpu-mflow bundle")
    if m.get("version") in (1, 2):
        # Version 1 has executor cycles only, too coarse to check DRAM timing against; version 2
        # has no posted cycle, so the arbiter's fairness cannot be checked.
        raise Unreadable(f"a version-{m.get('version')} bundle lacks "
                         f"{'controller-clock columns' if m.get('version') == 1 else 'bursts.t_posted'}; "
                         "re-record it with this build's kpu-memsim")
    if m.get("version") not in range(OLDEST, VERSION + 1):
        raise Unreadable(f"version {m.get('version')!r} is not one this checker reads ({OLDEST} to {VERSION})")
    v4 = m["version"] >= 4
    rec = {"manifest": m}
    try:
        _count(m["makespan"], "makespan")
        st = m["stations"]
        if not isinstance(st, list) or not all(isinstance(s, dict) and isinstance(s.get("name"), str)
                                               and isinstance(s.get("kind"), str) for s in st):
            raise Unreadable("manifest stations need a string name and kind each")
        for s in st:
            _count(s.get("capacity"), f"the capacity of {s['name']}")
            if s["kind"] in ("dma", "dmabuf", "dmawait"):
                # check() keys these by the index in their name (dev/dma[3]): a name it cannot
                # parse is unreadable input, not a crash that would exit 1 as a "violation".
                _station_index(s["name"])
        if "burst_bytes" in m:
            _count(m["burst_bytes"], "burst_bytes")
        if m.get("arbitration") not in ("round_robin", "fixed"):
            raise Unreadable(f"arbitration is {m.get('arbitration')!r}, not round_robin or fixed")
        if _count(m.get("grant_quantum"), "grant_quantum") == 0:
            raise Unreadable("grant_quantum is 0")
        dt = m["dram_timing"]
        params = dt["params"]
        for p in TIMING:
            _count(params.get(p), f"dram_timing.params.{p}")
        if not isinstance(dt["ticks_per_cycle"], (int, float)) or dt["ticks_per_cycle"] <= 0:
            raise Unreadable("dram_timing.ticks_per_cycle is not a positive number")
        if v4:
            if not isinstance(m.get("source"), str):
                raise Unreadable("a version-4 manifest names its source")
            _count(m.get("write_window"), "write_window")
        _count(m.get("window"), "window")   # M1 reads it against the reads of an engine with two windows
        schemas = {n: dict(c) for n, c in SCHEMA.items()}
        if v4:
            for n, c in SCHEMA_V4.items():
                schemas.setdefault(n, {}).update(c)
        for name, schema in schemas.items():
            t = m["tables"][name]
            rows = _count(t["rows"], f"the row count of {name}")
            declared = {c["name"]: c["dtype"] for c in t["columns"]}
            for col, dtype in schema.items():
                if declared.get(col) != dtype:
                    raise Unreadable(f"{name}.{col} is declared {declared.get(col)!r}, "
                                     f"the format says {dtype}")
            blob = (d / t["file"]).read_bytes()
            rec[name] = {col: _column(blob, t, col, rows) for col in schema}
            rec[name + "_rows"] = rows
    except (OSError, KeyError, TypeError, AttributeError) as e:
        raise Unreadable(f"{e!r}") from e
    # Every index the checks follow is checked once, here: a bad one is unreadable, not a crash.
    C, B = rec["commands"], rec["bursts"]
    for i in range(rec["commands_rows"]):
        if C["kind"][i] > REF:
            raise Unreadable(f"command {i} has kind {C['kind'][i]}")
        if C["burst"][i] != NONE and C["burst"][i] >= rec["bursts_rows"]:
            raise Unreadable(f"command {i} names burst {C['burst'][i]}, past the bursts table")
    Q = rec["requests"]
    nq = rec["requests_rows"]
    if not v4:
        # Version 3 states no kind: a request is a load or a store, by its direction.
        Q["kind"] = [LOAD if Q["is_load"][q] else STORE for q in range(nq)]
        rec["waits"], rec["waits_rows"] = {"engine": [], "reason": [], "t_from": [], "t_to": []}, 0
    for q in range(nq):
        if Q["kind"][q] > FILL:
            raise Unreadable(f"request {q} has kind {Q['kind'][q]}")
        if (Q["kind"][q] == STORE) == bool(Q["is_load"][q]):
            raise Unreadable(f"request {q} is of kind {Q['kind'][q]} but is_load {Q['is_load'][q]}")
    W = rec["waits"]
    for i in range(rec["waits_rows"]):
        if W["reason"][i] >= WAIT_REASONS:
            raise Unreadable(f"wait {i} has reason {W['reason'][i]}")
    for i in range(rec["bursts_rows"]):
        if B["request"][i] != NONE and B["request"][i] >= rec["requests_rows"]:
            raise Unreadable(f"burst {i} names request {B['request'][i]}, past the requests table")
        if B["outcome"][i] >= EMPTY_OUTCOMES:
            raise Unreadable(f"burst {i} has outcome {B['outcome'][i]}")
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


def _peak_over(intervals, cap):
    """The first (t, level) at which half-open intervals exceed `cap`; ends before starts."""
    ev = sorted([(a, 1) for a, b in intervals if b > a] + [(b, -1) for a, b in intervals if b > a])
    cur = 0
    for t, d in ev:
        cur += d
        if cur > cap:
            return t, cur
    return None


def _station_index(name):
    """The instance index of a station named like dev/dma[3]; Unreadable if it has none."""
    lo, hi = name.rfind("["), name.rfind("]")
    key = name[lo + 1:hi] if 0 <= lo < hi else ""
    if not key.isdigit():
        raise Unreadable(f"station {name!r} has no [index]")
    return int(key)


def _index(stations, kind):
    """{instance index: capacity} of a station kind named like dev/dma[3]."""
    return {_station_index(s["name"]): s["capacity"] for s in stations if s["kind"] == kind}


def _int(v):
    """A count from a JSON file: an int, and not a bool."""
    return type(v) is int


def _artifact_key(arts, bundle):
    """The artifact key that names this bundle (a memory-flow record's: mflow, mflow_dma<e>), or None."""
    name = Path(bundle).resolve().name
    for k, v in arts.items():
        if isinstance(k, str) and (k == "mflow" or k.startswith("mflow_")) and v == name:
            return k
    return None


def load_run(path, bundle=None, key=None):
    """The run's run.json (kpu-run --run-dir), and its counters if it names them; Unreadable if not
    a kpu-run manifest, or if anything M8 reads is not of the type it expects. None for a run that
    has no result (still running, or an error), or no counts for this bundle.

    A machine run (#799) states each DMA engine's counts under its record's artifact key, with the
    engine's number: the bundle's key is found in the artifacts by its name. A memory-subsystem run's
    are result.dma and result.dram, for its one engine."""
    p = Path(path)
    try:
        run = json.loads(p.read_text())
    except (OSError, ValueError) as e:
        raise Unreadable(f"{p}: {e}") from e
    if not isinstance(run, dict) or run.get("format") != "kpu-run":
        raise Unreadable(f"{p} is not a kpu-run manifest")
    arts = run.get("artifacts", {})
    if not isinstance(arts, dict):
        raise Unreadable(f"{p}: artifacts is not an object")
    # A key given (--artifact) names one of the run's memory-flow records: a mistyped one would find no counts, skip
    # M8 and pass (CodeRabbit on #934).
    if key is not None and not (isinstance(key, str) and (key == "mflow" or key.startswith("mflow_")) and key in arts):
        known = sorted(k for k in arts if isinstance(k, str) and (k == "mflow" or k.startswith("mflow_")))
        raise Unreadable(f"{p}: --artifact {key!r} is not one of the run's memory-flow records "
                         f"({', '.join(known) or 'none'})")
    res = run.get("result")
    if res is None:
        return None   # no result: still running, or an error
    if not isinstance(res, dict):
        raise Unreadable(f"{p}: result is not an object")
    engine = None
    if key is None and bundle is not None:
        key = _artifact_key(arts, bundle)
    if key is not None and key in res:
        sec = res[key]
        if not isinstance(sec, dict) or not isinstance(sec.get("dma"), dict) or not isinstance(sec.get("dram"), dict):
            raise Unreadable(f"{p}: result.{key} is not an object of dma and dram counts")
        engine = sec.get("engine")
        if not _int(engine) or engine < 0:
            raise Unreadable(f"{p}: result.{key}.engine is {engine!r}, not an engine's number")
    elif "dma" in res or "dram" in res:   # a memory-subsystem run's one engine
        if not isinstance(res.get("dma"), dict) or not isinstance(res.get("dram"), dict):
            raise Unreadable(f"{p}: result.dma and result.dram are not both objects of counts")
        sec = res
    else:
        return None
    dma, dram = sec["dma"], sec["dram"]
    waits = dma.get("waits", {})
    # Every count M8 compares is an integer (absent: compared as missing, and so a mismatch).
    if not isinstance(waits, dict) or not all(_int(v) for v in waits.values()):
        raise Unreadable(f"{p}: result.dma.waits is not an object of counts")
    for section, d, keys in (("dma", dma, ("loads", "stores", "fills", "read_bursts", "write_bursts")),
                             ("dram", dram, ("reads", "writes", "page_hits", "page_empty",
                                             "page_conflicts", "refreshes"))):
        for k in keys:
            if k in d and not _int(d[k]):
                raise Unreadable(f"{p}: result.{section}.{k} is {d[k]!r}, not a count")
    counters = None
    name = arts.get("counters")
    if isinstance(name, str) and (p.parent / name).is_file():
        try:
            counters = json.loads((p.parent / name).read_text())
        except (OSError, ValueError) as e:
            raise Unreadable(f"{p.parent / name}: {e}") from e
        # The shape M8 reads: an object whose rows, if any, are objects with a string name and, where
        # present, an integer count of completions.
        rows = counters.get("rows", []) if isinstance(counters, dict) else None
        if not isinstance(rows, list) or not all(
                isinstance(x, dict) and isinstance(x.get("name"), str) and ("C" not in x or _int(x["C"]))
                for x in rows):
            raise Unreadable(f"{p.parent / name} is not a counters object with a list of named rows")
    rows = ("dma", "lpddr5") if engine is None else (f"dma{engine}", f"dma{engine}.lpddr5")
    return {"path": str(p), "result": sec, "counters": counters, "rows": rows}


def find_run(bundle):
    """The run.json of the run directory the bundle is in, when it names this bundle."""
    d = Path(bundle).resolve()
    p = d.parent / "run.json"
    if not p.is_file():
        return None
    try:
        run = json.loads(p.read_text())
    except (OSError, ValueError):
        return p   # load_run says why
    if not isinstance(run, dict):
        return p
    arts = run.get("artifacts")
    if not isinstance(arts, dict):
        return p if "artifacts" in run else None   # load_run refuses a malformed one
    return p if _artifact_key(arts, d) is not None else None


def check(rec, run=None):
    r = Report()
    m = rec["manifest"]
    makespan = m["makespan"]
    T = m["dram_timing"]["params"]
    C, B, Q, F = rec["commands"], rec["bursts"], rec["requests"], rec["buffers"]
    nc, nb, nq, nf = rec["commands_rows"], rec["bursts_rows"], rec["requests_rows"], rec["buffers_rows"]
    bb = m.get("burst_bytes", 0)

    def where(i):
        return (f"mc[{C['mc'][i]}]/ch[{C['channel'][i]}]/bg[{C['bank_group'][i]}]/ba[{C['bank'][i]}]")

    def cmd(i):
        return f"{CMD[C['kind'][i]]} #{i} (tick {C['k_issue'][i]}, cycle {int(C['t_issue'][i])})"

    # Commands grouped by bank, bank group and channel, in issue order. Ticks are per controller;
    # the record keeps a controller's commands in issue order, which breaks ties within a tick.
    banks, groups, channels = {}, {}, {}
    for i in range(nc):
        mc, ch, bg, ba = C["mc"][i], C["channel"][i], C["bank_group"][i], C["bank"][i]
        banks.setdefault((mc, ch, bg, ba), []).append(i)
        groups.setdefault((mc, ch, bg), []).append(i)
        channels.setdefault((mc, ch), []).append(i)
    for d in (banks, groups, channels):
        for v in d.values():
            v.sort(key=lambda i: (C["k_issue"][i], i))

    # TF10 ------------------------------------------------------------------
    r.ran("TF10")
    for key, cmds in banks.items():
        open_row = None
        for i in cmds:
            k, row = C["kind"][i], C["row"][i]
            if k == ACT:
                if open_row is not None:
                    r.fail("TF10", f"{where(i)}: {cmd(i)} opens row {row} while row {open_row} is open")
                open_row = row
            elif k in (RD, WR):
                if open_row is None:
                    r.fail("TF10", f"{where(i)}: {cmd(i)} of row {row} with no row open")
                elif row != open_row:
                    r.fail("TF10", f"{where(i)}: {cmd(i)} names row {row}, but row {open_row} is open")
            elif k == PRE:
                if open_row is not None and row != open_row:
                    r.fail("TF10", f"{where(i)}: {cmd(i)} closes row {row}, but row {open_row} is open")
                open_row = None
            elif k == REF:
                if open_row is not None:
                    r.fail("TF10", f"{where(i)}: {cmd(i)} refreshes with row {open_row} open")
    for i in range(nc):
        if C["kind"][i] not in (RD, WR):
            continue
        b = C["burst"][i]
        if b == NONE:
            r.fail("TF10", f"{where(i)}: {cmd(i)} serves no burst")
            continue
        same = all(B[f][b] == C[f][i] for f in ("mc", "channel", "bank_group", "bank", "row"))
        if not same:
            r.fail("TF10", f"{where(i)}: {cmd(i)} serves burst {b} at mc[{B['mc'][b]}]/ch[{B['channel'][b]}]"
                           f"/bg[{B['bank_group'][b]}]/ba[{B['bank'][b]}] row {B['row'][b]}")
        if (C["kind"][i] == RD) != bool(B["is_load"][b]):
            r.fail("TF10", f"{where(i)}: {cmd(i)} serves burst {b}, a "
                           f"{'load' if B['is_load'][b] else 'store'}")

    # TF11 ------------------------------------------------------------------
    r.ran("TF11")
    for (mc, ch), cmds in channels.items():
        cas = sorted((C["k_data0"][i], C["k_data1"][i], i) for i in cmds if C["kind"][i] in (RD, WR))
        end, owner = -1, None
        for a, b, i in cas:
            if b < a:
                r.fail("TF11", f"mc[{mc}]/ch[{ch}]: {cmd(i)} has its data window end before it starts")
                continue
            if b == a:
                continue
            if a < end:
                r.fail("TF11", f"mc[{mc}]/ch[{ch}]: {cmd(i)} drives the data bus at tick {a} while "
                               f"{cmd(owner)} holds it until tick {end}")
            if b > end:
                end, owner = b, i

    # M1 --------------------------------------------------------------------
    r.ran("M1")
    window = _index(m["stations"], "dma")
    flights = {}
    for i in range(nb):
        flights.setdefault(B["engine"][i], []).append((B["t_submit"][i], B["t_done"][i]))
    for e, iv in flights.items():
        # A record with no DMA engine at all (an LPDDR5 pattern drives the controller directly)
        # has bursts of no engine, and no window to hold them to.
        if e == NONE and not window:
            continue
        if e not in window:
            r.fail("M1", f"bursts name engine {e}, which has no dma station")
            continue
        over = _peak_over(iv, window[e])
        if over:
            r.fail("M1", f"dma[{e}]: {over[1]} bursts in flight at cycle {int(over[0])}, over its "
                         f"window of {window[e]}")
    # An engine with a write window as well (version 4): its reads within `window`, its writes
    # within `write_window`, each on its own (the station's capacity is the two together).
    ww = m.get("write_window", 0)
    if ww:
        for load, cap, what in ((True, m["window"], "reads"), (False, ww, "writes")):
            by = {}
            for i in range(nb):
                if bool(B["is_load"][i]) == load:
                    by.setdefault(B["engine"][i], []).append((B["t_submit"][i], B["t_done"][i]))
            for e, iv in by.items():
                if e == NONE and not window:
                    continue
                over = _peak_over(iv, cap)
                if over:
                    r.fail("M1", f"dma[{e}]: {over[1]} {what} in flight at cycle {int(over[0])}, over its "
                                 f"{'write ' if not load else ''}window of {cap}")

    # M2 --------------------------------------------------------------------
    r.ran("M2")
    depth = _index(m["stations"], "dmabuf")
    for i in range(nf):
        e, held, staged, t = F["engine"][i], F["held"][i], F["staged"][i], int(F["t"][i])
        if e not in depth:
            r.fail("M2", f"buffer sample {i} names engine {e}, which has no dmabuf station")
        elif held > depth[e]:
            r.fail("M2", f"dmabuf[{e}]: {held} slots held at cycle {t}, over its {depth[e]}")
        if staged > held:
            r.fail("M2", f"dmabuf[{e}]: {staged} stores staged at cycle {t} but only {held} held")

    # M3 --------------------------------------------------------------------
    r.ran("M3")
    for q in range(nq):
        pts = [("offered", Q["t_offered"][q]), ("credit", Q["t_credit"][q]), ("first burst", Q["t_first"][q]),
               ("last burst", Q["t_last"][q]), ("retired", Q["t_retired"][q])]
        for (an, a), (bn, b) in zip(pts, pts[1:]):
            if b < a:
                kind = "load" if Q["is_load"][q] else "store"
                r.fail("M3", f"request {q} ({kind}, engine {Q['engine'][q]}): {bn} at cycle {int(b)} "
                             f"precedes its {an} at cycle {int(a)}")
        if Q["t_retired"][q] > makespan:
            r.fail("M3", f"request {q} retires at cycle {int(Q['t_retired'][q])}, after the run ends at {makespan}")

    # M4 --------------------------------------------------------------------
    r.ran("M4")
    served = [0] * nb
    for i in range(nc):
        if C["kind"][i] in (RD, WR) and C["burst"][i] != NONE:
            served[C["burst"][i]] += 1
    of_request = [0] * nq
    for b in range(nb):
        ts = [B["t_posted"][b], B["t_submit"][b], B["t_cmd"][b], B["t_data0"][b], B["t_data1"][b],
              B["t_done"][b]]
        if any(y < x for x, y in zip(ts, ts[1:])) or ts[-1] > makespan:
            r.fail("M4", f"burst {b}: posted {ts[0]:.0f}, granted {ts[1]:.0f}, first command {ts[2]:.0f}, "
                         f"data {ts[3]:.0f}..{ts[4]:.0f}, done {ts[5]:.0f} are not ordered inside the run")
        if served[b] != 1:
            r.fail("M4", f"burst {b}: served by {served[b]} RD/WR commands, not exactly one")
        q = B["request"][b]
        if q == NONE:
            r.fail("M4", f"burst {b} belongs to no request")
            continue
        of_request[q] += 1
        if B["engine"][b] != Q["engine"][q] or B["is_load"][b] != Q["is_load"][q]:
            r.fail("M4", f"burst {b} (engine {B['engine'][b]}) is not its request {q}'s "
                         f"(engine {Q['engine'][q]}, {'load' if Q['is_load'][q] else 'store'})")
    if bb > 0:
        for q in range(nq):
            a, n = Q["address"][q], Q["bytes"][q]
            # A Fill puts the program's bytes in L3 with no DRAM traffic: it has no bursts.
            want = 0 if Q["kind"][q] == FILL else (-(-(a + n) // bb) - a // bb if n else 0)
            if of_request[q] != want:
                r.fail("M4", f"request {q}: {of_request[q]} bursts, but its {n} bytes at {a:#x} span {want}")
    else:
        r.fail("M4", "the manifest declares no burst_bytes; request spans cannot be checked")

    # M6 --------------------------------------------------------------------
    # Bursts are recorded in grant order, per controller. The arbiter may grant an engine's
    # posted bursts out of post order (it balances channels), so an engine is waiting at grant k
    # when any of its bursts not yet granted was posted before k's cycle: the earliest post among
    # its later grants (a suffix minimum). The controller ticks before the engines, so a burst
    # posted in cycle t is first eligible in cycle t+1.
    r.ran("M6")
    if m["arbitration"] == "round_robin":
        limit = 2 * m["grant_quantum"]
        by_mc = {}
        for b in range(nb):
            by_mc.setdefault(B["mc"][b], []).append(b)
        for mc, grants in by_mc.items():
            mine = {}
            for b in grants:
                mine.setdefault(B["engine"][b], []).append(b)
            # earliest[e][i]: the earliest post among e's grants i, i+1, ... (inf past the end)
            earliest = {}
            for e, lst in mine.items():
                suf = [float("inf")] * (len(lst) + 1)
                for i in range(len(lst) - 1, -1, -1):
                    suf[i] = min(suf[i + 1], B["t_posted"][lst[i]])
                earliest[e] = suf
            nxt = {e: 0 for e in mine}                  # how many of e's bursts are granted
            served = {e: {} for e in mine}              # waiting engine -> {other engine: grants}
            for b in grants:
                e, t = B["engine"][b], B["t_submit"][b]
                for j in mine:
                    if j == e:
                        continue
                    waiting_since = earliest[j][nxt[j]]
                    if waiting_since < t:                        # j is waiting at this grant
                        n = served[j][e] = served[j].get(e, 0) + 1
                        if n == limit + 1:
                            r.fail("M6", f"mc[{mc}]: engine {e} was granted {n} bursts (cycle {int(t)}) "
                                         f"while engine {j} waited with a burst posted at cycle "
                                         f"{int(waiting_since)} -- more than two turns of "
                                         f"{m['grant_quantum']}")
                    else:
                        served[j].clear()
                nxt[e] += 1
                served[e].clear()

    # M5 --------------------------------------------------------------------
    r.ran("M5")

    def gap(inv_param, a, b, what):
        need = T[inv_param]
        d = C["k_issue"][b] - C["k_issue"][a]
        if d < need:
            r.fail("M5", f"{what}: {inv_param} = {need} ticks, but {cmd(b)} follows {cmd(a)} by {d}")

    for key, cmds in banks.items():
        last_act = last_pre = last_ref = None
        for i in cmds:
            k = C["kind"][i]
            if k == ACT:
                if last_pre is not None:
                    gap("tRP", last_pre, i, where(i))
                if last_act is not None:
                    gap("tRC", last_act, i, where(i))
                if last_ref is not None:
                    gap("tRFCpb", last_ref, i, where(i))
                last_act = i
            elif k in (RD, WR) and last_act is not None:
                gap("tRCD", last_act, i, where(i))
            elif k == PRE:
                if last_act is not None:
                    gap("tRAS", last_act, i, where(i))
                last_pre = i
            elif k == REF:
                last_ref = i
    for (mc, ch, bg), cmds in groups.items():
        what = f"mc[{mc}]/ch[{ch}]/bg[{bg}]"
        acts = [i for i in cmds if C["kind"][i] == ACT]
        cas = [i for i in cmds if C["kind"][i] in (RD, WR)]
        for a, b in zip(acts, acts[1:]):
            gap("tRRD_L", a, b, what)
        for a, b in zip(cas, cas[1:]):
            gap("tCCD_L", a, b, what)
    for (mc, ch), cmds in channels.items():
        what = f"mc[{mc}]/ch[{ch}]"
        acts = [i for i in cmds if C["kind"][i] == ACT]
        cas = [i for i in cmds if C["kind"][i] in (RD, WR)]
        for a, b in zip(acts, acts[1:]):
            gap("tRRD_S", a, b, what)
        for a, b in zip(cas, cas[1:]):
            gap("tCCD_S", a, b, what)
        for a, b in zip(acts, acts[4:]):            # at most four ACTs in any tFAW window
            gap("tFAW", a, b, what + " (five activates)")
        # The bus turnarounds. A RD waits tWTR_S after the data of the channel's last WR ends, and
        # tWTR_L after the data of the last WR in its own bank group -- however many reads came
        # between (a read to another bank group does not clear a write's tWTR_L). A WR after a RD
        # waits tRTW after the RD's data ends (a later WR follows that one, so the adjacent pair is
        # the binding one).
        last_wr, last_wr_bg = None, {}
        for a, b in zip([None] + cas, cas):
            kb = C["kind"][b]
            if kb == RD:
                for w, p in ((last_wr, "tWTR_S"), (last_wr_bg.get(C["bank_group"][b]), "tWTR_L")):
                    if w is None:
                        continue
                    d = C["k_issue"][b] - C["k_data1"][w]
                    if d < T[p]:
                        r.fail("M5", f"{what}: {p} = {T[p]} ticks after {cmd(w)}'s data ends at tick "
                                     f"{C['k_data1'][w]}, but {cmd(b)} issues {d} after it")
            elif a is not None and C["kind"][a] == RD:
                d = C["k_issue"][b] - C["k_data1"][a]
                if d < T["tRTW"]:
                    r.fail("M5", f"{what}: tRTW = {T['tRTW']} ticks after {cmd(a)}'s data ends at tick "
                                 f"{C['k_data1'][a]}, but {cmd(b)} issues {d} after it")
            if kb == WR:
                last_wr = b
                last_wr_bg[C["bank_group"][b]] = b

    # M7 --------------------------------------------------------------------
    W, nw = rec["waits"], rec["waits_rows"]
    if m["version"] >= 4:
        r.ran("M7")
        lanes = _index(m["stations"], "dmawait")
        by = {}
        for i in range(nw):
            e, why, a, b = W["engine"][i], W["reason"][i], W["t_from"][i], W["t_to"][i]
            if e not in lanes:
                r.fail("M7", f"wait {i} names engine {e}, which has no dmawait station")
            if not 0 <= a < b <= makespan:
                r.fail("M7", f"wait {i} ({WAIT_NAMES[why]}, engine {e}): [{a:.0f}, {b:.0f}) is not a "
                             f"non-empty interval inside the run")
            by.setdefault((e, why), []).append((a, b, i))
        for (e, why), iv in by.items():
            iv.sort()
            for (a0, b0, i0), (a1, b1, i1) in zip(iv, iv[1:]):
                if a1 < b0:
                    r.fail("M7", f"dma[{e}]: waits {i0} [{a0:.0f}, {b0:.0f}) and {i1} [{a1:.0f}, {b1:.0f}) "
                                 f"for {WAIT_NAMES[why]} overlap")

    # M8 --------------------------------------------------------------------
    if run is not None:
        r.ran("M8")
        res, where_run = run["result"], run["path"]

        def same(what, recorded, ran):
            if recorded != ran:
                r.fail("M8", f"{what}: the record has {recorded}, the run ({where_run}) says {ran}")

        dma, dram = res["dma"], res["dram"]
        same("read bursts", sum(1 for b in range(nb) if B["is_load"][b]), dma.get("read_bursts"))
        same("write bursts", sum(1 for b in range(nb) if not B["is_load"][b]), dma.get("write_bursts"))
        for kind, name in ((LOAD, "loads"), (STORE, "stores"), (FILL, "fills")):
            same(name, sum(1 for q in range(nq) if Q["kind"][q] == kind), dma.get(name))
        cycles = [0] * WAIT_REASONS
        for i in range(nw):
            cycles[W["reason"][i]] += W["t_to"][i] - W["t_from"][i]
        for k, name in enumerate(WAIT_NAMES):
            same(f"cycles waited for {name}", int(cycles[k]), dma.get("waits", {}).get(name))
        for kind, name in ((RD, "reads"), (WR, "writes"), (REF, "refreshes")):
            same(f"{CMD[kind]} commands", sum(1 for i in range(nc) if C["kind"][i] == kind), dram.get(name))
        for oc, name in ((HIT, "page_hits"), (EMPTY, "page_empty"), (CONFLICT, "page_conflicts")):
            same(name.replace("_", " "), sum(1 for b in range(nb) if B["outcome"][b] == oc), dram.get(name))
        rows = {x.get("name"): x for x in (run["counters"] or {}).get("rows", [])}
        engine_row, channel_row = run.get("rows", ("dma", "lpddr5"))
        if engine_row in rows:
            same("the DMA engine's completions (counters)", nq, rows[engine_row].get("C"))
        if channel_row in rows:
            same("the channel's completions (counters)", nb, rows[channel_row].get("C"))

    # M9, M10, M11 ------------------------------------------------------------
    r.ran("M9")
    r.ran("M10")
    r.ran("M11")
    acts, pres, cas_of = {}, {}, {}
    for i in range(nc):
        k, b = C["kind"][i], C["burst"][i]
        if k == REF:
            if b != NONE:
                r.fail("M11", f"{where(i)}: {cmd(i)} serves burst {b}; a refresh serves no request")
            continue
        if b == NONE:
            r.fail("M9", f"{where(i)}: {cmd(i)} serves no burst")
            continue
        if any(B[f][b] != C[f][i] for f in ("mc", "channel", "bank_group", "bank")):
            r.fail("M9", f"{where(i)}: {cmd(i)} serves burst {b}, on mc[{B['mc'][b]}]/ch[{B['channel'][b]}]"
                         f"/bg[{B['bank_group'][b]}]/ba[{B['bank'][b]}]")
        elif k in (ACT, PRE) and C["row"][i] != B["row"][b]:
            r.fail("M9", f"{where(i)}: {cmd(i)} {'opens' if k == ACT else 'closes'} row {C['row'][i]}, "
                         f"but its burst {b} is in row {B['row'][b]}")
        (acts if k == ACT else pres if k == PRE else cas_of).setdefault(b, []).append(i)
    after = {}   # the next command on each command's bank
    for cmds in banks.values():
        for i, j in zip(cmds, cmds[1:]):
            after[i] = j
    for b in range(nb):
        a, p, c = acts.get(b, []), pres.get(b, []), cas_of.get(b, [])
        if len(c) == 1:
            k = C["k_issue"][c[0]]
            for i in a:
                if not C["k_issue"][i] < k:
                    r.fail("M10", f"burst {b}: its {cmd(i)} does not precede its {cmd(c[0])}")
            early = [i for i in p if C["k_issue"][i] < k]
            for i in early:
                j = after.get(i)
                if j is None or C["kind"][j] != REF:
                    r.fail("M10", f"burst {b}: its page is closed by {cmd(i)} before its {cmd(c[0])}, and not "
                                  f"for a refresh (the bank's next command is "
                                  f"{cmd(j) if j is not None else 'none'})")
            if len(a) > 1 + len(early):
                r.fail("M10", f"burst {b}: {len(a)} ACTs serve it, but its page was closed for a refresh "
                              f"only {len(early)} time{'s' if len(early) != 1 else ''}")
            late = [i for i in p if C["k_issue"][i] >= k]
            if len(late) > 1:
                r.fail("M10", f"burst {b}: {len(late)} PREs close its page after its CAS")
        if (B["outcome"][b] == HIT) == bool(a):
            r.fail("M10", f"burst {b}: outcome {['unknown', 'hit', 'empty', 'conflict'][B['outcome'][b]]}, "
                          f"{'but' if a else 'and'} {len(a)} ACT{'s' if len(a) != 1 else ''} serve it")
    return r


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def _pct(sorted_vals, p):
    """The p-th percentile (nearest rank) of a sorted, non-empty list."""
    return sorted_vals[min(len(sorted_vals) - 1, max(0, -(-p * len(sorted_vals) // 100) - 1))]


def summary(rec):
    """What the run did, from the record alone (no check): a dict, as --json prints it."""
    m, Q, B, C = rec["manifest"], rec["requests"], rec["bursts"], rec["commands"]
    nq, nb, nc = rec["requests_rows"], rec["bursts_rows"], rec["commands_rows"]
    cycles = m["makespan"]
    kinds = {k: sum(1 for q in range(nq) if Q["kind"][q] == i) for i, k in enumerate(("load", "store", "fill"))}
    reads = sum(1 for b in range(nb) if B["is_load"][b])
    by_kind = {k: 0 for k in CMD}
    banks = {}
    for i in range(nc):
        by_kind[CMD[C["kind"][i]]] += 1
        key = f"mc{C['mc'][i]}/ch{C['channel'][i]}/bg{C['bank_group'][i]}/ba{C['bank'][i]}"
        banks[key] = banks.get(key, 0) + 1
    outcomes = {k: sum(1 for b in range(nb) if B["outcome"][b] == o)
                for o, k in ((HIT, "hit"), (EMPTY, "empty"), (CONFLICT, "conflict"))}
    bb = m.get("burst_bytes")
    out = {"device": m["device"], "source": m.get("source"), "cycles": cycles,
           "requests": nq, "request_kinds": kinds, "bursts": nb, "reads": reads, "writes": nb - reads,
           "commands": nc, "commands_by_kind": by_kind,
           "outcomes": outcomes, "hit_rate": outcomes["hit"] / nb if nb else None,
           # Column commands per row opened: how much each ACT bought.
           "cas_per_act": (by_kind["RD"] + by_kind["WR"]) / by_kind["ACT"] if by_kind["ACT"] else None,
           "banks": dict(sorted(banks.items())), "active_banks": len(banks)}
    if bb is not None:
        out["bytes"] = {"total": nb * bb, "read": reads * bb, "write": (nb - reads) * bb}
        out["bytes_per_cycle"] = nb * bb / cycles if cycles else None
        ceiling = m.get("ceiling_bytes_per_cycle")
        if ceiling and out["bytes_per_cycle"] is not None:
            out["ceiling_bytes_per_cycle"] = ceiling
            out["efficiency"] = out["bytes_per_cycle"] / ceiling
    lat = sorted(B["t_done"][b] - B["t_posted"][b] for b in range(nb))
    if lat:
        out["burst_latency"] = {"min": lat[0], "mean": sum(lat) / len(lat), "p50": _pct(lat, 50),
                                "p95": _pct(lat, 95), "max": lat[-1]}
    return out


def print_summary(S):
    f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
    k = S["request_kinds"]
    print(f"  run: {S['cycles']} cycles; {S['requests']} requests ({k['load']} loads, {k['store']} stores, "
          f"{k['fill']} fills), {S['bursts']} bursts ({S['reads']} reads, {S['writes']} writes)")
    print(f"  commands: {S['commands']} (" + ", ".join(f"{n} {c}" for c, n in S["commands_by_kind"].items()) + ")")
    o = S["outcomes"]
    print(f"  pages: {o['hit']} hits, {o['empty']} empty, {o['conflict']} conflicts; hit rate "
          f"{f(None if S['hit_rate'] is None else 100 * S['hit_rate'], 1)}%; {f(S['cas_per_act'], 1)} RD/WR per ACT")
    if "bytes" in S:
        by = S["bytes"]
        eff = f"; {f(100 * S['efficiency'], 1)}% of the {f(S['ceiling_bytes_per_cycle'])} ceiling" if "efficiency" in S else ""
        print(f"  bytes: {by['total']} ({by['read']} read, {by['write']} written); "
              f"{f(S['bytes_per_cycle'])} bytes/cycle{eff}")
    if "burst_latency" in S:
        L = S["burst_latency"]
        print(f"  burst latency (cycles, posted to done): min {f(L['min'], 1)}, mean {f(L['mean'], 1)}, "
              f"p50 {f(L['p50'], 1)}, p95 {f(L['p95'], 1)}, max {f(L['max'], 1)}")
    print(f"  banks: {S['active_banks']} active")
    top = max(S["banks"].values(), default=0)
    for key, n in S["banks"].items():
        print(f"    {key:<20} {'#' * max(1, round(40 * n / top)):<40} {n} command{'s' if n != 1 else ''}")


def main():
    ap = argparse.ArgumentParser(description="Check a .mflow bundle against the memory-side invariants.")
    ap.add_argument("bundle")
    ap.add_argument("--run", help="the run's run.json, for M8 (default: the run directory's, when the "
                                  "bundle is in one)")
    ap.add_argument("--artifact", help="the bundle's artifact key in the run, for M8 (mflow, mflow_dma<e>; default: "
                                       "the key whose artifact the bundle's name is)")
    ap.add_argument("--json", "-j", action="store_true", help="machine-readable output")
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--summary", "-s", action="store_true", help="also report what the run did")
    args = ap.parse_args()
    try:
        rec = load(args.bundle)
    except Unreadable as e:
        print(f"mflow_check: cannot read {args.bundle}: {e}", file=sys.stderr)
        sys.exit(2)
    try:
        path = args.run or find_run(args.bundle)
        run = load_run(path, args.bundle, args.artifact) if path else None
    except Unreadable as e:
        print(f"mflow_check: cannot read the run: {e}", file=sys.stderr)
        sys.exit(2)
    rep = check(rec, run)
    ok = not rep.violations
    if args.json:
        out = {"bundle": args.bundle, "passed": ok, "checked": rep.checked, "violations": rep.violations}
        if args.summary:
            out["summary"] = summary(rec)
        print(json.dumps(out, indent=1))
    else:
        m = rec["manifest"]
        print(f"mflow_check: {args.bundle} ({m['device']}, makespan {m['makespan']}, "
              f"{rec['bursts_rows']} bursts, {rec['commands_rows']} commands)")
        if args.verbose:
            T = m["dram_timing"]
            print(f"  timing ({T['ticks_per_cycle']:.4g} ticks per cycle): " +
                  " ".join(f"{p}={T['params'][p]}" for p in TIMING))
        if args.summary:
            print_summary(summary(rec))
        print(f"  checked {' '.join(rep.checked)}")
        for v in rep.violations:
            print(f"  {v['invariant']}  {v['message']}")
        print("  PASS" if ok else f"  FAIL: {len(rep.violations)} violation(s)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
