"""
The machine views' data (docs/plans/debug-server-hierarchy-views.md §3.5, step 4): a run directory's
block tree, XUE series, state runs and transactions, served as windows so no browser loads a run
whole. Plain functions and one class, with no HTTP in them, as core.py.

A MACHINE RUN is a run directory whose run.json names three artifacts:
    structure   the structure record (structure.json): the block tree, by `parent`
    xue         the .xue series (xue_record.hpp): each resource's counts per bin, the pyramid, and
                (optionally) each component's state runs
    dflow       the .dflow version 7 or 8 record (dflow_mesh.hpp): the transactions, on lanes = blocks; version 8's
                causes.bin, what opened each event's gates (#1023)

THE WINDOWS
    tree()                          every block, with its subtree's run totals
    xue(node, t0, t1, bins)         a subtree's series over [t0, t1), at the coarsest pyramid level
                                    that gives at least `bins` bins, or the finest
    states(node, t0, t1, limit)     the state runs of the subtree's components that overlap [t0, t1)
    events(node, t0, t1, kind, limit)  the transactions on the subtree's lanes that overlap [t0, t1)
                                    (xue, states and events take own=1: the node's own resources and
                                    lane only, not its subtree's; the view's row for an open block)
    flow(event)                     one transaction's chain: its ancestors, its children, its step,
                                    the other events that carry out that step, and its tile's
                                    transactions (the same tile, every layer), by time
    totals(t0, t1, bins)            every block's subtree counts over [t0, t1), components and links
                                    apart: the XUE map's colours, in one window
    compare(a, b, node, own, limit) two runs of one program side by side (§3.6, step 7): their
                                    transactions joined by identity, each pair's times in both runs,
                                    and the transactions only one run has
    chain(event, dir, depth, limit) an event's causes and effects (#1023 step 4;
                                    docs/plans/station-view-and-dependency-flows.md §3.4): the cause edges
                                    walked back (to what opened its gates), forward (to what it opened), or
                                    both, to `depth` hops
    chains(limit)                   every result tile's chain and whether it is complete: back to DRAM on
                                    every operand, forward to DRAM when the program stores it, and its
                                    bubbles (an event its data was ready for, held by an order or credit gate)

CAUSES. A version 8 record's causes are its level's own (L-CA records them; L-B and L-T1 say they record none).
A record without them, version 7 or a level that records none, answers chain and chains with no edges and a
note saying why: it opens, and nothing is drawn that was not recorded.

SPARSE ROWS (#715). A .xue record (version 4) has a row only where a resource did more than idle, and a
clock table: each domain's cycles in each bin. Every resource closes every cycle of its
domain, so a window's T is its resources' domains' clocks summed, and idle is T less busy and the
stalls; the other counts are the rows' sums. A bin with no row is idle for its clock's cycles. A row
stores no T and no idle, and each column is at the narrowest unsigned width that holds it (u8 to u64).

LEVELS ON DEMAND (#715). The record stores level 0 only. Level k's bin b sums level 0's bins
[b * 2^k, (b + 1) * 2^k), its rows and its clocks, so level(k) builds it from level 0 the first time a
window asks for it, and keeps it while the run is cached. Every bin is at most end_ps / bin_ps, the
run's last, so the top level is one bin: the run's totals, which tree() reads.

COUNTS, NEVER RATES. A rolled-up bin sums its resources' counts, so the operational laws (X = C/T,
U = B/T, S = B/C, N = Q/T, R = Q/C) hold for any window and any subtree, computed by the view from
the counts. Components and links are summed apart: a component's busy cycles and a link's occupied
ones are different quantities, and one U over both would mean neither.

READING. Each table is read whole into typed arrays (columnar.hpp: little-endian, every column
padded to 8 bytes) and kept while the run's version stands. Copying, not memory-mapping: a mapped
file cannot be replaced or deleted on Windows while it is open, and a producer rewrites its runs.
Every field read has its type checked: a malformed run raises Unreadable, never a traceback.

Standard library only.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import array
import bisect
import collections
import json
import sys
import threading
from pathlib import Path

from . import core

DTYPES = {"u8": ("B", 1), "u16": ("H", 2), "u32": ("I", 4), "u64": ("Q", 8)}
UINTS = ("u8", "u16", "u32", "u64")   # read_table's "uint": any of them (.xue version 3 sizes each column)
COUNTS = ("cycles", "arrivals", "completions", "busy", "idle", "stall0", "stall1", "stall2", "stall3", "stall4",
          "occupancy")
ROW_COUNTS = tuple(c for c in COUNTS if c not in ("cycles", "idle"))   # summed from rows; T and idle from the clocks
STALLS = ("stall0", "stall1", "stall2", "stall3", "stall4")
NONE32, NONE64 = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF
MAX_BINS = 100000       # a window's bins at most
MAX_ROWS = 1000000      # a states or events window's rows at most
DEFAULT_LIMIT = 100000
FLOW_TILE_LIMIT = 2000  # a flow's tile transactions at most
CHAIN_DEPTH = 64        # a chain's hops each way, by default
# Version 8's lists (dflow_mesh.hpp's dflow8_cause_kinds and dflow8_gates, cause.hpp's enums), verbatim.
CAUSE_KINDS = ["data", "credit", "order"]
GATES = ["order", "interval", "a", "b", "init", "halo", "slot", "drain", "buffer", "credit", "data"]


class Unreadable(Exception):
    """A run or one of its records cannot be read: missing, or malformed."""


class BadQuery(Exception):
    """A window's parameters are malformed or out of range."""


def _manifest(d):
    p = Path(d) / "manifest.json"
    try:
        m = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as e:
        raise Unreadable(f"{p}: {e}")
    if not isinstance(m, dict):
        raise Unreadable(f"{p} is not an object")
    return m


def read_table(d, t, want):
    """Table `t` (a manifest's {file, rows, columns}) of the bundle at `d`: {column: array}, with
    `want` ({column: dtype}) required. Unreadable when any column is missing, mistyped or past the
    end of its file."""
    if not isinstance(t, dict) or not isinstance(t.get("file"), str) or not isinstance(t.get("columns"), list):
        raise Unreadable(f"{d}: a malformed table")
    rows = t.get("rows")
    if type(rows) is not int or rows < 0:
        raise Unreadable(f"{d}/{t['file']}: rows malformed")
    p = core.confine(d, t["file"])   # a table's file is inside its bundle
    if p is None:
        raise Unreadable(f"{d}/{t['file']}: not a file of the bundle")
    try:
        blob = p.read_bytes()
    except OSError as e:
        raise Unreadable(str(e))
    out = {}
    for c in t["columns"]:
        if not isinstance(c, dict) or not isinstance(c.get("name"), str) or not isinstance(c.get("dtype"), str) \
                or c["dtype"] not in DTYPES:
            raise Unreadable(f"{p}: a malformed column {c!r}")
        code, size = DTYPES[c["dtype"]]
        off = c.get("offset")
        if type(off) is not int or off < 0 or off + rows * size > len(blob):
            raise Unreadable(f"{p}: column {c['name']} runs past the end of the file")
        a = array.array(code)
        if a.itemsize != size:
            raise Unreadable(f"this platform's array '{code}' is not {size} bytes")
        a.frombytes(blob[off:off + rows * size])
        if sys.byteorder != "little":
            a.byteswap()
        out[c["name"]] = (c["dtype"], a)
    for col, dtype in want.items():
        if col not in out or (out[col][0] not in UINTS if dtype == "uint" else out[col][0] != dtype):
            raise Unreadable(f"{p}: no column {col} of {dtype}")
    return {k: v[1] for k, v in out.items()}, rows


def _int(q, name, default, lo=0, hi=None):
    v = q.get(name)
    if v is None or v == "":
        return default
    try:
        n = int(v, 10)
    except ValueError:
        raise BadQuery(f"{name} is not an integer: {v!r}")
    if n < lo or (hi is not None and n > hi):
        raise BadQuery(f"{name} is {n}, outside [{lo}, {hi if hi is not None else 'inf'}]")
    return n


def _own(q):
    """The `own` flag: whether a window covers its node's own resources only. It needs a node."""
    v = q.get("own")
    if v in (None, "", "0"):
        return False
    if v != "1":
        raise BadQuery(f"own is {v!r}, not 0 or 1")
    if q.get("node") in (None, ""):
        raise BadQuery("own=1 needs a node")
    return True


class MachineRun:
    """One machine run, read once. `d` is its directory, `m` its run.json (already a kpu-run object)."""

    def __init__(self, d, m):
        self.dir = Path(d)
        arts = m.get("artifacts")
        if not isinstance(arts, dict):
            raise Unreadable("run.json names no artifacts")
        for need in ("structure", "xue"):
            if not isinstance(arts.get(need), str):
                raise Unreadable(f"run.json names no {need} artifact")
        self._structure(arts["structure"])
        self._xue(arts["xue"])
        self._dflow(arts.get("dflow") if isinstance(arts.get("dflow"), str) else None)

    # ------------------------------------------------------------------ loading
    def _artifact(self, rel, directory):
        if "\0" in rel or not core.inside(self.dir, self.dir / rel):   # a NUL is no path (os raises ValueError)
            raise Unreadable(f"artifact {rel} is missing or outside the run")
        p = (self.dir / rel).resolve()
        if p.is_dir() != directory:
            raise Unreadable(f"artifact {rel} is not a {'directory' if directory else 'file'}")
        return p

    def _structure(self, rel):
        p = self._artifact(rel, False)
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError) as e:
            raise Unreadable(f"{p}: {e}")
        blocks = s.get("blocks") if isinstance(s, dict) else None
        if not isinstance(blocks, list):
            raise Unreadable(f"{p}: no list of blocks")
        self.blocks, self.block_at = [], {}
        for b in blocks:
            if not isinstance(b, dict) or not isinstance(b.get("id"), str) or b["id"] in self.block_at:
                raise Unreadable(f"{p}: a block that is not an object with a unique string id")
            parent = b.get("parent")
            if parent is not None and not isinstance(parent, str):
                raise Unreadable(f"{p}: block {b['id']}'s parent is not a string")
            self.block_at[b["id"]] = len(self.blocks)
            self.blocks.append({"id": b["id"], "kind": b.get("kind") if isinstance(b.get("kind"), str) else None,
                                "label": b.get("label") if isinstance(b.get("label"), str) else None,
                                "parent": parent, "rect": b.get("rect") if isinstance(b.get("rect"), list) else None})
        self.children = [[] for _ in self.blocks]
        self.roots = []
        for i, b in enumerate(self.blocks):
            if b["parent"] in self.block_at:
                self.children[self.block_at[b["parent"]]].append(i)
            else:
                self.roots.append(i)   # no parent, or a parent the record does not hold
        # A tree reaches every block from its roots; a block it does not reach is on a cycle of
        # parents, which would make every walk of the tree endless.
        reached, todo = set(self.roots), list(self.roots)
        self.order = []   # every block, each after its parent
        while todo:
            b = todo.pop()
            self.order.append(b)
            for c in self.children[b]:
                if c not in reached:
                    reached.add(c)
                    todo.append(c)
        if len(reached) != len(self.blocks):
            cyc = next(b["id"] for i, b in enumerate(self.blocks) if i not in reached)
            raise Unreadable(f"{p}: block {cyc} is on a cycle of parents")

    def _xue(self, rel):
        d = self._artifact(rel, True)
        m = _manifest(d)
        if m.get("format") != "kpu-xue" or m.get("version") != 4:
            raise Unreadable(f"{d} is not a .xue version 4 record (an earlier version, before #715: run it again)")
        self.bin_ps, self.end_ps = m.get("bin_ps"), m.get("end_ps")
        if type(self.bin_ps) is not int or self.bin_ps <= 0 or type(self.end_ps) is not int or self.end_ps < 0:
            raise Unreadable(f"{d}: bin_ps or end_ps malformed")
        stalls, domains, resources = m.get("stalls"), m.get("domains"), m.get("resources")
        if not isinstance(stalls, list) or len(stalls) != 5 or not all(isinstance(x, str) for x in stalls):
            raise Unreadable(f"{d}: stalls malformed")
        if not isinstance(domains, list) or not all(isinstance(x, dict) and isinstance(x.get("name"), str) for x in domains):
            raise Unreadable(f"{d}: domains malformed")
        if not isinstance(resources, list):
            raise Unreadable(f"{d}: resources malformed")
        self.stalls = stalls
        self.domains = [{"name": x["name"], "period_ps": x.get("period_ps")} for x in domains]
        self.resources = []
        for r in resources:
            if not isinstance(r, dict) or not isinstance(r.get("block"), str) or not isinstance(r.get("name"), str) \
                    or type(r.get("domain")) is not int or not 0 <= r["domain"] < len(domains) \
                    or not isinstance(r.get("link"), bool):
                raise Unreadable(f"{d}: a malformed resource {r!r}")
            self.resources.append({"block": r["block"], "name": r["name"], "domain": r["domain"], "link": r["link"]})
        # Each block's own resources; a resource whose block the structure lacks is under no block.
        self.own = [[] for _ in self.blocks]
        for i, r in enumerate(self.resources):
            if r["block"] in self.block_at:
                self.own[self.block_at[r["block"]]].append(i)
        # Level 0, as stored: its rows and its clocks. The coarser levels are built from them on demand.
        last = self.end_ps // self.bin_ps   # the run's last bin: the top level's one
        self.n_levels = last.bit_length() + 1
        want = {"resource": "uint", "bin": "uint", "occupancy_end": "uint", **{c: "uint" for c in ROW_COUNTS}}
        cols, n = read_table(d, m.get("rows"), want)
        L0 = self._index(cols, n, f"{d} rows", strict=True)
        for i in range(n):
            if cols["bin"][i] > last:
                raise Unreadable(f"{d} rows: row {i} in bin {cols['bin'][i]}, past the run's last, {last}")
        # The clocks: per domain, its bins and their cycles' prefix sums, for any window's T.
        self.domain_of = [r["domain"] for r in self.resources]
        clk, n = read_table(d, m.get("clocks"), {"domain": "uint", "bin": "uint", "cycles": "uint"})
        clk["_rows"] = n
        self.clock_tables = [clk]   # the table as read, for the tests
        per = {}
        for i in range(n):
            dom, b = clk["domain"][i], clk["bin"][i]
            if dom >= len(domains):
                raise Unreadable(f"{d} clocks: row {i} of domain {dom}, past the {len(domains)} domains")
            if i and (clk["domain"][i - 1], clk["bin"][i - 1]) >= (dom, b):
                raise Unreadable(f"{d} clocks: rows not sorted by (domain, bin)")
            if b > last:
                raise Unreadable(f"{d} clocks: row {i} in bin {b}, past the run's last, {last}")
            bins, pre = per.setdefault(dom, ([], [0]))
            bins.append(b)
            pre.append(pre[-1] + clk["cycles"][i])
        # A row's counts within its bin's clock: busy and the stalls are cycles of it (the C++ reader's check),
        # so idle, T less them, is never negative, at level 0 and so at every level, whose rows sum level 0's.
        at = {(clk["domain"][i], clk["bin"][i]): clk["cycles"][i] for i in range(n)}
        for i in range(L0["_rows"]):
            t = at.get((self.domain_of[L0["resource"][i]], L0["bin"][i]), 0)
            used = L0["busy"][i] + sum(L0[s][i] for s in STALLS)
            if used > t:
                raise Unreadable(f"{d} rows: row {i} is busy or stalled {used} cycles, past its domain's {t} in the bin")
        self._levels, self._clocks = {0: L0}, {0: per}   # level k -> its rows, its clocks; built on demand
        self._building = threading.Lock()
        self.states = None
        if "states" in m:
            cols, n = read_table(d, m["states"], {"resource": "uint", "from_ps": "uint", "to_ps": "uint", "cycles": "uint",
                                                  "state": "uint", "cause": "uint"})
            self.states = self._index(cols, n, f"{d} states", key="from_ps")
            for i in range(n):   # any width is read, but only the states and causes there are (the writer's rules)
                if cols["state"][i] > 2 or cols["cause"][i] >= len(STALLS):
                    raise Unreadable(f"{d} states: run {i} has state {cols['state'][i]}, cause {cols['cause'][i]}")
            # states_window bisects each resource's ends as well as its starts: its runs must tile time,
            # each forward and none overlapping the next (#685).
            for r, (lo, hi) in self.states["_span"].items():
                for i in range(lo, hi):
                    if cols["to_ps"][i] < cols["from_ps"][i] or (i + 1 < hi and cols["to_ps"][i] > cols["from_ps"][i + 1]):
                        raise Unreadable(f"{d} states: resource {r}'s run {i} is reversed or overlaps the next")
            rec = [m.get("states_from_ps", 0), m.get("states_to_ps", 0)]
            if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in rec):
                raise Unreadable(f"{d}: states_from_ps and states_to_ps must be integers >= 0")
            self.states_recorded = rec

    def _index(self, cols, n, what, key="bin", strict=False):
        """Rows sorted by (resource, key), as the writer sorts them: each resource's [lo, hi). `strict`: no two
        rows share a key (a resource's bins: _coarsen would sum two rows of one bin past its clock; #722's review)."""
        res, k = cols["resource"], cols[key]
        span = {}
        for i in range(n):
            r = res[i]
            if r >= len(self.resources):
                raise Unreadable(f"{what}: row {i} of resource {r}, past the {len(self.resources)} resources")
            if i and (res[i - 1] > r or (res[i - 1] == r and (k[i - 1] >= k[i] if strict else k[i - 1] > k[i]))):
                raise Unreadable(f"{what}: rows not {'strictly ' if strict else ''}sorted by (resource, {key})")
            if r not in span:
                span[r] = [i, i]
            span[r][1] = i + 1
        cols["_span"] = span
        cols["_rows"] = n
        return cols

    def level(self, k):
        """Level k's rows, indexed as _index does: built from level 0 the first time (LEVELS ON DEMAND)."""
        L = self._levels.get(k)
        if L is None:
            with self._building:   # a view's windows come together: build each level once
                L = self._levels.get(k)
                if L is None:
                    L = self._levels[k] = self._coarsen(k)
        return L

    def clock_index(self, k):
        """Level k's clocks: per domain, its bins and their cycles' prefix sums."""
        c = self._clocks.get(k)
        if c is None:
            with self._building:
                c = self._clocks.get(k)
                if c is None:
                    c = {}
                    for dom, (bins0, pre0) in self._clocks[0].items():
                        bins, pre = [], [0]
                        for i, b in enumerate(bins0):
                            n = pre0[i + 1] - pre0[i]
                            if bins and bins[-1] == b >> k:
                                pre[-1] += n
                            else:
                                bins.append(b >> k)
                                pre.append(pre[-1] + n)
                        c[dom] = (bins, pre)
                    self._clocks[k] = c
        return c

    def _coarsen(self, k):
        """Level k from level 0: each resource's rows whose bins share b >> k, summed; occupancy_end the
        last's. Level 0 is sorted by (resource, bin), so a level-k row's rows are adjacent."""
        L0 = self._levels[0]
        res, bins, end = L0["resource"], L0["bin"], L0["occupancy_end"]
        out = {c: [] for c in ("resource", "bin", "occupancy_end") + ROW_COUNTS}   # lists: a sum may pass 64 bits
        sums = [(L0[c], out[c]) for c in ROW_COUNTS]
        rs, bs, ends = out["resource"], out["bin"], out["occupancy_end"]
        prev = None
        for i in range(L0["_rows"]):
            key = (res[i], bins[i] >> k)
            if key == prev:
                for a, o in sums:
                    o[-1] += a[i]
                ends[-1] = end[i]
            else:
                prev = key
                rs.append(key[0])
                bs.append(key[1])
                ends.append(end[i])
                for a, o in sums:
                    o.append(a[i])
        return self._index(out, len(rs), f"level {k}")

    def _dflow(self, rel):
        self.dflow = None
        if rel is None:
            return
        d = self._artifact(rel, True)
        m = _manifest(d)
        if m.get("format") != "kpu-dflow" or m.get("version") not in (7, 8):
            raise Unreadable(f"{d} is not a .dflow version 7 or 8 record")
        tables = m.get("tables")
        lanes, kinds, steps_k = m.get("lanes"), m.get("event_kinds"), m.get("step_kinds")
        if not isinstance(tables, dict) or not isinstance(lanes, list) or not isinstance(kinds, list) \
                or not isinstance(steps_k, list):
            raise Unreadable(f"{d}: tables, lanes, event_kinds or step_kinds malformed")
        if not all(isinstance(x, dict) and isinstance(x.get("block"), str) for x in lanes):
            raise Unreadable(f"{d}: a lane without a string block")
        if not all(isinstance(x, str) for x in kinds + steps_k):
            raise Unreadable(f"{d}: a kind that is not a string")
        ev, ne = read_table(d, tables.get("events"), {
            "id": "u64", "parent": "u64", "action": "u64", "src_addr": "u64", "dst_addr": "u64", "tile": "u32",
            "lane": "u32", "row": "u32", "beat": "u32", "kind": "u8", "process": "u8", "src": "u8", "dst": "u8",
            "cycle": "u64", "end": "u64"})
        st, ns = read_table(d, tables.get("steps"), {"kind": "u8", "process": "u8", "node": "u32", "tile": "u32",
                                                     "line": "u32"})
        names = []   # each tile's name, "G[1,0]", from the tiles table and the operands (None: unnamed)
        if tables.get("tiles") is not None:
            tl, nt = read_table(d, tables.get("tiles"), {"operand": "u32", "ti": "u32", "tj": "u32"})
            ops = m.get("operands") if isinstance(m.get("operands"), list) else []
            for i in range(nt):
                o = tl["operand"][i]
                op = ops[o] if o < len(ops) and isinstance(ops[o], dict) else {}
                nm = op.get("name") if isinstance(op.get("name"), str) else None
                names.append(f"{nm}[{tl['ti'][i]},{tl['tj'][i]}]" if nm else None)
        prog = m.get("program") if isinstance(m.get("program"), dict) else {}
        text = prog.get("text") if isinstance(prog.get("text"), str) else ""
        self.dflow = {"events": ev, "n": ne, "steps": st, "ns": ns, "kinds": kinds, "step_kinds": steps_k,
                      "lanes": [x["block"] for x in lanes], "lines": text.split("\n"), "tile_names": names,
                      "layers": m.get("layers") if isinstance(m.get("layers"), list) else []}
        # A time index per lane: its events by start, and its longest span, so a window bisects to
        # [t0 - longest, t1) and scans only what can overlap.
        by_lane = {}
        for e in range(ne):
            if ev["lane"][e] >= len(lanes):
                raise Unreadable(f"{d}: event {e} names lane {ev['lane'][e]}, past the {len(lanes)} lanes")
            if ev["end"][e] < ev["cycle"][e]:
                raise Unreadable(f"{d}: event {e} ends before it starts")
            by_lane.setdefault(ev["lane"][e], []).append(e)
        self.lane_index = {}
        for lane, es in by_lane.items():
            es.sort(key=lambda e: ev["cycle"][e])
            self.lane_index[lane] = ([ev["cycle"][e] for e in es], es, max(ev["end"][e] - ev["cycle"][e] for e in es))
        self.lanes_of = {}   # block -> its lanes
        for i, b in enumerate(self.dflow["lanes"]):
            self.lanes_of.setdefault(b, []).append(i)
        self.event_at = {}   # an event's id -> its row
        self.tile_events = {}   # a tile -> its events' rows, by start
        for e in range(ne):
            self.event_at.setdefault(ev["id"][e], e)
            if ev["tile"][e] != NONE32:
                self.tile_events.setdefault(ev["tile"][e], []).append(e)
        for es in self.tile_events.values():
            es.sort(key=lambda e: (ev["cycle"][e], ev["end"][e], e))
        self._causes(d, m, tables, ne)

    def _causes(self, d, m, tables, ne):
        """Version 8's causes: each event's edges in (what opened its gates) and out (what it opened). None, with a
        note, for a record that has none."""
        self.causes, self.cause_in, self.cause_out = None, None, None
        if m.get("version") == 7:
            self.causes_note = "the record predates causes (.dflow version 7)"
            return
        if m.get("cause_kinds") != CAUSE_KINDS or m.get("gates") != GATES or not isinstance(m.get("causes"), bool):
            raise Unreadable(f"{d}: version 8's cause_kinds, gates or causes malformed")
        if not m["causes"]:
            t = tables.get("causes")
            if isinstance(t, dict) and t.get("rows"):   # as dflow_mesh.cpp's validate
                raise Unreadable(f"{d}: causes from a level that says it records none")
            self.causes_note = f"its level ({m.get('level') or 'unnamed'}) records no causes"
            return
        c, nc = read_table(d, tables.get("causes"), {"from": "u64", "to": "u64", "kind": "u8", "gate": "u8",
                                                     "last": "u8", "at": "u64"})
        self.cause_in, self.cause_out = [[] for _ in range(ne)], [[] for _ in range(ne)]
        starts = self.dflow["events"]["cycle"]
        for i in range(nc):
            f, t = c["from"][i], c["to"][i]
            if f >= ne or t >= ne or c["kind"][i] >= len(CAUSE_KINDS) or c["gate"][i] >= len(GATES) or c["last"][i] > 1:
                raise Unreadable(f"{d}: cause {i} names an event, a kind or a gate past the record's")
            if f == t:
                raise Unreadable(f"{d}: cause {i} is an event's own cause")
            if (c["last"][i] == 1) != (c["at"][i] == starts[t]):   # as dflow_mesh.cpp's validate, both ways
                raise Unreadable(f"{d}: cause {i}'s last contradicts its time against its event's start")
            self.cause_out[f].append(i)
            self.cause_in[t].append(i)
        self.causes, self.n_causes, self.causes_note = c, nc, None

    # ------------------------------------------------------------------ the tree
    def subtree(self, node):
        """The block indices of `node`'s subtree, `node` first. BadQuery if the record has no such block."""
        if node is None or node == "":
            return list(range(len(self.blocks)))
        if node not in self.block_at:
            raise BadQuery(f"no block {node!r}")
        out, todo = [], [self.block_at[node]]
        while todo:
            i = todo.pop()
            out.append(i)
            todo.extend(reversed(self.children[i]))
        return out

    def _resources(self, node, own=False):
        comps, links = [], []
        blocks = self.subtree(node)
        for b in blocks[:1] if own else blocks:   # subtree() lists the node first
            for r in self.own[b]:
                (links if self.resources[r]["link"] else comps).append(r)
        if node in (None, "") and not own:   # the whole run: the resources under no block too
            placed = {r for b in range(len(self.blocks)) for r in self.own[b]}
            for r in range(len(self.resources)):
                if r not in placed:
                    (links if self.resources[r]["link"] else comps).append(r)
        return comps, links

    def _clock(self, level, dom, b0, b1):
        """Domain `dom`'s cycles in level `level`'s bins [b0, b1)."""
        bins, pre = self.clock_index(level).get(dom, ((), (0,)))
        return pre[bisect.bisect_left(bins, b1)] - pre[bisect.bisect_left(bins, b0)]

    @staticmethod
    def _idle(tot):
        """T less busy and the stalls: a component's one state a cycle, a link's busy or idle."""
        return tot["cycles"] - tot["busy"] - sum(tot[s] for s in STALLS)

    def _sum(self, level, rs, b0, b1):
        """The summed counts of resources `rs` in level `level`'s bins [b0, b1): the rows' sums, and T and
        idle from the clocks, so a bin with no row counts idle."""
        L = self.level(level)
        tot = dict.fromkeys(COUNTS, 0)
        for r in rs:
            tot["cycles"] += self._clock(level, self.domain_of[r], b0, b1)
            span = L["_span"].get(r)
            if span is None:
                continue
            lo = bisect.bisect_left(L["bin"], b0, span[0], span[1])
            hi = bisect.bisect_left(L["bin"], b1, lo, span[1])
            for c in ROW_COUNTS:
                col = L[c]
                tot[c] += sum(col[i] for i in range(lo, hi))
        tot["idle"] = self._idle(tot)
        return tot

    def tree(self):
        """Every block, in the record's order, with its subtree's run totals (the pyramid's top
        level: one bin per resource, the run), components and links apart."""
        top = self.n_levels - 1
        out = []
        for i, b in enumerate(self.blocks):
            comps, links = self._resources(b["id"])
            out.append({**b, "resources": [self.resources[r]["name"] for r in self.own[i]],
                        "components": self._sum(top, comps, 0, 1 << 62) if comps else None,
                        "links": self._sum(top, links, 0, 1 << 62) if links else None})
        # The span the state runs cover, [from, to): a recorder bounded to a window writes only its
        # runs; to = 0 means the run's end.
        rec = None
        if self.states is not None:
            rec = [self.states_recorded[0], self.states_recorded[1] or self.end_ps + 1]
        return {"bin_ps": self.bin_ps, "end_ps": self.end_ps, "levels": self.n_levels, "stalls": self.stalls,
                "states_span": rec,
                "domains": self.domains, "counts": list(COUNTS), "has_states": self.states is not None,
                "has_events": self.dflow is not None, "roots": [self.blocks[i]["id"] for i in self.roots],
                "blocks": out}

    # ------------------------------------------------------------------ windows
    def window(self, q):
        t0 = _int(q, "t0", 0)
        t1 = _int(q, "t1", self.end_ps + 1, lo=1)
        if t1 <= t0:
            raise BadQuery(f"an empty window [{t0}, {t1})")
        return t0, t1

    def xue(self, q):
        """A subtree's series over [t0, t1): level k's bins are bin_ps * 2^k wide, and the level is the
        coarsest one whose bins over the window number at least `bins` (or the finest). The window is
        widened to whole bins. Dense: every bin of the window, one its resources have no row in counting
        their domains' cycles idle."""
        t0, t1 = self.window(q)
        want = _int(q, "bins", 1000, lo=1, hi=MAX_BINS)
        level = 0
        for k in range(self.n_levels - 1, -1, -1):
            w = self.bin_ps << k
            if (t1 + w - 1) // w - t0 // w >= want:
                level = k
                break
        w = self.bin_ps << level
        b0, b1 = t0 // w, (t1 + w - 1) // w
        if b1 - b0 > MAX_BINS:
            raise BadQuery(f"the window needs {b1 - b0} bins at the finest level; narrow it")
        own = _own(q)
        comps, links = self._resources(q.get("node"), own)
        return {"node": q.get("node") or None, "own": own, "level": level, "bin_width_ps": w, "first_bin": b0,
                "t0_ps": b0 * w, "t1_ps": b1 * w, "counts": list(COUNTS),
                "components": self._series(level, comps, b0, b1), "links": self._series(level, links, b0, b1),
                "n_components": len(comps), "n_links": len(links)}

    def _series(self, level, rs, b0, b1):
        L = self.level(level)
        out = {c: [0] * (b1 - b0) for c in COUNTS}
        for r in rs:
            span = L["_span"].get(r)
            if span is None:
                continue
            lo = bisect.bisect_left(L["bin"], b0, span[0], span[1])
            hi = bisect.bisect_left(L["bin"], b1, lo, span[1])
            for i in range(lo, hi):
                j = L["bin"][i] - b0
                for c in ROW_COUNTS:
                    out[c][j] += L[c][i]
        # T: each domain's clock, once for each of its resources; idle: T less busy and the stalls.
        cyc = out["cycles"]
        for dom, n in collections.Counter(self.domain_of[r] for r in rs).items():
            bins, pre = self.clock_index(level).get(dom, ((), (0,)))
            for i in range(bisect.bisect_left(bins, b0), bisect.bisect_left(bins, b1)):
                cyc[bins[i] - b0] += n * (pre[i + 1] - pre[i])
        stalls = [out[s] for s in STALLS]
        out["idle"] = [cyc[j] - out["busy"][j] - sum(st[j] for st in stalls) for j in range(b1 - b0)]
        return out

    def states_window(self, q):
        """The state runs of the subtree's components that overlap [t0, t1), by resource and time.
        A run is [from_ps, to_ps); state 0 idle, 1 busy, 2 stalled (by `cause`, into the stalls)."""
        if self.states is None:
            raise BadQuery("the run recorded no state runs")
        t0, t1 = self.window(q)
        limit = _int(q, "limit", DEFAULT_LIMIT, lo=1, hi=MAX_ROWS)
        S = self.states
        own = _own(q)
        comps, _ = self._resources(q.get("node"), own)
        rows, truncated = [], False
        for r in sorted(comps):
            span = S["_span"].get(r)
            if span is None:
                continue
            # A component's runs tile its time: by start, and so by end. The first that ends after t0,
            # up to the first that starts at or after t1.
            lo = bisect.bisect_right(S["to_ps"], t0, span[0], span[1])
            hi = bisect.bisect_left(S["from_ps"], t1, lo, span[1])
            for i in range(lo, hi):
                if len(rows) == limit:
                    truncated = True
                    break
                rows.append([r, S["from_ps"][i], S["to_ps"][i], S["cycles"][i], S["state"][i], S["cause"][i]])
            if truncated:
                break
        return {"node": q.get("node") or None, "own": own, "t0_ps": t0, "t1_ps": t1, "states_recorded": self.states_recorded,
                "columns": ["resource", "from_ps", "to_ps", "cycles", "state", "cause"], "rows": rows,
                "resources": {r: self.resources[r] for r in sorted({x[0] for x in rows})}, "truncated": truncated}

    def _event(self, e):
        D = self.dflow
        ev = D["events"]
        k, lane = ev["kind"][e], ev["lane"][e]
        return {"id": ev["id"][e], "kind": D["kinds"][k] if k < len(D["kinds"]) else k,
                "lane": D["lanes"][lane], "t0_ps": ev["cycle"][e], "t1_ps": ev["end"][e],
                "parent": None if ev["parent"][e] == NONE64 else ev["parent"][e],
                "action": None if ev["action"][e] == NONE64 else ev["action"][e],
                "tile": None if ev["tile"][e] == NONE32 else ev["tile"][e],
                "tile_name": self._tile_name(ev["tile"][e]),
                "row": None if ev["row"][e] == NONE32 else ev["row"][e],
                "beat": None if ev["beat"][e] == NONE32 else ev["beat"][e],
                "src": ev["src"][e], "dst": ev["dst"][e],
                "src_addr": None if ev["src_addr"][e] == NONE64 else ev["src_addr"][e],
                "dst_addr": None if ev["dst_addr"][e] == NONE64 else ev["dst_addr"][e]}

    def _tile_name(self, t):
        names = self.dflow["tile_names"]
        return names[t] if t != NONE32 and t < len(names) else None

    def _overlaps(self, e, t0, t1):
        ev = self.dflow["events"]
        a, b = ev["cycle"][e], ev["end"][e]
        return a < t1 and (b > t0 or (a == b and a >= t0))   # an instant is in the window that holds it

    def events(self, q):
        """The transactions on the subtree's lanes that overlap [t0, t1), optionally of one kind, by
        start time."""
        if self.dflow is None:
            raise BadQuery("the run recorded no transactions")
        t0, t1 = self.window(q)
        limit = _int(q, "limit", DEFAULT_LIMIT, lo=1, hi=MAX_ROWS)
        kind = q.get("kind") or None
        if kind is not None and kind not in self.dflow["kinds"]:
            raise BadQuery(f"no event kind {kind!r}")
        own = _own(q)
        lanes = self.lanes(q.get("node"), own)
        hit = []
        for lane in lanes:
            idx = self.lane_index.get(lane)
            if idx is None:
                continue
            starts, es, longest = idx
            lo = bisect.bisect_left(starts, max(0, t0 - longest))
            hi = bisect.bisect_left(starts, t1)
            hit.extend(e for e in es[lo:hi] if self._overlaps(e, t0, t1))
        ev = self.dflow["events"]
        if kind is not None:
            k = self.dflow["kinds"].index(kind)
            hit = [e for e in hit if ev["kind"][e] == k]
        hit.sort(key=lambda e: (ev["cycle"][e], e))
        truncated = len(hit) > limit
        return {"node": q.get("node") or None, "own": own, "t0_ps": t0, "t1_ps": t1, "kind": kind,
                "events": [self._event(e) for e in hit[:limit]], "truncated": truncated}

    def lanes(self, node, own=False):
        """The lanes of `node`'s subtree (its own only, with `own`); every lane for no node."""
        if node in (None, ""):
            return list(range(len(self.dflow["lanes"])))
        blocks = self.subtree(node)
        out = []
        for b in blocks[:1] if own else blocks:
            out.extend(self.lanes_of.get(self.blocks[b]["id"], []))
        return out

    def identities(self):
        """Each event's identity, by row: (kind, step, tile, row, beat, n), where n counts the earlier
        events (by start) with the same first five. The lane and the addresses are left out, as the
        .dflow identity (D2) leaves them: they are where a level placed the transaction, not which one
        it is. So two runs of one program, at two levels or two timings, name a transaction alike."""
        if getattr(self, "_ids", None) is not None:
            return self._ids
        D = self.dflow
        ev = D["events"]
        out, seen = [None] * D["n"], {}
        for e in sorted(range(D["n"]), key=lambda e: (ev["cycle"][e], ev["end"][e], e)):
            k = ev["kind"][e]
            base = (D["kinds"][k] if k < len(D["kinds"]) else k, None if ev["action"][e] == NONE64 else ev["action"][e],
                    self._tile_name(ev["tile"][e]), None if ev["row"][e] == NONE32 else ev["row"][e],
                    None if ev["beat"][e] == NONE32 else ev["beat"][e])
            n = seen.get(base, 0)
            seen[base] = n + 1
            out[e] = base + (n,)
        self._ids = out
        return out

    def flow(self, q):
        """One transaction's chain: its ancestors (by parent), its children, its step (with its
        program line), and the other events that carry out that step."""
        if self.dflow is None:
            raise BadQuery("the run recorded no transactions")
        eid = _int(q, "event", None)
        if eid is None:
            raise BadQuery("flow needs an event")
        if eid not in self.event_at:
            raise BadQuery(f"no event {eid}")
        D = self.dflow
        ev, e = D["events"], self.event_at[eid]
        chain, seen, p = [], {e}, ev["parent"][e]
        while p != NONE64 and p in self.event_at and self.event_at[p] not in seen:   # a cycle ends the walk
            seen.add(self.event_at[p])
            chain.append(self._event(self.event_at[p]))
            p = ev["parent"][self.event_at[p]]
        children = [self._event(c) for c in range(D["n"]) if ev["parent"][c] == eid and c != e]
        step, joined = None, []
        a = ev["action"][e]
        if a != NONE64 and a < D["ns"]:
            S = D["steps"]
            line = S["line"][a]
            sk = S["kind"][a]
            step = {"step": a, "kind": D["step_kinds"][sk] if sk < len(D["step_kinds"]) else sk,
                    "node": S["node"][a], "tile": None if S["tile"][a] == NONE32 else S["tile"][a], "line": line,
                    "text": D["lines"][line - 1].strip() if 1 <= line <= len(D["lines"]) else None}
            joined = [self._event(x) for x in range(D["n"]) if ev["action"][x] == a and x != e]
        tile, same, more = ev["tile"][e], [], False
        if tile != NONE32:
            rows = self.tile_events.get(tile, [])
            more = len(rows) > FLOW_TILE_LIMIT
            same = [self._event(x) for x in rows[:FLOW_TILE_LIMIT]]
        return {"event": self._event(e), "ancestors": chain, "children": children, "step": step, "joined": joined,
                "tile_events": same, "tile_truncated": more}

    # ------------------------------------------------------------------ the causes (#1023 step 4)
    def _cause(self, c):
        C, ev = self.causes, self.dflow["events"]
        return {"from": ev["id"][C["from"][c]], "to": ev["id"][C["to"][c]], "kind": CAUSE_KINDS[C["kind"][c]],
                "gate": GATES[C["gate"][c]], "at_ps": C["at"][c], "last": C["last"][c] == 1}

    def _walk(self, e, back, depth, limit, edges, hops):
        """Breadth first from row `e` along the cause edges in (`back`) or out, to `depth` hops: the edges into
        `edges` (at most `limit`), each event reached into `hops` (its distance, negative going back). Whether the
        limit cut it."""
        sign, frontier = (-1 if back else 1), [e]
        for h in range(1, depth + 1):
            nxt = []
            for x in frontier:
                for c in (self.cause_in if back else self.cause_out)[x]:
                    if c in edges:
                        continue
                    if len(edges) >= limit:
                        return True
                    edges.add(c)
                    y = self.causes[("from" if back else "to")][c]
                    if y not in hops:
                        hops[y] = sign * h
                        nxt.append(y)
            if not nxt:
                break
            frontier = nxt
        return False

    def chain(self, q):
        """An event's causes (dir=back: the edges into it, and theirs), its effects (fwd), or both, to `depth` hops,
        at most `limit` edges. A record without causes answers with none, and says why."""
        if self.dflow is None:
            raise BadQuery("the run recorded no transactions")
        eid = _int(q, "event", None)
        if eid is None:
            raise BadQuery("chain needs an event")
        if eid not in self.event_at:
            raise BadQuery(f"no event {eid}")
        direction = q.get("dir") or "both"
        if direction not in ("back", "fwd", "both"):
            raise BadQuery(f"dir is back, fwd or both, not {direction!r}")
        depth = _int(q, "depth", CHAIN_DEPTH, lo=1, hi=MAX_ROWS)
        limit = _int(q, "limit", DEFAULT_LIMIT, lo=1, hi=MAX_ROWS)
        e = self.event_at[eid]
        out = {"event": self._event(e), "dir": direction, "depth": depth, "causes": self.causes is not None,
               "note": self.causes_note}
        if self.causes is None:
            return {**out, "events": [], "edges": [], "truncated": False}
        # Each direction walks on its own (what one visited never stops the other), and the two are merged: an event
        # both reach keeps its nearer distance, the back one on a tie. Then the edges are cut to `limit`, earliest first.
        edges, hops, cut = set(), {e: 0}, False
        for back in ([True] if direction == "back" else [False] if direction == "fwd" else [True, False]):
            es, hs = set(), {e: 0}
            cut = self._walk(e, back, depth, limit, es, hs) or cut
            edges |= es
            for x, h in hs.items():
                if x not in hops or abs(h) < abs(hops[x]):
                    hops[x] = h
        if len(edges) > limit:   # and the events: the start and the kept edges' ends, so each listed has its edge
            edges, cut = set(sorted(edges, key=lambda c: (self.causes["at"][c], c))[:limit]), True
            keep = {e} | {self.causes[k][c] for c in edges for k in ("from", "to")}
            hops = {x: h for x, h in hops.items() if x in keep}
        ev = self.dflow["events"]
        order = sorted(hops, key=lambda x: (hops[x], ev["cycle"][x], x))
        return {**out, "events": [{**self._event(x), "hops": hops[x]} for x in order],
                "edges": [self._cause(c) for c in sorted(edges, key=lambda c: (self.causes["at"][c], c))],
                "truncated": cut}

    def _reach(self, e, back):
        """Every row reached from `e` along the data edges in (`back`) or out, `e` included."""
        C = self.causes
        data = CAUSE_KINDS.index("data")
        seen, todo = {e}, [e]
        while todo:
            x = todo.pop()
            for c in (self.cause_in if back else self.cause_out)[x]:
                if C["kind"][c] != data:
                    continue
                y = C["from" if back else "to"][c]
                if y not in seen:
                    seen.add(y)
                    todo.append(y)
        return seen

    def _bubble(self, x):
        """The event's bubble, or None: its last gate an order or credit one while every data gate it has opened
        earlier, so it waited on the machine, not its data. Its cost is the wait after its data was ready."""
        C, ev = self.causes, self.dflow["events"]
        data, last_kinds, ready = CAUSE_KINDS.index("data"), set(), []
        for c in self.cause_in[x]:
            if C["kind"][c] == data:
                ready.append(C["at"][c])
            if C["last"][c]:
                last_kinds.add(C["kind"][c])
        if not ready or data in last_kinds or not last_kinds:
            return None
        cost = ev["cycle"][x] - max(ready)
        if cost <= 0:
            return None
        held = next(c for c in self.cause_in[x] if C["last"][c])
        return {"event": ev["id"][x], "kind": CAUSE_KINDS[C["kind"][held]], "gate": GATES[C["gate"][held]],
                "by": ev["id"][C["from"][held]], "cost_ps": cost}

    def chains(self, q):
        """Every result tile's chain (§3.4): a DRAIN or COMBINE into L2, the Combiner's write of a command's result.
        Back: every operand reaches DRAM, so each event the data edges end at, walked back, is a DMA Load. Forward:
        the result reaches L3 (an event writing its tile there), and a result the program stores (a store step of its
        tile) reaches its DMA Store. And each event of the chain its data was
        ready for but an order or credit gate held: a bubble, with its cost. Incomplete chains first."""
        if self.dflow is None:
            raise BadQuery("the run recorded no transactions")
        limit = _int(q, "limit", DEFAULT_LIMIT, lo=1, hi=MAX_ROWS)
        if self.causes is None:
            return {"causes": False, "note": self.causes_note, "results": [], "complete": 0, "incomplete": 0,
                    "bubbles": 0, "truncated": False}
        D, ev = self.dflow, self.dflow["events"]
        kinds, layers = D["kinds"], D["layers"]
        k = lambda name: kinds.index(name) if name in kinds else None   # noqa: E731
        lay = lambda name: layers.index(name) if name in layers else None   # noqa: E731
        results = [x for x in range(D["n"]) if ev["kind"][x] in (k("DRAIN"), k("COMBINE")) and ev["dst"][x] == lay("l2")]
        dma, dram, l3 = k("DMA"), lay("dram"), lay("l3")
        # What the program stores, from its store steps: not from the Store events, so a Store the record lacks
        # leaves its result's chain incomplete instead of making the result look unstored.
        S, sk = D["steps"], D["step_kinds"]
        store = sk.index("store") if "store" in sk else None
        stored = {S["tile"][a] for a in range(D["ns"]) if S["kind"][a] == store and S["tile"][a] != NONE32}
        data = CAUSE_KINDS.index("data")
        out, bubbles = [], set()
        for r in results:
            back = self._reach(r, True)
            # Where the data edges end: an event with none in. Complete only at a DMA Load from DRAM.
            ends = [x for x in back if not any(self.causes["kind"][c] == data for c in self.cause_in[x])]
            loads = {x for x in ends if ev["kind"][x] == dma and ev["src"][x] == dram}
            missing = sorted(set(ends) - loads, key=lambda x: (ev["cycle"][x], x))
            # And every event walked back must descend from an end: a branch that loops with no end (a cycle) reaches
            # none, though another branch's Load ends the walk. Forward from the ends, within the walk; the events no
            # end reaches are the loop (with no end at all, the whole walk, the result included).
            fed, todo = set(ends), list(ends)
            while todo:
                x = todo.pop()
                for c in self.cause_out[x]:
                    y = self.causes["to"][c]
                    if self.causes["kind"][c] == data and y in back and y not in fed:
                        fed.add(y)
                        todo.append(y)
            missing = sorted(set(missing) | (back - fed), key=lambda x: (ev["cycle"][x], x))
            fwd = self._reach(r, False)
            by_time = lambda xs: sorted(xs, key=lambda x: (ev["cycle"][x], x))   # noqa: E731
            # Its own tile's L3 write and Store: not another result's, which its data may go on to feed. An untiled
            # result names no tile of its own, so it reaches neither, and is not complete.
            tile = ev["tile"][r]
            is_stored = tile != NONE32 and tile in stored
            reaches_dram = tile != NONE32 and any(ev["kind"][x] == dma and ev["dst"][x] == dram and ev["tile"][x] == tile
                                                  for x in fwd)
            reaches_l3 = tile != NONE32 and any(ev["dst"][x] == l3 and ev["tile"][x] == tile for x in fwd)
            bs = [b for b in (self._bubble(x) for x in sorted(back | fwd, key=lambda x: (ev["cycle"][x], x))) if b]
            bubbles.update(b["event"] for b in bs)   # one wait, though several results' chains pass it
            ok = not missing and reaches_l3 and (reaches_dram or not is_stored)
            # Forward, where it stops short: the events its data edges end at, when they reach no L3 write or no Store.
            short = [] if reaches_l3 and (reaches_dram or not is_stored) else \
                by_time(x for x in fwd if not any(self.causes["kind"][c] == data for c in self.cause_out[x]))
            out.append({"event": self._event(r), "complete": ok, "back_events": len(back),
                        "missing": [{**self._event(x), "dir": "back"} for x in missing] +
                                   [{**self._event(x), "dir": "fwd"} for x in short],
                        "stored": is_stored, "reaches_l3": reaches_l3, "reaches_dram": reaches_dram, "bubbles": bs})
        out.sort(key=lambda x: (x["complete"], x["event"]["t0_ps"], x["event"]["id"]))
        n_ok = sum(1 for x in out if x["complete"])
        return {"causes": True, "note": None, "results": out[:limit], "complete": n_ok, "incomplete": len(out) - n_ok,
                "bubbles": len(bubbles), "truncated": len(out) > limit}

    # ------------------------------------------------------------------ the map's window
    def totals(self, q):
        """Every block's subtree counts over [t0, t1), components and links apart, as lists in COUNTS'
        order (None: the subtree has none of that part). The level is chosen as xue() chooses it for
        `bins` (default 256), and the window is widened to whole bins, which the reply gives."""
        t0, t1 = self.window(q)
        want = _int(q, "bins", 256, lo=1, hi=MAX_BINS)
        level = 0
        for k in range(self.n_levels - 1, -1, -1):
            w = self.bin_ps << k
            if (t1 + w - 1) // w - t0 // w >= want:
                level = k
                break
        w = self.bin_ps << level
        b0, b1 = t0 // w, (t1 + w - 1) // w
        if b1 - b0 > MAX_BINS:
            raise BadQuery(f"the window needs {b1 - b0} bins at the finest level; narrow it")
        L = self.level(level)
        clock = {dom: self._clock(level, dom, b0, b1) for dom in range(len(self.domains))}
        per = {}   # resource -> its counts over the window; every resource, a row or none (idle)
        for r in range(len(self.resources)):
            tot = dict.fromkeys(COUNTS, 0)
            tot["cycles"] = clock[self.domain_of[r]]
            span = L["_span"].get(r)
            if span is not None:
                lo = bisect.bisect_left(L["bin"], b0, span[0], span[1])
                hi = bisect.bisect_left(L["bin"], b1, lo, span[1])
                for c in ROW_COUNTS:
                    tot[c] = sum(L[c][i] for i in range(lo, hi))
            tot["idle"] = self._idle(tot)
            per[r] = [tot[c] for c in COUNTS]
        n = len(COUNTS)
        comp = [None] * len(self.blocks)
        link = [None] * len(self.blocks)
        for b in reversed(self.order):   # children before their parents
            for r in self.own[b]:
                part = link if self.resources[r]["link"] else comp
                if part[b] is None:
                    part[b] = [0] * n
                for i, v in enumerate(per.get(r, ())):
                    part[b][i] += v
            for c in self.children[b]:
                for part in (comp, link):
                    if part[c] is not None:
                        if part[b] is None:
                            part[b] = [0] * n
                        for i in range(n):
                            part[b][i] += part[c][i]
        return {"t0_ps": b0 * w, "t1_ps": b1 * w, "level": level, "bin_width_ps": w, "counts": list(COUNTS),
                "blocks": {self.blocks[b]["id"]: {"components": comp[b], "links": link[b]}
                           for b in range(len(self.blocks))}}


# ---------------------------------------------------------------------- two runs
def compare(a, b, q):
    """Two runs of one program side by side (docs/plans/debug-server-hierarchy-views.md §3.6): their
    transactions joined by identity (MachineRun.identities), as pairs with each run's times, and the
    transactions only one of them has. The blocks' counts are each run's own windows (totals, xue),
    since a block is the same id in both.

    Transactions join only between runs of one program: the same program text, so a step names the
    same action in both. Otherwise `same_program` is false, `why` says so, and nothing is joined.

    node= (and own=) keeps the transactions on that subtree's lanes, in either run: a pair whose two
    lanes differ is kept when either is under it. A run that lacks the node has no lanes under it;
    BadQuery when neither has it. limit= bounds the pairs and each one-sided list."""
    for side, r in (("A", a), ("B", b)):
        if r.dflow is None:
            raise BadQuery(f"run {side} recorded no transactions")
    node, own = q.get("node") or None, _own(q)
    limit = _int(q, "limit", DEFAULT_LIMIT, lo=1, hi=MAX_ROWS)
    out = {"node": node, "own": own, "end_ps": [a.end_ps, b.end_ps], "same_program": False, "why": None,
           "matched": None, "only_a": None, "only_b": None, "by_kind": None, "pairs": None, "only": None,
           "truncated": False}
    if a.dflow["lines"] != b.dflow["lines"] or a.dflow["ns"] != b.dflow["ns"]:
        out["why"] = "the runs are of different programs: their transactions cannot be joined"
        return out
    out["same_program"] = True
    if node is not None and node not in a.block_at and node not in b.block_at:
        raise BadQuery(f"no block {node!r} in either run")
    la = set(a.lanes(node, own)) if node is None or node in a.block_at else set()
    lb = set(b.lanes(node, own)) if node is None or node in b.block_at else set()
    ia, ib = a.identities(), b.identities()
    at_b = {k: e for e, k in enumerate(ib)}
    ea, eb = a.dflow["events"], b.dflow["events"]
    matched, only_a, joined = [], [], set()
    for e, k in enumerate(ia):
        f = at_b.get(k)
        if f is None:
            if ea["lane"][e] in la:
                only_a.append(e)
            continue
        joined.add(f)
        if ea["lane"][e] in la or eb["lane"][f] in lb:
            matched.append((e, f))
    only_b = [f for f in range(b.dflow["n"]) if f not in joined and eb["lane"][f] in lb]
    by_kind = {}
    for e, f in matched:
        s = by_kind.setdefault(ia[e][0], {"matched": 0, "only_a": 0, "only_b": 0, "a_ps": 0, "b_ps": 0})
        s["matched"] += 1
        s["a_ps"] += ea["end"][e] - ea["cycle"][e]
        s["b_ps"] += eb["end"][f] - eb["cycle"][f]
    for side, rows, ids in (("only_a", only_a, ia), ("only_b", only_b, ib)):
        for e in rows:
            by_kind.setdefault(ids[e][0], {"matched": 0, "only_a": 0, "only_b": 0, "a_ps": 0, "b_ps": 0})[side] += 1
    matched.sort(key=lambda p: (ea["cycle"][p[0]], p[0]))
    only_a.sort(key=lambda e: (ea["cycle"][e], e))
    only_b.sort(key=lambda f: (eb["cycle"][f], f))
    out.update(matched=len(matched), only_a=len(only_a), only_b=len(only_b), by_kind=by_kind,
               truncated=max(len(matched), len(only_a), len(only_b)) > limit)

    def pair(e, f):
        kind, step, tile, row, beat, _ = ia[e]
        return {"kind": kind, "step": step, "tile_name": tile, "row": row, "beat": beat,
                "a": a._event(e), "b": b._event(f)}
    out["pairs"] = [pair(e, f) for e, f in matched[:limit]]
    out["only"] = {"a": [a._event(e) for e in only_a[:limit]], "b": [b._event(f) for f in only_b[:limit]]}
    return out


# ---------------------------------------------------------------------- the runs' cache
CACHED_RUNS = 8   # the runs kept read, the most recently used
_cache = collections.OrderedDict()   # run directory -> (version, MachineRun or its error's message), oldest first
_lock = threading.Lock()   # one load at a time: a view's first requests come together, and each would read it


def open_run(root, run_id):
    """The machine run `run_id` names under `root` (a run directory with a kpu-run run.json and a
    .xue artifact), read once per version of its run.json. None when there is no such run;
    Unreadable when it cannot be read."""
    if not isinstance(run_id, str) or "\0" in run_id or run_id.startswith(("/", "\\")) or ".." in Path(run_id).parts:
        return None
    d = Path(root) / run_id
    rj = d / "run.json"
    if rj.is_symlink() or not core.inside(root, d) or not rj.is_file():
        return None
    version = core._version(rj)
    key = str(d.resolve())
    with _lock:
        hit = _cache.get(key)
        if hit is None or hit[0] != version:
            m = core._json(rj)
            if m is None or not isinstance(m, dict):   # a run.json, unreadable (#685): not "no run"
                hit = (version, f"{rj}: not a JSON object")
            elif m.get("format") != "kpu-run":
                return None
            else:
                try:
                    hit = (version, MachineRun(d, m))
                except Unreadable as e:
                    hit = (version, str(e))   # the message: a fresh exception each time (#685)
            _cache[key] = hit
        _cache.move_to_end(key)
        while len(_cache) > CACHED_RUNS:
            _cache.popitem(last=False)
    if isinstance(hit[1], str):
        raise Unreadable(hit[1])
    return hit[1]
