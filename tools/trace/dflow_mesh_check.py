#!/usr/bin/env python3
"""Check a .dflow version 7 or 8 record of a program bound to a mesh (dcsp) (docs/plans/dflow-v7-level2.md).

dflow_check.py hands such a bundle here. Exit 0 when every check holds, 1 on a violation, 2 when the
bundle cannot be read: the contract of the other checkers.

    M7  manifest        version 7's lists (layers, event_kinds, processes, step_kinds) verbatim; time in
                        ps with its clocks and end; every lane names a block
    E1  references      every event's kind, lane, tile, action, parent, process and layers in range;
                        its layers the ones its kind moves between
    E2  identities      no two events share (kind, tile, src, dst, src_addr, dst_addr, action, row, beat)
    E3  sub-events      a DMA_ROW or INDEX is a child of a DMA, inside its time; a row event's row is set
    T   time            cycle <= end <= the run's end_ps
    E5  the join        an event's action is a step of a kind that kind carries out, of its tile (a call's
                        step names its result: a COMBINE's tile; a VECTOR or STREAM moves an operand); a stream's
                        STREAM moves l2 -> l1, a pass's l1 -> l1, and a collect's DRAIN l1 -> l2 (#962)
    E6  lanes           (with --structure) every lane's block is in the structure record, and runs only
                        the kinds its block's kind can (a block kind not listed in RUNS runs none)
    E8  roles           every step's process is its kind's: a load or store a DMA engine's, a push, feed or drain a
                        BlockMover's, a call the compute fabric's, a stream the Streamer's, a collect the Combiner's
                        (#962: a csp 2 program names them so)
    E7  values          (with manifest `values`, §2.7) values per-operand, actual only; every snapshot's
                        tile, step and layer in range, its shape its tile's, its bytes inside elements.bin;
                        every operand tile but a temp one has one final, in DRAM; cut_at a step past every
                        step snapshot
    C1  causes          (version 8, #1023) cause_kinds and gates verbatim; `causes` a boolean, and no rows when it is
                        false; every cause names two events, not one; its kind's gates only (data: a, b, init, halo,
                        slot, data, lane; credit: credit, slot, buffer; order: order, interval, drain); a gate once
                        per event, but a pass's lane once per opener; its opener started no later than it opened, and
                        it opened no later than its waiter ended; a `last` gate opened as its waiter started; an
                        operand's writer (an a, b, init or halo data cause) wrote into L2; every STREAM or VECTOR that
                        reads L2 names the writer of its A operand, an event of the command's own tile (a command's
                        tile is its A operand's); and (a record whose gates name `lane`, step 5) a lane cause runs from
                        a STREAM into L1 to a pass, a STREAM from L1, and every pass names one. The gates are version
                        8's, or the list before `lane` was appended
    R1  residencies     (version 8 with manifest `residencies`, #1023 step 4b) `residencies` a boolean; every
                        residency's lane, tile, writer and reader in range, its layer l3 or l2; it arrives no later
                        than it is ready, and is ready no later than its release; a slot of a lane holds one tile at a
                        time (a residency held to the end is the slot's last); its writer wrote into its layer, with
                        its tile, and its reader read from its layer
    P1  preloads        (manifest `preloads`, #1057) a list of {tile, node, slot, reads}, each an unsigned integer, its
                        tile in range, no slot twice; with residencies, each preload's L3 slot holds its tile from 0,
                        written by no event (the harness placed it), and every L3 residency no event wrote is a
                        declared preload's
"""

import argparse
import array
import json
import re
import sys
from pathlib import Path

LAYERS = ["dram", "l3", "l2", "acc", "l1", "vec"]
EVENT_KINDS = ["DMA", "BLOCK_MOVE", "STREAM", "COMPUTE", "DRAIN", "CREDIT", "TOKEN", "BM_ROW", "STR_ROW", "DRAIN_ROW",
               "MESH", "VECTOR", "COMBINE", "DMA_ROW", "INDEX"]
PROCESSES = ["dma", "bm", "str", "cf", "cmb"]
STEP_KINDS = ["load", "push", "feed", "drain", "store", "call", "stream", "collect"]
# The lists a record written before #962 carries: no Combiner process, no stream or collect step. Still version 7's.
BEFORE_L1 = {"processes": ["dma", "bm", "str", "cf"], "step_kinds": ["load", "push", "feed", "drain", "store", "call"]}
# E8: the process each step kind belongs to (the lists' positions are the record's indices; BEFORE_L1's are a prefix).
ROLE = {"load": "dma", "store": "dma", "push": "bm", "feed": "bm", "drain": "bm", "call": "cf", "stream": "str",
        "collect": "cmb"}
# Version 8's causes (dflow_mesh.hpp; cycle/cause.hpp), and the gates each kind opens.
CAUSE_KINDS = ["data", "credit", "order"]
# `lane` (step 5) is appended: a record written before it carries the gates before it, numbered as these are.
GATES = ["order", "interval", "a", "b", "init", "halo", "slot", "drain", "buffer", "credit", "data", "lane"]
KIND_GATES = {"data": {"a", "b", "init", "halo", "slot", "data", "lane"}, "credit": {"credit", "slot", "buffer"},
              "order": {"order", "interval", "drain"}}
CAUSE_SCHEMA = {"causes": {"from": "u64", "to": "u64", "kind": "u8", "gate": "u8", "last": "u8", "at": "u64"}}
RESIDENCY_SCHEMA = {"residencies": {"lane": "u32", "slot": "u32", "tile": "u32", "layer": "u8", "arrive": "u64",
                                    "ready": "u64", "release": "u64", "writer": "u64", "reader": "u64"}}
NONE8, NONE32, NONE64 = 0xFF, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF
DTYPES = {"u8": ("B", 1), "u32": ("I", 4), "u64": ("Q", 8)}
L = {n: i for i, n in enumerate(LAYERS)}
K = {n: i for i, n in enumerate(EVENT_KINDS)}

# Each kind's (src, dst) layers (None: no layer); a sub-event's are its parent's.
EDGES = {
    "DMA": {(L["dram"], L["l3"]), (L["l3"], L["dram"])},
    "BLOCK_MOVE": {(L["l3"], L["l2"]), (L["l2"], L["l3"])},
    "STREAM": {(L["l2"], L["l1"]), (L["l1"], L["l1"])},   # a pass (#962): its held lanes, through the array
    "COMPUTE": {(L["l1"], L["acc"])},
    "DRAIN": {(L["acc"], L["l2"]), (L["acc"], L["l3"]), (L["l1"], L["l2"])},   # a collect's: a receiver into L2
    "MESH": {(L["l3"], L["l3"])},
    "VECTOR": {(L["l2"], L["vec"])},
    "COMBINE": {(L["vec"], L["l2"])},
    "INDEX": {(L["dram"], NONE8)},
}
# The kinds that carry out a step once (E2: one data step is one event): a load, store, push, feed or drain
# moves one tile, and a call has one result (COMBINE) and one drain (DRAIN). A call carries one STREAM or
# VECTOR per operand, so those two are exempt.
ONE_PER_STEP = {"DMA", "MESH", "BLOCK_MOVE", "COMBINE", "DRAIN"}
SUB = {"DMA_ROW": "DMA", "INDEX": "DMA", "BM_ROW": "BLOCK_MOVE", "STR_ROW": "STREAM", "DRAIN_ROW": "DRAIN"}
# The step kinds an event kind carries out (E5).
CARRIES = {"DMA": {"load", "store"}, "MESH": {"push"}, "BLOCK_MOVE": {"feed", "drain"},
           "STREAM": {"call", "stream"}, "VECTOR": {"call"}, "COMBINE": {"call"}, "COMPUTE": {"call"},
           "DRAIN": {"call", "collect"}}
# A step's direction fixes its edge (E5): a load moves dram -> l3, a store l3 -> dram, a feed l3 -> l2,
# and a drain l2 -> l3 (run_distributed.hpp's lowering).
STEP_DIRECTION = {"load": (L["dram"], L["l3"]), "store": (L["l3"], L["dram"]),
                  "feed": (L["l3"], L["l2"]), "drain": (L["l2"], L["l3"])}
# The L1 stations' steps (#962) fix theirs too: a stream's STREAM moves one L2 row into a lane, l2 -> l1, and a
# collect's DRAIN is the Combiner's write of a receiver's tile, l1 -> l2. A pass's STREAM (l1 -> l1) is a call's.
L1_DIRECTION = {("STREAM", "stream"): (L["l2"], L["l1"]), ("DRAIN", "collect"): (L["l1"], L["l2"])}
L1_ONLY = {("STREAM", (L["l1"], L["l1"])): "call", ("DRAIN", (L["l1"], L["l2"])): "collect"}
# The kinds a structure record block of each kind runs (E6).
RUNS = {"dma_engine": {"DMA", "DMA_ROW", "INDEX"}, "block_mover": {"MESH", "BLOCK_MOVE", "BM_ROW"},
        "streamer": {"STREAM", "VECTOR", "STR_ROW"}, "combiner": {"COMBINE", "DRAIN", "DRAIN_ROW"},
        "pe_array": {"COMPUTE"}}
# The value tables (§2.7), read when the manifest names `values`.
VALUE_SCHEMA = {
    "snapshots": {"step": "u64", "first": "u64", "tile": "u32", "height": "u32", "width": "u32", "role": "u8",
                  "layer": "u8", "node": "u32", "slot": "u32"},
    "elements": {"b": "u8"},
}
# Each element type's bytes (the format's list, shared-tile-flow-record.md §7.1).
ELEMENT_BYTES = {"int8": 1, "int32": 4, "fp32": 4, "fp16": 2, "bf16": 2, "fp8_e4m3": 1, "fp8_e5m2": 1}
SCHEMA = {
    "tiles": {"operand": "u32", "ti": "u32", "tj": "u32"},
    "steps": {"kind": "u8", "process": "u8", "node": "u32", "tile": "u32", "line": "u32"},
    "events": {"id": "u64", "parent": "u64", "action": "u64", "src_addr": "u64", "dst_addr": "u64", "tile": "u32",
               "lane": "u32", "row": "u32", "beat": "u32", "kind": "u8", "process": "u8", "src": "u8", "dst": "u8",
               "cycle": "u64", "end": "u64"},
}


class Unreadable(Exception):
    pass


VERSIONS = (7, 8)   # 8 adds the causes (C1), and step 4b the residencies (R1)


def is_mesh_record(m):
    return isinstance(m, dict) and m.get("version") in VERSIONS and isinstance(m.get("program"), dict) \
        and m["program"].get("form") == "dcsp"


def load(path):
    path = Path(path)
    try:
        m = json.loads((path / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        raise Unreadable(f"{path}/manifest.json: {e}")
    if not is_mesh_record(m) or m.get("format") != "kpu-dflow":   # is_mesh_record checks it is an object first
        raise Unreadable(f"{path} is not a .dflow version 7 or 8 record of a mesh (dcsp) program")
    # Every manifest field the checks read has its type checked here or in check(): a malformed bundle is
    # unreadable (exit 2) or a violation (exit 1), never a traceback.
    if not isinstance(m.get("tables"), dict):
        raise Unreadable("tables is not an object")
    T = {}
    schemas = dict(SCHEMA)
    if m.get("values") is not None:
        if not isinstance(m.get("values"), dict):
            raise Unreadable("values is not an object")
        schemas.update(VALUE_SCHEMA)
    if m.get("version") == 8:
        schemas.update(CAUSE_SCHEMA)
        if "residencies" in m:   # step 4b's: a version 8 record without the key has none
            if type(m["residencies"]) is not bool:
                raise Unreadable(f"residencies is {m['residencies']!r}, not a boolean")
            if m["residencies"]:
                schemas.update(RESIDENCY_SCHEMA)
    for name, schema in schemas.items():
        t = m["tables"].get(name)
        if not isinstance(t, dict) or not isinstance(t.get("file"), str) or not isinstance(t.get("columns"), list):
            raise Unreadable(f"no table {name}")
        rows = t.get("rows")
        if type(rows) is not int or rows < 0:
            raise Unreadable(f"{name}.rows malformed")
        f = t["file"]   # a file of the bundle: a bare name, inside it once resolved (the debug server runs this, #390 step 5b)
        if f in ("", ".", "..") or any(ch in f for ch in "/\\:\0"):
            raise Unreadable(f"{name}: its file {f!r} is not a file of the bundle")
        try:
            if (path / f).resolve().parent != path.resolve():
                raise Unreadable(f"{name}: its file {f!r} leaves the bundle")
            blob = (path / f).read_bytes()
        except (OSError, RuntimeError) as e:   # RuntimeError: a link loop, before Python 3.13
            raise Unreadable(f"{name}: {e}")
        cols = {}
        for c in t["columns"]:
            if not isinstance(c, dict) or not isinstance(c.get("name"), str) or not isinstance(c.get("dtype"), str):
                raise Unreadable(f"{name}: malformed column {c!r}")
            if c["name"] == "rows" or c["name"] in cols:   # "rows" is the table's row count (#679)
                raise Unreadable(f"{name}: column {c['name']!r} is reserved or repeated")
            code, size = DTYPES.get(c.get("dtype"), (None, None))
            if code is None:
                raise Unreadable(f"{name}.{c.get('name')}: dtype {c.get('dtype')}")
            off = c.get("offset")
            if type(off) is not int or off < 0 or off + rows * size > len(blob):
                raise Unreadable(f"{name}.{c.get('name')} runs past the end of {t['file']}")
            a = array.array(code)
            a.frombytes(blob[off:off + rows * size])
            if sys.byteorder != "little":
                a.byteswap()
            cols[c["name"]] = (c["dtype"], a)
        for col, dtype in schema.items():
            if col not in cols or cols[col][0] != dtype:
                raise Unreadable(f"{name}: no column {col} of {dtype}")
        T[name] = {"rows": rows, **{k: v[1] for k, v in cols.items()}}
    return m, T


OMITTED = object()   # no --structure; a supplied document, even null, is checked (#679)

# The first event a violation's message names ("event 12", "event row 12", "events 3 and 12"), for a reader that
# jumps to it (the occupancy page's invariants panel, #390 step 4c).
EVENT_IN_MESSAGE = re.compile(r"\b(?:event(?: row)?|events) (\d+)")


def message_event(msg):
    """The first event row `msg` names, or None."""
    m = EVENT_IN_MESSAGE.search(msg)
    return int(m.group(1)) if m else None


def check(m, T, structure=OMITTED):
    bad, count = [], {}

    def fail(inv, msg):
        count[inv] = count.get(inv, 0) + 1
        if count[inv] <= 20:
            bad.append((inv, msg))

    # M7
    for key, want in (("layers", LAYERS), ("event_kinds", EVENT_KINDS), ("processes", PROCESSES),
                      ("step_kinds", STEP_KINDS)):
        if m.get(key) != want and not (key in BEFORE_L1 and m.get(key) == BEFORE_L1[key]):
            fail("M7", f"{key} are {m.get(key)!r}, not version 7's {want!r}")
    # The record's own lists bound its references: a record written before #962 names no stream, collect or Combiner
    # (CodeRabbit, local review of 4c). A list M7 refused bounds them as version 7's does.
    n_kinds = len(m["step_kinds"]) if m.get("step_kinds") == BEFORE_L1["step_kinds"] else len(STEP_KINDS)
    n_procs = len(m["processes"]) if m.get("processes") == BEFORE_L1["processes"] else len(PROCESSES)
    time = m.get("time") if isinstance(m.get("time"), dict) else {}
    if time.get("unit") != "ps" or not isinstance(time.get("clocks"), list) or type(time.get("end_ps")) is not int:
        fail("M7", "time is not {unit ps, clocks, end_ps}")
    lanes = m.get("lanes")
    if not isinstance(lanes, list):
        fail("M7", f"lanes is {type(lanes).__name__}, not a list")
        lanes = []
    for i, ln in enumerate(lanes):
        if not isinstance(ln, dict) or not isinstance(ln.get("block"), str) or not ln["block"]:
            fail("M7", f"lane {i} names no block")
    end_ps = time.get("end_ps") if type(time.get("end_ps")) is int else None   # None: M7 reported, T skipped

    E, S, TL = T["events"], T["steps"], T["tiles"]
    ne, ns, nt = E["rows"], S["rows"], TL["rows"]
    operands = m.get("operands")
    if not isinstance(operands, list):
        fail("M7", f"operands is {type(operands).__name__}, not a list")
        operands = []
    nops = len(operands)
    for i, o in enumerate(operands):
        r = o.get("tile_rows") if isinstance(o, dict) else None
        if type(r) is not int or r <= 0:
            fail("M7", f"operand {i}'s tile_rows is {r!r}, not a positive count")   # E3's row bound reads it
    for t in range(nt):
        if TL["operand"][t] >= nops:
            fail("E1", f"tile {t} names operand {TL['operand'][t]}; there are {nops}")
    for s in range(ns):
        if S["kind"][s] >= n_kinds or S["process"][s] >= n_procs:
            fail("E1", f"step {s}'s kind or process is out of range")
        elif PROCESSES[S["process"][s]] != ROLE[STEP_KINDS[S["kind"][s]]]:
            kind = STEP_KINDS[S["kind"][s]]
            fail("E8", f"step {s} is a {kind} by {PROCESSES[S['process'][s]]}; a {kind} is {ROLE[kind]}'s")
        if S["tile"][s] != NONE32 and S["tile"][s] >= nt:
            fail("E1", f"step {s} names tile {S['tile'][s]}; there are {nt}")
    seen = {}
    seen_step = {}

    def tile_rows(t):
        """The tile's operand's tile_rows, or None when the tile or its operand cannot say (E1 or M7 reported it)."""
        if t == NONE32 or t >= nt or TL["operand"][t] >= nops:
            return None
        o = operands[TL["operand"][t]]
        r = o.get("tile_rows") if isinstance(o, dict) else None
        return r if type(r) is int and r > 0 else None
    for e in range(ne):
        k = E["kind"][e]
        if E["id"][e] != e:
            fail("E1", f"event row {e} has id {E['id'][e]}")
        if k >= len(EVENT_KINDS):
            fail("E1", f"event {e} has kind {k}; there are {len(EVENT_KINDS)}")
            continue
        kind = EVENT_KINDS[k]
        if E["lane"][e] >= len(lanes):
            fail("E1", f"event {e} names lane {E['lane'][e]}; there are {len(lanes)}")
        if E["tile"][e] != NONE32 and E["tile"][e] >= nt:
            fail("E1", f"event {e} names tile {E['tile'][e]}; there are {nt}")
        if E["action"][e] != NONE64 and E["action"][e] >= ns:
            fail("E1", f"event {e} names action {E['action'][e]}; there are {ns} steps")
        if E["parent"][e] != NONE64 and E["parent"][e] >= ne:
            fail("E1", f"event {e} names parent {E['parent'][e]}; there are {ne} events")
        if E["process"][e] != NONE8 and E["process"][e] >= n_procs:
            fail("E1", f"event {e} names process {E['process'][e]}")
        edge = (E["src"][e], E["dst"][e])
        bad_layer = [x for x in edge if x != NONE8 and x >= len(LAYERS)]
        if bad_layer:
            fail("E1", f"event {e} ({kind}) names layer {bad_layer[0]}; there are {len(LAYERS)}")
            edge_ok = True   # reported; the kind's edges cannot be judged
        elif kind in SUB and E["parent"][e] != NONE64 and E["parent"][e] < ne:
            p = E["parent"][e]
            # An INDEX reads the index table (dram -> none), never its DMA's edge; the other sub-events take
            # their parent's (#679).
            edge_ok = edge in EDGES["INDEX"] if kind == "INDEX" else edge == (E["src"][p], E["dst"][p])
        else:
            edge_ok = edge in EDGES.get(kind, {edge})
        if not edge_ok:
            fail("E1", f"event {e} ({kind}) moves {edge}, not between the layers its kind does")
        key = (k, E["tile"][e], E["src"][e], E["dst"][e], E["src_addr"][e], E["dst_addr"][e], E["action"][e],
               E["row"][e], E["beat"][e])
        if key in seen:
            fail("E2", f"events {seen[key]} and {e} share an identity")
        seen[key] = e
        if kind in ONE_PER_STEP and E["action"][e] != NONE64:
            skey = (k, E["action"][e])   # whatever its row or beat: the step happens once
            if skey in seen_step:
                fail("E2", f"events {seen_step[skey]} and {e} ({kind}) both carry out step {E['action'][e]}")
            seen_step[skey] = e
        if E["cycle"][e] > E["end"][e] or (end_ps is not None and E["end"][e] > end_ps):
            fail("T", f"event {e} runs [{E['cycle'][e]}, {E['end'][e]}], outside [0, {end_ps}] or backwards")
        if kind in SUB:
            p = E["parent"][e]
            if p == NONE64 or p >= ne or E["kind"][p] >= len(EVENT_KINDS) or EVENT_KINDS[E["kind"][p]] != SUB[kind]:
                fail("E3", f"event {e} ({kind}) is not the child of a {SUB[kind]}")
            elif not (E["cycle"][p] <= E["cycle"][e] and E["end"][e] <= E["end"][p]):
                fail("E3", f"event {e} ({kind}) runs outside its parent {p}")
            if kind != "INDEX" and E["row"][e] == NONE32:
                fail("E3", f"event {e} ({kind}) names no row")
            elif kind != "INDEX":
                t = E["tile"][e] if E["tile"][e] != NONE32 else (E["tile"][p] if p != NONE64 and p < ne else NONE32)
                tr = tile_rows(t)
                if tr is not None and E["row"][e] >= tr:
                    fail("E3", f"event {e} ({kind}) names row {E['row'][e]}; its tile {t} has {tr}")
        a = E["action"][e]
        if kind in CARRIES and a != NONE64 and a < ns:
            sk = STEP_KINDS[S["kind"][a]] if S["kind"][a] < len(STEP_KINDS) else "?"
            if sk not in CARRIES[kind]:
                fail("E5", f"event {e} ({kind}) joins step {a}, a {sk}")
            elif (kind in ("DMA", "BLOCK_MOVE") and sk in STEP_DIRECTION and edge != STEP_DIRECTION[sk]) or \
                    ((kind, sk) in L1_DIRECTION and edge != L1_DIRECTION[(kind, sk)]) or \
                    ((kind, edge) in L1_ONLY and sk != L1_ONLY[(kind, edge)]):
                fail("E5", f"event {e} ({kind}) moves {LAYERS[edge[0]] if edge[0] < len(LAYERS) else edge[0]} -> "
                           f"{LAYERS[edge[1]] if edge[1] < len(LAYERS) else edge[1]}, against its {sk} step {a}")
            # A call's step names its result: a COMBINE writes it; a VECTOR, STREAM or COMPUTE moves an operand.
            elif E["tile"][e] != NONE32 and S["tile"][a] != NONE32 and kind not in ("VECTOR", "STREAM", "COMPUTE") \
                    and E["tile"][e] != S["tile"][a]:
                fail("E5", f"event {e} ({kind}) moves tile {E['tile'][e]}, its step {a} tile {S['tile'][a]}")
    if structure is not OMITTED:
        blocks = structure.get("blocks") if isinstance(structure, dict) else None
        if not isinstance(blocks, list):
            fail("E6", "the structure record has no list of blocks")
            blocks = []
        kinds = {}
        for j, b in enumerate(blocks):
            if isinstance(b, dict) and isinstance(b.get("id"), str) and isinstance(b.get("kind"), str):
                kinds[b["id"]] = b["kind"]
            else:
                fail("E6", f"the structure record's block {j} is not an object with a string id and kind")
        used = {}
        for e in range(ne):
            if E["lane"][e] < len(lanes) and E["kind"][e] < len(EVENT_KINDS):
                used.setdefault(E["lane"][e], set()).add(EVENT_KINDS[E["kind"][e]])
        for i, ln in enumerate(lanes):
            b = ln.get("block") if isinstance(ln, dict) else None
            if not isinstance(b, str):
                continue   # M7 reported it
            if b not in kinds:
                fail("E6", f"lane {i}'s block {b!r} is not in the structure record")
                continue
            allowed = RUNS.get(kinds[b], set())   # a block kind not listed runs no event kinds
            for k in sorted(used.get(i, ())):
                if k not in allowed:
                    fail("E6", f"lane {i} ({b}, a {kinds[b]}) runs {k}")
    # E7
    values = m.get("values")
    if values is not None:
        if values.get("format") != "per-operand":
            fail("E7", f"values in format {values.get('format')!r}, not per-operand")
        if values.get("expected") is not False:   # #713's review: L-B's values are the expected ones
            fail("E7", f"values.expected is {values.get('expected')!r}, not false: L-B's values are the expected ones")
        SN, EL = T["snapshots"], T["elements"]
        nbytes = EL["rows"]
        finals = {}
        last_step = -1
        for k in range(SN["rows"]):
            t, st = SN["tile"][k], SN["step"][k]
            if SN["role"][k] != 0:
                fail("E7", f"snapshot {k} is an expected value (role {SN['role'][k]}); L-B's values are the expected ones")
            if t >= nt:
                fail("E7", f"snapshot {k} names tile {t}; there are {nt}")
                continue
            if st != NONE64 and st >= ns:
                fail("E7", f"snapshot {k} names step {st}; there are {ns}")
            if SN["layer"][k] != NONE8 and SN["layer"][k] >= len(LAYERS):
                fail("E7", f"snapshot {k} names layer {SN['layer'][k]}")
            o = operands[TL["operand"][t]] if TL["operand"][t] < nops and isinstance(operands[TL["operand"][t]], dict) else None
            if o is None:
                continue   # E1 or M7 reported it
            element = o.get("element")
            width = ELEMENT_BYTES.get(element) if isinstance(element, str) else None   # a list is unhashable
            if width is None:
                fail("E7", f"snapshot {k}'s operand {o.get('name')!r} has element {o.get('element')!r}, not one the format carries")
                continue
            ints = [o.get(x) for x in ("rows", "cols", "tile_rows", "tile_cols")]
            if not all(type(v) is int and v > 0 for v in ints):
                # #713's review: dimensions that are not positive integers would skip the shape check.
                fail("E7", f"snapshot {k}'s operand {o.get('name')!r} has dimensions {ints}, not positive integers")
                continue
            rows, cols, tr, tc = ints
            r0, c0 = TL["ti"][t] * tr, TL["tj"][t] * tc
            if r0 >= rows or c0 >= cols:   # #713's review: as the C++ reader refuses it
                fail("E7", f"snapshot {k}'s tile {o.get('name')}[{TL['ti'][t]},{TL['tj'][t]}] lies outside its operand")
                continue
            h, w = min(tr, rows - r0), min(tc, cols - c0)
            if (SN["height"][k], SN["width"][k]) != (h, w):
                fail("E7", f"snapshot {k} of {o.get('name')}[{TL['ti'][t]},{TL['tj'][t]}] is {SN['height'][k]}x{SN['width'][k]}, "
                           f"its tile {h}x{w}")
            if SN["first"][k] + SN["height"][k] * SN["width"][k] * width > nbytes:
                fail("E7", f"snapshot {k} runs past the {nbytes} bytes of elements.bin")
            if st == NONE64:
                if SN["layer"][k] != L["dram"]:
                    fail("E7", f"final snapshot {k} is not in DRAM")
                finals[t] = finals.get(t, 0) + 1
            else:
                last_step = max(last_step, st)
        for t in range(nt):
            o = operands[TL["operand"][t]] if TL["operand"][t] < nops and isinstance(operands[TL["operand"][t]], dict) else {}
            if o.get("io") == "temp":
                continue
            if finals.get(t, 0) != 1:
                fail("E7", f"tile {t} ({o.get('name')}[{TL['ti'][t]},{TL['tj'][t]}]) has {finals.get(t, 0)} finals, not one")
        # #713's local review: every tile of a non-temp operand has a final, catalogued or not.
        listed = {(TL["operand"][t], TL["ti"][t], TL["tj"][t]) for t in range(nt)}
        for i, o in enumerate(operands):
            if not isinstance(o, dict) or o.get("io") == "temp":
                continue
            dims = [o.get(x) for x in ("rows", "cols", "tile_rows", "tile_cols")]
            if not all(type(v) is int and v > 0 for v in dims):
                continue   # reported above, for a snapshot of it
            rows, cols, tr, tc = dims
            # By arithmetic, not by enumerating the grid, which a malformed manifest can make huge (#713's review).
            gr, gc = -(-rows // tr), -(-cols // tc)
            inside = {(ti, tj) for (oi, ti, tj) in listed if oi == i and ti < gr and tj < gc}
            missing = gr * gc - len(inside)
            if missing:
                ti, tj = next((a, b) for a in range(gr) for b in range(gc) if (a, b) not in inside)   # within len(inside) + 1 tries
                fail("E7", f"{o.get('name')}[{ti},{tj}] has no final ({missing} of its tiles have none)")
        cut = values.get("cut_at")
        if cut is not None and (type(cut) is not int or cut <= last_step):
            fail("E7", f"cut_at is {cut!r}, not a step past every recorded step ({last_step})")
    if m.get("version") == 8:
        check_causes(m, T, fail)
        if m.get("residencies"):
            check_residencies(m, T, fail)
    if m.get("version") == 8 and (m.get("residencies") or "preloads" in m):
        check_preloads(m, T, fail)
    return bad, count


L3_BLOCK = re.compile(r"(?:^|/)l3\[(\d+)\]$")


def check_preloads(m, T, fail):
    """P1: the tiles the harness placed in L3 before the run (#1057), and the residencies that say so."""
    pls = m.get("preloads", [])
    if not isinstance(pls, list):
        fail("P1", f"preloads is {pls!r}, not a list")
        return
    nt, declared = T["tiles"]["rows"], set()
    for i, p in enumerate(pls):
        keys = ("tile", "node", "slot", "reads")
        if not isinstance(p, dict) or any(type(p.get(k)) is not int or not 0 <= p[k] <= 0xFFFFFFFF for k in keys):
            fail("P1", f"preload {i} is {p!r}, not {{tile, node, slot, reads}} of unsigned 32-bit integers")
            continue
        if p["tile"] >= nt:
            fail("P1", f"preload {i}'s tile {p['tile']} is past the record's {nt}")
            continue
        if (p["node"], p["slot"]) in {(n, s) for (n, s, _) in declared}:
            fail("P1", f"preload {i} names l3[{p['node']}]:{p['slot']}, which another preload names")
        declared.add((p["node"], p["slot"], p["tile"]))
    if not m.get("residencies") or not isinstance(m.get("lanes"), list):
        return
    X, lanes = T["residencies"], m["lanes"]
    placed = set()
    for i in range(X["rows"]):
        if X["layer"][i] != L["l3"] or X["writer"][i] != NONE64 or X["lane"][i] >= len(lanes):
            continue
        blk = lanes[X["lane"][i]].get("block", "") if isinstance(lanes[X["lane"][i]], dict) else ""
        mt = L3_BLOCK.search(blk) if isinstance(blk, str) else None   # M7 reports a block that is not a string
        key = (int(mt.group(1)) if mt else None, X["slot"][i], X["tile"][i])
        if key not in declared or X["arrive"][i] != 0 or X["ready"][i] != 0:   # ready at 0 too (CodeRabbit on #1061)
            fail("P1", f"residency {i}: {blk} slot {X['slot'][i]} holds tile {X['tile'][i]} from {X['arrive'][i]} ps "
                       f"(ready {X['ready'][i]}), written by no event, and no preload declares it there ready from 0")
            continue
        placed.add(key)
    for (n, s, t) in sorted(declared - placed):
        fail("P1", f"the preload of tile {t} into l3[{n}]:{s} has no residency there from 0 written by no event")


def check_residencies(m, T, fail):
    """R1: each tile an L3 or L2 slot held, from its arrival to its release (#1023 step 4b)."""
    if not isinstance(m.get("lanes"), list):
        return   # M7 reports it
    X, E = T["residencies"], T["events"]
    nx, ne, nl, nt = X["rows"], E["rows"], len(m["lanes"]), T["tiles"]["rows"]
    by_slot = {}
    for i in range(nx):
        lane, slot, tile, lay, arrive, ready, release, writer, reader = (
            X[c][i] for c in ("lane", "slot", "tile", "layer", "arrive", "ready", "release", "writer", "reader"))
        if lane >= nl or (tile != NONE32 and tile >= nt) or (writer != NONE64 and writer >= ne) or \
                (reader != NONE64 and reader >= ne):
            fail("R1", f"residency {i}'s lane, tile, writer or reader is past the record's")
            continue
        if lay not in (L["l3"], L["l2"]):
            fail("R1", f"residency {i}'s layer {lay} is not l3 or l2")
            continue
        if (ready != NONE64 and ready < arrive) or (release != NONE64 and release < max(arrive, 0 if ready == NONE64 else ready)):
            fail("R1", f"residency {i} arrives at {arrive}, is ready at {ready} and released at {release} ps: out of order")
        if writer != NONE64 and (E["dst"][writer] != lay or (tile != NONE32 and E["tile"][writer] != tile)):
            fail("R1", f"residency {i}'s writer, event {writer}, wrote no {LAYERS[lay]} tile {tile}")
        if reader != NONE64 and E["src"][reader] != lay:
            fail("R1", f"residency {i}'s reader, event {reader}, reads no {LAYERS[lay]} slot")
        by_slot.setdefault((lane, slot), []).append(i)
    for (lane, slot), rows in by_slot.items():
        rows.sort(key=lambda i: X["arrive"][i])
        for a, b in zip(rows, rows[1:]):
            if X["release"][a] > X["arrive"][b]:   # NONE64, held to the end, is the largest
                fail("R1", f"residency {b} arrives in slot {slot} of lane {lane} while residency {a} holds it")


def check_causes(m, T, fail):
    """C1: version 8's causes, each an edge from the event that opened a gate to the event that waited at it."""
    if m.get("cause_kinds") != CAUSE_KINDS:
        fail("C1", f"cause_kinds are {m.get('cause_kinds')!r}, not version 8's {CAUSE_KINDS!r}")
        return
    if m.get("gates") not in (GATES, GATES[:-1]):
        fail("C1", f"gates are {m.get('gates')!r}, not version 8's {GATES!r} (or the list before `lane`)")
        return
    ng, lanes = len(m["gates"]), "lane" in m["gates"]
    recorded = m.get("causes")
    if type(recorded) is not bool:
        fail("C1", f"causes is {recorded!r}, not a boolean")
        return
    C, E = T["causes"], T["events"]
    n, ne = C["rows"], E["rows"]
    if not recorded:
        if n:
            fail("C1", f"{n} causes from a level that says it records none")
        return
    seen = set()
    for i in range(n):
        f, t, k, g, last, at = (C[c][i] for c in ("from", "to", "kind", "gate", "last", "at"))
        if f >= ne or t >= ne:
            fail("C1", f"cause {i} names event {f if f >= ne else t}, past the {ne} events")
            continue
        if f == t:
            fail("C1", f"cause {i}: event {t} is its own cause")
            continue
        if k >= len(CAUSE_KINDS) or g >= ng or last > 1:
            fail("C1", f"cause {i} of event {t}: kind {k}, gate {g}, last {last} out of range")
            continue
        kind, gate = CAUSE_KINDS[k], GATES[g]
        if gate not in KIND_GATES[kind]:
            fail("C1", f"cause {i} of event {t}: a {kind} cause on its {gate} gate")
        once = (t, g, f) if gate == "lane" else (t, g)   # a pass's lanes: one cause a stream
        if once in seen:
            fail("C1", f"event {t}'s {gate} gate has two causes" + (f" from event {f}" if gate == "lane" else ""))
        seen.add(once)
        if gate == "lane" and not (E["kind"][f] == K["STREAM"] and E["dst"][f] == L["l1"] and
                                   E["kind"][t] == K["STREAM"] and E["src"][t] == L["l1"]):
            fail("C1", f"event {t}'s lane cause names event {f}: a lane runs from a STREAM into L1 to a pass from L1")
        if not E["cycle"][f] <= at <= E["end"][t]:
            fail("C1", f"event {t}'s {gate} gate opened at {at} ps, before its opener, event {f}, started "
                       f"({E['cycle'][f]}) or after it ended ({E['end'][t]})")
        if bool(last) != (at == E["cycle"][t]):   # both ways (CodeRabbit on #1029)
            fail("C1", f"event {t}'s {gate} gate opened at {at} ps and its last is {last}, but it started at "
                       f"{E['cycle'][t]}")
        # An operand's tile-ready token is its slot's: the writer that made it READY wrote into L2 (CodeRabbit, local
        # review of #1023's 3b: a MESH hop, which lands in L3, is no operand's writer).
        if kind == "data" and gate in ("a", "b", "init", "halo") and E["dst"][f] != L["l2"]:
            fail("C1", f"event {t}'s {gate} operand names event {f}, a {EVENT_KINDS[E['kind'][f]] if E['kind'][f] < len(EVENT_KINDS) else '?'} "
                       f"that writes no L2 slot")
        if gate == "a" and E["tile"][f] != E["tile"][t]:
            fail("C1", f"event {t}'s A operand names event {f}, of tile {E['tile'][f]}, not its own {E['tile'][t]}")
    # Every command that reads a tile from L2 (a pass reads its held lanes) names the writer of its A operand.
    named = {s[0] for s in seen if s[1] == GATES.index("a")}
    passed = {s[0] for s in seen if s[1] == GATES.index("lane")}
    for e in range(ne):
        if E["kind"][e] in (K["STREAM"], K["VECTOR"]) and E["src"][e] == L["l2"] and e not in named:
            fail("C1", f"event {e}, a {EVENT_KINDS[E['kind'][e]]} from L2, names no writer of its A operand")
        if lanes and E["kind"][e] == K["STREAM"] and E["src"][e] == L["l1"] and e not in passed:
            fail("C1", f"event {e}, a pass from L1, names no stream its lanes hold")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bundle")
    ap.add_argument("--structure", help="the run's structure record (E6)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="also list the checks that passed")
    args = ap.parse_args(argv)
    try:
        m, T = load(args.bundle)
        structure = json.loads(Path(args.structure).read_text()) if args.structure else OMITTED
    except (Unreadable, OSError, ValueError) as e:
        print(json.dumps({"ok": False, "error": str(e)}) if args.json else f"dflow_check: cannot read {args.bundle}: {e}",
              file=sys.stdout if args.json else sys.stderr)
        return 2
    bad, count = check(m, T, structure)
    if args.json:
        print(json.dumps({"ok": not bad, "events": T["events"]["rows"], "steps": T["steps"]["rows"],
                          "violations": [{"invariant": i, "message": s, "event": message_event(s)} for i, s in bad],
                          "counts": count}))
    else:
        print(f"{args.bundle}: a mesh program's record, {T['steps']['rows']} steps, {T['events']['rows']} events, "
              f"{len(m['lanes']) if isinstance(m.get('lanes'), list) else 0} lanes")
        for inv in ("M7", "E1", "E2", "E3", "T", "E5", "E6", "E7", "E8", "C1", "R1", "P1"):
            if inv in count:
                print(f"  FAIL {inv}: {count[inv]} violation(s)")
            elif args.verbose and (inv != "E6" or structure is not OMITTED) and \
                    (inv != "R1" or (m.get("version") == 8 and m.get("residencies") is True)) and \
                    (inv != "P1" or (m.get("version") == 8 and (m.get("residencies") is True or "preloads" in m))):
                print(f"  ok   {inv}")
        for inv, msg in bad:
            print(f"    {inv}: {msg}")
        print("OK" if not bad else "FAILED")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
