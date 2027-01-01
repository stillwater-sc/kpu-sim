#!/usr/bin/env python3
"""Self-test for dflow_mesh_check.py: the valid fixture passes, and each check fires on a copy broken
for it (exit 1), and an unreadable copy exits 2.

    test_dflow_mesh_check.py <fixture bundle> [<a record with values: L-B's>]

With the second, E7 (tile values) is checked on it, and on a copy broken for each of its rules.
"""

import json
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dflow_mesh_check import EVENT_KINDS, message_event  # noqa: E402

MESH = EVENT_KINDS.index("MESH")
CHECK = HERE / "dflow_check.py"


def run(bundle, *extra):
    p = subprocess.run([sys.executable, str(CHECK), str(bundle), *extra], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def patch_event(bundle, col, row, value):
    """Overwrite one event's cell in events.bin."""
    m = json.loads((bundle / "manifest.json").read_text())
    t = m["tables"]["events"]
    c = next(c for c in t["columns"] if c["name"] == col)
    fmt, size = {"u8": ("<B", 1), "u32": ("<I", 4), "u64": ("<Q", 8)}[c["dtype"]]
    p = bundle / t["file"]
    b = bytearray(p.read_bytes())
    b[c["offset"] + row * size: c["offset"] + (row + 1) * size] = struct.pack(fmt, value)
    p.write_bytes(bytes(b))


def patch_tile(bundle, col, row, value):
    m = json.loads((bundle / "manifest.json").read_text())
    t = m["tables"]["tiles"]
    c = next(c for c in t["columns"] if c["name"] == col)
    p = bundle / t["file"]
    b = bytearray(p.read_bytes())
    b[c["offset"] + row * 4: c["offset"] + (row + 1) * 4] = struct.pack("<I", value)
    p.write_bytes(bytes(b))


def patch_snapshot(bundle, col, row, value):
    """Overwrite one snapshot's cell in snapshots.bin."""
    m = json.loads((bundle / "manifest.json").read_text())
    t = m["tables"]["snapshots"]
    c = next(c for c in t["columns"] if c["name"] == col)
    fmt, size = {"u8": ("<B", 1), "u32": ("<I", 4), "u64": ("<Q", 8)}[c["dtype"]]
    if row < 0:
        row += t["rows"]                  # from the end: the last snapshot is a step's, the first a final
    p = bundle / t["file"]
    b = bytearray(p.read_bytes())
    b[c["offset"] + row * size: c["offset"] + (row + 1) * size] = struct.pack(fmt, value)
    p.write_bytes(bytes(b))


def patch_step(bundle, col, row, value):
    """Overwrite one step's u8 cell in the steps table."""
    m = json.loads((bundle / "manifest.json").read_text())
    t = m["tables"]["steps"]
    c = next(c for c in t["columns"] if c["name"] == col)
    p = bundle / t["file"]
    b = bytearray(p.read_bytes())
    b[c["offset"] + row] = value
    p.write_bytes(bytes(b))


def patch_cause(bundle, col, row, value):
    """Overwrite one cause's cell in causes.bin (version 8)."""
    m = json.loads((bundle / "manifest.json").read_text())
    t = m["tables"]["causes"]
    c = next(c for c in t["columns"] if c["name"] == col)
    fmt, size = {"u8": ("<B", 1), "u64": ("<Q", 8)}[c["dtype"]]
    p = bundle / t["file"]
    b = bytearray(p.read_bytes())
    b[c["offset"] + row * size: c["offset"] + (row + 1) * size] = struct.pack(fmt, value)
    p.write_bytes(bytes(b))


NONE_ID = 0xFFFFFFFFFFFFFFFF   # an event id none (NONE64)


def patch_residency(bundle, col, row, value):
    """Overwrite one residency's cell in residencies.bin (version 8, #1023 step 4b)."""
    m = json.loads((bundle / "manifest.json").read_text())
    t = m["tables"]["residencies"]
    c = next(c for c in t["columns"] if c["name"] == col)
    fmt, size = {"u8": ("<B", 1), "u32": ("<I", 4), "u64": ("<Q", 8)}[c["dtype"]]
    p = bundle / t["file"]
    b = bytearray(p.read_bytes())
    b[c["offset"] + row * size: c["offset"] + (row + 1) * size] = struct.pack(fmt, value)
    p.write_bytes(bytes(b))


def patch_manifest(bundle, f):
    m = json.loads((bundle / "manifest.json").read_text())
    f(m)
    (bundle / "manifest.json").write_text(json.dumps(m))


PRELOAD = {"tile": 0, "node": 0, "slot": 0, "reads": 1}


def as_preload(b, declare=True, arrive=0):
    """#1057: G in node 0's L3 slot 0 placed before the run, not loaded: its residency written by no event, from
    `arrive` and ready then, and (with `declare`) the manifest's preload of it."""
    patch_residency(b, "writer", 0, NONE_ID)
    patch_residency(b, "arrive", 0, arrive)
    patch_residency(b, "ready", 0, arrive)
    if declare:
        patch_manifest(b, lambda m: m.update(preloads=[dict(PRELOAD)]))


def as_pass(b):
    """VECTOR 6 a STREAM from L2 into L1, and COMBINE 7 a pass (a STREAM from L1) whose lane is 6's (cause 3)."""
    s = EVENT_KINDS.index("STREAM")
    patch_event(b, "kind", 6, s)
    patch_event(b, "dst", 6, 4)
    patch_event(b, "kind", 7, s)
    patch_event(b, "src", 7, 4)
    patch_event(b, "dst", 7, 4)
    patch_cause(b, "gate", 3, 11)


def main():
    fixture = Path(sys.argv[1])
    failures = []
    code, out = run(fixture)
    if code != 0:
        failures.append(f"the fixture fails: {out}")
    # Each case: a broken copy and the check that must fire.
    cases = [
        ("M7", lambda b: patch_manifest(b, lambda m: m["layers"].pop())),
        ("E1", lambda b: patch_event(b, "lane", 0, 99)),
        ("E1", lambda b: patch_event(b, "dst", 4, 2)),            # a MESH hop into L2
        ("E2", lambda b: (patch_event(b, "row", 3, 0), patch_event(b, "cycle", 3, 5000), patch_event(b, "end", 3, 6000))),
        ("E3", lambda b: patch_event(b, "parent", 1, 4)),         # an INDEX under a MESH
        ("T", lambda b: patch_event(b, "end", 7, 10 ** 9)),
        ("E5", lambda b: patch_event(b, "action", 4, 0)),         # a MESH joined to a load
        ("E1", lambda b: patch_tile(b, "operand", 0, 99)),        # a tile of no operand
        ("E1", lambda b: (patch_event(b, "kind", 5, 5), patch_event(b, "src", 5, 6))),   # a CREDIT from layer 6
        ("E1", lambda b: patch_event(b, "kind", 0, 255)),         # its children's parent of no kind: no crash
        ("E5", lambda b: (patch_event(b, "src", 0, 1), patch_event(b, "dst", 0, 0))),   # a load's DMA moving l3 -> dram
        ("E5", lambda b: (patch_event(b, "src", 5, 2), patch_event(b, "dst", 5, 1))),   # a feed's move l2 -> l3
        ("M7", lambda b: patch_manifest(b, lambda m: m["time"].update(end_ps="10000"))),   # no crash in T
        # The hardening pass: every manifest field the checks read, of the wrong type.
        ("M7", lambda b: patch_manifest(b, lambda m: m.update(time=[]))),
        ("M7", lambda b: patch_manifest(b, lambda m: m.update(lanes=5))),
        ("M7", lambda b: patch_manifest(b, lambda m: m.update(operands=5))),
        # #679's findings, each a copy the checks used to pass.
        ("E1", lambda b: patch_event(b, "dst", 1, 1)),            # an INDEX taking its DMA's edge, dram -> l3
        ("E2", lambda b: (patch_event(b, "kind", 5, MESH), patch_event(b, "action", 5, 1), patch_event(b, "dst", 5, 1),
                          patch_event(b, "src_addr", 5, 0), patch_event(b, "dst_addr", 5, (1 << 32) + 1))),
                                                                  # a second MESH for push step 1, to another slot
        ("E3", lambda b: patch_event(b, "row", 2, 99)),           # a DMA_ROW's row 99 of a 16-row tile
        ("E2", lambda b: (patch_event(b, "kind", 5, MESH), patch_event(b, "action", 5, 1), patch_event(b, "dst", 5, 1),
                          patch_event(b, "beat", 5, 3))),          # a second MESH for push step 1, at another beat
        ("M7", lambda b: patch_manifest(b, lambda m: m["operands"][0].update(tile_rows="16"))),   # E3 cannot bound
        # #962: a list that is neither version 7's nor the one written before the stream and collect steps.
        ("M7", lambda b: patch_manifest(b, lambda m: m["step_kinds"].__delitem__(slice(-3, None)))),
        ("M7", lambda b: patch_manifest(b, lambda m: m["processes"].append("vec"))),
        # A list left out is no list of version 7's, whichever it is (CodeRabbit, local review of #962's 4c).
        ("M7", lambda b: patch_manifest(b, lambda m: m.pop("layers"))),
        ("M7", lambda b: patch_manifest(b, lambda m: m.pop("event_kinds"))),
        ("M7", lambda b: patch_manifest(b, lambda m: m.pop("processes"))),
        ("M7", lambda b: patch_manifest(b, lambda m: m.update(step_kinds=None))),
        # A record with the lists before #962 names no collect step and no Combiner: its own lists bound its steps.
        ("E1", lambda b: (patch_manifest(b, lambda m: m.update(processes=["dma", "bm", "str", "cf"],
                                                               step_kinds=["load", "push", "feed", "drain", "store",
                                                                           "call"])),
                          patch_step(b, "kind", 0, 7))),
        ("E1", lambda b: (patch_manifest(b, lambda m: m.update(processes=["dma", "bm", "str", "cf"])),
                          patch_step(b, "process", 0, 4))),
        # E8 (#962): a step by a process its kind is not: step 0 by the Combiner, then by the Streamer.
        ("E8", lambda b: patch_step(b, "process", 0, 4)),
        ("E8", lambda b: patch_step(b, "process", 0, 2)),
        # C1 (#1023): version 8's causes. The fixture's: DMA 0 -> MESH 4 -> BLOCK_MOVE 5 -> VECTOR 6 -> COMBINE 7, each a
        # data cause that opened as its waiter started.
        ("C1", lambda b: patch_manifest(b, lambda m: m["gates"].__delitem__(slice(-2, None)))),   # nor the one before lane
        ("C1", lambda b: patch_manifest(b, lambda m: m["gates"].insert(0, m["gates"].pop()))),  # lane renumbered
        ("C1", lambda b: patch_manifest(b, lambda m: m.update(cause_kinds=["data", "credit"]))),
        ("C1", lambda b: patch_manifest(b, lambda m: m.update(causes="yes"))),
        ("C1", lambda b: patch_manifest(b, lambda m: m.update(causes=False))),   # rows from a level with none
        ("C1", lambda b: patch_cause(b, "from", 0, 99)),                       # an opener past the events
        ("C1", lambda b: patch_cause(b, "from", 1, 5)),                        # BLOCK_MOVE 5 its own cause
        ("C1", lambda b: patch_cause(b, "kind", 2, 1)),                        # a credit on an operand's gate
        ("C1", lambda b: patch_cause(b, "gate", 3, 12)),                       # a gate past the list
        ("C1", lambda b: (patch_manifest(b, lambda m: m["gates"].pop()),
                          patch_cause(b, "gate", 3, 11))),                     # lane, past a list from before it
        # Step 5's lane: from a STREAM into L1 to a pass, and every pass names one. PASS (below) makes VECTOR 6 a stream
        # into L1 and COMBINE 7 a pass whose lane is it: a record C1 passes.
        ("C1", lambda b: (as_pass(b), patch_manifest(b, lambda m: m["gates"].pop()))),   # lane, past its own list
        ("C1", lambda b: (as_pass(b), patch_cause(b, "from", 3, 5), patch_cause(b, "at", 3, 55_000))),
                                                                               # its lane from BLOCK_MOVE 5, into L2
        ("C1", lambda b: (patch_cause(b, "to", 0, 7), patch_cause(b, "at", 0, 55_000))),   # COMBINE 7's data gate
                                                                               # twice, and nothing else broken
        ("C1", lambda b: patch_cause(b, "gate", 2, 11)),                       # VECTOR 6's A operand as a lane
        ("C1", lambda b: (patch_event(b, "kind", 6, EVENT_KINDS.index("STREAM")), patch_event(b, "src", 6, 4),
                          patch_event(b, "dst", 6, 4))),                       # a pass from L1 naming no stream
        ("C1", lambda b: patch_cause(b, "last", 3, 2)),
        ("C1", lambda b: patch_cause(b, "last", 3, 0)),                        # opened at its start, but not last
        ("C1", lambda b: patch_cause(b, "at", 2, 52_000)),                     # its last gate, after it started
        ("C1", lambda b: patch_cause(b, "at", 1, 20_000)),                     # before its opener started
        ("C1", lambda b: (patch_cause(b, "to", 2, 7), patch_cause(b, "gate", 2, 10),
                          patch_cause(b, "at", 2, 55_000))),                   # COMBINE 7's data gate twice
        ("C1", lambda b: (patch_event(b, "kind", 6, EVENT_KINDS.index("STREAM")), patch_event(b, "dst", 6, 4),
                          patch_cause(b, "gate", 2, 3))),                      # a STREAM from L2 naming B, not A
        ("C1", lambda b: patch_cause(b, "gate", 2, 3)),                        # a VECTOR from L2 naming B, not A
        # CodeRabbit, local review of 3b: an operand's writer wrote into L2, and A's is of the command's tile.
        ("C1", lambda b: (patch_cause(b, "from", 2, 4), patch_cause(b, "at", 2, 51_000))),   # MESH 4 lands in L3
        ("C1", lambda b: patch_event(b, "tile", 5, 1)),                        # BLOCK_MOVE 5 of another tile than A's
        # R1 (#1023 step 4b): the residencies. The fixture's: G in node 0's L3 slot 0 (DMA 0 to MESH 4), node 1's L3 slot
        # 0 (MESH 4 to BLOCK_MOVE 5), its L2 slot 0 (BLOCK_MOVE 5 to VECTOR 6); Z in L2 slot 1 (COMBINE 7), held.
        ("R1", lambda b: patch_residency(b, "lane", 0, 99)),
        ("R1", lambda b: patch_residency(b, "tile", 1, 7)),
        ("R1", lambda b: (patch_residency(b, "tile", 1, 7), patch_residency(b, "writer", 1, NONE_ID))),   # range alone
        ("R1", lambda b: (patch_residency(b, "layer", 0, 0), patch_residency(b, "writer", 0, NONE_ID),
                          patch_residency(b, "reader", 0, NONE_ID))),   # in DRAM, with no event to say otherwise
        ("R1", lambda b: patch_residency(b, "writer", 1, 5)),   # G's L3 slot written by BLOCK_MOVE 5, which writes L2
        ("R1", lambda b: patch_residency(b, "writer", 2, 99)),
        ("R1", lambda b: patch_residency(b, "reader", 2, 99)),
        ("R1", lambda b: patch_residency(b, "layer", 0, 0)),                   # a residency in DRAM
        ("R1", lambda b: patch_residency(b, "ready", 0, 4000)),                # ready before it arrived
        ("R1", lambda b: patch_residency(b, "release", 0, 15_000)),            # released before it was ready
        ("R1", lambda b: patch_residency(b, "slot", 3, 0)),                    # Z into L2 slot 0 while G holds it
        ("R1", lambda b: patch_residency(b, "writer", 3, 5)),                  # Z's writer a move of G
        ("R1", lambda b: patch_residency(b, "reader", 2, 5)),                  # L2's reader a move from L3
        ("R1", lambda b: (patch_residency(b, "slot", 3, 0), patch_residency(b, "arrive", 3, 59_999))),
                                                                               # a tick before G frees it
        # P1 (#1057): the preloads, and the L3 residencies no event wrote.
        ("P1", lambda b: as_preload(b, declare=False)),                        # placed, and no preload declares it
        ("P1", lambda b: patch_manifest(b, lambda m: m.update(preloads=[dict(PRELOAD)]))),   # declared, but DMA 0 wrote it
        ("P1", lambda b: as_preload(b, arrive=4000)),                          # placed, but not from 0
        ("P1", lambda b: (as_preload(b), patch_residency(b, "ready", 0, 1000))),   # placed at 0, ready later (CodeRabbit on #1061)
        ("P1", lambda b: (as_preload(b), patch_residency(b, "ready", 0, NONE_ID))),   # placed at 0, never ready
        ("P1", lambda b: (as_preload(b), patch_manifest(b, lambda m: m["preloads"][0].update(reads=1 << 32)))),   # past 32 bits
        ("P1", lambda b: (as_preload(b), patch_manifest(b, lambda m: m.update(preloads="G")))),
        ("P1", lambda b: (as_preload(b), patch_manifest(b, lambda m: m["preloads"][0].update(tile=99)))),
        ("P1", lambda b: (as_preload(b), patch_manifest(b, lambda m: m["preloads"][0].update(node=1)))),   # another node's
        ("P1", lambda b: (as_preload(b), patch_manifest(b, lambda m: m["preloads"][0].update(reads=-1)))),
        ("P1", lambda b: (as_preload(b), patch_manifest(b, lambda m: m["preloads"][0].update(slot=True)))),
        ("P1", lambda b: (as_preload(b), patch_manifest(b, lambda m: m["preloads"].append(dict(PRELOAD, tile=1))))),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for i, (inv, broke) in enumerate(cases):
            b = Path(tmp) / f"case{i}"
            shutil.copytree(fixture, b)
            broke(b)
            code, out = run(b)
            if code != 1 or f"FAIL {inv}" not in out:
                failures.append(f"case {i} ({inv}): exit {code}, {out.strip()[-300:]}")
        # #390 step 4c: --json names each violation's first event, for the occupancy page's invariants panel
        b = Path(tmp) / "json_event"
        shutil.copytree(fixture, b)
        patch_event(b, "end", 7, 10 ** 9)
        p = subprocess.run([sys.executable, str(CHECK), str(b), "--json"], capture_output=True, text=True)
        try:
            vs = json.loads(p.stdout)["violations"]
            if p.returncode != 1 or not vs or vs[0]["event"] != 7:
                failures.append(f"--json names no event 7 for a T violation: exit {p.returncode}, {vs}")
        except (ValueError, KeyError) as e:
            failures.append(f"--json is not a report: {e}: {p.stdout[-200:]}")
        got = [message_event(s) for s in ("event 12 runs [0, 5]", "events 3 and 12 share an identity",
                                           "step 4 is a feed", "lane 2 names no block", "event row 7 has id 99")]
        if got != [12, 3, None, None, 7]:
            failures.append(f"message_event: {got}")
        # #962: a record written before the Combiner's process and the stream and collect steps is still version 7's.
        b = Path(tmp) / "before_l1"
        shutil.copytree(fixture, b)
        patch_manifest(b, lambda m: m.update(processes=["dma", "bm", "str", "cf"],
                                             step_kinds=["load", "push", "feed", "drain", "store", "call"]))
        code, out = run(b)
        if code != 0:
            failures.append(f"a record with the lists before #962 fails: exit {code}, {out.strip()[-300:]}")
        # #1023 step 5: a pass naming its lane's stream passes C1 (other checks may object to the edited events).
        b = Path(tmp) / "pass"
        shutil.copytree(fixture, b)
        as_pass(b)
        code, out = run(b, "--verbose")   # C1 ran and passed: its `ok` line, from a run that read the record
        if code not in (0, 1) or "Traceback" in out or "ok   C1" not in out:
            failures.append(f"a pass naming its lane's stream fails C1: exit {code}, {out.strip()[-300:]}")
        # #1057: a preloaded slot, declared, placed from 0 and written by no event, passes P1.
        b = Path(tmp) / "preload"
        shutil.copytree(fixture, b)
        as_preload(b)
        code, out = run(b, "--verbose")
        if "ok   P1" not in out or "FAIL P1" in out or "Traceback" in out:
            failures.append(f"a declared preload fails P1: exit {code}, {out.strip()[-300:]}")
        b = Path(tmp) / "preload_tile_range"   # P1 names a preload's tile past the record's, not only its slot's emptiness
        shutil.copytree(fixture, b)
        as_preload(b)
        patch_manifest(b, lambda m: m["preloads"].append(dict(PRELOAD, tile=99, slot=5)))
        code, out = run(b)
        if code != 1 or "preload 1's tile 99 is past the record's" not in out:
            failures.append(f"P1 (a preload's tile out of range): exit {code}, {out.strip()[-300:]}")
        b = Path(tmp) / "preload_block_list"   # a malformed lane block: a report, not a traceback (CodeRabbit, local)
        shutil.copytree(fixture, b)
        as_preload(b)
        patch_manifest(b, lambda m: m["lanes"][5].update(block=[]))
        code, out = run(b)
        if code != 1 or "Traceback" in out or "FAIL M7" not in out:
            failures.append(f"a lane block that is a list: exit {code}, {out.strip()[-300:]}")
        code, out = run(fixture, "--verbose")   # a record without preloads runs P1 over its residencies, and passes
        if code != 0 or "ok   P1" not in out:
            failures.append(f"the fixture, with no preloads, fails P1: exit {code}, {out.strip()[-300:]}")
        # #1023 step 5: a record written before the lane gate (its gates one short) is still version 8's.
        b = Path(tmp) / "before_lane"
        shutil.copytree(fixture, b)
        patch_manifest(b, lambda m: m["gates"].pop())
        code, out = run(b)
        if code != 0:
            failures.append(f"a record with the gates before lane fails: exit {code}, {out.strip()[-300:]}")
        # E6: a structure record that lacks one lane's block, and one whose block runs a kind it cannot.
        s = Path(tmp) / "structure.json"
        blocks = [{"id": "d/mc[0]/dma[0]", "kind": "dma_engine"}, {"id": "d/l3[0]/bm[1]", "kind": "block_mover"},
                  {"id": "d/l3[1]/bm[4]", "kind": "block_mover"}, {"id": "d/cf[1]/streamer", "kind": "streamer"},
                  {"id": "d/cf[1]/combiner", "kind": "combiner"}, {"id": "d/l3[0]", "kind": "l3_tile"},
                  {"id": "d/l3[1]", "kind": "l3_tile"}, {"id": "d/cf[1]/l2", "kind": "l2"}]
        s.write_text(json.dumps({"blocks": blocks}))
        code, out = run(fixture, "--structure", str(s))
        if code != 0:
            failures.append(f"the fixture fails E6 with its structure: {out}")
        s.write_text(json.dumps({"blocks": blocks[:-1]}))
        code, out = run(fixture, "--structure", str(s))
        if code != 1 or "FAIL E6" not in out:
            failures.append(f"E6 (missing block): exit {code}")
        blocks[3]["kind"] = "combiner"
        s.write_text(json.dumps({"blocks": blocks}))
        code, out = run(fixture, "--structure", str(s))
        if code != 1 or "FAIL E6" not in out:
            failures.append(f"E6 (a streamer's VECTOR on a combiner): exit {code}")
        # E6: a block kind that runs no event kinds (a noc_router) carrying one.
        blocks[3]["kind"] = "noc_router"
        s.write_text(json.dumps({"blocks": blocks}))
        code, out = run(fixture, "--structure", str(s))
        if code != 1 or "FAIL E6" not in out:
            failures.append(f"E6 (an event on a noc_router): exit {code}")
        # The options' order, and --verbose, as dflow_check.py forwards them.
        blocks[3]["kind"] = "streamer"
        s.write_text(json.dumps({"blocks": blocks}))
        p = subprocess.run([sys.executable, str(CHECK), "--structure", str(s), str(fixture)], capture_output=True, text=True)
        if p.returncode != 0:
            failures.append(f"--structure before the bundle: exit {p.returncode}, {(p.stdout + p.stderr)[-200:]}")
        code, out = run(fixture, "--verbose")
        if code != 0 or "ok   E1" not in out:
            failures.append(f"--verbose: exit {code}")
        # R1 (#1023 step 4b): a slot freed at 60'000 takes its next tile at 60'000; a record without the key has none, and
        # a key that is no boolean is unreadable.
        b = Path(tmp) / "slot_reused"
        shutil.copytree(fixture, b)
        patch_residency(b, "slot", 3, 0)
        patch_residency(b, "arrive", 3, 60_000)
        code, out = run(b)
        if code != 0:
            failures.append(f"a slot taken as it is freed fails: exit {code}, {out.strip()[-300:]}")
        b = Path(tmp) / "no_residencies"
        shutil.copytree(fixture, b)
        patch_manifest(b, lambda m: (m.pop("residencies"), m["tables"].pop("residencies")))
        code, out = run(b, "--verbose")
        if code != 0 or "R1" in out:
            failures.append(f"a record without residencies: exit {code}, {out.strip()[-300:]}")
        # A version 7 record runs no R1, whatever its manifest says: --verbose reports none (CodeRabbit, local review).
        b = Path(tmp) / "v7_residencies"
        shutil.copytree(fixture, b)
        patch_manifest(b, lambda m: (m.update(version=7), [m.pop(k) for k in ("causes", "cause_kinds", "gates")],
                                     m["tables"].pop("causes")))
        code, out = run(b, "--verbose")
        if code != 0 or "R1" in out:
            failures.append(f"a version 7 record with residencies: exit {code}, {out.strip()[-300:]}")
        b = Path(tmp) / "residencies_yes"
        shutil.copytree(fixture, b)
        patch_manifest(b, lambda m: m.update(residencies="yes"))
        code, out = run(b)
        if code != 2:
            failures.append(f"residencies 'yes': exit {code}, not 2")
        # Unreadable: a negative column offset, and no events table.
        b = Path(tmp) / "negative"
        shutil.copytree(fixture, b)
        patch_manifest(b, lambda m: next(c for c in m["tables"]["events"]["columns"] if c["name"] == "kind").update(offset=-1))
        code, out = run(b)
        if code != 2:
            failures.append(f"a negative offset: exit {code}")
        # Unreadable: a table file outside the bundle, even a copy of its own bytes (the debug server runs this, #390 5b).
        for i, how in enumerate(("dots", "absolute", "link", "loop")):
            b = Path(tmp) / f"outside{i}"
            shutil.copytree(fixture, b)
            f = json.loads((b / "manifest.json").read_text())["tables"]["events"]["file"]
            (Path(tmp) / f"elsewhere{i}").mkdir()
            shutil.copy(b / f, Path(tmp) / f"elsewhere{i}" / f)
            if how in ("link", "loop"):
                try:
                    (b / "link.bin").symlink_to(Path(tmp) / f"elsewhere{i}" / f if how == "link" else b / "link.bin")
                except (OSError, NotImplementedError):
                    continue
            name = {"dots": f"../elsewhere{i}/{f}", "absolute": str((Path(tmp) / f"elsewhere{i}" / f).resolve()),
                    "link": "link.bin", "loop": "link.bin"}[how]
            patch_manifest(b, lambda m: m["tables"]["events"].update(file=name))
            code, out = run(b)
            if code != 2 or "Traceback" in out:
                failures.append(f"a table file outside the bundle ({how}): exit {code}")
        # Unreadable, never a traceback: a manifest that is not an object, and tables that are not one.
        for i, (what, mutate) in enumerate([("a list manifest", lambda b: (b / "manifest.json").write_text("[]")),
                                            ("tables a list", lambda b: patch_manifest(b, lambda m: m.update(tables=[])))]):
            b = Path(tmp) / f"unreadable{i}"
            shutil.copytree(fixture, b)
            mutate(b)
            code, out = run(b)
            if code != 2 or "Traceback" in out:
                failures.append(f"{what}: exit {code}")
        # E6 on a malformed structure record: not an object, and a block that is not one.
        for what, doc in (("a list structure", []), ("a null block", {"blocks": [None]})):
            s.write_text(json.dumps(doc))
            code, out = run(fixture, "--structure", str(s))
            if code != 1 or "FAIL E6" not in out or "Traceback" in out:
                failures.append(f"E6 ({what}): exit {code}")
        # #679: a structure block whose kind is not a string, a lane whose block is not one (M7, and no
        # lookup), and a supplied structure that is null (checked, not taken for an omitted one).
        blocks[0]["kind"] = []
        s.write_text(json.dumps({"blocks": blocks}))
        code, out = run(fixture, "--structure", str(s))
        if code != 1 or "FAIL E6" not in out or "Traceback" in out:
            failures.append(f"E6 (a block kind that is a list): exit {code}")
        blocks[0]["kind"] = "dma_engine"
        s.write_text(json.dumps({"blocks": blocks}))
        b = Path(tmp) / "lane_block_list"
        shutil.copytree(fixture, b)
        patch_manifest(b, lambda m: m["lanes"][0].update(block=[]))
        code, out = run(b, "--structure", str(s))
        if code != 1 or "FAIL M7" not in out or "Traceback" in out:
            failures.append(f"M7 (a lane block that is a list, with --structure): exit {code}")
        s.write_text("null")
        code, out = run(fixture, "--structure", str(s))
        if code != 1 or "FAIL E6" not in out:
            failures.append(f"E6 (a null structure): exit {code}")
        # #679: a column named rows, which would replace the table's row count.
        b = Path(tmp) / "rows_column"
        shutil.copytree(fixture, b)
        patch_manifest(b, lambda m: m["tables"]["events"]["columns"].append({"name": "rows", "dtype": "u8", "offset": 0}))
        code, out = run(b)
        if code != 2 or "Traceback" in out:
            failures.append(f"a column named rows: exit {code}")
        # Unreadable: a column that is not an object.
        b = Path(tmp) / "nullcol"
        shutil.copytree(fixture, b)
        patch_manifest(b, lambda m: m["tables"]["events"]["columns"].__setitem__(0, None))
        code, out = run(b)
        if code != 2:
            failures.append(f"a null column: exit {code}")
        # Unreadable: no events table.
        b = Path(tmp) / "unreadable"
        shutil.copytree(fixture, b)
        patch_manifest(b, lambda m: m["tables"].pop("events"))
        code, out = run(b)
        if code != 2:
            failures.append(f"unreadable: exit {code}")
        # E7: a record with values (L-B's), valid, and broken for each of its rules.
        if len(sys.argv) > 2:
            lb = Path(sys.argv[2])
            code, out = run(lb)
            if code != 0:
                failures.append(f"the values fixture fails: {out}")
            NONE64 = 0xFFFFFFFFFFFFFFFF
            ecases = [
                ("a snapshot's shape not its tile's", lambda b: patch_snapshot(b, "height", 0, 3)),
                ("a snapshot past the payload", lambda b: patch_snapshot(b, "first", 0, 10 ** 9)),
                ("an expected value", lambda b: patch_snapshot(b, "role", 0, 1)),
                ("a final not in DRAM", lambda b: patch_snapshot(b, "layer", 0, 1)),
                ("a step snapshot made a second final", lambda b: patch_snapshot(b, "step", -1, NONE64)),
                ("a snapshot of no tile", lambda b: patch_snapshot(b, "tile", 0, 9999)),
                ("a snapshot of no step", lambda b: patch_snapshot(b, "step", -1, 9999)),
                ("values in another format", lambda b: patch_manifest(b, lambda m: m["values"].update(format="float32"))),
                ("cut_at before a recorded step", lambda b: patch_manifest(b, lambda m: m["values"].update(cut_at=0))),
                # The local review: an element that is a list (unhashable) is a violation, not a traceback.
                ("an element that is a list", lambda b: patch_manifest(b, lambda m: m["operands"][0].update(element=[]))),
                # #713's review: values that say they are expected, and an operand whose dimensions are not
                # integers (which would skip the shape check).
                ("values that say expected", lambda b: patch_manifest(b, lambda m: m["values"].update(expected=True))),
                ("values with no expected", lambda b: patch_manifest(b, lambda m: m["values"].pop("expected"))),
                ("an operand's rows a string", lambda b: patch_manifest(b, lambda m: [o.update(rows=str(o["rows"])) for o in m["operands"]])),
                # #713's local review: an operand grown by a tile row the record has no final for.
                # #713's review: a tile past its operand's edge (a 0-row snapshot would match its "shape"), and a
                # huge operand, whose missing finals are counted without enumerating its grid.
                ("a tile outside its operand", lambda b: patch_manifest(b, lambda m: [o.update(rows=o["tile_rows"]) for o in m["operands"]
                                                                                     if o["io"] != "temp"][:1])),
                ("an operand of 10**9 rows", lambda b: patch_manifest(b, lambda m: [o.update(rows=10 ** 9, tile_rows=1) for o in m["operands"]
                                                                                   if o["io"] == "out"])),
                ("an operand tile with no final", lambda b: patch_manifest(b, lambda m: [o.update(rows=o["rows"] + o["tile_rows"])
                                                                                       for o in m["operands"] if o["io"] != "temp"][:1])),
            ]
            for i, (what, broke) in enumerate(ecases):
                b = Path(tmp) / f"values{i}"
                shutil.copytree(lb, b)
                broke(b)
                code, out = run(b)
                if code != 1 or "FAIL E7" not in out or "Traceback" in out:
                    failures.append(f"E7 ({what}): exit {code}, {out.strip()[-300:]}")
            b = Path(tmp) / "values_list"
            shutil.copytree(lb, b)
            patch_manifest(b, lambda m: m.update(values=[]))
            code, out = run(b)
            if code != 2 or "Traceback" in out:
                failures.append(f"values not an object: exit {code}")
    for f in failures:
        print("FAIL", f)
    print("OK" if not failures else "FAILED")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
