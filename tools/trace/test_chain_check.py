#!/usr/bin/env python3
"""chain_check.py's own tests (#1023 step 5): real ladder records, each copy broken one way, and the exit it must give.

Usage: python3 test_chain_check.py <ladder runs dir> [<preload run dir>]
    (ladder_records writes the first: m7_pass_collect and m7a_collect; the second is a run of
    tests/program/csp2/matmul_int8_4_preload.csp, whose chain starts at its preloaded tiles, #1057)
"""

import json
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

CHECK = Path(__file__).resolve().parent / "chain_check.py"
NONE64 = 0xFFFFFFFFFFFFFFFF
FMT = {"u8": "B", "u32": "I", "u64": "Q"}


def run(d, *extra):
    p = subprocess.run([sys.executable, str(CHECK), str(d), *extra], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def dflow(d):
    return d / json.loads((d / "run.json").read_text())["artifacts"]["dflow"]


def table(d, name):
    """A table of the run's dflow/: its columns by name, and its manifest."""
    f = dflow(d)
    m = json.loads((f / "manifest.json").read_text())
    t = m["tables"][name]
    blob = (f / t["file"]).read_bytes()
    cols = {c["name"]: list(struct.unpack_from(f"<{t['rows']}{FMT[c['dtype']]}", blob, c["offset"]))
            for c in t["columns"]}
    return cols, m


def write(d, name, cols, m):
    """The table, its columns rewritten (each at its own offset, in the manifest's order), with as many rows as they."""
    f = dflow(d)
    t = m["tables"][name]
    n = len(next(iter(cols.values())))
    blob = bytearray()
    for c in t["columns"]:
        while len(blob) % 8:
            blob.append(0)
        c["offset"] = len(blob)
        blob += struct.pack(f"<{n}{FMT[c['dtype']]}", *cols[c["name"]])
    t["rows"] = n
    (f / t["file"]).write_bytes(bytes(blob))
    (f / "manifest.json").write_text(json.dumps(m))


def drop_causes(d, keep):
    cols, m = table(d, "causes")
    rows = [i for i in range(len(cols["from"])) if keep(m, {k: v[i] for k, v in cols.items()})]
    write(d, "causes", {k: [v[i] for i in rows] for k, v in cols.items()}, m)
    return len(cols["from"]) - len(rows)


def preload_cases(pre, copy, expect, failures):
    """#1057: a chain is complete at a read of a tile the program preloaded, and only there: declared in the manifest,
    and its L3 residency written by no event, from 0."""
    expect("the preloaded run as recorded", pre, 0, "--results", "1", "--verbose", says="2 read(s) of preloaded tiles")
    d = copy(pre, "preload_undeclared")   # the slots still placed, and nothing says why
    m = json.loads((dflow(d) / "manifest.json").read_text())
    m.pop("preloads")
    (dflow(d) / "manifest.json").write_text(json.dumps(m))
    expect("the preloaded run without its preloads", d, 1, says="not a DMA Load or a preloaded tile")
    d = copy(pre, "preload_late")   # A's slot filled at 1000 ps by no event: not a preload's
    cols, m = table(d, "residencies")
    a = next(i for i in range(len(cols["writer"])) if cols["writer"][i] == NONE64 and cols["layer"][i] == 1)
    cols["arrive"][a] = 1000
    cols["ready"][a] = max(cols["ready"][a], 1000)
    cols["release"][a] = max(cols["release"][a], 1000)
    write(d, "residencies", cols, m)
    expect("a preloaded slot filled after 0", d, 1, says="not a DMA Load or a preloaded tile")
    d = copy(pre, "preload_other_slot")   # declared in a slot other than the one that holds it
    m = json.loads((dflow(d) / "manifest.json").read_text())
    for p in m["preloads"]:
        p["slot"] += 8
    (dflow(d) / "manifest.json").write_text(json.dumps(m))
    expect("preloads declared in other slots", d, 1, says="not a DMA Load or a preloaded tile")
    d = copy(pre, "preload_on_node_1")   # the one node relabelled node 1: its reads' addresses pack the node (1 << 32)
    m = json.loads((dflow(d) / "manifest.json").read_text())
    m["lanes"] = [dict(ln, block=ln["block"].replace("l3[0]", "l3[1]")) if isinstance(ln, dict) else ln.replace("l3[0]", "l3[1]")
                  for ln in m["lanes"]]
    for p in m["preloads"]:
        p["node"] = 1
    (dflow(d) / "manifest.json").write_text(json.dumps(m))
    cols, m = table(d, "events")
    for e in range(len(cols["kind"])):
        if cols["src"][e] == 1:   # read out of L3
            cols["src_addr"][e] += 1 << 32
    write(d, "events", cols, m)
    expect("the preloaded run on node 1", d, 0, "--results", "1", "--verbose", says="2 read(s) of preloaded tiles")
    d = copy(pre, "preload_not_ready")   # placed at 0, but ready only at 1000 ps (CodeRabbit on #1061)
    cols, m = table(d, "residencies")
    a = next(i for i in range(len(cols["writer"])) if cols["writer"][i] == NONE64 and cols["layer"][i] == 1)
    cols["ready"][a] = 1000
    cols["release"][a] = max(cols["release"][a], 1000)
    write(d, "residencies", cols, m)
    expect("a preloaded slot ready after 0", d, 1, says="not a DMA Load or a preloaded tile")
    d = copy(pre, "preload_read_elsewhere")   # the tile read out of a slot other than its preload's (CodeRabbit on #1061)
    cols, m = table(d, "events")
    f = next(e for e in range(len(cols["kind"])) if m["event_kinds"][cols["kind"][e]] == "BLOCK_MOVE" and cols["src"][e] == 1)
    cols["src_addr"][f] += 9
    write(d, "events", cols, m)
    expect("a preloaded tile read out of another slot", d, 1, says="not a DMA Load or a preloaded tile")
    # The tile read out of another node's L3 (CodeRabbit on #1061): its feed moved onto a lane of node 1's L3, with
    # node 1's address, and no data edge into it (it has none: it is an end). A tile-only match takes it for node 0's
    # preload; the (node, slot, tile) match does not.
    d = copy(pre, "preload_read_on_another_node")
    m = json.loads((dflow(d) / "manifest.json").read_text())
    m["lanes"].append({"block": "dmm1x1/l3[1]/bm[4]"})
    (dflow(d) / "manifest.json").write_text(json.dumps(m))
    other = len(m["lanes"]) - 1
    cols, m = table(d, "events")
    f = next(e for e in range(len(cols["kind"])) if m["event_kinds"][cols["kind"][e]] == "BLOCK_MOVE" and cols["src"][e] == 1)
    cols["lane"][f] = other
    cols["src_addr"][f] += 1 << 32
    write(d, "events", cols, m)
    expect("a preloaded tile read out of another node's L3", d, 1, says="not a DMA Load or a preloaded tile")
    d = copy(pre, "preload_reads_past_32_bits")   # the shared reader refuses it, and so does the debug server
    m = json.loads((dflow(d) / "manifest.json").read_text())
    m["preloads"][0]["reads"] = 1 << 32
    (dflow(d) / "manifest.json").write_text(json.dumps(m))
    expect("a preload's reads past 32 bits", d, 2, says="preloads is not a list")
    d = copy(pre, "preload_malformed")
    m = json.loads((dflow(d) / "manifest.json").read_text())
    m["preloads"][0]["tile"] = -1
    (dflow(d) / "manifest.json").write_text(json.dumps(m))
    expect("a malformed preload", d, 2, says="preloads is not a list")


def main():
    ladder = Path(sys.argv[1])
    m7, m7a = ladder / "m7_pass_collect", ladder / "m7a_collect"
    failures = []

    def expect(what, d, code, *extra, says=None):
        got, out = run(d, *extra)
        if got != code or (says and says not in out):
            failures.append(f"{what}: exit {got}, not {code}" + (f" saying {says!r}" if says else "") +
                            f": {out.strip()[-300:]}")
        return out

    expect("M7 as recorded", m7, 0, "--results", "1")
    expect("M7a as recorded (held in L2)", m7a, 0, "--results", "1", "--verbose", says="held in L2")
    expect("M7 with a result too few", m7, 1, "--results", "2", says="1 results, not the 2 expected")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def copy(src, name):
            d = tmp / name
            shutil.copytree(src, d)
            return d

        # The pass's lanes named no stream (the gap #1023 step 5 fixed): the chain stops at the pass, going back.
        d = copy(m7, "no_lanes")
        if drop_causes(d, lambda m, c: m["gates"][c["gate"]] != "lane") != 2:
            failures.append("M7's pass has not 2 lane causes")
        expect("M7 without its lane causes", d, 1, says="back, its data stops at STREAM")
        # The Store names no data: the result reaches L3 but not its Store.
        d = copy(m7, "no_store_data")
        cols, _ = table(d, "events")
        kinds = json.loads((dflow(d) / "manifest.json").read_text())["event_kinds"]
        store = next(i for i, k in enumerate(cols["kind"]) if kinds[k] == "DMA" and cols["src"][i] == 1)
        drop_causes(d, lambda m, c: c["to"] != store)
        expect("M7 without its Store's data", d, 1, says="short of its DMA Store")
        # The held result read: its residency has a reader, so it is no longer held, and it reaches no L3.
        d = copy(m7a, "held_read")
        cols, m = table(d, "residencies")
        held = [i for i in range(len(cols["writer"])) if cols["reader"][i] == NONE64]
        if len(held) != 1:
            failures.append(f"M7a has {len(held)} unread residencies, not its one held result")
        else:
            cols["reader"][held[0]] = cols["writer"][held[0]] - 1
            cols["release"][held[0]] = cols["ready"][held[0]]
            write(d, "residencies", cols, m)
            expect("M7a with its result read", d, 1, says="short of an L3 write")
        # A stalled run (CodeRabbit on #1043): its unread slot is no result held to the end.
        d = copy(m7a, "held_stalled")
        rj = json.loads((d / "run.json").read_text())
        rj["result"]["finished"] = False
        (d / "run.json").write_text(json.dumps(rj))
        expect("M7a stalled", d, 1, says="short of an L3 write")
        # Unreadable: no causes recorded, and no run at all.
        d = copy(m7, "no_causes")
        cols, m = table(d, "causes")
        m["causes"] = False
        write(d, "causes", {k: [] for k in cols}, m)
        expect("M7 recording no causes", d, 2, says="records no causes")
        d = copy(m7, "no_run")
        (d / "run.json").unlink()
        expect("a directory with no run.json", d, 2)
        # --json: the report, and its verdict.
        d = copy(m7, "json")
        drop_causes(d, lambda m, c: m["gates"][c["gate"]] != "lane")
        got, out = run(d, "--json")
        try:
            r = json.loads(out)
            if got != 1 or r["ok"] or r["incomplete"] != 1 or not r["violations"]:
                failures.append(f"--json on a broken chain: exit {got}, {out[-300:]}")
        except ValueError as e:
            failures.append(f"--json is not a report: {e}: {out[-300:]}")
        got, out = run(m7, "--json")
        try:
            r = json.loads(out)
            if got != 0 or not r["ok"] or r["complete"] != 1 or r["bubble_cost_ps"] != sum(
                    b["cost_ps"] for b in r["bubbles"]):
                failures.append(f"--json on M7: exit {got}, {out[-300:]}")
        except ValueError as e:
            failures.append(f"--json is not a report: {e}: {out[-300:]}")
        if len(sys.argv) > 2:
            preload_cases(Path(sys.argv[2]), copy, expect, failures)
    for f in failures:
        print(f"FAIL {f}")
    print("OK" if not failures else "FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
