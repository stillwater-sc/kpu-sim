#!/usr/bin/env python3
"""
Pack a timed .dflow record, and optionally a second one to overlay and a run's aflow record, into ONE
self-contained HTML file: the resource-occupancy viewer with the runs embedded (#390).

Usage:
    python3 pack.py <a.dflow> [--overlay <b.dflow>] [--aflow <run>/aflow] [--check] -o view.html

The output needs no server and no other file. Binary columns are embedded as base64. A record
over ~12 MB of columns is refused; view it from its folder instead.

--aflow embeds the streams the occupancy page's aflow lanes read (#390 step 3c): each node's rows, its
L2's bank accesses and slot operations, its Streamer's fires, and its receivers' results, words and FIFOs. The PE, lane and
edge frames, and the rows' words, are the array page's, and the largest by far: they are left out
(embedded empty), and the page says so. An aflow sits beside a record timed in picoseconds (a run's
dflow/, version 7), so --aflow refuses a version-6 A.

--check runs the checkers on A and its aflow (dflow_mesh_check.py on a version-7 A, dflow_check.py on a
version-6 one; aflow_check.py) and embeds their --json reports: the page's invariants panel lists each
violation each checker keeps (20 an invariant; the panel counts the rest), and a click opens the clock or event
it names (#390 step 4c). A version-6 record's violations name steps and residencies, not events, so they open
nothing. A checker that cannot read its record is named in the panel, not embedded as a pass.

--aflow-b embeds a second run's aflow beside A's, of the same program, and aflow_diff.py's join of the two (--json
--pairs, #390 step 6b): each matched bank access, slot operation and fire of B is outlined on A's lane at B's time,
the first divergence in red, and the page jumps to it. A pair of records aflow_diff.py cannot join is refused.

Exit codes: 0 written; 2 a record could not be read, or is not timed.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKER = "<!--OCC_EMBED-->"
MAX_BYTES = 12 * 1024 * 1024
# The aflow streams the occupancy lanes read (aflow_lanes.js); the others are embedded empty.
AFLOW_STREAMS = ("rows", "banks", "slots", "results", "rwords", "fifos", "fires")


def bundle(path):
    d = Path(path)
    manifest = (d / "manifest.json").read_text(encoding="utf-8")
    m = json.loads(manifest)
    if m.get("format") != "kpu-dflow":
        raise ValueError(f"{path}: not a kpu-dflow bundle")
    if m.get("version") not in (6, 7) or not m.get("time"):
        raise ValueError(f"{path}: a {m.get('level', '?')} record with no time; occupancy needs a timed "
                         "level's record (kpu-run --dflow-lt1 or --dflow-lca)")
    # The size first, from the files' sizes, before reading or encoding any of them.
    # Keyed by the manifest's own path for each table, which the page looks up exactly.
    names = [t["file"] for t in m["tables"].values()]
    total = sum((d / n).stat().st_size for n in names)
    if total > MAX_BYTES:
        raise ValueError(f"{path}: the columns are {total} bytes; view it from its folder instead")
    bins = {n: base64.b64encode((d / n).read_bytes()).decode("ascii") for n in names}
    return {"manifest": manifest, "bins": bins}, m


def aflow(path):
    """A run's aflow record, its occupancy streams embedded and the rest left empty."""
    d = Path(path).resolve()
    manifest = (d / "manifest.json").read_text(encoding="utf-8")
    m = json.loads(manifest)
    if m.get("format") != "kpu-aflow":
        raise ValueError(f"{path}: not a kpu-aflow record")
    keep, left, where = [], set(), {}
    for n in m["nodes"]:
        for k, f in n["streams"].items():
            if not isinstance(f, str) or "/" in f or "\\" in f or f in (".", ".."):
                raise ValueError(f"{path}: node {n.get('node')} names a stream file {f!r} outside its folder")
            if k in AFLOW_STREAMS:
                # resolved, so a link out of the folder is refused rather than embedded (CodeRabbit's local review)
                at = (d / f).resolve()
                try:
                    at.relative_to(d)   # not Path.is_relative_to, which Python 3.8 lacks (CodeRabbit on #983)
                except ValueError:
                    raise ValueError(f"{path}: node {n.get('node')}'s stream {f!r} leads outside its folder") from None
                keep.append(f)
                where[f] = at
            else:
                left.add(k)
    total = sum(where[f].stat().st_size for f in keep)
    if total > MAX_BYTES:
        raise ValueError(f"{path}: its occupancy streams are {total} bytes; view it from its folder instead")
    bins = {}
    for n in m["nodes"]:
        for k, f in n["streams"].items():
            bins[f] = base64.b64encode(where[f].read_bytes()).decode("ascii") if k in AFLOW_STREAMS else ""
    return {"manifest": manifest, "bins": bins, "left_out": sorted(left)}, m


TRACE = HERE.parents[1] / "trace"


def report(script, record):
    """A checker's --json report on `record`: its JSON (exit 0, or 1 for violations), else an error string."""
    p = subprocess.run([sys.executable, str(TRACE / script), str(record), "--json"], capture_output=True, text=True)
    if p.returncode in (0, 1):
        try:
            return json.loads(p.stdout), None
        except ValueError:
            pass
    try:   # dflow_check.py and dflow_mesh_check.py print a record they cannot read as {"error"} on stdout (CodeRabbit on #986)
        tail = json.loads(p.stdout)["error"]
    except (ValueError, KeyError, TypeError):
        tail = (p.stderr.strip().splitlines() or ["no report"])[-1]
    return None, f"{script} could not check {record} (exit {p.returncode}): {tail}"


def violations(k):
    """The checkers' violations, every one: aflow_check's total, and dflow_mesh_check's (or dflow_check's) counts, not
    the messages each keeps (20 an invariant; CodeRabbit on #986)."""
    n = 0
    if k.get("aflow"):
        a = k["aflow"]
        n += a["total"] if isinstance(a.get("total"), int) else len(a.get("violations", []))
    if k.get("dflow"):
        d = k["dflow"]
        n += max(len(d.get("violations", [])), sum(v for v in (d.get("counts") or {}).values() if isinstance(v, int)))
    return n


def checks(dflow, version, aflow_dir):
    """The checkers' reports, for the page's invariants panel: {"dflow", "aflow", "errors"}."""
    out = {"dflow": None, "aflow": None, "errors": []}
    out["dflow"], e = report("dflow_mesh_check.py" if version == 7 else "dflow_check.py", dflow)
    if e:
        out["errors"].append(e)
    if aflow_dir:
        out["aflow"], e = report("aflow_check.py", aflow_dir)
        if e:
            out["errors"].append(e)
    return out


def join(a_dir, b_dir):
    """aflow_diff.py --json --pairs on two aflow folders: its report, the page's overlay of B on A's lanes. A record it
    cannot read is refused (ValueError): an overlay with no join would draw nothing it could stand behind."""
    p = subprocess.run([sys.executable, str(TRACE / "aflow_diff.py"), str(a_dir), str(b_dir), "--json", "--pairs"],
                       capture_output=True, text=True)
    try:
        rep = json.loads(p.stdout)
    except ValueError:
        rep = {"error": (p.stderr.strip().splitlines() or ["no report"])[-1]}
    if p.returncode not in (0, 1) or "nodes" not in rep:
        raise ValueError(f"aflow_diff.py could not join {a_dir} and {b_dir} (exit {p.returncode}): {rep.get('error')}")
    return rep


def main():
    ap = argparse.ArgumentParser(description="Embed timed .dflow records in the resource-occupancy viewer.")
    ap.add_argument("bundle")
    ap.add_argument("--overlay", help="a second record of the same program, joined event by event")
    ap.add_argument("--aflow", help="the run's aflow/ folder, drawn beside A (a version-7 A, in picoseconds)")
    ap.add_argument("--aflow-b", help="a second run's aflow/, of the same program: its bank accesses, slot operations "
                                      "and fires drawn beside A's, joined by aflow_diff.py (#390 step 6b)")
    ap.add_argument("--check", action="store_true", help="run the checkers on A and its aflow, and embed their reports")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    try:
        ea, ma = bundle(a.bundle)
        eb, mb = bundle(a.overlay) if a.overlay else (None, None)
        ef, mf = aflow(a.aflow) if a.aflow else (None, None)
        if ef and ma.get("version") != 7:
            raise ValueError(f"{a.bundle}: a version-{ma.get('version')} record, timed in cycles; an aflow is drawn "
                             "beside a run's dflow/ (version 7, in picoseconds)")
        if a.aflow_b and not a.aflow:
            raise ValueError("--aflow-b is drawn beside A's aflow: give --aflow too")
        eg, mg = aflow(a.aflow_b) if a.aflow_b else (None, None)
        ed = join(a.aflow, a.aflow_b) if a.aflow_b else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        print(f"pack: {e}", file=sys.stderr)
        sys.exit(2)
    page = (HERE / "index.html").read_text(encoding="utf-8")
    if MARKER not in page:
        print("pack: index.html has no embed marker", file=sys.stderr)
        sys.exit(2)
    # Every "<" escaped (a JSON string's \u003c decodes to it): no "</script>" and no "<!--" can
    # end or bend the script element the payload sits in.
    # The aflow lanes' scripts (#390 step 3), inlined: a packed page has no folder beside it to load them from.
    for src, path in (("../array/array_data.js", HERE.parent / "array" / "array_data.js"),
                      ("aflow_lanes.js", HERE / "aflow_lanes.js")):
        tag = f'<script src="{src}"></script>'
        code = path.read_text(encoding="utf-8")
        if tag not in page or "</script" in code.lower():
            print(f"pack: cannot inline {src}", file=sys.stderr)
            sys.exit(2)
        page = page.replace(tag, f"<script>\n{code}</script>", 1)
    ek = checks(a.bundle, ma.get("version"), a.aflow) if a.check else None
    payload = json.dumps({"a": ea, "b": eb, "f": ef, "k": ek, "g": eg, "d": ed}).replace("<", "\\u003c")
    page = page.replace(MARKER, f"<script>window.OCC_EMBED = {payload};</script>", 1)
    Path(a.output).write_text(page, encoding="utf-8")
    print(f"pack: {a.output} ({len(page) // 1024} KiB, program {ma['program']['name']}, {ma['level']}"
          + (f", overlaid with {mb['level']}" if mb else "")
          + (f", its aflow version {mf['version']} ({len(mf['nodes'])} nodes)" if mf else "")
          + (f", beside B's aflow ({'differs' if ed['differ'] else 'the same'})" if ed else "")
          + (f", checked: {violations(ek)} violation(s)"
             + (f", {len(ek['errors'])} checker(s) could not run" if ek['errors'] else "") if ek else "") + ")")


if __name__ == "__main__":
    main()
