#!/usr/bin/env python3
"""
Check a kpu-run --run-dir directory (docs/plans/cycle-mflow-and-debug-server.md step 3): its run.json says what
ran, how it ended and where its artifacts are, and every artifact it names is there, under the fixed names. A run
directory is a mesh program's machine run (kind "dmm"); the flat machine's memory, compute and system runs retired
with its path (the one-format migration, M3d-2b-2).

Usage:
    python3 check_run_dir.py <run-dir> [--status ok|failed|error]

Exit codes: 0 the directory is what run.json says; 1 it is not; 2 there is no readable run.json.

Standard library only.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import argparse
import json
import re
import sys
from pathlib import Path

# The artifacts a run directory holds, under its fixed names, by the run's kind.
ARTIFACTS = {
    # A mesh (dcsp) program's machine run (docs/plans/domain-flow-level2-and-machine-runs.md step 1):
    # what the debug server's Machine view reads.
    "dmm": {"summary": "summary.txt", "structure": "structure.json", "xue": "xue", "dflow": "dflow", "lb_dflow": "lb.dflow",
            "counters": "counters.json"},
}
# Artifacts a run of the kind writes when it can: a mesh program's L-T1 record (the tile-flow view's, version 7; the
# one-format migration's M3b-2), written when L-T1 can time the program, not when its calls have no L-T1 cost yet.
# And each DMA engine's memory-flow record (M3c): engine 0's mem.mflow, engine e's mem.dma<e>.mflow (key mflow_dma<e>),
# written when the recorder can record the engine's actions, not a gather's or scatter's rows.
# And L-B's tile-op trace (trace.tileops), written when L-B made one and its replay reproduced L-B: a gather's rows have
# no trace. (A run before #837 named it l0, trace.l0; such a run directory no longer checks.)
# And the PE-array dataflow record (aflow/, #836), written when the run asked for it (kpu-run --aflow).
# And L-T2's record (lt2.tflow/, #286): a version-7 tile-flow record timed at L-T2, with each resource's transactions,
# written when L-T2 ran and timed the program.
OPTIONAL = {"dmm": {"tflow": "tflow", "lt2_tflow": "lt2.tflow", "mflow": "mem.mflow", "tileops": "trace.tileops",
                    "aflow": "aflow"}}
TRACES = (("tileops", "trace.tileops"),)   # the trace's artifact key and file
OPTIONAL_PATTERNS = {"dmm": [(re.compile(r"mflow_dma([1-9][0-9]*)"), "mem.dma{}.mflow")]}
STATUSES = ("running", "ok", "failed", "error")
DIRECTORIES = {"mflow", "xue", "dflow", "lb_dflow", "tflow", "lt2_tflow", "aflow"}
# The aflow record's versions, each one's streams and fixed widths (docs/02-simulation/aflow-format.md): a row, an
# edge event and a word. Version 2 adds the values: a row's words_at, an edge's value, and the words stream. Version 3
# adds the fires; version 4 the receiving buffer's result rows, result words and FIFO frames (a frame's width is the
# node's: 4 + 4 bytes a column). Version 5 has version 4's streams and widths (its stream buffers as deep as the array's
# sides: a row is one vector).
AFLOW_STREAMS = {1: ("rows", "lanes", "pes", "edges"), 2: ("rows", "lanes", "pes", "edges", "words"),
                 3: ("rows", "lanes", "pes", "edges", "words", "fires"),
                 4: ("rows", "lanes", "pes", "edges", "words", "fires", "results", "rwords", "fifos")}
AFLOW_STREAMS[5] = AFLOW_STREAMS[4]
AFLOW_WIDTHS = {1: {"rows": 32, "edges": 12}, 2: {"rows": 36, "edges": 16, "words": 4},
                3: {"rows": 36, "edges": 16, "words": 4, "fires": 44},
                4: {"rows": 36, "edges": 16, "words": 4, "fires": 44, "results": 20, "rwords": 12}}
AFLOW_WIDTHS[5] = AFLOW_WIDTHS[4]
AFLOW_STREAMS[6] = AFLOW_STREAMS[5] + ("banks",)          # version 6 (#390): the L2's bank accesses
AFLOW_WIDTHS[6] = {**AFLOW_WIDTHS[5], "banks": 38}
AFLOW_STREAMS[7] = AFLOW_STREAMS[6] + ("slots",)          # version 7 (#390 step 2): the L2's slot-pool operations
AFLOW_WIDTHS[7] = {**AFLOW_WIDTHS[6], "slots": 16}
AFLOW_STREAMS[8] = AFLOW_STREAMS[7] + ("east",)           # version 8 (#1001 step 3): the east receiver's rows
AFLOW_WIDTHS[8] = {**AFLOW_WIDTHS[7], "east": 24}


def optional_name(kind, key):
    """The name an optional artifact `key` of a run of `kind` is written under, or None when it is not one."""
    if key in OPTIONAL.get(kind, {}):
        return OPTIONAL[kind][key]
    for pat, fmt in OPTIONAL_PATTERNS.get(kind, []):
        mm = pat.fullmatch(key)
        if mm:
            return fmt.format(mm.group(1))
    return None


def is_directory(key):
    return key in DIRECTORIES or key.startswith("mflow_dma")


def check_aflow(a):
    """The aflow bundle's shape: a kpu-aflow 1 to 8 manifest, and each node's streams there (four; five in version 2,
    with the words; six in version 3, with the fires; nine in version 4, with the receiving buffer's; ten in version
    6, with the L2's banks; eleven in version 7, with its slots; twelve in version 8, with the east receiver's),
    the fixed-width ones whole. Its invariants are aflow_check.py's (#836 PR 2)."""
    bad = []
    try:
        man = json.loads((a / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        return [f"aflow/manifest.json does not read: {e}"]
    if not isinstance(man, dict) or man.get("format") != "kpu-aflow" or type(man.get("version")) is not int \
            or man["version"] not in AFLOW_STREAMS:
        return ["aflow/manifest.json is not a version-1 to 8 kpu-aflow manifest"]
    want, widths = AFLOW_STREAMS[man["version"]], AFLOW_WIDTHS[man["version"]]
    nodes = man.get("nodes")
    if not isinstance(nodes, list):
        return ["aflow/manifest.json has no nodes list"]
    for n in nodes:
        streams = n.get("streams") if isinstance(n, dict) else None
        if not isinstance(streams, dict) or set(streams) != set(want):
            bad.append(f"aflow node {n.get('node') if isinstance(n, dict) else n!r} does not name its {len(want)} "
                       f"streams ({', '.join(want)})")
            continue
        if len({str(v) for v in streams.values()}) != len(want):
            bad.append(f"aflow node {n.get('node')} names one file for two of its streams: {streams}")
            continue
        for key, name in streams.items():
            # A stream is a file of the bundle: a bare name, on every platform (no separator, drive, root or ..).
            if not isinstance(name, str) or not name or any(c in name for c in "/\\:") or name in (".", ".."):
                bad.append(f"aflow's {key} stream {name!r} is not a file name of the bundle")
                continue
            f = a / name
            if not f.is_file():
                bad.append(f"aflow's {key} stream {name!r} is not there")
                continue
            width = widths.get(key)
            if width and f.stat().st_size % width:
                bad.append(f"aflow/{name} is not whole {width}-byte records")
    return bad


def check_xue_bin(d, m):
    """A machine run's XUE bin (#715): run.json states what --bin-ps asked for, and xue/ was recorded at it."""
    want = m.get("bin_ps")
    if not isinstance(want, int) or isinstance(want, bool) or want < 1:
        return [f"bin_ps is {want!r}, not a positive integer"]
    try:
        got = json.loads((d / "xue" / "manifest.json").read_text()).get("bin_ps")
    except (OSError, ValueError, AttributeError) as e:
        return [f"xue/manifest.json: {e}"]
    if got != want:
        return [f"xue/ is recorded in bins of {got!r} ps, but run.json's bin_ps is {want}"]
    return []


def check(d, want_status):
    try:
        m = json.loads((d / "run.json").read_text())
    except (OSError, ValueError) as e:
        print(f"check_run_dir: {d}/run.json: {e}")
        return 2
    bad = []
    if not isinstance(m, dict) or m.get("format") != "kpu-run" or m.get("version") != 1:
        print(f"check_run_dir: {d}/run.json is not a version-1 kpu-run manifest")
        return 2
    for key, kind in (("command", list), ("build", str), ("git", str), ("device", str), ("started", str),
                      ("status", str), ("artifacts", dict), ("kind", str)):
        if not isinstance(m.get(key), kind):
            bad.append(f"{key} is {m.get(key)!r}, not a {kind.__name__}")
    if isinstance(m.get("git"), str) and not (m["git"] == "unavailable" or re.fullmatch(r"[0-9a-f]{40}", m["git"])):
        bad.append(f"git is {m['git']!r}, not a full commit or 'unavailable'")
    if m.get("status") not in STATUSES:
        bad.append(f"status {m.get('status')!r} is not one of {', '.join(STATUSES)}")
    if want_status and m.get("status") != want_status:
        bad.append(f"status is {m.get('status')!r}, expected {want_status!r}")
    if isinstance(m.get("command"), list) and (not m["command"] or m["command"][0] != "kpu-run"):
        bad.append("command does not start with kpu-run")
    if m.get("status") != "running":
        if not isinstance(m.get("exit_code"), int):
            bad.append("a finished run states its exit_code")
        if not isinstance(m.get("seconds"), (int, float)) or m.get("seconds", -1) < 0:
            bad.append("a finished run states its seconds")
        expect = {"ok": (0,), "failed": (1,), "error": (1, 2)}.get(m.get("status"))
        if expect is not None and m.get("exit_code") not in expect:
            bad.append(f"status {m.get('status')} with exit_code {m.get('exit_code')}")
    # A kind of another type ([] or {}) is a diagnostic above, and has no artifacts to look up.
    kind = m.get("kind") if isinstance(m.get("kind"), str) else None
    if isinstance(m.get("kind"), str) and kind not in ARTIFACTS:
        bad.append(f"kind {kind!r} is not one of {', '.join(ARTIFACTS)}")
    res0 = m.get("result") if isinstance(m.get("result"), dict) else {}
    # A mesh run whose L-CA did not run (a program the machine does not model yet; M3d-2a, decided 2026-12-05) states
    # why, as a non-empty string, and has no machine records: its summary, and its L-T1 record when L-T1 timed it.
    not_run = kind == "dmm" and "lca_not_run" in res0
    if not_run and (not isinstance(res0["lca_not_run"], str) or not res0["lca_not_run"]):
        bad.append(f"result's lca_not_run is {res0['lca_not_run']!r}, not the reason L-CA did not run")
    if m.get("status") in ("ok", "failed") and kind in ARTIFACTS:
        want = {"summary": "summary.txt"} if not_run else ARTIFACTS[kind]
        arts = m.get("artifacts", {})
        optional = OPTIONAL.get(kind, {})
        named = arts if isinstance(arts, dict) else {}
        # Only an optional entry under its own name is inspected; any other value is a diagnostic below, not a path.
        is_opt = {k: optional_name(kind, k) for k in named if k not in want}
        extra = {k: v for k, v in named.items() if is_opt.get(k) is not None and v == is_opt[k]}
        wrong = {k: v for k, v in named.items() if is_opt.get(k) is not None and v != is_opt[k]}
        if {k: v for k, v in named.items() if is_opt.get(k) is None} != want or wrong:
            also = ({**optional, **{p.pattern: f for p, f in OPTIONAL_PATTERNS.get(kind, [])}}
                    if optional or OPTIONAL_PATTERNS.get(kind) else {})
            bad.append(f"artifacts are {arts}, expected {want}" + (f" (and optionally {also})" if also else ""))
        for key, name in {**want, **extra}.items():
            there = (d / name).is_dir() if is_directory(key) else (d / name).is_file()
            if not there:
                bad.append(f"{name} is named but is not there as a {'directory' if is_directory(key) else 'file'}")
            elif is_directory(key) and not (d / name / "manifest.json").is_file():
                bad.append(f"{name} has no manifest.json")
            elif key == "aflow":
                bad += check_aflow(d / name)
        if not_run and "aflow" in named:   # a run whose L-CA did not run recorded no PE array
            bad.append("artifacts name aflow, but L-CA did not run")
        if kind == "dmm" and not not_run:
            bad += check_xue_bin(d, m)
        res = m.get("result")
        if not isinstance(res, dict) or not isinstance(res.get("finished"), bool):
            bad.append("a run that ran states its result")
        elif m["status"] == "ok" and ((not res["finished"] and not not_run) or res.get("data_errors")
                                      or res.get("law_errors") or res.get("replay_errors")
                                      or res.get("deadlock") or res.get("violation")):
            bad.append(f"status ok, but the result says {res}")
    # L-B's tile-op trace, whatever the status: a run that fails after writing it keeps it and names it (CodeRabbit on #833).
    arts_any = m.get("artifacts") if isinstance(m.get("artifacts"), dict) else {}
    if "l0" in arts_any:   # the trace's name before #837, at any status: no run writes it now
        bad.append(f"artifact l0 ({arts_any['l0']!r}) is the tile-op trace's name before #837, retired")
    for key, name in TRACES:
        if arts_any.get(key) == name:
            t = d / name
            if not t.is_file():
                if m.get("status") not in ("ok", "failed"):   # ok and failed runs report it with their artifacts above
                    bad.append(f"{name} is named but is not there as a file")
                continue
            try:
                text = t.read_bytes()
            except OSError as e:   # unreadable: the record cannot be read, which is exit 2, not a violation
                print(f"check_run_dir: cannot read {t}: {e}")
                return 2
            # Its magic is KPUTILEOPS (#837; KPUL0, the magic before it, is refused).
            if not text.startswith(b"KPUTILEOPS ") or not text.rstrip().endswith(b"\nEND"):
                bad.append(f"{name} is not a whole tile-op trace (it starts with KPUTILEOPS and ends with END)")
        elif m.get("status") not in ("ok", "failed") and key in arts_any:
            bad.append(f"artifact {key} is {arts_any[key]!r}, not {name}")
    for left in ("run.json.tmp", "aflow.tmp"):
        if (d / left).exists():
            bad.append(f"{left} was left behind")
    for b in bad:
        print(f"  {b}")
    print(f"check_run_dir: {d}: {'FAIL' if bad else 'PASS'} ({m.get('status')}, {m.get('device')})")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--status", choices=STATUSES)
    args = ap.parse_args()
    return check(Path(args.dir), args.status)


if __name__ == "__main__":
    sys.exit(main())
