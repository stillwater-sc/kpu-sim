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
# no trace. A run before #837 named it l0, trace.l0: a run directory written then still checks.
OPTIONAL = {"dmm": {"tflow": "tflow", "mflow": "mem.mflow", "tileops": "trace.tileops", "l0": "trace.l0"}}
TRACES = (("tileops", "trace.tileops"), ("l0", "trace.l0"))   # the trace's artifact key and file, today's first
OPTIONAL_PATTERNS = {"dmm": [(re.compile(r"mflow_dma([1-9][0-9]*)"), "mem.dma{}.mflow")]}
STATUSES = ("running", "ok", "failed", "error")
DIRECTORIES = {"mflow", "xue", "dflow", "lb_dflow", "tflow"}   # the artifacts that are bundles (directories), not files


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
            # Its magic is KPUTILEOPS, or KPUL0 from a run before the rename (#837).
            if not text.startswith((b"KPUTILEOPS ", b"KPUL0 ")) or not text.rstrip().endswith(b"\nEND"):
                bad.append(f"{name} is not a whole tile-op trace (it starts with KPUTILEOPS and ends with END)")
        elif m.get("status") not in ("ok", "failed") and key in arts_any:
            bad.append(f"artifact {key} is {arts_any[key]!r}, not {name}")
    if (d / "run.json.tmp").exists():
        bad.append("run.json.tmp was left behind")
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
