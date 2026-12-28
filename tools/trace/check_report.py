#!/usr/bin/env python3
"""
The checkers' reports on a run, for the occupancy page's invariants panel and its bank causes (#390 steps 4c and 5):
dflow_mesh_check.py (or dflow_check.py on a version-6 record) on a dflow, and aflow_check.py --summary on the aflow
beside it, each run with --json. One place runs them: pack.py --check embeds the result, and the debug server's
/api/check serves it, so a packed page and a served one draw the same report.

    checks(dflow, version, aflow_dir) -> {"dflow": report | None, "aflow": report | None, "errors": [str]}

A checker that cannot read its record (exit 2, or no JSON) gives no report, and its error names it: never a pass.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import json
import subprocess
import sys
from pathlib import Path

TRACE = Path(__file__).resolve().parent
TIMEOUT = 600   # seconds a checker may take on one record


def report(script, record, extra=()):
    """A checker's --json report on `record`: (its JSON, None) on exit 0, or 1 for violations; else (None, an error
    string naming the checker, the record and its reason)."""
    try:
        p = subprocess.run([sys.executable, str(TRACE / script), str(record), "--json", *extra], capture_output=True,
                           text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, f"{script} could not check {record}: it ran past {TIMEOUT} s"
    if p.returncode in (0, 1):
        try:
            return json.loads(p.stdout), None
        except ValueError:
            pass
    try:   # dflow_check.py and dflow_mesh_check.py print a record they cannot read as {"error"} on stdout (#986)
        tail = json.loads(p.stdout)["error"]
    except (ValueError, KeyError, TypeError):
        tail = (p.stderr.strip().splitlines() or ["no report"])[-1]
    return None, f"{script} could not check {record} (exit {p.returncode}): {tail}"


def violations(k):
    """The checkers' violations, every one: aflow_check's total, and dflow_mesh_check's (or dflow_check's) counts, not
    the messages each keeps (20 an invariant; #986)."""
    n = 0
    if k.get("aflow"):
        a = k["aflow"]
        n += a["total"] if isinstance(a.get("total"), int) else len(a.get("violations", []))
    if k.get("dflow"):
        d = k["dflow"]
        n += max(len(d.get("violations", [])), sum(v for v in (d.get("counts") or {}).values() if isinstance(v, int)))
    return n


def checks(dflow, version, aflow_dir):
    """The checkers' reports on a dflow (its manifest's `version`) and, when given, the aflow beside it: {"dflow",
    "aflow", "errors"}. The aflow's carries --summary, whose `causes` are each node's bank waits by the margin rule."""
    out = {"dflow": None, "aflow": None, "errors": []}
    out["dflow"], e = report("dflow_mesh_check.py" if version in (7, 8) else "dflow_check.py", dflow)
    if e:
        out["errors"].append(e)
    if aflow_dir:
        out["aflow"], e = report("aflow_check.py", aflow_dir, ("--summary",))
        if e:
            out["errors"].append(e)
    return out
