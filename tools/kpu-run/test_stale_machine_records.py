#!/usr/bin/env python3
"""A run without L-CA leaves no earlier run's machine records in its run directory (#872).

Usage: test_stale_machine_records.py <run-dir> <kpu-run> <args...>

1. A run of every level (L-CA runs) writes the machine's records.
2. The same run with --level resource-transactional (L-CA does not run) removes them, and run.json names none.
3. A structure.json that is not the run's own is refused before anything is written (exit 2), and kept.

Exit 0 when all three hold.
"""
import json
import os
import shutil
import subprocess
import sys

MACHINE = ["dflow", "xue", "lb.dflow", "structure.json", "counters.json", "mem.mflow"]


def main() -> int:
    d, cmd = sys.argv[1], sys.argv[2:] + ["--run-dir", sys.argv[1]]
    shutil.rmtree(d, ignore_errors=True)
    bad = []

    a = subprocess.run(cmd, capture_output=True, text=True)
    written = [m for m in MACHINE if os.path.exists(os.path.join(d, m))]
    if a.returncode != 0 or written != MACHINE:
        bad.append(f"the full run: exit {a.returncode}, wrote {written}, want {MACHINE}")

    b = subprocess.run(cmd + ["--level", "resource-transactional"], capture_output=True, text=True)
    left = [m for m in MACHINE if os.path.exists(os.path.join(d, m))]
    arts = json.load(open(os.path.join(d, "run.json"))).get("artifacts", {})
    named = [k for k in ("dflow", "xue", "lb_dflow", "structure", "counters", "mflow") if k in arts]
    if b.returncode != 0 or left or named:
        bad.append(f"the run without L-CA: exit {b.returncode}, left {left}, run.json names {named}\n{b.stderr[-400:]}")

    foreign = os.path.join(d, "structure.json")
    with open(foreign, "w") as f:
        f.write("not a record\n")
    c = subprocess.run(cmd + ["--level", "resource-transactional"], capture_output=True, text=True)
    kept = open(foreign).read() == "not a record\n"
    if c.returncode != 2 or "structure.json is not a record this run writes" not in c.stderr or not kept:
        bad.append(f"a foreign structure.json: exit {c.returncode}, kept {kept}, stderr {c.stderr[-300:]!r}")

    for m in bad:
        print("FAIL:", m)
    if not bad:
        print("ok: the run without L-CA removed", MACHINE, "and refused a foreign structure.json")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
