#!/usr/bin/env python3
"""A run without L-CA leaves no earlier run's machine records in its run directory (#872).

Usage: test_stale_machine_records.py <run-dir> <kpu-run> <args...>

1. A run of every level (L-CA runs) writes the machine's records.
2. The same run with --level resource-transactional (L-CA does not run) removes them, an earlier deployment's
   extra engine's mem.dma12.mflow among them, and run.json names none.
3. A run that fails on its trace output (/dev/full) removes them too, and run.json says it failed.
4. A file named mem.dma.mflow (no engine number) is no machine record: kept, and the run is not refused.
5. A counters.json, or a structure.json, that is not the run's own is refused before anything is written (exit 2),
   and kept.

Exit 0 when all hold.
"""
import json
import os
import shutil
import subprocess
import sys

MACHINE = ["dflow", "xue", "lb.dflow", "structure.json", "counters.json", "mem.mflow"]


def present(d: str) -> list:
    """The machine records in `d`: MACHINE's, and every engine's memory-flow bundle."""
    return sorted(set(m for m in MACHINE if os.path.exists(os.path.join(d, m))) |
                  set(n for n in os.listdir(d) if n.startswith("mem.") and n.endswith(".mflow")))


def main() -> int:
    d, cmd = sys.argv[1], sys.argv[2:] + ["--run-dir", sys.argv[1]]
    shutil.rmtree(d, ignore_errors=True)
    bad = []

    a = subprocess.run(cmd, capture_output=True, text=True)
    written = [m for m in MACHINE if os.path.exists(os.path.join(d, m))]
    if a.returncode != 0 or written != MACHINE:
        bad.append(f"the full run: exit {a.returncode}, wrote {written}, want {MACHINE}")

    # An earlier run on a deployment with more DMA engines left engine 12's record too.
    shutil.copytree(os.path.join(d, "mem.mflow"), os.path.join(d, "mem.dma12.mflow"))

    b = subprocess.run(cmd + ["--level", "resource-transactional"], capture_output=True, text=True)
    left = present(d)
    arts = json.load(open(os.path.join(d, "run.json"))).get("artifacts", {})
    named = [k for k in ("dflow", "xue", "lb_dflow", "structure", "counters", "mflow") if k in arts]
    if b.returncode != 0 or left or named:
        bad.append(f"the run without L-CA: exit {b.returncode}, left {left}, run.json names {named}\n{b.stderr[-400:]}")

    # A run whose trace output fails (the disk is full) fails before its records are written: it too leaves none
    # of the earlier run's.
    full = subprocess.run(cmd, capture_output=True, text=True)
    e = subprocess.run(cmd + ["--level", "resource-transactional", "--emit-tileops-result", "/dev/full"],
                       capture_output=True, text=True)
    left = present(d)
    status = json.load(open(os.path.join(d, "run.json"))).get("status")
    if full.returncode != 0 or e.returncode != 2 or left or status != "error":
        bad.append(f"a failed trace output: exit {full.returncode}, then {e.returncode}, status {status}, left {left}")

    # A name that is no engine's (mem.dma.mflow: no number) is not a machine record: kept, and not refused.
    stray = os.path.join(d, "mem.dma.mflow")
    with open(stray, "w") as f:
        f.write("not a record\n")
    g = subprocess.run(cmd + ["--level", "resource-transactional"], capture_output=True, text=True)
    if g.returncode != 0 or not os.path.exists(stray):
        bad.append(f"a stray mem.dma.mflow: exit {g.returncode}, kept {os.path.exists(stray)}, stderr {g.stderr[-300:]!r}")
    os.remove(stray)

    # A counters.json with the counters' two arrays and more is someone else's: refused, and kept.
    counters = os.path.join(d, "counters.json")
    with open(counters, "w") as f:
        json.dump({"domains": [], "rows": [], "note": "mine"}, f)
    h = subprocess.run(cmd + ["--level", "resource-transactional"], capture_output=True, text=True)
    kept = os.path.exists(counters)
    if h.returncode != 2 or "counters.json is not a record this run writes" not in h.stderr or not kept:
        bad.append(f"a foreign counters.json: exit {h.returncode}, kept {kept}, stderr {h.stderr[-300:]!r}")
    if kept:
        os.remove(counters)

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
