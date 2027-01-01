#!/usr/bin/env python3
"""
Chain checker (#1023 step 5; docs/plans/station-view-and-dependency-flows.md §3.4).

Checks a machine run's dependency chains, from the causes L-CA recorded (`causes.bin` in the run's `dflow/`), and
lists its bubbles. A result is a DRAIN or COMBINE into L2: the Combiner's write of a command's result. Its chain is
complete when
    back      every operand reaches DRAM: the data edges, walked back from the result, end only at DMA Loads, or at
              reads of a tile the program preloaded into L3 (#1057), which no event delivered;
    forward   the result reaches its tile's write into L3, and its DMA Store when the program stores the tile; or the
              program holds it to the end in L2 (`reads 0`: the run finished, no drain or store step of its tile,
              and its L2 residency of that tile has no reader).
A bubble is an event of a chain whose last gate is order or credit, opened after its data was ready: the machine had
the data and waited. Its cost is that wait. Bubbles are reported, not violations.

The rule is the debug server's `chains` window (tools/debug-server/kpu_debug/machine.py): this tool is its command
line, so the check and the Machine view's lens never disagree.

Usage:
    python3 chain_check.py <run dir> [--json] [--verbose] [--results N]

    <run dir>     a kpu-run --run-dir: its run.json names the dflow/ record, recorded at L-CA
    --results N   the run must have exactly N results (a rung or matmul whose results vanish fails)
    --verbose     also list each complete chain, and every bubble

Exit codes (as dflow_check.py's and mflow_check.py's):
    0  every chain is complete
    1  a chain is incomplete, or the run has not --results results: parse the report and fix the root cause
    2  the run could not be read, or it recorded no causes: there are no chains to check
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "debug-server"))
from kpu_debug import machine  # noqa: E402


def _name(e):
    tile = f" {e['tile_name']}" if e.get("tile_name") else ""
    return f"{e['kind']} #{e['id']}{tile} on {e['lane']}"


def load(d):
    """The run's chains window. Raises machine.Unreadable when there is none to check."""
    d = Path(d)
    try:
        m = json.loads((d / "run.json").read_text())
    except (OSError, ValueError) as e:
        raise machine.Unreadable(f"{d}: no readable run.json ({e})")
    if not isinstance(m, dict) or m.get("format") != "kpu-run":
        raise machine.Unreadable(f"{d}/run.json is not a kpu-run run")
    run = machine.MachineRun(d, m)
    try:
        c = run.chains({"limit": str(machine.MAX_ROWS)})
    except machine.BadQuery as e:   # the run recorded no transactions
        raise machine.Unreadable(f"{d}: {e}")
    if not c["causes"]:
        raise machine.Unreadable(f"{d}: {c['note']}")
    if c["truncated"]:
        raise machine.Unreadable(f"{d}: more than {machine.MAX_ROWS} results")
    return c


def report(c, results=None):
    """(ok, the violations, the bubbles): each violation a line; the bubbles once each, though chains share them."""
    bad = []
    if results is not None and len(c["results"]) != results:
        bad.append(f"{len(c['results'])} results, not the {results} expected")
    for r in c["results"]:
        if r["complete"]:
            continue
        back = [_name(e) for e in r["missing"] if e["dir"] == "back"]
        fwd = [_name(e) for e in r["missing"] if e["dir"] == "fwd"]
        why = []
        if back:
            why.append("back, its data stops at " + ", ".join(back) + ", not a DMA Load or a preloaded tile")
        if fwd:
            to = "its DMA Store" if r["stored"] and r["reaches_l3"] else "an L3 write of its tile"
            why.append("forward, it stops at " + ", ".join(fwd) + f", short of {to}")
        bad.append(f"{_name(r['event'])}: incomplete: " + "; ".join(why or ["no reason recorded"]))
    bubbles = {}
    for r in c["results"]:
        for b in r["bubbles"]:
            bubbles.setdefault(b["event"], b)
    return not bad, bad, [bubbles[k] for k in sorted(bubbles)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1].strip())
    ap.add_argument("run")
    ap.add_argument("--json", action="store_true", help="machine-readable report")
    ap.add_argument("--verbose", action="store_true", help="also list each complete chain, and every bubble")
    ap.add_argument("--results", type=int, help="the number of results the run must have")
    args = ap.parse_args(argv)
    try:
        c = load(args.run)
    except machine.Unreadable as e:
        if args.json:
            print(json.dumps({"ok": False, "error": str(e)}))
        else:
            print(f"chain_check: cannot read {args.run}: {e}", file=sys.stderr)
        return 2
    ok, bad, bubbles = report(c, args.results)
    cost = sum(b["cost_ps"] for b in bubbles)
    if args.json:
        print(json.dumps({"ok": ok, "results": len(c["results"]), "complete": c["complete"],
                          "incomplete": c["incomplete"], "violations": bad, "bubbles": bubbles,
                          "bubble_cost_ps": cost, "chains": c["results"]}))
        return 0 if ok else 1
    n = len(c["results"])
    print(f"chain_check: {args.run}: {n} result{'s' if n != 1 else ''}, {c['complete']} complete, "
          f"{c['incomplete']} incomplete; {len(bubbles)} bubble{'s' if len(bubbles) != 1 else ''}, {cost} ps")
    for line in bad:
        print(f"  FAIL {line}")
    if args.verbose:
        for r in c["results"]:
            if r["complete"]:
                end = "held in L2" if r.get("held") else "stored to DRAM" if r["reaches_dram"] else "written to L3"
                to = "DRAM" if not r.get("preloaded") else \
                    f"DRAM and {r['preloaded']} read(s) of preloaded tiles" if r.get("loads") else \
                    f"{r['preloaded']} read(s) of preloaded tiles"
                print(f"  ok   {_name(r['event'])}: {r['back_events']} events back to {to}; {end}")
        for b in bubbles:
            print(f"  bubble {b['event']}: waited {b['cost_ps']} ps on its {b['gate']} gate ({b['kind']}"
                  + (f", opened by event {b['by']}" if b.get("by") is not None else "") + ") with its data ready")
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
