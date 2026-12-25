#!/usr/bin/env python3
"""
aflow_diff.py -- join two PE-array dataflow records access by access, and say where they diverge (#390 step 6).

    python3 tools/trace/aflow_diff.py <a/aflow> <b/aflow> [--json] [--tolerance-ps N] [--show K]

Two aflow records (version 7) of the same program -- kpu-sim's (kpu-run --aflow) and the RTL's, which writes the
same format (#386's rule: the format is kpu-sim's, and the RTL does not fork it), or two kpu-sim runs on different
decks -- are joined node by node (the manifest's `node`) on three streams, each by identity, never by position:

    banks   (client, kind, slot, row, tile), the n-th such access in service order
    slots   (slot, op, tile), the n-th such operation in order
    fires   (command), the n-th firing of that command

A tile is its name when the manifest's `tiles` names its key (a mesh run's key is the run's own number, so two runs
can key one tile differently: the name is identity, the key is not), else its matrix and indices. The slot is the
program's L2 slot (each L2 slot a program names, L-CA executes), so it is identity. A bank access's
bank and port are where the L2's layout puts it, not identity: a matched access whose bank or port differs is
reported as placed differently, once per access, and is still compared in time.

Times are compared in picoseconds, each record's clocks converted by its own L2 and KPU periods and phases (the two
runs need not share a clock): a bank access at its served edge, a slot operation at its L2 edge, a fire at its KPU
edge. A node whose L2 was not observed is joined on its fires only, on the manifest's KPU clock. A record before
version 7 is refused (exit 2): its L2 clock has no phase, so its times are not exact, and it has no slots.

With --pairs, the --json report gives each stream's matched pairs as [A's index, B's index] into each record's stream,
in file order, and the first divergence's pair as first_pair: the occupancy page draws B's item beside A's from them
(#390 step 6b), and computes no join of its own.

It reports, per node and stream:
  - the items only one record has, by key (the first --show of them);
  - the first divergence: the earliest matched item, in A's time, whose times differ by more than --tolerance-ps;
  - the largest divergence, and the matched items placed differently.

It is a debugging tool, not a CI gate, as dflow_diff.py is: CI checks each record (aflow_check.py), never two
against each other. Exit 0 when the records join with nothing one-sided, no divergence past the tolerance and
nothing placed differently, 1 when they differ, 2 when a record cannot be read.

Standard library only.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aflow_check as ac  # noqa: E402

TILE = ("matrix", "ti", "tj", "tk")
STREAMS = ("banks", "slots", "fires")


def _indexed(items):
    """Each item given its place in its stream, `index` (file order): the pairs name items by it."""
    for i, it in enumerate(items):
        it["index"] = i
    return items


def _keyed(items, key):
    """{(key, n): item} with n the item's occurrence of its key, in the order given."""
    seen, out = defaultdict(int), {}
    for it in items:
        k = key(it)
        out[(k, seen[k])] = it
        seen[k] += 1
    return out


def tile_of(names):
    """An item's tile identity: its name when `names` (the manifest's tiles) names its key, else its matrix and
    indices."""
    def tile(it):
        if it["matrix"] == 0 and str(it["ti"]) in names and it["tj"] == 0 and it["tk"] == 0:
            return names[str(it["ti"])]
        return tuple(it[t] for t in TILE)
    return tile


def streams(node, manifest):
    """A node's joinable streams: {stream: ({(key, n): item}, time_ps(item) -> int, name(key) -> str)}, from its
    record's manifest (its tiles and KPU clock). Raises ac.Unreadable on a stream that is not whole records."""
    raw, bad, out, l2 = node["raw"], [], {}, node["l2"]
    names = manifest.get("tiles")
    tile = tile_of(names if isinstance(names, dict) else {})
    if l2 is not None:   # version 7: both clocks exact, [num, den] and a phase
        lp, lph, kp, kph = l2["period"], l2["phase_ps"], l2["kpu_period"], l2["kpu_phase_ps"]
        l2ps = lambda c: ac._edge(c, lp, lph)
        kpups = lambda c: ac._edge(c, kp, kph)
    else:   # an L2 not observed: the fires only, on the manifest's KPU clock
        l2ps = None
        period = (manifest.get("clock") or {}).get("period_ps") if isinstance(manifest.get("clock"), dict) else None
        if not ac._period(period):
            raise ac.Unreadable(f"node {node['node']}: no L2 observed, and the manifest's clock gives no period_ps")
        kpups = lambda c: math.floor(c * period)   # cycle::Domain::edge's floor, on the manifest's period
        # its banks and slots are not timed, but are still read whole: a partial record is unreadable here too
        if "banks" in raw:
            ac._banks(raw["banks"], bad)
        if "slots" in raw:
            ac._records(raw["slots"], bad, ac.SLOT, ac.SLOT_KEYS, "slots")
    if l2ps and "banks" in raw:
        acc = sorted(_indexed(ac._banks(raw["banks"], bad)), key=lambda a: (a["served"], a["index"]))
        out["banks"] = (_keyed(acc, lambda a: (a["client"], a["kind"], a["slot"], a["row"], tile(a))),
                        lambda a: l2ps(a["served"]),
                        lambda k: f"{_client(k[0])} ({'write' if k[1] else 'read'}) slot {k[2]} row {k[3]} of "
                                  f"{_tile(k[4])}")
    if l2ps and "slots" in raw:
        ops = _indexed(ac._records(raw["slots"], bad, ac.SLOT, ac.SLOT_KEYS, "slots"))
        out["slots"] = (_keyed(ops, lambda o: (o["slot"], o["op"], tile(o))),
                        lambda o: l2ps(o["clock"]),
                        lambda k: f"slot {k[0]} {ac.OPS[k[1]] if k[1] < len(ac.OPS) else 'op ' + str(k[1])} of "
                                  f"{_tile(k[2])}")
    if "fires" in raw:
        fires = _indexed(ac._fires(raw["fires"], bad))
        out["fires"] = (_keyed(fires, lambda f: f["command"]), lambda f: kpups(f["fired"]),
                        lambda k: f"command {k}")
    if bad:
        raise ac.Unreadable(f"node {node['node']}: " + "; ".join(bad))
    return out


def _client(c):
    return ac.CLIENTS[c] if c < len(ac.CLIENTS) else f"client {c}"


def _tile(t):
    return t if isinstance(t, str) else f"tile {t[0]}[{t[1]},{t[2]},{t[3]}]"


def diff(a, b, tolerance=0, show=10, pairs=False):
    """The two loaded records joined (ac.load's): {"nodes": [per node], "differ": bool}. Raises ac.Unreadable on a
    record before version 7, or any node's stream that is not whole records (one only one record has, too)."""
    for r in (a, b):
        if r["manifest"].get("version") not in (7, 8):   # 8 (#1001): version 7's streams and the east receiver's
            raise ac.Unreadable(f"version {r['manifest'].get('version')!r}: aflow_diff joins versions 7 and 8, whose "
                                f"clocks (the L2's and the KPU's, each [num, den] and a phase) give every time exactly")
    sa_all, sb_all = ({n["node"]: streams(n, r["manifest"]) for n in r["nodes"]} for r in (a, b))
    na, nb = ({n["node"]: n for n in r["nodes"]} for r in (a, b))
    out, differ = [], False
    for nid in sorted(set(na) | set(nb), key=lambda x: (x is None, x)):
        if nid not in na or nid not in nb:
            out.append({"node": nid, "only_in": "a" if nid in na else "b"})
            differ = True
            continue
        sa, sb = sa_all[nid], sb_all[nid]
        node = {"node": nid, "streams": {}}
        for s in STREAMS:
            if s not in sa and s not in sb:
                continue
            if s not in sa or s not in sb:
                node["streams"][s] = {"recorded_by": "a" if s in sa else "b"}
                differ = True
                continue
            (ka, ta, name), (kb, tb, _) = sa[s], sb[s]
            only_a = sorted((k for k in ka if k not in kb), key=lambda k: ta(ka[k]))
            only_b = sorted((k for k in kb if k not in ka), key=lambda k: tb(kb[k]))
            matched = sorted((k for k in ka if k in kb), key=lambda k: (ta(ka[k]), str(k)))
            first, largest, placed = None, None, []
            for k in matched:
                pa, pb = ta(ka[k]), tb(kb[k])
                d = pb - pa
                if abs(d) > tolerance and first is None:
                    first = {"key": name(k[0]), "n": k[1], "a_ps": pa, "b_ps": pb, "delta_ps": d}
                if largest is None or abs(d) > abs(largest["delta_ps"]):
                    largest = {"key": name(k[0]), "n": k[1], "a_ps": pa, "b_ps": pb, "delta_ps": d}
                if s == "banks":
                    x, y = ka[k], kb[k]
                    if (x["bank"], x["port"]) != (y["bank"], y["port"]):
                        placed.append({"key": name(k[0]), "n": k[1], "a": {"bank": x["bank"], "port": x["port"]},
                                       "b": {"bank": y["bank"], "port": y["port"]}})
            r = {"matched": len(matched), "only_a": len(only_a), "only_b": len(only_b),
                 "only_a_first": [{"key": name(k[0]), "n": k[1], "ps": ta(ka[k])} for k in only_a[:show]],
                 "only_b_first": [{"key": name(k[0]), "n": k[1], "ps": tb(kb[k])} for k in only_b[:show]],
                 "first_divergence": first, "largest_divergence": largest if largest and largest["delta_ps"] else None,
                 "placed_differently": len(placed), "placed_first": placed[:show]}
            if pairs:   # every matched pair, [A's index, B's index] in each stream's file order, in A's time order
                r["pairs"] = [[ka[k]["index"], kb[k]["index"]] for k in matched]
                r["first_pair"] = next(([ka[k]["index"], kb[k]["index"]] for k in matched
                                        if abs(tb(kb[k]) - ta(ka[k])) > tolerance), None)
            differ = differ or bool(only_a or only_b or first or placed)
            node["streams"][s] = r
        out.append(node)
    return {"nodes": out, "differ": differ, "tolerance_ps": tolerance}


def text(rep, a, b):
    lines = [f"A: {a}", f"B: {b}", f"tolerance: {rep['tolerance_ps']} ps"]
    for n in rep["nodes"]:
        if "only_in" in n:
            lines.append(f"node {n['node']}: only in {n['only_in'].upper()}")
            continue
        for s, r in n["streams"].items():
            head = f"node {n['node']} {s}:"
            if "recorded_by" in r:
                lines.append(f"{head} recorded by {r['recorded_by'].upper()} only")
                continue
            lines.append(f"{head} {r['matched']} matched, {r['only_a']} only in A, {r['only_b']} only in B, "
                         f"{r['placed_differently']} placed differently")
            for side in ("a", "b"):
                for it in r[f"only_{side}_first"]:
                    lines.append(f"  only in {side.upper()}: {it['key']} (#{it['n']}) at {it['ps']} ps")
            f = r["first_divergence"]
            if f:
                lines.append(f"  first divergence: {f['key']} (#{f['n']}) at {f['a_ps']} ps in A, {f['b_ps']} ps in B "
                             f"({f['delta_ps']:+d} ps)")
            g = r["largest_divergence"]
            if g and g != f:
                lines.append(f"  largest divergence: {g['key']} (#{g['n']}) {g['delta_ps']:+d} ps")
            for p in r["placed_first"]:
                lines.append(f"  placed differently: {p['key']} (#{p['n']}): bank {p['a']['bank']} port "
                             f"{p['a']['port']} in A, bank {p['b']['bank']} port {p['b']['port']} in B")
    lines.append("DIFFER" if rep["differ"] else "SAME within the tolerance")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--tolerance-ps", type=int, default=0, help="a time difference this large or smaller is none")
    ap.add_argument("--show", type=int, default=10, help="the one-sided and misplaced items listed per stream")
    ap.add_argument("--pairs", action="store_true",
                    help="with --json: every matched pair's stream indices, for the occupancy page's overlay")
    args = ap.parse_args()
    if args.tolerance_ps < 0 or args.show < 0:
        ap.error("--tolerance-ps and --show are not negative")
    try:
        a, b = ac.load(Path(args.a)), ac.load(Path(args.b))
        rep = diff(a, b, args.tolerance_ps, args.show, args.pairs)
    except ac.Unreadable as e:
        if args.json:
            print(json.dumps({"error": str(e)}))
        else:
            print(f"aflow_diff: {e}", file=sys.stderr)
        return 2
    print(json.dumps(rep, indent=1) if args.json else text(rep, args.a, args.b))
    return 1 if rep["differ"] else 0


if __name__ == "__main__":
    sys.exit(main())
