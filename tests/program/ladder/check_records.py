#!/usr/bin/env python3
"""The movement ladder's machine records (#937): each rung run by kpu-run --run-dir, its records checked.

For every rung with a "records" section in its sidecar (tests/program/ladder/<rung>.expect.json):
  - kpu-run runs it on its deck into a run directory;
  - every record passes its checker: tflow/ and lt2.tflow/ (tflow_check.py, TF1-TF17), dflow/ and lb.dflow
    (dflow_check.py), each DMA engine's mem*.mflow (mflow_check.py, M1-M11), and node 0's PE-array dataflow,
    aflow/ (aflow_check.py, A0-A29; kpu-run --aflow on, #1001 step 4);
  - each engine's DRAM traffic is the sidecar's: its loads, stores and bytes read and written. An engine the sidecar
    does not name moved nothing;
  - each record twin, a copy of one record with fields edited, fails its checker by exactly the rules it states: its
    rule (with a piece of the message), and any other the edit breaks too. A checker that passes the broken twin
    checks nothing.

usage: check_records.py <kpu-run> <out dir> [rung ...]
"""

import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRACE = ROOT / "tools" / "trace"
DECKS = ROOT / "tests" / "program" / "deploy"
sys.path.insert(0, str(TRACE))
import aflow_check as ac   # noqa: E402  the aflow streams' layouts, for a twin's edit

CHECKERS = {"tflow": "tflow_check.py", "dflow": "dflow_check.py", "mflow": "mflow_check.py", "aflow": "aflow_check.py"}
RECORDS = ("tflow", "dflow", "mflow", "aflow")


def kind(record):
    """The checker a record takes, from its name: tflow/, lt2.tflow/, dflow/, lb.dflow, mem*.mflow, aflow/."""
    for k in ("mflow", "tflow", "dflow", "aflow"):
        if record.endswith(k):
            return k
    raise ValueError(f"no checker for {record}")


def check(record_path, *extra):
    """The checker's report on a record: (exit code, report or None)."""
    p = subprocess.run([sys.executable, str(TRACE / CHECKERS[kind(record_path.name)]), str(record_path), "--json",
                        *extra], capture_output=True, text=True)
    try:
        return p.returncode, json.loads(p.stdout)
    except json.JSONDecodeError:
        return p.returncode, None


def edit_column(bundle, table, column, row, value):
    """Set one cell of a columnar record's table (its manifest names each column's file, offset and type)."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    t = manifest["tables"][table]
    c = next(c for c in t["columns"] if c["name"] == column)
    fmt, size = {"u8": ("<B", 1), "u16": ("<H", 2), "u32": ("<I", 4), "u64": ("<Q", 8), "f64": ("<d", 8)}[c["dtype"]]
    if value == "makespan":
        value = manifest["makespan"]
    path = bundle / t["file"]
    b = bytearray(path.read_bytes())
    struct.pack_into(fmt, b, c["offset"] + row * size, float(value) if fmt == "<d" else int(value))
    path.write_bytes(bytes(b))


def rows(bundle, table):
    """A columnar record's table, as a list of {column: value}."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    t = manifest["tables"][table]
    out = [{} for _ in range(t["rows"])]
    for c in t["columns"]:
        fmt, size = {"u8": ("<B", 1), "u16": ("<H", 2), "u32": ("<I", 4), "u64": ("<Q", 8),
                     "f64": ("<d", 8)}[c["dtype"]]
        b = (bundle / t["file"]).read_bytes()
        for i in range(t["rows"]):
            out[i][c["name"]] = struct.unpack_from(fmt, b, c["offset"] + i * size)[0]
    return out, manifest


def residencies(bundle):
    """Each L3 residency of a tile-flow record, as "A[0,0] @ l3[1]:6 bank 2", sorted."""
    res, m = rows(bundle, "residency")
    name = lambda t: f"{m['tiles'][t][0]}[{m['tiles'][t][1]},{m['tiles'][t][2]}]"
    return sorted(f"{name(r['tile'])} @ l3[{r['l3_tile']}]:{r['slot']} bank {r['bank']}" for r in res)


def edit_manifest(bundle, key, value):
    """Set a manifest field, its path dotted: dram_timing.params.tRCD; a list's item by its index,
    nodes.0.commands.1.stream."""
    path = bundle / "manifest.json"
    m = json.loads(path.read_text())
    *parents, last = key.split(".")
    step = lambda node, k: int(k) if isinstance(node, list) else k
    node = m
    for k in parents:
        node = node[step(node, k)]
    node[step(node, last)] = value
    path.write_text(json.dumps(m))


def aflow_layout(manifest, stream):
    """An aflow stream's fixed-width record and its fields, in the record's version (the framed pes and lanes
    streams have none)."""
    L = ac.LAYOUTS[manifest["version"]]
    own = {"rows": (L.row, L.row_keys), "edges": (L.edge, L.edge_keys)}
    fixed = {"fires": (ac.FIRE, ("fired",) + ac.GATES + ("command", "binding")), "results": (ac.RESULT, ac.RESULT_KEYS), "rwords": (ac.RWORD, ac.RWORD_KEYS),
             "banks": (ac.BANK, ac.BANK_KEYS), "slots": (ac.SLOT, ac.SLOT_KEYS), "east": (ac.EAST, ac.EAST_KEYS)}
    if stream not in own and stream not in fixed:
        raise ValueError(f"an aflow twin edits a fixed-width stream's record, not {stream}'s")
    return own.get(stream) or fixed[stream]


def whole(x):
    """A whole number, as a sidecar writes one: an int, not a bool."""
    return isinstance(x, int) and not isinstance(x, bool)


def edit_aflow(bundle, e):
    """Set one field of one record of an aflow stream: `stream`, `field`, and the record, the `nth` (from 0) of those
    whose fields are as `where` gives them (node 0's, or `node`'s). `value` is a number, or `{"add": n}` to the field's
    own value."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    st, keys = aflow_layout(manifest, e["stream"])
    path = bundle / manifest["nodes"][e.get("node", 0)]["streams"][e["stream"]]
    b = bytearray(path.read_bytes())
    recs = [dict(zip(keys, st.unpack_from(b, at))) for at in range(0, len(b) - st.size + 1, st.size)]
    where = e.get("where", {})
    hits = [i for i, r in enumerate(recs) if all((chr(r[k]) if k == "side" else r[k]) == v for k, v in where.items())]
    nth = e.get("nth", 0)
    if not whole(nth) or nth < 0:   # a negative index would pick from the end (#1011)
        raise ValueError(f"nth is {nth!r}: an index from 0")
    if len(hits) <= nth:
        raise ValueError(f"{e['stream']} has {len(hits)} records with {where}, not record {nth}")
    i = hits[nth]
    if e["field"] not in keys:   # else the value is set beside the record and never packed (the local review)
        raise KeyError(f"{e['stream']}'s records have no field {e['field']}: {', '.join(keys)}")
    v = e["value"]
    if isinstance(v, dict) and (set(v) != {"add"} or not whole(v["add"])):   # else a TypeError, uncaught (#1011)
        raise ValueError(f"value is {v!r}: a number, or {{\"add\": n}} with n a whole number")
    recs[i][e["field"]] = recs[i][e["field"]] + v["add"] if isinstance(v, dict) else v
    st.pack_into(b, i * st.size, *(recs[i][k] for k in keys))
    path.write_bytes(bytes(b))


def run_rung(kpu_run, name, expect, out):
    problems = []
    run_dir = out / name
    shutil.rmtree(run_dir, ignore_errors=True)
    p = subprocess.run([kpu_run, "--program", str(HERE / f"{name}.dcsp"), "--deploy", str(DECKS / expect["deck"]),
                        "--run-dir", str(run_dir), "--aflow", "on"], capture_output=True, text=True)
    if p.returncode != 0:
        return [f"kpu-run exited {p.returncode}: {p.stdout[-800:]}{p.stderr[-800:]}"]

    # Every record passes its checker.
    records = sorted([x for x in run_dir.iterdir() if x.name.endswith(RECORDS)])
    for r in records:
        code, report = check(r)
        if code != 0:
            bad = report["violations"][:3] if report else "no report"
            problems.append(f"{r.name}: its checker exited {code}: {bad}")
    for want in ("tflow", "lt2.tflow", "dflow", "lb.dflow", "mem.mflow", "aflow"):
        if not (run_dir / want).exists():
            problems.append(f"no {want} in the run directory")

    # Each L3 residency's address, as stated, in both tile-flow records: its tile, module, slot and bank.
    want_res = sorted(expect["records"]["l3"])
    for rec in ("tflow", "lt2.tflow"):
        if (run_dir / rec).exists():
            got_res = residencies(run_dir / rec)
            if got_res != want_res:
                problems.append(f"{rec}: L3 residencies {got_res}, the sidecar says {want_res}")

    # Each DMA engine's DRAM traffic, as stated; an engine not named moved nothing.
    traffic = expect["records"]["mflow"]
    seen = set()
    for r in records:
        if kind(r.name) != "mflow":
            continue
        code, report = check(r, "--summary")
        s = report["summary"] if report else {}
        device = s.get("device", "")
        engine = next((e for e in traffic if device.endswith(e)), None)
        got = {"loads": s.get("request_kinds", {}).get("load", 0), "stores": s.get("request_kinds", {}).get("store", 0),
               "read": s.get("bytes", {}).get("read", 0), "written": s.get("bytes", {}).get("write", 0)}
        want = traffic[engine] if engine else {"loads": 0, "stores": 0, "read": 0, "written": 0}
        if engine:
            seen.add(engine)
        if got != want:
            problems.append(f"{r.name} ({device}): DRAM traffic {got}, the sidecar says {want}")
    for e in set(traffic) - seen:
        problems.append(f"no .mflow record of engine {e}")

    # Each record twin fails its checker by its rule.
    for twin in expect["records"].get("twins", []):
        what = f"twin of {twin['record']} ({twin['rule']})"
        copy = out / f"{name}.twin" / twin["record"]
        shutil.rmtree(copy.parent, ignore_errors=True)
        if not (run_dir / twin["record"]).is_dir():   # else copytree raises, and the later rungs never run (#1011)
            problems.append(f"{what}: the run has no record {twin['record']}")
            continue
        copy.parent.mkdir(parents=True)
        shutil.copytree(run_dir / twin["record"], copy)
        try:   # an edit the record cannot take (no such field or record) is the sidecar's fault, named as one
            for e in twin["edits"]:
                if "manifest" in e:
                    edit_manifest(copy, e["manifest"], e["value"])
                elif "stream" in e:
                    edit_aflow(copy, e)
                else:
                    edit_column(copy, e["table"], e["column"], e["row"], e["value"])
        except (KeyError, IndexError, ValueError, StopIteration, struct.error) as x:   # struct.error: a value its field
            # cannot hold, a negative into an unsigned one (CodeRabbit on #1008)
            problems.append(f"{what}: its edit {e} cannot be made: {x!r}")
            continue
        code, report = check(copy)
        broken = sorted({v["invariant"] for v in report["violations"]}) if report else []
        want = sorted({twin["rule"], *twin.get("also", [])})
        hit = report and any(v["invariant"] == twin["rule"] and twin.get("message", "") in v["message"]
                             for v in report["violations"])
        # Exactly the rules stated: a twin that breaks its rule and another the sidecar does not name would pass
        # whichever of the two it names.
        if code != 1 or not hit or broken != want:
            problems.append(f"{what}: the checker exited {code} and reported {broken or 'nothing'}; "
                            f"the sidecar says {want}" + ("" if hit else f", {twin['rule']} with "
                                                          f"\"{twin.get('message', '')}\""))
    return problems


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    kpu_run, out = argv[1], Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    only = set(argv[3:])
    failed = 0
    checked = 0
    for ef in sorted(HERE.glob("*.expect.json")):
        name = ef.name[: -len(".expect.json")]
        expect = json.loads(ef.read_text())
        if "records" not in expect or (only and name not in only):
            continue
        checked += 1
        try:   # a sidecar or checker fault this rung does not catch is its failure, not the end of the run (#1011)
            problems = run_rung(kpu_run, name, expect, out)
        except Exception as x:   # noqa: BLE001
            problems = [f"the check stopped: {x!r}"]
        print(f"{'FAIL' if problems else 'ok  '} {name}")
        for p in problems:
            print(f"     {p}")
        failed += bool(problems)
    if checked == 0:
        print("no rung has a records section")
        return 1
    print(f"{checked - failed} of {checked} rungs' records as stated")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
