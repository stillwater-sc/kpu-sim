"""
The debug server's core (docs/plans/cycle-mflow-and-debug-server.md §3.6, step 7): finding runs,
confining paths, and knowing which viewer reads what. Plain functions with no HTTP in them, so the
full server (docs/plans/kpu-debug-server-full.md) reuses them unchanged.

    confine(base, rel)      the file `rel` names under `base`, or None if it is outside it
    discover_runs(root)     every run under `root`: run directories (their run.json) and bare
                            artifacts (an .mflow, .tflow or aflow bundle, a trace .json)
    changes(before, after)  the events between two discoveries: a run added, changed or removed
    VIEWERS                 the viewers, where they live, and what each reads

Standard library only.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import datetime
import json
import os
from pathlib import Path
from urllib.parse import quote

REPO = Path(__file__).resolve().parents[3]

# The viewers the server hosts under /view/<name>/. `reads` is the artifact kind a viewer opens
# from a URL, and `param` the query parameter it takes it in; a viewer with none is served as a
# page that opens its own files.
VIEWERS = {
    "memflow": {"dir": REPO / "tools" / "visualization" / "memflow", "page": "index.html",
                "title": "Memory-side debugger", "reads": "mflow", "param": "bundle"},
    # The DRAM views (step 9) share one directory; each is a viewer of its own. A page's
    # ../common/ still resolves to /view/common/.
    "dram-timing": {"dir": REPO / "tools" / "visualization" / "dram", "page": "timing.html",
                    "title": "DRAM timing diagram", "reads": "mflow", "param": "bundle"},
    # The tile-flow view (L-T1's tile moves): a .tflow bundle, as a csp 2 run's directory holds it (tflow/; the
    # one-format migration's M3b), or one picked by hand.
    "tileflow": {"dir": REPO / "tools" / "visualization" / "tileflow", "page": "index.html",
                 "title": "Tile-flow viewer", "reads": "tflow", "param": "bundle"},
    # The PE-array view (#836): an L-CA node's L1 stream buffers and PE registers, clock by clock, from a run's aflow/.
    "array": {"dir": REPO / "tools" / "visualization" / "array", "page": "index.html",
              "title": "PE-array view", "reads": "aflow", "param": "bundle"},
    "occupancy": {"dir": REPO / "tools" / "visualization" / "occupancy", "page": "index.html",
                  "title": "Occupancy viewer", "reads": "dflow-timed", "param": "bundle"},
    "floorplan": {"dir": REPO / "tools" / "visualization" / "floorplan", "page": "index.html",
                  "title": "Floorplan viewer", "reads": "structure", "param": "structure"},
    "domainflow": {"dir": REPO / "tools" / "visualization" / "domainflow", "page": "index.html",
                   "title": "Domain-flow viewer", "reads": "dflow", "param": "bundle"},
    "dram-bank": {"dir": REPO / "tools" / "visualization" / "dram", "page": "bank_analyzer.html",
                  "title": "DRAM bank analyzer", "reads": "mflow", "param": "bundle"},
    "dram-swim": {"dir": REPO / "tools" / "visualization" / "dram", "page": "swimlane.html",
                  "title": "DRAM request swimlanes", "reads": "mflow", "param": "bundle"},
    "dram-block": {"dir": REPO / "tools" / "visualization" / "dram", "page": "blockdiagram.html",
                   "title": "Memory block diagram", "reads": "mflow", "param": "bundle"},
    # The machine runs' view (docs/plans/debug-server-hierarchy-views.md step 5): it reads the windowed
    # API, not an artifact, so it is opened per run (a run's `views`), as ?run=<run id>.
    "machine": {"dir": REPO / "tools" / "visualization" / "machine", "page": "index.html",
                "title": "Machine view", "reads": None, "param": None},
    # A Chrome trace has no browser view of its own: it opens in Perfetto. The LPDDR5 controller's
    # Chrome DRAM trace is retired (step 11); its views read the .mflow record.
}
# Shared scripts the viewers load by relative path (../common/mflow.js): served beside them.
SHARED = {"common": REPO / "tools" / "visualization" / "common"}

MAX_DEPTH = 6   # how deep discover_runs looks under the root


def confine(base, rel):
    """The existing file `rel` names under directory `base`, resolved (symlinks too), or None when
    it would leave `base`, is not a file, or cannot be resolved. `rel` is a URL path, already
    percent-decoded: absolute paths, drive letters and NUL bytes are refused outright."""
    if not isinstance(rel, str) or "\0" in rel or rel.startswith(("/", "\\")) or ":" in rel.split("/")[0]:
        return None
    try:
        root = Path(base).resolve(strict=True)
        p = (root / rel).resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if p != root and root not in p.parents:
        return None
    return p if p.is_file() else None


def inside(base, p):
    """Whether path `p` (a file or a directory) exists and resolves inside directory `base`."""
    try:
        root = Path(base).resolve(strict=True)
        q = Path(p).resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    return q == root or root in q.parents


def _version(path):
    """A file's version: its mtime and size, which change when it is rewritten. None if it is gone."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return f"{st.st_mtime_ns:x}-{st.st_size:x}"


def _json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _rel(root, p):
    return Path(os.path.relpath(p, root)).as_posix()


def _bundle_format(d):
    mf = d / "manifest.json"
    if mf.is_symlink():   # a manifest that is a link could read a file outside the root
        return None
    m = _json(mf)
    return m.get("format") if isinstance(m, dict) else None


def _dflow_kind(d):
    """A .dflow bundle's artifact kind: "dflow" for the versions the domain-flow viewer reads (1 to
    7, a mesh program's record included); "dflow?" for another version; None if `d` is no .dflow bundle."""
    mf = d / "manifest.json"
    if mf.is_symlink():
        return None
    m = _json(mf)
    if not isinstance(m, dict) or m.get("format") != "kpu-dflow":
        return None
    v = m.get("version")
    return "dflow" if type(v) is int and 1 <= v <= 7 else "dflow?"


def _trace_kind(path):
    """"trace" for a .json that is a Chrome or Perfetto trace; None if it is not a trace."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            head = f.read(65536)   # only the prefix: a trace can be hundreds of MiB
    except OSError:
        return None
    if '"traceEvents"' not in head and not head.lstrip().startswith("["):
        return None
    if '"ph"' not in head:
        return None
    return "trace"


def links(kind, url):
    """The viewers that open an artifact of `kind` served at `url`: [(viewer, href)]."""
    out = []
    for name, v in VIEWERS.items():
        if v["reads"] == kind and v["param"]:
            out.append((name, f"/view/{name}/{v['page']}?{v['param']}={quote(url, safe='/')}"))
    return out


def _timed_dflow(p):
    """Whether `p` is a .dflow bundle of a timed level, version 6 or 7 (an L-CA or L-T1 record, a mesh run's
    dflow/): the occupancy viewer's input (M3d-1). L-B's record has no time."""
    if not p.is_dir():
        return False
    mf = p / "manifest.json"
    if mf.is_symlink():
        return False
    m = _json(mf)
    return (isinstance(m, dict) and m.get("format") == "kpu-dflow" and m.get("version") in (6, 7)
            and isinstance(m.get("time"), dict))


def _artifact(root, p, kind, name=None):
    rel = _rel(root, p)
    url = "/files/" + quote(rel, safe="/") + ("/" if p.is_dir() else "")
    views = links(kind, url) + (links("dflow-timed", url) if kind == "dflow" and _timed_dflow(p) else [])
    return {"name": name or p.name, "kind": kind, "path": rel, "url": url,
            "views": [{"viewer": v, "href": h} for v, h in views]}


def discover_runs(root):
    """Every run under `root`, newest first. A run directory is one with a kpu-run run.json: its
    artifacts are the ones the manifest names, and nothing under it is listed again. Anything
    else found is a run of its own artifact: an .mflow or .tflow bundle (a directory with its
    manifest), or a trace .json. Symlinks are not followed."""
    root = Path(root).resolve()
    runs = []

    def walk(d, depth):
        try:
            entries = sorted(os.scandir(d), key=lambda e: e.name)
        except OSError:
            return
        manifest = next((e for e in entries if e.name == "run.json"), None)
        # A run.json that is a link is not read: it could publish a manifest from outside the root.
        if manifest is not None and not manifest.is_symlink() and manifest.is_file():
            # The version first: if run.json is replaced after it is read, the next poll still
            # sees a version this one did not, and sends the change.
            version = _version(Path(d) / "run.json")
            m = _json(Path(d) / "run.json")
            if isinstance(m, dict) and m.get("format") == "kpu-run":
                runs.append(_run(root, Path(d), m, version))
                return
        for e in entries:
            if e.is_symlink():
                continue
            p = Path(e.path)
            if e.is_dir():
                fmt = _bundle_format(p)
                if fmt in ("kpu-mflow", "kpu-tflow", "kpu-aflow"):
                    runs.append(_bare(root, p, {"kpu-mflow": "mflow", "kpu-tflow": "tflow", "kpu-aflow": "aflow"}[fmt]))
                elif fmt == "kpu-dflow":   # kpu-run --dflow's bundle: the domain-flow viewer's
                    runs.append(_bare(root, p, _dflow_kind(p)))
                elif depth < MAX_DEPTH:
                    walk(p, depth + 1)
            elif e.is_file() and e.name.endswith(".json"):
                kind = _trace_kind(p)
                if kind:
                    runs.append(_bare(root, p, kind))

    walk(root, 0)
    runs.sort(key=lambda r: (r["started"] or "", r["id"]), reverse=True)
    return runs


def _run(root, d, m, version):
    arts = []
    named = m.get("artifacts") if isinstance(m.get("artifacts"), dict) else {}
    for name, f in sorted(named.items()):
        if not isinstance(f, str):
            continue
        p = d / f
        if not inside(root, p):
            continue   # named but missing, or outside the root
        kind = {"mflow": "mflow", "perfetto": "trace", "counters": "counters", "summary": "summary"}.get(name, name)
        if p.is_dir() and _bundle_format(p) == "kpu-dflow":
            kind = _dflow_kind(p)   # its version decides which viewer reads it
        elif p.is_dir() and _bundle_format(p) == "kpu-tflow":
            kind = "tflow"          # the tile-flow view's, whatever its run calls it
        elif p.is_dir() and _bundle_format(p) == "kpu-mflow":
            kind = "mflow"          # the memory-side views', whatever its run calls it (a mesh run's mflow_dma<e>)
        elif p.is_dir() and _bundle_format(p) == "kpu-aflow":
            kind = "aflow"          # the PE-array view's
        arts.append(_artifact(root, p, kind, name))
    rid = _rel(root, d)
    # A machine run (its structure record and XUE series, kpu_debug/machine.py) opens in the Machine
    # view as a whole: the view is the run's, not one artifact's.
    names = {a["name"] for a in arts}
    views = ([{"viewer": "machine", "href": "/view/machine/index.html?run=" + quote(rid, safe="/")}]
             if {"structure", "xue"} <= names else [])
    return {"id": rid, "kind": m.get("kind", "run"), "status": m.get("status"),
            "device": m.get("device"), "started": m.get("started"), "seconds": m.get("seconds"),
            "build": m.get("build"), "git": m.get("git"), "version": version, "artifacts": arts,
            "views": views}


def _bare(root, p, kind):
    try:
        started = p.stat().st_mtime
    except OSError:
        started = 0
    stamp = datetime.datetime.fromtimestamp(started, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    # A bundle is rewritten through its manifest; a trace is its one file.
    version = _version(p / "manifest.json" if p.is_dir() else p)
    return {"id": _rel(root, p), "kind": kind, "status": None, "device": None, "started": stamp,
            "seconds": None, "build": None, "git": None, "version": version,
            "artifacts": [_artifact(root, p, kind)], "views": []}


def changes(before, after):
    """The events that take discovery `before` to discovery `after` (each a list of runs, as
    discover_runs returns them): ("run-added", run), ("run-changed", run) when a run's version
    differs, and ("run-removed", run) with the run as it last was. Added and changed come in
    `after`'s order (newest first), removed last."""
    old = {r["id"]: r for r in before}
    new = {r["id"]: r for r in after}
    out = []
    for r in after:
        o = old.get(r["id"])
        if o is None:
            out.append(("run-added", r))
        elif o.get("version") != r.get("version"):
            out.append(("run-changed", r))
    out.extend(("run-removed", r) for r in before if r["id"] not in new)
    return out
