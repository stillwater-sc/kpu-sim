"""
The debug server's core (docs/plans/cycle-mflow-and-debug-server.md §3.6, step 7): finding runs,
confining paths, and knowing which viewer reads what. Plain functions with no HTTP in them, so the
full server (docs/plans/kpu-debug-server-full.md) reuses them unchanged.

    confine(base, rel)      the file `rel` names under `base`, or None if it is outside it
    discover_runs(root)     every run under `root`: run directories (their run.json) and bare
                            artifacts (an .mflow, .tflow or aflow bundle, a trace .json); with
                            `base`, only those under that directory of the root
    database(root, rel)     the directory `rel` names under `root`, as a database of runs, or None
    list_dirs(root, rel)    the directories directly under one, for the workbench's Open (#927)
    run_tree(runs, root, db) a database's runs as the workbench's navigation tree (#927)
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
    # The Station view (docs/plans/station-view-and-dependency-flows.md step 6): where each tile is at a time t, from
    # the same windows (stations, xue, value). A machine run with transactions opens in it, as ?run=<run id>.
    "stations": {"dir": REPO / "tools" / "visualization" / "stations", "page": "index.html",
                 "title": "Station view", "reads": None, "param": None},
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


DFLOW_MAX_VERSION = 8   # the newest .dflow the domain-flow viewer reads (mesh.js: 7 and 8)


def _dflow_kind(d):
    """A .dflow bundle's artifact kind: "dflow" for the versions the domain-flow viewer reads (1 to
    8: a mesh program's record is 7, and 8 with its causes and residencies); "dflow?" for another
    version; None if `d` is no .dflow bundle."""
    mf = d / "manifest.json"
    if mf.is_symlink():
        return None
    m = _json(mf)
    if not isinstance(m, dict) or m.get("format") != "kpu-dflow":
        return None
    v = m.get("version")
    return "dflow" if type(v) is int and 1 <= v <= DFLOW_MAX_VERSION else "dflow?"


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
    """Whether `p` is a .dflow bundle of a timed level, version 6, 7 or 8 (an L-CA or L-T1 record, a mesh run's
    dflow/): the occupancy viewer's input (M3d-1). L-B's record has no time."""
    if not p.is_dir():
        return False
    mf = p / "manifest.json"
    if mf.is_symlink():
        return False
    m = _json(mf)
    return (isinstance(m, dict) and m.get("format") == "kpu-dflow" and m.get("version") in (6, 7, 8)
            and isinstance(m.get("time"), dict))


def _artifact(root, p, kind, name=None):
    rel = _rel(root, p)
    url = "/files/" + quote(rel, safe="/") + ("/" if p.is_dir() else "")
    views = links(kind, url) + (links("dflow-timed", url) if kind == "dflow" and _timed_dflow(p) else [])
    return {"name": name or p.name, "kind": kind, "path": rel, "url": url,
            "views": [{"viewer": v, "href": h} for v, h in views]}


def _bundle_kind(p):
    """The artifact kind of bundle directory `p` (an .mflow, .tflow, aflow or .dflow bundle), or None."""
    fmt = _bundle_format(p)
    if fmt in ("kpu-mflow", "kpu-tflow", "kpu-aflow"):
        return {"kpu-mflow": "mflow", "kpu-tflow": "tflow", "kpu-aflow": "aflow"}[fmt]
    if fmt == "kpu-dflow":   # kpu-run --dflow's bundle: the domain-flow viewer's
        return _dflow_kind(p)
    return None


def run_manifest(d, root=None):
    """Directory `d`'s run manifest: its run.json, read when it is a file and not a link (a link could publish
    a manifest from outside the root) and kept when it is a kpu-run one. None otherwise. Discovery and Open
    share it, so a directory is a run directory to both or to neither."""
    p = Path(d) / "run.json"
    if p.is_symlink() or not p.is_file():
        return None
    if root is not None and not unlinked(root, d):
        return None
    m = _json(p)
    # Checked again after the read: a directory swapped for a link meanwhile does not publish what it led to.
    if root is not None and not unlinked(root, d):
        return None
    return m if isinstance(m, dict) and m.get("format") == "kpu-run" else None


def unlinked(root, p):
    """Whether `p` is the root or a path under it, reached without a link: it resolves to itself. Discovery checks
    each directory it reads, at the read, so a directory replaced by a link (out of the root, say) after a
    database was checked is not followed."""
    try:
        q = Path(p).resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    r = Path(root)
    return q == Path(p) and (q == r or r in q.parents)


def discover_runs(root, base=None):
    """Every run under `root`, newest first. A run directory is one with a kpu-run run.json: its
    artifacts are the ones the manifest names, and nothing under it is listed again. Anything
    else found is a run of its own artifact: an .mflow or .tflow bundle (a directory with its
    manifest), or a trace .json. Symlinks are not followed. With `base` (a directory under the
    root, as database() returns it), only the runs under it; their ids stay relative to the root."""
    root = Path(root).resolve()
    start = root if base is None else Path(base)
    runs = []

    def walk(d, depth):
        # Every directory is checked as it is read, not once for the scan: os.scandir would follow a directory
        # replaced by a link since its parent was listed (or since the database was checked).
        if not unlinked(root, d):
            return
        try:
            entries = sorted(os.scandir(d), key=lambda e: e.name)
        except OSError:
            return
        if not unlinked(root, d):
            return
        manifest = next((e for e in entries if e.name == "run.json"), None)
        # A run.json that is a link is not read: it could publish a manifest from outside the root.
        if manifest is not None and not manifest.is_symlink() and manifest.is_file():
            # The version first: if run.json is replaced after it is read, the next poll still
            # sees a version this one did not, and sends the change.
            version = _version(Path(d) / "run.json")
            m = run_manifest(d, root)
            if m is not None:
                runs.append(_run(root, Path(d), m, version))
                return
        for e in entries:
            if e.is_symlink():
                continue
            p = Path(e.path)
            if e.is_dir():
                kind = _bundle_kind(p)
                if kind and unlinked(root, p):   # after its manifest was read
                    runs.append(_bare(root, p, kind))
                elif depth < MAX_DEPTH:
                    walk(p, depth + 1)
            elif e.is_file() and e.name.endswith(".json"):
                kind = _trace_kind(p)
                if kind and unlinked(root, d):
                    runs.append(_bare(root, p, kind))

    # A start that is itself a bundle is the run of its one artifact, as its parent lists it: a database opened
    # on a bundle, or a root that is one. A kpu-run manifest beside it makes it a run directory instead.
    kind = _bundle_kind(start) if run_manifest(start, root) is None else None
    if kind and unlinked(root, start):
        runs.append(_bare(root, start, kind))
    else:
        walk(start, 0)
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
    # Its stations need its transactions too (dflow/: the residencies the slots hold).
    if views and "dflow" in names:
        views.append({"viewer": "stations", "href": "/view/stations/index.html?run=" + quote(rid, safe="/")})
    # What the workbench's information pane shows (#927): the program, the command that wrote the run (to
    # reproduce it), and its result. Taken only in the shapes kpu-run writes them.
    command = m.get("command")
    command = command if isinstance(command, list) and all(isinstance(c, str) for c in command) else None
    result = m.get("result") if isinstance(m.get("result"), dict) else None
    program = m.get("program") if isinstance(m.get("program"), str) else None
    device = m.get("device") if isinstance(m.get("device"), str) and m.get("device") else None
    return {"id": rid, "kind": m.get("kind", "run"), "status": m.get("status"),
            "device": device, "started": m.get("started"), "seconds": m.get("seconds"),
            "build": m.get("build"), "git": m.get("git"), "version": version, "artifacts": arts,
            "views": views, "program": program, "command": command, "result": result,
            "exit_code": m.get("exit_code") if isinstance(m.get("exit_code"), int) else None}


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
            "artifacts": [_artifact(root, p, kind)], "views": [], "program": None, "command": None,
            "result": None, "exit_code": None}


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


# ------------------------------------------------------------------ the workbench (#927)
# The workbench opens a database: any directory under the root, so the server stays confined. Its
# navigation pane is the database's runs as a tree of the directories on disk. A directory holding
# GROUP_MIN runs or more, on more than one device, groups them by device.
GROUP_MIN = 6
NO_DEVICE = "(no device)"   # the group of a grouped directory's runs that name no device


def database(root, rel):
    """The directory `rel` (a path relative to `root`, "" for the root itself) names, as a database of
    runs: a directory inside the root, reached without a symlink. None otherwise."""
    root = Path(root).resolve()
    rel = rel or ""
    if rel.startswith(("/", "\\")):   # an absolute path, refused before any normalization
        return None
    rel = rel.rstrip("/")
    if not rel:
        return root
    # The refusals confine() makes, for a directory: no absolute path, drive letter, NUL or "..".
    if "\0" in rel or rel.startswith("\\") or ":" in rel.split("/")[0] or ".." in rel.split("/"):
        return None
    written = root.joinpath(*[x for x in rel.split("/") if x not in ("", ".")])
    try:
        p = written.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    # Inside the root, a directory, and reached without a link: resolving changed nothing.
    if p != written or root not in p.parents or not p.is_dir():
        return None
    return p


def list_dirs(root, rel):
    """The directories directly under the database directory `rel`, for the workbench's Open: each with
    its path (relative to the root) and whether it is a run directory itself. Hidden directories and
    symlinks are left out. None when `rel` is not a database()."""
    root = Path(root).resolve()
    d = database(root, rel)
    if d is None:
        return None
    out = []
    # Checked at the read, as discovery checks each directory: one replaced by a link after database() passed it
    # is not listed. Its listing is dropped when it fails before or after, and each child must pass too.
    try:
        entries = sorted(os.scandir(d), key=lambda e: e.name) if unlinked(root, d) else []
    except OSError:
        entries = []
    if not unlinked(root, d):
        entries = []
    for e in entries:
        if e.name.startswith(".") or e.is_symlink() or not e.is_dir():
            continue
        p = Path(e.path)
        if not unlinked(root, p):
            continue
        out.append({"name": e.name, "path": _rel(root, p), "run": run_manifest(p, root) is not None})
    here = _rel(root, d) if d != root else ""
    parent = None if d == root else (_rel(root, d.parent) if d.parent != root else "")
    return {"path": here, "parent": parent, "dirs": out}


def run_tree(runs, root, db):
    """The runs (as discover_runs returns them, all under database `db`, a path relative to the root)
    as a tree: {"name", "path", "kind": "dir" | "group", "dirs": [...], "runs": [run ids]}. A folder is
    a directory on the way to a run, named relative to the database; its runs and folders are in name
    order. A folder holding GROUP_MIN runs or more, on more than one device, holds them in a "group"
    folder per device, in name order, and the runs with no device in a last group named NO_DEVICE."""
    db = (db or "").strip("/")
    top = {"name": db or ".", "path": db, "kind": "dir", "dirs": [], "runs": []}

    def folder(parent, name):
        for f in parent["dirs"]:
            if f["kind"] == "dir" and f["name"] == name:
                return f
        path = (parent["path"] + "/" if parent["path"] else "") + name
        f = {"name": name, "path": path, "kind": "dir", "dirs": [], "runs": []}
        parent["dirs"].append(f)
        return f

    device = {r["id"]: r.get("device") for r in runs}
    for r in runs:
        node = top
        if r["id"] != db:   # a database that is a run (or a bundle) itself holds it at the top
            rel = r["id"][len(db) + 1:] if db and r["id"].startswith(db + "/") else r["id"]
            for part in rel.split("/")[:-1]:
                node = folder(node, part)
        node["runs"].append(r["id"])

    def finish(node):
        node["dirs"].sort(key=lambda f: f["name"])
        node["runs"].sort()
        for f in node["dirs"]:
            finish(f)
        decks = {device[i] for i in node["runs"] if isinstance(device[i], str) and device[i]}
        if len(node["runs"]) >= GROUP_MIN and len(decks) > 1:
            groups, loose = {}, []
            for i in node["runs"]:
                (groups.setdefault(device[i], []) if device[i] in decks else loose).append(i)
            node["groups"] = True
            node["dirs"] = ([{"name": d, "path": node["path"], "kind": "group", "dirs": [], "runs": groups[d]}
                             for d in sorted(groups)]
                            + ([{"name": NO_DEVICE, "path": node["path"], "kind": "group", "dirs": [], "runs": loose,
                                 "unassigned": True}] if loose else [])
                            + node["dirs"])
            node["runs"] = []

    finish(top)
    return top
