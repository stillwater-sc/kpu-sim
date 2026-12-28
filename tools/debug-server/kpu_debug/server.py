"""
The read-only debug server (docs/plans/cycle-mflow-and-debug-server.md §3.6, steps 7 and 8): the
runs under a root directory and the viewers that read them, served to a browser on loopback, for a
laptop to reach through an SSH tunnel.

ROUTES (GET and HEAD only; the server never writes):
    /                       the runs index: each run, its status, its artifacts and their viewers
    /api/runs               the same, as JSON
    /api/events             server-sent events: run-added, run-changed, run-removed, from a poller
                            that rediscovers the runs every second (no inotify, any filesystem)
    /api/runs/<run>/tree    a machine run's block tree, with each subtree's run totals
    /api/runs/<run>/xue?node=&t0=&t1=&bins=          a subtree's XUE series over a window, rolled up
    /api/runs/<run>/states?node=&t0=&t1=&limit=      its components' state runs in the window
    /api/runs/<run>/events?node=&t0=&t1=&kind=&limit=  its transactions in the window
    /api/runs/<run>/flow?event=                       one transaction's chain
    /api/runs/<run>/totals?t0=&t1=&bins=              every block's subtree counts over a window
    /api/runs/<run>/compare?with=<run>&node=&own=&limit=  two runs of one program: their transactions
                                                      joined, each pair's times in both
                            (docs/plans/debug-server-hierarchy-views.md §3.5, kpu_debug/machine.py;
                            times in picoseconds, windows [t0, t1); 400 for a malformed query,
                            404 for no such run, 422 for a run that cannot be read)
    /api/check?bundle=/files/<run>/dflow/   the checkers' reports on a run's dflow and the aflow beside it, with its state
    /api/state?bundle=/files/<run>/dflow/   the id of that run's state, for a page to hold a report to
                            (tools/trace/check_report.py, as pack.py --check embeds them): the occupancy
                            page's invariants panel and its bank causes (#390 step 5); 404 for no dflow there
    /files/<path>           a file under the root, confined to it; Range requests are honoured
    /view/<viewer>/<path>   a viewer's files (and /view/common/: the scripts the viewers share)

It binds 127.0.0.1 and nothing else: there is no option to bind another address. Authentication
off loopback belongs to the full server (docs/plans/kpu-debug-server-full.md).

Standard library only.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import errno
import hashlib
import html
import json
import mimetypes
import queue
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from . import core, machine

sys.path.insert(0, str(core.REPO / "tools" / "trace"))
import check_report  # noqa: E402  (the one place the checkers are run for a page)

HOST = "127.0.0.1"
UI = core.REPO / "tools" / "debug-server" / "ui"   # the workbench's page and assets (#927)
CHUNK = 1 << 20
POLL = 1.0          # seconds between rediscoveries of the root
HEARTBEAT = 15.0    # seconds between keep-alive comments on an idle event stream
TICK = 0.25         # seconds between checks of an event stream for its end
BACKLOG = 256       # events a slow client may fall behind before its stream is ended
WRITE_TIMEOUT = 30.0  # seconds one write to an event stream may block before the client is dropped
TYPES = {".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
         ".json": "application/json", ".html": "text/html; charset=utf-8", ".bin": "application/octet-stream",
         ".css": "text/css; charset=utf-8", ".txt": "text/plain; charset=utf-8", ".svg": "image/svg+xml",
         ".png": "image/png", ".csv": "text/csv; charset=utf-8", ".tileops": "text/plain; charset=utf-8",
         ".csp": "text/plain; charset=utf-8", ".md": "text/plain; charset=utf-8",
         # An aflow bundle's binary streams (node<n>.rows, .lanes, .pes, .edges, .words and, in version 3, .fires;
         # docs/02-simulation/aflow-format.md).
         ".rows": "application/octet-stream", ".lanes": "application/octet-stream",
         ".pes": "application/octet-stream", ".edges": "application/octet-stream",
         ".words": "application/octet-stream", ".fires": "application/octet-stream"}


def content_type(path):
    t = TYPES.get(path.suffix.lower())
    if t:
        return t
    guess, _ = mimetypes.guess_type(path.name)
    return guess or "application/octet-stream"


def parse_range(header, size):
    """A single "bytes=a-b" range as (start, end) inclusive, None when there is no usable Range
    header (serve the whole file), or "unsatisfiable"."""
    if not header:
        return None
    m = re.fullmatch(r"\s*bytes=(\d*)-(\d*)\s*", header)
    if not m or (m.group(1) == "" and m.group(2) == ""):
        return None   # multiple ranges or another unit: the whole file, as RFC 9110 allows
    a, b = m.group(1), m.group(2)
    if a == "":   # the last b bytes
        n = int(b)
        if n == 0:
            return "unsatisfiable"
        return (max(0, size - n), size - 1)
    start = int(a)
    end = size - 1 if b == "" else min(int(b), size - 1)
    if start >= size or end < start:
        return "unsatisfiable"
    return (start, end)


class Subscriber:
    """One open event stream: the database it watches (a directory under the root, None for the root
    itself), the events not yet sent to it, and whether it fell too far behind."""

    def __init__(self, base=None):
        self.base = base
        self.events = queue.Queue(maxsize=BACKLOG)
        self.dropped = False


class Live:
    """The poller behind /api/events. Every `interval` seconds it rediscovers the runs of each database a
    subscriber watches (the root, or a directory under it: the workbench's, #927), and sends each change
    (core.changes) to that database's subscribers. Only the databases watched are scanned: none while no
    stream is open, and a narrow one when the workbench opens one under a wide root. A subscriber that
    falls BACKLOG events behind is dropped, and its stream ends; the browser's EventSource reconnects and
    the page refetches."""

    def __init__(self, root, interval=POLL):
        # Resolved, as core.database resolves a database: a root reached through a link (macOS's /var, a Windows
        # 8.3 name) would otherwise never contain the databases under it.
        self.root = core.Path(root).resolve()
        self.interval = interval
        self.lock = threading.Lock()
        self.subscribers = set()
        self.scans = {}   # database (None: the root) -> its runs at the last scan, while a subscriber watches it
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="kpu-debug-live", daemon=True)

    def start(self):
        self.thread.start()

    def poll(self):
        """One rediscovery of each database watched: send its events to its subscribers, and return them all."""
        with self.lock:
            bases = list(self.scans)
        out = []
        for base in bases:
            # Checked again each scan: a database replaced by a link (out of the root, say) since its stream
            # opened scans as empty, so its subscribers see its runs removed, and see them again if it returns.
            now = core.discover_runs(self.root, base) if self._still(base) else []
            with self.lock:
                if base not in self.scans:   # its last subscriber went meanwhile
                    continue
                events = core.changes(self.scans[base], now)
                self.scans[base] = now
            for e in events:
                self.publish(e, base)
            out.extend(events)
        return out

    def _loop(self):
        while not self.stopped.wait(self.interval):
            try:
                self.poll()
            except Exception as e:  # noqa: BLE001 -- the poller must outlive one bad scan
                sys.stderr.write(f"kpu-debug-server: poll failed: {e}\n")

    def _still(self, base):
        """Whether database `base` is still one: a directory under the root, reached without a link."""
        if base is None:
            return True
        try:
            rel = base.relative_to(self.root).as_posix()
        except ValueError:
            return False
        return core.database(self.root, rel) == base

    def subscribe(self, base=None):
        """A stream on database `base` (a directory under the root, as core.database returns it; None for
        the root). Its first subscriber scans it, so the next poll sends only what changed after."""
        if base == self.root:
            base = None
        with self.lock:
            known = base in self.scans
        runs = None if known else core.discover_runs(self.root, base)
        s = Subscriber(base)
        with self.lock:
            if base not in self.scans:
                self.scans[base] = runs if runs is not None else core.discover_runs(self.root, base)
            self.subscribers.add(s)
        return s

    def unsubscribe(self, s):
        with self.lock:
            self.subscribers.discard(s)
            self._forget(s.base)

    def _forget(self, base):
        """Stop scanning `base` once no subscriber watches it. The lock is held."""
        if not any(x.base == base for x in self.subscribers):
            self.scans.pop(base, None)

    def publish(self, event, base=...):
        """Send `event` to the subscribers of database `base`; to every subscriber when no base is given."""
        with self.lock:
            for s in list(self.subscribers):
                if base is not ... and s.base != base:
                    continue
                try:
                    s.events.put_nowait(event)
                except queue.Full:
                    s.dropped = True
                    self.subscribers.discard(s)
                    self._forget(s.base)

    def close(self):
        self.stopped.set()


class DebugServer(ThreadingHTTPServer):
    daemon_threads = True
    live = None

    def server_close(self):
        if self.live is not None:
            self.live.close()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    server_version = "kpu-debug-server/1"
    root = None   # set by make_server

    # -------------------------------------------------------------- dispatch
    def do_GET(self):
        self.route(head=False)

    def do_HEAD(self):
        self.route(head=True)

    def refuse_method(self):
        self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
        self.send_header("Allow", "GET, HEAD")
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = refuse_method

    def route(self, head):
        path = unquote(urlsplit(self.path).path)
        # The workbench (#927): its page and assets, from tools/debug-server/ui/. The flat list is /list.html.
        if path in ("/", "/index.html"):
            return self.send_file(core.confine(UI, "index.html"), head)
        if path.startswith("/ui/"):
            return self.send_file(core.confine(UI, path[len("/ui/"):]), head)
        if path == "/list.html":
            return self.send_bytes(index_html(self.root).encode("utf-8"), "text/html; charset=utf-8", head, cache=False)
        if path == "/api/runs":
            body = json.dumps({"root": str(self.root), "runs": core.discover_runs(self.root)}, indent=1)
            return self.send_bytes(body.encode("utf-8"), "application/json", head, cache=False)
        if path in ("/api/tree", "/api/dirs"):
            return self.send_workbench(path, head)
        if path == "/api/events":
            return self.send_events(head)
        if path == "/api/check":
            return self.send_check(head)
        if path == "/api/state":
            return self.send_state(head)
        if path.startswith("/api/runs/"):
            return self.send_machine(path[len("/api/runs/"):], head)
        if path.startswith("/files/"):
            return self.send_file(core.confine(self.root, path[len("/files/"):]), head)
        if path.startswith("/view/"):
            name, _, rest = path[len("/view/"):].partition("/")
            base = core.VIEWERS[name]["dir"] if name in core.VIEWERS else core.SHARED.get(name)
            if base is None:
                return self.not_found()
            if rest == "" and name in core.VIEWERS:
                return self.redirect(f"/view/{name}/{core.VIEWERS[name]['page']}")
            return self.send_file(core.confine(base, rest), head)
        return self.not_found()

    def send_workbench(self, path, head):
        """The workbench's database APIs (#927). /api/dirs?path=<dir>: the directories under a directory of
        the root, for Open. /api/tree?db=<dir>: that database's runs, and their tree. <dir> is relative to
        the root, "" (or none) for the root; one outside it, or not a directory, is 404."""
        q = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query, keep_blank_values=True).items()}
        if path == "/api/dirs":
            body = core.list_dirs(self.root, q.get("path", ""))
        else:
            rel = q.get("db", "")
            d = core.database(self.root, rel)
            if d is None:
                body = None
            else:
                runs = core.discover_runs(self.root, d)
                db = core._rel(self.root, d) if d != self.root else ""
                body = {"root": str(self.root), "db": db, "runs": {r["id"]: r for r in runs},
                        "tree": core.run_tree(runs, self.root, db),
                        "viewers": {n: {"title": v["title"], "page": v["page"], "reads": v["reads"]}
                                    for n, v in core.VIEWERS.items()}}
        status = HTTPStatus.OK
        if body is None:
            body, status = {"error": "no directory of the root named by the query"}, HTTPStatus.NOT_FOUND
        data = json.dumps(body, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.common_headers("application/json", False)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if not head:
            self.wfile.write(data)

    def check_run(self, b):
        """The run a page's ?bundle= names (/files/<path>/, its dflow/), confined under the root: (its dflow manifest, the
        aflow/ manifest beside it or None, the URL path of the run's directory), or None when there is no such dflow."""
        rel = unquote(b[len("/files/"):]) if b.startswith("/files/") else None   # the page's URL path, as /files/ decodes it
        man = core.confine(self.root, rel.rstrip("/") + "/manifest.json") if rel else None
        if man is None:
            return None
        up = rel.rstrip("/").rpartition("/")[0]   # the run directory, as the URL names it
        return man, self.aflow_of(up), up

    @staticmethod
    def dflow_version(man):
        """The version of the dflow record whose manifest is `man`, or None when it is no dflow (an mflow's, say).
        Raises OSError when the manifest goes while it is read."""
        try:
            m = json.loads(man.read_text(encoding="utf-8"))
            v = m.get("version") if m.get("format") == "kpu-dflow" else None
        except (ValueError, AttributeError):
            return None
        return v if isinstance(v, int) and not isinstance(v, bool) else None

    def aflow_of(self, up):
        return core.confine(self.root, (up + "/" if up else "") + "aflow/manifest.json")

    def send_json(self, body, status, head):
        data = json.dumps(body, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.common_headers("application/json", False)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if not head:
            self.wfile.write(data)

    def send_state(self, head):
        """/api/state?bundle=<as /api/check's>: the id of the run's state, as /api/check reports it, for a page to take
        before it reads the run's files and to hold the report it is given to (#991)."""
        q = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query, keep_blank_values=True).items()}
        b = q.get("bundle", "")
        run = self.check_run(b)
        if run is None:
            return self.send_json({"error": f"no dflow record under the root at {b!r}"}, HTTPStatus.NOT_FOUND, head)
        man, af, _ = run
        try:
            key = fingerprint([man.parent] + ([af.parent] if af else []))
            version = self.dflow_version(man)
        except OSError:
            return self.send_json({"error": "the run is changing; ask again"}, HTTPStatus.SERVICE_UNAVAILABLE, head)
        if version is None:   # what /api/check refuses, /api/state refuses too
            return self.send_json({"error": f"no dflow record under the root at {b!r}"}, HTTPStatus.NOT_FOUND, head)
        self.send_json({"state": state_id(key)}, HTTPStatus.OK, head)

    def send_check(self, head):
        """/api/check?bundle=<a run's dflow/, as the page names it: /files/<path>/>: the checkers' reports on it and on
        the aflow/ beside it, run once per state of their files (a run still writing is checked again), with that
        state's id. The checkers read a snapshot of the two directories, copied through handles taken where they were
        confined, so a directory swapped for a link out of the root while they run is never read (#991)."""
        q = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query, keep_blank_values=True).items()}
        b = q.get("bundle", "")
        run = self.check_run(b)
        missing = {"error": f"no dflow record under the root at {b!r}"}, HTTPStatus.NOT_FOUND
        changed = {"error": "the run changed while it was checked; ask again"}, HTTPStatus.SERVICE_UNAVAILABLE
        if run is None:
            return self.send_json(*missing, head)
        man, af, up = run
        dirs = [man.parent] + ([af.parent] if af else [])
        try:   # the state first, so the manifest read, the checkers and the cache all answer to one state of the run
            key = fingerprint(dirs)
            version = self.dflow_version(man)
        except OSError:   # a file went while the run was read: a run being rewritten
            return self.send_json(*changed, head)
        if version is None:
            return self.send_json(*missing, head)
        with self.server.check_lock:
            body = self.server.check_cache.get(key)
        if body is None:
            with tempfile.TemporaryDirectory(prefix="kpu-check-") as tmp:
                try:
                    snap = [snapshot(self.root, x, core.Path(tmp) / name) for x, name in zip(dirs, ("dflow", "aflow"))]
                    # the run's state again, its aflow/ found again too: one that appeared or went is a change
                    same = self.aflow_of(up) == af and fingerprint(dirs) == key
                except OSError:
                    same = False
                if not same:   # rewritten while it was copied: no one state of it is checked, and nothing is kept
                    return self.send_json(*changed, head)
                body = check_report.checks(snap[0], version, snap[1] if af else None)
                # the messages name the run's directories, not the snapshot's (each as JSON spells a path)
                text = json.dumps(body)
                for x, y in zip(snap, dirs):
                    text = text.replace(json.dumps(str(x))[1:-1], json.dumps(str(y))[1:-1])
                body = json.loads(text)
            body = {**body, "state": state_id(key)}
            if not body["errors"]:   # a checker that could not run (a timeout, a crash) is run again next time
                with self.server.check_lock:
                    self.server.check_cache = {key: body}   # the latest state's, one run at a time
        self.send_json(body, HTTPStatus.OK, head)

    MACHINE = {"tree": lambda run, q: run.tree(), "xue": lambda run, q: run.xue(q),
               "states": lambda run, q: run.states_window(q), "events": lambda run, q: run.events(q),
               "flow": lambda run, q: run.flow(q), "totals": lambda run, q: run.totals(q), "compare": None,
               "chain": lambda run, q: run.chain(q), "chains": lambda run, q: run.chains(q),
               "stations": lambda run, q: run.stations(q), "value": lambda run, q: run.value(q)}

    def send_machine(self, rest, head):
        """A machine run's window: /api/runs/<run id>/<endpoint>?<query>, the run id a path under the
        root (it may hold slashes; the endpoint is the last segment)."""
        run_id, _, endpoint = rest.rpartition("/")
        query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
        q = {k: v[0] for k, v in query.items()}
        try:
            run = machine.open_run(self.root, run_id) if endpoint in self.MACHINE and run_id else None
            if run is None:   # JSON, as the API's other errors (#685)
                body, status = {"error": f"no machine run or window {rest!r}"}, HTTPStatus.NOT_FOUND
            elif endpoint == "compare":   # the other run, B, is named by `with`
                other = machine.open_run(self.root, q.get("with")) if q.get("with") else None
                if other is None:
                    raise machine.BadQuery(f"no machine run {q.get('with')!r} to compare with")
                body, status = machine.compare(run, other, q), HTTPStatus.OK
            else:
                body, status = self.MACHINE[endpoint](run, q), HTTPStatus.OK
        except machine.BadQuery as e:
            body, status = {"error": str(e)}, HTTPStatus.BAD_REQUEST
        except machine.Unreadable as e:
            body, status = {"error": f"the run cannot be read: {e}"}, HTTPStatus.UNPROCESSABLE_ENTITY
        data = json.dumps(body, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.common_headers("application/json", False)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if not head:
            self.wfile.write(data)

    # -------------------------------------------------------------- responses
    def common_headers(self, ctype, cache):
        self.send_header("Content-Type", ctype)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-cache" if cache else "no-store")

    def send_bytes(self, body, ctype, head, cache=True):
        self.send_response(HTTPStatus.OK)
        self.common_headers(ctype, cache)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def send_file(self, p, head):
        if p is None:
            return self.not_found()
        try:
            size = p.stat().st_size
            f = open(p, "rb")
        except OSError:
            return self.not_found()
        with f:
            rng = parse_range(self.headers.get("Range"), size)
            if rng == "unsatisfiable":
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = rng if rng else (0, size - 1)
            length = max(0, end - start + 1)
            self.send_response(HTTPStatus.PARTIAL_CONTENT if rng else HTTPStatus.OK)
            self.common_headers(content_type(p), True)
            self.send_header("Accept-Ranges", "bytes")
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            if head:
                return
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(CHUNK, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def send_events(self, head):
        """The event stream: one `event:` per run added, changed or removed, its run as `data:`.
        It ends when the client goes, the server closes, the client falls BACKLOG behind, or one
        write blocks WRITE_TIMEOUT (a client that stopped reading)."""
        live = self.server.live
        # The database the stream watches (#927): ?db=<dir under the root>, the root by default.
        db = parse_qs(urlsplit(self.path).query).get("db", [""])[0]
        base = core.database(self.root, db) if db else None
        if db and base is None:
            return self.not_found()
        self.send_response(HTTPStatus.OK)
        self.common_headers("text/event-stream; charset=utf-8", False)
        self.end_headers()
        if head or live is None:
            return
        # A client that stops reading fills the socket's buffer, and a write would then block its
        # handler for ever: each write gets WRITE_TIMEOUT. Only writes block here, so an idle
        # stream (a keep-alive every HEARTBEAT) is never timed out for its silence.
        self.connection.settimeout(WRITE_TIMEOUT)
        sub = live.subscribe(base)
        try:
            self.wfile.write(b"retry: 2000\n\n")
            self.wfile.flush()
            sent = time.monotonic()
            while not live.stopped.is_set() and not sub.dropped:
                try:
                    name, run = sub.events.get(timeout=TICK)
                except queue.Empty:
                    if time.monotonic() - sent >= HEARTBEAT:   # a comment: finds a client that went
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        sent = time.monotonic()
                    continue
                data = json.dumps({"id": run["id"], "run": run}, separators=(",", ":"))
                self.wfile.write(f"event: {name}\ndata: {data}\n\n".encode("utf-8"))
                self.wfile.flush()
                sent = time.monotonic()
        except OSError:
            pass   # the client went
        finally:
            live.unsubscribe(sub)
            self.close_connection = True

    def redirect(self, where):
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", where)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def not_found(self):
        body = b"not found\n"
        self.send_response(HTTPStatus.NOT_FOUND)
        self.common_headers("text/plain; charset=utf-8", False)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def log_message(self, fmt, *args):
        sys.stderr.write("kpu-debug-server: %s %s\n" % (self.address_string(), fmt % args))


def fingerprint(dirs):
    """The state of the regular files in `dirs`: each one's path, modification time and size. A link is no file of the
    run and is not followed, so a dangling or looping one is no error (#991). Raises OSError when a file goes while
    it is read (a run being rewritten)."""
    return tuple((str(f), st.st_mtime_ns, st.st_size)
                 for x in dirs for f in sorted(x.iterdir()) for st in [f.lstat()] if stat.S_ISREG(st.st_mode))


def state_id(key):
    """A state's id, as /api/state and /api/check give it: a page holds a report to the state it read (#991)."""
    return hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:20]


def snapshot(root, d, dst):
    """Copy the regular files of directory `d` (resolved, under `root`) into `dst`, and return `dst`. `d` is opened once
    and checked to be the directory confined there; its files are read through that handle, no link followed, so a
    swap of `d` (or of a file) for a link out of the root is never read. Raises OSError when `d` is not the directory
    it was, or a file goes while it is copied (#991). Where the platform cannot open a file relative to a directory
    handle (Windows), each file is opened by path, and `d` is checked again after the copy."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    rel_ok = os.open in os.supports_dir_fd and os.listdir in os.supports_fd and hasattr(os, "O_DIRECTORY")
    dst.mkdir(parents=True)

    def same_dir(fd_st):
        if not core.inside(root, d) or not os.path.samestat(os.stat(d, follow_symlinks=False), fd_st):
            raise OSError(f"{d}: not the directory confined there")

    if rel_ok:
        dfd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0))
    try:
        dst_st = os.fstat(dfd) if rel_ok else os.stat(d, follow_symlinks=False)
        same_dir(dst_st)
        for name in sorted(os.listdir(dfd) if rel_ok else os.listdir(d)):
            # look first, no link followed, and open only a regular file: a directory beside the record (even one this
            # server may not read) is never opened; the open file is then held to what was looked at
            try:
                before = (os.stat(name, dir_fd=dfd, follow_symlinks=False) if rel_ok
                          else os.stat(os.path.join(d, name), follow_symlinks=False))
            except FileNotFoundError:
                raise OSError(f"{name}: went while it was copied")
            if not stat.S_ISREG(before.st_mode):
                continue
            try:
                fd = os.open(name, flags, dir_fd=dfd) if rel_ok else os.open(os.path.join(d, name), flags)
            except OSError as e:
                if e.errno in (errno.ELOOP, errno.EISDIR, errno.ENXIO):   # a link, a directory, a socket: no file of the run
                    continue
                raise
            try:   # the descriptor's own type, before it is wrapped: a directory or a device is skipped, and closed
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    os.close(fd)
                    continue
                if not os.path.samestat(before, st):   # replaced between the look and the open
                    raise OSError(f"{name}: replaced while it was copied")
                f = os.fdopen(fd, "rb")
            except BaseException:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            with f, open(dst / name, "wb") as out:
                shutil.copyfileobj(f, out)
        if not rel_ok:
            same_dir(dst_st)
    finally:
        if rel_ok:
            os.close(dfd)
    return dst


def make_server(root, port=8080, poll=POLL):
    """The server for `root`, bound to 127.0.0.1:`port` (0: any free port), its poller started
    (every `poll` seconds). Call serve_forever(); server_close() stops the poller."""
    root = core.Path(root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    handler = type("BoundHandler", (Handler,), {"root": root})
    srv = DebugServer((HOST, port), handler)
    srv.live = Live(root, poll)
    srv.live.start()
    srv.check_cache, srv.check_lock = {}, threading.Lock()   # /api/check's last report, by its files' state
    return srv


# ------------------------------------------------------------------ the index page
STYLE = """
:root { --bg: #f4f5f6; --panel: #fcfcfb; --ink: #15181c; --ink-2: #4a5059; --line: #d9dce0;
  --ok: #2f9e6e; --bad: #d03b3b; --run: #2a78d6; --link: #2a5db0; --fresh: #e3eefb;
  --font-ui: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; --font-data: ui-monospace, Menlo, Consolas, monospace; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #121416; --panel: #1a1c1f; --ink: #eef0f2; --ink-2: #b9bfc7; --line: #2e3237;
  --ok: #3fbf86; --bad: #ef6b6b; --run: #3987e5; --link: #7aa7ea; --fresh: #1d2a3b; color-scheme: dark; } }
:root[data-theme="dark"] { --bg: #121416; --panel: #1a1c1f; --ink: #eef0f2; --ink-2: #b9bfc7; --line: #2e3237;
  --ok: #3fbf86; --bad: #ef6b6b; --run: #3987e5; --link: #7aa7ea; --fresh: #1d2a3b; color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; padding: 16px; background: var(--bg); color: var(--ink); font: 14px/1.45 var(--font-ui); }
h1 { font-size: 20px; margin: 0 0 4px; } h2 { font-size: 15px; margin: 20px 0 8px; }
p.sub { color: var(--ink-2); margin: 0 0 12px; }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px; overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--ink-2); font-weight: 600; font-size: 12px; }
td.id, td.when { font-family: var(--font-data); font-size: 12px; }
a { color: var(--link); text-decoration: none; } a:hover { text-decoration: underline; }
.st { font-family: var(--font-data); font-size: 12px; }
.st.ok { color: var(--ok); } .st.failed, .st.error { color: var(--bad); } .st.running { color: var(--run); }
.art { white-space: nowrap; } .art + .art::before { content: " · "; color: var(--ink-2); }
.empty { color: var(--ink-2); }
button.perfetto { font: 12px var(--font-ui); background: var(--panel); color: var(--link); border: 1px solid var(--line);
  border-radius: 4px; padding: 0 6px; margin-left: 4px; cursor: pointer; }
button.perfetto:hover { border-color: var(--link); }
tr.fresh td { background: var(--fresh); transition: background 2s; }
#live { color: var(--ink-2); font-size: 12px; }
"""


def index_html(root):
    e = html.escape
    rows = []
    for r in core.discover_runs(root):
        arts = []
        for a in r["artifacts"]:
            views = "".join(f' <a href="{e(v["href"])}">[{e(v["viewer"])}]</a>' for v in a["views"])
            if a["kind"] in PERFETTO_KINDS:   # the browser hands the trace to ui.perfetto.dev (SCRIPT)
                views += (f'<button type="button" class="perfetto" data-url="{e(a["url"])}" '
                          f'data-name="{e(r["id"] + "/" + a["name"])}">Open in Perfetto</button>')
            # A bundle is a directory, served file by file: its name links to its manifest.
            href = a["url"] + "manifest.json" if a["url"].endswith("/") else a["url"]
            arts.append(f'<span class="art"><a href="{e(href)}">{e(a["name"])}</a>{views}</span>')
        for v in r.get("views", []):   # a view of the whole run (a machine run's Machine view)
            arts.append(f'<span class="art"><a href="{e(v["href"])}">[{e(v["viewer"])} view]</a></span>')
        status = r["status"] or ""
        rows.append(f'<tr data-id="{e(r["id"])}"><td class="id">{e(r["id"])}</td><td>{e(r["kind"] or "")}</td>'
                    f'<td class="st {e(status)}">{e(status)}</td><td>{e(r["device"] or "")}</td>'
                    f'<td class="when">{e(r["started"] or "")}</td><td>{"".join(arts)}</td></tr>')
    runs = ("<table><thead><tr><th>run</th><th>kind</th><th>status</th><th>device</th><th>started (UTC)</th>"
            "<th>artifacts and their viewers</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
            if rows else '<p class="empty">No runs under this root yet. Write one with '
                         '<code>kpu-run ... --memory-subsystem --run-dir &lt;root&gt;/&lt;name&gt;</code>.</p>')
    viewers = "".join(f'<li><a href="/view/{e(n)}/{e(v["page"])}">{e(v["title"])}</a></li>'
                      for n, v in core.VIEWERS.items())
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>KPU Debug Runs</title><style>{STYLE}</style></head><body>'
            f'<h1>KPU debug runs</h1><p class="sub">Runs under <code>{e(str(root))}</code>, newest first. '
            f'Read-only; <a href="/api/runs">as JSON</a>; <a href="/">the workbench</a>. <span id="live"></span></p>'
            f'<div class="panel" id="runs">{runs}</div><h2>Viewers</h2><div class="panel"><ul>{viewers}</ul></div>'
            f'<script src="/ui/perfetto.js"></script><script>{SCRIPT}</script></body></html>')


# The artifact kinds Perfetto opens: a Perfetto export or any other Chrome trace.
PERFETTO_KINDS = ("trace",)

# The index's script.
#  - Live: /api/events names each run added, changed or removed; the list is refetched from "/"
#    (one renderer, the server's) and the runs named are marked. Each connection refetches too,
#    the first included, since events sent while no stream was open are lost.
#  - Open in Perfetto: /ui/perfetto.js, which the workbench uses too.
SCRIPT = r"""
(function () {
"use strict";
const live = document.getElementById("live");
const fresh = new Set();
let timer = 0, asked = 0, shown = 0;

// Refetches may overlap: each is numbered, and a response older than the one shown is dropped.
function refresh() {
  clearTimeout(timer);
  timer = setTimeout(async () => {
    const n = ++asked;
    try {
      const r = await fetch("/list.html", { cache: "no-store" });
      if (!r.ok) return;
      const doc = new DOMParser().parseFromString(await r.text(), "text/html");
      const next = doc.getElementById("runs");
      if (!next || n < shown) return;
      shown = n;
      document.getElementById("runs").replaceChildren(...next.childNodes);
      for (const tr of document.querySelectorAll("#runs tr[data-id]"))
        if (fresh.has(tr.dataset.id)) tr.classList.add("fresh");
      fresh.clear();
    } catch (e) { live.textContent = "could not refresh the list: " + e.message; }
  }, 200);
}

if (window.EventSource) {
  const es = new EventSource("/api/events");
  // Every connection refetches, the first too: events before it (since the page was served) are lost.
  es.onopen = () => { live.textContent = "Live: new runs appear here."; refresh(); };
  es.onerror = () => { live.textContent = "Live updates paused; reconnecting."; };
  for (const name of ["run-added", "run-changed", "run-removed"])
    es.addEventListener(name, ev => {
      try { const d = JSON.parse(ev.data); if (name !== "run-removed") fresh.add(d.id); } catch (e) { return; }
      refresh();
    });
}

document.addEventListener("click", ev => {
  const b = ev.target.closest("button.perfetto");
  if (b) KpuPerfetto.open(b.dataset.url, b.dataset.name, text => { live.textContent = text; });
});
})();
"""
