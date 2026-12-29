#!/usr/bin/env python3
"""
Tests for the read-only debug server (docs/plans/cycle-mflow-and-debug-server.md steps 7 and 8):
the server on a free loopback port over a temporary root holding a run directory, a bare .mflow
bundle, a trace, a file outside the root and a symlink to it; and, over a root of its own, the
live updates: a run written while the server runs is listed and its event is sent.

Usage: python3 test_kpu_debug_server.py [-v]

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import http.client
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kpu_debug import core  # noqa: E402
from kpu_debug import server as server_module  # noqa: E402
from kpu_debug.server import HOST, Live, make_server, parse_range  # noqa: E402

MANIFEST = {"format": "kpu-mflow", "version": 4, "tables": {}}
SUMMARY = b"memory subsystem: ...\n"


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="kpu-debug-server-"))
        root = cls.tmp / "runs"
        run = root / "2026-11-25-mm64"
        (run / "mem.mflow").mkdir(parents=True)
        (run / "mem.mflow" / "manifest.json").write_text(json.dumps(MANIFEST))
        (run / "mem.mflow" / "bursts.bin").write_bytes(bytes(range(256)) * 4)
        (run / "summary.txt").write_bytes(SUMMARY)   # bytes: text mode writes \r\n on Windows
        (run / "trace.tileops").write_bytes(b"KPUTILEOPS 1.2.0\nEND\n")   # a tile-op trace (#837)
        (run / "counters.json").write_text("{}")
        (run / "trace.json").write_text('{"traceEvents": [{"ph": "X", "name": "x"}]}')
        (run / "run.json").write_text(json.dumps({
            "format": "kpu-run", "version": 1, "kind": "memory-subsystem", "status": "ok", "device": "s1",
            "started": "2026-11-25T10:00:00Z", "seconds": 1.0, "build": "0.9.0", "git": "unavailable",
            "artifacts": {"summary": "summary.txt", "counters": "counters.json", "perfetto": "trace.json",
                          "mflow": "mem.mflow", "missing": "gone.json", "escape": "../../outside.txt"}}))
        (root / "bare.mflow").mkdir()
        (root / "bare.mflow" / "manifest.json").write_text(json.dumps(MANIFEST))
        (root / "dram.json").write_text('[{"ph": "X", "name": "ACTIVATE", "cat": "LPDDR5_BANK"}]')
        # kpu-run --dflow's bundles: version 6, a mesh program's version 7 and 8 (all the domain-flow viewer's),
        # and a version it does not read.
        # The machine's is timed (L-CA, in picoseconds), so the occupancy viewer reads it too (M3d-1); L-B's is not.
        for name, v in (("lb.dflow", 6), ("machine.dflow", 7), ("causes.dflow", 8), ("future.dflow", 9)):
            (root / name).mkdir()
            m = {"format": "kpu-dflow", "version": v, "tables": {}}
            if name != "lb.dflow":
                m["time"] = {"unit": "ps", "end_ps": 1000}
            (root / name / "manifest.json").write_text(json.dumps(m))
        # A csp 2 run's directory with its L-T1 record, tflow/ (the one-format migration's M3b), and a bare .tflow.
        dmm = root / "2026-12-05-p1"
        (dmm / "tflow").mkdir(parents=True)
        (dmm / "tflow" / "manifest.json").write_text(json.dumps({"format": "kpu-tflow", "version": 7, "tables": {}}))
        # And its DMA engines' memory-flow records (M3c): engine 0's mem.mflow, engine 1's mem.dma1.mflow.
        for b in ("mem.mflow", "mem.dma1.mflow"):
            (dmm / b).mkdir()
            (dmm / b / "manifest.json").write_text(json.dumps(MANIFEST))
        # And its PE-array dataflow record (#836): aflow/, the PE-array view's, with a binary stream.
        (dmm / "aflow").mkdir()
        (dmm / "aflow" / "manifest.json").write_text(json.dumps({"format": "kpu-aflow", "version": 1, "nodes": []}))
        (dmm / "aflow" / "node0.pes").write_bytes(b"\x00" * 8)
        (dmm / "run.json").write_text(json.dumps({
            "format": "kpu-run", "version": 1, "kind": "dmm", "status": "ok", "device": "dmm2x2",
            "started": "2026-12-05T10:00:00Z", "seconds": 1.0, "build": "0.10.0", "git": "unavailable",
            "artifacts": {"tflow": "tflow", "mflow": "mem.mflow", "mflow_dma1": "mem.dma1.mflow", "aflow": "aflow"}}))
        (root / "bare.aflow").mkdir()
        (root / "bare.aflow" / "manifest.json").write_text(json.dumps({"format": "kpu-aflow", "version": 1, "nodes": []}))
        (root / "run.tflow").mkdir()
        (root / "run.tflow" / "manifest.json").write_text(json.dumps({"format": "kpu-tflow", "version": 6, "tables": {}}))
        (root / "notes.json").write_text('{"just": "data"}')
        # Markup in a manifest's field (portable: Windows forbids < and > in file names).
        hostile = root / "hostile"
        hostile.mkdir()
        (hostile / "run.json").write_text(json.dumps({
            "format": "kpu-run", "version": 1, "kind": "memory-subsystem", "status": "ok",
            "device": "<img src=x onerror=alert(1)>", "started": "2026-11-24T00:00:00Z", "artifacts": {}}))
        (cls.tmp / "outside.txt").write_text("secret\n")
        # A run manifest and a bundle manifest outside the root, for symlinks to point at.
        elsewhere = cls.tmp / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "run.json").write_text(json.dumps({
            "format": "kpu-run", "version": 1, "kind": "memory-subsystem", "status": "ok",
            "device": "outside-device", "started": "2026-11-26T00:00:00Z", "artifacts": {}}))
        (elsewhere / "manifest.json").write_text(json.dumps(MANIFEST))
        cls.symlink = False
        try:
            os.symlink(cls.tmp / "outside.txt", root / "link.txt")
            os.symlink(cls.tmp, root / "linkdir")
            (root / "linked-run").mkdir()
            os.symlink(elsewhere / "run.json", root / "linked-run" / "run.json")
            (root / "linked.mflow").mkdir()
            os.symlink(elsewhere / "manifest.json", root / "linked.mflow" / "manifest.json")
            cls.symlink = True
        except (OSError, NotImplementedError):
            pass
        cls.root = root
        cls.srv = make_server(root, 0)
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def get(self, path, method="GET", headers=None):
        c = http.client.HTTPConnection(HOST, self.port, timeout=10)
        c.request(method, path, headers=headers or {})
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, r, body

    # -- /api/check: the checkers' reports (#390 step 5) ---------------------------
    def test_api_check_names_a_checker_that_cannot_read_its_record(self):
        status, r, body = self.get("/api/check?bundle=/files/machine.dflow/")   # a stub v7 bundle: no real tables
        self.assertEqual(status, 200)
        self.assertEqual(r.getheader("Content-Type"), "application/json")
        k = json.loads(body)
        self.assertEqual(set(k), {"dflow", "aflow", "errors", "state"})
        self.assertIsNone(k["dflow"])   # never a pass
        self.assertIsNone(k["aflow"])   # no aflow/ beside it
        self.assertEqual(len(k["errors"]), 1)
        self.assertIn("dflow_mesh_check.py could not check", k["errors"][0])

    def test_api_check_decodes_the_pages_url_path(self):
        # the page sends its bundle's URL path, percent-encoded as a URL's is: "run one" arrives as run%20one
        d = self.root / "run one" / "dflow"
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({"format": "kpu-dflow", "version": 7, "tables": {}}))
        self.addCleanup(shutil.rmtree, self.root / "run one", True)
        status, _, body = self.get("/api/check?bundle=" + quote("/files/run%20one/dflow/", safe=""))
        self.assertEqual(status, 200, body)
        self.assertIn("run one", json.loads(body)["errors"][0])

    def test_api_check_says_a_run_that_changes_under_it_is_to_be_asked_again(self):
        from unittest import mock
        before = dict(self.srv.check_cache)
        with mock.patch.object(server_module, "fingerprint", side_effect=FileNotFoundError("gone")):
            status, _, body = self.get("/api/check?bundle=/files/machine.dflow/")
        self.assertEqual(status, 503, body)
        self.assertIn("ask again", json.loads(body)["error"])
        self.assertEqual(self.srv.check_cache, before)   # nothing cached

    def test_api_check_keeps_no_report_of_a_run_rewritten_while_it_was_checked(self):
        from unittest import mock
        before = dict(self.srv.check_cache)
        states = iter([("state", 1), ("state", 2)])   # the run's files before the checkers, and after: not one state
        with mock.patch.object(server_module, "fingerprint", side_effect=lambda dirs: next(states)):
            status, _, body = self.get("/api/check?bundle=/files/machine.dflow/")
        self.assertEqual(status, 503, body)
        self.assertIn("ask again", json.loads(body)["error"])
        self.assertEqual(self.srv.check_cache, before)

    def test_api_check_keeps_no_report_when_an_aflow_appears_while_it_is_copied(self):
        from unittest import mock
        run = self.root / "growing"
        (run / "dflow").mkdir(parents=True)
        (run / "dflow" / "manifest.json").write_text(json.dumps({"format": "kpu-dflow", "version": 7, "tables": {}}))
        self.addCleanup(shutil.rmtree, run, True)
        real = server_module.snapshot

        def snapshot(root, d, dst):   # a writer adds the run's aflow/ while its dflow/ is copied for the checkers
            out = real(root, d, dst)
            (run / "aflow").mkdir()
            (run / "aflow" / "manifest.json").write_text("{}")
            return out
        before = dict(self.srv.check_cache)
        with mock.patch.object(server_module, "snapshot", side_effect=snapshot):
            status, _, body = self.get("/api/check?bundle=/files/growing/dflow/")
        self.assertEqual(status, 503, body)
        self.assertEqual(self.srv.check_cache, before)

    def run_dir(self, name):
        run = self.root / name
        (run / "dflow").mkdir(parents=True)
        (run / "dflow" / "manifest.json").write_text(json.dumps({"format": "kpu-dflow", "version": 7, "tables": {}}))
        self.addCleanup(shutil.rmtree, run, True)
        return run

    @unittest.skipUnless(hasattr(os, "symlink") and os.name != "nt", "symlinks")
    def test_api_check_never_reads_a_dflow_swapped_for_a_link_out_of_the_root(self):
        from unittest import mock
        run = self.run_dir("swapped")
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside, True)
        (outside / "manifest.json").write_text(json.dumps({"format": "kpu-dflow", "version": 7, "secret": "OUTSIDE"}))
        real, seen = server_module.snapshot, []

        def snapshot(root, d, dst):   # after it was confined, the run's dflow/ becomes a link to a directory outside
            shutil.rmtree(run / "dflow")
            os.symlink(outside, run / "dflow")
            return real(root, d, dst)
        checks = mock.Mock(side_effect=lambda d, v, af: seen.append(d) or {"dflow": None, "aflow": None, "errors": []})
        with mock.patch.object(server_module, "snapshot", side_effect=snapshot), \
                mock.patch.object(server_module.check_report, "checks", checks):
            status, _, body = self.get("/api/check?bundle=/files/swapped/dflow/")
        self.assertEqual(status, 503, body)   # the directory is not the one confined there: nothing copied, nothing checked
        self.assertEqual(seen, [])
        self.assertNotIn(b"OUTSIDE", body)

    @unittest.skipUnless(hasattr(os, "symlink") and os.name != "nt", "symlinks")
    def test_a_snapshot_copies_the_runs_files_and_no_link(self):
        run = self.run_dir("linked")
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside, True)
        (outside / "secret.bin").write_bytes(b"OUTSIDE")
        os.symlink(outside / "secret.bin", run / "dflow" / "events.bin")   # a link to a file out of the root
        os.symlink(run / "dflow" / "nowhere", run / "dflow" / "dangling.bin")
        dst = Path(tempfile.mkdtemp()) / "snap"
        self.addCleanup(shutil.rmtree, dst.parent, True)
        server_module.snapshot(self.root, (run / "dflow").resolve(), dst)
        self.assertEqual(sorted(p.name for p in dst.iterdir()), ["manifest.json"])

    @unittest.skipUnless(hasattr(os, "symlink") and os.name != "nt", "symlinks")
    def test_a_dangling_or_looping_link_beside_a_run_is_no_error(self):
        run = self.run_dir("dangling")
        os.symlink(run / "dflow" / "nowhere", run / "dflow" / "dangling.bin")
        os.symlink(run / "dflow" / "loop", run / "dflow" / "loop")
        status, _, body = self.get("/api/state?bundle=/files/dangling/dflow/")
        self.assertEqual(status, 200, body)   # fingerprinted without following a link: no 503 for every request
        self.assertEqual(len(server_module.fingerprint([run / "dflow"])), 1)   # the manifest only

    def test_a_snapshot_skips_a_directory_and_closes_it(self):
        run = self.run_dir("subdir")
        (run / "dflow" / "older").mkdir()   # a directory beside the record's files
        dst = Path(tempfile.mkdtemp()) / "snap"
        self.addCleanup(shutil.rmtree, dst.parent, True)
        fds = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else None
        for i in range(3):
            server_module.snapshot(self.root, (run / "dflow").resolve(), dst.parent / f"s{i}")
            self.assertEqual(sorted(p.name for p in (dst.parent / f"s{i}").iterdir()), ["manifest.json"])
        if fds is not None:
            self.assertEqual(len(os.listdir("/proc/self/fd")), fds)   # none left open

    @unittest.skipUnless(os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() != 0, "permissions (not root)")
    def test_a_snapshot_never_opens_a_directory_it_may_not_read(self):
        run = self.run_dir("locked")
        locked = run / "dflow" / "older"
        locked.mkdir()
        locked.chmod(0)
        self.addCleanup(locked.chmod, 0o755)
        dst = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, dst, True)
        server_module.snapshot(self.root, (run / "dflow").resolve(), dst / "s")   # no EACCES: the directory is skipped
        self.assertEqual(sorted(p.name for p in (dst / "s").iterdir()), ["manifest.json"])

    @unittest.skipUnless(hasattr(os, "symlink") and os.name != "nt", "symlinks")
    def test_a_snapshot_by_path_copies_no_link_and_no_file_replaced_under_it(self):
        from unittest import mock
        run = self.run_dir("bypath")
        outside = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, outside, True)
        (outside / "secret.bin").write_bytes(b"OUTSIDE")
        os.symlink(outside / "secret.bin", run / "dflow" / "events.bin")
        (run / "dflow" / "steps.bin").write_bytes(b"steps")
        dst = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, dst, True)
        # the platform's fallback (Windows): no file opened relative to a directory handle
        with mock.patch.object(server_module.os, "supports_dir_fd", set()):
            server_module.snapshot(self.root, (run / "dflow").resolve(), dst / "a")
            self.assertEqual(sorted(p.name for p in (dst / "a").iterdir()), ["manifest.json", "steps.bin"])
            real_open = os.open

            def swap(path, flags, *a, **k):   # steps.bin becomes a link out of the root between the look and the open
                if str(path).endswith("steps.bin"):
                    os.remove(path)
                    os.symlink(outside / "secret.bin", path)
                return real_open(path, flags & ~getattr(os, "O_NOFOLLOW", 0), *a, **k)
            with mock.patch.object(server_module.os, "open", side_effect=swap):
                with self.assertRaises(OSError):
                    server_module.snapshot(self.root, (run / "dflow").resolve(), dst / "b")

    def test_api_state_refuses_what_api_check_refuses(self):
        run = self.root / "memflow"
        (run / "dflow").mkdir(parents=True)
        (run / "dflow" / "manifest.json").write_text(json.dumps({"format": "kpu-mflow", "version": 1}))
        self.addCleanup(shutil.rmtree, run, True)
        for api in ("state", "check"):
            with self.subTest(api=api):
                status, _, _ = self.get(f"/api/{api}?bundle=/files/memflow/dflow/")
                self.assertEqual(status, 404)

    def test_api_check_gives_the_state_api_state_names(self):
        from unittest import mock
        run = self.run_dir("stated")
        stub = mock.Mock(return_value={"dflow": {"violations": []}, "aflow": None, "errors": []})
        with mock.patch.object(server_module.check_report, "checks", stub):
            _, _, s0 = self.get("/api/state?bundle=/files/stated/dflow/")
            _, _, k = self.get("/api/check?bundle=/files/stated/dflow/")
            self.assertEqual(json.loads(k)["state"], json.loads(s0)["state"])
            time.sleep(0.01)
            (run / "dflow" / "manifest.json").write_text(json.dumps({"format": "kpu-dflow", "version": 7, "x": 1}))
            _, _, s1 = self.get("/api/state?bundle=/files/stated/dflow/")
        self.assertNotEqual(json.loads(s1)["state"], json.loads(s0)["state"])   # a rewrite is another state
        status, _, _ = self.get("/api/state?bundle=/files/nothing/dflow/")
        self.assertEqual(status, 404)

    def test_api_check_runs_a_failed_check_again_and_keeps_a_clean_one(self):
        from unittest import mock
        calls = []

        def checks(errors):
            def run(d, version, af):
                calls.append(d)
                return {"dflow": None if errors else {"violations": []}, "aflow": None, "errors": errors}
            return run
        for errors, want in (([], 1), (["dflow_mesh_check.py could not check it: it ran past 600 s"], 2)):
            with self.subTest(errors=errors):
                calls.clear()
                self.srv.check_cache = {}
                with mock.patch.object(server_module.check_report, "checks", side_effect=checks(errors)):
                    for _ in range(2):
                        status, _, body = self.get("/api/check?bundle=/files/machine.dflow/")
                        self.assertEqual(status, 200, body)
                        self.assertEqual(json.loads(body)["errors"], errors)
                self.assertEqual(len(calls), want)   # a clean report once per state; a failed one every time

    def test_api_check_refuses_what_is_no_dflow_under_the_root(self):
        for b in ("", "/files/", "/files/../outside/dflow/", "/files/2026-11-25-mm64/mem.mflow/", "/files/nothing/",
                  "/elsewhere/machine.dflow/"):
            with self.subTest(bundle=b):
                status, _, body = self.get("/api/check?bundle=" + b)
                self.assertEqual(status, 404, body)
                self.assertIn("no dflow record", json.loads(body)["error"])

    # -- binding ---------------------------------------------------------------
    def test_it_listens_on_loopback_only(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")
        self.assertNotIn("host", make_server.__code__.co_varnames)   # no way to bind another address

    # -- the runs ------------------------------------------------------------
    def test_runs_are_discovered_with_their_artifacts_and_viewers(self):
        status, r, body = self.get("/api/runs")
        self.assertEqual(status, 200)
        self.assertEqual(r.getheader("Content-Type"), "application/json")
        runs = {x["id"]: x for x in json.loads(body)["runs"]}
        run = runs["2026-11-25-mm64"]
        self.assertEqual((run["kind"], run["status"], run["device"]), ("memory-subsystem", "ok", "s1"))
        arts = {a["name"]: a for a in run["artifacts"]}
        # A named artifact that is missing, or outside the root, is not listed.
        self.assertEqual(set(arts), {"summary", "counters", "perfetto", "mflow"})
        self.assertEqual(arts["mflow"]["url"], "/files/2026-11-25-mm64/mem.mflow/")
        self.assertEqual([(v["viewer"], v["href"]) for v in arts["mflow"]["views"]],
                         [("memflow", "/view/memflow/index.html?bundle=/files/2026-11-25-mm64/mem.mflow/"),
                          ("dram-timing", "/view/dram-timing/timing.html?bundle=/files/2026-11-25-mm64/mem.mflow/"),
                          ("dram-bank", "/view/dram-bank/bank_analyzer.html?bundle=/files/2026-11-25-mm64/mem.mflow/"),
                          ("dram-swim", "/view/dram-swim/swimlane.html?bundle=/files/2026-11-25-mm64/mem.mflow/"),
                          ("dram-block", "/view/dram-block/blockdiagram.html?bundle=/files/2026-11-25-mm64/mem.mflow/")])
        # Nothing inside a run directory is listed again as a run of its own.
        self.assertFalse(any(k.startswith("2026-11-25-mm64/") for k in runs))
        # Bare artifacts: a bundle, a Chrome trace (whatever it traces, a trace: Perfetto opens it);
        # a JSON file that is no trace is not a run.
        self.assertEqual(runs["bare.mflow"]["kind"], "mflow")
        self.assertEqual(runs["dram.json"]["kind"], "trace")
        self.assertEqual(runs["dram.json"]["artifacts"][0]["views"], [])   # Perfetto only
        self.assertNotIn("notes.json", runs)
        # A .dflow bundle is a run of its own; the versions the domain-flow viewer reads open in it.
        self.assertEqual(runs["lb.dflow"]["kind"], "dflow")
        self.assertEqual(runs["lb.dflow"]["artifacts"][0]["views"],
                         [{"viewer": "domainflow", "href": "/view/domainflow/index.html?bundle=/files/lb.dflow/"}])
        self.assertEqual(runs["machine.dflow"]["kind"], "dflow")   # a mesh program's (domain-flow step 2)
        self.assertEqual([v["viewer"] for v in runs["machine.dflow"]["artifacts"][0]["views"]], ["domainflow", "occupancy"])
        self.assertIn({"viewer": "occupancy", "href": "/view/occupancy/index.html?bundle=/files/machine.dflow/"},
                      runs["machine.dflow"]["artifacts"][0]["views"])
        # Version 8 (#1032: its causes and residencies) is the domain-flow viewer's too, timed, so the occupancy viewer's.
        self.assertEqual(runs["causes.dflow"]["kind"], "dflow")
        self.assertEqual([v["viewer"] for v in runs["causes.dflow"]["artifacts"][0]["views"]], ["domainflow", "occupancy"])
        self.assertEqual((runs["future.dflow"]["kind"], runs["future.dflow"]["artifacts"][0]["views"]), ("dflow?", []))
        # A csp 2 run's tile-flow record opens in the tile-flow viewer, linked from the run (the lock-step rule, M3b),
        # and so does a bare .tflow bundle.
        p1 = {a["name"]: a for a in runs["2026-12-05-p1"]["artifacts"]}
        self.assertEqual(p1["tflow"]["kind"], "tflow")
        self.assertEqual(p1["tflow"]["views"],
                         [{"viewer": "tileflow", "href": "/view/tileflow/index.html?bundle=/files/2026-12-05-p1/tflow/"}])
        self.assertEqual([v["viewer"] for v in runs["run.tflow"]["artifacts"][0]["views"]], ["tileflow"])
        # Its PE-array record opens in the PE-array view (#836), and so does a bare aflow bundle.
        self.assertEqual(p1["aflow"]["kind"], "aflow")
        self.assertEqual(p1["aflow"]["views"],
                         [{"viewer": "array", "href": "/view/array/index.html?bundle=/files/2026-12-05-p1/aflow/"}])
        self.assertEqual((runs["bare.aflow"]["kind"], [v["viewer"] for v in runs["bare.aflow"]["artifacts"][0]["views"]]),
                         ("aflow", ["array"]))
        # Its engines' memory-flow records open in the memory-side views, engine e's under its run key mflow_dma<e>
        # too (M3c, the lock-step rule).
        mem = {"memflow", "dram-timing", "dram-bank", "dram-swim", "dram-block"}
        for key, b in (("mflow", "mem.mflow"), ("mflow_dma1", "mem.dma1.mflow")):
            self.assertEqual(p1[key]["kind"], "mflow", key)
            self.assertTrue(mem <= {v["viewer"] for v in p1[key]["views"]}, (key, p1[key]["views"]))
            self.assertIn(f"bundle=/files/2026-12-05-p1/{b}/", p1[key]["views"][0]["href"])

    def test_symlinks_are_not_followed_into_runs(self):
        if not self.symlink:
            self.skipTest("no symlinks here")
        runs = core.discover_runs(self.root)
        self.assertFalse(any(r["id"].startswith(("linkdir", "link.txt")) for r in runs))
        # A run.json or a bundle manifest that is a link to a file outside the root is not read.
        self.assertFalse(any(r["id"] in ("linked-run", "linked.mflow") for r in runs))
        status, _, body = self.get("/api/runs")
        self.assertNotIn(b"outside-device", body)

    def test_a_directory_named_with_markup_is_escaped(self):
        # Where the filesystem allows < and > in a name (not Windows): the name is escaped too.
        d = self.root / "named" / "<script>alert(1)<"
        try:
            d.mkdir(parents=True)
        except OSError:
            self.skipTest("this filesystem does not allow < and > in a name")
        try:
            (d / "x.mflow").mkdir()
            (d / "x.mflow" / "manifest.json").write_text(json.dumps(MANIFEST))
            status, _, body = self.get("/list.html")
            page = body.decode("utf-8")
            self.assertIn("&lt;script&gt;alert(1)&lt;", page)
            self.assertNotIn("<script>alert(1)", page)
        finally:
            shutil.rmtree(self.root / "named", ignore_errors=True)

    def test_a_large_trace_is_classified_from_its_prefix(self):
        # Only the first 64 KiB is read to tell a trace from other JSON: a large trace past that
        # point is still a trace, and reading it costs no more than its prefix.
        big = self.tmp / "big.json"
        big.write_text('{"traceEvents": [{"ph": "X", "name": "x"}' + ', {"ph": "X"}' * 400000 + "]}")
        self.assertGreater(big.stat().st_size, 1 << 20)
        self.assertEqual(core._trace_kind(big), "trace")

    def test_the_index_escapes_what_it_lists(self):
        status, r, body = self.get("/list.html")
        self.assertEqual(status, 200)
        page = body.decode("utf-8")
        self.assertIn("2026-11-25-mm64", page)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", page)
        self.assertNotIn("<img src=x", page)
        # A bundle's name links to its manifest: the server serves files, not directories.
        self.assertIn('href="/files/2026-11-25-mm64/mem.mflow/manifest.json"', page)
        self.assertEqual(r.getheader("X-Content-Type-Options"), "nosniff")

    # -- files ---------------------------------------------------------------
    def test_a_file_under_the_root_is_served_with_its_type(self):
        for path, ctype in (("/files/2026-11-25-mm64/summary.txt", "text/plain; charset=utf-8"),
                            ("/files/2026-11-25-mm64/trace.tileops", "text/plain; charset=utf-8"),
                            ("/files/2026-11-25-mm64/mem.mflow/manifest.json", "application/json"),
                            ("/files/2026-11-25-mm64/mem.mflow/bursts.bin", "application/octet-stream"),
                            ("/files/2026-12-05-p1/aflow/node0.pes", "application/octet-stream")):
            with self.subTest(path=path):
                status, r, body = self.get(path)
                self.assertEqual(status, 200)
                self.assertEqual(r.getheader("Content-Type"), ctype)
                self.assertEqual(r.getheader("Accept-Ranges"), "bytes")

    def test_nothing_outside_the_root_is_served(self):
        for path in ("/files/../outside.txt", "/files/%2e%2e/outside.txt", "/files/%2E%2E%2Foutside.txt",
                     "/files/2026-11-25-mm64/../../outside.txt", "/files//etc/passwd", "/files/%2Fetc%2Fpasswd",
                     "/files/C:/Windows/win.ini", "/files/x%00.txt", "/files/2026-11-25-mm64",
                     "/files/2026-11-25-mm64/mem.mflow/", "/view/memflow/../../../CMakeLists.txt",
                     "/view/common/%2e%2e/memflow/index.html", "/view/nosuch/index.html", "/elsewhere"):
            with self.subTest(path=path):
                status, _, body = self.get(path)
                self.assertEqual(status, 404, body[:80])
                self.assertNotIn(b"secret", body)

    def test_a_symlink_out_of_the_root_is_refused(self):
        if not self.symlink:
            self.skipTest("no symlinks here")
        for path in ("/files/link.txt", "/files/linkdir/outside.txt"):
            with self.subTest(path=path):
                status, _, body = self.get(path)
                self.assertEqual(status, 404)
                self.assertNotIn(b"secret", body)

    def test_ranges(self):
        path = "/files/2026-11-25-mm64/mem.mflow/bursts.bin"
        status, r, body = self.get(path, headers={"Range": "bytes=10-19"})
        self.assertEqual(status, 206)
        self.assertEqual(r.getheader("Content-Range"), "bytes 10-19/1024")
        self.assertEqual(body, bytes(range(10, 20)))
        status, r, body = self.get(path, headers={"Range": "bytes=-4"})
        self.assertEqual((status, body), (206, bytes([252, 253, 254, 255])))
        status, r, body = self.get(path, headers={"Range": "bytes=1020-"})
        self.assertEqual((status, len(body)), (206, 4))
        status, r, _ = self.get(path, headers={"Range": "bytes=2000-3000"})
        self.assertEqual(status, 416)
        self.assertEqual(r.getheader("Content-Range"), "bytes */1024")
        status, _, body = self.get(path, headers={"Range": "bytes=0-1,5-6"})   # several: the whole file
        self.assertEqual((status, len(body)), (200, 1024))

    def test_range_parsing(self):
        self.assertIsNone(parse_range(None, 10))
        self.assertEqual(parse_range("bytes=0-0", 10), (0, 0))
        self.assertEqual(parse_range("bytes=5-50", 10), (5, 9))
        self.assertEqual(parse_range("bytes=-0", 10), "unsatisfiable")
        self.assertEqual(parse_range("bytes=-50", 10), (0, 9))
        self.assertIsNone(parse_range("items=0-1", 10))

    def test_head_sends_headers_only(self):
        status, r, body = self.get("/files/2026-11-25-mm64/summary.txt", method="HEAD")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"")
        self.assertEqual(r.getheader("Content-Length"), str(len(SUMMARY)))

    def test_it_never_writes(self):
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            with self.subTest(method=method):
                status, r, _ = self.get("/files/2026-11-25-mm64/summary.txt", method=method)
                self.assertEqual(status, 405)
                self.assertEqual(r.getheader("Allow"), "GET, HEAD")
        self.assertEqual((self.root / "2026-11-25-mm64" / "summary.txt").read_bytes(), SUMMARY)

    # -- viewers -------------------------------------------------------------
    def test_the_viewers_and_their_shared_reader_are_served(self):
        status, r, _ = self.get("/view/memflow/")
        self.assertEqual(status, 302)
        self.assertEqual(r.getheader("Location"), "/view/memflow/index.html")
        status, r, body = self.get("/view/memflow/index.html")
        self.assertEqual(status, 200)
        self.assertIn(b'<script src="../common/mflow.js"></script>', body)
        # ../common/mflow.js from /view/memflow/ is /view/common/mflow.js.
        status, r, body = self.get("/view/common/mflow.js")
        self.assertEqual(status, 200)
        self.assertEqual(r.getheader("Content-Type"), "text/javascript; charset=utf-8")
        self.assertIn(b"function parse(files)", body)
        for name, v in core.VIEWERS.items():
            with self.subTest(viewer=name):
                status, _, _ = self.get(f"/view/{name}/{v['page']}")
                self.assertEqual(status, 200)


    # -- the workbench (#927) --------------------------------------------------
    def get_json(self, path):
        status, _, body = self.get(path)
        return status, json.loads(body)

    def test_the_workbench_and_its_assets_are_served(self):
        for path, ctype in (("/", "text/html"), ("/index.html", "text/html"), ("/ui/workbench.js", "javascript"),
                            ("/ui/model.js", "javascript"), ("/ui/perfetto.js", "javascript"),
                            ("/ui/workbench.css", "text/css")):
            status, r, body = self.get(path)
            self.assertEqual(status, 200, path)
            self.assertIn(ctype, r.getheader("Content-Type"), path)
        _, _, page = self.get("/")
        for needle in (b'id="tree"', b'id="tabs"', b'id="stage"', b'id="info"', b'<script src="/ui/model.js">'):
            self.assertIn(needle, page)
        # Nothing outside the ui directory through /ui/.
        for path in ("/ui/../kpu_debug_server.py", "/ui/%2e%2e/kpu_debug_server.py", "/ui/"):
            self.assertEqual(self.get(path)[0], 404, path)
        # The page puts names into the DOM as text, never as markup.
        _, _, js = self.get("/ui/workbench.js")
        self.assertNotIn(b"innerHTML", js)
        self.assertNotIn(b"insertAdjacentHTML", js)

    def test_the_tree_of_the_root(self):
        status, d = self.get_json("/api/tree")
        self.assertEqual(status, 200)
        self.assertEqual(d["db"], "")
        self.assertEqual(set(d["runs"]), {r["id"] for r in core.discover_runs(self.root)})
        top = d["tree"]
        # The root holds its runs directly: run directories and bare bundles, by name.
        self.assertIn("2026-11-25-mm64", [i for g in top["dirs"] for i in g["runs"]] + top["runs"])
        self.assertIn("memflow", d["viewers"])
        self.assertEqual(d["viewers"]["memflow"]["reads"], "mflow")
        # A run directory's information: its command and result, as kpu-run writes them.
        self.assertIn("command", d["runs"]["2026-11-25-mm64"])

    def test_the_tree_of_a_database_under_the_root(self):
        db = self.root / "db"
        try:
            for i, dev in enumerate(["a", "a", "a", "b", "b", "b"]):
                r = db / "flat" / f"run{i}"
                r.mkdir(parents=True)
                (r / "run.json").write_text(json.dumps({
                    "format": "kpu-run", "version": 1, "kind": "dmm", "status": "ok", "device": dev,
                    "started": f"2026-12-18T00:00:0{i}Z", "artifacts": {}, "program": "matmul",
                    "command": ["kpu-run", "--run-dir", f"db/flat/run{i}"], "result": {"kpu_cycles": 100 + i},
                    "exit_code": 0}))
            deep = db / "nested" / "deeper" / "x.mflow"
            deep.mkdir(parents=True)
            (deep / "manifest.json").write_text(json.dumps(MANIFEST))
            status, d = self.get_json("/api/tree?db=db")
            self.assertEqual(status, 200)
            self.assertEqual(d["db"], "db")
            # Only the database's runs, their ids still relative to the root (so /files/ serves them).
            self.assertEqual(sorted(d["runs"]), [f"db/flat/run{i}" for i in range(6)] + ["db/nested/deeper/x.mflow"])
            top = d["tree"]
            self.assertEqual([f["name"] for f in top["dirs"]], ["flat", "nested"])
            flat, nested = top["dirs"]
            # Six runs on two devices: grouped by device, each group in name order.
            self.assertEqual([(g["kind"], g["name"]) for g in flat["dirs"]], [("group", "a"), ("group", "b")])
            self.assertEqual(flat["dirs"][0]["runs"], ["db/flat/run0", "db/flat/run1", "db/flat/run2"])
            self.assertEqual(flat["runs"], [])
            self.assertEqual(nested["dirs"][0]["name"], "deeper")
            self.assertEqual(nested["dirs"][0]["path"], "db/nested/deeper")
            self.assertEqual(nested["dirs"][0]["runs"], ["db/nested/deeper/x.mflow"])
            r = d["runs"]["db/flat/run3"]
            self.assertEqual((r["program"], r["command"][0], r["result"]["kpu_cycles"], r["exit_code"]),
                             ("matmul", "kpu-run", 103, 0))
            # The same six on one device are not grouped.
            for i in range(3, 6):
                m = json.loads((db / "flat" / f"run{i}" / "run.json").read_text())
                m["device"] = "a"
                (db / "flat" / f"run{i}" / "run.json").write_text(json.dumps(m))
            _, d = self.get_json("/api/tree?db=db/flat")
            self.assertEqual(d["tree"]["dirs"], [])
            self.assertEqual(len(d["tree"]["runs"]), 6)
        finally:
            shutil.rmtree(db, ignore_errors=True)

    def test_a_database_outside_the_root_is_refused(self):
        for q in ("db=..", "db=../runs", "db=/etc", "db=2026-11-25-mm64/run.json", "db=nope", "db=a%00b",
                  "db=C:/x"):
            status, d = self.get_json("/api/tree?" + q)
            self.assertEqual(status, 404, q)
            self.assertIn("error", d)
            status, _ = self.get_json("/api/dirs?path=" + q[3:])
            self.assertEqual(status, 404, q)
        if self.symlink:   # a database reached through a link is not opened, even one inside the root
            self.assertEqual(self.get_json("/api/tree?db=linkdir")[0], 404)
            self.assertEqual(self.get_json("/api/tree?db=linkdir/runs")[0], 404)

    def test_a_database_that_is_a_run_or_a_bundle_holds_it_at_the_top(self):
        # A run directory opened as the database: its run, at the top of the tree, no folder above it.
        _, d = self.get_json("/api/tree?db=2026-11-25-mm64")
        self.assertEqual(list(d["runs"]), ["2026-11-25-mm64"])
        self.assertEqual((d["tree"]["runs"], d["tree"]["dirs"]), (["2026-11-25-mm64"], []))
        # A bundle opened as the database: the run of its one artifact, as its parent lists it.
        for name, kind in (("bare.mflow", "mflow"), ("bare.aflow", "aflow"), ("run.tflow", "tflow"),
                           ("machine.dflow", "dflow")):
            status, d = self.get_json("/api/tree?db=" + name)
            self.assertEqual(status, 200, name)
            self.assertEqual(list(d["runs"]), [name], name)
            self.assertEqual(d["runs"][name]["kind"], kind, name)
            self.assertEqual(d["tree"]["runs"], [name], name)

    def test_an_absolute_database_path_is_refused_even_when_the_relative_one_exists(self):
        self.assertEqual(self.get_json("/api/tree?db=2026-11-25-mm64")[0], 200)
        for q in ("/2026-11-25-mm64", "//2026-11-25-mm64", "%2F2026-11-25-mm64"):
            self.assertEqual(self.get_json("/api/tree?db=" + q)[0], 404, q)
            self.assertEqual(self.get_json("/api/dirs?path=" + q)[0], 404, q)
        # A trailing slash is the same directory.
        self.assertEqual(self.get_json("/api/tree?db=2026-11-25-mm64/")[1]["db"], "2026-11-25-mm64")

    def test_a_watched_database_replaced_by_a_link_scans_empty(self):
        if not self.symlink:
            self.skipTest("this filesystem cannot make symlinks")
        db = self.root / "swapped"
        (db / "r1").mkdir(parents=True)
        self.addCleanup(lambda: (db.unlink() if db.is_symlink() else shutil.rmtree(db, True)))
        (db / "r1" / "run.json").write_text(run_json("s1"))
        live = Live(self.root)
        sub = live.subscribe(core.database(self.root, "swapped"))
        # The directory goes, and a link to a run outside the root takes its name.
        shutil.rmtree(db)
        os.symlink(self.tmp / "elsewhere", db)
        live.poll()
        name, run = sub.events.get_nowait()
        self.assertEqual((name, run["id"]), ("run-removed", "swapped/r1"))
        self.assertTrue(sub.events.empty())   # nothing from outside the root
        # The directory comes back: its runs are sent again.
        db.unlink()
        (db / "r1").mkdir(parents=True)
        (db / "r1" / "run.json").write_text(run_json("s1"))
        live.poll()
        self.assertEqual([(n, r["id"]) for n, r in [sub.events.get_nowait()]], [("run-added", "swapped/r1")])
        live.unsubscribe(sub)

    def test_a_run_json_that_is_not_a_run_does_not_hide_a_bundle(self):
        b = self.root / "odd.mflow"
        b.mkdir()
        self.addCleanup(shutil.rmtree, b, True)
        (b / "manifest.json").write_text(json.dumps(MANIFEST))
        (b / "run.json").write_text("{}")
        # Opened directly or listed from its parent, the same run: the bundle's.
        _, d = self.get_json("/api/tree?db=odd.mflow")
        self.assertEqual([(i, r["kind"]) for i, r in d["runs"].items()], [("odd.mflow", "mflow")])
        self.assertIn("odd.mflow", {r["id"] for r in core.discover_runs(self.root)})
        # And Open does not call it a run directory.
        _, d = self.get_json("/api/dirs")
        self.assertFalse({x["name"]: x for x in d["dirs"]}["odd.mflow"]["run"])

    def test_open_calls_a_directory_a_run_as_discovery_does(self):
        _, d = self.get_json("/api/dirs")
        names = {x["name"]: x["run"] for x in d["dirs"]}
        self.assertTrue(names["2026-11-25-mm64"])
        if self.symlink:   # its run.json is a link: discovery does not read it, and Open does not call it a run
            self.assertFalse(names["linked-run"])

    def test_a_manifest_with_an_odd_device_does_not_break_the_tree(self):
        db = self.root / "odd-devices"
        self.addCleanup(shutil.rmtree, db, True)
        for i, dev in enumerate([[], 7, "a", "a", "b", "b", None]):
            r = db / f"r{i}"
            r.mkdir(parents=True)
            (r / "run.json").write_text(json.dumps({"format": "kpu-run", "version": 1, "status": "ok", "device": dev,
                                                    "started": "2026-12-18T00:00:00Z", "artifacts": {}}))
        status, d = self.get_json("/api/tree?db=odd-devices")
        self.assertEqual(status, 200)
        self.assertEqual(d["runs"]["odd-devices/r0"]["device"], None)
        self.assertEqual(d["runs"]["odd-devices/r1"]["device"], None)
        # Two named devices: grouped, the runs naming none in a group of their own, last.
        self.assertEqual([(g["name"], g["runs"]) for g in d["tree"]["dirs"]],
                         [("a", ["odd-devices/r2", "odd-devices/r3"]), ("b", ["odd-devices/r4", "odd-devices/r5"]),
                          (core.NO_DEVICE, ["odd-devices/r0", "odd-devices/r1", "odd-devices/r6"])])

    def test_runs_on_one_device_and_some_on_none_are_not_grouped(self):
        db = self.root / "one-device"
        self.addCleanup(shutil.rmtree, db, True)
        for i in range(5):
            r = db / f"r{i}"
            r.mkdir(parents=True)
            (r / "run.json").write_text(run_json("s1"))
        (db / "t.json").write_text('{"traceEvents": [{"ph": "X", "name": "x"}]}')   # a bare trace: no device
        _, d = self.get_json("/api/tree?db=one-device")
        self.assertEqual(d["tree"]["dirs"], [])
        self.assertEqual(len(d["tree"]["runs"]), 6)

    def test_a_root_that_is_a_bundle_is_its_run_to_the_tree_and_the_poller_alike(self):
        tmp = Path(tempfile.mkdtemp(prefix="kpu-debug-bundle-root-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "manifest.json").write_text(json.dumps(MANIFEST))
        self.assertEqual([r["id"] for r in core.discover_runs(tmp)], ["."])
        self.assertEqual([r["id"] for r in core.discover_runs(tmp, core.database(tmp, ""))], ["."])
        live = Live(tmp)
        sub = live.subscribe(core.database(tmp, ""))
        time.sleep(0.01)
        (tmp / "manifest.json").write_text(json.dumps(dict(MANIFEST, tables={"x": 1})))
        live.poll()
        self.assertEqual(sub.events.get_nowait()[0], "run-changed")

    def test_open_lists_the_directories_under_one(self):
        status, d = self.get_json("/api/dirs")
        self.assertEqual(status, 200)
        self.assertEqual((d["path"], d["parent"]), ("", None))
        names = {x["name"]: x for x in d["dirs"]}
        self.assertTrue(names["2026-11-25-mm64"]["run"])
        self.assertFalse(names["bare.mflow"]["run"])
        self.assertNotIn("linkdir", names)   # a link is not listed
        status, d = self.get_json("/api/dirs?path=2026-11-25-mm64")
        self.assertEqual((d["path"], d["parent"]), ("2026-11-25-mm64", ""))
        self.assertEqual([x["name"] for x in d["dirs"]], ["mem.mflow"])

    def test_the_poller_scans_only_the_databases_watched(self):
        live = Live(self.root)   # not started: poll by hand
        self.assertEqual(live.poll(), [])     # no stream, nothing scanned
        self.assertEqual(live.scans, {})
        db = self.root / "watched"
        (db / "r1").mkdir(parents=True)
        self.addCleanup(shutil.rmtree, db, True)
        (db / "r1" / "run.json").write_text(run_json("s1"))
        wide, narrow = live.subscribe(), live.subscribe(core.database(self.root, "watched"))
        self.assertEqual(set(live.scans), {None, db.resolve()})
        self.assertEqual([r["id"] for r in live.scans[db.resolve()]], ["watched/r1"])
        # A run written in the database: each stream that sees it gets it once.
        (db / "r2").mkdir()
        (db / "r2" / "run.json").write_text(run_json("s1"))
        live.poll()
        self.assertEqual(narrow.events.get_nowait()[1]["id"], "watched/r2")
        self.assertEqual(wide.events.get_nowait()[1]["id"], "watched/r2")
        # A run written outside it reaches only the root's stream.
        (self.root / "elsewhere-run").mkdir()
        self.addCleanup(shutil.rmtree, self.root / "elsewhere-run", True)
        (self.root / "elsewhere-run" / "run.json").write_text(run_json("s1"))
        live.poll()
        self.assertEqual(wide.events.get_nowait()[1]["id"], "elsewhere-run")
        self.assertTrue(narrow.events.empty())
        # The root's stream goes: only the database is scanned from then on.
        live.unsubscribe(wide)
        self.assertEqual(set(live.scans), {db.resolve()})
        live.unsubscribe(narrow)
        self.assertEqual(live.scans, {})

    def test_discovery_checks_each_directory_at_its_read(self):
        # The race CodeRabbit found: a database checked, then swapped for a link out of the root before its scan.
        # Discovery is handed the stored path, and must not follow the link.
        if not self.symlink:
            self.skipTest("this filesystem cannot make symlinks")
        db = self.root / "raced"
        (db / "r1").mkdir(parents=True)
        (db / "r1" / "run.json").write_text(run_json("s1"))
        base = core.database(self.root, "raced")
        self.assertIsNotNone(base)
        shutil.rmtree(db)
        os.symlink(self.tmp / "elsewhere", db)   # holds a kpu-run run.json (device "outside-device")
        self.addCleanup(db.unlink)
        self.assertEqual(core.discover_runs(self.root, base), [])
        self.assertIsNone(core.run_manifest(base, self.root.resolve()))
        # A directory under a database swapped the same way, below the start: not followed either.
        sub = self.root / "raced2" / "inner"
        sub.parent.mkdir()
        self.addCleanup(shutil.rmtree, sub.parent, True)
        os.symlink(self.tmp / "elsewhere", sub)
        self.assertEqual(core.discover_runs(self.root, core.database(self.root, "raced2")), [])
        self.assertFalse(core.unlinked(self.root.resolve(), sub))
        self.assertTrue(core.unlinked(self.root.resolve(), self.root.resolve() / "2026-11-25-mm64"))

    def test_open_does_not_list_a_directory_swapped_for_a_link(self):
        # The same race, for Open: a directory checked as a database, then swapped for a link out of the root.
        if not self.symlink:
            self.skipTest("this filesystem cannot make symlinks")
        outside = self.tmp / "outside-dirs"
        (outside / "secret-project").mkdir(parents=True)
        self.addCleanup(shutil.rmtree, outside, True)
        real = core.database
        db = self.root / "listed"
        db.mkdir()
        self.addCleanup(lambda: (db.unlink() if db.is_symlink() else shutil.rmtree(db, True)))

        def swapped_after_check(root, rel):   # the directory is replaced just after it passes
            got = real(root, rel)
            if rel == "listed" and got is not None and not db.is_symlink():
                db.rmdir()
                os.symlink(outside, db)
            return got

        core.database = swapped_after_check
        try:
            d = core.list_dirs(self.root, "listed")
        finally:
            core.database = real
        self.assertEqual(d["dirs"], [])

    def test_a_root_given_through_a_link_still_watches_its_databases(self):
        # macOS's temporary directory is /var, a link to /private/var; Windows' can be an 8.3 name. A poller given
        # the root as written must still see the databases core.database resolves under it.
        if not self.symlink:
            self.skipTest("this filesystem cannot make symlinks")
        link = self.tmp / "root-link"
        os.symlink(self.root, link)
        self.addCleanup(link.unlink)
        db = self.root / "via-link"
        (db / "r1").mkdir(parents=True)
        self.addCleanup(shutil.rmtree, db, True)
        (db / "r1" / "run.json").write_text(run_json("s1"))
        live = Live(link)
        sub = live.subscribe(core.database(link, "via-link"))
        (db / "r2").mkdir()
        (db / "r2" / "run.json").write_text(run_json("s1"))
        live.poll()
        self.assertEqual(sub.events.get_nowait()[1]["id"], "via-link/r2")
        live.unsubscribe(sub)

    def test_an_event_stream_on_a_database_outside_the_root_is_refused(self):
        self.assertEqual(self.get("/api/events?db=..")[0], 404)
        self.assertEqual(self.get("/api/events?db=nope")[0], 404)

    def test_the_tree_api_never_writes(self):
        for method in ("POST", "PUT", "DELETE"):
            self.assertEqual(self.get("/api/tree", method=method)[0], 405)

    # -- Open in Perfetto ----------------------------------------------------
    def test_every_trace_has_an_open_in_perfetto_button(self):
        _, _, body = self.get("/list.html")
        page = body.decode("utf-8")
        # The run's Perfetto export and the bare Chrome trace; nothing else is a trace.
        buttons = re.findall(r'<button type="button" class="perfetto" data-url="([^"]*)" data-name="([^"]*)">', page)
        self.assertEqual(sorted(buttons), [("/files/2026-11-25-mm64/trace.json", "2026-11-25-mm64/perfetto"),
                                           ("/files/dram.json", "dram.json/dram.json")])
        # The handover is /ui/perfetto.js, which the workbench loads too.
        self.assertIn('<script src="/ui/perfetto.js"></script>', page)
        status, _, js = self.get("/ui/perfetto.js")
        self.assertEqual(status, 200)
        js = js.decode("utf-8")
        # The trace goes to Perfetto's origin only, after its PONG, and from the tab the click opened.
        self.assertIn('const PERFETTO = "https://ui.perfetto.dev";', js)
        self.assertIn('ev.origin !== PERFETTO || ev.source !== win || ev.data !== "PONG"', js)
        self.assertIn("win.postMessage({ perfetto: { buffer,", js)
        self.assertIn("}, PERFETTO, [buffer]);", js)   # transferred, not copied

    def test_each_row_names_its_run_for_the_live_list(self):
        _, _, body = self.get("/list.html")
        self.assertIn(b'<tr data-id="2026-11-25-mm64">', body)
        self.assertIn(b'<div class="panel" id="runs">', body)
        self.assertIn(b'new EventSource("/api/events")', body)
        # Every connection refetches the list, the first included: events before it are lost.
        self.assertIn(b'es.onopen = () => { live.textContent = "Live: new runs appear here."; refresh(); };', body)
        # An older refetch never replaces a newer one.
        self.assertIn(b"if (!next || n < shown) return;", body)

    def test_a_run_has_a_version_from_its_manifest(self):
        _, _, body = self.get("/api/runs")
        runs = {x["id"]: x for x in json.loads(body)["runs"]}
        st = (self.root / "2026-11-25-mm64" / "run.json").stat()
        self.assertEqual(runs["2026-11-25-mm64"]["version"], f"{st.st_mtime_ns:x}-{st.st_size:x}")
        st = (self.root / "bare.mflow" / "manifest.json").stat()
        self.assertEqual(runs["bare.mflow"]["version"], f"{st.st_mtime_ns:x}-{st.st_size:x}")


def remove_tree(d):
    """shutil.rmtree, retried: on Windows a file the poller has open for a moment cannot be removed."""
    for _ in range(50):
        try:
            shutil.rmtree(d)
            return
        except PermissionError:
            time.sleep(0.05)
    shutil.rmtree(d)


def run_json(device, status="ok", started="2026-11-25T12:00:00Z"):
    return json.dumps({"format": "kpu-run", "version": 1, "kind": "memory-subsystem", "status": status,
                       "device": device, "started": started, "artifacts": {"summary": "summary.txt"}})


class ChangesTest(unittest.TestCase):
    """core.changes: the events between two discoveries."""

    def run_(self, id_, version):
        return {"id": id_, "version": version, "artifacts": []}

    def test_added_changed_and_removed(self):
        before = [self.run_("a", "1"), self.run_("b", "1"), self.run_("c", "1")]
        after = [self.run_("d", "1"), self.run_("b", "2"), self.run_("a", "1")]
        self.assertEqual([(e, r["id"]) for e, r in core.changes(before, after)],
                         [("run-added", "d"), ("run-changed", "b"), ("run-removed", "c")])
        # A removed run is sent as it last was.
        self.assertIs(core.changes(before, after)[-1][1], before[2])

    def test_a_run_replaced_while_it_is_read_is_seen_changed_on_the_next_poll(self):
        tmp = Path(tempfile.mkdtemp(prefix="kpu-debug-race-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        d = tmp / "mm64"
        d.mkdir()
        (d / "run.json").write_text(run_json("s1", "running"))
        real = core._json

        def replaced_after_read(path):   # kpu-run renames a new run.json in, just after this read
            got = real(path)
            if Path(path).name == "run.json" and got.get("status") == "running":
                (d / "run.json.tmp").write_text(run_json("s1", "ok") + " ")
                os.replace(d / "run.json.tmp", d / "run.json")
            return got

        core._json = replaced_after_read
        try:
            first = core.discover_runs(tmp)
        finally:
            core._json = real
        self.assertEqual(first[0]["status"], "running")
        second = core.discover_runs(tmp)
        self.assertEqual([(e, r["status"]) for e, r in core.changes(first, second)], [("run-changed", "ok")])

    def test_no_change_is_no_event(self):
        runs = [self.run_("a", "1")]
        self.assertEqual(core.changes(runs, [dict(r) for r in runs]), [])


class LiveTest(unittest.TestCase):
    """A run written while the server runs appears in /api/runs, and an event is sent (step 8)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="kpu-debug-live-"))
        self.root = self.tmp / "runs"
        self.root.mkdir()
        self.srv = make_server(self.root, 0, poll=0.05)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def stream(self):
        c = http.client.HTTPConnection(HOST, self.port, timeout=10)
        c.request("GET", "/api/events")
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        self.assertEqual(r.getheader("Content-Type"), "text/event-stream; charset=utf-8")
        self.assertEqual(r.getheader("Cache-Control"), "no-store")
        self.addCleanup(c.close)
        self.assertEqual(r.readline(), b"retry: 2000\n")   # sent once the stream is subscribed
        self.assertEqual(r.readline(), b"\n")
        return r

    def next_event(self, r):
        """The next event on stream `r`, as (name, data); comments are skipped."""
        name, data = None, None
        while True:
            line = r.readline()
            self.assertTrue(line, "the stream ended")
            line = line.decode("utf-8").rstrip("\n")
            if line.startswith(":"):
                continue
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
            elif line == "" and name:
                return name, data

    def runs(self):
        c = http.client.HTTPConnection(HOST, self.port, timeout=10)
        c.request("GET", "/api/runs")
        body = c.getresponse().read()
        c.close()
        return {x["id"]: x for x in json.loads(body)["runs"]}

    def write_run(self, name, status="ok"):
        d = self.root / name
        d.mkdir(exist_ok=True)
        (d / "summary.txt").write_bytes(SUMMARY)
        tmp = d / "run.json.tmp"   # as kpu-run writes it: whole, then renamed into place
        tmp.write_text(run_json("s1", status))
        for _ in range(50):   # on Windows, not while the poller has run.json open for a moment
            try:
                os.replace(tmp, d / "run.json")
                break
            except PermissionError:
                time.sleep(0.05)
        else:
            os.replace(tmp, d / "run.json")
        return d

    def test_a_run_written_while_serving_is_listed_and_sent(self):
        r = self.stream()
        self.assertEqual(self.runs(), {})
        self.write_run("mm64", status="running")
        name, data = self.next_event(r)
        self.assertEqual((name, data["id"], data["run"]["status"]), ("run-added", "mm64", "running"))
        self.assertEqual(data["run"]["artifacts"][0]["url"], "/files/mm64/summary.txt")
        self.assertEqual(self.runs()["mm64"]["status"], "running")
        # Rewritten when it finishes: a change, with the run's new manifest.
        time.sleep(0.01)   # a distinct mtime on coarse filesystems; the size differs anyway
        self.write_run("mm64", status="ok")
        name, data = self.next_event(r)
        self.assertEqual((name, data["id"], data["run"]["status"]), ("run-changed", "mm64", "ok"))
        self.assertEqual(self.runs()["mm64"]["status"], "ok")
        # Removed: sent as it last was, so a view can tell it was its run.
        remove_tree(self.root / "mm64")
        name, data = self.next_event(r)
        self.assertEqual((name, data["id"], data["run"]["status"]), ("run-removed", "mm64", "ok"))
        self.assertEqual(self.runs(), {})

    def test_a_bare_bundle_written_while_serving_is_sent(self):
        r = self.stream()
        b = self.root / "memsim.mflow"
        b.mkdir()
        (b / "manifest.json").write_text(json.dumps(MANIFEST))
        name, data = self.next_event(r)
        self.assertEqual((name, data["id"], data["run"]["kind"]), ("run-added", "memsim.mflow", "mflow"))

    def test_every_stream_is_sent_every_event(self):
        a, b = self.stream(), self.stream()
        self.write_run("two")
        self.assertEqual(self.next_event(a)[1]["id"], "two")
        self.assertEqual(self.next_event(b)[1]["id"], "two")

    def test_head_opens_no_stream(self):
        c = http.client.HTTPConnection(HOST, self.port, timeout=10)
        c.request("HEAD", "/api/events")
        r = c.getresponse()
        self.assertEqual((r.status, r.read()), (200, b""))
        c.close()
        self.assertEqual(self.srv.live.subscribers, set())

    def test_the_stream_ends_when_the_server_closes(self):
        r = self.stream()
        self.srv.live.close()
        deadline = time.monotonic() + 5
        while r.readline():
            self.assertLess(time.monotonic(), deadline)
        self.assertEqual(self.srv.live.subscribers, set())

    def test_a_client_that_goes_is_unsubscribed(self):
        c = http.client.HTTPConnection(HOST, self.port, timeout=10)
        c.request("GET", "/api/events")
        c.getresponse().readline()
        self.assertEqual(len(self.srv.live.subscribers), 1)
        c.close()
        # Its handler finds out on its next write: an event, or the keep-alive.
        self.write_run("after")
        deadline = time.monotonic() + 5
        while self.srv.live.subscribers and time.monotonic() < deadline:
            self.write_run("after-" + str(int((deadline - time.monotonic()) * 100)))
            time.sleep(0.1)
        self.assertEqual(self.srv.live.subscribers, set())


class StalledClientTest(unittest.TestCase):
    def test_a_client_that_stops_reading_is_dropped(self):
        tmp = Path(tempfile.mkdtemp(prefix="kpu-debug-stall-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        saved = server_module.WRITE_TIMEOUT
        server_module.WRITE_TIMEOUT = 0.5
        self.addCleanup(setattr, server_module, "WRITE_TIMEOUT", saved)
        srv = make_server(tmp, 0, poll=60)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        c = http.client.HTTPConnection(HOST, srv.server_address[1], timeout=10)
        c.request("GET", "/api/events")
        r = c.getresponse()   # the headers; from here on it reads nothing, and stays connected
        self.addCleanup(c.close)
        self.addCleanup(r.close)
        deadline = time.monotonic() + 5
        while not srv.live.subscribers and time.monotonic() < deadline:
            time.sleep(0.01)
        big = {"id": "x", "pad": "x" * (1 << 20)}
        # Enough to fill both sockets' buffers; then the handler's write blocks, and times out.
        for _ in range(64):
            srv.live.publish(("run-changed", big))
        deadline = time.monotonic() + 15
        while srv.live.subscribers and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(srv.live.subscribers, set())


class BacklogTest(unittest.TestCase):
    def test_a_subscriber_that_falls_behind_is_dropped(self):
        tmp = Path(tempfile.mkdtemp(prefix="kpu-debug-backlog-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        live = Live(tmp)   # not started: publish by hand
        slow, fast = live.subscribe(), live.subscribe()
        for i in range(server_module.BACKLOG):
            live.publish(("run-added", {"id": str(i)}))
            fast.events.get_nowait()
        self.assertFalse(slow.dropped)
        live.publish(("run-added", {"id": "one too many"}))
        self.assertTrue(slow.dropped)
        self.assertEqual(live.subscribers, {fast})
        self.assertEqual(fast.events.get_nowait()[1]["id"], "one too many")


if __name__ == "__main__":
    unittest.main()
