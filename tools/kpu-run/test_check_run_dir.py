#!/usr/bin/env python3
"""
Self-test for check_run_dir.py (docs/plans/cycle-mflow-and-debug-server.md step 3): the clean run
directory passes, and each way a directory can disagree with its run.json fails; a malformed
run.json or heatmap.json is reported, never a traceback (#547's review).

Usage: python3 test_check_run_dir.py <clean-dmm-run-dir>

The run directory is a mesh program's machine run (kpu-run --program <file.dcsp or file.csp> --run-dir), the one kind
since the flat machine's run modes retired (the one-format migration, M3d-2b-2): the checks every run directory
answers to, and a machine run's own. It must be a successful run whose L-CA ran (its structure.json, counters.json,
xue/ and dflow/ there), such as the P4 or P1 fixture: a run whose L-CA did not run has none of them to break.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECK = HERE / "check_run_dir.py"
RUN_DIR = None   # a mesh program's machine run, for the checks every run directory answers to
DMM_DIR = None   # the same run, for a machine run's own checks (#715)


def run(d, *extra):
    p = subprocess.run([sys.executable, str(CHECK), str(d), *extra], capture_output=True, text=True)
    return p.returncode, p.stdout


class CheckRunDirSelfTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="run-dir-selftest-"))
        self.d = self.tmp / "run"
        shutil.copytree(RUN_DIR, self.d)
        self.m = json.loads((self.d / "run.json").read_text())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def save(self):
        (self.d / "run.json").write_text(json.dumps(self.m))

    def assertFails(self, needle):
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn(needle, out)

    def test_the_clean_directory_passes(self):
        code, out = run(self.d, "--status", "ok")
        self.assertEqual(code, 0, out)

    def test_an_unexpected_status_fails(self):
        code, out = run(self.d, "--status", "failed")
        self.assertEqual(code, 1, out)

    def test_a_missing_artifact_fails(self):
        (self.d / "summary.txt").unlink()
        self.assertFails("summary.txt is named but is not there as a file")

    def test_a_file_artifact_that_is_a_directory_fails(self):
        for name in ("summary.txt", "counters.json", "structure.json"):
            with self.subTest(artifact=name):
                (self.d / name).unlink()
                (self.d / name).mkdir()
                self.assertFails(f"{name} is named but is not there as a file")
                (self.d / name).rmdir()
                (self.d / name).write_text("{}")

    def test_ok_after_a_deadlock_or_a_violation_fails(self):
        for flag in ("deadlock", "violation"):
            with self.subTest(flag=flag):
                self.m["result"][flag] = True
                self.save()
                self.assertFails("status ok, but the result says")
                self.m["result"][flag] = False

    def test_a_manifest_without_its_commit_fails(self):
        for bad in (None, "4dfebf4"):
            with self.subTest(git=bad):
                if bad is None:
                    self.m.pop("git", None)
                else:
                    self.m["git"] = bad
                self.save()
                self.assertFails("git is")

    def test_a_bundle_without_its_manifest_fails(self):
        (self.d / "dflow" / "manifest.json").unlink()   # a bundle every machine run has (a gather's has no mem.mflow)
        self.assertFails("dflow has no manifest.json")

    def test_a_status_that_contradicts_the_exit_code_fails(self):
        self.m["exit_code"] = 1
        self.save()
        self.assertFails("status ok with exit_code 1")

    def test_ok_with_errors_in_the_result_fails(self):
        self.m["result"]["data_errors"] = 2
        self.save()
        self.assertFails("status ok, but the result says")

    def test_an_unknown_status_fails(self):
        self.m["status"] = "maybe"
        self.save()
        self.assertFails("is not one of")

    def test_a_leftover_temporary_fails(self):
        (self.d / "run.json.tmp").write_text("{}")
        self.assertFails("run.json.tmp was left behind")

    def test_a_running_run_needs_no_exit_code(self):
        # The manifest written before the run: running, no exit code, no artifacts yet.
        for k in ("exit_code", "seconds", "result"):
            self.m.pop(k)
        self.m["status"] = "running"
        self.m["artifacts"] = {}
        self.save()
        code, out = run(self.d, "--status", "running")
        self.assertEqual(code, 0, out)

    def test_a_kind_of_the_wrong_type_is_reported(self):
        # An unhashable kind ([] or {}) is a diagnostic, not a TypeError from the artifact lookup.
        for bad in ([], {}, None, "cache-subsystem"):
            with self.subTest(kind=bad):
                self.m["kind"] = bad
                self.save()
                code, out = run(self.d)
                self.assertEqual(code, 1, out)
                self.assertNotIn("Traceback", out)
                self.assertIn("kind", out)

    def test_no_manifest_is_unreadable(self):
        (self.d / "run.json").unlink()
        code, _ = run(self.d)
        self.assertEqual(code, 2)

    def test_another_format_is_unreadable(self):
        self.m["format"] = "kpu-mflow"
        self.save()
        code, _ = run(self.d)
        self.assertEqual(code, 2)


class CheckDmmRunDirSelfTest(unittest.TestCase):
    """A mesh program's machine run: its XUE bin, as run.json states it, is the record's (#715)."""

    def setUp(self):
        if DMM_DIR is None:
            self.skipTest("no machine run directory given")
        self.tmp = Path(tempfile.mkdtemp(prefix="dmm-run-dir-selftest-"))
        self.d = self.tmp / "run"
        shutil.copytree(DMM_DIR, self.d)
        self.m = json.loads((self.d / "run.json").read_text())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_the_clean_directory_passes(self):
        code, out = run(self.d, "--status", "ok")
        self.assertEqual(code, 0, out)

    def test_a_record_at_another_bin_fails(self):
        self.m["bin_ps"] += 1
        (self.d / "run.json").write_text(json.dumps(self.m))
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("xue/ is recorded in bins of", out)

    def test_a_missing_or_malformed_bin_is_reported(self):
        for bad in (None, 0, -5, "1000", True, 1.5):
            with self.subTest(bin_ps=bad):
                if bad is None: self.m.pop("bin_ps", None)
                else: self.m["bin_ps"] = bad
                (self.d / "run.json").write_text(json.dumps(self.m))
                code, out = run(self.d)
                self.assertEqual(code, 1, out)
                self.assertIn("not a positive integer", out)

    def test_an_unreadable_xue_manifest_is_reported(self):
        for bad in ("not json", "[]"):
            with self.subTest(manifest=bad):
                (self.d / "xue" / "manifest.json").write_text(bad)
                code, out = run(self.d)
                self.assertEqual(code, 1, out)
                self.assertNotIn("Traceback", out)
                self.assertIn("xue/manifest.json", out)

    # The L-T1 record (M3b-2): written when L-T1 can time the program, so optional; when named, a bundle there.
    def _has_tflow(self):
        if "tflow" not in self.m.get("artifacts", {}):
            self.skipTest("this machine run wrote no tflow/")

    def test_the_tflow_bundle_is_optional(self):
        self.m.get("artifacts", {}).pop("tflow", None)
        shutil.rmtree(self.d / "tflow", ignore_errors=True)
        (self.d / "run.json").write_text(json.dumps(self.m))
        code, out = run(self.d, "--status", "ok")
        self.assertEqual(code, 0, out)

    def test_a_tflow_named_elsewhere_fails(self):
        self._has_tflow()
        self.m["artifacts"]["tflow"] = "elsewhere"
        (self.d / "run.json").write_text(json.dumps(self.m))
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("optionally", out)

    def test_a_malformed_tflow_value_is_reported(self):
        for bad in ([], {}, 3, None):
            with self.subTest(tflow=bad):
                m = json.loads(json.dumps(self.m))
                m.setdefault("artifacts", {})["tflow"] = bad
                (self.d / "run.json").write_text(json.dumps(m))
                code, out = run(self.d)
                self.assertEqual(code, 1, out)
                self.assertIn("optionally", out)   # reported as an artifact, not a crash (run() reads stdout)

    def test_a_tflow_without_its_manifest_fails(self):
        self._has_tflow()
        (self.d / "tflow" / "manifest.json").unlink()
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("tflow has no manifest.json", out)

    # The PE-array dataflow record (#836): written when the run asked for it (--aflow), so optional; when named, a
    # kpu-aflow 1 to 4 bundle with each node's streams (version 2 adds words, 3 fires, 4 the receiver's), the fixed-width ones whole.
    def _has_aflow(self):
        if "aflow" not in self.m.get("artifacts", {}):
            self.skipTest("this machine run wrote no aflow/ (run it with --aflow)")

    def _aflow_stream(self, key):
        """A recorded node's `key` stream, named by the bundle's manifest, that holds something; else the test skips."""
        self._has_aflow()
        man = json.loads((self.d / "aflow" / "manifest.json").read_text())
        for n in man.get("nodes", []):
            f = self.d / "aflow" / n.get("streams", {}).get(key, "")
            if f.is_file() and f.stat().st_size > 0:
                return f
        self.skipTest(f"this aflow bundle has no {key} stream with anything in it")

    def test_a_leftover_aflow_temporary_fails(self):
        (self.d / "aflow.tmp").mkdir()
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("aflow.tmp was left behind", out)

    def test_an_aflow_named_but_not_there_fails(self):
        self._has_aflow()
        shutil.rmtree(self.d / "aflow")
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("aflow is named but is not there", out)

    def test_an_aflow_of_another_format_fails(self):
        self._has_aflow()
        m = json.loads((self.d / "aflow" / "manifest.json").read_text())
        m["format"] = "kpu-mflow"
        (self.d / "aflow" / "manifest.json").write_text(json.dumps(m))
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("not a version-1, 2, 3, 4 or 5 kpu-aflow manifest", out)

    def test_an_aflow_stream_cut_short_fails(self):
        rows = self._aflow_stream("rows")
        version = json.loads((self.d / "aflow" / "manifest.json").read_text()).get("version")
        rows.write_bytes(rows.read_bytes()[:-1])
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn(f"{rows.name} is not whole {32 if version == 1 else 36}-byte records", out)

    def test_an_aflow_stream_missing_fails(self):
        pes = self._aflow_stream("pes")
        pes.unlink()
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn(f"aflow's pes stream '{pes.name}' is not there", out)

    def _aflow_manifest(self, edit):
        self._has_aflow()
        f = self.d / "aflow" / "manifest.json"
        m = json.loads(f.read_text())
        edit(m)
        f.write_text(json.dumps(m))
        return run(self.d)

    def test_an_aflow_without_its_words_fails(self):   # version 2's values: each written row's words
        self._has_aflow()
        if json.loads((self.d / "aflow" / "manifest.json").read_text()).get("version") == 1:
            self.skipTest("a version-1 aflow has no words stream")
        code, out = self._aflow_manifest(lambda m: m["nodes"][0]["streams"].pop("words"))
        self.assertEqual(code, 1, out)
        self.assertIn("does not name its", out)

    def test_an_aflow_version_that_is_not_the_integer_1_to_5_fails(self):
        for v in (True, 1.0, "1", 6):
            with self.subTest(version=v):
                code, out = self._aflow_manifest(lambda m: m.update(version=v))
                self.assertEqual(code, 1, out)
                self.assertIn("not a version-1, 2, 3, 4 or 5 kpu-aflow manifest", out)

    def test_an_aflow_naming_one_file_for_two_streams_fails(self):
        code, out = self._aflow_manifest(lambda m: m["nodes"][0]["streams"].update(lanes=m["nodes"][0]["streams"]["rows"]))
        self.assertEqual(code, 1, out)
        self.assertIn("names one file for two of its streams", out)

    def test_an_aflow_stream_outside_the_bundle_fails(self):
        for name in ("..\\x.rows", "C:x.rows", "sub/x.rows", ".."):
            with self.subTest(name=name):
                code, out = self._aflow_manifest(lambda m: m["nodes"][0]["streams"].update(rows=name))
                self.assertEqual(code, 1, out)
                self.assertIn("is not a file name of the bundle", out)

    def test_an_aflow_beside_an_lca_that_did_not_run_fails(self):
        self._has_aflow()
        self.m.setdefault("result", {})["lca_not_run"] = "a program the machine does not model"
        self.m["artifacts"] = {"summary": "summary.txt", "aflow": "aflow"}
        (self.d / "run.json").write_text(json.dumps(self.m))
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("artifacts name aflow, but L-CA did not run", out)

    # L-B's tile-op trace: written when its replay reproduced L-B, so optional; when named, a whole tile-op trace file there.
    def _has_trace(self):
        if "tileops" not in self.m.get("artifacts", {}):
            self.skipTest("this machine run wrote no trace.tileops")

    def test_the_trace_is_optional(self):
        self.m.get("artifacts", {}).pop("tileops", None)
        (self.d / "trace.tileops").unlink(missing_ok=True)
        (self.d / "run.json").write_text(json.dumps(self.m))
        code, out = run(self.d, "--status", "ok")
        self.assertEqual(code, 0, out)

    def test_a_trace_named_elsewhere_fails(self):
        self._has_trace()
        self.m["artifacts"]["tileops"] = "other.tileops"
        (self.d / "run.json").write_text(json.dumps(self.m))
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("optionally", out)

    def test_only_the_magic_is_a_trace(self):
        # KPUTILEOPS is a trace; KPUL0, the magic before #837, is not any more, nor is a near miss.
        self._has_trace()
        for magic, want in (("KPUTILEOPS", 0), ("KPUL0", 1), ("KPUTOPS", 1), ("KPUL", 1)):
            (self.d / "trace.tileops").write_text(f"{magic} 1.3.0\nEND\n")
            code, out = run(self.d)
            self.assertEqual(code, want, f"{magic}: {out}")

    def test_a_run_before_the_rename_no_longer_checks(self):
        # A run directory written before #837 named its trace l0, trace.l0: an artifact no run writes now.
        self._has_trace()
        (self.d / "trace.tileops").rename(self.d / "trace.l0")
        self.m["artifacts"].pop("tileops")
        self.m["artifacts"]["l0"] = "trace.l0"
        (self.d / "run.json").write_text(json.dumps(self.m))
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("name before #837, retired", out)
        # At any status: a run that ended in error skips the artifact-set check, not this one (local review).
        self.m.update(status="error", exit_code=2)
        (self.d / "trace.l0").unlink()
        (self.d / "run.json").write_text(json.dumps(self.m))
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("name before #837, retired", out)

    def test_a_missing_trace_fails(self):
        self._has_trace()
        (self.d / "trace.tileops").unlink()
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("trace.tileops is named but is not there", out)

    def test_an_unreadable_trace_is_exit_2(self):
        self._has_trace()
        if os.name != "posix":
            self.skipTest("a POSIX read permission")   # Windows has no geteuid, and chmod(0) does not stop a read
        if os.geteuid() == 0:
            self.skipTest("root reads a file without read permission")
        (self.d / "trace.tileops").write_text("KPUTILEOPS 1.3.0\nEND\n")
        (self.d / "trace.tileops").chmod(0)
        try:
            code, out = run(self.d)
        finally:
            (self.d / "trace.tileops").chmod(0o644)
        self.assertEqual(code, 2, out)
        self.assertIn("cannot read", out)
        self.assertNotIn("Traceback", out)

    def test_an_error_run_s_trace_is_checked(self):
        self._has_trace()
        self.m["status"] = "error"
        self.m["error"] = "the machine threw"
        self.m["exit_code"] = 1
        self.m["artifacts"] = {"tileops": "trace.tileops"}
        self.m.pop("result", None)
        (self.d / "run.json").write_text(json.dumps(self.m))
        code, out = run(self.d, "--status", "error")
        self.assertEqual(code, 0, out)
        (self.d / "trace.tileops").write_text("KPUTILEOPS 1.3.0\nOP kind=FEED")
        code, out = run(self.d, "--status", "error")
        self.assertEqual(code, 1, out)
        self.assertIn("is not a whole tile-op trace", out)
        (self.d / "trace.tileops").unlink()
        code, out = run(self.d, "--status", "error")
        self.assertEqual(code, 1, out)
        self.assertIn("trace.tileops is named but is not there", out)

    def test_a_cut_trace_fails(self):
        self._has_trace()
        text = (self.d / "trace.tileops").read_text()
        for bad in (text[: len(text) // 2], "not a tile-op trace\n" + text):
            with self.subTest(head=bad[:10]):
                (self.d / "trace.tileops").write_text(bad)
                code, out = run(self.d)
                self.assertEqual(code, 1, out)
                self.assertIn("is not a whole tile-op trace", out)

    # A run whose L-CA did not run (M3d-2a): it states why, and has its summary (and L-T1's record) alone.
    def _not_run(self, why):
        keep = {"summary", "tflow"}
        for k, v in list(self.m["artifacts"].items()):
            if k not in keep:
                p = self.d / v
                shutil.rmtree(p) if p.is_dir() else p.unlink()
                del self.m["artifacts"][k]
        self.m["result"] = dict(self.m["result"], finished=False, lca_not_run=why)
        (self.d / "run.json").write_text(json.dumps(self.m))

    def test_a_run_whose_lca_did_not_run_has_its_summary_alone(self):
        self._not_run("run_distributed: a gemm into fp32 operand C")
        code, out = run(self.d, "--status", "ok")
        self.assertEqual(code, 0, out)

    def test_a_run_whose_lca_did_not_run_says_why(self):
        for bad in ("", 3, None, []):
            with self.subTest(lca_not_run=bad):
                self._not_run(bad)
                code, out = run(self.d)
                self.assertEqual(code, 1, out)
                self.assertIn("not the reason L-CA did not run", out)

    def test_an_unfinished_run_that_says_nothing_of_lca_is_not_ok(self):
        self.m["result"] = dict(self.m["result"], finished=False)
        (self.d / "run.json").write_text(json.dumps(self.m))
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("status ok, but the result says", out)

    def test_a_replay_that_failed_is_not_ok(self):
        self.m["result"] = dict(self.m["result"], replay_errors=1)
        (self.d / "run.json").write_text(json.dumps(self.m))
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("status ok, but the result says", out)

    # The machine's counters (M3c): required; each DMA engine's memory-flow record: optional, under its own name.
    def _has_engines(self, n):
        arts = self.m.get("artifacts", {})
        if "mflow" not in arts or (n > 1 and "mflow_dma1" not in arts):
            self.skipTest(f"this machine run wrote no record for {n} engines")

    def test_the_counters_are_required(self):
        self.m["artifacts"].pop("counters", None)
        (self.d / "run.json").write_text(json.dumps(self.m))
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("'counters': 'counters.json'", out)

    def test_the_engine_records_are_optional(self):
        self._has_engines(1)
        for k in [k for k in self.m["artifacts"] if k.startswith("mflow")]:
            shutil.rmtree(self.d / self.m["artifacts"].pop(k))
        (self.d / "run.json").write_text(json.dumps(self.m))
        code, out = run(self.d, "--status", "ok")
        self.assertEqual(code, 0, out)

    def test_an_engine_record_named_elsewhere_fails(self):
        self._has_engines(2)
        for key, bad in (("mflow", "mem.dma1.mflow"), ("mflow_dma1", "mem.mflow"), ("mflow_dma01", "mem.dma1.mflow"),
                         ("mflow_dma1", [])):
            with self.subTest(key=key, value=bad):
                m = json.loads(json.dumps(self.m))
                m["artifacts"][key] = bad
                (self.d / "run.json").write_text(json.dumps(m))
                code, out = run(self.d)
                self.assertEqual(code, 1, out)
                self.assertIn("optionally", out)

    def test_an_engine_record_without_its_manifest_fails(self):
        self._has_engines(2)
        (self.d / "mem.dma1.mflow" / "manifest.json").unlink()
        code, out = run(self.d)
        self.assertEqual(code, 1, out)
        self.assertIn("mem.dma1.mflow has no manifest.json", out)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    RUN_DIR = DMM_DIR = Path(sys.argv.pop(1))
    missing = [n for n in ("run.json", "structure.json", "counters.json", "xue", "dflow") if not (RUN_DIR / n).exists()]
    if missing:   # a run whose L-CA did not run, say: the checks below would break what is not there
        print(f"test_check_run_dir: {RUN_DIR} is not a machine run whose L-CA ran (no {', '.join(missing)}); "
              "give a successful run's directory, such as the P4 or P1 fixture")
        sys.exit(2)
    unittest.main()
