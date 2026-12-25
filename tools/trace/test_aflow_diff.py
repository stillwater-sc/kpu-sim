#!/usr/bin/env python3
"""
Self-test for aflow_diff.py (#390 step 6): each clean record against itself is the same, and against an edited copy
of itself names what was edited.

Usage: python3 test_aflow_diff.py <clean-aflow-bundle> [<another> ...]   (version 7: banks and slots; one with
       the manifest's tiles, a mesh run's, also checks that a tile is joined by its name, not its key)

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aflow_check as ac  # noqa: E402

BUNDLES = []


def run(a, b, *extra):
    p = subprocess.run([sys.executable, str(HERE / "aflow_diff.py"), str(a), str(b), "--json", *extra],
                       capture_output=True, text=True)
    try:
        return p.returncode, json.loads(p.stdout)
    except ValueError:
        return p.returncode, {"stdout": p.stdout, "stderr": p.stderr}


class Copy:
    """A writable copy of a bundle, its records edited through their structs."""

    STRUCTS = {"banks": (ac.BANK, ac.BANK_KEYS), "slots": (ac.SLOT, ac.SLOT_KEYS)}

    def __init__(self, src, tmp):
        self.dir = Path(tmp) / "b"
        shutil.copytree(src, self.dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())

    def node(self, i=0):
        return self.manifest["nodes"][i]

    def records(self, stream, i=0):
        st, keys = self.STRUCTS[stream]
        raw = (self.dir / self.node(i)["streams"][stream]).read_bytes()
        return [dict(zip(keys, st.unpack_from(raw, o))) for o in range(0, len(raw), st.size)]

    def write(self, stream, recs, i=0):
        st, keys = self.STRUCTS[stream]
        (self.dir / self.node(i)["streams"][stream]).write_bytes(b"".join(st.pack(*(r[k] for k in keys)) for r in recs))

    def save(self):
        (self.dir / "manifest.json").write_text(json.dumps(self.manifest))


class DiffTest(unittest.TestCase):
    bundle = None

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.b = Copy(self.bundle, td.name)
        self.node = self.b.node(0)["node"]

    def streams(self, rep, node=None):
        node = self.node if node is None else node
        return next(n for n in rep["nodes"] if n["node"] == node)["streams"]

    def test_a_record_against_itself_is_the_same(self):
        code, rep = run(self.bundle, self.bundle)
        self.assertEqual(code, 0, rep)
        self.assertFalse(rep["differ"])
        for n in rep["nodes"]:
            for s, r in n["streams"].items():
                self.assertEqual((r["only_a"], r["only_b"], r["placed_differently"]), (0, 0, 0), (n["node"], s))
                self.assertIsNone(r["first_divergence"])
                self.assertGreater(r["matched"], 0, (n["node"], s))

    def test_one_access_served_a_clock_later_is_the_first_divergence(self):
        acc = self.b.records("banks")
        i = max(range(len(acc)), key=lambda j: acc[j]["served"])   # the last served: moving it reorders nothing
        acc[i]["served"] += 1
        self.b.write("banks", acc)
        code, rep = run(self.bundle, self.b.dir)
        self.assertEqual(code, 1)
        r = self.streams(rep)["banks"]
        l2 = self.node_l2()
        step = ac._edge(acc[i]["served"], l2["period"], l2["phase_ps"]) - ac._edge(acc[i]["served"] - 1, l2["period"],
                                                                                   l2["phase_ps"])
        self.assertEqual(r["first_divergence"]["delta_ps"], step)
        self.assertEqual(r["first_divergence"]["a_ps"], ac._edge(acc[i]["served"] - 1, l2["period"], l2["phase_ps"]))
        self.assertEqual((r["only_a"], r["only_b"]), (0, 0))
        self.assertIsNone(self.streams(rep)["slots"]["first_divergence"])   # the other streams are untouched

    def test_a_slot_operation_one_record_lacks_is_one_sided(self):
        ops = self.b.records("slots")
        gone = ops.pop()
        self.b.write("slots", ops)
        code, rep = run(self.bundle, self.b.dir)
        self.assertEqual(code, 1)
        r = self.streams(rep)["slots"]
        self.assertEqual((r["only_a"], r["only_b"]), (1, 0))
        self.assertIn(f"slot {gone['slot']} {ac.OPS[gone['op']]}", r["only_a_first"][0]["key"])
        code, rep = run(self.b.dir, self.bundle)   # and from the other side
        self.assertEqual((self.streams(rep)["slots"]["only_a"], self.streams(rep)["slots"]["only_b"]), (0, 1))

    def test_an_access_on_another_bank_is_placed_differently_and_still_timed(self):
        acc = self.b.records("banks")
        banks = self.node_l2()["banks"]
        acc[0]["bank"] = (acc[0]["bank"] + 1) % banks if banks > 1 else acc[0]["bank"]
        acc[0]["port"] += 1
        self.b.write("banks", acc)
        code, rep = run(self.bundle, self.b.dir)
        self.assertEqual(code, 1)
        r = self.streams(rep)["banks"]
        self.assertEqual(r["placed_differently"], 1)
        self.assertEqual(r["placed_first"][0]["b"]["port"], r["placed_first"][0]["a"]["port"] + 1)
        self.assertIsNone(r["first_divergence"])

    def test_times_are_compared_in_picoseconds_each_record_by_its_own_clock(self):
        # B's L2 a nanosecond later: every bank access and slot operation 1000 ps later, the fires (KPU) not
        for n in self.b.manifest["nodes"]:
            if n.get("l2"):
                n["l2"]["phase_ps"] += 1000
        self.b.save()
        code, rep = run(self.bundle, self.b.dir)
        self.assertEqual(code, 1)
        for s in ("banks", "slots"):
            self.assertEqual(self.streams(rep)[s]["first_divergence"]["delta_ps"], 1000)
            self.assertEqual(self.streams(rep)[s]["largest_divergence"]["delta_ps"], 1000)
        self.assertIsNone(self.streams(rep)["fires"]["first_divergence"])
        code, rep = run(self.bundle, self.b.dir, "--tolerance-ps", "1000")
        self.assertEqual(code, 0, rep)

    def test_a_tile_is_joined_by_its_name_not_the_runs_key_for_it(self):
        tiles = self.b.manifest.get("tiles")
        if not tiles:
            self.skipTest("this run keys no tiles (a mesh run's do)")
        keys = sorted(int(k) for k in tiles)
        renumber = {k: keys[-1] + 1 + i for i, k in enumerate(keys)}   # every key changed, every name kept
        self.b.manifest["tiles"] = {str(renumber[int(k)]): v for k, v in tiles.items()}
        for i in range(len(self.b.manifest["nodes"])):
            for s in ("banks", "slots"):
                recs = self.b.records(s, i)
                for r in recs:
                    if r["matrix"] == 0 and r["ti"] in renumber and r["tj"] == 0 and r["tk"] == 0:
                        r["ti"] = renumber[r["ti"]]
                self.b.write(s, recs, i)
        self.b.save()
        code, rep = run(self.bundle, self.b.dir)
        self.assertEqual(code, 0, rep)
        # ... and with the names dropped, the keys no longer join
        del self.b.manifest["tiles"]
        self.b.save()
        code, rep = run(self.bundle, self.b.dir)
        self.assertEqual(code, 1)

    def test_a_node_only_one_record_has_differs(self):
        if len(self.b.manifest["nodes"]) < 2:
            self.skipTest("a one-node run")
        gone = self.b.manifest["nodes"].pop()["node"]
        self.b.save()
        code, rep = run(self.bundle, self.b.dir)
        self.assertEqual(code, 1)
        self.assertIn({"node": gone, "only_in": "a"}, rep["nodes"])

    def test_a_stream_that_is_not_whole_records_exits_2(self):
        p = self.b.dir / self.b.node(0)["streams"]["banks"]
        p.write_bytes(p.read_bytes() + b"\x00")
        code, rep = run(self.bundle, self.b.dir)
        self.assertEqual(code, 2)
        self.assertIn("not whole", rep["error"])

    def unobserve(self, copy):
        """`copy`'s every L2 not observed: no l2, no bank_stats, empty banks and slots."""
        for i, n in enumerate(copy.manifest["nodes"]):
            n["l2"] = None
            n.pop("bank_stats", None)
            for st in ("banks", "slots"):
                (copy.dir / n["streams"][st]).write_bytes(b"")
        copy.save()

    def test_with_no_l2_the_fires_are_timed_by_the_manifests_kpu_clock(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        a = Copy(self.bundle, td.name)
        self.unobserve(a)
        self.unobserve(self.b)
        # periods of 312.5 and 625 ps: each fire at floor(n * period), as cycle::Domain::edge gives it, never rounded
        a.manifest["clock"]["period_ps"] = 312.5
        a.save()
        self.b.manifest["clock"]["period_ps"] = 625.0
        self.b.save()
        code, rep = run(a.dir, self.b.dir)
        self.assertEqual(code, 1, rep)
        fired = sorted(x["fired"] for x in ac._fires((self.bundle / self.b.node(0)["streams"]["fires"]).read_bytes(), [])
                       if x["fired"] > 0)
        f = self.streams(rep)["fires"]["first_divergence"]
        self.assertEqual((f["a_ps"], f["b_ps"]), (math.floor(fired[0] * 312.5), math.floor(fired[0] * 625.0)))
        # every fire's time: B with none, A's all one-sided and listed with their times
        (self.b.dir / self.b.node(0)["streams"]["fires"]).write_bytes(b"")
        code, rep = run(a.dir, self.b.dir, "--show", "100000")
        listed = sorted(x["ps"] for x in self.streams(rep)["fires"]["only_a_first"])
        whole = sorted(x["fired"] for x in ac._fires((self.bundle / self.b.node(0)["streams"]["fires"]).read_bytes(), []))
        self.assertEqual(listed, [math.floor(n * 312.5) for n in whole])
        self.assertTrue(any(n % 2 for n in whole), "no fire on an odd clock: floor and round would agree")
        code, rep = run(a.dir, a.dir)
        self.assertEqual(code, 0, rep)
        del self.b.manifest["clock"]["period_ps"]   # no clock to time them by: unreadable, never clocks taken as ps
        self.b.save()
        code, rep = run(a.dir, self.b.dir)
        self.assertEqual(code, 2, rep)

    def test_a_partial_stream_on_a_node_without_l2_exits_2(self):
        self.unobserve(self.b)
        for st in ("banks", "slots"):   # its L2 not observed: neither is timed, and each is still read whole
            with self.subTest(stream=st):
                p = self.b.dir / self.b.node(0)["streams"][st]
                p.write_bytes(b"\x00")
                code, rep = run(self.b.dir, self.b.dir)
                self.assertEqual(code, 2, rep)
                self.assertIn(f"{st} is 1 bytes, not whole", rep["error"])
                p.write_bytes(b"")

    def test_a_record_before_version_7_exits_2(self):
        self.b.manifest["version"] = 6   # no slots, and an L2 clock with no phase: its times are not exact
        self.b.save()
        code, rep = run(self.bundle, self.b.dir)
        self.assertEqual(code, 2, rep)
        code, rep = run(self.b.dir, self.bundle)
        self.assertEqual(code, 2, rep)

    def test_a_node_only_one_record_has_is_still_read_whole(self):
        if len(self.b.manifest["nodes"]) < 2:
            self.skipTest("a one-node run")
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        a = Copy(self.bundle, td.name)
        last = a.manifest["nodes"][-1]
        p = a.dir / last["streams"]["banks"]
        p.write_bytes(p.read_bytes() + b"\x00")   # the node B lacks, its banks not whole records
        self.b.manifest["nodes"].pop()
        self.b.save()
        code, rep = run(a.dir, self.b.dir)
        self.assertEqual(code, 2, rep)

    def test_pairs_name_each_matched_item_by_its_place_in_its_stream(self):
        acc = self.b.records("banks")
        i = max(range(len(acc)), key=lambda j: acc[j]["served"])
        acc[i]["served"] += 1
        self.b.write("banks", acc)
        code, rep = run(self.bundle, self.b.dir, "--pairs")
        self.assertEqual(code, 1)
        for n in rep["nodes"]:
            for s, r in n["streams"].items():
                self.assertEqual(len(r["pairs"]), r["matched"], (n["node"], s))
                # a copy whose last-served access moved, which reorders nothing: each item is paired with itself
                self.assertTrue(all(x == y for x, y in r["pairs"]), (n["node"], s))
        r = self.streams(rep)["banks"]
        self.assertEqual(r["first_pair"], [i, i])   # the edited access, by its index in both streams
        self.assertIsNone(self.streams(rep)["slots"]["first_pair"])
        code, rep = run(self.bundle, self.b.dir)   # without --pairs, none
        self.assertNotIn("pairs", self.streams(rep)["banks"])

    def test_a_pair_joins_by_key_where_the_streams_order_differs(self):
        # B's banks stream in reverse order: the same accesses, each at another index; the pairs follow the keys
        acc = self.b.records("banks")
        self.b.write("banks", acc[::-1])
        code, rep = run(self.bundle, self.b.dir, "--pairs")
        self.assertEqual(code, 0, rep)
        rev = acc[::-1]
        r = self.streams(rep)["banks"]
        self.assertEqual(len(r["pairs"]), len(acc))
        for x, y in r["pairs"]:   # each pair is one access: every field the same, at another place in B's stream
            self.assertEqual(acc[x], rev[y])
        self.assertFalse(all(x == y for x, y in r["pairs"]))

    def test_the_text_report_names_the_first_divergence(self):
        acc = self.b.records("banks")
        i = max(range(len(acc)), key=lambda j: acc[j]["served"])
        acc[i]["served"] += 1
        self.b.write("banks", acc)
        p = subprocess.run([sys.executable, str(HERE / "aflow_diff.py"), str(self.bundle), str(self.b.dir)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 1)
        self.assertIn("first divergence:", p.stdout)
        self.assertTrue(p.stdout.rstrip().endswith("DIFFER"))

    def node_l2(self):
        return self.b.node(0)["l2"]


def main():
    global BUNDLES
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if not args:
        print(__doc__)
        return 2
    BUNDLES = [Path(a) for a in args]
    suite = unittest.TestSuite()
    for b in BUNDLES:
        m = json.loads((b / "manifest.json").read_text())
        if m.get("version") not in (7, 8) or not all(n.get("l2") for n in m["nodes"]):
            print(f"{b}: not a version-7 or 8 record with every node's L2 observed")
            return 2
        cls = type(f"DiffTest_{b.parent.name}", (DiffTest,), {"bundle": b})
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    ok = unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
