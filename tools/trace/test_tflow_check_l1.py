#!/usr/bin/env python3
"""
Self-test for tflow_check.py on the L1 stations (#962): a version-7 record of a program that states them, at L-T2
(the movement ladder's M7, tests/program/ladder/m7_pass_collect.dcsp). The clean bundle passes; TF18 fails on a hold
at no station, two holds of one station at once, a hold on a node with no modelled L1, and a capacity short of the
stations held; TF15 fails on an L1 stream buffer's wrong direction (a lane read, a receiver written: each is one-way);
and TF8 fails when the pyramid loses a station's row.

Usage: python3 test_tflow_check_l1.py <m7_pass_collect's lt2.tflow>

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import json
import sys
import unittest

from test_tflow_check import Bundle, run

BUNDLE = None


class TflowCheckL1SelfTest(unittest.TestCase):
    def setUp(self):
        self.b = Bundle(BUNDLE)
        self.assertEqual(self.b.manifest["version"], 7)
        self.assertIn("l1_residency", self.b.manifest["tables"], "the self-test needs a program that states L1")
        self.assertGreaterEqual(self.rows("l1_residency"), 3)

    def tearDown(self):
        self.b.close()

    def rows(self, table):
        return self.b.manifest["tables"][table]["rows"]

    def assertFails(self, invariant):
        code, report = run(self.b.dir)
        self.assertEqual(code, 1, f"expected {invariant} to fail, checker exited {code}")
        found = {v["invariant"] for v in report["violations"]}
        self.assertIn(invariant, found, f"violations were {sorted(found)}")

    def l1_station(self):
        return next(i for i, s in enumerate(self.b.manifest["stations"]) if s["kind"] == "l1")

    def test_clean_bundle_passes(self):
        code, report = run(self.b.dir)
        self.assertEqual(code, 0, report)
        self.assertIn("TF18", report["checked"])
        self.assertIn("combiner", [m["name"] for m in self.b.manifest["movers"]])

    def test_tf18_a_station_of_no_kind(self):
        self.b.set("l1_residency", "station", 0, 9)
        self.assertFails("TF18")

    def test_tf18_a_receiver_with_a_lane(self):
        i = next(i for i in range(self.rows("l1_residency")) if self.b.get("l1_residency", "station", i) == 4)
        self.b.set("l1_residency", "lane", i, 3)
        self.assertFails("TF18")

    def test_tf18_two_holds_of_one_lane_at_once(self):
        # The two lanes' holds (a:5, a:6) overlap in time; naming both lane 5 puts two vectors in one lane.
        lanes = [i for i in range(self.rows("l1_residency")) if self.b.get("l1_residency", "station", i) == 1]
        self.assertEqual(len(lanes), 2)
        self.b.set("l1_residency", "lane", lanes[1], self.b.get("l1_residency", "lane", lanes[0]))
        self.assertFails("TF18")

    def test_tf18_a_node_with_no_l1_station(self):
        self.b.set("l1_residency", "node", 0, 7)
        self.assertFails("TF18")

    def test_tf18_an_unmodelled_l1(self):
        self.b.manifest["stations"][self.l1_station()]["modelled"] = False
        self.b.save_manifest()
        self.assertFails("TF18")

    def test_tf18_a_capacity_short_of_its_stations(self):
        self.b.manifest["stations"][self.l1_station()]["capacity"] = 1
        self.b.save_manifest()
        self.assertFails("TF18")

    def test_tf18_a_nan_hold_is_reported_not_raised(self):
        # A NaN start is outside the run: TF18 reports it, and TF8's recompute leaves it out instead of raising.
        self.b.set("l1_residency", "t0", 0, float("nan"))
        self.assertFails("TF18")

    def test_tf18_an_empty_hold_overlaps_nothing(self):
        # An empty hold inside another hold's interval, on the same lane, occupies no cycle: no TF18.
        lanes = [i for i in range(self.rows("l1_residency")) if self.b.get("l1_residency", "station", i) == 1]
        a, b = lanes[0], lanes[1]
        t0a, t1a = self.b.get("l1_residency", "t0", a), self.b.get("l1_residency", "t1", a)
        mid = (t0a + t1a) / 2
        self.assertLess(t0a, mid)   # the empty hold is inside the other's interval
        self.b.set("l1_residency", "lane", b, self.b.get("l1_residency", "lane", a))
        self.b.set("l1_residency", "t0", b, mid)
        self.b.set("l1_residency", "t1", b, mid)
        code, report = run(self.b.dir)
        self.assertIn(code, (0, 1), report)   # the checker ran and reported
        self.assertNotIn("TF18", {v["invariant"] for v in report["violations"]}, report)

    def tx_on(self, kind):
        rs = self.b.manifest["resources"]
        return next(i for i in range(self.rows("transaction"))
                    if rs[self.b.get("transaction", "resource", i)]["kind"] == kind)

    def test_tf15_a_lane_read(self):
        self.b.set("transaction", "verb", self.tx_on("l1lane"), 0)   # read: the lane is the Streamer's to write
        self.assertFails("TF15")

    def test_tf15_a_receiver_written(self):
        self.b.set("transaction", "verb", self.tx_on("l1receiver"), 1)   # write: the receiver is the Combiner's to read
        self.assertFails("TF15")

    def test_tf8_a_station_row_lost(self):
        lod = json.loads((self.b.dir / "lod.json").read_text())
        names = [r["name"] for r in lod["rows"]]
        self.assertTrue(any(n.endswith("/east") for n in names), names)
        # The record names no east receiver any more: the pyramid's row for it has no hold behind it.
        i = next(i for i in range(self.rows("l1_residency")) if self.b.get("l1_residency", "station", i) == 4)
        self.b.set("l1_residency", "station", i, 3)
        self.assertFails("TF8")


if __name__ == "__main__":
    BUNDLE = sys.argv.pop(1)
    unittest.main()
