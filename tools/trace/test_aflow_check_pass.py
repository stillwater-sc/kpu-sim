#!/usr/bin/env python3
"""
Self-test for aflow_check.py on a pass (#1001 step 2): M7's record (two streams held in A lanes 5 and 6, then the
identity pass that starts them together) passes, and each rule of a held row and its pass FAILS on a copy that breaks
it. The rules:

- a held row stays in its lane, nothing streamed, until its pass starts it (A6);
- its pass starts it the clock after its fire: its first element leaves then, under the pass's command (A8);
- a stream's row no pass takes never leaves its lane (A8);
- a pass's lanes each hold a stream's row when it fires (A14);
- a pass names its lanes, or the record is unreadable.

Usage: python3 test_aflow_check_pass.py <m7_pass_collect's aflow bundle>   (kpu-run --aflow on, tests/program/ladder)

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_aflow_check as t  # noqa: E402  (its Bundle and run)

BUNDLE = None


class PassSelfTest(unittest.TestCase):
    def setUp(self):
        self.b = t.Bundle(BUNDLE)
        cmds = self.b.manifest["nodes"][0]["commands"]
        self.pass_ = next(c for c in cmds if c.get("pass"))
        self.held = sorted((w for w in self.b.rows if w["side"] == "A"), key=lambda w: w["lane"])
        self.fire = next(f for f in self.b.fires if f["command"] == self.pass_["id"])["fired"]

    def tearDown(self):
        self.b.close()

    def fails(self, inv, also=()):
        code, rep, err = t.run(self.b.save())
        self.assertEqual(code, 1, f"expected {inv} to fail; exit {code}: {err or rep}")
        got = {v["invariant"] for v in rep["violations"]}
        self.assertIn(inv, got, rep["violations"][:5])
        self.assertLessEqual(got, {inv, *also}, rep["violations"][:5])
        return rep["violations"]

    def test_the_clean_record_passes(self):
        self.assertEqual([w["lane"] for w in self.held], [5, 6], "M7 holds two rows, in A lanes 5 and 6")
        self.assertEqual(self.pass_["lane"], 5)
        code, rep, err = t.run(BUNDLE, "--summary")
        self.assertEqual(code, 0, rep["violations"][:5] if rep else err)

    def test_a_held_row_starting_late_fails_A8(self):
        self.held[0]["first_out"] += 1   # its pass starts it the clock after its fire, not two after
        self.fails("A8")

    def test_a_held_lane_streaming_before_its_pass_fails_A6(self):
        at = self.held[0]["written"] + 1   # the clock after its write: held, nothing streamed
        lane = self.b.lanes[at][5]
        self.assertEqual((lane["left"], lane["streamed_k"]), (16, 0xFFFF), "lane 5 holds its row there")
        lane["left"], lane["streamed_k"] = 15, 0   # streams an element under its own command, before the pass
        self.fails("A6")

    def test_a_pass_on_lanes_holding_no_row_fails_A14(self):
        self.pass_["lane"] = 6   # lanes 6 and 7: lane 7 holds nothing, and lane 5's row is taken by no pass
        got = self.fails("A14", also=("A6", "A8"))
        self.assertTrue(any("holding no stream's row" in v["message"] for v in got), got[:5])
        self.assertTrue(any("a held row streams only for its pass" in v["message"] for v in got), got[:5])

    # The local review of step 2: a stream's lane, a pass's gate and its k, each checked against its rows.
    def test_a_stream_naming_another_lane_than_its_row_fails_A8(self):
        stream = next(c for c in self.b.manifest["nodes"][0]["commands"] if c["id"] == self.held[0]["command"])
        stream["lane"] = 7   # its row is in lane 5
        self.fails("A8")

    def test_a_pass_gate_before_its_rows_were_held_fails_A13(self):
        # The review's case: a pass its slot's credit bound, its a gate not binding, said to hold before its rows were
        # written. Every other rule of the fire holds: its last gate is its fire, and that gate binds.
        f = next(f for f in self.b.fires if f["command"] == self.pass_["id"])
        self.assertNotEqual(f["slot"], t.ac.NEVER, "M7's pass has a result slot")
        f["slot"], f["a"] = f["fired"], self.held[-1]["written"] - 1
        f["binding"] = 1 << t.ac.GATES.index("slot")
        self.fails("A13")

    def test_a_pass_of_another_length_than_its_rows_fails_A14(self):
        self.pass_["k"] = 15   # its rows hold 16
        got = self.fails("A14")
        self.assertTrue(any("a pass of 15 elements" in v["message"] for v in got), got[:5])

    def test_a_stream_that_names_half_its_lane_is_unreadable(self):
        stream = next(c for c in self.b.manifest["nodes"][0]["commands"] if c.get("stream"))
        del stream["lane"]   # its side, and no lane
        code, rep, err = t.run(self.b.save())
        self.assertEqual(code, 2, err)
        self.assertIn("is a stream and does not say its side", err)

    def test_a_stream_on_another_side_is_unreadable(self):
        next(c for c in self.b.manifest["nodes"][0]["commands"] if c.get("stream"))["side"] = "C"
        code, rep, err = t.run(self.b.save())
        self.assertEqual(code, 2, err)

    def test_a_record_from_step_1_naming_no_stream_lanes_reads(self):   # its streams marked, their lanes not
        for c in self.b.manifest["nodes"][0]["commands"]:
            if c.get("stream"):
                del c["side"], c["lane"]
        code, rep, err = t.run(self.b.save())
        self.assertEqual(code, 0, (err, rep.get("violations", [])[:3] if rep else None))

    def test_a_lane_still_full_after_its_pass_started_it_fails_A6(self):   # the local review of step 2, its second
        # The review's case: the lane kept full and still from the pass's start to the record's last complete clock,
        # so no frame is missing after it. The row's clocks and the edges are left as they were.
        lane, stream = self.held[0]["lane"], self.held[0]["command"]
        empty = {"left": 0, "command": 0, "credit": 1, "loaded": 0, "streamed_k": 0xFFFF}
        for t_ in range(self.fire + 1, self.b.manifest["end"]):
            frame = self.b.lanes.setdefault(t_, [dict(empty) for _ in self.b.lanes[self.fire]])
            frame[lane].update(command=stream, left=16, credit=0, streamed_k=0xFFFF, loaded=0)
        self.fails("A6")

    def test_a_stream_row_overwritten_before_a_pass_takes_it_fails_A26(self):   # CodeRabbit on #1004
        # An earlier stream row in lane 5, no pass taking it, then the row the pass takes written over it. Both before
        # a window that opens later, so the lane frames show neither write: the port check alone sees it.
        if self.b.manifest["window"]["from"] <= self.held[0]["written"]:
            self.skipTest("the overwrite is A6's to see when the window shows the write (the windowed record's case)")
        h = self.held[0]
        w = dict(h, index=len(self.b.rows), issued=h["issued"] - 30, returned=h["returned"] - 30,
                 written=h["written"] - 30, first_out=t.ac.NEVER, last_out=t.ac.NEVER)   # held, nothing streamed
        self.b.rows.append(w)
        got = self.fails("A26", also=("A14", "A25"))   # a second row of one stream breaks its command's rules too
        self.assertTrue(any("is held in it and no pass starts it" in v["message"] for v in got), got[:5])

    def test_a_pass_that_names_no_lanes_is_unreadable(self):
        del self.pass_["lane"]
        code, rep, err = t.run(self.b.save())
        self.assertEqual(code, 2, err)
        self.assertIn("is a pass and does not say its lanes", err)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    BUNDLE = Path(sys.argv.pop(1))
    unittest.main()
