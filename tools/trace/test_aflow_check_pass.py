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

And, on a version-8 record (#1001 step 3), the east receiver the pass ends in:

- a pass's element leaves its row's east edge in the clock it is at the row's last PE, with its value (A28);
- each east row is a pass lane's, its pass's k elements, for its result's slot, in the clock after its elements left
  the east edge, and written once whole, in row order (A29); the Combiner writes one row a clock (A26);
- a version-7 record carries neither, and an east edge in it is out of shape (A0).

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

    # #1001 step 4: a pass's element is no product, so the PE keeps its accumulator as it was.
    def pass_a(self):   # a clock and PE where the pass's A is, with no accumulator entry
        for t_ in sorted(self.b.pes):
            for e in self.b.pes[t_]:
                if e["loc"] == t.ac.LOC_A and e["command"] == self.pass_["id"]:
                    return t_, e
        self.fail("no A of the pass in the record")

    def test_a_pass_records_no_accumulator(self):
        mine = [e for es in self.b.pes.values() for e in es if e["command"] == self.pass_["id"] and e["loc"] == t.ac.LOC_ACC]
        self.assertEqual(mine, [], "the recorder names no accumulator for a pass's element")

    def test_a_pass_with_an_accumulator_entry_fails_A5(self):
        t_, e = self.pass_a()   # the recorder before #1001 step 4: an accumulator entry, a MAC, for a pass's element
        at = self.b.pes[t_].index(e)
        # a whole reduction of one product (first and last): it leaves no accumulator open, so A5 is all it breaks
        self.b.pes[t_].insert(at + 1, dict(e, loc=t.ac.LOC_ACC, flags=t.ac.F_FIRST | t.ac.F_LAST, value=0))
        got = self.fails("A5")
        self.assertTrue(any("a pass makes no product" in v["message"] for v in got), got[:3])

    def test_a_held_sum_lost_while_a_pass_goes_through_fails_A12(self):   # CodeRabbit on #1010
        t_, e = self.pass_a()
        nxt = next(x for x in self.b.pes[t_ + 1] if x["loc"] == t.ac.LOC_A and x["command"] == self.pass_["id"]
                   and (x["row"], x["col"]) == (e["row"], e["col"]))   # the pass's next element, the PE's next clock
        # Clock t_: a held sum of another command (alu 3, held) at the PE; clock t_ + 1, with the pass's element there,
        # no accumulator: the PE dropped the sum it keeps.
        at = self.b.pes[t_].index(e)   # in row-major, location order: the accumulator after the PE's A
        self.b.pes[t_].insert(at + 1, dict(e, loc=t.ac.LOC_ACC, command=0, k=15, flags=3 << 5, value=7))
        got = self.fails("A12")
        self.assertTrue(any("is not recorded while a pass's element" in v["message"] and f"clock {t_ + 1}:" in v["message"]
                            for v in got), got[:3])
        self.assertTrue(nxt)

    def test_a_held_sum_whose_next_frame_is_lost_fails_A12(self):   # CodeRabbit on #1010
        # A frame holding only an open reduction's sum, at a clock past every frame and edge, and the clock after it,
        # complete, with no frame: the sum is gone there, and A12 must visit that clock to see it.
        busy = set(self.b.pes) | {x["clock"] for x in self.b.edges}
        x = max(busy) + 2
        if x + 1 >= self.b.manifest["end"]:
            self.skipTest("no complete clock after the record's last frame and edge")
        e = next(iter(self.b.pes.values()))[0]
        self.b.pes[x] = [dict(e, loc=t.ac.LOC_ACC, command=0, k=15, flags=3 << 5, value=7)]
        got = self.fails("A12")
        self.assertTrue(any(f"clock {x + 1}:" in v["message"] and "is not recorded" in v["message"] for v in got), got[:3])

    def test_a_held_lane_streaming_before_its_pass_fails_A6(self):
        at = self.held[0]["written"] + 1   # the clock after its write: held, nothing streamed
        lane = self.b.lanes[at][5]
        self.assertEqual((lane["left"], lane["streamed_k"]), (16, 0xFFFF), "lane 5 holds its row there")
        lane["left"], lane["streamed_k"] = 15, 0   # streams an element under its own command, before the pass
        self.fails("A6")

    def test_a_pass_on_lanes_holding_no_row_fails_A14(self):
        self.pass_["lane"] = 6   # lanes 6 and 7: lane 7 holds nothing, and lane 5's row is taken by no pass
        got = self.fails("A14", also=("A6", "A8", "A29"))   # A29: its east rows name lanes 5 and 6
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
        got = self.fails("A14", also=("A29",))   # and its east rows (version 8) hold 16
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


class EastSelfTest(unittest.TestCase):   # #1001 step 3: the east edge and the east receiver
    def setUp(self):
        self.b = t.Bundle(BUNDLE)
        if not self.b.node["L"].east:
            self.b.close()
            self.skipTest("a record before version 8 has no east receiver")
        self.pass_ = next(c for c in self.b.manifest["nodes"][0]["commands"] if c.get("pass"))
        self.rows = sorted(self.b.east, key=lambda r: r["lane"])
        self.out = sorted((e for e in self.b.edges if e["edge"] == t.ac.EAST_OUT), key=lambda e: (e["index"], e["clock"]))

    def tearDown(self):
        self.b.close()

    fails = PassSelfTest.fails

    def test_the_clean_record_has_its_east_rows_and_edges(self):
        self.assertEqual([(r["lane"], r["row"], r["elements"]) for r in self.rows], [(5, 0, 16), (6, 1, 16)])
        self.assertEqual(len(self.out), 32, "each lane's 16 elements leave the east edge")
        code, rep, err = t.run(self.b.save())
        self.assertEqual(code, 0, (err, rep and rep["violations"][:3]))
        self.assertTrue({"A28", "A29"} <= set(rep["checked"]), rep["checked"])

    def test_an_east_edge_a_clock_late_fails_A28(self):
        self.out[3]["clock"] += 1   # not at the row's last PE then, and absent from its clock
        self.b.edges.sort(key=lambda e: e["clock"])
        self.fails("A28")

    def test_an_element_that_never_leaves_the_east_edge_fails_A28(self):
        self.b.edges.remove(self.out[3])   # element 3: at PE(5, C-1) and gone, and its row still whole
        self.fails("A28")

    def test_an_element_leaving_with_another_value_fails_A28(self):
        self.out[3]["value"] ^= 1
        self.fails("A28")

    def test_a_gemm_element_leaving_the_east_edge_fails_A28(self):
        stream = next(c for c in self.b.manifest["nodes"][0]["commands"] if c.get("stream"))
        self.out[3]["command"] = stream["id"]   # a stream's, which leaves nothing east
        self.fails("A28", also=("A29",))

    def test_an_east_row_whose_first_element_came_late_fails_A29(self):
        self.rows[0]["first_in"] += 1
        self.fails("A29")

    def test_an_east_row_whole_early_fails_A29(self):
        self.rows[0]["whole"] -= 1
        got = self.fails("A29")
        self.assertTrue(any("the clock after its last element left" in v["message"] for v in got), got[:3])

    def test_an_east_row_written_before_it_was_whole_fails_A29(self):
        self.rows[1]["written"] = self.rows[1]["whole"] - 1
        self.fails("A29", also=("A26",))   # in row 0's clock, too: the port writes one row a clock

    def test_an_east_row_for_another_slot_fails_A29(self):
        self.rows[0]["slot"] += 1
        self.fails("A29")

    def test_an_east_row_of_another_length_fails_A29(self):
        self.rows[0]["elements"] = 15
        self.fails("A29")

    def test_an_east_row_in_another_tile_row_fails_A29(self):
        self.rows[1]["row"] = 0
        self.fails("A29")

    def test_elements_with_no_east_row_fail_A29(self):
        self.b.east.remove(self.rows[1])
        got = self.fails("A29")
        self.assertTrue(any("has no row of them" in v["message"] for v in got), got[:3])

    def test_east_rows_written_out_of_row_order_fail_A29(self):
        a, b = self.rows
        a["written"], b["written"] = b["written"], a["written"]
        self.fails("A29")

    def test_two_rows_written_in_one_clock_fail_A26(self):
        self.rows[1]["written"] = self.rows[0]["written"]
        self.fails("A26")

    # The local review of step 3a.
    def test_a_node_without_its_combiner_observed_is_not_checked_for_A29(self):
        self.b.manifest["nodes"][0]["receiver"] = None   # its east edge recorded, no receiver: none of its rows
        self.b.results, self.b.rwords, self.b.fifos, self.b.east = [], [], [], []
        code, rep, err = t.run(self.b.save())
        self.assertEqual(code, 0, (err, rep and rep["violations"][:3]))
        self.assertIn("A28", rep["checked"])
        self.assertNotIn("A29", rep["checked"])
        self.assertTrue(any(n.startswith("A29: node(s) [0]") for n in rep["not_checked"]), rep["not_checked"])

    def test_east_rows_without_their_receiver_fail_A0(self):
        self.b.manifest["nodes"][0]["receiver"] = None
        self.b.results, self.b.rwords, self.b.fifos = [], [], []
        self.fails("A0")

    def test_a_later_east_row_written_with_row_0_not_fails_A29(self):
        self.rows[0]["written"] = t.ac.NEVER   # row 1 written, row 0 never
        got = self.fails("A29")
        self.assertTrue(any("not row order from row 0" in v["message"] for v in got), got[:3])

    def test_an_east_row_written_past_the_run_fails_A0(self):
        self.b.fit = False   # the copy's fit would take it back: rows are recorded whole, up to the run's end
        self.rows[1]["written"] = self.b.manifest["end"] + 10
        self.fails("A0")

    def test_a_record_stopped_as_the_first_elements_leave_the_east_edge_passes(self):
        cut = self.out[0]["clock"]   # they leave in it; the receiver takes them the clock after, never recorded
        self.b.manifest["truncated_at"] = cut
        self.b.pes = {t_: es for t_, es in self.b.pes.items() if t_ <= cut}
        self.b.lanes = {t_: ls for t_, ls in self.b.lanes.items() if t_ <= cut}
        self.b.edges = [e for e in self.b.edges if e["clock"] <= cut]
        self.b.stop_at(cut)
        code, rep, err = t.run(self.b.save())
        self.assertEqual(code, 0, (err, rep and rep["violations"][:3]))
        self.assertEqual(self.b.east, [], "the receiver's rows open after the stop")

    # CodeRabbit on #1005.
    def stop(self, cut):   # the copy as a recording its cap stopped at clock `cut`, which keeps that clock's events only
        self.b.manifest["truncated_at"] = cut          # up to the stop
        self.b.pes = {t_: es for t_, es in self.b.pes.items() if t_ <= cut}
        self.b.lanes = {t_: ls for t_, ls in self.b.lanes.items() if t_ <= cut}
        self.b.edges = [e for e in self.b.edges if e["clock"] <= cut]
        self.b.stop_at(cut)

    def test_a_recording_stopped_as_a_rows_last_element_comes_in_passes(self):
        cut = max(e["clock"] for e in self.out) + 1   # the clock the last elements come in: the stop refused them
        self.stop(cut)
        for r in self.b.east:
            if r["whole"] >= cut:
                r["whole"], r["written"] = t.ac.NEVER, t.ac.NEVER
        code, rep, err = t.run(self.b.save())
        self.assertEqual(code, 0, (err, rep and rep["violations"][:3]))
        self.assertTrue(any(r["whole"] == t.ac.NEVER for r in self.b.east), "a row the stop left unfinished")

    def test_a_recording_stopped_as_a_row_opens_passes(self):
        cut = min(e["clock"] for e in self.out) + 1   # the clock the rows open in: the stop refused them
        self.stop(cut)
        self.b.east = [r for r in self.b.east if r["first_in"] < cut]
        code, rep, err = t.run(self.b.save())
        self.assertEqual(code, 0, (err, rep and rep["violations"][:3]))
        self.assertEqual(self.b.east, [])

    def test_an_element_leaving_the_east_edge_twice_fails_A0(self):
        twice = dict(self.out[3], value=self.out[3]["value"] ^ 1)   # first the right value, then a wrong one
        self.b.edges.insert(self.b.edges.index(self.out[3]) + 1, twice)
        got = self.fails("A0", also=("A28",))
        self.assertTrue(any("left the east edge on row" in v["message"] and "twice" in v["message"] for v in got), got[:3])

    def test_an_element_twice_on_a_node_without_its_receiver_fails_A0(self):   # CodeRabbit on #1005
        self.b.manifest["nodes"][0]["receiver"] = None
        self.b.results, self.b.rwords, self.b.fifos, self.b.east = [], [], [], []
        wrong = dict(self.out[3], value=self.out[3]["value"] ^ 1)   # the wrong value first, then the right one
        self.b.edges.insert(self.b.edges.index(self.out[3]), wrong)
        got = self.fails("A0", also=("A28",))
        self.assertTrue(any("twice" in v["message"] for v in got), got[:3])

    def test_a_version_7_copy_passes_unchecked_for_the_east(self):
        self.b.version7()
        code, rep, err = t.run(self.b.save())
        self.assertEqual(code, 0, (err, rep and rep["violations"][:3]))
        self.assertFalse({"A28", "A29"} & set(rep["checked"]))

    def test_an_east_edge_in_a_version_7_record_fails_A0(self):
        edges = [dict(e) for e in self.out]
        self.b.version7()
        self.b.edges = sorted(self.b.edges + edges, key=lambda e: e["clock"])
        self.fails("A0")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    BUNDLE = Path(sys.argv.pop(1))
    unittest.main()
