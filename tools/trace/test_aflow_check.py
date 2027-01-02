#!/usr/bin/env python3
"""
Self-test for aflow_check.py (#836 step 2): the clean record passes, and every invariant FAILS on a copy of it that
breaks that invariant. A checker that passes everything is not a checker. The invariants overlap (an element moved
off its clock breaks its path and its meeting both), so each case names the invariant it must fail and the ones it
may also fail, and nothing else may fail.

Usage: python3 test_aflow_check.py <clean-aflow-bundle> [<contended-aflow-bundle>]
  (the first with init rows: kpu-run --aflow on a bias-row matmul; the second, optional, a run whose L2 banks have a
  clock with every read port taken, one by a reader other than the Streamer: a merge's partials, for A23. Without
  it, the first serves both)

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aflow_check as ac  # noqa: E402

CHECK = HERE / "aflow_check.py"
BUNDLE = None


def run(path, *extra):
    p = subprocess.run([sys.executable, str(CHECK), str(path), "--json", "--verbose", *extra],
                       capture_output=True, text=True)
    report = json.loads(p.stdout) if p.returncode in (0, 1) else None
    return p.returncode, report, p.stderr


class Bundle:
    """A writable copy of the clean bundle: node 0's streams decoded, edited as records, and written back."""

    def __init__(self, src, parent=None):
        self.tmp = Path(tempfile.mkdtemp(prefix="aflow-selftest-", dir=parent))
        try:   # a fixture that does not read leaves no copy behind
            self.dir = self.tmp / "aflow"
            shutil.copytree(src, self.dir)
            self.manifest = json.loads((self.dir / "manifest.json").read_text())
            rec = ac.load(self.dir)
            self.node = rec["nodes"][0]
            self.rows, self.pes, self.lanes, self.edges, bad = ac.decode(self.node)
            self.words = ac.decode_words(self.node)   # version 2's: each written row's words
            # version 3's: each command's firing and its gates (#879)
            self.fires = ac._fires(self.node["raw"]["fires"], bad) if self.node["L"].fires else []
            # version 4's: the receiving buffer's result rows, words and FIFO frames (#891 step 5)
            rx = self.node["L"].receiver
            self.results = ac._results(self.node["raw"]["results"], bad) if rx else []
            self.rwords = ac._rwords(self.node["raw"]["rwords"], bad) if rx else []
            self.fifos = ac._fifos(self.node["raw"]["fifos"], self.node["C"], bad) if rx else []
            # version 6's: the L2's bank accesses (#390)
            self.banks = ac._banks(self.node["raw"]["banks"], bad) if self.node["L"].banks else []
            # version 7's: the L2's slot-pool operations (#390 step 2)
            self.slots = ac._records(self.node["raw"]["slots"], bad, ac.SLOT, ac.SLOT_KEYS, "slots") \
                if self.node["L"].slots else []
            # version 8's: the east receiver's rows (#1001)
            self.east = ac._east(self.node["raw"]["east"], bad) if self.node["L"].east else []
            assert not bad, bad
        except BaseException:
            shutil.rmtree(self.tmp, ignore_errors=True)
            raise

    def path(self, key):
        return self.dir / self.node["names"][key]

    def save(self):
        # The manifest counts what the streams hold (A0 checks it): kept in step with the edits a test makes.
        # Written in the manifest's version: a test may turn the copy into a version-1 record (version1()).
        L = ac.LAYOUTS[self.manifest["version"]]
        counts = {"rows": len(self.rows), "pes_frames": len(self.pes), "lanes_frames": len(self.lanes),
                  "edges": len(self.edges)}
        if L.values:
            counts["words"] = len(self.words)
        if L.fires:
            counts["fires"] = len(self.fires)
        if L.receiver:
            if self.fit:
                self._fit_receiver()
            counts.update(results=len(self.results), rwords=len(self.rwords), fifos_frames=len(self.fifos))
        if L.banks:
            counts["banks"] = len(self.banks)
        if L.slots:
            counts["slots"] = len(self.slots)
        if L.east:
            counts["east"] = len(self.east)
        self.manifest["nodes"][0]["counts"] = counts
        (self.dir / "manifest.json").write_text(json.dumps(self.manifest))
        b = bytearray()
        for w in self.rows:
            b += L.row.pack(*[ord(w[k]) if k == "side" else w[k] for k in L.row_keys])
        self.path("rows").write_bytes(bytes(b))
        b = bytearray()
        for t in sorted(self.pes):
            es = self.pes[t]
            b += ac.FRAME.pack(t, len(es))
            for e in es:
                b += L.pe.pack(*[e[k] for k in L.pe_keys])
        self.path("pes").write_bytes(bytes(b))
        b = bytearray()
        for t in sorted(self.lanes):
            b += ac.CLOCK.pack(t)
            for l in self.lanes[t]:
                b += ac.LANE.pack(l["left"], l["command"], l["credit"], l["loaded"], l["streamed_k"])
        self.path("lanes").write_bytes(bytes(b))
        b = bytearray()
        for e in self.edges:
            b += L.edge.pack(*[e[k] for k in L.edge_keys])
        self.path("edges").write_bytes(bytes(b))
        if L.values:
            self.path("words").write_bytes(b"".join(w.to_bytes(4, "little") for w in self.words))
        if L.fires:
            self.path("fires").write_bytes(b"".join(
                ac.FIRE.pack(f["fired"], *[f[g] for g in ac.GATES], f["command"], f["binding"]) for f in self.fires))
        if L.receiver:
            self.path("results").write_bytes(b"".join(ac.RESULT.pack(*[r[k] for k in ac.RESULT_KEYS]) for r in self.results))
            self.path("rwords").write_bytes(b"".join(ac.RWORD.pack(*[w[k] for k in ac.RWORD_KEYS]) for w in self.rwords))
            C = self.node["C"]
            self.path("fifos").write_bytes(b"".join(struct.pack(f"<I{2 * C}H", t, *occ) for t, occ in self.fifos))
        if L.banks:
            self.path("banks").write_bytes(b"".join(ac.BANK.pack(*[a[k] for k in ac.BANK_KEYS]) for a in self.banks))
        if L.slots:
            self.path("slots").write_bytes(b"".join(ac.SLOT.pack(*[o[k] for k in ac.SLOT_KEYS]) for o in self.slots))
        if L.east:
            self.path("east").write_bytes(b"".join(ac.EAST.pack(*[r[k] for k in ac.EAST_KEYS]) for r in self.east))
        return self.dir

    fit = True   # a test of the receiver's own clocks turns it off: the fit would take back what it breaks

    def _fit_receiver(self):
        """The receiver's streams as the recorder keeps them under the manifest a test edited: its words and result rows
        whole up to the run's end and the clock the recording stopped, its FIFO frames in the window too. The tests
        that cut a record or move its end or window break the other streams; these follow, so only what they break
        fails."""
        m = self.manifest
        # the run executed clocks before its end (and its end, when it failed there), up to where the recording stopped
        stop = min(x for x in (m["end"] if "failure" in m else m["end"] - 1, m.get("truncated_at")) if x is not None)
        to = m["window"].get("to")
        last = min(x for x in (m["end"], m.get("truncated_at"), None if to is None else to - 1) if x is not None)
        self.rwords = [w for w in self.rwords if w["clock"] <= stop]
        self.results = [r for r in self.results if r["first_in"] <= stop]
        self.east = [r for r in self.east if r["first_in"] <= stop]   # recorded whole, as the result rows are
        for r in self.results + self.east:
            for k in ("whole", "written"):
                if r[k] != ac.NEVER and r[k] > stop:
                    r[k] = ac.NEVER
        self.fifos = [(t, occ) for t, occ in self.fifos if m["window"]["from"] <= t <= last]

    def version7(self):
        """The copy as a version-7 record, written before the east receiver (#1001): no east stream, no east edge."""
        n = self.manifest["nodes"][0]
        if "east" in n["streams"]:
            self.path("east").unlink()
            n["streams"].pop("east")
        n.get("counts", {}).pop("east", None)
        self.edges = [e for e in self.edges if e["edge"] != ac.EAST_OUT]
        self.manifest["version"] = 7
        self.east = []

    def version6(self):
        """The copy as a version-6 record, written before the slots: no slots stream, no clock phases."""
        self.version7()
        n = self.manifest["nodes"][0]
        if "slots" in n["streams"]:
            self.path("slots").unlink()
            n["streams"].pop("slots")
        if isinstance(n.get("l2"), dict):
            for k in ("phase_ps", "kpu_phase_ps", "period", "kpu_period"):
                n["l2"].pop(k, None)
        self.manifest["version"] = 6
        self.slots = []

    def version5(self):
        """The copy as a version-5 record, written before the banks: no banks stream, no l2 or bank_stats."""
        self.version6()
        n = self.manifest["nodes"][0]
        if "banks" in n["streams"]:
            self.path("banks").unlink()
            n["streams"].pop("banks")
        for k in ("l2", "bank_stats"):
            n.pop(k, None)
        self.manifest["version"] = 5
        self.banks = []

    def stall(self, a, clock, client_too=True):
        """Access `a` waited once for its bank, at L2 clock `clock`, and the counters say so (A21 holds)."""
        a["requested"] = min(a["requested"], clock)
        a["stalls"] += 1
        a["last_stall"] = clock
        k = self.manifest["nodes"][0]["bank_stats"][a["bank"]]
        k["stalls"] += 1
        if client_too:
            k["waited"][a["client"]] += 1

    def version3(self):
        """The copy as a version-3 record, written before the result side: no results, rwords or fifos."""
        self.version5()
        n = self.manifest["nodes"][0]
        for k in ("results", "rwords", "fifos"):
            if k in n["streams"]:
                self.path(k).unlink()
                n["streams"].pop(k)
        n.pop("receiver", None)
        n.pop("schedule", None)   # the map came with #917, after every version-3 record
        self.manifest["version"] = 3
        self.results, self.rwords, self.fifos = [], [], []

    def version2(self):
        """The copy as a version-2 record, written before the fires: no fires stream."""
        self.version3()
        n = self.manifest["nodes"][0]
        if "fires" in n["streams"]:
            self.path("fires").unlink()
            n["streams"].pop("fires")
        self.manifest["version"] = 2
        self.fires = []

    def version1(self):
        """The copy as a version-1 record, written before the values: no words stream, no values."""
        self.version2()
        n = self.manifest["nodes"][0]
        self.path("words").unlink()
        self.manifest["version"] = 1
        n.pop("values")
        n["streams"].pop("words")

    def l2_until(self, last):
        """The L2's accesses and operations as a recording that stopped after KPU clock `last` keeps them (version 6
        and 7): none whose L2 clock falls in a later KPU clock."""
        l2 = self.manifest["nodes"][0].get("l2")
        if not isinstance(l2, dict):
            return
        num, den = l2.get("kpu_period", (round(self.manifest["clock"]["period_ps"]), 1))
        kp = l2.get("period", (round(l2["period_ps"]), 1))
        kpu = lambda c: ((ac._edge(c, kp, l2.get("phase_ps", 0)) - l2.get("kpu_phase_ps", 0)) * den) // num
        self.banks = [a for a in self.banks if kpu(a["served"]) <= last]
        self.slots = [o for o in self.slots if kpu(o["clock"]) <= last]

    def stop_at(self, cut):
        """The rows and fires as a recording that stopped at clock `cut` keeps them: none read or fired after it, and
        no clock of a row's after it; the L2's accesses and operations likewise."""
        self.l2_until(cut)
        self.fires = [f for f in self.fires if f["fired"] <= cut]
        self.rows = [w for w in self.rows if w["issued"] <= cut]
        for i, w in enumerate(self.rows):
            w["index"] = i
            for k in ("returned", "written", "first_out", "last_out"):
                if w[k] != ac.NEVER and w[k] > cut:
                    w[k] = ac.NEVER

    def entries(self, loc, pred=lambda t, e: True):
        """Every (clock, entry) at location `loc`, in clock order, that `pred` admits."""
        return [(t, e) for t in sorted(self.pes) for e in self.pes[t] if e["loc"] == loc and pred(t, e)]

    def close(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class AflowCheckSelfTest(unittest.TestCase):
    def setUp(self):
        self.b = Bundle(BUNDLE)

    def tearDown(self):
        self.b.close()

    def fails(self, inv, also=()):
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 1, f"expected {inv} to fail; exit {code}: {err or rep}")
        got = {v["invariant"] for v in rep["violations"]}
        self.assertIn(inv, got, rep["violations"][:5])
        self.assertLessEqual(got, {inv, *also}, rep["violations"][:5])

    # The clean record.
    def test_the_clean_record_passes(self):
        code, rep, err = run(BUNDLE, "--summary")
        self.assertEqual(code, 0, rep["violations"][:5] if rep else err)
        s = rep["summary"][0]
        self.assertEqual(s["rows"], len(self.b.rows))
        self.assertIsNotNone(s["narrowest_slack"])
        self.assertTrue(any(w["side"] == "I" for w in self.b.rows), "the fixture must carry init rows (A9)")

    # A0: the shape.
    def test_a_cut_row_stream_fails_A0(self):
        p = self.b.path("rows")
        self.b.save()
        p.write_bytes(p.read_bytes()[:-1])
        code, rep, _ = run(self.b.dir)
        self.assertEqual(code, 1)
        got = {v["invariant"] for v in rep["violations"]}
        self.assertIn("A0", got)
        self.assertLessEqual(got, {"A0", "A25"})   # the lost row's L2 read has no row to join (version 7)

    def test_the_fixture_names_its_commands_steps(self):   # the step tests below need them (#836's STREAM link)
        self.assertTrue(all(isinstance(c.get("step"), int) for c in self.b.manifest["nodes"][0]["commands"]))

    def test_a_command_whose_step_does_not_rise_fails_A0(self):
        cmds = self.b.manifest["nodes"][0]["commands"]
        cmds.append(dict(cmds[-1], id=max(c["id"] for c in cmds) + 1))   # a later command naming the last one's step
        self.fails("A0")

    def test_a_record_without_steps_passes(self):   # one written before the steps (#836), or a command with none
        cmds = self.b.manifest["nodes"][0]["commands"]
        for c in cmds:
            c.pop("step", None)
        cmds[0]["step"] = None
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, rep["violations"][:5] if rep else err)

    def test_a_location_twice_fails_A0(self):
        t = next(t for t in sorted(self.b.pes) if self.b.pes[t])
        e = self.b.pes[t][0]
        self.b.pes[t].insert(1, dict(e))
        self.fails("A0")

    def test_an_entry_off_the_array_fails_A0(self):
        t = max(self.b.pes)
        self.b.pes[t].append(dict(self.b.pes[t][-1], row=self.b.node["R"], col=0))
        self.fails("A0")

    # A1: A moves east. Its element at PE(i, j > 0) relabelled breaks its path into and out of the PE, and its meeting.
    def test_an_A_off_its_path_fails_A1(self):
        t, e = self.b.entries(ac.LOC_A, lambda t, e: e["col"] > 0)[len(self.b.entries(ac.LOC_A)) // 3]
        e["k"] ^= 1
        self.fails("A1", also=("A5", "A12"))   # its product no longer matches its accumulator

    # A2: B moves south.
    def test_a_B_off_its_path_fails_A2(self):
        t, e = self.b.entries(ac.LOC_B, lambda t, e: e["row"] > 0)[len(self.b.entries(ac.LOC_B)) // 3]
        e["k"] ^= 1
        self.fails("A2", also=("A5",))

    # A3: north only.
    def test_a_result_from_its_own_row_fails_A3(self):
        t, e = self.b.entries(ac.LOC_NORTH)[0]
        e["origin"] = e["row"]
        self.fails("A3")

    def test_an_init_below_its_row_fails_A3(self):
        found = self.b.entries(ac.LOC_INIT, lambda t, e: e["row"] + 1 < self.b.node["R"])
        if not found:
            self.skipTest("no init climbing above the bottom row")
        t, e = found[0]
        e["origin"] = e["row"] + 1
        self.fails("A3")

    # A4: row order on a column.
    def test_results_out_of_row_order_fail_A4(self):
        outs = [e for e in self.b.edges if e["edge"] == ac.NORTH_OUT]
        a = outs[0]
        b = next(e for e in outs if e["index"] == a["index"] and e["command"] == a["command"] and e["k_or_row"] != a["k_or_row"])
        a["k_or_row"], b["k_or_row"] = b["k_or_row"], a["k_or_row"]
        self.fails("A4", also=("A3",))

    # A5: the operands meet. A useful product marked padded has a B it should not.
    def test_a_padded_product_with_its_B_fails_A5(self):
        t, acc = self.b.entries(ac.LOC_ACC, lambda t, e: not e["flags"] & ac.F_PADDED and any(
            x["loc"] == ac.LOC_B and (x["row"], x["col"]) == (e["row"], e["col"]) for x in self.b.pes[t]))[0]
        acc["flags"] |= ac.F_PADDED
        self.fails("A5", also=("A12",))   # and its sum is no longer a padded product's (version 2)

    # A6: the stream buffers.
    def test_a_lane_that_skips_an_element_fails_A6(self):
        R = self.b.node["R"]
        for t in sorted(self.b.lanes):
            l = self.b.lanes[t][0]
            prev = self.b.lanes.get(t - 1)
            if prev and prev[0]["left"] > 2 and not l["loaded"]:
                l["left"] -= 1
                l["credit"] = 1 if l["left"] <= 1 else 0
                break
        else:
            self.skipTest(f"A lane 0 never streams three elements running (R = {R})")
        self.fails("A6")

    def test_a_write_without_the_credit_fails_A6(self):
        # The clock before a write of A lane 0: the lane holds 5 more elements, so it has no credit.
        t = next(t for t in sorted(self.b.lanes) if self.b.lanes[t][0]["loaded"] and t - 1 > min(self.b.lanes))
        if t - 1 not in self.b.lanes:   # every buffer empty that clock: its frame, as the writer would have left it
            self.b.lanes[t - 1] = [{"left": 0, "command": 0, "credit": 1, "loaded": 0, "streamed_k": 0xFFFF}
                                   for _ in self.b.lanes[t]]
        self.b.lanes[t - 1][0].update(left=5, credit=0)
        self.fails("A6")

    def test_a_credit_that_disagrees_with_left_fails_A6(self):
        t = next(t for t in sorted(self.b.lanes) if self.b.lanes[t][0]["left"] > 1)
        self.b.lanes[t][0]["credit"] = 1
        self.fails("A6")

    # A7: the rows' transactions.
    def test_a_row_not_back_by_its_write_fails_A7(self):
        w = next(w for w in self.b.rows if w["side"] == "A")
        w["returned"] = w["written"] + 1
        self.fails("A7")

    def test_a_row_written_off_its_read_delay_fails_A7(self):
        w = next(w for w in self.b.rows if w["side"] == "A")
        w["issued"] -= 1
        w["returned"] = min(w["returned"], w["issued"] + 1)
        self.fails("A7", also=("A25",))   # its return, moved, is before its L2 read left the pipeline

    def test_a_copy_that_read_fails_A7(self):
        w = next((w for w in self.b.rows if w["flags"] & ac.R_COPY), None)
        if w is None:
            self.skipTest("the fixture has no repeated init row")
        w["returned"] = w["issued"] + 1
        self.fails("A7")

    # A8: the stream.
    def test_a_stream_that_starts_late_fails_A8(self):
        w = next(w for w in self.b.rows if w["side"] == "B")
        w["first_out"] += 1
        self.fails("A8")

    def test_an_element_that_never_entered_its_edge_fails_A8(self):
        w = next(w for w in self.b.rows if w["side"] == "A" and w["lane"] > 0)
        t = w["written"] + 2
        self.b.edges = [e for e in self.b.edges if not (e["edge"] == ac.WEST and e["clock"] == t and e["index"] == w["lane"]
                                                        and e["command"] == w["command"])]
        self.fails("A8", also=("A1",))

    # A9: an init row's words.
    def test_an_init_row_that_trickles_out_fails_A9(self):
        w = next(w for w in self.b.rows if w["side"] == "I")
        w["last_out"] = w["written"] + 3
        self.fails("A9")

    def test_an_init_word_on_the_wrong_column_fails_A9(self):
        w = next(w for w in self.b.rows if w["side"] == "I" and w["elements"] > 1)
        e = next(e for e in self.b.edges if e["edge"] == ac.SOUTH_IN and e["clock"] == w["written"] + 1
                 and e["command"] == w["command"] and e["k_or_row"] == w["lane"] and e["index"] == 0)
        e["k_or_row"] = (w["lane"] + 1) % self.b.node["R"] if self.b.node["R"] > 1 else w["lane"]
        self.fails("A9", also=("A3",))

    # The findings of the local review: each new check fails on the record it guards against.
    def test_an_A_dropped_in_the_last_column_fails_A1(self):
        C = self.b.node["C"]
        t, e = self.b.entries(ac.LOC_A, lambda t, e: e["col"] == C - 1 and t - 1 in self.b.pes)[0]
        self.b.pes[t].remove(e)
        self.fails("A1")

    def test_a_B_dropped_in_the_last_row_fails_A2(self):
        R = self.b.node["R"]
        t, e = self.b.entries(ac.LOC_B, lambda t, e: e["row"] == R - 1)[0]
        self.b.pes[t].remove(e)
        self.fails("A2", also=("A5",))

    def test_a_lane_frame_missing_mid_stream_fails_A6(self):
        t = next(t for t in sorted(self.b.lanes) if self.b.lanes[t][0]["left"] > 2 and t + 1 in self.b.lanes
                 and t + 2 in self.b.lanes and not self.b.lanes[t + 1][0]["loaded"])
        del self.b.lanes[t + 1]
        self.fails("A6")

    def test_a_lane_that_names_the_wrong_element_fails_A6(self):
        t = next(t for t in sorted(self.b.lanes) if not self.b.lanes[t][0]["loaded"]
                 and self.b.lanes[t][0]["streamed_k"] not in (0xFFFF, 0))
        self.b.lanes[t][0]["streamed_k"] -= 1
        self.fails("A6")

    def test_a_row_never_written_fails_A7(self):
        w = next(w for w in self.b.rows if w["side"] == "A")
        w["written"] = w["first_out"] = w["last_out"] = ac.NEVER
        self.fails("A7")

    def test_a_row_that_never_streamed_fails_A8(self):
        w = next(w for w in self.b.rows if w["side"] == "B")
        w["last_out"] = ac.NEVER
        self.fails("A8")

    # A18 (version 5): the stream buffers as deep as the array's sides, and no row deeper than its side's.
    def test_stream_buffers_off_the_arrays_sides_fail_A18(self):
        self.assertGreaterEqual(self.b.manifest["version"], 5)
        self.b.manifest["nodes"][0]["b_lane_depth"] = self.b.node["C"] + 1
        self.fails("A18")

    def test_a_row_deeper_than_its_stream_buffer_fails_A18(self):
        w = next(w for w in self.b.rows if w["side"] == "A")
        w["elements"] = self.b.node["R"] + 1   # what the lanes held before version 5: every tile's elements in one row
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 1, err or rep)
        a18 = [v["message"] for v in rep["violations"] if v["invariant"] == "A18"]
        self.assertTrue(any("deeper than its stream buffer" in m for m in a18), rep["violations"][:5])

    # A19 (#917): every element into the west or north edge at tau.x of its boundary point plus its command's offset.
    def test_the_fixture_names_its_map(self):
        self.assertEqual(self.b.manifest["nodes"][0]["schedule"], {"tau": [1, 1, 1], "u": [0, 0, 1]})

    def test_a_lane_moved_by_one_clock_fails_A19_naming_the_lane_and_its_clock(self):
        # Command c's A lane 2: every element it sent into the west edge, a clock late.
        c = next(e["command"] for e in self.b.edges if e["edge"] == ac.WEST and e["index"] == 2)
        moved = [e for e in self.b.edges if e["edge"] == ac.WEST and e["index"] == 2 and e["command"] == c]
        for e in moved:
            e["clock"] += 1
        self.b.edges.sort(key=lambda e: e["clock"])
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 1, err or rep)
        a19 = [v["message"] for v in rep["violations"] if v["invariant"] == "A19"]
        self.assertTrue(a19, rep["violations"][:5])
        e = min(moved, key=lambda e: e["k_or_row"])
        want = (f"command {c}: A lane 2's element {e['k_or_row']} entered the west edge at clock {e['clock']}, "
                f"not {e['clock'] - 1}")
        self.assertTrue(any(m.startswith(want) for m in a19), (want, a19[:3]))
        self.assertTrue(all("A lane 2's" in m for m in a19), a19[:3])   # the moved lane alone, never the others
        got = {v["invariant"] for v in rep["violations"]}
        self.assertLessEqual(got, {"A19", "A0", "A1", "A8", "A10", "A11"}, rep["violations"][:5])

    def test_a_map_the_record_did_not_run_fails_A19(self):
        self.b.manifest["nodes"][0]["schedule"]["tau"] = [2, 1, 1]   # A's lanes 2 clocks apart: the run's are 1
        self.fails("A19")

    def test_a_map_that_does_not_hold_C_fails_A19(self):
        self.b.manifest["nodes"][0]["schedule"]["u"] = [1, 0, 0]
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 1, err or rep)
        self.assertTrue(any("does not hold C" in v["message"] for v in rep["violations"] if v["invariant"] == "A19"))

    def test_a_record_without_the_map_is_not_checked_for_A19_never_passed(self):
        self.b.manifest["nodes"][0].pop("schedule")   # a record written before #917
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, err or rep)
        self.assertNotIn("A19", rep["checked"])
        self.assertEqual(len(rep["not_checked"]), 1)
        self.assertTrue(rep["not_checked"][0].startswith("A19: the record carries no schedule map"), rep["not_checked"])
        p = subprocess.run([sys.executable, str(CHECK), str(self.b.dir)], capture_output=True, text=True)
        self.assertIn("not checked: A19: the record carries no schedule map", p.stdout)

    def test_a_map_that_is_not_three_integers_exits_2(self):
        for bad in ({"tau": [1, 1], "u": [0, 0, 1]}, {"tau": [1, 1, "1"], "u": [0, 0, 1]}, {"u": [0, 0, 1]}, [1, 1, 1]):
            self.b.manifest["nodes"][0]["schedule"] = bad
            code, _, err = run(self.b.save())
            self.assertEqual(code, 2, (bad, err))

    def test_a_depth_that_is_not_an_integer_exits_2(self):
        self.b.manifest["nodes"][0]["a_lane_depth"] = "16"
        code, _, err = run(self.b.save())
        self.assertEqual(code, 2, err)

    def test_a_clock_that_is_not_an_integer_exits_2(self):
        for where, v in (("from", "0"), ("from", True), ("end", -1), ("end", 1.5)):
            with self.subTest(where=where, v=v):
                m = json.loads(json.dumps(self.b.manifest))
                (m["window"] if where == "from" else m)[where] = v
                (self.b.dir / "manifest.json").write_text(json.dumps(m))
                code, _, err = run(self.b.dir)
                self.assertEqual(code, 2, err)
                self.assertIn("not a clock", err)

    # CodeRabbit on #843: each check below fails on the checker before it.
    def test_an_A_lost_before_its_first_PE_fails_A1(self):
        e = next(e for e in self.b.edges if e["edge"] == ac.WEST)
        for t in self.b.pes:   # every register of that element, along its row
            self.b.pes[t] = [x for x in self.b.pes[t] if not (x["loc"] == ac.LOC_A and x["row"] == e["index"]
                                                            and (x["command"], x["k"]) == (e["command"], e["k_or_row"]))]
        self.fails("A1")

    def test_an_init_that_never_entered_a_PE_fails_A3(self):
        e = next(e for e in self.b.edges if e["edge"] == ac.SOUTH_IN)
        for t in self.b.pes:
            self.b.pes[t] = [x for x in self.b.pes[t] if not (x["loc"] == ac.LOC_INIT and x["col"] == e["index"]
                                                            and (x["command"], x["origin"]) == (e["command"], e["k_or_row"]))]
        self.fails("A3", also=("A10",))   # the C-in it would have latched comes from nowhere (#857)

    def test_a_result_that_never_left_fails_A3(self):
        e = next(e for e in self.b.edges if e["edge"] == ac.NORTH_OUT)
        self.b.edges.remove(e)
        self.fails("A3")

    def test_a_result_dropped_on_its_way_north_fails_A3(self):
        t, e = self.b.entries(ac.LOC_NORTH, lambda t, e: e["row"] > 0 and e["origin"] > e["row"] + 1)[0]
        self.b.pes[t].remove(e)
        self.fails("A3")

    def test_an_empty_lanes_stream_fails_A6(self):
        self.b.lanes = {}
        self.fails("A6")

    def test_a_seamless_write_that_streams_nothing_fails_A6(self):
        # Lane 0's write at t made seamless: one element was still to stream the clock before, so the write clock
        # streams the old row's last element; this one names none.
        # The second write of lane 0 (the first's row length is known); the clock before it has no frame (every
        # buffer empty), so make one, as the writer would have, holding that one element.
        t = [t for t in sorted(self.b.lanes) if self.b.lanes[t][0]["loaded"]][1]
        if t - 1 not in self.b.lanes:
            self.b.lanes[t - 1] = [{"left": 0, "command": 0, "credit": 1, "loaded": 0, "streamed_k": 0xFFFF}
                                   for _ in self.b.lanes[t]]
        self.b.lanes[t - 1][0].update(left=1, credit=1)
        self.b.lanes[t][0]["streamed_k"] = 0xFFFF
        self.fails("A6")

    def test_a_seamless_write_after_a_row_written_before_the_window_fails_A6(self):
        # #844: the window opens the clock before lane 0's second write, so the old row's length is not recorded; that
        # clock holds its last element, and the write streams none. The cut record alone is clean.
        w1 = [t for t in sorted(self.b.lanes) if self.b.lanes[t][0]["loaded"]][1]
        f = w1 - 1
        self.b.manifest["window"]["from"] = f
        self.b.pes = {t: es for t, es in self.b.pes.items() if t >= f}
        self.b.lanes = {t: ls for t, ls in self.b.lanes.items() if t >= f}
        self.b.edges = [e for e in self.b.edges if e["clock"] >= f]
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, rep["violations"][:5] if rep else err)
        self.empty_lanes(f)[0].update(left=1, credit=1, command=self.b.lanes[w1][0]["command"])
        self.b.lanes[w1][0]["streamed_k"] = 0xFFFF
        self.fails("A6")

    def test_a_write_past_the_window_still_meets_its_deadline_or_fails_A7(self):
        self.b.manifest["window"]["to"] = max(self.b.pes) + 1
        w = next(w for w in self.b.rows if w["side"] == "A")
        w["written"] = self.b.manifest["end"] + 10
        self.fails("A7", also=("A6", "A8", "A26"))   # A26: its stream, left where it was, beside the lane's later rows

    def test_a_first_element_reported_past_the_record_fails_A8(self):
        w = next(w for w in self.b.rows if w["side"] == "B")
        w["first_out"] = self.b.manifest["end"] + 5
        self.fails("A8")

    def test_a_record_cut_at_the_first_unexecuted_clock_passes(self):
        # A run stopped by its limit: `end` is the first clock it did not execute, so an element streamed in the
        # last executed clock enters its edge at no clock the record must hold.
        w = next(w for w in self.b.rows if w["side"] == "A" and w["elements"] > 2 and w["written"] > min(self.b.pes) + 40)
        end = w["written"] + 2   # its element 0 would enter the west edge in this clock
        self.b.pes = {t: es for t, es in self.b.pes.items() if t <= end}
        self.b.lanes = {t: ls for t, ls in self.b.lanes.items() if t <= end}
        self.b.edges = [e for e in self.b.edges if e["clock"] < end]
        self.b.manifest["end"] = end
        for r in self.b.rows:   # what the run had not done by its end
            for k in ("issued", "returned", "written", "first_out", "last_out"):
                if r[k] != ac.NEVER and r[k] >= end:
                    r[k] = ac.NEVER
        self.b.fires = [f for f in self.b.fires if f["fired"] < end]   # nor fired
        self.b.l2_until(end - 1)   # nor served in the L2
        self.b.manifest["failure"] = "the run stopped at its limit"
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, rep["violations"][:5] if rep else err)

    def test_the_window_end_is_checked_when_truncation_comes_later(self):
        t = sorted(self.b.lanes)[len(self.b.lanes) // 2]
        self.b.manifest["window"]["to"] = t + 1
        self.b.manifest["truncated_at"] = t + 20
        self.b.stop_at(t + 20)
        self.b.pes = {c: es for c, es in self.b.pes.items() if c <= t}
        self.b.lanes = {c: ls for c, ls in self.b.lanes.items() if c <= t}
        self.b.edges = [e for e in self.b.edges if e["clock"] <= t]
        l = self.b.lanes[t][0]
        l["credit"] = 0 if l["left"] <= 1 else 1   # the window's last clock, wrong
        self.fails("A6")

    def test_the_fail_line_counts_every_violation(self):
        for w in self.b.rows:
            if w["side"] in "AB":
                w["issued"] -= 1   # every row written a clock late: one A7 each, more than the 20 shown
        p = self.b.save()
        out = subprocess.run([sys.executable, str(CHECK), str(p)], capture_output=True, text=True).stdout
        code, rep, _ = run(p)
        self.assertGreater(rep["total"], 21)
        self.assertEqual(rep["total"], len(rep["violations"]))   # --verbose keeps them all
        self.assertIn(f"FAIL: {rep['total']} violation(s) (", out)

    def test_the_summary_slack_counts_init_rows(self):
        w = next(w for w in self.b.rows if w["side"] == "I" and not w["flags"] & ac.R_COPY)
        w["returned"] = w["written"]   # back in its write clock: no slack
        code, rep, err = run(self.b.save(), "--summary")
        self.assertEqual(code, 0, rep["violations"][:5] if rep else err)
        self.assertEqual(rep["summary"][0]["narrowest_slack"], 0)

    def test_a_manifest_that_is_not_the_records_exits_2(self):
        for name, edit in (("version true", lambda m: m.update(version=True)),
                           ("version 1.0", lambda m: m.update(version=1.0)),
                           ("rows past a float", lambda m: m["nodes"][0].update(rows=1e309)),
                           ("cols a string", lambda m: m["nodes"][0].update(cols="64")),
                           ("a Windows path", lambda m: m["nodes"][0]["streams"].update(rows="..\\x.rows")),
                           ("a drive", lambda m: m["nodes"][0]["streams"].update(rows="C:x.rows")),
                           ("a NUL", lambda m: m["nodes"][0]["streams"].update(rows="node0\0.rows")),
                           ("a command id not an integer", lambda m: m["nodes"][0]["commands"][0].update(id=[])),
                           ("a width not an integer", lambda m: m["nodes"][0]["commands"][0].update(b_lanes="4")),
                           ("a step not an integer", lambda m: m["nodes"][0]["commands"][0].update(step="3")),
                           ("a step below 0", lambda m: m["nodes"][0]["commands"][0].update(step=-1)),
                           ("a step a bool", lambda m: m["nodes"][0]["commands"][0].update(step=True)),
                           ("commands not a list", lambda m: m["nodes"][0].update(commands={}))):
            with self.subTest(name):
                m = json.loads(json.dumps(self.b.manifest))
                edit(m)
                (self.b.dir / "manifest.json").write_text(json.dumps(m))
                code, _, err = run(self.b.dir)
                self.assertEqual(code, 2, err)
                self.assertIn("cannot read", err)
                self.assertNotIn("Traceback", err)

    def test_a_fixture_that_does_not_read_leaves_no_copy(self):
        empty, parent = Path(tempfile.mkdtemp(prefix="aflow-empty-")), Path(tempfile.mkdtemp(prefix="aflow-parent-"))
        try:   # its own parent: no other test's fixture can come or go there
            with self.assertRaises(Exception):
                Bundle(empty, parent)
            self.assertEqual(list(parent.iterdir()), [])
        finally:
            shutil.rmtree(empty, ignore_errors=True)
            shutil.rmtree(parent, ignore_errors=True)

    # CodeRabbit on #843, its second review: each check below fails on the checker before it.
    # A13 and A14: each command's firing (version 3, #879).
    def fire(self, pred):
        """The first fire `pred` admits, past the first command (whose order and interval gates are 0)."""
        return next(f for f in self.b.fires[1:] if pred(f))

    def test_the_fixture_records_a_fire_per_command(self):
        self.assertEqual(len(self.b.fires), len(self.b.manifest["nodes"][0]["commands"]))
        self.assertTrue(all(f["binding"] & 0x1FF for f in self.b.fires), "every fire names what it waited on")

    def test_a_fire_after_all_its_gates_held_fails_A13(self):
        f = self.fire(lambda f: True)
        f["fired"] += 3   # its gates held by its old clock; its rows are read from the old clock's next too
        self.fails("A13", also=("A14",))

    def test_a_gate_that_held_after_the_fire_fails_A13(self):
        f = self.fire(lambda f: f["a"] != ac.NEVER)
        f["a"] = f["fired"] + 2
        self.fails("A13")

    def test_binding_gates_that_did_not_bind_fail_A13(self):
        f = self.fire(lambda f: f["interval"] < f["fired"])
        f["binding"] ^= 1 << ac.GATES.index("interval")   # says the interval bound it; it held earlier
        self.fails("A13")

    def test_a_gate_the_command_does_not_have_fails_A13(self):
        f = self.fire(lambda f: f["halo"] == ac.NEVER)
        f["halo"] = f["fired"] - 1
        self.fails("A13")

    def test_a_missing_gate_fails_A13(self):
        f = self.fire(lambda f: f["a"] != ac.NEVER and f["a"] < f["fired"])
        f["a"] = ac.NEVER
        self.fails("A13")

    def test_an_order_gate_off_the_previous_fire_fails_A13(self):
        f = self.fire(lambda f: f["order"] < f["fired"])
        f["order"] -= 1
        self.fails("A13")

    def test_fires_out_of_command_order_fail_A13(self):
        self.b.fires[1], self.b.fires[2] = self.b.fires[2], self.b.fires[1]
        self.fails("A13")

    # #1001: a command's kind decides its gates, by the Streamer's rule. Only a gemm ending its reduction has the
    # drain gate; a stream has the buffer gate, a free lane.
    def test_a_gemm_ending_its_reduction_recorded_as_a_stream_fails_A13(self):
        f = next(f for f in self.b.fires if f["drain"] != ac.NEVER)
        c = next(c for c in self.b.manifest["nodes"][0]["commands"] if c["id"] == f["command"])
        c["stream"], c["side"], c["lane"] = True, "A", 0   # a stream has no drain gate and a buffer gate: the fire
        # has the drain and no buffer
        # and its rows are now a stream's, held until a pass takes them, which none does (A6, A8; #1001 step 2)
        self.fails("A13", also=("A6", "A8"))

    def test_a_record_from_before_streams_reads_as_gemms(self):
        for c in self.b.manifest["nodes"][0]["commands"]:
            c.pop("stream", None)
            c.pop("pass", None)
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, rep["violations"][:5] if rep else err)

    def test_a_command_of_two_kinds_is_unreadable(self):
        c = self.b.manifest["nodes"][0]["commands"][0]
        c["stream"], c["side"], c["lane"], c["vector"] = True, "A", 0, True
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 2, err)
        self.assertIn("more than one kind of vector, stream and pass", err)

    def test_a_command_read_with_no_fire_fails_A14(self):
        self.b.fires.pop()
        self.fails("A14")

    def test_a_first_read_off_its_fire_fails_A14(self):
        cid = self.b.fires[1]["command"]
        for w in self.b.rows:   # every row of the command read a clock later: its stagger kept, its fire not
            if w["command"] == cid:
                for k in ("issued", "returned", "written", "first_out", "last_out"):
                    if w[k] != ac.NEVER:
                        w[k] += 1
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 1, err)
        self.assertIn("A14", {v["invariant"] for v in rep["violations"]})

    def test_a_fire_with_no_rows_read_fails_A14(self):   # CodeRabbit's local review: a command's rows lost whole
        cid = self.b.fires[1]["command"]
        self.b.rows = [w for w in self.b.rows if w["command"] != cid]
        for i, w in enumerate(self.b.rows):
            w["index"] = i
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 1, err)
        self.assertIn(f"command {cid} fired at clock", " ".join(v["message"] for v in rep["violations"]
                                                               if v["invariant"] == "A14"))

    def test_a_command_lost_from_rows_and_fires_fails_A14(self):   # CodeRabbit's local review: both lost together
        cid = self.b.fires[-1]["command"]
        self.b.fires.pop()
        self.b.rows = [w for w in self.b.rows if w["command"] != cid]
        for i, w in enumerate(self.b.rows):
            w["index"] = i
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 1, err)
        self.assertIn(f"command {cid}'s elements crossed the array's edges, and it has no fire",
                      [v["message"] for v in rep["violations"] if v["invariant"] == "A14"])

    def test_a_fire_after_the_recording_stopped_fails_A13(self):   # CodeRabbit's local review
        cut = self.b.fires[-1]["fired"] - 1
        self.b.manifest["truncated_at"] = cut
        self.b.pes = {t: es for t, es in self.b.pes.items() if t <= cut}
        self.b.lanes = {t: ls for t, ls in self.b.lanes.items() if t <= cut}
        self.b.edges = [e for e in self.b.edges if e["clock"] <= cut]
        fires = self.b.fires
        self.b.stop_at(cut)
        self.b.fires = fires   # but the fires kept past the stop
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 1, err)
        self.assertIn(f"is after the clock the recording stopped, {cut}",
                      " ".join(v["message"] for v in rep["violations"] if v["invariant"] == "A13"))

    def test_a_fire_in_the_clock_a_run_failed_in_passes(self):   # CodeRabbit on #882: its clock is partly executed
        end = self.b.fires[len(self.b.fires) // 2]["fired"]   # a later component throws in the clock this one fired
        self.b.pes = {t: es for t, es in self.b.pes.items() if t <= end}
        self.b.lanes = {t: ls for t, ls in self.b.lanes.items() if t <= end}
        self.b.edges = [e for e in self.b.edges if e["clock"] < end]
        self.b.manifest["end"] = end
        for r in self.b.rows:
            for k in ("issued", "returned", "written", "first_out", "last_out"):
                if r[k] != ac.NEVER and r[k] >= end:
                    r[k] = ac.NEVER
        self.b.fires = [f for f in self.b.fires if f["fired"] <= end]   # the fire in the failing clock kept
        self.b.l2_until(end - 1)
        self.b.manifest["failure"] = "a component threw in clock %d" % end
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, rep["violations"][:5] if rep else err)
        del self.b.manifest["failure"]   # without a failure, `end` is a clock the run never began
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 1, err)
        self.assertIn("at or after the run's end", " ".join(v["message"] for v in rep["violations"]))

    def test_a_fire_at_the_runs_end_fails_A13(self):   # CodeRabbit's local review: a clock the run never executed
        last = self.b.fires[-1]
        self.b.fires.append(dict(last, command=last["command"] + 1, fired=self.b.manifest["end"],
                                 order=last["fired"] + 1))
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 1, err)
        self.assertIn("at or after the run's end", " ".join(v["message"] for v in rep["violations"]))

    def test_a_version_2_record_passes_without_A13_A14(self):
        self.b.version2()
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, rep["violations"][:5] if rep else err)
        self.assertNotIn("A13", rep["checked"])

    # A15 to A17: the receiving buffer (version 4, #891 step 5).
    def test_the_fixture_records_the_receiver(self):
        self.assertTrue(self.b.results and self.b.rwords and self.b.fifos, "the fixture's results pass the receiver")

    def test_a_row_whole_late_fails_A15(self):
        r = next(r for r in self.b.results if r["written"] != ac.NEVER)
        r["whole"] += 1
        self.fails("A15")

    def test_a_row_written_before_it_is_whole_fails_A15(self):
        r = next(r for r in self.b.results if r["written"] != ac.NEVER)
        r["written"] = r["whole"] - 1
        self.fails("A15", also=("A16",))   # its words leave the FIFOs a clock early too

    def test_a_row_missing_a_column_fails_A15(self):
        cmd = next(r["command"] for r in self.b.results if self.b.node["commands"][r["command"]].get("b_lanes", 0) > 1)
        i = next(i for i, w in enumerate(self.b.rwords) if w["command"] == cmd and w["col"] == 1
                 and not w["flags"] & ac.RW_PADDED)
        self.b.rwords[i]["flags"] |= ac.RW_PADDED   # the word counted and dropped: the row lacks its column 1
        self.fails("A15", also=("A0", "A16", "A17"))   # a padded word inside its tile is A0 too (CodeRabbit on #901)

    def test_a_FIFO_off_its_words_fails_A16(self):
        t, occ = next(f for f in self.b.fifos if any(f[1]))
        k = next(i for i, v in enumerate(occ) if v)
        occ[k] += 1
        self.fails("A16")

    def test_a_FIFO_past_its_depth_fails_A16(self):
        most = max(max(occ) for _, occ in self.b.fifos)
        self.b.manifest["nodes"][0]["receiver"]["fifo_depth"] = most - 1
        self.fails("A16")

    def test_a_frame_lost_while_the_FIFOs_hold_words_fails_A16(self):
        i = next(i for i, (t, occ) in enumerate(self.b.fifos) if any(occ) and i > 0)
        del self.b.fifos[i]   # a clock with no frame held nothing: its words would have left, and come back
        self.fails("A16")

    def test_words_out_of_row_order_fail_A17(self):
        ws = [w for w in self.b.rwords if w["col"] == 0 and w["phase"] == 0]
        ws[0]["row"], ws[1]["row"] = ws[1]["row"], ws[0]["row"]
        self.fails("A17", also=("A15", "A16"))

    def test_a_word_off_its_phase_parity_fails_A17(self):
        w = self.b.rwords[len(self.b.rwords) // 2]
        w["phase"] ^= 1   # its bit disagrees with its clock
        self.fails("A17", also=("A0", "A15", "A16"))

    def test_a_row_split_across_the_phases_fails_A15(self):   # CodeRabbit's local review: every word's phase
        r = next(r for r in self.b.results if self.b.node["commands"][r["command"]].get("b_lanes", 0) > 1)
        w = next(w for w in self.b.rwords if (w["command"], w["row"]) == (r["command"], r["row"]) and w["col"] == 1)
        w["phase"] ^= 1
        self.fails("A15", also=("A16", "A17"))

    def test_a_row_written_after_the_runs_end_fails_A0(self):   # CodeRabbit's local review: result clocks bounded
        r = max((r for r in self.b.results if r["written"] != ac.NEVER), key=lambda r: r["written"])
        r["written"] = self.b.manifest["end"] + 10
        self.b.fit = False
        self.fails("A0", also=("A16",))

    def test_a_result_row_of_a_third_phase_fails_A0_and_reads(self):   # CodeRabbit's local review: no IndexError
        r = next(r for r in self.b.results if r["written"] != ac.NEVER)
        r["phase"] = 2
        self.fails("A0", also=("A15", "A16"))

    def test_a_row_past_its_tile_fails_A0(self):   # CodeRabbit's local review: rows bounded by the tile's
        r = next(r for r in self.b.results if r["written"] != ac.NEVER)
        r["row"] = self.b.node["commands"][r["command"]]["a_lanes"]
        self.fails("A0", also=("A15", "A16"))   # dropped, its write no longer takes its words out of the FIFOs

    def test_two_rows_written_in_one_clock_fail_A15(self):   # CodeRabbit on #901: one row a clock goes to the L2
        ws = sorted((r for r in self.b.results if r["written"] != ac.NEVER), key=lambda r: r["written"])
        a, b = ws[0], ws[1]
        b["written"] = a["written"]
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 1, err)
        self.assertIn("one goes a clock", " ".join(v["message"] for v in rep["violations"]))

    def test_a_row_written_past_an_unwritten_one_fails_A15(self):   # CodeRabbit on #901: the rows written are a prefix
        r = next(r for r in self.b.results if r["written"] != ac.NEVER and r["row"] == 0)
        r["written"] = ac.NEVER
        self.fails("A15", also=("A16",))

    def test_a_padded_word_inside_its_tile_fails_A0(self):   # CodeRabbit on #901
        w = next(w for w in self.b.rwords if not w["flags"] & ac.RW_PADDED)
        w["flags"] |= ac.RW_PADDED
        self.fails("A0", also=("A15", "A16", "A17"))

    def test_two_FIFO_frames_of_one_clock_fail_A0(self):   # CodeRabbit's local review
        i = next(i for i, (t, occ) in enumerate(self.b.fifos) if any(occ))
        self.b.fifos.insert(i, (self.b.fifos[i][0], [0] * len(self.b.fifos[i][1])))
        self.fails("A0", also=("A16",))

    def test_a_version_3_record_passes_without_A15_A17(self):
        self.b.version3()
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, rep["violations"][:5] if rep else err)
        self.assertIn("A14", rep["checked"])
        self.assertNotIn("A15", rep["checked"])

    def test_the_summary_reports_the_receiver(self):
        code, rep, err = run(BUNDLE, "--summary")
        self.assertEqual(code, 0, err)
        r = rep["summary"][0]["receiver"]
        self.assertEqual(r["rows"], len(self.b.results))
        self.assertLessEqual(r["fifo_max"], r["fifo_depth"])

    def test_the_summary_attributes_every_wait(self):
        code, rep, err = run(BUNDLE, "--summary")
        self.assertEqual(code, 0, err)
        w = rep["summary"][0]["waits"]
        self.assertEqual(w["commands"], sum(c for c, _ in w["by"].values()))
        self.assertEqual(w["clocks"], sum(t for _, t in w["by"].values()))
        want = sum(max(0, f["fired"] - max(f["order"], f["interval"])) for f in self.b.fires)
        self.assertEqual(w["clocks"], want)
        self.assertGreater(w["clocks"], 0, "the fixture's commands wait on their tiles")

    def test_a_command_that_does_not_say_its_operands_exits_2(self):
        self.b.save()
        self.b.manifest["nodes"][0]["commands"][0].pop("operands")
        (self.b.dir / "manifest.json").write_text(json.dumps(self.b.manifest))
        code, _, err = run(self.b.dir)
        self.assertEqual(code, 2, err)
        self.assertIn("operands", err)

    def test_an_operand_or_result_naming_no_slot_exits_2(self):   # CodeRabbit's local review of #390 step 5a
        slots = self.b.manifest["nodes"][0]["l2"]["slots"]
        for bad in ({"operands": {"a": 1}}, {"operands": {"a": {"slot": "x"}}}, {"result_tile": {"slot": None, "merge": False}},
                    {"operands": {"a": {"slot": slots}}},                  # past the L2's slots (CodeRabbit on #987)
                    {"result_tile": {"slot": 65535, "merge": False}},
                    {"drop": "b"}):                                        # B lanes and no B slot (CodeRabbit on #987)
            with self.subTest(bad=bad):
                self.b.save()
                m = json.loads(json.dumps(self.b.manifest))
                c = m["nodes"][0]["commands"][0]
                if "result_tile" in bad and c.get("result_tile") is None:
                    c["result"] = True
                for k, v in bad.items():
                    if k == "drop":
                        self.assertGreater(c.get("b_lanes", 0), 0)
                        c["operands"].pop(v)
                    else:
                        c[k] = {**(c.get(k) or {}), **v} if k == "operands" else v
                (self.b.dir / "manifest.json").write_text(json.dumps(m))
                code, _, err = run(self.b.dir)
                self.assertEqual(code, 2, err)
                self.assertIn("name an L2 slot", err)

    def cut_window(self, to):
        """The record of a window ending at `to`: frames and edges at or after it dropped (rows stay whole)."""
        self.b.manifest["window"]["to"] = to
        self.b.pes = {t: es for t, es in self.b.pes.items() if t < to}
        self.b.lanes = {t: ls for t, ls in self.b.lanes.items() if t < to}
        self.b.edges = [e for e in self.b.edges if e["clock"] < to]

    def test_a_stream_lost_whole_fails_A0(self):
        p = self.b.save()
        (p / self.b.node["names"]["rows"]).write_bytes(b"")   # whole bytes, and none of the rows the manifest counts
        code, rep, err = run(p)
        self.assertEqual(code, 1, err)
        self.assertIn("A0", {v["invariant"] for v in rep["violations"]})
        self.assertTrue(any("the manifest counts" in v["message"] for v in rep["violations"]))

    def test_a_top_row_result_lost_with_its_accumulator_fails_A3(self):
        t, a = self.b.entries(ac.LOC_A, lambda t, e: e["row"] == 0 and e["flags"] & ac.F_LAST)[0]
        self.b.pes[t] = [x for x in self.b.pes[t] if not (x["loc"] == ac.LOC_ACC and (x["row"], x["col"]) == (0, a["col"]))]
        self.b.edges = [e for e in self.b.edges if not (e["edge"] == ac.NORTH_OUT and e["clock"] == t
                                                        and e["index"] == a["col"] and e["command"] == a["command"])]
        self.fails("A3", also=("A4", "A12"))   # a product with no accumulator entry

    def test_a_row_naming_a_lane_off_the_array_fails_A0(self):
        w = next(w for w in self.b.rows if w["side"] == "B")
        w["lane"] = self.b.node["C"]
        self.fails("A0", also=("A8",))

    def empty_lanes(self, t):
        """Clock t's lane frame, made as the writer would have left it if every buffer was empty that clock."""
        if t not in self.b.lanes:
            n = len(next(iter(self.b.lanes.values())))
            self.b.lanes[t] = [{"left": 0, "command": 0, "credit": 1, "loaded": 0, "streamed_k": 0xFFFF}
                               for _ in range(n)]
        return self.b.lanes[t]

    def test_elements_that_appear_in_an_empty_lane_fail_A6(self):
        # A lane 0, empty at t-1 and t+1 and written at none of them, shows one element at t, streamed at t+1 as
        # the last row's last element would be: no rule but the empty lane's catches it.
        writes = sorted(t for t in self.b.lanes if self.b.lanes[t][0]["loaded"])
        n = self.b.lanes[writes[0]][0]["left"]
        lo = min(self.b.lanes)
        empty = lambda t: t not in self.b.lanes or (self.b.lanes[t][0]["left"] == 0 and not self.b.lanes[t][0]["loaded"])
        t = next(t for t in range(writes[0] + n + 2, writes[1]) if t - 1 > lo and all(empty(u) for u in (t - 1, t, t + 1, t + 2)))
        self.empty_lanes(t)[0].update(left=1, credit=1)
        self.empty_lanes(t + 1)[0].update(streamed_k=n - 1)
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 1, err or rep)
        self.assertTrue(any(v["invariant"] == "A6" and "empty the clock before" in v["message"]
                            for v in rep["violations"]), rep["violations"][:5])

    def test_a_lane_whose_command_changes_mid_row_fails_A6(self):
        t = next(t for t in sorted(self.b.lanes) if not self.b.lanes[t][0]["loaded"] and self.b.lanes[t][0]["left"] > 0
                 and t - 1 in self.b.lanes and self.b.lanes[t - 1][0]["left"] > 1)
        self.b.lanes[t][0]["command"] = (self.b.lanes[t][0]["command"] + 1) % 0xFFFF
        self.fails("A6")

    def test_a_vector_command_wider_than_the_array_reads(self):
        p = self.b.save()
        m = json.loads((p / "manifest.json").read_text())
        m["nodes"][0]["commands"][0]["b_lanes"] = m["nodes"][0]["cols"] + 4   # a vector command counts L2 rows
        (p / "manifest.json").write_text(json.dumps(m))
        code, rep, err = run(p)
        self.assertNotEqual(code, 2, err)

    def test_a_write_whose_frame_holds_another_row_fails_A6(self):
        w = next(w for w in self.b.rows if w["side"] == "A" and w["written"] in self.b.lanes)
        self.b.lanes[w["written"]][w["lane"]]["command"] = (w["command"] + 1) % 0xFFFF
        self.fails("A6")

    def test_an_overdue_write_under_a_later_cut_fails_A7(self):
        w = next(w for w in self.b.rows if w["side"] == "B")
        w["written"] = w["first_out"] = w["last_out"] = ac.NEVER
        self.b.manifest["truncated_at"] = max(self.b.pes)
        self.fails("A7")

    def test_a_write_with_no_return_fails_A7(self):
        w = next(w for w in self.b.rows if w["side"] == "A" and w["written"] > min(self.b.pes) + 40)
        self.cut_window(w["written"] - 2)   # the write falls past the window, its row recorded whole
        w["returned"] = ac.NEVER
        self.fails("A7")

    def test_an_init_row_short_a_word_fails_A9(self):
        w = next(w for w in self.b.rows if w["side"] == "I" and w["elements"] > 1)
        w["elements"] -= 1
        self.fails("A9")

    # The window: a truncated record checks only what it holds.
    def test_a_truncated_record_checks_what_it_holds(self):
        cut = (min(self.b.pes) + max(self.b.pes)) // 2
        self.b.pes = {t: es for t, es in self.b.pes.items() if t <= cut}
        self.b.lanes = {t: ls for t, ls in self.b.lanes.items() if t <= cut}
        self.b.edges = [e for e in self.b.edges if e["clock"] <= cut]
        self.b.stop_at(cut)
        self.b.manifest["truncated_at"] = cut
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, rep["violations"][:5] if rep else err)

    def test_a_record_past_the_window_fails_A0(self):
        self.b.manifest["window"]["to"] = max(self.b.pes) - 10
        self.fails("A0")

    # Version 2: the values (the value view). The fixture is an int8 run: its operands are int8, its sums int32.
    def test_the_fixture_carries_values(self):
        self.assertEqual(self.b.manifest["version"], ac.VERSIONS[-1])
        self.assertEqual(self.b.manifest["nodes"][0]["values"], {"element": "int8", "accumulator": "int32"})
        code, rep, err = run(BUNDLE, "--summary")
        self.assertEqual(rep["checked"], [f"A{i}" for i in range(30)])   # A19: its map (#917); A20-A25: its L2, A26 its L1 ports, A27 its gates (#390); A28-A29 its east receiver (#1001)
        self.assertEqual(rep["not_checked"], [])
        self.assertEqual(rep["summary"][0]["values"], "int8 into int32")
        sums = [e["value"] for _, e in self.b.entries(ac.LOC_ACC)]
        self.assertTrue(any(v not in (0, 1) for v in sums), "the fixture's sums must be worth checking (A12)")

    def test_a_version_1_record_passes_with_its_checks(self):
        self.b.version1()
        code, rep, err = run(self.b.save(), "--summary")
        self.assertEqual(code, 0, rep["violations"][:5] if rep else err)
        self.assertEqual(rep["checked"], [f"A{i}" for i in range(10)])
        self.assertIn("version-1", rep["summary"][0]["values"])

    def test_an_A_whose_value_changes_on_its_path_fails_A10(self):
        t, e = next((t, e) for t, e in self.b.entries(ac.LOC_A, lambda t, e: e["col"] > 0))
        e["value"] ^= 0x01
        self.fails("A10", also=("A12",))   # its product is off too

    def test_an_init_latched_with_another_value_fails_A10(self):
        t, e = self.b.entries(ac.LOC_CIN)[0]
        e["value"] ^= 0x100
        self.fails("A10", also=("A12",))

    def _pending_cin(self):
        """A C-in held pending at clock t and at t - 1: (t, the entry at t, the frame at t - 1's)."""
        key = lambda x: (x["row"], x["col"], x["loc"], x["command"])
        for t, e in self.b.entries(ac.LOC_CIN):
            before = next((x for x in self.b.pes.get(t - 1, []) if key(x) == key(e)), None)
            if before is not None:
                return t, e, before
        self.skipTest("the fixture holds no C-in pending for two clocks")

    def test_a_C_in_with_no_predecessor_fails_A10(self):   # #857: its value came from nowhere
        t, e, before = self._pending_cin()
        self.b.pes[t - 1].remove(before)
        self.fails("A10")

    def test_a_C_in_from_nowhere_with_another_start_fails_A10(self):   # #857, the issue's case: a changed start
        t, e, before = self._pending_cin()
        self.b.pes[t - 1].remove(before)
        key = (e["row"], e["col"], ac.LOC_CIN, e["command"])
        for c in sorted(self.b.pes):   # the C-in from t on holds another word, consistently: only its source is wrong
            if c >= t:
                for x in self.b.pes[c]:
                    if (x["row"], x["col"], x["loc"], x["command"]) == key:
                        x["value"] ^= 0x40
        self.fails("A10", also=("A12",))

    def test_a_result_that_leaves_with_another_value_fails_A10(self):
        e = next(e for e in self.b.edges if e["edge"] == ac.NORTH_OUT)
        e["value"] ^= 0x10
        self.fails("A10")

    def test_a_row_word_that_never_reached_its_edge_fails_A11(self):
        w = next(w for w in self.b.rows if w["side"] == "A")
        self.b.words[w["words_at"] + 3] ^= 0x7F
        self.fails("A11")

    def test_an_init_word_that_never_reached_its_edge_fails_A11(self):
        w = next(w for w in self.b.rows if w["side"] == "I")
        self.b.words[w["words_at"]] ^= 0x7F
        self.fails("A11")

    def test_a_written_row_with_no_words_fails_A11(self):
        next(w for w in self.b.rows if w["side"] == "B")["words_at"] = ac.NEVER
        self.fails("A11")

    def test_words_past_the_stream_fail_A0(self):
        next(w for w in self.b.rows if w["side"] == "B")["words_at"] = len(self.b.words)
        self.fails("A0")

    def test_an_accumulator_off_its_sum_fails_A12(self):
        a = {(t, e["row"], e["col"]) for t, e in self.b.entries(ac.LOC_A, lambda t, e: not e["flags"] & ac.F_LAST)}
        t, e = next((t, e) for t, e in self.b.entries(ac.LOC_ACC) if (t, e["row"], e["col"]) in a)
        e["value"] = (e["value"] + 1) & 0xFFFFFFFF   # this product's sum, and the next one's start
        self.fails("A12")

    def test_a_first_product_that_ignores_its_init_fails_A12(self):
        t, e = next((t, e) for t, e in self.b.entries(ac.LOC_A) if e["flags"] & ac.F_FIRST and e["flags"] & ac.F_INIT)
        cin = next(x for x in self.b.pes[t] if (x["row"], x["col"], x["loc"]) == (e["row"], e["col"], ac.LOC_CIN))
        acc = next(x for x in self.b.pes[t] if (x["row"], x["col"], x["loc"]) == (e["row"], e["col"], ac.LOC_ACC))
        acc["value"] = (acc["value"] - cin["value"]) & 0xFFFFFFFF   # started from zero, not the init
        self.fails("A12", also=("A10",) if cin["value"] == 0 else ())

    def test_a_product_without_its_accumulator_fails_A12(self):   # CodeRabbit on #855: a wrong result passed
        t, a = next((t, a) for t, a in self.b.entries(ac.LOC_A, lambda t, e: e["row"] == 0 and e["flags"] & ac.F_LAST))
        self.b.pes[t] = [x for x in self.b.pes[t] if (x["row"], x["col"], x["loc"]) != (0, a["col"], ac.LOC_ACC)]
        out = next(e for e in self.b.edges if e["edge"] == ac.NORTH_OUT and e["clock"] == t and e["index"] == a["col"])
        out["value"] ^= 1   # and the result that leaves is not the sum
        self.fails("A12")

    def test_an_init_that_arrives_with_its_first_product_is_its_start(self):   # CodeRabbit on #855
        t, a = next((t, a) for t, a in self.b.entries(ac.LOC_A) if a["flags"] & ac.F_FIRST and a["flags"] & ac.F_INIT)
        cin = next(x for x in self.b.pes[t] if (x["row"], x["col"], x["loc"]) == (a["row"], a["col"], ac.LOC_CIN))
        cin["loc"] = ac.LOC_INIT   # it reached its PE this clock: latched and spent within it, never in C-in
        cin["value"] ^= 1          # and is not the start the first sum was made from: the first product is checked
        self.b.pes[t].sort(key=lambda x: (x["row"], x["col"], x["loc"]))
        self.fails("A12", also=("A3", "A10"))   # the moved init breaks its own path

    def test_a_first_product_whose_init_is_nowhere_fails_A12(self):   # CodeRabbit on #855, its second review
        t, a = next((t, a) for t, a in self.b.entries(ac.LOC_A) if a["flags"] & ac.F_FIRST and a["flags"] & ac.F_INIT)
        self.b.pes[t] = [x for x in self.b.pes[t] if (x["row"], x["col"], x["loc"]) != (a["row"], a["col"], ac.LOC_CIN)]
        self.fails("A12")

    def test_number_systems_the_checker_cannot_compute_are_named_not_checked(self):
        self.b.manifest["nodes"][0]["values"] = {"element": "posit8", "accumulator": "posit32"}
        t, e = next((t, e) for t, e in self.b.entries(ac.LOC_ACC))
        e["value"] ^= 0xFF   # not checked: the summary says so
        code, rep, err = run(self.b.save(), "--summary")
        self.assertNotIn("A12", {v["invariant"] for v in rep["violations"]}, rep["violations"][:5])
        self.assertIn("not checked", rep["summary"][0]["values"])

    # Unreadable: exit 2, with no violations to parse.
    def test_an_unreadable_bundle_exits_2(self):
        for name, edit in (("another version", lambda m: m.update(version=9)),
                           ("no fires stream", lambda m: m["nodes"][0]["streams"].pop("fires")),
                           ("no banks stream", lambda m: m["nodes"][0]["streams"].pop("banks")),
                           ("no number systems", lambda m: m["nodes"][0].pop("values")),
                           ("an accumulator unnamed", lambda m: m["nodes"][0]["values"].update(accumulator="")),
                           ("no words stream", lambda m: m["nodes"][0]["streams"].pop("words")),
                           ("another format", lambda m: m.update(format="kpu-mflow")),
                           ("a stream outside the bundle", lambda m: m["nodes"][0]["streams"].update(rows="../x"))):
            with self.subTest(name):
                m = json.loads(json.dumps(self.b.manifest))
                edit(m)
                (self.b.dir / "manifest.json").write_text(json.dumps(m))
                code, rep, err = run(self.b.dir)
                self.assertEqual(code, 2, err)
                self.assertIn("cannot read", err)
        (self.b.dir / "manifest.json").write_text(json.dumps(self.b.manifest))
        self.b.path("pes").unlink()
        code, _, err = run(self.b.dir)
        self.assertEqual(code, 2, err)

    # Version 6 (#390): the L2's bank accesses.
    def test_the_fixture_records_its_banks(self):
        self.assertTrue(self.b.banks)
        self.assertIsNotNone(self.b.node["l2"])
        code, rep, _ = run(self.b.save(), "--summary")
        self.assertEqual(code, 0)
        for inv in ("A20", "A21", "A22", "A23"):
            self.assertIn(inv, rep["checked"])
        k = rep["summary"][0]["banks"]
        self.assertEqual(k["accesses"], len(self.b.banks))
        self.assertEqual(k["reads"] + k["writes"], len(self.b.banks))

    def reads_on(self, bank, client=ac.STREAMER_READ):
        return [a for a in self.b.banks if a["bank"] == bank and a["client"] == client]

    def test_a_bank_past_its_read_ports_fails_A20(self):
        ports = self.b.node["l2"]["read_ports"]
        three = self.reads_on(0)[:ports + 1]
        t = max(a["served"] for a in three)
        for a in three:
            a["served"] = t
        self.b.banks.sort(key=lambda a: a["served"])   # the stream stays in service order (A0)
        self.fails("A20", also=("A25",))   # a Streamer read served later is back before it left the L2

    def test_an_access_off_its_rows_bank_fails_A22(self):
        a = self.b.banks[0]
        a["bank"] = (a["bank"] + 1) % self.b.node["l2"]["banks"]
        self.fails("A22", also=("A21",))   # the bank's sums move with it

    def test_a_read_named_a_writer_fails_A22(self):
        a = next(x for x in self.b.banks if x["kind"] == 0)
        a["client"] = ac.RESULT_WRITE
        self.fails("A22", also=("A21", "A25"))   # one Streamer read fewer to join its row

    def test_a_streamer_read_naming_a_port_fails_A22(self):
        self.reads_on(1)[0]["port"] = 1
        self.fails("A22")

    def test_a_row_past_the_l2_fails_A22(self):
        self.b.banks[0]["row"] = self.b.node["l2"]["rows_per_slot"]
        self.fails("A22", also=("A21",))

    # A grouped L2 (l2.hpp's BANK GROUPS): slot s's row k in bank slot_groups[s] * group + k mod group.
    def group(self, size):
        l2 = self.b.manifest["nodes"][0]["l2"]   # the manifest save() writes
        self.assertFalse(l2["bank_skew"])
        self.assertEqual(l2["rows_per_slot"] % l2["banks"], 0)   # so the interleave puts row k in bank k mod banks
        l2["group"], l2["slot_groups"] = size, [0] * l2["slots"]

    def test_a_grouped_map_reads_each_access_in_its_groups_bank(self):
        # one group of every bank: row k in bank k mod banks, where the fixture's interleave put it. A22 holds; what
        # fails is A30 alone, since every gemm's A and B are then in the one group.
        self.group(self.b.node["l2"]["banks"])
        self.fails("A30")
        code, rep, _ = run(self.b.dir)
        self.assertIn("A30", rep["checked"])
        self.assertIn("A31", rep["checked"])
        self.assertTrue(all("both in bank group 0" in v["message"] for v in rep["violations"]), rep["violations"][:3])

    def test_an_l2_without_groups_is_not_checked_for_A30_A31(self):
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, err)
        self.assertNotIn("A30", rep["checked"])
        self.assertNotIn("A31", rep["checked"])
        self.assertEqual(rep["not_checked"], [])   # an L2 without groups has nothing for them to hold

    def test_a_streamer_read_that_waited_on_a_grouped_l2_fails_A31(self):
        self.group(self.b.node["l2"]["banks"])
        a = self.reads_on(0)[3]
        a["requested"] = a["served"] - 1   # a clock between its request and its service, no stall: A21 holds
        self.fails("A31", also=("A30", "A25"))   # A25 may see it land before its issue

    def test_a_fill_that_waited_on_a_grouped_l2_fails_A31(self):
        self.group(self.b.node["l2"]["banks"])
        a = next(x for x in self.b.banks if x["client"] == ac.MOVER_WRITE)
        a["requested"] = a["served"] - 2
        self.fails("A31", also=("A30",))

    def test_a_partial_read_that_waited_on_a_grouped_l2_is_not_A31(self):
        # Only the operand path is held to no wait: the result path's reads may queue at their group's banks.
        self.group(self.b.node["l2"]["banks"])
        a = next((x for x in self.b.banks if x["client"] in (ac.CLIENTS.index("partial read"), ac.WRITEBACK_READ)), None)
        if a is None:
            self.skipTest("the fixture has no result-path read")
        a["requested"] = a["served"] - 1
        self.fails("A30")

    def test_an_access_off_its_groups_bank_fails_A22(self):
        # groups of 2, every slot in group 0: rows 2 and 3 of each 4 belong in banks 0 and 1, not where they were
        self.assertGreater(self.b.node["l2"]["banks"], 2)
        self.group(2)
        self.fails("A22", also=("A20", "A21", "A30"))   # banks 0 and 1 past their ports; A and B in one group

    def test_a_group_map_that_does_not_say_exits_2(self):
        banks, slots = self.b.node["l2"]["banks"], self.b.node["l2"]["slots"]
        for edit in (lambda l2: l2.update(group=3 if banks % 3 else 5, slot_groups=[0] * slots),   # not dividing
                     lambda l2: l2.update(group=1, slot_groups=[0] * (slots - 1)),               # a slot short
                     lambda l2: l2.update(group=1, slot_groups=[banks] * slots),                 # past the groups
                     lambda l2: l2.update(group=1, slot_groups=[0] * slots, bank_skew=True),     # both maps
                     lambda l2: l2.update(slot_groups=[0] * slots),                              # no group size
                     lambda l2: l2.update(group=1)):                                             # no slots' groups
            with self.subTest(edit=edit):
                m = json.loads(json.dumps(self.b.manifest))
                edit(m["nodes"][0]["l2"])
                (self.b.dir / "manifest.json").write_text(json.dumps(m))
                code, _, err = run(self.b.dir)
                self.assertEqual(code, 2, err)
                self.assertIn("cannot read", err)

    def test_a_stall_the_counters_do_not_have_fails_A21(self):
        a = self.reads_on(0)[5]
        a["requested"] -= 1
        a["stalls"], a["last_stall"] = 1, a["requested"]
        self.fails("A21", also=("A23",))

    def test_a_counter_the_stream_does_not_sum_to_fails_A21(self):
        self.b.manifest["nodes"][0]["bank_stats"][2]["writes"] += 1
        self.fails("A21")

    def test_more_stalls_than_its_wait_fails_A21(self):
        a = self.reads_on(0)[5]
        self.b.stall(a, a["served"] - 1)
        a["requested"] = a["served"] - 1
        a["stalls"] += 1
        self.b.manifest["nodes"][0]["bank_stats"][a["bank"]]["stalls"] += 1
        self.b.manifest["nodes"][0]["bank_stats"][a["bank"]]["waited"][a["client"]] += 1
        self.fails("A21", also=("A23",))

    def test_a_last_stall_outside_its_wait_fails_A21(self):
        a = self.reads_on(0)[5]
        self.b.stall(a, a["served"] - 1)
        a["last_stall"] = a["served"]
        self.fails("A21", also=("A23",))

    def test_more_stalls_than_clocks_to_its_last_fails_A21(self):   # CodeRabbit's local review: one stall a clock
        a = self.reads_on(0)[5]
        self.b.stall(a, a["served"] - 1)
        a["requested"] = a["last_stall"] = a["served"] - 2
        a["stalls"] += 1
        self.b.manifest["nodes"][0]["bank_stats"][a["bank"]]["stalls"] += 1
        self.b.manifest["nodes"][0]["bank_stats"][a["bank"]]["waited"][a["client"]] += 1
        self.fails("A21", also=("A23", "A25"))   # its request, moved, lands before its row's issue

    def test_a_stalled_access_of_no_kind_fails_A22_with_a_report(self):   # CodeRabbit's local review: no crash
        a = self.reads_on(0)[5]
        self.b.stall(a, a["served"] - 1)
        a["kind"] = 2
        self.fails("A22", also=("A21", "A24"))   # an access of no kind holds no state its slot is in

    def test_a_partial_record_holds_no_more_than_the_counters(self):
        # A recording that stopped (truncated_at) may lack accesses: fewer than the counters pass, more fail.
        m = self.b.manifest
        m["truncated_at"] = m["end"] + 1   # after every clock: only A21's comparison changes
        self.b.banks.pop()
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, err or rep["violations"][:3])
        m["nodes"][0]["bank_stats"][0]["reads"] = 0
        self.fails("A21")

    def test_a_wait_in_a_clock_its_bank_had_a_port_fails_A23(self):
        # A Streamer read that says it waited in a clock its bank served nothing: its ports were not taken.
        busy = {(a["bank"], a["served"]) for a in self.b.banks if a["kind"] == 0}
        a = next(x for x in self.reads_on(0) if x["served"] > 0 and (0, x["served"] - 1) not in busy)
        self.b.stall(a, a["served"] - 1)
        self.fails("A23")

    def test_a_streamer_read_behind_another_reader_fails_A23(self):
        # The bank's read ports full in a clock, one of them a Writeback's: a Streamer read cannot have waited then. It
        # needs such a clock, which the contended bundle has (the clean one may not: its BlockMovers read ahead).
        self.b.close()
        self.b = Bundle(CONTENDED)
        ports = self.b.node["l2"]["read_ports"]
        groups = {}
        for x in self.b.banks:
            if x["kind"] == 0:
                groups.setdefault((x["bank"], x["served"]), []).append(x["client"])
        bank, t = next(k for k, c in groups.items() if len(c) == ports and any(w != ac.STREAMER_READ for w in c))
        # one already waiting in that clock, so its request's clock (A25's join) is its own
        a = next((x for x in self.reads_on(bank) if x["requested"] <= t < x["served"]), None)
        if a is None:
            a = next(x for x in self.reads_on(bank) if x["served"] > t)
        joined = a["requested"] <= t   # before stall() moves its request to t
        self.b.stall(a, t)
        self.fails("A23", also=() if joined else ("A25",))

    def test_a_count_off_the_banks_stream_fails_A0(self):
        self.b.save()
        self.b.manifest["nodes"][0]["counts"]["banks"] += 1
        (self.b.dir / "manifest.json").write_text(json.dumps(self.b.manifest))
        code, rep, _ = run(self.b.dir)
        self.assertEqual(code, 1)
        self.assertEqual({v["invariant"] for v in rep["violations"]}, {"A0"})

    def test_accesses_out_of_service_order_fail_A0(self):   # CodeRabbit on #979
        i = next(i for i in range(1, len(self.b.banks)) if self.b.banks[i]["served"] > self.b.banks[i - 1]["served"])
        self.b.banks[i - 1], self.b.banks[i] = self.b.banks[i], self.b.banks[i - 1]
        self.fails("A0")

    def test_ports_past_a_u16_read(self):   # CodeRabbit on #979: the L2's port counts are u32s
        n = self.b.manifest["nodes"][0]
        n["l2"]["read_ports"] = n["l2"]["write_ports"] = 65537
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, err or rep["violations"][:3])

    def test_a_node_without_its_l2_is_not_checked_for_A20_A23(self):
        n = self.b.manifest["nodes"][0]
        n["l2"] = n["bank_stats"] = None
        self.b.banks, self.b.slots = [], []
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, err)
        self.assertNotIn("A20", rep["checked"])
        self.assertTrue(any(w.startswith("A20-A25") for w in rep["not_checked"]))

    def test_accesses_with_no_l2_fail_A0(self):
        n = self.b.manifest["nodes"][0]
        n["l2"] = n["bank_stats"] = None
        self.fails("A0")

    def test_a_version_5_record_passes_without_A20_A23(self):
        self.b.version5()
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, err)
        self.assertNotIn("A20", rep["checked"])

    def test_an_l2_or_bank_stats_that_does_not_say_exits_2(self):
        for edit in (lambda n: n["l2"].pop("banks"), lambda n: n["l2"].update(read_ports=0),
                     lambda n: n["l2"].update(bank_skew=1), lambda n: n["l2"].update(period_ps=float("nan")),
                     lambda n: n["l2"].update(period_ps=10 ** 400),   # CodeRabbit on #979: past a float, not a crash
                     lambda n: n["bank_stats"].pop(), lambda n: n["bank_stats"][0]["waited"].pop(),
                     lambda n: n["bank_stats"][1].update(bank=0), lambda n: n["bank_stats"][0].update(bank=False),
                     lambda n: n["bank_stats"][0].update(bank=0.0), lambda n: n.update(l2=None)):
            with self.subTest(edit=edit):
                m = json.loads(json.dumps(self.b.manifest))
                edit(m["nodes"][0])
                (self.b.dir / "manifest.json").write_text(json.dumps(m))
                code, _, err = run(self.b.dir)
                self.assertEqual(code, 2, err)
                self.assertIn("cannot read", err)

    # Version 7 (#390 step 2): the L2's slot-pool operations.
    def test_the_fixture_records_its_slots(self):
        self.assertTrue(self.b.slots)
        code, rep, _ = run(self.b.save(), "--summary")
        self.assertEqual(code, 0)
        for inv in ("A24", "A25"):
            self.assertIn(inv, rep["checked"])
        self.assertEqual(rep["summary"][0]["slots"]["operations"], len(self.b.slots))
        self.assertEqual(rep["summary"][0]["slots"]["held_at_end"], {})

    def op(self, name, k=0):
        return [o for o in self.b.slots if o["op"] == ac.OPS.index(name)][k]

    def test_an_operation_off_the_protocol_fails_A24(self):
        o = self.op("signal", 3)
        o["to"] = ac.READING   # a signal leaves the slot READY, never READING
        self.fails("A24")

    def test_an_operation_from_the_wrong_state_fails_A24(self):
        o = self.op("release", 2)
        o["from"] = o["to"] = ac.FREE   # a release of a slot already FREE; the op is then no release either
        self.fails("A24")

    def test_an_operation_naming_another_tile_fails_A24(self):
        self.op("take", 4)["ti"] += 1
        self.fails("A24")

    def test_an_access_of_a_slot_not_holding_its_tile_fails_A24(self):
        # Rename one residency's tile in its every operation: the slot's own sequence holds, its accesses do not.
        acq = self.op("acquire", 5)
        i = self.b.slots.index(acq)
        rel = next(o for o in self.b.slots[i:] if o["slot"] == acq["slot"] and o["op"] == ac.OPS.index("release"))
        j = self.b.slots.index(rel)
        for o in self.b.slots[i:j + 1]:
            if o["slot"] == acq["slot"]:
                o["tk"] += 7
        self.fails("A24")

    def test_operations_out_of_order_fail_A0(self):
        i = next(i for i in range(1, len(self.b.slots)) if self.b.slots[i]["clock"] > self.b.slots[i - 1]["clock"]
                 and self.b.slots[i]["slot"] != self.b.slots[i - 1]["slot"])
        self.b.slots[i - 1], self.b.slots[i] = self.b.slots[i], self.b.slots[i - 1]
        self.fails("A0")

    def test_a_slot_count_off_its_stream_fails_A0(self):
        self.b.save()
        self.b.manifest["nodes"][0]["counts"]["slots"] -= 1
        (self.b.dir / "manifest.json").write_text(json.dumps(self.b.manifest))
        code, rep, _ = run(self.b.dir)
        self.assertEqual(code, 1)
        self.assertEqual({v["invariant"] for v in rep["violations"]}, {"A0"})

    def test_a_row_back_before_it_left_the_l2_fails_A25(self):
        self.b.manifest["nodes"][0]["l2"]["read_latency"] = 1000   # every row would leave L2 after its return
        self.fails("A25")

    def test_a_read_landed_before_its_issue_fails_A25(self):
        self.b.manifest["nodes"][0]["l2"]["kpu_phase_ps"] = 10 ** 6   # the KPU's clocks a microsecond later
        self.fails("A25", also=("A27",))   # its gates too, past their slots' next acquires

    def test_a_streamer_read_of_another_row_fails_A25(self):
        w = next(w for w in self.b.rows if not w["flags"] & ac.R_COPY)
        w["l2_row"] += 1
        self.fails("A25")

    def test_a_version_6_record_passes_without_A24_A25(self):
        self.b.version6()
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, err)
        self.assertIn("A23", rep["checked"])
        self.assertNotIn("A24", rep["checked"])

    def test_an_operation_after_the_runs_end_fails_A0(self):   # CodeRabbit's local review of #390 step 2
        o = dict(self.b.slots[-1])
        o["clock"] += 1000   # an L2 clock 4 us past the run's last
        self.b.slots.append(o)
        self.fails("A0", also=("A24",))   # a second release of its slot, too

    def test_the_edges_are_exact_on_a_period_of_no_whole_picoseconds(self):   # CodeRabbit's local review
        # 1000/3 ps: edge 3 is 1000 ps exactly, where the rounded period_ps (333.333...) gives 999.
        self.assertEqual(ac._edge(3, (1000, 3), 0), 1000)
        self.assertEqual(ac._edge(4, (1000, 3), 7), 7 + 1333)
        num, den = self.b.manifest["nodes"][0]["l2"]["period"]   # as the Domain keeps it, unreduced
        self.assertEqual(ac.Fraction(num, den), ac.Fraction(round(self.b.manifest["nodes"][0]["l2"]["period_ps"])))

    def test_a_version_7_record_without_its_phases_or_periods_exits_2(self):
        l2 = lambda m: m["nodes"][0]["l2"]
        for edit in (lambda m: l2(m).pop("phase_ps"), lambda m: l2(m).pop("kpu_phase_ps"),
                     lambda m: l2(m).pop("period"), lambda m: l2(m).update(kpu_period=[1000, 0]),
                     lambda m: l2(m).update(period=4000), lambda m: m["nodes"][0]["streams"].pop("slots")):
            with self.subTest(edit=edit):
                m = json.loads(json.dumps(self.b.manifest))
                edit(m)
                (self.b.dir / "manifest.json").write_text(json.dumps(m))
                code, _, err = run(self.b.dir)
                self.assertEqual(code, 2, err)

    # A26 (#390 step 3): the L1 stream buffers' one-way ports.
    def a_lane(self, lane=3):
        return [w for w in self.b.rows if w["side"] == "A" and w["lane"] == lane and w["written"] != ac.NEVER]

    def test_a_lane_written_twice_in_a_clock_fails_A26(self):
        rs = self.a_lane()
        rs[1]["written"] = rs[0]["written"]
        self.fails("A26", also=("A6", "A7", "A8"))   # its read delay, its stream and its buffer's frames move too

    def test_a_lane_written_while_it_streams_fails_A26(self):
        rs = self.a_lane()
        rs[1]["written"] = rs[0]["last_out"] - 1
        self.fails("A26", also=("A6", "A7", "A8"))

    def test_a_receiver_column_taking_two_words_a_clock_fails_A26(self):
        ws = [w for w in self.b.rwords if w["col"] == 2]
        ws[1]["clock"] = ws[0]["clock"]
        self.b.rwords.sort(key=lambda w: w["clock"])
        self.fails("A26", also=("A16",))   # its FIFO's occupancy too

    def test_two_result_rows_out_in_a_clock_fail_A26(self):
        rs = [r for r in self.b.results if r["written"] != ac.NEVER]
        rs[1]["written"] = rs[0]["written"]
        self.fails("A26", also=("A15", "A16"))

    def test_a_version_4_record_is_not_checked_for_A26(self):
        self.b.version5()
        self.b.manifest["version"] = 4
        for n in self.b.manifest["nodes"]:
            n.pop("a_lane_depth", None)
            n.pop("b_lane_depth", None)
        code, rep, err = run(self.b.save())
        self.assertEqual(code, 0, err or rep["violations"][:5])
        self.assertNotIn("A26", rep["checked"])


class PortsTest(unittest.TestCase):
    """A26's rules on their own (_check_ports), each on the few records it reads."""

    @staticmethod
    def row(i, written, first, last, flags=0, side="A", lane=0, elements=16):
        return {"index": i, "side": side, "lane": lane, "command": i, "written": written, "first_out": first,
                "last_out": last, "flags": flags, "elements": elements}

    def check(self, rows=(), results=(), rwords=()):
        got = []
        ac._check_ports(lambda inv, msg: got.append((inv, msg)), list(rows), list(results), list(rwords))
        return got

    def test_a_lane_written_after_its_vector_left_passes(self):
        self.assertEqual(self.check([self.row(0, 10, 11, 26), self.row(1, 27, 28, 43)]), [])

    def test_a_seamless_write_in_the_clock_the_last_element_leaves_passes(self):
        self.assertEqual(self.check([self.row(0, 10, 11, 26), self.row(1, 26, 27, 42, flags=ac.R_SEAMLESS)]), [])

    def test_a_plain_write_in_that_clock_fails(self):
        got = self.check([self.row(0, 10, 11, 26), self.row(1, 26, 27, 42)])
        self.assertEqual([g[0] for g in got], ["A26"])
        self.assertIn("seamless", got[0][1])

    def test_a_write_while_the_vector_streams_and_an_overlapping_stream_fail(self):
        got = self.check([self.row(0, 10, 11, 26), self.row(1, 20, 21, 36)])
        self.assertEqual([g[0] for g in got], ["A26", "A26"])   # its write, and its stream beside the first one's
        self.assertIn("still streams", got[0][1])
        self.assertIn("one vector at a time", got[1][1])

    def test_two_writes_in_a_clock_fail(self):
        got = self.check([self.row(0, 10, 11, 26), self.row(1, 10, 11, 26)])
        self.assertEqual([g[0] for g in got], ["A26"])
        self.assertIn("one vector a clock", got[0][1])

    def test_lanes_and_sides_are_ports_of_their_own(self):
        self.assertEqual(self.check([self.row(0, 10, 11, 26), self.row(1, 10, 11, 26, lane=1),
                                     self.row(2, 10, 11, 26, side="B")]), [])

    def test_a_vector_still_streaming_at_the_records_end_holds_its_lane(self):   # CodeRabbit's local review
        N = ac.NEVER   # 16 elements from clock 11: the lane holds it through clock 26, though its last is not recorded
        got = self.check([self.row(0, 10, 11, N), self.row(1, 12, 13, N)])
        self.assertEqual([g[0] for g in got], ["A26", "A26"])
        self.assertIn("to 26", got[0][1])
        self.assertEqual(self.check([self.row(0, 10, 11, N), self.row(1, 27, 28, N)]), [])

    def test_a_vector_written_where_the_record_stops_holds_its_lane(self):   # CodeRabbit on #982
        N = ac.NEVER   # written at 10, 16 elements: A8 streams them 11 to 26, though none is recorded
        got = self.check([self.row(0, 10, N, N), self.row(1, 11, N, N)])
        self.assertEqual([g[0] for g in got], ["A26"])
        self.assertIn("to 26", got[0][1])
        self.assertEqual(self.check([self.row(0, 10, N, N), self.row(1, 27, N, N)]), [])
        self.assertEqual(self.check([self.row(0, 10, N, N), self.row(1, 26, N, N, flags=ac.R_SEAMLESS)]), [])

    def test_an_init_row_whose_words_are_past_the_record_is_left_to_A9(self):
        N = ac.NEVER
        self.assertEqual(self.check([self.row(0, 10, N, N, side="I"), self.row(1, 11, 12, 12, side="I")]), [])

    def test_the_receivers_ports(self):
        N = ac.NEVER
        words = [{"clock": 5, "col": 0, "row": 0}, {"clock": 5, "col": 1, "row": 0}, {"clock": 6, "col": 0, "row": 1}]
        self.assertEqual(self.check(rwords=words), [])
        self.assertEqual([g[0] for g in self.check(rwords=words + [{"clock": 5, "col": 0, "row": 2}])], ["A26"])
        rows = [{"written": 9, "command": 0, "row": 0}, {"written": 10, "command": 0, "row": 1}, {"written": N, "command": 0, "row": 2}]
        self.assertEqual(self.check(results=rows), [])
        self.assertEqual([g[0] for g in self.check(results=rows + [{"written": 9, "command": 1, "row": 0}])], ["A26"])


class CausesTest(unittest.TestCase):
    """A27 and the margin rule on their own (_causes): a bubble's bank waits, credited up to its gate's margin
    (#390 step 5). The KPU clock is 1000 ps and the L2's 4000 ps, so an L2 stall clock is 4 KPU clocks."""

    L2 = {"kpu_period": [1000, 1], "period": [4000, 1], "kpu_phase_ps": 0, "phase_ps": 0}
    N = ac.NEVER

    @staticmethod
    def op(clock, slot, op):
        return {"clock": clock, "slot": slot, "op": op}

    @staticmethod
    def access(served, stalls, slot=0, kind=1, client=ac.MOVER_WRITE, port=0):
        return {"served": served, "stalls": stalls, "slot": slot, "kind": kind, "client": client, "port": port}

    def fire(self, command=0, fired=26, binding=1 << 3, **gates):
        f = {g: self.N for g in ac.GATES}
        f.update(order=0, interval=0)
        f.update(gates)
        f.update(fired=fired, command=command, binding=binding)
        return f

    def fill(self):   # slot 0 acquired at L2 clock 1, four mover writes of 1 stall each, signalled at L2 clock 6
        return [self.op(1, 0, 0), self.op(6, 0, 1)], [self.access(t, 1) for t in (2, 3, 4, 5)]

    def causes(self, ops, acc, fires, cmds=None):
        got = []
        cmds = cmds or {0: {"operands": {"b": {"slot": 0}}}, 1: {"operands": {"b": {"slot": 0}}}}
        out = ac._causes(lambda inv, msg: got.append((inv, msg)), ops, acc, fires, cmds, self.L2)
        return got, out

    def test_a_bubble_on_its_tiles_fill_is_credited_its_stalls(self):
        ops, acc = self.fill()
        bad, out = self.causes(ops, acc, [self.fire(b=26)])   # the token 2 KPU clocks after the signal (24000 ps)
        self.assertEqual(bad, [])
        self.assertEqual([(b["gate"], b["accesses"], b["stalls"], b["credited_ps"]) for b in out["bubbles"]],
                         [("b", [0, 1, 2, 3], 4, 16000)])
        self.assertEqual((out["stalls_ps"], out["credited_ps"], out["hidden_ps"]), (16000, 16000, 0))

    def test_its_credit_stops_at_the_gates_margin(self):
        ops, acc = self.fill()
        _, out = self.causes(ops, acc, [self.fire(b=26, interval=20)])   # 6 clocks past the next-latest gate
        self.assertEqual([b["credited_ps"] for b in out["bubbles"]], [6000])
        self.assertEqual(out["hidden_ps"], 10000)

    def test_a_tie_frees_nothing_and_its_stalls_are_hidden(self):
        ops, acc = self.fill()
        _, out = self.causes(ops, acc, [self.fire(b=26, slot=26, binding=1 << 3 | 1 << 6)])
        self.assertEqual(out["bubbles"], [])
        self.assertEqual(out["hidden_ps"], 16000)

    def test_only_the_queue_that_served_last_is_credited(self):
        ops, acc = self.fill()
        acc.insert(1, self.access(3, 5, port=1))   # another BlockMover port, done before the last write
        _, out = self.causes(ops, acc, [self.fire(b=26)])
        self.assertEqual([(b["port"], b["accesses"], b["stalls"]) for b in out["bubbles"]], [(0, [0, 2, 3, 4], 4)])
        self.assertEqual(out["hidden_ps"], 5 * 4000)

    def test_a_fill_is_credited_to_one_bubble(self):
        ops, acc = self.fill()
        _, out = self.causes(ops, acc, [self.fire(b=26), self.fire(command=1, fired=27, b=26, order=0)])
        self.assertEqual([b["command"] for b in out["bubbles"]], [0])

    def test_a_bubble_on_its_result_slot_is_credited_its_writebacks_stalls(self):
        ops = [self.op(1, 1, 0), self.op(2, 1, 1), self.op(5, 1, 4)]   # slot 1: filled, signalled, released at 5
        acc = [self.access(t, 2, slot=1, kind=0, client=ac.WRITEBACK_READ) for t in (3, 4)]
        bad, out = self.causes(ops, acc, [self.fire(fired=22, slot=22, binding=1 << 6)],
                            {0: {"operands": {}, "result_tile": {"slot": 1}}})
        self.assertEqual(bad, [])
        self.assertEqual([(b["gate"], b["client"], b["credited_ps"]) for b in out["bubbles"]],
                         [("slot", "writeback read", 16000)])

    def test_a_gate_not_after_its_slots_signal_fails(self):
        ops, acc = self.fill()
        bad, _ = self.causes(ops, acc, [self.fire(b=24)])   # 24000 ps: the signal's own edge
        self.assertEqual([b[0] for b in bad], ["A27"])
        self.assertIn("no signal of its slot strictly before it", bad[0][1])

    def test_a_result_slot_gate_before_its_release_fails(self):
        ops = [self.op(1, 1, 0), self.op(2, 1, 1)]   # held, never released
        bad, _ = self.causes(ops, [], [self.fire(fired=22, slot=22, binding=1 << 6)],
                          {0: {"operands": {}, "result_tile": {"slot": 1}}})
        self.assertEqual([b[0] for b in bad], ["A27"])
        self.assertIn("not released", bad[0][1])

    def test_a_gate_while_its_slot_refills_fails(self):   # CodeRabbit's local review of step 5a
        # tile X: acquired at 1, signalled at 2, released at 3; tile Y: acquired at 4 (16000 ps), signalled at 10
        ops = [self.op(1, 0, 0), self.op(2, 0, 1), self.op(3, 0, 4), self.op(4, 0, 0), self.op(10, 0, 1)]
        bad, out = self.causes(ops, [self.access(5, 3)], [self.fire(b=26)])   # 26000 ps: Y not yet signalled
        self.assertEqual([b[0] for b in bad], ["A27"])
        self.assertIn("acquire at L2 clock 4", bad[0][1])
        self.assertEqual(out["bubbles"], [])   # X's writes are not credited to Y's wait
        self.assertEqual(self.causes(ops, [], [self.fire(b=42, fired=42)])[0], [])   # after Y's signal (40000 ps)

    def test_a_result_slot_gate_after_its_slot_was_taken_again_fails(self):
        ops = [self.op(1, 1, 0), self.op(2, 1, 1), self.op(3, 1, 4), self.op(4, 1, 0)]   # released, then reacquired
        bad, _ = self.causes(ops, [], [self.fire(fired=22, slot=22, binding=1 << 6)],
                             {0: {"operands": {}, "result_tile": {"slot": 1}}})
        self.assertEqual([b[0] for b in bad], ["A27"])

    def test_a_slot_never_held_needs_no_release(self):   # the run's first result tiles: their slots start free
        bad, _ = self.causes([], [], [self.fire(fired=3, slot=0, binding=0)], {0: {"operands": {}, "result_tile": {"slot": 1}}})
        self.assertEqual(bad, [])


class MessageClockTest(unittest.TestCase):
    """--json's clock and domain (#390 step 4c): the first clock a violation's message names, for the occupancy page's
    invariants panel to open."""

    def test_the_first_clock_a_message_names(self):
        cases = {
            "operation 3 (signal of slot 0 at L2 clock 55): from FREE": (55, "l2"),
            "access 2 (Streamer read of slot 0 row 1, served at L2 clock 9): requested at 12, after it was served": (9, "l2"),
            "Streamer read 2 (...): landed at L2 clock 9, not after its issue at KPU clock 7": (9, "l2"),
            "row 12 (A lane 0 of command 1) read at 159 and written at 190, not 32 clocks after (191)": (159, "kpu"),
            "clock 12: PE(0,1)'s A slot holds two": (12, "kpu"),
            "command 3's fire (clock 40): its a gate": (40, "kpu"),
            "row 3's 4 words at 77 run past the words stream's end": (None, None),   # a word offset, not a clock
            "rows is 7 bytes, not whole 36-byte rows": (None, None),
            "at most 3 a clock": (None, None),
        }
        for msg, want in cases.items():
            self.assertEqual(ac.message_clock(msg), want, msg)

    def test_every_violation_in_the_report_carries_them(self):
        rep = ac.Report()
        rep.bad("A8", 0, "row 4 (B lane 1 of command 0): its first element left at 30, not 29")
        rep.bad("A0", 1, "fires is 3 bytes, not whole 44-byte fires")
        self.assertEqual([(v["clock"], v["domain"]) for v in rep.violations], [(30, "kpu"), (None, None)])
        self.assertEqual([v["node"] for v in rep.violations], [0, 1])


class ArithTest(unittest.TestCase):
    """The checker's MAC (A12) on its own: the int8 into int32 wrap, and fp32 fused with one rounding."""

    def f(self, x):
        return ac._f32_bits(x)

    def test_int8_into_int32(self):
        m = ac.Arith({"element": "int8", "accumulator": "int32"})
        self.assertTrue(m.ok)
        self.assertEqual(m.mac(5, 0xFF, 0x02, False, True), 3)                       # 5 + (-1) * 2
        self.assertEqual(m.mac(5, 0xFF, 0x02, True, True), 7)                        # negated
        self.assertEqual(m.mac(5, 0xFF, 0x02, False, False), 5)                      # padded: no B
        self.assertEqual(m.mac(0x7FFFFFFF, 0x01, 0x01, False, True), 0x80000000)     # wraps
        self.assertEqual(m.mac(0, 0x80, 0x80, False, True), 0x4000)                  # -128 * -128

    def test_fp32_fused_rounds_once(self):
        m = ac.Arith({"element": "fp32", "accumulator": "fp32"})
        f = self.f
        self.assertEqual(m.mac(f(0.25), f(1.5), f(2.0), False, True), f(3.25))
        self.assertEqual(m.mac(f(0.25), f(1.5), f(2.0), True, True), f(-2.75))
        # (1 + 2^-12)^2 - 1: fused keeps the 2^-24 term that a rounded product loses.
        a, c = f(1 + 2 ** -12), f(-1.0)
        self.assertEqual(ac.fma32(a, a, c), f(2 ** -11 + 2 ** -24))
        self.assertEqual(ac.fma32(f(-0.0), f(1.0), f(-0.0)), 0x80000000)   # -0 + -0
        self.assertEqual(ac.fma32(f(1.0), f(1.0), f(-1.0)), 0)              # an exact cancellation is +0
        self.assertEqual(ac.fma32(f(3e38), f(10.0), 0), 0x7F800000)         # past the largest: infinity
        self.assertEqual(ac.fma32(1, f(0.5), 0), 0)                          # half the least subnormal: to even
        self.assertTrue(m.same(0x7FC00000, 0x7FC00001))                      # two NaNs hold the same value

    def test_a_pair_it_cannot_compute(self):
        m = ac.Arith({"element": "posit8", "accumulator": "posit32"})
        self.assertFalse(m.ok)
        self.assertIn("not checked", m.describe())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    BUNDLE = Path(sys.argv.pop(1))
    # The contended bundle, when the next argument is a bundle (a directory with a manifest); else it is unittest's,
    # a test name or an option (CodeRabbit on #1066).
    CONTENDED = (Path(sys.argv.pop(1)) if len(sys.argv) > 1 and (Path(sys.argv[1]) / "manifest.json").is_file()
                 else BUNDLE)
    unittest.main()
