#!/usr/bin/env python3
"""
Self-test for tflow_check.py (#286 step 3): every invariant must FAIL on a bundle that
breaks it, and the clean bundle must pass. A checker that passes everything is not a checker.

Usage: python3 test_tflow_check.py <clean-bundle.tflow>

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
CHECK = HERE / "tflow_check.py"
BUNDLE = None


def run(path):
    p = subprocess.run([sys.executable, str(CHECK), str(path), "--json"],
                       capture_output=True, text=True)
    report = json.loads(p.stdout) if p.returncode in (0, 1) else None
    return p.returncode, report


class Bundle:
    """A writable copy of the clean bundle, with column-level edits."""

    def __init__(self, src):
        self.dir = Path(tempfile.mkdtemp(prefix="tflow-selftest-")) / "b.tflow"
        shutil.copytree(src, self.dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())

    def column(self, table, name):
        t = self.manifest["tables"][table]
        for c in t["columns"]:
            if c["name"] == name:
                return self.dir / t["file"], c["offset"], c["dtype"]
        raise KeyError(name)

    def get(self, table, name, row):
        path, off, dtype = self.column(table, name)
        fmt, size = {"u8": ("<B", 1), "u32": ("<I", 4), "f64": ("<d", 8)}[dtype]
        return struct.unpack_from(fmt, path.read_bytes(), off + row * size)[0]

    def set(self, table, name, row, value):
        path, off, dtype = self.column(table, name)
        fmt, size = {"u8": ("<B", 1), "u32": ("<I", 4), "f64": ("<d", 8)}[dtype]
        b = bytearray(path.read_bytes())
        struct.pack_into(fmt, b, off + row * size, value)
        path.write_bytes(bytes(b))

    def save_manifest(self):
        (self.dir / "manifest.json").write_text(json.dumps(self.manifest))

    def close(self):
        shutil.rmtree(self.dir.parent, ignore_errors=True)


class TflowCheckSelfTest(unittest.TestCase):
    def setUp(self):
        self.b = Bundle(BUNDLE)

    def tearDown(self):
        self.b.close()

    def assertFails(self, invariant):
        code, report = run(self.b.dir)
        self.assertEqual(code, 1, f"expected {invariant} to fail, checker exited {code}")
        found = {v["invariant"] for v in report["violations"]}
        self.assertIn(invariant, found, f"violations were {sorted(found)}")

    def test_clean_bundle_passes(self):
        code, report = run(self.b.dir)
        self.assertEqual(code, 0, report and report["violations"])
        self.assertIn("TF9", report["checked"])

    def test_tf1_capacity(self):
        for s in self.b.manifest["stations"]:
            if s["kind"] == "l3":
                s["capacity"] = 1
        self.b.save_manifest()
        self.assertFails("TF1")

    def test_tf2_outside_the_run(self):
        self.b.set("compute", "t1", 0, float(self.b.manifest["makespan"] + 10))
        self.assertFails("TF2")

    def test_tf3_lane_shared(self):
        rows = self.b.manifest["tables"]["transit"]["rows"]
        # Put the second transit on the first one's mover and lane, at its time.
        for col in ("mover", "lane", "t0", "t1"):
            self.b.set("transit", col, 1, self.b.get("transit", col, 0))
        self.assertGreater(rows, 1)
        self.assertFails("TF3")

    def test_tf4_compute_tile_shared(self):
        for col in ("station", "t0", "t1"):
            self.b.set("compute", col, 1, self.b.get("compute", col, 0))
        self.assertFails("TF4")

    def test_tf5_tile_residencies_overlap(self):
        self.assertGreater(self.b.manifest["tables"]["residency"]["rows"], 1)
        for col in ("tile", "t0", "t1"):
            self.b.set("residency", col, 1, self.b.get("residency", col, 0))
        self.assertFails("TF5")

    def test_tf7_operation_hops_overlap(self):
        self.assertGreater(self.b.manifest["tables"]["transit"]["rows"], 1)
        for col in ("op", "t0", "t1"):
            self.b.set("transit", col, 1, self.b.get("transit", col, 0))
        self.assertFails("TF7")

    def test_tf7_hops_disjoint_but_out_of_order(self):
        # Swap the stations of two consecutive hops of one tile: the times stay disjoint, but the
        # chain no longer connects (and each hop now moves between the wrong kinds).
        tr = self.b.manifest["tables"]["transit"]["rows"]
        chains = {}
        for i in range(tr):
            key = (self.b.get("transit", "op", i), self.b.get("transit", "tile", i))
            chains.setdefault(key, []).append((self.b.get("transit", "t0", i), i))
        hops = next(sorted(h) for h in chains.values() if len(h) >= 3)
        i, j = hops[1][1], hops[2][1]
        for col in ("src", "dst", "hop"):
            a, b = self.b.get("transit", col, i), self.b.get("transit", col, j)
            self.b.set("transit", col, i, b)
            self.b.set("transit", col, j, a)
        self.assertFails("TF7")

    def test_tf7_hop_between_wrong_kinds(self):
        # A BlockMover L3 -> L2 hop relabelled as a streamer L2 -> L1 hop, stations untouched:
        # the chain still connects and the times are unchanged, only the kinds are wrong.
        tr = self.b.manifest["tables"]["transit"]["rows"]
        i = next(i for i in range(tr) if self.b.get("transit", "hop", i) == 1)
        self.b.set("transit", "hop", i, 2)
        self.assertFails("TF7")

    def test_tf9_arrival_must_land_in_l3(self):
        # A tile held once and filled only by DMA, whose DMA now lands in L2: it never reached
        # its L3 slot, so the slot is unfilled.
        res = self.b.manifest["tables"]["residency"]["rows"]
        tiles = [self.b.get("residency", "tile", i) for i in range(res)]
        t = self.b.manifest["tables"]["op_tiles"]
        nnz = self.b.get("op_tiles", "offset", t["rows"])
        written = {self.b.get("op_tiles", "tile", j) for j in range(nnz)
                   if self.b.get("op_tiles", "written", j)}
        tr = self.b.manifest["tables"]["transit"]["rows"]
        l2 = next(k for k, x in enumerate(self.b.manifest["stations"]) if x["kind"] == "l2")
        for i in range(res):
            tile = tiles[i]
            if tiles.count(tile) != 1 or tile in written or self.b.get("residency", "flags", i) & 1:
                continue
            dma = [j for j in range(tr) if self.b.get("transit", "tile", j) == tile
                   and self.b.get("transit", "hop", j) in (0, 7)]
            if dma:
                for j in dma:
                    self.b.set("transit", "dst", j, l2)
                self.assertFails("TF9")
                return
        self.fail("no tile filled only by DMA in this bundle")

    def test_tf8_base_bins_shifted(self):
        # Occupancy moved between two sibling base bins: every merge and the total still hold.
        lod = json.loads((self.b.dir / "lod.json").read_text())
        base = lod["levels"][0]
        self.assertGreaterEqual(base["bins"], 2)
        path = self.b.dir / lod["file"]
        b = bytearray(path.read_bytes())
        row = next(i for i, x in enumerate(lod["rows"]) if x["kind"] == "l3")
        at0, at1 = base["occ"] + 8 * (row * base["bins"]), base["occ"] + 8 * (row * base["bins"] + 1)
        v0, v1 = struct.unpack_from("<d", b, at0)[0], struct.unpack_from("<d", b, at1)[0]
        self.assertGreater(v0 + v1, 0)
        struct.pack_into("<d", b, at0, v0 + v1)
        struct.pack_into("<d", b, at1, 0.0)
        path.write_bytes(bytes(b))
        self.assertFails("TF8")

    def test_tf8_top_wider_than_one_bin(self):
        lod = json.loads((self.b.dir / "lod.json").read_text())
        lod["levels"].pop()
        (self.b.dir / "lod.json").write_text(json.dumps(lod))
        self.assertFails("TF8")

    def test_tf6_released_while_used(self):
        # End every residency at its start: every user now runs without a slot.
        rows = self.b.manifest["tables"]["residency"]["rows"]
        for i in range(rows):
            self.b.set("residency", "t1", i, self.b.get("residency", "t0", i))
        self.assertFails("TF6")

    def test_tf9_unfilled_slot(self):
        # Clear every "written" flag and drop every inbound DMA: no residency is filled.
        t = self.b.manifest["tables"]["op_tiles"]
        nnz = self.b.get("op_tiles", "offset", t["rows"])
        for j in range(nnz):
            self.b.set("op_tiles", "written", j, 0)
        for i in range(self.b.manifest["tables"]["transit"]["rows"]):
            if self.b.get("transit", "hop", i) == 0:
                self.b.set("transit", "hop", i, 1)
        self.assertFails("TF9")

    def test_tf9_arrival_at_the_residency_end(self):
        # A tile held once, filled only by DMA, with every arrival moved to the cycle its slot
        # is released: [t0, t1) is half-open, so the slot was never filled.
        res = self.b.manifest["tables"]["residency"]["rows"]
        tiles = [self.b.get("residency", "tile", i) for i in range(res)]
        pick = next(i for i in range(res)
                    if tiles.count(tiles[i]) == 1 and not (self.b.get("residency", "flags", i) & 1)
                    and self.b.get("residency", "t1", i) > self.b.get("residency", "t0", i))
        tile, end = tiles[pick], self.b.get("residency", "t1", pick)
        t = self.b.manifest["tables"]["op_tiles"]
        for j in range(self.b.get("op_tiles", "offset", t["rows"])):
            if self.b.get("op_tiles", "tile", j) == tile:
                self.b.set("op_tiles", "written", j, 0)
        moved = 0
        for i in range(self.b.manifest["tables"]["transit"]["rows"]):
            if self.b.get("transit", "tile", i) == tile and self.b.get("transit", "hop", i) in (0, 7):
                self.b.set("transit", "t1", i, max(self.b.get("transit", "t1", i), end))
                self.b.set("transit", "t0", i, end)
                moved += 1
        self.assertGreater(moved, 0)
        self.assertFails("TF9")

    def test_tf8_pyramid_tampered(self):
        lod = json.loads((self.b.dir / "lod.json").read_text())
        top = lod["levels"][-1]
        path = self.b.dir / lod["file"]
        b = bytearray(path.read_bytes())
        v = struct.unpack_from("<d", b, top["occ"])[0]
        struct.pack_into("<d", b, top["occ"], v + 1.0)
        path.write_bytes(bytes(b))
        self.assertFails("TF8")

    def _bump_every_level(self, metric, all_bins):
        # +1 on row 0 at every level, so each parent is still the merge of its children and
        # only the comparison with the raw events can notice.
        lod = json.loads((self.b.dir / "lod.json").read_text())
        path = self.b.dir / lod["file"]
        b = bytearray(path.read_bytes())
        for lvl in lod["levels"]:
            for bin_ in range(lvl["bins"] if all_bins else 1):
                at = lvl[metric] + 4 * bin_
                struct.pack_into("<I", b, at, struct.unpack_from("<I", b, at)[0] + 1)
        path.write_bytes(bytes(b))

    def test_tf8_peak_consistent_but_wrong(self):
        self._bump_every_level("peak", all_bins=True)
        self.assertFails("TF8")

    def test_tf8_starts_consistent_but_wrong(self):
        self._bump_every_level("starts", all_bins=False)
        self.assertFails("TF8")

    def test_tf8_row_relabelled(self):
        # The L3 row relabelled as dram AND its metrics zeroed at every level, so the pyramid
        # is self-consistent and agrees with "a dram row has no events". Only checking the rows
        # against the record's stations can see that the L3's occupancy has vanished.
        path = self.b.dir / "lod.json"
        lod = json.loads(path.read_text())
        row = next(i for i, x in enumerate(lod["rows"]) if x["kind"] == "l3")
        lod["rows"][row]["kind"] = "dram"
        path.write_text(json.dumps(lod))
        bin_path = self.b.dir / lod["file"]
        b = bytearray(bin_path.read_bytes())
        for lvl in lod["levels"]:
            for k in range(lvl["bins"]):
                at = row * lvl["bins"] + k
                struct.pack_into("<d", b, lvl["occ"] + 8 * at, 0.0)
                struct.pack_into("<I", b, lvl["peak"] + 4 * at, 0)
                struct.pack_into("<I", b, lvl["starts"] + 4 * at, 0)
        bin_path.write_bytes(bytes(b))
        self.assertFails("TF8")

    def test_tf8_row_dropped(self):
        path = self.b.dir / "lod.json"
        lod = json.loads(path.read_text())
        lod["rows"].pop()
        path.write_text(json.dumps(lod))
        self.assertFails("TF8")

    def test_malformed_pyramid_is_exit_2(self):
        for edit in (lambda m: m.pop("rows"), lambda m: m["levels"][0].update(bins=0),
                     lambda m: m["levels"][0].update(bins="many"),
                     lambda m: m["levels"][0].update(bins=True),
                     lambda m: m["levels"][0].update(occ=-8),
                     lambda m: m["levels"][0].update(peak=1.5),
                     lambda m: m["rows"][0].pop("name"),
                     lambda m: m["rows"][0].pop("kind"),
                     lambda m: m["rows"][0].update(name=7),
                     lambda m: m.update(rows={}),
                     lambda m: m.update(levels=[])):
            lod = json.loads((self.b.dir / "lod.json").read_text())
            edit(lod)
            (self.b.dir / "lod.json").write_text(json.dumps(lod))
            code, _ = run(self.b.dir)
            self.assertEqual(code, 2)
            shutil.copy(Path(BUNDLE) / "lod.json", self.b.dir / "lod.json")

    def test_malformed_manifest_rows_are_exit_2(self):
        for edit in (lambda m: m["stations"][0].pop("kind"),
                     lambda m: m["movers"][0].pop("name")):
            self.b.manifest = json.loads((Path(BUNDLE) / "manifest.json").read_text())
            edit(self.b.manifest)
            self.b.save_manifest()
            code, _ = run(self.b.dir)
            self.assertEqual(code, 2)

    def test_wrong_dtype_or_version_is_exit_2(self):
        for edit in (lambda m: next(c for c in m["tables"]["transit"]["columns"]
                                    if c["name"] == "src").update(dtype="f64"),
                     lambda m: m.update(version=1),
                     lambda m: m.update(version=2),
                     lambda m: m.update(version=4)):
            self.b.manifest = json.loads((Path(BUNDLE) / "manifest.json").read_text())
            edit(self.b.manifest)
            self.b.save_manifest()
            code, _ = run(self.b.dir)
            self.assertEqual(code, 2)

    def test_unreadable_is_exit_2(self):
        (self.b.dir / "manifest.json").unlink()
        code, _ = run(self.b.dir)
        self.assertEqual(code, 2)


class TflowCheckV7SelfTest(unittest.TestCase):
    """Version 7 (a csp 2 program's record, its stations per node; the one-format migration's M3b): every per-station
    rule must FAIL on a bundle that breaks it. Run on a version-7 bundle, by its class name."""

    def setUp(self):
        self.b = Bundle(BUNDLE)
        self.addCleanup(self.b.close)   # runs when setUp skips, as tearDown would not (local review of M3b-2)
        if self.b.manifest.get("version") != 7:
            self.skipTest("a version-7 bundle's rules")

    assertFails = TflowCheckSelfTest.assertFails

    def l3_stations(self):
        return [i for i, s in enumerate(self.b.manifest["stations"]) if s["kind"] == "l3"]

    def test_clean_bundle_passes(self):
        code, report = run(self.b.dir)
        self.assertEqual(code, 0, report and report["violations"])
        for inv in ("TF5", "TF6", "TF12", "TF13", "TF14"):
            self.assertIn(inv, report["checked"])

    def test_tf5_one_station_holds_a_tile_once(self):
        self.assertGreater(self.b.manifest["tables"]["residency"]["rows"], 1)
        for col in ("tile", "station", "l3_tile", "t0", "t1"):
            self.b.set("residency", col, 1, self.b.get("residency", col, 0))
        self.assertFails("TF5")

    def _two_streams_of_one_op(self):
        """Two hop-2 transits (L2 -> L1) of one op, of different tiles, made to overlap: [t0, t0 + 10) and
        [t0 + 5, t0 + 15)."""
        n = self.b.manifest["tables"]["transit"]["rows"]
        by_op = {}
        for i in range(n):
            if self.b.get("transit", "hop", i) == 2:
                by_op.setdefault(self.b.get("transit", "op", i), []).append(i)
        pair = next((v for v in by_op.values() if len(v) >= 2 and
                     self.b.get("transit", "tile", v[0]) != self.b.get("transit", "tile", v[1])), None)
        if pair is None:
            self.skipTest("no op streams two tiles in this record")
        i, j = pair[:2]
        t0 = self.b.get("transit", "t0", i)
        self.b.set("transit", "t1", i, t0 + 10)
        self.b.set("transit", "t0", j, t0 + 5)
        self.b.set("transit", "t1", j, t0 + 15)
        return i, j

    def test_tf7_an_ops_two_tiles_may_stream_at_once(self):
        # kpu_s1's machine has two streamers: a call streams A and B together (M3d-2a), which version 6's one-chain
        # rule refused.
        self._two_streams_of_one_op()
        code, report = run(self.b.dir)
        self.assertEqual([v for v in report["violations"] if v["invariant"] == "TF7"], [])

    def test_tf7_one_tiles_hops_never_overlap(self):
        i, j = self._two_streams_of_one_op()
        self.b.set("transit", "tile", j, self.b.get("transit", "tile", i))
        code, report = run(self.b.dir)
        self.assertEqual(code, 1, report)
        self.assertTrue(any(v["invariant"] == "TF7" and "starts at" in v["message"] for v in report["violations"]), report)

    def test_tf12_module_is_the_node(self):
        st = self.l3_stations()
        if len(st) < 2:
            self.skipTest("a one-node record: no other node to aim at")
        node = st.index(self.b.get("residency", "station", 0))
        self.b.set("residency", "l3_tile", 0, (node + 1) % len(st))
        self.assertFails("TF12")

    def test_tf6_a_move_into_a_node_its_tile_is_not_held_on(self):
        # A DMA arrival re-aimed at another node's L3, where its tile has no residency then.
        st = self.l3_stations()
        if len(st) < 2:
            self.skipTest("a one-node record: no other node to aim at")
        res = self.b.manifest["tables"]["residency"]["rows"]
        for i in range(self.b.manifest["tables"]["transit"]["rows"]):
            if self.b.get("transit", "hop", i) != 0:
                continue
            tile, dst = self.b.get("transit", "tile", i), self.b.get("transit", "dst", i)
            t0, t1 = self.b.get("transit", "t0", i), self.b.get("transit", "t1", i)
            for other in st:
                if other == dst:
                    continue
                held = any(self.b.get("residency", "tile", r) == tile and self.b.get("residency", "station", r) == other
                           and self.b.get("residency", "t0", r) <= t0 and t1 <= self.b.get("residency", "t1", r)
                           for r in range(res))
                if not held:
                    self.b.set("transit", "dst", i, other)
                    self.assertFails("TF6")
                    return
        self.fail("no DMA arrival to re-aim")

    def test_tf9_a_fill_fills_its_own_nodes_residency(self):
        # A residency moved to another node's L3, where nothing delivers its tile: a fill on its own node does not
        # count there (local review of M3b-2).
        st = self.l3_stations()
        if len(st) < 2:
            self.skipTest("a one-node record: no other node to aim at")
        res = self.b.manifest["tables"]["residency"]["rows"]
        for i in range(res):
            if self.b.get("residency", "flags", i) & 1 or self.b.get("residency", "t1", i) <= self.b.get("residency", "t0", i):
                continue
            tile, here = self.b.get("residency", "tile", i), self.b.get("residency", "station", i)
            held_elsewhere = {self.b.get("residency", "station", r) for r in range(res)
                              if self.b.get("residency", "tile", r) == tile and r != i}
            for other in st:
                if other != here and other not in held_elsewhere:
                    self.b.set("residency", "station", i, other)
                    self.b.set("residency", "l3_tile", i, st.index(other))
                    self.assertFails("TF9")
                    return
        self.fail("no residency to move")

    def test_tf9_a_compute_elsewhere_does_not_fill(self):
        # A computed tile's residency moved to a node where nothing delivers it, with the tile's compute inside the
        # residency: on csp 2 a computed tile reaches a node's L3 only by a move into it (local review of M3b-2).
        st = self.l3_stations()
        ot = self.b.manifest["tables"]["op_tiles"]
        written = {}
        for op in range(ot["rows"]):
            for j in range(self.b.get("op_tiles", "offset", op), self.b.get("op_tiles", "offset", op + 1)):
                if self.b.get("op_tiles", "written", j):
                    written.setdefault(self.b.get("op_tiles", "tile", j), set()).add(op)
        computes = self.b.manifest["tables"]["compute"]["rows"]
        res = self.b.manifest["tables"]["residency"]["rows"]
        for i in range(res):
            tile = self.b.get("residency", "tile", i)
            ops = written.get(tile, set())
            c = next((c for c in range(computes) if self.b.get("compute", "op", c) in ops), None)
            if c is None or self.b.get("residency", "flags", i) & 1:
                continue
            here = self.b.get("residency", "station", i)
            held = {self.b.get("residency", "station", r) for r in range(res) if self.b.get("residency", "tile", r) == tile}
            other = next((x for x in st if x != here and x not in held), None)
            if other is None:
                continue
            t0 = self.b.get("residency", "t0", i)
            self.b.set("residency", "station", i, other)
            self.b.set("residency", "l3_tile", i, st.index(other))
            self.b.set("compute", "t0", c, t0)
            self.b.set("compute", "t1", c, max(t0, self.b.get("compute", "t1", c)))
            self.assertFails("TF9")
            return
        self.skipTest("no computed tile's residency to move")

    def test_tf6_an_unrelated_tile_out_of_a_station_is_reported(self):
        # A transit out of a node's L3 whose action reads a tile held there (a permuted feed's source), re-labelled
        # with a tile the action neither reads nor writes and the station does not hold: the renamed-feed allowance
        # covers only the tile the action lands (local review of M3b-2). Needs a record with such a transit.
        st = self.l3_stations()
        m = self.b.manifest
        res, nt = m["tables"]["residency"]["rows"], len(m["tiles"])
        off = lambda op: (self.b.get("op_tiles", "offset", op), self.b.get("op_tiles", "offset", op + 1))
        def held(tile, station, t0, t1):
            return any(self.b.get("residency", "tile", r) == tile and self.b.get("residency", "station", r) == station
                       and self.b.get("residency", "t0", r) <= t0 and t1 <= self.b.get("residency", "t1", r)
                       for r in range(res))
        for i in range(m["tables"]["transit"]["rows"]):
            src, op = self.b.get("transit", "src", i), self.b.get("transit", "op", i)
            if src not in st:
                continue
            t0, t1 = self.b.get("transit", "t0", i), self.b.get("transit", "t1", i)
            a, b = off(op)
            named = {self.b.get("op_tiles", "tile", j) for j in range(a, b)}
            reads = [self.b.get("op_tiles", "tile", j) for j in range(a, b) if not self.b.get("op_tiles", "written", j)]
            if not any(held(t, src, t0, t1) for t in reads):
                continue
            other = next((x for x in range(nt) if x not in named and not held(x, src, t0, t1)), None)
            if other is None:
                continue
            self.b.set("transit", "tile", i, other)
            self.assertFails("TF6")
            return
        self.skipTest("no transit out of L3 whose action reads a tile held there (a permuted feed)")

    def test_tf6_a_transit_past_the_actions_is_reported(self):
        # An op index past the record's actions is a TF6 violation, not a crash (local review of M3b-2).
        self.b.set("transit", "op", 0, 10**6)
        self.assertFails("TF6")

    def test_tf13_a_held_copy_is_version_7s(self):
        # copy = 3 (held to the end, fed any number of times) is version 7's: in a version-6 record, an unfed copy is
        # still a staged copy never fed (local review of M3b-2).
        rows = self.b.manifest["tables"]["l2_residency"]["rows"]
        self.assertGreater(rows, 0)
        self.b.set("l2_residency", "copy", 0, 3)
        self.b.set("l2_residency", "feeds", 0, 0)
        self.b.set("l2_residency", "partial", 0, 0)
        self.b.manifest["version"] = 6
        self.b.manifest["ops"] = "csp-actions"
        self.b.save_manifest()
        code, report = run(self.b.dir)
        self.assertEqual(code, 1)
        never_fed = [v for v in report["violations"] if v["invariant"] == "TF13" and "never fed" in json.dumps(v)]
        self.assertTrue(never_fed, f"violations were {report['violations']}")

    def test_tf13_an_l2_hold_on_an_undeclared_compute_tile(self):
        l2 = [s for s in self.b.manifest["stations"] if s["kind"] == "l2"]
        self.assertGreater(self.b.manifest["tables"]["l2_residency"]["rows"], 0)
        self.b.set("l2_residency", "cf", 0, len(l2))
        self.b.set("l2_residency", "slot", 0, 0)
        self.assertFails("TF13")

    def test_tf13_a_compute_tiles_own_slots(self):
        # Shrink the L2 of the compute tile that holds the highest slot below it.
        l2r = self.b.manifest["tables"]["l2_residency"]["rows"]
        self.assertGreater(l2r, 0)
        i = max(range(l2r), key=lambda k: self.b.get("l2_residency", "slot", k))
        cf, slot = self.b.get("l2_residency", "cf", i), self.b.get("l2_residency", "slot", i)
        l2 = [s for s in self.b.manifest["stations"] if s["kind"] == "l2"]
        l2[cf]["capacity"] = slot
        self.b.save_manifest()
        self.assertFails("TF13")



class TflowCheckLt2SelfTest(unittest.TestCase):
    """L-T2's record (#286; lt2.tflow, a version-7 record with the deployment's resources and their transactions):
    TF15-TF17 must FAIL on a bundle that breaks them. Run on an L-T2 bundle, by its class name."""

    def setUp(self):
        self.b = Bundle(BUNDLE)
        self.addCleanup(self.b.close)
        if "transaction" not in self.b.manifest["tables"]:
            self.skipTest("an L-T2 bundle's rules")
        self.n = self.b.manifest["tables"]["transaction"]["rows"]
        self.rs = self.b.manifest["resources"]

    assertFails = TflowCheckSelfTest.assertFails

    def tx(self, i, col):
        return self.b.get("transaction", col, i)

    def rows(self):
        return [{c: self.tx(i, c) for c in ("resource", "verb", "op", "leg", "path", "hop", "block", "t0", "t1")}
                for i in range(self.n)]

    def test_clean_bundle_passes(self):
        code, report = run(self.b.dir)
        self.assertEqual(code, 0, report and report["violations"])
        for inv in ("TF15", "TF16", "TF17"):
            self.assertIn(inv, report["checked"])
        self.assertEqual(self.b.manifest["level"], "L-T2")
        self.assertGreater(self.n, 0)

    def test_tf15_a_port_serves_one_transaction_at_a_time(self):
        # Two timed transactions of one single-port resource, made to overlap: the port the L-T2 schedule keeps
        # (DistributedResource::take) is what this would lose.
        rows, by = self.rows(), {}
        for i, x in enumerate(rows):
            if x["t1"] > x["t0"] and self.rs[x["resource"]]["ports"] == 1:
                by.setdefault(x["resource"], []).append(i)
        pair = next((v[:2] for v in by.values() if len(v) >= 2), None)
        self.assertIsNotNone(pair, "no single-port resource runs two transactions")
        i, j = pair
        self.b.set("transaction", "t0", j, rows[i]["t0"])
        self.b.set("transaction", "t1", j, rows[i]["t1"])
        self.assertFails("TF15")

    def test_tf15_fewer_ports_than_the_run_used(self):
        # A resource whose transactions overlapped, given one port: the record now exceeds it.
        rows, ev = self.rows(), {}
        for x in rows:
            if x["t1"] > x["t0"]:
                ev.setdefault(x["resource"], []).extend(((x["t0"], 1), (x["t1"], -1)))
        busiest = None
        for res, e in ev.items():
            cur = peak = 0
            for _, d in sorted(e):
                cur += d
                peak = max(peak, cur)
            if peak >= 2:
                busiest = res
                break
        if busiest is None:
            self.skipTest("no resource ran two transactions at once")
        self.b.manifest["resources"][busiest]["ports"] = 1
        self.b.save_manifest()
        self.assertFails("TF15")

    def test_tf15_only_the_compute_tile_pushes(self):
        rows = self.rows()
        push = next(i for i, x in enumerate(rows) if x["verb"] == 2)
        moved = next(i for i, x in enumerate(rows) if x["verb"] != 2)
        for i, verb in ((push, 0), (moved, 2)):
            with self.subTest(transaction=i, verb=verb):
                b = Bundle(self.b.dir)
                self.addCleanup(b.close)
                b.set("transaction", "verb", i, verb)
                code, report = run(b.dir)
                self.assertEqual(code, 1, report)
                self.assertIn("TF15", {v["invariant"] for v in report["violations"]})

    def test_tf15_a_resource_of_the_record(self):
        self.b.set("transaction", "resource", 0, len(self.rs))
        self.assertFails("TF15")

    def test_tf16_a_block_goes_hop_by_hop(self):
        rows, by = self.rows(), {}
        for i, x in enumerate(rows):
            by.setdefault((x["path"], x["block"]), {})[x["hop"]] = i
        pair = next(((v[0], v[1]) for v in by.values() if 0 in v and 1 in v and rows[v[0]]["t1"] > rows[v[0]]["t0"]), None)
        self.assertIsNotNone(pair, "no block takes two hops")
        a, c = pair
        self.b.set("transaction", "t0", c, rows[a]["t0"])
        self.assertFails("TF16")

    def test_tf16_each_block_once(self):
        rows = self.rows()
        i = next(i for i, x in enumerate(rows) if x["block"] == 1 and x["leg"] != 3)
        self.b.set("transaction", "block", i, 0)
        self.assertFails("TF16")

    def test_tf16_one_block_count_a_leg(self):
        # One row of a two-block hop says three blocks: the hop's rows disagree (CodeRabbit's local review of #286).
        rows = self.rows()
        i = next(i for i, x in enumerate(rows) if x["block"] == 1 and x["leg"] != 3)
        self.b.set("transaction", "blocks", i, self.tx(i, "blocks") + 1)
        self.assertFails("TF16")

    def test_tf16_one_block_count_across_a_legs_hops(self):
        # A multi-block leg's last hop made to carry block 0 alone, declaring one block: each hop is consistent with
        # itself, and its other blocks are moved to legs of their own, one block each. Only one count across the hops
        # sees it (CodeRabbit's local review of #286).
        rows, by = self.rows(), {}
        for i, x in enumerate(rows):
            if x["leg"] != 3:
                by.setdefault(x["path"], []).append(i)
        p = next((p for p, v in by.items() if len({rows[i]["hop"] for i in v}) >= 2 and
                  max(rows[i]["block"] for i in v) >= 1), None)
        self.assertIsNotNone(p, "no multi-block leg of two hops")
        last = max(rows[i]["hop"] for i in by[p])
        fresh = 0xFFFFFF00
        for i in by[p]:
            if rows[i]["hop"] != last:
                continue
            self.b.set("transaction", "blocks", i, 1)
            if rows[i]["block"] >= 1:
                self.b.set("transaction", "path", i, fresh)
                self.b.set("transaction", "hop", i, 0)
                self.b.set("transaction", "block", i, 0)
                fresh += 1
        code, report = run(self.b.dir)
        self.assertEqual(code, 1, report)
        tf16 = [v["message"] for v in report["violations"] if v["invariant"] == "TF16"]
        self.assertTrue(any("not one count" in m for m in tf16), tf16)

    def test_tf16_a_huge_block_count_is_refused_not_listed(self):
        # Every row of one hop declares 2^32 - 1 blocks: the checker reports the missing blocks, quickly, without
        # listing them (CodeRabbit's local review of #286).
        rows = self.rows()
        i = next(i for i, x in enumerate(rows) if x["leg"] != 3)
        for k, x in enumerate(rows):
            if (x["path"], x["hop"]) == (rows[i]["path"], rows[i]["hop"]):
                self.b.set("transaction", "blocks", k, 0xFFFFFFFF)
        self.assertFails("TF16")

    def test_tf17_a_transaction_runs_inside_its_leg(self):
        rows, m = self.rows(), self.b.manifest["makespan"]
        i = min(range(self.n), key=lambda k: rows[k]["t1"])   # the earliest: its leg ends long before the run does
        self.assertLess(rows[i]["t1"] + 1, m)
        self.b.set("transaction", "t0", i, float(m))
        self.b.set("transaction", "t1", i, float(m))
        self.assertFails("TF17")

    def test_tf17_inside_its_own_tiles_span(self):
        # An action streaming two tiles on one hop, over spans of different lengths: a transaction of the shorter one
        # moved past its own span, inside the other's, is outside its leg (CodeRabbit on #286).
        tr = self.b.manifest["tables"]["transit"]["rows"]
        spans = {}
        for k in range(tr):
            key = (self.b.get("transit", "op", k), self.b.get("transit", "hop", k))
            spans.setdefault(key, []).append((self.b.get("transit", "t0", k), self.b.get("transit", "t1", k),
                                              self.b.get("transit", "tile", k)))
        rows = self.rows()
        tiles = [self.tx(i, "tile") for i in range(self.n)]
        hop_of = {0: 0, 1: 1, 2: 2, 4: 3, 5: 4, 6: 5, 7: 7, 8: 6}
        pick = None
        for i, x in enumerate(rows):
            if x["leg"] == 3 or self.tx(i, "side") or x["leg"] not in hop_of:
                continue
            v = spans.get((x["op"], hop_of[x["leg"]]), [])
            mine = [s for s in v if s[2] == tiles[i]]
            if not mine:
                continue
            t = max(m[1] for m in mine) + 0.5   # past every span of its own tile, by more than the checker's slack
            # ...and inside another tile's transit, so a checker keyed by action and hop alone would accept it
            # (CodeRabbit on #936: an other span that starts after t would make the test pass without the fix).
            other = [s for s in v if s[2] != tiles[i] and s[0] + 1e-3 <= t <= s[1] - 1e-3]
            if other:
                pick = (i, t)
                break
        if pick is None:
            self.skipTest("no action streams two tiles of different spans on one hop")
        i, t = pick
        self.b.set("transaction", "t0", i, t)
        self.b.set("transaction", "t1", i, t)
        self.assertFails("TF17")

    def test_resources_without_their_table_are_unreadable(self):
        # And an L-T2 record without either: TF15-TF17 would be skipped and it would pass (CodeRabbit's local review).
        for drop in ("resources", "table", "both"):
            with self.subTest(drop=drop):
                b = Bundle(self.b.dir)
                self.addCleanup(b.close)
                if drop in ("resources", "both"):
                    del b.manifest["resources"]
                if drop in ("table", "both"):
                    del b.manifest["tables"]["transaction"]
                b.save_manifest()
                code, _ = run(b.dir)
                self.assertEqual(code, 2)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    BUNDLE = sys.argv.pop(1)
    unittest.main()
