#!/usr/bin/env python3
"""check_records.py's own tests (#1011): a malformed sidecar edit is that twin's problem, and the later rungs run.

Each test runs one rung (M7's pass, whose sidecar has aflow twins) with one twin replaced by a malformed one, and
expects run_rung to report it as that twin's problem rather than raise. main() is run with a rung that raises, and
must still run the next one.

usage: test_check_records.py <kpu-run> <out dir>
"""

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_records as cr   # noqa: E402

KPU_RUN = OUT = None
RUNG = "m7_pass_collect"


class MalformedTwins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expect = json.loads((HERE / f"{RUNG}.expect.json").read_text())
        cls.east = next(t for t in cls.expect["records"]["twins"] if t["rule"] == "A29")

    def problems(self, twin):
        """run_rung with the sidecar's twins replaced by `twin` alone; it must return, not raise."""
        e = copy.deepcopy(self.expect)
        e["records"]["twins"] = [twin]
        return cr.run_rung(KPU_RUN, RUNG, e, Path(OUT))

    def twin(self, **edit):
        t = copy.deepcopy(self.east)
        t["edits"][0].update(edit)
        return t

    def test_the_east_twin_as_written_passes(self):   # the base the others break
        self.assertEqual(self.problems(self.east), [])

    def test_a_negative_nth_is_the_twins_problem(self):
        got = self.problems(self.twin(nth=-1))
        self.assertEqual(len(got), 1, got)
        self.assertIn("cannot be made", got[0])
        self.assertIn("nth is -1", got[0])

    def test_a_non_number_to_add_is_the_twins_problem(self):
        for bad in (None, "1", 1.5, True, [1]):
            with self.subTest(add=bad):
                got = self.problems(self.twin(value={"add": bad}))
                self.assertEqual(len(got), 1, got)
                self.assertIn("cannot be made", got[0])
                self.assertIn("a whole number", got[0])

    def test_an_add_beside_another_key_is_the_twins_problem(self):
        got = self.problems(self.twin(value={"add": -1, "set": 3}))
        self.assertEqual(len(got), 1, got)
        self.assertIn("a whole number", got[0])

    def test_a_twin_of_a_record_the_run_lacks_is_the_twins_problem(self):
        t = copy.deepcopy(self.east)
        t["record"] = "nflow"
        got = self.problems(t)
        self.assertEqual(got, [f"twin of nflow (A29): the run has no record nflow"])


class LaterRungs(unittest.TestCase):
    def test_a_rung_that_raises_fails_and_the_next_runs(self):
        seen = []

        def run_rung(kpu_run, name, expect, out):
            seen.append(name)
            if len(seen) == 1:
                raise TypeError("unsupported operand type(s) for +: 'int' and 'NoneType'")
            return []
        real, cr.run_rung = cr.run_rung, run_rung
        try:
            with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()) as out:
                code = cr.main(["check_records.py", "kpu-run", td, "m7a_collect", "m7b_collect_relu"])
        finally:
            cr.run_rung = real
        text = out.getvalue()
        self.assertEqual(seen, ["m7a_collect", "m7b_collect_relu"])
        self.assertEqual(code, 1)
        self.assertIn("FAIL m7a_collect", text)
        self.assertIn("the check stopped: TypeError", text)
        self.assertIn("ok   m7b_collect_relu", text)
        self.assertIn("1 of 2 rungs' records as stated", text)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    KPU_RUN, OUT = sys.argv[1], sys.argv[2]
    Path(OUT).mkdir(parents=True, exist_ok=True)
    unittest.main(argv=[sys.argv[0], *sys.argv[3:]])
