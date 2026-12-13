#!/usr/bin/env python3
"""
Smoke test for the floorplan view and pack.py (#447).

Usage: python3 test_viewer.py <samples dir>        (tests/program/structure)

Always:
    - pack.py embeds each sample, and the embedded payload parses back to the record;
    - pack.py refuses a file that is not a record, with exit 2.
When Playwright and its Chromium are installed (pip install playwright; playwright install
chromium), it also loads each packed page in a headless browser:
    - no script error, one rectangle per placed block, one path per link with points;
    - a click on a block fills the inspector; a layer's checkbox and the presets hide what they say;
    - zoom changes the view; a record of another format is refused on the page, not drawn;
    - a record's strings cannot inject markup or script (every one is escaped);
    - the Process panel reads provenance.details.process_node, each value with its confidence, "not given" for
      the rest, and the header names the node (#856);
    - served by the debug server, ?structure=<url> opens a run's record, and a record on another
      origin, or one that is missing, is refused on the page.
Without Playwright those browser checks are skipped, and say so.

SPDX-License-Identifier: MIT
Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
"""

import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLES = None

try:
    from playwright.sync_api import sync_playwright
except ImportError:                                   # the browser checks are optional
    sync_playwright = None


def pack(src, out):
    return subprocess.run([sys.executable, str(HERE / "pack.py"), str(src), "-o", str(out)],
                          capture_output=True, text=True)


def embedded(page_text):
    m = re.search(r"window\.FLOORPLAN_EMBED = (\{.*?\});</script>", page_text, re.S)
    return json.loads(m.group(1).replace("<\\/", "</")) if m else None


class PackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fpview-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_pack_embeds_each_sample(self):
        for f in sorted(Path(SAMPLES).glob("*.structure.json")):
            with self.subTest(sample=f.name):
                out = self.tmp / (f.stem + ".html")
                p = pack(f, out)
                self.assertEqual(p.returncode, 0, p.stderr)
                page = out.read_text(encoding="utf-8")
                self.assertNotIn("<!--FLOORPLAN_EMBED-->", page)
                payload = embedded(page)
                self.assertIsNotNone(payload)
                self.assertEqual(payload["record"], json.loads(f.read_text()))

    def test_pack_refuses_what_is_not_a_record(self):
        bad = self.tmp / "bad.json"
        bad.write_text(json.dumps({"format": "kpu-tflow", "version": 6}))
        p = pack(bad, self.tmp / "x.html")
        self.assertEqual(p.returncode, 2)
        self.assertIn("kpu-structure 1", p.stderr)
        junk = self.tmp / "junk.json"
        junk.write_text("{not json")
        self.assertEqual(pack(junk, self.tmp / "y.html").returncode, 2)


@unittest.skipIf(sync_playwright is None, "Playwright is not installed: the browser checks are skipped")
class BrowserTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="fpview-b-"))
        cls.pw = sync_playwright().start()
        try:
            cls.browser = cls.pw.chromium.launch()
        except Exception as e:                        # Playwright without its browser
            cls.pw.stop()
            raise unittest.SkipTest(f"Chromium is not installed for Playwright: {e}")

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.pw.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def open(self, rec, name):
        src = self.tmp / (name + ".structure.json")
        src.write_text(json.dumps(rec))
        out = self.tmp / (name + ".html")
        self.assertEqual(pack(src, out).returncode, 0)
        page = self.browser.new_page(viewport={"width": 1400, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.goto(out.as_uri())
        page.wait_for_timeout(200)
        return page, errors

    def test_each_sample_draws_and_responds(self):
        for f in sorted(Path(SAMPLES).glob("*.structure.json")):
            with self.subTest(sample=f.name):
                rec = json.loads(f.read_text())
                page, errors = self.open(rec, f.stem)
                placed = [b for b in rec["blocks"] if b.get("rect") and b["kind"] != "die"]
                links = sum(1 for n in rec.get("networks", []) for ln in n.get("links", []) if ln.get("points"))
                self.assertEqual(page.eval_on_selector_all("rect.blk", "e => e.length"), len(placed))
                self.assertEqual(page.eval_on_selector_all(".net path", "e => e.length"), links)
                # A click on a block fills the inspector with it.
                pick = placed[len(placed) // 2]
                page.eval_on_selector(f'rect.blk[data-id="{pick["id"]}"]',
                                      "e => e.dispatchEvent(new MouseEvent('click', {bubbles: true}))")
                self.assertIn(pick["id"], page.inner_text("#insp"))
                self.assertEqual(page.eval_on_selector_all("rect.blk.sel", "e => e.length"), 1)
                if rec.get("networks"):
                    # A network's checkbox hides its paths; Blocks only hides every network.
                    first = rec["networks"][0]
                    n_first = sum(1 for ln in first["links"] if ln.get("points"))
                    page.click(f'input[data-layer="net:{first["id"]}"]')
                    self.assertEqual(page.eval_on_selector_all(".net path", "e => e.length"), links - n_first)
                    page.click('button[data-preset="blocks"]')
                    self.assertEqual(page.eval_on_selector_all(".net path", "e => e.length"), 0)
                    page.click('button[data-preset="all"]')
                    self.assertEqual(page.eval_on_selector_all(".net path", "e => e.length"), links)
                # Zoom changes the view; Fit restores it.
                vb = page.get_attribute("#die", "viewBox")
                page.click("#zin")
                self.assertNotEqual(page.get_attribute("#die", "viewBox"), vb)
                page.click("#fit")
                self.assertEqual(page.get_attribute("#die", "viewBox"), vb)
                self.assertIn("mm²", page.inner_text("#size"))
                self.assertEqual(errors, [])
                page.close()

    def test_another_format_is_refused_on_the_page(self):
        rec = json.loads(next(Path(SAMPLES).glob("*.structure.json")).read_text())
        page, errors = self.open(rec, "refuse")
        page.evaluate("load({format: 'kpu-gen-floorplan', version: 1, blocks: []}, 'old.json')")
        self.assertIn("convert it", page.inner_text("#empty"))
        self.assertTrue(page.is_hidden("#die"))
        page.evaluate("load({format: 'kpu-structure', version: 2, blocks: [{id: 'a', kind: 'die'}]}, 'v2.json')")
        self.assertIn("this viewer reads 1", page.inner_text("#empty"))
        self.assertEqual(errors, [])
        page.close()

    def test_compare_shows_the_change_in_die_area(self):
        a = json.loads((Path(SAMPLES) / "kpugen_kpu_2x2_systolic.structure.json").read_text())
        b = json.loads((Path(SAMPLES) / "kpugen_kpu_edge_hetero.structure.json").read_text())
        page, errors = self.open(a, "compare")
        page.evaluate("cmp => { S.cmp = cmp; renderSize(); }", b)
        text = page.inner_text("#size")
        d = a["floorplan"]["die"]["area"] - b["floorplan"]["die"]["area"]
        self.assertIn(f"vs {b['provenance']['configuration']}", text)
        self.assertIn(f"{d:+.3f} mm²", text)
        self.assertEqual(errors, [])
        page.close()

    # The process (#856): provenance.details.process_node, kpu-gen's, read as the catalog's ProcessNodeEntry.
    FULL = {
        "id": "tsmc_n7", "foundry": "tsmc", "node_name": "N7", "node_nm": 7, "confidence": "theoretical",
        "metal_layers": {"count": 13, "stack": ["1x", "2x", "4x", "thick"], "confidence": "measured",
                         "source": "WikiChip"},
        "backside_power": "none",
        "densities": {
            "hp_logic": {"library_name": "N7 HPC", "mtx_per_mm2": 75.0, "track_height": 7.5, "mgates_per_mm2": 18.75,
                         "confidence": "theoretical", "source": "WikiChip TSMC 7nm"},
            "balanced_logic": {"library_name": "N7 HD (6T, H240)", "mtx_per_mm2": 91.0, "track_height": 6.0},
            "sram_hd": {"library_name": "N7 HD-SRAM", "mtx_per_mm2": 222.2, "bitcell_um2": 0.027},
            "sram_hc": {"mtx_per_mm2": 187.5, "bitcell_um2": 0.032},
            "analog": {"mtx_per_mm2": 8.0},
        },
        "pad": {"pitch_um": 60, "size_um": 50, "arrangement": "staggered", "bump_pitch_um": 130},
        "delays": {"fo4_inverter_ps": 9.5, "ss": {"nand2_fo4_ps": 14.0, "vdd_v": 0.675, "temp_c": 125},
                   "tt": {"nand2_fo4_ps": 11.0, "vdd_v": 0.75, "temp_c": 25, "confidence": "measured"}},
        "leakage_vdd_exponent": 4.5,
    }

    def process_record(self, pn):
        rec = copy.deepcopy(json.loads((Path(SAMPLES) / "kpugen_kpu_2x2_systolic.structure.json").read_text()))
        if pn is None:
            rec["provenance"].get("details", {}).pop("process_node", None)
        else:
            rec["provenance"].setdefault("details", {})["process_node"] = pn
        return rec

    def test_the_process_panel_reads_each_value_with_its_confidence(self):
        page, errors = self.open(self.process_record(self.FULL), "process")
        rows = {r[0]: r[1:] for r in page.evaluate("pn => processRows(pn).rows", self.FULL)}
        self.assertEqual(rows["vendor"], ["tsmc", "theoretical", None])
        self.assertEqual(rows["node"][0], "N7")   # its name says the size already
        self.assertEqual(page.evaluate("() => nodeName({node_name: 'Intel 4', node_nm: 7})"), "Intel 4 (7 nm)")
        self.assertEqual(page.evaluate("() => nodeName({node_nm: 28})"), "28 nm")
        self.assertEqual(rows["metal stack"], ["13 layers: 1x/2x/4x/thick", "measured", "WikiChip"])
        self.assertEqual(rows["backside power"][0], "none")
        self.assertEqual(rows["fast logic (hp_logic)"],
                         ["N7 HPC · 7.5 T · 75 Mtx/mm² · 18.75 MGates/mm²", "theoretical", "WikiChip TSMC 7nm"])
        self.assertEqual(rows["nominal logic (balanced_logic)"][0], "N7 HD (6T, H240) · 6 T · 91 Mtx/mm²")
        self.assertEqual(rows["low power logic (lp_logic)"], [None, None, None])   # not given
        self.assertEqual(rows["sram hc"][0], "bitcell 0.032 µm² · 187.5 Mtx/mm²")
        self.assertEqual(rows["sram hd"][0], "N7 HD-SRAM · bitcell 0.027 µm² · 222.2 Mtx/mm²")
        self.assertEqual(rows["I/O pad"][0], "pitch 60 µm · size 50 µm · arrangement staggered · bump pitch 130 µm")
        self.assertEqual(rows["delay fo4 inverter"][0], "9.5 ps")
        self.assertEqual(rows["delay ss"][0], "nand2 fo4 14 ps · vdd 0.675 V · temp 125 °C")
        self.assertEqual(rows["delay tt"][1], "measured")
        more = {r[0]: r[1] for r in page.evaluate("pn => processRows(pn).more", self.FULL)}
        # A field with no row of its own is still shown, and so is a density class no row draws (local review).
        self.assertEqual(more, {"leakage vdd exponent": "4.5", "analog density": "8 Mtx/mm²"})
        text = page.inner_text("#proc")
        self.assertIn("13 layers: 1x/2x/4x/thick", text)
        self.assertIn("not given", text)
        self.assertIn(" · N7 — ", page.inner_text("#what"))
        self.assertEqual(errors, [])
        page.close()

    def test_no_given_value_is_lost(self):   # CodeRabbit on #861: three ways a given value went missing
        pn = {"vendor": "", "foundry": "TSMC", "name": "N7", "confidence": "theoretical", "source": "the catalog",
              "densities": {"hp_logic": {"library_name": "HD", "voltage_v": 0.7, "source": "s"},
                            "lp_logic": {"voltage_v": 0.55}}}
        page, errors = self.open(self.process_record(pn), "nolost")
        rows = {r[0]: r[1:] for r in page.evaluate("pn => processRows(pn).rows", pn)}
        self.assertEqual(rows["vendor"][0], "TSMC")                       # an empty vendor, the foundry given
        self.assertEqual(rows["node"], ["N7", "theoretical", "the catalog"])   # the node's source
        self.assertEqual(rows["fast logic (hp_logic)"][0], "HD · voltage 0.7 V")   # a field densityText has no rule for
        self.assertEqual(rows["low power logic (lp_logic)"][0], "voltage 0.55 V")
        self.assertEqual(errors, [])
        page.close()

    def test_each_sample_names_its_node_and_the_rest_is_not_given(self):
        for f in sorted(Path(SAMPLES).glob("*.structure.json")):
            rec = json.loads(f.read_text())
            pn = rec["provenance"].get("details", {}).get("process_node")
            if not pn:
                continue
            with self.subTest(sample=f.name):
                page, errors = self.open(rec, f.stem + "-proc")
                self.assertIn(rec["provenance"]["configuration"] + " · " + pn["name"], page.inner_text("#what"))
                rows = {r[0]: r[1] for r in page.evaluate("pn => processRows(pn).rows", pn)}
                self.assertEqual(rows["node"], pn["name"])
                for label in ("vendor", "metal stack", "backside power", "I/O pad", "delay", "SRAM"):
                    self.assertIsNone(rows[label], label)
                self.assertEqual(page.inner_text("#proc").count("not given"), sum(v is None for v in rows.values()))
                self.assertEqual(errors, [])
                page.close()

    def test_a_record_without_a_process_node_says_so(self):
        page, errors = self.open(self.process_record(None), "noproc")
        self.assertIn("names no process node", page.inner_text("#proc"))
        self.assertNotIn(" · ", page.inner_text("#what"))
        self.assertEqual(errors, [])
        page.close()

    def test_a_records_strings_cannot_inject(self):
        rec = copy.deepcopy(json.loads(next(Path(SAMPLES).glob("*.structure.json")).read_text()))
        evil = '"><img src=x onerror="window.__xss=1"><script>window.__xss=2</script>'
        target = next(b for b in rec["blocks"] if b.get("rect") and b["kind"] != "die")
        target["label"] = evil
        target["notes"] = evil
        rec["provenance"]["configuration"] = evil
        rec["provenance"].setdefault("details", {})["process_node"] = {   # #856: the process panel's strings too
            "node_name": evil, "foundry": evil, "confidence": evil, "pad": {"arrangement": evil, "source": evil},
            "densities": {"hp_logic": {"library_name": evil}, evil: {"mtx_per_mm2": 1}}, evil: evil}
        page, errors = self.open(rec, "inject")
        page.eval_on_selector(f'rect.blk[data-id="{target["id"]}"]',
                              "e => e.dispatchEvent(new MouseEvent('click', {bubbles: true}))")
        page.wait_for_timeout(200)
        self.assertIsNone(page.evaluate("window.__xss"))
        self.assertEqual(page.eval_on_selector_all("img", "e => e.length"), 0)
        self.assertIn("<script>", page.inner_text("#insp"))       # shown as text, not run
        self.assertIn("<script>", page.inner_text("#proc"))
        page.click("details.more summary")
        page.wait_for_timeout(100)
        self.assertIsNone(page.evaluate("window.__xss"))
        self.assertEqual(page.eval_on_selector_all("img", "e => e.length"), 0)
        page.close()


@unittest.skipIf(sync_playwright is None, "Playwright is not installed: the browser checks are skipped")
class ServedTest(unittest.TestCase):
    """The debug server opens a run's structure record here, as ?structure=<url> (the runs index's
    Floorplan link, kpu_debug/core.py)."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(HERE.parents[1] / "debug-server"))
        from kpu_debug.server import make_server
        import threading
        cls.srv = make_server(Path(SAMPLES), port=0, poll=3600)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        cls.pw = sync_playwright().start()
        try:
            cls.browser = cls.pw.chromium.launch()
        except Exception as e:                        # Playwright without its browser
            cls.pw.stop()
            cls.srv.shutdown()
            cls.srv.server_close()
            raise unittest.SkipTest(f"Chromium is not installed for Playwright: {e}")

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.pw.stop()
        cls.srv.shutdown()
        cls.srv.server_close()

    def visit(self, query):
        page = self.browser.new_page(viewport={"width": 1400, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{self.base}/view/floorplan/index.html?{query}")
        page.wait_for_timeout(500)
        return page, errors

    def test_a_served_record_opens_by_its_url(self):
        f = Path(SAMPLES) / "kpugen_kpu_2x2_systolic.structure.json"
        rec = json.loads(f.read_text())
        page, errors = self.visit("structure=/files/" + f.name)
        placed = [b for b in rec["blocks"] if b.get("rect") and b["kind"] != "die"]
        self.assertEqual(page.eval_on_selector_all("rect.blk", "e => e.length"), len(placed))
        self.assertEqual(errors, [])
        page.close()

    def test_a_record_opened_meanwhile_is_not_replaced_by_a_late_served_one(self):
        # Local review: the served fetch's late answer replaced a record the user had opened since.
        a = Path(SAMPLES) / "kpugen_kpu_2x2_systolic.structure.json"
        b = json.loads((Path(SAMPLES) / "kpugen_kpu_edge_hetero.structure.json").read_text())
        page = self.browser.new_page(viewport={"width": 1400, "height": 900})
        held = []
        from urllib.parse import urlsplit   # the record's own path: the page's query names it too
        page.route(lambda u: urlsplit(u).path == "/files/" + a.name, lambda route: held.append(route))   # held until released
        page.goto(f"{self.base}/view/floorplan/index.html?structure=/files/{a.name}", wait_until="domcontentloaded")
        page.wait_for_timeout(300)
        self.assertEqual(len(held), 1)
        page.evaluate("rec => load(rec, 'mine.json')", b)
        held[0].continue_()
        page.wait_for_timeout(500)
        placed = [x for x in b["blocks"] if x.get("rect") and x["kind"] != "die"]
        self.assertEqual(page.eval_on_selector_all("rect.blk", "e => e.length"), len(placed))
        page.close()

    def test_a_malformed_escape_in_the_name_is_refused_on_the_page(self):
        # #697: decodeURIComponent threw outside the error handling, and the page said nothing.
        page, errors = self.visit("structure=/files/bad%25ZZ.json")
        self.assertIn("Cannot read files/bad%ZZ.json", page.inner_text("#empty"))
        self.assertEqual(errors, [])
        page.close()

    def test_a_local_record_ends_the_served_record_s_reload_bar(self):
        # #697: after a local record replaced the served one, the served run's bar still offered a
        # Reload that would bring the served record back over it.
        f = Path(SAMPLES) / "kpugen_kpu_2x2_systolic.structure.json"
        b = json.loads((Path(SAMPLES) / "kpugen_kpu_edge_hetero.structure.json").read_text())
        page, errors = self.visit("structure=/files/" + f.name)
        page.wait_for_function("() => window.MflowLive !== undefined")
        page.evaluate("() => { const d = document.createElement('div'); d.id = 'mflow-live-bar'; document.body.appendChild(d); }")
        self.assertTrue(page.evaluate("() => live !== null && live.readyState !== 2"))   # watching the served run
        page.evaluate("rec => load(rec, 'mine.json')", b)
        self.assertTrue(page.evaluate("() => live === null && document.getElementById('mflow-live-bar').hidden"))
        self.assertEqual(errors, [])
        page.close()

    def test_another_origin_or_a_missing_record_is_refused(self):
        page, errors = self.visit("structure=http://example.com/x.json")
        self.assertIn("Not reading http://example.com", page.inner_text("#empty"))
        page.close()
        page, errors = self.visit("structure=/files/no-such.structure.json")
        self.assertIn("Cannot read", page.inner_text("#empty"))
        self.assertIn("404", page.inner_text("#empty"))
        self.assertEqual(errors, [])
        page.close()


if __name__ == "__main__":
    SAMPLES = sys.argv.pop(1) if len(sys.argv) > 1 else str(HERE.parent.parent.parent / "tests" / "program" / "structure")
    unittest.main(verbosity=2)
