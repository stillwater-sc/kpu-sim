#!/usr/bin/env python3
"""Generate the L2 micro-architecture block diagrams, one per configuration a deck can build.

    python3 tools/visualization/l2_block_diagrams.py [OUT_DIR]

OUT_DIR defaults to docs/img. It writes l2-2r1w-interleaved.svg (the default deck, 4 two-read-port
banks) and l2-1r1w-bank-groups.svg (the bank-group deck, Design B: 16 one-read, one-write banks in
groups A, B, C0 and C1). The parameters below are copied from the code each diagram's footer cites;
change them here when the model changes, and regenerate.
"""
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "img"

# Parameters, from the code (cited in each diagram's footer).
KPU_GHZ, L2_GHZ = 1.0, 0.25          # dmm_machine.hpp DmmOptions
RATIO = int(KPU_GHZ / L2_GHZ)        # 4 KPU clocks an L2 clock
ROW_B = 64                           # l2_row_bytes_of: a 64 x 64 int8 array's side
SLOTS, RPS = 8, 256                  # deck: compute_tile.l2
READ_LAT = 4                         # L2::Config::read_latency, L2 clocks
MOVERS = 4                           # NodeConfig: c.l2.movers

INK, MUTED, LINE, BG = "#1f2328", "#59636e", "#8c959f", "#ffffff"
COL = {"A": "#2f6fb5", "B": "#c0602a", "C0": "#2e8b57", "C1": "#7a4fb0", "X": "#4a5560"}
FILL = {"A": "#e6effa", "B": "#fbece3", "C0": "#e5f3eb", "C1": "#efe8f8", "X": "#eef1f4"}


def gbs(bytes_per_clk, ghz):
    return bytes_per_clk * ghz


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.parts = w, h, []

    def add(self, s):
        self.parts.append(s)

    def rect(self, x, y, w, h, fill="#fff", stroke=LINE, sw=1.2, rx=6, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{sw}"{d}/>')

    def text(self, x, y, s, size=12, weight="normal", fill=INK, anchor="start", italic=False):
        st = ' font-style="italic"' if italic else ""
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
                 f'text-anchor="{anchor}"{st}>{s}</text>')

    def lines(self, x, y, rows, size=11, gap=14, **kw):
        for i, r in enumerate(rows):
            self.text(x, y + i * gap, r, size=size, **kw)

    def arrow(self, x1, y1, x2, y2, color=INK, w=1.6, label=None, lx=None, ly=None, dash=None, size=10.5):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        mid = color.lstrip("#")
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}"{d} '
                 f'marker-end="url(#a{mid})"/>')
        self.markers.add(color)
        if label:
            self.text(lx if lx is not None else (x1 + x2) / 2, ly if ly is not None else (y1 + y2) / 2 - 5, label,
                      size=size, fill=color, anchor="middle")

    markers = set()

    def render(self):
        defs = "".join(
            f'<marker id="a{c.lstrip("#")}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for c in sorted(self.markers))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" font-family="Helvetica, Arial, sans-serif">'
                f'<defs>{defs}</defs><rect width="100%" height="100%" fill="{BG}"/>' + "".join(self.parts) + "</svg>\n")


def header(s, title, sub):
    s.text(30, 38, title, size=21, weight="bold")
    s.text(30, 60, sub, size=12.5, fill=MUTED)


def clients_left(s, x, y, h, writes_to, reads_from):
    """The BlockMover and the Combiner, left of the L2."""
    s.rect(x, y, 215, 150, fill="#f6f8fa")
    s.text(x + 12, y + 22, "BlockMover (L3 ⇄ L2)", size=13, weight="bold")
    s.lines(x + 12, y + 42, [f"{MOVERS} ports into the L2: feed A, feed B,",
                             "init/epilogue (bm.x), drain (Writeback)",
                             f"bus {ROW_B} B = {ROW_B * 8} bits, 1 row / KPU clock",
                             f"= {gbs(ROW_B, KPU_GHZ):.0f} GB/s a port (at {KPU_GHZ:g} GHz)",
                             "transforms on the write into L2",
                             "crosses 1 GHz → 250 MHz (FIFO)"], size=11)
    s.rect(x, y + h - 150, 215, 150, fill="#f6f8fa")
    s.text(x + 12, y + h - 128, "Combiner (result path)", size=13, weight="bold")
    s.lines(x + 12, y + h - 108, ["result writes: 1 row / KPU clock",
                                  f"= {gbs(ROW_B, KPU_GHZ):.0f} GB/s (up to {RATIO} rows an L2 clock)",
                                  "partial reads: a merge's staged partial",
                                  "(the K-outer reduction in L2)",
                                  "result-write priority on write ports"], size=11)


def streamer_right(s, x, y, h):
    s.rect(x, y, 240, h, fill="#f6f8fa")
    s.text(x + 12, y + 22, "Streamer (L2 → L1)", size=13, weight="bold")
    s.lines(x + 12, y + 42, ["reads A's row and B's row",
                             "every KPU clock: 2 rows / clock",
                             f"= {gbs(2 * ROW_B, KPU_GHZ):.0f} GB/s at {KPU_GHZ:g} GHz",
                             "(the deck declares 256 B / cycle)",
                             f"fixed read delay: {READ_LAT} L2 clocks",
                             f"({READ_LAT * RATIO} KPU clocks) + crossing",
                             "priority on the read ports"], size=11)
    yy = y + 170
    s.rect(x + 12, yy, 216, 46, fill="#fff")
    s.text(x + 120, yy + 19, "L1 stream buffers", size=12, weight="bold", anchor="middle")
    s.text(x + 120, yy + 36, "A: 64 lanes · B: 64 lanes", size=10.5, fill=MUTED, anchor="middle")
    s.arrow(x + 120, yy + 46, x + 120, yy + 70)
    s.rect(x + 12, yy + 72, 216, 58, fill="#fff")
    s.text(x + 120, yy + 92, "PE array 64 × 64 (OS)", size=12, weight="bold", anchor="middle")
    s.text(x + 120, yy + 108, "int8 MACs: 4096 / clock", size=10.5, fill=MUTED, anchor="middle")
    s.text(x + 120, yy + 122, "at 1 GHz: 4.1 TMAC/s", size=10.5, fill=MUTED, anchor="middle")


def footer(s, y, rows):
    s.add(f'<line x1="30" y1="{y - 14}" x2="{s.w - 30}" y2="{y - 14}" stroke="#d0d7de"/>')
    s.lines(30, y, rows, size=10.5, fill=MUTED, gap=14)


# ---------------------------------------------------------------- configuration 1: 4 x 2R1W, slot-major interleave
def config_2r1w():
    s = Svg(1360, 830)
    header(s, "KPU compute-tile L2 — configuration 1: 4 banks × 2R1W, slot-major interleave",
           "The default deck (tests/program/deploy/kpu_dmm_1x1.json: compute_tile.l2 with no sram). "
           "An idealized bank: two read ports and one write port a bank a clock.")
    banks = 4
    rows_bank = SLOTS * RPS // banks
    kib_bank = rows_bank * ROW_B // 1024
    # L2 box
    L2x, L2y, L2w, L2h = 345, 90, 700, 520
    s.rect(L2x, L2y, L2w, L2h, fill="#fbfcfd", stroke=INK, sw=1.6, rx=10)
    s.text(L2x + 16, L2y + 24, f"L2 SRAM — {SLOTS} slots × {RPS} rows × {ROW_B} B = {SLOTS * RPS * ROW_B // 1024} KiB",
           size=14, weight="bold")
    s.text(L2x + 16, L2y + 42, f"core clock {L2_GHZ * 1000:.0f} MHz (1 L2 clock = {RATIO} KPU clocks) · "
                              f"row = {ROW_B} B = {ROW_B * 8} bits", size=11.5, fill=MUTED)
    # arbitration strip
    s.rect(L2x + 16, L2y + 56, L2w - 32, 44, fill="#fff", dash="4 3")
    s.text(L2x + 28, L2y + 74, "Read-port arbiter per bank: Streamer reads first, then partial reads and Writeback reads",
           size=11)
    s.text(L2x + 28, L2y + 90, "Write-port arbiter per bank: Combiner result writes first, then BlockMover fills",
           size=11)
    # banks
    bw, bh, gap = 150, 250, 18
    bx0 = L2x + (L2w - (banks * bw + (banks - 1) * gap)) / 2
    by = L2y + 118
    for b in range(banks):
        x = bx0 + b * (bw + gap)
        s.rect(x, by, bw, bh, fill=FILL["X"], stroke=COL["X"], sw=1.4)
        s.text(x + bw / 2, by + 22, f"Bank {b}", size=14, weight="bold", anchor="middle")
        s.text(x + bw / 2, by + 39, "2R1W SRAM", size=11.5, fill=COL["X"], weight="bold", anchor="middle")
        s.lines(x + 10, by + 62, [f"{rows_bank} rows × {ROW_B} B",
                                  f"= {kib_bank} KiB",
                                  f"width {ROW_B * 8} bits",
                                  f"{L2_GHZ * 1000:.0f} MHz",
                                  "ports: 2 read, 1 write",
                                  f"read {2 * gbs(ROW_B, L2_GHZ):.0f} GB/s",
                                  f"write {gbs(ROW_B, L2_GHZ):.0f} GB/s",
                                  f"latency {READ_LAT} clk = {READ_LAT / L2_GHZ:.0f} ns"], size=11, gap=15)
        # striped rows
        for k in range(8):
            s.rect(x + 10, by + 190 + k * 6, bw - 20, 5, fill="#fff" if (k % 2) else "#dfe4ea", stroke="none", rx=1)
        s.text(x + bw / 2, by + bh - 6, f"rows k ≡ {b} (mod 4)", size=10, fill=MUTED, anchor="middle")
    # totals
    ty = by + bh + 20
    s.rect(L2x + 16, ty, L2w - 32, 110, fill="#fff")
    s.text(L2x + 28, ty + 20, "Aggregate peak (4 banks)", size=12.5, weight="bold")
    s.lines(L2x + 28, ty + 40, [
        f"reads: 4 × 2 × {ROW_B} B × {L2_GHZ * 1000:.0f} MHz = {banks * 2 * gbs(ROW_B, L2_GHZ):.0f} GB/s "
        f"= 8 rows / L2 clock = 2 rows / KPU clock",
        f"writes: 4 × 1 × {ROW_B} B × {L2_GHZ * 1000:.0f} MHz = {banks * gbs(ROW_B, L2_GHZ):.0f} GB/s "
        f"= 4 rows / L2 clock = 1 row / KPU clock",
        "demand at full rate: Streamer 2 rows/clk (128 GB/s) ✓ · fills A+B 2 rows/clk + results 1 row/clk on the",
        "write ports: 3 rows/clk wanted, 1 available → fills and result writes contend (the fill-bound limit)"],
        size=11, gap=16)
    # map inset
    mx, my = L2x, L2y + L2h + 18
    s.rect(mx, my, L2w, 150, fill="#fff")
    s.text(mx + 14, my + 20, "Address map: slot s, row k", size=12.5, weight="bold")
    s.text(mx + 14, my + 40, f"bank = (s·{RPS} + k) mod 4,  index = (s·{RPS} + k) / 4   — every slot striped over all 4 banks",
           size=11)
    s.text(mx + 14, my + 56, "so row k of A and row k of B are always in the same bank (the 2 read ports make that work)",
           size=11, fill=MUTED)
    # small grid: slots x banks for first 8 rows
    gx, gy = mx + 14, my + 70
    for k in range(8):
        s.text(gx + 38 + k * 30, gy + 10, f"k{k}", size=9.5, fill=MUTED, anchor="middle")
    for si, sl in enumerate([0, 1]):
        s.text(gx, gy + 28 + si * 18, f"slot {sl}", size=10, fill=MUTED)
        for k in range(8):
            b = (sl * RPS + k) % 4
            s.rect(gx + 26 + k * 30, gy + 16 + si * 18, 24, 15, fill=["#dbe4ee", "#c8d3e0", "#b4c3d3", "#a1b2c6"][b],
                   stroke="none", rx=2)
            s.text(gx + 38 + k * 30, gy + 27 + si * 18, f"b{b}", size=9, anchor="middle")
    # skew inset
    kx = gx + 290
    s.rect(kx, gy - 4, 390, 74, fill="#fafbfc", dash="4 3")
    s.text(kx + 10, gy + 12, "Option: bank skew (measurement only, DmmOptions::l2_bank_skew)", size=11, weight="bold")
    s.lines(kx + 10, gy + 30, ["bank = (s·256 + k + s) mod 4: slot s starts at bank s mod 4",
                               "same banks, ports and throughput; only the map moves",
                               "not a deck setting (kpu_dmm_1x1.json never sets it)"], size=10.5, gap=14)
    # clients
    clients_left(s, 30, L2y + 30, L2h - 40, None, None)
    streamer_right(s, L2x + L2w + 40, L2y + 30, 330)
    # arrows, in the gap between the clients (x 245) and the L2 (x 345), each labelled above its line
    def link(y, right, color, label):
        x1, x2 = (247, L2x - 3) if right else (L2x - 3, 247)
        s.arrow(x1, y, x2, y, color=color)
        s.text(295, y - 6, label, size=10, fill=color, anchor="middle")
    link(L2y + 60, True, COL["A"], "fills, 1 row/clk a port")
    link(L2y + 110, False, COL["X"], "Writeback reads")
    link(L2y + 360, True, COL["C0"], "result writes")
    link(L2y + 410, False, COL["C1"], "partial reads")
    s.arrow(L2x + L2w + 3, L2y + 230, L2x + L2w + 37, L2y + 230, color=INK)
    s.text(L2x + L2w + 20, L2y + 250, "2 rows", size=10, anchor="middle")
    s.text(L2x + L2w + 20, L2y + 262, "/clk", size=10, anchor="middle")
    footer(s, 810, [
        "Sources: include/sw/kpu/cycle/compute/l2.hpp (L2::Config: read_ports 2, write_ports 1, read_latency 4; l2_bank_of), "
        "cycle/mesh/l3_node.hpp (NodeConfig::from), cycle/system/dmm_machine.hpp (kpu_ghz 1.0, l2_ghz 0.25), "
        "deployment_spec.hpp (l2_row_bytes_of)."])
    return s.render()


# ---------------------------------------------------------------- configuration 2: 16 x 1R1W in 4 bank groups
def config_1r1w():
    s = Svg(1360, 850)
    header(s, "KPU compute-tile L2 — configuration 2: 16 banks × 1R1W in 4 bank groups (Design B)",
           "tests/program/deploy/kpu_dmm_1x1_l2b.json: compute_tile.l2.sram {macro 1r1w, group 4, "
           "slot_groups [0,0,1,1,2,2,3,3]}. A buildable two-port macro: one read and one write a bank a clock.")
    banks, G = 16, 4
    groups = [("A", "operand A", [0, 1]), ("B", "operand B", [2, 3]), ("C0", "results", [4, 5]), ("C1", "results", [6, 7])]
    rows_bank = 2 * RPS // G      # the fullest group's slots x rows/G
    kib_bank = rows_bank * ROW_B // 1024
    L2x, L2y, L2w, L2h = 345, 90, 700, 565
    s.rect(L2x, L2y, L2w, L2h, fill="#fbfcfd", stroke=INK, sw=1.6, rx=10)
    s.text(L2x + 16, L2y + 24, f"L2 SRAM — {SLOTS} slots × {RPS} rows × {ROW_B} B = {SLOTS * RPS * ROW_B // 1024} KiB "
                              f"in {banks} banks", size=14, weight="bold")
    s.text(L2x + 16, L2y + 42, f"core clock {L2_GHZ * 1000:.0f} MHz (1 L2 clock = {RATIO} KPU clocks) · "
                              f"row = {ROW_B} B = {ROW_B * 8} bits · 4 groups of 4 banks, 2 slots a group",
           size=11.5, fill=MUTED)
    gw, gh, gg = 160, 350, 12
    gx0 = L2x + (L2w - (4 * gw + 3 * gg)) / 2
    gy = L2y + 58
    for gi, (name, role, sl) in enumerate(groups):
        x = gx0 + gi * (gw + gg)
        s.rect(x, gy, gw, gh, fill=FILL[name], stroke=COL[name], sw=1.6)
        s.text(x + gw / 2, gy + 20, f"Group {name} — {role}", size=12.5, weight="bold", fill=COL[name], anchor="middle")
        s.text(x + gw / 2, gy + 36, f"slots {sl[0]}–{sl[1]}", size=11, fill=COL[name], anchor="middle")
        for bi in range(G):
            b = gi * G + bi
            yy = gy + 46 + bi * 58
            s.rect(x + 8, yy, gw - 16, 52, fill="#fff", stroke=COL[name], sw=1)
            s.text(x + 16, yy + 16, f"Bank {b}", size=11.5, weight="bold")
            s.text(x + gw - 16, yy + 16, "1R1W", size=10.5, weight="bold", fill=COL[name], anchor="end")
            s.text(x + 16, yy + 31, f"{rows_bank} × {ROW_B} B = {kib_bank} KiB · {ROW_B * 8} b", size=10)
            s.text(x + 16, yy + 45, f"rows k ≡ {bi} (mod 4)", size=10, fill=MUTED)
        yy = gy + 46 + 4 * 58
        s.lines(x + 10, yy + 12, [f"per bank: {L2_GHZ * 1000:.0f} MHz,",
                                  f" R {gbs(ROW_B, L2_GHZ):.0f} + W {gbs(ROW_B, L2_GHZ):.0f} GB/s",
                                  f"group: R {G * gbs(ROW_B, L2_GHZ):.0f} + W {G * gbs(ROW_B, L2_GHZ):.0f} GB/s",
                                  " = 1 row / KPU clock each"], size=10.5, gap=13)
    # totals
    ty = gy + gh + 14
    s.rect(L2x + 16, ty, L2w - 32, 126, fill="#fff")
    s.text(L2x + 28, ty + 20, "Aggregate peak (16 banks) and where the demand lands", size=12.5, weight="bold")
    s.lines(L2x + 28, ty + 40, [
        f"reads: 16 × {ROW_B} B × {L2_GHZ * 1000:.0f} MHz = {banks * gbs(ROW_B, L2_GHZ):.0f} GB/s · "
        f"writes: {banks * gbs(ROW_B, L2_GHZ):.0f} GB/s · per bank latency {READ_LAT} clk = {READ_LAT / L2_GHZ:.0f} ns",
        "Streamer: A's row from group A's read ports + B's row from group B's = 2 rows/KPU clk (128 GB/s) ✓",
        "fills: A into group A's write ports, B into group B's = 2 rows/clk, never meeting the Streamer ✓",
        "results: Combiner writes C0 or C1's write ports (1 row/clk); partials and Writebacks read C0/C1's read ports",
        "accumulators alternate C0, C1 (slots 4, 6, 5, 7): consecutive C tiles in different groups"],
        size=11, gap=16)
    # map
    my = L2y + L2h + 16
    s.rect(L2x, my, L2w, 74, fill="#fff")
    s.text(L2x + 14, my + 20, "Address map: slot s in group g = slot_groups[s], at position p among the group's slots",
           size=12.5, weight="bold")
    s.text(L2x + 14, my + 40, f"bank = g·4 + k mod 4,  index = p·({RPS}/4) + k/4   — a slot's rows stay in its own group",
           size=11)
    s.text(L2x + 14, my + 58, "refused before a run: a gemm whose A and B slots share a group (l2_bank_refusal); "
                              "checked on the record: A30, A31 (aflow_check.py)", size=10.5, fill=MUTED)
    clients_left(s, 30, L2y + 30, L2h - 40, None, None)
    streamer_right(s, L2x + L2w + 40, L2y + 30, 330)
    def link(y, right, color, label):
        x1, x2 = (247, L2x - 3) if right else (L2x - 3, 247)
        s.arrow(x1, y, x2, y, color=color)
        s.text(295, y - 6, label, size=10, fill=color, anchor="middle")
    link(L2y + 60, True, COL["A"], "fill A → grp A (W)")
    link(L2y + 100, True, COL["B"], "fill B → grp B (W)")
    link(L2y + 140, False, COL["X"], "Writeback ← C (R)")
    link(L2y + 440, True, COL["C0"], "results → C0/C1 (W)")
    link(L2y + 490, False, COL["C1"], "partials ← C0/C1 (R)")
    s.arrow(L2x + L2w + 3, L2y + 180, L2x + L2w + 37, L2y + 180, color=COL["A"])
    s.text(L2x + L2w + 20, L2y + 172, "A", size=10, fill=COL["A"], anchor="middle")
    s.arrow(L2x + L2w + 3, L2y + 240, L2x + L2w + 37, L2y + 240, color=COL["B"])
    s.text(L2x + L2w + 20, L2y + 232, "B", size=10, fill=COL["B"], anchor="middle")
    footer(s, 830, [
        "Sources: include/sw/kpu/cycle/compute/l2.hpp (BANK GROUPS, l2_bank_of), cycle/mesh/l3_node.hpp "
        "(sram: read_ports = write_ports = 1), docs/plans/l2-bank-architecture.md (Design B), "
        "cycle/system/dmm_machine.hpp (1 GHz array, 250 MHz L2)."])
    return s.render()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "l2-2r1w-interleaved.svg").write_text(config_2r1w())
    Svg.markers = set()
    (OUT / "l2-1r1w-bank-groups.svg").write_text(config_1r1w())
    print(f"written: {OUT}/l2-2r1w-interleaved.svg, {OUT}/l2-1r1w-bank-groups.svg")


if __name__ == "__main__":
    main()
