// ============================================================================
// tools/visualization/common/floorplan.js
// A structure record (kpu-structure v1, docs/plans/shared-structure-record.md) drawn as a floorplan:
// the die, its placed blocks by kind, its networks and labels, in mm with the origin at the die's
// lower-left. One renderer for the views that draw the die: the floorplan viewer (#447) and the
// Machine view's XUE map (docs/plans/debug-server-hierarchy-views.md §3.4 A), which colours the
// blocks by a statistic and the network links by their traffic (each link's `blocks`, the record's
// link blocks that carry it).
//
// Pure: it returns SVG markup and numbers, and reads colours through the `css` function it is given,
// so it runs under Node for tests (test_floorplan_js.py) and in any page.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
(function (root) {
"use strict";

const FORMAT = "kpu-structure", VERSIONS = [1];

// Each block kind's fill: a CSS custom property the page defines.
const KIND_FILL = {
  die: "--die", array: "--k-array", compute_tile: "--k-compute", l3_tile: "--k-l3", l3_bank: "--k-mem",
  l2_bank: "--k-mem", l1_vector: "--k-mem", register_file: "--k-mem", block_mover: "--k-move",
  noc_router: "--k-noc", noc_port: "--k-noc", memory_controller: "--k-ctl", dma_engine: "--k-move",
  dram_phy: "--k-periph", io: "--k-periph", control: "--k-ctl", host_bridge: "--k-ctl", cpu: "--k-cpu",
  cpu_hart: "--k-cpu", cpu_sram: "--k-mem", descriptor_ring: "--k-mem", completion_ring: "--k-mem",
};

const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const num = v => Number.isFinite(v) ? +v.toFixed(4) : 0;

// A record a reader of v1 can draw, or why not.
function refuse(rec) {
  if (!rec || typeof rec !== "object") return "not a JSON object";
  if (rec.format !== FORMAT) return "format '" + rec.format + "' is not " + FORMAT +
    (rec.format === "kpu-gen-floorplan" || rec.format === "kpu-floorplan"
      ? " (convert it: tools/trace/structure_from_floorplan.py)" : "");
  if (!VERSIONS.includes(rec.version)) return "version " + rec.version + ": this viewer reads " + VERSIONS.join(", ");
  if (!Array.isArray(rec.blocks) || !rec.blocks.length) return "it has no blocks";
  return null;
}

// Each block's depth in the tree (a root 0; a parent the record lacks makes a root).
function depthOf(rec) {
  const by = new Map(rec.blocks.map(b => [b.id, b]));
  const memo = new Map();
  const d = id => {
    if (memo.has(id)) return memo.get(id);
    memo.set(id, 0);   // a cycle of parents ends here
    const b = by.get(id), p = b && b.parent;
    const v = p && by.has(p) ? d(p) + 1 : 0;
    memo.set(id, v);
    return v;
  };
  rec.blocks.forEach(b => d(b.id));
  return memo;
}

// A block's rect when it is one to draw: [x, y, w, h] in mm, finite, w and h positive.
function rectOf(b) {
  const r = b && b.rect;
  return Array.isArray(r) && r.length === 4 && r.every(Number.isFinite) && r[2] > 0 && r[3] > 0 ? r : null;
}

// The die's size in mm: the record's floorplan die, or the die block's rect.
function dieSize(rec) {
  const die = (rec.floorplan && rec.floorplan.die) || null;
  const root = rec.blocks.find(b => b.kind === "die" && rectOf(b));
  return { W: die ? die.width : root ? root.rect[2] : 1, H: die ? die.height : root ? root.rect[3] : 1 };
}

// Whether the record has a floorplan to draw: a placed block other than the die.
function placed(rec) { return rec.blocks.some(b => b.kind !== "die" && rectOf(b)); }

// The view that shows the whole die, with a margin: an SVG viewBox in mm.
function fit(W, H) {
  const pad = Math.max(W, H) * 0.02;
  return { x: -pad, y: -pad, w: W + 2 * pad, h: H + 2 * pad };
}

// The view zoomed by `f` (< 1 in) about (cx, cy), its centre by default.
function zoom(v, f, cx, cy) {
  cx = cx === undefined ? v.x + v.w / 2 : cx; cy = cy === undefined ? v.y + v.h / 2 : cy;
  return { x: cx - (cx - v.x) * f, y: cy - (cy - v.y) * f, w: v.w * f, h: v.h * f };
}

// A pointer at (clientX, clientY) over an SVG whose box is `r` (getBoundingClientRect) and whose
// viewBox is `v`, in the view's units (preserveAspectRatio xMidYMid meet: one scale, centred).
function toUser(r, v, clientX, clientY) {
  const s = Math.max(v.w / r.width, v.h / r.height);
  const ox = (r.width - v.w / s) / 2, oy = (r.height - v.h / s) / 2;
  return [v.x + (clientX - r.left - ox) * s, v.y + (clientY - r.top - oy) * s];
}

// A placed block's box in the SVG's units (y down): [x, y, w, h].
function box(H, r) { return [r[0], H - r[1] - r[3], r[2], r[3]]; }

// The layers a record offers: blocks, labels and one per network, each { on, op }.
function layers(rec, netOpacity) {
  const L = { blocks: { on: true, op: 1 }, labels: { on: true, op: 1 } };
  (rec.networks || []).forEach(n => { L["net:" + n.id] = { on: true, op: netOpacity === undefined ? 0.45 : netOpacity, net: n }; });
  return L;
}

// The SVG markup of the floorplan. o:
//   view, W, H        the viewBox (mm) and the die's size
//   layers            from layers(); off layers are not drawn
//   css(name)         a CSS custom property's value
//   mmPerPx           mm per screen pixel, for the labels' sizes
//   sel               the selected block's id (class "sel")
//   only(b)           whether to draw a placed block (default all)
//   fill(b)           a block's fill: a colour, "none", or undefined for its kind's
//   cls(b)            more classes for a block's rect
//   title(b)          a block's tooltip (default "id (kind)")
//   stroke(net, link) a network link's { colour, width (px), title } or undefined for the network's
function svg(rec, o) {
  const css = o.css || (() => ""), L = o.layers || layers(rec), W = o.W, H = o.H;
  const depth = depthOf(rec);
  const shown = rec.blocks.filter(b => rectOf(b) && b.kind !== "die" && (!o.only || o.only(b)))
    .sort((a, b) => depth.get(a.id) - depth.get(b.id));
  let out = '<rect class="die" x="0" y="0" width="' + num(W) + '" height="' + num(H) + '" fill="' + esc(css("--die")) + '"/>';
  if (L.blocks && L.blocks.on) {
    out += '<g opacity="' + L.blocks.op + '">';
    for (const b of shown) {
      const [x, y, w, h] = box(H, b.rect);
      const f = o.fill ? o.fill(b) : undefined;
      const fill = f === undefined ? css(KIND_FILL[b.kind] || "--k-array") : f;
      const more = o.cls ? o.cls(b) : "";
      out += '<rect class="blk' + (o.sel === b.id ? " sel" : "") + (more ? " " + more : "") + '" data-id="' + esc(b.id) +
        '" x="' + num(x) + '" y="' + num(y) + '" width="' + num(w) + '" height="' + num(h) + '" fill="' + esc(fill) +
        '"><title>' + esc(o.title ? o.title(b) : b.id + " (" + b.kind + ")") + "</title></rect>";
    }
    out += "</g>";
  }
  for (const [key, layer] of Object.entries(L)) {
    if (!key.startsWith("net:") || !layer.on) continue;
    const n = layer.net, col = css("--n-" + n.kind) || css("--accent");
    out += '<g class="net" data-net="' + esc(n.id) + '" opacity="' + layer.op + '" stroke="' + esc(col) + '" fill="none">';
    for (const ln of n.links || []) {
      const pts = ln.points && ln.points.length ? ln.points : null;
      if (!pts) continue;
      const s = o.stroke ? o.stroke(n, ln) : undefined;
      out += '<path data-link="' + esc(ln.id) + '" d="' + pts.map((p, i) => (i ? "L" : "M") + num(p[0]) + " " + num(H - p[1])).join(" ") + '"' +
        (s && s.colour ? ' stroke="' + esc(s.colour) + '"' : "") +
        (s && s.width ? ' stroke-width="' + num(s.width) + '" vector-effect="non-scaling-stroke"' : "") +
        ">" + (s && s.title ? "<title>" + esc(s.title) + "</title>" : "") + "</path>";
    }
    const r = Math.max(W, H) / 400;
    for (const nd of n.nodes || []) if (nd.at) out += '<circle cx="' + num(nd.at[0]) + '" cy="' + num(H - nd.at[1]) + '" r="' + num(r) + '" fill="' + esc(col) + '" stroke="none"/>';
    out += "</g>";
  }
  if (L.labels && L.labels.on) {
    out += '<g opacity="' + L.labels.op + '">';
    const px = o.mmPerPx || (o.view ? o.view.w / 800 : 0.01);
    const parents = new Set(shown.map(b => b.parent).filter(Boolean));
    for (const b of shown) {
      const [x, y, w, h] = b.rect, text = b.label || b.id.split(/[./]/).pop();
      if (parents.has(b.id)) {
        // A container: a small label in its top-left corner, so it never covers its children.
        const fs = 11 * px;
        if (w < text.length * fs * 0.6 || h < fs * 1.6) continue;
        // A child whose own corner label would sit on this one: the child's says more.
        const top = y + h;
        if (shown.some(c => c.parent === b.id && Math.abs(c.rect[0] - x) < 3 * fs && Math.abs(c.rect[1] + c.rect[3] - top) < 2 * fs)) continue;
        out += '<text class="lbl" x="' + num(x + fs * 0.4) + '" y="' + num(H - y - h + fs * 1.1) + '" font-size="' + num(fs) + '">' + esc(text) + "</text>";
        continue;
      }
      // A leaf: centred, as large as fits, from 9 to 16 screen pixels.
      const fs = Math.min(h * 0.45, w / Math.max(3, text.length) * 1.6, 16 * px);
      if (fs / px < 9) continue;   // too small to read at this zoom
      out += '<text class="lbl" x="' + num(x + w / 2) + '" y="' + num(H - y - h / 2) + '" font-size="' + num(fs) +
        '" text-anchor="middle" dominant-baseline="middle">' + esc(text) + "</text>";
    }
    out += "</g>";
  }
  return out;
}

// A network link's traffic over a window: its carriers' link counts summed, from a /totals reply's
// blocks ({ id: { links: [counts in COUNTS' order] } }), as { cycles, busy, completions, occupancy,
// carriers } (carriers: how many of its `blocks` the reply counted), or null when it names none or
// none was counted.
const COUNTS = ["cycles", "arrivals", "completions", "busy", "idle", "stall0", "stall1", "stall2", "stall3", "stall4",
                "occupancy"];
function linkTraffic(link, totals) {
  const ids = Array.isArray(link && link.blocks) ? link.blocks : [];
  const out = { cycles: 0, busy: 0, completions: 0, occupancy: 0, carriers: 0 };
  for (const id of ids) {
    const t = totals[id], c = t && (t.links || t.components);
    if (!Array.isArray(c)) continue;
    out.carriers++;
    out.cycles += c[0]; out.completions += c[2]; out.busy += c[3]; out.occupancy += c[10];
  }
  return out.carriers ? out : null;
}

const Floorplan = { FORMAT, VERSIONS, KIND_FILL, COUNTS, esc, refuse, depthOf, rectOf, dieSize, placed, fit, zoom, toUser, box,
                    layers, svg, linkTraffic };
if (typeof module !== "undefined" && module.exports) module.exports = Floorplan;
else root.Floorplan = Floorplan;
})(typeof window !== "undefined" ? window : globalThis);
