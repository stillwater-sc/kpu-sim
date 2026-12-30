// ============================================================================
// tools/visualization/stations/stations.js
// The Station view's logic (docs/plans/station-view-and-dependency-flows.md §3.5, step 6): the mesh as a grid
// of nodes, a node's stations laid out along the hierarchy, each slot pool's slots and the tiles they hold at a
// time t, a station's occupancy over the run, and a tile's values. No drawing and no fetching here: the page
// (index.html) does those, and the view's tests (test_viewer.py) run this file under Node against the server's
// own windows.
//
// It reads only what the debug server's windowed API returns (kpu_debug/machine.py):
//   /api/runs/<run>/tree                        -> Stations.nodes(tree), Stations.nodeOf(...)
//   /api/runs/<run>/stations?t=                 -> Stations.columns(...), Stations.meshFill(...), Stations.cells(...)
//   /api/runs/<run>/xue?node=<block>&bins=      -> Stations.occupancy(...)
//   /api/runs/<run>/value?event=&station=       -> Stations.valueGrid(...)
//
// ONE MODEL. The view computes no occupancy of its own: a slot's tile is the residency the server lists live at t,
// and a station's occupancy over the run is xue's count. A station with no tiles to show says why (the server's
// note), never a blank.
//
// KPU terms: buffers, slots, credits and tiles. A slot is filling until its tile is READY, then ready until it is
// released. Nothing here says hit, miss or evict.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
(function (root) {
"use strict";

// The hierarchy, left to right (§3.5): a station's column by its block kind and resource kind. DRAM is the
// periphery's, the rest a node's. A station not named here (a queue: requests or credits, not tiles) is listed
// apart, with its note.
const COLUMNS = [
  { key: "dram", title: "DRAM", match: s => s.block_kind === "dram_channel" && s.kind === "memory" },
  { key: "l3", title: "L3 slots", match: s => s.kind === "slot_pool" && s.block_kind === "l3_tile" },
  { key: "l2", title: "L2 slots", match: s => s.kind === "slot_pool" && s.block_kind !== "l3_tile" },
  { key: "l1", title: "L1 lanes", match: s => s.kind === "stream_buffer" },
  { key: "array", title: "PE array", match: s => s.kind === "pe_grid" },
  { key: "combiner", title: "Combiner", match: s => s.kind === "result_buffer" }];

// ---------------------------------------------------------------------- the nodes
function natural(a, b) {
  const x = String(a).split(/(\d+)/), y = String(b).split(/(\d+)/);
  for (let i = 0; i < Math.min(x.length, y.length); i++) {
    if (x[i] === y[i]) continue;
    const p = Number(x[i]), q = Number(y[i]);
    if (i % 2 === 1 && Number.isFinite(p) && Number.isFinite(q)) return p - q;
    return x[i] < y[i] ? -1 : 1;
  }
  return x.length - y.length;
}

function rectOf(b) {
  const r = b && b.rect;
  return Array.isArray(r) && r.length === 4 && r.every(Number.isFinite) && r[2] > 0 && r[3] > 0 ? r : null;
}

// The mesh's nodes, from the /tree response: each cluster block, with its L3 tile and compute tile, at its place
// in the grid. The place is the cluster's rect (columns by x, rows by y, the top row first, as the floorplan draws
// it); without a rect for every cluster, the clusters in their natural order, filling a square grid row by row.
function nodes(tree) {
  if (!tree || !Array.isArray(tree.blocks)) throw new Error("the tree response has no blocks");
  const kids = new Map();
  for (const b of tree.blocks) {
    if (b.parent == null) continue;
    if (!kids.has(b.parent)) kids.set(b.parent, []);
    kids.get(b.parent).push(b);
  }
  const cl = tree.blocks.filter(b => b.kind === "cluster").sort((a, b) => natural(a.id, b.id));
  const out = cl.map((b, i) => {
    const k = kids.get(b.id) || [];
    const l3 = k.find(x => x.kind === "l3_tile"), cf = k.find(x => x.kind === "compute_tile");
    const m = /\[(\d+)\]$/.exec(b.id);
    return { id: b.id, index: m ? Number(m[1]) : i, label: b.label || b.id.slice(b.id.lastIndexOf("/") + 1),
             l3: l3 ? l3.id : null, cf: cf ? cf.id : null, col: 0, row: 0 };
  });
  const rects = cl.map(rectOf);
  if (out.length && rects.every(r => r)) {
    const xs = [...new Set(rects.map(r => r[0]))].sort((a, b) => a - b);
    const ys = [...new Set(rects.map(r => r[1]))].sort((a, b) => b - a);   // y grows up: the top row first
    out.forEach((n, i) => { n.col = xs.indexOf(rects[i][0]); n.row = ys.indexOf(rects[i][1]); });
  } else {
    const w = Math.max(1, Math.ceil(Math.sqrt(out.length)));
    out.forEach((n, i) => { n.col = i % w; n.row = Math.floor(i / w); });
  }
  const cols = out.reduce((m, n) => Math.max(m, n.col + 1), 0), rows = out.reduce((m, n) => Math.max(m, n.row + 1), 0);
  return { nodes: out, cols, rows };
}

// The node a block belongs to (the cluster that is its ancestor, by id), or null for the periphery's blocks
// (DRAM channels, DMA engines, the NoC's ports).
function nodeOf(mesh, block) {
  let best = null;
  for (const n of mesh.nodes) if (block === n.id || block.startsWith(n.id + "/")) best = n;
  if (best) return best;
  // The L3 tile and the compute tile are the cluster's children in the tree, though their ids are not under it.
  for (const n of mesh.nodes) {
    if (n.l3 && (block === n.l3 || block.startsWith(n.l3 + "/"))) return n;
    if (n.cf && (block === n.cf || block.startsWith(n.cf + "/"))) return n;
  }
  return null;
}

// ---------------------------------------------------------------------- a node's stations
// A /stations response's stations for one node (by id), into the hierarchy's columns, and the rest (queues) apart.
// The periphery's stations (DRAM, and its request queues) are shown beside every node, since every node's tiles
// start and end there; a node's own stations beside its own only. So every station is in every node's layout or in
// exactly one's.
function columns(resp, mesh, node) {
  if (!resp || !Array.isArray(resp.stations)) throw new Error("the stations response has no stations");
  const cols = COLUMNS.map(c => ({ key: c.key, title: c.title, stations: [] })), others = [];
  for (const s of resp.stations) {
    const n = nodeOf(mesh, s.block);
    const c = COLUMNS.findIndex(x => x.match(s));
    if (n !== null && n.id !== node) continue;
    if (c < 0) others.push(s);
    else cols[c].stations.push(s);
  }
  for (const c of cols) c.stations.sort((a, b) => natural(a.block + "/" + a.id, b.block + "/" + b.id));
  return { columns: cols, others };
}

// A slot pool's slots at t: one cell a slot, its tile (or null, a free slot) and its state. A residency at a slot
// past the pool's stated capacity, or a second one at a slot, is kept, marked `over`: the view shows what the
// record holds, and the record's check (R1) is what refuses it. A pool with no stated capacity has a cell per tile.
function cells(st) {
  if (!st || st.kind !== "slot_pool") return null;
  const tiles = Array.isArray(st.tiles) ? st.tiles : [];
  const n = st.capacity && Number.isInteger(st.capacity.slots) && st.capacity.slots >= 0 ? st.capacity.slots : null;
  const out = n === null ? [] : Array.from({ length: n }, (_, i) => ({ slot: i, tile: null, over: false }));
  for (const r of tiles) {
    const c = n !== null && Number.isInteger(r.slot) && r.slot < n ? out[r.slot] : null;
    if (c && c.tile === null) c.tile = r;
    else out.push({ slot: r.slot, tile: r, over: n !== null });
  }
  return out;
}

// A station's fill at t: tiles held over its slots, or null when it holds no tiles the record lists.
function fill(st) {
  if (!st || st.kind !== "slot_pool" || !Array.isArray(st.tiles)) return null;
  const cap = st.capacity && Number.isInteger(st.capacity.slots) ? st.capacity.slots : null;
  const ready = st.tiles.filter(r => r.state === "ready").length;
  return { held: st.tiles.length, ready, filling: st.tiles.length - ready, capacity: cap,
           frac: cap ? st.tiles.length / cap : null };
}

// Every node's L3 and L2 fill at t, from one /stations response of the whole die: the mesh grid's bars. A node's
// L2 sums its L2 pools (a compute tile has one).
function meshFill(resp, mesh) {
  const out = new Map(mesh.nodes.map(n => [n.id, { l3: { held: 0, capacity: 0 }, l2: { held: 0, capacity: 0 } }]));
  for (const s of resp.stations) {
    if (s.kind !== "slot_pool") continue;
    const n = nodeOf(mesh, s.block), f = fill(s);
    if (!n || !f) continue;
    const k = s.block_kind === "l3_tile" ? "l3" : "l2", o = out.get(n.id)[k];
    o.held += f.held;
    o.capacity += f.capacity || 0;
  }
  return out;
}

// ---------------------------------------------------------------------- over the run
// A station's occupancy over the run, from its block's /xue response (own=1): per bin, the tiles held on average
// (occupancy over cycles, xue's N), and the most. Null bins (no cycles counted) are null, not zero.
function occupancy(resp) {
  const s = resp && resp.components;
  if (!s || !Array.isArray(s.cycles) || !Array.isArray(s.occupancy)) return null;
  const n = s.cycles.map((T, i) => (T > 0 ? s.occupancy[i] / T : null));
  const peak = n.reduce((m, v) => (v !== null && v > m ? v : m), 0);
  return { t0: resp.t0_ps, bin: resp.bin_width_ps, first: resp.first_bin, n, peak };
}

// ---------------------------------------------------------------------- values
// A /value response as a grid to draw: its values (clipped to `max` rows and columns), their range for the colour
// ramp, and what it is. No values: the response's note, which says why and names the flag that records them.
function valueGrid(resp, max) {
  max = max || 64;
  if (!resp || !Array.isArray(resp.values)) {
    return { values: null, note: (resp && resp.note) || "no values", tile: resp ? resp.tile_name : null };
  }
  const rows = resp.values.length, cols = rows ? resp.values[0].length : 0;
  const v = resp.values.slice(0, max).map(r => r.slice(0, max));
  let lo = Infinity, hi = -Infinity;
  for (const r of v) for (const x of r) if (Number.isFinite(x)) { if (x < lo) lo = x; if (x > hi) hi = x; }
  if (lo === Infinity) { lo = 0; hi = 0; }
  return { values: v, rows, cols, clipped: rows > max || cols > max, lo, hi, element: resp.element,
           tile: resp.tile_name, station: resp.station, step: resp.step, snapshot: resp.snapshot, note: resp.note };
}

// The event to ask a held tile's values by: the one that wrote it into the slot, else the one that read it last.
function valueEvent(tile) {
  if (!tile) return null;
  return tile.writer != null ? tile.writer : (tile.reader != null ? tile.reader : null);
}

// ---------------------------------------------------------------------- time and the URL
// The time t, kept inside the run [0, end], on a whole picosecond.
function clampT(t, end) {
  const x = Math.round(Number(t));
  return Number.isFinite(x) ? Math.max(0, Math.min(end, x)) : 0;
}

// The view's state in its URL (§3.7: a demo links to the moment it shows): ?run=&t=&node=&sel=&ev=.
function parseState(search) {
  const q = new URLSearchParams(search);
  const t = q.get("t"), ev = q.get("ev"), zoom = q.get("zoom");
  return { run: q.get("run"), t: t !== null && /^\d+$/.test(t) ? Number(t) : null, node: q.get("node"),
           sel: q.get("sel"), ev: ev !== null && /^\d+$/.test(ev) ? Number(ev) : null,
           zoom: ZOOMS.includes(zoom) ? zoom : "node" };
}
function stateQuery(s) {
  const q = new URLSearchParams();
  for (const k of ["run", "t", "node", "sel", "ev"])
    if (s[k] !== null && s[k] !== undefined && s[k] !== "") q.set(k, String(s[k]));
  if (s.zoom && s.zoom !== "node") q.set("zoom", s.zoom);   // the node is the default
  return "?" + q.toString();
}

// The station a selection names (`<block>/<resource>` or a slot, `<block>/slots[n]`), in a node's columns.
function findStation(cols, sel) {
  if (!sel) return null;
  const m = /^(.*)\/([A-Za-z_]\w*)(?:\[(\d+)\])?$/.exec(sel);
  if (!m) return null;
  for (const c of cols.columns.concat([{ stations: cols.others }]))
    for (const s of c.stations)
      if (s.block === m[1] && s.id === m[2]) return { station: s, slot: m[3] === undefined ? null : Number(m[3]) };
  return null;
}

// ---------------------------------------------------------------------- the chain (step 7)
// A /chain response (dir=both) as the panel lists it: its causes (hops < 0), nearest first, the event, and its effects
// (hops > 0), nearest first; each with the edges into it from the chain (gate, data/credit/order, the last gate).
// The chain is the server's: the Machine view's lens draws the same window, so the two cannot disagree.
function chainView(resp) {
  if (!resp || !resp.event) return null;
  const into = new Map();
  for (const c of resp.edges || []) {
    if (!into.has(c.to)) into.set(c.to, []);
    into.get(c.to).push(c);
  }
  const row = e => ({ event: e, hops: e.hops || 0, edges: into.get(e.id) || [] });
  const evs = (resp.events || []).filter(e => e.id !== resp.event.id);
  const by = (a, b) => Math.abs(a.hops) - Math.abs(b.hops) || a.t0_ps - b.t0_ps || a.id - b.id;
  const ids = [resp.event.id, ...evs.map(e => e.id)];
  return { event: row({ ...resp.event, hops: 0 }), causes: evs.filter(e => e.hops < 0).sort(by).map(row),
           effects: evs.filter(e => e.hops > 0).sort(by).map(row), ids, recorded: !!resp.causes,
           note: resp.note || null, truncated: !!resp.truncated };
}

// What a chain lights in a node's layout at t (§3.5: the rest dims): a slot whose tile the chain wrote or read, and
// its pool; a station whose block is a chain event's lane (the Streamer's lanes, the Combiner), or under it (a DMA
// engine's DRAM channel); the PE array of a node a chain STREAM ran on. And the nodes the chain ran on. A station is
// keyed `<block>/<id>`, a slot `<block>/<id>[n]`.
function lit(chain, resp, mesh) {
  const stations = new Set(), nodes = new Set();
  if (!chain) return { stations, nodes };
  const ids = new Set(chain.ids);
  const all = [chain.event, ...chain.causes, ...chain.effects].map(r => r.event);
  const lanes = new Set(all.map(e => e.lane)), streamed = new Set();
  for (const e of all) {
    const n = nodeOf(mesh, e.lane);
    if (n) nodes.add(n.id);
    if (e.kind === "STREAM" && n) streamed.add(n.id);
  }
  for (const s of (resp && resp.stations) || []) {
    const key = s.block + "/" + s.id;
    for (const r of s.tiles || []) {
      if (ids.has(r.writer) || ids.has(r.reader)) { stations.add(key); stations.add(key + "[" + r.slot + "]"); }
    }
    if (s.kind === "slot_pool") continue;   // a pool is lit by its tiles, never by a mover beside it
    for (const l of lanes) if (s.block === l || s.block.startsWith(l + "/")) stations.add(key);
    const n = nodeOf(mesh, s.block);
    if (s.kind === "pe_grid" && n && streamed.has(n.id)) stations.add(key);
  }
  return { stations, nodes };
}

// The event the chain panel follows: the one named (`ev`), else the selected slot's tile's writer (valueEvent).
function focusEvent(ev, tile) {
  return Number.isInteger(ev) ? ev : valueEvent(tile);
}

// ---------------------------------------------------------------------- playback (step 8, §3.7)
// The clock is L-CA's, in ps. Play advances t by `speed` ps of the run each second of the wall; a step by action goes
// to the next event's start (the program's actions, as the machine began them), and a step by clock to the next edge
// of the clock domain in view.
const SPEEDS = [[1e3, "1 ns/s"], [1e4, "10 ns/s"], [1e5, "100 ns/s"], [1e6, "1 µs/s"], [1e7, "10 µs/s"]];
const ZOOMS = ["mesh", "node", "array"];

// The action marks: every event's start, sorted, once each (a parsed .dflow record's events, MeshRecord.parse).
function marks(R) {
  const E = R.events, out = [];
  for (let e = 0; e < E.rows; e++) out.push(E.cycle[e]);
  out.sort((a, b) => a - b);
  return out.filter((t, i) => i === 0 || t !== out[i - 1]);
}
// The first mark after t, and the last before it; null past the ends.
function nextMark(m, t) {
  let lo = 0, hi = m.length;
  while (lo < hi) { const k = (lo + hi) >> 1; if (m[k] <= t) lo = k + 1; else hi = k; }
  return lo < m.length ? m[lo] : null;
}
function prevMark(m, t) {
  let lo = 0, hi = m.length;
  while (lo < hi) { const k = (lo + hi) >> 1; if (m[k] < t) lo = k + 1; else hi = k; }
  return lo > 0 ? m[lo - 1] : null;
}
// The clock domain's next edge after t, and its last before t (never before 0). Edges are at whole periods, each
// rounded to the whole ps the view's time lands on, so a step always moves even when the period is not whole.
function edgeAt(k, period) { return Math.round(k * period); }
function nextEdge(t, period) {
  let k = Math.max(0, Math.floor(t / period));
  while (edgeAt(k, period) <= t) k++;
  return edgeAt(k, period);
}
function prevEdge(t, period) {
  let k = Math.ceil(t / period);
  while (k > 0 && edgeAt(k, period) >= t) k--;
  return Math.max(0, edgeAt(k, period));
}

// One frame of play: t advanced by `ms` of the wall at `speed`, held at the run's end (done there).
function advance(t, ms, speed, end) {
  const x = t + speed * ms / 1000;
  return x >= end ? { t: end, done: true } : { t: x, done: false };
}

const Stations = { COLUMNS, natural, nodes, nodeOf, columns, cells, fill, meshFill, occupancy, valueGrid, valueEvent,
                   clampT, parseState, stateQuery, findStation, chainView, lit, focusEvent,
                   SPEEDS, ZOOMS, marks, nextMark, prevMark, nextEdge, prevEdge, advance };
root.Stations = Stations;
if (typeof module !== "undefined" && module.exports) module.exports = Stations;
})(typeof window !== "undefined" ? window : globalThis);
