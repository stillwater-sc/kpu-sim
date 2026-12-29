// ============================================================================
// tools/visualization/machine/machine.js
// The Machine view's logic (docs/plans/debug-server-hierarchy-views.md §3.4, step 5): the hierarchy
// timeline's rows, the resource card's numbers, the time axis, and the layout of state runs and
// transactions. No drawing and no fetching here: the page (index.html) does those, and the view's
// tests (test_viewer.py) run this file under Node against the server's own windows.
//
// It reads only what the debug server's windowed API returns (kpu_debug/machine.py):
//   /api/runs/<run>/tree                  -> Machine.tree(resp)
//   /api/runs/<run>/xue?node=&t0=&t1=&bins=&own=   -> Machine.total(resp), Machine.strip(resp)
//   /api/runs/<run>/states?...            -> Machine.stateRects(...)
//   /api/runs/<run>/events?...            -> Machine.packLanes(...), Machine.histogram(...)
//   /api/runs/<run>/compare?with=<run>    -> Machine.diffHistogram(...), Machine.mergeCompare(...)
//
// COUNTS, NEVER RATES. Every statistic here is computed from summed counts (Machine.laws): a
// window's or a subtree's U is its summed busy over its summed cycles, never a mean of U's. A
// layer's row (the "by layer" order) sums its members' counts the same way. Components and links
// are kept apart, as the server keeps them.
//
// KPU terms: buffers, credits, tokens and slots. Nothing here says hit, miss or evict.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
(function (root) {
"use strict";

const COUNTS = ["cycles", "arrivals", "completions", "busy", "idle", "stall0", "stall1", "stall2", "stall3",
                "stall4", "occupancy"];
const STALLS = 5;

// The pipeline ladder, DRAM -> L3 -> L2 -> L1 -> CF, as block kinds: the "by layer" order's layers.
// A kind not named here comes after them, in the order the record first uses it.
const LAYERS = [
  ["dram_channel", "DRAM channels"], ["dma_port", "DMA ports"], ["dma_engine", "DMA engines"],
  ["ring_stop", "periphery ring stops"], ["l3_tile", "L3 tiles"], ["receive_port", "receive ports"],
  ["block_mover", "BlockMovers"], ["mover_port", "mover ports"], ["l2", "L2"], ["streamer", "Streamers"],
  ["pe_array", "PE arrays"], ["combiner", "Combiners"], ["link", "links"]];

// ---------------------------------------------------------------------- the tree
// The /tree response as a walkable tree: byId, kids (each block's children, in the record's order),
// roots, and each block's depth. Refuses a response it cannot walk (a parent missing, a cycle).
function tree(resp) {
  if (!resp || !Array.isArray(resp.blocks)) throw new Error("the tree response has no blocks");
  const byId = new Map(), kids = new Map();
  for (const b of resp.blocks) {
    if (!b || typeof b.id !== "string") throw new Error("a block without an id");
    if (byId.has(b.id)) throw new Error("a duplicate block " + b.id);
    byId.set(b.id, b);
    kids.set(b.id, []);
  }
  const roots = [];
  for (const b of resp.blocks) {
    // A parent the response does not hold makes a root, as the server's tree() does.
    if (b.parent == null || !byId.has(b.parent)) roots.push(b.id);
    else kids.get(b.parent).push(b.id);
  }
  const depth = new Map(), order = [];
  const todo = roots.slice().reverse().map(id => [id, 0]);
  while (todo.length) {
    const [id, d] = todo.pop();
    if (depth.has(id)) throw new Error("a cycle of parents at " + id);
    depth.set(id, d);
    order.push(id);
    const k = kids.get(id);
    for (let i = k.length - 1; i >= 0; i--) todo.push([k[i], d + 1]);
  }
  if (order.length !== byId.size) throw new Error("blocks no root reaches (a cycle of parents)");
  return { resp, byId, kids, roots, depth, order, stalls: resp.stalls || [], domains: resp.domains || [],
           bin_ps: resp.bin_ps, end_ps: resp.end_ps };
}

function isLink(T, id) { return T.byId.get(id).kind === "link"; }
function owns(T, id) { const r = T.byId.get(id).resources; return Array.isArray(r) && r.length > 0; }

// A block's children shown in the timeline: links only when `links` is set.
function shownKids(T, id, links) { return T.kids.get(id).filter(k => links || !isLink(T, k)); }

// Whether a block's subtree holds any resource (so its row has something to draw).
function live(T) {
  if (T._live) return T._live;
  const out = new Set();
  for (let i = T.order.length - 1; i >= 0; i--) {
    const id = T.order[i];
    if (owns(T, id) || T.kids.get(id).some(k => out.has(k))) out.add(id);
  }
  return (T._live = out);
}

// THE ROWS. Each row: { key, id (a block, or null for a layer), label, depth, kids (whether it
// folds), open, self (the open block's own-resources row), members (a layer's blocks) }.
//
// By place: the tree, depth first. A folded row draws its subtree rolled up. An open block that
// owns resources gets a "self" row first, drawing only its own (the server's own=1), so its
// subtree's rows below it never count twice. Blocks whose subtree holds no resource are left out.
function rowsByPlace(T, open, opts) {
  const links = !!(opts && opts.links), L = live(T), rows = [];
  const walk = (id, d) => {
    if (!L.has(id)) return;
    const b = T.byId.get(id), k = shownKids(T, id, links).filter(x => L.has(x));
    const isOpen = k.length > 0 && open.has(id);
    rows.push({ key: id, id, label: label(b), depth: d, kids: k.length > 0, open: isOpen, self: false });
    if (!isOpen) return;
    if (owns(T, id)) rows.push({ key: id + "#self", id, label: (b.label || leaf(id)) + " (own)", depth: d + 1,
                                 kids: false, open: false, self: true });
    for (const c of k) walk(c, d + 1);
  };
  for (const r of T.roots) walk(r, 0);
  return rows;
}

// By layer: one group per block kind that owns resources, in the pipeline's order (LAYERS); a
// group's members are its kind's resource-owning blocks, by id in natural order. A folded group
// draws its members' counts summed; open, each member is a row of its own (its own resources).
function layers(T, opts) {
  const links = !!(opts && opts.links), groups = new Map();
  for (const id of T.order) {
    const b = T.byId.get(id);
    if (!owns(T, id) || (!links && b.kind === "link")) continue;
    if (!groups.has(b.kind)) groups.set(b.kind, []);
    groups.get(b.kind).push(id);
  }
  const rank = new Map(LAYERS.map(([k], i) => [k, i]));
  const names = new Map(LAYERS);
  const kinds = [...groups.keys()].sort((a, b) => (rank.has(a) ? rank.get(a) : 1e9) - (rank.has(b) ? rank.get(b) : 1e9));
  return kinds.map(k => ({ kind: k, name: names.get(k) || k, members: groups.get(k).sort(natural) }));
}

function rowsByLayer(T, open, opts) {
  const rows = [];
  for (const g of layers(T, opts)) {
    const key = "layer:" + g.kind, isOpen = open.has(key);
    rows.push({ key, id: null, label: g.name + " (" + g.members.length + ")", depth: 0, kids: true,
                open: isOpen, self: false, members: g.members });
    if (isOpen)
      for (const id of g.members)
        rows.push({ key: key + "/" + id, id, label: shortId(T, id), depth: 1, kids: false, open: false, self: true });
  }
  return rows;
}

function label(b) { return b.label || leaf(b.id); }
function leaf(id) { const i = id.lastIndexOf("/"); return i < 0 ? id : id.slice(i + 1); }
// A block's id without the first segment (the machine's name): "l3[0]/bm[1]".
function shortId(T, id) { const i = id.indexOf("/"); return i < 0 ? id : id.slice(i + 1); }

// Natural order: "bm[2]" before "bm[10]".
function natural(a, b) {
  const re = /(\d+)|(\D+)/g, x = String(a).match(re) || [], y = String(b).match(re) || [];
  for (let i = 0; i < Math.min(x.length, y.length); i++) {
    if (x[i] === y[i]) continue;
    const p = /^\d/.test(x[i]) && /^\d/.test(y[i]);
    return p ? Number(x[i]) - Number(y[i]) : (x[i] < y[i] ? -1 : 1);
  }
  return x.length - y.length;
}

// The server queries a row needs: [{ node, own }]. A layer's row sums its members' own windows.
function queries(row) {
  if (row.members) return row.members.map(id => ({ node: id, own: true }));
  return [{ node: row.id, own: !!row.self }];
}

// ---------------------------------------------------------------------- the counts and the laws
function zero() { const o = {}; for (const c of COUNTS) o[c] = 0; return o; }

// The summed counts of an /xue response's `part` ("components" or "links"), over all its bins.
function total(resp, part) {
  const s = resp[part || "components"], o = zero();
  if (!s) return o;
  for (const c of COUNTS) { const v = s[c]; if (v) for (let i = 0; i < v.length; i++) o[c] += v[i]; }
  return o;
}

// What a children table measures a child by, from its /xue response: its components' counts, or a
// link-only child's links' counts (when links are shown), or null when it counted nothing.
function childCounts(resp) {
  if (resp.n_components) return total(resp, "components");
  if (resp.n_links) return total(resp, "links");
  return null;
}

// The summed counts of several: a layer's members, or several windows.
function add(...xs) {
  const o = zero();
  for (const x of xs) if (x) for (const c of COUNTS) o[c] += x[c] || 0;
  return o;
}

// The sum of several /xue responses' series (the same window and level), bin by bin: a layer's strip.
function addSeries(resps, part) {
  if (!resps.length) return null;
  const n = resps[0][part || "components"].cycles.length, out = {};
  for (const c of COUNTS) out[c] = new Array(n).fill(0);
  for (const r of resps) {
    const s = r[part || "components"];
    if (s.cycles.length !== n) throw new Error("series of different lengths cannot be summed");
    for (const c of COUNTS) for (let i = 0; i < n; i++) out[c][i] += s[c][i];
  }
  return { ...resps[0], [part || "components"]: out };
}

// The operational laws from counts (docs/xue-observation-architecture.md). T is the counted cycles,
// summed over the resources: for a subtree, X and N are per resource-cycle, and U the share of its
// resources' cycles spent busy. Null where the denominator is zero.
function laws(c) {
  const T = c.cycles, C = c.completions, B = c.busy, Q = c.occupancy;
  const div = (a, b) => (b > 0 ? a / b : null);
  const stalled = c.stall0 + c.stall1 + c.stall2 + c.stall3 + c.stall4;
  return { T, A: c.arrivals, C, B, Q, X: div(C, T), U: div(B, T), S: div(B, C), N: div(Q, T), R: div(Q, C),
           busy: div(B, T), idle: div(c.idle, T), stalled: div(stalled, T),
           stall: [0, 1, 2, 3, 4].map(k => div(c["stall" + k], T)) };
}

// The stall cause that dominates (its index), or -1 when nothing stalled.
function dominant(c) {
  let best = -1, v = 0;
  for (let k = 0; k < STALLS; k++) if (c["stall" + k] > v) { v = c["stall" + k]; best = k; }
  return best;
}

// A folded row's strip: per bin, U (busy over cycles, 0 when nothing counted) and the dominant stall
// cause's index, with its share of the bin's cycles.
function strip(resp, part) {
  const s = resp[part || "components"], n = s.cycles.length, out = [];
  for (let i = 0; i < n; i++) {
    const T = s.cycles[i];
    let best = -1, v = 0;
    for (let k = 0; k < STALLS; k++) if (s["stall" + k][i] > v) { v = s["stall" + k][i]; best = k; }
    out.push({ u: T > 0 ? s.busy[i] / T : 0, cause: best, stalled: T > 0 ? v / T : 0, counted: T > 0 });
  }
  return out;
}

// ---------------------------------------------------------------------- the time axis
// A window [t0, t1) in picoseconds drawn over `width` pixels. Zoom and pan keep it inside the run
// [0, end] and no narrower than `min` picoseconds.
function axis(t0, t1, width) {
  return { t0, t1, width, x: t => (t - t0) / (t1 - t0) * width, t: x => t0 + x / width * (t1 - t0) };
}

function clampWindow(t0, t1, end, min) {
  // The span is at least `min` and at most the run: a run shorter than `min` is shown whole.
  const span = Math.min(end, Math.max(min, t1 - t0));
  t0 = Math.max(0, Math.min(t0, end - span));
  return [Math.round(t0), Math.round(t0 + span)];
}

// Zoom by `factor` (< 1 in, > 1 out) about time `at`.
function zoom(w, at, factor, end, min) {
  return clampWindow(at - (at - w[0]) * factor, at + (w[1] - at) * factor, end, min);
}

function pan(w, dt, end, min) { return clampWindow(w[0] + dt, w[1] + dt, end, min); }

// A domain's ruler over [t0, t1): its cycle ticks, about `target` of them, at a 1-2-5 step in cycles.
function ticks(t0, t1, period, target) {
  const cycles = (t1 - t0) / period;
  if (!(cycles > 0)) return { step: 0, ticks: [] };
  const raw = cycles / Math.max(1, target), p = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 5, 10].map(m => m * p).find(s => s >= raw) || 10 * p;
  const k = Math.max(1, Math.round(step)), out = [];
  for (let c = Math.ceil(t0 / period / k) * k; c * period < t1; c += k) out.push({ cycle: c, t: c * period });
  return { step: k, ticks: out };
}

// The bins a row asks for: about one per two pixels, bounded as the server bounds them.
function binsFor(width) { return Math.max(1, Math.min(100000, Math.floor(width / 2))); }

// The bins the card asks for, to sum: enough that the server's widening of the window to whole bins
// is at most two of them. The server takes the coarsest level giving at least that many bins over
// the window, and a window straddles up to two partial bins at its ends: so a window of at most
// CARD_BINS base bins asks for its base bins plus two, which only level 0 can give (exact to the
// base bin), and a wider one is covered to within 2 / CARD_BINS of its span. (Asking for its base
// bins alone, a narrow window straddling a boundary, [3800, 4200) in 1000 ps bins, asked for one
// bin, and the coarsest level's one bin is the whole run.)
const CARD_BINS = 4096;
function cardBins(w, bin_ps) {
  const base = Math.ceil((w[1] - w[0]) / bin_ps);
  return Math.max(1, base > CARD_BINS ? CARD_BINS : base + 2);
}

// Whether a row draws its state runs and transactions rather than its rolled-up strip: a row of one
// block's own resources (not a layer, not a folded subtree), in a window narrow enough, of a run that
// recorded state runs or transactions. A run with neither draws the strip at every zoom.
//
// A link's row keeps its strip: the state runs are components' only, so its detail would be blank.
//
// A run whose state runs cover only part of it (the recorder's window, tree's states_span) draws the
// strip for a window reaching outside that part: the strip has its counts, the state runs don't.
function drawsDetail(row, w, T, maxBins) {
  const b = row.id != null && T.byId ? T.byId.get(row.id) : null;
  if (b && b.kind === "link") return false;
  if (row.members || (row.kids && !row.self) || !detailed(w, T.bin_ps, maxBins)) return false;
  if (T.resp.has_states) {
    const sp = T.resp.states_span;
    return !Array.isArray(sp) || (w[0] >= sp[0] && w[1] <= sp[1]);
  }
  return !!T.resp.has_events;
}

// The page's requests: at most `limit` in flight, in order. A request made `droppable` belongs to
// one paint: once a later paint has begun (next()), a droppable request still queued is not sent,
// and its promise rejects with Machine.STALE, which callers ignore (it is no error). Asking for a
// queued URL again in the current paint keeps it; a request that is not droppable (the card's) is
// always sent. `fetchJson(url)` returns a promise of the JSON.
const STALE = new Error("a request a later paint no longer needs");
function requests(fetchJson, limit) {
  const cache = new Map(), queued = new Map(), waiting = [];
  let inflight = 0, gen = 0;
  const pump = () => {
    while (inflight < limit && waiting.length) {
      const j = waiting.shift();
      queued.delete(j.url);
      if (j.droppable && j.gen !== gen) { cache.delete(j.url); j.reject(STALE); continue; }
      inflight++;
      Promise.resolve().then(() => fetchJson(j.url)).then(j.resolve, j.reject)
        .finally(() => { inflight--; pump(); });
    }
  };
  return {
    get(url, droppable) {
      const q = queued.get(url);
      if (q) { if (!droppable) q.droppable = false; q.gen = gen; }
      if (cache.has(url)) return cache.get(url);
      let job;
      const p = new Promise((resolve, reject) => { job = { url, resolve, reject, droppable: !!droppable, gen }; });
      waiting.push(job);
      queued.set(url, job);
      cache.set(url, p);
      if (cache.size > 4000) cache.delete(cache.keys().next().value);
      p.catch(() => { if (cache.get(url) === p) cache.delete(url); });   // an error is not kept
      pump();
      return p;
    },
    next() { gen++; },
    get queued() { return waiting.length; },
    get inflight() { return inflight; },
  };
}

// The window a card's /xue responses cover, widened to whole bins: [the least t0_ps, the greatest
// t1_ps]. The card shows it, and asks for its transactions over it, so the histogram counts what
// the numbers above it count.
function covered(resps) {
  return [Math.min(...resps.map(r => r.t0_ps)), Math.max(...resps.map(r => r.t1_ps))];
}

// Whether a window is narrow enough to draw state runs and transactions, not the rolled-up strip:
// at most `maxBins` base bins.
function detailed(w, bin_ps, maxBins) { return (w[1] - w[0]) <= bin_ps * maxBins; }

// ---------------------------------------------------------------------- state runs and spans
// A resource's state runs (rows of [resource, from_ps, to_ps, cycles, state, cause]) as pixel
// rectangles over `ax`, clipped to it; runs narrower than a pixel merge into their neighbour of the
// same state, so a million-cycle window draws a few hundred rectangles at most.
function stateRects(rows, ax) {
  const out = [];
  for (const r of rows) {
    const x0 = Math.max(0, ax.x(r[1])), x1 = Math.min(ax.width, ax.x(r[2]));
    if (x1 <= x0) continue;
    const last = out[out.length - 1];
    if (last && last.state === r[4] && last.cause === r[5] && x0 - last.x1 < 1) { last.x1 = x1; continue; }
    out.push({ x0, x1, state: r[4], cause: r[5], resource: r[0] });
  }
  return out;
}

// Transactions packed into sub-lanes so that none overlap: greedy by start, each into the first
// sub-lane free by then. An instant (t0 == t1) takes a sliver. Returns { lanes, placed: [{e, lane}] }.
function packLanes(events) {
  const ends = [], placed = [];
  const sorted = events.slice().sort((a, b) => a.t0_ps - b.t0_ps || a.t1_ps - b.t1_ps || a.id - b.id);
  for (const e of sorted) {
    let k = ends.findIndex(t => t <= e.t0_ps);   // an instant holds its lane for one picosecond
    if (k < 0) { k = ends.length; ends.push(0); }
    ends[k] = Math.max(e.t1_ps, e.t0_ps + 1);
    placed.push({ e, lane: k });
  }
  return { lanes: ends.length, placed };
}

// The sub-lanes a row has room for: `lanes` packed sub-lanes in `height` pixels, each at least
// `minH` tall. When they don't all fit, the last shown sub-lane also holds the ones past it (drawn
// over each other, so every transaction is still drawn and can be pointed at), and `folded` says
// how many sub-lanes were folded into it, for the row's marker. lane(k) is sub-lane k's row.
function laneLayout(lanes, height, minH) {
  const shown = Math.max(1, Math.min(lanes, Math.floor(height / minH)));
  return { shown, h: height / shown, folded: lanes - shown, lane: k => Math.min(k, shown - 1) };
}

// A latency histogram of transactions: power-of-two buckets of their durations in `period`
// picoseconds (a domain's cycle). Bucket k holds durations in [2^(k-1), 2^k) cycles; bucket 0 the
// instants and durations under one cycle.
function histogram(events, period) {
  const counts = [];
  for (const e of events) {
    const c = (e.t1_ps - e.t0_ps) / period;
    const k = c < 1 ? 0 : Math.floor(Math.log2(c)) + 1;
    while (counts.length <= k) counts.push(0);
    counts[k]++;
  }
  return counts.map((n, k) => ({ lo: k === 0 ? 0 : Math.pow(2, k - 1), hi: Math.pow(2, k), n }));
}

// ---------------------------------------------------------------------- the card's children table
// Rows of { id, label, ...laws(counts) } for a block's children, given each child's counts, sorted
// by `key` ("U", "X", "stall2", ...), descending, nulls last; ties by id.
function childTable(T, id, countsOf, key, opts) {
  const links = !!(opts && opts.links);
  const rows = shownKids(T, id, links).filter(k => live(T).has(k)).map(k => {
    const c = countsOf(k), l = c ? laws(c) : null;
    return { id: k, label: label(T.byId.get(k)), counts: c, laws: l };
  });
  const val = r => {
    if (!r.laws) return null;
    if (/^stall\d$/.test(key)) return r.laws.stall[Number(key[5])];
    return r.laws[key];
  };
  return rows.sort((a, b) => {
    const x = val(a), y = val(b);
    if (x === y) return natural(a.id, b.id);
    if (x === null) return 1;
    if (y === null) return -1;
    return y - x;
  });
}

// ---------------------------------------------------------------------- selecting a block
// What the timeline opens to show block `id`, and the row it selects: { open: [keys], key }. By
// place: its ancestors (up to the first the tree lacks: a block whose parent is absent is a root).
// By layer: its kind's layer, when the block owns resources (it has a member row); a block that owns
// none has no row by layer, and `key` is null (the page shows it by place).
//
// opts.own (the lens stepping to a transaction on the block's lane): by place, a block that owns
// resources and has children shown is opened too, and its own row ("<id>#self") selected, the row
// that draws its transactions. opts.links: whether links are shown (they count as children).
//
// A link has a row only while links are shown: for a link, the reply carries `links: true`, and the
// caller shows links (#691: the lens stepped onto a link lane and selected a row that wasn't drawn).
function revealKeys(T, id, order, opts) {
  const b = T.byId.get(id);
  if (!b) return { open: [], key: null };
  if (b.kind === "link" && !(opts && opts.links)) {
    return { ...revealKeys(T, id, order, { ...(opts || {}), links: true }), links: true };
  }
  if (order === "layer") {
    if (!owns(T, id)) return { open: [], key: null };
    return { open: ["layer:" + b.kind], key: "layer:" + b.kind + "/" + id };
  }
  const open = [];
  for (let p = b.parent; p != null && T.byId.has(p); p = T.byId.get(p).parent) open.push(p);
  const links = !!(opts && opts.links);
  if (opts && opts.own && owns(T, id) && shownKids(T, id, links).some(k => live(T).has(k))) {
    open.push(id);
    return { open, key: id + "#self" };
  }
  return { open, key: id };
}

// ---------------------------------------------------------------------- the XUE map
// The statistics a block can be coloured by, from its counts over the window: [key, label]. U and
// each stall cause are shares of its cycles; X and N are per cycle (no capacity is recorded, so the
// map scales them to the largest shown).
function mapStats(stalls) {
  return [["U", "U (busy share)"], ["X", "X (completions per cycle)"], ["N", "N (occupancy per cycle)"]]
    .concat((stalls || []).map((s, k) => ["stall" + k, "stalled: " + s]));
}

// A statistic of counts given as a list in COUNTS' order (the /totals reply) or an object. Null when
// nothing was counted.
function statValue(c, stat) {
  if (!c) return null;
  const o = Array.isArray(c) ? Object.fromEntries(COUNTS.map((k, i) => [k, c[i]])) : c;
  if (!(o.cycles > 0)) return null;
  if (stat === "U") return o.busy / o.cycles;
  if (stat === "X") return o.completions / o.cycles;
  if (stat === "N") return o.occupancy / o.cycles;
  const m = /^stall(\d)$/.exec(stat);
  if (m) return o["stall" + m[1]] / o.cycles;
  throw new Error("no statistic " + stat);
}

// Whether a statistic is a share (0..1, drawn against 1) or a rate (drawn against the largest shown).
function isShare(stat) { return stat === "U" || /^stall\d$/.test(stat); }

// A colour between two "#rrggbb" ends, at t in [0, 1] (clamped); null for a value that is null.
function ramp(lo, hi, t) {
  if (t === null || t === undefined || Number.isNaN(t)) return null;
  t = Math.max(0, Math.min(1, t));
  const p = x => [1, 3, 5].map(i => parseInt(x.slice(i, i + 2), 16));
  const a = p(lo), b = p(hi);
  return "#" + a.map((v, i) => Math.round(v + (b[i] - v) * t).toString(16).padStart(2, "0")).join("");
}

// A block's rect, when it is one the map can draw: [x, y, w, h], finite, w and h positive.
function rectOf(b) {
  const r = b && b.rect;
  return Array.isArray(r) && r.length === 4 && r.every(Number.isFinite) && r[2] > 0 && r[3] > 0 ? r : null;
}

// The map's blocks: those with a drawable rect, down to `depth`, parents before children (so a child
// is drawn over its parent), links left out. A block is `filled` (coloured by its statistic) when it
// is at `depth` or has no drawn child; the others are drawn as outlines, so each place on the die is
// coloured once, by its deepest drawn block. And the frame: the drawn rects' bounds.
function mapBlocks(T, depth) {
  const out = [];
  for (const id of T.order) {
    const b = T.byId.get(id), r = rectOf(b);
    if (!r || b.kind === "link" || T.depth.get(id) > depth) continue;
    out.push({ id, rect: r, depth: T.depth.get(id), kind: b.kind });
  }
  // Filled: no drawn block anywhere below it, not only among its children; a drawn block under a
  // block without a rect would otherwise leave its drawn ancestor filled too, and those places
  // coloured twice (#691).
  const drawn = new Set(out.map(o => o.id)), below = new Set();
  for (let i = T.order.length - 1; i >= 0; i--) {
    const id = T.order[i];
    if (T.kids.get(id).some(k => drawn.has(k) || below.has(k))) below.add(id);
  }
  for (const o of out) o.filled = !below.has(o.id);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const o of out) {
    x0 = Math.min(x0, o.rect[0]); y0 = Math.min(y0, o.rect[1]);
    x1 = Math.max(x1, o.rect[0] + o.rect[2]); y1 = Math.max(y1, o.rect[1] + o.rect[3]);
  }
  return { blocks: out, frame: out.length ? [x0, y0, x1 - x0, y1 - y0] : null };
}

// The map's transform: the frame fitted into W x H pixels, aspect kept, centred, y up (the floorplan
// viewer's convention). Returns { s, box(rect) -> [x, y, w, h] in pixels }.
function fit(frame, W, H, pad) {
  pad = pad || 0;
  const s = Math.min((W - 2 * pad) / frame[2], (H - 2 * pad) / frame[3]);
  const ox = (W - frame[2] * s) / 2, oy = (H - frame[3] * s) / 2;
  return { s, box: r => [ox + (r[0] - frame[0]) * s, oy + (frame[1] + frame[3] - r[1] - r[3]) * s, r[2] * s, r[3] * s] };
}

// A treemap of the tree, for a record without a floorplan: slice and dice, by depth, each block's
// area its subtree's share of `size(id)` (at least one unit, so an idle block still shows). Returns
// { id: [x, y, w, h] } in pixels, down to `depth`, links left out.
function treemap(T, size, W, H, depth) {
  const out = {}, weight = new Map();
  for (let i = T.order.length - 1; i >= 0; i--) {
    const id = T.order[i];
    if (T.byId.get(id).kind === "link") { weight.set(id, 0); continue; }
    const k = T.kids.get(id).reduce((a, c) => a + weight.get(c), 0);
    weight.set(id, Math.max(1, size(id) || 0, k));
  }
  const lay = (ids, x, y, w, h, d) => {
    const tot = ids.reduce((a, id) => a + weight.get(id), 0);
    if (!tot) return;
    let at = 0;
    for (const id of ids) {
      if (!weight.get(id)) continue;
      const f = weight.get(id) / tot;
      const r = d % 2 === 0 ? [x + at * w, y, f * w, h] : [x, y + at * h, w, f * h];
      at += f;
      out[id] = r;
      if (d < depth) {
        const inset = Math.min(3, r[2] / 8, r[3] / 8);
        const head = d < 2 && r[3] > 36 ? 12 : 0;   // room for a label, when there is room
        lay(T.kids.get(id), r[0] + inset, r[1] + inset + head, Math.max(0, r[2] - 2 * inset),
            Math.max(0, r[3] - 2 * inset - head), d + 1);
      }
    }
  };
  lay(T.roots, 0, 0, W, H, 0);
  return out;
}

// ---------------------------------------------------------------------- the flow lens
// One transaction's story from the server's /flow reply, and its causes from /chain (#1023 step 4c):
// every event in it once, by start time, with its role: "selected", "ancestor" (its parents),
// "child", "cause" (an event whose cause edges, walked back, reach it), "effect" (one it reaches
// forward), "step" (the other events of its program step) or "tile" (its tile's other
// transactions). An event in two roles takes the first of these.
const ROLES = ["selected", "ancestor", "child", "cause", "effect", "step", "tile"];
function lensChain(f, c) {
  const by = new Map();
  const put = (e, role) => { if (e && !by.has(e.id)) by.set(e.id, { ...e, role }); };
  put(f.event, "selected");
  for (const e of f.ancestors || []) put(e, "ancestor");
  for (const e of f.children || []) put(e, "child");
  for (const e of (c && c.events) || []) put(e, e.hops < 0 ? "cause" : "effect");   // hops 0: the selected one, put
  for (const e of f.joined || []) put(e, "step");
  for (const e of f.tile_events || []) put(e, "tile");
  return [...by.values()].sort((a, b) => a.t0_ps - b.t0_ps || a.t1_ps - b.t1_ps || a.id - b.id);
}

// The chain's path over the map: its lanes (blocks) in time order, a lane repeated back to back
// once, and only lanes the map has a box for. [{ id, events: [ids] }].
function lensPath(chain, hasBox) {
  const out = [];
  for (const e of chain) {
    if (!hasBox(e.lane)) continue;
    const last = out[out.length - 1];
    if (last && last.id === e.lane) last.events.push(e.id);
    else out.push({ id: e.lane, events: [e.id] });
  }
  return out;
}

// The chain's cause edges as arrows over the timeline: each edge whose two events are both drawn
// (`boxes`: event id -> its box { x0, x1, y0, y1 }) and not in `done` (edge keys already drawn),
// from the cause's end to the waiter's start, at each box's middle. An edge into the same event it
// leaves has no arrow. [{ key, from, to, x0, y0, x1, y1, kind, gate, last }].
// A stand-in end (laneBoxes) on the same side outside the window as the other end has no arrow: it
// would run along the window's edge.
function edgeKey(c) { return c.from + ">" + c.to + ":" + c.gate; }
function causeArrows(edges, boxes, done) {
  const out = [];
  for (const c of edges || []) {
    const k = edgeKey(c), a = boxes.get(c.from), b = boxes.get(c.to);
    if (!a || !b || c.from === c.to || (done && done.has(k))) continue;
    if (a.side && a.side === b.side) continue;
    out.push({ key: k, from: c.from, to: c.to, x0: a.x1, y0: (a.y0 + a.y1) / 2, x1: b.x0, y1: (b.y0 + b.y1) / 2,
               kind: c.kind, gate: c.gate, last: !!c.last });
  }
  return out;
}

// The row that draws a lane (a block id): the row of the lane itself (an open block's "self" row,
// which draws its own transactions, over its header), else of its nearest ancestor
// shown (a folded block draws its subtree rolled up), else the folded layer row whose members hold
// it or an ancestor of it. { i, own }: the row's index (-1 when no row draws it: a lane outside the
// tree, a block left out), and whether it is the lane's own row, which draws its transactions.
function laneRow(T, rows, lane) {
  const at = new Map();
  rows.forEach((r, i) => {
    if (r.id != null && (r.self || !at.has(r.id))) at.set(r.id, i);   // an open owner's own row draws its transactions
    if (r.members && !r.open) for (const m of r.members) if (!at.has(m)) at.set(m, i);
  });
  for (let id = lane; id != null; id = T.byId.has(id) ? T.byId.get(id).parent : null)
    if (at.has(id)) return { i: at.get(id), own: id === lane && !rows[at.get(id)].members };
  return { i: -1, own: false };
}

// The boxes the lens's arrows join: each drawn event's own box (`drawn`), and for each chain event
// not drawn, a stand-in: a thin box at the middle of the row that draws its lane (`rowSpan(lane)`:
// [y0, y1, own], or null for none), over its time (`x(t)`: px), clamped to the track [lo, hi]. A
// stand-in before the window `w` is at its left edge (`side` -1), after it at its right (1), by the
// times and the server's rule for the window [w0, w1) (machine.py's _overlaps: an instant at w0 is
// in it), not by pixels, which round. So a cause in a folded block, or out of the window, still has
// its arrow. An event in the window on a row that draws its own transactions (`own`) gets none: that
// row draws its box once its window arrives, and an arrow drawn to a stand-in meanwhile would stay
// beside the real one. Map id -> box.
function windowSide(e, w) {
  const a = e.t0_ps, b = e.t1_ps;
  return b < w[0] || (b === w[0] && a !== b) ? -1 : a >= w[1] ? 1 : 0;
}
function laneBoxes(chain, drawn, rowSpan, x, lo, hi, w) {
  const out = new Map(drawn);
  for (const e of chain || []) {
    if (out.has(e.id)) continue;
    const span = rowSpan(e.lane);
    if (!span) continue;
    const a = x(e.t0_ps), b = x(e.t1_ps), side = windowSide(e, w);
    if (span[2] && !side) continue;
    const x0 = Math.min(hi, Math.max(lo, a)), x1 = Math.min(hi, Math.max(lo, b)), ym = (span[0] + span[1]) / 2;
    out.set(e.id, { x0, x1, y0: ym - 1, y1: ym + 1, stand: true, side });
  }
  return out;
}

// What a pointer at (x, y) on the timeline picks, from the hits painted (`hits`, in paint order):
// the nearest transaction on its row (`row`) within `slop` px, one under it at 0 (a bar is a few px
// tall, so a near miss still picks it), the later painted of equals; else whatever is under it (a
// state run, a bin, a label), the later painted; else null.
function pickHit(hits, x, y, slop, row) {
  let under = null, near = null, nd = Infinity;
  for (let i = hits.length - 1; i >= 0; i--) {
    const h = hits[i];
    const dx = x < h.x0 ? h.x0 - x : x >= h.x1 ? x - h.x1 + 1 : 0, dy = y < h.y0 ? h.y0 - y : y >= h.y1 ? y - h.y1 + 1 : 0;
    if (!dx && !dy && !under) under = h;
    const d = Math.max(dx, dy);
    if (h.kind === "event" && row && h.row === row && d <= slop && d < nd) { near = h; nd = d; }
  }
  return near || under;
}

// An arrow's head: a triangle at its end, along the curve's last run. The curve leaves and enters
// horizontally, so the head is horizontal, except when the two ends share an x (a cause that ends
// as its waiter starts, on another row), where the curve is vertical and so is the head.
// [[x, y], [x, y], [x, y]].
function arrowHead(a, len = 5, half = 3) {
  if (a.x1 === a.x0 && a.y1 !== a.y0) {
    const d = a.y1 > a.y0 ? -1 : 1;
    return [[a.x1, a.y1], [a.x1 - half, a.y1 + len * d], [a.x1 + half, a.y1 + len * d]];
  }
  const d = a.x1 >= a.x0 ? -1 : 1;
  return [[a.x1, a.y1], [a.x1 + len * d, a.y1 - half], [a.x1 + len * d, a.y1 + half]];
}

// The window to show one event in: it, with as much again on each side, at least `min` wide, inside
// the run.
function focusWindow(e, end, min) {
  const d = Math.max(1, e.t1_ps - e.t0_ps);
  return clampWindow(e.t0_ps - d, e.t1_ps + d, end, min);
}

// ---------------------------------------------------------------------- two runs (§3.6, step 7)
// The calibration view: run A (the page's run) against run B (`with`), two runs of one program. Their
// blocks are the same ids; their transactions are joined by the server (/compare).

// The laws of a block in both runs, and B's less A's: [{ key, a, b, d }], d null when either is.
function compareLaws(ca, cb) {
  const A = ca ? laws(ca) : null, B = cb ? laws(cb) : null;
  return ["X", "U", "S", "N", "R"].map(key => {
    const a = A ? A[key] : null, b = B ? B[key] : null;
    return { key, a, b, d: a === null || b === null ? null : b - a };
  });
}

// A statistic's change from run A to run B (B less A), from each run's counts; null when either run
// counted nothing there.
function diffValue(ca, cb, stat) {
  const a = statValue(ca, stat), b = statValue(cb, stat);
  return a === null || b === null ? null : b - a;
}

// A colour on a diverging ramp: `neg` at t = -1, `mid` at 0, `pos` at +1 (clamped); null for null.
function diverge(neg, mid, pos, t) {
  if (t === null || t === undefined || Number.isNaN(t)) return null;
  t = Math.max(-1, Math.min(1, t));
  return t < 0 ? ramp(mid, neg, -t) : ramp(mid, pos, t);
}

// Each joined transaction's latency in B less its latency in A, in `period` picoseconds, as a
// histogram of signed power-of-two buckets by magnitude, from the most negative (B faster) to the most
// positive: { lo, hi, n, interval }. Bucket k > 0 holds differences in [2^(k-1), 2^k) cycles; its
// mirror -k holds those in (-2^k, -2^(k-1)], so -1, -2, -4 fall where +1, +2, +4 do; and the middle
// bucket holds those under one cycle either way, (-1, 1). `interval` says which ends are in. Buckets
// between the outermost are kept when empty, so the axis is even.
function diffHistogram(pairs, period) {
  const at = new Map();
  let lo = 0, hi = 0;
  for (const p of pairs) {
    const d = ((p.b.t1_ps - p.b.t0_ps) - (p.a.t1_ps - p.a.t0_ps)) / period;
    const k = Math.abs(d) < 1 ? 0 : Math.sign(d) * (Math.floor(Math.log2(Math.abs(d))) + 1);
    at.set(k, (at.get(k) || 0) + 1);
    lo = Math.min(lo, k); hi = Math.max(hi, k);
  }
  if (!pairs.length) return [];
  const out = [];
  for (let k = lo; k <= hi; k++) {
    const m = Math.abs(k), a = Math.pow(2, m - 1), b = Math.pow(2, m);
    const n = at.get(k) || 0;
    if (k === 0) out.push({ lo: -1, hi: 1, n, interval: "(-1, 1)" });
    else if (k > 0) out.push({ lo: a, hi: b, n, interval: "[" + a + ", " + b + ")" });
    else out.push({ lo: -b, hi: -a, n, interval: "(" + -b + ", " + -a + "]" });
  }
  return out;
}

// The joined transactions by kind: [{ kind, n, a, b }], a and b each run's mean latency in `period`
// picoseconds, kinds in the order they first start.
function byKind(pairs, period) {
  const at = new Map();
  for (const p of pairs) {
    if (!at.has(p.kind)) at.set(p.kind, { kind: p.kind, n: 0, a: 0, b: 0 });
    const k = at.get(p.kind);
    k.n++; k.a += (p.a.t1_ps - p.a.t0_ps) / period; k.b += (p.b.t1_ps - p.b.t0_ps) / period;
  }
  return [...at.values()].map(k => ({ ...k, a: k.a / k.n, b: k.b / k.n }));
}

// Several /compare replies (a layer's members) as one: { pairs, onlyA, onlyB, truncated }, each
// transaction once. A pair whose two lanes are under two members is in both replies.
function mergeCompare(replies) {
  const seen = new Set(), pairs = [], onlyA = new Map(), onlyB = new Map();
  for (const r of replies) {
    for (const p of r.pairs || []) {
      const k = p.a.id + ":" + p.b.id;
      if (!seen.has(k)) { seen.add(k); pairs.push(p); }
    }
    for (const e of (r.only && r.only.a) || []) onlyA.set(e.id, e);
    for (const e of (r.only && r.only.b) || []) onlyB.set(e.id, e);
  }
  pairs.sort((x, y) => x.a.t0_ps - y.a.t0_ps || x.a.id - y.a.id);
  return { pairs, onlyA: [...onlyA.values()], onlyB: [...onlyB.values()], truncated: replies.some(r => r.truncated) };
}

const Machine = { COUNTS, STALLS, LAYERS, tree, live, rowsByPlace, rowsByLayer, layers, queries, natural, shortId,
                  zero, total, childCounts, add, addSeries, laws, dominant, strip, axis, clampWindow, zoom, pan, ticks, binsFor,
                  CARD_BINS, cardBins, covered, detailed, drawsDetail, laneLayout, STALE, requests, stateRects, packLanes, histogram, childTable,
                  revealKeys, mapStats, statValue, isShare, ramp, rectOf, mapBlocks, fit, treemap, ROLES, lensChain,
                  lensPath, causeArrows, edgeKey, laneRow, laneBoxes, windowSide, pickHit, arrowHead, focusWindow, compareLaws, diffValue, diverge, diffHistogram, byKind, mergeCompare };
if (typeof module !== "undefined" && module.exports) module.exports = Machine;
else root.Machine = Machine;
})(typeof window !== "undefined" ? window : globalThis);
