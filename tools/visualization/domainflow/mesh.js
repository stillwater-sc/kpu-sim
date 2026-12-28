// ============================================================================
// tools/visualization/domainflow/mesh.js
// The domain-flow debugger at LEVEL 2 (docs/plans/domain-flow-level2-and-machine-runs.md, step 2): a
// .dflow version 7 record (dflow-v7-level2.md) read for the page. A mesh program's record is a dcsp program
// (its text), its actions in L-B's executed order (the steps), and, from a timed level, the machine's
// transactions (the events), each joined to the step it carries out and on a lane named by the run's
// structure record's block.
//
// It READS, never executes: a step's slots and the residency after it are read from the program's own
// text (each action names the slot it writes, how many reads release it, and the slots it reads), in
// the order the record's steps give. Nothing is simulated.
//
// No drawing and no fetching: index.html does those, and test_mesh.py runs this file under Node.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
(function (root) {
"use strict";

const NONE32 = 0xFFFFFFFF;
const DTYPES = { u8: [Uint8Array, 1], u32: [Uint32Array, 4], u64: [BigUint64Array, 8] };

// One table of a bundle (columnar.hpp: little-endian, each column at its offset): { column: array },
// u64 columns as Numbers (picoseconds and ids fit in 2^53). Refuses a column past its file's end.
function table(t, buf, want) {
  if (!t || !Array.isArray(t.columns) || typeof t.rows !== "number") throw new Error("a malformed table");
  if (!buf) throw new Error("table " + t.file + " is missing from the bundle");
  const out = {}, rows = t.rows;
  for (const c of t.columns) {
    const d = DTYPES[c.dtype];
    if (!d) throw new Error("column " + c.name + ": dtype " + c.dtype);
    if (!(c.offset >= 0) || c.offset + rows * d[1] > buf.byteLength) throw new Error("column " + c.name + " runs past the end of " + t.file);
    const raw = new d[0](buf.slice(c.offset, c.offset + rows * d[1]));
    out[c.name] = d[0] === BigUint64Array ? Array.from(raw, v => (v === 0xFFFFFFFFFFFFFFFFn ? null : Number(v))) : raw;
  }
  for (const k of want) if (!(k in out)) throw new Error(t.file + " has no column " + k);
  out.rows = rows;
  return out;
}

// The record from a bundle's files ({ "manifest.json": text, "<table>.bin": ArrayBuffer }).
function parse(files) {
  const m = JSON.parse(files["manifest.json"]);
  if (m.format !== "kpu-dflow" || (m.version !== 7 && m.version !== 8)) throw new Error("not a .dflow version 7 or 8 record");
  const T = m.tables || {};
  const get = (name, want) => table(T[name], T[name] && files[T[name].file], want);
  const steps = get("steps", ["kind", "process", "node", "tile", "line"]);
  const events = get("events", ["kind", "lane", "tile", "action", "cycle", "end"]);
  const tiles = T.tiles ? get("tiles", ["operand", "ti", "tj"]) : null;
  const text = m.program && typeof m.program.text === "string" ? m.program.text : "";
  const R = { m, steps, events, tiles, lines: text.split("\n"), n: steps.rows,
              stepKinds: m.step_kinds || [], eventKinds: m.event_kinds || [],
              lanes: (m.lanes || []).map(l => l && l.block), operands: m.operands || [], level: m.level || null,
              producer: m.producer || null, endPs: m.time && typeof m.time.end_ps === "number" ? m.time.end_ps : null };
  for (let e = 0; e < events.rows; e++)
    if (events.lane[e] >= R.lanes.length) throw new Error("event " + e + " names lane " + events.lane[e] + ", past the lanes");
  // Each step's events, by start.
  R.byStep = Array.from({ length: R.n }, () => []);
  for (let e = 0; e < events.rows; e++) {
    const a = events.action[e];
    if (a !== null && a < R.n) R.byStep[a].push(e);
  }
  for (const es of R.byStep) es.sort((x, y) => events.cycle[x] - events.cycle[y] || x - y);
  R.slots = [];
  for (let s = 0; s < R.n; s++) R.slots.push(slotsOf(R.lines[steps.line[s] - 1] || ""));
  // #714's review: a malformed values section disables the value panel only, not the record.
  try { R.values = m.values ? readValues(m, files, R) : null; }
  catch (e) { R.values = null; R.valuesError = e.message; }
  return R;
}

// ---- tile values (dflow-v7-level2.md §2.7; L-B's record, lb.dflow) ----
const ELEMENT_BYTES = { int8: 1, int32: 4, fp32: 4, fp16: 2, bf16: 2, fp8_e4m3: 1, fp8_e5m2: 1 };

// An element's value from its bytes: fp32 as a float, int8 and int32 sign-extended (the mesh L-B's kernels'
// number systems); another system, which this reader does not decode, as null.
function decode(bytes, at, type) {
  const v = new DataView(bytes.buffer, bytes.byteOffset + at);
  if (type === "fp32") return v.getFloat32(0, true);
  if (type === "int8") return v.getInt8(0);
  if (type === "int32") return v.getInt32(0, true);
  return null;
}

// The snapshots and their payload: { snaps: [{ step (null: final), tile, rows, cols, layer, node, slot,
// first }], bytes, type(tile), cutAt, byStep (step -> snapshot), finals (tile -> snapshot), byTile }.
function readValues(m, files, R) {
  const T = m.tables;
  const sn = table(T.snapshots, files[T.snapshots && T.snapshots.file],
                   ["step", "first", "tile", "height", "width", "role", "layer", "node", "slot"]);
  const el = table(T.elements, files[T.elements && T.elements.file], ["b"]);
  const V = { snaps: [], bytes: el.b, cutAt: typeof m.values.cut_at === "number" ? m.values.cut_at : null,
              byStep: new Map(), finals: new Map(), byTile: new Map() };
  for (let k = 0; k < sn.rows; k++) {
    if (sn.role[k] !== 0) continue;   // expected values: L-B writes none
    const t = sn.tile[k];
    const snap = { step: sn.step[k], tile: t, rows: sn.height[k], cols: sn.width[k], layer: sn.layer[k],
                   node: sn.node[k] === NONE32 ? null : sn.node[k], slot: sn.slot[k] === NONE32 ? null : sn.slot[k], first: sn.first[k] };
    const op = R.tiles && t < R.tiles.rows ? R.operands[R.tiles.operand[t]] : null;
    snap.type = op ? op.element : null;
    const w = ELEMENT_BYTES[snap.type];
    if (!w || snap.first + snap.rows * snap.cols * w > el.b.length) throw new Error("snapshot " + k + " runs past elements.bin or has no element type");
    V.snaps.push(snap);
    if (snap.step === null) V.finals.set(t, snap);
    else {
      V.byStep.set(snap.step, snap);
      if (!V.byTile.has(t)) V.byTile.set(t, []);
      V.byTile.get(t).push(snap);
    }
  }
  return V;
}

// A snapshot's elements, row-major: { rows, cols, data (Float64Array; NaN for an element not decoded),
// min, max }.
function elements(V, snap) {
  const w = ELEMENT_BYTES[snap.type], n = snap.rows * snap.cols, data = new Float64Array(n);
  let min = Infinity, max = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = decode(V.bytes, snap.first + i * w, snap.type);
    data[i] = x === null ? NaN : x;
    if (x !== null && Number.isFinite(x)) { min = Math.min(min, x); max = Math.max(max, x); }
  }
  return { rows: snap.rows, cols: snap.cols, data, min: min === Infinity ? 0 : min, max: max === -Infinity ? 0 : max };
}

// The value step s shows: the snapshot of the tile where s left it; or, for a step that leaves none (a
// push into a DMA engine, a scatter) or one past the record's byte cap, its tile's latest snapshot
// before it; null when there is none. Past the cap the record cannot say whether s changed the tile:
// the page says so (capped).
function capped(R, s) {
  const V = R.values;
  return !!V && V.cutAt !== null && s >= V.cutAt && !V.byStep.has(s);
}
function valueAt(R, s) {
  const V = R.values;
  if (!V || s < 0 || s >= R.n) return null;
  if (V.byStep.has(s)) return V.byStep.get(s);
  const t = R.steps.tile[s];
  const list = V.byTile.get(t) || [];
  let best = null;
  for (const snap of list) if (snap.step <= s && (!best || snap.step > best.step)) best = snap;
  return best;
}

// An element's heatmap colour: light (min) to dark (max) blue; a non-finite element (NaN, either
// infinity, or one not decoded) the grey marker, never a colour from an infinite scale (local review).
function heatColor(v, min, max) {
  if (!Number.isFinite(v)) return "#999";
  const k = (v - min) / (max - min || 1);
  return "hsl(212, 70%, " + Math.round(96 - 66 * Math.min(1, Math.max(0, k))) + "%)";
}

// A tile's final value, in DRAM at the end, or null.
function finalOf(R, t) { return R.values ? R.values.finals.get(t) || null : null; }

// Values from another record of the same program (L-B's lb.dflow beside an L-CA record, which carries
// none): its snapshots, joined by step, when its steps are this record's (the same kinds, nodes and
// tiles, in the same order). Returns whether they were taken.
function adoptValues(R, other) {
  if (!other.values || other.n !== R.n) return false;
  for (let s = 0; s < R.n; s++)
    if (other.steps.kind[s] !== R.steps.kind[s] || other.steps.node[s] !== R.steps.node[s] ||
        tileName(other, other.steps.tile[s]) !== tileName(R, R.steps.tile[s])) return false;
  // Tiles by name: the two records intern them in their own orders.
  const remap = new Map();
  for (let t = 0; R.tiles && t < R.tiles.rows; t++) remap.set(tileName(R, t), t);
  const V = { ...other.values, snaps: [], byStep: new Map(), finals: new Map(), byTile: new Map() };
  for (const snap of other.values.snaps) {
    const t = remap.get(tileName(other, snap.tile));
    if (t === undefined) continue;
    const x = { ...snap, tile: t };
    V.snaps.push(x);
    if (x.step === null) V.finals.set(t, x);
    else {
      V.byStep.set(x.step, x);
      if (!V.byTile.has(t)) V.byTile.set(t, []);
      V.byTile.get(t).push(x);
    }
  }
  R.values = V;
  R.valuesFrom = other.level || "L-B";
  return true;
}

// A tile's name, "G[1,0]", or null.
function tileName(R, t) {
  if (t === NONE32 || !R.tiles || t >= R.tiles.rows) return null;
  const op = R.operands[R.tiles.operand[t]];
  return (op && op.name ? op.name : "?") + "[" + R.tiles.ti[t] + "," + R.tiles.tj[t] + "]";
}

// What an action's line says about slots: the slot it writes ({ pool, node, slot }, or null), how
// many reads release it (reads K; 1 when unsaid), and the slots it reads (each once per mention). A
// call's operands are reads and its `at` slot is its write; a load's or push's `to` slot is its write.
// The L1 stations (#962) are a third pool, `l1`, whose slot is the station's name: a lane "a:5" or "b:5", or a
// receiver "north", "east" or "south". A stream writes a lane; a pass reads its lanes (a range a:5..7 is half-open,
// the lanes 5 and 6) and writes a receiver; a gemm can write the north receiver; a collect reads a receiver. A
// stream's vector (`row r` or `col c`) is kept, so a lane shows which of its tile's vectors it holds.
const SLOT = /\b(l3|l2)\[(\d+)\]:(\d+)/g;
const STATION = /\bl1\[(\d+)\]\.(?:(a|b):(\d+)(?:\.\.(\d+))?|(north|east|south))/g;
// The stations one L1 match names: a lane, each lane of a range, or a receiver.
function stations(m) {
  const node = +m[1];
  if (m[5]) return [{ pool: "l1", node, slot: m[5] }];
  const lo = +m[3], hi = m[4] !== undefined ? +m[4] : lo + 1, out = [];
  for (let k = lo; k < hi && out.length < 4096; k++) out.push({ pool: "l1", node, slot: m[2] + ":" + k });
  return out;
}
// An accumulating call (`call f(...) acc l2[n]:s`) merges into a result slot already live: the slot is
// neither read nor written afresh (L-B's: it keeps its tile and its reads), so it is `acc`, not a read.
function slotsOf(line) {
  const code = line.replace(/\/\/.*$/, "");
  const ref = m => ({ pool: m[1], node: +m[2], slot: +m[3], at: m.index });
  const named = (re) => {
    const m = re.exec(code);
    return m ? { slot: { pool: m[2], node: +m[3], slot: +m[4] }, at: m.index + m[0].length - m[1].length } : null;
  };
  let dest = named(/\b(?:to|at)\s+((l3|l2)\[(\d+)\]:(\d+))/);
  const acc = named(/\bacc\s+((l3|l2)\[(\d+)\]:(\d+))/);
  const reads = /\breads\s+(\d+)/.exec(code);
  // An L1 station written: `to l1[t].a:m` (a stream) or `at l1[t].east` (a pass, a gemm into a receiver).
  const l1dest = /\b(?:to|at)\s+(l1\[(\d+)\]\.(?:(?:a|b):\d+|north|east|south))/.exec(code);
  if (!dest && l1dest) {
    const st = stations([...l1dest[1].matchAll(STATION)][0]);
    dest = { slot: st[0], at: l1dest.index + l1dest[0].length - l1dest[1].length };
  }
  const skip = new Set([dest && dest.at, acc && acc.at].filter(x => x !== null));   // where a written slot is named
  const from = [...code.matchAll(SLOT)].map(ref).filter(r => !skip.has(r.at)).map(({ pool, node, slot }) => ({ pool, node, slot }));
  for (const m of code.matchAll(STATION)) if (!skip.has(m.index)) from.push(...stations(m));
  const verb = (/^\s*(\w+)/.exec(code) || [])[1] || null;
  const vec = /\b(row|col)\s+(\d+)\b/.exec(code);
  const out = { verb, write: dest ? dest.slot : null, acc: acc ? acc.slot : null, reads: reads ? +reads[1] : 1, from };
  if (verb === "stream" && vec) out.vector = vec[1] + " " + vec[2];   // a stream's only (#962)
  return out;
}

const key = r => r.pool === "l1" ? "l1[" + r.node + "]." + r.slot : r.pool + "[" + r.node + "]:" + r.slot;

// The residency after step s: { "l3[0]:2": { tile, left (reads to go), held, since (its step) } }, from
// the steps 0..s in order. A write fills its slot with the step's tile and its reads; each read takes
// one, and the read that takes the last frees the slot; a slot written with `reads 0` is held, never
// freed by a read (L-B's rule). An accumulating call leaves its result slot as it is. Problems (a read
// of an empty slot, a write over a live one, an acc into an empty one) are listed, never hidden: the
// record and the program disagree there.
function residency(R, s) {
  const held = new Map(), problems = [];
  for (let k = 0; k <= Math.min(s, R.n - 1); k++) {
    const a = R.slots[k];
    for (const r of a.from) {
      const h = held.get(key(r));
      if (!h) { problems.push({ step: k, what: "reads " + key(r) + ", which holds nothing" }); continue; }
      if (h.held) continue;   // reads 0: any number of reads
      if (--h.left <= 0) held.delete(key(r));
    }
    if (a.acc && !held.has(key(a.acc))) problems.push({ step: k, what: "accumulates into " + key(a.acc) + ", which holds nothing" });
    if (a.write) {
      if (held.has(key(a.write))) problems.push({ step: k, what: "writes " + key(a.write) + ", which still holds " + held.get(key(a.write)).tile });
      const tile = tileName(R, R.steps.tile[k]);
      held.set(key(a.write), { tile: tile && a.vector ? tile + " " + a.vector : tile, left: a.reads, held: a.reads === 0, since: k,
                               pool: a.write.pool, node: a.write.node, slot: a.write.slot });
    }
  }
  return { held, problems };
}

// The residency as rows per node and pool: [{ node, pool, slots: [{ slot, tile, left, since }] }],
// by node, L3, then L2, then L1, slots in order (an L1 station's: the A lanes, the B lanes, then the receivers).
const POOL_ORDER = { l3: 0, l2: 1, l1: 2 };
const RECEIVERS = ["north", "east", "south"];
function slotOrder(pool, slot) {
  if (pool !== "l1") return [0, slot];
  const r = RECEIVERS.indexOf(slot);
  return r >= 0 ? [2, r] : [slot[0] === "a" ? 0 : 1, +slot.slice(2)];
}
function residencyRows(res) {
  const by = new Map();
  for (const h of res.held.values()) {
    const k = h.node + "/" + h.pool;
    if (!by.has(k)) by.set(k, { node: h.node, pool: h.pool, slots: [] });
    by.get(k).slots.push({ slot: h.slot, tile: h.tile, left: h.left, held: !!h.held, since: h.since });
  }
  const rows = [...by.values()];
  rows.forEach(r => r.slots.sort((a, b) => {
    const x = slotOrder(r.pool, a.slot), y = slotOrder(r.pool, b.slot);
    return x[0] - y[0] || x[1] - y[1];
  }));
  return rows.sort((a, b) => a.node - b.node || (POOL_ORDER[a.pool] ?? 3) - (POOL_ORDER[b.pool] ?? 3));
}

// Step s for the inspector: its kind, node, tile, line and text, and its events (kind, lane block,
// start and end in ps).
function step(R, s) {
  const S = R.steps, k = S.kind[s];
  return { step: s, kind: R.stepKinds[k] || String(k), node: S.node[s], tile: tileName(R, S.tile[s]), line: S.line[s],
           text: (R.lines[S.line[s] - 1] || "").trim(),
           events: R.byStep[s].map(e => ({ id: R.events.id ? R.events.id[e] : e, kind: R.eventKinds[R.events.kind[e]] || String(R.events.kind[e]),
                                           lane: R.lanes[R.events.lane[e]], t0: R.events.cycle[e], t1: R.events.end[e] })) };
}

// The blocks a step lights on the die: its events' lanes, once each.
function litBlocks(R, s) { return [...new Set(R.byStep[s].map(e => R.lanes[R.events.lane[e]]))]; }

// The blocks a step lights on a floorplan (`rec`, a structure record): each of its lanes' blocks, or,
// for a block the floorplan does not place (the cycle core's Streamer, Combiner, ports: no rect), its
// nearest placed ancestor, so every transaction lights the place it runs in.
function placedLit(R, s, rec) {
  const by = new Map(rec.blocks.map(b => [b.id, b]));
  const placedOf = id => {
    for (let b = by.get(id), k = 0; b && k <= rec.blocks.length; b = by.get(b.parent), k++)
      if (Array.isArray(b.rect) && b.rect.length === 4 && b.rect[2] > 0 && b.rect[3] > 0 && b.kind !== "die") return b.id;
    return null;
  };
  return [...new Set(litBlocks(R, s).map(placedOf).filter(Boolean))];
}

// The next step after s whose kind is `kind` (a step kind's name), or -1.
function nextOfKind(R, s, kind) {
  const k = R.stepKinds.indexOf(kind);
  for (let x = s + 1; x < R.n; x++) if (R.steps.kind[x] === k) return x;
  return -1;
}

// The PE-array view at a STREAM event (#836): `aflow` the run's aflow manifest, `base` its bundle's URL path, and the
// event's step s on node `node`, from t0 ps. null when the run did not record that node. The command marked is the one
// whose step is s; a record written before the steps names none, and the link opens at the clock alone.
function arrayLink(aflow, base, node, s, t0) {
  if (!aflow || !Array.isArray(aflow.nodes) || typeof base !== "string") return null;
  const n = aflow.nodes.find(x => x && x.node === node);
  if (!n) return null;
  const c = (Array.isArray(n.commands) ? n.commands : []).find(x => x && x.step === s);
  return "/view/array/index.html?bundle=" + encodeURIComponent(base).replace(/%2F/g, "/") + "&node=" + node +
         "&ps=" + Math.max(0, Math.floor(Number(t0) || 0)) + (c && Number.isInteger(c.id) ? "&command=" + c.id : "");
}

// The step a link asks for (#step=<s> in the page's hash), or null.
function stepOfHash(hash) {
  const m = /(?:^#|&)step=(\d+)/.exec(hash || "");
  return m ? Number(m[1]) : null;
}

const MeshRecord = { parse, table, tileName, slotsOf, residency, residencyRows, step, litBlocks, placedLit, nextOfKind,
                 decode, elements, valueAt, finalOf, adoptValues, capped, heatColor, arrayLink, stepOfHash };
if (typeof module !== "undefined" && module.exports) module.exports = MeshRecord;
else root.MeshRecord = MeshRecord;
})(typeof window !== "undefined" ? window : globalThis);
