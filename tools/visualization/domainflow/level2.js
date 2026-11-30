// ============================================================================
// tools/visualization/domainflow/level2.js
// The domain-flow debugger at LEVEL 2 (docs/plans/domain-flow-level2-and-machine-runs.md, step 2): a
// .dflow version 7 record (dflow-v7-level2.md) read for the page. A level-2 record is a dcsp program
// (its text), its actions in L-B's executed order (the steps), and, from a timed level, the machine's
// transactions (the events), each joined to the step it carries out and on a lane named by the run's
// structure record's block.
//
// It READS, never executes: a step's slots and the residency after it are read from the program's own
// text (each action names the slot it writes, how many reads release it, and the slots it reads), in
// the order the record's steps give. Nothing is simulated.
//
// No drawing and no fetching: index.html does those, and test_level2.py runs this file under Node.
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
  if (m.format !== "kpu-dflow" || m.version !== 7) throw new Error("not a .dflow version 7 record");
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
  return R;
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
const SLOT = /\b(l3|l2)\[(\d+)\]:(\d+)/g;
// An accumulating call (`call f(...) acc l2[n]:s`) merges into a result slot already live: the slot is
// neither read nor written afresh (L-B's: it keeps its tile and its reads), so it is `acc`, not a read.
function slotsOf(line) {
  const code = line.replace(/\/\/.*$/, "");
  const ref = m => ({ pool: m[1], node: +m[2], slot: +m[3], at: m.index });
  const named = (re) => {
    const m = re.exec(code);
    return m ? { slot: { pool: m[2], node: +m[3], slot: +m[4] }, at: m.index + m[0].length - m[1].length } : null;
  };
  const dest = named(/\b(?:to|at)\s+((l3|l2)\[(\d+)\]:(\d+))/);
  const acc = named(/\bacc\s+((l3|l2)\[(\d+)\]:(\d+))/);
  const reads = /\breads\s+(\d+)/.exec(code);
  const skip = new Set([dest && dest.at, acc && acc.at].filter(x => x !== null));   // where a written slot is named
  const from = [...code.matchAll(SLOT)].map(ref).filter(r => !skip.has(r.at)).map(({ pool, node, slot }) => ({ pool, node, slot }));
  const verb = (/^\s*(\w+)/.exec(code) || [])[1] || null;
  return { verb, write: dest ? dest.slot : null, acc: acc ? acc.slot : null, reads: reads ? +reads[1] : 1, from };
}

const key = r => r.pool + "[" + r.node + "]:" + r.slot;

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
      held.set(key(a.write), { tile: tileName(R, R.steps.tile[k]), left: a.reads, held: a.reads === 0, since: k,
                               pool: a.write.pool, node: a.write.node, slot: a.write.slot });
    }
  }
  return { held, problems };
}

// The residency as rows per node and pool: [{ node, pool, slots: [{ slot, tile, left, since }] }],
// by node, L3 before L2, slots in order.
function residencyRows(res) {
  const by = new Map();
  for (const h of res.held.values()) {
    const k = h.node + "/" + h.pool;
    if (!by.has(k)) by.set(k, { node: h.node, pool: h.pool, slots: [] });
    by.get(k).slots.push({ slot: h.slot, tile: h.tile, left: h.left, held: !!h.held, since: h.since });
  }
  const rows = [...by.values()];
  rows.forEach(r => r.slots.sort((a, b) => a.slot - b.slot));
  return rows.sort((a, b) => a.node - b.node || (a.pool === "l3" ? -1 : 1));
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

const Level2 = { parse, table, tileName, slotsOf, residency, residencyRows, step, litBlocks, placedLit, nextOfKind };
if (typeof module !== "undefined" && module.exports) module.exports = Level2;
else root.Level2 = Level2;
})(typeof window !== "undefined" ? window : globalThis);
