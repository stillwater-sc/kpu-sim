// ============================================================================
// tools/visualization/array/array_data.js
// The PE-array view's data layer (#836 step 3; docs/plans/pe-array-dataflow-view.md §3.5): it reads an aflow
// record (docs/02-simulation/aflow-format.md) and answers what the page draws. The L1 stream-buffer schedule (each
// L2 row's read, wait, parallel write and element stream), each clock's stream-buffer contents and PE registers,
// the edges' events, the slack and bubbles, and the clocks worth jumping to. No drawing and no fetching here: the
// page (index.html) does those, and test_viewer.py runs this file under Node against a real record.
//
// The record is L-CA's own state. Nothing here re-simulates the array: a clock with no PE frame had nothing in any
// register, and a clock with no lane frame had every stream buffer empty (the writer writes neither then).
//
// KPU terms: buffers, credits, slots and streams. Nothing here says hit, miss or evict.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
(function (root) {
"use strict";

const NEVER = 0xFFFFFFFF;
const LANE_BYTES = 8, FRAME_BYTES = 8;
// Each version's fixed widths: version 2 appends a u32 to a row (its words_at), a PE entry and an edge (their value);
// version 3 adds the fires stream (#879), 44 bytes a command; version 4 the receiving buffer's streams (#891): result
// rows (20 bytes), result words (12) and the phase FIFOs' frames (4 + 4 bytes a column). Version 5 has version 4's
// widths, and stream buffers as deep as the array's sides (a_lane_depth, b_lane_depth): a row is one vector.
const LAYOUT = { 1: { row: 32, pe: 12, edge: 12, values: false, fires: false },
                 2: { row: 36, pe: 16, edge: 16, values: true, fires: false },
                 3: { row: 36, pe: 16, edge: 16, values: true, fires: true },
                 4: { row: 36, pe: 16, edge: 16, values: true, fires: true, receiver: true },
                 5: { row: 36, pe: 16, edge: 16, values: true, fires: true, receiver: true, depths: true },
                 // version 6 (#390): the L2's banks too, which the occupancy page draws; this view reads version 5's
                 6: { row: 36, pe: 16, edge: 16, values: true, fires: true, receiver: true, depths: true, banks: true },
                 7: { row: 36, pe: 16, edge: 16, values: true, fires: true, receiver: true, depths: true, banks: true,
                      slots: true },
                 // version 8 (#1001): the east receiver and the east edge, which the view draws east of the array
                 8: { row: 36, pe: 16, edge: 16, values: true, fires: true, receiver: true, depths: true, banks: true,
                      slots: true, east: true } };
const FIRE_BYTES = 44, RESULT_BYTES = 20, RWORD_BYTES = 12, BANK_BYTES = 38, SLOT_BYTES = 16, EAST_BYTES = 24;
// The L2's clients (a bank access's `client`, version 6) and the slot pool's states and operations (version 7).
const CLIENTS = ["streamer read", "writeback read", "partial read", "panel read", "result write", "mover write", "panel write"];
const SLOT_STATES = ["FREE", "OWNED", "READY", "READING"];
const SLOT_OPS = ["acquire", "signal", "take", "done", "release", "reacquire"];
const RWORD_PADDED = 1, RESULT_MERGE = 1, EAST_RELU = 1;
// A fire's gates, in the stream's order after its clock (aflow-format.md, version 3); bit i of its binding is GATES[i].
const GATES = ["order", "interval", "a", "b", "init", "halo", "slot", "drain", "buffer"];
const GATE_MERGE = 1 << 15;
// The PE locations, in the record's order: the consolidator's A and B slots, the C-in slot (a result arriving from
// below), the init register, the accumulator, and the north register (a result passing north).
const LOC = { A: 0, B: 1, CIN: 2, INIT: 3, ACC: 4, NORTH: 5 };
const LOC_NAMES = ["A", "B", "C-in", "init", "acc", "north"];
const EDGE = { WEST: 0, NORTH_IN: 1, SOUTH_IN: 2, NORTH_OUT: 3, EAST_OUT: 4 };   // east-out: a pass's (version 8)
const EDGE_NAMES = ["west", "north-in", "south-in", "north-out", "east-out"];
const PE_FLAG = { FIRST: 1, LAST: 2, INIT: 4, NEGATE: 8, PADDED: 16 };
const ROW_FLAG = { FIRST: 1, LAST: 2, INIT: 4, NEGATE: 8, SEAMLESS: 16, COPY: 32 };
const ALU_CLASSES = ["useful", "padded", "draining", "waiting"];   // an acc entry's bits 5-6 (#547, aflow-format.md)

// ---------------------------------------------------------------------- reading the record
function u8(b) { return b instanceof Uint8Array ? b : new Uint8Array(b); }
function view(b) { const a = u8(b); return new DataView(a.buffer, a.byteOffset, a.byteLength); }

// The manifest as the view needs it; throws on one it cannot read.
function manifest(m) {
  if (!m || m.format !== "kpu-aflow") throw new Error("not a kpu-aflow manifest");
  if (!LAYOUT[m.version] || !Number.isInteger(m.version))
    throw new Error("aflow version " + m.version + "; this view reads versions 1 to 8");
  if (!Array.isArray(m.nodes) || !m.nodes.length) throw new Error("the record names no node");
  for (const n of m.nodes) {
    for (const k of ["rows", "cols", "read_delay"])
      if (!Number.isInteger(n[k]) || n[k] < 0) throw new Error("node " + n.node + "'s " + k + " is not an integer");
    if (!n.streams) throw new Error("node " + n.node + " names no streams");
  }
  return m;
}

// One node of the record: its rows decoded, its PE and lane frames indexed (decoded when asked for), its edges
// decoded and indexed by clock. `bufs` holds the node's streams' bytes: { rows, lanes, pes, edges }, and in version 2
// words. A version-2 record's values are in N.values (the element and accumulator number systems), each PE entry's
// and edge's `value`, and each row's words (rowWords); a version-1 record's are null.
function node(m, nodeEntry, bufs) {
  const R = nodeEntry.rows, C = nodeEntry.cols, D = nodeEntry.read_delay, L = LAYOUT[m.version] || LAYOUT[1];
  const N = { node: nodeEntry.node, block: nodeEntry.block, array: nodeEntry.array || null, R, C, D, laneDepth: L.depths ? { A: nodeEntry.a_lane_depth, B: nodeEntry.b_lane_depth } : null,
              commands: nodeEntry.commands || [], period_ps: (m.clock && m.clock.period_ps) || 1000, L,
              values: L.values && nodeEntry.values ? nodeEntry.values : null };
  // Rows.
  const rb = view(bufs.rows), rows = [];
  for (let at = 0; at + L.row <= rb.byteLength; at += L.row) {
    const flags = rb.getUint8(at + 31);
    rows.push({ index: rows.length, issued: rb.getUint32(at, true), returned: rb.getUint32(at + 4, true),
                written: rb.getUint32(at + 8, true), first_out: rb.getUint32(at + 12, true),
                last_out: rb.getUint32(at + 16, true), side: String.fromCharCode(rb.getUint8(at + 20)),
                lane: rb.getUint16(at + 21, true), command: rb.getUint16(at + 23, true),
                slot: rb.getUint16(at + 25, true), l2_row: rb.getUint16(at + 27, true),
                elements: rb.getUint16(at + 29, true), flags, buffer: flags >> 6,
                words_at: L.values ? rb.getUint32(at + 32, true) : NEVER });
  }
  // The rows' words (version 2), little-endian u32s.
  N.wb = L.values && bufs.words ? view(bufs.words) : null;
  N.rows = rows;
  // PE frames: clock -> [offset, count].
  const pb = view(bufs.pes), pesAt = new Map(), pesClocks = [];
  for (let at = 0; at + FRAME_BYTES <= pb.byteLength;) {
    const clock = pb.getUint32(at, true), count = pb.getUint32(at + 4, true);
    at += FRAME_BYTES;
    if (!count || at + count * L.pe > pb.byteLength) break;
    if (!pesAt.has(clock)) { pesAt.set(clock, [at, count]); pesClocks.push(clock); }
    at += count * L.pe;
  }
  N.pb = pb; N.pesAt = pesAt; N.pesClocks = pesClocks;
  // Lane frames: clock -> offset.
  const lb = view(bufs.lanes), width = 4 + (R + C) * LANE_BYTES, lanesAt = new Map(), laneClocks = [];
  for (let at = 0; at + width <= lb.byteLength; at += width) {
    const clock = lb.getUint32(at, true);
    if (!lanesAt.has(clock)) { lanesAt.set(clock, at); laneClocks.push(clock); }
  }
  N.lb = lb; N.lanesAt = lanesAt; N.laneClocks = laneClocks;
  // Edges, by clock.
  const eb = view(bufs.edges), edges = [], edgesAt = new Map();
  for (let at = 0; at + L.edge <= eb.byteLength; at += L.edge) {
    const e = { clock: eb.getUint32(at, true), edge: eb.getUint8(at + 4), index: eb.getUint16(at + 5, true),
                command: eb.getUint16(at + 7, true), k_or_row: eb.getUint16(at + 9, true), flags: eb.getUint8(at + 11),
                value: L.values ? eb.getUint32(at + 12, true) : null };
    edges.push(e);
    if (!edgesAt.has(e.clock)) edgesAt.set(e.clock, []);
    edgesAt.get(e.clock).push(e);
  }
  N.edges = edges; N.edgesAt = edgesAt;
  // The commands' fires (version 3, #879): each one's clock and the first clock each gate held; NEVER: not its gate.
  // `bound` names the gates that held last, the ones it waited on.
  const fires = [];
  if (L.fires && bufs.fires) {
    const fb = view(bufs.fires);
    for (let at = 0; at + FIRE_BYTES <= fb.byteLength; at += FIRE_BYTES) {
      const f = { index: fires.length, fired: fb.getUint32(at, true), command: fb.getUint16(at + 40, true),
                  binding: fb.getUint16(at + 42, true) };   // index: its place in the stream (aflow_diff.py's pairs)
      GATES.forEach((g, i) => { f[g] = fb.getUint32(at + 4 + 4 * i, true); });
      f.merge = (f.binding & GATE_MERGE) !== 0;
      f.bound = GATES.filter((g, i) => (f.binding >> i) & 1);
      fires.push(f);
    }
  }
  N.fires = fires;
  // The receiving buffer (version 4, #891): each result row's clocks, each word into a phase FIFO, and the FIFOs'
  // frames. N.receiver is null before version 4, or when the node's Combiner was not recorded.
  N.receiver = null;
  if (L.receiver && nodeEntry.receiver && bufs.results && bufs.rwords && bufs.fifos) {
    const results = [], byRow = new Map(), xb = view(bufs.results);
    for (let at = 0; at + RESULT_BYTES <= xb.byteLength; at += RESULT_BYTES) {
      const r = { first_in: xb.getUint32(at, true), whole: xb.getUint32(at + 4, true), written: xb.getUint32(at + 8, true),
                  command: xb.getUint16(at + 12, true), row: xb.getUint16(at + 14, true), slot: xb.getUint16(at + 16, true),
                  phase: xb.getUint8(at + 18), merge: (xb.getUint8(at + 19) & RESULT_MERGE) !== 0 };
      r.wait = r.written !== NEVER && r.whole !== NEVER ? r.written - r.whole : null;
      results.push(r);
      byRow.set(r.command * 65536 + r.row, r);
    }
    // Each column's words of each phase, in arrival order, with the clock their row left (NEVER: still held). A FIFO
    // gives its words up in the order it took them, so the words held at t are one run of each list.
    const fifo = [], wb = view(bufs.rwords);
    for (let j = 0; j < C; j++) fifo.push([[], []]);
    let words = 0;
    for (let at = 0; at + RWORD_BYTES <= wb.byteLength; at += RWORD_BYTES) {
      const w = { clock: wb.getUint32(at, true), col: wb.getUint16(at + 4, true), command: wb.getUint16(at + 6, true),
                  row: wb.getUint16(at + 8, true), phase: wb.getUint8(at + 10), padded: (wb.getUint8(at + 11) & RWORD_PADDED) !== 0 };
      words++;
      if (w.padded || w.col >= C || w.phase > 1) continue;
      const r = byRow.get(w.command * 65536 + w.row);
      w.left = r ? r.written : NEVER;
      fifo[w.col][w.phase].push(w);
    }
    const fb = view(bufs.fifos), width = 4 + 4 * C, fifosAt = new Map();
    for (let at = 0; at + width <= fb.byteLength; at += width) fifosAt.set(fb.getUint32(at, true), at);
    const written = new Map();   // clock -> the rows written in it
    for (const r of results) if (r.written !== NEVER) {
      if (!written.has(r.written)) written.set(r.written, []);
      written.get(r.written).push(r);
    }
    N.receiver = { depth: nodeEntry.receiver.fifo_depth, phaseTiles: nodeEntry.receiver.phase_tiles, results, byRow,
                   fifo, words, fb, fifosAt, written };
  }
  // The east receiver (version 8, #1001): each row a pass hands out of the east edge, and when each of its elements
  // came in, the clock after it left the east edge (the edges stream's east-out events). Null before version 8.
  N.east = null;
  if (L.east && bufs.east) {
    const xb = view(bufs.east), rows = [], arrivals = new Map(), written = new Map();
    for (let at = 0; at + EAST_BYTES <= xb.byteLength; at += EAST_BYTES)
      rows.push({ index: rows.length, first_in: xb.getUint32(at, true), whole: xb.getUint32(at + 4, true),
                  written: xb.getUint32(at + 8, true), command: xb.getUint16(at + 12, true), lane: xb.getUint16(at + 14, true),
                  row: xb.getUint16(at + 16, true), slot: xb.getUint16(at + 18, true), elements: xb.getUint16(at + 20, true),
                  relu: (xb.getUint8(at + 22) & EAST_RELU) !== 0 });
    for (const e of edges) if (e.edge === EDGE.EAST_OUT) {
      const key = e.index * 65536 + e.command;
      if (!arrivals.has(key)) arrivals.set(key, []);
      arrivals.get(key).push({ at: e.clock + 1, k: e.k_or_row });
    }
    for (const a of arrivals.values()) a.sort((x, y) => x.at - y.at);
    const byLane = [];
    for (let i = 0; i < R; i++) byLane.push([]);
    for (const r of rows) {
      if (r.lane < R) byLane[r.lane].push(r);
      if (r.written !== NEVER) {
        if (!written.has(r.written)) written.set(r.written, []);
        written.get(r.written).push(r);
      }
    }
    N.east = { rows, byLane, arrivals, written };
  }
  // The L2 (version 6, #390): its geometry and clocks, and each bank access as a port served it, in service order.
  // Version 7 adds each slot-pool operation, in the L2's order. Null when the node's L2 was not observed.
  N.l2 = L.banks && nodeEntry.l2 ? nodeEntry.l2 : null;
  N.banks = null;
  N.slots = null;
  if (N.l2 && bufs.banks) {
    const bb = view(bufs.banks), banks = [];
    for (let at = 0; at + BANK_BYTES <= bb.byteLength; at += BANK_BYTES)
      banks.push({ index: banks.length, requested: bb.getUint32(at, true), served: bb.getUint32(at + 4, true),
                   stalls: bb.getUint32(at + 8, true), last_stall: bb.getUint32(at + 12, true), bank: bb.getUint16(at + 16, true),
                   kind: bb.getUint8(at + 18), client: bb.getUint8(at + 19), port: bb.getUint16(at + 20, true),
                   slot: bb.getUint16(at + 22, true), row: bb.getUint16(at + 24, true), request: bb.getUint32(at + 26, true),
                   matrix: bb.getUint8(at + 30), flags: bb.getUint8(at + 31), ti: bb.getUint16(at + 32, true),
                   tj: bb.getUint16(at + 34, true), tk: bb.getUint16(at + 36, true) });
    N.banks = banks;
  }
  if (N.l2 && L.slots && bufs.slots) {
    const sb = view(bufs.slots), ops = [];
    for (let at = 0; at + SLOT_BYTES <= sb.byteLength; at += SLOT_BYTES)
      ops.push({ index: ops.length, clock: sb.getUint32(at, true), slot: sb.getUint16(at + 4, true), from: sb.getUint8(at + 6),
                 to: sb.getUint8(at + 7), op: sb.getUint8(at + 8), matrix: sb.getUint8(at + 9), ti: sb.getUint16(at + 10, true),
                 tj: sb.getUint16(at + 12, true), tk: sb.getUint16(at + 14, true) });
    N.slots = ops;
  }
  // The clocks the view runs over: the record's first clock to its last, inside the window.
  const win = m.window || {};
  const last = [m.end, win.to == null ? null : win.to - 1, m.truncated_at].filter(x => x != null);
  N.from = win.from || 0;
  N.to = Math.max(N.from, Math.min(...last));
  N.truncatedAt = m.truncated_at == null ? null : m.truncated_at;
  N.failure = m.failure || null;
  N.incomplete = m.incomplete || null;
  return N;
}

// Every occupied PE location in clock t: [{ row, col, loc, flags, command, k, origin, value }], row-major (value: its
// 32-bit word in version 2, else null). A clock with no frame had none.
function pes(N, t) {
  const w = N.pesAt.get(t);
  if (!w) return [];
  const [at, count] = w, out = new Array(count);
  for (let i = 0; i < count; i++) {
    const o = at + i * N.L.pe;
    out[i] = { row: N.pb.getUint16(o, true), col: N.pb.getUint16(o + 2, true), loc: N.pb.getUint8(o + 4),
               flags: N.pb.getUint8(o + 5), command: N.pb.getUint16(o + 6, true), k: N.pb.getUint16(o + 8, true),
               origin: N.pb.getUint16(o + 10, true), value: N.L.values ? N.pb.getUint32(o + 12, true) : null };
  }
  return out;
}

// Row r's words, as the Streamer wrote them (version 2): [] when the record carries none (version 1, a vector row,
// a row not written), or when they run past the words stream.
function rowWords(N, r) {
  if (!N.wb || r.words_at === NEVER || (r.words_at + r.elements) * 4 > N.wb.byteLength) return [];
  const out = new Array(r.elements);
  for (let k = 0; k < r.elements; k++) out[k] = N.wb.getUint32((r.words_at + k) * 4, true);
  return out;
}

// Clock t's registers as a grid: cells[row * C + col] = { A, B, CIN, INIT, ACC, NORTH } (each an entry or absent).
function grid(N, t) {
  const cells = new Array(N.R * N.C);
  for (const e of pes(N, t)) {
    if (e.row >= N.R || e.col >= N.C) continue;
    const i = e.row * N.C + e.col;
    (cells[i] || (cells[i] = {}))[LOC_NAMES[e.loc]] = e;
  }
  return cells;
}

// A cell's dominant occupant, for a PE drawn a few pixels across: a product (A meeting B) first, then a result
// passing or arriving (C), the init, an operand alone, the accumulator holding. Its slot name, or null when empty.
function dominant(cell) {
  if (!cell) return null;
  if (cell.A && cell.B) return "product";
  if (cell.north) return "north";
  if (cell["C-in"]) return "C-in";
  if (cell.init) return "init";
  if (cell.A) return "A";
  if (cell.B) return "B";
  if (cell.acc) return "acc";
  return null;
}

// Each stream buffer in clock t: R A lanes then C B lanes, { left, command, credit, loaded, streamed_k }. A clock
// with no frame had every buffer empty, with its credit.
function lanes(N, t) {
  const n = N.R + N.C, at = N.lanesAt.get(t), out = new Array(n);
  for (let m = 0; m < n; m++) {
    if (at === undefined) { out[m] = { left: 0, command: 0, credit: 1, loaded: 0, streamed_k: null }; continue; }
    const o = at + 4 + m * LANE_BYTES, k = N.lb.getUint16(o + 6, true);
    out[m] = { left: N.lb.getUint16(o, true), command: N.lb.getUint16(o + 2, true), credit: N.lb.getUint8(o + 4),
               loaded: N.lb.getUint8(o + 5), streamed_k: k === 0xFFFF ? null : k };
  }
  return out;
}

// The edges' events in clock t, by edge: { west: [...], "north-in": [...], "south-in": [...], "north-out": [...],
// "east-out": [...] }.
function edgesAt(N, t) {
  const out = { west: [], "north-in": [], "south-in": [], "north-out": [], "east-out": [] };
  for (const e of N.edgesAt.get(t) || []) out[EDGE_NAMES[e.edge]].push(e);
  return out;
}

// ---------------------------------------------------------------------- the stream-buffer schedule
// The schedule's lanes, in the order drawn: A0..A(R-1), B0..B(C-1), the init row, and the vector buffer's when the
// record has vector rows. Each has its transactions, in issue order, and its stats.
function laneKey(row) {
  if (row.side === "A" || row.side === "B") return row.side + row.lane;
  if (row.side === "I") return "init";
  return "vec" + row.buffer;
}

// A row's phases, the clocks a bar is drawn over (each [t0, t1), clipped to what the row recorded):
//   read   [issued, returned)      in flight to L2 and back
//   wait   [returned, written)     back, waiting in the read pipeline: the row's slack
//   write  [written, written + 1)  the parallel write into the stream buffer
//   stream [first_out, last_out + 1)  its elements leaving, one a clock (an init row: none; it leaves at its write)
// A phase the recording stopped inside (a capped or faulted record) ends at null: open, drawn to the record's end.
function phases(row) {
  const out = [], has = x => x !== NEVER;
  if (has(row.issued) && has(row.returned) && row.returned > row.issued) out.push(["read", row.issued, row.returned]);
  if (has(row.issued) && !has(row.returned)) out.push(["read", row.issued, null]);   // still in flight at the end
  if (has(row.returned) && has(row.written) && row.written > row.returned) out.push(["wait", row.returned, row.written]);
  if (has(row.returned) && !has(row.written)) out.push(["wait", row.returned, null]);   // back, not yet written
  if (has(row.written)) out.push(["write", row.written, row.written + 1]);
  if (row.side !== "I" && has(row.first_out))
    out.push(["stream", row.first_out, has(row.last_out) ? row.last_out + 1 : null]);   // null: still streaming
  return out;
}

// The clocks a row's drawn phases cover, [t0, t1) with t1 exclusive: what the schedule draws for it and what its
// hover answers to. A phase still open at the record's end (a stream with no last element, a read not back) runs to
// the end, N.to + 1. null for a row with nothing to draw.
function extent(N, row) {
  const ph = phases(row);
  if (!ph.length) return null;
  let t0 = Infinity, t1 = -Infinity;
  for (const [, a, b] of ph) { t0 = Math.min(t0, a); t1 = Math.max(t1, b === null ? N.to + 1 : b); }
  return [t0, t1];
}

function slack(row) {
  return row.written !== NEVER && row.returned !== NEVER && !(row.flags & ROW_FLAG.COPY) ? row.written - row.returned : null;
}

function schedule(N) {
  const by = new Map();
  const order = [];
  for (let i = 0; i < N.R; i++) order.push("A" + i);
  for (let j = 0; j < N.C; j++) order.push("B" + j);
  for (const r of N.rows) {
    const k = laneKey(r);
    if (!by.has(k)) by.set(k, []);
    by.get(k).push(r);
  }
  if (by.has("init")) order.push("init");
  for (const k of [...by.keys()].filter(k => k.startsWith("vec")).sort()) order.push(k);
  const lanesOut = order.filter(k => by.has(k) || !k.startsWith("vec")).map(k => {
    const rows = by.get(k) || [];
    let narrowest = null, seamless = 0, bubbles = 0, bubbleClocks = 0, lastOut = null;
    for (const r of rows) {
      const s = slack(r);
      if (s !== null && (narrowest === null || s < narrowest.slack)) narrowest = { slack: s, row: r.index };
      if (r.flags & ROW_FLAG.SEAMLESS) seamless++;
      if (r.side === "A" || r.side === "B") {
        if (lastOut !== null && r.first_out !== NEVER && r.first_out > lastOut + 1) {
          bubbles++;
          bubbleClocks += r.first_out - lastOut - 1;
        }
        if (r.last_out !== NEVER) lastOut = r.last_out;
      }
    }
    return { key: k, rows, narrowest, seamless, bubbles, bubbleClocks };
  });
  let narrowest = null;
  for (const l of lanesOut) if (l.narrowest && (narrowest === null || l.narrowest.slack < narrowest.slack)) narrowest = { ...l.narrowest, lane: l.key };
  return { lanes: lanesOut, narrowest };
}

// ---------------------------------------------------------------------- where to look
// Per command: its first and last product (A meeting B in some PE) and its first and last result leaving the north
// edge, as clocks. Products need the PE frames, decoded once here.
function jumps(N) {
  const by = new Map();
  const get = c => by.get(c) || (by.set(c, { command: c, firstProduct: null, lastProduct: null, firstResult: null,
                                              lastResult: null }), by.get(c));
  for (const t of N.pesClocks) {
    const cells = new Map();
    for (const e of pes(N, t)) {
      if (e.loc !== LOC.A && e.loc !== LOC.B) continue;
      const key = e.row * N.C + e.col, c = cells.get(key) || {};
      c[e.loc] = e;
      cells.set(key, c);
    }
    for (const c of cells.values()) {
      const a = c[LOC.A], b = c[LOC.B];
      if (!a || !b || a.command !== b.command) continue;
      const j = get(a.command);
      if (j.firstProduct === null || t < j.firstProduct) j.firstProduct = t;
      if (j.lastProduct === null || t > j.lastProduct) j.lastProduct = t;
    }
  }
  for (const e of N.edges) {
    if (e.edge !== EDGE.NORTH_OUT) continue;
    const j = get(e.command);
    if (j.firstResult === null || e.clock < j.firstResult) j.firstResult = e.clock;
    if (j.lastResult === null || e.clock > j.lastResult) j.lastResult = e.clock;
  }
  return [...by.values()].sort((x, y) => x.command - y.command);
}

// The clock and PE a run that stopped on a fault names, from its failure: { clock, pe: [row, col] or null }, or null
// when the run did not stop on one. The record's last frame is the failing clock's (the recorder delivers it before
// the exception leaves the array).
// The PE is this node's only when the failure names this node's array ("cycle::PEArray <its name> at cycle N"): the
// failure is the run's, copied into every node. A record without the array's name (before it was recorded) keeps it.
function fault(N) {
  if (!N.failure) return null;
  const mine = !N.array || N.failure.includes("cycle::PEArray " + N.array + " at cycle ");
  const pe = mine ? /PE\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)/.exec(N.failure) : null;
  const cyc = /cycle\s+(\d+)/.exec(N.failure);
  const clock = cyc ? Number(cyc[1]) : (N.pesClocks.length ? N.pesClocks[N.pesClocks.length - 1] : N.to);
  return { clock, pe: pe ? [Number(pe[1]), Number(pe[2])] : null, message: N.failure };
}

// The record's node for a node id or a block id (the Machine view's pe_array block); the first node when neither is
// given; null when the one asked for was not recorded (a run records node 0 unless told otherwise), never another.
function nodeFor(m, block, nodeId) {
  if (nodeId != null && nodeId !== "") return m.nodes.find(x => String(x.node) === String(nodeId)) || null;
  if (block) return m.nodes.find(x => x.block === block) || null;
  return m.nodes[0];
}

// A time in picoseconds (another view's cursor) as the record's clock, clamped to the clocks recorded.
function clockOf(N, ps) {
  const t = Math.floor(Number(ps) / N.period_ps);
  return Math.max(N.from, Math.min(N.to, Number.isFinite(t) ? t : N.from));
}

// The clock the view opens at: ?t= when it is a number, else ?ps= (another view's cursor), else the fault, else the
// first command's first product, else the first clock; clamped to the clocks recorded. A ?t= that is not a finite
// number (abc, Infinity) is not a clock: it falls through to the rest.
function openClock(N, t, ps, fault, J) {
  const asked = t === null || t === undefined || t === "" ? NaN : Number(t);
  let c = N.from;
  if (Number.isFinite(asked)) c = asked;
  else if (ps !== null && ps !== undefined && ps !== "") c = clockOf(N, ps);   // an unusable ?t= falls through to it
  else if (fault) c = fault.clock;
  else if (J && J.length && J[0].firstProduct !== null) c = J[0].firstProduct;
  return Number.isFinite(c) ? Math.max(N.from, Math.min(N.to, Math.round(c))) : N.from;
}

// The stream buffers' depth on side `side` ("A" or "B"; either, the deeper): the record's own (version 5, the
// array's rows and columns), else the longest such row, at least 1. A loop: a spread of every row into Math.max
// overflows the engine's argument limit on a large record.
function bufferDepth(N, side) {
  if (N.laneDepth) {
    const a = N.laneDepth.A, b = N.laneDepth.B;
    if (Number.isInteger(a) && Number.isInteger(b) && a > 0 && b > 0)
      return side === "A" ? a : side === "B" ? b : Math.max(a, b);
  }
  let d = 1;
  for (const r of N.rows)
    if ((side ? r.side === side : r.side === "A" || r.side === "B") && r.elements > d) d = r.elements;
  return d;
}

// The next and previous clock with anything recorded (a PE frame, a lane frame or an edge event), for stepping
// past idle stretches.
function activity(N) {
  // the receiving buffer's too (version 4): a row's write can come after the last result leaves the array; and the
  // east receiver's (version 8): each element's arrival, the clock after it left the east edge, and each row's write
  // (CodeRabbit on #1006). Only the recorded clocks: a row's write past the window is not one.
  const X = N.receiver, E = N.east;
  const s = new Set([...N.pesClocks, ...N.laneClocks, ...N.edgesAt.keys(), ...(X ? [...X.fifosAt.keys(), ...X.written.keys()] : [])]);
  const add = t => { if (t >= N.from && t <= N.to) s.add(t); };
  if (E) {
    for (const a of E.arrivals.values()) for (const x of a) add(x.at);
    for (const t of E.written.keys()) add(t);
  }
  return [...s].sort((a, b) => a - b);
}
function nextActive(clocks, t, dir) {
  let lo = 0, hi = clocks.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (clocks[mid] <= t) lo = mid + 1; else hi = mid; }
  // clocks[lo - 1] <= t < clocks[lo]
  if (dir > 0) return lo < clocks.length ? clocks[lo] : null;
  const i = clocks[lo - 1] === t ? lo - 2 : lo - 1;
  return i >= 0 ? clocks[i] : null;
}

// Playback (#1052): clocks a second of the wall, from the first clock with activity to the last. The default is the
// old fixed pace (a clock each 120 ms, about 8 a second).
const SPEEDS = [1, 8, 30, 120, 500, 2000];
const DEFAULT_SPEED = 8;
function speedOf(v) {
  const n = Number(v);
  return SPEEDS.includes(n) ? n : DEFAULT_SPEED;
}
// The speed one step up (dir > 0) or down from `speed`, held at the ends.
function nextSpeed(speed, dir) {
  const i = SPEEDS.indexOf(speedOf(speed));
  return SPEEDS[Math.max(0, Math.min(SPEEDS.length - 1, i + (dir > 0 ? 1 : -1)))];
}
// The clocks play runs over: the first and last with activity, or the record's ends when it has none.
function playSpan(clocks, N) {
  return clocks.length ? { first: clocks[0], last: clocks[clocks.length - 1] } : { first: N.from, last: N.to };
}
// Where play starts from t: t itself inside the span, else (before it, or at or past its last clock) its first.
function playStart(clocks, N, t) {
  const s = playSpan(clocks, N);
  return t < s.first || t >= s.last ? s.first : t;
}
// One frame of play: the position p (a clock, fractional) advanced by `ms` of the wall at `speed` clocks a second.
// With `skip`, a landing on an idle clock (none recorded) goes on to the next clock with activity, whatever the frame
// crossed on the way (CodeRabbit's local review). Held at `last`, where play is done. t is the clock to draw.
function advance(clocks, p, ms, speed, last, skip) {
  let q = p + speedOf(speed) * Math.max(0, ms) / 1000;
  const t0 = Math.floor(p), t1 = Math.floor(q);
  if (skip && t1 > t0) {
    const n = nextActive(clocks, t1 - 1, 1);   // the first clock with activity at or after the landing
    if (n !== null && n > t1) q += n - t1;   // whole clocks: the fraction carries (CodeRabbit on #1054)
  }
  if (q >= last) return { p: last, t: last, done: true };
  return { p: q, t: Math.floor(q), done: false };
}

// A command's program step, the domain-flow debugger's for its STREAM event (#836), or null: a record written before
// the steps, or a command with none.
function commandStep(N, c) {
  const e = N.commands.find(x => x && x.id === c);
  return e && Number.isInteger(e.step) && e.step >= 0 ? e.step : null;
}
// ?command= as a command id, or null when it is not one (absent, empty, not a whole number >= 0).
function commandParam(v) {
  if (v === null || v === undefined || !/^\d+$/.test(String(v))) return null;
  const c = Number(v);
  return Number.isSafeInteger(c) ? c : null;
}
// The domain-flow debugger at a step, from the aflow bundle's URL path: a machine run's dflow sits beside its aflow
// (/files/<run>/aflow/ -> /files/<run>/dflow/). null for a bundle that is not a run's, or no step.
function dflowHref(bundlePath, step) {
  if (step === null || step === undefined) return null;
  const m = /^(\/files\/.+\/)aflow\/?$/.exec(bundlePath || "");
  if (!m) return null;
  return "/view/domainflow/index.html?bundle=" + encodeURIComponent(m[1] + "dflow/").replace(/%2F/g, "/") + "#step=" + step;
}

// The occupancy page at a clock in picoseconds (#390 step 4b): a machine run's dflow, beside its aflow, the page that
// draws its banks, slots and L1 lanes on one axis. null for a bundle that is not a run's.
function occupancyHref(bundlePath, ps) {
  const m = /^(\/files\/.+\/)aflow\/?$/.exec(bundlePath || "");
  if (!m || !Number.isFinite(ps)) return null;
  return "/view/occupancy/index.html?bundle=" + encodeURIComponent(m[1] + "dflow/").replace(/%2F/g, "/") + "&ps=" + Math.round(ps);
}

// A row's description, for a hover.
function describeRow(N, r) {
  const f = x => (x === NEVER ? "—" : String(x));
  const kind = r.side === "A" ? "A" : r.side === "B" ? "B" : r.side === "I" ? "init" : "vector";
  const step = commandStep(N, r.command);
  return { title: kind + " lane " + r.lane + ", command " + r.command + (step === null ? "" : " (step " + step + ")"),
           lines: ["L2 slot " + r.slot + ", row " + r.l2_row + ", " + r.elements + (r.side === "I" ? " words" : " elements"),
                   "read " + f(r.issued) + " · back " + f(r.returned) + " · written " + f(r.written) +
                   " · first " + f(r.first_out) + " · last " + f(r.last_out),
                   "slack " + (slack(r) === null ? "—" : slack(r)) + " clocks" +
                   (r.flags & ROW_FLAG.SEAMLESS ? " · seamless" : "") + (r.flags & ROW_FLAG.COPY ? " · a copy (reads nothing)" : "")] };
}

// ---------------------------------------------------------------------- the values (format version 2)
// A 32-bit word as its number system shows it: an intN (2..32) as a signed decimal, an fp32 as the shortest decimal
// that reads back to the same float, anything else as hex. null for no value (a version-1 record).
const F32 = new DataView(new ArrayBuffer(4));
function formatValue(bits, system) {
  if (bits === null || bits === undefined) return null;
  bits = bits >>> 0;
  const m = /^int(\d+)$/.exec(system || "");
  if (m && +m[1] >= 2 && +m[1] <= 32) {
    const sh = 32 - Number(m[1]);
    return String(sh ? (bits << sh) >> sh : bits | 0);
  }
  if (system === "fp32") {
    F32.setUint32(0, bits);
    const f = F32.getFloat32(0);
    if (Number.isNaN(f)) return "NaN";
    if (!Number.isFinite(f)) return f > 0 ? "inf" : "-inf";
    if (f === 0) return Object.is(f, -0) ? "-0" : "0";
    for (let p = 1; p <= 9; p++) {   // the shortest that reads back: fp32 needs at most 9 digits
      const d = Number(f.toPrecision(p));
      if (Math.fround(d) === f) return String(d);
    }
    return String(f);
  }
  return "0x" + bits.toString(16).padStart(8, "0");
}

// The number system of a location's value: an operand's (A, B) is the element's, every other the accumulator's.
function systemOf(N, loc) {
  if (!N.values) return null;
  return loc === LOC.A || loc === LOC.B ? N.values.element : N.values.accumulator;
}

// A PE entry's value as text, or null when the record has none.
function entryValue(N, e) {
  return N && N.values && e.value !== null && e.value !== undefined ? formatValue(e.value, systemOf(N, e.loc)) : null;
}

// PE(i, j)'s entry at location `loc` in clock t, read straight from the frame (its entries are in row-major,
// location order, so a binary search finds it): null when it holds nothing there. Cheap enough for a hover.
function entryAt(N, t, i, j, loc) {
  const w = N.pesAt.get(t);
  if (!w) return null;
  const [at, count] = w, pe = N.L.pe, want = (i * 65536 + j) * 8 + loc;
  let lo = 0, hi = count - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1, o = at + mid * pe;
    const key = (N.pb.getUint16(o, true) * 65536 + N.pb.getUint16(o + 2, true)) * 8 + N.pb.getUint8(o + 4);
    if (key === want) {
      return { row: i, col: j, loc, flags: N.pb.getUint8(o + 5), command: N.pb.getUint16(o + 6, true),
               k: N.pb.getUint16(o + 8, true), origin: N.pb.getUint16(o + 10, true),
               value: N.L.values ? N.pb.getUint32(o + 12, true) : null };
    }
    if (key < want) lo = mid + 1; else hi = mid - 1;
  }
  return null;
}

// PE(i, j)'s partial sums up to clock t: its accumulator after each product of the reduction it holds at t, oldest
// first, back to the reduction's first product (or `limit` products, or the record's first clock). Each is
// { clock, command, k, value, first } (value: the word; first: the reduction's first product, so a list whose
// head is not first was cut short). [] when its accumulator holds nothing at t.
function partialSums(N, i, j, t, limit = 64) {
  const out = [];
  for (let c = t; c >= N.from && c > t - 65536 && out.length < limit; c--) {   // a bounded walk, for a hover
    const e = entryAt(N, c, i, j, LOC.ACC);
    if (!e) break;
    if (((e.flags >> 5) & 3) < 2) {   // a product's clock (useful or padded), not a held one
      out.push({ clock: c, command: e.command, k: e.k, value: e.value, first: !!(e.flags & PE_FLAG.FIRST) });
      if (e.flags & PE_FLAG.FIRST) break;
    }
  }
  return out.reverse();
}

// The words still in stream buffer m (A lanes 0..R-1, then B) at the end of clock t, the next to leave first: its
// row's words [length - left, length). [] for an empty buffer or a record without words.
function laneValues(N, t, m) {
  const l = lanes(N, t)[m];
  if (!l || !l.left || !N.wb) return [];
  const side = m < N.R ? "A" : "B", lane = m < N.R ? m : m - N.R;
  let row = null;
  for (const r of N.rows)
    if (r.side === side && r.lane === lane && r.command === l.command && r.written !== NEVER && r.written <= t &&
        (!row || r.written > row.written)) row = r;
  if (!row) return [];
  const words = rowWords(N, row);
  return words.slice(Math.max(0, words.length - l.left));
}

// A PE location's description, for a hover; with N, its value too.
function describeEntry(e, N) {
  const f = [];
  if (e.flags & PE_FLAG.FIRST) f.push("first");
  if (e.flags & PE_FLAG.LAST) f.push("last");
  if (e.flags & PE_FLAG.INIT) f.push("init");
  if (e.flags & PE_FLAG.NEGATE) f.push("negate");
  if (e.flags & PE_FLAG.PADDED) f.push("padded");
  const name = LOC_NAMES[e.loc];
  const what = e.loc === LOC.A || e.loc === LOC.B ? "element " + e.k
             : e.loc === LOC.ACC ? ALU_CLASSES[(e.flags >> 5) & 3]
             : "row " + e.origin;
  const v = entryValue(N, e);
  return name + (v === null ? "" : " = " + v) + ": command " + e.command + ", " + what +
         (f.length ? " (" + f.join(", ") + ")" : "");
}

// ---------------------------------------------------------------------- the array schedule (format version 3, #879)
// What each gate means, when a command waited on it (aflow-format.md, node<n>.fires).
const GATE_WORDS = { order: "the previous command", interval: "its interval (the L1 credit)", a: "A's tile in L2",
                     b: "B's tile in L2", init: "its init's tile in L2", halo: "its halo's tile in L2",
                     slot: "its result slot's credit", drain: "the drain rule",
                     buffer: "room in the L1 vector buffer, or a free lane for a stream" };

// The gates fire `f` waited on, in words, with the L2 slot each names: "B's tile in L2 (slot 3)" (`slots` false:
// without the slots, the cause's kind, as the totals group them). The order and interval gates are the array's own
// pace, so they name a wait only when nothing else bound it.
function waitCause(N, f, slots = true) {
  const cmd = N.commands.find(c => c && c.id === f.command) || {};
  const ops = cmd.operands || {}, res = cmd.result_tile || null;
  const named = f.bound.filter(g => g !== "order" && g !== "interval");
  const words = (named.length ? named : f.bound).map(g => {
    if (g === "a" && cmd.pass) return "its lanes' rows held";   // a pass reads no tile (#1001)
    if (!slots) return g === "slot" && f.merge ? "its partial staged in L2" : GATE_WORDS[g] || g;
    if (g === "slot" && res) return (f.merge ? "its partial staged in L2" : GATE_WORDS.slot) + " (slot " + res.slot + ")";
    if (ops[g] && Number.isInteger(ops[g].slot)) return GATE_WORDS[g] + " (slot " + ops[g].slot + ")";
    return GATE_WORDS[g] || g;
  });
  return words.join(" and ");
}

// The schedule of the array over the run, from the fires and the PE frames:
//   tiles   per command, in the order they fired: its fire, the clock its own pace let it go (the later of its order
//           and interval gates), its wait past that and what it waited on, and its span on the array, from its
//           first element entering an edge (written + 2) to its last (last_out + 1); null where it did not happen
//   waits   the waits' totals, by the kind of gate that bound them: { commands, clocks, by: { kind: [commands, clocks] } }
//   rows    per PE row that ever held a product: the clocks it held something (`at`, ascending) and, for each, its
//           PEs' useful products (an A with its B), padded products (an A with no B) and results draining north (a
//           north register, no product). Sparse: a long window's idle clocks cost nothing (CodeRabbit on #879's view)
//   util    useful products over R x C x the clocks recorded
// A record before version 3 has no fires: tiles and waits are empty, and the rows are still drawn.
function arraySchedule(N) {
  const span = new Map();
  for (const r of N.rows) {
    if ((r.side !== "A" && r.side !== "B") || r.written === NEVER) continue;
    const s = span.get(r.command) || [Infinity, -Infinity, true];
    s[0] = Math.min(s[0], r.written + 2);
    if (r.last_out === NEVER) s[2] = false; else s[1] = Math.max(s[1], r.last_out + 1);
    span.set(r.command, s);
  }
  // Each tile's rows into the L2 (version 4): its first row's write to its last's, and its rows' waits whole.
  const out = new Map();
  if (N.receiver) for (const r of N.receiver.results) {
    if (r.written === NEVER) continue;
    const o = out.get(r.command) || { first: Infinity, last: -Infinity, rows: 0, waited: 0, wait: 0 };
    o.first = Math.min(o.first, r.written); o.last = Math.max(o.last, r.written); o.rows++;
    if (r.wait > 0) { o.waited++; o.wait = Math.max(o.wait, r.wait); }
    out.set(r.command, o);
  }
  const waits = { commands: 0, clocks: 0, by: {} };
  const tiles = N.fires.map(f => {
    const pace = Math.max(f.order, f.interval), wait = Math.max(0, f.fired - pace), s = span.get(f.command);
    const t = { command: f.command, step: commandStep(N, f.command), fired: f.fired, pace, wait, bound: f.bound,
                merge: f.merge, cause: wait > 0 ? waitCause(N, f) : null, kind: wait > 0 ? waitCause(N, f, false) : null,
                start: s ? s[0] : null, end: s && s[2] ? s[1] : null, written: out.get(f.command) || null };
    if (wait > 0) {
      const w = waits.by[t.kind] || (waits.by[t.kind] = [0, 0]);
      w[0]++; w[1] += wait; waits.commands++; waits.clocks += wait;
    }
    return t;
  });
  const n = N.to - N.from + 1, rows = new Map();
  let useful = 0;
  const rowOf = (i, t) => {   // row i's entry for clock t, the clocks visited in ascending order
    let r = rows.get(i);
    if (!r) rows.set(i, r = { row: i, at: [], useful: [], padded: [], draining: [] });
    if (r.at[r.at.length - 1] !== t) { r.at.push(t); r.useful.push(0); r.padded.push(0); r.draining.push(0); }
    return r;
  };
  for (const t of [...N.pesClocks].sort((a, b) => a - b)) {
    if (t < N.from || t > N.to) continue;
    const [at, count] = N.pesAt.get(t);
    let pe = -1, product = false;
    for (let k = 0; k < count; k++) {   // row-major, in location order: a PE's A comes before its north register
      const o = at + k * N.L.pe, i = N.pb.getUint16(o, true), j = N.pb.getUint16(o + 2, true);
      const loc = N.pb.getUint8(o + 4), flags = N.pb.getUint8(o + 5), id = i * N.C + j;
      if (id !== pe) { pe = id; product = false; }
      if (loc === LOC.A) {
        product = true;
        const r = rowOf(i, t), last = r.at.length - 1;
        if (flags & PE_FLAG.PADDED) r.padded[last]++;
        else { r.useful[last]++; useful++; }
      } else if (loc === LOC.NORTH && !product) {
        const r = rowOf(i, t);
        r.draining[r.at.length - 1]++;
      }
    }
  }
  return { tiles, waits, rows: [...rows.values()].sort((a, b) => a.row - b.row), from: N.from, clocks: n,
           util: n > 0 ? useful / (N.R * N.C * n) : 0 };
}

// ---------------------------------------------------------------------- the receiving buffer (format version 4)
// The receiving buffer at the end of clock t: per column j, per phase p, the words its FIFO holds, oldest first, each
// { command, row, clock } (its arrival); and `written`, the rows written into the L2 in clock t. null before version 4.
// The words are the record's rwords less those whose row was written by t: aflow_check A16 holds them to the frames.
function lowerBound(a, pred) {   // the first index of a sorted list at which pred holds
  let lo = 0, hi = a.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (pred(a[mid])) hi = mid; else lo = mid + 1; }
  return lo;
}
function receiver(N, t) {
  const X = N.receiver;
  if (!X) return null;
  const cols = X.fifo.map(ph => ph.map(ws => {
    // Taken by t, and its row not yet written by t. Both clocks rise along a FIFO, so this is one run.
    const end = lowerBound(ws, w => w.clock > t), start = lowerBound(ws, w => w.left === NEVER || w.left > t);
    return ws.slice(start, Math.max(start, end)).map(w => ({ command: w.command, row: w.row, clock: w.clock }));
  }));
  return { cols, written: X.written.get(t) || [] };
}
// The east receiver at clock t (version 8; null before): for each array row, the pass rows its receiver row holds, each
// with the elements in by t (each came in the clock after it left the east edge), until the Combiner writes it into
// the L2; and the rows written in clock t.
function east(N, t) {
  const X = N.east;
  if (!X) return null;
  const rows = X.byLane.map(rs => rs.filter(r => r.first_in !== NEVER && r.first_in <= t && (r.written === NEVER || r.written > t))
    .map(r => {
      // The edges are recorded only inside the window, the rows whole: a row's elements leave in order (A29), so those
      // before its first recorded one came in before the window (CodeRabbit's local review of #1001 step 3b). A row
      // whole by t holds them all; one with none recorded and not whole held an unrecorded number (`unseen`).
      const a = X.arrivals.get(r.lane * 65536 + r.command) || [];
      const whole = r.whole !== NEVER && r.whole <= t;
      const unseen = !whole && !a.length && r.first_in < N.from;
      const held = whole ? r.elements : (a.length ? a[0].k : 0) + lowerBound(a, x => x.at > t);
      return { command: r.command, row: r.row, lane: r.lane, slot: r.slot, relu: r.relu, elements: r.elements,
               held, whole, unseen };
    }));
  return { rows, written: X.written.get(t) || [] };
}
// The east receiver's held count for the footer: a row whose count the window did not record is named, not
// counted as none (CodeRabbit on #1006).
function eastHeld(ex) {
  let n = 0, unseen = 0;
  for (const rs of ex.rows) for (const r of rs) { if (r.unseen) unseen++; else n += r.held; }
  return n + " held" + (unseen ? " (and " + unseen + " row" + (unseen > 1 ? "s" : "") + " whose count the window did not record)" : "");
}
// Row i's east receiver at clock t, for the hover: what it holds, and the row written from it this clock.
function describeEast(N, t, i) {
  const x = east(N, t);
  if (!x || i < 0 || i >= N.R) return null;
  const lines = x.rows[i].length ? x.rows[i].map(r => "command " + r.command + "'s tile row " + r.row + ": " +
    (r.unseen ? "elements in before the recording's window, not recorded, of " : r.held + " of ") +
    r.elements + " elements" + (r.whole ? ", whole" : "") + ", for slot " + r.slot + (r.relu ? " (with ReLU)" : ""))
    : ["empty"];
  const out = x.written.filter(r => r.lane === i);
  if (out.length) lines.push("written into the L2 this clock: " + out.map(r => "command " + r.command + "'s tile row " + r.row +
    (r.whole !== NEVER ? " (whole at clock " + r.whole + ")" : "")).join(", "));
  const leaving = (N.edgesAt.get(t) || []).filter(e => e.edge === EDGE.EAST_OUT && e.index === i);
  if (leaving.length) lines.push("leaving the east edge this clock: " + leaving.map(e => "command " + e.command + "'s element " +
    e.k_or_row + (N.values ? " = " + formatValue(e.value, N.values.element) : "")).join(", "));
  return { title: "row " + i + "'s east receiver at clock " + t, lines };
}
// Column j's FIFOs at the end of clock t, as the record's frame has them: [phase 0, phase 1] (a clock with no frame
// held nothing). The test holds receiver() to it.
function fifoFrame(N, t, j) {
  const X = N.receiver;
  if (!X || !X.fifosAt.has(t)) return [0, 0];
  const at = X.fifosAt.get(t) + 4 + 4 * j;
  return [X.fb.getUint16(at, true), X.fb.getUint16(at + 2, true)];
}
// A tile's colour index: its command (the page maps it to a hue), so a tile has one colour on every column.
function describeReceiver(N, t, j) {
  const r = receiver(N, t);
  if (!r) return null;
  const lines = [0, 1].map(p => {
    const ws = r.cols[j][p];
    if (!ws.length) return "phase " + p + ": empty";
    const runs = [];
    for (const w of ws) {
      const last = runs[runs.length - 1];
      if (last && last.command === w.command) last.rows.push(w.row);
      else runs.push({ command: w.command, rows: [w.row] });
    }
    return "phase " + p + ": " + ws.length + " of " + N.receiver.depth + " — " + runs.map(x => "command " + x.command + " rows " +
      x.rows[0] + (x.rows.length > 1 ? "–" + x.rows[x.rows.length - 1] : "")).join(", ");
  });
  const out = r.written.filter(x => j < ((N.commands[x.command] || {}).b_lanes || 0));
  if (out.length) lines.push("written into the L2 this clock: " + out.map(x => "row " + x.row + " of command " + x.command +
    (x.wait ? " (waited " + x.wait + " clocks whole)" : "")).join(", "));
  return { title: "column " + j + "'s receiving buffer at clock " + t, lines };
}

// A tile's hover: its command, its fire, and what it waited on.
function describeTile(N, t) {
  const lines = ["fired at clock " + t.fired + (t.step === null ? "" : ", program step " + t.step)];
  if (t.wait > 0) lines.push("waited " + t.wait + " clocks past its own pace (clock " + t.pace + ") on " + t.cause);
  else lines.push("fired at its own pace: " + waitCause(N, t));
  lines.push(t.start === null ? "no element entered the array" :
    "on the array from clock " + t.start + (t.end === null ? " (still streaming at the record's end)" : " to " + t.end));
  if (t.written) lines.push("its " + t.written.rows + " rows written into the L2 from clock " + t.written.first + " to " + t.written.last +
    (t.written.waited ? "; " + t.written.waited + " waited whole, at most " + t.written.wait + " clocks" : ""));
  return { title: "command " + t.command, lines };
}

const API = { occupancyHref, NEVER, LAYOUT, CLIENTS, SLOT_STATES, SLOT_OPS, GATES, GATE_WORDS, arraySchedule, describeTile, receiver, fifoFrame, describeReceiver, east, eastHeld, describeEast, waitCause, rowWords, LOC, LOC_NAMES, EDGE, EDGE_NAMES, PE_FLAG, ROW_FLAG, ALU_CLASSES,
              manifest, node, pes, grid, dominant, lanes, edgesAt, laneKey, phases, extent, slack, schedule, jumps, fault,
              nodeFor, clockOf, openClock, bufferDepth, activity, nextActive, SPEEDS, DEFAULT_SPEED, speedOf, nextSpeed,
              playSpan, playStart, advance, commandStep, commandParam, dflowHref,
              describeRow, describeEntry, formatValue, systemOf, entryValue, entryAt, partialSums, laneValues };
if (typeof module !== "undefined" && module.exports) module.exports = API;
else root.ArrayData = API;
})(typeof self !== "undefined" ? self : this);
