// ============================================================================
// tools/visualization/occupancy/aflow_lanes.js
// The occupancy page's aflow lanes (#390 step 3; docs/plans/resource-occupancy-per-clock.md §3.4): a run's aflow
// record beside its dflow, on the dflow's picosecond axis. No drawing and no fetching: index.html draws, and
// test_viewer_aflow.py runs this file under Node against a real run directory.
//
// Reads the record through the array view's data layer (tools/visualization/array/array_data.js, ArrayData.node), the
// record's one reader, and turns it into lanes:
//   - an L2 bank lane per bank: each access a bar over the L2 clock it was served in; before it, the time it was queued
//     (from its request: waiting for its turn or its data) and, within that, the clocks it stalled on its bank;
//   - an L2 slot lane per slot, from the record's slot-pool operations (version 7): the states as a strip, the
//     tile-ready tokens (signal) and the credits (release) marked;
//   - a Streamer lane per node (version 3's fires): each command from its fire to its last element out of L1, and its
//     wait past the array's pace (max(order, interval)) before it, with what it waited on;
//   - an L1 lane per stream buffer (§3.1's table): an A or B lane's vector writes and streams, the init rows, a receiver
//     column's words in, and the receivers' rows out. A side's lanes fold into one;
//   - an east receiver lane per array row a pass hands out (version 8, #1001): each pass row held from its first
//     element in to the Combiner's write of it, and the rows out.
// Every item names the dflow tile it moves (its index in the dflow's tiles, or -1), so selecting a tile lights it here.
//
// KPU terms: buffers, credits, slots and streams. Nothing here says hit, miss or evict.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
(function (root) {
"use strict";

const NEVER = 0xFFFFFFFF;
const STREAMER_READ = 0, RESULT_WRITE = 4;
const SIGNAL = 1, RELEASE = 4, FREE = 0;
const ROW_COPY = 32;

// Clock n's edge in picoseconds, as cycle::Domain::edge computes it: phase + floor(n * num / den), exactly. A version-6
// record has no exact period: its period_ps (a whole number of picoseconds on every clock kpu-sim runs) is used.
function clock(period, periodPs, phase) {
  if (Array.isArray(period) && period.length === 2) {
    const num = BigInt(period[0]), den = BigInt(period[1]), ph = BigInt(phase || 0);
    return n => Number(ph + (BigInt(n) * num) / den);
  }
  if (!(periodPs > 0)) throw new Error("a clock with no period");
  return n => (phase || 0) + Math.floor(n * periodPs);
}

// The dflow tile an aflow tile names: a mesh run's L2 names a tile by the run's key (matrix A, ti the key), which the
// manifest's `tiles` names ("A[0,1]", the dflow's spelling); without it, the record's own fields.
function tileNamer(m) {
  const names = m.tiles && typeof m.tiles === "object" ? m.tiles : null;
  // ti 0xFFFF is a key past the u16 (the streams clamp it): it names no one tile, so it joins none.
  return t => (names && t.matrix === 0 && t.tj === 0 && t.tk === 0 && t.ti !== 0xFFFF && typeof names[String(t.ti)] === "string")
    ? names[String(t.ti)] : "ABC"[t.matrix] + "#" + t.ti + "," + t.tj + "," + t.tk;
}

// The lanes of every node of the record. `nodes`: ArrayData.node of each manifest node (in its order); `tileIndex`: a
// tile's name -> its dflow index (or -1). Returns { lanes, slotNodes, notes, clocks }: slotNodes, the nodes whose L2
// slots the record carries, so the page draws those slots from the record rather than from its derived holdings;
// clocks, each node's { kpu, l2 } clock -> picoseconds (l2 null when its L2 was not observed).
function lanes(m, nodes, tileIndex) {
  const kpuPs = m.clock && m.clock.period_ps;
  const name = tileNamer(m), out = [], slotNodes = new Set(), notes = [], clocks = new Map();
  const idx = t => { const i = tileIndex(name(t)); return i === undefined ? -1 : i; };
  // The record's end: the run's, or the clock its cap stopped it at, after which nothing is recorded, so no lane runs
  // on past it (CodeRabbit on #981). The window bounds the PEs' frames only: the rows, bank accesses and slot
  // operations are whole, inside it or not, and so are these lanes.
  const stop = m.truncated_at == null ? m.end : Math.min(m.end, m.truncated_at);
  if (m.truncated_at != null)
    notes.push("The aflow record stops at KPU clock " + m.truncated_at + ", short of the run's end at " + m.end + " (" +
               (m.incomplete || "its cap of " + Math.round((m.cap_bytes || 0) / 1048576) + " MB") + "): its lanes are " +
               "blank after it, which is no record, not idle");
  for (const N of nodes) {
    const n = N.node, l2 = N.l2;
    const kpu = clock(l2 && l2.kpu_period, kpuPs, l2 && l2.kpu_phase_ps);
    const end = kpu(stop);
    // each node's clocks in picoseconds, for a reader of the checker's violations (the invariants panel, #390 step 4c)
    clocks.set(n, { kpu, l2: l2 ? clock(l2.period, l2.period_ps, l2.phase_ps) : null });
    if (!l2) { notes.push("node " + n + ": its L2 was not observed (l2 null): no bank or slot lanes"); }
    else {
      const l2c = clock(l2.period, l2.period_ps, l2.phase_ps);
      // Bank lanes: each access over the L2 clock it was served in; `wait`, its request's edge (queued since); `stall`,
      // the clocks its bank was busy when it was at the head (`stalls` of them, the last at last_stall: drawn as one
      // run ending there, which they are when the bank is busy back to back).
      if (N.banks) {
        const banks = [];
        for (let b = 0; b < l2.banks; b++)
          banks.push({ name: "l2[" + n + "] bank " + b, kind: "bank", node: n, bank: b, items: [] });
        for (const a of N.banks) {
          if (a.bank >= banks.length) continue;
          const stall = a.stalls > 0 && a.last_stall !== NEVER ? [l2c(Math.max(a.requested, a.last_stall - a.stalls + 1)), l2c(a.last_stall + 1)] : null;
          banks[a.bank].items.push({ from: l2c(a.served), to: l2c(a.served + 1), wait: a.requested < a.served ? l2c(a.requested) : null, stall,
                                     client: a.client, write: a.kind === 1, tile: idx(a), access: a,
                                     hot: a.client === STREAMER_READ && a.stalls > 0 });
        }
        out.push(...banks);
      }
      // Slot lanes from the record's operations: each state from the operation that entered it to the next, FREE not
      // drawn; a signal is the tile-ready token, a release the credit returned upstream.
      if (N.slots) {
        slotNodes.add(n);
        const by = new Map();
        for (const o of N.slots) { if (!by.has(o.slot)) by.set(o.slot, []); by.get(o.slot).push(o); }
        for (const s of [...by.keys()].sort((a, b) => a - b)) {
          // instants: the states entered and left on one clock, drawn as no span, but joined to B's (#994)
          const ops = by.get(s), lane = { name: "l2[" + n + "] slot " + s, kind: "slotstate", node: n, slot: s, items: [], marks: [],
                                          instants: [] };
          ops.forEach((o, i) => {
            const from = l2c(o.clock), to = i + 1 < ops.length ? l2c(ops[i + 1].clock) : end;
            if (o.to !== FREE) (to > from ? lane.items : lane.instants).push({ from, to, state: o.to, tile: idx(o), op: o });
            if (o.op === SIGNAL || o.op === RELEASE) lane.marks.push({ at: from, mark: o.op === SIGNAL ? "token" : "credit", tile: idx(o), op: o });
          });
          out.push(lane);
        }
      }
    }
    const rowTile = rowTiles(N, idx);
    const st = streamer(N, kpu, end, rowTile, stop < m.end);
    if (st) out.push(st);
    out.push(...l1(N, kpu, idx, end, rowTile));
  }
  return { lanes: out, slotNodes, notes, clocks };
}

// The tile each Streamer row read: row index -> dflow tile index.
function rowTiles(N, idx) {
  // The tile each Streamer row read: its bank read's (A25 joins the k-th Streamer read to the k-th row that reads L2).
  const reads = N.banks ? N.banks.filter(a => a.client === STREAMER_READ) : [];
  // A copy (a repeated init row) reads nothing: it takes the tile of the last row read from its slot and row, and the
  // reads stay joined in order (CodeRabbit on #981).
  const rowTile = new Map(), lastRead = new Map();
  let k = 0;
  for (const r of N.rows) {
    if (r.flags & ROW_COPY) {
      const t = lastRead.get(r.slot * 65536 + r.l2_row);
      if (t !== undefined) rowTile.set(r.index, t);
      continue;
    }
    const a = reads[k++];
    if (a && a.slot === r.slot && a.row === r.l2_row) {
      rowTile.set(r.index, idx(a));
      lastRead.set(r.slot * 65536 + r.l2_row, idx(a));
    }
  }
  return rowTile;
}

// A node's Streamer lane, from its commands' fires (version 3; null without them). A command runs from its fire to
// its last element out of L1: its rows' last `last_out` (an init row's, its write), the record having no clock of
// its own for a command's end. Before its fire, the wait past the array's pace: from max(order, interval) to the fire,
// the clocks it waited on its binding gates (aflow-format.md: what a command waited on).
// A command's rows, from its manifest entry: each A lane's ceil(k / depth) vectors, each B lane's, and its init rows
// (every command of every fixture has them); null for a vector command, whose rows its entry does not count.
// Whether a truncated record holds all of a command's rows. A cap keeps the rows in issue order and drops the tail, and
// a command's init rows are read before its A and B rows (streamer.hpp, lead_of), so the command is whole when its A
// and B rows are, counted by side: each lane's ceil(k / depth) vectors. Its init rows cannot be counted from the
// manifest, which has no init span: an init lane over N L2 rows records N (CodeRabbit on #984). A vector command,
// or one with a halo or with neither A nor B lanes, is not counted: false, drawn unfinished.
function commandComplete(c, depth, rows) {
  if (!c || c.vector || (c.operands && c.operands.halo) || !depth || !(depth.A > 0) || !(depth.B > 0) ||
      !Number.isInteger(c.k)) return false;
  const a = c.a_lanes || 0, b = c.b_lanes || 0;
  if (a + b === 0) return false;
  let na = 0, nb = 0;
  for (const r of rows) { if (r.side === "A") ++na; else if (r.side === "B") ++nb; }
  return na >= a * Math.ceil(c.k / depth.A) && nb >= b * Math.ceil(c.k / depth.B);
}

// `truncated`: the record's cap stopped it before the run's end, so a command's later rows may be missing: one with
// fewer rows than its entry counts (or one whose rows it does not count) is drawn to the record's end, unfinished.
function streamer(N, kpu, end, rowTile, truncated) {
  if (!N.fires || !N.fires.length) return null;
  const n = N.node, byCmd = new Map();
  for (const r of N.rows) {
    if (!byCmd.has(r.command)) byCmd.set(r.command, []);
    byCmd.get(r.command).push(r);
  }
  const lane = { name: "streamer[" + n + "]", kind: "streamer", node: n, items: [] };
  for (const f of N.fires) {
    if (f.fired === NEVER) continue;
    // A pass has no rows of its own (#1001 step 4): its elements are the held stream rows it starts, each A row on its
    // lanes streaming the clock after its fire (A8).
    const cmd = N.commands.find(c => c && c.id === f.command);
    const rows = cmd && cmd.pass && Number.isInteger(cmd.lane)
      ? N.rows.filter(r => r.side === "A" && r.lane >= cmd.lane && r.lane < cmd.lane + (cmd.a_lanes || 0) && r.first_out === f.fired + 1)
      : byCmd.get(f.command) || [];
    let last = -1, cut = false;
    for (const r of rows) {
      const t = r.last_out !== NEVER ? r.last_out : r.side === "I" && r.written !== NEVER ? r.written : NEVER;
      if (t === NEVER) cut = true; else last = Math.max(last, t);
    }
    if (truncated) {   // its rows after the cut are not in the record (CodeRabbit's local review of #390 step 4a)
      if (!commandComplete(cmd, N.laneDepth, rows)) cut = true;
    }
    const from = kpu(f.fired);
    const to = cut || last < 0 ? Math.max(kpu(f.fired + 1), end) : kpu(last + 1);
    const pace = Math.max(f.order === NEVER ? 0 : f.order, f.interval === NEVER ? 0 : f.interval);
    const tiles = [...new Set(rows.map(r => rowTile.has(r.index) ? rowTile.get(r.index) : -1).filter(t => t >= 0))];
    // `last`: its last element's own clock, in ps (null when unfinished); `to`, the bar's exclusive end
    const it = { from, to, last: cut || last < 0 ? null : kpu(last), tile: tiles.length ? tiles[0] : -1, tiles, fire: f, cut, rows: rows.length,
                 waited: f.fired > pace ? f.fired - pace : 0 };
    if (it.waited) it.stall = [kpu(pace), from];
    lane.items.push(it);
  }
  return lane;
}

// A node's L1 stream-buffer lanes: one per buffer, each side's folded into a group lane (`group`, its members' `member`).
function l1(N, kpu, idx, end, rowTile) {
  const n = N.node, out = [];
  const group = (side, label) => ({ name: "l1[" + n + "] " + label, kind: "l1", node: n, side, group: true, open: false, items: [] });
  const sides = { A: group("A", "A lanes"), B: group("B", "B lanes"), I: group("I", "init rows") };
  const members = { A: new Map(), B: new Map(), I: new Map() };
  for (const r of N.rows) {
    const g = sides[r.side];
    if (!g) continue;
    const tile = rowTile.has(r.index) ? rowTile.get(r.index) : -1;
    const lane = members[r.side];
    if (!lane.has(r.lane))
      lane.set(r.lane, { name: "l1[" + n + "] " + (r.side === "I" ? "init" : r.side) + " lane " + r.lane, kind: "l1", node: n,
                         side: r.side, member: g.name, items: [] });
    const items = [];
    if (r.written !== NEVER) items.push({ from: kpu(r.written), to: kpu(r.written + 1), access: "write", tile, row: r });
    if (r.first_out !== NEVER && r.last_out !== NEVER)
      items.push({ from: kpu(r.first_out), to: kpu(r.last_out + 1), access: "stream", tile, row: r });
    else if (r.first_out !== NEVER)   // still streaming where the record stops: drawn to its end, and said so
      items.push({ from: kpu(r.first_out), to: Math.max(kpu(r.first_out + 1), end), access: "stream", tile, row: r, cut: true });
    lane.get(r.lane).items.push(...items);
    g.items.push(...items);
  }
  for (const s of ["A", "B", "I"]) {
    if (!members[s].size) continue;
    out.push(sides[s], ...[...members[s].keys()].sort((a, b) => a - b).map(k => members[s].get(k)));
  }
  // The receivers: each column's words in (the array's port), and each result row out (the Combiner's).
  const X = N.receiver, E = N.east;
  // A result row's tile, north or east (version 8): the result writes that put it in L2 (#1007). The Combiner writes a
  // tile row of `span` L2 rows as `span` writes, to L2 rows row * span + c of its slot, in the clock it is written; an
  // east row is one write. So a row's writes are the result writes on its slot, at its L2 rows, landed in its write's
  // L2 clock or after, the first `span` of them by request: not the k-th on the slot, which a vector tile's writes
  // there, or a row wider than one L2 row, would shift. A row's span is the Combiner's (`combiner.hpp`): a gemm row's
  // b_lanes int32 words, a vector row's k, over consecutive L2 rows of whole words (#941); a pass's row, one.
  const writes = N.banks ? N.banks.filter(a => a.client === RESULT_WRITE) : [];
  const resTile = new Map(), bySlot = new Map();
  for (const a of writes) { if (!bySlot.has(a.slot)) bySlot.set(a.slot, []); bySlot.get(a.slot).push(a); }
  for (const l of bySlot.values()) l.sort((a, b) => a.request - b.request);
  const rowBytes = N.l2 && N.l2.row_bytes > 0 ? N.l2.row_bytes : 0;
  const spanOf = r => {
    const cmd = N.commands.find(c => c && c.id === r.command);
    if (!cmd || cmd.pass || !rowBytes) return 1;
    const n = cmd.vector ? cmd.k : cmd.b_lanes;
    return 4 * n <= rowBytes || rowBytes < 4 ? 1 : Math.ceil(n / Math.floor(rowBytes / 4));
  };
  const l2c = N.l2 ? clock(N.l2.period, N.l2.period_ps, N.l2.phase_ps) : null;
  const both = [...(X ? X.results : []), ...(E ? E.rows : [])].filter(r => r.written !== NEVER).sort((a, b) => a.written - b.written);
  const taken = new Set();
  for (const r of both) {
    const span = spanOf(r);
    const lo = r.row * span, at = kpu(r.written);
    const mine = (bySlot.get(r.slot) || []).filter(a => !taken.has(a) && a.row >= lo && a.row < lo + span &&
                                                         (!l2c || l2c(a.requested + 1) > at)).slice(0, span);
    for (const a of mine) taken.add(a);
    if (mine.length) resTile.set(r, idx(mine[0]));
  }
  if (X) {
    const order = X.results.filter(r => r.written !== NEVER).sort((a, b) => a.written - b.written);
    const rx = { name: "l1[" + n + "] receivers", kind: "l1", node: n, side: "R", group: true, open: false, items: [] };
    const cols = new Map();
    for (let j = 0; j < X.fifo.length; j++)
      for (const ph of X.fifo[j]) for (const w of ph) {
        if (!cols.has(j)) cols.set(j, { name: "l1[" + n + "] receiver col " + j, kind: "l1", node: n, side: "R", member: rx.name, items: [] });
        const r = X.byRow.get(w.command * 65536 + w.row), tile = r && resTile.has(r) ? resTile.get(r) : -1;
        const it = { from: kpu(w.clock), to: kpu(w.clock + 1), access: "word", tile, word: w };
        cols.get(j).items.push(it);
        rx.items.push(it);
      }
    const outLane = { name: "l1[" + n + "] receivers out", kind: "l1", node: n, side: "R", member: rx.name, items: [] };
    for (const r of order) {
      const it = { from: kpu(r.written), to: kpu(r.written + 1), access: "row", tile: resTile.has(r) ? resTile.get(r) : -1, result: r };
      outLane.items.push(it);
      rx.items.push(it);
    }
    out.push(rx, ...[...cols.keys()].sort((a, b) => a - b).map(j => cols.get(j)), outLane);
  }
  // The east receiver (version 8): each row a pass hands it, held from its first element in until the Combiner writes
  // it (drawn to the record's end, and said so, if it never was), and the rows out.
  if (E && E.rows.length) {
    const ex = { name: "l1[" + n + "] east receiver", kind: "l1", node: n, side: "E", group: true, open: false, items: [] };
    const rowsOf = new Map();
    for (const r of E.rows) {
      if (r.first_in === NEVER) continue;
      if (!rowsOf.has(r.lane)) rowsOf.set(r.lane, { name: "l1[" + n + "] east row " + r.lane, kind: "l1", node: n, side: "E", member: ex.name, items: [] });
      const tile = resTile.has(r) ? resTile.get(r) : -1, cut = r.written === NEVER;
      const it = { from: kpu(r.first_in), to: cut ? Math.max(kpu(r.first_in + 1), end) : kpu(r.written), access: "held", tile, east: r, cut };
      rowsOf.get(r.lane).items.push(it);
      ex.items.push(it);
    }
    const eOut = { name: "l1[" + n + "] east out", kind: "l1", node: n, side: "E", member: ex.name, items: [] };
    for (const r of E.rows.filter(x => x.written !== NEVER).sort((a, b) => a.written - b.written)) {
      const it = { from: kpu(r.written), to: kpu(r.written + 1), access: "row", tile: resTile.has(r) ? resTile.get(r) : -1, east: r };
      eOut.items.push(it);
      ex.items.push(it);
    }
    out.push(ex, ...[...rowsOf.keys()].sort((a, b) => a - b).map(k => rowsOf.get(k)), eOut);
  }
  return out;
}

const API = { lanes, clock, tileNamer, commandComplete };
if (typeof module !== "undefined" && module.exports) module.exports = API;
else root.OccAflow = API;
})(typeof self !== "undefined" ? self : this);
