// ============================================================================
// tools/visualization/common/program.js
// The program pane, shared (docs/plans/station-view-and-dependency-flows.md §3.7, step 8): a mesh program's .dcsp
// text with the lines being executed lit and the lines already done greyed. The domain-flow debugger lights the step
// it stands on (L-B's order of the actions); the Station view lights the steps whose events are in progress at its
// time t (L-CA's clock). Both draw the same pane from this module, so the two cannot drift apart.
//
// It reads a parsed .dflow v7/v8 record (MeshRecord.parse, domainflow/mesh.js): R.lines (the program's text), the
// steps' lines (R.steps.line, 1-based) and the events' times (R.events.cycle and end, picoseconds) and steps
// (R.events.action).
//
// fetchBundle is the one fetch here: a .dflow bundle's manifest and its tables' files, by URL, as MeshRecord.parse
// takes them. No drawing: render returns the pane's HTML.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
(function (root) {
"use strict";

// A .dflow bundle's files from `base` (its URL, ending in /): the manifest as text and each table's .bin as an
// ArrayBuffer. `fetchFn` is fetch (a test passes its own).
async function fetchBundle(base, fetchFn) {
  const f = fetchFn || fetch;
  const get = async (n, text) => {
    const r = await f(new URL(n, base).href, { cache: "no-store" });
    if (!r.ok) throw new Error(n + ": HTTP " + r.status);
    return text ? r.text() : r.arrayBuffer();
  };
  const files = { "manifest.json": await get("manifest.json", true) };
  for (const t of Object.values(JSON.parse(files["manifest.json"]).tables || {}))
    if (t && typeof t.file === "string" && /^[\w.-]+\.bin$/.test(t.file)) files[t.file] = await get(t.file);
  return files;
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// The pane's HTML: a span a line (data-line, 1-based), "cur" for a line in `cur`, "done" for one in `done` and not in
// `cur`. `cur` and `done` are Sets of line numbers.
function render(lines, cur, done) {
  return lines.map((t, i) => {
    const n = i + 1, cls = cur.has(n) ? " cur" : done.has(n) ? " done" : "";
    return '<span class="ln' + cls + '" data-line="' + n + '">' + esc(t || " ") + "</span>";
  }).join("");
}

// ---------------------------------------------------------------------- by step (the domain-flow debugger)
// The lines of the steps before s: done, as the debugger greys them.
function doneBefore(R, s) {
  const done = new Set();
  for (let k = 0; k < s && k < R.n; k++) done.add(R.steps.line[k]);
  return done;
}

// The next step after s (wrapping) whose line is `line`, or -1: where a click on a line goes.
function nextAtLine(R, s, line) {
  for (let k = 1; k <= R.n; k++) {
    const x = (s + k) % R.n;
    if (R.steps.line[x] === line) return x;
  }
  return -1;
}

// ---------------------------------------------------------------------- by time (the Station view)
// Each step's span on L-CA's clock: its first event's start and its last event's end (null for a step no event
// carries out). Computed once a record.
function stepSpans(R) {
  const t0 = new Array(R.n).fill(null), t1 = new Array(R.n).fill(null);
  const E = R.events;
  for (let e = 0; e < E.rows; e++) {
    const s = E.action[e];
    if (s === null || s === undefined || s >= R.n) continue;
    if (t0[s] === null || E.cycle[e] < t0[s]) t0[s] = E.cycle[e];
    if (t1[s] === null || E.end[e] > t1[s]) t1[s] = E.end[e];
  }
  return { t0, t1 };
}

// The lines at time t: `cur`, the lines of the steps in progress (t in [first start, last end), or an instant step
// at t); `done`, those of the steps finished by t, and of the steps no event carries out once a later step has
// started. A line in both (a loop's body, one iteration done and the next running) is cur.
function linesAt(R, spans, t) {
  const cur = new Set(), done = new Set();
  let started = -1;   // the last step, in order, that has started by t
  for (let s = 0; s < R.n; s++) if (spans.t0[s] !== null && spans.t0[s] <= t) started = s;
  for (let s = 0; s < R.n; s++) {
    const a = spans.t0[s], b = spans.t1[s], line = R.steps.line[s];
    if (a === null) { if (s < started) done.add(line); continue; }
    if (a <= t && (t < b || (a === b && a === t))) cur.add(line);
    else if (b <= t) done.add(line);
  }
  for (const l of cur) done.delete(l);
  return { cur, done };
}

// The step a click on `line` goes to from time t: the first step at that line that starts after t, else the line's
// first step; with its start. null when no event carries out a step at that line.
function stepAtLine(R, spans, t, line) {
  let first = null, next = null;
  for (let s = 0; s < R.n; s++) {
    if (R.steps.line[s] !== line || spans.t0[s] === null) continue;
    if (first === null || spans.t0[s] < spans.t0[first]) first = s;
    if (spans.t0[s] > t && (next === null || spans.t0[s] < spans.t0[next])) next = s;
  }
  const s = next !== null ? next : first;
  return s === null ? null : { step: s, t0: spans.t0[s] };
}

const ProgramPane = { fetchBundle, render, doneBefore, nextAtLine, stepSpans, linesAt, stepAtLine };
if (typeof module !== "undefined" && module.exports) module.exports = ProgramPane;
else root.ProgramPane = ProgramPane;
})(typeof window !== "undefined" ? window : globalThis);
