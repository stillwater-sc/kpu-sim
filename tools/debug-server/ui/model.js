// tools/debug-server/ui/model.js -- the workbench's logic, with no DOM in it (#927), so Node tests it
// (test_workbench.py): which tabs a run has, the state the URL carries, and the tree's filter.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Stillwater Supercomputing, Inc.
(function (root) {
"use strict";

// The tabs' order: the run's summary, the views of the whole machine and its program, then the
// compute side's views, then the memory side's. A viewer not named here comes after, by name.
const ORDER = ["summary", "machine", "domainflow", "tileflow", "array", "occupancy", "floorplan",
               "memflow", "dram-timing", "dram-bank", "dram-swim", "dram-block"];

// A run's tabs: [{id, title, kind: "summary" | "view", choices: [{artifact, href}]}]. One tab a viewer;
// a viewer that reads several of the run's artifacts (each DMA engine's record, L-B's and L-CA's
// dflow) has a choice for each, in artifact-name order. The summary tab shows the run's summary.txt.
function tabsFor(run, viewers) {
  if (!run) return [];
  const tabs = new Map();
  const tab = (id, title, kind) => {
    if (!tabs.has(id)) tabs.set(id, { id, title, kind, choices: [] });
    return tabs.get(id);
  };
  const title = id => (viewers && viewers[id] && viewers[id].title) || id;
  const summary = (run.artifacts || []).find(a => a.kind === "summary");
  if (summary) tab("summary", "Summary", "summary").choices.push({ artifact: summary.name, href: summary.url });
  for (const v of run.views || []) tab(v.viewer, title(v.viewer), "view").choices.push({ artifact: null, href: v.href });
  for (const a of run.artifacts || [])
    for (const v of a.views || []) tab(v.viewer, title(v.viewer), "view").choices.push({ artifact: a.name, href: v.href });
  const rank = id => { const i = ORDER.indexOf(id); return i < 0 ? ORDER.length : i; };
  const out = [...tabs.values()];
  for (const t of out) t.choices.sort((x, y) => String(x.artifact || "").localeCompare(String(y.artifact || "")));
  out.sort((x, y) => rank(x.id) - rank(y.id) || x.id.localeCompare(y.id));
  return out;
}

// The tab to show for a run: the one asked for if the run has it (so a view stays put while you step
// between runs), else the summary, else the first.
function pickTab(tabs, want) {
  return tabs.find(t => t.id === want) || tabs.find(t => t.id === "summary") || tabs[0] || null;
}

// The choice to show in a tab: the artifact asked for if the tab has it, else the first.
function pickChoice(tab, want) {
  if (!tab) return null;
  return tab.choices.find(c => c.artifact === want) || tab.choices[0] || null;
}

// A view's page, embedded: the same URL with embed=1, which tells it the workbench watches the run
// (live.js opens no event stream of its own then; the browser allows 6 connections a host).
// The server's URL is kept as it is: embed=1 is appended to its query, before any fragment.
function embedHref(href) {
  const s = String(href);
  const i = s.indexOf("#");
  const head = i < 0 ? s : s.slice(0, i), hash = i < 0 ? "" : s.slice(i);
  if (/[?&]embed=1(&|$)/.test(head)) return s;
  return head + (head.includes("?") ? (/[?&]$/.test(head) ? "" : "&") : "?") + "embed=1" + hash;
}

// The state the URL carries: ?db=<dir>&run=<id>&view=<tab>&art=<artifact>. Empty ones are left out, but for
// db: "db=" names the root, so a URL without db (the workbench opened bare) is told apart from one on the root.
function parseState(search) {
  const q = new URLSearchParams(search || "");
  return { db: q.get("db") || "", run: q.get("run") || "", view: q.get("view") || "", art: q.get("art") || "" };
}
function formatState(s) {
  const q = new URLSearchParams();
  q.set("db", s.db || "");
  for (const k of ["run", "view", "art"]) if (s[k]) q.set(k, s[k]);
  const t = q.toString();
  return t ? "?" + t : "";
}

// Whether run `id` belongs to database `db` (a directory relative to the root, "" for the root).
function inDatabase(id, db) {
  return !db || id === db || id.startsWith(db + "/");
}

// The tree with only the runs whose id, device, program or status holds `text` (case aside), and the
// folders on the way to them; the tree itself when the text is blank.
function filterTree(tree, runs, text) {
  const t = String(text || "").trim().toLowerCase();
  if (!t) return tree;
  const hit = id => {
    const r = runs[id] || {};
    return [id, r.device, r.program, r.status, r.kind].some(x => x && String(x).toLowerCase().includes(t));
  };
  const walk = n => {
    const dirs = n.dirs.map(walk).filter(Boolean);
    const rs = n.runs.filter(hit);
    return dirs.length || rs.length ? Object.assign({}, n, { dirs, runs: rs }) : null;
  };
  return walk(tree) || Object.assign({}, tree, { dirs: [], runs: [] });
}

// A folder's key for its open/closed state, the same across refreshes: a directory's path, or a group's
// directory and device. Structured (JSON), so no directory's name can spell a group's key, and the group of runs
// that name no device ("unassigned") is apart from a device that happens to share its label.
function folderKey(node) {
  if (node.kind !== "group") return JSON.stringify(["dir", node.path]);
  return node.unassigned ? JSON.stringify(["unassigned", node.path]) : JSON.stringify(["group", node.path, node.name]);
}

// The runs of a tree in the order the pane lists them (each folder's groups and folders first, then
// its runs), counting only the open folders when `open` is given: the arrow keys' order.
function visibleRuns(tree, open) {
  const out = [];
  const walk = (n, top) => {
    if (!top && open && !open(n)) return;
    for (const d of n.dirs) walk(d, false);
    out.push(...n.runs);
  };
  walk(tree, true);
  return out;
}

// The last path segment of a run's id, which the tree shows (the folders name the rest).
function leaf(id) {
  const i = id.lastIndexOf("/");
  return i < 0 ? id : id.slice(i + 1);
}

const api = { ORDER, tabsFor, pickTab, pickChoice, embedHref, parseState, formatState, inDatabase, filterTree,
              folderKey, visibleRuns, leaf };
if (typeof module !== "undefined" && module.exports) module.exports = api;
else root.KpuWorkbench = api;
})(typeof window !== "undefined" ? window : globalThis);
