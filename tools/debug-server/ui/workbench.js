// tools/debug-server/ui/workbench.js -- the debug server's workbench (#927).
//
//   left    the database's runs as a tree (/api/tree?db=), filtered as you type; Open picks the database,
//           any directory under the server's root (/api/dirs)
//   centre  the selected run's views as tabs, one in the viewport at a time: each an existing viewer
//           page in an iframe, made when its tab is first shown and kept while the run stays selected,
//           so switching tabs keeps each view's cursor and zoom
//   right   the run, its result and command, its artifacts and the views of each, the view shown, the
//           database, and the viewers the server hosts
//
// The state is in the URL (?db=&run=&view=&art=), so a link or a reload comes back to the same view.
// Live: one /api/events stream; the tree refreshes when a run of the database changes, and a rewritten
// selected run offers a reload. The embedded views open no stream of their own (embed=1, live.js).
// Every name from the server goes into the page as text, never as markup.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Stillwater Supercomputing, Inc.
(function () {
"use strict";
const M = window.KpuWorkbench;
const $ = id => document.getElementById(id);
const el = (tag, props, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids) if (k !== null && k !== undefined && k !== false) e.append(k);
  return e;
};

const state = M.parseState(location.search);
let data = null;          // the last /api/tree reply: {root, db, runs, tree, viewers}
let tabs = [];            // the selected run's tabs
let frames = new Map();   // tab id -> {choice href, iframe}: the selected run's views made so far
const open = new Set(JSON.parse(localStorage.getItem("kpu.wb.open") || "null") || []);
let openTouched = localStorage.getItem("kpu.wb.open") !== null;

function say(text) { $("live").textContent = text; }
function pushState(replace) {
  const url = location.pathname + M.formatState(state);
  if (replace) history.replaceState(null, "", url); else history.pushState(null, "", url);
}

// ------------------------------------------------------------------ the database and its tree
let asked = 0;
async function load() {
  const n = ++asked;
  let r, d;
  try {
    r = await fetch("/api/tree?db=" + encodeURIComponent(state.db), { cache: "no-store" });
    d = await r.json();
  } catch (e) { say("Could not read the runs: " + e.message); return; }
  if (n !== asked) return;   // a later load was asked for meanwhile
  if (!r.ok) {
    say("No database " + (state.db || ".") + " under the root; showing the root.");
    if (state.db) { state.db = ""; pushState(true); return load(); }
    return;
  }
  data = d;
  watch();
  $("db-path").textContent = data.db || ".";
  $("db-path").title = data.root + (data.db ? "/" + data.db : "");
  $("root-path").textContent = data.root;
  if (!openTouched) defaultOpen(data.tree);
  renderTree();
  const ids = Object.keys(data.runs);
  $("nav-foot").textContent = ids.length + " run" + (ids.length === 1 ? "" : "s") + " in " + (data.db || "the root");
  if (state.run && !data.runs[state.run]) { state.run = ""; pushState(true); }
  if (state.run) reveal(state.run);
  renderRun();
}

// Open every folder of a small tree, and the first level of a big one.
function defaultOpen(tree) {
  const total = Object.keys(data.runs).length;
  const walk = (n, depth) => {
    for (const d of n.dirs) {
      if (total <= 60 || depth === 0) open.add(M.folderKey(d));
      walk(d, depth + 1);
    }
  };
  walk(tree, 0);
}
function saveOpen() { openTouched = true; localStorage.setItem("kpu.wb.open", JSON.stringify([...open])); }

// Open the folders on the way to a run.
function reveal(id) {
  const walk = n => {
    if (n.runs.includes(id)) return true;
    for (const d of n.dirs) if (walk(d)) { open.add(M.folderKey(d)); return true; }
    return false;
  };
  if (data) walk(data.tree);
}

function count(n) { return n.runs.length + n.dirs.reduce((s, d) => s + count(d), 0); }

function renderTree() {
  const box = $("tree");
  if (!data) return;
  const filter = $("filter").value;
  const tree = M.filterTree(data.tree, data.runs, filter);
  const ul = el("ul", { role: "group" });
  const folderItem = n => {
    const key = M.folderKey(n);
    const isOpen = filter ? true : open.has(key);
    const li = el("li", { class: (n.kind === "group" ? "group" : "folder") + (isOpen ? "" : " closed"), role: "treeitem",
                          "aria-expanded": String(isOpen) });
    const row = el("div", { class: "row", title: n.kind === "group" ? "runs on " + n.name : n.path },
      el("span", { class: "twisty", text: isOpen ? "▾" : "▸" }),
      el("span", { class: "name", text: n.kind === "group" ? n.name : n.name + "/" }),
      el("span", { class: "count", text: String(count(n)) }));
    row.tabIndex = 0;
    const flip = () => {
      if (open.has(key)) open.delete(key); else open.add(key);
      saveOpen(); renderTree();
      const again = [...$("tree").querySelectorAll(".folder > .row, .group > .row")].find(r => r.dataset.key === key);
      if (again) again.focus();
    };
    row.dataset.key = key;
    row.addEventListener("click", flip);
    row.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); flip(); } });
    li.append(row, children(n));
    return li;
  };
  const runItem = id => {
    const r = data.runs[id];
    const cycles = r.result && typeof r.result.kpu_cycles === "number" ? r.result.kpu_cycles + " clk" : "";
    const row = el("div", { class: "row" + (id === state.run ? " selected" : ""), "data-id": id,
                            title: id + (r.device ? "  ·  " + r.device : "") + (r.status ? "  ·  " + r.status : "") },
      el("span", { class: "dot " + (r.status || "") }),
      el("span", { class: "name", text: M.leaf(id) }),
      el("span", { class: "cycles", text: cycles }));
    row.tabIndex = 0;
    row.addEventListener("click", () => select(id));
    row.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); select(id); } });
    return el("li", { class: "run", role: "treeitem", "aria-selected": String(id === state.run) }, row);
  };
  const children = n => {
    const u = el("ul", { role: "group" });
    for (const d of n.dirs) u.append(folderItem(d));
    for (const id of n.runs) u.append(runItem(id));
    return u;
  };
  for (const d of tree.dirs) ul.append(folderItem(d));
  for (const id of tree.runs) ul.append(runItem(id));
  box.replaceChildren(ul.childNodes.length ? ul : el("div", { class: "empty", text:
    filter ? "No run matches the filter." : "No runs in this database. Write one with kpu-run ... --run-dir <dir>, or Open another." }));
  const sel = box.querySelector(".row.selected");
  if (sel) sel.scrollIntoView({ block: "nearest" });
}

// The arrow keys step through the runs the tree shows.
$("tree").addEventListener("keydown", ev => {
  if (!data || (ev.key !== "ArrowDown" && ev.key !== "ArrowUp")) return;
  const filter = $("filter").value;
  const list = M.visibleRuns(M.filterTree(data.tree, data.runs, filter), filter ? null : n => open.has(M.folderKey(n)));
  if (!list.length) return;
  ev.preventDefault();
  const i = list.indexOf(state.run);
  const j = i < 0 ? 0 : Math.max(0, Math.min(list.length - 1, i + (ev.key === "ArrowDown" ? 1 : -1)));
  select(list[j]);
});
$("filter").addEventListener("input", renderTree);

// ------------------------------------------------------------------ a run and its views
function select(id) {
  if (id === state.run) return;
  state.run = id;
  pushState(false);
  renderTree();
  renderRun();
}

function dropFrames() {
  for (const f of frames.values()) f.iframe.remove();
  frames = new Map();
  $("notice").hidden = true;
}

let shownRun = null;
function renderRun() {
  const run = data && data.runs[state.run];
  if (!run) {
    dropFrames(); shownRun = null; tabs = [];
    $("tabs").replaceChildren(); $("toolbar").replaceChildren();
    $("stage").replaceChildren(el("div", { class: "placeholder", text: data && Object.keys(data.runs).length
      ? "Select a run in the tree to see its views." : "No runs here yet." }));
    renderInfo(null);
    return;
  }
  if (shownRun !== run.id) { dropFrames(); shownRun = run.id; $("stage").replaceChildren(); }
  tabs = M.tabsFor(run, data.viewers);
  const tab = M.pickTab(tabs, state.view);
  renderTabs(tab);
  showTab(tab);
  renderInfo(run);
}

function renderTabs(active) {
  const bar = $("tabs");
  bar.replaceChildren(...tabs.map(t => el("button", {
    type: "button", role: "tab", "aria-selected": String(active && t.id === active.id), "data-tab": t.id,
    title: t.choices.length > 1 ? t.title + ": " + t.choices.length + " records of this run" : t.title,
    onclick: () => { state.view = t.id; state.art = ""; pushState(false); renderRun(); },
  }, t.title, t.choices.length > 1 ? el("span", { class: "n", text: "×" + t.choices.length }) : null)));
  if (!tabs.length) bar.append(el("span", { class: "muted", text: "This run has no views." }));
}

function showTab(tab) {
  const stage = $("stage"), bar = $("toolbar");
  bar.replaceChildren();
  for (const f of frames.values()) f.iframe.hidden = true;
  for (const s of stage.querySelectorAll(".summary, .placeholder")) s.remove();
  if (!tab) { stage.append(el("div", { class: "placeholder", text: "This run has no views." })); return; }
  const choice = M.pickChoice(tab, state.art);
  if (tab.choices.length > 1) {
    const sel = el("select", { "aria-label": "Which record", onchange: ev => {
      state.art = ev.target.value; pushState(false); renderRun(); } });
    for (const c of tab.choices) {
      const o = el("option", { value: c.artifact || "", text: c.artifact || "the run" });
      if (c === choice) o.selected = true;
      sel.append(o);
    }
    bar.append(el("label", { class: "muted", text: "record " }), sel);
  }
  if (tab.kind === "summary") {
    const pre = el("pre", { class: "summary", text: "Reading the summary..." });
    stage.append(pre);
    fetch(choice.href, { cache: "no-store" }).then(r => r.ok ? r.text() : Promise.reject(new Error("HTTP " + r.status)))
      .then(t => { pre.textContent = t; }, e => { pre.textContent = "Could not read the summary: " + e.message; });
    bar.append(el("a", { href: choice.href, target: "_blank", rel: "noopener", text: "summary.txt" }));
    return;
  }
  const key = tab.id;
  let f = frames.get(key);
  if (f && f.href !== choice.href) { f.iframe.remove(); frames.delete(key); f = null; }
  if (!f) {
    const iframe = el("iframe", { src: M.embedHref(choice.href), title: tab.title + (choice.artifact ? ": " + choice.artifact : "") });
    stage.append(iframe);
    f = { href: choice.href, iframe };
    frames.set(key, f);
  }
  f.iframe.hidden = false;
  bar.append(el("span", { class: "muted", text: tab.title }),
             el("span", { class: "spacer" }),
             el("a", { href: choice.href, target: "_blank", rel: "noopener", text: "open on its own ↗" }));
}

// ------------------------------------------------------------------ the information pane
const fold = JSON.parse(localStorage.getItem("kpu.wb.fold") || "{}");
function section(id, title, body, closedByDefault) {
  const d = el("details", { "data-section": id }, el("summary", { text: title }), el("div", { class: "body" }, body));
  d.open = id in fold ? !fold[id] : !closedByDefault;
  d.addEventListener("toggle", () => { fold[id] = !d.open; localStorage.setItem("kpu.wb.fold", JSON.stringify(fold)); });
  return d;
}
function dl(pairs) {
  const d = el("dl");
  for (const [k, v, cls] of pairs) {
    if (v === null || v === undefined || v === "") continue;
    d.append(el("dt", { text: k }), el("dd", { class: cls || null }, v instanceof Node ? v : String(v)));
  }
  return d;
}

function renderInfo(run) {
  const out = [];
  if (run) {
    const res = run.result || {};
    out.push(section("run", "Run", dl([
      ["id", run.id, "mono"], ["status", el("span", { class: "st " + (run.status || ""), text: run.status || "—" })],
      ["kind", run.kind], ["device", run.device], ["program", run.program], ["started", run.started, "mono"],
      ["took", typeof run.seconds === "number" ? run.seconds.toFixed(3) + " s" : null],
      ["build", run.build, "mono"], ["git", run.git ? String(run.git).slice(0, 12) : null, "mono"],
    ])));
    if (run.result) {
      out.push(section("result", "Result", dl([
        ["KPU clocks", res.kpu_cycles], ["finished", res.finished === undefined ? null : String(res.finished)],
        ["end", typeof res.end_ps === "number" ? (res.end_ps / 1000).toFixed(3) + " ns" : null],
        ["value errors", res.data_errors], ["law errors", res.law_errors], ["replay errors", res.replay_errors],
        ["exit code", run.exit_code], ["failure", res.failure || null],
      ])));
    }
    if (run.command) {
      const text = run.command.map(a => /^[\w@%+=:,./-]+$/.test(a) ? a : "'" + a.replace(/'/g, "'\\''") + "'").join(" ");
      const copy = el("button", { type: "button", text: "Copy", onclick: async () => {
        try { await navigator.clipboard.writeText(text); copy.textContent = "Copied"; }
        catch (e) { copy.textContent = "Select and copy"; }
        setTimeout(() => { copy.textContent = "Copy"; }, 1500);
      } });
      out.push(section("command", "Reproduce", el("div", {},
        el("p", { class: "muted", text: "The command that wrote this run, from the repository's top:" }),
        el("pre", { text: text }), el("div", { style: "margin-top:6px" }, copy))));
    }
    const arts = el("ul");
    const active = M.pickTab(tabs, state.view), choice = M.pickChoice(active, state.art);
    for (const a of run.artifacts || []) {
      const href = a.url.endsWith("/") ? a.url + "manifest.json" : a.url;
      const li = el("li", {}, el("a", { href, target: "_blank", rel: "noopener", text: a.name }), " ",
                    el("span", { class: "kind", text: a.kind }), el("br"));
      for (const v of a.views || []) {
        const on = active && active.id === v.viewer && choice && choice.artifact === a.name;
        li.append(el("button", { type: "button", class: "chip" + (on ? " active" : ""),
          text: (data.viewers[v.viewer] || {}).title || v.viewer,
          onclick: () => { state.view = v.viewer; state.art = a.name; pushState(false); renderRun(); } }));
      }
      if (a.kind === "trace")
        li.append(el("button", { type: "button", class: "chip", text: "Open in Perfetto",
          onclick: () => KpuPerfetto.open(a.url, run.id + "/" + a.name, say) }));
      arts.append(li);
    }
    out.push(section("artifacts", "Artifacts (" + (run.artifacts || []).length + ")", arts));
    if (active && active.kind === "view" && choice) {
      const v = data.viewers[active.id] || {};
      out.push(section("view", "This view", dl([
        ["viewer", v.title || active.id], ["reads", v.reads || "the run's windows (/api/runs/<run>/...)"],
        ["record", choice.artifact], ["page", el("a", { href: choice.href, target: "_blank", rel: "noopener", text: "open on its own" })],
      ])));
    }
  } else {
    out.push(section("run", "Run", el("p", { class: "muted", text: "Select a run in the tree." })));
  }
  if (data) {
    out.push(section("database", "Database", dl([
      ["root", data.root, "mono"], ["database", data.db || ".", "mono"], ["runs", Object.keys(data.runs).length],
    ]), true));
    const vs = el("ul");
    for (const [name, v] of Object.entries(data.viewers))
      vs.append(el("li", {}, el("a", { href: "/view/" + encodeURIComponent(name) + "/" + v.page, target: "_blank", rel: "noopener",
                                        text: v.title }), " ", el("span", { class: "kind", text: v.reads || "a run" })));
    out.push(section("viewers", "Viewers", el("div", {},
      el("p", { class: "muted", text: "Each opens on its own too, to pick a file by hand." }), vs), true));
  }
  $("info").replaceChildren(...out);
}

// ------------------------------------------------------------------ Open: a database under the root
async function browse(path) {
  let d;
  try {
    const r = await fetch("/api/dirs?path=" + encodeURIComponent(path), { cache: "no-store" });
    if (!r.ok) throw new Error("HTTP " + r.status);
    d = await r.json();
  } catch (e) { say("Could not list " + (path || "the root") + ": " + e.message); return; }
  const dlg = $("open-dialog");
  dlg.dataset.path = d.path;
  const crumbs = $("crumbs");
  crumbs.replaceChildren(el("a", { text: "root", onclick: () => browse("") }));
  let acc = "";
  for (const part of d.path ? d.path.split("/") : []) {
    acc = acc ? acc + "/" + part : part;
    const to = acc;
    crumbs.append(" / ", el("a", { text: part, onclick: () => browse(to) }));
  }
  const list = $("dirs");
  list.replaceChildren();
  if (d.parent !== null) list.append(el("li", { onclick: () => browse(d.parent) }, el("span", { text: "↑ .." })));
  for (const x of d.dirs)
    list.append(el("li", { title: x.run ? "a run directory" : "", onclick: () => browse(x.path) },
      el("span", { text: x.run ? "●" : "□", class: "muted" }), el("span", { text: x.name })));
  if (!d.dirs.length) list.append(el("li", { class: "empty", text: "No directories here." }));
  if (!dlg.open) dlg.showModal();
}
$("open").addEventListener("click", () => browse(state.db));
$("open-here").addEventListener("click", () => {
  const dlg = $("open-dialog");
  state.db = dlg.dataset.path || "";
  state.run = ""; state.view = ""; state.art = "";
  localStorage.setItem("kpu.wb.db", state.db);
  dlg.close();
  pushState(false);
  dropFrames(); shownRun = null;
  load();
});

// ------------------------------------------------------------------ panes: resize and hide
const panes = $("panes");
const saved = JSON.parse(localStorage.getItem("kpu.wb.panes") || "{}");
if (saved.left) panes.style.setProperty("--left", saved.left + "px");
if (saved.right) panes.style.setProperty("--right", saved.right + "px");
for (const s of document.querySelectorAll(".split")) {
  s.addEventListener("pointerdown", ev => {
    ev.preventDefault();
    s.setPointerCapture(ev.pointerId);
    s.classList.add("dragging"); document.body.classList.add("resizing");
    const side = s.dataset.split, box = panes.getBoundingClientRect();
    const move = e => {
      const w = side === "left" ? e.clientX - box.left : box.right - e.clientX;
      const px = Math.max(160, Math.min(box.width * 0.5, w));
      panes.style.setProperty("--" + side, px + "px");
      saved[side] = Math.round(px);
    };
    const up = () => {
      s.removeEventListener("pointermove", move); s.removeEventListener("pointerup", up);
      s.classList.remove("dragging"); document.body.classList.remove("resizing");
      localStorage.setItem("kpu.wb.panes", JSON.stringify(saved));
    };
    s.addEventListener("pointermove", move); s.addEventListener("pointerup", up);
  });
}
function toggle(cls, button) {
  const hidden = panes.classList.toggle(cls);
  button.setAttribute("aria-pressed", String(!hidden));
  saved[cls] = hidden; localStorage.setItem("kpu.wb.panes", JSON.stringify(saved));
}
for (const [cls, id] of [["no-nav", "toggle-nav"], ["no-info", "toggle-info"]]) {
  if (saved[cls]) { panes.classList.add(cls); $(id).setAttribute("aria-pressed", "false"); }
  $(id).addEventListener("click", () => toggle(cls, $(id)));
}
document.addEventListener("keydown", ev => {
  if (!ev.altKey) return;
  // The key's position, not its character: Option+1 on a Mac types another character.
  if (ev.code === "Digit1") { ev.preventDefault(); toggle("no-nav", $("toggle-nav")); }
  if (ev.code === "Digit3") { ev.preventDefault(); toggle("no-info", $("toggle-info")); }
});

// ------------------------------------------------------------------ live
let timer = 0;
function refreshSoon() { clearTimeout(timer); timer = setTimeout(load, 250); }
function notice(text) {
  const n = $("notice");
  n.replaceChildren(el("span", { text }), el("button", { type: "button", text: "Reload the views", onclick: () => {
    dropFrames(); renderRun(); } }));
  n.hidden = false;
}
// One stream, on the database shown: the server scans only the databases a stream watches.
let es = null, watching = null;
function watch() {
  if (!window.EventSource || watching === state.db) return;
  if (es) es.close();
  watching = state.db;
  const db = state.db;
  es = new EventSource("/api/events" + (db ? "?db=" + encodeURIComponent(db) : ""));
  // Each connection reloads the tree: events sent while no stream was open are lost.
  es.onopen = () => { say("Live"); refreshSoon(); };
  es.onerror = () => { say("Live updates paused; reconnecting."); };
  for (const name of ["run-added", "run-changed", "run-removed"])
    es.addEventListener(name, ev => {
      let d;
      try { d = JSON.parse(ev.data); } catch (e) { return; }
      if (!d || typeof d.id !== "string" || db !== state.db || !M.inDatabase(d.id, state.db)) return;
      refreshSoon();
      if (d.id !== state.run || !frames.size) return;
      if (name === "run-removed") notice("This run was removed.");
      else if (!d.run || d.run.status !== "running") notice("This run has a newer version.");
    });
}

window.addEventListener("popstate", () => {
  Object.assign(state, M.parseState(location.search));
  load();
});

// The database: the URL's, else the last one opened here.
if (!new URLSearchParams(location.search).has("db") && localStorage.getItem("kpu.wb.db")) {
  state.db = localStorage.getItem("kpu.wb.db");
  pushState(true);
}
load();
})();
