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

// The browser's storage, best effort: it can be disabled or full, and what it holds can be anything. A read
// that fails or does not fit gives the default; a write that fails changes nothing but the next session.
const store = {
  get(key, fallback, valid) {
    try {
      const raw = localStorage.getItem(key);
      if (raw === null) return fallback;
      const v = JSON.parse(raw);
      return valid(v) ? v : fallback;
    } catch (e) { return fallback; }
  },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* not kept */ } },
};
const isObject = v => v !== null && typeof v === "object" && !Array.isArray(v);

const state = M.parseState(location.search);
let data = null;          // the last /api/tree reply: {root, db, runs, tree, viewers}
let tabs = [];            // the selected run's tabs
let frames = new Map();   // tab id -> {choice href, iframe}: the selected run's views made so far
let framesVersion = null; // the selected run's version when its views were made
let tabArt = {};          // tab id -> the record last shown in it, for the selected run
const savedOpen = store.get("kpu.wb.open", null, v => Array.isArray(v) && v.every(x => typeof x === "string"));
const open = new Set(savedOpen || []);
let openTouched = savedOpen !== null;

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
  } catch (e) {
    if (n === asked) say("Could not read the runs: " + e.message);   // a later load's status is not overwritten
    return;
  }
  if (n !== asked) return;   // a later load was asked for meanwhile
  if (!r.ok) {
    say("No database " + (state.db || ".") + " under the root; showing the root.");
    if (state.db) { state.db = ""; pushState(true); return load(); }
    return;
  }
  data = d;
  // The server's name for the database (db/ is db): events are matched against it.
  if (state.db !== data.db) { state.db = data.db; pushState(true); }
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
function saveOpen() { openTouched = true; store.set("kpu.wb.open", [...open]); }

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

function renderTree(focusSelected) {
  const box = $("tree");
  if (!data) return;
  // The tree keeps the focus it had: rebuilding it replaces the focused row. Focus never moves in from elsewhere.
  const had = box.contains(document.activeElement) ? document.activeElement : null;
  const hadKey = had && had.dataset ? (had.dataset.id ? "id:" + had.dataset.id : had.dataset.key ? "key:" + had.dataset.key : "") : "";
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
  if (had) {
    const rows = [...box.querySelectorAll(".row")];
    let back = focusSelected ? sel
      : rows.find(r => (r.dataset.id && hadKey === "id:" + r.dataset.id) || (r.dataset.key && hadKey === "key:" + r.dataset.key));
    // A row inside a closed folder is hidden and cannot take focus (a refresh can move a run into one): the
    // outermost closed folder's own row takes it.
    let shut = null;
    for (let li = back && back.closest("li"); li; li = li.parentElement && li.parentElement.closest("li"))
      if (li.classList.contains("closed")) shut = li;
    if (shut) back = shut.querySelector(":scope > .row");
    (back || box).focus({ preventScroll: true });
  }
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
  select(list[j], true);
});
$("filter").addEventListener("input", renderTree);

// ------------------------------------------------------------------ a run and its views
function select(id, fromKeys) {
  if (id === state.run) return;
  state.run = id;
  pushState(false);
  renderTree(fromKeys);
  renderRun();
}

function dropFrames() {
  for (const f of frames.values()) f.iframe.remove();
  frames = new Map();
  framesVersion = null;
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
  if (shownRun !== run.id) { dropFrames(); shownRun = run.id; tabArt = {}; $("stage").replaceChildren(); }
  // Views made from an older version of the run (rewritten while no stream was open, say) offer a reload.
  if (frames.size && framesVersion !== null && run.version !== framesVersion && run.status !== "running")
    notice("This run has a newer version.");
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
    onclick: () => { state.view = t.id; state.art = tabArt[t.id] || ""; pushState(false); renderRun(); },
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
  if (choice && choice.artifact) tabArt[tab.id] = choice.artifact;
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
    if (framesVersion === null) framesVersion = data.runs[state.run].version;
  }
  f.iframe.hidden = false;
  bar.append(el("span", { class: "muted", text: tab.title }),
             el("span", { class: "spacer" }),
             el("a", { href: choice.href, target: "_blank", rel: "noopener", text: "open on its own ↗" }));
}

// ------------------------------------------------------------------ the information pane
const fold = store.get("kpu.wb.fold", {}, isObject);
function section(id, title, body, closedByDefault) {
  const d = el("details", { "data-section": id }, el("summary", { text: title }), el("div", { class: "body" }, body));
  d.open = id in fold ? !fold[id] : !closedByDefault;
  d.addEventListener("toggle", () => { fold[id] = !d.open; store.set("kpu.wb.fold", fold); });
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
      ["exit code", run.result ? null : run.exit_code],   // a run that failed before its result has only this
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
// Each opening of the dialog is a session, and each listing a numbered request within it: a listing that
// arrives after a later one, or after the dialog closed, is dropped.
let browsing = 0, session = 0;
async function browse(path, fresh) {
  const dlg = $("open-dialog");
  if (fresh) session++;
  const n = ++browsing, s = session;
  let d;
  try {
    const r = await fetch("/api/dirs?path=" + encodeURIComponent(path), { cache: "no-store" });
    if (!r.ok) throw new Error("HTTP " + r.status);
    d = await r.json();
  } catch (e) {
    if (n === browsing && s === session) say("Could not list " + (path || "the root") + ": " + e.message);
    return;
  }
  if (n !== browsing || s !== session || (!fresh && !dlg.open)) return;
  dlg.dataset.path = d.path;
  // Buttons, not links: each is reached and pressed from the keyboard, and none submits the form.
  const go = (label, to, cls) => el("button", { type: "button", class: cls, text: label, onclick: () => browse(to) });
  const crumbs = $("crumbs");
  crumbs.replaceChildren(go("root", "", "crumb"));
  let acc = "";
  for (const part of d.path ? d.path.split("/") : []) {
    acc = acc ? acc + "/" + part : part;
    crumbs.append(" / ", go(part, acc, "crumb"));
  }
  const list = $("dirs");
  list.replaceChildren();
  if (d.parent !== null) list.append(el("li", {}, go("\u2191 ..", d.parent, "dir")));
  for (const x of d.dirs) {
    const b = go(x.name, x.path, "dir");
    b.prepend(el("span", { class: "muted", text: x.run ? "\u25cf " : "\u25a1 " }));
    if (x.run) b.title = "a run directory";
    list.append(el("li", {}, b));
  }
  if (!d.dirs.length) list.append(el("li", { class: "empty", text: "No directories here." }));
  if (!dlg.open) dlg.showModal();
}
$("open").addEventListener("click", () => browse(state.db, true));
$("open-dialog").addEventListener("close", () => { session++; });
$("open-here").addEventListener("click", () => {
  const dlg = $("open-dialog");
  state.db = dlg.dataset.path || "";
  state.run = ""; state.view = ""; state.art = "";
  store.set("kpu.wb.db", state.db);
  dlg.close();
  pushState(false);
  dropFrames(); shownRun = null;
  load();
});

// ------------------------------------------------------------------ panes: resize and hide
const panes = $("panes");
const saved = store.get("kpu.wb.panes", {}, isObject);
for (const side of ["left", "right"])
  if (typeof saved[side] === "number" && saved[side] >= 160) panes.style.setProperty("--" + side, saved[side] + "px");
for (const s of document.querySelectorAll(".split")) {
  s.addEventListener("pointerdown", ev => {
    ev.preventDefault();
    const id = ev.pointerId;
    s.setPointerCapture(id);
    s.classList.add("dragging"); document.body.classList.add("resizing");
    const side = s.dataset.split, box = panes.getBoundingClientRect();
    const move = e => {
      if (e.pointerId !== id) return;
      const w = side === "left" ? e.clientX - box.left : box.right - e.clientX;
      const px = Math.max(160, Math.min(box.width * 0.5, w));
      panes.style.setProperty("--" + side, px + "px");
      saved[side] = Math.round(px);
    };
    // One clean-up, however the drag ends: released, cancelled, or its capture lost. The resize state goes
    // first, so the views take the pointer again whatever the storage does.
    let ended = false;
    const end = e => {
      if (e.pointerId !== id || ended) return;
      ended = true;
      for (const [t, f] of [["pointermove", move], ["pointerup", end], ["pointercancel", end], ["lostpointercapture", end]])
        s.removeEventListener(t, f);
      s.classList.remove("dragging"); document.body.classList.remove("resizing");
      store.set("kpu.wb.panes", saved);
    };
    s.addEventListener("pointermove", move);
    for (const t of ["pointerup", "pointercancel", "lostpointercapture"]) s.addEventListener(t, end);
  });
}
function toggle(cls, button) {
  const hidden = panes.classList.toggle(cls);
  button.setAttribute("aria-pressed", String(!hidden));
  saved[cls] = hidden; store.set("kpu.wb.panes", saved);
}
for (const [cls, id] of [["no-nav", "toggle-nav"], ["no-info", "toggle-info"]]) {
  if (saved[cls] === true) { panes.classList.add(cls); $(id).setAttribute("aria-pressed", "false"); }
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
let es = null, watching = null, retry = 0;
function watch() {
  if (!window.EventSource || watching === state.db) return;
  if (es) es.close();
  watching = state.db;
  const db = state.db;
  const stream = new EventSource("/api/events" + (db ? "?db=" + encodeURIComponent(db) : ""));
  // Each connection reloads the tree: events sent while no stream was open are lost.
  es = stream;
  stream.onopen = () => { say("Live"); refreshSoon(); };
  stream.onerror = () => {
    if (stream !== es) return;   // a stream already replaced
    if (stream.readyState !== EventSource.CLOSED) { say("Live updates paused; reconnecting."); return; }
    // Closed for good (a refused stream: its database went, say). Load again after a pause: the database is
    // checked, the root taken if it is gone, and a new stream opened.
    say("Live updates stopped; checking the database.");
    if (watching === db) { watching = null; es = null; }
    clearTimeout(retry);
    retry = setTimeout(load, 2000);
  };
  for (const name of ["run-added", "run-changed", "run-removed"])
    stream.addEventListener(name, ev => {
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
const lastDb = store.get("kpu.wb.db", "", v => typeof v === "string");
if (!new URLSearchParams(location.search).has("db") && lastDb) {
  state.db = lastDb;
  pushState(true);
}
load();
})();
