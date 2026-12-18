// tools/debug-server/ui/perfetto.js -- "Open in Perfetto", for the workbench and the flat list.
//
// ui.perfetto.dev runs in this browser and cannot reach the server, so the page fetches the trace and
// hands it over with Perfetto's postMessage protocol: PING until the tab answers PONG, then
// {perfetto: {buffer, title, fileName}}. The trace goes only to the tab the click opened, and only to
// Perfetto's origin.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2026 Stillwater Supercomputing, Inc.
(function (root) {
"use strict";
const PERFETTO = "https://ui.perfetto.dev";

// Call inside a click, or the browser blocks the tab. `say` reports progress and failures.
function open(url, name, say) {
  const win = window.open(PERFETTO + "/#!/?referrer=kpu-debug-server");
  if (!win) { say("The browser blocked the Perfetto tab; allow pop-ups for this page."); return; }
  const trace = fetch(url, { cache: "no-store" }).then(r => {
    if (!r.ok) throw new Error(url + ": HTTP " + r.status);
    return r.arrayBuffer();
  });
  let ping = 0, tries = 0, over = false;
  const done = () => { over = true; clearInterval(ping); window.removeEventListener("message", onMessage); };
  // A trace that cannot be read is said at once, and the handshake stops: no waiting on Perfetto for it.
  trace.catch(e => {
    if (over) return;
    done();
    say("Could not fetch the trace: " + e.message);
  });
  async function onMessage(ev) {
    if (over || ev.origin !== PERFETTO || ev.source !== win || ev.data !== "PONG") return;
    done();
    try {
      const buffer = await trace;
      // Transferred, not copied: a large trace is not held twice. The page does not read it again.
      win.postMessage({ perfetto: { buffer, title: name, fileName: url.split("/").pop() } }, PERFETTO, [buffer]);
      say("Sent " + name + " to Perfetto.");
    } catch (e) { say("Could not fetch the trace: " + e.message); }
  }
  window.addEventListener("message", onMessage);
  ping = setInterval(() => {
    if (++tries > 400 || win.closed) { done(); say("Perfetto did not answer."); return; }
    win.postMessage("PING", PERFETTO);
  }, 50);
}

root.KpuPerfetto = { open };
})(window);
