// The conductor: one WebSocket, one state, one animation loop; every view linked to the same
// selected (f, α) — click it anywhere (plane, profile, channelizer) and all views follow.
import { Channelizer } from "./channelizer.js";
import { Composer } from "./composer.js";
import { initPopovers, initPrimer, renderHeaders, setHeroEquation, setSideEquation } from "./explain.js";
import { Hero } from "./hero.js";
import { Moments } from "./moments.js";
import { CycleProfile, Probe, SidePanel, hz } from "./panels.js";
import { $, $$, cmags, debounce, el, fmtA } from "./util.js";
import { decode } from "./wire.js";

const S = {
  view: { mode: "3d", quantity: "C", conj: false, tab: "slice", sliceq: "C", mkind: false, mshow: "abs", floor: true },
  snap: null, live: null, sel: null, playing: false, ws: null, gain: null, preset: null,
};

let hero, chan, cdp, side, probe, moments, composer, schema;

async function boot() {
  schema = await (await fetch("/api/schema")).json();
  renderHeaders();
  initPopovers();
  initPrimer();
  hero = new Hero($("#hero"), { onSelect: (s) => select(snapSel(s)) });
  chan = new Channelizer($("#wf"), { onPair: (s) => select(snapSel(s, true)), hint: $("#wf-hint") });
  cdp = new CycleProfile($("#cdp"), { onPick: ({ alpha, conj }) => select({ alpha, conj, f: peakF(alpha, conj) }) });
  side = new SidePanel($("#side2"));
  probe = new Probe($("#probe"));
  moments = new Moments($("#moments"));
  composer = new Composer($("#composer"), schema.signals, schema.analysis, {
    onSpec: (spec, draft) => configure({ spec, draft }),
    onAnalysis: (a) => configure({ analysis: a }),
    onOpen: openRecording,
  });
  for (const ev of ["dragenter", "dragover"]) document.addEventListener(ev, (e) => { e.preventDefault(); document.body.classList.add("dropping"); });
  for (const ev of ["dragleave", "drop"]) document.addEventListener(ev, (e) => { e.preventDefault(); if (ev === "drop" || !e.relatedTarget) document.body.classList.remove("dropping"); });
  document.addEventListener("drop", (e) => { const f = e.dataTransfer?.files?.[0]; if (f) openRecording(f); });
  wireTools();
  buildPresets();
  loadPreset(schema.presets[0]);
  connect();
  let last = performance.now();
  const loop = (now) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    for (const p of [hero, chan, cdp, side, probe, moments]) {
      try { p.frame(now, dt); } catch (e) { console.error(e); }
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

// ------------------------------------------------------------------------------ connection
function connect() {
  const ws = (S.ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`));
  ws.binaryType = "arraybuffer";
  ws.onopen = () => configure({ spec: S.spec, analysis: S.analysis, keep_selection: false });
  ws.onmessage = (e) => {
    if (typeof e.data === "string") {
      const m = JSON.parse(e.data);
      if (m.type === "error") toast(m.message);
      return;
    }
    const m = decode(e.data);
    if (m.type === "snapshot") onSnapshot(m.meta, m.arrays);
    else if (m.type === "selection") onSelection(m.meta, m.arrays);
    else if (m.type === "live") onLive(m.meta, m.arrays);
    else if (m.type === "hos") { side.hos = m.meta.hos; explainBlind(m.meta); }
  };
  ws.onclose = () => { toast("connection lost — reconnecting…"); setTimeout(connect, 1200); };
}

const send = (op, payload = {}) => S.ws?.readyState === 1 && S.ws.send(JSON.stringify({ op, ...payload }));

const sendDraft = debounce((msg) => msg && send("configure", msg), 70);   // sendDraft(null) cancels
function configure({ spec, analysis, draft = false, keep_selection = true }) {
  if (spec) S.spec = spec;
  if (analysis) S.analysis = { ...S.analysis, ...analysis };
  const msg = { spec: S.spec, analysis: S.analysis, draft, keep_selection };
  $("#busy").classList.add("on");
  if (draft) sendDraft(msg);
  else { sendDraft(null); send("configure", msg); }
  if (spec && S.preset && !draft) markCustom();
}

function select(sel) {
  if (!sel || !isFinite(sel.alpha) || !isFinite(sel.f)) return;
  S.sel = sel;
  if (sel.conj !== S.view.conj) setKind(sel.conj);
  hero.setSelection(sel); cdp.sel = sel; chan.sel = sel;
  send("select", sel);
}

// snap a clicked α onto a nearby detection or theoretical feature
function snapSel(s, loose = false) {
  if (!S.snap) return s;
  const m = S.snap.meta, key = s.conj ? "c" : "nc";
  const cands = [...(m[`${key}_detections`] || []), ...(m[`${key}_theory`] || [])];
  const rowH = (s.conj ? 2 : 1) * m.alpha_max / m.rows;
  const tol = loose ? Math.max(1.5 / 256, 2 * rowH) : 2 * rowH;
  let best = null;
  for (const c of cands) if (Math.abs(c.alpha - s.alpha) < tol && (!best || Math.abs(c.alpha - s.alpha) < Math.abs(best.alpha - s.alpha))) best = c;
  if (!best) return s;
  if (loose && !s.conj && s.fsign) return { ...s, alpha: best.alpha };
  return { ...s, alpha: best.alpha };
}

function peakF(alpha, conj) {
  const v = hero.view;
  if (!v || v.conj !== conj) return 0;
  const r = Math.max(0, Math.min(v.rows - 1, Math.floor(((alpha - v.lo) / (v.hi - v.lo)) * v.rows)));
  let bi = 0, bv = -1;
  for (let c = 0; c < v.cols; c++) if (v.est[r * v.cols + c] > bv) { bv = v.est[r * v.cols + c]; bi = c; }
  return -0.5 + (bi + 0.5) / v.cols;
}

// ------------------------------------------------------------------------------ messages
function onSnapshot(meta, A) {
  if (meta.draft === false || !S.snap || meta.version >= (S.snap.meta.version ?? 0)) S.snap = { meta, arrays: A };
  $("#busy").classList.remove("on");
  if (!S.playing) S.live = null;
  updateHero(false);
  if (!S.playing) chan.setImage(A.wf.data, A.wf.shape[0], A.wf.shape[1]);
  chan.setPSD(A.psd_f.data, A.psd.data, A.psd_theory?.data);
  const lines = meta.lines_theory?.length ? meta.lines_theory : meta.lines;     // mark only the significant ones
  const amp = (l) => Math.hypot(l.re, l.im), top = Math.max(0, ...lines.map(amp));
  chan.lines = lines.filter((l) => amp(l) > 0.2 * top).sort((a, b) => amp(b) - amp(a)).slice(0, 24);
  cdp.set({ nc: A.nc_cdp.data, c: A.c_cdp.data, amax: meta.alpha_max, n: meta.n, multi: new Set(meta.components.map((c) => c.tag)).size > 1,
    tN: meta.nc_theory || [], tC: meta.c_theory || [], dN: meta.nc_detections, dC: meta.c_detections,
    thN: meta.nc_threshold, thC: meta.c_threshold });
  cdp.conj = S.view.conj;
  const multi = new Set(meta.components.map((c) => c.tag)).size > 1;
  const labels = (dets) => Object.fromEntries(dets.filter((d) => d.label).map((d) => [Math.round(Math.abs(d.alpha) * 1e9), multi ? d.label : d.label.replace(/^[^·]*·/, "")]));
  for (const [conj, key] of [[false, "nc"], [true, "c"]]) {
    const mm = meta.moments[key];
    moments.set(conj, A[`${key}_caf`] ? { alphas: mm.alphas, taus: mm.taus, period: mm.period, R: A[`${key}_caf`].data } : null, labels(meta[`${key}_detections`]));
  }
  moments.lines = meta.lines;
  $(".wipe").classList.toggle("off", !meta.exact);
  if (meta.theory_note && meta.theory_note !== S.theoryNote) toast(`No theory drawn: ${meta.theory_note}`);
  S.theoryNote = meta.theory_note;
  stats(meta);
  if (meta.selection && !S.sel) select(meta.selection);
}

function onSelection(meta, A) {
  S.sel = { f: meta.f, alpha: meta.alpha, conj: meta.conj };
  hero.setSelection(S.sel); cdp.sel = S.sel; chan.sel = S.sel;
  side.slice = { f: A.slice_f.data, C: A.slice_C.data, S: A.slice_S.data, Ct: A.slice_C_theory?.data, St: A.slice_S_theory?.data,
    sel: S.sel, conj: meta.conj, label: meta.theory_label };
  let coh = null;
  if (A.slice_C_theory) {
    const f = A.slice_f.data, i = Math.max(0, Math.min(f.length - 1, Math.round((meta.f - f[0]) / (f[1] - f[0]))));
    coh = cmags(A.slice_C_theory.data)[i];
  }
  probe.set({ ...meta, coherence: coh }, A.probe_z.data, A.probe_mean.data);
}

function onLive(meta, A) {
  if (!S.playing) return;
  S.live = A;
  if (meta.resolution) S.liveRes = meta.resolution;
  updateHero(true);
  chan.pushRows(A.wf_rows.data, A.wf_rows.shape[0]);
  const n = A.psd.data.length, f = new Float32Array(n);
  for (let i = 0; i < n; i++) f[i] = (i - n / 2) / n;
  chan.setPSD(f, A.psd.data, null);
  if (A.nc_cdp && cdp.data) cdp.set({ ...cdp.data, nc: A.nc_cdp.data, c: A.c_cdp.data,
    thN: meta.nc_threshold ?? cdp.data.thN, thC: meta.c_threshold ?? cdp.data.thC });   // the live plane's own guide
  if (A.probe_z) probe.push(A.probe_z.data, A.probe_mean.data, A.probe_count.data[0]);
  if (A.nc_caf) moments.liveR(A.nc_caf.data);
  stats(S.snap?.meta, meta);
}

// A detection theory cannot explain (a capture, or an inexact scene) is explained by the blind
// estimates instead, once the fingerprint step has made them: k/T, 2f₀ + k/T, 2f₀ + (2k+1)/(2T).
function explainBlind(m) {
  if (!S.snap || S.snap.meta.exact || !m.blind || m.version !== S.snap.meta.version) return;
  let changed = false;
  for (const [key, conj] of [["nc", false], ["c", true]]) {
    for (const d of S.snap.meta[`${key}_detections`] || []) {
      const l = m.blind.labels.find((b) => b.conj === conj && Math.abs(b.alpha - d.alpha) < 1e-9);
      if (l && !d.label) { d.label = l.label; changed = true; }
    }
  }
  if (changed) onSnapshot(S.snap.meta, S.snap.arrays);
}

async function openRecording(file) {
  toast(`reading ${file.name}…`);
  let info;
  try {
    const r = await fetch(`/api/recording?name=${encodeURIComponent(file.name)}`, { method: "POST", body: file,
      headers: { "Content-Type": "application/octet-stream" } });
    info = await r.json();
    if (!r.ok) throw new Error(info.error || `HTTP ${r.status}`);
  } catch (e) { toast(String(e.message || e)); return; }
  S.preset = null;
  $$("#presets .chip").forEach((c) => c.classList.remove("on"));
  S.sel = null;
  side.hos = null;                                  // the last scene's fingerprint is not this one's
  side.fs = sampleRate(info.name);
  composer.loadRecording({ ...info, fs: side.fs ? hz(side.fs) : null }, S.analysis);
  $("#story").innerHTML = `<b>${esc(info.name)} — a recording</b>No theory here: what you see is estimated, and each detection is named by the carrier and symbol rate the data reveal on their own (Higher order tab).`;
  $("#story").style.display = "";
  configure({ spec: { recording: info.id }, keep_selection: false });
  toast(`${info.name}: ${info.n} samples`);
}

// the sample rate a capture's name states, as in Spooner's 'wcdma_fs_6.25MHz.tim': Hz, or null
function sampleRate(name) {
  const m = /fs[_-]?(\d+(?:\.\d+)?)\s*([kMG]?)Hz/i.exec(name);
  return m ? +m[1] * ({ "": 1, k: 1e3, K: 1e3, m: 1e6, M: 1e6, g: 1e9, G: 1e9 }[m[2]] ?? 1) : null;
}

const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

// ------------------------------------------------------------------------------ hero data
function updateHero(animate) {
  if (!S.snap) return;
  const { meta, arrays } = S.snap, v = S.view;
  const kind = v.conj ? "c" : "nc", Q = v.quantity;
  const src = (S.playing && S.live?.[`${kind}_${Q}`]) || arrays[`${kind}_${Q}`];
  const th = arrays[`${kind}_${Q}_theory`];
  const [rows, cols] = src.shape;
  const lo = v.conj ? -meta.alpha_max : 0, hi = meta.alpha_max;
  const est = new Float32Array(src.data.length);
  const thv = th ? new Float32Array(th.data.length) : null;
  let view;
  if (Q === "C") {
    let m = 0;
    for (let r = v.conj ? 0 : 1; r < rows; r++) for (let c = 0; c < cols; c++) m = Math.max(m, src.data[r * cols + c]);
    m = Math.max(m, 0.12);
    // contrast: map [noise floor, peak] → [0, 1]; the floor is the median of the pooled estimate
    const inDiamond = [];
    for (let i = (v.conj ? 0 : cols); i < src.data.length; i += 7) if (src.data[i] > 0) inDiamond.push(src.data[i]);
    inDiamond.sort((a, b) => a - b);
    const floor = S.view.floor && inDiamond.length ? 0.9 * inDiamond[Math.floor(inDiamond.length / 2)] : 0;
    const ease = (old, now) => (old != null && animate ? old + (now - old) * 0.15 : now);
    S.gain = ease(S.gain, m);
    S.floor = ease(S.floor, Math.min(floor, 0.6 * m));
    const g = S.gain, f0 = S.floor, span = Math.max(1e-6, g - f0);
    for (let i = 0; i < est.length; i++) est[i] = Math.min(1.15, Math.max(0, (src.data[i] - f0) / span));
    if (thv) for (let i = 0; i < thv.length; i++) thv[i] = Math.min(1.15, Math.max(0, (th.data[i] - f0) / span));
    if (!v.conj) { est.fill(0, 0, cols); if (thv) thv.fill(0, 0, th.shape[1]); }      // α = 0 is trivially 1
    view = { label: "|C|", scaleHi: g.toFixed(2), scaleLo: f0.toFixed(2), readout: (x) => (f0 + x * span).toFixed(3) };
  } else {
    let m = -1e9;
    for (let i = 0; i < src.data.length; i++) m = Math.max(m, src.data[i]);
    const R = 50, base = m - R;
    for (let i = 0; i < est.length; i++) est[i] = Math.max(0, (src.data[i] - base) / R);
    if (thv) for (let i = 0; i < thv.length; i++) thv[i] = Math.max(0, (th.data[i] - base) / R);
    view = { label: "|S| dB", scaleHi: `${m.toFixed(0)}`, scaleLo: `${base.toFixed(0)}`, readout: (x) => `${(x * R + base).toFixed(1)} dB` };
  }
  hero.setView({ ...view, est, rows, cols, th: thv, thRows: th?.shape[0], thCols: th?.shape[1], lo, hi, conj: v.conj, quantity: Q }, { animate });
  hero.setFeatures(meta[`${kind}_theory`] || [], meta[`${kind}_detections`] || []);
}

// ------------------------------------------------------------------------------ chrome
function setKind(conj) {
  S.view.conj = conj;
  $$('#hero .seg[data-key="conj"] button').forEach((b) => b.classList.toggle("on", (b.dataset.v === "1") === conj));
  cdp.conj = conj;
  setHeroEquation(conj, S.view.quantity);
  updateHero(false);
}

function wireTools() {
  for (const seg of $$(".seg[data-key]")) {
    seg.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      const key = seg.dataset.key, v = b.dataset.v;
      seg.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      if (key === "mode") { S.view.mode = v; hero.setMode(v); }
      else if (key === "quantity") { S.view.quantity = v; $("#hero-title").textContent = v === "C" ? "Spectral coherence" : "Spectral correlation"; setHeroEquation(S.view.conj, v); updateHero(false); }
      else if (key === "conj") setKind(v === "1");
      else if (key === "tab") { side.tab = v; setSideEquation(v); $('#side2 .seg[data-key="sliceq"]').style.visibility = v === "slice" ? "visible" : "hidden"; }
      else if (key === "sliceq") side.q = v;
      else if (key === "mkind") moments.setKind(v === "1");
      else if (key === "mshow") moments.setMode(v);
    });
  }
  const wipe = $("#wipe");
  wipe.oninput = () => { hero.split = +wipe.value; };
  $("#hero").addEventListener("split", (e) => { wipe.value = e.detail; });
  $("#play").onclick = togglePlay;
  window.addEventListener("keydown", (e) => {
    if (e.target.closest("input, select, textarea")) return;
    if (e.code === "Space") { e.preventDefault(); togglePlay(); }
    if (e.key === "m") $(`#hero .seg[data-key="mode"] button[data-v="${S.view.mode === "3d" ? "map" : "3d"}"]`).click();
    if (e.key === "c") setKind(!S.view.conj);
  });
  setHeroEquation(false, "C");
}

function togglePlay() {
  S.playing = !S.playing;
  $("#play").classList.toggle("on", S.playing);
  send(S.playing ? "play" : "pause");
  if (S.playing) probe.n = 0;
}

function buildPresets() {
  const nav = $("#presets");
  for (const p of schema.presets) nav.append(el("button", { class: "chip", title: `${p.tagline} — ${p.story}`, "data-id": p.id, onclick: () => loadPreset(p, true) }, p.title));
}

function loadPreset(p, send_ = false) {
  S.preset = p;
  side.fs = null;
  $$("#presets .chip").forEach((c) => c.classList.toggle("on", c.dataset.id === p.id));
  const analysis = Object.fromEntries(schema.analysis.map((a) => [a.name, a.default]));
  Object.assign(analysis, Object.fromEntries(Object.entries(p.view || {}).filter(([k]) => k in analysis)));
  S.spec = structuredClone(p.spec);
  S.analysis = analysis;
  S.sel = null;
  const q = p.view?.quantity || "C";                                  // a scene may open on |S|
  $(`#hero .seg[data-key="quantity"] button[data-v="${q}"]`)?.click();
  composer.load(S.spec, S.analysis, p);
  $("#story").innerHTML = `<b>${p.title} — ${p.tagline}</b>${p.story}`;
  $("#story").style.display = "";
  if (send_) configure({ spec: S.spec, analysis: S.analysis, keep_selection: false });
}

function markCustom() {
  $("#story").style.display = "none";
}

function stats(meta, live) {
  if (!meta) return;
  const r = live?.resolution || (S.playing && S.liveRes) || meta.resolution;
  const dt = r.dt, df = r.df;
  const ms = live ? live.compute_ms : meta.timings.total;
  $("#stats").innerHTML = `<span>Δf <b>1/${Math.round(1 / df)}</b></span><span>Δt <b>${dt >= 1e4 ? (dt / 1024).toFixed(0) + "k" : dt}</b></span>` +
    `<span>ΔtΔf <b>${Math.round(dt * df)}</b></span><span>${S.playing ? "live" : "snap"} <b>${ms.toFixed(0)} ms</b></span>` +
    `<span>N <b>${meta.n >= 1024 ? meta.n / 1024 + "k" : meta.n}</b></span><span>${meta.device}</span>`;
}

let toastT;
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg; t.classList.add("on");
  clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove("on"), 4000);
}

boot().catch((e) => { console.error(e); toast(String(e)); });
