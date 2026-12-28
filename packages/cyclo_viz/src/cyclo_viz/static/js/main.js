// The conductor: one WebSocket, one state, one animation loop; every view linked to the same
// selected (f, α) — plus Command Palette (⌘K), Agentic Signal Brief, Undo/Redo, and Focus Modes.
import { AgentBrief, toPythonSnippet } from "./agent.js";
import { Channelizer } from "./channelizer.js";
import { CommandPalette } from "./command.js";
import { Composer, closeFloatMenus, sourceTitle } from "./composer.js";
import { DataPage } from "./data.js";
import { initErrataPage } from "./errata.js";
import { closePopover, initPopovers, initPrimerPage, showTelemetryPopover, updateTelemetryPopover } from "./explain.js";
import { Hero } from "./hero.js";
import { Moments } from "./moments.js";
import { CycleProfile, Probe, SidePanel, hz } from "./panels.js";
import { applyTheme, loadSavedTheme, T, THEME_LIST } from "./theme.js";
import { $, $$, bindScrollFade, cmags, debounce, isContainerScrollable, observeSize, scrollContainerTo } from "./util.js";
import { decode } from "./wire.js";

const ENGINE_PREF_KEYS = new Set(["estimator", "n", "nchan", "pfa", "live_chunk", "live_frames"]);
const ENGINE_STORAGE_KEY = "cycloviz-engine-v1";

const S = {
  page: "visualizer",
  view: { mode: "3d", quantity: "C", conj: false, tab: "slice", sliceq: "C", mkind: false, mshow: "abs", floor: true, layout: "overview", theme: "paper", cmap: "obsidian" },
  snap: null, snapVersion: 0, live: null, liveMeta: null, liveRes: null, sel: null, blind: null, fs: null,
  playing: false, busy: false, busyLabel: "", progress: 0, progressTarget: 0, progressStage: "", latestFullReqId: 0, bootError: null, connState: "connecting", ws: null, gain: null, floor: null, wantPlayOnConnect: false, wantPlayAfterSnap: false,
  preset: null, originPreset: null, custom: false, expanded: null, sidebarOpen: true, drawerOpen: false, drawerTall: false,
  docSection: null,
  userAnalysis: {},
  lockedAnalysis: new Set(),
  dragBaseline: null,
  autoSwitchKind: false,
  history: [], future: [],
};

let hero, chan, cdp, side, probe, moments, composer, brief, cmd, schema, errataApi, dataPage;
let _restoringNav = false;
const mqMobile = window.matchMedia("(max-width: 1180px)");

function normalizePage(raw) {
  const s = String(raw || "visualizer").toLowerCase();
  if (s === "instrument") return "visualizer";
  if (s === "primer") return "overview";
  return ["visualizer", "overview", "errata", "data"].includes(s) ? s : null;
}

function activeScrollEl(page = S.page) {
  const p = normalizePage(page);
  if (p === "overview") return $("#page-overview");
  if (p === "errata") return $("#page-errata");
  if (p === "data") return $("#page-data");
  return null;
}

function readDocScroll(page = S.page) {
  const p = normalizePage(page);
  if (p === "visualizer") return mqMobile.matches ? window.scrollY : 0;
  const sc = activeScrollEl(p);
  if (!sc) return 0;
  return isContainerScrollable(sc) ? sc.scrollTop : window.scrollY;
}

function writeDocScroll(page, top) {
  const p = normalizePage(page);
  if (p === "visualizer") {
    if (mqMobile.matches) window.scrollTo(0, top);
    else if (window.scrollY !== 0) window.scrollTo(0, 0);
    return;
  }
  const sc = activeScrollEl(p);
  if (!sc) return;
  if (isContainerScrollable(sc)) {
    sc.scrollTop = top;
    if (window.scrollY !== 0) window.scrollTo(0, 0);
  } else {
    window.scrollTo(0, top);
  }
}

function sanitizeAnalysisPatch(raw, analysisSchema = schema?.analysis || []) {
  if (!raw || typeof raw !== "object") return {};
  const byName = Object.fromEntries(analysisSchema.map((p) => [p.name, p]));
  const clean = {};
  for (const [k, v] of Object.entries(raw)) {
    const p = byName[k];
    if (!p || v == null) continue;
    if (p.kind === "choice" && Array.isArray(p.choices)) {
      const match = p.choices.find((c) => c === v || `${c}` === `${v}`);
      if (match !== undefined) clean[k] = match;
    } else if (p.kind === "bool") {
      clean[k] = Boolean(v);
    } else if (p.kind === "int" || p.kind === "float") {
      const num = Number(v);
      if (!isFinite(num)) continue;
      let clamped = num;
      if (p.lo != null) clamped = Math.max(p.lo, clamped);
      if (p.hi != null) clamped = Math.min(p.hi, clamped);
      if (p.kind === "int") clamped = Math.round(clamped);
      clean[k] = clamped;
    }
  }
  return clean;
}

function loadSavedEnginePrefs(analysisSchema) {
  try {
    const raw = JSON.parse(localStorage.getItem(ENGINE_STORAGE_KEY) || "{}");
    const filtered = Object.fromEntries(Object.entries(raw).filter(([k]) => ENGINE_PREF_KEYS.has(k)));
    return sanitizeAnalysisPatch(filtered, analysisSchema);
  } catch {
    return {};
  }
}

function saveEnginePrefs() {
  try {
    if (Object.keys(S.userAnalysis).length) localStorage.setItem(ENGINE_STORAGE_KEY, JSON.stringify(S.userAnalysis));
    else localStorage.removeItem(ENGINE_STORAGE_KEY);
  } catch { /* ignore storage errors */ }
}

function countEngineOverrides() {
  return Object.keys(S.userAnalysis).length + (S.lockedAnalysis.has("alpha_max") ? 1 : 0);
}

function syncEngineOverrideUI() {
  const count = countEngineOverrides();
  composer?.setEngineOverrideCount(count);
  const dot = $("#controls-dot");
  if (dot) dot.hidden = count === 0;
  const sdot = $("#sidebar-dot");
  if (sdot) sdot.hidden = count === 0;
}

function recordUserAnalysis(partial) {
  const clean = sanitizeAnalysisPatch(partial);
  for (const [k, v] of Object.entries(clean)) {
    S.lockedAnalysis.add(k);
    if (ENGINE_PREF_KEYS.has(k)) S.userAnalysis[k] = v;
  }
  saveEnginePrefs();
  syncEngineOverrideUI();
  return clean;
}

function resetAnalysisDefaults() {
  pushHistory();
  S.userAnalysis = {};
  saveEnginePrefs();
  S.lockedAnalysis.clear();
  const analysis = Object.fromEntries(schema.analysis.map((a) => [a.name, a.default]));
  if (S.preset && !S.custom) {
    Object.assign(analysis, Object.fromEntries(Object.entries(S.preset.view || {}).filter(([k]) => k in analysis)));
  } else if (S.spec && !S.spec.recording) {
    Object.assign(analysis, recommendedAnalysis(S.spec));
  }
  S.analysis = analysis;
  composer?.load(S.spec, S.analysis, S.preset);
  syncEngineOverrideUI();
  configure({ analysis: S.analysis, keep_selection: true });
  toast("Backend settings reset to defaults");
}

function currentSceneTitle() {
  if (S.preset) return S.custom ? `${S.preset.title} (modified)` : S.preset.title;
  return describeCustomScene(S.spec).title;
}

function defaultPreset() {
  return schema?.presets?.find((p) => p.id === schema.default_preset) || schema?.presets?.[0] || null;
}

function parseCurrentRoute() {
  const rawHash = String(location.hash || "").replace(/^#/, "").trim();
  if (rawHash) return rawHash;
  const path = String(location.pathname || "").replace(/^\/+|\/+$/g, "");
  if (!path) return "";
  const seg0 = path.split("/")[0];
  if (!normalizePage(seg0)) return "";
  return `${path}${location.search || ""}`;
}

function syncDocumentTitle() {
  if (S.page === "overview") {
    document.title = "Cyclo Overview · CycloViz";
  } else if (S.page === "errata") {
    const tag = S.docSection && !S.docSection.startsWith("er-") ? `${S.docSection} · ` : "";
    document.title = `${tag}Errata · CycloViz`;
  } else if (S.page === "data") {
    document.title = "Signals & Export · CycloViz";
  } else {
    document.title = "CycloViz · Cyclostationary Signal Visualizer";
  }
}

function buildRouteUrl() {
  const renderer = new URLSearchParams(location.search).get("renderer");
  const withRenderer = (path, params = new URLSearchParams()) => {
    if (renderer) params.set("renderer", renderer);
    const qs = params.toString();
    return qs ? `${path}?${qs}` : path;
  };
  if (S.page !== "visualizer") {
    const base = S.docSection ? `/${S.page}/${encodeURIComponent(S.docSection)}` : `/${S.page}`;
    return withRenderer(base);
  }
  const slug = S.custom || !S.preset ? "custom" : S.preset.id;
  const params = new URLSearchParams();
  const defConj = Boolean(S.preset?.view?.conj ?? S.preset?.view?.selection?.conj);
  if (S.view.conj !== defConj) params.set("conj", S.view.conj ? "1" : "0");
  if (S.view.layout !== "overview") params.set("layout", S.view.layout);
  if (S.view.tab !== "slice") params.set("tab", S.view.tab);
  if (S.view.mode !== "3d") params.set("mode", S.view.mode);
  const defQ = S.preset?.view?.quantity || "C";
  if (S.view.quantity !== defQ) params.set("q", S.view.quantity);
  const defId = defaultPreset()?.id;
  if (!S.custom && slug === defId && !params.toString()) {
    return withRenderer("/");
  }
  return withRenderer(`/visualizer/${slug}`, params);
}

function captureBrowserState(scrollOverride = null) {
  return {
    page: S.page,
    presetId: S.preset?.id || null,
    originPresetId: S.originPreset?.id || null,
    custom: S.custom,
    spec: S.spec ? structuredClone(S.spec) : null,
    analysis: S.analysis ? { ...S.analysis } : null,
    lockedAnalysis: [...S.lockedAnalysis],
    view: {
      mode: S.view.mode,
      quantity: S.view.quantity,
      conj: S.view.conj,
      tab: S.view.tab,
      layout: S.view.layout,
    },
    sel: S.sel ? { ...S.sel } : null,
    scrollTop: scrollOverride != null ? scrollOverride : readDocScroll(),
    docSection: S.docSection || null,
  };
}

function niceAlphaMax(raw) {
  const steps = [0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 1.0];
  for (const s of steps) if (raw <= s + 1e-9) return s;
  return 0.5;
}

function recommendedAnalysis(spec) {
  const active = (spec?.sources || []).filter((s) => s && s.enabled !== false);
  if (!active.length) return { alpha_max: 0.5, n: 32768, nchan: 64 };
  let amax = 0.02;
  let n = 32768;
  let nchan = 64;
  for (const s of active) {
    if (s.type === "impacts") {
      const r = +(s.rate ?? 0.008);
      amax = Math.max(amax, niceAlphaMax(6.25 * r));
      if (r <= 0.004) n = Math.max(n, 65536);
    } else if (s.type === "ofdm") {
      const sp = +(s.spacing ?? (1 / 64));
      const cp = +(s.cp ?? 0.25);
      const rsym = sp / (1 + Math.max(0, cp));
      amax = Math.max(amax, niceAlphaMax(6.4 * rsym));
      nchan = Math.max(nchan, 128);
      if (rsym <= 0.006) n = Math.max(n, 65536);
    } else if (s.type === "dsss") {
      const fc = Math.abs(+(s.carrier ?? 0));
      amax = Math.max(amax, fc > 0.01 ? 0.5 : 0.3);
      if (+(s.power_db ?? 0) <= -8) n = Math.max(n, 65536);
    } else {
      amax = Math.max(amax, 0.5);
    }
  }
  const nChoices = schema?.analysis?.find((a) => a.name === "n")?.choices;
  if (Array.isArray(nChoices) && nChoices.length) {
    const maxAllowed = Math.max(...nChoices);
    if (n > maxAllowed) n = maxAllowed;
  }
  return { alpha_max: amax, n, nchan };
}

function presetStillMatches(preset, spec) {
  if (!preset || !spec || !Array.isArray(spec.sources)) return false;
  const active = spec.sources.filter((s) => s && s.enabled !== false);
  const pSrcs = (preset.spec?.sources || []).filter((s) => s && s.enabled !== false);
  if (!active.length || active.length !== pSrcs.length) return false;
  return active.every((s, i) => {
    const ps = pSrcs[i];
    if (s.type !== ps.type) return false;
    if (s.type === "linear" && (s.constellation || "bpsk") !== (ps.constellation || "bpsk")) return false;
    if (s.type === "am" && Boolean(s.suppressed) !== Boolean(ps.suppressed)) return false;
    return true;
  });
}

function describeCustomScene(spec) {
  const active = (spec?.sources || []).filter((s) => s && s.enabled !== false);
  if (!active.length) {
    return { title: spec?.noise === false ? "Silence" : "White noise", cat: "Null" };
  }
  if (active.length === 1) {
    return { title: sourceTitle(active[0]).title, cat: "Custom" };
  }
  if (active.length === 2) {
    return { title: `${sourceTitle(active[0]).short} + ${sourceTitle(active[1]).short}`, cat: "2 sources" };
  }
  return { title: `${active.length} sources`, cat: "Mixture" };
}

function applySpecMutation(nextSpec, { draft = false, reselect = false, structural = false } = {}) {
  S.spec = nextSpec;
  S.custom = true;
  if (!draft && S.preset && !presetStillMatches(S.preset, nextSpec)) {
    S.preset = null;
  }
  let nextAnalysis = null;
  if (!draft && (structural || !S.preset)) {
    const rec = recommendedAnalysis(nextSpec);
    const upd = {};
    if (!S.lockedAnalysis.has("alpha_max") && S.analysis.alpha_max !== rec.alpha_max) upd.alpha_max = rec.alpha_max;
    if (!S.lockedAnalysis.has("n") && S.analysis.n !== rec.n) upd.n = rec.n;
    if (!S.lockedAnalysis.has("nchan") && S.analysis.nchan !== rec.nchan) upd.nchan = rec.nchan;
    if (Object.keys(upd).length) {
      nextAnalysis = { ...S.analysis, ...upd };
      S.analysis = nextAnalysis;
      composer?.setAnalysisValues(S.analysis);
    }
  }
  const activeCount = (nextSpec?.sources || []).filter((s) => s && s.enabled !== false).length;
  if (!draft && (reselect || structural || activeCount === 0)) {
    S.sel = null;
    S.pendingView = null;
    S.autoSwitchKind = true;
    if (activeCount === 0 && S.view.conj) {
      S.view.conj = false;
      syncSeg('#hero .seg[data-key="conj"]', "0");
      cdp.conj = false;
    }
  }
  updateSceneTrigger();
  configure({
    spec: nextSpec,
    analysis: nextAnalysis,
    draft,
    keep_selection: draft ? true : !(reselect || structural || activeCount === 0),
  });
}
// Snapshot the outgoing page's scrollTop into the current history entry BEFORE hiding it
function saveOutgoingScroll() {
  if (_restoringNav) return;
  const prev = history.state && typeof history.state === "object" ? history.state : captureBrowserState();
  try {
    history.replaceState({ ...prev, scrollTop: readDocScroll(S.page) }, "", location.href);
  } catch { /* ignore */ }
}

function pushNavState(scrollOverride = null) {
  if (_restoringNav) return;
  const nextUrl = buildRouteUrl();
  const nextState = captureBrowserState(scrollOverride);
  try {
    history.pushState(nextState, "", nextUrl);
  } catch { /* ignore */ }
}

function syncNavState() {
  if (_restoringNav) return;
  try {
    history.replaceState(captureBrowserState(), "", buildRouteUrl());
  } catch { /* ignore */ }
}

function jumpDocSection(page, sectionId) {
  saveOutgoingScroll();
  let destTop = 0;
  if (page === "errata" && errataApi) {
    const hit = errataApi.focusTarget(sectionId, { smooth: true });
    if (!hit) return;
    S.docSection = hit.id;
    destTop = hit.top ?? readDocScroll(page);
  } else {
    const target = document.getElementById(sectionId);
    if (!target) return;
    S.docSection = sectionId;
    const sc = activeScrollEl(page);
    destTop = scrollContainerTo(sc, target, { smooth: true });
  }
  syncDocumentTitle();
  pushNavState(destTop);
}

async function boot() {
  const initTheme = applyTheme(loadSavedTheme());
  S.view.theme = initTheme.id;
  S.view.cmap = initTheme.heroCmap;
  updateThemeSwatch(initTheme);
  initPopovers();

  // Wire topbar navigation & static doc views BEFORE fetching schema or WebGL/WebSocket init,
  // so Overview, Errata, and theme switching always work even offline or without WebGL2.
  $("#brand-home").onclick = () => setPage("visualizer");
  $("#back-to-inst").onclick = () => setPage("visualizer");
  $("#theme-cycle").onclick = cycleTheme;
  for (const b of $$("#page-nav button")) b.onclick = () => setPage(b.dataset.page);
  bindScrollFade($("#page-nav"));

  const topbarEl = document.querySelector(".topbar");
  if (topbarEl) {
    const syncTopbarH = () => {
      const h = Math.round(topbarEl.getBoundingClientRect().height);
      if (h > 0) document.documentElement.style.setProperty("--topbar-h", `${h}px`);
    };
    syncTopbarH();
    observeSize(topbarEl, syncTopbarH);
  }

  let launchFromOverview = () => setPage("visualizer");
  initPrimerPage($("#page-overview"), {
    onLaunch: (opts) => launchFromOverview(opts),
    onJumpSection: (id) => jumpDocSection("overview", id),
  });
  const errataPromise = initErrataPage($("#page-errata"), {
    onJumpSection: (id) => jumpDocSection("errata", id),
  }).then((r) => {
    errataApi = r;
    if (S.page === "errata" && S.docSection) {
      requestAnimationFrame(() => {
        const hit = errataApi?.focusTarget(S.docSection, { smooth: false });
        if (hit && hit.id !== S.docSection) {
          S.docSection = hit.id;
          syncDocumentTitle();
          syncNavState();
        }
      });
    }
  });

  // Honour initial path or hash page (e.g. /overview, /errata/DC-1, #errata) immediately before schema resolves
  const initRoute = parseCurrentRoute();
  const initSegs = initRoute.split("?")[0].split("/").filter(Boolean);
  const initPage = normalizePage(initSegs[0]);
  if (initPage && initPage !== "visualizer") {
    S.docSection = initSegs[1] || null;
    applyPageDom(initPage);
  }

  const schemaResp = await fetch("/api/schema");
  if (!schemaResp.ok) throw new Error(`Backend schema unavailable (HTTP ${schemaResp.status})`);
  schema = await schemaResp.json();
  S.userAnalysis = loadSavedEnginePrefs(schema.analysis);
  hero = new Hero($("#hero"), { onSelect: (s) => select(snapSel(s)) });
  chan = new Channelizer($("#wf"), { onPair: (s) => select(snapSel(s, true)), hint: $("#wf-hint"), cancelBtn: $("#wf-cancel") });
  cdp = new CycleProfile($("#cdp"), { onPick: ({ alpha, conj, f }) => select({ alpha, conj, f: f != null ? f : peakF(alpha, conj) }) });
  side = new SidePanel($("#side2"), {
    onPickF: (f) => {
      if (S.sel) select({ alpha: S.sel.alpha, f, conj: S.sel.conj });
    },
  });
  probe = new Probe($("#probe"));
  moments = new Moments($("#moments"));

  if (!hero.hasWebGL) {
    S.view.mode = "map";
    syncSeg('#hero .seg[data-key="mode"]', "map");
    const btn3d = $('#hero .seg[data-key="mode"] button[data-v="3d"]');
    if (btn3d) { btn3d.disabled = true; btn3d.title = "3D surface requires WebGL2 (using 2D Canvas map)"; }
    $("#hero-hud").style.display = "none";
  }

  const api = {
    state: () => S,
    presets: () => schema.presets,
    setPage,
    loadPreset: (p, send_) => {
      if (send_) saveOutgoingScroll();
      _restoringNav = true;
      try {
        applyPageDom("visualizer");
        S.docSection = null;
        loadPreset(p, send_);
        if (send_) writeDocScroll("visualizer", 0);
      } finally {
        _restoringNav = false;
      }
      if (send_) pushNavState(0);
      else syncNavState();
    },
    loadPresetById: (id) => {
      const p = schema.presets.find((x) => x.id === id);
      if (p) api.loadPreset(p, true);
    },
    select: (s) => { setPage("visualizer"); select(s); },
    peakF,
    togglePlay: () => { setPage("visualizer"); togglePlay(); },
    setMode: (m) => {
      setPage("visualizer");
      const eff = hero?.hasWebGL ? m : "map";
      S.view.mode = eff;
      hero.setMode(eff);
      syncSeg('#hero .seg[data-key="mode"]', eff);
      $("#hero-hud").style.display = eff === "3d" ? "" : "none";
      syncNavState();
    },
    setKind: (c) => { setPage("visualizer"); setKind(c); },
    setTab: (t) => {
      setPage("visualizer");
      if (S.view.layout === "time") setLayout("overview");
      if (S.expanded && S.expanded !== "side2") setExpanded(null);
      side.tab = t; S.view.tab = t;
      syncSeg('#side2 .seg[data-key="tab"]', t);
      $('#side2 .seg[data-key="sliceq"]').hidden = t !== "slice";
      syncNavState();
    },
    setSplit: (v) => { setPage("visualizer"); setSplit(v); },
    showSplit: (v) => {
      setPage("visualizer");
      if (S.view.layout === "time") setLayout("overview");
      if (S.expanded && S.expanded !== "hero") setExpanded(null);
      api.setMode("map");
      setSplit(v);
    },
    setLayout: (l) => { setPage("visualizer"); setLayout(l); },
    setColormap,
    setTheme,
    toggleSidebar: () => { setPage("visualizer"); toggleSidebar(); },
    closeDrawer: () => setDrawer(false),
    showTelemetry: () => {
      const btn = $("#stats");
      const anchor = btn && btn.offsetParent !== null ? btn : null;
      showTelemetryPopover(anchor, S.snap?.meta, S.liveMeta);
    },
    setAnalysis: (a) => {
      setPage("visualizer");
      pushHistory();
      const clean = recordUserAnalysis(a);
      if (!Object.keys(clean).length) return;
      const dropSel = clean.alpha_max != null && S.sel && Math.abs(S.sel.alpha) >= clean.alpha_max;
      if (dropSel) S.sel = null;
      configure({ analysis: clean, keep_selection: !dropSel });
      composer.load(S.spec, S.analysis, S.preset);
      syncEngineOverrideUI();
    },
    resetAnalysisDefaults,
    hasCustomEngine: () => countEngineOverrides() > 0,
    sceneTitle: currentSceneTitle,
    analysisChoices: (name) => schema?.analysis?.find((a) => a.name === name)?.choices || null,
    defaultAnalysis: () => Object.fromEntries((schema?.analysis || []).map((a) => [a.name, a.default])),
    closePopover,
    copyText,
    mutateSpec: (fn, { reselect = true, structural = true } = {}) => {
      setPage("visualizer");
      if (S.spec?.recording) { toast("Cannot mutate a recorded capture — load a synthetic scene first.", true); return; }
      pushHistory();
      const next = structuredClone(S.spec);
      fn(next);
      composer.load(next, S.analysis, S.preset);
      applySpecMutation(next, { draft: false, reselect, structural });
    },
    addChannel: (type, overrides = {}) => {
      const entry = schema.signals.channel.find((c) => c.name === type);
      if (!entry) return;
      const op = { type };
      for (const p of entry.params) op[p.name] = p.default;
      Object.assign(op, overrides);
      api.mutateSpec((sp) => { (sp.channel = sp.channel || []).push(op); });
    },
    synthesizeMoments: () => {
      setPage("visualizer");
      if (S.view.layout === "bifreq") setLayout("overview");
      if (S.expanded && S.expanded !== "moments") setExpanded(null);
      moments.synthesize();
    },
    copyPython,
    copyJson,
    toast,
    importSceneJson,
    openOverview: () => setPage("overview"),
    openPrimer: () => setPage("overview"),
    openErrata: () => setPage("errata"),
    openData: () => setPage("data"),
  };

  brief = new AgentBrief($("#brief"), api);
  cmd = new CommandPalette($("#cmd-modal"), api);

  launchFromOverview = ({ preset, conj, tab, layout, play }) => {
    saveOutgoingScroll();
    _restoringNav = true;
    try {
      applyPageDom("visualizer");
      S.docSection = null;
      setLayout(layout || "overview");
      api.setTab(tab || "slice");
      const p = schema.presets.find((x) => x.id === preset);
      if (play && !S.playing) S.wantPlayAfterSnap = true;
      if (p) loadPreset(p, true, conj != null ? !!conj : undefined);
      else if (conj != null) setKind(!!conj);
      writeDocScroll("visualizer", 0);
    } finally {
      _restoringNav = false;
    }
    pushNavState(0);
  };

  void errataPromise;
  dataPage = new DataPage($("#page-data"), api, {
    onJumpSection: (id) => jumpDocSection("data", id),
  });

  composer = new Composer($("#composer"), schema.signals, schema.analysis, {
    onSpec: (spec, opts = {}) => {
      const draft = typeof opts === "boolean" ? opts : Boolean(opts.draft);
      const reselect = typeof opts === "object" && Boolean(opts.reselect);
      const structural = typeof opts === "object" && Boolean(opts.structural);
      if (draft) {
        if (!S.dragBaseline) S.dragBaseline = snapshotState();
      } else {
        pushHistory(S.dragBaseline);
        S.dragBaseline = null;
      }
      applySpecMutation(spec, { draft, reselect, structural });
    },
    onAnalysis: (a) => {
      pushHistory();
      const clean = recordUserAnalysis(a);
      if (Object.keys(clean).length) {
        const dropSel = clean.alpha_max != null && S.sel && Math.abs(S.sel.alpha) >= clean.alpha_max;
        if (dropSel) S.sel = null;
        configure({ analysis: clean, keep_selection: !dropSel });
      }
    },
    onResetAnalysis: resetAnalysisDefaults,
    onOpenData: () => setPage("data"),
    onColormap: setColormap,
    onTheme: setTheme,
    onCopyPython: copyPython,
    onCopyJson: copyJson,
    onUndo: undo,
    onRedo: redo,
    onCollapse: toggleSidebar,
    onToggleSheetSize: toggleDrawerTall,
    onSetSheetTall: (wantTall) => {
      if (!S.drawerOpen) return;
      if (wantTall) {
        S.drawerTall = true;
        $("#body").classList.add("drawer-tall");
      } else if (S.drawerTall) {
        S.drawerTall = false;
        $("#body").classList.remove("drawer-tall");
      } else {
        setDrawer(false);
      }
    },
  });

  const syncSheetVV = () => {
    const vh = window.visualViewport?.height || window.innerHeight;
    document.documentElement.style.setProperty("--sheet-vh", `${Math.round(vh)}px`);
  };
  syncSheetVV();
  window.visualViewport?.addEventListener("resize", syncSheetVV);

  const syncComposerInert = () => {
    const comp = $("#composer");
    if (comp) comp.inert = mqMobile.matches ? !S.drawerOpen : !S.sidebarOpen;
  };
  syncComposerInert();
  mqMobile.addEventListener?.("change", () => {
    if (!mqMobile.matches && S.drawerOpen) setDrawer(false);
    $("#body").classList.toggle("collapsed", !mqMobile.matches && !S.sidebarOpen);
    syncComposerInert();
  });

  wireTools(api);
  if ("scrollRestoration" in history) history.scrollRestoration = "manual";
  const initPreset = defaultPreset();
  loadPreset(initPreset, false);
  applyRoute(parseCurrentRoute(), { initial: true });
  syncNavState();
  // Repaint cached canvases once fonts finish loading so canvas labels never stick in fallback
  document.fonts?.ready.then(() => {
    hero._ver = (hero._ver || 0) + 1;
    chan._wfVer++;
    chan._psdVer++;
    cdp._ver = (cdp._ver || 0) + 1;
    side._lastKey = "";
    probe._lastDraw = "";
  });
  window.addEventListener("popstate", (e) => {
    if (e.state && e.state.page) {
      restoreBrowserState(e.state);
    } else {
      applyRoute(parseCurrentRoute(), { initial: false });
      syncNavState();
    }
  });
  connect();

  let last = performance.now();
  const loop = (now) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (S.page === "visualizer") {
      for (const p of [hero, chan, cdp, side, probe, moments]) {
        try { p.frame(now, dt); } catch (e) { console.error(e); }
      }
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

// ------------------------------------------------------------------------------ connection
let reconnectMs = 1200;
let idlePaused = false;

function waitForReturn() {
  const resume = () => {
    if (document.visibilityState === "hidden") return;
    window.removeEventListener("pointerdown", resume);
    window.removeEventListener("keydown", resume);
    document.removeEventListener("visibilitychange", resume);
    if (idlePaused) { idlePaused = false; connect(); }
  };
  window.addEventListener("pointerdown", resume);
  window.addEventListener("keydown", resume);
  document.addEventListener("visibilitychange", resume);
}

function connect() {
  if (S.connState !== "reconnecting") S.connState = "connecting";
  S.bootError = null;
  updateBootStatus();
  brief?.render(S, { busy: S.busy });
  const ws = (S.ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`));
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    reconnectMs = 1200;
    idlePaused = false;
    S.connState = "open";
    S.bootError = null;
    S.snapVersion = 0;
    configure({ spec: S.spec, analysis: S.analysis, keep_selection: false, prefer_conj: S.view.conj });
    if (S.wantPlayOnConnect) {
      S.wantPlayOnConnect = false;
      if (!S.playing && S.page === "visualizer") togglePlay();
    }
  };
  ws.onmessage = (e) => {
    if (typeof e.data === "string") {
      const m = JSON.parse(e.data);
      if (m.type === "progress") {
        onProgress(m);
      } else if (m.type === "error") {
        setBusy(false, null, { complete: false });
        side.hosLoading = false;
        if (!S.snap) { S.bootError = m.message; updateBootStatus(); }
        brief?.render(S, { busy: false });
        toast(m.message, true);
      } else if (m.type === "idle") {
        setBusy(false, null, { complete: false });
        S.connState = "idle";
        updateBootStatus();
        brief?.render(S, { busy: false });
        toast(m.message);
      }
      return;
    }
    const m = decode(e.data);
    if (m.type === "snapshot") onSnapshot(m.meta, m.arrays);
    else if (m.type === "selection") onSelection(m.meta, m.arrays);
    else if (m.type === "live") onLive(m.meta, m.arrays);
    else if (m.type === "hos") onHos(m.meta);
  };
  ws.onclose = (ev) => {
    S.live = null;
    S.liveMeta = null;
    S.liveRes = null;
    if (S.playing) {
      S.playing = false;
      $("#play").classList.remove("on");
      $("#play .play-lbl").textContent = "Live";
    }
    if (ev.code === 4000) {
      idlePaused = true;
      S.connState = "idle";
      setBusy(false, null, { complete: false });
      updateBootStatus();
      brief?.render(S, { busy: false });
      waitForReturn();
      return;
    }
    S.connState = "reconnecting";
    setBusy(false, null, { complete: false });
    updateBootStatus();
    brief?.render(S, { busy: false });
    const wait = ev.code === 1013 ? 6000 + Math.round(Math.random() * 3000) : reconnectMs;
    if (ev.code !== 1013) {
      toast("Connection lost — reconnecting…", true);
      reconnectMs = Math.min(10000, reconnectMs * 2);
    }
    setTimeout(connect, wait);
  };
}

const send = (op, payload = {}) => S.ws?.readyState === 1 && S.ws.send(JSON.stringify({ op, ...payload }));
const sendDraft = debounce((msg) => msg && send("configure", msg), 70);

let busyPillTimer = null;
let busyTickTimer = null;
let progressFadeTimer = null;
let progressResetTimer = null;
let busyStartedAt = 0;

function formatComputeTag() {
  const est = (S.analysis?.estimator || "fam") === "fast-sc" ? "Fast-SC" : "FAM";
  const n = S.analysis?.n;
  const nStr = n >= 1024 ? `${n / 1024}k` : `${n || ""}`;
  return nStr ? `${est} · ${nStr}` : est;
}

function paintProgress(pct, stageText = null) {
  const clamped = Math.max(0, Math.min(1, Number(pct) || 0));
  S.progress = clamped;
  if (stageText != null) S.progressStage = stageText;
  const pctInt = Math.round(clamped * 100);
  const scale = `scaleX(${clamped.toFixed(4)})`;

  const topRail = $("#topbar-progress");
  const topFill = $("#topbar-progress-fill");
  if (topRail) topRail.setAttribute("aria-valuenow", `${pctInt}`);
  if (topFill) topFill.style.transform = scale;

  const heroFill = $("#hero-progress-fill");
  if (heroFill) heroFill.style.transform = scale;

  const bootFill = $("#boot-bar-fill");
  if (bootFill) bootFill.style.transform = scale;

  const busyFill = $("#busy-fill");
  if (busyFill) busyFill.style.transform = scale;

  const briefEl = $("#brief");
  if (briefEl) {
    briefEl.style.setProperty("--progress", clamped.toFixed(4));
    const statusLbl = briefEl.querySelector(".status-pill.busy .status-lbl");
    if (statusLbl && S.busy && pctInt > 5 && pctInt < 100) {
      statusLbl.textContent = `Computing · ${pctInt}%`;
    }
  }

  const busyLbl = $("#busy-lbl");
  const busyPct = $("#busy-pct");
  const stage = S.progressStage || `Computing · ${S.busyLabel || formatComputeTag()}`;
  const elapsed = busyStartedAt ? (performance.now() - busyStartedAt) / 1000 : 0;
  if (busyLbl) {
    const suffix = elapsed >= 1.2 && clamped < 1 ? ` · ${elapsed.toFixed(1)}s` : "";
    busyLbl.textContent = `${stage}${suffix}`;
  }
  if (busyPct) busyPct.textContent = `${pctInt}%`;
  if (!S.snap && S.busy) {
    updateBootStatus(`${stage} · ${pctInt}%`);
  }
}

function onProgress(m) {
  if (!S.busy) return;
  if (m.req_id != null && S.latestFullReqId && m.req_id !== S.latestFullReqId) return;
  const next = Math.max(S.progress, Math.min(0.96, Number(m.pct) || 0));
  S.progressTarget = Math.min(0.96, next + 0.09);
  $("#hero-boot")?.classList.remove("is-indeterminate");
  paintProgress(next, m.stage || S.progressStage);
}

function updateBootStatus(detail = null) {
  const bootEl = $("#hero-boot");
  const titleEl = $("#boot-title");
  const subEl = $("#boot-sub");
  if (titleEl && S.spec) titleEl.textContent = currentSceneTitle();
  const isErr = Boolean(S.bootError);
  const isIdle = S.connState === "idle";
  const isIndet = !isErr && !isIdle && (S.connState !== "open" || S.progress <= 0.06);
  bootEl?.classList.toggle("is-error", isErr || isIdle);
  bootEl?.classList.toggle("is-indeterminate", isIndet);
  if (!subEl) return;
  if (isErr) {
    subEl.textContent = S.bootError;
  } else if (S.connState === "reconnecting") {
    subEl.textContent = "Reconnecting to compute backend…";
  } else if (isIdle) {
    subEl.textContent = "Session paused · click or tap anywhere to resume";
  } else if (S.connState === "connecting") {
    subEl.textContent = "Connecting to backend…";
  } else if (detail) {
    subEl.textContent = detail;
  } else {
    subEl.textContent = `Computing spectral coherence · ${formatComputeTag()}…`;
  }
}

function setBusy(on, label = null, { immediate = false, complete = true } = {}) {
  S.busy = on;
  clearTimeout(busyPillTimer);
  clearInterval(busyTickTimer);
  clearTimeout(progressFadeTimer);
  clearTimeout(progressResetTimer);

  const b = $("#busy");
  const stage = $("#stage");
  const statsBtn = $("#stats");
  const topRail = $("#topbar-progress");
  const heroRail = $("#hero-progress");

  if (!on) {
    S.busyLabel = "";
    S.progressTarget = 0;
    statsBtn?.classList.remove("is-busy");
    if (complete && S.progress > 0) {
      topRail?.classList.add("done");
      heroRail?.classList.add("done");
      paintProgress(1, S.progressStage || "Done");
      progressFadeTimer = setTimeout(() => {
        b?.classList.remove("on");
        stage?.classList.remove("is-computing");
        topRail?.classList.remove("on");
        heroRail?.classList.remove("on");
        progressResetTimer = setTimeout(() => {
          if (S.busy) return;
          topRail?.classList.remove("done");
          heroRail?.classList.remove("done");
          paintProgress(0, "");
        }, 230);
      }, 160);
    } else {
      b?.classList.remove("on");
      stage?.classList.remove("is-computing");
      topRail?.classList.remove("on", "done");
      heroRail?.classList.remove("on", "done");
      paintProgress(0, "");
    }
    return;
  }

  const tag = label || formatComputeTag();
  S.busyLabel = tag;
  busyStartedAt = performance.now();
  S.progress = 0.06;
  S.progressTarget = 0.18;
  S.progressStage = `Computing · ${tag}`;

  topRail?.classList.remove("done");
  heroRail?.classList.remove("done");
  topRail?.classList.add("on");
  statsBtn?.classList.add("is-busy");
  paintProgress(S.progress, S.progressStage);

  // Smooth trickle within each server stage so heavy FFTs never appear frozen
  busyTickTimer = setInterval(() => {
    if (!S.busy) { clearInterval(busyTickTimer); return; }
    const cap = Math.min(0.95, Math.max(S.progressTarget, S.progress));
    const step = (cap - S.progress) * 0.14;
    paintProgress(step > 0.0015 ? S.progress + step : S.progress);
  }, 120);

  // Cold boot uses the dedicated Hero boot veil + topbar rail (no competing corner pill)
  if (!S.snap) {
    updateBootStatus(`Computing spectral coherence · ${tag}…`);
    brief?.render(S, { busy: true });
    return;
  }

  stage?.classList.add("is-computing");
  heroRail?.classList.add("on");
  brief?.render(S, { busy: true });

  busyPillTimer = setTimeout(() => {
    if (!S.busy || !S.snap) return;
    paintProgress(S.progress);
    b?.classList.add("on");
  }, immediate ? 160 : 220);
}

function configure({ spec, analysis, draft = false, keep_selection = true, prefer_conj = undefined }) {
  if (spec) S.spec = spec;
  if (analysis) S.analysis = { ...S.analysis, ...analysis };
  if (!draft) {
    side.hos = null;
    side.hosLoading = true;
    S.blind = null;
    S.bootError = null;
  }
  const msg = { spec: S.spec, analysis: S.analysis, draft, keep_selection };
  if (prefer_conj !== undefined && prefer_conj !== null) msg.prefer_conj = Boolean(prefer_conj);
  const wsOpen = S.ws?.readyState === 1;
  if (!draft) {
    S.latestFullReqId += 1;
    msg.req_id = S.latestFullReqId;
    msg.progress = true;
    if (wsOpen) setBusy(true, formatComputeTag(), { immediate: !keep_selection });
    else updateBootStatus();
  }
  if (draft) sendDraft(msg);
  else { sendDraft(null); send("configure", msg); }
  if (!draft) syncNavState();
}

function select(sel) {
  if (!sel || !isFinite(sel.alpha) || !isFinite(sel.f)) return;
  S.sel = sel;
  if (sel.conj !== S.view.conj) setKind(sel.conj);
  if (S.playing) probe.resetLive();
  hero.setSelection(sel); cdp.sel = sel; chan.sel = sel;
  brief?.render(S, { busy: S.busy });
  send("select", sel);
  syncNavState();
}

function snapSel(s, loose = false) {
  if (!S.snap) return s;
  const m = S.snap.meta, key = s.conj ? "c" : "nc";
  const cands = [...(m[`${key}_detections`] || []), ...(m[`${key}_theory`] || [])];
  const rowH = (s.conj ? 2 : 1) * m.alpha_max / m.rows;
  const tol = loose ? Math.max(1.5 / 256, 2 * rowH) : 2 * rowH;
  let best = null;
  for (const c of cands) if (Math.abs(c.alpha - s.alpha) < tol && (!best || Math.abs(c.alpha - s.alpha) < Math.abs(best.alpha - s.alpha))) best = c;
  if (!best) return s;
  return { ...s, alpha: best.alpha };
}

function peakF(alpha, conj) {
  const arrObj = S.snap?.arrays?.[conj ? "c_C" : "nc_C"];
  const amax = S.snap?.meta?.alpha_max;
  if (arrObj && amax > 0) {
    const [rows, cols] = arrObj.shape;
    const lo = conj ? -amax : 0, hi = amax;
    const r = Math.max(0, Math.min(rows - 1, Math.floor(((alpha - lo) / (hi - lo)) * rows)));
    let bi = 0, bv = -1;
    for (let c = 0; c < cols; c++) {
      const val = arrObj.data[r * cols + c];
      if (val > bv) { bv = val; bi = c; }
    }
    return -0.5 + (bi + 0.5) / cols;
  }
  const v = hero.view;
  if (!v || v.conj !== conj) return 0;
  const r = Math.max(0, Math.min(v.rows - 1, Math.floor(((alpha - v.lo) / (v.hi - v.lo)) * v.rows)));
  let bi = 0, bv = -1;
  for (let c = 0; c < v.cols; c++) if (v.est[r * v.cols + c] > bv) { bv = v.est[r * v.cols + c]; bi = c; }
  return -0.5 + (bi + 0.5) / v.cols;
}

// ------------------------------------------------------------------------------ history (Undo/Redo)
function snapshotState() {
  return {
    spec: structuredClone(S.spec),
    analysis: { ...S.analysis },
    userAnalysis: { ...S.userAnalysis },
    presetId: S.preset?.id || null,
    originPresetId: S.originPreset?.id || null,
    lockedAnalysis: [...S.lockedAnalysis],
    custom: S.custom,
  };
}

function pushHistory(entry = null) {
  if (!S.spec || S.spec.recording) return;
  S.history.push(entry || snapshotState());
  if (S.history.length > 30) S.history.shift();
  S.future = [];
  syncHistoryButtons();
}

function restoreState(st) {
  S.dragBaseline = null;
  S.preset = st.presetId ? schema.presets.find((p) => p.id === st.presetId) || null : null;
  S.originPreset = st.originPresetId ? schema.presets.find((p) => p.id === st.originPresetId) || null : S.preset;
  S.userAnalysis = st.userAnalysis ? sanitizeAnalysisPatch(st.userAnalysis) : {};
  saveEnginePrefs();
  S.lockedAnalysis = new Set(st.lockedAnalysis || []);
  S.custom = st.custom;
  S.spec = structuredClone(st.spec);
  S.analysis = { ...st.analysis };
  S.sel = null;
  S.autoSwitchKind = true;
  composer.load(S.spec, S.analysis, S.preset);
  syncEngineOverrideUI();
  updateSceneTrigger();
  configure({ spec: S.spec, analysis: S.analysis, keep_selection: false });
  syncHistoryButtons();
}

function undo() {
  if (!S.history.length) return;
  S.future.push(snapshotState());
  restoreState(S.history.pop());
}

function redo() {
  if (!S.future.length) return;
  S.history.push(snapshotState());
  restoreState(S.future.pop());
}

function syncHistoryButtons() {
  composer?.setHistoryState(S.history.length > 0, S.future.length > 0);
}

// ------------------------------------------------------------------------------ messages
function updateDetectionsViews(meta, A) {
  cdp.set({
    nc: A.nc_cdp.data, c: A.c_cdp.data, amax: meta.alpha_max, n: meta.n,
    multi: new Set(meta.components.map((c) => c.tag)).size > 1,
    tN: meta.nc_theory || [], tC: meta.c_theory || [], dN: meta.nc_detections, dC: meta.c_detections,
    thN: meta.nc_threshold, thC: meta.c_threshold,
  });
  cdp.conj = S.view.conj;
  const multi = new Set(meta.components.map((c) => c.tag)).size > 1;
  const labels = (dets, conj) => Object.fromEntries(dets.filter((d) => d.label).map((d) => [Math.round((conj ? d.alpha : Math.abs(d.alpha)) * 1e9), multi ? d.label : d.label.replace(/^[^·]*·/, "")]));
  for (const [conj, key] of [[false, "nc"], [true, "c"]]) {
    const mm = meta.moments[key];
    moments.set(conj, A[`${key}_caf`] ? { alphas: mm.alphas, taus: mm.taus, period: mm.period, R: A[`${key}_caf`].data } : null, labels(meta[`${key}_detections`], conj));
  }
  const kind = S.view.conj ? "c" : "nc";
  hero.setFeatures(meta[`${kind}_theory`] || [], meta[`${kind}_detections`] || []);
}

function onSnapshot(meta, A) {
  const prevVer = S.snapVersion;
  const isNewVersion = (meta.version ?? 0) !== prevVer;
  if (meta.draft === false || !S.snap || (meta.version ?? 0) >= S.snapVersion) {
    S.snap = { meta, arrays: A };
    S.snapVersion = meta.version ?? S.snapVersion;
  }
  S.bootError = null;
  $("#stage")?.classList.remove("is-booting");
  const isLatestFull = !meta.draft && (meta.req_id == null || meta.req_id >= S.latestFullReqId);
  if (isLatestFull) setBusy(false);
  if (!S.playing || isNewVersion) {
    S.live = null;
    S.liveMeta = null;
    S.liveRes = null;
  }
  updateHero(false);
  if (!S.playing || isNewVersion) chan.setImage(A.wf.data, A.wf.shape[0], A.wf.shape[1]);
  chan.setPSD(A.psd_f.data, A.psd.data, A.psd_theory?.data);
  const lines = meta.lines_theory?.length ? meta.lines_theory : meta.lines;
  const amp = (l) => Math.hypot(l.re, l.im), top = Math.max(0, ...lines.map(amp));
  chan.lines = lines.filter((l) => amp(l) > 0.2 * top).sort((a, b) => amp(b) - amp(a)).slice(0, 24);
  updateDetectionsViews(meta, A);
  moments.lines = meta.lines;
  $("#wipe-wrap").classList.toggle("off", !meta.exact);
  if (!meta.exact && hero.split < 0.999) setSplit(1);
  if (meta.theory_note && meta.theory_note !== S.theoryNote) toast(`No theory drawn: ${meta.theory_note}`);
  S.theoryNote = meta.theory_note;
  stats(meta);
  if (!meta.draft) {
    brief.render(S, { busy: false });
    dataPage?.syncActive();
  }
  if (!S.sel) {
    const pv = S.pendingView;
    S.pendingView = null;
    if (pv?.selection) {
      const ms = meta.selection;
      const same = ms && ms.conj === pv.selection.conj && Math.abs(ms.alpha - pv.selection.alpha) < 1e-6 && Math.abs(ms.f - pv.selection.f) < 1e-6;
      if (!same) select(pv.selection);
    }
  }
  if (!meta.draft && S.wantPlayAfterSnap) {
    S.wantPlayAfterSnap = false;
    if (!S.playing && S.page === "visualizer") togglePlay();
  }
}

function onSelection(meta, A) {
  S.sel = { f: meta.f, alpha: meta.alpha, conj: meta.conj };
  if (S.autoSwitchKind) {
    S.autoSwitchKind = false;
    if (meta.conj !== S.view.conj) setKind(meta.conj);
  }
  hero.setSelection(S.sel); cdp.sel = S.sel; chan.sel = S.sel;
  side.slice = {
    f: A.slice_f.data, C: A.slice_C.data, S: A.slice_S.data, E: A.slice_E?.data,
    Ct: A.slice_C_theory?.data, St: A.slice_S_theory?.data,
    sel: S.sel, conj: meta.conj, label: meta.theory_label,
  };
  let coh = null;
  if (A.slice_C_theory) {
    const f = A.slice_f.data, i = Math.max(0, Math.min(f.length - 1, Math.round((meta.f - f[0]) / (f[1] - f[0]))));
    coh = cmags(A.slice_C_theory.data)[i];
  }
  probe.set({ ...meta, coherence: coh }, A.probe_z.data, A.probe_mean.data);
  if (!S.snap?.meta?.draft) brief.render(S, { busy: S.busy });
}

function onHos(m) {
  if (S.snap && m.version !== S.snap.meta.version) return;
  side.hosLoading = false;
  side.hos = m.hos;
  S.blind = m.blind;
  explainBlind(m);
  brief.render(S, { busy: S.busy });
}

function onLive(meta, A) {
  if (!S.playing) return;
  if (S.snap && meta.version != null && meta.version !== S.snap.meta.version) return;
  S.live = A;
  S.liveMeta = meta;
  if (meta.resolution) S.liveRes = meta.resolution;
  updateHero(true);
  chan.pushRows(A.wf_rows.data, A.wf_rows.shape[0]);
  const n = A.psd.data.length, f = new Float32Array(n);
  for (let i = 0; i < n; i++) f[i] = (i - n / 2) / n;
  const thFull = S.snap?.arrays?.psd_theory?.data;
  const thLive = thFull && thFull.length % n === 0
    ? Float32Array.from({ length: n }, (_, i) => thFull[i * (thFull.length / n)])
    : null;
  chan.setPSD(f, A.psd.data, thLive);
  if (A.nc_cdp && cdp.data) cdp.set({ ...cdp.data, nc: A.nc_cdp.data, c: A.c_cdp.data,
    thN: meta.nc_threshold ?? cdp.data.thN, thC: meta.c_threshold ?? cdp.data.thC });
  if (A.probe_z) probe.push(A.probe_z.data, A.probe_mean.data, A.probe_count.data[0]);
  if (A.nc_caf) moments.liveR(A.nc_caf.data, false);
  if (A.c_caf) moments.liveR(A.c_caf.data, true);
  stats(S.snap?.meta, meta);
}

function explainBlind(m) {
  if (!S.snap || S.snap.meta.exact || !m.blind || m.version !== S.snap.meta.version) return;
  let changed = false;
  for (const [key, conj] of [["nc", false], ["c", true]]) {
    for (const d of S.snap.meta[`${key}_detections`] || []) {
      const l = m.blind.labels.find((b) => b.conj === conj && Math.abs(b.alpha - d.alpha) < 1e-9);
      if (l && !d.label) { d.label = l.label; changed = true; }
    }
  }
  if (changed) updateDetectionsViews(S.snap.meta, S.snap.arrays);
}

function importSceneJson(spec, analysis) {
  if (!spec || typeof spec !== "object" || !Array.isArray(spec.sources)) {
    toast('Scene JSON must include a "sources" array', true);
    return false;
  }
  const validSources = new Set((schema?.signals?.sources || []).map((s) => s.name));
  const validChannels = new Set((schema?.signals?.channel || []).map((c) => c.name));
  for (const s of spec.sources) {
    if (!s || typeof s !== "object" || !validSources.has(s.type)) {
      toast(`Unknown source type in JSON: ${s?.type ?? "(missing)"}`, true);
      return false;
    }
  }
  if (spec.channel != null) {
    if (!Array.isArray(spec.channel)) {
      toast('Scene JSON "channel" field must be an array', true);
      return false;
    }
    for (const c of spec.channel) {
      if (!c || typeof c !== "object" || !validChannels.has(c.type)) {
        toast(`Unknown channel type in JSON: ${c?.type ?? "(missing)"}`, true);
        return false;
      }
    }
  }
  saveOutgoingScroll();
  _restoringNav = true;
  try {
    applyPageDom("visualizer");
    S.docSection = null;
    S.dragBaseline = null;
    pushHistory();
    S.preset = null;
    S.custom = true;
    S.sel = null;
    S.pendingView = null;
    S.spec = structuredClone(spec);
    const cleanAn = sanitizeAnalysisPatch(analysis);
    if (Object.keys(cleanAn).length) {
      S.analysis = { ...S.analysis, ...cleanAn };
      for (const k of Object.keys(cleanAn)) S.lockedAnalysis.add(k);
    }
    composer.load(S.spec, S.analysis, null);
    syncEngineOverrideUI();
    updateSceneTrigger("Imported scene", "JSON");
    configure({ spec: S.spec, analysis: S.analysis, keep_selection: false });
    writeDocScroll("visualizer", 0);
  } finally {
    _restoringNav = false;
  }
  pushNavState(0);
  dataPage?.syncActive();
  return true;
}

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
    if (!v.conj) { est.fill(0, 0, cols); if (thv) thv.fill(0, 0, th.shape[1]); }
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

// ------------------------------------------------------------------------------ UI chrome & actions
function syncSeg(sel, val) {
  $$(sel + " button").forEach((b) => b.classList.toggle("on", b.dataset.v === val));
}

function setKind(conj) {
  S.view.conj = conj;
  syncSeg('#hero .seg[data-key="conj"]', conj ? "1" : "0");
  cdp.conj = conj;
  updateHero(false);
  syncNavState();
}

function setSplit(v) {
  const val = Math.max(0, Math.min(1, +v));
  hero.split = val;
  hero._syncTouchAction?.();
  const wipe = $("#wipe");
  wipe.value = val;
  wipe.style.setProperty("--p", `${val * 100}%`);
  for (const b of $$(".wipe-snap")) {
    const t = +b.dataset.split;
    b.classList.toggle("on", Math.abs(val - t) < 0.04);
  }
}

function setLayout(layout) {
  setExpanded(null);
  S.view.layout = layout;
  $("#app").dataset.layout = layout;
  syncSeg('.workspace-seg', layout);
  syncNavState();
}

const SVG_EXPAND = '<path d="M9.5 2.5h4v4M6.5 13.5h-4v-4M13.5 2.5 9.2 6.8M2.5 13.5 6.8 9.2"/>';
const SVG_RESTORE = '<path d="M13.5 6.5h-4v-4M2.5 9.5h4v4M9.5 6.5 13.5 2.5M6.5 9.5 2.5 13.5"/>';

function setExpanded(panelId) {
  const prev = S.expanded;
  const next = panelId === S.expanded ? null : panelId;
  if (mqMobile.matches && !prev && next) S._preExpandScrollY = window.scrollY;
  S.expanded = next;
  const stage = $("#stage");
  stage.classList.toggle("has-expanded", !!S.expanded);
  $$(".panel").forEach((p) => {
    const isExp = p.id === S.expanded;
    p.classList.toggle("expanded", isExp);
    const btn = p.querySelector(".expand-btn");
    if (btn) {
      btn.setAttribute("aria-pressed", isExp ? "true" : "false");
      btn.title = isExp ? "Restore layout (Esc)" : "Expand panel";
      const svg = btn.querySelector("svg");
      if (svg) svg.innerHTML = isExp ? SVG_RESTORE : SVG_EXPAND;
    }
  });
  if (mqMobile.matches) {
    if (next) {
      requestAnimationFrame(() => scrollContainerTo(null, document.getElementById(next), { smooth: false, offset: 8 }));
    } else if (prev) {
      requestAnimationFrame(() => window.scrollTo(0, S._preExpandScrollY || 0));
    }
  }
}

function applyPageDom(rawPage) {
  const page = normalizePage(rawPage) || "visualizer";
  closePopover();
  closeFloatMenus();
  if (page !== "visualizer") {
    if (S.drawerOpen) setDrawer(false);
    if (S.playing) togglePlay();
  }
  S.page = page;
  $("#app").dataset.page = page;
  $("#body").hidden = page !== "visualizer";
  $("#page-overview").hidden = page !== "overview";
  $("#page-errata").hidden = page !== "errata";
  $("#page-data").hidden = page !== "data";
  for (const b of $$("#page-nav button")) {
    const on = b.dataset.page === page;
    b.classList.toggle("on", on);
    b.setAttribute("aria-selected", on ? "true" : "false");
  }
  if (page === "data") dataPage?.refresh();
  syncDocumentTitle();
}

function setPage(rawPage, push = true) {
  const page = normalizePage(rawPage);
  if (!page || page === S.page) return;
  if (push && !_restoringNav) saveOutgoingScroll();
  S.docSection = null;
  if (page === "errata") errataApi?.focusTarget(null, { scroll: false });
  applyPageDom(page);
  if (push && !_restoringNav) writeDocScroll(page, 0);
  if (push && !_restoringNav) pushNavState(0);
}

function applyViewControls(v) {
  if (!v) return;
  if (v.layout && v.layout !== S.view.layout) setLayout(v.layout);
  if (v.mode) {
    const effMode = hero?.hasWebGL ? v.mode : "map";
    if (effMode !== S.view.mode) {
      S.view.mode = effMode;
      hero.setMode(effMode);
      syncSeg('#hero .seg[data-key="mode"]', effMode);
      $("#hero-hud").style.display = effMode === "3d" ? "" : "none";
    }
  }
  if (v.quantity && v.quantity !== S.view.quantity) {
    S.view.quantity = v.quantity;
    syncSeg('#hero .seg[data-key="quantity"]', v.quantity);
    $("#hero-title").textContent = v.quantity === "C" ? "Spectral coherence" : "Spectral correlation";
  }
  if (v.tab && v.tab !== S.view.tab) {
    side.tab = v.tab;
    S.view.tab = v.tab;
    syncSeg('#side2 .seg[data-key="tab"]', v.tab);
    $('#side2 .seg[data-key="sliceq"]').hidden = v.tab !== "slice";
  }
  if (v.conj != null && v.conj !== S.view.conj) {
    S.view.conj = v.conj;
    syncSeg('#hero .seg[data-key="conj"]', v.conj ? "1" : "0");
    cdp.conj = v.conj;
  }
}

function restoreBrowserState(st) {
  _restoringNav = true;
  try {
    S.docSection = st.docSection || null;
    applyViewControls(st.view);
    if (st.spec && st.analysis) {
      const specChanged = JSON.stringify(st.spec) !== JSON.stringify(S.spec) ||
        JSON.stringify(st.analysis) !== JSON.stringify(S.analysis);
      if (specChanged) {
        S.preset = schema.presets.find((p) => p.id === st.presetId) || null;
        S.originPreset = schema.presets.find((p) => p.id === st.originPresetId) || S.preset;
        S.custom = Boolean(st.custom);
        S.spec = structuredClone(st.spec);
        S.analysis = { ...st.analysis };
        S.lockedAnalysis = new Set([...(st.lockedAnalysis || []), ...Object.keys(S.userAnalysis)]);
        S.sel = null;
        S.blind = null;
        side.hos = null;
        side.hosLoading = true;
        S.pendingView = { conj: st.view?.conj ?? null, selection: st.sel || null };
        composer.load(S.spec, S.analysis, S.preset);
        syncEngineOverrideUI();
        updateSceneTrigger();
        configure({ spec: S.spec, analysis: S.analysis, keep_selection: false, prefer_conj: st.view?.conj ?? undefined });
      } else {
        updateHero(false);
        if (st.sel && (!S.sel || st.sel.alpha !== S.sel.alpha || st.sel.f !== S.sel.f || st.sel.conj !== S.sel.conj)) {
          select(st.sel);
        }
      }
    }
    const targetPage = normalizePage(st.page) || "visualizer";
    applyPageDom(targetPage);
    if (targetPage === "errata") errataApi?.focusTarget(S.docSection, { scroll: false });
    requestAnimationFrame(() => writeDocScroll(targetPage, st.scrollTop ?? 0));
  } finally {
    _restoringNav = false;
  }
}

function applyRoute(rawRoute, { initial = false } = {}) {
  const clean = String(rawRoute || "").replace(/^#/, "").replace(/^\/+/, "");
  if (!clean) {
    if (initial) return;
    _restoringNav = true;
    try {
      const def = defaultPreset();
      if (def) loadPreset(def, true);
      applyViewControls({
        layout: "overview",
        tab: "slice",
        mode: "3d",
        quantity: def?.view?.quantity || "C",
      });
      S.docSection = null;
      applyPageDom("visualizer");
    } finally {
      _restoringNav = false;
    }
    return;
  }
  const [pathPart, queryPart = ""] = clean.split("?");
  const segs = pathPart.split("/").filter(Boolean);
  const page = normalizePage(segs[0] || "visualizer");
  if (!page) return;

  _restoringNav = true;
  try {
    if (page === "visualizer") {
      const presetId = segs[1]?.toLowerCase();
      const params = new URLSearchParams(queryPart);
      const conjParam = params.has("conj") ? params.get("conj") === "1" : undefined;
      const p = presetId && presetId !== "custom"
        ? (schema.presets.find((x) => x.id === presetId) || defaultPreset())
        : (!presetId && !initial ? defaultPreset() : null);
      if (p) {
        loadPreset(p, !initial, conjParam);
      } else if (conjParam !== undefined) {
        setKind(conjParam);
      }
      applyViewControls({
        layout: ["overview", "bifreq", "time"].includes(params.get("layout")) ? params.get("layout") : "overview",
        tab: ["slice", "hos"].includes(params.get("tab")) ? params.get("tab") : "slice",
        mode: ["3d", "map"].includes(params.get("mode")) ? params.get("mode") : "3d",
        quantity: ["C", "S"].includes(params.get("q")) ? params.get("q") : (p?.view?.quantity || "C"),
        conj: conjParam,
      });
      S.docSection = null;
      applyPageDom("visualizer");
      if (!initial) writeDocScroll("visualizer", 0);
    } else {
      S.docSection = segs[1] || null;
      applyPageDom(page);
      if (page === "errata") {
        requestAnimationFrame(() => {
          const hit = errataApi?.focusTarget(S.docSection, { smooth: false });
          if (hit && hit.id !== S.docSection) {
            S.docSection = hit.id;
            syncDocumentTitle();
            syncNavState();
          } else if (!S.docSection && !initial) {
            writeDocScroll(page, 0);
          }
        });
      } else if (S.docSection) {
        requestAnimationFrame(() => scrollContainerTo(activeScrollEl(page), document.getElementById(S.docSection), { smooth: false }));
      } else if (!initial) {
        writeDocScroll(page, 0);
      }
    }
  } finally {
    _restoringNav = false;
  }
}

function setDrawer(open) {
  const wasOpen = S.drawerOpen;
  S.drawerOpen = Boolean(open);
  const comp = $("#composer");
  const hadFocus = Boolean(comp && comp.contains(document.activeElement));
  if (!S.drawerOpen) {
    S.drawerTall = false;
    $("#body").classList.remove("drawer-tall");
    closeFloatMenus();
  }
  $("#body").classList.toggle("drawer-open", S.drawerOpen);
  if (comp) comp.inert = mqMobile.matches ? !S.drawerOpen : !S.sidebarOpen;
  const bd = $("#drawer-backdrop");
  if (bd) bd.hidden = !S.drawerOpen;
  const btn = $("#controls-toggle");
  if (btn) {
    btn.classList.toggle("on", S.drawerOpen);
    btn.setAttribute("aria-expanded", S.drawerOpen ? "true" : "false");
  }
  if (!wasOpen && S.drawerOpen) {
    requestAnimationFrame(() => { try { comp?.focus({ preventScroll: true }); } catch { /* ignore */ } });
  } else if (wasOpen && !S.drawerOpen && hadFocus) {
    const dest = mqMobile.matches ? btn : (S.sidebarOpen ? $("#sidebar-toggle") : $("#sidebar-expand"));
    try { dest?.focus({ preventScroll: true }); } catch { /* ignore */ }
  }
}

function toggleDrawerTall() {
  if (!S.drawerOpen) return;
  S.drawerTall = !S.drawerTall;
  $("#body").classList.toggle("drawer-tall", S.drawerTall);
}

function toggleSidebar() {
  if (mqMobile.matches) {
    setDrawer(!S.drawerOpen);
    return;
  }
  const comp = $("#composer");
  const focusInComp = Boolean(comp && comp.contains(document.activeElement));
  const focusOnExpand = document.activeElement === $("#sidebar-expand");
  S.sidebarOpen = !S.sidebarOpen;
  $("#body").classList.toggle("collapsed", !S.sidebarOpen);
  if (comp) comp.inert = !S.sidebarOpen;
  $("#sidebar-toggle")?.classList.toggle("on", !S.sidebarOpen);
  if (!S.sidebarOpen && focusInComp) {
    try { $("#sidebar-expand")?.focus({ preventScroll: true }); } catch { /* ignore */ }
  } else if (S.sidebarOpen && focusOnExpand) {
    try { $("#sidebar-toggle")?.focus({ preventScroll: true }); } catch { /* ignore */ }
  }
}

function setColormap(cm, silent = false) {
  S.view.cmap = cm;
  hero?.setColormap(cm);
  composer?.setColormap(cm);
  if (!silent) toast(`Colormap: ${cm}`);
}

function updateThemeSwatch(th) {
  const sw = $("#theme-swatch");
  if (sw) sw.style.background = `linear-gradient(135deg, ${th.nc} 0%, ${th.conj} 100%)`;
  const lbl = $("#theme-label");
  if (lbl) lbl.textContent = th.label;
  const btn = $("#theme-cycle");
  if (btn) btn.title = `Theme: ${th.label} · ${th.tagline} (click to switch)`;
}

function setTheme(id) {
  const th = applyTheme(id);
  S.view.theme = th.id;
  updateThemeSwatch(th);
  setColormap(th.heroCmap, true);
  updateSceneTrigger();
  toast(`Theme: ${th.label}`);
}

function cycleTheme() {
  const idx = THEME_LIST.findIndex((t) => t.id === S.view.theme);
  setTheme(THEME_LIST[(idx + 1) % THEME_LIST.length].id);
}

function stepDetection(dir) {
  const m = S.snap?.meta;
  if (!m) return;
  const all = [
    ...(m.nc_detections || []).map((d) => ({ ...d, conj: false })),
    ...(m.c_detections || []).map((d) => ({ ...d, conj: true })),
  ].sort((a, b) => b.strength - a.strength);
  if (!all.length) return;
  const cur = S.sel ? all.findIndex((d) => d.conj === S.sel.conj && Math.abs(d.alpha - S.sel.alpha) < 1e-3) : -1;
  const nxt = all[(cur + dir + all.length) % all.length];
  select({ alpha: nxt.alpha, f: nxt.f ?? peakF(nxt.alpha, nxt.conj), conj: nxt.conj });
}

function copyText(text, label) {
  navigator.clipboard?.writeText(text).then(() => toast(`Copied ${label} to clipboard`)).catch(() => toast(`Unable to access clipboard`, true));
}
function copyPython() { copyText(toPythonSnippet(S.spec, S.analysis), "Python snippet"); }
function copyJson() { copyText(JSON.stringify({ spec: S.spec, analysis: S.analysis }, null, 2), "scene JSON"); }

function updateSceneTrigger(titleOverride = null, catOverride = null, dotColor = null) {
  let name = titleOverride;
  let cat = catOverride;
  if (!name) {
    if (S.preset) {
      name = S.preset.title;
      cat = cat || (S.custom ? "Modified" : (S.preset.category || "Scene"));
    } else {
      const desc = describeCustomScene(S.spec);
      name = desc.title;
      cat = cat || desc.cat;
    }
  } else if (!cat) {
    cat = S.custom ? "Modified" : (S.preset?.category || "Custom");
  }
  $("#scene-name").textContent = name;
  const catEl = $("#scene-cat");
  const showCat = Boolean(catOverride || S.custom);
  catEl.textContent = showCat ? (cat === "Modified" ? "Edited" : cat) : "";
  catEl.hidden = !showCat;
  const trig = $("#cmd-trigger");
  if (trig) trig.title = `${name}${cat ? ` · ${cat}` : ""} — switch scene or run commands (⌘K)`;
  const dot = $("#scene-dot");
  const c = dotColor || (S.custom ? T.theory : T.nc);
  dot.style.background = c;
  dot.style.boxShadow = `0 0 8px ${c}`;
  const resetBtn = $("#reset-scene");
  const resetTarget = S.preset || S.originPreset;
  if (resetBtn) {
    resetBtn.hidden = !(S.custom && resetTarget && !S.spec?.recording);
    if (resetTarget) resetBtn.title = `Reset to ${resetTarget.title} preset`;
  }
}

function wireTools(api) {
  for (const seg of $$(".seg[data-key]")) {
    seg.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      const key = seg.dataset.key, v = b.dataset.v;
      seg.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      if (key === "mode") api.setMode(v);
      else if (key === "quantity") { S.view.quantity = v; $("#hero-title").textContent = v === "C" ? "Spectral coherence" : "Spectral correlation"; updateHero(false); syncNavState(); }
      else if (key === "conj") setKind(v === "1");
      else if (key === "tab") api.setTab(v);
      else if (key === "sliceq") { S.view.sliceq = v; side.q = v; }
      else if (key === "mkind") { S.view.mkind = v === "1"; moments.setKind(v === "1"); }
      else if (key === "mshow") { S.view.mshow = v; moments.setMode(v); }
      else if (key === "wfconj") { chan.setPairConj(v === "1"); }
      else if (key === "layout") setLayout(v);
    });
  }

  const wipe = $("#wipe");
  wipe.style.setProperty("--p", "100%");
  wipe.oninput = () => setSplit(+wipe.value);
  $("#hero").addEventListener("split", (e) => setSplit(e.detail));
  for (const b of $$(".wipe-snap")) {
    b.onclick = () => setSplit(+b.dataset.split);
  }

  for (const b of $$(".expand-btn")) {
    b.onclick = () => setExpanded(b.dataset.expand);
  }

  $("#brand-home").onclick = () => setPage("visualizer");
  $("#back-to-inst").onclick = () => setPage("visualizer");
  $("#theme-cycle").onclick = cycleTheme;
  $("#sidebar-expand").onclick = toggleSidebar;
  $("#controls-toggle").onclick = () => setDrawer(!S.drawerOpen);
  $("#drawer-backdrop").addEventListener("click", () => setDrawer(false));
  for (const b of $$("#page-nav button")) {
    b.onclick = () => setPage(b.dataset.page);
  }
  $("#cmd-trigger").onclick = () => cmd.show();
  $("#reset-scene").onclick = () => {
    const target = S.preset || S.originPreset;
    if (target) api.loadPreset(target, true);
  };
  $("#play").onclick = togglePlay;
  $("#stats").onclick = () => showTelemetryPopover($("#stats"), S.snap?.meta, S.liveMeta);

  const isMac = /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent || "");
  const cmdKbd = $("#cmd-trigger kbd");
  if (cmdKbd && !isMac) cmdKbd.textContent = "Ctrl K";
  bindScrollFade($("#page-nav"));

  $("#cam-orbit").onclick = () => {
    hero.autoRotate = !hero.autoRotate;
    $("#cam-orbit").classList.toggle("on", hero.autoRotate);
  };
  $("#cam-reset").onclick = () => hero.resetCamera();

  window.addEventListener("keydown", (e) => {
    if (cmd.open) return;
    const isTextEditable = Boolean(e.target.closest('textarea, input:not([type="range"]):not([type="checkbox"]):not([type="radio"])'));
    if (isTextEditable) {
      if (e.key === "Escape") e.target.blur();
      return;
    }
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
      if (S.page !== "visualizer") return;
      e.preventDefault();
      e.shiftKey ? redo() : undo();
      return;
    }
    if (e.target.closest("select")) {
      if (e.key === "Escape") e.target.blur();
      return;
    }
    if (e.key === "Escape") {
      if (chan?.pending != null) { chan.cancelPending(); return; }
      if (document.querySelector(".float-menu, .inline-picker")) { closeFloatMenus(); return; }
      if ($("#popover")?.classList.contains("on")) { closePopover(); return; }
      if (S.drawerOpen) { setDrawer(false); return; }
      if (S.page !== "visualizer") { setPage("visualizer"); return; }
      if (S.expanded) { setExpanded(null); return; }
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "?") { setPage(S.page === "overview" ? "visualizer" : "overview"); return; }
    if (e.key === "/" && S.page === "errata") { e.preventDefault(); errataApi?.focusSearch(); return; }
    if (S.page !== "visualizer") return;
    if (e.code === "Space") {
      if (e.target.closest('button, summary, a[href], input[type="checkbox"], input[type="radio"]')) return;
      e.preventDefault();
      togglePlay();
    }
    else if (e.key === "m" || e.key === "M") api.setMode(S.view.mode === "3d" ? "map" : "3d");
    else if (e.key === "c" || e.key === "C") setKind(!S.view.conj);
    else if (e.key === "[") toggleSidebar();
    else if (e.key === "1") setLayout("overview");
    else if (e.key === "2") setLayout("bifreq");
    else if (e.key === "3") setLayout("time");
    else if (e.key === "j" || e.key === "J") stepDetection(1);
    else if (e.key === "k" || e.key === "K") stepDetection(-1);
    else if ((e.key === "n" || e.key === "N") && ((S.preset && !S.custom && S.preset.story) || S.snap?.meta?.theory_note)) brief.toggleNote(S);
  });
}

function togglePlay() {
  if (!S.playing && S.ws?.readyState !== 1) {
    if (idlePaused) {
      idlePaused = false;
      S.wantPlayOnConnect = true;
      toast("Reconnecting for live stream…");
      connect();
    } else {
      toast("Connecting to server — try again in a moment", true);
    }
    return;
  }
  S.playing = !S.playing;
  $("#play").classList.toggle("on", S.playing);
  $("#play .play-lbl").textContent = S.playing ? "Pause" : "Live";
  if (S.playing) {
    probe.resetLive();
    send("play");
  } else {
    S.live = null;
    S.liveMeta = null;
    S.liveRes = null;
    stats(S.snap?.meta);
    S.latestFullReqId += 1;
    setBusy(true, formatComputeTag(), { immediate: true });
    send("pause", { progress: true, req_id: S.latestFullReqId });
  }
  brief.render(S, { busy: S.busy });
}

function loadPreset(p, send_ = false, conjOverride = undefined) {
  if (send_ && S.spec) pushHistory();
  S.dragBaseline = null;
  S.live = null;
  S.liveMeta = null;
  S.liveRes = null;
  if (S.playing) probe.resetLive();
  hero?.clearHover();
  chan?._setPending(null);
  S.preset = p;
  S.originPreset = p;
  S.lockedAnalysis = new Set(Object.keys(S.userAnalysis));
  S.autoSwitchKind = false;
  S.custom = false;
  S.fs = null;
  side.fs = null;
  S.blind = null;
  side.hos = null;
  side.hosLoading = true;
  const analysis = Object.fromEntries(schema.analysis.map((a) => [a.name, a.default]));
  Object.assign(analysis, Object.fromEntries(Object.entries(p.view || {}).filter(([k]) => k in analysis)));
  Object.assign(analysis, S.userAnalysis);
  S.spec = structuredClone(p.spec);
  S.analysis = analysis;
  S.sel = null;
  const wantConj = conjOverride !== undefined ? conjOverride : (p.view?.conj != null ? Boolean(p.view.conj) : null);
  S.pendingView = { conj: wantConj, selection: conjOverride !== undefined ? null : (p.view?.selection || null) };
  const cFlag = wantConj != null ? wantConj : Boolean(p.view?.selection?.conj);
  S.view.conj = cFlag;
  syncSeg('#hero .seg[data-key="conj"]', cFlag ? "1" : "0");
  cdp.conj = cFlag;
  const q = p.view?.quantity || "C";
  S.view.quantity = q;
  syncSeg('#hero .seg[data-key="quantity"]', q);
  $("#hero-title").textContent = q === "C" ? "Spectral coherence" : "Spectral correlation";
  composer.load(S.spec, S.analysis, p);
  syncEngineOverrideUI();
  updateSceneTrigger();
  updateBootStatus();
  brief.render(S, { busy: send_ || !S.snap });
  if (send_) configure({ spec: S.spec, analysis: S.analysis, keep_selection: false, prefer_conj: wantConj });
}

function stats(meta, live) {
  if (!meta) return;
  const r = live?.resolution || (S.playing && S.liveRes) || meta.resolution;
  const dt = r.dt, df = r.df;
  const ms = live ? live.compute_ms : meta.timings.total;
  const tStr = ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`;
  const nStr = meta.n >= 1024 ? `${meta.n / 1024}k` : `${meta.n}`;
  const btStr = `${Math.round(dt * df)}`;
  $("#stats").innerHTML = `<span class="st-n"><b>${nStr}</b></span><span class="st-bt">ΔtΔf <b>${btStr}</b></span><span class="st-ms"><b>${tStr}</b></span>`;
  composer?.setTelemetry(meta, live);
  updateTelemetryPopover(meta, live);
}

let toastT;
function toast(msg, isErr = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.toggle("err", isErr);
  t.classList.add("on");
  clearTimeout(toastT);
  toastT = setTimeout(() => t.classList.remove("on"), isErr ? 4500 : 2200);
}

boot().catch((e) => {
  console.error(e);
  S.bootError = e?.message || "Unable to reach backend — reload to retry";
  updateBootStatus();
  toast(S.bootError, true);
});
