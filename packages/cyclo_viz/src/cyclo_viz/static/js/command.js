// Command & Scene Palette (⌘K / Ctrl+K): instant fuzzy navigation across all 16 scenes,
// live detected cycle frequencies, instrument controls, colormaps, layout presets, and
// deterministic shorthand signal commands ("bpsk snr -5", "add multipath", "qpsk rolloff 0").
import { closeFloatMenus } from "./composer.js";
import { COLORMAP_LIST, THEME_LIST } from "./theme.js";
import { $, el, fmtA, scrollIntoList } from "./util.js";

const CONSTELLATIONS = ["bpsk", "qpsk", "8psk", "16qam", "64qam", "4ask", "ook"];
const PULSES = ["rect", "rrc", "rc", "half-sine", "gaussian", "sinc"];
const CHANNELS = {
  multipath: "multipath", echo: "multipath",
  iq: "iq", imbalance: "iq",
  phase: "phase_noise", phasenoise: "phase_noise", "phase noise": "phase_noise",
  doppler: "doppler",
  wobble: "wobble", vibrate: "wobble", vibration: "wobble",
  cfo: "cfo", offset: "cfo",
};

// Parse natural shorthand commands into deterministic, executable actions with live preview
function parseCommand(raw, api) {
  const q = raw.trim().toLowerCase();
  if (!q) return null;
  const tokens = q.split(/\s+/);

  // "add <channel>"
  if (tokens[0] === "add" && tokens.length >= 2) {
    const rest = tokens.slice(1).join(" ");
    const chKey = CHANNELS[rest] || CHANNELS[tokens[1]];
    if (chKey) {
      return {
        group: "Instant command",
        title: `Add ${chKey.replace("_", " ")} to channel`,
        meta: "mutates current scene",
        badge: "Run",
        run: () => api.addChannel(chKey),
      };
    }
    if (CONSTELLATIONS.includes(tokens[1])) {
      const c = tokens[1];
      return {
        group: "Instant command",
        title: `Add ${c.toUpperCase()} co-channel source`,
        meta: "rate 0.08, carrier +0.08",
        badge: "Run",
        run: () => api.mutateSpec((sp) => {
          sp.sources.push({ type: "linear", constellation: c, rate: 0.08, carrier: 0.08, power_db: -3, pulse: "rrc", rolloff: 0.35 });
        }),
      };
    }
  }

  // "noise off" / "noise on" / "noise -15" / "snr 5"
  if (tokens[0] === "noise" && tokens[1] === "off") {
    return { group: "Instant command", title: "Turn receiver white noise OFF", meta: "noiseless", badge: "Run",
      run: () => api.mutateSpec((sp) => { sp.noise = false; }, { reselect: false, structural: false }) };
  }
  if (tokens[0] === "noise" && tokens[1] === "on") {
    return { group: "Instant command", title: "Turn receiver white noise ON", meta: "AWGN enabled", badge: "Run",
      run: () => api.mutateSpec((sp) => { sp.noise = true; }, { reselect: false, structural: false }) };
  }
  const numM = /^(?:noise|snr)\s+(-?\d+(?:\.\d+)?)$/.exec(q);
  if (numM) {
    const isSnr = q.startsWith("snr");
    const db = isSnr ? -parseFloat(numM[1]) : parseFloat(numM[1]);
    return {
      group: "Instant command",
      title: `Set noise power to ${db.toFixed(1)} dB${isSnr ? ` (SNR ${parseFloat(numM[1]).toFixed(1)} dB)` : ""}`,
      meta: "mutates current scene",
      badge: "Run",
      run: () => api.mutateSpec((sp) => { sp.noise = true; sp.noise_db = db; }, { reselect: false, structural: false }),
    };
  }

  // "n 131072" / "n 65536" / "n 16384"
  const nM = /^n\s+(\d+)(k?)$/.exec(q);
  if (nM) {
    const rawN = parseInt(nM[1], 10) * (nM[2] ? 1024 : 1);
    const valid = api.analysisChoices?.("n") || [16384, 32768, 65536, 131072, 262144];
    const nearest = valid.reduce((a, b) => (Math.abs(b - rawN) < Math.abs(a - rawN) ? b : a));
    return {
      group: "Instant command",
      title: `Set block length N = ${nearest}`,
      meta: `2^${Math.log2(nearest)} samples`,
      badge: "Run",
      run: () => api.setAnalysis({ n: nearest }),
    };
  }

  // "rolloff 0.2" / "beta 0"
  const roM = /^(?:rolloff|beta|β)\s+(\d+(?:\.\d+)?)$/.exec(q);
  if (roM) {
    const b = Math.max(0, Math.min(1, parseFloat(roM[1])));
    const src0 = api.state()?.spec?.sources?.[0];
    if (src0?.type === "linear") {
      return {
        group: "Instant command",
        title: `Set roll-off β = ${b.toFixed(2)}`,
        meta: "source #1",
        badge: "Run",
        run: () => api.mutateSpec((sp) => { if (sp.sources[0]?.type === "linear") sp.sources[0].rolloff = b; }, { reselect: false, structural: false }),
      };
    }
  }

  // "bpsk snr -5" / "qpsk rect" / "16qam rolloff 0.2"
  const constMatch = tokens.find((t) => CONSTELLATIONS.includes(t));
  if (constMatch && tokens.length >= 2) {
    const pulseMatch = tokens.find((t) => PULSES.includes(t));
    const snrIdx = tokens.indexOf("snr");
    const roIdx = tokens.findIndex((t) => t === "rolloff" || t === "beta");
    const parts = [constMatch.toUpperCase()];
    if (pulseMatch) parts.push(pulseMatch);
    let noiseDb = null;
    if (snrIdx >= 0 && isFinite(parseFloat(tokens[snrIdx + 1]))) {
      noiseDb = -parseFloat(tokens[snrIdx + 1]);
      parts.push(`SNR ${tokens[snrIdx + 1]} dB`);
    }
    let ro = null;
    if (roIdx >= 0 && isFinite(parseFloat(tokens[roIdx + 1]))) {
      ro = Math.max(0, Math.min(1, parseFloat(tokens[roIdx + 1])));
      parts.push(`β = ${ro}`);
    }
    if (pulseMatch || noiseDb != null || ro != null) {
      return {
        group: "Instant command",
        title: `Compose ${parts.join(" · ")}`,
        meta: "updates active linear signal",
        badge: "Run",
        run: () => api.mutateSpec((sp) => {
          const s = { type: "linear", constellation: constMatch, rate: 0.1, carrier: 0.05, pulse: pulseMatch || "rrc", rolloff: ro ?? 0.35 };
          sp.sources = [s];
          sp.channel = [];
          if (noiseDb != null) { sp.noise = true; sp.noise_db = noiseDb; }
        }),
      };
    }
  }
  return null;
}

export class CommandPalette {
  constructor(modalRoot, api) {
    this.modal = modalRoot;
    this.api = api;
    this.open = false;
    this.idx = 0;
    this.items = [];
    this._build();
    this._bindKeys();
  }

  _build() {
    this.input = el("input", {
      type: "text",
      class: "cmd-input",
      placeholder: 'Search scenes, features, or run ("bpsk snr -5", "add iq", "fast-sc")…',
      "aria-label": "Command and scene search",
      autocomplete: "off",
    });
    this.list = el("div", { class: "cmd-list", role: "listbox" });
    this.footer = el("div", { class: "cmd-foot" },
      el("span", {}, el("kbd", {}, "↑↓"), " navigate"),
      el("span", {}, el("kbd", {}, "↵"), " run"),
      el("span", {}, el("kbd", {}, "Esc"), " close"),
      el("span", { class: "cmd-shortcuts" },
        el("kbd", {}, "Space"), " play · ",
        el("kbd", {}, "M"), " 3D/Map · ",
        el("kbd", {}, "C"), " conj · ",
        el("kbd", {}, "J/K"), " next α · ",
        el("kbd", {}, "["), " sidebar"),
    );
    this.closeBtn = el("button", { type: "button", class: "cmd-close", "aria-label": "Close palette", onclick: () => this.hide() }, "Esc");
    const box = el("div", { class: "cmd-box" },
      el("div", { class: "cmd-head" },
        el("span", { class: "cmd-icon" }, "⌘"),
        this.input,
        this.closeBtn,
      ),
      this.list,
      this.footer,
    );
    this.modal.replaceChildren(box);
    this.modal.addEventListener("click", (e) => { if (e.target === this.modal) this.hide(); });
    this.input.addEventListener("input", () => { this.idx = 0; this._refresh(); });
    this._syncVV = () => {
      if (!this.open) return;
      const vh = window.visualViewport?.height || window.innerHeight;
      this.modal.style.setProperty("--cmd-vh", `${Math.round(vh)}px`);
    };
    window.visualViewport?.addEventListener("resize", this._syncVV);
  }

  _bindKeys() {
    window.addEventListener("keydown", (e) => {
      if (this.open) {
        if (e.key === "ArrowDown") { e.preventDefault(); e.stopPropagation(); this.idx = Math.min(this.items.length - 1, this.idx + 1); this._paintSelection(); return; }
        if (e.key === "ArrowUp") { e.preventDefault(); e.stopPropagation(); this.idx = Math.max(0, this.idx - 1); this._paintSelection(); return; }
        if (e.key === "Enter" && this.items[this.idx]) { e.preventDefault(); e.stopPropagation(); const it = this.items[this.idx]; this.hide({ restoreFocus: false }); it.run(); return; }
        if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); this.hide(); return; }
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        this.open ? this.hide() : this.show();
      } else if (!e.metaKey && !e.ctrlKey && !e.altKey && !e.target.closest("input, select, textarea") && e.key === "/" && this.api.state().page !== "errata") {
        e.preventDefault();
        this.show();
      }
    }, true);
  }

  show(initial = "") {
    closeFloatMenus();
    this.api.closePopover?.();
    this.api.closeDrawer?.();
    this._returnFocus = document.activeElement;
    this.open = true;
    this.idx = 0;
    this.input.value = initial;
    const isCoarse = window.matchMedia?.("(pointer: coarse)").matches;
    const isNarrow = window.innerWidth <= 540;
    this.input.placeholder = isNarrow
      ? "Search scenes, features, or actions…"
      : 'Search scenes, features, or run ("bpsk snr -5", "add iq", "fast-sc")…';
    if (this.closeBtn) this.closeBtn.textContent = (isCoarse || isNarrow) ? "×" : "Esc";
    const appEl = $("#app");
    if (appEl) appEl.inert = true;
    this.modal.classList.add("on");
    this.modal.setAttribute("aria-hidden", "false");
    this._syncVV();
    this._refresh();
    this.list.scrollTop = 0;
    if (!isCoarse || initial) {
      requestAnimationFrame(() => { this.input.focus(); this.input.select(); });
    } else {
      requestAnimationFrame(() => { this.closeBtn?.focus({ preventScroll: true }); });
    }
  }

  hide({ restoreFocus = true } = {}) {
    if (!this.open) return;
    this.open = false;
    if (!restoreFocus && this.modal.contains(document.activeElement)) {
      try { document.activeElement.blur(); } catch { /* ignore */ }
    }
    this.modal.classList.remove("on");
    this.modal.setAttribute("aria-hidden", "true");
    const appEl = $("#app");
    if (appEl) appEl.inert = false;
    const target = this._returnFocus;
    this._returnFocus = null;
    if (restoreFocus && target?.isConnected && typeof target.focus === "function") {
      try { target.focus(); } catch { /* ignore */ }
    }
  }

  _catalog() {
    const api = this.api;
    const S = api.state();
    const out = [];

    // 1. Live detected features
    const meta = S.snap?.meta;
    if (meta) {
      const dets = [
        ...(meta.nc_detections || []).map((d) => ({ ...d, conj: false })),
        ...(meta.c_detections || []).map((d) => ({ ...d, conj: true })),
      ].sort((a, b) => b.strength - a.strength).slice(0, 8);
      for (const d of dets) {
        out.push({
          group: "Detected cycle frequencies",
          title: `${d.conj ? "Conj" : "Non-conj"} α = ${fmtA(d.alpha)}${d.label ? ` · ${d.label}` : ""}`,
          meta: `|C| ≈ ${d.strength.toFixed(3)} · score ${d.score.toFixed(0)}`,
          badge: d.conj ? "Conj" : "NC",
          badgeClass: d.conj ? "cj" : "nc",
          keywords: `alpha feature detect ${d.label || ""} ${d.conj ? "conj" : "non-conj"}`,
          run: () => api.select({ alpha: d.alpha, f: d.f ?? api.peakF(d.alpha, d.conj), conj: d.conj }),
        });
      }
    }

    // 2. Curated scenes
    for (const p of api.presets()) {
      const active = S.preset?.id === p.id && !S.custom;
      out.push({
        group: `Scenes · ${p.category || "Curated"}`,
        title: p.title,
        meta: p.tagline,
        badge: active ? "Active" : p.category || "Scene",
        badgeClass: active ? "active" : "",
        keywords: `scene preset ${p.id} ${p.title} ${p.tagline} ${p.category || ""} ${p.story}`,
        run: () => api.loadPreset(p, true),
      });
    }

    // 3. Instrument actions
    const actions = [
      { title: S.playing ? "Pause live stream" : "Play live stream", meta: "Stream infinite time series", badge: "Space", keywords: "play pause stream live", run: () => api.togglePlay() },
      { title: `Switch plane to ${S.view.mode === "3d" ? "2D Map" : "3D Surface"}`, meta: "Toggle bifrequency projection", badge: "M", keywords: "3d map surface view", run: () => api.setMode(S.view.mode === "3d" ? "map" : "3d") },
      { title: `Switch to ${S.view.conj ? "Non-conjugate" : "Conjugate"} plane`, meta: "Toggle X·X* vs X·X", badge: "C", keywords: "conj non-conjugate plane", run: () => api.setKind(!S.view.conj) },
      { title: "Wipe: 50/50 Estimate ⟷ Exact Theory", meta: "Side-by-side comparison", badge: "Split", keywords: "wipe split theory compare", run: () => api.showSplit(0.5) },
      { title: "Wipe: Estimate only", meta: "100% estimator output", badge: "Est", keywords: "wipe estimate", run: () => api.setSplit(1) },
      { title: "Wipe: Exact Theory only", meta: "100% analytical theory", badge: "Theory", keywords: "wipe theory", run: () => api.setSplit(0) },
      { title: "Layout: All Panels", meta: "Six-panel analyzer workbench", badge: "1", keywords: "layout workspace all overview panels", run: () => api.setLayout("overview") },
      { title: "Layout: Bifrequency Focus", meta: "Expanded 3D/Map + Profile + Slice", badge: "2", keywords: "layout workspace bifrequency focus", run: () => api.setLayout("bifreq") },
      { title: "Layout: Time & Probe Focus", meta: "Expanded Channelizer + Probe + Moments", badge: "3", keywords: "layout workspace time probe moments", run: () => api.setLayout("time") },
      { title: "Plane Estimator: FAM", meta: "FFT Accumulation Method", badge: "FAM", keywords: "estimator fam backend engine", run: () => api.setAnalysis({ estimator: "fam" }) },
      { title: "Plane Estimator: Fast-SC", meta: "Antoni's Fast Spectral Correlation", badge: "Fast-SC", keywords: "estimator fast-sc antoni backend engine", run: () => api.setAnalysis({ estimator: "fast-sc" }) },
      ...(api.hasCustomEngine?.() ? [{ title: "Reset Backend settings to defaults", meta: "Clear sticky estimator, N, channels & live preferences", badge: "Reset", keywords: "reset backend engine defaults analysis clear", run: () => api.resetAnalysisDefaults() }] : []),
      { title: "Toggle Signal & Backend Controls", meta: "Open or hide composer controls", badge: "[", keywords: "sidebar composer controls drawer hide collapse backend engine", run: () => api.toggleSidebar() },
      { title: "Compute & resolution telemetry", meta: "Device, block N, Δt·Δf, and stage timings", badge: "Stats", keywords: "telemetry stats timing latency fps device mps cpu", run: () => api.showTelemetry?.() },
      { title: "Copy Python snippet", meta: "cyclo.build(...) script", badge: "Python", keywords: "export copy python code snippet", run: () => api.copyPython() },
      { title: "Copy scene JSON", meta: "Scene parameters", badge: "JSON", keywords: "export copy json spec", run: () => api.copyJson() },
      { title: "Visualizer", meta: "Six-panel cyclostationary analyzer", badge: "Page", keywords: "visualizer instrument workbench home main", run: () => api.setPage("visualizer") },
      { title: "Cyclo Overview", meta: "Theory, equations & interactive examples", badge: "?", keywords: "cyclo overview primer help docs equations math guide", run: () => api.openOverview() },
      { title: "Errata", meta: "Estimator errata & calibration", badge: "Errata", keywords: "errata audit verification literature validation", run: () => api.openErrata() },
      { title: "Signals & export", meta: "SigMF, binary formats & JSON", badge: "Data", keywords: "data export sigmf bundle tim npy cf32 json", run: () => api.openData() },
    ];
    for (const th of THEME_LIST) {
      actions.push({
        group: "Themes",
        title: `Theme: ${th.label}`,
        meta: th.tagline,
        badge: S.view.theme === th.id ? "Active" : (th.isLight ? "Light" : "Dark"),
        badgeClass: S.view.theme === th.id ? "active" : "",
        keywords: `theme color palette mode dark light ${th.id} ${th.label}`,
        run: () => api.setTheme(th.id),
      });
    }
    for (const cm of COLORMAP_LIST) {
      actions.push({
        group: "Colormaps",
        title: `Colormap: ${cm[0].toUpperCase() + cm.slice(1)}`,
        meta: "Perceptual surface & map palette",
        badge: S.view.cmap === cm ? "Active" : "LUT",
        badgeClass: S.view.cmap === cm ? "active" : "",
        keywords: `colormap color palette lut ${cm}`,
        run: () => api.setColormap(cm),
      });
    }
    for (const a of actions) out.push({ group: a.group || "Actions", ...a });
    return out;
  }

  _refresh() {
    const q = this.input.value.trim().toLowerCase();
    const all = this._catalog();
    const dynamic = parseCommand(q, this.api);
    let filtered = all;
    if (q) {
      const terms = q.split(/\s+/);
      filtered = all
        .map((it) => {
          const hay = `${it.title} ${it.meta || ""} ${it.group} ${it.keywords || ""}`.toLowerCase();
          if (!terms.every((t) => hay.includes(t))) return null;
          let score = 0;
          if (it.title.toLowerCase().startsWith(q)) score += 100;
          else if (it.title.toLowerCase().includes(q)) score += 50;
          if (it.group.startsWith("Scenes")) score += 10;
          return { it, score };
        })
        .filter(Boolean)
        .sort((a, b) => b.score - a.score)
        .map((x) => x.it);
    }
    if (dynamic) filtered = [dynamic, ...filtered];
    this.items = filtered.slice(0, 40);
    if (this.idx >= this.items.length) this.idx = 0;

    this.list.replaceChildren();
    if (!this.items.length) {
      this.list.append(el("div", { class: "cmd-empty" }, `No matches for “${this.input.value}”. Try “bpsk snr -5”, “add iq”, or “fast-sc”.`));
      return;
    }
    let lastGrp = null;
    this.items.forEach((it, i) => {
      if (it.group !== lastGrp) {
        lastGrp = it.group;
        this.list.append(el("div", { class: "cmd-grp" }, it.group));
      }
      const row = el("button", {
        type: "button",
        role: "option",
        class: `cmd-item${i === this.idx ? " on" : ""}`,
        "aria-selected": i === this.idx ? "true" : "false",
        "data-idx": `${i}`,
        onmouseenter: () => { if (!window.matchMedia?.("(pointer: coarse)").matches) { this.idx = i; this._paintSelection(false); } },
        onclick: (e) => { e.stopPropagation(); this.hide({ restoreFocus: false }); it.run(); },
      },
      el("div", { class: "cmd-main" },
        el("span", { class: "cmd-title" }, it.title),
        it.meta ? el("span", { class: "cmd-meta" }, it.meta) : null,
      ),
      it.badge ? el("span", { class: `cmd-badge ${it.badgeClass || ""}` }, it.badge) : null);
      this.list.append(row);
    });
  }

  _paintSelection(scroll = true) {
    this.list.querySelectorAll(".cmd-item").forEach((n) => {
      const on = Number(n.dataset.idx) === this.idx;
      n.classList.toggle("on", on);
      n.setAttribute("aria-selected", on ? "true" : "false");
      if (on && scroll) scrollIntoList(this.list, n);
    });
  }
}
