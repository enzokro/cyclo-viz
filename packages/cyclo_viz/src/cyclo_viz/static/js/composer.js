// The composer: two focused tabs — Signal (sources → channel → noise) and Backend (estimator,
// resolution, telemetry, perceptual colormap swatches, and reproducible Python/JSON export).
import { buildTelemetryGrid } from "./explain.js";
import { lutCss } from "./gl.js";
import { onThemeChange, T, THEME_LIST } from "./theme.js";
import { el, scrollIntoList } from "./util.js";

const COLORMAPS = ["obsidian", "phosphor", "magma", "inferno", "viridis", "cividis"];

const SVG_SHUFFLE = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2 5h2.4l5.2 6H14M11.8 8.8 14 11l-2.2 2.2M2 11h2.4l1.4-1.6M9.6 5H14M11.8 2.8 14 5l-2.2 2.2"/></svg>`;
const SVG_CLOSE = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 4.5 11.5 11.5M11.5 4.5 4.5 11.5"/></svg>`;
const SVG_UNDO = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M6 4.5 2.8 7.5 6 10.5M3.2 7.5H10a3.2 3.2 0 1 1 0 6.4H8"/></svg>`;
const SVG_REDO = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M10 4.5 13.2 7.5 10 10.5M12.8 7.5H6a3.2 3.2 0 1 0 0 6.4h2"/></svg>`;
const SVG_COLLAPSE = `<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="2" y="2.5" width="12" height="11" rx="2"/><path d="M6.2 2.5v11"/></svg>`;
const SVG_RESIZE_SHEET = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M5 6.5 8 3.5l3 3M5 9.5 8 12.5l3-3"/></svg>`;

function shortUnit(u) {
  if (!u) return "";
  if (u === "samples/frame") return "samp/f";
  if (u === "cyc/sample") return "cyc/s";
  return u;
}

function fmtVal(p, v) {
  if (p.kind === "bool") return v ? "on" : "off";
  if (p.kind === "choice") return `${labelOf(v)}`;
  if (p.kind === "int") return `${v}`;
  const u = p.unit || "";
  if (u === "dB" || u === "°" || u === "%") return `${(+v).toFixed(u === "%" ? 2 : 1)}`;
  if (u.startsWith("cyc")) return Math.abs(v) < 0.01 && v !== 0 ? (+v).toExponential(2) : (+v).toFixed(4);
  if (u === "samples" && p.log) return `${Math.round(v)}`;
  return Math.abs(v) >= 100 ? `${Math.round(v)}` : (+v).toPrecision(3).replace(/\.?0+$/, "");
}

function labelOf(c) {
  if (typeof c === "number" && c >= 1024 && Number.isInteger(Math.log2(c))) return `${c / 1024}k`;
  if (typeof c === "number" && c < 0.01) return c.toExponential(0);
  return `${c}`;
}

function cmapGradient(name) {
  const stops = [];
  for (let i = 0; i <= 8; i++) stops.push(`${lutCss(name, i / 8)} ${(i * 100) / 8}%`);
  return `linear-gradient(90deg, ${stops.join(", ")})`;
}

export function sourceTitle(obj, entry = null) {
  if (obj.type === "linear") {
    const c = (obj.constellation || "bpsk").toUpperCase();
    const p = (obj.pulse || "rrc").toUpperCase();
    return { title: `${c} · ${p}`, short: c, sub: `1/T ${(+(obj.rate ?? 0.1)).toPrecision(3)}` };
  }
  if (obj.type === "offset") {
    const tag = (obj.pulse || "half-sine") === "half-sine" ? "MSK" : "OQPSK";
    return { title: tag, short: tag, sub: `Rb ${(+(obj.rate ?? 0.1)).toPrecision(3)}` };
  }
  if (obj.type === "cpm") {
    const h = obj.index || "1/2";
    const sh = obj.shape || "gaussian";
    const tag = h === "1/2" && sh === "gaussian" ? "GMSK" : (h === "1/2" && sh === "rec" && (obj.memory ?? 3) === 1 ? "MSK" : `CPM h=${h}`);
    return { title: tag, short: tag, sub: `L=${obj.memory ?? 3}` };
  }
  if (obj.type === "ofdm") return { title: "OFDM", short: "OFDM", sub: `${obj.subcarriers ?? 32} sc` };
  if (obj.type === "dsss") return { title: "Spread spectrum", short: "DSSS", sub: `N=${obj.code_length ?? 31}` };
  if (obj.type === "am") {
    const tag = obj.suppressed ? "DSB-SC" : "AM";
    return { title: tag, short: tag, sub: `f₀ ${(+(obj.carrier ?? 0.1)).toFixed(2)}` };
  }
  if (obj.type === "tone") return { title: "Tone", short: "Tone", sub: `f ${(+(obj.freq ?? 0.15)).toFixed(2)}` };
  if (obj.type === "impacts") return { title: "Bearing fault", short: "Impacts", sub: `f_r ${(+(obj.resonance ?? 0.22)).toFixed(2)}` };
  if (obj.type === "noise_band") return { title: "Band noise", short: "Noise", sub: `BW ${(+(obj.bandwidth ?? 0.25)).toFixed(2)}` };
  const lbl = entry?.label || obj.type || "Source";
  return { title: lbl, short: lbl, sub: "" };
}

function control(p, value, { input, commit, accent = null }) {
  const su = shortUnit(p.unit);
  if (p.kind === "bool") {
    const cb = el("input", { type: "checkbox" });
    cb.checked = !!value;
    cb.onchange = () => commit(cb.checked);
    return el("div", { class: "row inline", title: p.doc || "" },
      el("label", {}, p.label),
      el("label", { class: "switch" }, cb, el("span")),
    );
  }
  if (p.kind === "choice") {
    const short = p.choices.length <= 5 && p.choices.every((c) => labelOf(c).length <= 7);
    if (short) {
      const seg = el("div", { class: "seg" });
      for (const c of p.choices) {
        const b = el("button", { type: "button", class: c === value ? "on" : "" }, labelOf(c));
        b.onclick = () => { for (const x of seg.children) x.classList.toggle("on", x === b); commit(c); };
        seg.append(b);
      }
      return el("div", { class: "row", title: p.doc || "" }, el("label", {}, p.label), el("span", { class: "val dim" }, su || ""), seg);
    }
    const sel = el("select", { "aria-label": p.label },
      ...p.choices.map((c) => el("option", { value: `${c}`, selected: c === value }, labelOf(c))));
    sel.onchange = () => { const c = p.choices.find((x) => `${x}` === sel.value); commit(c); };
    return el("div", { class: "row inline", title: p.doc || "" }, el("label", {}, p.label), sel);
  }

  // Numeric range slider: click/double-click value to type exact number; double-click slider to reset default
  const lo = p.lo ?? 0, hi = p.hi ?? 1;
  const toPos = (v) => (p.log ? (Math.log(Math.max(v, lo) / lo) / Math.log(hi / lo)) * 1000 : ((v - lo) / (hi - lo)) * 1000);
  const fromPos = (s) => {
    let v = p.log ? lo * (hi / lo) ** (s / 1000) : lo + (s / 1000) * (hi - lo);
    if (p.kind === "int") v = Math.round(v);
    else if (p.step && !p.log) v = Math.round(v / p.step) * p.step;
    return +v.toPrecision(10);
  };
  const valBtn = el("button", {
    type: "button",
    class: "val editable",
    title: "Click or tap to enter exact value · Double-click slider to reset",
    "aria-label": `${p.label} value`,
  }, fmtVal(p, value), su ? el("small", {}, su) : null);
  const valSlot = el("span", { class: "val-slot" }, valBtn);
  const show = (v) => {
    valBtn.replaceChildren(fmtVal(p, v), su ? el("small", {}, su) : "");
    if (!valSlot.contains(valBtn)) valSlot.replaceChildren(valBtn);
  };
  const r = el("input", { type: "range", min: 0, max: 1000, step: 1, "aria-label": p.label });
  if (accent) r.style.setProperty("--fill", accent);
  r.value = Math.max(0, Math.min(1000, toPos(value)));
  const paint = () => r.style.setProperty("--p", `${r.value / 10}%`);
  paint();
  let dragged = false;
  const finishIfDragged = () => {
    setTimeout(() => {
      if (!dragged) return;
      dragged = false;
      commit(fromPos(+r.value));
    }, 0);
  };
  r.oninput = () => { dragged = true; const v = fromPos(+r.value); paint(); show(v); input(v); };
  r.onchange = () => { dragged = false; commit(fromPos(+r.value)); };
  r.addEventListener("pointerup", finishIfDragged);
  r.addEventListener("pointercancel", finishIfDragged);
  r.addEventListener("touchend", finishIfDragged, { passive: true });
  r.addEventListener("blur", finishIfDragged);
  r.addEventListener("keyup", (e) => { if (dragged && (e.key.startsWith("Arrow") || e.key === "Home" || e.key === "End" || e.key === "PageUp" || e.key === "PageDown")) finishIfDragged(); });
  r.ondblclick = () => {
    if (p.default == null) return;
    dragged = false;
    r.value = Math.max(0, Math.min(1000, toPos(p.default)));
    paint(); show(p.default); commit(p.default);
  };
  let ignoreKeyClickUntil = 0;
  valBtn.onclick = (e) => {
    if (valSlot.querySelector("input")) return;
    if (e.detail === 0 && performance.now() < ignoreKeyClickUntil) return;
    const cur = fromPos(+r.value);
    const inputmode = lo < 0 ? "text" : (p.kind === "int" ? "numeric" : "decimal");
    const box = el("input", { type: "text", inputmode, class: "val-edit", value: `${cur}`, "aria-label": `Edit ${p.label}` });
    const canReset = p.default != null && Math.abs(cur - p.default) > 1e-9;
    let settled = false;
    const done = (cancel = false, explicitVal = null, restoreFocus = false) => {
      if (settled) return;
      settled = true;
      const v = explicitVal != null ? explicitVal : (cancel ? NaN : parseFloat(box.value));
      if (isFinite(v)) {
        let clamped = Math.min(hi, Math.max(lo, v));
        if (p.kind === "int") clamped = Math.round(clamped);
        r.value = Math.max(0, Math.min(1000, toPos(clamped)));
        paint(); show(clamped); commit(clamped);
      } else show(cur);
      if (restoreFocus) {
        ignoreKeyClickUntil = performance.now() + 250;
        requestAnimationFrame(() => { try { valBtn.focus({ preventScroll: true }); } catch { /* ignore */ } });
      }
    };
    const resetBtn = canReset ? el("button", {
      type: "button",
      class: "val-reset",
      title: `Reset to default (${fmtVal(p, p.default)}${su ? ` ${su}` : ""})`,
      "aria-label": `Reset ${p.label} to default`,
      onmousedown: (e) => e.preventDefault(),
      ontouchstart: (e) => { e.preventDefault(); e.stopPropagation(); done(false, p.default, true); },
      onclick: (e) => { e.stopPropagation(); done(false, p.default, true); },
      onblur: (e) => { if (e.relatedTarget !== box) done(false, null, false); },
    }, "↺") : null;
    valSlot.replaceChildren(el("span", { class: "val-edit-wrap" }, box, resetBtn));
    box.focus(); box.select();
    box.onkeydown = (e) => {
      if (e.key === "Enter") { e.preventDefault(); e.stopPropagation(); done(false, null, true); }
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); done(true, null, true); }
    };
    box.onblur = (e) => {
      if (resetBtn && e.relatedTarget === resetBtn) return;
      done(false, null, false);
    };
  };
  return el("div", { class: "row", title: p.doc || "" }, el("label", {}, p.label), valSlot, r);
}

export function closeFloatMenus() {
  document.querySelectorAll(".float-menu, .inline-picker").forEach((m) => m.remove());
  document.querySelectorAll('.add[aria-expanded="true"]').forEach((b) => b.setAttribute("aria-expanded", "false"));
}

export class Composer {
  constructor(root, schema, analysis, { onSpec, onAnalysis, onResetAnalysis, onOpenData, onColormap, onTheme, onCopyPython, onCopyJson, onUndo, onRedo, onCollapse, onToggleSheetSize, onSetSheetTall }) {
    this.root = root;
    this.onResetAnalysis = onResetAnalysis;
    this.onOpenData = onOpenData;
    this.onColormap = onColormap;
    this.onTheme = onTheme;
    this.onCopyPython = onCopyPython;
    this.onCopyJson = onCopyJson;
    this.onUndo = onUndo;
    this.onRedo = onRedo;
    this.onCollapse = onCollapse;
    this.onToggleSheetSize = onToggleSheetSize;
    this.onSetSheetTall = onSetSheetTall;
    this.recipes = Object.fromEntries(schema.sources.map((r) => [r.name, r]));
    this.ops = Object.fromEntries(schema.channel.map((r) => [r.name, r]));
    this.analysisParams = analysis;
    this.onSpec = onSpec;
    this.onAnalysis = onAnalysis;
    this.tab = "signal";
    this.cmap = T.heroCmap;
    this.themeId = T.id;
    this._canUndo = false;
    this._canRedo = false;
    this.customEngineCount = 0;
    this._openFine = new Set();
    this._telemetry = null;
    this._telemetryOpen = false;
    onThemeChange((th) => { this.themeId = th.id; this.render(); });
    document.addEventListener("pointerdown", (e) => { if (!e.target.closest(".float-menu, .inline-picker, .add")) closeFloatMenus(); });
    let lastW = window.innerWidth;
    window.addEventListener("resize", () => {
      if (window.innerWidth !== lastW) { lastW = window.innerWidth; closeFloatMenus(); }
    });
  }

  setEngineOverrideCount(n) {
    const next = Math.max(0, Number(n) || 0);
    if (next === this.customEngineCount) return;
    this.customEngineCount = next;
    this.render();
  }

  setHistoryState(canUndo, canRedo) {
    this._canUndo = canUndo;
    this._canRedo = canRedo;
    const u = this.root.querySelector("#undo-btn");
    const r = this.root.querySelector("#redo-btn");
    if (u) u.disabled = !canUndo;
    if (r) r.disabled = !canRedo;
  }

  load(spec, analysis, preset) {
    this.recording = null;
    const nextPresetId = preset?.id || null;
    if (nextPresetId !== this._lastPresetId || !nextPresetId) {
      for (const k of [...this._openFine]) if (k !== "backend") this._openFine.delete(k);
    }
    this._lastPresetId = nextPresetId;
    this.spec = structuredClone(spec);
    this.spec.noise = this.spec.noise ?? true;
    this.analysis = { ...analysis };
    this.preset = preset;
    this.render();
  }

  _shiftFineOnDelete(prefix, removedIdx) {
    const next = new Set();
    for (const k of this._openFine) {
      if (!k.startsWith(`${prefix}:`)) { next.add(k); continue; }
      const parts = k.split(":");
      const idx = parseInt(parts[1], 10);
      if (!isFinite(idx) || idx === removedIdx) continue;
      next.add(idx > removedIdx ? `${prefix}:${idx - 1}:${parts.slice(2).join(":")}` : k);
    }
    this._openFine = next;
  }

  setColormap(cmap) {
    this.cmap = cmap;
    if (this.tab === "engine") this.render();
  }

  setAnalysisValues(analysis) {
    this.analysis = { ...analysis };
    if (this.tab === "engine") this.render();
  }

  setTelemetry(meta, live = null) {
    this._telemetry = meta ? { meta, live } : null;
    this._patchTelemetry();
  }

  _patchTelemetry() {
    const host = this.root.querySelector(".eng-telemetry");
    if (!host) return;
    const sumEl = host.querySelector(".eng-tm-summary");
    const bodyEl = host.querySelector(".eng-tm-body");
    if (!this._telemetry?.meta) {
      if (sumEl) sumEl.textContent = "Waiting for compute stats…";
      if (bodyEl) bodyEl.replaceChildren();
      return;
    }
    const { meta, live } = this._telemetry;
    const r = live?.resolution || meta.resolution || {};
    const nStr = meta.n >= 1024 ? `${meta.n / 1024}k` : `${meta.n}`;
    const btStr = Math.round((r.dt || 0) * (r.df || 0));
    const ms = live ? live.compute_ms : meta.timings?.total;
    const tStr = ms == null ? "—" : (ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`);
    const dev = meta.device || "cpu";
    if (sumEl) sumEl.innerHTML = `<b>${nStr}</b> · ΔtΔf <b>${btStr}</b> · <b>${tStr}</b> · ${dev}`;
    if (bodyEl) bodyEl.replaceChildren(buildTelemetryGrid(meta, live, { compact: true }));
  }

  _makeFine(key) {
    const fine = el("details", { class: "fine", open: this._openFine.has(key) }, el("summary", {}, "fine-tune"));
    fine.addEventListener("toggle", () => {
      if (fine.open) this._openFine.add(key);
      else this._openFine.delete(key);
    });
    return fine;
  }

  emit(draft, { reselect = false, structural = false } = {}) {
    this.onSpec(structuredClone(this.spec), { draft: Boolean(draft), reselect: Boolean(reselect), structural: Boolean(structural) });
  }

  _tabs() {
    const bSig = el("button", { type: "button", class: this.tab === "signal" ? "on" : "", onclick: () => { this.tab = "signal"; this.render(); } },
      this.recording ? "Capture" : "Signal",
      !this.recording ? el("span", { class: "tab-cnt" }, `${this.spec?.sources?.length ?? 0}`) : null);
    const bEng = el("button", {
      type: "button",
      class: this.tab === "engine" ? "on" : "",
      title: this.customEngineCount ? "Backend settings customized (persist across scenes)" : "Analysis backend, theme & colormap",
      onclick: () => { this.tab = "engine"; this.render(); },
    }, "Backend", this.customEngineCount ? el("span", { class: "eng-dot", "aria-hidden": "true" }) : null);
    const isMac = /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent || "");
    const mod = isMac ? "⌘" : "Ctrl+";
    const uBtn = el("button", { type: "button", id: "undo-btn", class: "rail-btn", title: `Undo scene change (${mod}Z)`, "aria-label": "Undo", html: SVG_UNDO, onclick: () => this.onUndo?.() });
    uBtn.disabled = !this._canUndo;
    const rBtn = el("button", { type: "button", id: "redo-btn", class: "rail-btn", title: `Redo scene change (${isMac ? "⇧⌘Z" : "Ctrl+Shift+Z"})`, "aria-label": "Redo", html: SVG_REDO, onclick: () => this.onRedo?.() });
    rBtn.disabled = !this._canRedo;
    const cBtn = el("button", { type: "button", id: "sidebar-toggle", class: "rail-btn rail-only", title: "Collapse controls rail ([)", "aria-label": "Collapse controls", html: SVG_COLLAPSE, onclick: () => this.onCollapse?.() });
    const szBtn = el("button", { type: "button", class: "rail-btn sheet-size-btn", title: "Expand or shrink controls sheet", "aria-label": "Toggle sheet height", html: SVG_RESIZE_SHEET, onclick: () => this.onToggleSheetSize?.() });
    const doneBtn = el("button", { type: "button", class: "rail-btn drawer-close-btn", title: "Close controls", "aria-label": "Close controls", html: SVG_CLOSE, onclick: () => this.onCollapse?.() });
    return el("div", { class: "comp-head" },
      el("div", { class: "comp-tabs" }, bSig, bEng),
      el("div", { class: "comp-acts" }, uBtn, rBtn, cBtn, szBtn, doneBtn),
    );
  }

  _engineTab() {
    const resetBtn = this.customEngineCount
      ? el("button", {
        type: "button", class: "eng-reset",
        title: "Reset persistent Backend settings to defaults",
        onclick: () => this.onResetAnalysis?.(),
      }, "Reset defaults")
      : null;
    const an = el("div", { class: "sec" }, el("h3", {}, "Analysis backend", resetBtn));
    const anCard = el("div", { class: "card" });
    const fine = this._makeFine("backend");
    for (const p of this.analysisParams) {
      const c = control(p, this.analysis[p.name], {
        input: () => {},
        commit: (v) => { this.analysis[p.name] = v; this.onAnalysis({ [p.name]: v }); },
        accent: T.theory,
      });
      (p.advanced ? fine : anCard).append(c);
    }
    anCard.append(fine);
    const tmDet = el("details", { class: "eng-telemetry", open: this._telemetryOpen },
      el("summary", { title: "Compute & resolution telemetry" }, el("span", { class: "eng-tm-summary" }, "Waiting for compute stats…")),
      el("div", { class: "eng-tm-body" }),
    );
    tmDet.addEventListener("toggle", () => { this._telemetryOpen = tmDet.open; });
    anCard.append(tmDet);
    an.append(anCard);

    const thSec = el("div", { class: "sec" }, el("h3", {}, "Appearance"));
    const thGrid = el("div", { class: "theme-grid" });
    for (const th of THEME_LIST) {
      thGrid.append(el("button", {
        type: "button",
        class: `theme-tile${th.id === this.themeId ? " on" : ""}`,
        title: th.tagline,
        onclick: () => { this.onTheme?.(th.id); },
      },
      el("span", { class: "theme-dots" },
        el("i", { style: { background: th.nc } }),
        el("i", { style: { background: th.conj } }),
        el("i", { style: { background: th.theory } }),
      ),
      el("span", { class: "theme-lbl" }, th.label)));
    }
    thSec.append(el("div", { class: "card" }, thGrid));

    const vis = el("div", { class: "sec" }, el("h3", {}, "Colormap"));
    const cmaps = T.isLight ? ["obsidian", "ink", "phosphor", "magma", "viridis", "cividis"] : COLORMAPS;
    const swatches = el("div", { class: "cmap-grid" });
    for (const cm of cmaps) {
      swatches.append(el("button", {
        type: "button",
        class: `cmap-tile${cm === this.cmap ? " on" : ""}`,
        onclick: () => { this.cmap = cm; this.onColormap?.(cm); this.render(); },
      }, el("span", { class: "cmap-bar", style: { background: cmapGradient(cm) } }), el("span", { class: "cmap-lbl" }, cm)));
    }
    vis.append(el("div", { class: "card" }, swatches));

    const exp = el("div", { class: "sec" }, el("h3", {}, "Export"));
    const expCard = el("div", { class: "card" },
      el("div", { class: "btn-grid", style: { marginTop: 0 } },
        el("button", { type: "button", class: "mini-btn", onclick: () => this.onCopyPython?.() }, "Copy Python"),
        el("button", { type: "button", class: "mini-btn", onclick: () => this.onCopyJson?.() }, "Copy JSON"),
      ),
      el("button", { type: "button", class: "add", style: { marginTop: "6px" }, onclick: () => this.onOpenData?.() }, "Data & SigMF →"),
    );
    exp.append(expCard);
    return [an, thSec, vis, exp];
  }

  _signalTab() {
    const s = this.spec;
    const srcSec = el("div", { class: "sec" }, el("h3", {}, "Sources", el("span", {}, `${s.sources.length}`)));
    if (!s.sources.length) {
      srcSec.append(el("div", { class: "empty-note" }, s.noise === false
        ? "No sources enabled — zero signal."
        : "No active sources — receiver white noise only."));
    }
    s.sources.forEach((src, i) => srcSec.append(this._card(src, this.recipes[src.type], T.sources[i % T.sources.length], () => {
      s.sources.splice(i, 1);
      this._shiftFineOnDelete("src", i);
      this.render();
      this.emit(false, { reselect: true, structural: true });
    }, true, `src:${i}:${src.type}`)));
    srcSec.append(this._adder("+ Add source", this.recipes, (name) => {
      s.sources.push(defaults(this.recipes[name]));
      this.render();
      this.emit(false, { reselect: true, structural: true });
    }));

    const chSec = el("div", { class: "sec" }, el("h3", {}, "Channel", el("span", {}, `${(s.channel || []).length}`)));
    (s.channel || []).forEach((op, i) => chSec.append(this._card(op, this.ops[op.type], T.theory, () => {
      s.channel.splice(i, 1);
      this._shiftFineOnDelete("ch", i);
      this.render();
      this.emit(false, { reselect: true, structural: true });
    }, false, `ch:${i}:${op.type}`)));
    chSec.append(this._adder("+ Add channel effect", this.ops, (name) => {
      (s.channel = s.channel || []).push(defaults(this.ops[name]));
      this.render();
      this.emit(false, { reselect: true, structural: true });
    }));

    const rx = el("div", { class: "sec" }, el("h3", {}, "Receiver"));
    const noiseCard = el("div", { class: `card${s.noise ? "" : " off"}` });
    const ncb = el("input", { type: "checkbox" }); ncb.checked = !!s.noise;
    ncb.onchange = () => {
      s.noise = ncb.checked;
      noiseCard.classList.toggle("off", !s.noise);
      if (!s.sources.length) this.render();
      this.emit(false);
    };
    noiseCard.append(el("div", { class: "head" },
      el("span", { class: "dot", style: { color: T.ink3, background: T.ink3 } }),
      el("span", { class: "name" }, "White noise"),
      el("label", { class: "switch" }, ncb, el("span"))));
    noiseCard.append(control({ name: "noise_db", default: -10, label: "Noise power", kind: "float", lo: -40, hi: 10, step: 0.5, unit: "dB", doc: "Total power of circular white Gaussian noise (PSD level, fs = 1)." },
      s.noise_db ?? -10, { input: (v) => { s.noise_db = v; this.emit(true); }, commit: (v) => { s.noise_db = v; this.emit(false); }, accent: T.ink3 }));
    const seed = el("input", { type: "number", inputmode: "numeric", value: s.seed ?? 0, "aria-label": "Realisation seed" });
    seed.onchange = () => { s.seed = parseInt(seed.value, 10) || 0; this.emit(false); };
    const dice = el("button", { type: "button", class: "seed-btn", title: "New random realisation", "aria-label": "Random seed", html: SVG_SHUFFLE });
    dice.onclick = () => { s.seed = Math.floor(Math.random() * 1e6); seed.value = s.seed; this.emit(false); };
    noiseCard.append(el("div", { class: "row inline seed-wrap" },
      el("label", { title: "Every symbol, jitter and noise sample is a deterministic function of (seed, time)." }, "Realisation seed"),
      el("div", { class: "seedrow" }, seed, dice)));
    rx.append(noiseCard);
    return [srcSec, chSec, rx];
  }

  _sheetHandle() {
    const handle = el("button", {
      type: "button",
      class: "sheet-handle",
      title: "Tap or drag to resize controls",
      "aria-label": "Resize controls sheet",
    }, el("span", { "aria-hidden": "true" }));
    let startY = null;
    let swiped = false;
    handle.addEventListener("pointerdown", (e) => {
      startY = e.clientY;
      swiped = false;
      try { handle.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    });
    handle.addEventListener("pointerup", (e) => {
      if (startY == null) return;
      const dy = e.clientY - startY;
      startY = null;
      if (dy < -28) { swiped = true; this.onSetSheetTall?.(true); }
      else if (dy > 38) { swiped = true; this.onSetSheetTall?.(false); }
    });
    handle.addEventListener("pointercancel", () => { startY = null; });
    handle.addEventListener("click", () => {
      if (swiped) { swiped = false; return; }
      this.onToggleSheetSize?.();
    });
    return handle;
  }

  render() {
    closeFloatMenus();
    const prevScroll = this.root.querySelector(".comp-scroll")?.scrollTop || 0;
    const scroll = el("div", { class: "comp-scroll" }, ...(this.tab === "engine" ? this._engineTab() : this._signalTab()));
    scroll.addEventListener("scroll", () => {
      const floats = document.querySelectorAll(".float-menu");
      if (floats.length) {
        floats.forEach((m) => m.remove());
        this.root.querySelectorAll('.add[aria-expanded="true"]').forEach((b) => b.setAttribute("aria-expanded", "false"));
      }
    }, { passive: true });
    this.root.replaceChildren(this._sheetHandle(), this._tabs(), scroll);
    scroll.scrollTop = prevScroll;
    if (this.tab === "engine") this._patchTelemetry();
  }

  _card(obj, entry, dot, remove, isSource, fineKey = "") {
    if (!entry) {
      const rmBtn = el("button", { type: "button", class: "x", title: "Remove", "aria-label": "Remove unknown item", html: SVG_CLOSE });
      rmBtn.onclick = remove;
      return el("div", { class: "card off" }, el("div", { class: "head" },
        el("span", { class: "name" }, `Unknown ${isSource ? "source" : "channel"}: ${obj?.type ?? "?"}`), rmBtn));
    }
    const card = el("div", { class: `card${isSource ? " src-card" : ""}${obj.enabled === false ? " off" : ""}` });
    if (isSource) card.style.setProperty("--card-accent", dot);
    const en = el("input", { type: "checkbox" }); en.checked = obj.enabled !== false;
    en.onchange = () => { obj.enabled = en.checked; card.classList.toggle("off", !en.checked); this.emit(false, { reselect: true, structural: isSource }); };
    const info = isSource ? sourceTitle(obj, entry) : { title: entry.label, sub: "" };
    const nameEl = el("span", { class: "name", title: entry.doc }, info.title);
    const subEl = info.sub ? el("span", { class: "subtag" }, info.sub) : null;
    const rmBtn = el("button", { type: "button", class: "x", title: "Remove", "aria-label": `Remove ${info.title}`, html: SVG_CLOSE });
    rmBtn.onclick = remove;
    card.append(el("div", { class: "head" },
      el("span", { class: "dot", style: { color: dot, background: dot } }),
      nameEl, subEl,
      el("label", { class: "switch", title: "Enable / bypass" }, en, el("span")),
      rmBtn));
    const fine = this._makeFine(fineKey || `${isSource ? "src" : "ch"}:${obj?.type}`);
    const refreshHeader = () => {
      if (!isSource) return;
      const upd = sourceTitle(obj, entry);
      nameEl.textContent = upd.title;
      if (subEl) subEl.textContent = upd.sub;
    };
    const RESELECT_PARAMS = new Set(["constellation", "rate", "chip_rate", "spacing", "cp", "carrier", "freq", "resonance", "pulse", "shape", "index", "suppressed", "code_length", "offset", "scale_pct"]);
    const SPAN_PARAMS = new Set(["rate", "spacing", "cp", "chip_rate", "carrier", "power_db"]);
    for (const p of entry.params) {
      const c = control(p, obj[p.name] ?? p.default, {
        input: (v) => { obj[p.name] = v; refreshHeader(); this.emit(true); },
        commit: (v) => {
          obj[p.name] = v;
          refreshHeader();
          this.emit(false, {
            reselect: RESELECT_PARAMS.has(p.name),
            structural: isSource && SPAN_PARAMS.has(p.name),
          });
        },
        accent: dot,
      });
      (p.advanced ? fine : card).append(c);
    }
    if (fine.children.length > 1) card.append(fine);
    return card;
  }

  _adder(text, registry, pick) {
    const wrap = el("div", { class: "adder-wrap" });
    const b = el("button", { type: "button", class: "add", "aria-expanded": "false" }, text);
    const buildItems = (container, afterPick) => {
      const groups = {};
      for (const item of Object.values(registry)) (groups[item.group || ""] = groups[item.group || ""] || []).push(item);
      for (const [g, list] of Object.entries(groups)) {
        if (g && g !== "channel") container.append(el("div", { class: "grp" }, g));
        for (const item of list) {
          container.append(el("button", { type: "button", title: item.doc, onclick: () => { afterPick(); pick(item.name); } }, item.label));
        }
      }
    };
    b.onclick = (e) => {
      e.stopPropagation();
      if (window.matchMedia("(max-width: 1180px)").matches) {
        const existing = wrap.querySelector(".inline-picker");
        closeFloatMenus();
        if (existing) return;
        const tray = el("div", { class: "inline-picker" });
        buildItems(tray, closeFloatMenus);
        wrap.append(tray);
        b.setAttribute("aria-expanded", "true");
        requestAnimationFrame(() => scrollIntoList(this.root.querySelector(".comp-scroll"), tray, 12));
        return;
      }
      closeFloatMenus();
      const menu = el("div", { class: "float-menu" });
      buildItems(menu, closeFloatMenus);
      document.body.append(menu);
      b.setAttribute("aria-expanded", "true");
      const r = b.getBoundingClientRect();
      const mh = menu.offsetHeight, mw = menu.offsetWidth;
      const top = r.bottom + 6 + mh > window.innerHeight ? Math.max(10, r.top - mh - 6) : r.bottom + 6;
      const left = Math.max(10, Math.min(window.innerWidth - mw - 10, r.left));
      menu.style.left = `${left}px`;
      menu.style.top = `${top}px`;
    };
    wrap.append(b);
    return wrap;
  }
}

function defaults(entry) {
  const o = { type: entry.name };
  for (const p of entry.params) o[p.name] = p.default;
  return o;
}
