// The composer: a scene is sources → channel → noise. Every control is generated from the
// parameter schemas the Python recipes declare (high-level knobs first, 'fine-tune' for the rest).
import { el } from "./util.js";

const DOTS = ["#ffb35c", "#59d0ff", "#7ee0b0", "#ff8fab", "#c9b6ff", "#f4f1bb"];

function fmtVal(p, v) {
  if (p.kind === "bool") return v ? "on" : "off";
  if (p.kind === "choice") return `${v}`;
  if (p.kind === "int") return `${v}`;
  const u = p.unit || "";
  if (u === "dB" || u === "°" || u === "%") return `${(+v).toFixed(u === "%" ? 2 : 1)}`;
  if (u.startsWith("cyc")) return Math.abs(v) < 0.01 && v !== 0 ? (+v).toExponential(2) : (+v).toFixed(4);
  if (u === "samples" && p.log) return `${Math.round(v)}`;
  return Math.abs(v) >= 100 ? `${Math.round(v)}` : (+v).toPrecision(3).replace(/\.?0+$/, "");
}

function control(p, value, { input, commit }) {
  const val = el("span", { class: "val" }, fmtVal(p, value), p.unit ? el("small", {}, p.unit) : null);
  const row = el("div", { class: "row", title: p.doc || "" }, el("label", {}, p.label), val);
  const show = (v) => val.replaceChildren(fmtVal(p, v), p.unit ? el("small", {}, p.unit) : "");
  if (p.kind === "bool") {
    const cb = el("input", { type: "checkbox" });
    cb.checked = !!value;
    cb.onchange = () => { show(cb.checked); commit(cb.checked); };
    val.replaceWith(el("label", { class: "switch" }, cb, el("span")));
  } else if (p.kind === "choice") {
    const short = p.choices.length <= 5 && p.choices.every((c) => `${c}`.length <= 9);
    if (short) {
      const seg = el("div", { class: "seg" });
      for (const c of p.choices) {
        const b = el("button", { class: c === value ? "on" : "" }, labelOf(c));
        b.onclick = () => { for (const x of seg.children) x.classList.toggle("on", x === b); show(c); commit(c); };
        seg.append(b);
      }
      row.append(seg);
    } else {
      const sel = el("select", {}, ...p.choices.map((c) => el("option", { value: `${c}`, selected: c === value }, labelOf(c))));
      sel.onchange = () => { const c = p.choices.find((x) => `${x}` === sel.value); show(c); commit(c); };
      row.append(sel);
    }
  } else {
    const lo = p.lo ?? 0, hi = p.hi ?? 1;
    const toPos = (v) => (p.log ? (Math.log(v / lo) / Math.log(hi / lo)) * 1000 : ((v - lo) / (hi - lo)) * 1000);
    const fromPos = (s) => {
      let v = p.log ? lo * (hi / lo) ** (s / 1000) : lo + (s / 1000) * (hi - lo);
      if (p.kind === "int") v = Math.round(v);
      else if (p.step && !p.log) v = Math.round(v / p.step) * p.step;
      return +v.toPrecision(10);
    };
    const r = el("input", { type: "range", min: 0, max: 1000, step: 1 });
    r.value = toPos(value);
    const paint = () => r.style.setProperty("--p", `${r.value / 10}%`);
    paint();
    r.oninput = () => { const v = fromPos(+r.value); paint(); show(v); input(v); };
    r.onchange = () => commit(fromPos(+r.value));
    val.ondblclick = () => {
      const box = el("input", { type: "text", value: `${fromPos(+r.value)}`, style: { width: "70px", font: "11px var(--mono)", background: "#0b0d13", color: "#e8eaf0", border: "1px solid #444", borderRadius: "5px" } });
      val.replaceChildren(box); box.focus(); box.select();
      const done = () => {
        const v = Math.min(hi, Math.max(lo, parseFloat(box.value)));
        if (isFinite(v)) { r.value = toPos(v); paint(); show(v); commit(v); } else show(fromPos(+r.value));
      };
      box.onkeydown = (e) => { if (e.key === "Enter") done(); if (e.key === "Escape") show(fromPos(+r.value)); };
      box.onblur = done;
    };
    row.append(r);
  }
  return row;
}

const labelOf = (c) => (typeof c === "number" && c >= 1024 && Number.isInteger(Math.log2(c)) ? `2^${Math.log2(c)}` : typeof c === "number" && c < 0.01 ? c.toExponential(0) : `${c}`);

export const FORMATS = ".tim,.npy,.cf32,.cfile,.fc32";

export class Composer {
  constructor(root, schema, analysis, { onSpec, onAnalysis, onOpen }) {
    this.root = root;
    this.onOpen = onOpen;
    this.recipes = Object.fromEntries(schema.sources.map((r) => [r.name, r]));
    this.ops = Object.fromEntries(schema.channel.map((r) => [r.name, r]));
    this.analysisParams = analysis;
    this.onSpec = onSpec;
    this.onAnalysis = onAnalysis;
    document.addEventListener("click", (e) => { if (!e.target.closest(".menu, .add")) this.root.querySelectorAll(".menu").forEach((m) => m.remove()); });
  }

  load(spec, analysis, preset) {
    this.recording = null;
    this.spec = structuredClone(spec);
    this.spec.noise = this.spec.noise ?? true;
    this.analysis = { ...analysis };
    this.preset = preset;
    this.render();
  }

  // a capture instead of a recipe: no sources, channel or receiver to compose, only the analysis
  loadRecording(info, analysis) {
    this.recording = info;
    this.preset = null;
    this.spec = { recording: info.id };
    this.analysis = { ...analysis };
    this.render();
  }

  emit(draft) { this.onSpec(structuredClone(this.spec), draft); }

  _opener() {
    const input = el("input", { type: "file", accept: FORMATS, style: { display: "none" } });
    input.onchange = () => { if (input.files[0]) this.onOpen(input.files[0]); input.value = ""; };
    return el("div", {}, input, el("button", { class: "add", title: `A capture to analyse: ${FORMATS.replaceAll(",", " ")}, or drop one anywhere on the page`,
      onclick: () => input.click() }, "Open a recording…"));
  }

  _analysis() {
    const an = el("div", { class: "sec" }, el("h3", {}, "Analysis"));
    const anCard = el("div", { class: "card" });
    const fine = el("details", { class: "fine" }, el("summary", {}, "fine-tune"));
    for (const p of this.analysisParams) {
      const c = control(p, this.analysis[p.name], { input: () => {}, commit: (v) => { this.analysis[p.name] = v; this.onAnalysis({ [p.name]: v }); } });
      (p.advanced ? fine : anCard).append(c);
    }
    anCard.append(fine);
    an.append(anCard);
    return an;
  }

  render() {
    const s = this.spec, r = this.recording;
    if (r) {
      const n = r.n >= 1 << 20 ? `${(r.n / (1 << 20)).toFixed(1)} M` : r.n >= 1024 ? `${Math.round(r.n / 1024)} k` : `${r.n}`;
      const card = el("div", { class: "card" },
        el("div", { class: "head" }, el("span", { class: "dot", style: { color: "#f4f1bb", background: "#f4f1bb" } }),
          el("span", { class: "name", title: r.name }, r.name)),
        el("div", { class: "doc" }, `${n} samples · ${r.power_db.toFixed(1)} dB · played in a loop` + (r.fs ? ` · fs ${r.fs}, from its name` : "")),
        el("div", { class: "doc", style: { margin: 0 } }, "No exact theory for a capture: detections are explained by what the blind estimates find (k/T, 2f₀ + k/T), and the fingerprint is measured blind."));
      this.root.replaceChildren(el("div", { class: "sec" }, el("h3", {}, "Recording"), card, this._opener()), this._analysis());
      return;
    }
    const scene = el("div", { class: "sec" }, el("h3", {}, "Scene"),
      el("div", { class: "card" }, el("div", { class: "head" }, el("span", { class: "name" }, this.preset ? this.preset.title : "Custom scene")),
        el("div", { class: "doc", style: { margin: 0 } }, this.preset ? this.preset.tagline : "Your own composition.")),
      this._opener());
    const srcSec = el("div", { class: "sec" }, el("h3", {}, "Sources", el("span", {}, `${s.sources.length}`)));
    s.sources.forEach((src, i) => srcSec.append(this._card(src, this.recipes[src.type], DOTS[i % DOTS.length], () => { s.sources.splice(i, 1); this.render(); this.emit(false); })));
    srcSec.append(this._adder("+ Add source", this.recipes, (name) => { s.sources.push(defaults(this.recipes[name])); this.render(); this.emit(false); }));
    const chSec = el("div", { class: "sec" }, el("h3", {}, "Channel"));
    (s.channel || []).forEach((op, i) => chSec.append(this._card(op, this.ops[op.type], "#a3a9b8", () => { s.channel.splice(i, 1); this.render(); this.emit(false); })));
    chSec.append(this._adder("+ Add channel effect", this.ops, (name) => { (s.channel = s.channel || []).push(defaults(this.ops[name])); this.render(); this.emit(false); }));
    const rx = el("div", { class: "sec" }, el("h3", {}, "Receiver"));
    const noiseCard = el("div", { class: `card${s.noise ? "" : " off"}` });
    const ncb = el("input", { type: "checkbox" }); ncb.checked = !!s.noise;
    ncb.onchange = () => { s.noise = ncb.checked; noiseCard.classList.toggle("off", !s.noise); this.emit(false); };
    noiseCard.append(el("div", { class: "head" }, el("span", { class: "dot", style: { color: "#6b7183", background: "#6b7183" } }), el("span", { class: "name" }, "White noise"), el("label", { class: "switch" }, ncb, el("span"))));
    noiseCard.append(control({ name: "noise_db", label: "Noise power", kind: "float", lo: -40, hi: 10, step: 0.5, unit: "dB", doc: "Total power of circular white Gaussian noise (PSD level, fs = 1)." },
      s.noise_db ?? -10, { input: (v) => { s.noise_db = v; this.emit(true); }, commit: (v) => { s.noise_db = v; this.emit(false); } }));
    const seed = el("input", { type: "number", value: s.seed ?? 0 });
    seed.onchange = () => { s.seed = parseInt(seed.value) || 0; this.emit(false); };
    noiseCard.append(el("div", { class: "row" }, el("label", { title: "Every symbol, jitter and noise sample is a deterministic function of (seed, time)." }, "Realisation seed"),
      el("div", { class: "seedrow" }, seed, el("button", { title: "New realisation", onclick: () => { s.seed = Math.floor(Math.random() * 1e6); seed.value = s.seed; this.emit(false); } }, "⚄"))));
    rx.append(noiseCard);
    this.root.replaceChildren(scene, srcSec, chSec, rx, this._analysis());
  }

  _card(obj, entry, dot, remove) {
    const card = el("div", { class: `card${obj.enabled === false ? " off" : ""}` });
    const en = el("input", { type: "checkbox" }); en.checked = obj.enabled !== false;
    en.onchange = () => { obj.enabled = en.checked; card.classList.toggle("off", !en.checked); this.emit(false); };
    card.append(el("div", { class: "head" },
      el("span", { class: "dot", style: { color: dot, background: dot } }),
      el("span", { class: "name", title: entry.doc }, entry.label),
      el("label", { class: "switch", title: "enable" }, en, el("span")),
      el("button", { class: "x", title: "remove", onclick: remove }, "×")));
    const fine = el("details", { class: "fine" }, el("summary", {}, "fine-tune"));
    for (const p of entry.params) {
      const c = control(p, obj[p.name] ?? p.default, {
        input: (v) => { obj[p.name] = v; this.emit(true); },
        commit: (v) => { obj[p.name] = v; this.emit(false); },
      });
      (p.advanced ? fine : card).append(c);
    }
    if (fine.children.length > 1) card.append(fine);
    return card;
  }

  _adder(text, registry, pick) {
    const wrap = el("div", { style: { position: "relative" } });
    const b = el("button", { class: "add" }, text);
    b.onclick = () => {
      wrap.querySelectorAll(".menu").forEach((m) => m.remove());
      const menu = el("div", { class: "menu" });
      const groups = {};
      for (const e of Object.values(registry)) (groups[e.group || ""] = groups[e.group || ""] || []).push(e);
      for (const [g, list] of Object.entries(groups)) {
        if (g && g !== "channel") menu.append(el("div", { class: "grp" }, g));
        for (const e of list) menu.append(el("button", { title: e.doc, onclick: () => { menu.remove(); pick(e.name); } }, e.label));
      }
      wrap.append(menu);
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
