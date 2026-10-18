// Time-varying moments: R_x(t,τ) = Σ_α R_x^α(τ)·e^{i2παt}, synthesised here from the cyclic
// autocorrelations so each cycle frequency can be switched on and off — Fourier synthesis of a
// periodically correlated process. Below it: the instantaneous power R(t,0) and the mean m(t).
import { lutRGB } from "./gl.js";
import { MONO } from "./plot.js";
import { clamp, el, fitCanvas, fmtA, haloText, TAU } from "./util.js";

const NT = 360;
const NC = "#ffb35c", CJ = "#59d0ff", DT = "#f4f1bb";

export class Moments {
  constructor(root) {
    this.canvas = root.querySelector("canvas");
    this.chips = root.querySelector(".chips");
    this.mode = "abs";
    this.conj = false;
    this.data = { 0: null, 1: null };
    this.on = { 0: new Set(), 1: new Set() };
    this.lines = [];
    this.img = null;
    this.off = document.createElement("canvas");
    this.t0 = 0;
    this.dirty = true;
    this.labels = { 0: {}, 1: {} };
  }

  // d: {alphas, taus:[lo,hi], period, R (Float32Array interleaved, n_alpha × n_tau)}
  set(conj, d, labels = {}) {
    const k = conj ? 1 : 0;
    const prevOn = this.on[k], prevAlphas = this.data[k]?.alphas || [];
    this.data[k] = d;
    this.labels[k] = labels;
    const same = d && prevAlphas.length === d.alphas.length && prevAlphas.every((a, i) => Math.abs(a - d.alphas[i]) < 1e-9);
    if (!same) this.on[k] = new Set(d ? d.alphas.map((a) => keyOf(a)) : []);
    else this.on[k] = prevOn;
    if (k === (this.conj ? 1 : 0)) this._chips();
    this.dirty = true;
  }

  liveR(R) {
    const d = this.data[0];
    if (!d || R.length !== d.R.length) return;
    d.R = R;
    if (!this.conj) this.dirty = true;
  }

  setKind(conj) { this.conj = conj; this._chips(); this.dirty = true; }
  setMode(m) { this.mode = m; this.dirty = true; }

  _chips() {
    const k = this.conj ? 1 : 0, d = this.data[k];
    this.chips.className = `chips${this.conj ? " cj" : ""}`;
    this.chips.replaceChildren();
    if (!d) return;
    const seen = new Set();
    const groups = [];
    for (const a of d.alphas) {
      const g = keyOf(Math.abs(a));
      if (seen.has(g)) continue;
      seen.add(g);
      groups.push(Math.abs(a));
    }
    const syn = el("button", { title: "Add the cycle frequencies one at a time", onclick: () => this._synthesize() }, "▶ synthesize");
    this.chips.append(syn);
    for (const a of groups.sort((x, y) => x - y)) {
      const keys = d.alphas.filter((b) => Math.abs(Math.abs(b) - a) < 1e-9).map(keyOf);
      const label = a < 1e-12 ? "α=0 · stationary part" : (this.labels[k][keyOf(a)] || "") + (this.labels[k][keyOf(a)] ? " · " : "") + `${this.conj ? "" : "±"}${fmtA(a)}`;
      const b = el("button", { class: keys.every((q) => this.on[k].has(q)) ? "on" : "" }, label);
      b.onclick = () => {
        const all = keys.every((q) => this.on[k].has(q));
        for (const q of keys) all ? this.on[k].delete(q) : this.on[k].add(q);
        b.classList.toggle("on", !all);
        this.dirty = true;
      };
      this.chips.append(b);
    }
  }

  _synthesize() {
    const k = this.conj ? 1 : 0, d = this.data[k];
    if (!d) return;
    const order = [...new Set(d.alphas.map((a) => Math.abs(a)))].sort((x, y) => x - y);
    this.on[k] = new Set();
    this._chips();
    order.forEach((a, i) => setTimeout(() => {
      for (const b of d.alphas) if (Math.abs(Math.abs(b) - a) < 1e-9) this.on[k].add(keyOf(b));
      this._chips(); this.dirty = true;
    }, 450 * (i + 1)));
  }

  _synth() {
    const k = this.conj ? 1 : 0, d = this.data[k];
    if (!d) { this.img = null; return; }
    const nT = d.taus[1] - d.taus[0] + 1, nA = d.alphas.length, T = 3 * d.period;
    const re = new Float32Array(NT * nT), im = new Float32Array(NT * nT);
    for (let a = 0; a < nA; a++) {
      if (!this.on[k].has(keyOf(d.alphas[a]))) continue;
      const al = d.alphas[a];
      for (let i = 0; i < NT; i++) {
        const ph = TAU * al * (i / NT) * T, c = Math.cos(ph), s = Math.sin(ph);
        for (let j = 0; j < nT; j++) {
          const rr = d.R[2 * (a * nT + j)], ri = d.R[2 * (a * nT + j) + 1];
          re[i * nT + j] += rr * c - ri * s;
          im[i * nT + j] += rr * s + ri * c;
        }
      }
    }
    let mx = 1e-12;
    for (let i = 0; i < re.length; i++) mx = Math.max(mx, Math.hypot(re[i], im[i]));
    this.img = { re, im, nT, mx, T };
    // paint
    this.off.width = NT; this.off.height = nT;
    const g = this.off.getContext("2d"), id = g.createImageData(NT, nT), px = id.data;
    const mag = lutRGB("magma"), div = lutRGB("berlin");
    for (let j = 0; j < nT; j++) for (let i = 0; i < NT; i++) {
      const q = i * nT + j, o = 4 * ((nT - 1 - j) * NT + i);
      const m = Math.hypot(re[q], im[q]) / mx;
      let r, gg, b;
      if (this.mode === "phase") {
        const h = Math.atan2(im[q], re[q]) / TAU + 0.5, v = Math.pow(m, 0.62);
        r = 255 * v * (0.5 + 0.5 * Math.cos(TAU * (h + 0.0)));
        gg = 255 * v * (0.5 + 0.5 * Math.cos(TAU * (h + 0.33)));
        b = 255 * v * (0.5 + 0.5 * Math.cos(TAU * (h + 0.67)));
      } else if (this.mode === "abs") {
        const c = Math.round(clamp(Math.pow(m, 0.8), 0, 1) * 255) * 3;
        r = mag[c]; gg = mag[c + 1]; b = mag[c + 2];
      } else {
        const c = Math.round(clamp(0.5 + 0.5 * re[q] / mx, 0, 1) * 255) * 3;
        r = div[c]; gg = div[c + 1]; b = div[c + 2];
      }
      px[o] = r; px[o + 1] = gg; px[o + 2] = b; px[o + 3] = 255;
    }
    g.putImageData(id, 0, 0);
  }

  frame(dt) {
    if (this.dirty) { this._synth(); this.dirty = false; }
    const ctx = fitCanvas(this.canvas), r = this.canvas.getBoundingClientRect();
    ctx.clearRect(0, 0, r.width, r.height);
    const k = this.conj ? 1 : 0, d = this.data[k];
    if (!d || !this.img) {
      ctx.fillStyle = "#6b7183"; ctx.font = "12px Inter, system-ui"; ctx.textAlign = "center";
      ctx.fillText(this.conj ? "No conjugate cycle frequencies detected." : "Waiting for data…", r.width / 2, r.height / 2);
      return;
    }
    const L = 40, Rr = Math.max(90, r.width * 0.2), top = 8, bot = 64;
    const W = r.width - L - Rr - 14, Hh = r.height - top - bot;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.off, L, top, W, Hh);
    ctx.strokeStyle = "rgba(255,255,255,0.12)"; ctx.strokeRect(L + 0.5, top + 0.5, W - 1, Hh - 1);
    const { nT, T } = this.img;
    const t2x = (t) => L + (t / T) * W, tau2y = (tau) => top + (1 - (tau - d.taus[0] + 0.5) / nT) * Hh;
    ctx.font = `10px ${MONO}`; ctx.fillStyle = "#7c8293"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (const tau of tauTicks(d.taus[1])) ctx.fillText(`${tau}`, L - 5, tau2y(tau));
    ctx.save(); ctx.translate(11, top + Hh / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillStyle = "#a3a9b8"; ctx.fillText("τ (lag)", 0, 0); ctx.restore();
    // period boundaries
    ctx.strokeStyle = "rgba(255,255,255,0.14)"; ctx.setLineDash([2, 4]);
    for (let p = 1; p < 3; p++) { const x = t2x(p * d.period) + 0.5; ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + Hh); ctx.stroke(); }
    ctx.setLineDash([]);
    // playhead
    this.t0 = (this.t0 + dt * d.period * 0.45) % T;
    const ti = clamp(Math.floor((this.t0 / T) * NT), 0, NT - 1), xp = t2x(this.t0);
    ctx.strokeStyle = DT; ctx.shadowColor = DT; ctx.shadowBlur = 8;
    ctx.beginPath(); ctx.moveTo(xp, top); ctx.lineTo(xp, top + Hh); ctx.stroke(); ctx.shadowBlur = 0;
    // slice R(t0, τ) on the right
    const sx0 = L + W + 14, sw = Rr - 6, col = this.conj ? CJ : NC;
    ctx.strokeStyle = "rgba(255,255,255,0.1)"; ctx.beginPath(); ctx.moveTo(sx0 + sw / 2, top); ctx.lineTo(sx0 + sw / 2, top + Hh); ctx.stroke();
    const sliceLine = (fn, color, width) => {
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
      for (let j = 0; j < nT; j++) {
        const q = ti * nT + j, x = sx0 + sw / 2 + (fn(q) / this.img.mx) * (sw / 2), y = tau2y(d.taus[0] + j);
        j ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.stroke(); ctx.lineWidth = 1;
    };
    sliceLine((q) => Math.hypot(this.img.re[q], this.img.im[q]), "rgba(255,255,255,0.35)", 1);
    sliceLine((q) => this.img.re[q], col, 1.4);
    ctx.fillStyle = "#7c8293"; ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText("R(t₀, τ)", sx0 + sw / 2, top + Hh + 4);
    // bottom strip: instantaneous power R(t, 0) and first-order mean Re m(t)
    const by = top + Hh + 20, bh = bot - 30, j0 = -d.taus[0];
    const pw = new Float32Array(NT);
    let pmn = 1e9, pmx = -1e9;
    for (let i = 0; i < NT; i++) { pw[i] = this.img.re[i * nT + j0]; pmn = Math.min(pmn, pw[i]); pmx = Math.max(pmx, pw[i]); }
    const span = Math.max(pmx - pmn, 1e-9 + Math.abs(pmx) * 0.02);
    ctx.strokeStyle = col; ctx.lineWidth = 1.3; ctx.beginPath();
    for (let i = 0; i < NT; i++) { const x = L + (i / (NT - 1)) * W, y = by + bh - ((pw[i] - pmn) / span) * bh; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    ctx.stroke(); ctx.lineWidth = 1;
    if (this.lines.length && !this.conj) {
      let mm = 1e-12;
      const mean = new Float32Array(NT);
      for (let i = 0; i < NT; i++) {
        const t = (i / NT) * T;
        let s = 0;
        for (const l of this.lines) s += l.re * Math.cos(TAU * l.f * t) - l.im * Math.sin(TAU * l.f * t);
        mean[i] = s; mm = Math.max(mm, Math.abs(s));
      }
      ctx.strokeStyle = "rgba(180,156,255,0.85)"; ctx.setLineDash([3, 2]); ctx.beginPath();
      for (let i = 0; i < NT; i++) { const x = L + (i / (NT - 1)) * W, y = by + bh / 2 - (mean[i] / mm) * (bh / 2); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.fillStyle = "#7c8293"; ctx.textAlign = "left"; ctx.textBaseline = "top";
    haloText(ctx, `power R(t,0)${this.lines.length && !this.conj ? " · ┄ mean" : ""}`, L + 4, by - 13, "#7c8293");
    ctx.textAlign = "right";
    haloText(ctx, `t → 3 × ${d.period.toFixed(1)}`, L + W, by - 13, "#7c8293");
    ctx.strokeStyle = DT; ctx.beginPath(); ctx.moveTo(xp, by); ctx.lineTo(xp, by + bh); ctx.stroke();
  }
}

const keyOf = (a) => Math.round(a * 1e9);

function tauTicks(tmax) {
  const step = tmax > 80 ? 32 : tmax > 40 ? 16 : tmax > 16 ? 8 : 4;
  const out = [];
  for (let t = -Math.floor(tmax / step) * step; t <= tmax; t += step) out.push(t);
  return out;
}
