// Time-varying moments: R_x(t,τ) = Σ_α R_x^α(τ)·e^{i2παt}, synthesised from the cyclic
// autocorrelations so each cycle frequency can be switched on and off — Fourier synthesis of a
// periodically correlated process. Below it: the instantaneous power R(t,0) and the mean m(t).
import { lutRGB } from "./gl.js";
import { MONO, SANS } from "./plot.js";
import { onThemeChange, rgba, T } from "./theme.js";
import { bindScrollFade, clamp, el, fitCanvas, fmtA, haloText, TAU } from "./util.js";

const NT = 360;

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
    this._synTimers = [];
    this._synthesizing = false;
    this._plotBox = null;
    this._scrubbing = false;
    this._hoverT = null;
    this._pinnedT = null;
    this._chipsFade = bindScrollFade(this.chips, { wheelX: true });
    this._bindScrub();
    onThemeChange(() => { this.dirty = true; });
  }

  _bindScrub() {
    const c = this.canvas;
    c.style.touchAction = "pan-y";
    let touchTap = null;
    const tFromEvent = (e) => {
      const b = this._plotBox;
      if (!b) return null;
      const r = c.getBoundingClientRect();
      const px = e.clientX - r.left, py = e.clientY - r.top;
      if (px < b.L - 6 || px > b.L + b.W + 6 || py < b.top - 4 || py > b.top + b.Hh + 4) return null;
      return clamp((px - b.L) / b.W, 0, 1) * b.spanT;
    };
    c.addEventListener("pointerdown", (e) => {
      const t = tFromEvent(e);
      if (t == null) return;
      if (e.pointerType === "touch") {
        touchTap = { id: e.pointerId, x: e.clientX, y: e.clientY, t, moved: false };
        return;
      }
      this._scrubbing = true;
      this._pinnedT = null;
      this.t0 = t;
      this._hoverT = t;
      try { c.setPointerCapture(e.pointerId); } catch { /* ignore */ }
      c.style.cursor = "ew-resize";
    });
    c.addEventListener("pointermove", (e) => {
      if (e.pointerType === "touch") {
        if (touchTap && touchTap.id === e.pointerId && Math.hypot(e.clientX - touchTap.x, e.clientY - touchTap.y) > 10) {
          touchTap.moved = true;
        }
        return;
      }
      const t = tFromEvent(e);
      if (this._scrubbing) {
        if (t != null) { this.t0 = t; this._hoverT = t; }
        return;
      }
      this._hoverT = t;
      c.style.cursor = t != null ? "ew-resize" : "default";
    });
    const endScrub = (e) => {
      if (e.pointerType === "touch") {
        if (touchTap && touchTap.id === e.pointerId && !touchTap.moved) {
          const span = this._plotBox?.spanT || 1;
          this._pinnedT = this._pinnedT != null && Math.abs(this._pinnedT - touchTap.t) < span * 0.05 ? null : touchTap.t;
          if (this._pinnedT != null) this.t0 = this._pinnedT;
        }
        touchTap = null;
        return;
      }
      this._scrubbing = false;
      c.style.cursor = this._hoverT != null ? "ew-resize" : "default";
    };
    c.addEventListener("pointerup", endScrub);
    c.addEventListener("pointercancel", () => { touchTap = null; this._scrubbing = false; this._hoverT = null; });
    c.addEventListener("lostpointercapture", () => { this._scrubbing = false; c.style.cursor = this._hoverT != null ? "ew-resize" : "default"; });
    c.addEventListener("pointerleave", () => { this._hoverT = null; if (!this._scrubbing) c.style.cursor = "default"; });
    c.addEventListener("dblclick", () => { this._pinnedT = null; this._hoverT = null; });
  }

  _cancelSynthesize() {
    for (const id of this._synTimers) clearTimeout(id);
    this._synTimers = [];
    this._synthesizing = false;
  }

  set(conj, d, labels = {}) {
    this._cancelSynthesize();
    const k = conj ? 1 : 0;
    const prevOn = this.on[k], prevAlphas = this.data[k]?.alphas || [];
    this.data[k] = d;
    this.labels[k] = labels;
    const same = d && prevAlphas.length === d.alphas.length && prevAlphas.every((a, i) => Math.abs(a - d.alphas[i]) < 1e-9);
    if (!same) {
      this.on[k] = new Set(d ? d.alphas.map((a) => keyOf(a)) : []);
      this._pinnedT = null;
    } else this.on[k] = prevOn;
    if (k === (this.conj ? 1 : 0)) this._chips();
    this.dirty = true;
  }

  liveR(R, conj = false) {
    const k = conj ? 1 : 0;
    const d = this.data[k];
    if (!d || R.length !== d.R.length) return;
    d.R = R;
    if (k === (this.conj ? 1 : 0)) this.dirty = true;
  }

  setKind(conj) { this._cancelSynthesize(); this._pinnedT = null; this.conj = conj; this._chips(); this.dirty = true; }
  setMode(m) { this.mode = m; this.dirty = true; }

  synthesize() {
    this._synthesize();
  }

  _chips() {
    const k = this.conj ? 1 : 0, d = this.data[k];
    this.chips.className = `chips${this.conj ? " cj" : ""}`;
    this.chips.replaceChildren();
    if (!d) return;
    const seen = new Set();
    const groups = [];
    for (const a of d.alphas) {
      const rep = this.conj ? a : Math.abs(a);
      const g = keyOf(rep);
      if (seen.has(g)) continue;
      seen.add(g);
      groups.push(rep);
    }
    const syn = el("button", {
      type: "button",
      class: `syn${this._synthesizing ? " act" : ""}`,
      title: "Build R(t, τ) harmonic by harmonic",
      onclick: () => this._synthesize(),
    }, this._synthesizing ? "■ stop" : "▶ synthesize");
    this.chips.append(syn);

    const allOn = d.alphas.every((a) => this.on[k].has(keyOf(a)));
    if (groups.length > 2) {
      this.chips.append(el("button", {
        type: "button",
        title: allOn ? "Keep stationary α=0 only" : "Enable all cycle frequencies",
        onclick: () => {
          this._cancelSynthesize();
          this.on[k] = allOn ? new Set(d.alphas.filter((a) => Math.abs(a) < 1e-12).map(keyOf)) : new Set(d.alphas.map(keyOf));
          this._chips(); this.dirty = true;
        },
      }, allOn ? "only α=0" : "all"));
    }

    const sortedGroups = groups.sort((x, y) => Math.abs(x) - Math.abs(y) || x - y);
    for (const a of sortedGroups) {
      const keys = d.alphas.filter((b) => Math.abs((this.conj ? b : Math.abs(b)) - a) < 1e-9).map(keyOf);
      const lab = this.labels[k][keyOf(a)] || "";
      const label = Math.abs(a) < 1e-12 ? "α=0" : (lab ? `${lab} · ${fmtA(a)}` : `${this.conj ? "" : "±"}${fmtA(a)}`);
      const b = el("button", { type: "button", class: keys.every((q) => this.on[k].has(q)) ? "on" : "" }, label);
      b.onclick = () => {
        this._cancelSynthesize();
        const all = keys.every((q) => this.on[k].has(q));
        for (const q of keys) all ? this.on[k].delete(q) : this.on[k].add(q);
        b.classList.toggle("on", !all);
        this.dirty = true;
      };
      this.chips.append(b);
    }
    this._chipsFade?.update();
  }

  _synthesize() {
    if (this._synthesizing) {
      this._cancelSynthesize();
      const k = this.conj ? 1 : 0, d = this.data[k];
      if (d) this.on[k] = new Set(d.alphas.map(keyOf));
      this._chips(); this.dirty = true;
      return;
    }
    const k = this.conj ? 1 : 0, d = this.data[k];
    if (!d) return;
    const order = [...new Set(d.alphas.map((a) => (this.conj ? a : Math.abs(a))))]
      .sort((x, y) => Math.abs(x) - Math.abs(y) || x - y);
    this._synthesizing = true;
    this.on[k] = new Set();
    this._chips(); this.dirty = true;
    order.forEach((a, i) => {
      const id = setTimeout(() => {
        for (const b of d.alphas) if (Math.abs((this.conj ? b : Math.abs(b)) - a) < 1e-9) this.on[k].add(keyOf(b));
        if (i === order.length - 1) this._synthesizing = false;
        this._chips(); this.dirty = true;
      }, 420 * (i + 1));
      this._synTimers.push(id);
    });
  }

  _synth() {
    const k = this.conj ? 1 : 0, d = this.data[k];
    if (!d) { this.img = null; return; }
    const nT = d.taus[1] - d.taus[0] + 1, nA = d.alphas.length, spanT = 3 * d.period;
    const re = new Float32Array(NT * nT), im = new Float32Array(NT * nT);
    for (let a = 0; a < nA; a++) {
      if (!this.on[k].has(keyOf(d.alphas[a]))) continue;
      const al = d.alphas[a];
      for (let i = 0; i < NT; i++) {
        const ph = TAU * al * (i / NT) * spanT, c = Math.cos(ph), s = Math.sin(ph);
        for (let j = 0; j < nT; j++) {
          const rr = d.R[2 * (a * nT + j)], ri = d.R[2 * (a * nT + j) + 1];
          re[i * nT + j] += rr * c - ri * s;
          im[i * nT + j] += rr * s + ri * c;
        }
      }
    }
    let mx = 1e-12;
    for (let i = 0; i < re.length; i++) mx = Math.max(mx, Math.hypot(re[i], im[i]));
    this.img = { re, im, nT, mx, spanT };
    this.off.width = NT; this.off.height = nT;
    const g = this.off.getContext("2d"), id = g.createImageData(NT, nT), px = id.data;
    const mag = lutRGB(T.momCmap), div = lutRGB(T.momDiv);
    for (let j = 0; j < nT; j++) for (let i = 0; i < NT; i++) {
      const q = i * nT + j, o = 4 * ((nT - 1 - j) * NT + i);
      const m = Math.hypot(re[q], im[q]) / mx;
      let r, gg, b;
      if (this.mode === "phase") {
        const h = Math.atan2(im[q], re[q]) / TAU + 0.5, v = Math.pow(m, 0.62);
        const cr = 0.5 + 0.5 * Math.cos(TAU * (h + 0.0));
        const cg = 0.5 + 0.5 * Math.cos(TAU * (h + 0.33));
        const cb = 0.5 + 0.5 * Math.cos(TAU * (h + 0.67));
        if (T.isLight) {
          r = 250 - v * (220 - 150 * cr);
          gg = 248 - v * (220 - 150 * cg);
          b = 242 - v * (220 - 150 * cb);
        } else {
          r = 255 * v * cr; gg = 255 * v * cg; b = 255 * v * cb;
        }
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

  frame(_now, dt) {
    const r = this.canvas.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return;
    if (r.bottom < -40 || r.top > window.innerHeight + 40) return;
    if (this.dirty) { this._synth(); this.dirty = false; }
    const ctx = fitCanvas(this.canvas);
    ctx.clearRect(0, 0, r.width, r.height);
    const k = this.conj ? 1 : 0, d = this.data[k];
    if (!d || !this.img) {
      if (this.conj && this.data[0]) {
        ctx.fillStyle = T.ink3; ctx.font = `12px ${SANS}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText("No conjugate cycle frequencies detected.", Math.round(r.width / 2), Math.round(r.height / 2));
      }
      return;
    }
    const L = d.taus[1] >= 100 ? 44 : 38, Rr = Math.max(76, Math.min(110, r.width * 0.21)), top = 8, bot = 58;
    const W = Math.max(40, r.width - L - Rr - 12), Hh = Math.max(40, r.height - top - bot);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.off, L, top, W, Hh);
    ctx.strokeStyle = T.axis; ctx.strokeRect(L + 0.5, top + 0.5, W - 1, Hh - 1);
    const { nT, spanT } = this.img;
    this._plotBox = { L, top, W, Hh, spanT };
    const t2x = (t) => L + (t / spanT) * W, tau2y = (tau) => top + (1 - (tau - d.taus[0] + 0.5) / nT) * Hh;
    ctx.font = `500 10.5px ${MONO}`; ctx.fillStyle = T.ink2; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (const tau of tauTicks(d.taus[1], Hh)) ctx.fillText(`${tau}`, L - 5, Math.round(tau2y(tau)));
    ctx.save(); ctx.translate(11, Math.round(top + Hh / 2)); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillStyle = T.ink2; ctx.fillText("τ", 0, 0); ctx.restore();
    // period boundaries
    ctx.strokeStyle = T.axis; ctx.setLineDash([2, 4]);
    for (let p = 1; p < 3; p++) { const x = t2x(p * d.period) + 0.5; ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, top + Hh); ctx.stroke(); }
    ctx.setLineDash([]);
    // smooth playhead (pauses when scrubbing/hovering/pinned so user can inspect R(t0, τ))
    if (this._pinnedT != null) this.t0 = this._pinnedT % spanT;
    else if (this._hoverT != null && !this._scrubbing) this.t0 = this._hoverT % spanT;
    else if (!this._scrubbing) this.t0 = (this.t0 + dt * d.period * 0.45) % spanT;
    const ti = clamp(Math.floor((this.t0 / spanT) * NT), 0, NT - 1), xp = t2x(this.t0);
    ctx.strokeStyle = T.detect;
    if (!T.isLight) { ctx.shadowColor = T.detect; ctx.shadowBlur = 7; }
    ctx.beginPath(); ctx.moveTo(xp, top); ctx.lineTo(xp, top + Hh); ctx.stroke(); ctx.shadowBlur = 0;
    // slice R(t0, τ) on the right
    const sx0 = L + W + 10, sw = Rr - 6, col = this.conj ? T.conj : T.nc;
    ctx.strokeStyle = T.subtle; ctx.beginPath(); ctx.moveTo(sx0 + sw / 2, top); ctx.lineTo(sx0 + sw / 2, top + Hh); ctx.stroke();
    const sliceLine = (fn, color, width) => {
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
      for (let j = 0; j < nT; j++) {
        const q = ti * nT + j, x = sx0 + sw / 2 + (fn(q) / this.img.mx) * (sw / 2), y = tau2y(d.taus[0] + j);
        j ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.stroke(); ctx.lineWidth = 1;
    };
    sliceLine((q) => Math.hypot(this.img.re[q], this.img.im[q]), rgba(T.ink, 0.34), 1);
    sliceLine((q) => this.img.re[q], col, 1.4);
    ctx.fillStyle = T.ink3; ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText(this.conj ? "Rx*(t₀,τ)" : "R(t₀,τ)", sx0 + sw / 2, top + Hh + 4);
    // bottom strip: instantaneous power R(t, 0) and first-order mean Re m(t)
    const by = top + Hh + 18, bh = Math.max(16, bot - 24), j0 = -d.taus[0];
    const pw = new Float32Array(NT);
    let pmn = 1e9, pmx = -1e9;
    for (let i = 0; i < NT; i++) { pw[i] = this.img.re[i * nT + j0]; pmn = Math.min(pmn, pw[i]); pmx = Math.max(pmx, pw[i]); }
    const span = Math.max(pmx - pmn, 1e-9 + Math.abs(pmx) * 0.02);
    ctx.strokeStyle = col; ctx.lineWidth = 1.35; ctx.beginPath();
    for (let i = 0; i < NT; i++) { const x = L + (i / (NT - 1)) * W, y = by + bh - ((pw[i] - pmn) / span) * bh; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    ctx.stroke(); ctx.lineWidth = 1;
    const hasMean = this.lines.length && !this.conj;
    if (hasMean) {
      let mm = 1e-12;
      const mean = new Float32Array(NT);
      for (let i = 0; i < NT; i++) {
        const t = (i / NT) * spanT;
        let s = 0;
        for (const l of this.lines) s += l.re * Math.cos(TAU * l.f * t) - l.im * Math.sin(TAU * l.f * t);
        mean[i] = s; mm = Math.max(mm, Math.abs(s));
      }
      ctx.strokeStyle = rgba(T.theory, 0.88); ctx.setLineDash([3, 2]); ctx.beginPath();
      for (let i = 0; i < NT; i++) { const x = L + (i / (NT - 1)) * W, y = by + bh / 2 - (mean[i] / mm) * (bh / 2); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke(); ctx.setLineDash([]);
    }
    // Non-overlapping labels: measure both and only show right label if clear gap exists
    ctx.font = `500 10.5px ${MONO}`;
    const leftTxt = this.conj ? "Re Rx*(t,0)" : (hasMean ? "R(t,0) · ┄ m(t)" : "R(t,0)");
    const rightTxt = `3T = ${(3 * d.period).toFixed(1)}`;
    ctx.textAlign = "left"; ctx.textBaseline = "top";
    haloText(ctx, leftTxt, L + 2, top + Hh + 4, T.ink2);
    if (ctx.measureText(leftTxt).width + ctx.measureText(rightTxt).width + 12 < W) {
      ctx.textAlign = "right";
      haloText(ctx, rightTxt, L + W - 2, top + Hh + 4, T.ink2);
    }
    ctx.strokeStyle = T.detect; ctx.beginPath(); ctx.moveTo(xp, by); ctx.lineTo(xp, by + bh); ctx.stroke();
  }
}

const keyOf = (a) => Math.round(a * 1e9);

function tauTicks(tmax, availH = 180) {
  const maxTicks = Math.max(3, Math.floor(availH / 22));
  let step = tmax > 80 ? 32 : tmax > 40 ? 16 : tmax > 16 ? 8 : 4;
  while (2 * Math.floor(tmax / step) + 1 > maxTicks && step < tmax) step *= 2;
  const out = [];
  for (let t = -Math.floor(tmax / step) * step; t <= tmax; t += step) out.push(t);
  return out;
}
