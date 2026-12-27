// The analytic panels: cycle-domain profile, α-slice (with ±2σ Welch confidence band),
// higher-order fingerprint (with blind/candidate readouts & hover inspection), and sub-band probe.
import { Axes, ease, MONO, SANS } from "./plot.js";
import { rgba, T } from "./theme.js";
import { clamp, cmags, el, fitCanvas, fmtA, fmtF, haloText, placeTip } from "./util.js";

const kindColor = (conj) => (conj ? T.conj : T.nc);

// ---------------------------------------------------------------------------- cycle profile
export class CycleProfile {
  constructor(root, { onPick }) {
    this.canvas = root.querySelector("canvas");
    this.tip = root.querySelector(".tip");
    this.ax = new Axes(this.canvas, { l: 38, r: 12, t: 12, b: 28 });
    this.onPick = onPick;
    this.data = null;
    this.conj = false;
    this.sel = null;
    this.hover = null;
    this.canvas.addEventListener("pointermove", (e) => {
      if (e.pointerType === "touch") return;
      const r = this.canvas.getBoundingClientRect();
      this.hover = [e.clientX - r.left, e.clientY - r.top];
    });
    this.canvas.addEventListener("pointerleave", () => { this.hover = null; this.tip.style.opacity = 0; });
    this.canvas.addEventListener("pointercancel", () => { this.hover = null; this.tip.style.opacity = 0; });
    this.canvas.addEventListener("click", (e) => {
      const r = this.canvas.getBoundingClientRect(), px = e.clientX - r.left;
      if (!this.data || !this.ax.inside(px, e.clientY - r.top)) return;
      let a = this.ax.invX(px);
      const conj = this.conj;
      const dets = conj ? this.data.dC : this.data.dN;
      const snap = dets.reduce((b, d) => (Math.abs(d.alpha - a) < Math.abs((b?.alpha ?? 1e9) - a) ? d : b), null);
      const isCoarse = window.matchMedia?.("(pointer: coarse)").matches;
      const span = this.ax.x[1] - this.ax.x[0];
      const tol = isCoarse ? Math.max(0.055 * span, (22 / Math.max(100, this.ax.R.w)) * span) : 0.018 * span;
      if (snap && Math.abs(snap.alpha - a) < tol) {
        this.onPick({ alpha: snap.alpha, conj, f: snap.f });
      } else {
        this.onPick({ alpha: a, conj });
      }
      if (isCoarse) { this.hover = null; this.tip.style.opacity = 0; }
    });
  }

  set(d) {
    this.data = d;
    this._ver = (this._ver || 0) + 1;
    if (!this.dispN || this.dispN.length !== d.nc.length) this.dispN = Float32Array.from(d.nc);
    if (!this.dispC || this.dispC.length !== d.c.length) this.dispC = Float32Array.from(d.c);
  }

  frame(_now, dt) {
    const d = this.data, ax = this.ax;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    if (!d) { ax.begin(); return; }
    const k = 1 - Math.exp(-dt * 12);
    const moved = ease(this.dispN, d.nc, k) | ease(this.dispC, d.c, k);
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const drawKey = `${T.id}:${dpr}:${this._ver}:${Math.round(rect.width)}x${Math.round(rect.height)}:${this.conj}:${this.sel?.alpha}:${this.sel?.conj}:${this.hover ? this.hover[0].toFixed(0) + "," + this.hover[1].toFixed(0) : ""}`;
    if (!moved && drawKey === this._lastDraw) return;
    this._lastDraw = drawKey;
    const ctx = ax.begin();
    const amax = d.amax, conj = this.conj;
    ax.x = conj ? [-amax, amax] : [0, amax];
    const peak = (arr, lo, hi, from) => {
      let m = 0;
      const n = arr.length;
      for (let i = 0; i < n; i++) {
        const a = from + ((i + 0.5) / n) * (hi - from);
        if (a < lo || a > hi || (!conj && a < 0.004 * amax + 2 / d.n)) continue;
        if (arr[i] > m) m = arr[i];
      }
      return m;
    };
    const top = Math.max(peak(this.dispN, ax.x[0], ax.x[1], 0), peak(this.dispC, ax.x[0], ax.x[1], -amax),
      ...(conj ? d.tC : d.tN).map((t) => t.strength), 0.15);
    ax.y = [0, Math.min(1.04, top * 1.16)];
    ax.axes({ xfmt: (v) => fmtTickA(v), yfmt: (v) => v.toFixed(v < 0.1 ? 2 : 1), xlabel: "α" });
    const series = (arr, lo, hi, color, bright) => {
      const n = arr.length, xs = new Float32Array(n);
      for (let i = 0; i < n; i++) xs[i] = lo + ((i + 0.5) / n) * (hi - lo);
      ax.line(xs, arr, { color: rgba(color, bright ? 0.95 : 0.3), width: bright ? 1.35 : 1, fill: bright ? rgba(color, 0.2) : null });
    };
    series(this.dispC, -amax, amax, T.conj, conj);
    series(this.dispN, 0, amax, T.nc, !conj);
    const placed = [];
    const th = conj ? d.thC : d.thN;
    if (th && th < ax.y[1]) {
      ax.hline(th, rgba(T.danger, 0.55), [2, 4]);
      ctx.font = `500 10.5px ${MONO}`; ctx.fillStyle = rgba(T.danger, 0.9); ctx.textAlign = "right"; ctx.textBaseline = "bottom";
      const guideTxt = "H₀ guide";
      const guideY = Math.round(ax.Y(th) - 2);
      ctx.fillText(guideTxt, Math.round(ax.R.x + ax.R.w - 2), guideY);
      const gw = ctx.measureText(guideTxt).width + 8;
      placed.push({ x: ax.R.x + ax.R.w - 2 - gw / 2, y: guideY - 4, w: gw });
    }
    ax.clip((c) => {
      const thr = 0.8 * ((conj ? d.thC : d.thN) || 0);
      for (const t of conj ? d.tC : d.tN) {
        if (t.alpha < ax.x[0] || t.alpha > ax.x[1] || t.strength < thr) continue;
        const x = ax.X(t.alpha), y = ax.Y(Math.min(t.strength, ax.y[1]));
        c.fillStyle = rgba(T.theory, 0.94); c.beginPath(); c.moveTo(x, y - 4); c.lineTo(x + 3.5, y); c.lineTo(x, y + 4); c.lineTo(x - 3.5, y); c.fill();
      }
    });
    const dets = (conj ? d.dC : d.dN).filter((q) => q.alpha >= ax.x[0] && q.alpha <= ax.x[1]);
    ctx.font = `500 10.5px ${MONO}`;
    const hits = (x, ty, w) => placed.some((p) => Math.abs(p.x - x) < (p.w + w) / 2 && Math.abs(p.y - ty) < 12);
    for (const q of [...dets].sort((a, b) => b.strength - a.strength)) {
      const x = ax.X(q.alpha), y = ax.Y(Math.min(q.strength, ax.y[1]));
      ctx.fillStyle = T.detect; ctx.beginPath(); ctx.arc(x, y, 2.7, 0, Math.PI * 2); ctx.fill();
      const fit = (text) => {
        const w = ctx.measureText(text).width + 8;
        const cx = clamp(x, ax.R.x + w / 2, ax.R.x + ax.R.w - w / 2);
        for (let ty = y - 9, tries = 0; tries < 4; tries++, ty -= 12) if (!hits(cx, ty, w)) return { text, w, cx, ty };
        return null;
      };
      const full = q.label ? (d.multi ? q.label : q.label.replace(/^[^·]*·/, "")) : fmtA(q.alpha);
      const side = full.match(/[+-]\d+\/P$/);
      const spot = fit(full) || (side && fit(side[0]));
      if (!spot || spot.ty < ax.R.y + 4 || placed.length > 9) continue;
      const { text, w, cx, ty } = spot;
      placed.push({ x: cx, y: ty, w });
      ctx.textAlign = "center"; ctx.textBaseline = "bottom";
      haloText(ctx, text, cx, ty + 4, q.label ? T.detect : T.ink2);
    }
    if (this.sel && this.sel.conj === conj) ax.vline(this.sel.alpha, rgba(T.detect, 0.65));
    this._hover();
  }

  _hover() {
    const h = this.hover, d = this.data;
    if (!h || !d || !this.ax.inside(h[0], h[1])) { this.tip.style.opacity = 0; return; }
    const a = this.ax.invX(h[0]);
    const arr = this.conj ? this.dispC : this.dispN, lo = this.conj ? -d.amax : 0;
    const i = clamp(Math.floor(((a - lo) / (d.amax - lo)) * arr.length), 0, arr.length - 1);
    const dets = this.conj ? d.dC : d.dN;
    const near = dets.reduce((b, q) => (Math.abs(q.alpha - a) < Math.abs((b?.alpha ?? 1e9) - a) ? q : b), null);
    const tol = 0.02 * (this.ax.x[1] - this.ax.x[0]);
    this.ax.vline(a, T.cursor, [1, 3]);
    this.tip.innerHTML = `<div><b>α</b> ${fmtA(a)}</div><div class="dim">max<sub>f</sub> |C| ${arr[i].toFixed(3)}</div>` +
      (near && Math.abs(near.alpha - a) < tol && near.label ? `<div class="th">${near.label} (click)</div>` : "");
    placeTip(this.tip, h[0], h[1], this.ax.W, this.ax.H);
    this.tip.style.opacity = 1;
  }
}

// ---------------------------------------------------------------------------- α-slice and fingerprint
export class SidePanel {
  constructor(root, { onPickF = null } = {}) {
    this.canvas = root.querySelector("canvas");
    this.tip = root.querySelector(".tip");
    this.metaEl = root.querySelector("#side2-meta");
    this.onPickF = onPickF;
    this.ax = new Axes(this.canvas, { l: 40, r: 12, t: 10, b: 28 });
    this.tab = "slice";
    this.q = "C";
    this.slice = null;
    this.hos = null;
    this.hosLoading = false;
    this.fs = null;
    this.hover = null;
    this._touchPinned = false;
    this._metaKey = "";
    this.canvas.addEventListener("pointermove", (e) => {
      if (e.pointerType === "touch") return;
      this._touchPinned = false;
      const r = this.canvas.getBoundingClientRect();
      this.hover = [e.clientX - r.left, e.clientY - r.top];
      this.canvas.style.cursor = this.tab === "slice" && this.onPickF && this.ax.inside(this.hover[0], this.hover[1]) ? "crosshair" : "default";
    });
    this.canvas.addEventListener("pointerleave", () => { if (!this._touchPinned) { this.hover = null; this.tip.style.opacity = 0; } });
    this.canvas.addEventListener("pointercancel", () => { this._touchPinned = false; this.hover = null; this.tip.style.opacity = 0; });
    this.canvas.addEventListener("click", (e) => {
      const r = this.canvas.getBoundingClientRect();
      const px = e.clientX - r.left, py = e.clientY - r.top;
      if (!window.matchMedia?.("(pointer: coarse)").matches) {
        if (this.tab === "slice" && this.slice && this.onPickF && this.ax.inside(px, py)) {
          this.onPickF(clamp(this.ax.invX(px), -0.5, 0.5));
        }
        return;
      }
      if (this._touchPinned && this.hover && Math.hypot(this.hover[0] - px, this.hover[1] - py) < 22) {
        this._touchPinned = false;
        this.hover = null;
        this.tip.style.opacity = 0;
      } else if (this.ax.inside(px, py)) {
        this._touchPinned = true;
        this.hover = [px, py];
      } else {
        this._touchPinned = false;
        this.hover = null;
        this.tip.style.opacity = 0;
      }
    });
    document.addEventListener("pointerdown", (e) => {
      if (this._touchPinned && !root.contains(e.target)) {
        this._touchPinned = false;
        this.hover = null;
        this.tip.style.opacity = 0;
      }
    });
  }

  _renderMeta() {
    if (!this.metaEl) return;
    if (this.tab === "slice") {
      const s = this.slice;
      const key = s ? `s:${s.conj}:${s.sel.alpha}:${s.label || ""}:${!!s.Ct}:${!!s.E}:${this.q}` : "s:none";
      if (key === this._metaKey) return;
      this._metaKey = key;
      if (!s) { this.metaEl.replaceChildren(); return; }
      const left = el("div", { class: "meta-group" },
        el("span", { class: `meta-tag ${s.conj ? "cj" : "nc"}` }, `${s.conj ? "conj " : ""}α = ${fmtA(s.sel.alpha)}`),
        s.label ? el("span", { class: "meta-tag th" }, s.label) : null,
      );
      const right = el("div", { class: "meta-group" },
        el("span", { class: "meta-tag dim" }, el("i", { class: `sw-line ${s.conj ? "cj" : "nc"}` }), s.E ? "est ± 2σ" : "est"),
        s.Ct ? el("span", { class: "meta-tag th" }, el("i", { class: "sw-dash" }), "theory") : el("span", { class: "meta-tag dim" }, "no feature"),
      );
      this.metaEl.replaceChildren(left, right);
    } else {
      const h = this.hos;
      const key = h ? `h:${h.tag}:${h.f0}:${h.rate}:${h.order}:${h.carrier_stat}:${this.fs}:${h.others?.length || 0}:${h.candidates?.length || 0}` : `h:none:${this.hosLoading}`;
      if (key === this._metaKey) return;
      this._metaKey = key;
      if (!h) { this.metaEl.replaceChildren(); return; }
      const sup = "⁰¹²³⁴⁵⁶⁷⁸"[h.order] || h.order;
      const lam = h.carrier_stat ? (h.carrier_stat < 1e4 ? h.carrier_stat.toFixed(0) : h.carrier_stat.toExponential(0)) : "";
      const tipDetail = [
        `Normalized |C(n,m)|^(2/n) / P`,
        `Blind: f₀ = ${h.f0.toFixed(5)}, 1/T = ${h.rate.toFixed(5)} (x^${h.order}${lam ? `, λ = ${lam}` : ""})`,
        h.true_f0 != null ? `Truth: f₀ = ${h.true_f0.toFixed(5)}, 1/T = ${h.true_rate.toFixed(5)}` : null,
      ].filter(Boolean).join("\n");
      const left = el("div", { class: "meta-group", title: tipDetail },
        el("span", { class: "meta-badge" }, h.tag),
        el("span", { class: "meta-tag" }, `f₀ ${h.f0.toFixed(4)}`),
        el("span", { class: "meta-tag" }, `1/T ${h.rate.toFixed(4)}`),
        this.fs ? el("span", { class: "meta-tag dt" }, `${hz(h.rate * this.fs)}`) : el("span", { class: "meta-tag dim" }, `x${sup}`),
      );
      const extras = [];
      if (h.others?.length) {
        for (let i = 0; i < h.others.length; i++) {
          const o = h.others[i];
          const rt = o.rate != null ? o.rate.toFixed(4) : "—";
          extras.push(el("span", { class: "meta-tag dt", title: `Signal #${i + 2}: f₀=${o.f0.toFixed(5)}, 1/T=${rt} (x^${o.order})` },
            `#${i + 2} ${o.f0.toFixed(3)} · ${rt}`));
        }
      }
      if (h.candidates?.length) {
        for (const c of h.candidates) {
          const rt = c.rate != null ? c.rate.toFixed(4) : "—";
          extras.push(el("span", { class: "meta-tag cand", title: `Hypothesis (${c.why}): f₀=${c.f0.toFixed(5)}, 1/T=${rt}, x^${c.order}, λ=${c.carrier_stat?.toFixed?.(0) || ""}` },
            `? ${c.f0.toFixed(3)} · ${rt}`));
        }
      }
      const right = el("div", { class: "meta-group" }, ...extras,
        el("span", { class: "meta-tag dim" }, el("i", { class: "sw-bar" }), "est±se"),
        el("span", { class: "meta-tag th" }, el("i", { class: "sw-tick" }), "th"),
      );
      this.metaEl.replaceChildren(left, right);
    }
  }

  frame(now = performance.now()) {
    this._renderMeta();
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    const ref = this.tab === "slice" ? this.slice : this.hos;
    const animatingLoad = this.tab === "hos" && !this.hos && this.hosLoading;
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const key = `${T.id}:${dpr}:${this.tab}:${this.q}:${Math.round(rect.width)}x${Math.round(rect.height)}:${this.hosLoading}:${this.hover ? this.hover[0].toFixed(0) + "," + this.hover[1].toFixed(0) : ""}`;
    if (!animatingLoad && key === this._lastKey && ref === this._lastRef) return;
    this._lastKey = key;
    this._lastRef = ref;
    if (this.tab === "slice") this._slice();
    else this._hos(now);
  }

  _slice() {
    const ax = this.ax, ctx = ax.begin(), s = this.slice;
    if (!s) { this.tip.style.opacity = 0; return; }
    const conj = s.conj, col = kindColor(conj);
    ax.x = [-0.5, 0.5];
    const n = s.f.length;
    const smag = cmags(s.S);
    const cmag = cmags(s.C);
    let est, th, loBand = null, hiBand = null;
    if (this.q === "C") {
      est = cmag;
      th = s.Ct ? cmags(s.Ct) : null;
      if (s.E) {
        loBand = new Float32Array(n);
        hiBand = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          const bp = Math.max(0, 1 - cmag[i] * cmag[i]);
          const sc = smag[i] > 1e-12 ? (cmag[i] / smag[i]) * s.E[i] * Math.SQRT2 * bp : 0;
          loBand[i] = Math.max(0, cmag[i] - sc);
          hiBand[i] = Math.min(1.02, cmag[i] + sc);
        }
      }
      const m = Math.max(...est, ...(th || [0]), 0.1);
      ax.y = [0, Math.min(1.04, m * 1.15)];
    } else {
      const toDb = (a) => Float32Array.from(a, (v) => 10 * Math.log10(v + 1e-12));
      est = toDb(smag);
      th = s.St ? toDb(cmags(s.St)) : null;
      if (s.E) {
        loBand = new Float32Array(n);
        hiBand = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          loBand[i] = 10 * Math.log10(Math.max(smag[i] - 2 * s.E[i], 1e-12));
          hiBand[i] = 10 * Math.log10(smag[i] + 2 * s.E[i] + 1e-12);
        }
      }
      const m = Math.max(...est);
      ax.y = [m - 45, m + 4];
    }
    ax.axes({ xfmt: (v) => v.toFixed(1), yfmt: (v) => (this.q === "C" ? v.toFixed(v < 0.1 ? 2 : 1) : v.toFixed(0)), xlabel: "f" });
    // ±2σ Welch confidence ribbon
    if (loBand && hiBand) {
      ax.clip((c) => {
        c.fillStyle = rgba(col, 0.14);
        c.beginPath();
        for (let i = 0; i < n; i++) { const x = ax.X(s.f[i]), y = ax.Y(hiBand[i]); i ? c.lineTo(x, y) : c.moveTo(x, y); }
        for (let i = n - 1; i >= 0; i--) c.lineTo(ax.X(s.f[i]), ax.Y(loBand[i]));
        c.closePath();
        c.fill();
      });
    }
    ax.line(s.f, est, { color: col, width: 1.4, fill: loBand ? null : rgba(col, 0.16), n });
    if (th) ax.line(s.f, th, { color: T.theory, width: 1.35, dash: [4, 3], n });
    ax.vline(s.sel.f, rgba(T.detect, 0.65));

    // Hover readout
    const h = this.hover;
    if (h && ax.inside(h[0], h[1])) {
      const f = ax.invX(h[0]);
      const idx = clamp(Math.round(((f - s.f[0]) / (s.f[n - 1] - s.f[0])) * (n - 1)), 0, n - 1);
      ax.vline(s.f[idx], T.cursor, [1, 3]);
      const valStr = this.q === "C" ? `|C| ${est[idx].toFixed(3)}` : `|S| ${est[idx].toFixed(1)} dB`;
      const coh2s = s.E && smag[idx] > 1e-12 ? (cmag[idx] / smag[idx]) * s.E[idx] * Math.SQRT2 * Math.max(0, 1 - cmag[idx] * cmag[idx]) : 0;
      const errStr = s.E ? (this.q === "C" ? ` ± ${coh2s.toFixed(3)}` : ` (±2σ)`) : "";
      const thStr = th ? `<div class="th">theory ${this.q === "C" ? th[idx].toFixed(3) : `${th[idx].toFixed(1)} dB`}</div>` : "";
      this.tip.innerHTML = `<div><b>f</b> ${fmtF(s.f[idx])}</div><div class="dim">${valStr}${errStr}</div>${thStr}`;
      placeTip(this.tip, h[0], h[1], ax.W, ax.H);
      this.tip.style.opacity = 1;
    } else {
      this.tip.style.opacity = 0;
    }
  }

  _hos(now = performance.now()) {
    const ax = this.ax, ctx = ax.begin(), h = this.hos;
    if (!h) {
      this.tip.style.opacity = 0;
      if (document.getElementById("stage")?.classList.contains("is-booting")) return;
      ctx.fillStyle = T.ink3; ctx.font = `12px ${SANS}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      const msg = this.hosLoading
        ? "Estimating carrier, symbol rate & higher-order cumulants…"
        : "No single-carrier blind fingerprint (stationary, OFDM, or non-PAM).";
      const maxW = Math.max(120, ax.W - 28);
      let bottomY = ax.H / 2 + 8;
      if (ctx.measureText(msg).width <= maxW) {
        ctx.fillText(msg, ax.W / 2, ax.H / 2 - (this.hosLoading ? 8 : 0));
        bottomY = ax.H / 2 + 8;
      } else {
        const words = msg.split(" ");
        const lines = [];
        let cur = "";
        for (const w of words) {
          const test = cur ? `${cur} ${w}` : w;
          if (cur && ctx.measureText(test).width > maxW) { lines.push(cur); cur = w; }
          else cur = test;
        }
        if (cur) lines.push(cur);
        const lh = 17, y0 = ax.H / 2 - ((lines.length - 1) * lh) / 2 - (this.hosLoading ? 8 : 0);
        lines.forEach((ln, i) => ctx.fillText(ln, ax.W / 2, y0 + i * lh));
        bottomY = y0 + (lines.length - 1) * lh + 16;
      }
      if (this.hosLoading) {
        const bw = Math.min(120, ax.W * 0.36), bx = (ax.W - bw) / 2, by = bottomY + 5;
        ctx.fillStyle = T.subtle;
        ctx.fillRect(bx, by, bw, 2);
        const phase = (now * 0.0012) % 1;
        const segW = bw * 0.42;
        const sx = bx + phase * (bw + segW) - segW;
        const g = ctx.createLinearGradient(sx, 0, sx + segW, 0);
        g.addColorStop(0, "transparent");
        g.addColorStop(0.45, T.nc);
        g.addColorStop(0.7, T.theory);
        g.addColorStop(1, "transparent");
        ctx.save();
        ctx.beginPath(); ctx.rect(bx, by, bw, 2); ctx.clip();
        ctx.fillStyle = g;
        ctx.fillRect(sx, by, segW, 2);
        ctx.restore();
      }
      return;
    }
    const rows = h.rows.filter((r) => r.k === 0);
    const warp = (v, n) => Math.pow(Math.max(v, 0), 2 / n);
    const ymax = Math.max(1.2, ...rows.map((r) => warp(r.est + r.se, r.n)), ...rows.map((r) => (r.theory ? warp(r.theory, r.n) : 0))) * 1.1;
    ax.x = [-0.5, rows.length - 0.5];
    ax.y = [0, ymax];
    ax.axes({ xt: [], yfmt: (v) => v.toFixed(1), grid: true });
    const R = ax.R, bw = (R.w / rows.length) * 0.44;
    let hovered = null;
    rows.forEach((r, i) => {
      const x = ax.X(i), col = T.orders[r.n] || T.conj;
      const y0 = ax.Y(0), y = ax.Y(warp(r.est, r.n));
      const isHov = this.hover && Math.abs(this.hover[0] - x) < (R.w / rows.length) * 0.48 && this.ax.inside(this.hover[0], this.hover[1]);
      if (isHov) hovered = { r, x, y };
      const g = ctx.createLinearGradient(0, y, 0, y0);
      g.addColorStop(0, rgba(col, isHov ? 1.0 : 0.92)); g.addColorStop(1, rgba(col, isHov ? 0.42 : (T.isLight ? 0.35 : 0.22)));
      ctx.fillStyle = g; ctx.fillRect(x - bw / 2, y, bw, y0 - y);
      const lo = ax.Y(warp(Math.max(r.est - r.se, 0), r.n)), hi = ax.Y(Math.min(warp(r.est + r.se, r.n), ymax));
      ctx.strokeStyle = T.errBar; ctx.beginPath(); ctx.moveTo(x, lo); ctx.lineTo(x, hi); ctx.moveTo(x - 3, hi); ctx.lineTo(x + 3, hi); ctx.moveTo(x - 3, lo); ctx.lineTo(x + 3, lo); ctx.stroke();
      if (r.theory != null) {
        const ty = ax.Y(warp(r.theory, r.n));
        ctx.strokeStyle = T.theory; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(x - bw / 2 - 4, ty); ctx.lineTo(x + bw / 2 + 4, ty); ctx.stroke(); ctx.lineWidth = 1;
      }
      ctx.fillStyle = isHov ? T.ink : T.ink2; ctx.font = `500 11px ${MONO}`; ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(`${r.n},${r.m}`, Math.round(x), Math.round(R.y + R.h + 5));
    });
    if (hovered) {
      const { r } = hovered;
      const wEst = warp(r.est, r.n);
      const z = r.theory != null && r.se > 0 ? Math.abs(r.est - r.theory) / r.se : null;
      this.tip.innerHTML = `<div><b>C(${r.n}, ${r.m})</b> · α ${fmtA(r.alpha)}</div>` +
        `<div class="dim">warped ${wEst.toFixed(3)} · raw ${r.est.toFixed(3)} ± ${r.se.toFixed(3)}</div>` +
        (r.theory != null ? `<div class="th">theory ${warp(r.theory, r.n).toFixed(3)} (raw ${r.theory.toFixed(3)}${z != null ? `, ${z.toFixed(1)}σ` : ""})</div>` : "");
      placeTip(this.tip, this.hover[0], this.hover[1], ax.W, ax.H);
      this.tip.style.opacity = 1;
    } else {
      this.tip.style.opacity = 0;
    }
  }
}

// ---------------------------------------------------------------------------- sub-band probe
export class Probe {
  constructor(root) {
    this.canvas = root.querySelector("canvas");
    this.topEl = root.querySelector("#probe-top");
    this.botEl = root.querySelector("#probe-bot");
    this.pts = new Float32Array(0);
    this.n = 0;
    this.trail = [];
    this.mean = [0, 0];
    this.disp = [0, 0];
    this.count = 0;
    this.meta = null;
    this.reveal = 0;
    this._lastHud = "";
  }

  resetLive() {
    this.pts = new Float32Array(0);
    this.n = 0;
    this.trail = [];
    this.mean = [0, 0];
    this.disp = [0, 0];
    this.count = 0;
    this.reveal = 1e9;
  }

  set(meta, z, mean) {
    this.meta = meta;
    this.pts = Float32Array.from(z);
    this.n = z.length / 2;
    this.trail = [];
    for (let i = 0; i < mean.length / 2; i += Math.max(1, Math.floor(mean.length / 2 / 400))) this.trail.push([mean[2 * i], mean[2 * i + 1]]);
    this.mean = [mean[mean.length - 2], mean[mean.length - 1]];
    this.disp = [0, 0];
    this.count = meta.probe.count;
    this.reveal = 0;
  }

  push(z, mean, count) {
    const cap = 6000, add = z.length / 2;
    const merged = new Float32Array(Math.min(cap, this.n + add) * 2);
    const keep = Math.min(this.n, cap - add);
    merged.set(this.pts.subarray((this.n - keep) * 2, this.n * 2), 0);
    merged.set(z.subarray(Math.max(0, (add - cap) * 2)), keep * 2);
    this.pts = merged; this.n = merged.length / 2;
    this.mean = [mean[0], mean[1]];
    this.trail.push([mean[0], mean[1]]);
    if (this.trail.length > 600) this.trail.shift();
    this.count = count;
    this.reveal = 1e9;
  }

  frame(_now, dt) {
    const m = this.meta;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    if (!m) { fitCanvas(this.canvas); return; }
    const revDone = this.reveal >= this.n;
    const dispDone = revDone && Math.hypot(this.mean[0] - this.disp[0], this.mean[1] - this.disp[1]) < 1e-4;
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const drawKey = `${T.id}:${dpr}:${Math.round(rect.width)}x${Math.round(rect.height)}:${this.count}:${m.f1}:${m.f2}:${m.conj}:${m.coherence}`;
    if (dispDone && drawKey === this._lastDraw) return;
    this._lastDraw = drawKey;
    const ctx = fitCanvas(this.canvas), r = rect;
    ctx.clearRect(0, 0, r.width, r.height);
    const conj = m.conj, col = kindColor(conj);
    const cx = r.width / 2, cy = r.height / 2, rad = Math.min(r.width, r.height) * 0.44;
    const S = (re, im) => [cx + (re / 1.1) * rad, cy - (im / 1.1) * rad];
    // polar grid
    ctx.strokeStyle = T.subtle;
    for (const q of [0.25, 0.5, 0.75]) { ctx.beginPath(); ctx.arc(cx, cy, (q / 1.1) * rad, 0, Math.PI * 2); ctx.stroke(); }
    ctx.strokeStyle = T.hairline;
    ctx.beginPath(); ctx.arc(cx, cy, rad / 1.1, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = T.subtle;
    ctx.beginPath(); ctx.moveTo(cx - rad, cy); ctx.lineTo(cx + rad, cy); ctx.moveTo(cx, cy - rad); ctx.lineTo(cx, cy + rad); ctx.stroke();

    // progressive scatter reveal (smooth ~1.1 s convergence after a new selection!)
    this.reveal = Math.min(this.n, (this.reveal || 0) + dt * Math.max(450, this.n / 1.15));
    const shown = Math.floor(this.reveal);
    ctx.globalCompositeOperation = T.isLight ? "source-over" : "lighter";
    ctx.fillStyle = rgba(col, Math.min(T.isLight ? 0.42 : 0.48, (T.isLight ? 0.14 : 0.11) + 55 / Math.max(55, shown)));
    for (let i = 0; i < shown; i++) {
      const [x, y] = S(this.pts[2 * i], this.pts[2 * i + 1]);
      if (x < 0 || y < 0 || x > r.width || y > r.height) continue;
      ctx.fillRect(x - 1.1, y - 1.1, 2.2, 2.2);
    }
    ctx.globalCompositeOperation = "source-over";
    // H0 radius
    const K = Math.max(1, this.count / 2);
    const h0 = Math.sqrt(Math.PI / (4 * K));
    ctx.strokeStyle = rgba(T.danger, 0.62); ctx.setLineDash([2, 3]);
    ctx.beginPath(); ctx.arc(cx, cy, Math.max(2, (h0 / 1.1) * rad), 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
    // theory ring when available
    if (m.coherence != null && m.coherence > 0.02) {
      ctx.strokeStyle = rgba(T.theory, T.isLight ? 0.52 : 0.38); ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.arc(cx, cy, (Math.min(1, m.coherence) / 1.1) * rad, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
    }
    // running mean trajectory and arrow
    const frac = this.n ? shown / this.n : 1;
    const nt = Math.max(1, Math.floor(this.trail.length * frac));
    if (nt > 1) {
      ctx.strokeStyle = rgba(T.detect, 0.55); ctx.lineWidth = 1.1;
      ctx.beginPath();
      for (let i = 0; i < nt; i++) { const [x, y] = S(...this.trail[i]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke();
    }
    const target = nt >= this.trail.length ? this.mean : this.trail[nt - 1];
    const kk = 1 - Math.exp(-dt * 14);
    this.disp = [this.disp[0] + (target[0] - this.disp[0]) * kk, this.disp[1] + (target[1] - this.disp[1]) * kk];
    const [ex, ey] = S(...this.disp);
    if (!T.isLight) { ctx.shadowColor = T.detect; ctx.shadowBlur = 12; }
    ctx.strokeStyle = T.detect; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ex, ey); ctx.stroke();
    ctx.fillStyle = T.detect; ctx.beginPath(); ctx.arc(ex, ey, 3.8, 0, Math.PI * 2); ctx.fill();
    ctx.shadowBlur = 0; ctx.lineWidth = 1;

    // Zero-collision structured HTML HUD bars
    const mag = Math.hypot(...this.disp), ang = (Math.atan2(this.disp[1], this.disp[0]) * 180) / Math.PI;
    const kNow = Math.round(this.count * frac);
    const hudKey = `${T.id}:${m.f1.toFixed(4)}:${m.f2.toFixed(4)}:${mag.toFixed(3)}:${ang.toFixed(0)}:${kNow}:${h0.toFixed(3)}:${m.coherence?.toFixed?.(3)}`;
    if (hudKey !== this._lastHud && this.topEl && this.botEl) {
      this._lastHud = hudKey;
      this.topEl.replaceChildren(
        el("span", { style: { color: col }, title: `X(${fmtF(m.f1)}) · X${conj ? "" : "*"}(${fmtF(m.f2)})` },
          `${fmtCompactF(m.f1)}${conj ? "·" : "×"}${fmtCompactF(m.f2)}${conj ? "" : "*"}`),
        el("span", { class: "val" }, `|z| ${mag.toFixed(3)} ∠${ang.toFixed(0)}°`),
      );
      this.botEl.replaceChildren(
        el("span", { class: "h0" }, `┄ H₀ ${h0.toFixed(3)}`),
        m.coherence != null ? el("span", { class: "th" }, `th ${m.coherence.toFixed(3)}`) : null,
        el("span", {}, `K=${kNow}`),
      );
    }
  }
}

function fmtCompactF(f) {
  const s = Math.abs(f) < 1e-12 ? "0.000" : Math.abs(f).toFixed(4).replace(/0$/, "");
  return f < -1e-12 ? `−${s}` : s;
}

function fmtTickA(v) {
  const a = Math.abs(v);
  return (a < 1e-12 ? "0" : a < 0.01 ? a.toFixed(4) : a < 0.1 ? a.toFixed(3) : a.toFixed(2)).replace(/^/, v < 0 ? "−" : "");
}

export function hz(v) {
  const a = Math.abs(v), [d, u] = a >= 1e9 ? [1e9, "GHz"] : a >= 1e6 ? [1e6, "MHz"] : a >= 1e3 ? [1e3, "kHz"] : [1, "Hz"];
  return `${(v / d).toPrecision(5).replace("-", "−")} ${u}`;
}
