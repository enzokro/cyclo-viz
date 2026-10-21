// The analytic panels: cycle-domain profile, α-slice, higher-order fingerprint, sub-band probe.
import { Axes, ease, MONO, SANS } from "./plot.js";
import { clamp, cmags, fitCanvas, fmtA, fmtF, haloText, ticks } from "./util.js";

const NC = "#ffb35c", CJ = "#59d0ff", TH = "#b49cff", DT = "#f4f1bb";
const kindColor = (conj) => (conj ? CJ : NC);
const rgba = (hex, a) => {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
};

// ---------------------------------------------------------------------------- cycle profile
export class CycleProfile {
  constructor(root, { onPick }) {
    this.canvas = root.querySelector("canvas");
    this.tip = root.querySelector(".tip");
    this.ax = new Axes(this.canvas, { l: 38, r: 12, t: 14, b: 26 });
    this.onPick = onPick;
    this.data = null;
    this.conj = false;
    this.sel = null;
    this.hover = null;
    this.canvas.addEventListener("pointermove", (e) => {
      const r = this.canvas.getBoundingClientRect();
      this.hover = [e.clientX - r.left, e.clientY - r.top];
    });
    this.canvas.addEventListener("pointerleave", () => { this.hover = null; this.tip.style.opacity = 0; });
    this.canvas.addEventListener("click", (e) => {
      const r = this.canvas.getBoundingClientRect(), px = e.clientX - r.left;
      if (!this.data || !this.ax.inside(px, e.clientY - r.top)) return;
      let a = this.ax.invX(px);
      const conj = this.conj;
      const dets = conj ? this.data.dC : this.data.dN;
      const snap = dets.reduce((b, d) => (Math.abs(d.alpha - a) < Math.abs((b?.alpha ?? 1e9) - a) ? d : b), null);
      const tol = 0.015 * (this.ax.x[1] - this.ax.x[0]);
      if (snap && Math.abs(snap.alpha - a) < tol) a = snap.alpha;
      this.onPick({ alpha: a, conj });
    });
  }

  // profiles are Float32Array over their α ranges; theory/detections lists from the snapshot
  set(d) {
    this.data = d;
    if (!this.dispN || this.dispN.length !== d.nc.length) this.dispN = Float32Array.from(d.nc);
    if (!this.dispC || this.dispC.length !== d.c.length) this.dispC = Float32Array.from(d.c);
  }

  frame(dt) {
    const d = this.data, ax = this.ax;
    const ctx = ax.begin();
    if (!d) return;
    const k = 1 - Math.exp(-dt * 10);
    ease(this.dispN, d.nc, k);
    ease(this.dispC, d.c, k);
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
    ax.y = [0, Math.min(1.02, top * 1.15)];
    ax.axes({ xfmt: (v) => fmtTickA(v), yfmt: (v) => v.toFixed(v < 0.1 ? 2 : 1), xlabel: "α" });
    const series = (arr, lo, hi, color, bright) => {
      const n = arr.length, xs = new Float32Array(n);
      for (let i = 0; i < n; i++) xs[i] = lo + ((i + 0.5) / n) * (hi - lo);
      ax.line(xs, arr, { color: rgba(color, bright ? 0.95 : 0.35), width: bright ? 1.3 : 1, fill: bright ? rgba(color, 0.22) : null });
    };
    series(this.dispC, -amax, amax, CJ, conj);
    series(this.dispN, 0, amax, NC, !conj);
    // detection guide threshold
    const th = conj ? d.thC : d.thN;
    if (th && th < ax.y[1]) {
      ax.hline(th, "rgba(255,107,125,0.45)", [2, 4]);
      ctx.font = `9.5px ${MONO}`; ctx.fillStyle = "rgba(255,107,125,0.7)"; ctx.textAlign = "right"; ctx.textBaseline = "bottom";
      ctx.fillText("H₀ guide", ax.R.x + ax.R.w - 2, ax.Y(th) - 2);
    }
    // theory diamonds
    ax.clip((c) => {
      const thr = 0.8 * ((conj ? d.thC : d.thN) || 0);
      for (const t of conj ? d.tC : d.tN) {
        if (t.alpha < ax.x[0] || t.alpha > ax.x[1] || t.strength < thr) continue;
        const x = ax.X(t.alpha), y = ax.Y(Math.min(t.strength, ax.y[1]));
        c.fillStyle = rgba(TH, 0.9); c.beginPath(); c.moveTo(x, y - 4); c.lineTo(x + 3.5, y); c.lineTo(x, y + 4); c.lineTo(x - 3.5, y); c.fill();
      }
    });
    // detections + labels
    const dets = (conj ? d.dC : d.dN).filter((q) => q.alpha >= ax.x[0] && q.alpha <= ax.x[1]);
    const placed = [];
    ctx.font = `10px ${MONO}`;
    const hits = (x, ty, w) => placed.some((p) => Math.abs(p.x - x) < (p.w + w) / 2 && Math.abs(p.y - ty) < 11);
    for (const q of [...dets].sort((a, b) => b.strength - a.strength)) {
      const x = ax.X(q.alpha), y = ax.Y(Math.min(q.strength, ax.y[1]));
      ctx.fillStyle = DT; ctx.beginPath(); ctx.arc(x, y, 2.6, 0, Math.PI * 2); ctx.fill();
      const fit = (text) => {                                  // the lowest free slot above the dot, if any
        const w = ctx.measureText(text).width + 6;
        for (let ty = y - 9, tries = 0; tries < 4; tries++, ty -= 11) if (!hits(x, ty, w)) return { text, w, ty };
        return null;
      };
      const full = q.label ? (d.multi ? q.label : q.label.replace(/^[^·]*·/, "")) : fmtA(q.alpha);
      const side = full.match(/[+-]\d+\/P$/);                  // a crowded sideband keeps just "+n/P"
      const spot = fit(full) || (side && fit(side[0]));
      if (!spot || spot.ty < ax.R.y + 4 || placed.length > 9) continue;
      const { text, w, ty } = spot;
      placed.push({ x, y: ty, w });
      ctx.textAlign = "center"; ctx.textBaseline = "bottom";
      haloText(ctx, text, clamp(x, ax.R.x + w / 2, ax.R.x + ax.R.w - w / 2), ty + 4, q.label ? "#e8e4c4" : "#a3a9b8");
    }
    if (this.sel && this.sel.conj === conj) ax.vline(this.sel.alpha, "rgba(244,241,187,0.6)");
    this._hover();
  }

  _hover() {
    const h = this.hover, d = this.data;
    if (!h || !d || !this.ax.inside(h[0], h[1])) { this.tip.style.opacity = 0; return; }
    const a = this.ax.invX(h[0]);
    const arr = this.conj ? this.dispC : this.dispN, lo = this.conj ? -d.amax : 0;
    const i = clamp(Math.floor(((a - lo) / (d.amax - lo)) * arr.length), 0, arr.length - 1);
    this.ax.vline(a, "rgba(255,255,255,0.25)", [1, 3]);
    this.tip.innerHTML = `α ${fmtA(a)}<br><span class="dim">max<sub>f</sub> |C| ${arr[i].toFixed(3)}</span>`;
    this.tip.style.left = `${Math.min(h[0] + 12, this.ax.W - 140)}px`;
    this.tip.style.top = `${h[1] + 10}px`;
    this.tip.style.opacity = 1;
  }
}

// ---------------------------------------------------------------------------- α-slice and fingerprint
export class SidePanel {
  constructor(root) {
    this.canvas = root.querySelector("canvas");
    this.tip = root.querySelector(".tip");
    this.ax = new Axes(this.canvas, { l: 40, r: 12, t: 16, b: 26 });
    this.tab = "slice";
    this.q = "C";
    this.slice = null;
    this.hos = null;
    this.fs = null;           // a recording's sample rate, when its name states it: Hz readouts
  }

  frame() {
    if (this.tab === "slice") this._slice();
    else this._hos();
  }

  _slice() {
    const ax = this.ax, ctx = ax.begin(), s = this.slice;
    if (!s) return;
    const conj = s.conj, col = kindColor(conj);
    ax.x = [-0.5, 0.5];
    const n = s.f.length;
    let est, th;
    if (this.q === "C") {
      est = cmags(s.C);
      th = s.Ct ? cmags(s.Ct) : null;
      const m = Math.max(...est, ...(th || [0]), 0.1);
      ax.y = [0, Math.min(1.02, m * 1.15)];
    } else {
      const toDb = (a) => Float32Array.from(cmags(a), (v) => 10 * Math.log10(v + 1e-12));
      est = toDb(s.S);
      th = s.St ? toDb(s.St) : null;
      const m = Math.max(...est);
      ax.y = [m - 45, m + 4];
    }
    ax.axes({ xfmt: (v) => v.toFixed(1), yfmt: (v) => (this.q === "C" ? v.toFixed(v < 0.1 ? 2 : 1) : v.toFixed(0)), xlabel: "f" });
    ax.line(s.f, est, { color: col, width: 1.4, fill: rgba(col, 0.2), n });
    if (th) ax.line(s.f, th, { color: TH, width: 1.2, dash: [4, 3], n });
    ax.vline(s.sel.f, "rgba(244,241,187,0.65)");
    ctx.font = `600 10.5px ${MONO}`; ctx.textAlign = "left"; ctx.textBaseline = "top";
    haloText(ctx, `${conj ? "conj " : ""}α = ${fmtA(s.sel.alpha)}`, ax.R.x + 6, 3, col);
    if (s.label) { ctx.font = `10.5px ${MONO}`; haloText(ctx, s.label, ax.R.x + 6 + 120, 3, TH); }
    ctx.textAlign = "right"; ctx.font = `10px ${MONO}`;
    haloText(ctx, th ? "— estimate  ‒‒ theory" : "— estimate  (no theoretical feature here)", ax.R.x + ax.R.w, 3, "#7c8293");
  }

  _hos() {
    const ax = this.ax, ctx = ax.begin(), h = this.hos;
    if (!h) {
      ctx.fillStyle = "#6b7183"; ctx.font = `12px ${SANS}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("No carrier and symbol rate found blind — the fingerprint needs a single-carrier linear modulation.", ax.W / 2, ax.H / 2);
      return;
    }
    const rows = h.rows.filter((r) => r.k === 0);
    const warp = (v, n) => Math.pow(Math.max(v, 0), 2 / n);         // Spooner's warped magnitude |C|^{2/n}/P
    const ymax = Math.max(1.2, ...rows.map((r) => warp(r.est + r.se, r.n)), ...rows.map((r) => (r.theory ? warp(r.theory, r.n) : 0))) * 1.08;
    ax.x = [-0.5, rows.length - 0.5];
    ax.y = [0, ymax];
    ax.axes({ xt: [], yfmt: (v) => v.toFixed(1), grid: true });
    const R = ax.R, bw = (R.w / rows.length) * 0.42;
    rows.forEach((r, i) => {
      const x = ax.X(i), col = r.n === 2 ? "#7ee0b0" : r.n === 4 ? NC : CJ;
      const y0 = ax.Y(0), y = ax.Y(warp(r.est, r.n));
      const g = ctx.createLinearGradient(0, y, 0, y0);
      g.addColorStop(0, rgba(col, 0.95)); g.addColorStop(1, rgba(col, 0.25));
      ctx.fillStyle = g; ctx.fillRect(x - bw / 2, y, bw, y0 - y);
      const lo = ax.Y(warp(Math.max(r.est - r.se, 0), r.n)), hi = ax.Y(Math.min(warp(r.est + r.se, r.n), ymax));
      ctx.strokeStyle = "rgba(255,255,255,0.55)"; ctx.beginPath(); ctx.moveTo(x, lo); ctx.lineTo(x, hi); ctx.moveTo(x - 3, hi); ctx.lineTo(x + 3, hi); ctx.moveTo(x - 3, lo); ctx.lineTo(x + 3, lo); ctx.stroke();
      if (r.theory != null) {
        const ty = ax.Y(warp(r.theory, r.n));
        ctx.strokeStyle = TH; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x - bw / 2 - 4, ty); ctx.lineTo(x + bw / 2 + 4, ty); ctx.stroke(); ctx.lineWidth = 1;
      }
      ctx.fillStyle = "#a3a9b8"; ctx.font = `10px ${MONO}`; ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(`${r.n},${r.m}`, x, R.y + R.h + 5);
    });
    ctx.font = `600 10.5px ${MONO}`; ctx.textAlign = "left"; ctx.textBaseline = "top";
    haloText(ctx, `${h.tag} · |C(n,m)|²ᐟⁿ/P`, R.x + 6, 3, "#e8eaf0");
    ctx.font = `10px ${MONO}`;                                       // what the blind estimator found
    const lam = h.carrier_stat ? `, λ ${h.carrier_stat < 1e4 ? h.carrier_stat.toFixed(0) : h.carrier_stat.toExponential(0)}` : "";
    const est = `blind  f₀ ${h.f0.toFixed(5)} · 1/T ${h.rate.toFixed(5)} · from x${"⁰¹²³⁴⁵⁶⁷⁸"[h.order] || h.order}${lam}`;
    haloText(ctx, est, R.x + 6, 17, "#c9cfdb");
    let y = 30;
    if (h.true_f0 != null) { haloText(ctx, `true   f₀ ${h.true_f0.toFixed(5)} · 1/T ${h.true_rate.toFixed(5)}`, R.x + 6, y, TH); y += 13; }
    if (this.fs) { haloText(ctx, `at fs ${hz(this.fs)}: f₀ ${hz(h.f0 * this.fs)} · 1/T ${hz(h.rate * this.fs)}`, R.x + 6, y, "#f4f1bb"); y += 13; }
    if (h.others?.length) {                                          // several signals: the fingerprint is the first's
      const o = h.others.map((s) => `f₀ ${s.f0.toFixed(5)} · 1/T ${s.rate.toFixed(5)}`).join("; ");
      haloText(ctx, `also   ${o}  (${h.others.length + 1} signals; fingerprint of the first)`, R.x + 6, y, "#c9cfdb");
    }
    ctx.textAlign = "right"; ctx.font = `10px ${MONO}`;
    haloText(ctx, "▮ est ± s.e.  ━ theory", R.x + R.w, 3, "#7c8293");
  }
}

// ---------------------------------------------------------------------------- sub-band probe
export class Probe {
  constructor(root) {
    this.canvas = root.querySelector("canvas");
    this.pts = new Float32Array(0);
    this.n = 0;
    this.trail = [];
    this.mean = [0, 0];
    this.disp = [0, 0];
    this.count = 0;
    this.meta = null;
  }

  // snapshot / selection: full z sequence and the running-mean trajectory
  set(meta, z, mean) {
    this.meta = meta;
    this.pts = Float32Array.from(z);
    this.n = z.length / 2;
    this.trail = [];
    for (let i = 0; i < mean.length / 2; i += Math.max(1, Math.floor(mean.length / 2 / 400))) this.trail.push([mean[2 * i], mean[2 * i + 1]]);
    this.mean = [mean[mean.length - 2], mean[mean.length - 1]];
    this.count = meta.probe.count;
    this.reveal = 0;
  }

  // live: append new products, update the accumulated mean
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

  frame(dt) {
    const ctx = fitCanvas(this.canvas), r = this.canvas.getBoundingClientRect();
    ctx.clearRect(0, 0, r.width, r.height);
    const m = this.meta;
    if (!m) return;
    const conj = m.conj, col = kindColor(conj);
    const cx = r.width / 2, cy = r.height / 2 + 6, rad = Math.min(r.width, r.height - 40) * 0.42;
    const S = (re, im) => [cx + (re / 1.1) * rad, cy - (im / 1.1) * rad];
    // grid
    ctx.strokeStyle = "rgba(255,255,255,0.06)";
    for (const q of [0.25, 0.5, 0.75]) { ctx.beginPath(); ctx.arc(cx, cy, (q / 1.1) * rad, 0, Math.PI * 2); ctx.stroke(); }
    ctx.strokeStyle = "rgba(255,255,255,0.16)";
    ctx.beginPath(); ctx.arc(cx, cy, rad / 1.1, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = "rgba(255,255,255,0.06)";
    ctx.beginPath(); ctx.moveTo(cx - rad, cy); ctx.lineTo(cx + rad, cy); ctx.moveTo(cx, cy - rad); ctx.lineTo(cx, cy + rad); ctx.stroke();
    // product cloud (revealed progressively after a new selection: watch it accumulate)
    this.reveal = Math.min(this.n, (this.reveal || 0) + dt * Math.max(600, this.n / 1.6));
    const shown = Math.floor(this.reveal);
    ctx.globalCompositeOperation = "lighter";
    ctx.fillStyle = rgba(col, Math.min(0.5, 0.12 + 60 / Math.max(60, shown)));
    for (let i = 0; i < shown; i++) {
      const [x, y] = S(this.pts[2 * i], this.pts[2 * i + 1]);
      if (x < 0 || y < 0 || x > r.width || y > r.height) continue;
      ctx.fillRect(x - 1.1, y - 1.1, 2.2, 2.2);
    }
    ctx.globalCompositeOperation = "source-over";
    // H0 radius: |mean| of K independent unit-power products ~ √(π/4K)
    const K = Math.max(1, this.count / 2);
    const h0 = Math.sqrt(Math.PI / (4 * K));
    ctx.strokeStyle = "rgba(255,107,125,0.55)"; ctx.setLineDash([2, 3]);
    ctx.beginPath(); ctx.arc(cx, cy, Math.max(2, (h0 / 1.1) * rad), 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
    // running mean trajectory and arrow
    const frac = this.n ? shown / this.n : 1;
    const nt = Math.max(1, Math.floor(this.trail.length * frac));
    if (nt > 1) {
      ctx.strokeStyle = rgba(DT, 0.5); ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i < nt; i++) { const [x, y] = S(...this.trail[i]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke();
    }
    const target = nt >= this.trail.length ? this.mean : this.trail[nt - 1];
    const kk = 1 - Math.exp(-dt * 12);
    this.disp = [this.disp[0] + (target[0] - this.disp[0]) * kk, this.disp[1] + (target[1] - this.disp[1]) * kk];
    const [ex, ey] = S(...this.disp);
    ctx.shadowColor = DT; ctx.shadowBlur = 14;
    ctx.strokeStyle = DT; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ex, ey); ctx.stroke();
    ctx.fillStyle = DT; ctx.beginPath(); ctx.arc(ex, ey, 4, 0, Math.PI * 2); ctx.fill();
    ctx.shadowBlur = 0; ctx.lineWidth = 1;
    // labels
    const mag = Math.hypot(...this.disp), ang = (Math.atan2(this.disp[1], this.disp[0]) * 180) / Math.PI;
    ctx.font = `10.5px ${MONO}`; ctx.textAlign = "left"; ctx.textBaseline = "top";
    haloText(ctx, `X(${fmtF(m.f1)}) · X${conj ? "" : "*"}(${fmtF(m.f2)})`, 8, 4, col);
    ctx.textAlign = "right";
    haloText(ctx, `|⟨z⟩| ${mag.toFixed(3)} ∠ ${ang.toFixed(0)}°`, r.width - 8, 4, DT);
    ctx.fillStyle = "#7c8293"; ctx.textBaseline = "bottom";
    ctx.fillText(`K = ${Math.round(this.count * frac)} products`, r.width - 8, r.height - 4);
    ctx.textAlign = "left"; ctx.fillStyle = "rgba(255,107,125,0.75)";
    ctx.fillText(`┄ H₀ radius ${h0.toFixed(3)}`, 8, r.height - 4);
    if (m.coherence != null) { ctx.fillStyle = TH; ctx.fillText(`theory |C| ${m.coherence.toFixed(3)}`, 8, r.height - 17); }
  }
}

function fmtTickA(v) {
  const a = Math.abs(v);
  return (a < 1e-12 ? "0" : a < 0.01 ? a.toFixed(4) : a < 0.1 ? a.toFixed(3) : a.toFixed(2)).replace(/^/, v < 0 ? "−" : "");
}

// a frequency in hertz, to five significant digits: '3.8400 MHz', '270.83 kHz', '−1.2 Hz'
export function hz(v) {
  const a = Math.abs(v), [d, u] = a >= 1e9 ? [1e9, "GHz"] : a >= 1e6 ? [1e6, "MHz"] : a >= 1e3 ? [1e3, "kHz"] : [1, "Hz"];
  return `${(v / d).toPrecision(5).replace("-", "−")} ${u}`;
}
