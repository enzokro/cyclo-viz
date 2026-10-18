// A tiny Canvas2D plotting core: map data to pixels, draw axes and series. Panels build on it.
import { fitCanvas, ticks } from "./util.js";

export const MONO = '"JetBrains Mono", ui-monospace, "SF Mono", Menlo, monospace';
export const SANS = 'Inter, system-ui, -apple-system, "Segoe UI", sans-serif';

export class Axes {
  constructor(canvas, margin = { l: 40, r: 12, t: 10, b: 24 }) {
    this.canvas = canvas;
    this.margin = margin;
    this.x = [0, 1];
    this.y = [0, 1];
  }

  begin() {
    const ctx = (this.ctx = fitCanvas(this.canvas));
    const r = this.canvas.getBoundingClientRect();
    this.W = r.width; this.H = r.height;
    const m = this.margin;
    this.R = { x: m.l, y: m.t, w: Math.max(10, r.width - m.l - m.r), h: Math.max(10, r.height - m.t - m.b) };
    ctx.clearRect(0, 0, r.width, r.height);
    return ctx;
  }

  X(v) { return this.R.x + ((v - this.x[0]) / (this.x[1] - this.x[0])) * this.R.w; }
  Y(v) { return this.R.y + (1 - (v - this.y[0]) / (this.y[1] - this.y[0])) * this.R.h; }
  invX(px) { return this.x[0] + ((px - this.R.x) / this.R.w) * (this.x[1] - this.x[0]); }
  inside(px, py) { const R = this.R; return px >= R.x && px <= R.x + R.w && py >= R.y && py <= R.y + R.h; }

  axes({ xt, yt, xfmt = (v) => `${v}`, yfmt = (v) => `${v}`, grid = true, xlabel, ylabel } = {}) {
    const ctx = this.ctx, R = this.R;
    ctx.font = `10px ${MONO}`;
    ctx.lineWidth = 1;
    xt = xt || ticks(this.x[0], this.x[1], Math.max(3, Math.round(R.w / 70)));
    yt = yt || ticks(this.y[0], this.y[1], Math.max(2, Math.round(R.h / 34)));
    if (grid) {
      ctx.strokeStyle = "rgba(255,255,255,0.045)";
      ctx.beginPath();
      for (const v of yt) { const y = Math.round(this.Y(v)) + 0.5; ctx.moveTo(R.x, y); ctx.lineTo(R.x + R.w, y); }
      for (const v of xt) { const x = Math.round(this.X(v)) + 0.5; ctx.moveTo(x, R.y); ctx.lineTo(x, R.y + R.h); }
      ctx.stroke();
    }
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.beginPath(); ctx.moveTo(R.x + 0.5, R.y); ctx.lineTo(R.x + 0.5, R.y + R.h); ctx.lineTo(R.x + R.w, R.y + R.h + 0.5); ctx.stroke();
    ctx.fillStyle = "#7c8293";
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (const v of xt) ctx.fillText(xfmt(v), this.X(v), R.y + R.h + 5);
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (const v of yt) ctx.fillText(yfmt(v), R.x - 6, this.Y(v));
    if (xlabel) { ctx.textAlign = "right"; ctx.textBaseline = "top"; ctx.fillStyle = "#a3a9b8"; ctx.fillText(xlabel, R.x + R.w, R.y + R.h + 15); }
    if (ylabel) { ctx.save(); ctx.translate(11, R.y + R.h / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillStyle = "#a3a9b8"; ctx.fillText(ylabel, 0, 0); ctx.restore(); }
  }

  clip(fn) {
    const ctx = this.ctx, R = this.R;
    ctx.save(); ctx.beginPath(); ctx.rect(R.x, R.y - 2, R.w, R.h + 4); ctx.clip(); fn(ctx); ctx.restore();
  }

  // series given as parallel arrays (or a function of the index)
  line(xs, ys, { color = "#e8eaf0", width = 1.25, dash = null, fill = null, n = xs.length } = {}) {
    this.clip((ctx) => {
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < n; i++) {
        const y = typeof ys === "function" ? ys(i) : ys[i];
        if (!isFinite(y)) { started = false; continue; }
        const px = this.X(xs[i]), py = this.Y(y);
        started ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
        started = true;
      }
      if (fill) {
        ctx.save();
        ctx.lineTo(this.X(xs[n - 1]), this.R.y + this.R.h); ctx.lineTo(this.X(xs[0]), this.R.y + this.R.h); ctx.closePath();
        const g = ctx.createLinearGradient(0, this.R.y, 0, this.R.y + this.R.h);
        g.addColorStop(0, fill); g.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = g; ctx.fill(); ctx.restore();
        ctx.beginPath(); started = false;
        for (let i = 0; i < n; i++) {
          const y = typeof ys === "function" ? ys(i) : ys[i];
          if (!isFinite(y)) { started = false; continue; }
          const px = this.X(xs[i]), py = this.Y(y);
          started ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
          started = true;
        }
      }
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []);
      ctx.stroke(); ctx.setLineDash([]);
    });
  }

  vline(x, color, dash = [3, 4]) {
    const ctx = this.ctx, px = Math.round(this.X(x)) + 0.5;
    ctx.strokeStyle = color; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(px, this.R.y); ctx.lineTo(px, this.R.y + this.R.h); ctx.stroke(); ctx.setLineDash([]);
  }

  hline(y, color, dash = [3, 4]) {
    const ctx = this.ctx, py = Math.round(this.Y(y)) + 0.5;
    ctx.strokeStyle = color; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(this.R.x, py); ctx.lineTo(this.R.x + this.R.w, py); ctx.stroke(); ctx.setLineDash([]);
  }
}

// Ease an array toward a target (for live data); returns true while still moving.
export function ease(cur, target, k) {
  let moved = false;
  for (let i = 0; i < cur.length; i++) {
    const d = target[i] - cur[i];
    if (Math.abs(d) > 1e-5) { cur[i] += d * k; moved = true; }
  }
  return moved;
}
