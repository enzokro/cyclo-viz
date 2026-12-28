// The channelizer: PSD on top, a scrolling waterfall below (newest at the top), and the pair of
// sub-bands being correlated drawn across both — click two sub-bands to probe their correlation.
import { floatTexture, lutRGB, lutTexture, program, QUAD_VS, quad, tryContext, upload, uploadRows } from "./gl.js";
import { Axes, MONO } from "./plot.js";
import { onThemeChange, T } from "./theme.js";
import { fitCanvas, fmtA, fmtF, haloText, ticks } from "./util.js";

const M = { l: 38, r: 10 };

const WF_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex, u_lut;
uniform float u_head, u_rows, u_shift;
out vec4 o;
void main() {
  float row = u_head - 0.5 - (1.0 - v_uv.y) * u_rows;
  float v = texture(u_tex, vec2(v_uv.x + u_shift, row / u_rows)).r;
  o = vec4(texture(u_lut, vec2(0.01 + 0.98 * clamp(v, 0.0, 1.0), 0.5)).rgb, 1.0);
}`;

export class Channelizer {
  constructor(root, { onPair, hint, cancelBtn = null }) {
    this.psdCanvas = root.querySelector("canvas.psd");
    this.glc = root.querySelector(".wfwrap canvas.gl");
    this.ovl = root.querySelector(".wfwrap canvas.ovl");
    this.hint = hint;
    this.cancelBtn = cancelBtn;
    this.onPair = onPair;
    this.pairConj = false;
    const gl = (this.gl = tryContext(this.glc));
    this.hasWebGL = Boolean(gl);
    this.wfCmap = T.wfCmap;
    this._wfVer = 0;
    this._psdVer = 0;
    this.rows = 256; this.nfft = 256;
    if (gl) {
      this.prog = program(gl, QUAD_VS, WF_FS);
      this.quad = quad(gl);
      this.lut = lutTexture(gl, T.wfCmap);
      this.tex = floatTexture(gl, this.nfft, this.rows, null, { wrapT: "repeat" });
    } else {
      this._c2d = document.createElement("canvas");
      this._c2dCtx = this._c2d.getContext("2d");
      this._buf = new Float32Array(this.nfft * this.rows);
      this.glc.style.display = "none";
    }
    onThemeChange((th) => {
      this.wfCmap = th.wfCmap;
      if (this.gl) {
        if (this.lut) this.gl.deleteTexture(this.lut);
        this.lut = lutTexture(this.gl, th.wfCmap);
      }
      this._wfVer++; this._psdVer++;
    });
    this.head = 0;
    this.range = [-20, 10];
    this.ax = new Axes(this.psdCanvas, { l: M.l, r: M.r, t: 19, b: 3 });
    this.psd = null; this.lines = []; this.sel = null; this.pending = null; this.hoverF = null;
    for (const c of [this.ovl, this.psdCanvas]) {
      c.addEventListener("pointermove", (e) => {
        if (e.pointerType === "touch") return;
        this.hoverF = this._f(e, c);
      });
      c.addEventListener("pointerleave", () => { this.hoverF = null; });
      c.addEventListener("pointercancel", () => { this.hoverF = null; });
      c.addEventListener("click", (e) => this._click(e, c));
    }
    if (this.cancelBtn) this.cancelBtn.onclick = () => this._setPending(null);
    this._setPending(null);
  }

  cancelPending() {
    this._setPending(null);
  }

  setPairConj(c) {
    this.pairConj = Boolean(c);
    this._setPending(this.pending);
  }

  _f(e, c) {
    const r = c.getBoundingClientRect(), w = r.width - M.l - M.r;
    const f = (e.clientX - r.left - M.l) / w - 0.5;
    return f >= -0.5 && f <= 0.5 ? f : null;
  }

  _setPending(f) {
    this.pending = f;
    if (this.cancelBtn) this.cancelBtn.hidden = f == null;
    if (f == null) {
      this.hint.textContent = "2 bands";
      this.hint.title = "Pick two sub-bands to correlate · hold Alt to invert NC/Conj";
    } else {
      const fShort = (f >= 0 ? "+" : "−") + Math.abs(f).toFixed(3);
      this.hint.textContent = `f₁ ${fShort}→f₂`;
      this.hint.title = `Selected f₁ = ${fmtF(f)} · pick second band (${this.pairConj ? "conjugate" : "non-conjugate"})`;
    }
  }

  _click(e, c) {
    const f = this._f(e, c);
    if (f == null) return;
    if (this.pending == null) return this._setPending(f);
    const f1 = this.pending, f2 = f;
    this._setPending(null);
    const conj = e.altKey ? !this.pairConj : this.pairConj;
    if (conj) this.onPair({ f: (f1 - f2) / 2, alpha: f1 + f2, conj: true });
    else this.onPair({ f: (f1 + f2) / 2, alpha: Math.abs(f1 - f2), conj: false, fsign: Math.sign(f1 - f2) });
  }

  _normalise(db, out) {
    const [lo, hi] = this.range, s = 1 / (hi - lo);
    for (let i = 0; i < db.length; i++) out[i] = (db[i] - lo) * s;
    return out;
  }

  setImage(db, rows, nfft) {
    const sorted = Float32Array.from(db).sort();
    const floor = sorted[Math.floor(sorted.length * 0.25)], top = sorted[sorted.length - 1];
    this.range = [floor - 4, Math.max(top + 1, floor + 12)];
    this.rows = rows; this.nfft = nfft;
    const norm = this._normalise(db, new Float32Array(db.length));
    if (this.gl) upload(this.gl, this.tex, nfft, rows, norm);
    else this._buf = norm;
    this.head = 0;
    this._wfVer++;
  }

  pushRows(db, k) {
    const n = this.nfft, out = this._normalise(db, new Float32Array(db.length));
    for (let i = 0; i < k; i++) {
      const slice = out.subarray(i * n, (i + 1) * n);
      if (this.gl) uploadRows(this.gl, this.tex, this.head, 1, slice);
      else if (this._buf) this._buf.set(slice, this.head * n);
      this.head = (this.head + 1) % this.rows;
    }
    this._wfVer++;
  }

  setPSD(f, est, th) {
    let mx = -1e9;
    for (const v of est) mx = Math.max(mx, v);
    const sorted = Float32Array.from(est).sort();
    const floor = sorted[Math.floor(sorted.length * 0.1)];
    this.psd = { f, est, th, mx, floor };
    this._psdVer++;
  }

  frame() {
    if (!this.psd) return;
    this._drawPSD();
    const r = this.ovl.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return;
    const dprKey = Math.min(window.devicePixelRatio || 1, 3);
    const wfKey = `${T.id}:${dprKey}:${this._wfVer}:${Math.round(r.width)}x${Math.round(r.height)}:${this.sel?.alpha}:${this.sel?.f}:${this.sel?.conj}:${this.pending}:${this.hoverF != null ? this.hoverF.toFixed(3) : ""}`;
    if (wfKey === this._lastWf) return;
    this._lastWf = wfKey;
    const ctx = fitCanvas(this.ovl);
    const B = 20, w = r.width - M.l - M.r, h = r.height - B;
    ctx.clearRect(0, 0, r.width, r.height);
    if (this.gl) {
      const gl = this.gl;
      fitCanvas(this.glc, "gl");
      const dpr = this.glc.width / Math.max(1, r.width);
      gl.viewport(Math.round(M.l * dpr), Math.round(B * dpr), Math.round(w * dpr), Math.round(h * dpr));
      gl.useProgram(this.prog.p);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex.tex); gl.uniform1i(this.prog.u.u_tex, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.lut); gl.uniform1i(this.prog.u.u_lut, 1);
      gl.uniform1f(this.prog.u.u_head, this.head);
      gl.uniform1f(this.prog.u.u_rows, this.rows);
      gl.uniform1f(this.prog.u.u_shift, 0.5 / this.nfft);
      gl.bindVertexArray(this.quad);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    } else if (this._buf && this._c2d) {
      if (this._c2d.width !== this.nfft || this._c2d.height !== this.rows) {
        this._c2d.width = this.nfft;
        this._c2d.height = this.rows;
        this._c2dImg = this._c2dCtx.createImageData(this.nfft, this.rows);
      }
      const img = this._c2dImg, px = img.data, lut = lutRGB(this.wfCmap);
      for (let ry = 0; ry < this.rows; ry++) {
        const srcRow = ((this.head - 1 - ry) % this.rows + this.rows) % this.rows;
        const base = srcRow * this.nfft;
        for (let cx = 0; cx < this.nfft; cx++) {
          const v = Math.max(0, Math.min(1, this._buf[base + cx]));
          const ci = Math.max(0, Math.min(255, Math.round((0.01 + 0.98 * v) * 255))) * 3;
          const off = 4 * (ry * this.nfft + cx);
          px[off] = lut[ci]; px[off + 1] = lut[ci + 1]; px[off + 2] = lut[ci + 2]; px[off + 3] = 255;
        }
      }
      this._c2dCtx.putImageData(img, 0, 0);
      ctx.drawImage(this._c2d, M.l, 0, w, h);
    }
    const X = (f) => M.l + (f + 0.5) * w;
    ctx.font = `500 11px ${MONO}`; ctx.fillStyle = T.ink2; ctx.textAlign = "center"; ctx.textBaseline = "top";
    const nTx = Math.max(4, Math.min(8, Math.round(w / 56)));
    for (const f of ticks(-0.5, 0.5, nTx)) {
      const txt = f.toFixed(2).replace(/0$/, "");
      const hw = ctx.measureText(txt).width / 2 + 2;
      ctx.fillText(txt, Math.max(hw, Math.min(r.width - hw, Math.round(X(f)))), Math.round(h + 5));
    }
    ctx.save(); ctx.translate(13, Math.round(h / 2)); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center"; ctx.fillText("time →", 0, 0); ctx.restore();
    this._markers(ctx, X, 0, h);
  }

  _pair() {
    const s = this.sel;
    if (!s) return null;
    return s.conj ? { a: s.f + s.alpha / 2, b: s.alpha / 2 - s.f, conj: true, mid: s.alpha / 2 }
                  : { a: s.f + s.alpha / 2, b: s.f - s.alpha / 2, conj: false, mid: s.f };
  }

  _markers(ctx, X, y0, y1) {
    const p = this._pair();
    const vl = (f, color, dash) => {
      const wrapped = ((f + 0.5) % 1 + 1) % 1 - 0.5;
      ctx.strokeStyle = color; ctx.setLineDash(dash || []); ctx.beginPath(); ctx.moveTo(X(wrapped) + 0.5, y0); ctx.lineTo(X(wrapped) + 0.5, y1); ctx.stroke(); ctx.setLineDash([]);
    };
    if (p) { const c = p.conj ? T.conj : T.nc; vl(p.a, c); vl(p.b, c, p.conj ? [4, 3] : null); }
    if (this.pending != null) vl(this.pending, T.detect, [2, 3]);
    if (this.hoverF != null) vl(this.hoverF, T.cursor, [1, 3]);
  }

  _drawPSD() {
    const d = this.psd;
    if (!d) return;
    const pr = this.psdCanvas.getBoundingClientRect();
    if (pr.width < 2 || pr.height < 2) return;
    const dprKey = Math.min(window.devicePixelRatio || 1, 3);
    const key = `${T.id}:${dprKey}:${this._psdVer}:${Math.round(pr.width)}x${Math.round(pr.height)}:${this.lines.length}:${this.sel?.alpha}:${this.sel?.f}:${this.sel?.conj}:${this.pending}:${this.hoverF != null ? this.hoverF.toFixed(3) : ""}`;
    if (key === this._lastPsd) return;
    this._lastPsd = key;
    const ax = this.ax, ctx = ax.begin();
    ax.x = [-0.5, 0.5];
    const span = Math.max(12, d.mx - d.floor);
    ax.y = [d.floor - 5, d.mx + Math.max(9, span * 0.28)];
    ax.axes({ xt: [], yfmt: (v) => v.toFixed(0), grid: true });
    if (d.th) ax.line(d.f, d.th, { color: T.theory, width: 1.15, dash: [4, 3] });
    ax.line(d.f, d.est, { color: T.psdLine, width: 1.25, fill: T.psdFill });
    // Deduplicate dense first-order spectral-line markers (e.g. bearing fault comb) so they never smudge
    const drawnX = [];
    for (const l of this.lines) {
      const x = ax.X(l.f);
      if (drawnX.some((px) => Math.abs(px - x) < 9)) continue;
      drawnX.push(x);
      ctx.fillStyle = T.theory; ctx.beginPath(); ctx.moveTo(x, ax.R.y + 1); ctx.lineTo(x + 3, ax.R.y + 4.5); ctx.lineTo(x, ax.R.y + 8); ctx.lineTo(x - 3, ax.R.y + 4.5); ctx.fill();
    }
    ctx.font = `500 10.5px ${MONO}`; ctx.fillStyle = T.ink2; ctx.textAlign = "left"; ctx.textBaseline = "top";
    ctx.fillText("PSD dB", Math.round(ax.R.x + 2), 3);
    const X = (f) => ax.X(f);
    this._markers(ctx, X, ax.R.y, ax.R.y + ax.R.h);
    const p = this._pair();
    let alphaRight = ax.R.x + 48;
    if (p) {
      const c = p.conj ? T.conj : T.nc, xa = X(((p.a + 0.5) % 1 + 1) % 1 - 0.5), xb = X(((p.b + 0.5) % 1 + 1) % 1 - 0.5);
      const top = ax.R.y + 1, base = ax.R.y + Math.min(22, ax.R.h * 0.34);
      ctx.strokeStyle = c; ctx.lineWidth = 1.4; ctx.setLineDash(p.conj ? [4, 3] : []);
      ctx.beginPath(); ctx.moveTo(xa, base); ctx.bezierCurveTo(xa, top, xb, top, xb, base); ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1;
      const lbl = `${p.conj ? "conj " : ""}α ${fmtA(this.sel.alpha)}`;
      ctx.font = `600 10.5px ${MONO}`; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
      const hw = ctx.measureText(lbl).width / 2 + 4;
      const midX = Math.max(ax.R.x + 48 + hw, Math.min(ax.R.x + ax.R.w - hw - 2, (xa + xb) / 2));
      alphaRight = midX + hw;
      haloText(ctx, lbl, midX, ax.R.y - 4, c);
    }
    if (this.hoverF != null && d.f.length) {
      const idx = Math.max(0, Math.min(d.f.length - 1, Math.round((this.hoverF + 0.5) * d.f.length)));
      ctx.font = `500 10.5px ${MONO}`; ctx.textAlign = "right"; ctx.textBaseline = "top";
      let txt = `f ${fmtF(this.hoverF)} · ${d.est[idx].toFixed(1)} dB`;
      if (this.pending != null) {
        const candA = this.pairConj ? this.pending + this.hoverF : Math.abs(this.hoverF - this.pending);
        txt = `f₂ ${fmtF(this.hoverF)} · α ${fmtA(candA)}`;
      }
      const tw = ctx.measureText(txt).width;
      const hoverY = ax.R.x + ax.R.w - tw - 6 > alphaRight ? 3 : ax.R.y + 2;
      haloText(ctx, txt, ax.R.x + ax.R.w - 2, hoverY, this.pending != null ? (this.pairConj ? T.conj : T.nc) : T.ink);
    }
  }
}
