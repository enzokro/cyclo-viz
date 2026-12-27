// The spectral correlation plane: a lit 3-D surface or a 2-D map of |C^α(f)| (or |S^α(f)|),
// with an estimate ⟷ theory wipe, theory ridgelines, and the selected α-slice drawn on it.
import { floatTexture, lutCss, lutRGB, lutTexture, mat4, program, QUAD_VS, quad, tryContext, upload } from "./gl.js";
import { MONO, SANS } from "./plot.js";
import { hexVec3, rgba, T } from "./theme.js";
import { clamp, fitCanvas, fmtA, fmtF, haloText, placeTip, ticks } from "./util.js";

const GX = 192, GZ = 256;          // surface mesh resolution (data is sampled with linear filtering)
const H = 0.85;                    // height of v = 1
const MARGIN = { l: 50, r: 14, t: 10, b: 30 };

const SURF_VS = `#version 300 es
in vec2 a_uv;
uniform sampler2D u_est, u_th;
uniform mat4 u_mvp;
uniform float u_h, u_split;
out vec3 v_p; out vec3 v_n; out float v_v; out vec2 v_uv;
float S(vec2 uv) { return uv.x < u_split ? texture(u_est, uv).r : texture(u_th, uv).r; }
void main() {
  vec2 d = vec2(1.0 / ${GX}.0, 1.0 / ${GZ}.0);
  float v = S(a_uv);
  float vx = S(a_uv + vec2(d.x, 0.0)) - S(a_uv - vec2(d.x, 0.0));
  float vz = S(a_uv + vec2(0.0, d.y)) - S(a_uv - vec2(0.0, d.y));
  vec3 tx = vec3(4.0 * d.x, vx * u_h, 0.0), tz = vec3(0.0, vz * u_h, -4.0 * d.y);
  v_n = normalize(cross(tx, tz));
  v_p = vec3((a_uv.x - 0.5) * 2.0, v * u_h, (0.5 - a_uv.y) * 2.0);
  v_v = v; v_uv = a_uv;
  gl_Position = u_mvp * vec4(v_p, 1.0);
}`;

const SURF_FS = `#version 300 es
precision highp float;
in vec3 v_p; in vec3 v_n; in float v_v; in vec2 v_uv;
uniform sampler2D u_lut;
uniform vec3 u_eye, u_bg, u_grid, u_splitCol;
uniform vec2 u_fog;
uniform float u_split, u_fstep, u_astep, u_alo, u_ahi, u_light;
out vec4 o;
float gridline(float x, float step) {
  float g = x / step; float w = fwidth(g);
  float d = abs(fract(g + 0.5) - 0.5);
  return 1.0 - smoothstep(0.0, 1.2 * w, d);
}
void main() {
  vec3 N = normalize(v_n); if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(u_eye - v_p);
  float v = clamp(v_v, 0.0, 1.0);
  vec3 base = texture(u_lut, vec2(0.015 + 0.97 * v, 0.5)).rgb;
  vec3 L = normalize(vec3(-0.45, 1.0, 0.55));
  float diff = clamp(dot(N, L), 0.0, 1.0);
  vec3 Hh = normalize(L + V);
  float spec = pow(clamp(dot(N, Hh), 0.0, 1.0), 42.0) * mix(0.32, 0.16, u_light) * smoothstep(0.02, 0.3, v);
  float rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 3.0);
  vec3 col;
  if (u_light > 0.5) {
    col = base * (0.62 + 0.42 * diff) + vec3(1.0) * spec;
    float c = v * 10.0, cw = fwidth(c), cd = min(fract(c), 1.0 - fract(c));
    col = mix(col, col * 0.78, (1.0 - smoothstep(0.0, 1.25 * cw, cd)) * 0.32 * smoothstep(0.04, 0.15, v));
    float f = v_uv.x - 0.5, a = mix(u_alo, u_ahi, v_uv.y);
    float g = max(gridline(f, u_fstep), gridline(a, u_astep)) * (1.0 - smoothstep(0.0, 0.14, v));
    col = mix(col, u_grid, g * 0.55);
  } else {
    col = base * (0.28 + 0.82 * diff) + vec3(1.0, 0.97, 0.92) * spec + base * rim * 0.32;
    col += base * 0.52 * smoothstep(0.45, 1.0, v);
    float c = v * 10.0, cw = fwidth(c), cd = min(fract(c), 1.0 - fract(c));
    col = mix(col, col * 1.42 + 0.035, (1.0 - smoothstep(0.0, 1.3 * cw, cd)) * 0.30 * smoothstep(0.04, 0.15, v));
    float f = v_uv.x - 0.5, a = mix(u_alo, u_ahi, v_uv.y);
    float g = max(gridline(f, u_fstep), gridline(a, u_astep)) * (1.0 - smoothstep(0.0, 0.12, v));
    col += u_grid * g;
  }
  if (u_split > 0.001 && u_split < 0.999) {
    float dl = abs(v_uv.x - u_split) / fwidth(v_uv.x);
    col = mix(col, u_splitCol, (1.0 - smoothstep(0.0, 1.6, dl)) * 0.9);
  }
  float fog = smoothstep(u_fog.x, u_fog.y, length(u_eye - v_p));
  o = vec4(mix(col, u_bg, fog * 0.72), 1.0);
}`;

const LINE_VS = `#version 300 es
in vec3 a_p; uniform mat4 u_mvp;
void main() { gl_Position = u_mvp * vec4(a_p, 1.0); gl_PointSize = 7.0; }`;
const LINE_FS = `#version 300 es
precision highp float; uniform vec4 u_color; out vec4 o;
void main() { o = u_color; }`;

const MAP_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_est, u_th, u_lut;
uniform vec3 u_mapOut, u_splitCol;
uniform float u_split, u_alo, u_ahi, u_light;
out vec4 o;
void main() {
  float v = v_uv.x < u_split ? texture(u_est, v_uv).r : texture(u_th, v_uv).r;
  vec3 col = texture(u_lut, vec2(0.015 + 0.97 * clamp(v, 0.0, 1.0), 0.5)).rgb;
  float f = v_uv.x - 0.5, a = mix(u_alo, u_ahi, v_uv.y);
  float outside = step(0.5, abs(f) + 0.5 * abs(a));
  float hatch = step(0.5, fract((gl_FragCoord.x + gl_FragCoord.y) / 10.0));
  vec3 outCol = u_mapOut + (u_light > 0.5 ? -0.028 : 0.024) * hatch;
  col = mix(col, outCol, outside);
  if (u_split > 0.001 && u_split < 0.999) {
    float dl = abs(v_uv.x - u_split) / fwidth(v_uv.x);
    col = mix(col, u_splitCol, 1.0 - smoothstep(0.0, 1.5, dl));
  }
  o = vec4(col, 1.0);
}`;

export class Hero {
  constructor(root, { onSelect }) {
    this.root = root;
    this.glc = root.querySelector("canvas.gl");
    this.ovl = root.querySelector("canvas.ovl");
    this.tip = root.querySelector(".tip");
    this.onSelect = onSelect;
    const gl = (this.gl = tryContext(this.glc));
    this.hasWebGL = Boolean(gl);
    if (gl) {
      this.progSurf = program(gl, SURF_VS, SURF_FS);
      this.progLine = program(gl, LINE_VS, LINE_FS);
      this.progMap = program(gl, QUAD_VS, MAP_FS);
      this.quad = quad(gl);
      this._mesh();
      this.texEst = floatTexture(gl, 2, 2);
      this.texTh = floatTexture(gl, 2, 2);
      this.lineBuf = gl.createBuffer();
      this.lineVao = gl.createVertexArray();
      gl.bindVertexArray(this.lineVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
    } else {
      this._c2d = document.createElement("canvas");
      this._c2dCtx = this._c2d.getContext("2d");
      this.glc.style.display = "none";
    }
    this.setColormap(T.heroCmap);
    this.mode = this.hasWebGL ? "3d" : "map";
    this.root.dataset.mode = this.mode;
    this.split = 1;
    this.showTheory = true;
    this.cam = { yaw: -0.62, pitch: 0.6, dist: 3.0 };
    this.autoRotate = true;
    this.lastTouch = -1e9;
    this.view = null;          // {est, th, rows, cols, thRows, thCols, lo, hi, conj, label, scaleLabel}
    this.disp = null;          // smoothed est values actually drawn
    this.sel = null;
    this.feats = [];
    this.dets = [];
    this.hover = null;
    this._input();
  }

  setColormap(name) {
    this.cmap = name;
    if (this.gl) {
      if (this.lut) this.gl.deleteTexture(this.lut);
      this.lut = lutTexture(this.gl, name);
    }
    this._ver = (this._ver || 0) + 1;
  }

  _mesh() {
    const gl = this.gl;
    const uv = new Float32Array(GX * GZ * 2);
    for (let j = 0; j < GZ; j++) for (let i = 0; i < GX; i++) {
      uv[2 * (j * GX + i)] = i / (GX - 1);
      uv[2 * (j * GX + i) + 1] = j / (GZ - 1);
    }
    const idx = new Uint32Array((GX - 1) * (GZ - 1) * 6);
    let k = 0;
    for (let j = 0; j < GZ - 1; j++) for (let i = 0; i < GX - 1; i++) {
      const a = j * GX + i, b = a + 1, c = a + GX, d = c + 1;
      idx.set([a, b, c, b, d, c], k); k += 6;
    }
    this.nIdx = idx.length;
    this.meshVao = gl.createVertexArray();
    gl.bindVertexArray(this.meshVao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, uv, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
  }

  // v: {est (Float32Array, normalised 0..1), rows, cols, th?, thRows, thCols, lo, hi, conj, ...}
  setView(v, { animate = true } = {}) {
    const resized = !this.view || this.view.rows !== v.rows || this.view.cols !== v.cols;
    this.view = v;
    if (resized || !animate || !this.disp) this.disp = Float32Array.from(v.est);
    this.target = v.est;
    this._ver = (this._ver || 0) + 1;
    if (this.gl) {
      upload(this.gl, this.texEst, v.cols, v.rows, this.disp);
      if (v.th) upload(this.gl, this.texTh, v.thCols, v.thRows, v.th);
      else upload(this.gl, this.texTh, 2, 2, new Float32Array(4));
    }
    this._syncTouchAction();
  }

  setFeatures(theoryFeats, detections) { this.feats = theoryFeats || []; this.dets = detections || []; this._ver = (this._ver || 0) + 1; }
  setSelection(sel) { this.sel = sel; }
  setMode(m) {
    const next = this.hasWebGL ? m : "map";
    this.mode = next;
    this.root.dataset.mode = next;
    this.hover = null;
    this.tip.style.opacity = 0;
    this._syncTouchAction();
    this.lastTouch = performance.now();
  }
  clearHover() { this.hover = null; this.tip.style.opacity = 0; }
  resetCamera() {
    this.cam = { yaw: -0.62, pitch: 0.6, dist: 3.0 };
    this.swayBase = null;
    this.lastTouch = performance.now();
  }
  _syncTouchAction() {
    if (!this.ovl) return;
    this.ovl.style.touchAction = this.mode === "3d" ? "none" : "pan-y";
  }

  // ---------------------------------------------------------------- geometry helpers
  _alphaOf(uvy) { const v = this.view; return v.lo + uvy * (v.hi - v.lo); }
  _uvyOf(alpha) { const v = this.view; return (alpha - v.lo) / (v.hi - v.lo); }

  _sample(arr, rows, cols, uvx, uvy) {
    const x = clamp(uvx * cols - 0.5, 0, cols - 1), y = clamp(uvy * rows - 0.5, 0, rows - 1);
    const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(x0 + 1, cols - 1), y1 = Math.min(y0 + 1, rows - 1);
    const fx = x - x0, fy = y - y0;
    const a = arr[y0 * cols + x0], b = arr[y0 * cols + x1], c = arr[y1 * cols + x0], d = arr[y1 * cols + x1];
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
  }

  valueAt(uvx, uvy) {
    const v = this.view;
    if (!v) return 0;
    if (uvx >= this.split && v.th) return this._sample(v.th, v.thRows, v.thCols, uvx, uvy);
    return this._sample(this.disp, v.rows, v.cols, uvx, uvy);
  }

  _matrices(w, h) {
    const c = this.cam;
    const aspect = Math.max(0.55, w / Math.max(1, h));
    const effDist = c.dist * (aspect < 1.65 ? Math.min(2.45, 1.68 / aspect) : 1);
    const eye = [effDist * Math.cos(c.pitch) * Math.sin(c.yaw), effDist * Math.sin(c.pitch), effDist * Math.cos(c.pitch) * Math.cos(c.yaw)];
    const at = [0, 0.1, 0.05];
    const proj = mat4.perspective(0.62, aspect, 0.05, 36);
    const viewM = mat4.lookAt([eye[0] + at[0], eye[1] + at[1], eye[2] + at[2]], at, [0, 1, 0]);
    return { mvp: mat4.mul(proj, viewM), eye: [eye[0] + at[0], eye[1] + at[1], eye[2] + at[2]], effDist };
  }

  _mapRect() {
    const r = this.ovl.getBoundingClientRect();
    const left = this.view && (Math.abs(this.view.hi) < 0.1 || this.view.conj) ? 58 : MARGIN.l;
    return { x: left, y: MARGIN.t, w: Math.max(40, r.width - left - 54), h: Math.max(40, r.height - MARGIN.t - MARGIN.b) };
  }

  // screen (css px) → {f, alpha, uvx, uvy} or null
  pick(px, py) {
    const v = this.view;
    if (!v) return null;
    if (this.mode === "map") {
      const R = this._mapRect();
      const uvx = (px - R.x) / R.w, uvy = 1 - (py - R.y) / R.h;
      if (uvx < 0 || uvx > 1 || uvy < 0 || uvy > 1) return null;
      return { uvx, uvy, f: uvx - 0.5, alpha: this._alphaOf(uvy) };
    }
    const r = this.glc.getBoundingClientRect();
    const { mvp } = this._matrices(r.width, r.height);
    const inv = mat4.invert(mvp);
    const nx = (px / r.width) * 2 - 1, ny = 1 - (py / r.height) * 2;
    const p0 = mat4.apply(inv, [nx, ny, -1]), p1 = mat4.apply(inv, [nx, ny, 1]);
    const height = (x, z) => this.valueAt(x / 2 + 0.5, 0.5 - z / 2) * H;
    let prev = null;
    for (let s = 0; s <= 600; s++) {
      const t = s / 600;
      const p = [p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), p0[2] + t * (p1[2] - p0[2])];
      const inside = Math.abs(p[0]) <= 1 && Math.abs(p[2]) <= 1;
      if (inside && p[1] <= height(p[0], p[2])) {
        let lo = prev ? prev.t : t, hi = t;
        for (let b = 0; b < 8; b++) {
          const m = (lo + hi) / 2, q = [p0[0] + m * (p1[0] - p0[0]), p0[1] + m * (p1[1] - p0[1]), p0[2] + m * (p1[2] - p0[2])];
          if (q[1] <= height(q[0], q[2])) hi = m; else lo = m;
        }
        const q = [p0[0] + hi * (p1[0] - p0[0]), 0, p0[2] + hi * (p1[2] - p0[2])];
        const uvx = q[0] / 2 + 0.5, uvy = 0.5 - q[2] / 2;
        return { uvx, uvy, f: uvx - 0.5, alpha: this._alphaOf(uvy) };
      }
      prev = { t };
      if (p[1] < -0.5) break;
    }
    return null;
  }

  // ---------------------------------------------------------------- input
  _input() {
    const c = this.ovl;
    this._syncTouchAction();
    const ptrs = new Map();
    let drag = null;
    let pinch = null;
    let hadPinch = false;

    const ptrDist = () => {
      const [a, b] = [...ptrs.values()];
      return Math.hypot(b.x - a.x, b.y - a.y);
    };

    const endPtr = (e, allowClick) => {
      const wasDrag = drag && drag.id === e.pointerId;
      ptrs.delete(e.pointerId);
      if (ptrs.size < 2) pinch = null;
      if (wasDrag) {
        if (allowClick && !drag.moved && !drag.split && !hadPinch) {
          const r = c.getBoundingClientRect();
          const p = this.pick(e.clientX - r.left, e.clientY - r.top);
          if (p) this.onSelect({ f: p.f, alpha: p.alpha, conj: this.view.conj });
        }
        drag = null;
      }
      if (ptrs.size === 1 && this.mode === "3d") {
        const [[remId, rem]] = [...ptrs.entries()];
        drag = { id: remId, isTouch: e.pointerType === "touch", x: rem.x, y: rem.y, yaw: this.cam.yaw, pitch: this.cam.pitch, moved: true, split: false };
      } else if (ptrs.size === 0) {
        hadPinch = false;
        c.style.cursor = this.mode === "3d" ? "grab" : "crosshair";
        if (e.pointerType === "touch") { this.hover = null; this.tip.style.opacity = 0; }
      }
    };

    c.addEventListener("pointerdown", (e) => {
      try { c.setPointerCapture(e.pointerId); } catch { /* ignore */ }
      ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
      const isTouch = e.pointerType === "touch";
      if (isTouch) { this.hover = null; this.tip.style.opacity = 0; }
      if (ptrs.size === 2 && this.mode === "3d") {
        pinch = { dist0: Math.max(10, ptrDist()), camDist0: this.cam.dist };
        hadPinch = true;
        drag = null;
      } else if (ptrs.size === 1) {
        hadPinch = false;
        drag = {
          id: e.pointerId, isTouch, x: e.clientX, y: e.clientY,
          yaw: this.cam.yaw, pitch: this.cam.pitch, moved: false,
          split: this.mode === "map" && this._nearSplit(e, isTouch ? 18 : 8),
        };
      }
      this.lastTouch = performance.now();
    });
    c.addEventListener("pointermove", (e) => {
      const r = c.getBoundingClientRect();
      if (ptrs.has(e.pointerId)) ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pinch && ptrs.size === 2 && this.mode === "3d") {
        const d = Math.max(10, ptrDist());
        this.cam.dist = clamp(pinch.camDist0 * (pinch.dist0 / d), 1.6, 8);
        this.lastTouch = performance.now();
        return;
      }
      if (drag && drag.id === e.pointerId) {
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        const slop = drag.isTouch ? 9 : 3;
        if (Math.hypot(dx, dy) > slop) drag.moved = true;
        if (drag.split) {
          c.style.cursor = "ew-resize";
          const R = this._mapRect();
          this.split = clamp((e.clientX - r.left - R.x) / R.w, 0, 1);
          this.root.dispatchEvent(new CustomEvent("split", { detail: this.split }));
        } else if (this.mode === "3d" && drag.moved) {
          c.style.cursor = "grabbing";
          this.cam.yaw = drag.yaw - dx * 0.006;
          this.cam.pitch = clamp(drag.pitch + dy * 0.005, 0.08, 1.45);
        }
        this.lastTouch = performance.now();
        return;
      }
      if (e.pointerType === "touch") return;
      this.hover = this.pick(e.clientX - r.left, e.clientY - r.top);
      this.hoverPx = [e.clientX - r.left, e.clientY - r.top];
      c.style.cursor = this.mode === "map" && this._nearSplit(e, 8) ? "ew-resize" : this.mode === "3d" ? "grab" : "crosshair";
    });
    c.addEventListener("pointerup", (e) => endPtr(e, true));
    c.addEventListener("pointercancel", (e) => endPtr(e, false));
    c.addEventListener("lostpointercapture", (e) => endPtr(e, false));
    c.addEventListener("pointerleave", () => { this.hover = null; });
    c.addEventListener("wheel", (e) => {
      if (this.mode !== "3d") return;
      e.preventDefault();
      this.cam.dist = clamp(this.cam.dist * Math.exp(e.deltaY * 0.0012), 1.6, 8);
      this.lastTouch = performance.now();
    }, { passive: false });
    c.addEventListener("dblclick", () => this.resetCamera());
  }

  _nearSplit(e, tol = 8) {
    if (this.split <= 0.001 || this.split >= 0.999 || !this.view?.th) return false;
    const r = this.ovl.getBoundingClientRect(), R = this._mapRect();
    const py = e.clientY - r.top;
    if (py < R.y - 6 || py > R.y + R.h + 6) return false;
    return Math.abs(e.clientX - r.left - (R.x + this.split * R.w)) < tol;
  }

  // ---------------------------------------------------------------- drawing
  frame(now, dt) {
    const v = this.view;
    if (!v) return;
    const r = this.ovl.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return;
    // ease the displayed surface toward the latest data
    const k = 1 - Math.exp(-dt * 9);
    let moved = 0;
    for (let i = 0; i < this.disp.length; i++) {
      const d = this.target[i] - this.disp[i];
      this.disp[i] += d * k;
      moved = Math.max(moved, Math.abs(d));
    }
    if (moved > 1e-4 && this.gl) upload(this.gl, this.texEst, v.cols, v.rows, this.disp);
    const swaying = this.hasWebGL && this.autoRotate && this.mode === "3d" && now - this.lastTouch > 4000;
    if (swaying) {
      // a slow sway about where the viewer left it — never round to the back
      this.swayT = (this.swayT || 0) + dt;
      if (this.swayBase == null) { this.swayBase = this.cam.yaw; this.swayT = 0; }
      this.cam.yaw = this.swayBase + 0.38 * Math.sin(this.swayT * 0.16);
    } else this.swayBase = null;
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const drawKey = `${T.id}:${dpr}:${this._ver}:${this.mode}:${this.split.toFixed(4)}:${this.showTheory}:${Math.round(r.width)}x${Math.round(r.height)}:${this.cam.yaw.toFixed(4)}:${this.cam.pitch.toFixed(4)}:${this.cam.dist.toFixed(3)}:${this.sel?.alpha}:${this.sel?.f}:${this.sel?.conj}:${this.dets.length}:${this.feats.length}:${this.hoverPx ? this.hoverPx[0].toFixed(0) + "," + this.hoverPx[1].toFixed(0) : ""}:${!!this.hover}`;
    if (moved <= 1e-4 && !swaying && drawKey === this._lastDraw) return;
    this._lastDraw = drawKey;
    const ctx = fitCanvas(this.ovl);
    ctx.clearRect(0, 0, r.width, r.height);
    if (this.gl) {
      fitCanvas(this.glc, "gl");
      const gl = this.gl;
      gl.viewport(0, 0, this.glc.width, this.glc.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      if (this.mode === "3d") this._draw3d(ctx, r);
      else this._drawMap(ctx, r);
    } else {
      this._drawMap(ctx, r);
    }
    this._colorbar(ctx, r);
    this._tooltip();
  }

  _bindData(p) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texEst.tex); gl.uniform1i(p.u.u_est, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.texTh.tex); gl.uniform1i(p.u.u_th, 1);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.lut); gl.uniform1i(p.u.u_lut, 2);
    gl.uniform1f(p.u.u_split, this.view.th ? this.split : 1);
  }

  _draw3d(ctx, r) {
    const gl = this.gl, v = this.view;
    const { mvp, eye, effDist } = this._matrices(r.width, r.height);
    gl.enable(gl.DEPTH_TEST);
    const p = this.progSurf;
    gl.useProgram(p.p);
    this._bindData(p);
    gl.uniformMatrix4fv(p.u.u_mvp, false, mvp);
    gl.uniform1f(p.u.u_h, H);
    gl.uniform3fv(p.u.u_eye, eye);
    gl.uniform3fv(p.u.u_bg, T.glBg);
    gl.uniform3fv(p.u.u_grid, T.glGrid);
    gl.uniform3fv(p.u.u_splitCol, hexVec3(T.theory));
    gl.uniform2f(p.u.u_fog, Math.max(0.5, effDist - 0.3), effDist + 4.2);
    gl.uniform1f(p.u.u_light, T.isLight ? 1.0 : 0.0);
    const at = ticks(v.lo, v.hi, 6);
    gl.uniform1f(p.u.u_fstep, 0.1);
    gl.uniform1f(p.u.u_astep, at.length > 1 ? at[1] - at[0] : 0.1);
    gl.uniform1f(p.u.u_alo, v.lo);
    gl.uniform1f(p.u.u_ahi, v.hi);
    gl.bindVertexArray(this.meshVao);
    gl.drawElements(gl.TRIANGLES, this.nIdx, gl.UNSIGNED_INT, 0);

    // overlays: frame, theory ridgelines, selected slice and pin
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, T.isLight ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE);
    gl.depthMask(false);
    const lines = (pts, color, mode = gl.LINE_STRIP, depth = true) => {
      if (!pts.length) return;
      depth ? gl.enable(gl.DEPTH_TEST) : gl.disable(gl.DEPTH_TEST);
      gl.useProgram(this.progLine.p);
      gl.uniformMatrix4fv(this.progLine.u.u_mvp, false, mvp);
      gl.uniform4fv(this.progLine.u.u_color, color);
      gl.bindVertexArray(this.lineVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pts), gl.DYNAMIC_DRAW);
      gl.drawArrays(mode, 0, pts.length / 3);
    };
    const th3 = hexVec3(T.theory), dt3 = hexVec3(T.detect);
    lines([-1, 0, 1, 1, 0, 1, 1, 0, -1, -1, 0, -1, -1, 0, 1], T.glFrame, gl.LINE_STRIP);
    if (this.showTheory && v.th) {
      for (const ft of this.feats.filter((q) => q.strength >= 0.1)) {
        const uy = this._uvyOf(ft.alpha);
        if (uy < 0 || uy > 1) continue;
        const pts = [];
        for (let i = 0; i <= 160; i++) {
          const ux = i / 160;
          pts.push((ux - 0.5) * 2, this._sample(v.th, v.thRows, v.thCols, ux, uy) * H + 0.006, (0.5 - uy) * 2);
        }
        lines(pts, [...th3, T.isLight ? 0.8 : 0.62]);
      }
    }
    if (this.sel && this.sel.conj === v.conj) {
      const uy = this._uvyOf(this.sel.alpha);
      if (uy >= 0 && uy <= 1) {
        const pts = [];
        for (let i = 0; i <= 192; i++) {
          const ux = i / 192;
          pts.push((ux - 0.5) * 2, this.valueAt(ux, uy) * H + 0.008, (0.5 - uy) * 2);
        }
        lines(pts, [...dt3, T.isLight ? 0.85 : 0.72]);
        const ux = this.sel.f + 0.5, h = this.valueAt(ux, uy) * H;
        const X = (ux - 0.5) * 2, Z = (0.5 - uy) * 2;
        lines([X, 0, Z, X, h + 0.22, Z], [...dt3, 0.92], gl.LINES, false);
        lines([X, h + 0.22, Z], [...dt3, 1], gl.POINTS, false);
      }
    }
    gl.depthMask(true);
    gl.disable(gl.BLEND);

    // axis labels
    const projRaw = (x, y, z) => {
      const q = mat4.apply(mvp, [x, y, z]);
      if (q[3] <= 0) return null;
      return [(q[0] * 0.5 + 0.5) * r.width, (0.5 - q[1] * 0.5) * r.height];
    };
    const proj = (x, y, z) => {
      const p2 = projRaw(x, y, z);
      if (!p2) return null;
      const [px, py] = p2;
      return px < 22 || px > r.width - 22 || py < 12 || py > r.height - 12 ? null : p2;
    };
    ctx.font = `500 11px ${MONO}`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (const f of [-0.4, -0.2, 0, 0.2, 0.4]) {
      const s = proj(f * 2, 0, 1.09);
      if (s) haloText(ctx, f.toFixed(1), s[0], s[1], T.ink2);
    }
    const sF = proj(0, 0, 1.24);
    if (sF) {
      const fLbl = "f  (cycles/sample)";
      const fw = ctx.measureText(fLbl).width / 2 + 8;
      haloText(ctx, fLbl, clamp(sF[0], fw, r.width - fw), Math.min(r.height - 10, sF[1]), T.ink);
    }
    let topAlphaY = Infinity;
    for (const a of ticks(v.lo, v.hi, 5)) {
      const s = proj(-1.1, 0, (0.5 - this._uvyOf(a)) * 2);
      if (s) {
        if (s[1] < topAlphaY) topAlphaY = s[1];
        haloText(ctx, fmtTick(a), s[0], s[1], T.ink2);
      }
    }
    const sA = projRaw(-1.12, 0, -1.16) || projRaw(-1.25, 0, 0);
    if (sA) {
      const label = v.conj
        ? (r.width < 460 ? "α (conj)" : "α  (conjugate)")
        : (r.width < 460 ? "α (cycle freq)" : "α  (cycle frequency)");
      const hw = ctx.measureText(label).width / 2 + 8;
      let ax = clamp(sA[0], hw, Math.max(hw, r.width - 66 - hw));
      const desiredY = isFinite(topAlphaY) ? Math.min(sA[1] - 12, topAlphaY - 18) : sA[1];
      let ay = clamp(desiredY, 16, r.height - 16);
      // Avoid overlapping .hero-hud (top-left Orbit/Reset pill) without crushing down onto topAlphaY
      if (ax - hw < 130 && ay < 46) {
        if (isFinite(topAlphaY) && topAlphaY >= 64) ay = 46;
        else ax = clamp(134 + hw, hw, Math.max(hw, r.width - 66 - hw));
      }
      haloText(ctx, label, ax, ay, v.conj ? T.conj : T.nc);
    }
    if (this.sel && this.sel.conj === v.conj) {
      const uy = this._uvyOf(this.sel.alpha), ux = this.sel.f + 0.5;
      if (uy >= 0 && uy <= 1) {
        const s = projRaw((ux - 0.5) * 2, this.valueAt(ux, uy) * H + 0.26, (0.5 - uy) * 2);
        if (s && s[1] > -20 && s[1] < r.height + 20) {
          ctx.font = `600 11.5px ${MONO}`;
          const txt = `α ${fmtA(this.sel.alpha)}`;
          const hw = ctx.measureText(txt).width / 2 + 6;
          const tx = clamp(s[0], hw, Math.max(hw, r.width - 64 - hw));
          const ty = clamp(s[1] - 8, 14, r.height - 14);
          haloText(ctx, txt, tx, ty, T.detect);
        }
      }
    }
  }

  _drawMap2d(ctx, R) {
    const v = this.view, W = Math.max(2, Math.min(512, Math.round(R.w))), Ht = Math.max(2, Math.min(384, Math.round(R.h)));
    if (this._c2d.width !== W || this._c2d.height !== Ht) {
      this._c2d.width = W;
      this._c2d.height = Ht;
      this._c2dImg = this._c2dCtx.createImageData(W, Ht);
    }
    const img = this._c2dImg, px = img.data, lut = lutRGB(this.cmap);
    const split = v.th ? this.split : 1;
    const outR = Math.round(T.glMapOut[0] * 255), outG = Math.round(T.glMapOut[1] * 255), outB = Math.round(T.glMapOut[2] * 255);
    const dHatch = T.isLight ? -7 : 6;
    for (let y = 0; y < Ht; y++) {
      const uvy = 1 - (y + 0.5) / Ht;
      const a = v.lo + uvy * (v.hi - v.lo);
      const halfA = 0.5 * Math.abs(a);
      for (let x = 0; x < W; x++) {
        const uvx = (x + 0.5) / W;
        const off = 4 * (y * W + x);
        if (Math.abs(uvx - 0.5) + halfA >= 0.5) {
          const h = ((x + y) % 10) >= 5 ? dHatch : 0;
          px[off] = clamp(outR + h, 0, 255);
          px[off + 1] = clamp(outG + h, 0, 255);
          px[off + 2] = clamp(outB + h, 0, 255);
          px[off + 3] = 255;
        } else {
          const val = uvx < split ? this._sample(this.disp, v.rows, v.cols, uvx, uvy) : this._sample(v.th, v.thRows, v.thCols, uvx, uvy);
          const ci = clamp(Math.round((0.015 + 0.97 * clamp(val, 0, 1)) * 255), 0, 255) * 3;
          px[off] = lut[ci];
          px[off + 1] = lut[ci + 1];
          px[off + 2] = lut[ci + 2];
          px[off + 3] = 255;
        }
      }
    }
    this._c2dCtx.putImageData(img, 0, 0);
    ctx.drawImage(this._c2d, R.x, R.y, R.w, R.h);
    if (v.th && split > 0.001 && split < 0.999) {
      const sx = R.x + split * R.w;
      ctx.strokeStyle = T.theory; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(sx, R.y); ctx.lineTo(sx, R.y + R.h); ctx.stroke();
      ctx.lineWidth = 1;
    }
  }

  _drawMap(ctx, r) {
    const gl = this.gl, v = this.view, R = this._mapRect();
    if (gl) {
      const dpr = this.glc.width / r.width;
      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.SCISSOR_TEST);
      const vx = Math.round(R.x * dpr), vy = Math.round((r.height - R.y - R.h) * dpr);
      const vw = Math.round(R.w * dpr), vh = Math.round(R.h * dpr);
      gl.viewport(vx, vy, vw, vh);
      gl.scissor(vx, vy, vw, vh);
      const p = this.progMap;
      gl.useProgram(p.p);
      this._bindData(p);
      gl.uniform3fv(p.u.u_mapOut, T.glMapOut);
      gl.uniform3fv(p.u.u_splitCol, hexVec3(T.theory));
      gl.uniform1f(p.u.u_light, T.isLight ? 1.0 : 0.0);
      gl.uniform1f(p.u.u_alo, v.lo);
      gl.uniform1f(p.u.u_ahi, v.hi);
      gl.bindVertexArray(this.quad);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.disable(gl.SCISSOR_TEST);
    } else {
      this._drawMap2d(ctx, R);
    }

    const X = (f) => R.x + (f + 0.5) * R.w, Y = (a) => R.y + (1 - this._uvyOf(a)) * R.h;
    ctx.strokeStyle = T.axis; ctx.lineWidth = 1;
    ctx.strokeRect(R.x + 0.5, R.y + 0.5, R.w - 1, R.h - 1);
    ctx.font = `10.5px ${MONO}`; ctx.fillStyle = T.ink3;
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    const nFx = Math.max(4, Math.min(8, Math.round(R.w / 54)));
    for (const f of ticks(-0.5, 0.5, nFx)) {
      const txt = f.toFixed(2).replace(/0$/, "");
      const hw = ctx.measureText(txt).width / 2 + 2;
      ctx.fillText(txt, clamp(X(f), hw, r.width - hw), R.y + R.h + 5);
    }
    ctx.fillStyle = T.ink2; ctx.textBaseline = "bottom"; ctx.fillText("f", R.x + R.w - 6, r.height - 1);
    ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillStyle = T.ink3;
    for (const a of ticks(v.lo, v.hi, Math.max(4, Math.min(6, Math.round(R.h / 42))))) ctx.fillText(fmtTick(a), R.x - 9, Y(a));
    ctx.save(); ctx.translate(10, R.y + R.h / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center";
    ctx.fillStyle = v.conj ? T.conj : T.nc; ctx.fillText(v.conj ? "α (conj)" : "α", 0, 0); ctx.restore();
    // theory and detection ticks along the edges
    if (this.showTheory) for (const ft of this.feats) {
      if (ft.alpha < v.lo || ft.alpha > v.hi || ft.strength < 0.1) continue;
      ctx.strokeStyle = rgba(T.theory, 0.38 + 0.6 * Math.min(1, ft.strength));
      ctx.beginPath(); ctx.moveTo(R.x + R.w, Y(ft.alpha) + 0.5); ctx.lineTo(R.x + R.w + 7, Y(ft.alpha) + 0.5); ctx.stroke();
    }
    for (const d of this.dets) {
      if (d.alpha < v.lo || d.alpha > v.hi) continue;
      ctx.fillStyle = T.detect;
      ctx.beginPath(); ctx.moveTo(R.x - 1, Y(d.alpha)); ctx.lineTo(R.x - 6, Y(d.alpha) - 3.5); ctx.lineTo(R.x - 6, Y(d.alpha) + 3.5); ctx.fill();
    }
    if (this.sel && this.sel.conj === v.conj) {
      const sx = X(this.sel.f), sy = Y(this.sel.alpha);
      ctx.strokeStyle = rgba(T.detect, 0.55); ctx.setLineDash([3, 4]);
      ctx.beginPath(); ctx.moveTo(R.x, sy + 0.5); ctx.lineTo(R.x + R.w, sy + 0.5); ctx.moveTo(sx + 0.5, R.y); ctx.lineTo(sx + 0.5, R.y + R.h); ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = T.detect; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(sx, sy, 6, 0, Math.PI * 2); ctx.stroke(); ctx.lineWidth = 1;
    }
    if (v.th && this.split > 0.001 && this.split < 0.999) {
      const sx = R.x + this.split * R.w, sy = R.y + R.h / 2;
      ctx.font = `600 10px ${SANS}`; ctx.textBaseline = "top";
      ctx.textAlign = "right"; haloText(ctx, "ESTIMATE", sx - 8, R.y + 6, T.ink);
      ctx.textAlign = "left"; haloText(ctx, "THEORY", sx + 8, R.y + 6, T.theory);
      ctx.save();
      ctx.fillStyle = T.halo; ctx.beginPath(); ctx.arc(sx, sy, 10, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = T.theory; ctx.beginPath(); ctx.arc(sx, sy, 8.5, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = T.isLight ? "#fff" : "#090b11"; ctx.lineWidth = 1.45; ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.beginPath();
      ctx.moveTo(sx - 2.2, sy - 2.6); ctx.lineTo(sx - 4.4, sy); ctx.lineTo(sx - 2.2, sy + 2.6);
      ctx.moveTo(sx + 2.2, sy - 2.6); ctx.lineTo(sx + 4.4, sy); ctx.lineTo(sx + 2.2, sy + 2.6);
      ctx.stroke();
      ctx.restore();
    }
  }

  _colorbar(ctx, r) {
    const v = this.view;
    const x = r.width - 13, y0 = this.mode === "map" ? MARGIN.t + 4 : 14, hgt = Math.min(120, r.height * 0.32);
    const g = ctx.createLinearGradient(0, y0 + hgt, 0, y0);
    for (let i = 0; i <= 16; i++) g.addColorStop(i / 16, lutCss(this.cmap, i / 16));
    ctx.fillStyle = g;
    ctx.fillRect(x, y0, 6, hgt);
    ctx.strokeStyle = T.hairline; ctx.strokeRect(x + 0.5, y0 + 0.5, 5, hgt - 1);
    ctx.font = `10px ${MONO}`; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    haloText(ctx, v.scaleHi, x - 4, y0 + 4, T.ink2);
    haloText(ctx, v.scaleLo, x - 4, y0 + hgt - 4, T.ink2);
    ctx.save(); ctx.translate(x - 4, y0 + hgt / 2); ctx.textAlign = "right";
    haloText(ctx, v.label, 0, 0, T.ink3); ctx.restore();
  }

  _tooltip() {
    const t = this.tip, h = this.hover, v = this.view;
    if (!h || !v) { t.style.opacity = 0; return; }
    const val = this.valueAt(h.uvx, h.uvy);
    const near = this.feats.reduce((b, ft) => (Math.abs(ft.alpha - h.alpha) < Math.abs((b?.alpha ?? 1e9) - h.alpha) ? ft : b), null);
    const tol = 2.5 * (v.hi - v.lo) / v.rows;
    const f1 = h.f + h.alpha / 2, f2 = v.conj ? h.alpha / 2 - h.f : h.f - h.alpha / 2;
    t.innerHTML = `<div><b>α</b> ${fmtA(h.alpha)} &nbsp; <b>f</b> ${fmtF(h.f)}</div>
      <div class="dim">${v.quantity === "C" ? "|C|" : "|S|"} ≈ ${v.readout(val)}</div>
      <div class="dim">pair ${fmtF(f1)} ${v.conj ? "·" : "×"} ${fmtF(f2)}${v.conj ? "" : "*"}</div>
      ${near && Math.abs(near.alpha - h.alpha) < tol ? `<div class="th">theory: ${near.label}</div>` : ""}`;
    const [px, py] = this.hoverPx;
    const rect = this.ovl.getBoundingClientRect();
    placeTip(t, px, py, rect.width, rect.height, 14);
    t.style.opacity = 1;
  }
}

function fmtTick(a) {
  const s = Math.abs(a) < 1e-12 ? "0" : Math.abs(a) < 0.01 ? a.toFixed(4) : Math.abs(a) < 0.1 ? a.toFixed(3) : a.toFixed(2);
  return s.replace("-", "−");
}

