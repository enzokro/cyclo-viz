// Small DOM, math and formatting helpers shared by every panel.
import { T } from "./theme.js";

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "style" && typeof v === "object") Object.assign(e.style, v);
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "html") e.innerHTML = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null) e.append(c.nodeType ? c : document.createTextNode(c));
  return e;
}

export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, t) => a + (b - a) * t;
export const TAU = Math.PI * 2;

export function debounce(fn, ms) {
  let t;
  return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
}

// Canvas sized to its CSS box at true device-pixel resolution. Returns the 2D context (or null for GL).
export function fitCanvas(canvas, ctxType = "2d") {
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  const r = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  if (ctxType !== "2d") return null;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(w / Math.max(1, r.width), 0, 0, h / Math.max(1, r.height), 0, 0);
  return ctx;
}

export function observeSize(elem, cb) {
  const ro = new ResizeObserver(() => cb());
  ro.observe(elem);
  return ro;
}

// "Nice" tick positions covering [lo, hi].
export function ticks(lo, hi, n = 5) {
  const span = hi - lo;
  if (!(span > 0)) return [lo];
  const step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const err = step0 / mag;
  const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(12));
  return out;
}

export function fmt(x, digits = 3) {
  if (x == null || !isFinite(x)) return "—";
  const a = Math.abs(x);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return x.toExponential(2);
  return x.toFixed(Math.max(0, digits - Math.max(0, Math.floor(Math.log10(a || 1)) + 1) + 1)).replace(/\.?0+$/, (m) => (m.includes(".") ? "" : m)) || "0";
}

export const fmtF = (x) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(4);
export const fmtA = (x) => (x < 0 ? "−" : "") + Math.abs(x).toFixed(Math.abs(x) < 0.01 ? 5 : 4);

// Draw text snapped to integer pixels with a crisp halo so it reads sharply over any data.
export function haloText(ctx, text, x, y, color = T.ink, halo = T.halo) {
  const rx = Math.round(x), ry = Math.round(y);
  ctx.lineWidth = 2.4; ctx.strokeStyle = halo; ctx.lineJoin = "round";
  ctx.strokeText(text, rx, ry);
  ctx.fillStyle = color; ctx.fillText(text, rx, ry);
}

export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// complex helpers on interleaved Float32Arrays
export const cabs = (a, i) => Math.hypot(a[2 * i], a[2 * i + 1]);
export function cmags(a) {
  const n = a.length / 2, out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = Math.hypot(a[2 * i], a[2 * i + 1]);
  return out;
}

// Scroll a doc container (or window on narrow screens) to a target element without ever
// scrolling the outer desktop document/topbar via Element.scrollIntoView().
export function scrollContainerTo(sc, target, { smooth = true, offset = 18 } = {}) {
  if (!target) return 0;
  const scCanScroll = sc && sc.scrollHeight > sc.clientHeight + 1 && getComputedStyle(sc).overflowY !== "visible";
  const behavior = smooth ? "smooth" : "auto";
  if (scCanScroll) {
    const top = Math.max(0, sc.scrollTop + target.getBoundingClientRect().top - sc.getBoundingClientRect().top - offset);
    sc.scrollTo({ top, behavior });
    if (window.scrollY !== 0) window.scrollTo(0, 0);
    return top;
  }
  const barH = document.querySelector(".topbar")?.getBoundingClientRect().height || 52;
  const top = Math.max(0, window.scrollY + target.getBoundingClientRect().top - barH - 14);
  window.scrollTo({ top, behavior });
  return top;
}

export function scrollIntoList(list, item, pad = 6) {
  if (!list || !item) return;
  const lr = list.getBoundingClientRect();
  const ir = item.getBoundingClientRect();
  if (ir.top < lr.top + pad) list.scrollTop -= (lr.top + pad) - ir.top;
  else if (ir.bottom > lr.bottom - pad) list.scrollTop += ir.bottom - (lr.bottom - pad);
}
