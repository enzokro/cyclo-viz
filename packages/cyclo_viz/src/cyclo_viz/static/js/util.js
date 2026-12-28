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
  const maxDpr = ctxType === "gl" && window.matchMedia?.("(pointer: coarse)").matches ? 2 : 3;
  const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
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

export const fmtF = (x) => {
  const v = Math.abs(x) < 1e-12 ? 0 : x;
  return (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(4);
};
export const fmtA = (x) => {
  const v = Math.abs(x) < 1e-12 ? 0 : x;
  return (v < 0 ? "−" : "") + Math.abs(v).toFixed(Math.abs(v) < 0.01 ? 5 : 4);
};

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

export function isContainerScrollable(sc) {
  if (!sc) return false;
  const oy = getComputedStyle(sc).overflowY;
  return oy === "auto" || oy === "scroll" || oy === "overlay";
}

// Scroll a doc container (or window on narrow screens) to a target element without ever
// scrolling the outer desktop document/topbar via Element.scrollIntoView().
export function scrollContainerTo(sc, target, { smooth = true, offset = 18 } = {}) {
  if (!target) return 0;
  const behavior = smooth ? "smooth" : "auto";
  if (isContainerScrollable(sc)) {
    const top = Math.max(0, sc.scrollTop + target.getBoundingClientRect().top - sc.getBoundingClientRect().top - offset);
    sc.scrollTo({ top, behavior });
    if (window.scrollY !== 0) window.scrollTo(0, 0);
    return top;
  }
  const barH = document.querySelector(".topbar")?.getBoundingClientRect().height || 52;
  const toc = sc?.querySelector(".doc-toc");
  const tocList = toc?.querySelector(".doc-toc-list");
  const tocStickyH = toc && tocList && getComputedStyle(toc).position === "sticky" && getComputedStyle(tocList).flexDirection === "row"
    ? toc.getBoundingClientRect().height
    : 0;
  const top = Math.max(0, window.scrollY + target.getBoundingClientRect().top - barH - tocStickyH - offset);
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

// Position an absolute canvas tooltip safely within [6, W-6] × [6, H-6] without shrink-wrap lag.
export function placeTip(tip, px, py, W, H, pad = 12) {
  tip.style.left = "0px";
  tip.style.top = "0px";
  const tw = tip.offsetWidth || 180, th = tip.offsetHeight || 48;
  const x = px + pad + tw > W - 6 ? Math.max(6, px - tw - pad) : Math.max(6, px + pad);
  const y = py - th - 8 < 6 ? Math.min(Math.max(6, H - th - 6), py + pad) : Math.max(6, py - th - 8);
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}

// Dynamic edge-fade cue for horizontally scrollable strips (only fades edges that actually overflow).
export function bindScrollFade(node, { wheelX = false } = {}) {
  if (!node) return { update() {}, disconnect() {} };
  node.classList.add("scroll-fade");
  const update = () => {
    const maxScroll = node.scrollWidth - node.clientWidth;
    if (maxScroll <= 3) {
      node.classList.remove("fade-l", "fade-r");
      return;
    }
    node.classList.toggle("fade-l", node.scrollLeft > 4);
    node.classList.toggle("fade-r", node.scrollLeft < maxScroll - 4);
  };
  const onWheel = (e) => {
    if (!wheelX || node.scrollWidth <= node.clientWidth + 2) return;
    if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
      e.preventDefault();
      node.scrollLeft += e.deltaY;
    }
  };
  node.addEventListener("scroll", update, { passive: true });
  if (wheelX) node.addEventListener("wheel", onWheel, { passive: false });
  const ro = new ResizeObserver(update);
  ro.observe(node);
  const mo = new MutationObserver(update);
  mo.observe(node, { childList: true, subtree: true, characterData: true });
  document.fonts?.ready?.then(update);
  requestAnimationFrame(update);
  return {
    update: () => requestAnimationFrame(update),
    disconnect: () => {
      ro.disconnect();
      mo.disconnect();
      node.removeEventListener("scroll", update);
      if (wheelX) node.removeEventListener("wheel", onWheel);
    },
  };
}

// Center an active horizontal TOC pill inside its scrollable nav rail (never scrolls the viewport).
export function centerTocChip(link) {
  const nav = link?.closest(".doc-toc-list");
  if (!nav || nav.scrollWidth <= nav.clientWidth + 2) return;
  const targetLeft = link.offsetLeft - (nav.clientWidth - link.offsetWidth) / 2;
  nav.scrollTo({ left: Math.max(0, targetLeft), behavior: "smooth" });
}

// Responsive IntersectionObserver + bottom-of-scroll spy that works for both desktop container
// scrolling (.doc-page) and tablet/mobile window scrolling (and rebuilds on rotation/resize).
export function bindDocScrollSpy(root, getNodes, setActive) {
  let io = null;
  let nodes = [];
  const mq = window.matchMedia("(max-width: 1180px)");

  const rebuild = () => {
    io?.disconnect();
    nodes = getNodes().filter(Boolean);
    if (!nodes.length) return;
    const useContainer = isContainerScrollable(root);
    io = new IntersectionObserver((entries) => {
      if (root.hidden) return;
      const vis = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
      if (vis[0]) setActive(vis[0].target.id);
    }, { root: useContainer ? root : null, rootMargin: useContainer ? "-12% 0px -70% 0px" : "-18% 0px -65% 0px", threshold: 0 });
    for (const n of nodes) io.observe(n);
  };

  const onScroll = () => {
    if (root.hidden || !nodes.length) return;
    if (isContainerScrollable(root)) {
      if (root.scrollTop < 40) { setActive(nodes[0].id); return; }
      if (root.scrollHeight > root.clientHeight + 2 && root.scrollTop + root.clientHeight >= root.scrollHeight - 24) {
        setActive(nodes[nodes.length - 1].id);
      }
    } else {
      if (window.scrollY < 40) { setActive(nodes[0].id); return; }
      const docH = document.documentElement.scrollHeight;
      if (docH > window.innerHeight + 2 && window.scrollY + window.innerHeight >= docH - 28) {
        setActive(nodes[nodes.length - 1].id);
      }
    }
  };

  root.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("scroll", onScroll, { passive: true });
  mq.addEventListener?.("change", rebuild);
  rebuild();
  return { refresh: rebuild };
}
