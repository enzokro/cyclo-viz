// Unified OKLab-calibrated color architecture: single source of truth for CSS variables,
// Canvas2D plots, and WebGL2 shaders across Obsidian (default), Phosphor, and Paper themes.

export function hexRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function hexVec3(hex) {
  const [r, g, b] = hexRgb(hex);
  return [r / 255, g / 255, b / 255];
}

export function rgba(hex, a) {
  const [r, g, b] = hexRgb(hex);
  return `rgba(${r},${g},${b},${a})`;
}

export const THEMES = {
  obsidian: {
    id: "obsidian",
    label: "Obsidian",
    tagline: "Neutral obsidian slate · warm amber & glacial cyan",
    isLight: false,
    heroCmap: "obsidian",
    wfCmap: "phosphor",
    momCmap: "obsidian",
    momDiv: "berlin",
    nc: "#f2a65a",
    conj: "#4dc8f0",
    theory: "#9d8cff",
    detect: "#f8f4dc",
    accent: "#4fd1a5",
    danger: "#e8636f",
    ink: "#f3f5fa",
    ink2: "#b6bfd2",
    ink3: "#8490a8",
    psdLine: "rgba(238,241,247,0.92)",
    psdFill: "rgba(77,200,240,0.14)",
    grid: "rgba(255,255,255,0.048)",
    axis: "rgba(255,255,255,0.13)",
    hairline: "rgba(255,255,255,0.16)",
    subtle: "rgba(255,255,255,0.075)",
    cursor: "rgba(255,255,255,0.26)",
    errBar: "rgba(255,255,255,0.58)",
    halo: "rgba(9,10,14,0.88)",
    glBg: [0.047, 0.055, 0.075],
    glGrid: [0.075, 0.082, 0.1],
    glMapOut: [0.055, 0.06, 0.076],
    glFrame: [0.36, 0.4, 0.5, 0.46],
    sources: ["#f2a65a", "#4dc8f0", "#4fd1a5", "#f07b94", "#9d8cff", "#f8f4dc"],
    orders: { 2: "#4fd1a5", 4: "#f2a65a", 6: "#4dc8f0" },
    css: {
      "--bg": "#07090d",
      "--bg-2": "#0c0f16",
      "--panel-a": "rgba(17, 20, 29, 0.94)",
      "--panel-b": "rgba(11, 13, 19, 0.97)",
      "--card-a": "rgba(23, 27, 38, 0.82)",
      "--card-b": "rgba(14, 17, 25, 0.88)",
      "--bar-bg": "rgba(9, 11, 17, 0.86)",
      "--brief-a": "rgba(18, 22, 32, 0.84)",
      "--brief-b": "rgba(12, 14, 21, 0.88)",
      "--line": "rgba(255, 255, 255, 0.078)",
      "--line-2": "rgba(255, 255, 255, 0.138)",
      "--line-3": "rgba(255, 255, 255, 0.23)",
      "--hover-bg": "rgba(255, 255, 255, 0.065)",
      "--elev-bg": "rgba(255, 255, 255, 0.032)",
      "--active-bg": "rgba(255, 255, 255, 0.11)",
      "--text": "#f3f5fa",
      "--text-2": "#b6bfd2",
      "--text-3": "#8490a8",
      "--nc": "#f2a65a",
      "--conj": "#4dc8f0",
      "--theory": "#9d8cff",
      "--detect": "#f8f4dc",
      "--accent": "#4fd1a5",
      "--danger": "#e8636f",
      "--glow-1": "rgba(96, 114, 175, 0.11)",
      "--glow-2": "rgba(42, 132, 152, 0.075)",
      "--overlay-bg": "rgba(10, 12, 18, 0.96)",
      "--modal-a": "#151822",
      "--modal-b": "#0e1017",
      "--hud-bg": "rgba(8, 9, 13, 0.74)",
      "--thumb-bg": "#f2f4fa",
      "--thumb-ring": "rgba(10, 12, 18, 0.85)",
      "--option-bg": "#141722",
    },
  },

  phosphor: {
    id: "phosphor",
    label: "Phosphor",
    tagline: "Maritime RF lab · seafoam teal, sky & oscilloscope gold",
    isLight: false,
    heroCmap: "phosphor",
    wfCmap: "phosphor",
    momCmap: "phosphor",
    momDiv: "berlin",
    nc: "#38d9c0",
    conj: "#64b5ff",
    theory: "#f5c451",
    detect: "#f2f7fc",
    accent: "#38d9c0",
    danger: "#f26b7a",
    ink: "#f0f7fc",
    ink2: "#aac2d6",
    ink3: "#7994ac",
    psdLine: "rgba(236,244,250,0.92)",
    psdFill: "rgba(56,217,192,0.14)",
    grid: "rgba(148,210,255,0.055)",
    axis: "rgba(148,210,255,0.16)",
    hairline: "rgba(148,210,255,0.18)",
    subtle: "rgba(148,210,255,0.08)",
    cursor: "rgba(220,240,255,0.28)",
    errBar: "rgba(220,240,255,0.6)",
    halo: "rgba(5,10,17,0.9)",
    glBg: [0.032, 0.054, 0.086],
    glGrid: [0.06, 0.1, 0.14],
    glMapOut: [0.038, 0.062, 0.095],
    glFrame: [0.28, 0.45, 0.58, 0.48],
    sources: ["#38d9c0", "#64b5ff", "#f5c451", "#f28599", "#a89bff", "#f2f7fc"],
    orders: { 2: "#38d9c0", 4: "#f5c451", 6: "#64b5ff" },
    css: {
      "--bg": "#060a11",
      "--bg-2": "#0a111c",
      "--panel-a": "rgba(13, 21, 33, 0.92)",
      "--panel-b": "rgba(8, 13, 22, 0.96)",
      "--card-a": "rgba(18, 28, 43, 0.78)",
      "--card-b": "rgba(11, 18, 29, 0.84)",
      "--bar-bg": "rgba(6, 10, 17, 0.84)",
      "--brief-a": "rgba(14, 22, 35, 0.82)",
      "--brief-b": "rgba(9, 15, 25, 0.86)",
      "--line": "rgba(148, 208, 255, 0.095)",
      "--line-2": "rgba(148, 208, 255, 0.16)",
      "--line-3": "rgba(148, 208, 255, 0.27)",
      "--hover-bg": "rgba(148, 208, 255, 0.08)",
      "--elev-bg": "rgba(148, 208, 255, 0.038)",
      "--active-bg": "rgba(148, 208, 255, 0.13)",
      "--text": "#f0f7fc",
      "--text-2": "#aac2d6",
      "--text-3": "#7994ac",
      "--nc": "#38d9c0",
      "--conj": "#64b5ff",
      "--theory": "#f5c451",
      "--detect": "#f2f7fc",
      "--accent": "#38d9c0",
      "--danger": "#f26b7a",
      "--glow-1": "rgba(42, 134, 176, 0.14)",
      "--glow-2": "rgba(38, 182, 156, 0.08)",
      "--overlay-bg": "rgba(7, 12, 20, 0.96)",
      "--modal-a": "#101a29",
      "--modal-b": "#09101a",
      "--hud-bg": "rgba(6, 10, 17, 0.78)",
      "--thumb-bg": "#edf6fc",
      "--thumb-ring": "rgba(6, 10, 17, 0.85)",
      "--option-bg": "#0e1724",
    },
  },

  paper: {
    id: "paper",
    label: "Paper",
    tagline: "Archival alabaster · burnt sienna, cobalt & royal iris",
    isLight: true,
    heroCmap: "obsidian",
    wfCmap: "ink",
    momCmap: "ink",
    momDiv: "berlin",
    nc: "#c95b16",
    conj: "#0074b7",
    theory: "#6847e8",
    detect: "#141824",
    accent: "#0e8a64",
    danger: "#c9384a",
    ink: "#141824",
    ink2: "#3f485e",
    ink3: "#616b82",
    psdLine: "rgba(20,24,36,0.9)",
    psdFill: "rgba(0,116,183,0.12)",
    grid: "rgba(20,24,36,0.065)",
    axis: "rgba(20,24,36,0.18)",
    hairline: "rgba(20,24,36,0.18)",
    subtle: "rgba(20,24,36,0.09)",
    cursor: "rgba(20,24,36,0.32)",
    errBar: "rgba(20,24,36,0.55)",
    halo: "rgba(255,255,255,0.9)",
    glBg: [0.985, 0.982, 0.972],
    glGrid: [0.85, 0.84, 0.81],
    glMapOut: [0.92, 0.91, 0.885],
    glFrame: [0.25, 0.28, 0.36, 0.45],
    sources: ["#c95b16", "#0074b7", "#0e8a64", "#c9384a", "#6847e8", "#8f6a00"],
    orders: { 2: "#0e8a64", 4: "#c95b16", 6: "#0074b7" },
    css: {
      "--bg": "#f4f2ec",
      "--bg-2": "#ebe8e0",
      "--panel-a": "#ffffff",
      "--panel-b": "#fbfaf6",
      "--card-a": "#ffffff",
      "--card-b": "#f8f6f0",
      "--bar-bg": "rgba(249, 247, 242, 0.91)",
      "--brief-a": "#ffffff",
      "--brief-b": "#faf9f5",
      "--line": "rgba(18, 22, 34, 0.10)",
      "--line-2": "rgba(18, 22, 34, 0.165)",
      "--line-3": "rgba(18, 22, 34, 0.28)",
      "--hover-bg": "rgba(20, 24, 36, 0.055)",
      "--elev-bg": "rgba(20, 24, 36, 0.035)",
      "--active-bg": "rgba(20, 24, 36, 0.095)",
      "--text": "#141824",
      "--text-2": "#3f485e",
      "--text-3": "#616b82",
      "--nc": "#c95b16",
      "--conj": "#0074b7",
      "--theory": "#6847e8",
      "--detect": "#141824",
      "--accent": "#0e8a64",
      "--danger": "#c9384a",
      "--glow-1": "rgba(104, 71, 232, 0.04)",
      "--glow-2": "rgba(0, 116, 183, 0.035)",
      "--overlay-bg": "rgba(255, 255, 255, 0.98)",
      "--modal-a": "#ffffff",
      "--modal-b": "#f8f6f1",
      "--hud-bg": "rgba(255, 255, 255, 0.85)",
      "--thumb-bg": "#141824",
      "--thumb-ring": "rgba(255, 255, 255, 0.95)",
      "--option-bg": "#ffffff",
    },
  },
};

export const THEME_LIST = [THEMES.paper, THEMES.obsidian, THEMES.phosphor];
export const COLORMAP_LIST = ["obsidian", "phosphor", "magma", "inferno", "viridis", "cividis", "ink"];

// Live mutable token object imported by every Canvas2D / WebGL2 module.
export const T = { ...THEMES.paper };
const listeners = new Set();

export function onThemeChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function loadSavedTheme() {
  try {
    const saved = localStorage.getItem("cyclo-theme");
    if (saved && THEMES[saved]) return saved;
  } catch { /* storage blocked */ }
  return "paper";
}

function buildFaviconDataUri(th) {
  const bg = th.isLight ? "#f4f2ec" : (th.id === "phosphor" ? "#07101b" : "#0b0e15");
  const rim = th.isLight ? "#141824" : "#ffffff";
  const rimOp = th.isLight ? "0.15" : "0.16";
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">` +
    `<rect x="0.5" y="0.5" width="31" height="31" rx="7.5" fill="${bg}" stroke="${rim}" stroke-opacity="${rimOp}"/>` +
    `<path d="M22.24 9.84A9.2 9.2 0 1 0 22.24 22.16" fill="none" stroke="${th.ink}" stroke-width="2.5" stroke-linecap="round"/>` +
    `<circle cx="15.4" cy="16" r="1.45" fill="${th.ink}" fill-opacity="0.48"/>` +
    `<circle cx="24.6" cy="16" r="2.55" fill="${th.nc}"/>` +
    `</svg>`;
  return `data:image/svg+xml,${encodeURIComponent(svg)}`;
}

export function applyTheme(id) {
  const th = THEMES[id] || THEMES.paper;
  Object.assign(T, th);
  const root = document.documentElement;
  root.dataset.theme = th.id;
  root.style.colorScheme = th.isLight ? "light" : "dark";
  for (const [k, v] of Object.entries(th.css)) root.style.setProperty(k, v);
  const fav = document.getElementById("app-favicon");
  if (fav) fav.href = buildFaviconDataUri(th);
  const tc = document.getElementById("app-theme-color");
  if (tc && th.css["--bg"]) tc.setAttribute("content", th.css["--bg"]);
  try { localStorage.setItem("cyclo-theme", th.id); } catch { /* ignore */ }
  for (const fn of listeners) fn(T);
  return T;
}
