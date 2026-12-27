// Equations, accessible "i" popovers for every panel, timing telemetry inspector, and the Primer.
import { $, bindDocScrollSpy, bindScrollFade, centerTocChip, el, scrollContainerTo } from "./util.js";

export function tex(src, node, display = false) {
  if (window.katex) {
    try { window.katex.render(src, node, { throwOnError: false, displayMode: display }); return node; } catch { /* fall through */ }
  }
  node.textContent = src;
  node.style.fontFamily = "var(--mono)";
  return node;
}

const INFO = {
  hero: {
    title: "Spectral correlation plane",
    body: [
      "Each point (f, α) measures whether spectral components at <em>f + α/2</em> and <em>f − α/2</em> are correlated. Stationary signals are non-zero only at α = 0 (the PSD); cyclostationary signals concentrate along discrete cycle frequencies α.",
      "Coherence |C| normalises correlation to [0, 1]; |S| is its unnormalised level (dB). Conjugate pairs correlate X(f + α/2) with X(α/2 − f). For unstaggered linear modulations without I/Q imbalance, conjugate features vanish whenever E{a²} = 0 (QPSK, QAM, 8PSK) and appear near 2f₀ + k/T₀ when E{a²} ≠ 0 (BPSK, ASK, AM). Half-symbol I/Q stagger (OQPSK, MSK) and h = ½ binary CPM (GMSK) break the cancellation despite E{a²} = 0, placing features at 2f₀ ± R<sub>b</sub>/2.",
      "Use the <em>est / th</em> wipe to compare against exact theory. Drag to orbit, scroll or pinch to zoom, double-click or tap Reset to recenter, click or tap any peak to link views.",
    ],
    eq: String.raw`\begin{gathered}C^{\alpha}(f)=\frac{S^{\alpha}(f)}{\sqrt{S^{0}(f{+}\frac{\alpha}{2})\,S^{0}(\pm(f{-}\frac{\alpha}{2}))}}\\[5pt]S_x^{\alpha}(f)=\int R_x^{\alpha}(\tau)\,e^{-i2\pi f\tau}\,d\tau\end{gathered}`,
    how: "FAM (Roberts, Brown & Loomis 1991) or Fast-SC (Antoni et al. 2017), full-record smooth_len, 2× padded in α, equalised by R_w(δ). Theory sums discrete-time aliases explicitly.",
  },
  cdp: {
    title: "Cycle-domain profile",
    body: [
      "The active plane (FAM or Fast-SC) collapsed onto α: max<sub>f</sub> |C<sup>α</sup>(f)|, with its bounded-Beta H₀ guide (red dashed). Peaks mark symbol rates, twice the carrier, code periods, and fault rates.",
      "Gold dots are blind SSCA detections: each cell's |S|²/V is normalised against its Gaussian null variance (inflated per α-block by empirical median/ln 2 whenever non-Gaussian excess exceeds 1 + 3 SE), thresholded at ln(n/p<sub>fa</sub>), and screened across 8 time segments via an approximate F(2, 14) test (maximized over ±2/N de-rotation with multiplicity and Bonferroni correction) to reject isolated bursts. Violet diamonds are exact theory.",
    ],
    eq: String.raw`\frac{|\hat S^{\alpha}(f)|^2}{V_{H_0}(f,\alpha)}\;\sim\;\mathrm{Exp}(1)\quad\text{under }H_0\text{ (stationary Gaussian)}`,
    how: "SSCA (Brown & Loomis 1993) at Δα = 1/N (2× padded), Bonferroni threshold ln(n/p_fa). Press J / K to step through peaks.",
  },
  slice: {
    title: "α-slice",
    body: [
      "One cycle frequency α plotted across spectral frequency f. Shift the signal by −α/2 and +α/2 so both components land on f, then take their Welch cross-spectrum.",
      "The shaded band is ±2σ Welch standard error (including Isserlis' improper pairing |S<sub>c</sub>(2f)|²). For bandlimited PSK, non-conjugate features live solely in the roll-off overlap.",
    ],
    eq: String.raw`\begin{gathered}S_{x^{(*)}}^{\alpha}(f)=S_{uv}(f)\\[4pt]u(t)=x(t)e^{-i\pi\alpha t},\quad v(t)=x^{(*)}(t)e^{+i\pi\alpha t}\end{gathered}`,
    how: "Time-smoothed cyclic periodogram (`scf_slice(..., err=True)`); v uses x(t) for S_x^α and x*(t) for conjugate S_{x*}^α.",
  },
  hos: {
    title: "Higher-order cyclic cumulants",
    body: [
      "Cumulants strip out every lower-order moment contribution. Gaussian noise vanishes above order two, so the pattern over (n, m) identifies the constellation even in heavy noise.",
      "Carrier f₀ and rate 1/T are estimated blind before sine-wave extraction; non-zero-mean signals subtract first-order lines automatically.",
    ],
    eq: String.raw`C_x^{\alpha}(n,m)=\Big\langle\Big[\sum_{P}(-1)^{|P|-1}(|P|-1)!\prod_{\nu\in P}R_{\nu}(t)\Big]e^{-i2\pi\alpha t}\Big\rangle_t`,
    how: "Sine-wave extraction → moment-to-cumulant formula (Gardner & Spooner 1994), plotted as |C(n,m)|^{2/n}/P with 8-block batch-means standard errors.",
  },
  wf: {
    title: "Channelizer",
    body: [
      "An STFT filter bank. Each waterfall column tracks one channel's power over time; the PSD above is its time average.",
      "Click or tap any two sub-bands to correlate them directly (hold ⌥ / Alt on desktop, or switch the NC / Conj toggle on touch). The arc connects the selected pair; its span is α.",
    ],
    eq: String.raw`X(t,f)=\sum_n w(n-t)\,x(n)\,e^{-i2\pi f n}`,
    how: "256-point Hann STFT ring buffer; 512-point Welch PSD with exact theory dashed and first-order lines marked.",
  },
  probe: {
    title: "Sub-band probe",
    body: [
      "Demodulates sub-bands f₁ and f₂ to baseband and multiplies frame by frame. Each dot is one product; their running mean (gold vector) converges to C<sup>α</sup>(f).",
      "Under H₀ the cloud is circular and the mean hovers around the red ~1/√K null-expectation circle. At a true cycle frequency the mean locks onto the violet theory radius.",
    ],
    eq: String.raw`\hat C^{\alpha}(f)=\frac{1}{K}\sum_{m=1}^{K}\frac{X_m(f_1)\,X_m^{(*)}(f_2)}{\sqrt{P_1 P_2}}`,
    how: "`cyclo_learn.subband_probe` / `cyclo_learn.ProbeStream` at exact frequencies f₁, f₂ (Hann window, 50% overlap).",
  },
  moments: {
    title: "Cyclic moments",
    body: [
      "In time, the autocorrelation R(t, τ) = E{x(t + τ/2) x*(t − τ/2)} oscillates periodically in t. Its Fourier coefficients R<sup>α</sup>(τ) form a Fourier pair with S<sup>α</sup>(f).",
      "Toggle harmonics below or press <em>synthesize</em> to build R(t, τ) term by term. The bottom trace shows instantaneous power R(t, 0) and first-order mean m(t).",
    ],
    eq: String.raw`\begin{gathered}R_x(t,\tau)=\sum_{\alpha}R_x^{\alpha}(\tau)\,e^{i2\pi\alpha t}\\[4pt]m_x(t)=\sum_{\beta}M_x^{\beta}\,e^{i2\pi\beta t}\end{gathered}`,
    how: "`cyclo_learn.cyclic_autocorrelation` (snapshot) and `cyclo_learn.CAFStream` (live NC + conjugate).",
  },
};

let _activeAnchor = null;
let _returnFocus = null;
let _telemetryOpen = false;

function positionPopover(pop, anchor) {
  _activeAnchor = anchor;
  let focusClose = false;
  if (!pop.classList.contains("on")) {
    const ae = document.activeElement;
    const usable = ae && ae !== document.body && !ae.closest('#cmd-modal, [aria-hidden="true"]');
    _returnFocus = usable ? ae : ($("#cmd-trigger") || anchor);
    if (!usable) focusClose = true;
  }
  const bd = $("#popover-backdrop");
  const isSheet = window.matchMedia?.("(max-width: 768px)").matches;
  pop.classList.add("on");
  pop.classList.toggle("sheet", Boolean(isSheet));
  pop.setAttribute("aria-modal", isSheet ? "true" : "false");
  pop.setAttribute("aria-hidden", "false");
  if (bd) bd.hidden = !isSheet;
  if (isSheet) {
    pop.style.left = "";
    pop.style.top = "";
    requestAnimationFrame(() => pop.querySelector(".cmd-close")?.focus({ preventScroll: true }));
    return;
  }
  const w = pop.offsetWidth, h = pop.offsetHeight;
  const barH = document.querySelector(".topbar")?.getBoundingClientRect().height || 52;
  if (!anchor) {
    pop.style.left = `${Math.max(12, Math.round((window.innerWidth - w) / 2))}px`;
    pop.style.top = `${Math.round(barH + 12)}px`;
    requestAnimationFrame(() => pop.querySelector(".cmd-close")?.focus({ preventScroll: true }));
    return;
  }
  const r = anchor.getBoundingClientRect();
  pop.style.left = `${Math.max(12, Math.min(window.innerWidth - w - 12, r.right - w))}px`;
  pop.style.top = `${r.bottom + 8 + h > window.innerHeight ? Math.max(barH + 8, r.top - h - 8) : r.bottom + 8}px`;
  if (focusClose) requestAnimationFrame(() => pop.querySelector(".cmd-close")?.focus({ preventScroll: true }));
}

export function closePopover() {
  const pop = $("#popover");
  const bd = $("#popover-backdrop");
  const hadFocus = Boolean(pop && pop.contains(document.activeElement)) || document.activeElement === document.body;
  const target = _returnFocus;
  _activeAnchor = null;
  _returnFocus = null;
  _telemetryOpen = false;
  if (bd) bd.hidden = true;
  if (!pop) return;
  pop.classList.remove("on", "sheet");
  pop.setAttribute("aria-modal", "false");
  pop.setAttribute("aria-hidden", "true");
  if (hadFocus && target?.isConnected && typeof target.focus === "function") {
    try { target.focus(); } catch { /* ignore */ }
  }
}

export function buildTelemetryGrid(meta, live, { compact = false } = {}) {
  const grid = el("div", { class: "tm-grid" });
  if (!meta) return grid;
  const tm = meta.timings || {};
  const r = live?.resolution || meta.resolution || {};
  const addRow = (k, v) => grid.append(el("span", {}, k), el("b", {}, v));
  const dt = Math.round(r.dt || 0);
  const bt = Math.round((r.dt || 0) * (r.df || 0));
  const dfDen = Math.round(1 / (r.df || 1 / 128));
  addRow("Device", meta.device || "cpu");
  addRow(compact ? "Block N" : "Block N", compact ? `${meta.n} (n₀=${meta.n0})` : `${meta.n} samples (n₀ = ${meta.n0})`);
  addRow(compact ? "Δf" : "Resolution Δf", `1/${dfDen}`);
  addRow(compact ? "Δt · Δf" : "Integration Δt", compact ? `${bt} (Δt ${dt})` : `${dt} samples (Δt·Δf = ${bt})`);
  addRow(compact ? "Averages K" : "Effective averages K", `${(r.K || 0).toFixed(1)}`);
  if (tm.render != null) addRow("Render", `${tm.render} ms`);
  if (tm.plane_nc != null) addRow(compact ? "Plane" : "Plane (NC + Conj)", `${((tm.plane_nc || 0) + (tm.plane_c || 0)).toFixed(1)} ms`);
  if (tm.theory_nc != null || tm.theory_c != null) addRow(compact ? "Theory" : "Exact theory", `${((tm.theory_nc || 0) + (tm.theory_c || 0)).toFixed(1)} ms`);
  if (tm.search_nc != null) addRow(compact ? "SSCA" : "Blind SSCA search", `${((tm.search_nc || 0) + (tm.search_c || 0)).toFixed(1)} ms`);
  if (tm.moments != null) addRow(compact ? "Moments" : "Cyclic moments", `${tm.moments} ms`);
  if (tm.total != null) addRow(compact ? "Total" : "Total snapshot", `${tm.total} ms`);
  if (live?.compute_ms != null) addRow(compact ? "Live tick" : "Last live tick", `${live.compute_ms} ms`);
  return grid;
}

export function updateTelemetryPopover(meta, live) {
  if (!_telemetryOpen || !meta) return;
  const pop = $("#popover");
  const old = pop?.querySelector(".tm-grid");
  if (!pop?.classList.contains("on") || !old) return;
  old.replaceWith(buildTelemetryGrid(meta, live));
}

export function showTelemetryPopover(anchor, meta, live) {
  const pop = $("#popover");
  if (!pop || !meta) return;
  if (pop.classList.contains("on") && _activeAnchor === anchor) { closePopover(); return; }
  _telemetryOpen = true;
  pop.replaceChildren(
    el("div", { class: "popover-head" },
      el("h4", {}, "Compute & resolution telemetry"),
      el("button", { type: "button", class: "cmd-close", "aria-label": "Close", onclick: closePopover }, "×"),
    ),
    buildTelemetryGrid(meta, live),
  );
  positionPopover(pop, anchor);
}

export function initPopovers() {
  const pop = $("#popover");
  document.addEventListener("click", (e) => {
    if (e.target.closest("#stats")) return;
    const b = e.target.closest(".info");
    if (!b) { if (!e.target.closest("#popover")) closePopover(); return; }
    if (pop.classList.contains("on") && _activeAnchor === b) { closePopover(); return; }
    let key = b.dataset.info;
    if (key === "slice" && document.querySelector("#side2 .tabsel .on")?.dataset.v === "hos") key = "hos";
    const info = INFO[key];
    if (!info) return;
    _telemetryOpen = false;
    const eq = el("div", { class: "disp" });
    pop.replaceChildren(
      el("div", { class: "popover-head" },
        el("h4", {}, info.title),
        el("button", { type: "button", class: "cmd-close", "aria-label": "Close info popover", onclick: closePopover }, "×"),
      ),
      ...info.body.map((p) => el("p", { html: p })),
      eq,
      el("div", { class: "how", html: info.how }),
    );
    tex(info.eq, eq, true);
    positionPopover(pop, b);
  });
  const bd = $("#popover-backdrop");
  if (bd) bd.addEventListener("click", () => closePopover());
  let lastW = window.innerWidth;
  window.addEventListener("resize", () => {
    if (window.innerWidth !== lastW) { lastW = window.innerWidth; closePopover(); }
  });
}

const PRIMER = [
  {
    n: "01", id: "p-stationary", short: "Stationary",
    title: "Stationary signals: uncorrelated frequencies",
    body: "A wide-sense stationary process has second-order statistics that do not vary in time. In the frequency domain, distinct spectral components are <em>uncorrelated</em>, so the power spectral density S<sub>x</sub>(f) tells the entire second-order story.",
    eq: String.raw`\mathbb{E}\{X(f_1)X^{*}(f_2)\}=S_x(f_1)\,\delta(f_1-f_2)`,
    try: { preset: "noise", label: "Stationary noise" },
  },
  {
    n: "02", id: "p-cyclostationary", short: "Cyclostationary",
    title: "Cyclostationary signals: correlated frequency pairs",
    body: "Modulated waveforms and rotating machines carry periodic clocks: symbol rates, carriers, chip rates, shaft speeds. Their statistics repeat periodically, correlating spectral components separated by discrete <em>cycle frequencies</em> α. At α = 0 the spectral correlation reduces to the PSD.",
    eq: String.raw`S_x^{\alpha}(f)=\lim_{\Delta f\to0}\lim_{\Delta t\to\infty}\Delta f\,\big\langle X_{\Delta f}(t,f+\tfrac{\alpha}{2})\,X^{*}_{\Delta f}(t,f-\tfrac{\alpha}{2})\big\rangle_{\Delta t}`,
    try: { preset: "bpsk", label: "BPSK" },
  },
  {
    n: "03", id: "p-gardner", short: "Frequency-shift view",
    title: "Frequency-shift interpretation",
    body: "Shift one copy of x(t) down by α/2 and another up by α/2. The components originally at f + α/2 and f − α/2 now sit together at f, and their ordinary cross-spectrum is S<sub>x</sub><sup>α</sup>(f). Dividing by the geometric mean of the two PSDs gives the spectral coherence C<sub>x</sub><sup>α</sup>(f), bounded in magnitude by 1.",
    eq: String.raw`\begin{gathered}u=x\,e^{-i\pi\alpha t},\;v=x\,e^{+i\pi\alpha t}:\quad S_x^{\alpha}(f)=S_{uv}(f)\\[5pt]C_x^{\alpha}(f)=\frac{S_x^{\alpha}(f)}{\sqrt{S_x^{0}(f+\frac{\alpha}{2})S_x^{0}(f-\frac{\alpha}{2})}}\end{gathered}`,
    try: { preset: "rolloff", label: "Excess bandwidth" },
  },
  {
    n: "04", id: "p-moments", short: "Time-varying moments",
    title: "Periodic moments in the time domain",
    body: "For a cyclostationary signal, both the mean m<sub>x</sub>(t) and the autocorrelation R<sub>x</sub>(t, τ) are periodic (or almost periodic) in t. Their Fourier series coefficients are the cyclic mean M<sub>x</sub><sup>β</sup> and cyclic autocorrelation R<sub>x</sub><sup>α</sup>(τ), and R<sub>x</sub><sup>α</sup>(τ) transforms over τ into S<sub>x</sub><sup>α</sup>(f).",
    eq: String.raw`\begin{gathered}m_x(t)=\sum_{\beta}M_x^{\beta}e^{i2\pi\beta t},\qquad R_x(t,\tau)=\sum_{\alpha}R_x^{\alpha}(\tau)e^{i2\pi\alpha t}\\[4pt]S_x^{\alpha}(f)=\int R_x^{\alpha}(\tau)e^{-i2\pi f\tau}d\tau\end{gathered}`,
    try: { preset: "rect", layout: "time", label: "Rectangular pulses (Time)" },
  },
  {
    n: "05", id: "p-conjugate", short: "Conjugate features",
    title: "Conjugate spectral correlation",
    body: "Correlating X(f + α/2) with X(α/2 − f) without conjugating the second factor measures the conjugate spectral correlation. For unstaggered i.i.d. linear modulations without I/Q imbalance, circular constellations (E{a²} = 0: QPSK, QAM, 8PSK) produce none, whereas improper signals (E{a²} ≠ 0: BPSK, ASK, AM) produce features at 2f₀ + k/T₀. Staggered modulations (OQPSK, MSK) and h = ½ binary CPM (GMSK) break the I/Q cancellation despite E{a²} = 0, placing features at 2f₀ ± R<sub>b</sub>/2; I/Q imbalance leaks conjugate features onto k/T₀.",
    eq: String.raw`\begin{gathered}S_{x^{*}}^{\alpha}(f)=\lim\,\Delta f\,\big\langle X(t,f+\tfrac{\alpha}{2})\,X(t,\tfrac{\alpha}{2}-f)\big\rangle\\[4pt]\alpha\approx 2f_0+k/T_0\end{gathered}`,
    try: { preset: "bpsk", conj: true, label: "Conjugate BPSK" },
    try2: { preset: "iq", conj: true, label: "I/Q imbalance" },
  },
  {
    n: "06", id: "p-fot", short: "Fraction of time",
    title: "Ensemble vs. fraction-of-time expectation",
    body: "Stochastic models define expectation across an ensemble of realisations; Gardner's <em>fraction-of-time</em> framework works on a single infinite record and defines cyclic expectation as sine-wave extraction. Every source in CycloViz is evaluated as a single function of sample time, and the estimators average along it.",
    eq: String.raw`\hat{\mathbb{E}}^{\{\alpha\}}\{z(t)\}=\sum_{\alpha}\big\langle z(u)\,e^{-i2\pi\alpha u}\big\rangle_u\,e^{i2\pi\alpha t}`,
    try: { preset: "cochannel", label: "Two signals, one band" },
  },
  {
    n: "07", id: "p-resolution", short: "Resolution & Δt·Δf",
    title: "Resolution and reliability",
    body: "Spectral resolution Δf trades against integration time Δt. Reliable estimation requires Δt·Δf ≫ 1, with cycle-frequency resolution Δα ≈ 1/Δt. Press Live (or Space) in the visualizer to watch features emerge from noise as Δt grows.",
    eq: String.raw`\Delta t\,\Delta f\gg1,\qquad \Delta\alpha\approx 1/\Delta t`,
    try: { preset: "bpsk", play: true, label: "Stream live" },
  },
  {
    n: "08", id: "p-hos", short: "Higher order",
    title: "Higher-order cyclic cumulants",
    body: "Cyclic cumulants extend this picture to orders three and above. Gaussian noise has zero cumulants beyond order two, so their pattern across (n, m) separates modulations that look alike at second order.",
    eq: String.raw`C_x^{\alpha}(n,m)=\Big\langle\Big[\sum_{P}(-1)^{|P|-1}(|P|-1)!\prod_{\nu\in P}R_x(t;\nu)\Big]e^{-i2\pi\alpha t}\Big\rangle_t`,
    try: { preset: "qpsk", tab: "hos", label: "QPSK cumulants" },
  },
  {
    n: "09", id: "p-cpm", short: "CPM & Laurent",
    title: "Beyond independent symbols",
    body: "Continuous-phase modulations like GMSK are nonlinear: the phase remembers every bit sent. Laurent showed they decompose <em>exactly</em> into sums of PAM trains with correlated pseudo-symbols. For h = ½, alternating real and imaginary pseudo-symbols place conjugate features at 2f₀ ± 1/(2T).",
    eq: String.raw`S_x^{\alpha}(f)=\frac{1}{T}\sum_{K,K'}C_K\big(f+\tfrac{\alpha}{2}\big)C^{*}_{K'}\big(f-\tfrac{\alpha}{2}\big)\sum_{l}c^{KK'}(l)\,e^{-i2\pi(f-\frac{\alpha}{2})lT}`,
    try: { preset: "gmsk", conj: true, label: "GMSK" },
  },
  {
    n: "10", id: "p-warp", short: "Shaking clock",
    title: "A shaking clock",
    body: "A vibrating receiver warps time periodically — a linear, periodically time-varying channel. The signal remains cyclostationary, and by Jacobi–Anger every cycle frequency grows Bessel sidebands, just like FM.",
    eq: String.raw`\begin{gathered}x\big(t+\varepsilon\sin\tfrac{2\pi t}{P}\big):\quad \alpha\;\to\;\alpha+\tfrac{n}{P}\\[4pt]\text{weight}\;\approx J_n(2\pi\alpha\varepsilon)\end{gathered}`,
    try: { preset: "vibration", label: "Vibrating platform" },
  },
  {
    n: "11", id: "p-phasenoise", short: "Wandering clock",
    title: "A wandering clock",
    body: "Oscillator phase noise is a random walk φ(t). Non-conjugate lag products see only the phase <em>difference</em> over τ, so their features survive, blurred by a Lorentzian. Conjugate products keep the phase itself, which wanders without bound and averages to zero in infinite time.",
    eq: String.raw`\begin{gathered}\mathbb{E}\{e^{i[\varphi(t+\tau/2)-\varphi(t-\tau/2)]}\}=e^{-\pi\beta|\tau|}\\[4pt]S_y^{\alpha}=L_\beta\otimes S_x^{\alpha},\qquad S_{y^{*}}^{\alpha}=0\end{gathered}`,
    try: { preset: "phasenoise", label: "Phase noise" },
  },
];

const REFS = [
  ["W. A. Gardner", "Statistical Spectral Analysis: A Nonprobabilistic Theory", "Prentice-Hall, 1988"],
  ["W. A. Gardner", "“Exploitation of spectral redundancy in cyclostationary signals”", "IEEE Signal Processing Magazine, 1991"],
  ["R. S. Roberts, W. A. Brown, H. H. Loomis", "“Computationally efficient algorithms for cyclic spectral analysis”", "IEEE Signal Processing Magazine, 1991"],
  ["W. A. Gardner & C. M. Spooner", "“The cumulant theory of cyclostationary time-series”", "IEEE Trans. Signal Processing, 1994"],
  ["W. A. Gardner, A. Napolitano, L. Paura", "“Cyclostationarity: half a century of research”", "Signal Processing, 2006"],
  ["J. Antoni", "“Cyclic spectral analysis in practice” (2007), “Cyclostationarity by examples” (2009), & with Xin and Hamzaoui, “Fast computation of the spectral correlation” (2017)", "Mechanical Systems and Signal Processing"],
  ["P. A. Laurent", "“Exact and approximate construction of digital phase modulations by superposition of amplitude modulated pulses”", "IEEE Trans. Communications, 1986"],
  ["A. Napolitano", "Cyclostationary Processes and Time Series", "Academic Press, 2019"],
  ["C. M. Spooner", "The Cyclostationary Signal Processing Blog", "cyclostationary.blog"],
];

export function initPrimerPage(root, { onLaunch, onJumpSection }) {
  const tocLinks = [];
  const tocNav = el("nav", { class: "doc-toc-list", "aria-label": "Cyclo Overview chapters" });
  const sections = [];

  for (const ch of PRIMER) {
    const link = el("button", {
      type: "button", class: "toc-link", "data-target": ch.id,
      onclick: () => {
        if (onJumpSection) onJumpSection(ch.id);
        else scrollContainerTo(root, document.getElementById(ch.id));
      },
    }, el("span", { class: "toc-num" }, ch.n), el("span", {}, ch.short));
    tocLinks.push(link);
    tocNav.append(link);

    const eqBox = el("div", { class: "primer-eq" });
    tex(ch.eq, eqBox, true);

    const acts = el("div", { class: "primer-acts" });
    if (ch.try) {
      acts.append(el("button", { type: "button", class: "primer-try", onclick: () => onLaunch(ch.try) },
        ch.try.label, el("span", { "aria-hidden": "true" }, "→")));
    }
    if (ch.try2) {
      acts.append(el("button", { type: "button", class: "primer-try subtle", onclick: () => onLaunch(ch.try2) },
        ch.try2.label, el("span", { "aria-hidden": "true" }, "→")));
    }

    sections.push(el("article", { class: "primer-sec", id: ch.id },
      el("div", { class: "primer-sec-head" },
        el("span", { class: "primer-num" }, ch.n),
        el("h2", {}, ch.title),
      ),
      el("p", { class: "primer-p", html: ch.body }),
      eqBox,
      acts.children.length ? acts : null,
    ));
  }

  const refLink = el("button", {
    type: "button", class: "toc-link", "data-target": "p-refs",
    onclick: () => {
      if (onJumpSection) onJumpSection("p-refs");
      else scrollContainerTo(root, document.getElementById("p-refs"));
    },
  }, el("span", { class: "toc-num" }, "→"), el("span", {}, "References"));
  tocLinks.push(refLink);
  tocNav.append(refLink);

  const keyGrid = el("div", { class: "primer-key" },
    el("div", { class: "key-item" }, el("i", { class: "swatch nc" }), el("div", {}, el("b", {}, "Non-conjugate (X·X*)"), el("span", {}, "Symbol clocks, chip rates, impact rates (α ≥ 0)"))),
    el("div", { class: "key-item" }, el("i", { class: "swatch cj" }), el("div", {}, el("b", {}, "Conjugate (X·X)"), el("span", {}, "Carrier harmonics 2f₀ ± k/T; improper signals & I/Q mismatch"))),
    el("div", { class: "key-item" }, el("i", { class: "swatch th" }), el("div", {}, el("b", {}, "Exact theory"), el("span", {}, "Closed-form sampled-signal truth"))),
    el("div", { class: "key-item" }, el("i", { class: "swatch dt" }), el("div", {}, el("b", {}, "Detections"), el("span", {}, "Blind SSCA peaks above the calibrated H₀ threshold"))),
  );

  const refList = el("ul", { class: "ref-list" }, ...REFS.map(([author, work, venue]) =>
    el("li", {}, el("strong", {}, author), " — ", el("em", {}, work), el("span", { class: "ref-venue" }, ` · ${venue}`)),
  ));

  const docFooter = el("footer", { class: "doc-footer" },
    el("span", {}, "CycloViz v0.2.0 · MIT License · "),
    el("a", { href: "https://enzokro.dev", target: "_blank", rel: "noopener noreferrer" }, "Chris Kroenke"),
    el("span", {}, " · "),
    el("a", { href: "https://github.com/enzokro/cyclo-viz", target: "_blank", rel: "noopener noreferrer" }, "github.com/enzokro/cyclo-viz"),
  );

  const mainCol = el("div", { class: "doc-main" },
    el("header", { class: "doc-hero" },
      el("h1", {}, "Cyclostationary signal overview"),
      el("p", { class: "doc-lead" }, "Spectral correlation, time-varying moments, higher-order cumulants, and channel effects. Each section opens its corresponding signal directly in the visualizer."),
      keyGrid,
    ),
    ...sections,
    el("article", { class: "primer-sec refs-sec", id: "p-refs" },
      el("div", { class: "primer-sec-head" }, el("span", { class: "primer-num" }, "→"), el("h2", {}, "References")),
      refList,
    ),
    docFooter,
  );

  const rail = el("aside", { class: "doc-toc" },
    el("div", { class: "doc-toc-title" }, "Contents"),
    tocNav,
  );

  root.replaceChildren(el("div", { class: "doc-shell" }, rail, mainCol));
  bindScrollFade(tocNav);

  // Scroll-spy active chapter highlight (works across desktop container & mobile window scrolling)
  const setActive = (id) => {
    for (const l of tocLinks) {
      const on = l.dataset.target === id;
      l.classList.toggle("on", on);
      if (on) centerTocChip(l);
    }
  };
  setActive(PRIMER[0].id);
  const allSections = [...sections, root.querySelector("#p-refs")].filter(Boolean);
  bindDocScrollSpy(root, () => allSections, setActive);
}
