// Equations, accessible "i" popovers for every panel, timing telemetry inspector, and the Primer.
import { $, el } from "./util.js";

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
    title: "The spectral correlation plane",
    body: [
      "Every point (f, α) asks one question: are the signal's spectral components at <em>f + α/2</em> and <em>f − α/2</em> correlated? For a stationary signal the answer is no everywhere except α = 0 (the PSD). A cyclostationary signal answers yes along a discrete set of cycle frequencies α — its fingerprint.",
      "The coherence |C| is that correlation normalised to [0, 1]; |S| is its unnormalised size (dB). Non-conjugate pairs correlate X with X*; conjugate pairs correlate mirror images X(f + α/2) and X(α/2 − f), which only improper signals produce (E{a²} ≠ 0: BPSK, ASK, MSK, GMSK, AM's real message; QPSK and QAM have none).",
      "Use the <em>est ⟷ theory</em> wipe (or ½ split) to compare against exact theory computed from the signal's construction. Drag to orbit, scroll to zoom, double-click to reset camera, click any peak to link all views.",
    ],
    eq: String.raw`C^{\alpha}(f)=\frac{S^{\alpha}(f)}{\sqrt{S^{0}(f{+}\frac{\alpha}{2})\,S^{0}(f{-}\frac{\alpha}{2})}},\qquad S_x^{\alpha}(f)=\int R_x^{\alpha}(\tau)\,e^{-i2\pi f\tau}\,d\tau`,
    how: "Estimated with the FFT Accumulation Method (Roberts, Brown & Loomis 1991) or Antoni's Fast-SC (2017): channelize, pair channels, FFT over frames (using the whole record via smooth_len, padded 2× in α), equalised by R_w(δ). Theory: Gardner's PAM formula summed over atoms with discrete-time aliasing — or straight from the sampled correlation at rational T.",
  },
  cdp: {
    title: "Cycle-domain profile",
    body: [
      "Collapse the bifrequency plane onto the α axis: max<sub>f</sub> |C<sup>α</sup>(f)| at every cycle frequency. Peaks reveal symbol rates, twice the carrier, spreading code periods, and bearing fault rates.",
      "Gold dots are blind detections. Every SSCA cell is standardised by its exact Gaussian null variance (plus measured non-Gaussian excess for impulsive signals), then confirmed as time-coherent across 8 segments via an F(2, 14) test. Violet diamonds are exact theoretical features.",
    ],
    eq: String.raw`\frac{|\hat S^{\alpha}(f)|^2}{V_{H_0}(f,\alpha)}\;\sim\;\mathrm{Exp}(1)\quad\text{under }H_0\text{ (stationary Gaussian)}`,
    how: "Strip Spectral Correlation Analyzer (Brown & Loomis 1993) at α-resolution 1/N (padded 2×); Bonferroni threshold ln(n/p_fa); press J / K to step through detected cycle frequencies.",
  },
  slice: {
    title: "α-slice: one cycle frequency across f",
    body: [
      "Fix α and look across spectral frequency f. Gardner's frequency-shift view makes it literal: shift the signal down by α/2 and up by α/2 so both components land on f, then take the ordinary Welch cross-spectrum of the two shifted copies.",
      "The shaded envelope shows the calibrated <em>±2σ Welch confidence band</em> (including Isserlis' improper-signal pairing |S<sub>c</sub>(2f)|²). For bandlimited PSK, the non-conjugate feature lives solely in the excess-bandwidth roll-off overlap.",
    ],
    eq: String.raw`S_x^{\alpha}(f)=S_{uv}(f),\quad u(t)=x(t)e^{-i\pi\alpha t},\ v(t)=x^{(*)}(t)e^{+i\pi\alpha t}`,
    how: "Time-smoothed cyclic periodogram (`scf_slice(..., err=True)`) with calibrated Welch error bars; exact theory dashed.",
  },
  hos: {
    title: "Higher-order cyclic cumulants",
    body: [
      "Cumulants remove every lower-order moment contribution. Gaussian noise has zero cumulants above order two, so these features survive noise that buries second-order statistics and uniquely fingerprint the constellation (BPSK, QPSK, 8PSK, 16QAM, OOK).",
      "Carrier f₀ and symbol rate 1/T are estimated <em>blind</em> to ≪ 1/N before sine-wave extraction; non-zero-mean signals (OOK, AM) automatically subtract first-order lines. Multi-signal mixtures list secondary signals and hypothesis candidates with their evidence.",
    ],
    eq: String.raw`C_x^{\alpha}(n,m)=\Big\langle\sum_{P}(-1)^{p-1}(p-1)!\prod_{\nu\in P}R_{\nu}(t)\,e^{-i2\pi\alpha t}\Big\rangle`,
    how: "Time-domain sine-wave extraction → moment-to-cumulant formula (Spooner & Gardner, 1994), shown warped as |C(n,m)|^{2/n}/P with 8-block batch-means standard errors.",
  },
  wf: {
    title: "The channelizer",
    body: [
      "An STFT is a filter bank of narrowband channels. Each waterfall column tracks one channel's power over time; the PSD above is its average. Spectral correlation asks whether two channels fluctuate <em>together</em>.",
      "Click any two sub-bands to correlate them directly (hold ⌥ / Alt on the second click for conjugate pairing). The coloured arc connects the two correlated bands; its span is α.",
    ],
    eq: String.raw`X(t,f)=\sum_n w(n-t)\,x(n)\,e^{-i2\pi f n}`,
    how: "Waterfall: 256-point Hann STFT ring buffer. PSD: 512-point Welch PSD with exact theory dashed and first-order spectral lines marked.",
  },
  probe: {
    title: "Sub-band correlation probe",
    body: [
      "Demodulate the two correlated sub-bands f₁ and f₂ directly to baseband and multiply frame by frame. Each dot is one product; their running average (gold vector) converges to the spectral coherence C<sup>α</sup>(f).",
      "For a stationary signal the cloud scatters symmetrically and the vector stays inside the red H₀ circle (~1/√K). At a true cycle frequency the cloud skews and locks onto the violet theory radius.",
    ],
    eq: String.raw`\hat C^{\alpha}(f)=\frac{1}{K}\sum_{m=1}^{K}\frac{X_m(f_1)\,X_m^{(*)}(f_2)}{\sqrt{P_1 P_2}}`,
    how: "Computed via `cyclo.subband_probe` / `cyclo.ProbeStream` at exact frequencies f₁, f₂ (not restricted to FFT bins), Hann window, 50% overlap.",
  },
  moments: {
    title: "Time-varying moments",
    body: [
      "Cyclostationarity in the time domain: the autocorrelation R(t, τ) = E{x(t + τ/2) x*(t − τ/2)} oscillates periodically in t. Its Fourier coefficients are the cyclic autocorrelations R<sup>α</sup>(τ), which form a Fourier pair with S<sup>α</sup>(f).",
      "Toggle individual cycle frequencies below or press <em>▶ synthesize</em> to assemble R(t, τ) harmonic by harmonic. The bottom trace plots instantaneous power R(t, 0) alongside the first-order mean m(t) when spectral lines are present.",
    ],
    eq: String.raw`R_x(t,\tau)=\sum_{\alpha}R_x^{\alpha}(\tau)\,e^{i2\pi\alpha t},\qquad m_x(t)=\sum_{\beta}M_x^{\beta}\,e^{i2\pi\beta t}`,
    how: "Estimated with `cyclo.cyclic_autocorrelation` (snapshot) and `cyclo.CAFStream` (live streaming, both non-conjugate and conjugate).",
  },
};

let _activeAnchor = null;

function positionPopover(pop, anchor) {
  _activeAnchor = anchor;
  const r = anchor.getBoundingClientRect();
  pop.classList.add("on");
  pop.setAttribute("aria-hidden", "false");
  const w = pop.offsetWidth, h = pop.offsetHeight;
  pop.style.left = `${Math.max(12, Math.min(window.innerWidth - w - 12, r.right - w))}px`;
  pop.style.top = `${r.bottom + 8 + h > window.innerHeight ? Math.max(12, r.top - h - 8) : r.bottom + 8}px`;
}

export function closePopover() {
  const pop = $("#popover");
  _activeAnchor = null;
  if (!pop) return;
  pop.classList.remove("on");
  pop.setAttribute("aria-hidden", "true");
}

export function showTelemetryPopover(anchor, meta, live) {
  const pop = $("#popover");
  if (!pop || !meta) return;
  if (pop.classList.contains("on") && _activeAnchor === anchor) { closePopover(); return; }
  const tm = meta.timings || {};
  const r = live?.resolution || meta.resolution || {};
  const grid = el("div", { class: "tm-grid" });
  const addRow = (k, v) => grid.append(el("span", {}, k), el("b", {}, v));
  addRow("Device", meta.device || "cpu");
  addRow("Block N", `${meta.n} samples (n₀ = ${meta.n0})`);
  addRow("Resolution Δf", `1/${Math.round(1 / (r.df || 1 / 128))}`);
  addRow("Integration Δt", `${Math.round(r.dt || 0)} samples (Δt·Δf = ${Math.round((r.dt || 0) * (r.df || 0))})`);
  addRow("Effective averages K", `${(r.K || 0).toFixed(1)}`);
  if (tm.render != null) addRow("Render", `${tm.render} ms`);
  if (tm.plane_nc != null) addRow("Plane (NC + Conj)", `${((tm.plane_nc || 0) + (tm.plane_c || 0)).toFixed(1)} ms`);
  if (tm.theory_nc != null || tm.theory_c != null) addRow("Exact theory", `${((tm.theory_nc || 0) + (tm.theory_c || 0)).toFixed(1)} ms`);
  if (tm.search_nc != null) addRow("Blind SSCA search", `${((tm.search_nc || 0) + (tm.search_c || 0)).toFixed(1)} ms`);
  if (tm.moments != null) addRow("Cyclic moments", `${tm.moments} ms`);
  if (tm.total != null) addRow("Total snapshot", `${tm.total} ms`);
  if (live?.compute_ms != null) addRow("Last live tick", `${live.compute_ms} ms`);

  pop.replaceChildren(
    el("div", { class: "popover-head" },
      el("h4", {}, "Compute & resolution telemetry"),
      el("button", { type: "button", class: "cmd-close", "aria-label": "Close", onclick: closePopover }, "×"),
    ),
    grid,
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
  window.addEventListener("keydown", (e) => { if (e.key === "Escape") closePopover(); });
}

const PRIMER = [
  {
    n: "01", id: "p-stationary", short: "Stationary",
    title: "Stationary: frequencies that ignore each other",
    body: "A wide-sense stationary signal has statistics that do not change in time. In the frequency domain this means something striking: its spectral components at different frequencies are <em>uncorrelated</em>. All there is to know at second order is the power at each frequency — the PSD.",
    eq: String.raw`\mathbb{E}\{X(f_1)X^{*}(f_2)\}=S_x(f_1)\,\delta(f_1-f_2)`,
    try: { preset: "noise", label: "Inspect stationary noise" },
  },
  {
    n: "02", id: "p-cyclostationary", short: "Cyclostationary",
    title: "Cyclostationary: frequencies that move together",
    body: "Man-made and rotating things have clocks: symbol rates, carriers, chip rates, shaft speeds. Their statistics repeat, and the repetition shows up as correlation between spectral components separated by special frequencies α — the <em>cycle frequencies</em>. The spectral correlation function measures it; α = 0 gives back the PSD.",
    eq: String.raw`S_x^{\alpha}(f)=\lim_{\Delta f\to0}\lim_{\Delta t\to\infty}\Delta f\,\big\langle X_{\Delta f}(t,f+\tfrac{\alpha}{2})\,X^{*}_{\Delta f}(t,f-\tfrac{\alpha}{2})\big\rangle_{\Delta t}`,
    try: { preset: "bpsk", label: "Explore BPSK (1/T = 0.1)" },
  },
  {
    n: "03", id: "p-gardner", short: "Frequency-shift view",
    title: "Gardner's frequency-shift picture",
    body: "Shift a copy of the signal down by α/2 and another up by α/2. The components that sat at f + α/2 and f − α/2 now both sit at f, and the ordinary cross-spectrum of the two copies is the spectral correlation. Normalise it and you get the spectral coherence: a complex correlation coefficient, its magnitude between 0 and 1.",
    eq: String.raw`u=x\,e^{-i\pi\alpha t},\;v=x\,e^{+i\pi\alpha t}:\quad S_x^{\alpha}(f)=S_{uv}(f),\quad C_x^{\alpha}(f)=\frac{S_x^{\alpha}(f)}{\sqrt{S_x^{0}(f+\frac{\alpha}{2})S_x^{0}(f-\frac{\alpha}{2})}}`,
    try: { preset: "rolloff", label: "Inspect roll-off overlap" },
  },
  {
    n: "04", id: "p-moments", short: "Time-varying moments",
    title: "The same thing in time: moments that oscillate",
    body: "Order one is the mean, order two the autocorrelation. For a cyclostationary signal they become periodic functions of time, and their Fourier coefficients are the cyclic moments. The cyclic autocorrelation and the spectral correlation are a Fourier pair — the cyclic Wiener relation.",
    eq: String.raw`m_x(t)=\sum_{\beta}M_x^{\beta}e^{i2\pi\beta t},\qquad R_x(t,\tau)=\sum_{\alpha}R_x^{\alpha}(\tau)e^{i2\pi\alpha t},\qquad S_x^{\alpha}(f)=\int R_x^{\alpha}(\tau)e^{-i2\pi f\tau}d\tau`,
    try: { preset: "rect", layout: "time", label: "Open Time & Probe view" },
  },
  {
    n: "05", id: "p-conjugate", short: "Conjugate features",
    title: "Conjugate features",
    body: "Pair a component with the mirror image of another — X(f + α/2) with X(α/2 − f), no conjugation — and you get the conjugate spectral correlation. It is non-zero only when the symbols are not circular (E{a²} ≠ 0): BPSK, ASK, AM's real message. QPSK and QAM have none — until a receiver's I/Q imbalance creates them.",
    eq: String.raw`S_{x^{*}}^{\alpha}(f)=\lim\,\Delta f\,\big\langle X(t,f+\tfrac{\alpha}{2})\,X(t,\tfrac{\alpha}{2}-f)\big\rangle,\qquad \alpha\approx 2f_0+k/T_0`,
    try: { preset: "bpsk", conj: true, label: "Inspect conjugate BPSK (2f₀)" },
    try2: { preset: "iq", conj: true, label: "I/Q imbalance on QPSK" },
  },
  {
    n: "06", id: "p-fot", short: "Fraction of time",
    title: "Two languages for expectation",
    body: "The stochastic view averages over an ensemble of possible signals; Gardner's <em>fraction-of-time</em> view uses one infinite time series and defines expectation as extracting its additive sine waves. In this instrument every signal literally is a single infinite time series — a deterministic function of absolute time — and the estimators average along it.",
    eq: String.raw`\hat{\mathbb{E}}^{\{\alpha\}}\{z(t)\}=\sum_{\alpha}\big\langle z(u)\,e^{-i2\pi\alpha u}\big\rangle_u\,e^{i2\pi\alpha t}`,
    try: { preset: "cochannel", label: "Separate two co-channel signals" },
  },
  {
    n: "07", id: "p-resolution", short: "Resolution & Δt·Δf",
    title: "Resolution and reliability",
    body: "Spectral resolution Δf and integration time Δt trade against each other. A reliable estimate needs Δt·Δf ≫ 1; cycle-frequency resolution is about 1/Δt. Press Space in the Instrument to stream live and watch features condense out of the noise as integration time grows.",
    eq: String.raw`\Delta t\,\Delta f\gg1,\qquad \Delta\alpha\approx 1/\Delta t`,
    try: { preset: "bpsk", play: true, label: "Watch live integration" },
  },
  {
    n: "08", id: "p-hos", short: "Higher order",
    title: "Higher order cyclic cumulants",
    body: "Cyclic cumulants generalise all of this to orders three and up. Gaussian noise has no cumulants beyond order two, so these features are blind to it, and their pattern over (n, m) is a fingerprint of the modulation.",
    eq: String.raw`C_x^{\alpha}(n,m)=\Big\langle \sum_{P}(-1)^{p-1}(p-1)!\prod_{\nu\in P}R_x(t;\nu)\;e^{-i2\pi\alpha t}\Big\rangle`,
    try: { preset: "qpsk", tab: "hos", label: "Inspect QPSK cumulant fingerprint" },
  },
  {
    n: "09", id: "p-cpm", short: "CPM & Laurent",
    title: "Beyond independent symbols",
    body: "GMSK and every continuous-phase modulation are nonlinear: the phase remembers each symbol ever sent. Laurent showed they are nonetheless <em>exactly</em> sums of pulse trains, whose pseudo-symbols are correlated. For h = ½ the pseudo-symbols alternate between real and imaginary, creating conjugate features at 2f₀ ± 1/(2T).",
    eq: String.raw`S_x^{\alpha}(f)=\frac{1}{T}\sum_{K,K'}C_K\big(f+\tfrac{\alpha}{2}\big)C^{*}_{K'}\big(f-\tfrac{\alpha}{2}\big)\sum_{l}c^{KK'}_{m}(l)\,e^{-i2\pi(f-\frac{\alpha}{2})lT}`,
    try: { preset: "gmsk", conj: true, label: "Explore GMSK Laurent decomposition" },
  },
  {
    n: "10", id: "p-warp", short: "Shaking clock",
    title: "A shaking clock",
    body: "A vibrating receiver warps time periodically. That is a linear, periodically time-varying system, so the signal stays cyclostationary: by Jacobi–Anger each cycle frequency grows Bessel sidebands, exactly like FM.",
    eq: String.raw`x\big(t+\varepsilon\sin\tfrac{2\pi t}{P}\big):\quad \alpha\;\to\;\alpha+\tfrac{n}{P},\qquad\text{weight}\;\approx J_n(2\pi\alpha\varepsilon)`,
    try: { preset: "vibration", label: "Explore vibrating platform" },
  },
  {
    n: "11", id: "p-phasenoise", short: "Wandering clock",
    title: "A wandering clock",
    body: "Oscillator phase noise is a random walk φ(t). A non-conjugate lag product keeps only the phase <em>difference</em> over τ, so those features survive, smoothed by a Lorentzian. A conjugate one keeps the phase itself, which wanders without bound and averages away in infinite time.",
    eq: String.raw`\mathbb{E}\{e^{i[\varphi(t+\tau/2)-\varphi(t-\tau/2)]}\}=e^{-\pi\beta|\tau|}\;\Rightarrow\;S_y^{\alpha}=L_\beta\otimes S_x^{\alpha},\qquad S_{y^{*}}^{\alpha}=0`,
    try: { preset: "phasenoise", label: "Explore oscillator phase noise" },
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

export function initPrimerPage(root, { onLaunch, onOpenErrata }) {
  const tocLinks = [];
  const tocNav = el("nav", { class: "doc-toc-list", "aria-label": "Primer chapters" });
  const sections = [];

  for (const ch of PRIMER) {
    const link = el("button", {
      type: "button", class: "toc-link", "data-target": ch.id,
      onclick: () => document.getElementById(ch.id)?.scrollIntoView({ behavior: "smooth", block: "start" }),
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
    onclick: () => document.getElementById("p-refs")?.scrollIntoView({ behavior: "smooth", block: "start" }),
  }, el("span", { class: "toc-num" }, "→"), el("span", {}, "Further reading"));
  tocLinks.push(refLink);
  tocNav.append(refLink);

  const keyGrid = el("div", { class: "primer-key" },
    el("div", { class: "key-item" }, el("i", { class: "swatch nc" }), el("div", {}, el("b", {}, "Non-conjugate (X·X*)"), el("span", {}, "Symbol clocks, chip rates, bearing impacts (α ≥ 0)"))),
    el("div", { class: "key-item" }, el("i", { class: "swatch cj" }), el("div", {}, el("b", {}, "Conjugate (X·X)"), el("span", {}, "Twice carrier 2f₀ ± k/T; improper signals & I/Q imbalance"))),
    el("div", { class: "key-item" }, el("i", { class: "swatch th" }), el("div", {}, el("b", {}, "Exact theory"), el("span", {}, "Closed-form sampled-signal truth from the recipe"))),
    el("div", { class: "key-item" }, el("i", { class: "swatch dt" }), el("div", {}, el("b", {}, "Blind detections"), el("span", {}, "SSCA + F-test peaks with calibrated H₀ null"))),
  );

  const refList = el("ul", { class: "ref-list" }, ...REFS.map(([author, work, venue]) =>
    el("li", {}, el("strong", {}, author), " — ", el("em", {}, work), el("span", { class: "ref-venue" }, ` · ${venue}`)),
  ));

  const mainCol = el("div", { class: "doc-main" },
    el("header", { class: "doc-hero" },
      el("div", { class: "doc-kicker" }, "FIELD GUIDE · THEORY & INTUITION"),
      el("h1", {}, "Cyclostationarity, briefly"),
      el("p", { class: "doc-lead" }, "Correlation between frequencies — and everything that follows from it. Every concept below links directly to a live preset in the Instrument where you can compare estimators against exact sampled-signal theory."),
      el("div", { class: "doc-hero-acts" },
        el("button", { type: "button", class: "primer-try primary", onclick: () => onLaunch({ preset: "bpsk" }) }, "Launch interactive BPSK", el("span", {}, "→")),
        el("button", { type: "button", class: "primer-try subtle", onclick: () => onOpenErrata?.() }, "Read adversarial Errata ledger", el("span", {}, "→")),
      ),
      keyGrid,
    ),
    ...sections,
    el("article", { class: "primer-sec refs-sec", id: "p-refs" },
      el("div", { class: "primer-sec-head" }, el("span", { class: "primer-num" }, "→"), el("h2", {}, "Further reading")),
      refList,
    ),
  );

  const rail = el("aside", { class: "doc-toc" },
    el("div", { class: "doc-toc-title" }, "Contents"),
    tocNav,
  );

  root.replaceChildren(el("div", { class: "doc-shell" }, rail, mainCol));

  // Scroll-spy active chapter highlight
  const setActive = (id) => {
    for (const l of tocLinks) l.classList.toggle("on", l.dataset.target === id);
  };
  setActive(PRIMER[0].id);
  const io = new IntersectionObserver((entries) => {
    const vis = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
    if (vis[0]) setActive(vis[0].target.id);
  }, { root, rootMargin: "-12% 0px -70% 0px", threshold: 0 });
  for (const s of [...sections, root.querySelector("#p-refs")]) if (s) io.observe(s);
}
