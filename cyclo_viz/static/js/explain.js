// Words and equations: header formulas, the "i" popovers for every panel, and the Primer.
import { $, el } from "./util.js";

export function tex(src, node, display = false) {
  if (window.katex) {
    try { window.katex.render(src, node, { throwOnError: false, displayMode: display }); return node; } catch { /* fall through */ }
  }
  node.textContent = src;
  node.style.fontFamily = "var(--mono)";
  return node;
}

export const HEADER = {
  hero: String.raw`C^{\alpha}(f)=\frac{\langle X(f{+}\frac{\alpha}{2})\,X^{*}(f{-}\frac{\alpha}{2})\rangle}{\sqrt{S^{0}(f{+}\frac{\alpha}{2})\,S^{0}(f{-}\frac{\alpha}{2})}}`,
  heroConj: String.raw`C_{*}^{\alpha}(f)=\frac{\langle X(f{+}\frac{\alpha}{2})\,X(\frac{\alpha}{2}{-}f)\rangle}{\sqrt{S^{0}(f{+}\frac{\alpha}{2})\,S^{0}(\frac{\alpha}{2}{-}f)}}`,
  heroS: String.raw`S^{\alpha}(f)=\big\langle X(f{+}\tfrac{\alpha}{2})\,X^{*}(f{-}\tfrac{\alpha}{2})\big\rangle\;\;(\mathrm{dB})`,
  cdp: String.raw`\max_{f}\,|C^{\alpha}(f)|`,
  slice: String.raw`S^{\alpha}(f)=S_{uv}(f),\;\;u=x\,e^{-i\pi\alpha t},\;v=x\,e^{+i\pi\alpha t}`,
  hos: String.raw`C_x^{\alpha}(n,m)=\big\langle \mathrm{cum}_{n,m}[x(t)]\,e^{-i2\pi\alpha t}\big\rangle`,
  wf: String.raw`X(t,f)=\textstyle\sum_n w(n-t)\,x(n)\,e^{-i2\pi f n}`,
  probe: String.raw`z_m=\frac{X_m(f_1)X_m^{*}(f_2)}{\sqrt{P_1P_2}}\;\to\;C^{\alpha}(f)`,
  moments: String.raw`R_x(t,\tau)=\textstyle\sum_{\alpha}R_x^{\alpha}(\tau)\,e^{i2\pi\alpha t}`,
};

const INFO = {
  hero: {
    title: "The spectral correlation plane",
    body: [
      "Every point (f, α) asks one question: are the signal's spectral components at <em>f + α/2</em> and <em>f − α/2</em> correlated? For a stationary signal the answer is no everywhere except α = 0 (which is just the PSD). A cyclostationary signal answers yes along a few lines α = cycle frequency — its fingerprint.",
      "The coherence |C| is that correlation as a coefficient between 0 and 1; |S| is its unnormalised size. Non-conjugate pairs correlate X with X*; conjugate pairs correlate mirror images X(f + α/2) and X(α/2 − f), which only non-circular signals produce (E{a²} ≠ 0: BPSK, ASK, MSK, GMSK, AM's real message; QPSK and QAM have none).",
      "Drag the <em>est ⟷ theory</em> wipe to compare against the exact theory computed from the signal's construction. Violet ridgelines are theoretical features. The white line is the selected α-slice. Drag to orbit, scroll to zoom, click to select.",
    ],
    eq: String.raw`S_x^{\alpha}(f)=\int R_x^{\alpha}(\tau)\,e^{-i2\pi f\tau}\,d\tau,\qquad R_x^{\alpha}(\tau)=\big\langle x(t+\tfrac{\tau}{2})\,x^{*}(t-\tfrac{\tau}{2})\,e^{-i2\pi\alpha t}\big\rangle`,
    how: "Estimated with the FFT Accumulation Method (Roberts, Brown & Loomis 1991): channelize with N′-point FFTs, multiply every pair of channels, then FFT each product over time to resolve α finely; each cell is equalised for its channels' offset from its α, as Fast-SC does. Δf = 1/N′, Δα = 1/Δt. Theory: Gardner's PAM formula summed over the signal's atoms, with discrete-time aliasing — or, when T is a small ratio of samples, straight from the sampled correlation.",
  },
  cdp: {
    title: "Cycle-domain profile",
    body: [
      "Collapse the plane onto the α axis: the strongest coherence found at each cycle frequency. Peaks are the cycle frequencies — the symbol rate, twice the carrier, the code period, the fault rate.",
      "Gold dots are blind detections. Each cell is standardised by its exact variance under 'stationary Gaussian with this PSD', so |Z|²/V is Exp(1) under the null; the threshold controls the false-alarm probability across the whole plane. Violet diamonds are the theoretical features and their exact strength.",
    ],
    eq: String.raw`\frac{|\hat S^{\alpha}(f)|^2}{V_{H_0}(f,\alpha)}\;\sim\;\mathrm{Exp}(1)\quad\text{if }x\text{ is stationary}`,
    how: "Strip Spectral Correlation Analyzer (Brown & Loomis 1993) at α-resolution 1/N; prominence-based peak picking; labels matched to theory.",
  },
  slice: {
    title: "One cycle frequency, all spectral frequencies",
    body: [
      "Fix α and look across f. Gardner's frequency-shift view makes it concrete: shift the signal down by α/2 and up by α/2 so both components land on f, then take the ordinary cross-spectrum of the two shifted copies. That cross-spectrum <em>is</em> S^α(f).",
      "For a bandlimited PSK signal the non-conjugate feature lives only where the shifted spectra overlap: the excess-bandwidth bands. Drag the roll-off toward zero and watch them close.",
    ],
    eq: String.raw`S_x^{\alpha}(f)=S_{uv}(f),\quad u(t)=x(t)e^{-i\pi\alpha t},\ v(t)=x(t)e^{+i\pi\alpha t}\ \ (\text{conjugate: } v=x^{*}e^{+i\pi\alpha t})`,
    how: "Time-smoothed cyclic periodogram (Welch cross-spectrum of u and v); theory dashed.",
  },
  hos: {
    title: "Higher-order fingerprint",
    body: [
      "Cumulants are moments with every lower-order part removed. For a cyclostationary signal they too are periodic in time; their Fourier coefficients are the cyclic cumulants. Gaussian noise has none above order two, so these features survive noise that buries second-order ones.",
      "The pattern across (n, m) identifies the constellation: BPSK, QPSK, 8PSK and 16QAM have distinct C(4,0), C(4,2), C(6,3). Shown warped, |C|^{2/n}/P, with the standard error of each estimate.",
    ],
    eq: String.raw`C(n,m)=\sum_{P}(-1)^{p-1}(p-1)!\prod_{\nu\in P}R_{\nu}(t)`,
    how: "Temporal moment functions by sine-wave extraction at the cycle frequencies (n − 2m)f₀ + k/T, with f₀ and 1/T estimated blind from the data, combined pointwise by the moment→cumulant formula, then Fourier-analysed (Spooner & Gardner, 1994).",
  },
  wf: {
    title: "The channelizer",
    body: [
      "An FFT is a bank of bandpass channels. Each column of the waterfall is one channel's output power over time; the PSD above is its average. Spectral correlation asks whether two of these channels fluctuate <em>together</em>.",
      "Click one sub-band, then another, to correlate them (hold ⌥ for the conjugate pairing). The arc shows the pair; its span is α.",
    ],
    eq: String.raw`X(t,f)=\sum_n w(n-t)\,x(n)\,e^{-i2\pi f n}`,
    how: "Waterfall: 256-point Hann STFT. PSD: Welch, 512 points, with theory dashed and first-order spectral lines marked.",
  },
  probe: {
    title: "Two sub-bands, multiplied",
    body: [
      "Demodulate the two components to baseband and multiply, one product per time step. Each product is a random point; their average is the spectral coherence. For a stationary signal the points scatter symmetrically and the average shrinks toward zero like 1/√K (dashed circle). At a true cycle frequency the cloud is lopsided and the arrow settles on C^α(f).",
      "This is the whole theory in one picture: correlation between spectral components, built up by time averaging. Pick an α slightly off a feature and the arrow wanders — the products rotate at the detuning frequency.",
    ],
    eq: String.raw`\hat C^{\alpha}(f)=\frac{1}{K}\sum_{m=1}^{K}\frac{X_m(f+\frac{\alpha}{2})\,X_m^{*}(f-\frac{\alpha}{2})}{\sqrt{P_1P_2}}`,
    how: "Complex demodulates at exactly f ± α/2 (any frequency, not just FFT bins), Hann window of 1/Δf samples, half overlap.",
  },
  moments: {
    title: "Moments that depend on time",
    body: [
      "Cyclostationarity seen in time: the autocorrelation R(t, τ) = E{x(t + τ/2) x*(t − τ/2)} is a periodic (or almost-periodic) function of t. Its Fourier coefficients over t are the cyclic autocorrelations R^α(τ) — and those are the Fourier transforms over τ of the spectral correlation.",
      "This picture is synthesised from the detected cycle frequencies: toggle them to see each one's contribution, or press <em>synthesize</em> to build R(t, τ) harmonic by harmonic. For BPSK with rectangular pulses it is a chain of diamonds — two instants are correlated only within the same symbol. The bottom trace is the instantaneous power R(t, 0); with spectral lines present, the dashed trace is the time-varying mean (first-order cyclostationarity).",
    ],
    eq: String.raw`R_x(t,\tau)=\sum_{\alpha}R_x^{\alpha}(\tau)\,e^{i2\pi\alpha t},\qquad m_x(t)=\sum_{\beta}M_x^{\beta}\,e^{i2\pi\beta t}`,
    how: "Cyclic autocorrelations estimated directly (symmetric convention) at each detected α; live mode accumulates them as integration time grows. Colour: hue = phase, brightness = magnitude.",
  },
};

export function renderHeaders() {
  for (const node of document.querySelectorAll("[data-tex-id]")) {
    const id = node.dataset.texId;
    if (HEADER[id]) tex(HEADER[id], node);
  }
}

export function setHeroEquation(conj, quantity) {
  const node = document.querySelector('[data-tex-id="hero"]');
  tex(quantity === "S" ? HEADER.heroS : conj ? HEADER.heroConj : HEADER.hero, node);
}

export function setSideEquation(tab) {
  tex(tab === "hos" ? HEADER.hos : HEADER.slice, document.querySelector('[data-tex-id="slice"]'));
}

export function initPopovers() {
  const pop = $("#popover");
  document.addEventListener("click", (e) => {
    const b = e.target.closest(".info");
    if (!b) { if (!e.target.closest("#popover")) pop.classList.remove("on"); return; }
    let key = b.dataset.info;
    if (key === "slice" && document.querySelector("#side2 .tabsel .on")?.dataset.v === "hos") key = "hos";
    const info = INFO[key];
    const eq = el("div", { class: "disp" });
    pop.replaceChildren(el("h4", {}, info.title), ...info.body.map((p) => el("p", { html: p })), eq, el("div", { class: "how", html: info.how }));
    tex(info.eq, eq, true);
    const r = b.getBoundingClientRect();
    pop.classList.add("on");
    const w = pop.offsetWidth, h = pop.offsetHeight;
    pop.style.left = `${Math.max(12, Math.min(window.innerWidth - w - 12, r.right - w))}px`;
    pop.style.top = `${r.bottom + 8 + h > window.innerHeight ? Math.max(12, r.top - h - 8) : r.bottom + 8}px`;
  });
}

const PRIMER = [
  ["01", "Stationary: frequencies that ignore each other",
    "A wide-sense stationary signal has statistics that do not change in time. In the frequency domain this means something striking: its spectral components at different frequencies are <em>uncorrelated</em>. All there is to know at second order is the power at each frequency — the PSD.",
    String.raw`\mathbb{E}\{X(f_1)X^{*}(f_2)\}=S_x(f_1)\,\delta(f_1-f_2)`],
  ["02", "Cyclostationary: frequencies that move together",
    "Man-made and rotating things have clocks: symbol rates, carriers, chip rates, shaft speeds. Their statistics repeat, and the repetition shows up as correlation between spectral components separated by special frequencies α — the <em>cycle frequencies</em>. The spectral correlation function measures it; α = 0 gives back the PSD.",
    String.raw`S_x^{\alpha}(f)=\lim_{\Delta f\to0}\lim_{\Delta t\to\infty}\Delta f\,\big\langle X_{\Delta f}(t,f+\tfrac{\alpha}{2})\,X^{*}_{\Delta f}(t,f-\tfrac{\alpha}{2})\big\rangle_{\Delta t}`],
  ["03", "Gardner's frequency-shift picture",
    "Shift a copy of the signal down by α/2 and another up by α/2. The components that sat at f + α/2 and f − α/2 now both sit at f, and the ordinary cross-spectrum of the two copies is the spectral correlation. Normalise it and you get the spectral coherence: a complex correlation coefficient, its magnitude between 0 and 1.",
    String.raw`u=x\,e^{-i\pi\alpha t},\;v=x\,e^{+i\pi\alpha t}:\quad S_x^{\alpha}(f)=S_{uv}(f),\quad C_x^{\alpha}(f)=\frac{S_x^{\alpha}(f)}{\sqrt{S_x^{0}(f+\frac{\alpha}{2})S_x^{0}(f-\frac{\alpha}{2})}}`],
  ["04", "The same thing in time: moments that oscillate",
    "Order one is the mean, order two the autocorrelation. For a cyclostationary signal they become periodic functions of time, and their Fourier coefficients are the cyclic moments. The cyclic autocorrelation and the spectral correlation are a Fourier pair — the cyclic Wiener relation. Note that the two orders are independent: BPSK has zero mean at every instant (no first-order cyclostationarity) and yet a strongly periodic autocorrelation. A carrier (AM) gives a periodic <em>mean</em>.",
    String.raw`m_x(t)=\sum_{\beta}M_x^{\beta}e^{i2\pi\beta t},\qquad R_x(t,\tau)=\sum_{\alpha}R_x^{\alpha}(\tau)e^{i2\pi\alpha t},\qquad S_x^{\alpha}(f)=\int R_x^{\alpha}(\tau)e^{-i2\pi f\tau}d\tau`],
  ["05", "Conjugate features",
    "Pair a component with the mirror image of another — X(f + α/2) with X(α/2 − f), no conjugation — and you get the conjugate spectral correlation. It is non-zero only when the symbols are not circular (E{a²} ≠ 0): BPSK, ASK, AM's real message. QPSK and QAM have none — until a receiver's I/Q imbalance creates them.",
    String.raw`S_{x^{*}}^{\alpha}(f)=\lim\,\Delta f\,\big\langle X(t,f+\tfrac{\alpha}{2})\,X(t,\tfrac{\alpha}{2}-f)\big\rangle,\qquad \alpha\approx 2f_0+k/T_0`],
  ["06", "Two languages for expectation",
    "The stochastic view averages over an ensemble of possible signals; Gardner's <em>fraction-of-time</em> view uses one infinite time series and defines expectation as extracting its additive sine waves. In this instrument every signal literally is a single infinite time series — a deterministic function of absolute time — and the estimators average along it. The theory is computed as an ensemble expectation; they agree because these signals are cycloergodic.",
    String.raw`\hat{\mathbb{E}}^{\{\alpha\}}\{z(t)\}=\sum_{\alpha}\big\langle z(u)\,e^{-i2\pi\alpha u}\big\rangle_u\,e^{i2\pi\alpha t}`],
  ["07", "Resolution and reliability",
    "Spectral resolution Δf and integration time Δt trade against each other. A reliable estimate needs Δt·Δf ≫ 1; cycle-frequency resolution is about 1/Δt. Press play and watch features condense out of the noise as the live integration time grows. A slowly oscillating Doppler is the same rule seen from the other side: its sidebands lie closer than 1/Δt, so instead of resolving them you watch the feature sweep.",
    String.raw`\Delta t\,\Delta f\gg1,\qquad \Delta\alpha\approx 1/\Delta t`],
  ["08", "Higher order",
    "Cyclic cumulants generalise all of this to orders three and up. Gaussian noise has no cumulants beyond order two, so these features are blind to it, and their pattern over (n, m) is a fingerprint of the modulation.",
    String.raw`C_x^{\alpha}(n,m)=\Big\langle \sum_{P}(-1)^{p-1}(p-1)!\prod_{\nu\in P}R_x(t;\nu)\;e^{-i2\pi\alpha t}\Big\rangle`],
  ["09", "Beyond independent symbols",
    "GMSK and every continuous-phase modulation are nonlinear: the phase remembers each symbol ever sent. Laurent showed they are nonetheless <em>exactly</em> sums of pulse trains, whose pseudo-symbols are correlated. Gardner's formula still holds with the symbols' correlation spectrum in place of their variance. For h = ½ the pseudo-symbols alternate between real and imaginary, and that alternation is the conjugate feature at 2f₀ ± 1/(2T).",
    String.raw`S_x^{\alpha}(f)=\frac{1}{T}\sum_{K,K'}C_K\big(f+\tfrac{\alpha}{2}\big)C^{*}_{K'}\big(f-\tfrac{\alpha}{2}\big)\sum_{l}c^{KK'}_{m}(l)\,e^{-i2\pi(f-\frac{\alpha}{2})lT}`],
  ["10", "A shaking clock",
    "A vibrating receiver warps time periodically. That is a linear, periodically time-varying system, so the signal stays cyclostationary: by Jacobi–Anger each cycle frequency grows Bessel sidebands, exactly like FM. When the period is longer than the record the sidebands are too close to resolve, and you see the cycle frequency itself sweep instead — line spectrum or instantaneous frequency, one phenomenon.",
    String.raw`x\big(t+\varepsilon\sin\tfrac{2\pi t}{P}\big):\quad \alpha\;\to\;\alpha+\tfrac{n}{P},\qquad\text{weight}\;\approx J_n(2\pi\alpha\varepsilon)`],
  ["11", "A wandering clock",
    "Oscillator phase noise is a random walk φ(t). A non-conjugate lag product keeps only the phase <em>difference</em> over τ, so those features survive, smoothed by a Lorentzian. A conjugate one keeps the phase itself, which wanders without bound: the feature, and every spectral line, averages away. That is a statement about infinite time — a record much shorter than 1/(2πβ) still shows them.",
    String.raw`\mathbb{E}\{e^{i[\varphi(t+\tau/2)-\varphi(t-\tau/2)]}\}=e^{-\pi\beta|\tau|}\;\Rightarrow\;S_y^{\alpha}=L_\beta\otimes S_x^{\alpha},\qquad S_{y^{*}}^{\alpha}=0`],
];

export function initPrimer() {
  const modal = $("#primer"), sheet = modal.querySelector(".sheet");
  const blocks = [el("button", { class: "ghost close", onclick: () => modal.classList.remove("on") }, "Close"),
    el("h1", {}, "Cyclostationarity, briefly"),
    el("div", { class: "sub" }, "Correlation between frequencies — and everything that follows from it.")];
  for (const [n, h, p, eq] of PRIMER) {
    const d = el("div", { class: "disp" });
    tex(eq, d, true);
    blocks.push(el("h2", {}, el("span", {}, n), h), el("p", { html: p }), d);
  }
  blocks.push(el("h2", {}, el("span", {}, "→"), "Further reading"), el("p", { html:
    "W. A. Gardner, <em>Statistical Spectral Analysis: A Nonprobabilistic Theory</em> (1988) · Gardner, “Exploitation of spectral redundancy in cyclostationary signals”, IEEE SP Magazine (1991) · " +
    "R. S. Roberts, W. A. Brown, H. H. Loomis, “Computationally efficient algorithms for cyclic spectral analysis”, IEEE SP Magazine (1991) · " +
    "W. A. Gardner &amp; C. M. Spooner, “The cumulant theory of cyclostationary time-series”, IEEE Trans. SP (1994) · " +
    "W. A. Gardner, A. Napolitano, L. Paura, “Cyclostationarity: half a century of research”, Signal Processing (2006) · " +
    "J. Antoni, “Cyclic spectral analysis in practice”, MSSP (2007), “Cyclostationarity by examples”, MSSP (2009), and with Xin and Hamzaoui “Fast computation of the spectral correlation”, MSSP (2017) · " +
    "P. A. Laurent, “Exact and approximate construction of digital phase modulations by superposition of amplitude modulated pulses”, IEEE Trans. Comm. (1986) · " +
    "A. Napolitano, <em>Cyclostationary Processes and Time Series</em> (2019) · C. M. Spooner, <em>The Cyclostationary Signal Processing</em> blog." }));
  sheet.replaceChildren(...blocks);
  $("#primer-btn").onclick = () => modal.classList.add("on");
  modal.addEventListener("click", (e) => { if (e.target === modal) modal.classList.remove("on"); });
  window.addEventListener("keydown", (e) => { if (e.key === "Escape") modal.classList.remove("on"); });
}
