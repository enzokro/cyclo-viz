---
title: "Discrete-Time Calibration, Exact Theory, and High-Performance Visualization for Cyclostationary Signal Processing"
author: "Chris Kroenke"
date: "2026-12-27"
slug: "cycloviz-discrete-time-calibration"
tags: ["signal-processing", "cyclostationarity", "dsp", "pytorch", "rust", "webgl"]
summary: "Exact discrete-time theory, cross-implementation calibration errata across ten public codebases, and three citable open-source packages (cyclo_learn in Python, cyclo_viz in Python and Rust) behind cycloviz.com."
live: "https://cycloviz.com"
code: "https://github.com/enzokro/cyclo-viz"
license: "MIT"
version: "0.2.0"
bibliography: "references.bib"
---

# Discrete-Time Calibration, Exact Theory, and High-Performance Visualization for Cyclostationary Signal Processing

**Chris Kroenke** · [enzokro.dev](https://enzokro.dev) · [cycloviz.com](https://cycloviz.com) · [github.com/enzokro/cyclo-viz](https://github.com/enzokro/cyclo-viz)

## Abstract

Practical verification of spectral-correlation estimators depends on discrete-time details that continuous-time formulas omit: spectral and cyclic aliasing, analysis-window attenuation across strip offsets, cycle-frequency scalloping on unpadded frame transforms, decimated channelizer images, and improper variance pairings in Welch error bars. We present **CycloViz**, an open-source cyclostationary signal processing suite organized as three citable packages under one mathematical specification: `cyclo_learn` (a Python/PyTorch library pairing continuous-time signal composition with exact discrete-time analytical theory), `cyclo_viz` (a Python/FastAPI WebGL2/Canvas2D interactive instrument), and `cyclo-viz` (a pure-Rust multi-threaded DSP crate with optional PyO3 bindings). Evaluating all six standard estimators (TSM, FSM, FAM, Fast-SC, SSCA, and CMS) against matched discrete-time expectations brings on-grid calibration within $\pm 0.16\text{ dB}$ and surfaces 64 pinned errata entries across ten public implementations and our own codebase, anchored independently against Antoni's `CPS_W`. On CPU, the Rust backend matches `cyclo_learn` to $7.7 \times 10^{-8}$ coherence RMS while accelerating FAM by $3.8\times$, blind SSCA search by $4.5\times$, and Fast-SC by $8.6\times$ at $N = 65{,}536$.

---

## 1. Introduction

A stationary random process has uncorrelated spectral components at distinct frequencies. A *cyclostationary* process—any waveform governed by an underlying clock, carrier, spreading code, cyclic prefix, or rotating shaft—exhibits correlation between components at $f + \alpha/2$ and $f - \alpha/2$ (or $f + \alpha/2$ and $\alpha/2 - f$ in the conjugate case) for a discrete set of *cycle frequencies* $\alpha$ (Gardner, 1988; Gardner, 1991; Antoni, 2009; Napolitano, 2019). The spectral correlation function (SCF) $S_x^{\alpha}(f)$ quantifies that correlation as a power spectral density, and the spectral coherence

$$
C_{x^{(*)}}^{\alpha}(f) = \frac{S_{x^{(*)}}^{\alpha}(f)}{\sqrt{S_x^{0}\!\left(f + \tfrac{\alpha}{2}\right)\, S_x^{0}\!\left(\pm\left(f - \tfrac{\alpha}{2}\right)\right)}}
$$

normalizes it onto the unit disk $|C^{\alpha}(f)| \le 1$.

Two traditions have developed this machinery largely in parallel: radio-frequency communications (modulation recognition, conjugate correlation, blind parameter recovery, and higher-order cyclic cumulants) and rotating-machinery diagnostics (second-order rolling-element bearing faults, Fast Spectral Correlation, and the Cyclic Modulation Spectrum). In both settings, moving from continuous-time equations to discrete-time code introduces systematic discrepancies—often a fraction of a decibel to several decibels—that easily go unnoticed without an exact sampled-signal reference.

This paper documents the discrete-time theory, estimator calibration, cross-implementation audit, and software design behind **CycloViz** (`https://cycloviz.com`). Rather than shipping a monolithic application, the repository provides three distinct, independently installable packages covered by a single citation (`CITATION.cff`):

1. **`cyclo_learn` (Python / PyTorch):** Compositional signal synthesis, exact discrete-time analytical theory, calibrated estimators, blind detection, higher-order cyclic cumulants, and a structured `Experiment` facade for notebooks and automated agents.
2. **`cyclo_viz` (Python / FastAPI / WebGL2 + Canvas2D):** An interactive six-panel visualizer linking the bifrequency plane, cycle-domain profile, $\alpha$-slice, channelizer, sub-band coherence probe, time-varying cyclic moments, and higher-order cumulant fingerprint, together with deterministic SigMF v1.2 export.
3. **`cyclo-viz` (Rust + optional PyO3 `abi3` bindings):** Zero-`unsafe`, multi-threaded (`rustfft` + `rayon`) implementations of the production estimators, callable directly from Rust or transparently from Python `cyclo_viz`.

All time indices are in samples and all frequencies are in cycles per sample ($f_s = 1$), with $f \in [-1/2, 1/2)$ and $\alpha \in [-1, 1)$. Every figure and table in this manuscript is reproduced directly from `paper/generate_figures.py` and recorded in `paper/results.json`.

---

## 2. Exact Discrete-Time Theory for Compositional Processes

### 2.1 Deterministic streams and PAM atoms

Following Gardner's fraction-of-time perspective (Gardner, 1988), every synthetic signal in `cyclo_learn` is defined as an infinite deterministic function of continuous time $t \in \mathbb{R}$, sampled at integer $n \in \mathbb{Z}$. Symbols, timing jitter, and white noise are evaluated through counter-based hashing of `(seed, stream, index)` with float64 sample indices and fractional-cycle phase arithmetic $e^{i 2\pi\,\mathrm{frac}(f_0 t)}$, so any window $[n_0, n_0 + N)$ renders identically regardless of request order or device (CPU, MPS, CUDA), even at $n_0 = 10^{10}$. Processes with infinite phase memory—continuous-phase modulation (CPM) phase walks and Wiener oscillator phase noise—use dyadic bridge trees that evaluate exact conditional samples in $O(\log t)$ time without burning through preceding samples.

Every `Process` carries two synchronized representations: its continuous-time waveform evaluator and a finite list of pulse-amplitude modulation (PAM) *atoms*

$$
x_j(t) = g_j\, e^{i 2\pi f_j t} \sum_{k \in \mathbb{Z}} b_{j,k}\, \tilde{p}_j(t - k T_j - \varepsilon_{j,k}),
$$

plus optional additive sine waves and white Gaussian noise. Linear modulations (BPSK, QPSK, QAM, ASK, OOK), offset modulations (OQPSK, MSK as two half-symbol-staggered rails), OFDM (one atom per subcarrier carrying its cyclic prefix), DSSS (one atom with the spread chip pulse), AM, and jittered impulse trains all reduce to this form. Nonlinear binary CPM signals—including GMSK—enter exactly through Laurent's decomposition (Laurent, 1986), which writes a constant-envelope CPM waveform as a finite sum of PAM trains with periodic pseudo-symbol covariance $c(k, l) = E[b_{i,k}\,b_{j,k-l}^{(*)}]$.

Every channel operator (`delay`, `mix`, `filter`, `conj`, `timescale`, `iq_imbalance`, `vibrate`, `phase_noise`, `+`, `*`) transforms the time-domain evaluator and the atom list in lockstep:

- **LTI filtering and multipath** multiply each atom's pulse spectrum $\tilde{P}_j(\nu)$ by the channel transfer function $H(\nu + f_j)$.
- **I/Q imbalance** ($y = K_1 x + K_2 x^*$) pairs each atom with its conjugated copy sharing the same symbol source, creating conjugate cycle frequencies even when $E[a^2] = 0$.
- **Periodic time warping** ($t \mapsto t + \varepsilon \sin(2\pi t / P)$) expands via Jacobi–Anger into Bessel filter branches $J_m(2\pi \rho \varepsilon)$ shifted by $m/P$, producing exact FM sideband combs $\alpha \pm n/P$ on every cycle frequency.
- **Wiener phase noise** ($e^{i\phi(t)}$ of linewidth $\beta$) leaves zero-exponent pairs smoothed by a Lorentzian of width $s^2 \beta$ in the lag domain (with discrete-time tail aliasing included) while erasing nonzero-exponent conjugate features and dissolving spectral lines into Lorentzians.

### 2.2 Discrete-time aliasing versus continuous-time formulas

In continuous time, an atom pair $(i, j)$ sharing a symbol source with periodic covariance Fourier coefficients $c_m(l)$ contributes spectral correlation at $\alpha = (f_i \mp f_j) + h/(Q T)$ given by Gardner's PAM formula. Sampling at unit rate folds both spectral and cyclic frequencies into the fundamental diamond via the aliasing sum

$$
S_d^{\alpha}(f) = \sum_{r, q \in \mathbb{Z}} S_c^{\alpha + r}\!\left(f + q - \frac{r}{2}\right).
$$

For bandlimited pulses (such as root-raised cosine), a bounded set of $(r, q)$ terms is exact. For slowly decaying pulses sampled at small rational symbol periods—most notably rectangular BPSK at integer $T$—every symbol edge falls on the same fractional sample phases, and high-order tails add coherently. Truncating the frequency-domain alias sum misses rectangular BPSK at $T = 10$ by $31\%$. In that regime, `cyclo_learn.theory` computes the exact periodic discrete autocorrelation $R_x[n, \tau]$ over one symbol period and transforms over lags directly, agreeing with discrete pulse-sample formulas to $10^{-11}$.

![Continuous-time vs exact discrete-time theory on sampled rectangular BPSK](figures/fig1_discrete_vs_continuous.png)

*Figure 1. Sampled rectangular BPSK ($T = 10$, $f_0 = 0.05$, $\text{SNR} = 10\text{ dB}$, $N = 65{,}536$). The time-smoothed cyclic periodogram (`scf_slice`, teal with $\pm 2\sigma$ Welch band) tracks exact discrete-time theory (violet) across the entire band, with $99.2\%$ of bins inside $\pm 2\sigma$ at $\alpha = 1/T$ and $98.0\%$ at $\alpha = 3/T$. The single-alias ($m = 0$) continuous-time formula (coral dashed) misses by $-0.51\text{ dB}$ at the $\alpha = 3/T$ peak and $3\text{–}5\text{ dB}$ across the aliased sidelobes.*

| Harmonic | $\alpha$ | Peak est. vs. exact DT | CT ($m=0$) vs. exact DT (peak) | Median shape err. vs. DT | Median shape err. vs. CT | DT inside $\pm 2\sigma$ |
|---|---:|---:|---:|---:|---:|---:|
| $k = 1$ | $0.10$ | $-0.025\text{ dB}$ | $-0.036\text{ dB}$ | $0.076\text{ dB}$ | $0.077\text{ dB}$ | $99.2\%$ |
| $k = 3$ | $0.30$ | $-0.260\text{ dB}$ | $-0.506\text{ dB}$ | $0.120\text{ dB}$ | $0.255\text{ dB}$ | $98.0\%$ |

### 2.3 Conjugate features and half-symbol I/Q stagger

For unstaggered linear modulations without I/Q imbalance, conjugate spectral correlation $S_{x^*}^{\alpha}(f)$ is proportional to $E[a^2]$: it vanishes for circular constellations ($E[a^2] = 0$, such as QPSK, 8PSK, and square QAM) and appears at $2f_0 + k/T$ when $E[a^2] \neq 0$ (BPSK, ASK, AM). Requiring *unstaggered* rails is essential. In OQPSK and MSK, the quadrature rail is delayed by $T/2$ relative to the in-phase rail. Although the complex symbols satisfy $E[a^2] = 0$, the half-symbol delay flips the relative phase of odd symbol-rate harmonics between the two rails by $e^{-i\pi k} = (-1)^k$, cancelling the odd non-conjugate harmonics while reinforcing the odd conjugate harmonics at $2f_0 \pm 1/(2T)$ (where $|C| \approx 1$). Binary CPM with modulation index $h = 1/2$ (including GMSK) exhibits the same mechanism through alternating real and imaginary Laurent pseudo-symbols.

### 2.4 Bearing fault timing models: CS2 jitter versus cumulative slip

Localized rolling-element bearing faults generate periodic impacts near a fault rate $1/T$ that excite a damped structural resonance. Two distinct arrival-time models are used in the diagnostics literature (Randall & Antoni, 2011):

1. **Non-cumulative i.i.d. timing jitter** ($t_k = kT + \varepsilon_k$, $\varepsilon_k \sim \mathcal{N}(0, \sigma^2)$): strictly second-order cyclostationary (CS2) with exact closed-form theory. Jitter attenuates the first-order periodic mean by the characteristic function $e^{-2\pi^2 \sigma^2 f^2}$ while preserving cyclic energy periodicity at $k/T$ for arbitrarily long records. This is the model implemented by `cyclo_learn.signals.Impacts` and CycloViz's default `bearing` scene.
2. **Cumulative random-walk slip** ($t_k = t_{k-1} + T + \varepsilon_k$): *pseudo-cyclostationary*. Arrival phase diffuses as $\sqrt{k}\,\sigma$, broadening cyclic lines and causing fixed-$\alpha$ coherence at $1/T$ to decay as the observation spans more impacts.

Figure 3(b) compares both models at $1\%$ timing variability ($\sigma = 0.01 T$, $1/T = 0.008$, resonance $f_r = 0.22$, $\text{SNR} = 10\text{ dB}$). Across $66$ to $2{,}097$ impacts ($N = 8\text{k}$ to $256\text{k}$), non-cumulative jitter holds steady at $|C| = 0.985\text{–}0.986$ against its exact CS2 limit ($0.988$), whereas cumulative slip falls from $0.921$ to $0.357$. Explicitly naming the timing model prevents conflating strictly CS2 benchmarks with pseudo-cyclostationary slip regimes.

---

## 3. Calibrated Estimators, Uncertainty, and Blind Detection

### 3.1 Common discrete-time conventions across six estimators

`cyclo_learn` and the Rust `cyclo-viz` crate implement six estimators under one symmetric lag convention $x(t + \tau/2)\,x^{(*)}(t - \tau/2)$ referenced to absolute sample time $n_0$:

- **TSM (`scf_slice`)** and **FSM (`scf_fsm`)** (Gardner, 1988): single-$\alpha$ frequency-shift cross-spectra via time or frequency smoothing, using exact continuous-frequency shifts $e^{\mp i \pi \alpha t}$ rather than integer-bin FFT rolls.
- **FAM (`fam`, `fam_image`)** (Roberts, Brown & Loomis, 1991): channelizer STFT with absolute-time demodulation followed by frame FFTs across channel pairs.
- **Fast-SC (`fast_sc`, `fast_sc_image`)** (Antoni, Xin & Hamzaoui, 2017): frequency-shifted channel pairs equalized across strip offset $\delta = \alpha - p/N_w$ by the window power response $R_w(\delta) = \sum_n w[n]^2 e^{i 2\pi \delta n}$.
- **SSCA (`ssca`)** (Brown & Loomis, 1993): full-rate ($L = 1$) channelizer multiplied by $x^{(*)}(n)$ at the window *center*, followed by a long strip FFT.
- **CMS (`cms`)** (Antoni, 2007; Buzzoni et al., 2018): cyclic modulation spectrum of squared sub-band envelopes, equalized by $R_w(\alpha)$ over $|\alpha| \le \Delta f / 2$.

Three implementation choices eliminate the largest systematic biases encountered in practice:

1. **Full-record 2·3·5-smooth lengths (`smooth_len`)** replace power-of-two truncation, retaining nearly the entire record without losing up to $3\text{ dB}$ of integration gain.
2. **2× cycle-frequency zero-padding (`pad = 2`)** limits off-grid Hamming scalloping from $-1.5\text{ dB}$ (half a bin off) to $\approx 0.1\text{ dB}$ while preserving the null distribution between grid lines.
3. **Matched denominator weights and periodic Catmull–Rom PSD interpolation** evaluate $S^0(f \pm \alpha/2)$ with the same time weighting $g$ as the numerator, preventing bounded-coherence distortion on steep spectra.

![Estimator level calibration and finite-resolution coherence vs SNR](figures/fig2_estimator_calibration.png)

*Figure 2. (a) Band-median error in dB relative to each estimator's exact matched-resolution expectation (`theory.expected`, 4-seed mean at $N = 65{,}536$, $\Delta f = 1/64$ on rectangular BPSK; CMS evaluated on the low-$\alpha$ bearing fault at $N_w = 16$). All six estimators sit within $\pm 0.16\text{ dB}$ on-grid and $\pm 0.38\text{ dB}$ off-grid. (b) Empirical TSM coherence on RRC BPSK ($\beta = 0.35$, $N = 32{,}768$, $N' = 128$, 8-seed mean) tracked accurately across $-16$ to $+12\text{ dB}$ SNR by combining finite-$\Delta f$ kernel smoothing with finite-$K$ ($K \approx 531$) magnitude bias.*

| Estimator | On-grid error (dB) | Off-grid error (dB) | Notes |
|---|---:|---:|---|
| TSM (`scf_slice`) | $+0.033$ | $+0.042$ | Exact continuous-$\alpha$ demodulation |
| FSM (`scf_fsm`) | $+0.164$ | $+0.207$ | Exact continuous-$\alpha$ shift, circular smoothing |
| FAM (`fam_image`) | $+0.094$ | $+0.040$ | Full-record `smooth_len`, `pad = 2` |
| Fast-SC (`fast_sc_image`) | $+0.031$ | $-0.384$ | Strip-offset $R_w(\delta)$ equalisation |
| SSCA (`ssca`) | $+0.032$ | $-0.030$ | $L = 1$, centred lag-0, `pad = 2` |
| CMS (`cms`, equalised) | $-0.046$ | $-0.127$ | Low-$\alpha$ bearing regime ($N_w = 16$, $|\alpha| \le \Delta f / 2$) |

### 3.2 Welch error bars with improper pairings

For complex Gaussian data, the variance of a Welch cross-periodogram estimate $\hat{S}^{\alpha}(f)$ with variance-reduction factor $V_W$ is $E|\hat{S} - S|^2 = V_W \bigl(S_u(f) S_v(f) + |S_{uv^*}(2f)|^2\bigr)$. Omitting the second (improper) Isserlis pairing understates standard errors by up to $63\%$ at frequencies where $2f$ coincides with a conjugate cycle frequency (as occurs on BPSK). `scf_slice(..., err=True)` includes the improper conjugate pairing directly, while `err="jackknife"` provides a model-free delete-one-block jackknife covering non-Gaussian fourth cumulants.

### 3.3 Calibrated blind detection and scope of the null

Blind detection (`search`) evaluates every SSCA cell against its exact stationary-Gaussian null variance

$$
V_{H_0}(f_k, \alpha) = \frac{\sum_n g_n^2}{w_c^2} \int |W(\nu - f_k)|^2\, S^0(\nu)\, S^0(\nu - \alpha)\, d\nu \;+\; V_{\text{self}}(f_k, \alpha),
$$

where $V_{\text{self}}$ accounts both for conjugate self-pairs ($f_1 = f_2$) and for the improper non-conjugate pairing along $2f \equiv 0 \pmod 1$ on real or non-circular signals. Under stationary Gaussian noise with arbitrary colored PSD, the normalized statistic $T = |\hat{S}|^2 / V_{H_0}$ follows $\mathrm{Exp}(1)$, giving a Bonferroni threshold $\gamma = \ln(n_{\text{tests}} / p_{\text{fa}})$.

Two safeguards harden the detector beyond stationary Gaussian inputs:

1. **Per-block empirical excess inflation:** Impulsive or heavy-tailed stationary processes carry a positive fourth cumulant that elevates $T$ above $\mathrm{Exp}(1)$. Along each strip, cells outside detected guards are partitioned into $\alpha$-blocks; whenever a block's empirical median exceeds $(1 + 3\,\text{SE})\ln 2$, $T$ is divided by $\text{median}/\ln 2$.
2. **Eight-segment time-coherence screening:** Each surviving candidate is split into $B = 8$ contiguous time segments and tested for complex mean consistency using an approximate $F(2, 14)$ statistic maximized over $\pm 2/N$ de-rotation offsets (with multiplicity and Bonferroni adjustment). While Stage 1 already controls false alarms under the Gaussian null, Stage 2 rejects isolated non-stationary bursts that concentrate energy into a brief portion of the record.

We emphasize the scope of this hypothesis test: rejecting stationary Gaussian noise with excess inflation demonstrates persistent cyclic correlation over the observation window, not a proof of strict asymptotic cyclostationarity under arbitrary non-Gaussian or impulsive interference.

![Blind SSCA detection below 0 dB SNR and bearing jitter vs cumulative slip](figures/fig3_detection_and_bearing.png)

*Figure 3. (a) Empirical detection probability $P_D$ of blind SSCA (`pfa = 1e-3`, 12 trials per SNR) on BPSK ($N = 32\text{k}$) and DSSS ($N = 64\text{k}$), reaching $P_D = 1.0$ by $-10\text{ dB}$ and $-11\text{ dB}$ SNR respectively, while empirical false-alarm rate over $60$ bandlimited Gaussian noise records is $0.000$ at $p_{\text{fa}} = 10^{-3}$. (b) Bearing-fault fundamental coherence ($f_r = 0.22$, $\alpha = 0.008$, $1\%$ timing spread) across $66$ to $2{,}097$ impacts: non-cumulative i.i.d. jitter matches exact CS2 theory ($0.988$) at all lengths, whereas cumulative slip decays from $0.921$ to $0.357$.*

### 3.4 Blind parameter recovery and higher-order cyclic cumulants

Following Gardner and Spooner (1994), `cyclo_learn.blind` recovers symbol rate $1/T$ and carrier frequency $f_0$ to sub-$1/N$ precision using harmonic comb voting (requiring $\ge 50\%$ harmonic support to avoid subharmonic hijacking), lag-domain periodicity checks for complete combs (pulsed radar and OFDM cyclic prefixes), and maximum-likelihood tone refinement on $x^n$. `cyclic_cumulants` extracts temporal moments by closed-form Dirichlet Gram projection across harmonic lattices—suppressing co-channel leakage and sub-bin rate jitter—and converts moments to cyclic cumulants up to sixth order with 8-block batch-means standard errors.

---

## 4. Cross-Implementation Calibration Audit

To validate our discrete-time theory against external code and published measurements, we audited ten public resources alongside our own codebase (`docs/errata.md`, rendered live at `https://cycloviz.com/#errata`). Every third-party repository or archive is fetched on demand by `validation/fetch.py` at a pinned commit or release and verified by SHA-256 without redistributing third-party files.

Each of the **64 entries** (34 external, 30 internal to CycloViz) carries an explicit verification status:

- **Measured & held by `pytest validation`** (51 entries): executed directly against discrete-time theory (with single-line in-harness patch-and-remeasure confirmation coded for `MM-5`, `FC-1`, `AN-1`, `DC-1`, and `DC-2`).
- **Inferred from output** (3 entries: `MW-1`, `SP-1`, `SP-2`): upstream source is unpublished or proprietary; the mechanism is verified quantitatively against published `.mat` files or upstream thesis listings.
- **Source only** (8 entries): verified by reading pinned source lines without execution.
- **Open** (2 entries: `MW-2`, `CY-30`): pending licensed source inspection or an online capture re-check.

### 4.1 Independent zero-errata anchor: Antoni's `CPS_W`

Before comparing against our own analytical formulas, we cross-checked against Jérôme Antoni's `CPS_W` / `SCoh_W` (MathWorks File Exchange 48909, v3, BSD). Executed in GNU Octave, `CPS_W` exhibits **zero discrepancies**: it agrees with `cyclo_learn.scf_slice` within hundredths of a dB in $|S^\alpha(f)|$, thousandths in $|C^\alpha(f)|$, and within $0.03$ in the Welch variance-reduction factor (`test_antoni::test_welch_agrees`, `test_antoni::test_error_bars`).

### 4.2 Summary of key discrete-time findings

Table 2 summarizes the principal mechanisms identified across external implementations and our own library. Full pinned line citations, verified properties credited to each author, and every internal entry (`CY-01`–`CY-30`) appear in [`docs/errata.md`](../docs/errata.md).

| Source (pinned) | IDs | Core discrete-time mechanism | Quantitative effect | Status |
|---|---|---|---|---|
| **Antoni `CPS_W`** (FEX 48909) | — | Independent reference Welch cyclic periodogram | Agrees with `scf_slice` to $<0.05\text{ dB}$; no discrepancies | Measured & held |
| **Da Costa (1996)** `AUTOSSCA` & **MathWorks** `commP25ssca` | `DC-1`, `DC-2`, `MW-1`, `MW-2` | Channelizer decimation $L = N'/4$ held for $L$ samples folds spectral images onto $\alpha + k/L$ (previously diagnosed in `commP25ssca.m` by Zack Pyatt on Spooner's 2019 post, citing April §3.1 and $L=1$ fix; traced here to Da Costa p. 100–101). Frame-start lag-0 alignment (`DC-2`) places $\tau = 0$ on Hamming's $0.08$ edge and interacts with `DC-1` | False white-noise lines at $\pm 1/4$ ($+9.9\text{ dB}$), $1/2$ ($+8.6\text{ dB}$); `DC-2` costs $5.9\text{–}10.9\text{ dB}$ PSD margin and raises the $\pm 1/4$ image relative to PSD by $5.02\text{ dB}$ ($-9.20$ centred vs. $-4.18\text{ dB}$ frame-start at $N'=16, L=4$) | `DC-1/2` measured; `MW-1` inferred; `MW-2` open |
| **Antoni `Fast_SC`** (FEX 60561) | `AN-1`–`AN-3` | For $\alpha_{\max} > F_s/4$, hop drops to $R=1$ ($F_a = F_s$) and calibration adds the $F_a$-shifted main lobe twice (`AN-1`). Untapered unpadded frame FFT spaces $\alpha$ by $1/(KR)$ (`AN-3`). Asymmetric lower-frequency indexing $f_{\text{low}} = f_{\text{sym}} - \alpha/2 \ge 0$ restricts output to $f_{\text{sym}} \ge \alpha/2$; L319 divides by $F_s$ (per-Hz density) | $-2.92\text{ dB}$ whenever $\alpha_{\max} > F_s/4$ (above typical bearing bands); $-1.21\text{ dB}$ predicted scalloping at $0.4$-bin offset ($-1.58\text{ dB}$ 4-seed mean with seed-3 bin hop); omits $|f_{\text{sym}}| < \alpha/2$ cross-zero carrier peaks; $1000\times$ unit scale at $F_s = 1\text{ kHz}$ | Measured & held |
| **Buzzoni `CMSfun`** (FEX 71457) | `BU-1`, `BU-2` | Time grid spaces $K$ frames by $L/K$ instead of hop $R$; coherence omits $R_w(\alpha)$ equalisation | $\alpha$ axis scaled by $0.99659$; coherence reads $0.81$ vs. $0.94$ theory at $0.6$-bin offset | Measured & held |
| **Markowski `libcsp`** (`7bc924c`) | `MM-1`–`MM-9` | FAM shifts $\alpha$ one bin high (`q += 1`), scales by $1.5 N'$, and keeps $\pm 1/N'$ strips; fixed coherence threshold `0.1`; integer-bin FSM shifts; `mksig` integer `sps` truncation | $+16.8\text{ dB}$ on white noise at $N'=32$; 20 false alarms on noise at $N=2^{14}$; $-1.2\text{ dB}$ off-grid FSM | Measured & held |
| **PySDR Ch. 22** (`63dbadb`) | `PY-1`–`PY-4` | Truncated integer-bin FSM shift (leaves $(\alpha N)\bmod 2 \in [0,2)$-bin miss at any $N$, null at odd $\alpha N$); coherence divides before smoothing without $|\cdot|^2$ (scales linearly with amplitude; L597 writes $C_x^0$ for $S_x^0$); FAM truncates $P_e$ to power of two and stores $|S|^2$ at L874 | $-7.2\text{ dB}$ at $\alpha = 0.1, N = 2^{16}$; coherence $10^3\text{–}10^4$ on unit noise; squared FAM magnitudes | Measured & held |
| **Leong `phwl`** (`3c8c17a`) & **Hirono** (`0775d79`) | `LE-1`, `FC-1` | `phwl` truncates default (`N=None`) FAM frames to power of two; `fchirono` uses endpoint-inclusive `np.linspace`, stretching blocks by $N_{\text{dft}}/(N_{\text{dft}}-1)$ | `phwl` discards up to half the record by default; `fchirono` attenuates by $|\mathrm{sinc}(\alpha)|$: $-0.07\text{ dB}$ at $0.1$, $-0.46\text{ dB}$ at $0.25$, $-1.21\text{ dB}$ at $0.4$ | Measured & held |
| **Spooner Verification Guide** | `SP-1`, `SP-2` | Reference curves follow the continuous-time PAM modelling convention (`SP-1`, not a code error); published FSM levels attenuate with $|\alpha|$ matching truncated $\lfloor 2N\alpha \rfloor$ whole-bin shifting (`SP-2`) | Published FSM tracks discrete theory $3\text{–}7\times$ closer than CT curves ($0.06\text{–}0.10\text{ dB}$ vs. $0.30\text{–}0.59\text{ dB}$); $-0.63\text{ dB}$ at $\alpha = 0.3$ (simulated truncated whole-bin FSM matches all 6 slices within $0.035\text{ dB}$) | Inferred from output |
| **CycloViz (internal)** | `CY-01`–`CY-30` | 30 self-discovered defects fixed during development (unpadded SSCA, missing CMS equalisation, power-of-two FAM/SSCA truncation, narrow-span $\alpha=0$ guide bias, real-signal non-conjugate null variance, odd-$N_w$ conjugate Fast-SC indexing, co-channel HOS aliasing, etc.) | 29 resolved and held by regression tests (`pytest`); 1 open (`CY-30`: online GSM capture re-check) | 29 held, 1 open |

Publishing our own 30 internal defects alongside the external audit reflects how discrete-time calibration works in practice: several of our fixes—including CMS $R_w(\alpha)$ equalisation (`CY-06`), improper Welch error bars (`CY-17`), and full-record `smooth_len` (`CY-15`)—were discovered directly by cross-checking against Buzzoni, Antoni, and Markowski.

---

## 5. Software Architecture and Performance

### 5.1 Three citable packages

| Package | Install / Build | Role | Runtime dependencies |
|---|---|---|---|
| **`cyclo_learn`** | `pip install ./packages/cyclo_learn` | Core signal composition, exact discrete-time theory, estimators, blind detection, HOS, `Experiment` facade | Python $\ge 3.11$, PyTorch $\ge 2.10$, NumPy |
| **`cyclo_viz` (Python)** | `pip install ./packages/cyclo_viz` | FastAPI + WebSocket backend, binary zero-copy wire format, 6-panel WebGL2/Canvas2D frontend, SigMF export | `cyclo-learn`, FastAPI, Uvicorn |
| **`cyclo-viz` (Rust)** | `cargo add cyclo-viz` / `crates/cyclo_viz_py` | Pure-Rust `#![forbid(unsafe_code)]` estimators (`rustfft` + `rayon`) and optional PyO3 `abi3-py311` native backend (`cyclo_viz._native`) | None (pure Rust) |

A thin `cyclo/` compatibility shim transparently forwards imports to `cyclo_learn`, preserving backwards compatibility for existing scripts while cleanly separating the teaching/research library from the production visualizer.

### 5.2 Interactive instrument design and graceful degradation

`cyclo_viz` serves a vanilla ES-module frontend with zero bundler overhead over a binary WebSocket protocol (`[u32 header length][JSON header][8-byte aligned raw float32 arrays]`). Interactive controls coalesce latest-wins with cheap $N/4$ draft snapshots during slider drags, while blind higher-order cumulants execute asynchronously off the interactive path.

Two operational constraints shape the public deployment at `https://cycloviz.com`:

- **No-WebGL2 fallback:** Navigation, Cyclo Overview, Errata, and Data initialize independently of WebGL2 and the WebSocket. Whenever a browser lacks WebGL2 (such as headless or cloud environments), both the bifrequency plane and the scrolling channelizer fall back automatically to Canvas2D renderers with full 2-D map picking, colormaps, and the *est $\leftrightarrow$ theory* wipe intact.
- **Reproducible export without upload attack surface:** Public file uploads remain disabled by default (`CYCLO_ALLOW_UPLOADS=0`). Any synthetic scene exports deterministically from $n_0 = 0$ as a SigMF v1.2 archive (`.sigmf-data`, `.sigmf-meta` with SHA-512, `scene.json`, standalone `reproduce.py`, and `CITATION.txt`), `.tim` (CSP Blog format), `.npy`, or `.cf32`.

### 5.3 Cross-language parity and multi-core throughput

When `cyclo_viz._native` is present and the server runs on CPU (`CYCLO_BACKEND=auto`, default in the multi-stage production `Dockerfile`), `cyclo_viz.backend` dispatches plane estimation, blind SSCA search, TSM $\alpha$-slices, PSD, spectrogram, CAF, and sub-band probes to Rust with the Python GIL released across Rayon worker threads.

Cross-language parity tests (`tests/test_rust_parity.py`) confirm agreement across every estimator: on $N = 65{,}536$ BPSK (`nchan = 64`), Rust and PyTorch FAM planes match to $7.72 \times 10^{-8}$ coherence RMS with identical $H_0$ guides ($0.1340$), and TSM slices match within $2 \times 10^{-4}$ relative error in $|S|$.

![Multi-core throughput benchmark comparing PyTorch CPU and Rust Rayon](figures/fig4_rust_vs_pytorch_perf.png)

*Figure 4. Wall-clock CPU latency (12-core Darwin arm64, PyTorch 2.14.1 vs. Rust `cyclo-viz` 0.2.0 with Rayon, minimum of 3–5 warm runs after warmup). Pure Rust outperforms PyTorch CPU across every operation and record length, reaching $3.8\times$ on FAM, $4.5\times$ on blind SSCA search, and $8.6\text{–}9.4\times$ on Fast-SC.*

| Operation ($N' = 64$, slice $256$) | $N = 32{,}768$ (PyTorch / Rust) | $N = 65{,}536$ (PyTorch / Rust) | $N = 131{,}072$ (PyTorch / Rust) | Speedup ($64\text{k}$) |
|---|---:|---:|---:|---:|
| FAM image ($256 \times 64$, `pad=2`) | $68.8\text{ ms}$ / **$19.0\text{ ms}$** | $146.1\text{ ms}$ / **$38.1\text{ ms}$** | $321.3\text{ ms}$ / **$81.1\text{ ms}$** | **$3.8\times$** |
| Fast-SC image ($256 \times 64$, `pad=2`) | $107.7\text{ ms}$ / **$13.3\text{ ms}$** | $235.8\text{ ms}$ / **$27.3\text{ ms}$** | $494.8\text{ ms}$ / **$52.5\text{ ms}$** | **$8.6\times$** |
| Blind SSCA search (`pfa=1e-3`) | $98.2\text{ ms}$ / **$22.2\text{ ms}$** | $205.3\text{ ms}$ / **$45.5\text{ ms}$** | $401.2\text{ ms}$ / **$92.4\text{ ms}$** | **$4.5\times$** |
| TSM $\alpha$-slice (`err=True`) | $2.32\text{ ms}$ / **$1.71\text{ ms}$** | $3.51\text{ ms}$ / **$2.46\text{ ms}$** | $4.72\text{ ms}$ / **$4.12\text{ ms}$** | **$1.4\times$** |
| Cyclic autocorrelation ($9 \times 33$) | $2.99\text{ ms}$ / **$1.56\text{ ms}$** | $6.12\text{ ms}$ / **$3.12\text{ ms}$** | $14.03\text{ ms}$ / **$5.80\text{ ms}$** | **$2.0\times$** |

Because Rust releases the GIL and avoids Python dispatch overhead in irregular strip-pair scatter loops and column-wise excess-factor medians, a full CPU snapshot (two planes, two blind searches, spectra, moments, and initial slice) drops from roughly half a second to under $120\text{ ms}$ at $N = 32{,}768$, while live streaming ticks (`pad = 1`) run at $\approx 10\text{–}15\text{ ms}$ per frame.

---

## 6. Reproducibility, Availability, and Citation

Every claim, figure, and errata measurement in this paper is reproducible from the public MIT-licensed repository at `https://github.com/enzokro/cyclo-viz`:

```bash
# 1. Core Python & Rust test suites (including cross-language parity)
pytest -q
cargo test -p cyclo-viz --release

# 2. Regenerate all four figures and paper/results.json
python paper/generate_figures.py

# 3. External validation against pinned upstream datasets and codebases
pytest validation -q
```

An executed interactive companion notebook is provided at `notebooks/cycloviz_tour.ipynb`. If you use `cyclo_learn`, `cyclo_viz`, or the Rust `cyclo-viz` crate in academic or engineering work, please cite `CITATION.cff`:

```bibtex
@software{kroenke2026cycloviz,
  author  = {Chris Kroenke},
  title   = {{CycloViz}: Discrete-Time Calibration, Analytical Theory, and High-Performance Visualization for Cyclostationary Signal Processing},
  year    = {2026},
  version = {0.2.0},
  license = {MIT},
  url     = {https://cycloviz.com},
  note    = {Packages: cyclo\_learn (Python), cyclo\_viz (Python), cyclo-viz (Rust). Repository: https://github.com/enzokro/cyclo-viz}
}
```

## References

- Antoni, J. (2007). Cyclic spectral analysis in practice. *Mechanical Systems and Signal Processing*, 21(2), 597–630.
- Antoni, J. (2009). Cyclostationarity by examples. *Mechanical Systems and Signal Processing*, 23(4), 987–1036.
- Antoni, J., Xin, G., & Hamzaoui, N. (2017). Fast computation of the spectral correlation. *Mechanical Systems and Signal Processing*, 92, 248–277.
- Brown, W. A., & Loomis, H. H. (1993). Digital implementations of spectral correlation analyzers. *IEEE Transactions on Signal Processing*, 41(2), 703–720.
- Buzzoni, M., Antoni, J., & D'Elia, G. (2018). Blind deconvolution based on cyclostationarity maximization and its application to fault identification. *Journal of Sound and Vibration*, 432, 569–601.
- Da Costa, E. L. (1996). *Detection and Identification of Cyclostationary Signals*. MS Thesis, Naval Postgraduate School.
- Gardner, W. A. (1988). *Statistical Spectral Analysis: A Nonprobabilistic Theory*. Prentice-Hall.
- Gardner, W. A. (1991). Exploitation of spectral redundancy in cyclostationary signals. *IEEE Signal Processing Magazine*, 8(2), 14–36.
- Gardner, W. A., & Spooner, C. M. (1994). The cumulant theory of cyclostationary time-series, Part I: Foundation. *IEEE Transactions on Signal Processing*, 42(12), 3387–3408.
- Laurent, P. A. (1986). Exact and approximate construction of digital phase modulations by superposition of amplitude modulated pulses (AMP). *IEEE Transactions on Communications*, 34(2), 150–160.
- Napolitano, A. (2019). *Cyclostationary Processes and Time Series: Theory, Applications, and Generalizations*. Academic Press.
- Randall, R. B., & Antoni, J. (2011). Rolling element bearing diagnostics—A tutorial. *Mechanical Systems and Signal Processing*, 25(2), 485–520.
- Roberts, R. S., Brown, W. A., & Loomis, H. H. (1991). Computationally efficient algorithms for cyclic spectral analysis. *IEEE Signal Processing Magazine*, 8(2), 38–49.
- Spooner, C. M., & Gardner, W. A. (1994). The cumulant theory of cyclostationary time-series, Part II: Development and applications. *IEEE Transactions on Signal Processing*, 42(12), 3409–3429.
- Spooner, C. M. (2016–2026). *The Cyclostationary Signal Processing (CSP) Blog*, including *MATLAB's SSCA: `commP25ssca.m`* (2019, with comment by Zack Pyatt). `https://cyclostationary.blog/`
