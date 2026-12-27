---
title: "Calibrating Cyclostationary Signal Analysis: Exact Sampled Theory, Errata, and the CycloViz Suite"
author: "Chris Kroenke"
date: "2026-12-27"
slug: "cycloviz-calibrated-cyclostationarity"
tags: ["signal-processing", "cyclostationarity", "dsp", "pytorch", "rust", "webgl"]
summary: "Exact theory for sampled cyclostationary signals, a calibration audit of 64 entries across ten public implementations, and three open packages (cyclo_learn in Python, cyclo_viz in Python and Rust) behind cycloviz.com."
live: "https://cycloviz.com"
code: "https://github.com/enzokro/cyclo-viz"
license: "MIT"
version: "0.2.0"
bibliography: "references.bib"
---

# Calibrating Cyclostationary Signal Analysis: Exact Sampled Theory, Errata, and the CycloViz Suite

**Chris Kroenke** · [enzokro.dev](https://enzokro.dev) · [cycloviz.com](https://cycloviz.com) · [github.com/enzokro/cyclo-viz](https://github.com/enzokro/cyclo-viz)

## Abstract

Verifying a spectral correlation estimator in code is subtler than textbook formulas suggest. Sampling aliases both spectral frequency and cycle frequency. Analysis windows attenuate and rotate strip estimators away from channel centers. Unpadded transforms scallop peaks that fall between bins. Decimated channelizers fold spectral images across the plane, and standard Welch error bars understate variance whenever a signal is improper.

We present **CycloViz**, an open suite for cyclostationary signal processing built as three citable packages sharing one mathematical specification: `cyclo_learn` (a Python and PyTorch library pairing signal composition with exact theory for sampled waveforms), `cyclo_viz` (a Python and FastAPI web visualizer rendered with WebGL2 and a Canvas2D fallback), and `cyclo-viz` (a multithreaded Rust crate with optional PyO3 bindings). Across all six standard estimators (TSM, FSM, FAM, Fast-SC, SSCA, and CMS), calibrating against exact windowed theory keeps error within $\pm 0.16\text{ dB}$ on the frequency grid. Testing ten public implementations against those same formulas surfaced 64 pinned errata entries, including 30 defects we found and fixed in our own code, anchored independently against Antoni's `CPS_W`. On CPU, the Rust backend matches `cyclo_learn` to $7.7 \times 10^{-8}$ coherence RMS while speeding up FAM by $3.8\times$, blind SSCA search by $4.5\times$, and Fast-SC by $8.6\times$ at $N = 65{,}536$.

---

## 1. Introduction

A stationary signal has second-order statistics that do not vary in time. In the frequency domain, distinct spectral components are uncorrelated, so the power spectral density tells the entire second-order story.

Modulated waveforms and rotating machines carry periodic clocks: symbol rates, carriers, spreading codes, cyclic prefixes, and shaft speeds. Their statistics repeat periodically, correlating spectral components at $f + \alpha/2$ and $f - \alpha/2$ (or $f + \alpha/2$ and $\alpha/2 - f$ in the conjugate case) for a discrete set of *cycle frequencies* $\alpha$ (Gardner, 1988, 1991; Antoni, 2009; Napolitano, 2019). The spectral correlation function $S_x^{\alpha}(f)$ measures that correlation as a power density, and the spectral coherence

$$
C_{x^{(*)}}^{\alpha}(f) = \frac{S_{x^{(*)}}^{\alpha}(f)}{\sqrt{S_x^{0}\!\left(f + \tfrac{\alpha}{2}\right)\, S_x^{0}\!\left(\pm\left(f - \tfrac{\alpha}{2}\right)\right)}}
$$

normalizes it to the unit disk $|C^{\alpha}(f)| \le 1$. At $\alpha = 0$, spectral correlation reduces to the ordinary PSD.

Two engineering communities use these tools with little overlap: radio communications (modulation classification, conjugate correlation, blind parameter recovery, and cyclic cumulants) and rotating machinery diagnostics (bearing fault impacts, Fast Spectral Correlation, and the Cyclic Modulation Spectrum). In both fields, moving from continuous equations on paper to sampled code introduces quiet errors ranging from a fraction of a decibel to more than ten decibels. Without an exact sampled reference, those errors are easy to overlook or blame on finite records.

This paper describes the theory, calibration, errata audit, and software behind **CycloViz** (`https://cycloviz.com`). The repository packages the work into three independently installable libraries under one citation (`CITATION.cff`):

1. **`cyclo_learn` (Python and PyTorch):** Compositional signal synthesis, exact theory for sampled signals, calibrated estimators, blind detection, cyclic cumulants, and an `Experiment` class built for Jupyter notebooks and automated agents.
2. **`cyclo_viz` (Python, FastAPI, WebGL2, and Canvas2D):** An interactive visualizer with six linked panels (the bifrequency plane, cycle domain profile, $\alpha$ slice, channelizer, subband probe, cyclic moments, and cumulant fingerprint) paired with deterministic SigMF v1.2 export.
3. **`cyclo-viz` (Rust with optional PyO3 `abi3` bindings):** Safe (`#![forbid(unsafe_code)]`), multithreaded (`rustfft` and `rayon`) implementations of the production estimators, usable directly from Rust or transparently inside Python `cyclo_viz`.

Throughout this paper, time is measured in samples and frequency in cycles per sample ($f_s = 1$), so $f \in [-1/2, 1/2)$ and $\alpha \in [-1, 1)$. Every figure and table is generated directly by `paper/generate_figures.py` and recorded in `paper/results.json`.

---

## 2. Exact Theory for Composed, Sampled Signals

### 2.1 Deterministic streams and PAM atoms

Following Gardner's fraction of time framework (Gardner, 1988), every synthetic signal in `cyclo_learn` is a single deterministic function of continuous time $t \in \mathbb{R}$, sampled at integer indices $n \in \mathbb{Z}$. Symbols, timing offsets, and white noise are computed by counter hashing `(seed, stream, index)` on float64 times, with carrier phase evaluated as $e^{i 2\pi\,\mathrm{frac}(f_0 t)}$. Any window $[n_0, n_0 + N)$ produces the same samples in any order on CPU, Apple Silicon MPS, or CUDA, even at $n_0 = 10^{10}$. Signals with infinite phase memory (continuous phase modulation walks and Wiener oscillator phase noise) use dyadic bridge trees to draw exact conditional samples in $O(\log t)$ steps without simulating the entire history.

Every `Process` keeps two views in lockstep: a callable waveform generator and a finite list of pulse amplitude modulation (PAM) *atoms*

$$
x_j(t) = g_j\, e^{i 2\pi f_j t} \sum_{k \in \mathbb{Z}} b_{j,k}\, \tilde{p}_j(t - k T_j - \varepsilon_{j,k}),
$$

plus any additive sine waves and white Gaussian noise. Standard linear modulations (BPSK, QPSK, QAM, ASK, OOK), staggered modulations (OQPSK and MSK as two rails offset by half a symbol), OFDM (one atom per subcarrier carrying its cyclic prefix), DSSS (one atom whose pulse is the spread chip sequence), AM, and jittered impulse trains all reduce to this form. Nonlinear binary CPM waveforms, including GMSK, enter through Laurent's exact decomposition (Laurent, 1986), which expresses a constant envelope CPM signal as a finite sum of PAM trains with periodic pseudosymbol covariance $c(k, l) = E[b_{i,k}\,b_{j,k-l}^{(*)}]$.

Every channel operator (`delay`, `mix`, `filter`, `conj`, `timescale`, `iq_imbalance`, `vibrate`, `phase_noise`, `+`, `*`) transforms the waveform and the atom list together:

- **LTI filters and multipath** multiply each atom's pulse spectrum $\tilde{P}_j(\nu)$ by the channel transfer function $H(\nu + f_j)$.
- **I/Q imbalance** ($y = K_1 x + K_2 x^*$) pairs each atom with a conjugated copy sharing the same symbol stream, creating conjugate features even when $E[a^2] = 0$.
- **Periodic time warping** ($t \mapsto t + \varepsilon \sin(2\pi t / P)$) expands by Jacobi–Anger into Bessel filter branches $J_m(2\pi \rho \varepsilon)$ shifted by $m/P$, giving every cycle frequency FM sidebands at $\alpha \pm n/P$.
- **Wiener phase noise** ($e^{i\phi(t)}$ of linewidth $\beta$) leaves pairs whose phase exponents cancel smoothed by a Lorentzian of width $s^2 \beta$ in the lag domain (including discrete tail aliases), while erasing conjugate features and dissolving spectral lines into Lorentzians.

### 2.2 Sampling aliases versus continuous formulas

In continuous time, a pair of atoms $(i, j)$ sharing a symbol source with periodic covariance Fourier coefficients $c_m(l)$ contributes spectral correlation at $\alpha = (f_i \mp f_j) + h/(Q T)$ via Gardner's PAM formula. Sampling at unit rate folds both spectral and cyclic frequencies into the fundamental diamond through the aliasing sum

$$
S_d^{\alpha}(f) = \sum_{r, q \in \mathbb{Z}} S_c^{\alpha + r}\!\left(f + q - \frac{r}{2}\right).
$$

For bandlimited pulses such as root raised cosine, a small finite set of $(r, q)$ terms is exact. For slowly decaying pulses sampled at short rational symbol periods, most notably rectangular BPSK at integer $T$, symbol edges always land on the same fractional sample phases and distant spectral tails add coherently. Truncating the alias sum misses rectangular BPSK at $T = 10$ by $31\%$. In that case, `cyclo_learn.theory` computes the exact periodic sampled autocorrelation $R_x[n, \tau]$ over one period and transforms over lags directly, agreeing with discrete pulse formulas to $10^{-11}$.

![Continuous vs exact sampled theory on rectangular BPSK](figures/fig1_discrete_vs_continuous.png)

*Figure 1. Sampled rectangular BPSK ($T = 10$, $f_0 = 0.05$, $\text{SNR} = 10\text{ dB}$, $N = 65{,}536$). The time smoothed cyclic periodogram (`scf_slice`, teal with $\pm 2\sigma$ Welch band) follows exact sampled theory (violet) across the band, with $99.2\%$ of bins inside $\pm 2\sigma$ at $\alpha = 1/T$ and $98.0\%$ at $\alpha = 3/T$. The unaliased ($m = 0$) continuous formula (coral dashed) sits $-0.51\text{ dB}$ low at the $\alpha = 3/T$ peak and $3$ to $5\text{ dB}$ low in the sidelobes.*

| Harmonic | $\alpha$ | Peak est. vs. sampled theory | Unaliased CT vs. sampled theory (peak) | Median shape err. vs. sampled | Median shape err. vs. CT | Sampled theory inside $\pm 2\sigma$ |
|---|---:|---:|---:|---:|---:|---:|
| $k = 1$ | $0.10$ | $-0.025\text{ dB}$ | $-0.036\text{ dB}$ | $0.076\text{ dB}$ | $0.077\text{ dB}$ | $99.2\%$ |
| $k = 3$ | $0.30$ | $-0.260\text{ dB}$ | $-0.506\text{ dB}$ | $0.120\text{ dB}$ | $0.255\text{ dB}$ | $98.0\%$ |

### 2.3 Conjugate features and I/Q stagger

For unstaggered linear modulations without I/Q imbalance, conjugate spectral correlation $S_{x^*}^{\alpha}(f)$ scales with $E[a^2]$. It vanishes for circular constellations ($E[a^2] = 0$, such as QPSK, 8PSK, and square QAM) and appears near $2f_0 + k/T$ when $E[a^2] \neq 0$ (BPSK, ASK, AM).

The unstaggered condition matters. In OQPSK and MSK, the quadrature rail is delayed by $T/2$ relative to the inphase rail. Even though the complex symbols satisfy $E[a^2] = 0$, that half symbol delay rotates odd harmonics between the rails by $e^{-i\pi k} = (-1)^k$. The odd non-conjugate harmonics cancel while the odd conjugate harmonics add constructively at $2f_0 \pm 1/(2T)$, reaching $|C| \approx 1$. Binary CPM with $h = 1/2$ (including GMSK) produces the same conjugate features through alternating real and imaginary Laurent pseudosymbols.

### 2.4 Bearing faults: independent jitter versus cumulative slip

A localized bearing fault rings a structural resonance once per fault period $T$. Two arrival time models appear in the diagnostics literature (Randall & Antoni, 2011):

1. **Independent jitter around a fixed clock** ($t_k = kT + \varepsilon_k$, with $\varepsilon_k \sim \mathcal{N}(0, \sigma^2)$): strictly second-order cyclostationary (CS2) with closed form theory. Jitter damps the periodic mean by $e^{-2\pi^2 \sigma^2 f^2}$ while keeping the impact energy strictly periodic at $k/T$ for any record length. This is the model in `cyclo_learn.signals.Impacts` and CycloViz's default `bearing` scene.
2. **Cumulative slip** ($t_k = t_{k-1} + T + \varepsilon_k$): *pseudo-cyclostationary*. Arrival phase wanders as a random walk growing like $\sqrt{k}\,\sigma$, broadening cyclic lines and causing fixed $\alpha$ coherence at $1/T$ to decay as the record grows.

Figure 3(b) compares both models at $1\%$ timing spread ($\sigma = 0.01 T$, $1/T = 0.008$, resonance $f_r = 0.22$, $\text{SNR} = 10\text{ dB}$). From $66$ to $2{,}097$ impacts ($N = 8\text{k}$ to $256\text{k}$), independent jitter holds steady at $|C| = 0.985$ to $0.986$ against its exact CS2 limit ($0.988$). Cumulative slip falls from $0.921$ down to $0.357$. Naming the timing model explicitly keeps strictly CS2 benchmarks distinct from slip regimes.

---

## 3. Calibrated Estimators, Uncertainty, and Blind Detection

### 3.1 Six estimators under one convention

Both `cyclo_learn` and the Rust `cyclo-viz` crate implement six estimators using the symmetric lag convention $x(t + \tau/2)\,x^{(*)}(t - \tau/2)$, referenced to absolute sample time $n_0$:

- **TSM (`scf_slice`)** and **FSM (`scf_fsm`)** (Gardner, 1988): single $\alpha$ frequency shift cross spectra using time or frequency smoothing, with exact continuous shifts $e^{\mp i \pi \alpha t}$ instead of integer bin rolls.
- **FAM (`fam`, `fam_image`)** (Roberts, Brown & Loomis, 1991): STFT channelizer with absolute time demodulation followed by frame FFTs over channel pairs.
- **Fast-SC (`fast_sc`, `fast_sc_image`)** (Antoni, Xin & Hamzaoui, 2017): frequency shifted channel pairs equalized across strip offset $\delta = \alpha - p/N_w$ by the window response $R_w(\delta) = \sum_n w[n]^2 e^{i 2\pi \delta n}$.
- **SSCA (`ssca`)** (Brown & Loomis, 1993): full rate ($L = 1$) channelizer multiplied by $x^{(*)}(n)$ at the window center, followed by a long strip FFT.
- **CMS (`cms`)** (Antoni, 2007; Buzzoni et al., 2018): Fourier transform of squared subband envelopes, equalized by $R_w(\alpha)$ over $|\alpha| \le \Delta f / 2$.

Three engineering choices remove the main sources of estimator bias:

1. **Full record smooth lengths (`smooth_len`)** pick the largest 2·3·5 smooth length that fits the input instead of truncating to a power of two, avoiding up to $3\text{ dB}$ of wasted integration time.
2. **Zero padding in $\alpha$ by a factor of two (`pad = 2`)** cuts worst case Hamming scalloping between grid bins from $-1.5\text{ dB}$ to about $0.1\text{ dB}$ while preserving the null law between bins.
3. **Matched denominator weights and periodic Catmull–Rom PSD interpolation** weight $S^0(f \pm \alpha/2)$ with the same time window $g$ as the numerator, keeping coherence accurate across steep spectral edges.

![Estimator calibration and finite resolution coherence vs SNR](figures/fig2_estimator_calibration.png)

*Figure 2. (a) Median error across the signal band relative to each estimator's exact windowed expectation (`theory.expected`, averaged over 4 seeds at $N = 65{,}536$, $\Delta f = 1/64$ on rectangular BPSK; CMS evaluated on the bearing fault at $N_w = 16$). All six estimators sit within $\pm 0.16\text{ dB}$ on the grid and $\pm 0.38\text{ dB}$ between grid bins. (b) Measured TSM coherence on RRC BPSK ($\beta = 0.35$, $N = 32{,}768$, $N' = 128$, averaged over 8 seeds) tracked closely from $-16$ to $+12\text{ dB}$ SNR once both finite channel width $\Delta f$ and finite averages ($K \approx 531$) are included.*

| Estimator | On grid (dB) | Off grid (dB) | Notes |
|---|---:|---:|---|
| TSM (`scf_slice`) | $+0.033$ | $+0.042$ | Exact continuous $\alpha$ demodulation |
| FSM (`scf_fsm`) | $+0.164$ | $+0.207$ | Exact continuous $\alpha$ shift, circular smoothing |
| FAM (`fam_image`) | $+0.094$ | $+0.040$ | Full record `smooth_len`, `pad = 2` |
| Fast-SC (`fast_sc_image`) | $+0.031$ | $-0.384$ | Strip offset $R_w(\delta)$ equalization |
| SSCA (`ssca`) | $+0.032$ | $-0.030$ | $L = 1$, centered lag 0, `pad = 2` |
| CMS (`cms`, equalized) | $-0.046$ | $-0.127$ | Bearing regime ($N_w = 16$, $|\alpha| \le \Delta f / 2$) |

### 3.2 Welch error bars for proper and improper signals

For complex Gaussian data, the variance of a Welch cross periodogram estimate $\hat{S}^{\alpha}(f)$ with variance reduction factor $V_W$ is $E|\hat{S} - S|^2 = V_W \bigl(S_u(f) S_v(f) + |S_{uv^*}(2f)|^2\bigr)$. Dropping the second (improper) Isserlis term understates standard errors by up to $63\%$ whenever $2f$ lands on a conjugate cycle frequency, as happens on BPSK. Calling `scf_slice(..., err=True)` includes that improper pairing directly. For non-Gaussian fourth cumulants, `err="jackknife"` computes a model free block jackknife.

### 3.3 Blind detection and the scope of the null

Blind search (`search`) divides every SSCA cell's squared magnitude by its exact null variance under stationary Gaussian noise with the measured PSD:

$$
V_{H_0}(f_k, \alpha) = \frac{\sum_n g_n^2}{w_c^2} \int |W(\nu - f_k)|^2\, S^0(\nu)\, S^0(\nu - \alpha)\, d\nu \;+\; V_{\text{self}}(f_k, \alpha).
$$

Here $V_{\text{self}}$ covers both conjugate pairs where $f_1 = f_2$ and the improper non-conjugate pairing along $2f \equiv 0 \pmod 1$ on real or improper signals. Under the null, $T = |\hat{S}|^2 / V_{H_0}$ follows $\mathrm{Exp}(1)$, giving a Bonferroni threshold $\gamma = \ln(n_{\text{tests}} / p_{\text{fa}})$.

Two additional steps protect against impulsive data and transient bursts:

1. **Empirical excess inflation:** Impulsive stationary noise carries a positive fourth cumulant that inflates $T$ above $\mathrm{Exp}(1)$. Along each strip, cells outside detected guards are grouped into $\alpha$ blocks; whenever a block's median exceeds $(1 + 3\,\text{SE})\ln 2$, $T$ is divided by $\text{median}/\ln 2$.
2. **Eight segment consistency test:** Each peak above threshold is split into $B = 8$ contiguous time segments and tested for complex mean consistency via an approximate $F(2, 14)$ statistic maximized over $\pm 2/N$ frequency offsets (with multiplicity and Bonferroni correction). Stage 1 already bounds false alarms under stationary Gaussian noise; Stage 2 rejects isolated bursts that occur only in a short slice of the record.

Rejecting this null shows persistent cyclic correlation over the observed block. It does not prove strict asymptotic cyclostationarity under arbitrary non-Gaussian interference.

![Blind SSCA detection below 0 dB SNR and bearing jitter vs cumulative slip](figures/fig3_detection_and_bearing.png)

*Figure 3. (a) Detection probability $P_D$ of blind SSCA (`pfa = 1e-3`, 12 trials per SNR) on BPSK ($N = 32\text{k}$) and DSSS ($N = 64\text{k}$), reaching $P_D = 1.0$ by $-10\text{ dB}$ and $-11\text{ dB}$ SNR. Across $60$ bandlimited Gaussian noise records, the empirical false alarm rate at $p_{\text{fa}} = 10^{-3}$ is $0.000$. (b) Bearing fault coherence ($f_r = 0.22$, $\alpha = 0.008$, $1\%$ timing spread) from $66$ to $2{,}097$ impacts: independent jitter stays on the exact CS2 limit ($0.988$), while cumulative slip decays from $0.921$ to $0.357$.*

### 3.4 Blind parameter recovery and cyclic cumulants

Following Gardner and Spooner (1994), `cyclo_learn.blind` recovers symbol rate $1/T$ and carrier $f_0$ far finer than $1/N$. Rate selection uses harmonic comb voting (requiring at least $50\%$ harmonic support so isolated subharmonics do not hijack the fundamental), lag checks for repeating pulse trains and OFDM cyclic prefixes, and maximum likelihood tone refinement on $x^n$. `cyclic_cumulants` extracts temporal moments by closed form Dirichlet Gram projection across harmonic lattices, suppressing leakage from overlapping signals and small rate errors, then converts moments to cyclic cumulants through sixth order with batch standard errors across eight blocks.

---

## 4. Calibration Audit Across Ten Public Implementations

To verify our theory against external code and published measurements, we audited ten public implementations alongside our own library (`docs/errata.md`, live at `https://cycloviz.com/#errata`). `validation/fetch.py` downloads each external repository or archive on demand at a pinned commit or release and verifies every file by SHA-256 without redistributing third party code.

Each of the **64 entries** (34 external, 30 internal to CycloViz) carries one of four verification statuses:

- **Measured and held by `pytest validation`** (51 entries): executed directly against exact sampled theory, with single line patch confirmation coded in the harness for `MM-5`, `FC-1`, `AN-1`, `DC-1`, and `DC-2`.
- **Inferred from output** (3 entries: `MW-1`, `SP-1`, `SP-2`): upstream source is unpublished or proprietary; the mechanism is checked quantitatively against published `.mat` files or upstream thesis listings.
- **Source only** (8 entries): verified by reading pinned source lines without executing them.
- **Open** (2 entries: `MW-2`, `CY-30`): pending inspection of licensed source or online verification of a captured signal.

### 4.1 Independent anchor: Antoni's `CPS_W`

Before relying on our own analytical formulas, we checked against Jérôme Antoni's `CPS_W` and `SCoh_W` (MathWorks File Exchange 48909, v3, BSD) running in GNU Octave. `CPS_W` shows **zero discrepancies**: it agrees with `cyclo_learn.scf_slice` within hundredths of a decibel in $|S^\alpha(f)|$, thousandths in $|C^\alpha(f)|$, and within $0.03$ on the Welch variance reduction factor (`test_antoni::test_welch_agrees`, `test_antoni::test_error_bars`).

### 4.2 Summary of findings

Table 2 summarizes the primary discrete calibration mechanisms observed across the audited implementations. Full line citations, verified properties credited to each author, and every internal entry (`CY-01` to `CY-30`) appear in [`docs/errata.md`](../docs/errata.md).

| Source (pinned) | IDs | Discrete mechanism | Quantitative effect | Status |
|---|---|---|---|---|
| **Antoni `CPS_W`** (FEX 48909) | None | Independent reference Welch cyclic periodogram | Agrees with `scf_slice` to $<0.05\text{ dB}$; no discrepancies | Measured & held |
| **Da Costa (1996)** `AUTOSSCA` & **MathWorks** `commP25ssca` | `DC-1`, `DC-2`, `MW-1`, `MW-2` | Channelizer decimation $L = N'/4$ held for $L$ samples folds spectral images onto $\alpha + k/L$ (previously diagnosed in `commP25ssca.m` by Zack Pyatt on Spooner's 2019 post, citing April §3.1 and the $L=1$ fix; traced here to Da Costa p. 100–101). Aligning $x^*(n)$ at the frame start (`DC-2`) places $\tau = 0$ on Hamming's $0.08$ taper edge and amplifies `DC-1` | False white noise lines at $\pm 1/4$ ($+9.9\text{ dB}$) and $1/2$ ($+8.6\text{ dB}$); `DC-2` costs $5.9$ to $10.9\text{ dB}$ PSD margin and raises the $\pm 1/4$ image relative to PSD by $5.02\text{ dB}$ ($-9.20$ centered vs. $-4.18\text{ dB}$ frame start at $N'=16, L=4$) | `DC-1/2` measured; `MW-1` inferred; `MW-2` open |
| **Antoni `Fast_SC`** (FEX 60561) | `AN-1` to `AN-3` | For $\alpha_{\max} > F_s/4$, hop drops to $R=1$ ($F_a = F_s$) and calibration adds the $F_a$ shifted main lobe twice (`AN-1`). Untapered unpadded frame FFT spaces $\alpha$ by $1/(KR)$ (`AN-3`). Asymmetric lower frequency indexing $f_{\text{low}} = f_{\text{sym}} - \alpha/2 \ge 0$ restricts output to $f_{\text{sym}} \ge \alpha/2$; L319 divides by $F_s$ (per Hz density) | $-2.92\text{ dB}$ whenever $\alpha_{\max} > F_s/4$ (above typical bearing bands); $-1.21\text{ dB}$ predicted scalloping at $0.4$ bin offset ($-1.58\text{ dB}$ over 4 seeds after a bin hop on seed 3); omits $|f_{\text{sym}}| < \alpha/2$ carrier peaks; $1000\times$ unit scale at $F_s = 1\text{ kHz}$ | Measured & held |
| **Buzzoni `CMSfun`** (FEX 71457) | `BU-1`, `BU-2` | Time vector spaces $K$ frames by $L/K$ rather than hop $R$; coherence omits $R_w(\alpha)$ equalization | $\alpha$ axis scaled by $0.99659$; coherence reads $0.81$ vs. $0.94$ theory at $0.6$ bin offset | Measured & held |
| **Markowski `libcsp`** (`7bc924c`) | `MM-1` to `MM-9` | FAM shifts $\alpha$ one bin high (`q += 1`), scales by $1.5 N'$, and keeps $\pm 1/N'$ strips; fixed coherence threshold `0.1`; integer bin FSM shifts; `mksig` integer `sps` truncation | $+16.8\text{ dB}$ on white noise at $N'=32$; 20 false alarms on noise at $N=2^{14}$; $-1.2\text{ dB}$ FSM between bins | Measured & held |
| **PySDR Ch. 22** (`63dbadb`) | `PY-1` to `PY-4` | Truncated integer bin FSM shift (leaves $(\alpha N)\bmod 2 \in [0,2)$ bin miss at any $N$, null at odd $\alpha N$); coherence divides before smoothing without $|\cdot|^2$ (scales linearly with amplitude; L597 writes $C_x^0$ for $S_x^0$); FAM truncates $P_e$ to a power of two and stores $|S|^2$ at L874 | $-7.2\text{ dB}$ at $\alpha = 0.1, N = 2^{16}$; coherence $10^3$ to $10^4$ on unit noise; squared FAM magnitudes | Measured & held |
| **Leong `phwl`** (`3c8c17a`) & **Hirono** (`0775d79`) | `LE-1`, `FC-1` | `phwl` truncates default (`N=None`) FAM frames to a power of two; `fchirono` uses inclusive endpoints in `np.linspace`, stretching blocks by $N_{\text{dft}}/(N_{\text{dft}}-1)$ | `phwl` discards up to half the record by default; `fchirono` attenuates by $|\mathrm{sinc}(\alpha)|$: $-0.07\text{ dB}$ at $0.1$, $-0.46\text{ dB}$ at $0.25$, $-1.21\text{ dB}$ at $0.4$ | Measured & held |
| **Spooner Verification Guide** | `SP-1`, `SP-2` | Reference curves follow the continuous PAM modeling convention (`SP-1`, not a code defect); published FSM levels attenuate with $|\alpha|$ matching truncated $\lfloor 2N\alpha \rfloor$ whole bin shifting (`SP-2`) | Published FSM tracks sampled theory $3$ to $7\times$ closer than CT curves ($0.06$ to $0.10\text{ dB}$ vs. $0.30$ to $0.59\text{ dB}$); $-0.63\text{ dB}$ at $\alpha = 0.3$ (simulated truncated whole bin FSM matches all 6 slices within $0.035\text{ dB}$) | Inferred from output |
| **CycloViz (internal)** | `CY-01` to `CY-30` | 30 internal defects found and fixed during development (unpadded SSCA, missing CMS equalization, power of two FAM and SSCA truncation, narrow span $\alpha=0$ guide bias, real signal non-conjugate null variance, odd $N_w$ conjugate Fast-SC indexing, overlapping HOS aliasing, and others) | 29 resolved and held by regression tests (`pytest`); 1 open (`CY-30`: online verification on GSM capture) | 29 held, 1 open |

Listing our own 30 defects alongside external ones reflects how calibration happens in practice. Several of our biggest improvements, including CMS $R_w(\alpha)$ equalization (`CY-06`), improper Welch error bars (`CY-17`), and full record smooth lengths (`CY-15`), came directly from comparing against Buzzoni, Antoni, and Markowski.

---

## 5. Architecture and Performance

### 5.1 Three citable packages

| Package | Install or build | Role | Runtime dependencies |
|---|---|---|---|
| **`cyclo_learn`** | `pip install ./packages/cyclo_learn` | Signal composition, exact sampled theory, estimators, blind detection, HOS, `Experiment` class | Python $\ge 3.11$, PyTorch $\ge 2.10$, NumPy |
| **`cyclo_viz` (Python)** | `pip install ./packages/cyclo_viz` | FastAPI and WebSocket server, binary wire format, WebGL2 and Canvas2D frontend with six linked panels, SigMF export | `cyclo-learn`, FastAPI, Uvicorn |
| **`cyclo-viz` (Rust)** | `cargo add cyclo-viz` / `crates/cyclo_viz_py` | Safe (`#![forbid(unsafe_code)]`) multithreaded estimators (`rustfft`, `rayon`) and optional PyO3 `abi3-py311` bridge (`cyclo_viz._native`) | None |

A thin `cyclo/` shim forwards imports straight to `cyclo_learn` so older scripts keep working while separating the research library from the web application.

### 5.2 Interactive instrument and fallback design

`cyclo_viz` serves plain ES modules with no build step over a binary WebSocket protocol (a 4 byte header length, JSON metadata, and aligned raw float32 arrays read directly as typed views). Interactive requests drop stale work while sliders move, issuing fast $N/4$ drafts during drags and running higher-order cumulants asynchronously off the interactive thread.

Two practical constraints guided the public deployment at `https://cycloviz.com`:

- **Canvas2D fallback without WebGL2:** Navigation, Cyclo Overview, Errata, and Data load independently of WebGL2 and the WebSocket. When a browser lacks WebGL2 (or when opened with `?renderer=2d`), both the bifrequency plane and the scrolling channelizer switch cleanly to Canvas2D renderers with 2D map picking, colormaps, and the estimate/theory wipe intact.
- **Reproducible export without file uploads:** Public uploads are disabled by default (`CYCLO_ALLOW_UPLOADS=0`). Any synthetic scene exports deterministically from $n_0 = 0$ as a SigMF v1.2 archive (`.sigmf-data`, `.sigmf-meta` with SHA-512, `scene.json`, a standalone `reproduce.py`, and `CITATION.txt`), `.tim` (CSP Blog format), `.npy`, or `.cf32`.

### 5.3 Python and Rust parity and CPU throughput

When `cyclo_viz._native` is present on CPU (`CYCLO_BACKEND=auto`, built automatically in our production `Dockerfile`), `cyclo_viz.backend` dispatches plane estimation, blind SSCA search, TSM slices, PSD, spectrogram, CAF, and subband probes to Rust with the Python GIL released across Rayon worker threads.

Parity tests (`tests/test_rust_parity.py`) verify numerical agreement across every estimator. On $N = 65{,}536$ BPSK (`nchan = 64`), Rust and PyTorch FAM planes match to $7.72 \times 10^{-8}$ coherence RMS with identical $H_0$ guides ($0.1340$), and TSM slices agree within $2 \times 10^{-4}$ relative error in $|S|$.

![CPU runtime benchmark comparing PyTorch CPU and Rust Rayon](figures/fig4_rust_vs_pytorch_perf.png)

*Figure 4. CPU runtime on an Apple Silicon host (12 cores, PyTorch 2.14.1 vs. Rust `cyclo-viz` 0.2.0 with Rayon, best of 3 to 5 warm runs). Rust beats PyTorch CPU on every operation and record length, reaching $3.8\times$ on FAM, $4.5\times$ on blind SSCA search, and $8.6$ to $9.4\times$ on Fast-SC.*

| Operation ($N' = 64$, slice $256$) | $N = 32{,}768$ (PyTorch / Rust) | $N = 65{,}536$ (PyTorch / Rust) | $N = 131{,}072$ (PyTorch / Rust) | Speedup ($64\text{k}$) |
|---|---:|---:|---:|---:|
| FAM image ($256 \times 64$, `pad=2`) | $68.8\text{ ms}$ / **$19.0\text{ ms}$** | $146.1\text{ ms}$ / **$38.1\text{ ms}$** | $321.3\text{ ms}$ / **$81.1\text{ ms}$** | **$3.8\times$** |
| Fast-SC image ($256 \times 64$, `pad=2`) | $107.7\text{ ms}$ / **$13.3\text{ ms}$** | $235.8\text{ ms}$ / **$27.3\text{ ms}$** | $494.8\text{ ms}$ / **$52.5\text{ ms}$** | **$8.6\times$** |
| Blind SSCA search (`pfa=1e-3`) | $98.2\text{ ms}$ / **$22.2\text{ ms}$** | $205.3\text{ ms}$ / **$45.5\text{ ms}$** | $401.2\text{ ms}$ / **$92.4\text{ ms}$** | **$4.5\times$** |
| TSM $\alpha$ slice (`err=True`) | $2.32\text{ ms}$ / **$1.71\text{ ms}$** | $3.51\text{ ms}$ / **$2.46\text{ ms}$** | $4.72\text{ ms}$ / **$4.12\text{ ms}$** | **$1.4\times$** |
| Cyclic autocorrelation ($9 \times 33$) | $2.99\text{ ms}$ / **$1.56\text{ ms}$** | $6.12\text{ ms}$ / **$3.12\text{ ms}$** | $14.03\text{ ms}$ / **$5.80\text{ ms}$** | **$2.0\times$** |

Because Rust releases the GIL and keeps strip scatter loops and column medians contiguous in L1 cache, a full CPU snapshot (two planes, two blind searches, spectra, moments, and initial slice) drops from roughly half a second to under $120\text{ ms}$ at $N = 32{,}768$, while live streaming ticks (`pad = 1`) run at $10$ to $15\text{ ms}$ per frame.

---

## 6. Reproducibility and Citation

Every number, figure, and errata entry in this paper can be reproduced from the public MIT repository at `https://github.com/enzokro/cyclo-viz`:

```bash
# 1. Python and Rust test suites (including Python/Rust parity)
pytest -q
cargo test -p cyclo-viz --release

# 2. Regenerate all four figures and paper/results.json
python paper/generate_figures.py

# 3. External validation against pinned datasets and codebases
pytest validation -q
```

Two executed Jupyter notebooks accompany the suite: a short API tour at `notebooks/cycloviz_tour.ipynb` and a progressive tutorial from first principles to full channel composition at `notebooks/cyclostationarity_tutorial.ipynb`. If you use `cyclo_learn`, `cyclo_viz`, or the Rust `cyclo-viz` crate, please cite `CITATION.cff`:

```bibtex
@software{kroenke2026cycloviz,
  author  = {Chris Kroenke},
  title   = {Calibrating Cyclostationary Signal Analysis: Exact Sampled Theory, Errata, and the {CycloViz} Suite},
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
- Randall, R. B., & Antoni, J. (2011). Rolling element bearing diagnostics: A tutorial. *Mechanical Systems and Signal Processing*, 25(2), 485–520.
- Roberts, R. S., Brown, W. A., & Loomis, H. H. (1991). Computationally efficient algorithms for cyclic spectral analysis. *IEEE Signal Processing Magazine*, 8(2), 38–49.
- Spooner, C. M., & Gardner, W. A. (1994). The cumulant theory of cyclostationary time-series, Part II: Development and applications. *IEEE Transactions on Signal Processing*, 42(12), 3409–3429.
- Spooner, C. M. (2016–2026). *The Cyclostationary Signal Processing (CSP) Blog*, including *MATLAB's SSCA: `commP25ssca.m`* (2019, with comment by Zack Pyatt). `https://cyclostationary.blog/`
