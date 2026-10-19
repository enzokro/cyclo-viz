# The landscape: what exists, what we take from it, where we stand

A tracked registry of the public cyclostationary signal processing (CSP) implementations, data
and theory this toolbox stands on or is measured against. Each entry says what it is, how we know
(compared on data, read the source, or only read the documentation), what we take, and what it
shows us we lack. Last swept: 2026-10.

Two rules. **Nobody is the answer key**, Spooner included: where we disagree with a published
result, the disagreement is settled on first principles and recorded here, in both directions.
**Nothing is redistributed**: external data are fetched on demand by `validation/` and never
committed.

## External validation: the numbers

`python -m validation.spooner` reproduces every number in this section (it downloads into
`~/.cache/cyclo`, or `$CYCLO_CACHE`; reading `.mat` needs the `validation` extra).

### Spooner's second-order verification guide (rect BPSK, T₀ = 10, f_c = 0.05)

The CSP Blog's [estimator verification guide](https://cyclostationary.blog/2016/02/24/second-order-estimator-verification-guide/)
publishes a `.mat` with his theoretical SCF and his frequency-smoothing (FSM) estimates for six
features and the PSD of rectangular-pulse BPSK, N = 65536, smoothing width 0.02 (confirmed by
fitting the width on the α = 0 PSD, where theory is unambiguous). Inside the fundamental domain
(|f| + |α|/2 ≤ ½ − 0.05), comparing smoothed theories with *his* estimates:

| theory | shape error, median | shape error, p95 |
|---|---|---|
| Spooner's published theory | 0.30 – 0.59 dB | 1.65 – 2.43 dB |
| ours, continuous-time (`alias=0`) | 0.30 – 0.59 dB | 1.63 – 2.43 dB |
| ours, sampled (default) | **0.06 – 0.10 dB** | **0.18 – 1.23 dB** |

His theory is Gardner's continuous-time formula. On the conjugate features it equals our
`alias=0` evaluation up to one constant scale, −0.078 dB (1.8%), to within 0.001 dB; on the
non-conjugate ones they differ by about 0.09 dB in level and only near the spectral nulls in
shape. The measured estimates track the *sampled* signal's theory 3–7× more closely: the
10-sample rectangle, sampled, has its spectrum folded at ±½, and the rect's slow 1/f² tails make
the fold visible.

**Open question (his side or ours).** Against the sampled theory, his FSM's level offset grows with
|α|, at conjugate and non-conjugate features alike:

| α | 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| non-conjugate (PSD, 1/T, 2/T, 3/T) | −0.02 dB | +0.04 dB | +0.26 dB | +0.62 dB |
| conjugate (2f_c − 1/T, 2f_c, 2f_c + 1/T) | −0.04 dB | +0.04 dB | +0.25 dB | — |

Roughly ∝ α², as from a frequency-smoothing or interpolation response that depends on α. Our
FSM, with his settings on our rendering of his signal, shows +0.005 to +0.015 dB (± 0.05 over
seeds) at every α. His estimator's source is not public, so this stays open.

At a domain margin of 0.01 instead of 0.05, the p95 errors grow from cells his estimator does not
wrap at the domain edges (ours wraps, `S^{α+1}(f) = S^α(f + ½)`).

### Spooner's gallery of signals (36 textbook, 7 captured)

The [gallery of spectral correlation](https://cyclostationary.blog/2016/01/28/a-gallery-of-spectral-correlation/)
publishes its signals as `.tim` files (now read by `cyclo.read_tim`). Textbook signals are stated
as f_c = 0.05 and 1/T₀ = 0.1. Blind analysis (`cyclo.blind`) of all of them:

- **Right:** carrier and rate for BPSK, QPSK, 8PSK, 16QAM (rect and SRRC), DQPSK, OOK, MSK,
  GMSK, Manchester, DSSS, FSK, phase-coded radar; noise and tone have no rate; SSB, FM and CPM have
  no carrier line (and none is invented).
- **Was wrong, fixed:** rect SQPSK's carrier (0.3 instead of 0.05). Three causes, found in turn:
  the symmetry centre on the circle is known only up to its antipode; a lone line scored as
  self-symmetric; and the bandpass created weak x² lines (Σₖg²(t − kT) is no longer constant once
  the pulse is filtered) on a lattice symmetric about every multiple of 1/(2T), while x⁴ is a pure
  tone. The carrier now comes from the most significant line over orders, not the lowest order.
  Also 8PSK (0.0438): its x⁸ line at exactly ½ was invisible to a peak search that did not wrap.
  Also the phase-coded radar (1/(4·PRI) off): its x² lines are a comb, and a cap on the number of
  lines cut it to an even count, which is exactly symmetric about a half-spacing point. Every line
  over threshold now counts, and a predicted mirror needs only the single-bin test ln(1/p_fa),
  not the whole-spectrum ln(M/p_fa).
- **Gaps it exposed, now closed:**
  - OFDM (T_u = 1024, CP 128): the cyclic-prefix feature is weak per cell and spread over the
    band, and the SSCA search misses it. `detect.lag_search` finds the lag where R⁰(τ) stands out
    of its null (τ = 1024) and the lines of its lag product: 1/1152, to 0.02/N.
  - SRRC SQPSK has no non-conjugate features, so no rate. The rate is the spacing of its
    conjugate pair 2f₀ ± R/2: 0.2, to 0.3 ppm.

### Spooner's gallery of cyclic cumulants

The [gallery of cyclic cumulants](https://cyclostationary.blog/2023/08/14/a-gallery-of-cyclic-cumulants/)
gives rect BPSK with rate 1/8, where our theory agrees on |C⁰(4,2)| = 2. His estimates use
non-zero lag vectors τ; ours are zero-lag only. That is a gap.

### Spooner's captured signals, against the standards

The gallery's seven captures (ATSC, CDMA, EV-DO, GSM, LTE 5/10 MHz, WCDMA) have no stated
parameters, but their standards publish the rates, a ground truth independent of the blog:

| capture | standard | blind | |
|---|---|---|---|
| IS-95 CDMA, fs 3.125 MHz | chip rate 1228.800 kHz | 1228.801 kHz | 1 ppm |
| GSM, fs 1.5625 MHz | 13 MHz/48 = 270.833 kHz | 270.834 kHz | 1 ppm |
| WCDMA, fs 6.25 MHz | chip rate 3840 kHz | 3840.004 kHz, read through the band (α = 0.614 > ½) | 1 ppm |
| ATSC 8-VSB, fs 6.25 MHz | 10762.238 kHz | 10762.218 kHz, from the conjugate spacing (R/fs = 1.72) | 2 ppm |
| LTE 5 / 10 MHz | 0.5 ms slots | lag-domain lines at k·2 kHz | < 0.1 bin |
| EV-DO, fs 12.5 MHz | chip rate 1228.800 kHz | 1230.001 kHz | **977 ppm** |

**A finding in the data.** The EV-DO capture's chip rate is 1230.000 kHz = 1228.8 × 1025/1024
to 1 ppm, which Spooner's post also reports ("several harmonics of 1.230 MHz"). Two independent
estimators agree, so the recording is the likely cause: its true sample rate is probably
12.5 MHz × 1024/1025, or a resampling ratio is off by one.

**An observation.** In the LTE captures, the lines of the lag product at the 10 ms frame lag sit
a few hertz off the k·2 kHz grid, by different amounts in different stretches of the record
(−8 Hz in the first 42 ms of the 5 MHz capture, −2.5 Hz in its second half): the carrier
wanders by that much between frames. Short-lag lines are unaffected.

## Registry

Legend for *how we know*: **compared** = run against our results on data; **source** = read the
code; **docs** = read only the documentation or paper.

### Implementations

| what | language, licence | scope | how we know | what we take / where we stand |
|---|---|---|---|---|
| [CSP Blog](https://cyclostationary.blog) (C. M. Spooner) | MATLAB snippets, data | theory, FSM/TSM/SSCA, cyclic cumulants, blind CSP, datasets | **compared** | The verification data and galleries above. His posts on estimator pitfalls are a checklist we test against. His code is mostly unpublished. |
| [MATLAB `commP25ssca.m`](https://cyclostationary.blog/2019/01/14/matlabs-ssca-commp25ssca-m/) | MATLAB (Comms Toolbox) | SSCA | docs (Spooner's analysis) | He reports false cycle frequencies at 0.25, 0.5, 0.75 on white noise. Our `search` is Exp(1)-calibrated on noise, including at those α (tests/test_detect.py). |
| [Antoni, Fast_SC](https://www.mathworks.com/matlabcentral/fileexchange/60561-fast_sc-x-nw-alpha_max-fs-opt) | MATLAB, File Exchange | Fast spectral correlation, coherence | docs | Our `fast_sc` follows the paper (Antoni, Xin & Hamzaoui 2017), with each strip equalised by its window's response R_w(δ). Not yet compared on shared data. |
| [Antoni, cyclic modulation spectrum](https://www.mathworks.com/matlabcentral/fileexchange/71457-cyclic-modulation-spectrum) | MATLAB, File Exchange | CMS, coherence | docs | Our `cms`. Not yet compared on shared data. |
| [Antoni, cyclic spectral analysis](https://www.mathworks.com/matlabcentral/fileexchange/48909-cyclic-spectral-analysis/) | MATLAB, File Exchange | Welch-type cyclic spectrum and coherence (CPS_W, SCoh_W) | docs | Equivalent to our TSM slice; a candidate cross-check for vibration signals. |
| [Markowski, `libcsp.py`](https://udel.edu/~mm/csp/) | Python/NumPy | SSCA, FAM, TSM, FSM, coherence; `mksig.py` signals | source | "Best effort … not an answer key", in its own words. No theory, no calibration. A useful second opinion on FAM/SSCA conventions. |
| [PySDR ch. 22](https://pysdr.org/content/cyclostationary.html) | Python/NumPy (tutorial) | CAF, FSM, TSM, FAM, coherence, conjugate SCF | source | Teaching code; no SSCA, no theory comparison, cumulants "coming soon". Its examples are good onboarding presets. |
| [fchirono/cyclostationarity_analysis](https://github.com/fchirono/cyclostationarity_analysis) ([docs](https://cyclostationarity-analysis.readthedocs.io/)) | Python | test signals plus analysis (acoustics) | docs | In development. Overlaps our vibration and impacts scenarios. |
| [phwl/cyclostationary](https://github.com/phwl/cyclostationary) | Python | FAM | docs | A small FAM; nothing to adopt. |
| [gr-CycloDSP](https://github.com/krono-i2/gr-CycloDSP) ([paper](https://arxiv.org/abs/2405.16911)) | C++/Python, GNU Radio | streaming cyclic cross-correlation (direct method) | docs | No FAM/SSCA; compares to GMSK theory visually. Streaming is a direction we do not cover. |
| [SSTGroup/Cyclostationary-Signal-Processing](https://github.com/SSTGroup/Cyclostationary-Signal-Processing) | MATLAB | detection papers' code | docs | Multi-antenna CS detectors; a source for detection baselines. |
| [Screeen/cMWF](https://github.com/Screeen/cMWF), [Screeen/cmpdr](https://github.com/Screeen/cmpdr) | Python | cyclic multichannel Wiener filter, MPDR beamforming for almost-cyclostationary processes | docs | FRESH-type filtering and beamforming. We have none yet. |
| [efsierraa/PyCycloVarREB](https://github.com/efsierraa/PyCycloVarREB) | Python | angular-domain cyclostationarity for bearing faults | docs | Order tracking / angular resampling: a gap for our bearing scenario under speed variation. |
| [jaafarkh/spectcorr](https://github.com/jaafarkh/spectcorr) | C/C++ | spectral correlation | docs | Minimal. |
| [genesys-neu/IARPA-IQ-CSP-Fusion](https://github.com/genesys-neu/IARPA-IQ-CSP-Fusion) | Python | CSP features fused with I/Q for learned classifiers | docs | Uses CSP features as ML inputs. Our features plus exact theory could provide labelled, explainable training data. |
| [R `pcts`](https://github.com/GeoBosh/pcts), Scats.jl (archived) | R, Julia | periodically correlated (PC-ARMA) time series; spectral correlation | docs | Statistical PC-ARMA theory: a different view of the same processes (periodic regression and models), which we do not cover. |
| [TorchSig](https://github.com/TorchDSP/torchsig) | Python/PyTorch | ML datasets and transforms for RF | docs | No CSP estimators. A natural consumer of our features. |

### Data

| what | how we know | use |
|---|---|---|
| [Verification guide `.mat`](https://cyclostationary.blog/2016/02/24/second-order-estimator-verification-guide/) | **compared** | `validation/spooner.py`, above. |
| [Gallery signals](https://cyclostationary.blog/2016/01/28/a-gallery-of-spectral-correlation/) (36 textbook + ATSC, CDMA, EVDO, GSM, LTE 5/10, WCDMA captures) | **compared** | Blind analysis, above. The captures are checked against their standards' published rates, a ground truth independent of the blog. |
| [CSPB.ML.2018 / 2022](https://ieee-dataport.org/documents/cspbml2018-and-cspbml2022) (DOI 10.21227/pcj5-zr38; about 50 GB, `.tim` with labels) | docs | Labelled modulation, rate and carrier at scale: the next blind-estimation benchmark (sampled subsets only, on this machine). |

### Theory and papers without public code

| what | use |
|---|---|
| Gardner (1986–1994), Gardner & Spooner (1994) | The SCF and cyclic-cumulant theory everything is built on. Our discrete formula at integer T is tested to 1e-11. |
| Napolitano, *Cyclostationary Processes and Time Series* (2019), with MATLAB/Octave code | Generalised almost-cyclostationary processes, sampling and aliasing of cycle frequencies; our alias sum follows its sampling results. |
| Roberts, Brown & Loomis (1991); Brown & Loomis (1993) | FAM and SSCA. |
| Antoni (2007, 2009); Antoni, Xin & Hamzaoui (2017) | CMS, coherence, Fast-SC; the vibration view. |
| Laurent (1986) | CPM as a sum of PAM trains, tested to 1e-15. |
| Gardner (1993) FRESH filtering; Adlard's thesis; [arXiv 1312.5257](https://arxiv.org/pdf/1312.5257), [arXiv 1403.1061](https://arxiv.org/pdf/1403.1061) | Optimal time-varying (FRESH) filtering. No open Python implementation found; a gap. |
| NPS theses (Carter 1992, da Costa) | The classical FAM/SSCA MATLAB code; historical reference for conventions. |
| GPGPU and AMD Versal FAM/SSCA papers | Performance targets. No public code. |
| [arXiv 0903.1183](https://arxiv.org/pdf/0903.1183), [arXiv 2003.08359](https://arxiv.org/pdf/2003.08359), [arXiv 1410.7967](https://arxiv.org/pdf/1410.7967) | Fast cycle-frequency detection; SCF images for deep learning; compressive higher-order statistics. |

## Where this leaves the toolbox

**What is unusual here, as far as this sweep found:** no other open tool pairs compositional
signal synthesis with the exact theory *of the sampled signal*, overlaid on every estimator, with
calibrated detection. The comparison with Spooner's own data is the evidence that the sampled
theory matters.

**From the data to the instrument:** any of the gallery's files (or a capture in `.npy` or raw
complex float32) opens in the visualizer, where each detection is named by what the blind
estimates find, and, when the file name states fs, read out in hertz: the WCDMA capture shows
its chip rate as 3.8400 MHz without being told it is WCDMA. Its "carrier", by contrast, rests on
a single x⁴ line at λ = 25 (the threshold is 21; 0.1% of the x⁴ power) far from 4× the band
centre: WCDMA's many code channels sum to nearly Gaussian, so the line is significant but not a
carrier. The panel shows each carrier's λ, so a reader can see when one rests on a whisker.

**Gaps closed in this sweep:** OFDM's cyclic prefix (lag-domain search), the rate from
conjugate features alone (SRRC SQPSK, 8-VSB), and rates read through the band rather than
mod 1 (WCDMA's chip rate above fs/2, bands centred on Nyquist).

**Gaps, ranked by value:**

1. Non-zero-lag cyclic cumulants (the cumulant gallery's τ vectors).
2. FRESH / cyclic Wiener filtering; cyclic beamforming.
3. Pulsed-radar recipes (LFM and phase-coded trains, as in the gallery), with their theory.
4. Angular-domain resampling for machines with varying speed.
5. Side-by-side comparison with Antoni's and Markowski's estimators on shared signals.
6. Larger-scale benchmarks: CSPB.ML subsets and the CWRU bearing data.
7. Theory cost in rare corners: phase noise on CPM with long pseudo-symbol memory (h = 3/8,
   71 correlated lags) takes ~20 s per plane, OFDM at an irrational symbol period ~9 s. Exact,
   and cached per scene (a new seed reuses it), but not interactive the first time. A periodic
   warp on OFDM makes 1312 Bessel-sideband atoms; that scene's theory exceeds the visualizer's
   25 s budget (`theory.budget`), so it shows estimates only and says why. In the property
   fuzzer's random scenes this is common: 7 of 30 need more than 10 s of theory and 5 more than
   120 s (periodic warps, phase noise on many atoms, several sources), and on those the fuzzer
   cannot check the theory at all. Speed is the frontier of the exact theory.
8. The lag search cannot see past a spectral line: a tone keeps R⁰(τ) from decaying, so no lag
   is past the main lobe (DVB-T's continual pilots would hide its prefix).
