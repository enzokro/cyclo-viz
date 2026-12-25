# Technical appendix: estimator errata and theoretical motivation

Practical cyclostationary spectral estimators depart from continuous-time formulas in systematic, quantifiable ways: discrete-time aliasing of spectral correlation and cyclic cumulants, finite-aperture window bias (R_w(δ) equalisation and frame-weighting consistency), cycle-frequency grid scalloping (Δα = 1/N versus zero-padded transforms), decimation aliasing in strip estimators (SSCA), and improper or non-Gaussian variance terms in Welch confidence intervals. Designing `cyclo` against exact sampled-signal theory requires auditing both published reference implementations and the toolbox itself against these effects.

Each external reference below is pinned to an exact revision (commit hash, MathWorks File Exchange release, or archival SHA-256 verified by `validation/fetch.py`). Every discrepancy is measured against exact discrete-time theory and linked to a regression test under `validation/` (`pytest validation`). Unless marked **source inspection**, each finding was confirmed by patching the cited line and re-evaluating. **Open** denotes an unverified question due to unavailable source or offline data. Verified properties of each reference are recorded alongside its errata.

All level discrepancies are reported as band medians of `estimate − theory` (dB) relative to the estimator's own PSD (`docs/landscape.md`), so negative values indicate attenuation below theory. Where an underlying validation helper reports loss (`theory − estimate`), values here are converted to the common `estimate − theory` sign. Line links resolve to the pinned revisions; unqualified line numbers refer to the file named in the section header. No upstream reports have been filed at this revision.

## Markowski, libcsp and the CSP Blog Companion

Pinned revision: [`libcsp.py`, `csp`, `mksig.py`, `blog` at `7bc924c`](https://github.com/ab3ap/libcsp/tree/7bc924c30bb5cd12272ed34fb45cc05babb15857). The companion archive [`cspCode.tar.bz2`](https://udel.edu/~mm/csp/) (14 Aug 2026) is byte-identical.

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| MM-1 | [libcsp.py L313–315](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L313-L315) `q += 1  # Compensate for asymmetry` | FAM cycle-frequency labels are shifted upward by one cell; retained bins already span −P/4 … P/4 − 1 | White-noise PSD appears on the α = +1/N line; on-grid features are displaced by +1/N | `test_field::test_calibration`, `test_placement` |
| MM-2 | [libcsp.py L302](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L302) `Sx *= 3/2*Np/np.sum(A**2)` | FAM amplitude is scaled by 1.5·N′; 1/Σa² alone normalises the window energy | +16.8 dB excess level on unit white noise at N′ = 32 | `test_field::test_calibration` |
| MM-3 | [libcsp.py L303–304](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L303-L304) `Sx = Sx[:, e:3*e]` | FAM retains ±1/N′ per strip rather than ±1/(2N′), allowing non-covering channel pairs to contribute | Combined with MM-4, off-grid maxima are displaced by +2/N | `test_field::test_placement` |
| MM-4 | [libcsp.py L266](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L266), [L315](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L315) | FAM α axis divides by the zero-padded length N + N′ − L rather than the observation length | Combined with MM-3, off-grid maxima are displaced by +2/N | `test_field::test_placement` |
| MM-5 | [libcsp.py L97–98](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L97-L98) `return [], []` | `binArrays` returns a 2-tuple of empty lists on empty input, whereas callers ([libcsp.py L144](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L144), [csp L111, L121](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/csp#L111)) expect a single list | `IndexError` on white noise at N = 2^16 and on 6 of 12 gallery signals; returning `[]` resolves the failure | `test_field::test_white_noise_reports`, `test_gallery` |
| MM-6 | [csp L208](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/csp#L208) `thresh = 0.1` | Fixed coherence detection threshold independent of record length N | 20 false detections on white noise at N = 2^14 (noise maxima reach 0.28); false alarms on 8PSK, 16QAM, and OOK with MM-5 patched | `test_field::test_white_noise_reports`, `test_gallery` |
| MM-7 | [libcsp.py L645–646](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L645-L646) (`shifts`) | FSM frequency shift rounds to integer FFT bins (floor and ceil of αN/2) | −1.2 dB attenuation at α = 0.1 (0.4-bin offset) | `test_field::test_single_alpha_estimators` |
| MM-8 | [mksig.py L237](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/mksig.py#L237) `sps = int(fs_Hz/baud)` | Samples-per-symbol truncates to an integer; non-divisor symbol rates are silently altered | Requested 0.3 produces 1/3; requested 0.07 produces 1/14 | `test_field::test_mksig_rates_are_whole_samples` |
| MM-9 | [blog L51, L172](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/blog#L51) `c['bps'] = 1/T0` | Lesson script sets unused key `'bps'` instead of `'baud'` ([mksig.py L210](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/mksig.py#L210)); all cases default to rate 0.1 | Setting T0 = 8 alters carrier frequency only; symbol rate remains 0.1 | `test_field::test_mksig_rates_are_whole_samples` |
| MM-10 | [mksig.py L41–43](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/mksig.py#L41-L43) | `bpskDual` documents the second signal as double symbol rate, whereas `T2_bit = factor*T1_bit` halves it | **source inspection** | — |
| MM-11 | [blog L260 vs L294](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/blog#L260) | PSD plot legend specifies `"TSM tapered"` while the call passes `taper=False` | **source inspection** | — |

**Note on published comparison figure.** Figure 3 of [Spooner's companion review](https://cyclostationary.blog/2026/08/13/csp-community-spotlight-gold-star/) overlays the script's FAM, SSCA, and TSM PSD curves in apparent agreement. That agreement masks MM-2 because `scfFilter(…, alpha0=0)` retains all 63 α cells within 1/(2N′²) of α = 0 and `prepPsd` averages them: a single +16.5 dB cell at α = 0 averaged with 62 noise cells produces an apparent 0 dB curve, while excluding α = 0 leaves −2.7 dB of estimation noise (`test_field::test_spooners_figure_of_the_companion`).

**Verified properties.**

- FSM, TSM, and SSCA are level-calibrated to 0.0 dB on unit white noise.
- SSCA with a rectangular time window achieves sharper main-lobe α resolution (−17 dB at adjacent cells versus −3.5 dB for Hamming) at the expected −13 dB sidelobe trade-off.
- With MM-5 patched, `csp` detects 1/T₀ across all 12 tested gallery signals and reports 20 true cycle frequencies with zero false alarms on the `mksig` dual-BPSK benchmark.
- `mksig` BPSK agrees with closed-form discrete-time TSM theory to within 0.02 dB; its SRRC pulse follows the standard analytical form (**source inspection**).
- The `mksig` dual-BPSK scene motivated removing the single-signal assumption in `cyclo.blind` (see Internal errata).

Verified by `test_field::test_calibration`, `test_gallery`, `test_aprils_two_bpsk`, and `test_spooners_figure_of_the_companion`.

## Leong, phwl/cyclostationary (FAM)

Pinned revision: [`analysis/src/cyclostationary.py` at `3c8c17a`](https://github.com/phwl/cyclostationary/blob/3c8c17abda0aa66b45a458cdc312fb8ca97b4475/analysis/src/cyclostationary.py), derived from `avian2` spectrum-sensing code (a port of Da Costa's AUTOFAM).

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| LE-1 | [L16–21](https://github.com/phwl/cyclostationary/blob/3c8c17abda0aa66b45a458cdc312fb8ca97b4475/analysis/src/cyclostationary.py#L16-L21) `Pe = int(np.floor(…log2…))` | Frame count is truncated down to a power of two | Discards half of a 2^16-sample input (processes 2^15 samples) | `test_field::test_power_of_two_frame_counts` |

**Verified properties.** Level-calibrated to 0.0 dB on white noise, places features on the exact α grid, and measures −0.65 dB off-grid (`test_field::test_calibration`, `test_placement`). Provenance is documented in the source header.

## PySDR, Chapter 22 (Cyclostationary Processing)

Pinned revision: [`content/cyclostationary.rst` at `63dbadb`](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1). Instructional code; omitted overall PSD normalisation is excluded from errata.

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| PY-1 | [L276](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1#L276) `shift = int(alphas[i] * N/2)` | FSM shifts by integer FFT bins via truncation (conjugate branch at L751 rounds) | −7.2 dB attenuation at α = 0.1, N = 2^16 (1.6-bin offset); −1.3 dB conjugate | `test_field::test_single_alpha_estimators` |
| PY-2 | [L605, L634](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1#L605) `SCF_slice / np.sqrt(np.roll(X, -shift) * np.roll(X, shift))` | Coherence divides by unsmoothed raw FFT amplitudes rather than smoothed PSD estimates | Unbounded coherence values of 10³–10⁴ on white noise | `test_field::test_coherence` |
| PY-3 | [L842](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1#L842) `Pe = int(np.floor(…))` | FAM frame count is truncated down to a power of two | Processes 2^13 of its 2^14-sample input | `test_field::test_power_of_two_frame_counts` |

**Verified properties.** FAM places cycle frequencies accurately and measures −0.14 dB off-grid at its default N; Da Costa (1996) is cited explicitly ([L910](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1#L910)).

## Casagrande Hirono, cyclostationarity_analysis

Pinned revision: [`cyclostationary_analysis.py` at `0775d79`](https://github.com/fchirono/cyclostationarity_analysis/blob/0775d79513f4ade45f1d3be737a6869c7ced5083/cyclostationary_analysis.py).

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| FC-1 | [L148](https://github.com/fchirono/cyclostationarity_analysis/blob/0775d79513f4ade45f1d3be737a6869c7ced5083/cyclostationary_analysis.py#L148) `np.linspace(n_start/fs, (n_start+Ndft)/fs, Ndft)` | Endpoint-inclusive time vector stretches each block by Ndft/(Ndft − 1) | −0.1 dB level bias, −0.03 coherence bias; 0.0 dB once `endpoint=False` is used | `test_field::test_single_alpha_estimators` |
| FC-2 | [L530, L684](https://github.com/fchirono/cyclostationarity_analysis/blob/0775d79513f4ade45f1d3be737a6869c7ced5083/cyclostationary_analysis.py#L530) `matplotlib.cm.get_cmap` | Top-level script executes on import and calls `matplotlib.cm.get_cmap`, removed in Matplotlib 3.9 | **source inspection** (confirmed import error on Matplotlib ≥ 3.9) | — |

**Verified properties.** Modulo FC-1, implements a level-calibrated (0.0 dB) time-smoothed cyclic periodogram and coherence estimator with acoustic/vibration test cases.

## Antoni, Fast_SC

Pinned revision: [MathWorks File Exchange 60561](https://www.mathworks.com/matlabcentral/fileexchange/60561-fast_sc-x-nw-alpha_max-fs-opt), v1 (2016, BSD), `Fast_SC.m`, archive SHA-256 `19a8f2d6…`. Evaluated in GNU Octave with MATLAB's `hanning` definition restored.

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| AN-1 | `Fast_SC.m` L371 `W = W1 + W2;` (hop R = 1 at L78–79 when α_max > Fs/4, yielding Fa = Fs at L352) | Equalisation adds the spectral image shifted by Fa; when Fa = Fs the periodic image coincides with the main lobe and is double-counted | −2.92 dB attenuation at all levels; patching to `W1 + W2*(Fa < Fs)` yields +0.09 dB (residual AN-2) | `test_antoni::test_calibration` |
| AN-2 | `Fast_SC.m` L364–369 | Scanning window mirrors w² about its first maximum, omitting one peak sample of Σw² for even-length windows | +0.09 dB systematic bias across hops (predicted +0.091 dB at Nw = 128; measured +0.088 dB) | `test_antoni::test_calibration` |
| AN-3 | `Fast_SC.m` L296 `alpha = (0:Nfft-1)/Nfft*Fa`, Nfft = NT (L281) | Unpadded, untapered frame FFT yields α spacing 1/(N − Nw + R) | Off-grid 2f₀ (0.4-cell offset) in the bundled example is attenuated by −1.58 dB (sinc(0.4) predicts −1.2 dB) | `test_antoni::test_fast_sc_planes` |

Scope note: `Fast_SC.m` retains non-negative frequencies only (L448), appropriate for real-valued vibration analysis though excluding negative-frequency support of carrier features at 2f_c + k/T.

**Verified properties.** On-grid coherence matches finite-resolution expectation (0.906 versus 0.905 analytical expectation for a 128-channel strip on real rectangular BPSK; `cyclo.fast_sc` yields 0.903). The off-grid reading (0.953 versus 0.964 pointwise theory) exceeds the Nw = 128 kernel expectation (0.896) through cancelling bias terms rather than higher effective resolution. `cyclo.fast_sc` implements the algorithm of Antoni, Xin & Hamzaoui (2017) (`test_antoni::test_fast_sc_planes`).

## Antoni, CPS_W and SCoh_W

Pinned revision: [MathWorks File Exchange 48909](https://www.mathworks.com/matlabcentral/fileexchange/48909-cyclic-spectral-analysis/), v3 (2014, BSD), archive SHA-256 `fdc17e77…`.

**No discrepancies identified.** Estimates agree with `cyclo.scf_slice` to within a few hundredths of a dB in spectral correlation and a few thousandths in coherence (`test_antoni::test_welch_agrees`). The Gaussian variance-reduction factor (`CPS_W.m` L82) matches `scf.welch_variance` within 0.03 on the 16-record comparison (`test_antoni::test_error_bars`). Over 192–256-record ensembles, the Gaussian formula is conservative on sub-Gaussian PSK (empirical/predicted spread 0.81–0.96) and omits the improper conjugate pairing at cells where `2f` is a conjugate cycle frequency (see Internal errata).

## Buzzoni, CMSfun (Cyclic Modulation Spectrum)

Pinned revision: [MathWorks File Exchange 71457](https://www.mathworks.com/matlabcentral/fileexchange/71457-cyclic-modulation-spectrum), v1.0.0 (2019, BSD), `CMSfun.m`, SHA-256 `48a0ed27…`. Evaluated in GNU Octave.

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| BU-1 | `CMSfun.m` L40–42 | Time vector spaces K frames by L/K instead of hop R, labelling bin k/(K·R) as k/L | Cycle-frequency scale factor 0.99659 at bundled demo parameters; 30 Hz harmonic placed one bin low | `test_antoni::test_buzzoni_cms` |
| BU-2 | `CMSfun.m` L70–71 `Cxx = Cxx ./ Cxx(1,:)` | Cyclic modulation coherence is not equalised by the window power response R_w(α) | 0.81 measured at 30 Hz (0.6-bin offset) versus 0.94 exact theory | `test_antoni::test_buzzoni_cms` |
| BU-3 | `CMSfun.m` L46 `ACF = 4`, L53 `1/Nwin`, L67 `fft` | Level uses a tone-amplitude factor over Nwin (not Σw²) and sums rather than averages frames; only coherence is calibrated | **source inspection** | — |
| BU-4 | `CMSfun.m` L39 vs L64 | Frequency vector `ff` is one bin shorter than the spectral row count | **source inspection** | — |

**Verified properties.** The cyclic modulation spectrum formulation and bearing-fault benchmark are sound; cross-checking against `CMSfun` surfaced the identical window-equalisation omission in `cyclo.cms` (see Internal errata).

## Da Costa (1996), AUTOSSCA and AUTOFAM

Pinned source: E. L. Da Costa, *Detection and Identification of Cyclostationary Signals*, MS thesis, Naval Postgraduate School, 1996 ([Internet Archive scan](https://archive.org/details/detectionndident109458241), public release; OCR SHA-256 `ea301d1d…`). Page numbers follow thesis pagination.

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| DC-1 | AUTOSSCA, p. 100 `L=Np/4;`, p. 101 (replication loop) | Decimating the channelizer by L and zero-order holding each demodulate for L samples generates spectral images at α + k/L | On white noise at Δf = 1/16: spurious lines at ±1/4 (+9.9 dB) and 1/2 (+8.6 dB) above floor; on BPSK (rate 1/9): spurious 1/4 + 1/9 at −0.5 dB vs. true 1/9 at −0.7 dB; eliminated at L = 1 | `test_dacosta::test_false_cycle_frequencies_come_from_decimation`, `test_images_follow_df`, `test_bpsk_false_lines_rival_the_true_one` |
| DC-2 | AUTOSSCA, p. 102 `xc=ones(Np,1)*x';` | Aligns x*(n) to the frame start rather than frame centre, placing τ = 0 on the Hamming taper edge (0.08) | PSD margin degrades by a(start)/a(centre): −10.9 dB at L = 1 and −5.9 dB at L = 4 (within 0.1 dB of prediction); broadband PSD median shape error rises from 0.18 dB to 1.56 dB at L = 1 | `test_dacosta::test_alignment_costs_the_window_value`, `test_both_fixed_is_ours` |
| DC-3 | AUTOSSCA, p. 102 `M=abs(XF2);` | Outputs unnormalised \|S\| with spectral frequency f quantised to 1/N′ | **source inspection** | — |
| DC-4 | AUTOSSCA, p. 102 `k=1+Np*(f+.5);` | Non-integer row subscript rejected by modern MATLAB and GNU Octave (rounded for execution) | **source inspection** | `test_dacosta::test_listing` |
| DC-5 | AUTOFAM, p. 97 `XW=diag(a)*X;` followed by `XW=X;` | Overwrites the windowed frame matrix with unwindowed `X`, leaving the FAM channelizer rectangular | **source inspection** (not executed) | — |

**Verified properties.** Core channelizer architecture, downconversion phase, strip FFT, and (f, α) mapping are correct. With DC-1 and DC-2 patched, AUTOSSCA agrees with `cyclo.ssca` within 0.1 dB (`test_dacosta::test_both_fixed_is_ours`). AUTOFAM sizes frames via `nextpow2` with zero-padding, avoiding the half-record truncation introduced in later ports (LE-1, PY-3).

## MathWorks, commP25ssca

Reference: Communications Toolbox, [P25 spectrum-sensing example](https://www.mathworks.com/help/comm/ug/p25-spectrum-sensing-with-synthesized-and-captured-data.html). Proprietary source; not executed directly.

| ID | Location | Finding | Evidence | Verification |
|---|---|---|---|---|
| MW-1 | — | Spurious cycle frequencies at 0.25, 0.5, 0.75 on white noise and 1/4 ∓ 1/9 on BPSK, shifting with Δf ([Spooner, 2019](https://cyclostationary.blog/2019/01/14/matlabs-ssca-commp25ssca-m/)) | Upstream source DC-1 reproduces every reported spurious frequency at identical parameters; independent confirmation that L = 1 eliminates them | `test_dacosta::*` (upstream source) |
| MW-2 | — | Whether `commP25ssca` inherits DC-2 frame-edge alignment | **open**: unverifiable without source access | — |

**Verified properties.** Documentation cites Da Costa (1996) explicitly, enabling root-cause traceability.

## Spooner, Cyclostationary Signal Processing Blog

Pinned artifacts: [Second-Order Estimator Verification Guide](https://cyclostationary.blog/2016/02/24/second-order-estimator-verification-guide/) `.zip` archive (`c8686df7…`, containing `theory_and_meas_functions_3.mat`) and [Gallery of Spectral Correlation](https://cyclostationary.blog/2016/01/28/a-gallery-of-spectral-correlation/) (`4cea806a…`).

| ID | Finding | Evidence | Verification |
|---|---|---|---|
| SP-1 | Analytical reference curves published in the verification guide evaluate the continuous-time PAM formula, whereas the companion FSM estimates of the sampled record track exact discrete-time (aliased) theory 3–7× more closely | Median shape error: 0.06–0.10 dB against sampled theory versus 0.30–0.59 dB against the published continuous-time curves | `test_spooner::test_estimates_track_the_sampled_theory`, `test_his_theory_is_the_continuous_formula` |
| SP-2 | Published FSM levels attenuate with \|α\| (−0.62 dB at α = 0.3, i.e. +0.62 dB loss in `theory − estimate`), whereas `cyclo.scf_fsm` at matched parameters stays flat within 0.05 dB. Cause: shifting a 2×-padded spectrum by integer bins incurs a fractional-bin miss of 0.1k/N at N = 2^16, α = 0.1k, attenuating by sinc(N·miss) | Published offsets (`estimate − theory`, relative to α = 0): −0.06, −0.28, −0.63 dB (NC), +0.02, −0.06, −0.27 dB (conj). Simulated whole-bin FSM: −0.07, −0.29, −0.66 dB (NC), 0.00, −0.07, −0.28 dB (conj) — matching all six within 0.035 dB | `test_spooner::test_his_fsm_level_depends_on_alpha`, `test_his_fsm_shifts_by_whole_bins` |

**Verified properties.**

- Published signal archives reproduce deterministically.
- Blind estimation matches all 34 specified synthetic gallery rate cases (29 finite symbol rates and 5 clockless signals; `gfsk` measures 0.2 versus stated 0.1 and `fm` has no stated message) and all 35 defined carrier cases (`chirp` carrier undefined).
- The 1025/1024 clock-rate offset in the EV-DO capture matches the value reported in the blog.
- Reported `commP25ssca` artefacts are fully reproduced via Da Costa's upstream AUTOSSCA listing.
- Estimator-pitfall articles define the core test cases exercised by `validation/`.

Verified by `test_spooner::test_gallery_rates`, `test_gallery_carriers`, and `test_evdo_capture_runs_fast_by_1025_over_1024`.

## Internal errata: CycloViz (cyclo)

Defects identified in `cyclo` and `cyclo_viz` through cross-implementation benchmarking, independent peer review, and internal audits. Every entry is resolved and covered by regression tests unless marked **open**.

| Origin | Finding | Resolution |
|---|---|---|
| Comparative benchmark (`libcsp` SSCA) | Unpadded SSCA exhibited off-grid scalloping (−0.6 dB level loss; coherence 0.76 versus 0.90 exact theory) | Added `ssca(pad=…)`; `search` samples α at 1/(2N) spacing (+1.5 dB detection statistic at half-cell offset) |
| Comparative benchmark (grid padding) | Chirp-train signal resolved to its 637th harmonic because identical pulses yield uniform harmonic strength | Implemented `blind.lag_period` and `blind.complete_comb` (rate accuracy 10⁻⁸; avoids misclassifying GSM TDMA framing) |
| Accelerator validation | `lag_search` failed on Apple Silicon MPS due to `float64` operations | Converted internal arithmetic to device-compatible precision |
| Validation harness audit | ±½-cell evaluation window biased Fast-SC by −0.3 dB; 5-cell single-seed band biased SSCA coherence by −5% | Corrected harness aggregation prior to baseline publication |
| Comparative benchmark (`CPS_W`) | Single-α slices lacked analytical confidence intervals | Implemented `scf_slice(…, err=True)` and `scf.welch_variance`, calibrated against ensemble variance |
| Comparative benchmark (`CMSfun`) | `cms` omitted window power-response equalisation R_w(α) (−13% bias at 0.6-bin offset) | Added `cms(equalise=True)`, agreeing with theory within 0.006 |
| Comparative benchmark (`mksig`) | Blind carrier estimator assumed a single source, identifying a mixing product (0.1140625) on dual-BPSK | Implemented multi-source `blind.carriers` and `estimates(…)["signals"]` |
| Comparative benchmark (CSP Gallery) | Failure modes on rectangular SQPSK carrier, 8PSK Nyquist line, phase-coded radar comb, OFDM/SRRC SQPSK rates, and WCDMA chip rate > fs/2 | Resolved across all cases (`tests/test_blind.py`) |
| Architecture audit | `_fam_blocks` materialised every block in a list before returning, defeating streaming memory bounds in `fam_image` | Refactored to a true generator; peak memory at N = 2^18, 256 channels reduced from 1.83 GB to 1.06 GB |
| Architecture audit | `cyclic_autocorrelation` and `cyclic_mean` failed on real `float32` (`.tim` real captures) and `complex128` inputs | Enforced `_util.as_signal` normalisation at entry (`tests/test_devices.py`) |
| Peer root-cause analysis (`Fast_SC`) | Coherence on steep spectra fell 5–9% below pointwise theory. Primary cause is finite-resolution kernel smoothing (`theory.expected_coherence`, within 0.002 on-grid / 0.015 off-grid); two implementation mismatches contributed: unweighted PSD denominators against weighted numerators, and linear chord PSD interpolation | Aligned denominator frame weighting and switched to cubic interpolation (`scf._psd_at`); validation evaluates both pointwise and kernel-smoothed theory (`test_antoni::test_fast_sc_planes`, `test_field::test_coherence`) |
| Peer root-cause analysis (dual-BPSK benchmark) | Conjugate search omitted 2f₂ − 1/T₂ due to an arbitrary 24-peak truncation cap (66 true peaks exceeded threshold) | Removed peak cap and enforced Bonferroni confirmation over all confirmed detections (`test_detect::test_every_feature_over_the_threshold_is_reported`) |
| Peer root-cause analysis (dual-BPSK benchmark) | Secondary weak signals or higher-order-only features were omitted because isolated off-lattice lines (pilots, frames, codes) are insufficient proof of a signal | Added `blind.candidates` for hypothesis reporting with harmonic/lattice evidence separate from confirmed `signals`, requiring ≥2 odd lattice hits (`test_blind::test_candidates_beyond_what_is_proven`; GSM capture re-verification open below) |
| Peer root-cause analysis (CSP Gallery) | `Detection.f` took argmax along α alone; at high \|α\| the non-aliased arc spans only 1 − \|α\| of f (sinc² tail, 1–2% of peak) | Evaluate across α and its discrete aliases α ± 1 using S^(α±1)(g) = S^α(g ± ½): median 0.99 of true peak, worst 0.92 (`test_detect::test_detection_f_is_where_the_feature_is_strongest`) |
| Peer root-cause analysis (FAM off-grid level) | `fam` and `ssca` truncated record length to a power of two (identical to LE-1, PY-3), discarding half of a 2^16-sample input | Enabled full-record smoothing (`scf.smooth_len`) and default 2× α padding (`pad=2`): off-grid FAM improved from −0.25 to −0.01 dB, SSCA from −0.61 to −0.10 dB |
| Peer root-cause analysis (lag search) | First-order spectral lines prevented R⁰(τ) decay, masking lag peaks in pilot-bearing OFDM | Subtract first-order sine waves prior to lag search (`test_detect::test_lag_search_sees_past_a_spectral_line`); evaluate blind rate on the unfiltered lag domain |
| Peer root-cause analysis (Welch error bars) | Earlier 16–24-record variance check overstated fourth-order impact with wrong sign; over 256 records the Gaussian factor is conservative on PSK (0.81 at 1/T, 0.91 at α = 0.2; negative fourth cumulant κ = −2) and understates variance by 63% where 2f is a conjugate cycle frequency | Added Isserlis improper conjugate pairing (0.90 calibration at conjugate cells) and model-free `err="jackknife"` (1.00 / 1.05 over 256 records) (`test_theory::test_slice_error_bars_are_calibrated`) |
| Regression after uncapping search | Reporting all peaks exposed a GSM TDMA subharmonic at symbol rate / 12, misidentified as fundamental | Required ≥50% comb harmonic support for fundamental rate selection (restores GSM 270.833 kHz) |
| API consistency audit | Estimators differed in argument order/names (`nfft`, `nchan`), return types, axis dtypes/devices, and input coercion; `cyclo_viz` imported private internals | Unified under `cyclo.registry` with boundary input coercion, typed `Slice` / `Spectrum` / `SearchResult` returns, `float64` axes, collision checks, and CI linting |
| Internal audit | `theory.cyclic_cumulant` ignored phase noise (`a.pn`) for `n ≠ 2m` and post-filtered models; `_accumulate` and `_pn_lines` summed aliases when `alias=0` | Returns `0j` for `n ≠ 2m` and `None` when post-filtered or non-zero-lag under phase noise; `alias=0` enforced (`tests/test_phase_noise.py`) |
| Internal audit | `fast_sc_image` and `fast_sc_guide` omitted the `conj=True` self-pair (`f = 0`, variance `2μ`), causing H₀ threshold exceedances on conjugate bandlimited noise at p_fa = 10⁻³ | Counted conjugate self-pairs with `2μ` variance (`test_fastsc::test_fast_sc_guide_is_calibrated`) |
| Internal audit | `cyclic_cumulants` defaulted `zero_mean=True`, omitting odd-order partitions on non-zero-mean signals such as OOK (>100% error); `theory.expected(…, alpha=0)` applied the Welch kernel to `kernel="ssca"` and cast complex `R_w(δ)` to `float` | Default `zero_mean=None` subtracts detected first-order lines via `find_lines`; `expected` applies the SSCA kernel and retains complex `R_w(δ)` (`tests/test_theory.py`) |
| Internal audit | Live FAM truncated frames to a power of two on all devices; stale HOS results persisted across scene changes; `/static/*` lacked cache headers; frontend `frame(now, dt)` read timestamp `now` as `dt` | Live FAM uses `scf.smooth_len` on CPU/CUDA (retaining power-of-two `Pf` + `pad=1` on MPS to avoid Metal shader stalls); streaming `CAFStream` and `ProbeStream` consolidated in `cyclo`; HOS cleared on reconfigure; `_CachedStatic` sets `no-cache` (dev) / `max-age=3600` (prod); `frame(_now, dt)` fixed |
| Performance & ledger audit | `fam_image` transformed channel pairs outside `alpha_range`, scattered conjugate profiles twice, and synchronised GPU→CPU per block; `hos()` executed a redundant 32k conjugate SSCA under the `TORCH` lock (1.64 s stall); `select()` incurred a 639 ms cold Metal compile; SP-2 had an inverted dB sign and `CPS_W` retained an obsolete "+7%" note | `_fam_blocks` prunes channel pairs prior to FFT and uses sentinel-slot `scatter_reduce_` (live tick 120→46 ms MPS, 215→58 ms CPU); `blind.candidates` reuses `conj_dets`; `hos_worker()` executes off-lock on `HOS_POOL`; `select()` executes on CPU under MPS (8 ms); SP-2 sign and `CPS_W` note reconciled (`tests/test_server.py`, `tests/test_engine.py`) |
| Twinned theory & closure audit | `hos.moment_set` iterated from `−H` to `+H` at `tol = 0.5/N`, splitting single aliases under sub-bin blind rate error (158σ inflation on `cochannel`) and omitting off-lattice tones / co-channel lattices; `fam_image` and `fast_sc_image` included the α = 0 PSD spine in H₀ estimation (pushing `fam_guide > 1` for `α_max ≤ 0.05`) and omitted real/improper `2f ≡ 0` self-pair variance in `conj=False` (as did `detect.null_variance`); `theory.expected` omitted spectral-line pairs for `α ≠ 0` or `conj=True`; `fast_sc` misindexed odd `nchan` in conjugate mode (−25.5 dB) and dropped strip `p = Nw − 1`; SigMF `reproduce.py` emitted JSON `true`/`false`/`null` as Python syntax; wheel builds omitted `docs/errata.md` | Canonical `\|h\|`-ascending `moment_set`, closed-form Dirichlet Gram projection (`hos.project_sines`), off-lattice tone subtraction, and `extra_signals` lattices (`cochannel` within 0.7σ); α = 0 PSD main lobe excluded and Beta quantile + improper `2f ≡ 0` pairing added to `fam_image`, `fast_sc_image`, and `detect.null_variance`; general line pairs in `theory.expected`; `2⌊Nw/2⌋` centering and `+½` Nyquist wrap in `fast_sc`; `pprint.pformat` + `core:extensions` in `cyclo.io`; `setup.py` `build_py` bundles `errata.md` into wheel (`tests/test_theory.py`, `tests/test_fastsc.py`, `tests/test_server.py`) |
| CSP Gallery (online verification) | **open:** `blind.candidates` enforces ≥2 odd lattice hits and suppresses half/quarter subharmonics of confirmed rates (verified on synthetic mixtures); validation against Spooner's online GSM `.tim` capture remains pending | — |
