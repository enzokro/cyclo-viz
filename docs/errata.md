# Estimator errata and discrete-time calibration

Sampling aliases both spectral frequency and cycle frequency. Analysis windows attenuate and rotate strip estimators away from channel centres (`R_w(δ)`), unpadded frame transforms scallop cycle frequencies that fall between DFT bins, decimated channelizers fold spectral images every `1/L`, and Welch confidence intervals depend on whether the signal is circular or improper. Building `cyclo` against closed-form discrete-time theory meant testing public implementations and published datasets against those same formulas — and recording what those comparisons exposed in `cyclo` itself.

Each external source is evaluated at a pinned commit or release (`validation/fetch.py` checks every archive and file before running). Level offsets are band medians of `estimate − theory` in dB, taken relative to the estimator's own PSD so overall scale conventions cancel (`docs/landscape.md`); negative values indicate attenuation below theory. Unless marked **source only**, each finding was confirmed by patching the cited line and re-measuring, and is held by a test in `pytest validation`.

## Markowski, libcsp and the CSP Blog Companion

[`ab3ap/libcsp` at `7bc924c`](https://github.com/ab3ap/libcsp/tree/7bc924c30bb5cd12272ed34fb45cc05babb15857) (`libcsp.py`, `csp`, `mksig.py`, `blog`), companion code to the CSP Blog ([`udel.edu/~mm/csp`](https://udel.edu/~mm/csp/)).

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| MM-1 | [libcsp.py L313–315](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L313-L315) `q += 1` | FAM α labels are shifted one bin high; the retained strip bins already span −P/4 … P/4 − 1 | White-noise PSD lands on α = +1/N; on-grid features shift by +1/N | `test_field::test_calibration`, `test_placement` |
| MM-2 | [libcsp.py L302](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L302) `Sx *= 3/2*Np/np.sum(A**2)` | FAM output is scaled by 1.5·N′; 1/Σa² alone normalises the window energy | +16.8 dB on unit white noise at N′ = 32 | `test_field::test_calibration` |
| MM-3 | [libcsp.py L303–304](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L303-L304) `Sx = Sx[:, e:3*e]` | FAM keeps ±1/N′ per strip, twice the ±1/(2N′) tile width, so channel pairs outside an α band still overwrite it | With MM-4, off-grid peaks land two bins high | `test_field::test_placement` |
| MM-4 | [libcsp.py L266](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L266), [L315](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L315) | FAM α axis divides by the padded length N + N′ − L instead of the observation length | With MM-3, off-grid peaks land two bins high | `test_field::test_placement` |
| MM-5 | [libcsp.py L97–98](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L97-L98) `return [], []` | `binArrays` returns two empty lists on empty input, whereas callers ([libcsp.py L144](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L144), [csp L111, L121](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/csp#L111)) expect one | `IndexError` on white noise at N = 2^16 and on 6 of 12 gallery signals; returning `[]` fixes it | `test_field::test_white_noise_reports`, `test_gallery` |
| MM-6 | [csp L208](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/csp#L208) `thresh = 0.1` | Coherence detection threshold is fixed at 0.1 regardless of record length N | 20 false cycle frequencies on white noise at N = 2^14 (noise maxima reach 0.28); false alarms on 8PSK, 16QAM, and OOK once MM-5 is patched | `test_field::test_white_noise_reports`, `test_gallery` |
| MM-7 | [libcsp.py L645–646](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L645-L646) (`shifts`) | FSM shifts by integer FFT bins (`floor` and `ceil` of αN/2) | −1.2 dB at α = 0.1 (0.4-bin offset) | `test_field::test_single_alpha_estimators` |
| MM-8 | [mksig.py L237](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/mksig.py#L237) `sps = int(fs_Hz/baud)` | Samples per symbol is truncated to an integer, silently changing any rate that does not divide `fs` | Requesting 0.3 yields 1/3; requesting 0.07 yields 1/14 | `test_field::test_mksig_rates_are_whole_samples` |
| MM-9 | [blog L51, L172](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/blog#L51) `c['bps'] = 1/T0` | Lesson script writes `'bps'`, while `mkSig` reads `'baud'` ([mksig.py L210](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/mksig.py#L210)); every lesson runs at the default rate 0.1 | Toggling `T0 = 8` moves the carrier without changing the symbol rate (still 0.1) | `test_field::test_mksig_rates_are_whole_samples` |
| MM-10 | [mksig.py L41–43](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/mksig.py#L41-L43) | `bpskDual` comment states "double symbol rate" for the second BPSK, while `T2_bit = factor*T1_bit` halves it | **source only** | — |
| MM-11 | [blog L260 vs L294](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/blog#L260) | PSD legend reads `"TSM tapered"` for a `taper=False` call | **source only** | — |

**Why Figure 3 of Spooner's review appears to match.** Figure 3 of [Spooner's companion review](https://cyclostationary.blog/2026/08/13/csp-community-spotlight-gold-star/) overlays the lesson script's FAM, SSCA, and TSM PSD curves, and they sit on top of one another despite MM-2. In the script, `scfFilter(…, alpha0=0)` keeps all 63 α bins within 1/(2N′²) of α = 0 and `prepPsd` averages them: one +16.5 dB cell at α = 0 averaged with 62 noise cells happens to land near 0 dB. Dropping the α = 0 bin leaves −2.7 dB of estimation noise (`test_field::test_spooners_figure_of_the_companion`).

**Verified properties.**

- FSM, TSM, and SSCA are calibrated to 0.0 dB on unit white noise.
- SSCA uses a rectangular time window, resolving adjacent α lines more sharply than Hamming (−17 dB vs. −3.5 dB one bin off) at the cost of −13 dB sidelobes.
- With MM-5 patched, `csp` recovers 1/T₀ on all 12 tested gallery signals and finds all 20 true cycle frequencies on `mksig`'s dual-BPSK scene with zero false alarms.
- `mksig` BPSK matches discrete-time TSM theory within 0.02 dB (`test_field::test_calibration`, `test_gallery`, `test_aprils_two_bpsk`).

## Leong, phwl/cyclostationary (FAM)

[`analysis/src/cyclostationary.py` at `3c8c17a`](https://github.com/phwl/cyclostationary/blob/3c8c17abda0aa66b45a458cdc312fb8ca97b4475/analysis/src/cyclostationary.py), derived from `avian2`'s spectrum-sensing port of Da Costa's AUTOFAM.

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| LE-1 | [L16–21](https://github.com/phwl/cyclostationary/blob/3c8c17abda0aa66b45a458cdc312fb8ca97b4475/analysis/src/cyclostationary.py#L16-L21) `Pe = int(np.floor(…log2…))` | Frame count is rounded down to a power of two | Uses 2^15 of a 2^16-sample record | `test_field::test_power_of_two_frame_counts` |

**Verified properties.** Calibrated to 0.0 dB on white noise, places features on the right α lines, and reads −0.65 dB off-grid (`test_field::test_calibration`, `test_placement`).

## PySDR, Chapter 22 (Cyclostationary Processing)

[`content/cyclostationary.rst` at `63dbadb`](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1). Tutorial code; omitted overall PSD normalisation is not counted here.

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| PY-1 | [L276](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1#L276) `shift = int(alphas[i] * N/2)` | FSM shifts by integer bins via truncation (conjugate block at L751 rounds) | −7.2 dB at α = 0.1, N = 2^16 (1.6-bin offset); −1.3 dB conjugate | `test_field::test_single_alpha_estimators` |
| PY-2 | [L605, L634](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1#L605) `SCF_slice / np.sqrt(np.roll(X, -shift) * np.roll(X, shift))` | Coherence divides by raw FFT bins instead of smoothed PSD estimates | Values of 10³–10⁴ on white noise | `test_field::test_coherence` |
| PY-3 | [L842](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1#L842) `Pe = int(np.floor(…))` | FAM frame count is rounded down to a power of two | Uses 2^13 of its 2^14-sample input | `test_field::test_power_of_two_frame_counts` |

**Verified properties.** FAM places cycle frequencies accurately, reads −0.14 dB off-grid at its default N, and cites Da Costa (1996) ([L910](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1#L910)).

## Casagrande Hirono, cyclostationarity_analysis

[`cyclostationary_analysis.py` at `0775d79`](https://github.com/fchirono/cyclostationarity_analysis/blob/0775d79513f4ade45f1d3be737a6869c7ced5083/cyclostationary_analysis.py).

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| FC-1 | [L148](https://github.com/fchirono/cyclostationarity_analysis/blob/0775d79513f4ade45f1d3be737a6869c7ced5083/cyclostationary_analysis.py#L148) `np.linspace(n_start/fs, (n_start+Ndft)/fs, Ndft)` | Endpoint-inclusive time vector stretches each block by Ndft/(Ndft − 1) | −0.1 dB level bias, −0.03 in coherence; 0.0 dB with `endpoint=False` | `test_field::test_single_alpha_estimators` |
| FC-2 | [L530, L684](https://github.com/fchirono/cyclostationarity_analysis/blob/0775d79513f4ade45f1d3be737a6869c7ced5083/cyclostationary_analysis.py#L530) `matplotlib.cm.get_cmap` | Top-level demo runs on import and calls `matplotlib.cm.get_cmap`, removed in Matplotlib 3.9 | **source only** (import fails on Matplotlib ≥ 3.9) | — |

**Verified properties.** Apart from FC-1, implements a calibrated (0.0 dB) time-smoothed cyclic periodogram and coherence estimator with acoustic test signals.

## Antoni, Fast_SC

[MathWorks File Exchange 60561](https://www.mathworks.com/matlabcentral/fileexchange/60561-fast_sc-x-nw-alpha_max-fs-opt), v1 (2016, BSD), `Fast_SC.m`, run in GNU Octave with MATLAB's `hanning` window restored.

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| AN-1 | `Fast_SC.m` L371 `W = W1 + W2;` (hop R = 1 at L78–79 when α_max > Fs/4, so Fa = Fs at L352) | Calibration adds the window's spectral image one cyclic sampling rate Fa away; at Fa = Fs that image *is* the main lobe, counted twice | −2.92 dB across all levels; `W1 + W2*(Fa < Fs)` leaves +0.09 dB (AN-2) | `test_antoni::test_calibration` |
| AN-2 | `Fast_SC.m` L364–369 | Scanning window mirrors w² about its first peak, dropping one peak sample of Σw² for even window lengths | +0.09 dB across hops (+0.091 dB predicted at Nw = 128, +0.088 dB measured) | `test_antoni::test_calibration` |
| AN-3 | `Fast_SC.m` L296 `alpha = (0:Nfft-1)/Nfft*Fa`, `Nfft = NT` (L281) | Frame FFT is untapered and unpadded, spacing α by 1/(N − Nw + R) | Off-grid 2f₀ in the bundled demo (0.4-bin offset) attenuates by −1.58 dB (`sinc(0.4)` predicts −1.2 dB) | `test_antoni::test_fast_sc_planes` |

Scope note: `Fast_SC.m` retains positive spectral frequencies only (L448), which suits real vibration signals but omits negative-frequency support for real-carrier features at 2f_c + k/T.

**Verified properties.** On-grid coherence matches the 128-channel kernel limit (0.906 vs. 0.905 analytical expectation on real rectangular BPSK; `cyclo.fast_sc` gives 0.903). Off-grid it reads 0.953 — closer to pointwise theory (0.964) than an Nw = 128 strip estimator can reach in expectation (0.896), because two small biases cancel (`test_antoni::test_fast_sc_planes`).

## Antoni, CPS_W and SCoh_W

[MathWorks File Exchange 48909](https://www.mathworks.com/matlabcentral/fileexchange/48909-cyclic-spectral-analysis/), v3 (2014, BSD).

**No discrepancies identified.** Agrees with `cyclo.scf_slice` within a few hundredths of a dB in spectral correlation and a few thousandths in coherence (`test_antoni::test_welch_agrees`). Its Gaussian variance-reduction factor (`CPS_W.m` L82) matches `scf.welch_variance` within 0.03 on a 16-record comparison (`test_antoni::test_error_bars`). Over 256 records, the Gaussian factor is slightly conservative on sub-Gaussian PSK (empirical/predicted spread 0.81–0.96) and omits the improper conjugate term at cells where `2f` is a conjugate cycle frequency (see CycloViz section below).

## Buzzoni, CMSfun (Cyclic Modulation Spectrum)

[MathWorks File Exchange 71457](https://www.mathworks.com/matlabcentral/fileexchange/71457-cyclic-modulation-spectrum), v1.0.0 (2019, BSD), `CMSfun.m`, run in GNU Octave.

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| BU-1 | `CMSfun.m` L40–42 | Time vector spaces K frames by L/K rather than hop R, labelling bin k/(K·R) as k/L | α axis scaled by 0.99659 in the bundled demo; 30 Hz harmonic lands one bin low | `test_antoni::test_buzzoni_cms` |
| BU-2 | `CMSfun.m` L70–71 `Cxx = Cxx ./ Cxx(1,:)` | Cyclic modulation coherence is not equalised by the window power response R_w(α) | 0.81 at 30 Hz (0.6-bin offset) vs. 0.94 theory | `test_antoni::test_buzzoni_cms` |
| BU-3 | `CMSfun.m` L46 `ACF = 4`, L53 `1/Nwin`, L67 `fft` | Amplitude uses a tone factor over `Nwin` (not Σw²) and sums frames without averaging; only coherence is calibrated | **source only** | — |
| BU-4 | `CMSfun.m` L39 vs L64 | Frequency vector `ff` is one bin shorter than the spectral matrix | **source only** | — |

**Verified properties.** The estimator and its bearing-fault benchmark are sound; testing against `CMSfun` exposed the same missing R_w(α) equalisation in `cyclo.cms`.

## Da Costa (1996), AUTOSSCA and AUTOFAM

E. L. Da Costa, *Detection and Identification of Cyclostationary Signals*, MS thesis, Naval Postgraduate School, 1996 ([Internet Archive](https://archive.org/details/detectionndident109458241)). Page numbers follow the thesis.

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| DC-1 | AUTOSSCA, p. 100 `L=Np/4;`, p. 101 | Channelizer is decimated by L and held for L samples, folding spectral images onto α + k/L | White noise at Δf = 1/16: false lines at ±1/4 (+9.9 dB) and 1/2 (+8.6 dB) above floor; BPSK (rate 1/9): false 1/4 + 1/9 at −0.5 dB rivals true 1/9 at −0.7 dB; gone at L = 1 | `test_dacosta::test_false_cycle_frequencies_come_from_decimation`, `test_images_follow_df`, `test_bpsk_false_lines_rival_the_true_one` |
| DC-2 | AUTOSSCA, p. 102 `xc=ones(Np,1)*x';` | Multiplies by x*(n) at the frame start instead of the frame centre, placing lag 0 on the Hamming taper edge (0.08) | PSD margin drops by a(start)/a(centre): −10.9 dB at L = 1, −5.9 dB at L = 4; broadband PSD median shape error rises from 0.18 dB to 1.56 dB at L = 1 | `test_dacosta::test_alignment_costs_the_window_value`, `test_both_fixed_is_ours` |
| DC-3 | AUTOSSCA, p. 102 `M=abs(XF2);` | Outputs unnormalised \|S\| with f rounded to 1/N′ | **source only** | — |
| DC-4 | AUTOSSCA, p. 102 `k=1+Np*(f+.5);` | Fractional row index rejected by modern MATLAB and Octave (rounded to execute) | **source only** | `test_dacosta::test_listing` |
| DC-5 | AUTOFAM, p. 97 `XW=diag(a)*X;` then `XW=X;` | Overwrites the windowed frames with unwindowed `X`, leaving the FAM channelizer rectangular | **source only** | — |

**Verified properties.** Channelizer phase, strip FFT, and (f, α) mapping are right. With DC-1 and DC-2 patched, AUTOSSCA matches `cyclo.ssca` within 0.1 dB (`test_dacosta::test_both_fixed_is_ours`). AUTOFAM pads its frame count to `nextpow2`, avoiding the half-record truncation introduced in downstream ports (LE-1, PY-3).

## MathWorks, commP25ssca

Communications Toolbox, [P25 spectrum-sensing example](https://www.mathworks.com/help/comm/ug/p25-spectrum-sensing-with-synthesized-and-captured-data.html). Closed source; not run directly.

| ID | Location | Finding | Measured effect | Verification |
|---|---|---|---|---|
| MW-1 | — | False cycle frequencies at 0.25, 0.5, 0.75 on white noise and 1/4 ∓ 1/9 on BPSK, moving with Δf ([Spooner, 2019](https://cyclostationary.blog/2019/01/14/matlabs-ssca-commp25ssca-m/)) | Upstream listing DC-1 reproduces every reported false line at matched settings; setting L = 1 removes them | `test_dacosta::*` |
| MW-2 | — | Whether `commP25ssca` also inherits DC-2 frame-edge alignment | **open**: cannot verify without source | — |

**Verified properties.** Help text cites Da Costa (1996), making the decimation artefact traceable to DC-1.

## Spooner, Cyclostationary Signal Processing Blog

[Second-Order Estimator Verification Guide](https://cyclostationary.blog/2016/02/24/second-order-estimator-verification-guide/) (`theory_and_meas_functions_3.zip`) and [A Gallery of Spectral Correlation](https://cyclostationary.blog/2016/01/28/a-gallery-of-spectral-correlation/) (`gallery_signal_files_2.zip`).

| ID | Finding | Measured effect | Verification |
|---|---|---|---|
| SP-1 | Reference curves in the verification guide evaluate the continuous-time PAM formula, while the accompanying FSM estimates of the sampled signal follow discrete-time (aliased) theory 3–7× more closely | Median shape error: 0.06–0.10 dB against sampled theory vs. 0.30–0.59 dB against the continuous-time curves | `test_spooner::test_estimates_track_the_sampled_theory`, `test_his_theory_is_the_continuous_formula` |
| SP-2 | Published FSM levels attenuate with \|α\| (−0.62 dB at α = 0.3, i.e. +0.62 dB loss in `theory − estimate`), whereas `cyclo.scf_fsm` at matched settings stays flat within 0.05 dB. Shifting a 2×-padded transform by integer bins misses α by 0.1k/N at N = 2^16, α = 0.1k, attenuating by `sinc(N·miss)` | Published offsets (`estimate − theory`, relative to α = 0): −0.06, −0.28, −0.63 dB (NC), +0.02, −0.06, −0.27 dB (conj); simulated whole-bin FSM matches all six within 0.035 dB | `test_spooner::test_his_fsm_level_depends_on_alpha`, `test_his_fsm_shifts_by_whole_bins` |

**Verified properties.**

- Blind estimation matches all 34 specified synthetic gallery rate cases (29 finite symbol rates and 5 clockless signals; `gfsk` measures 0.2 vs. stated 0.1 and `fm` has no stated message) and all 35 defined carrier cases (`chirp` undefined).
- The 1025/1024 clock offset in the EV-DO capture matches the blog's reported value, and all reported `commP25ssca` false lines reproduce through DC-1 (`test_spooner::test_gallery_rates`, `test_gallery_carriers`, `test_evdo_capture_runs_fast_by_1025_over_1024`).

## CycloViz (cyclo): internal errata

Defects uncovered in `cyclo` and `cyclo_viz` while benchmarking against the sources above and testing edge cases against discrete-time theory. Each is resolved and held by a regression test unless marked **open**.

| Context | Finding | Resolution |
|---|---|---|
| `libcsp` SSCA | Unpadded SSCA scalloped off-grid (−0.6 dB; coherence 0.76 vs. 0.90 theory) | Added `ssca(pad=…)`; `search` samples α every 1/(2N) (+1.5 dB detection statistic half a bin off) |
| Chirp-train gallery signal | Identical pulses give uniform harmonic strength, causing blind rate estimation to lock onto the 637th harmonic | Added `blind.lag_period` and `blind.complete_comb` (rate accurate to 10⁻⁸ without misclassifying GSM TDMA frames) |
| Apple Silicon MPS | `lag_search` failed on MPS due to `float64` tensor ops | Converted internal arithmetic to device-supported types (`tests/test_devices.py`) |
| Validation harness | A ±½-bin window biased Fast-SC by −0.3 dB; a 5-bin, 1-seed band biased SSCA coherence by −5% | Fixed harness aggregation windows |
| Antoni `CPS_W` | Single-α slices had no confidence intervals | Added `scf_slice(…, err=True)` and `scf.welch_variance` (`tests/test_theory.py`) |
| Buzzoni `CMSfun` | `cms` lacked R_w(α) window equalisation (−13% coherence bias at 0.6-bin offset) | Added `cms(equalise=True)`, within 0.006 of theory (`test_theory::test_cms_is_equalised_for_its_window`) |
| `mksig` dual-BPSK | Blind carrier estimator assumed one signal and reported a mixing product (0.1140625) on two BPSK sources | Added multi-source `blind.carriers` and `estimates(…)["signals"]` (`tests/test_blind.py`) |
| CSP Gallery | Blind-estimation edge cases on rectangular SQPSK carrier, 8PSK Nyquist line, phase-coded radar comb, OFDM/SRRC SQPSK rates, and WCDMA chip rate > fs/2 | Fixed across all five cases (`tests/test_blind.py`) |
| Memory profile | `_fam_blocks` collected every block in a list before returning instead of streaming | Converted to a generator; peak memory at N = 2^18, 256 channels dropped from 1.83 GB to 1.06 GB |
| Real `.tim` inputs | `cyclic_autocorrelation` and `cyclic_mean` failed on real `float32` and `complex128` arrays | Normalised inputs through `_util.as_signal` at entry (`tests/test_devices.py`) |
| Antoni `Fast_SC` | Steep-spectrum coherence read 5–9% below pointwise theory. Most of the gap is finite Δf·T resolution (`theory.expected_coherence`), plus two real bugs: unweighted PSD denominators against weighted numerators, and linear chord PSD interpolation | Matched frame weights and switched to Catmull–Rom cubic interpolation (`scf._psd_at`) (`test_antoni::test_fast_sc_planes`, `test_field::test_coherence`) |
| Dual-BPSK search cap | Conjugate search dropped 2f₂ − 1/T₂ because detections were capped at 24 peaks (the scene has 66 true peaks above threshold) | Removed the peak cap and applied Bonferroni confirmation across all detections (`test_detect::test_every_feature_over_the_threshold_is_reported`) |
| Weak secondary signals | Weak co-channel or higher-order signals were omitted because an isolated off-lattice line (pilot, frame, code) does not by itself prove a second signal | Added `blind.candidates` requiring ≥2 odd rate-lattice hits separate from confirmed `signals` (`test_blind::test_candidates_beyond_what_is_proven`) |
| High-\|α\| peak frequency | `Detection.f` took argmax along α alone, where high \|α\| covers only an arc 1 − \|α\| of f (1–2% of peak in the sinc² tail) | Evaluates across α and its aliases α ± 1 via S^(α±1)(g) = S^α(g ± ½): median 0.99 of true peak (`test_detect::test_detection_f_is_where_the_feature_is_strongest`) |
| FAM & SSCA record length | `fam` and `ssca` truncated N down to a power of two (same slip as LE-1 and PY-3) | Full-record `scf.smooth_len` and default `pad=2`: off-grid FAM improved from −0.25 to −0.01 dB, SSCA from −0.61 to −0.10 dB |
| Pilot-bearing OFDM | Strong spectral lines kept R⁰(τ) from decaying, hiding cyclic-prefix lag peaks | Subtract detected sine waves before lag search (`test_detect::test_lag_search_sees_past_a_spectral_line`) |
| Welch error bars | A 16-record check misread fourth-order PSK variance; over 256 records the Gaussian bar is conservative on PSK (κ = −2) and 63% low only where 2f is a conjugate cycle frequency | Added Isserlis improper conjugate pairing (0.90 calibration) and model-free `err="jackknife"` (1.00–1.05 over 256 records) (`test_theory::test_slice_error_bars_are_calibrated`) |
| GSM TDMA subharmonics | Uncapping peak search exposed a GSM TDMA line at symbol rate / 12, which rate selection mistook for the fundamental | Required ≥50% comb harmonic support for fundamental rate selection (restores 270.833 kHz) |
| Estimator API | Inconsistent parameter names (`nfft` vs. `nchan`), return types, axis dtypes, and boundary conversions | Unified under `cyclo.registry` with typed `Slice` / `Spectrum` / `SearchResult` outputs and `float64` axes |
| Phase noise in cumulants | `theory.cyclic_cumulant` ignored phase noise for `n ≠ 2m` and post-filtered scenes; `_accumulate` summed aliases even when `alias=0` | Returns `0j` for `n ≠ 2m` and `None` when post-filtered or non-zero-lag under phase noise; `alias=0` respected (`tests/test_phase_noise.py`) |
| Conjugate Fast-SC H₀ guide | `fast_sc_image` omitted the `f = 0` conjugate self-pair (`2μ` variance), causing false H₀ exceedances on bandlimited noise | Accounted for conjugate self-pairs at `2μ` (`test_fastsc::test_fast_sc_guide_is_calibrated`) |
| Non-zero-mean cumulants | `cyclic_cumulants` defaulted `zero_mean=True`, dropping odd partitions on OOK (>100% error); `theory.expected` used the Welch kernel for `kernel="ssca"` | `zero_mean=None` detects first-order lines via `find_lines`; `expected` uses the SSCA kernel and complex `R_w(δ)` (`tests/test_theory.py`) |
| Live streaming & frame dt | Live FAM truncated frames to a power of two on CPU/CUDA, stale HOS lingered across reconfigures, and Canvas `frame(now, dt)` read `now` as `dt` | Full-record `smooth_len` on CPU/CUDA (pow2 `Pf` + `pad=1` on MPS), `CAFStream` / `ProbeStream` in `cyclo`, HOS cleared on reconfigure, `frame(_now, dt)` fixed |
| Plane & HOS latency | `_fam_blocks` transformed pairs outside `alpha_range` and synced GPU→CPU per block; `hos()` ran a redundant 32k conjugate SSCA on the `TORCH` lock (1.64 s stall) | Pruned channel pairs pre-FFT with sentinel `scatter_reduce_` (live tick 120→46 ms MPS), reused `conj_dets`, moved `hos_worker()` off-lock (`tests/test_engine.py`) |
| Co-channel higher-order cumulants | `hos.moment_set` iterated from `−H` to `+H` at `tol = 0.5/N`, splitting single aliases under sub-bin blind rate error (`158σ` inflation on `C(6,3)` in `cochannel`) and leaving off-lattice tones in `x` | Ordered harmonics by ascending `\|h\|` at `1/N` spacing, solved the closed-form Dirichlet Gram projection (`hos.project_sines`), subtracted off-lattice tones, and included co-channel `extra_signals` lattices (`test_theory::test_hos_resists_blind_rate_jitter_off_lattice_tones_and_cochannel`) |
| Narrow-span H₀ coherence guides | `fam_image` and `fast_sc_image` included the stationary `α = 0` PSD spine (`\|C\|² = 1`) in null estimation, pushing `fam_guide > 1` when `α_max ≤ 0.05` (`bearing`) | Excluded `α ≤ 4 Δα` from null estimation and switched to a bounded Beta quantile (`test_fastsc::test_guides_at_narrow_alpha_and_real_noise_and_odd_nchan`) |
| Real-signal non-conjugate null | `detect.null_variance`, `fam_image`, and `fast_sc_image` modeled `2×` self-pair variance only in conjugate mode (`\|S\|²/V = 1.65` at `f = 0` on real white noise) | Added the improper Isserlis cross-PSD pairing along `2f ≡ 0 (mod 1)` (`\|S\|²/V = 1.00`) (`test_fastsc::test_guides_at_narrow_alpha_and_real_noise_and_odd_nchan`) |
| Spectral-line pairs in `expected` | `theory.expected` included first-order lines only at `(α = 0, conj = False)`, underpredicting `expected_coherence` on AM carrier conjugate features (`0.049` vs. `1.00`) | Generalized spectral-line pair convolution across all `(α, conj)` (`test_theory::test_expected_coherence_includes_general_spectral_line_pairs`) |
| Fast-SC odd `nchan` & `α → 1` | Conjugate strip indexing assumed even `Nw` (`−25.5 dB` at `nchan = 65`) and dropped strip `p = Nw − 1` near `α = 1` | Centered conjugate indices with `2⌊Nw/2⌋` and wrapped channel `0` to `+½` for `p ≥ Nw − 1` (`test_fastsc::test_guides_at_narrow_alpha_and_real_noise_and_odd_nchan`) |
| CSP Gallery GSM capture | **open:** `blind.candidates` requires ≥2 odd lattice hits and rejects half/quarter subharmonics on synthetic mixtures; online re-check against Spooner's GSM `.tim` capture remains pending | — |
