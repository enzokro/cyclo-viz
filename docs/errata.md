# Errata and credit, by resource

Every finding about another implementation or publication that this project states, in one
place. Each is cited to the exact version compared (commit, File Exchange version, or page, with
the SHA-256 that `validation/fetch.py` pins). Each states what it does and how much it costs,
measured against the exact theory of the sampled signal, and names the test in `validation/` that
holds it (`pytest validation`). Unless marked otherwise, every erratum was confirmed by fixing that
line and measuring again. **read** marks a finding taken from the source only, not run. What each
resource does well is recorded beside its errata, and measured where possible.

Levels are band medians of **estimate over theory** (`estimate − theory` in dB, so negative means attenuated below theory), relative to the same for the estimator's own PSD (`docs/landscape.md`, "The field, side by side"). Where a validation helper computes `theory − estimate` (loss), this ledger states values in the common `estimate − theory` sign so every table reads consistently. No erratum has been reported upstream yet.

Line links point at the pinned commits. Where a section names a file, its line numbers refer to
that file.

## Markowski, libcsp and the CSP Blog Companion

[libcsp.py, csp, mksig.py, blog at `7bc924c`](https://github.com/ab3ap/libcsp/tree/7bc924c30bb5cd12272ed34fb45cc05babb15857).
The companion page's [`cspCode.tar.bz2`](https://udel.edu/~mm/csp/) (14 Aug 2026) is
byte-identical to it, file by file.

| ID | where | what | measured | held by |
|---|---|---|---|---|
| MM-1 | [libcsp.py L313–315](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L313-L315) `q += 1  # Compensate for asymmetry` | FAM α labels one cell high: the kept bins already run −P/4 … P/4 − 1 | white noise's PSD in the line labelled +1/N; a feature one line high on the grid | `test_field::test_calibration`, `test_placement` |
| MM-2 | [libcsp.py L302](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L302) `Sx *= 3/2*Np/np.sum(A**2)` | FAM level 1.5·N′; 1/Σa² alone normalises | +16.8 dB on unit white noise at N′ = 32 | `test_field::test_calibration` |
| MM-3 | [libcsp.py L303–304](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L303-L304) `Sx = Sx[:, e:3*e]` | FAM keeps ±1/N′ of each strip, twice the standard ±1/(2N′), so a channel pair that does not cover an α still estimates it | (with MM-4) off the grid the largest value lands two lines high | `test_field::test_placement` |
| MM-4 | [libcsp.py L266](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L266), [L315](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L315) | FAM α axis divides by the zero-padded length N + N′ − L | as MM-3 | `test_field::test_placement` |
| MM-5 | [libcsp.py L97–98](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L97-L98) `return [], []` | `binArrays` returns two lists for empty input, where its callers ([libcsp.py L144](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L144), [csp L111, L121](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/csp#L111)) index with one | the report program crashes (IndexError) on noise at N = 2^16 and on 6 of 12 gallery signals; fixed (`return []`), it runs | `test_field::test_white_noise_reports`, `test_gallery` |
| MM-6 | [csp L208](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/csp#L208) `thresh = 0.1` | the report's coherence threshold does not scale with N | 20 false cycle frequencies on white noise at 2^14 (noise maxima reach 0.28); with MM-5 fixed, false ones on 8PSK, 16QAM, OOK | `test_field::test_white_noise_reports`, `test_gallery` |
| MM-7 | [libcsp.py L645–646](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py#L645-L646) (`shifts`) | FSM shifts by whole bins (floor and ceil of αn/2) | −1.2 dB at Spooner's α = 0.1 (0.4 bin off) | `test_field::test_single_alpha_estimators` |
| MM-8 | [mksig.py L237](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/mksig.py#L237) `sps = int(fs_Hz/baud)` | each symbol is a whole number of samples: an asked-for rate that does not divide fs is silently replaced | asked 0.3, it makes 1/3; asked 0.07, 1/14 (read back by our blind estimate) | `test_field::test_mksig_rates_are_whole_samples` |
| MM-9 | [blog L51, L172](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/blog#L51) `c['bps'] = 1/T0` | a key mkSig never reads (it reads `'baud'`, [mksig.py L210](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/mksig.py#L210)): every lesson runs at the default 0.1. Harmless at T0 = 10; the script's "T0 = 8" toggle changes only the carrier | rate 0.1 at T0 = 8 | `test_field::test_mksig_rates_are_whole_samples` |
| MM-10 | [mksig.py L41–43](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/mksig.py#L41-L43) | `bpskDual`'s comment says the second BPSK has "double symbol rate"; `T2_bit = factor*T1_bit` gives it half | **read** | — |
| MM-11 | [blog L260 vs L294](https://github.com/ab3ap/libcsp/blob/7bc924c30bb5cd12272ed34fb45cc05babb15857/blog#L260) | the PSD comparison's legend says "TSM tapered"; the call is `taper=False` (cosmetic) | **read** | — |

**Spooner's figure of it.** Figure 3 of
[Spooner's post on the companion](https://cyclostationary.blog/2026/08/13/csp-community-spotlight-gold-star/)
plots the lesson script's FAM, SSCA and TSM PSDs together, and they agree. The figure is a faithful
plot of what the script computes, but the agreement does not show that MM-2 is absent. The plotted
FAM curve averages 63 α cells at each frequency (`scfFilter(…, alpha0=0)` keeps every cell within
1/(2N′²) of α = 0, and `prepPsd` averages them). One of those cells is the α = 0 line at +16.5 dB;
without it the plotted curve still reads −2.7 dB, the rest's estimation noise
(`test_field::test_spooners_figure_of_the_companion`).

**Done well.**

- Its FSM, TSM and SSCA are calibrated: 0.0 dB on white noise.
- Its SSCA, with a rectangular time window, resolves α more sharply than ours (neighbouring lines
  at −17 dB, against our Hamming's −3.5), at the price of −13 dB sidelobes.
- With MM-5 fixed, its report finds 1/T₀ in all 12 gallery signals.
- On mksig's two-BPSK demo, all 20 cycle frequencies it reports are true.
- mksig's BPSK is the signal it says it is: our TSM reads it within 0.02 dB of the theory.
- mksig's SRRC follows the standard closed form (**read**).
- It says of itself, fairly, "not an answer key".
- Its two-BPSK demo exposed our one-signal assumption (Ours, below).

Held by `test_field::test_calibration`, `test_gallery`, `test_aprils_two_bpsk` and
`test_spooners_figure_of_the_companion`.

## Leong, phwl/cyclostationary (FAM)

[`analysis/src/cyclostationary.py` at `3c8c17a`](https://github.com/phwl/cyclostationary/blob/3c8c17abda0aa66b45a458cdc312fb8ca97b4475/analysis/src/cyclostationary.py),
"derived from" avian2's spectrum-sensing code (its line 1), itself a port of Da Costa's AUTOFAM.

| ID | where | what | measured | held by |
|---|---|---|---|---|
| LE-1 | [L16–21](https://github.com/phwl/cyclostationary/blob/3c8c17abda0aa66b45a458cdc312fb8ca97b4475/analysis/src/cyclostationary.py#L16-L21) `Pe = int(np.floor(…log2…))` | the frame count is rounded down to a power of two | uses 2^15 of our 2^16 samples | `test_field::test_power_of_two_frame_counts` |

**Done well.** It is calibrated (0.0 dB), it puts features on their own α lines, and it reads
−0.65 dB off the grid (`test_field::test_calibration`, `test_placement`). It also says where it
comes from.

## PySDR, chapter 22 (Cyclostationary Processing)

[`content/cyclostationary.rst` at `63dbadb`](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1).
Teaching code; that it is unnormalised is not counted as an erratum.

| ID | where | what | measured | held by |
|---|---|---|---|---|
| PY-1 | [L276](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1#L276) `shift = int(alphas[i] * N/2)` | FSM shifts by whole bins and truncates (the conjugate block at L751 rounds) | −7.2 dB at α = 0.1, N = 2^16 (1.6 bins off); conjugate −1.3 dB | `test_field::test_single_alpha_estimators` |
| PY-2 | [L605, L634](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1#L605) `SCF_slice / np.sqrt(np.roll(X, -shift) * np.roll(X, shift))` | the coherence divides by the raw transform, where its text says the PSDs | "coherence" of 10³–10⁴ on white noise | `test_field::test_coherence` |
| PY-3 | [L842](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1#L842) `Pe = int(np.floor(…))` | FAM frame count rounded down to a power of two | uses 2^13 of its own 2^14 | `test_field::test_power_of_two_frame_counts` |

**Done well.** Its FAM puts features on the right lines and reads −0.14 dB off the grid at its N.
It cites Da Costa's thesis
([L910](https://github.com/777arc/PySDR/blob/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst?plain=1#L910)).
Its worked examples (BPSK, QPSK, OFDM, mixtures) are good onboarding.

## Casagrande Hirono, cyclostationarity_analysis

[`cyclostationary_analysis.py` at `0775d79`](https://github.com/fchirono/cyclostationarity_analysis/blob/0775d79513f4ade45f1d3be737a6869c7ced5083/cyclostationary_analysis.py).

| ID | where | what | measured | held by |
|---|---|---|---|---|
| FC-1 | [L148](https://github.com/fchirono/cyclostationarity_analysis/blob/0775d79513f4ade45f1d3be737a6869c7ced5083/cyclostationary_analysis.py#L148) `np.linspace(n_start/fs, (n_start+Ndft)/fs, Ndft)` | each block's time axis includes its end, stretched by Ndft/(Ndft − 1) | −0.1 dB, −0.03 in coherence; fixed, 0.0 dB | `test_field::test_single_alpha_estimators` |
| FC-2 | [L530, L684](https://github.com/fchirono/cyclostationarity_analysis/blob/0775d79513f4ade45f1d3be737a6869c7ced5083/cyclostationary_analysis.py#L530) `matplotlib.cm.get_cmap` | the file is also a demo that runs on import, and that call was removed in matplotlib 3.9 | **read**; observed failing | — |

**Done well.** Apart from FC-1 it is a correct TSM cyclic periodogram and coherence, calibrated on
white noise (0.0 dB), with acoustics-style test signals that overlap our vibration scenario.

## Antoni, Fast_SC

[File Exchange 60561](https://www.mathworks.com/matlabcentral/fileexchange/60561-fast_sc-x-nw-alpha_max-fs-opt),
version 1 (2016, BSD), `Fast_SC.m`, SHA-256 of the archive `19a8f2d6…`. Run in GNU Octave with
MATLAB's `hanning` restored.

| ID | where | what | measured | held by |
|---|---|---|---|---|
| AN-1 | `Fast_SC.m` L371 `W = W1 + W2;` (with the hop R = 1 from L78–79 when α_max > Fs/4, so Fa = Fs at L352) | the calibration adds the window's image one cyclic sampling rate away; at Fa = Fs a sampled window's image *is* its main lobe, counted twice | −2.92 dB at every level; fixed (`W1 + W2*(Fa < Fs)`), +0.09 | `test_antoni::test_calibration` |
| AN-2 | `Fast_SC.m` L364–369 | the scanning window mirrors w² about its first maximum, which for an even-length window drops one peak sample of Σw² | +0.09 dB at every other hop (predicted +0.091 at Nw = 128, measured +0.088) | `test_antoni::test_calibration` |
| AN-3 | `Fast_SC.m` L296 `alpha = (0:Nfft-1)/Nfft*Fa`, Nfft = NT (L281) | the α grid is 1/(N − Nw + R), untapered over frames and unpadded | Antoni's own demo's 2f₀, 0.4 cell off it, reads −1.58 dB (sinc(0.4) predicts −1.2) | `test_antoni::test_fast_sc_planes` |

Within its scope, not an erratum: it keeps positive frequencies only (L448). That suits the
vibration analyst's real signals, but it has no cells for a real carrier's 2f_c + k/T features.

**Done well.** On the grid its coherence is what its resolution gives (0.906 against 0.905 for a
128-channel strip on real rect BPSK), as ours is (0.903). Off the grid it reads nearer the pointwise
theory (0.953 against 0.964) than any estimator at Nw = 128 can in expectation (0.896): errors that
cancel, so not a higher accuracy, though it once looked like one (we recorded it so). The method,
the fast spectral correlation of Antoni, Xin & Hamzaoui (2017), is the one our `fast_sc`
implements (`test_antoni::test_fast_sc_planes`).

## Antoni, CPS_W and SCoh_W

[File Exchange 48909](https://www.mathworks.com/matlabcentral/fileexchange/48909-cyclic-spectral-analysis/),
version 3 (2014, BSD), SHA-256 of the archive `fdc17e77…`.

**No errata found.** It is correct. It agrees with our TSM slice to a few hundredths of a dB and a
few thousandths in coherence (`test_antoni::test_welch_agrees`). Its variance-reduction factor
(`CPS_W.m` L82) is the same Gaussian factor as our `scf.welch_variance` and agrees with it within
0.03 on the same 16 records (`test_antoni::test_error_bars`). Over large ensembles (192–256 records),
a Gaussian factor slightly overstates sub-Gaussian PSK's spread (0.81–0.96, safe) and understates
improper cells where `2f` is a conjugate cycle frequency (see Ours, below, where an earlier 16-record
"+7% fourth-order part" note was refuted).

## Buzzoni, CMSfun (cyclic modulation spectrum)

[File Exchange 71457](https://www.mathworks.com/matlabcentral/fileexchange/71457-cyclic-modulation-spectrum),
version 1.0.0 (2019, BSD), `CMSfun.m`, SHA-256 `48a0ed27…` (read through File Exchange's public
viewer). It is Octave code, run as such.

| ID | where | what | measured | held by |
|---|---|---|---|---|
| BU-1 | `CMSfun.m` L40–42 | the time vector spaces its K frames L/K apart, but they are R apart, so the k-th α bin, at k/(K·R), is labelled k/L | ×0.99659 at his demo's settings, exactly as predicted; his 30 Hz harmonic is booked a line low | `test_antoni::test_buzzoni_cms` |
| BU-2 | `CMSfun.m` L70–71 `Cxx = Cxx ./ Cxx(1,:)` | the cyclic modulation coherence is not equalised for the window's power response R_w(α) | 0.81 at his demo's 30 Hz (0.6 of a bin), where the theory says 0.94 | `test_antoni::test_buzzoni_cms` |
| BU-3 | `CMSfun.m` L46 `ACF = 4`, L53 `1/Nwin`, L67 `fft` over frames | its level is a tone-amplitude correction over Nwin (not Σw²), summed over frames, not averaged: only the coherence is calibrated | **read** | — |
| BU-4 | `CMSfun.m` L39 vs L64 | `ff` is one bin shorter than the spectrum's rows | **read** | — |

**Done well.** The method is right, and his own bearing-fault demo is an excellent test scene. It
showed us that our `cms` had the same bias as BU-2; ours is now equalised (Ours, below).

## Da Costa (1996), AUTOSSCA and AUTOFAM

E. L. Da Costa, *Detection and Identification of Cyclostationary Signals*, MS thesis, Naval
Postgraduate School, 1996: [the Internet Archive's scan](https://archive.org/details/detectionndident109458241)
("approved for public release; distribution is unlimited"). Its OCR text is pinned at SHA-256
`ea301d1d…`. Page numbers are the thesis's own.

| ID | where | what | measured | held by |
|---|---|---|---|---|
| DC-1 | AUTOSSCA, p. 100 `L=Np/4;`, p. 101 (replication loop) | the channelizer is decimated by L and each demodulate is held for L samples: images of every feature at α + k/L | on white noise at df = 1/16, ±1/4 at 9.9 dB and ½ at 8.6 dB over the plane's floor; on BPSK of rate 1/9, 1/4 + 1/9 as strong against the PSD as the true 1/9 (−0.5 against −0.7 dB); gone at L = 1 | `test_dacosta::test_false_cycle_frequencies_come_from_decimation`, `test_images_follow_df`, `test_bpsk_false_lines_rival_the_true_one` |
| DC-2 | AUTOSSCA, p. 102 `xc=ones(Np,1)*x';` | x*(n) is taken at the start of each frame, not its centre, so lag 0 sits on the Hamming taper's end (0.08) | the PSD's margin over the plane's noise drops by a(start)/a(centre): 10.9 dB at L = 1, 5.9 dB at L = 4, as predicted to 0.1 dB; a broadband PSD is bent (1.56 dB median shape error at L = 1, against 0.18) | `test_dacosta::test_alignment_costs_the_window_value`, `test_both_fixed_is_ours` |
| DC-3 | AUTOSSCA, p. 102 `M=abs(XF2);` | the output is \|S\| unnormalised, with f rounded to 1/N′ | **read** | — |
| DC-4 | AUTOSSCA, p. 102 `k=1+Np*(f+.5);` | the row subscript is generally fractional, which Octave and today's MATLAB refuse (rounded to run it) | **read** | `test_dacosta::test_listing` |
| DC-5 | AUTOFAM, p. 97 `XW=diag(a)*X;` then `XW=X;` | the Hamming window is computed and then discarded, so the FAM's channelizer is unwindowed | **read** in the scan; not run | — |

**Done well.** The structure is right: the channelizer, its downconversion phase, the strip FFT
and the (f, α) mapping. With DC-1 and DC-2 fixed, AUTOSSCA is our SSCA within 0.1 dB
(`test_dacosta::test_both_fixed_is_ours`). AUTOFAM sizes its frame count by `nextpow2` and
zero-pads, so the half-record slip of its ports (LE-1, PY-3) is not his. The thesis is the
traceable source of MATLAB's commP25ssca and of the field's FAM ports.

## MathWorks, commP25ssca

Communications Toolbox, in its
[P25 spectrum-sensing example](https://www.mathworks.com/help/comm/ug/p25-spectrum-sensing-with-synthesized-and-captured-data.html).
**Not published, not run.**

| ID | where | what | evidence | held by |
|---|---|---|---|---|
| MW-1 | — | false cycle frequencies: 0.25, 0.5, 0.75 on white noise; 1/4 ∓ 1/9 on BPSK; a set that changes with df ([Spooner, 2019](https://cyclostationary.blog/2019/01/14/matlabs-ssca-commp25ssca-m/)) | its source's DC-1 reproduces every one, at his settings; a reader's report that L = 1 removes them from commP25ssca itself agrees | `test_dacosta::*` (on the source) |
| MW-2 | — | whether it shares DC-2 | **open**: not checkable without its code (that reader found "L > 1 the only thing 'wrong'") | — |

**Done well.** Its help text cites its sources, which made it traceable.

## Spooner, the CSP Blog

The [verification guide](https://cyclostationary.blog/2016/02/24/second-order-estimator-verification-guide/)'s
`.mat` (`c8686df7…`), the [gallery of signals](https://cyclostationary.blog/2016/01/28/a-gallery-of-spectral-correlation/)
(`4cea806a…`), and his posts.

| ID | what | evidence | held by |
|---|---|---|---|
| SP-1 | the theory published with the verification guide is the continuous-time formula; his own FSM estimates of the sampled signal follow the sampled theory, 3–7× more closely | median shape error 0.06–0.10 dB against the sampled theory, 0.30–0.59 against his | `test_spooner::test_estimates_track_the_sampled_theory`, `test_his_theory_is_the_continuous_formula` |
| SP-2 | against the sampled theory his FSM's level **drops** (attenuates) with \|α\| (−0.62 dB at 0.3, i.e. +0.62 dB loss in `theory − estimate`); ours, with his settings, stays flat within 0.05 dB. **His side, in his estimator**: as his own FSM post describes it, it shifts the spectrum by whole bins of a 2×-padded transform, so each feature is evaluated up to a bin short of α and attenuated by sinc(N·miss); at N = 2^16 and α = 0.1k the miss is 0.1k/N, which looks like an α² roll-off. Run on our rendering of his signal it reproduces all six of his published offsets within 0.035 dB; with exact shifts it is flat | his published offsets (estimate − theory, relative to α = 0): −0.06, −0.28, −0.63 dB (nc), +0.02, −0.06, −0.27 dB (conj); simulated: −0.07, −0.29, −0.66 (nc), 0.00, −0.07, −0.28 dB (conj) | `test_spooner::test_his_fsm_level_depends_on_alpha`, `test_his_fsm_shifts_by_whole_bins` |

**Done well.**

- His data reproduce.
- The gallery's stated parameters hold: the blind rate is right for all 36 textbook signals, and
  the carriers match.
- The EV-DO capture's 1025/1024 offset is one he also reports.
- His commP25ssca findings are reproduced in full through its source.
- His estimator-pitfall posts are the checklist this project tests against.

Held by `test_spooner::test_gallery_rates`, `test_gallery_carriers` and
`test_evdo_capture_runs_fast_by_1025_over_1024`.

## Ours: errata the comparisons found in this toolbox

Each was fixed, and is held by a test, unless marked open. "Root-caused" rows were analysed by independent peers (2026-10-21) and audited here.

| found by | erratum | correction |
|---|---|---|
| the field (libcsp's sharper SSCA) | our SSCA scalloped off the grid: −0.6 dB, coherence 0.76 against the theory's 0.90 | `ssca(pad=…)`; `search` samples α every 1/(2N) (+1.5 dB of detection statistic half a cell off) |
| the field (padding) | Spooner's chirp train read at its 637th harmonic: identical pulses make every harmonic equally strong | `blind.lag_period` and `blind.complete_comb` (the rate right to 10⁻⁸; GSM's TDMA frame is not mistaken for a comb) |
| the field | `lag_search` never ran on an accelerator (float64 on MPS) | fixed |
| our own harness | a ±½-cell bucket made Fast-SC look 0.3 dB low; a 5-cell, 1-seed band made the SSCA's coherence look 5% low | corrected before anything was published |
| Antoni's CPS_W | our slices gave no error bars | `scf_slice(…, err=True)`, `scf.welch_variance`, measured calibrated |
| Buzzoni's CMSfun | our CMS was not equalised for the window (13% low at 0.6 of a bin) | `cms(equalise=True)`, within 0.006 of the theory |
| Markowski's mksig | our blind estimates assumed one signal and named a mixing product (0.1140625) as the carrier of two BPSK | `blind.carriers`; `estimates(…)["signals"]` |
| Spooner's gallery | rect SQPSK's carrier, 8PSK's line at Nyquist, the phase-coded radar's comb, OFDM's and SRRC SQPSK's rates, WCDMA's chip rate above fs/2 | fixed (`tests/test_blind.py`) |
| an independent architecture review | `fam_image` claimed never to build the full plane, but `_fam_blocks` collected every block in a list before returning | a real generator: peak memory at the visualizer's largest FAM (N = 2^18, 256 channels) 1.83 → 1.06 GB |
| an independent architecture review | `cyclic_autocorrelation` and `cyclic_mean` crashed on real float32 input (what `read_tim` returns for a real file) and on complex128 | `_util.as_signal` at their entry (`tests/test_devices.py`) |
| Antoni's Fast_SC (root-caused) | our coherence on steep spectra read 5–9% under the pointwise theory, his about 4%. Most of it is no bias: an estimator at Δf converges to the theory through its own kernels (`theory.expected_coherence`), and ours is within 0.002 (on grid) and 0.015 (off grid) of that; the rest is the resolution, Δf·T. Two real mismatches were in it: the PSD denominators averaged frames uniformly where the numerator weights them, and interpolated by a chord. His off-grid 0.953 is 0.055 above what his resolution can give: errors that cancel | frame weights matched, cubic interpolation (`scf._psd_at`); the validation compares with both theories (`test_antoni::test_fast_sc_planes`, `test_field::test_coherence`) |
| April's scene (root-caused) | the conjugate search "missed" 2f₂ − 1/T₂: it was found, then cut by a cap of 24 peaks (the scene has 66 over the threshold, all true) | every peak over the threshold reported, each confirmed at p_fa over all confirmed (Bonferroni: per-peak p_fa let a heavy-tailed fluke through) (`test_detect::test_every_feature_over_the_threshold_is_reported`) |
| April's scene (root-caused) | a weaker second signal, or one first showing at another order, was not listed: an off-lattice line is not by itself a signal (pilots, frames, codes make them) | `blind.candidates`: further signals as hypotheses with evidence (their own line and rate lattice), apart from the proven `signals`; originally GSM's TDMA structure yielded two false candidates, later tightened to ≥2 odd lattice hits (open for online GSM re-check below) (`test_blind::test_candidates_beyond_what_is_proven`) |
| Spooner's gallery (root-caused) | `Detection.f` was the argmax of the statistic on the α line alone; at high \|α\| that line covers only an arc 1 − \|α\| of f, all sinc² tail (the theory there at 1–2% of its peak) | the strongest significant cell on the line and its aliases α ± 1 (S^(α±1)(g) = S^α(g ± ½)): median 0.99 of the peak, worst 0.92 (`test_detect::test_detection_f_is_where_the_feature_is_strongest`) |
| root-cause analysis of the FAM's off-grid level | **our `fam` and `ssca` rounded the record down to a power of two**, the slip recorded against phwl and PySDR (LE-1, PY-3): given 2^16 samples, both used 2^15 | all of the record (`scf.smooth_len`), and α sampled twice as finely by default (`pad=2`; the FAM gained it): off the grid the FAM reads −0.01 dB (was −0.25), the SSCA −0.10 (−0.61 unpadded) |
| root-cause analysis of the lag search | a spectral line kept R⁰(τ) from decaying, so no lag was past the main lobe: OFDM with a pilot tone went unseen | the record's own sine waves subtracted first (`test_detect::test_lag_search_sees_past_a_spectral_line`); the blind rate reads the lag domain on the unfiltered record (a tone's few-bin bandpass left numerical dust that read as lines) |
| root-cause analysis of the error bars | the documented "+21% / +7% at a feature, the fourth-order part" was a lucky draw of 24 / 16 records, and of the wrong sign: over 256 records the Gaussian bar overstates PSK's spread (0.81 at 1/T, 0.91 at α = 0.2), since its fourth cumulant is negative (κ = −2); it understated it by 63% only at an improper signal's cells where 2f is a conjugate cycle frequency | the improper pairing added (those cells now 0.90); `err="jackknife"`, model-free, reads 1.00 and 1.05; tests on 256 records (`test_theory::test_slice_error_bars_are_calibrated`) |
| uncapping the search | with every peak reported, GSM's TDMA lines included one at its symbol rate / 12, and the rate family took it as the fundamental | a fundamental needs its comb: half of its multiples detected (GSM reads 270.833 kHz again) |
| root-cause analysis of the estimator API | estimators took options in different orders and names (`nfft`, `nchan`), returned tuples, dicts and planes with axes of different dtypes and devices, converted input in some places only, and the visualizer re-implemented and imported private parts | `cyclo.registry`: one contract, input converted at the boundary, `Slice` / `Spectrum` / `SearchResult`, exact float64 axes, a registry with display views the visualizer uses; source-key collisions refused; the server an extra; lint in CI |
| holistic review pass | `theory.cyclic_cumulant` ignored phase noise (`a.pn`), returning noiseless cumulants when `n ≠ 2m` or after post-filters; `_accumulate` and `_pn_lines` still summed aliases under phase noise when `alias=0` | `cyclic_cumulant` returns `0j` when `n ≠ 2m` and `None` when post-filtered or non-zero-lag under phase noise; `alias=0` respected (`tests/test_phase_noise.py`) |
| holistic review pass | `fast_sc_image` / `fast_sc_guide` omitted the `conj=True` self-pair (`f = 0`, variance `2μ`), causing H₀ guide exceedances on conjugate bandlimited noise at p_fa = 10⁻³ | conjugate self-pairs counted with `2μ` in `fast_sc_image` / `fast_sc_guide` (`test_fastsc::test_fast_sc_guide_is_calibrated`) |
| holistic review pass | `cyclic_cumulants` defaulted `zero_mean=True`, dropping odd-order partitions on non-zero-mean signals like OOK (>100% error); `theory.expected(…, alpha=0)` used the Welch line kernel even for `kernel="ssca"` and `float()` on complex `R_w(δ)` | `zero_mean=None` auto-detects first-order lines via `find_lines`; `expected` uses SSCA's `W(df)·e^{i2πdf·c}/w[c]` and complex `R_w(δ)` (`tests/test_theory.py`) |
| holistic review pass | `cyclo_viz` live FAM rounded its frame count down to a power of two on all devices, stale HOS frames lingered across scene changes, `/static/*` lacked cache control, and frontend `frame(now, dt)` read timestamp `now` as `dt` in `CycleProfile`, `Probe`, and `Moments` | live FAM uses `scf.smooth_len` on CPU/CUDA (and intentional power-of-two `Pf` + `pad=1` on MPS to avoid 200–500 ms Metal non-pow2 shader stalls); streaming `CAFStream` (NC + Conj) and `ProbeStream` moved into `cyclo`; stale HOS cleared on configure; `_CachedStatic` sets `no-cache` (ETag/304) in dev and `public, max-age=3600` in prod; frontend `frame(_now, dt)` fixed |
| performance & adversarial audit | `fam_image` FFT'd channel pairs outside `alpha_range`, scattered conjugate profiles twice, synced GPU→CPU via `float()` and 8–16 boolean masks per block; `hos()` ran a redundant 32k conjugate SSCA inside `blind.candidates` while holding the single `TORCH` lock (1.64 s UI freeze); `select()` hit a 639 ms cold Metal compile; `docs/errata.md` had an inverted dB sign in SP-2 and a stale "+7%" note in Antoni's `CPS_W` | `_fam_blocks` filters pairs to `alpha_range` before FFT and `fam_image` uses sentinel-slot `scatter_reduce_` (live tick 120→46 ms on MPS, 215→58 ms on CPU); `blind.candidates` is lazy and reuses `conj_dets`; `hos_worker()` runs lock-free on `HOS_POOL` (0.3 ms on `TORCH`); `select()` runs on CPU under MPS (8 ms); `docs/errata.md` signs, citations, and CPS_W note reconciled (`tests/test_server.py`, `tests/test_engine.py`) |
| Spooner's gallery | **open:** `blind.candidates` now requires ≥2 odd lattice hits and rejects half/quarter subharmonics of listed rates (synthetic mixtures verified), but its effect on Spooner's GSM capture (TDMA framing) remains to be verified online against the fetched `.tim` file | — |
