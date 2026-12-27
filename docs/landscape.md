# The landscape: what exists, what we take from it, where we stand

A tracked registry of the public cyclostationary signal processing (CSP) implementations, data
and theory this toolbox stands on or is measured against. Each entry says what it is, how we know
(compared on data, read the source, or only read the documentation), what we take, and what it
shows us we lack. Last swept: 2026-10.

Two rules. **Nobody is the answer key**, Spooner included: where we disagree with a published
result, the disagreement is settled on first principles and recorded here, in both directions.
**Nothing is redistributed**: external data are fetched on demand by `validation/` and never
committed. [`errata.md`](errata.md) lists every erratum and every credit, resource by resource,
each cited to the line of the version compared and to the test that holds it.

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

**Resolved: his side, in his estimator.** Against the sampled theory, his FSM's level offset grows
with |α|, at conjugate and non-conjugate features alike:

| α | 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| non-conjugate (PSD, 1/T, 2/T, 3/T) | −0.02 dB | +0.04 dB | +0.26 dB | +0.62 dB |
| conjugate (2f_c − 1/T, 2f_c, 2f_c + 1/T) | −0.04 dB | +0.04 dB | +0.25 dB | — |

Our FSM, with his settings on our rendering of his signal, shows +0.005 to +0.015 dB (± 0.05 over
seeds) at every α. The loss depends on the total α alone, not on the feature: non-conjugate and
conjugate features at one α lose alike, and 2f_c − 1/T (α = 0) loses nothing where 2f_c + 1/T
loses 0.27 dB, which rules out his pulse, timing and filters. His own FSM post says how he
estimates: the record "zero-padded by a factor of two", the spectrum shifted "only by multiples
of the discrete frequency" with "the closest discrete shifts". So each feature is evaluated at a
whole-bin separation up to a bin short of α, and attenuated by sinc(N·miss); at N = 2^16 and
α = 0.1k the miss is 0.1k/N, which looks like α². `spooner.his_fsm`, that estimator with the
separation α·2N rounded down, run on our rendering of his signal, reproduces all six of his
losses within 0.035 dB; the same estimate with exact shifts is flat (`fsm_mechanism`,
`test_his_fsm_shifts_by_whole_bins`). Rounding to nearest reproduces five of six; a smooth
sinc(α) factor fits his data equally and parts from it only at α ≥ 0.4 or another N, which his
file does not hold.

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
gives rect BPSK with rate 1/8, where our theory agrees on |C⁰(4,2)| = 2. Both `cyclic_cumulants(..., taus=...)`
and `theory.cyclic_cumulant(..., taus=...)` now evaluate general non-zero lag vectors τ; automated cross-checking
against the post's plotted curves remains a follow-up.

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

## The field, side by side

`python -m validation.field` runs four open implementations **as published** next to ours, on
the same signals, and judges all of them by the exact theory; `pytest validation` holds every
fact below as a bound. The sources are fetched at a pinned commit and verified by SHA-256:
Markowski's libcsp (`7bc924c`, Aug 2026), Leong's FAM (`3c8c17a`, Sep 2026), PySDR's chapter 22
(`63dbadb`, Oct 2026) and Casagrande Hirono's cyclic periodogram (`0775d79`, Feb 2023).
Signals: rect BPSK at noise −10 dB, N = 2^16, on the FFT grid (1/T = 1/8, f_c = 1/16) and off
it (Spooner's 1/T = 0.1, f_c = 0.05, which falls 0.4 cell from a grid line). A level is the
median, over the cells where the theory is within 3 dB of its peak, of estimate over theory,
relative to the same for the estimator's own PSD and averaged over 4 seeds: each tool's scale
convention cancels, and what is left is its bias.

| | libcsp | phwl FAM | PySDR | fchirono | cyclo |
|---|---|---|---|---|---|
| PSD on unit white noise | FSM, TSM, SSCA 0.0 dB; **FAM +16.8 dB** | 0.0 dB | unnormalised | 0.0 dB | 0.0 dB (within 0.04), all five estimators |
| α line of a feature (full plane) | SSCA right; **FAM one line high** (two, off grid) | right | right | — | right |
| level off the grid, single α | FSM −1.2 dB, TSM −0.25 | — | **FSM −7.2 dB** (conj −1.3) | −0.1 dB | within 0.12 dB |
| level off the grid, full plane | SSCA −1.5, FAM −2.7 dB | −0.65 dB | FAM −0.14 dB (at its N = 8192) | — | SSCA −0.10 dB, FAM −0.01, Fast-SC +0.01 (the SSCA unpadded −0.61) |
| coherence in band, on / off grid (theory 0.87 / 0.90; on SSCA cells 0.85 / 0.90) | FSM 0.87 / 0.68; SSCA 0.77 / 0.59 | — | **10³ – 10⁴** | 0.80 / 0.86 | FSM, TSM 0.87 / 0.90; SSCA 0.84 / 0.85, where its resolution (N′ = 64) gives 0.84 / 0.85 |
| white noise: cycle frequencies reported | **20 per record** at 2^14; **crash** at 2^16 | — | — | — | none |
| Spooner's gallery, 12 PSK/QAM/ASK | **crashes on 6**; fixed: 1/T₀ in all, false ones in 3 | — | — | — | only true ones, 1/T₀ in all |
| whole plane, N = 2^16 | SSCA 0.13 s, FAM 0.11 s | FAM 0.12 s (half the record) | FAM 2.5 s | — | SSCA 0.13 s, FAM 0.28 s (all of the record, α sampled 2×; at pad 1: 0.07 s, 0.15 s) |
| blind pipeline, both planes, rect BPSK at 2^16 | report 0.84 s | — | — | — | `search` 1.00 s (padded, null-standardised, confirmed) |

**What each finding comes from** (read in the source, and confirmed by fixing it):

- **libcsp's FAM.** α labels one cell high: `q += 1  # Compensate for asymmetry`, but the kept
  FFT bins already run −P/4 … P/4 − 1 (on white noise the PSD sits in the line labelled +1/N).
  Level 1.5·N′: `Sx *= 3/2*Np/np.sum(A**2)`, where 1/Σa² alone normalises. It keeps the centre
  half of each strip's FFT, ±1/N′, twice the standard ±1/(2N′), so every α also gets an
  estimate from a channel pair that does not cover it; and its α axis divides by the padded
  length N + N′ − L. Off the grid the largest value lands two lines high.
- **libcsp's report pipeline** (`csp`). `binArrays` returns `([], [])` for empty input, which
  `binAlpha` cannot index with: whenever no conjugate candidate passes, it crashes, which happens
  on noise at N ≥ 2^16 and on any signal without conjugate features. Its coherence threshold,
  0.1, does not scale with N: noise maxima reach 0.28 at 2^14, and all 20 reports there are
  false. With the crash fixed, the false reports on the gallery are PSD leakage at α ≈ 0.002 –
  0.007 (past its 5-cell guard) and OOK's carrier line leaking into conjugate α near 2f_c.
- **Whole-bin shifts.** libcsp's `shifts()` and PySDR's `int(alpha*N/2)` evaluate the cyclic
  periodogram at the nearest grid α, seen through the data window's response at the miss (0.4
  bin: −1.2 dB; PySDR truncates, 1.6 bins: −7.2 dB). Shifting in time, by e^{∓iπαn}, is exact at
  any α (ours, and fchirono's).
- **PySDR's coherence** divides the cyclic periodogram by √(X(f+α/2)·X(f−α/2)), the raw
  transform's values, where its text says the PSDs: a coherence is the smoothed SCF over the
  square root of the two smoothed PSDs (`np.abs(X)**2`, smoothed and decimated alike).
- **Power-of-two frame counts.** phwl's and PySDR's FAMs round the number of frames down to a
  power of two: 2^15 of our 2^16 samples, 2^13 of PySDR's own 2^14, so half the record is
  discarded whenever the count falls just short.
- **fchirono.** `np.linspace(n_start, n_start + Ndft, Ndft)` includes its end, so every block's
  time axis is stretched by Ndft/(Ndft − 1): −0.1 dB, and −0.03 in coherence (fixed, 0.0 dB and
  0.83 / 0.88; what remains is its rectangular window's leakage into the PSDs). The file is also
  a demo that runs on import and needs matplotlib < 3.9; we load its two functions only.
- **Credit where due.** libcsp's FSM, TSM and SSCA and phwl's FAM are calibrated. libcsp's
  SSCA, with a rectangular time window, resolves α more sharply than ours (neighbouring lines at
  −17 dB against our Hamming's −3.5 dB), at the price of −13 dB sidelobes and more scalloping.

**What it showed us about ourselves.** Off the grid, our SSCA read −0.6 dB, its coherence 0.76
against the theory's 0.90: the Hamming time window's scalloping, a cell's worth of α-resolution
between grid lines. `ssca(pad=2)` samples α every 1/(2N) at the same resolution, and `search`
now uses it: half a cell off, the detection statistic gains 1.5 dB (66.6 → 94.9, averaged over
6 seeds). The null variance is the same smooth function between grid lines (equal to 1e-4 on
them, Exp(1) between). The Bonferroni count includes every padded cell, which costs ln 2 in
threshold (0.14 dB). Counting only N·N′ independent cells would meet p_fa = 0.2 almost exactly
(0.19 and 0.20 in 150 noise records), no longer a bound once the cells approach the continuous
maximum over α. A first measurement here was wrong too: Fast-SC seemed 0.3 dB low on noise
because its α grid is 4× finer than its resolution, and a bucket of ±½ cell mixed in
neighbouring samples. Its α = 0 line reads 1.001.

**And what root-cause analysis showed later.** Our own FAM and SSCA rounded the record down to a
power of two, the slip recorded against phwl's and PySDR's FAMs: given exactly 2^16 samples, each
used 2^15. Its symptom was the FAM's −0.25 dB off the grid, which with all of the record and no
padding would have been −0.56 (0.4 of a cell); both now use the whole record (a length whose other
factors are 2, 3, 5) and sample α twice as finely by default, the FAM −0.01 dB off the grid. The
timings above are with that work done; the earlier ones, 0.06 s each, were with half the record.

**What padding then showed about the rate.** With the finer grid, Spooner's chirp train read
its rate as 0.1555, the 637th harmonic of its PRF. It had passed before by luck. An LFM radar's
pulses are identical, so every harmonic k/PRI up to the bandwidth is present, all of coherence
≈ 1, and which one is strongest is chance; its lines, four cells apart, also read as one mountain
to the peak search. Three readings were tried; two are rejected and recorded here:

- Teeth and gaps in the coherence profile: the max over f fills the gaps.
- The profile's own periodicity: rect pulses give peak/median ratios of 14–23 from their 0.1
  spacing's harmonics, and the SSCA's 1/N′ strips leave their own trace.
- The lag domain, adopted. Identical pulses correlate a whole period later, and that lag
  product's lines are all multiples of the repetition rate. `lag_period` fits it by least
  squares, assigning each line upward against the lines below it; it needs at least four lines
  and a lag that is a whole number of periods, which rules out CPM, whose lag products carry
  tones at h/(2T).

`rate_candidates` then takes a strongest feature that is an integer multiple of that rate as a
harmonic of it, but only if the comb is there all the way up (`complete_comb`). GSM's capture
showed why: its symbol rate is its TDMA frame rate's 1250th harmonic, with the frame's lines
clustered at 0 and about the clock. The chirp's rate is now right to 10⁻⁸; random waveforms
repeated whole are read at their period for every one tried; GSM keeps its 0.7 ppm.

Two more hypotheses were tested and rejected along the way:

- That the null variance underestimates cells beside a stopband by ignoring the time window's
  power response |G|². Exactly it does include it, but the strip product's correlation is far
  shorter than the window, and the brick-wall-band test keeps mean |Z|²/V at 0.9–1.0 either way.
- That excluding cells below the variance floor would keep detections' f in band. It changes
  nothing measurable: for a deterministic periodic waveform the SSCA's f placement can still put
  a component outside the band, in about a dozen detections across three records (a known
  limitation of `Detection.f`).

Along the way, `lag_search` turned out never to have run on an accelerator; its PSD was in float64
on MPS. It now runs there too.

### Markowski's companion: its signal generator, its lessons, and Spooner's figure of them

The [companion page](https://udel.edu/~mm/csp/)'s tarball (`cspCode.tar.bz2`, 14 Aug 2026) is
byte-identical, file by file, to the pinned commit `7bc924c`, so every libcsp finding above holds
for it too. Spooner's [post on the companion](https://cyclostationary.blog/2026/08/13/csp-community-spotlight-gold-star/)
(13 Aug 2026) shows its figures and reports no check of them. Its signal generator `mksig.py` and
its lesson script `blog` are now pinned and run as well (`validation/field.py`, section 6).

| | finding |
|---|---|
| Spooner's Figure 3, the lesson script's "PSD Comparison" | The FAM, SSCA and TSM curves agree (−0.69, −0.66, −0.28 dB against the theory). But the plotted FAM curve averages **63 α cells** at each of its frequencies: `scfFilter(…, alpha0=0)` keeps every cell within 1/(2N′²) of α = 0, and `prepPsd` averages them. One is the FAM's α = 0 line, at +16.5 dB (1.5·N′); without it the plotted curve still reads −2.7 dB, the estimation noise of the rest. The curves meet by that arithmetic, and the FAM's level stands as above. |
| mksig's BPSK | The signal it says it is: our TSM reads it within 0.02 dB of the theory of rect BPSK at 10 dB. |
| mksig's rates | Each symbol is `int(fs/baud)` samples long: asked for 0.3 it makes 1/3, asked for 0.07 it makes 1/14, silently. Our blind estimate reads what it made. |
| the lesson script's rate | It sets `c['bps'] = 1/T0`, a key mkSig never reads (it reads `'baud'`), so every lesson runs at mksig's default 0.1. That is harmless at its T0 = 10, but its "align the FFT bins: T0 = 8" toggle would change only the carrier. |
| mksig's two-BPSK demo (after April, 1991: 1/16 at 3.3/32, 1/32 at 4/32) | Its comment says the second BPSK has "double symbol rate"; its code gives it half. libcsp's report lists 20 cycle frequencies, all true; our search 48, all true. |

**What it showed us about ourselves.** Our blind estimates named one carrier for April's two
BPSK, 0.1140625, which is (f₁ + f₂)/2 and belongs to neither. Two constant-envelope BPSK's x² is
two tones, and their x⁴ is strongest at the sum of those tones, the mixing product 6x₁²x₂², six
times either signal's own 4f line. Taken as one signal's, it puts the carrier midway. Two RRC BPSK
(or QPSK) of equal power fail the other way: their two lines are taken as one signal's mirror pair.

`blind.carriers` now tells one signal's lines from another's by the rate families. One signal's
lines of one power sit on its own lattice nf₀ + k/(2T), to within a fortieth of R (GSM's capture
is 0.16% off its own), while April's two x² lines are 0.04375 apart, no multiple of 1/64. Where the
one-signal choice was such a mixture, each line is a carrier. `estimates` returns them all
(`signals`), each with the rate read from its own lattice, because the non-conjugate families
nest: 1/16 = 2/32 shows as one family. Every one of Spooner's 43 signals and captures gets exactly
the carrier it got before. The visualizer numbers each detection by its signal (`#2·2f₀+1/T`) and
names the others beside the fingerprint, which is the first signal's.

Then root-caused (2026-10-21, by independent peers, audited here):

- The conjugate search had not missed 2f₂ − 1/T₂: it found it, and a cap of 24 peaks cut it (the
  scene has 66 over the threshold, all true; ranked by coherence, the other signal's PSD lowers
  this one's to 0.69). Every peak over the threshold is now reported, each confirmed at p_fa over
  all the peaks confirmed: per-peak, a heavy-tailed scene let one fluke through.
- A weaker signal, or one first showing at another order, is offered by `blind.candidates`:
  a line no listed signal explains, with a carrier line and a rate lattice of its own, or a cross
  term whose new member shows at its own order (QPSK's x⁴ line under BPSK's x⁴ self-noise, found
  through their x⁸ product). They are hypotheses with their evidence, apart from the proven
  `signals`: on Spooner's 43 records only GSM gets any (two, from its TDMA framing, which makes
  lines of other periodicities on combs of their own). "Any off-lattice line is a signal" stays
  rejected.

## Antoni's MATLAB, run as published

`python -m validation.antoni` runs J. Antoni's own code, `Fast_SC.m` (File Exchange 60561, 2016)
and `CPS_W.m` / `SCoh_W.m` (48909, 2014), both BSD-licensed and pinned by SHA-256, in GNU Octave
next to ours, and judges both by the exact theory; `pytest validation` holds each fact below.
Octave is not MATLAB in two places this code touches, and both are restored to MATLAB's
documented behaviour by stand-ins put first on the path, with nothing of his edited. Octave's
`hanning` keeps the zero end points (MATLAB's `hann`: `hanning(4)` is 0, 0.75, 0.75, 0 there and
0.35, 0.90, 0.90, 0.35 in MATLAB), so his code run unmodified in Octave silently uses another
window. And `xcorr` lives in Octave's signal package.

Fast_SC keeps positive frequencies only, so its scenes are real: x = (z + z*)/2 of a complex
scene plus real noise, whose theory stays exact. They are Antoni's own demo (a resonance's noise
amplitude-modulated by 1 + sin(2πf₀t), f₀ = 0.01, about 0 dB SNR) and rect BPSK on a real
carrier, on and off the FFT grid. Levels are band medians against the theory as in the field
comparison, over 4 seeds; N = 2^15.

| | Fast_SC (Antoni) | fast_sc (ours) |
|---|---|---|
| PSD on unit white noise, α_max ≤ Fs/4 | +0.09 dB | −0.05 dB |
| the same, α_max > Fs/4 (hop of one sample) | **−2.92 dB** (+0.09 with one line fixed) | −0.05 dB |
| Antoni's demo, α = f₀: level, coherence (theory 0.69) | −0.28 dB, 0.66 | −0.00 dB, 0.68 |
| Antoni's demo, α = 2f₀: level, coherence (theory 0.24) | **−1.58 dB, 0.17** | +0.04 dB, 0.24 |
| real BPSK, 1/T on / off grid: level | −0.27 / −0.33 dB | −0.11 / −0.11 dB |
| real BPSK, 2f_c on / off grid | **no cells**: outside its plane | +0.00 / −0.06 dB, coherence within 0.015 |
| real BPSK, 1/T on / off grid: coherence (theory 0.94 / 0.96; at Nw = 128's resolution 0.905 / 0.896) | 0.91 / **0.95** | 0.90 / 0.88 |
| time, N = 2^16, Nw 256, α ≤ 0.05; N = 2^15, Nw 128, α ≤ 0.35 | 0.60 s; 6.6 s (Octave) | 0.10 s; 0.14 s |

| | CPS_W, SCoh_W (Antoni) | scf_slice (ours) |
|---|---|---|
| PSD on unit complex white noise | −0.01 dB | +0.01 dB |
| complex rect BPSK, on / off grid: nc level, conj level | +0.07 / +0.06, −0.01 / +0.00 dB | +0.06 / +0.07, +0.00 / −0.02 dB |
| coherence (theory 0.959 / 0.967) | 0.955 / 0.961 | 0.954 / 0.961 |
| error bars: spread over 16 records ÷ the Gaussian V·S⁰S⁰, no feature / at 1/T | 0.97 / 1.07 | 0.98 / 1.07 |

**What each finding comes from** (read in the source, and confirmed by fixing it):

- **Fast_SC at α_max > Fs/4 reads every level 3 dB low.** The hop is then one sample, and its
  calibration adds the scanning window's image one cyclic sampling rate away (`W = W1 + W2`). A
  sampled window's response is periodic, so at Fa = Fs that image *is* the main lobe, counted
  twice. With `W = W1 + W2*(Fa < Fs)` it reads +0.09 dB, as at every other hop.
- **Its +0.09 dB elsewhere.** The scanning window mirrors w² about the window's first maximum,
  w²(I_w) + 2Σ_{j<I_w} w²(j). For an even-length window (all Fast_SC accepts) that drops one peak
  sample of Σw²: predicted +0.091 dB at Nw = 128, +0.045 at 256; measured +0.088.
- **Its off-grid scalloping.** Its α grid is 1/(K·R) (with K = ⌊(N − Nw)/R⌋ + 1), not 1/N,
  with no taper over frames and no padding. On our recreation of Antoni's demo (N = 2^15, Nw = 256,
  R = 10, K = 3252), 2f₀ = 0.02 falls 0.40 of a cell off bin q = 650: sinc(0.4) predicts −1.21 dB
  (40-seed bin expectation −1.21 dB); at coherence 0.24, single-cell argmax hopped to bin 652 on
  seed 3, giving −1.58 dB over 4 seeds. The same scalloping takes its coherence on real BPSK from
  0.95 at N = 2^15, where α happens to sit on its grid, to 0.86 at N = 2^17.
- **No cells for a real carrier's features.** Although real signals satisfy symmetric reflection
  S^α(f_sym) = S^α(−f_sym), Fast_SC indexes spectral frequency by the lower correlated component
  f_low = f_sym − α/2 and keeps only f_low ≥ 0 (f_sym ≥ α/2), so it never computes |f_sym| < α/2
  where a real carrier's 2f_c + k/T features peak (correlating +f_c with −f_c). Its per-Hz density
  scaling also divides by Fs (L319), so Fs = 1000 Hz differs from normalized Fs = 1 by 1000×.
- **CPS_W is correct**, and so is its confidence interval. Our TSM slice and it agree to a few
  hundredths of a dB and a few thousandths in coherence. Its variance-reduction factor predicts
  the spread of its estimates (0.97 at a featureless α, 16 records).

**What it showed us about ourselves.**

- *Error bars.* Our slices gave none. `scf_slice(…, err=True)` now returns each cell's standard
  error from Welch's variance-reduction factor (`scf.welch_variance`, the same factor CPS_W
  reports), measured calibrated: 1.00–1.01 on Gaussian noise at any overlap, and 0.98 beside
  CPS_W's 0.97 here. At a feature both are Gaussian error bars: over 256 records the Gaussian bar
  slightly overstates PSK's spread (0.81–0.91, since its fourth cumulant is negative) and only
  understated it at an improper signal's cells where 2f is a conjugate cycle frequency (now fixed
  by adding the improper pairing; `err="jackknife"` provides model-free bars at 1.00–1.08).
- *Coherence on steep spectra: root-caused, and not what it seemed.* At Nw = 128 on real rect
  BPSK's sinc² shoulders ours read 5–9% under the pointwise theory, Fast_SC about 4%, and we
  recorded his as the more accurate. An estimator at resolution Δf converges, though, to the theory
  seen through its own kernels: its smoothed S^α over the PSDs smoothed by |W|² at the two
  components (`theory.expected_coherence`, which the unit tests already held every FAM cell to).
  Against that, ours is within 0.002 on the grid and 0.015 off it; the rest of the distance from the
  pointwise theory is the resolution, Δf·T, and shrinks with Nw. Two real mismatches were inside
  it and are fixed: the PSD denominators averaged frames uniformly where the numerator weights
  them, and were interpolated by a chord, which lies above a convex PSD. Fast_SC matches its
  resolution on the grid (0.906 against 0.905) and off it reads 0.953, 0.055 above what a
  128-channel strip can give in expectation: nearer the pointwise value through errors that
  cancel (its untapered α grid, its strip blending), not a higher accuracy. Deconvolving our
  denominators toward the pointwise PSD was tried and rejected: it reads nearer the pointwise
  value, but breaks |C| ≤ 1 (1.33 at a sinc² null).

### Buzzoni's cyclic modulation spectrum

`CMSfun.m` (File Exchange 71457, M. Buzzoni, 2019, BSD), after Antoni (2009). Its Download asks
for a MathWorks sign-in, but File Exchange's public file viewer, the page's "Open in new tab",
serves every file and lists its SHA-256. `validation/fetch.py` reads it through the same requests
a browser makes there and pins each file by that digest. It is Octave code (`endfor`, which
MATLAB rejects), so it runs in its own environment with no stand-ins. The scene is his own demo,
built in our theory: impacts at 10 Hz (fs = 25600) with zero-mean random amplitudes, each ringing
a 4000 Hz resonance with ζ = 0.05, in real noise at −16 dB (and at 0 dB, to separate bias from
noise), with his settings (Nwin 500, overlap 0.75, cyclic modulation coherence). Four seeds.

| SNR | harmonic | CMSfun: line, coherence | cms (ours): line, coherence | theory |
|---|---|---|---|---|
| −16 dB | 10 / 20 / 30 Hz | 0, 0, **−1**; 0.277, 0.276, 0.254 | 0, 0, 0; 0.280, 0.291, 0.290 | 0.291, 0.291, 0.290 |
| 0 dB | 10 / 20 / 30 Hz | 0, 0, **−1**; 0.925, **0.881, 0.812** | 0, 0, 0; 0.940, 0.939, 0.936 | 0.942 |

- **Its α axis is scaled by (K·R)/N.** It builds its time vector as if its K frames tiled the
  record, L/K apart, but they are R apart, so the k-th bin, at k/(K·R), is labelled k/L. That is
  ×0.99659 at his demo's settings, measured exactly (×0.99854 where predicted 0.99854). The error
  grows with α: his demo's 30 Hz harmonic is booked a line low. (Its f axis is also one bin
  shorter than its rows.)
- **Its coherence is not equalised for the window**, and neither was ours. A band's envelope sees
  the feature at α through the window's power response R_w(α), so the plain CMS reads low as α
  nears Δf: 0.81 at 30 Hz, 0.6 of a bin, against the theory's 0.94.
- **Its level is a tone-amplitude correction** (`ACF = 4`, over Nwin, not Σw²), and the spectrum
  is a sum over frames, not a mean. So only the coherence form is calibrated.

**What it showed us about ourselves.** Our `cms` had the same bias. It now divides each α by
|R_w(α)|/R_w(0) while that is at least ½, the equalisation of Fast-SC's centre strip, of which
the CMS is the unequalised form. On his demo it now matches the theory within 0.006 at 0 dB, and
within 0.011 at −16 dB.

## MATLAB's commP25ssca, through its published source

`python -m validation.dacosta`. MATLAB's Communications Toolbox ships `commP25ssca.m` as an example
helper with its [P25 spectrum-sensing example](https://www.mathworks.com/help/comm/ug/p25-spectrum-sensing-with-synthesized-and-captured-data.html).
It is proprietary licensed source (not publicly published) and is not run here. Its help text, as
[Spooner quotes it](https://cyclostationary.blog/2019/01/14/matlabs-ssca-commp25ssca-m/), says it
"is written according to (1) Figure 3 and Figure 5 of" E. L. Da Costa's NPS thesis (1996) and
"(2) Section 3.2 of" April (1994), and the example cites the thesis for its implementation. The
thesis prints that SSCA in full, as AUTOSSCA (Appendix C). The Internet Archive holds a
[scan with OCR text](https://archive.org/details/detectionndident109458241) ("approved for public
release; distribution is unlimited", copyright reserved by its owner). `validation/fetch.py` pins
the text by SHA-256. `validation/dacosta.py` keeps its code lines and corrects the OCR's misreadings
(`l` for `1`, `{` for `(`, a dropped `;`), each checked against the scan, and rounds the one
fractional subscript that Octave and today's MATLAB refuse. The listing then runs in Octave as
printed, and with one line changed at a time.

Spooner found commP25ssca reporting false cycle frequencies: 0.25, 0.5 and 0.75 on white noise;
on rect BPSK of rate 1/9 also 0.1389 and 0.3611, which are 1/4 ∓ 1/9; and a set that changes with
df. The listing reproduces every one. Here α is read within |α| ≤ ½, where 0.75 is −0.25:

| | as printed | L = 1 | x*(n) centred | both fixed | cyclo `ssca` |
|---|---|---|---|---|---|
| white noise, df = 1/16: lines holding no feature, dB over the plane's floor | **±1/4: 9.9; ½: 8.6** | none over 3.9 | **±1/4: 10.9; ½: 9.2** | none over 3.8 | none over 3.8 |
| the same: the PSD over the floor | 14.2 dB | 10.0 dB | 20.1 dB | 20.9 dB | 20.9 dB |
| white noise, df = 1/32: k/8 lines standing above every other line | **7 of 8** | | | | 0 of 8 |
| white noise, the P25 example's own call (2^14 samples, df = 1/64): k/16 lines | 1.2 dB over the floor; 2 of 16 above every other line | | | | 0 of 16 |
| rect BPSK, 1/T = 1/9: 1/4 − 1/9, 1/4, 1/4 + 1/9, dB over the floor | **10.4, 9.2, 11.5** | 1.5, 1.5, 0.0 | | −0.1, 2.6, 1.2 | 0.2, 2.3, 1.3 |
| the same at N′ = 64, against the theory: 1/T level; PSD shape error | +0.17; 0.37 dB | +0.41; **1.56 dB** | −0.17; 0.20 dB | −0.19; 0.18 dB | −0.13; 0.18 dB |

**What each finding comes from** (read in the listing, and confirmed by changing that line):

- **Decimation and hold make the false cycle frequencies.** The channelizer advances
  L = N′/4 samples per frame (`L=Np/4`), and each demodulate is held for L samples
  ("replication") before it multiplies x*(n). A held sequence carries images at multiples of
  1/L, so every feature, α = 0 among them, reappears at α + k/L: k/4 at df = 1/16, k/8 at 1/32,
  k/16 at the P25 example's 1/64. On BPSK the images rival the feature they copy: 1/4 + 1/9 reads
  −0.5 dB against the PSD, the true 1/9 −0.7 dB. With `L=1` they are gone, as Zack Pyatt
  previously diagnosed in the comments on Spooner's 2019 post (citing April §3.1): "If you modify
  commP25ssca to set L = 1 the false cycle frequencies disappear." At the example's own call, 2^14
  samples, the plane is noisy enough that on noise only 2 of its 16 image lines stand out; with a
  signal present, its features' images are as strong as theirs.
- **x*(n) is taken at the start of each frame, not its centre.** Lag 0 then falls on the Hamming
  taper's end, 0.08, and the estimate is the cyclic correlation weighted by the window shifted by
  half its length. On white noise the PSD stands lower over the plane's floor by exactly
  a(start)/a(centre): 10.9 dB at L = 1 and 5.9 dB at L = 4 (the mean over the four held
  samples), both as predicted to 0.1 dB. It also interacts strongly with DC-1: sitting on Hamming's
  steep flank boosts the ±1/4 decimation image relative to the PSD by 5.02 dB (−4.18 dB frame-start
  vs. −9.20 dB centred at df = 1/16, L = 4), providing an output-only signature for DC-2. On a
  broadband spectrum it bends the shape: 1.56 dB median error at L = 1, against 0.18. The listing as
  printed reads 0.37, because its hold averages the taper over L samples, so the first defect partly
  hides the second. Centring x*(n) alone leaves the false lines as they are.
- **With both fixed it is our SSCA:** the PSD's margin, the level of 1/T and the shape agree
  within 0.1 dB.
- Its output is |S|, unnormalised (`M=abs(XF2)`), on an (N′ + 1) × (2N + 1) grid whose rows
  round f to 1/N′, so only relative levels carry meaning.

**What this says about commP25ssca.** The listing reproduces every false cycle frequency Spooner
reported, at his settings, and the decimation explains them; that L = 1 removes them from
commP25ssca as well is consistent with it. Whether commP25ssca also takes x*(n) at the frame's
start cannot be checked without inspecting licensed source (or measuring its ±1/4-to-PSD ratio
against the 5.0 dB interaction gap). Zack Pyatt, who based his own C++ port partly on it, later
wrote that "L > 1 is the only thing 'wrong' with the Matlab code": either MathWorks centred it, or
the shift was never tested for. It stays open.

**Lineage.** The thesis's AUTOFAM (Appendix B) is the field's FAM too. PySDR's FAM cites the
thesis and copies its comments word for word; phwl's, by way of avian2's, keeps its variable
names (`XF1`, `XD`, `XF2`). The half-record slip in both is not his. AUTOFAM sizes its frame count
from the requested dα with `nextpow2`, rounding up and zero-padding; the ports take it from the
record and round down.

**What it showed us about ourselves.** Our `ssca` computes each demodulate at every sample and
multiplies it by x*(n) at the window's centre, so neither defect is in it; its docstring now says
why both matter.

## Registry

Legend for *how we know*: **compared** = run against our results on data; **source** = read the
code; **docs** = read only the documentation or paper.

### Implementations

| what | language, licence | scope | how we know | what we take / where we stand |
|---|---|---|---|---|
| [CSP Blog](https://cyclostationary.blog) (C. M. Spooner) | MATLAB snippets, data | theory, FSM/TSM/SSCA, cyclic cumulants, blind CSP, datasets | **compared** | The verification data and galleries above. His posts on estimator pitfalls are a checklist we test against. His code is mostly unpublished. |
| [MATLAB `commP25ssca.m`](https://cyclostationary.blog/2019/01/14/matlabs-ssca-commp25ssca-m/) | proprietary MATLAB (Comms Toolbox), not publicly published | SSCA | **compared** through its published source, Da Costa's AUTOSSCA, in Octave (above) | Its help text cites Da Costa's thesis. The listing reproduces every false cycle frequency Spooner reported (0.25, 0.5, 0.75 on noise; 1/4 ∓ 1/9 on BPSK): images of each feature at k/L from a decimated, held channelizer, gone at L = 1 (previously noted by Zack Pyatt). The listing also takes x*(n) at each frame's start (6–11 dB of the PSD's margin on noise; 5.0 dB stronger ±1/4 image relative to PSD); whether commP25ssca does is open. Ours has neither. |
| [Da Costa (1996), NPS thesis](https://archive.org/details/detectionndident109458241) | MATLAB listings | FAM, SSCA (auto and cross) | **compared** (AUTOSSCA, as printed, in Octave) | The source of commP25ssca, and of the field's FAM ports (PySDR's cites it; phwl's by way of avian2's). Its OCR text is pinned and its code lines corrected against the scan. |
| [Antoni, Fast_SC](https://www.mathworks.com/matlabcentral/fileexchange/60561-fast_sc-x-nw-alpha_max-fs-opt) | MATLAB, File Exchange | Fast spectral correlation, coherence | **compared** (Octave) | Our `fast_sc` follows the paper (Antoni, Xin & Hamzaoui 2017), with each strip equalised by its window's response R_w(δ) at every offset. His code keeps positive frequencies only (real signals; no cells for a real carrier's features); it reads every level 3 dB low at α_max > Fs/4, and +0.09 dB otherwise (even-window mirror sum); its untapered, unpadded α grid scallops. On steep spectra at coarse resolution neither is more accurate: both match their resolution on the grid, and his off-grid value sits nearer the pointwise theory by cancelling errors (above). |
| [Buzzoni, cyclic modulation spectrum](https://www.mathworks.com/matlabcentral/fileexchange/71457-cyclic-modulation-spectrum) | Octave (`endfor`), File Exchange | CMS, coherence, SES | **compared** (read through File Exchange's public viewer) | Its α axis is scaled by (K·R)/N, and its coherence is not equalised for the window, as ours was not; ours now is (above). |
| [Antoni, cyclic spectral analysis](https://www.mathworks.com/matlabcentral/fileexchange/48909-cyclic-spectral-analysis/) | MATLAB, File Exchange | Welch-type cyclic spectrum and coherence (CPS_W, SCoh_W) | **compared** (Octave) | Correct, and equivalent to our TSM slice to a few hundredths of a dB. Its confidence intervals are calibrated; ours now come the same way (`scf_slice(err=True)`). |
| [Markowski, `libcsp.py`](https://udel.edu/~mm/csp/) | Python/NumPy | SSCA, FAM, TSM, FSM, coherence; `mksig.py` signals; `blog` lessons | **compared** (all of it: the page's tarball is the pinned commit) | "Best effort … not an answer key", in its own words. FSM, TSM, SSCA calibrated; the FAM books α a line high at 1.5·N′ the PSD (Spooner's figure of it averages that away); the report pipeline is uncalibrated (20 false cycle frequencies on noise at 2^14) and crashes on an empty candidate list. mksig makes the signals it says, but rounds rates to whole samples per symbol; its two-BPSK demo led to our multi-signal carriers (side by side, above). |
| [PySDR ch. 22](https://pysdr.org/content/cyclostationary.html) | Python/NumPy (tutorial) | CAF, FSM, TSM, FAM, coherence, conjugate SCF | **compared** | Teaching code, unnormalised; no SSCA, no theory comparison, cumulants "coming soon". The FSM's truncated integer shift loses 7 dB at α = 0.1 (with a [0, 2)-bin miss at any N); the coherence omits smoothing and |X|² (scaling with amplitude); FAM stores |S|² (PY-4). Its examples are good onboarding presets. |
| [fchirono/cyclostationarity_analysis](https://github.com/fchirono/cyclostationarity_analysis) ([docs](https://cyclostationarity-analysis.readthedocs.io/)) | Python | test signals plus a TSM cyclic periodogram and coherence (acoustics) | **compared** | A correct TSM up to a time axis stretched by Ndft/(Ndft − 1) (|sinc(α)| loss: −0.1 dB near α = 0.1, −1.2 dB at 0.4) and a rectangular window's leakage. Overlaps our vibration and impacts scenarios. |
| [phwl/cyclostationary](https://github.com/phwl/cyclostationary) | Python | FAM; S3CA, a sparse-FFT SSCA (Li, …, Spooner, Leong) | **compared** (FAM) | The FAM (Da Costa's AUTOFAM by way of avian2's, as PySDR's is Da Costa's) is calibrated and places features right, but when `N` is omitted (the default) drops up to half the record by rounding frames down to a power of two (callers can pass `N` explicitly). S3CA (Sep 2026) not compared: a speed method for top-κ peaks. |
| [gr-CycloDSP](https://github.com/krono-i2/gr-CycloDSP) ([paper](https://arxiv.org/abs/2405.16911)) | C++/Python, GNU Radio | streaming cyclic cross-correlation (direct method) | docs | No FAM/SSCA; compares to GMSK theory visually. GNU Radio flowgraph integration is a direction we do not cover (`cyclo` provides PyTorch `CAFStream` and `ProbeStream`). |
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
| NPS theses (Carter 1992; Da Costa 1996, compared above) | The classical FAM/SSCA MATLAB code, and the source of MATLAB's commP25ssca and the field's FAM ports. |
| GPGPU and AMD Versal FAM/SSCA papers | Performance targets. No public code. |
| [arXiv 0903.1183](https://arxiv.org/pdf/0903.1183), [arXiv 2003.08359](https://arxiv.org/pdf/2003.08359), [arXiv 1410.7967](https://arxiv.org/pdf/1410.7967) | Fast cycle-frequency detection; SCF images for deep learning; compressive higher-order statistics. |

## Where this leaves the toolbox

**What is unusual here, as far as this sweep found:** no other open tool pairs compositional
signal synthesis with the exact theory *of the sampled signal*, overlaid on every estimator, with
calibrated detection. The comparison with Spooner's own data is the evidence that the sampled
theory matters. Side by side with the four open Python implementations, on the same signals and
by the same theory, ours is the only one that is calibrated in every estimator, places every
feature on its α line on and off the grid, reports nothing on noise and only true features on
the gallery. It is not the fastest: its SSCA matches libcsp's (0.13 s), its FAM takes 2.4× as long
(0.28 against 0.11 s) and its search 1.2× libcsp's report, because each uses all of the record and
samples α twice as finely (the earlier, faster timings came with half the record discarded, a slip
our own root-cause analysis found). The weaknesses the comparisons exposed in ours are fixed or
recorded (`docs/errata.md`). Beside Antoni's own MATLAB, run in Octave, ours is calibrated
where his reads 3 dB low (α_max > Fs/4), reaches the features his plane leaves out, and is
6–48× faster than his code runs in Octave (MATLAB would narrow that), and his Welch estimator's
error bars led to ours. MATLAB's `commP25ssca` is not run (its code is not published), but its
published source, Da Costa's SSCA, run as printed, reproduces every false cycle frequency
Spooner found in it, from a decimated channelizer, and also misaligns x*(n); ours has neither.

**Not better everywhere, and not where we thought.** We had recorded Antoni's Fast_SC as estimating
coherence more accurately than ours on steep spectra at coarse resolution (ours 5–9% low, his
about 4%). Root-caused, that gap is mostly each estimator's resolution: against what a strip of its
channels converges to, ours is within 0.002 on the grid and 0.015 off it, his matches on the grid
and reads 0.055 above it off the grid, by errors that cancel. Neither is the more accurate there;
both are limited by Δf. CPS_W is as correct as our TSM, and libcsp's FSM, TSM and SSCA are right.
Where ours is slower, it says so (the whole-plane timings above).

**From the data to the instrument:** any of the gallery's files (or a capture in `.npy` or raw
complex float32) loads directly via `cyclo.read_tim` / `cyclo.io.parse_signal`, and every synthetic
scene in `CycloViz` exports as a reproducible SigMF v1.2 archive, `.tim`, `.npy`, or `.cf32`. Under
blind analysis (`cyclo.blind.estimates`), the WCDMA capture shows its chip rate as 3.8400 MHz (at
stated fs) without being told it is WCDMA. Its "carrier", by contrast, rests on
a single x⁴ line at λ = 25 (the threshold is 21; 0.1% of the x⁴ power) far from 4× the band
centre: WCDMA's many code channels sum to nearly Gaussian, so the line is significant but not a
carrier. The panel shows each carrier's λ, so a reader can see when one rests on a whisker.

**Gaps closed:** OFDM's cyclic prefix (lag-domain search), lag search past spectral lines (`detect.lag_search` subtracts sine waves first), the rate from conjugate features alone (SRRC SQPSK, 8-VSB), rates read through the band rather than mod 1 (WCDMA's chip rate above fs/2, bands centred on Nyquist), and non-zero-lag cyclic cumulants (`cyclic_cumulants(..., taus=...)` and `theory.cyclic_cumulant(..., taus=...)`).

**Gaps, ranked by value:**

1. FRESH / cyclic Wiener filtering; cyclic beamforming.
2. Pulsed-radar recipes (LFM and phase-coded trains, as in the gallery), with their theory. (Their rate is now read blind from the lag domain; the recipes and theory are still missing.)
3. Angular-domain resampling for machines with varying speed.
4. Open from the comparisons: whether MathWorks' own `commP25ssca` shares its source's x*(n)
   misalignment (not checkable without its code); verifying the tightened `blind.candidates`
   subharmonic/lattice filter against Spooner's GSM capture (TDMA framing lines previously gave two
   false candidates). Closed by root-cause analysis: Fast-SC's coherence on steep spectra
   (resolution, and two mismatches fixed), the conjugate search's "miss" (a cap), the weaker or
   other-order signal (`blind.candidates`), Spooner's FSM drift (his whole-bin shifts). Done:
   Markowski (all of the companion), Leong, PySDR, fchirono, Antoni's Fast_SC and CPS_W and
   Buzzoni's CMS in Octave, and commP25ssca's published source.
5. Larger-scale benchmarks: CSPB.ML subsets and the CWRU bearing data.
6. Theory cost in rare corners: phase noise on CPM with long pseudo-symbol memory (h = 3/8,
   71 correlated lags) takes ~20 s per plane, OFDM at an irrational symbol period ~9 s. Exact,
   and cached per scene (a new seed reuses it), but not interactive the first time. A periodic
   warp on OFDM makes 1312 Bessel-sideband atoms; that scene's theory exceeds the visualizer's
   25 s budget (`theory.budget`), so it shows estimates only and says why. In the property
   fuzzer's random scenes this is common: 7 of 30 need more than 10 s of theory and 5 more than
   120 s (periodic warps, phase noise on many atoms, several sources), and on those the fuzzer
   cannot check the theory at all. Speed is the frontier of the exact theory.
