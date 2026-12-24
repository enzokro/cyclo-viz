# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). The release workflow publishes the section whose
heading matches the tag.

## [Unreleased]

### Added

- Non-zero-lag cyclic cumulants: `cyclic_cumulants(..., taus=...)`, `cumulant(..., taus=...)`,
  `lag_product`, and exact `theory.cyclic_cumulant(..., taus=...)` for general lag vectors τ.
- Streaming and sub-band primitives promoted from `cyclo_viz` into `cyclo`: `CAFStream` (both
  non-conjugate and conjugate), `ProbeStream`, `subband_probe`, and `spectral.demodulate`.
- `cyclo/py.typed` (PEP 561) and `mypy` typechecking in CI.
- Redesigned `cyclo_viz` dashboard: Command & Scene Palette (`⌘K` / `/`) with fuzzy search across
  16 categorized scenes, live detected cycle frequencies, and deterministic shorthand commands
  (`"bpsk snr -5"`, `"add iq"`, `"fast-sc"`); live Agentic Signal Brief with clickable feature
  chips and physics-grounded "Explore Next" actions; Workspace Focus Modes (`Overview`,
  `Bifrequency`, `Time & Probe`) plus single-panel maximize (`⛶`); Undo/Redo (`⌘Z` / `⇧⌘Z`);
  calibrated ±2σ Welch confidence bands and interactive hover tooltips on α-slice and higher-order
  cumulant bars; clickable timing telemetry breakdown; live conjugate CAF streaming; Python and
  JSON scene export.
- One contract for the estimators (`cyclo.registry`): the signal first, the defining arguments
  positionally, every option by keyword; the signal converted at the boundary (real, complex128 or
  NumPy in, 1-D complex64 used); the channel count `nchan` everywhere. `ESTIMATORS` registers them
  with their display views (`image`, `guide`), and the visualizer picks from it. Slices return a
  `Slice`, `psd` a `Spectrum`, `search` a `SearchResult`: each unpacks as the tuple it replaces.
  Old positional options and `nfft=` still work, with a DeprecationWarning.
- `theory.expected` and `theory.expected_coherence`: what an estimator at resolution 1/nchan
  converges to (the exact theory through its own kernels), so validation separates an estimate's
  bias from its resolution.
- `scf_slice(…, err="jackknife")`: model-free error bars, calibrated on average (1.00–1.08).
- `blind.candidates`: further signals the data suggest beyond the proven ones (a weaker one, one at
  another order), each with its evidence; hypotheses, never used to name a detection.
- `fast_sc_image`, `fast_sc_guide`; `detect.match(…, rel=)`; public `spectral.ramp`, `window`,
  `cumsum`, `caf.exp_matrix`, `scf.shifted`; a `viz` extra.
- `validation/spooner.py`: his FSM as his post describes it, which reproduces his α-dependent level.

- `docs/errata.md`: every erratum and credit, resource by resource, cited to the pinned line and
  the test that holds it.
- `blind.carriers`: the carriers of several signals, where one signal assumed names neither. Two
  BPSK's x⁴ is strongest at their mixing product, and two equal signals' lines read as one's
  mirror pair; the rate families tell one signal's lines (on its lattice nf₀ + k/(2T)) from
  another's. `blind.estimates` returns `signals`, each with the rate read from its own lattice
  (non-conjugate families can nest), and the visualizer numbers each detection by its signal.
  Spooner's 43 signals and captures keep exactly their carriers.
- `validation/field.py`, the rest of Markowski's companion: its signal generator (mksig) and its
  lesson script, pinned. Spooner's figure of its FAM PSD is recomputed and explained (63 α cells
  averaged per frequency); mksig's rates are whole samples per symbol; its two-BPSK demo (after
  April, 1991) is run through both pipelines and our blind estimates.
- `validation/dacosta.py`: MATLAB's commP25ssca through its published source, E. L. Da Costa's
  AUTOSSCA (NPS thesis, 1996), read from the Internet Archive's OCR text (pinned by SHA-256; the
  OCR's misreadings corrected line by line against the scan) and run as printed in GNU Octave,
  then with one line changed at a time. It reproduces Spooner's false cycle frequencies and
  traces them to the decimated, held channelizer; its x*(n) taken at each frame's start is a
  second defect. The weekly validation workflow prints the tables.
- `ssca(pad=…)` and `detect.null_variance(pad=…)`: α sampled every 1/(pad·N) at the same
  resolution 1/N, with the null variance as the same smooth function between the grid lines.
- `scf_slice(…, err=True)` returns each cell's standard error, from Welch's variance-reduction
  factor (`scf.welch_variance`, the factor Antoni's CPS_W reports), measured calibrated.
- `validation/antoni.py`: J. Antoni's Fast_SC and CPS_W/SCoh_W (BSD, File Exchange, pinned by
  SHA-256) run as published in GNU Octave beside ours, on real scenes built exactly in our
  theory (his own vibration demo among them), with MATLAB's `hanning` and `xcorr` restored by
  stand-ins; and M. Buzzoni's CMSfun (File Exchange 71457, BSD), whose Download needs a sign-in,
  read file by file through File Exchange's public viewer (`fetch.addon`) and run on his own
  bearing-fault demo. The weekly validation workflow installs Octave and prints the tables.
- `validation/field.py`: Markowski's libcsp, Leong's FAM, PySDR's chapter code and fchirono's
  cyclic periodogram, fetched at pinned commits and run as published beside ours, on the same
  signals, judged by the exact theory: calibration, α placement, level on and off the FFT grid,
  coherence, reports on noise and on Spooner's gallery, speed. `pytest validation` holds each
  cited fact; the weekly workflow prints the tables.

### Changed

- `cyclic_cumulants` defaults to `zero_mean=None`, auto-detecting first-order spectral lines so
  non-zero-mean signals (OOK, AM) automatically subtract their time-varying mean while symmetric
  constellations still skip odd-order partitions.
- `blind.candidates` avoids recomputing `_order_lines`, requires ≥ 2 odd lattice matches, and
  rejects half/quarter subharmonics of listed rates.
- `search` reports every peak over its threshold (a cap of 24 dropped true features in dense
  scenes) and confirms them at p_fa over all the peaks confirmed (Bonferroni).
- `ssca` and `fam` use all of the record (they rounded it down to a power of two, as phwl's and
  PySDR's FAMs do), and sample α twice as finely by default (`pad=2`); `fam` gained `pad`.
- The coherences divide by the PSD weighted over time as their numerators are, interpolated by a
  cubic at the exact components.
- `scf_slice(err=True)` adds an improper signal's second Isserlis pairing; the error bars no longer
  understate BPSK's spread at its improper cells (by 63%).
- `Detection.f` is where the feature is strongest, on its α line or its aliases α ± 1.
- `Plane.alpha` and `.f` are float64 on the CPU for every estimator (`Plane.axes` gives them on a
  device).
- fastapi and uvicorn moved to the `viz` extra; the toolbox needs only torch and NumPy.
- `blind.rate_candidates` takes a family's fundamental only where its comb is there, and reads the
  lag domain on the record unfiltered.
- `build` refuses two sources with one key; `Process.__add__` refuses one id naming two sources.

- `cms` is equalised for its window by default (`equalise=True`): each α divided by the window's
  power response |R_w(α)|/R_w(0) while that is at least ½, as Fast-SC's centre strip is. The plain
  CMS's coherence was 13% low at 0.6 of a bin (Buzzoni's CMSfun is too, validation/antoni.py).
- `search` samples α every 1/(2N) (`pad=2`): a cycle frequency half a cell off the grid keeps
  its detection statistic (1.5 dB lost before). Its Bonferroni count includes the padded cells,
  raising the threshold by ln 2 (0.14 dB), so p_fa stays a bound.
- The `validation` extra adds matplotlib (two of the field's implementations import it).
- `rate_candidates` reads a waveform that repeats whole (identical pulses, as LFM radar) at its
  repetition rate in the lag domain (`blind.lag_period`): every harmonic of it is present with
  coherence ≈ 1, so its strongest feature can be any (Spooner's chirp train: the 573rd). It does
  so only when the comb is complete (`blind.complete_comb`), so a TDMA frame (GSM's symbol rate
  is its frame rate's 1250th harmonic) keeps its symbol clock.

### Fixed

- `theory.cyclic_cumulant` under phase noise (`0j` when `n ≠ 2m`, `None` when post-filtered or
  non-zero-lag); `theory.psd` / `_accumulate(..., alias=0)` under phase noise; `theory.expected`
  SSCA line kernel and complex `R_w(δ)`.
- `fast_sc_image` / `fast_sc_guide` conjugate self-pair (`f = 0`, variance `2μ`) null calibration.
- `scf_slice(..., err=True)` reuses STFTs for `Sc2` (avoiding two redundant STFTs); `null_variance`
  handles short records (`< 1024` samples); `Process.timescale` / `vibrate`, `caf`, `fast_sc`, and
  `search(plane=...)` validate arguments defensively; `Atom` and `Tone` share phase-noise and RF
  filter helpers.
- `cyclo_viz` live FAM frame count (`smooth_len` instead of power-of-two truncation), stale HOS
  cancellation across scene switches, `Cache-Control: no-store` on `/static/*`, and frontend
  `frame(now, dt)` argument order in `CycleProfile`, `Probe`, and `Moments`.
- `detect.lag_search` subtracts the record's own sine waves first: a tone kept R⁰(τ) from decaying
  and hid an OFDM prefix.
- `rng.Walk` and `fast_sc` raise ValueError rather than assert. `spectral.csd` (unused) is gone.

- `fam_image` held every block of channel pairs at once, though it was documented as streaming
  them: `_fam_blocks` is now a generator. Peak memory at the visualizer's largest FAM (N = 2^18,
  256 channels) falls from 1.83 to 1.06 GB.
- `cyclic_autocorrelation` and `cyclic_mean` failed on real float32 input (what `read_tim`
  returns for a real file) and on complex128; inputs are now converted at the boundary
  (`_util.as_signal`).
- `detect.lag_search` on MPS (its PSD was taken in float64 on the device). It had only ever run
  on the CPU before.

## [0.1.0] - 2026-10-18

The first release: a PyTorch toolbox for cyclostationary signal processing (`cyclo`), the exact
theory of what it samples, and a living visualizer built on it (`cyclo_viz`).

### Toolbox

- **Signals as functions of continuous time.** PAM atoms with any pulse (rect, half-sine, RRC,
  RC, Gaussian, resonances), any rate and fractional timing; offset QPSK and MSK; CPM (GMSK,
  CPFSK, RC) exactly as Laurent's sum of PAM trains; OFDM with cyclic prefix; DSSS; AM; tones;
  band-limited noise; jittered impacts (bearing faults). Channel operators: multipath, Doppler,
  CFO, I/Q imbalance, Wiener phase noise, periodic time warps. Declarative specs; counter-based
  randomness, so any window renders identically, ten billion samples deep.
- **Estimators.** TSM and FSM slices, FAM (each cell equalised for its channel offset, with a
  measured H₀ guide), SSCA, the cyclic modulation spectrum, Antoni's Fast-SC; cyclic
  autocorrelations, cyclic means and lines; cyclic cumulants by sine-wave extraction, with
  batch-means error bars.
- **Exact theory of the sampled signal.** Gardner's formulas with the complete alias set, and a
  sampled-correlation path that is exact at rational symbol periods (Gardner's discrete formula
  at integer T, to 1e-11); phase-noise smoothing; Bessel sidebands of periodic warps; correlated
  CPM pseudo-symbols; cyclic cumulants of sampled signals where harmonics alias.
- **Blind detection.** Every SSCA cell standardised by its exact Gaussian null variance, with a
  non-Gaussian (impulsive) excess measured from the data; Nyquist-edge copies excluded; each
  peak confirmed as time-coherent across segments of the record; a lag-domain search for OFDM's
  cyclic prefix.
- **Blind estimation.** Symbol rate (read through the occupied band, from conjugate spacing, or
  in the lag domain) and carrier (the centre of symmetry of the most significant xⁿ lines),
  both refined far below 1/N; the cyclic-cumulant fingerprint built on them; detections named
  by the estimates when no theory can name them.
- **Recordings.** `.tim` (the CSP Blog's format), `.npy` and raw complex float32, read and
  written.
- `find_lines` returns `Line(freq, amp, stat)` named tuples, carrying each line's
  periodogram-to-floor ratio λ. Unpack three values (`for f, a, _ in find_lines(x)`) or use the
  fields.

### Visualizer

- FastAPI with one WebSocket per viewer and one torch thread; latest-wins request coalescing;
  binary frames read zero-copy by the browser.
- WebGL2 bifrequency surface and map with an estimate/theory wipe, cycle-domain profile,
  channelizer, sub-band probe, time-varying moments, and the higher-order fingerprint, all
  linked to one selected (f, α).
- Scenes composed from the recipes' declared parameters; a live mode that plays the infinite
  series forward; recordings opened from a file or dropped on the page.

### Validated

- 243 tests: theory against independent constructions and against every estimator; null
  calibration; blind estimation bounds; devices (CPU, MPS, CUDA); the engine and the server end
  to end. A mutation pass planted 21 plausible bugs; every one is caught.
- External validation (`pytest validation`) against Spooner's published data: his FSM estimates
  follow the sampled theory 3–7× more closely than his continuous-time formula; blind rate and
  carrier for all 36 gallery signals; captured CDMA, GSM, WCDMA and ATSC signals against their
  standards' rates to 2 ppm. See `docs/landscape.md` for the registry of what exists and where
  this stands.

### Requirements

- Python ≥ 3.11 and torch ≥ 2.10 (on Apple GPUs, 2.7–2.9 give silently wrong statistics).
