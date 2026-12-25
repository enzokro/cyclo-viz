# cyclo · a living visualizer of cyclostationary signals

A small, principled **PyTorch toolbox** for cyclostationary signal processing (CSP), and a
**live, GPU-rendered instrument** built on it. You compose a signal from primitives and watch its
spectral correlation, cycle frequencies, time-varying moments and higher-order cumulants. Every
view is checked against the **exact theory** of the signal you built.

![Bearing fault: periodic impacts ringing a resonance, seen in the bifrequency plane](docs/bearing.png)

```bash
uv venv && uv pip install -e ".[dev]"        # or: pip install -e ".[dev]"  (the toolbox alone: ".", the app: ".[viz]")
python -m cyclo_viz --open                   # http://127.0.0.1:8777   (--device cpu|mps|cuda)
pytest                                        # unit & server checks against exact theory and H₀
```

Needs Python ≥ 3.11 and torch ≥ 2.10. The CPU paths run back to torch 2.2, but Apple-GPU (MPS)
backends before 2.10 either lack ops the estimators use or, on 2.7–2.9, silently return wrong
detection statistics; the device tests catch both.

---

## The idea in one paragraph

A stationary signal's spectral components at different frequencies are uncorrelated. A
*cyclostationary* signal — anything with a clock: symbols, carriers, chips, a rotating shaft — has
components at `f + α/2` and `f − α/2` that **are** correlated, for a discrete set of *cycle
frequencies* α. The spectral correlation function `S^α(f)` measures it; the coherence `C^α(f)` is
that correlation as a complex coefficient, `|C| ≤ 1`. Seen in time, the moments themselves oscillate:
`R_x(t, τ) = Σ_α R^α(τ) e^{i2παt}`, and `R^α(τ) ⟷ S^α(f)` are a Fourier pair. **Cyclo Overview** in
the app walks through it with equations.

## The visualizer

| view | what it shows | computed with |
|---|---|---|
| **Spectral correlation plane** (3-D surface or map) | `|C^α(f)|` or `|S^α(f)|`, non-conjugate or conjugate; drag or snap (`Est`, `50%`, `Th`) the *est ⟷ theory* wipe to compare against exact theory | FFT Accumulation Method or Antoni's Fast-SC (your choice) |
| **Cycle-domain profile** | `max_f |C^α(f)|`: the cycle frequencies, blindly detected and labelled from theory (`J`/`K` to step) | SSCA + a standardised null test |
| **α-slice** | `S^α(f)`, `C^α(f)` at the selected α with calibrated ±2σ Welch confidence band and exact theory | Gardner's frequency-shift TSM (`scf_slice(..., err=True)`) |
| **Higher order** | cyclic-cumulant fingerprint `|C(n,m)|^{2/n}/P` with standard errors, hover z-scores, blind carrier/rate, and multi-signal candidates | blind f₀ and 1/T → time-varying moments → cumulants |
| **Channelizer** | PSD + scrolling waterfall; click two sub-bands to correlate them | STFT |
| **Sub-band probe** | the products `X(f+α/2)·X*(f−α/2)` scattering, and their average converging to `C^α(f)` | `cyclo.subband_probe` / `ProbeStream` |
| **Cyclic moments** | `R(t, τ)` and `R_{x*}(t, τ)` synthesised from the detected cycle frequencies (toggle each one, or *synthesize* them in order), plus power `R(t,0)` and the mean `m(t)` | `cyclo.cyclic_autocorrelation` / `CAFStream` |

Everything is linked to a single selected `(f, α)`. Click it on the plane, the profile, the
waterfall, or the **live Signal Brief** ribbon, and every view follows. Press **`⌘K`** (or `/`)
for the **Command Palette** to search all 16 scenes, jump to detected cycle frequencies, or run
shorthand mutations (`bpsk snr -5`, `add iq`, `fast-sc`); switch between **Overview**,
**Bifrequency**, and **Time & Probe** workspace focus modes (`1`/`2`/`3`), maximize any panel
(`⛶`), undo/redo changes (`⌘Z`/`⇧⌘Z`), or export any scene as reproducible Python/JSON. **Play**
(`Space`) streams the infinite time series so you watch features condense out of the noise as
`Δt·Δf` grows. Change a parameter mid-stream and the stream simply continues with the new signal.

Sixteen curated scenes tell the field's classic stories:

- BPSK
- QPSK (no conjugate features)
- rectangular pulses (infinite harmonics)
- excess bandwidth
- MSK (OQPSK in disguise)
- GMSK (nonlinear, yet exactly a sum of PAM trains)
- OFDM (the cyclic prefix is the feature)
- spread spectrum 14 dB under the noise
- two signals in one band
- AM (first-order cyclostationarity)
- a bearing fault (Antoni)
- a vibrating platform: every cycle frequency grows FM (Bessel) sidebands
- the same warp slowed down, so the cycle frequencies breathe instead
- I/Q imbalance
- phase noise (what a free-running oscillator erases)
- stationary noise (the null hypothesis)

![Rectangular pulses on the map, estimate on the left, exact theory on the right](docs/rect-wipe.png)

## The toolbox: `cyclo`

Layered so that each module only builds on the ones before it:

```
pulses, alphabets, rng     pulse shapes with their spectra · symbol statistics · counter-based streams, walks, Wiener paths
io                         recordings: the CSP Blog's .tim, .npy, raw complex float32 (read_tim, parse_signal)
process                    signals as functions of continuous time + the PAM "atoms" they are made of
cpm                        continuous-phase modulation and Laurent's decomposition
signals, channel, spec     recipes · channel operators · declarative specs → Process
spectral, scf, caf, hos    channelizers · SCF/coherence (TSM, FSM, FAM, SSCA, CMS, Fast-SC) · cyclic moments · cumulants
detect, blind, theory      blind cycle-frequency search · blind carrier and rate · the exact theory to check it all
```

```python
import cyclo
from cyclo import theory
from cyclo.alphabets import alphabet
from cyclo.pulses import RootRaisedCosine

# compose: a signal is a function of continuous time
T = 10.0
bpsk = cyclo.pam(alphabet("bpsk"), RootRaisedCosine(T, 0.35), T, key=1, seed=0)
x = bpsk.delay(2.5).mix(0.05) * 0.8 + cyclo.awgn(0.1, seed=0)
s = x.render(1 << 16)                            # any window — x.render(4096, n0=10**9) too

# estimate
f, S, C = cyclo.scf_slice(s, alpha=0.1, nfft=256)   # one cycle frequency
plane = cyclo.fam(s, nchan=64)                      # the whole bifrequency plane
dets, *_ = cyclo.search(s, conj=True)               # blind detection → [0.1, 0.0, 0.2]

# and compare with exact theory
for ft in theory.features(x, f, conj=True, alpha_range=(-0.5, 0.5)):
    print(ft.label, ft.alpha, ft.strength)          # 2f₀-1/T 0.0 0.969 · 2f₀ 0.1 0.985 · 2f₀+1/T 0.2 0.97

# or declaratively, exactly as the visualizer does
y = cyclo.build({"seed": 1, "noise_db": -10,
                 "sources": [{"type": "offset", "rate": 0.1}],                     # MSK
                 "channel": [{"type": "multipath", "delay": 3.5, "level_db": -6}]})
```

### Design decisions worth knowing

- **One infinite time series.** Every symbol, jitter and noise sample is a deterministic function
  of `(seed, stream, index)`, drawn by counter-based RNG. A signal can be rendered over any window
  in any order with perfect continuity, which is Gardner's fraction-of-time view made literal. It
  is also what lets the live stream keep going while you change parameters. Times are float64 and
  carrier phases are computed as `2π·frac(f·t)`, so the series stays exact ten billion samples in
  (a test checks). Two processes with infinite memory are built the same way: CPM's bits come from a
  dyadic tree of walk sums mod 2M, each node drawn from its exact law given its parent, so the
  phase πh·Σα at any absolute time costs O(log t); a Wiener phase uses Lévy's midpoint construction
  on the same kind of tree.
- **Everything is an atom.** Every modulation is a sum of PAM trains `g·e^{i2πf₀t} Σ b_k p̃(t − kT)`.
  These are PSK/QAM, MSK (two offset rails), OFDM (one atom per subcarrier: the pulse *is* the
  subcarrier with its cyclic prefix), DSSS (one atom whose pulse is the spread code), AM, and
  jittered impacts. Every operator (`mix`, `delay`, `filter`, `conj`, `timescale`, `+`, `×`)
  transforms the waveform *and* its atoms together. So `cyclo.theory` predicts the exact SCF of
  anything you compose with one formula, Gardner's PAM formula, generalized to atom pairs that
  share a symbol source. It handles discrete-time aliasing, carrier offsets, multipath, Doppler
  scaling, I/Q imbalance and timing jitter. A periodic time warp `vibrate(ε, P)` is linear and
  periodically time-varying, so it stays exact too: by Jacobi–Anger it is a bank of filters
  `J_m(2πρε)` (ρ the absolute frequency) followed by shifts `m/P`, so each atom becomes its Bessel
  branches on one symbol source and every α grows sidebands `α + n/P`. An operator that really
  leaves almost-cyclostationarity (a general warp, or a periodic one too slow and deep for a
  bounded branch bank) marks the process `exact=False`.
- **Symbols need not be independent.** A source declares its covariance `c(k, l)`, periodic in `k`,
  and Gardner's `c/T` becomes `(1/T)·Σ_l c_m(l)·e^{∓i2πν₂lT}` on the cycle grid `1/(QT)`. The i.i.d.
  alphabet is the one-lag, period-1 case. CPM uses it: Laurent's decomposition makes GMSK and
  CPFSK exact sums of PAM trains with correlated pseudo-symbols, whose statistics are closed-form
  (each bit contributes `cos(πhc)`). The conjugate statistics carry the whole past and vanish
  unless `h ∈ ½ + ℤ`, where they alternate in sign: GMSK's conjugate features at `2f₀ ± 1/(2T)`.
- **Phase noise, exactly.** `phase_noise(β)` multiplies by `e^{iφ}`, a Wiener phase. A pair whose
  phase exponents cancel is smoothed by a Lorentzian of width `s²β`, applied exactly in the lag
  domain, including the discrete-time aliases of its tails. A pair whose exponents don't cancel
  vanishes: conjugate features and spectral lines go, and lines become Lorentzian lumps. Atoms keep
  their spectrum from before the noise and the filters after it, so an echo after a noisy
  transmitter keeps its sharp notches. That vanishing is a statement about infinite time, as
  Cyclo Overview notes.
- **Theory of what is generated.** Truncated pulses (RRC, RC, Gaussian, Laurent's) take their
  spectra from the waveform itself, not an ideal formula, so theory and signal never disagree.
  The numeric transform uses Hermite interpolation with exact derivatives, and Richardson-
  extrapolated sampling. Its accuracy is pinned against the closed-form half-sine spectrum,
  3e-5 within its table (3e-4 without the Richardson step).
- **Theory of what is sampled.** The alias sum over `(r, q)` runs over just the terms whose two
  spectral components can reach the atoms' bands, which is exact for bandlimited pulses. But when
  `T` is a small ratio of samples (integer `T` above all), every symbol is sampled at the same few
  phases: a rect pulse's edges land on samples, and the aliases of a slowly decaying spectrum add
  coherently, first order in its tails. No truncation of the alias sum gets that right (it missed
  rect BPSK at `T = 10` by 31 %). There the theory reads the sampled correlation itself, periodic
  in `n`, and sums it exactly. Tests pin it to Gardner's discrete formula, built from the pulse
  samples, to 1e-11.
- **Conventions.** Time is in samples and frequency in cycles/sample. All SCFs use the symmetric
  convention `x(t+τ/2)x*(t−τ/2)`, with phases referenced to absolute time. That way FAM, SSCA, TSM,
  CAF and theory agree in phase as well as magnitude.

### Estimators

| function | method | reference |
|---|---|---|
| `scf_slice` | time-smoothed cyclic periodogram, as the cross-spectrum of `x·e^{∓iπαt}` | Gardner (1986, 1991) |
| `scf_fsm` | frequency-smoothed cyclic periodogram | Gardner (1986) |
| `fam`, `fam_image` | FFT Accumulation Method (dense plane, or pooled straight to a display grid) | Roberts, Brown & Loomis (1991) |
| `ssca` | Strip Spectral Correlation Analyzer, α-resolution 1/N | Brown & Loomis (1993) |
| `cms` | cyclic modulation spectrum / coherence | Antoni (2007, 2017) |
| `fast_sc` | Fast-SC: frequency-shifted STFT channel pairs, FFT over frames, each strip equalised by the window's response `R_w(δ)` | Antoni, Xin & Hamzaoui (2017) |
| `cyclic_autocorrelation`, `CAFStream`, `cyclic_mean`, `tv_autocorr`, `find_lines` | cyclic moments, streaming CAF, time-varying moments, additive sine waves | Gardner; Napolitano (2019) |
| `subband_probe`, `ProbeStream`, `spectral.demodulate` | sub-band complex demodulates and streaming coherence probe | Gardner (1991) |
| `cyclic_cumulants` | sine-wave extraction of temporal moments → moment-to-cumulant formula → cyclic cumulants (zero-lag and general lag vector `taus`, automatic non-zero-mean detection) | Spooner & Gardner (1994) |
| `estimate_rate`, `estimate_carrier`, `blind_cumulants` | blind carrier and symbol rate to ≪ 1/N: the second-order rate family whose harmonics are sine waves of the same `xⁿ` that gave the carrier, refined by ML frequency estimation | in the spirit of Spooner |
| `search` | blind search: each SSCA cell standardised by its *exact* null variance `V = (Σg²/w_c²)∫|W(ν−f_k)|²S⁰(ν)S⁰(ν−α)dν` (+ the conjugate self-term), so `|Z|²/V ~ Exp(1)` under "stationary Gaussian with this PSD"; a non-Gaussian excess (impulsive signals) measured from each strip's null cells; threshold `ln(n/p_fa)`, prominence-based peak picking, then each peak confirmed as time-coherent: the same complex mean in 8 segments, `F(2, 14)` | — |
| `lag_search` | lags where R⁰(τ) stands out of its null `∫S⁰²/n`, and the lines of their lag products: OFDM's prefix, at 1/N resolution | — |

## What the tests prove (`pytest`, about two minutes)

- **Primitives.** Pulses are Fourier pairs with energy T. Symbol cumulants match the literature
  (BPSK C₄₂ = −2, QPSK −1, 16QAM −0.68, C₆₃ = 16 / 4 / 2.08). m-sequences are maximal. Signals
  render identically in any window order, ten billion samples deep.
- **Theory against independent constructions.** At integer `T` (rect, half-sine, OFDM) the theory
  is Gardner's discrete formula built from the pulse samples, to 1e-11. Where both are exact, the
  frequency-domain formula and the sampled correlation agree to 3e-5, CPM included. On spectra
  across the Nyquist edge the alias terms match a brute-force square.
- **Theory against estimators.** Fourteen scenarios cover rect pulses (at irrational and integer
  `T`), MSK, DSSS, OOK, jittered impacts, cochannel, multipath, I/Q imbalance, Doppler, CFO and
  vibration. In each, the TSM slice
  matches the window-smoothed exact theory to within about 4.7σ, in coherence units, for every
  strong feature.
  Further checks:
  - PSD matches, spectral lines included.
  - OFDM's cyclic-prefix features match.
  - The cyclic Wiener relation holds.
  - First-order lines match.
  - Cyclic cumulants match theory, also at short T where harmonics alias onto each other, and
    the fingerprint's batch-means error bars cover the difference.
  - CMS finds bearing-fault harmonics, and its coherence is equalised for the window: at 0.6 of a
    bin, the theory's within 0.02 where the plain CMS is 13% low.
  - A TSM slice's error bars (`err=True`) predict its spread over records: 1.00–1.01 on Gaussian
    noise at any overlap.
  - A vibrating platform's Bessel sidebands, asymmetric ones included, are confirmed by the
    estimates, which also refute the same signal's theory without the warp. As P → ∞ the sidebands
    converge to Neumann's addition theorem, `J_n(2παε)` times the unwarped feature, at the
    predicted O(1/P) rate.
  - A vibrated carrier is FM: lines at `f + m/P` with amplitudes `|J_m(2πfε)|`.
  - FAM, SSCA, TSM and Fast-SC agree with each other. Fast-SC and every FAM cell match the theory
    smoothed by their own exact kernels, and fail without the equalisation. The FAM plane's H₀
    guide holds on noise at p_fa = 10⁻³.
- **CPM.** The generated waveform equals Laurent's sum of PAM trains to 1e-15, a billion samples
  deep. The correlated-source theory matches the estimates for GMSK, CPFSK (h = 1/3) and 2RC.
  I.i.d. pseudo-symbols are refuted. MSK built as CPM and as OQPSK agree to 1e-12.
- **Phase noise.** The Wiener phase has the right statistics. A dissolved tone is the exact
  discrete Lorentzian to 1e-10. The smoothing agrees with an independent Wiener–Khinchin route to
  1e-4. Estimates match the theory, alone and with an echo after the noise. They refute the
  noiseless theory and the wrong operator order. Two noise stages are two oscillators, their
  linewidths adding as measured on the signal. Conjugate features vanish in a long record but not
  a short one.
- **Blind estimation.** Over 32 constellation, pulse and carrier cases, f₀ and 1/T are within a
  bound that keeps ±2/T harmonics within 1%. The blind cumulants match theory at the true cycle
  frequencies. A 1/N rate error measurably collapses them. Noise and OFDM are refused. With two
  signals in one band, the rate and carrier belong to the same one. Rect OQPSK takes its carrier
  from x⁴'s tone, not from the weak x² lines the bandpass puts on a lattice; a line exactly at
  Nyquist is found (8PSK's x⁸ has one); a pulse train's comb is centred by its envelope; and at
  low SNR a predicted mirror is tested as the single bin it is. Rates are read through the band,
  so a rate above fs/2 and a band centred on Nyquist come out right. Without non-conjugate
  features the rate is the conjugate spacing, and OFDM's prefix, which the plane spreads too thin,
  is found in the lag domain. The lag search stays quiet on band-limited noise and on an echo.
  A waveform repeating whole (radar: identical pulses) is read at its period from the lag
  domain, whichever of its harmonics is strongest, while a TDMA frame's comb, which clusters at
  0 and about the symbol clock, keeps its symbol rate.
- **Recorded signals.** `.tim` files round-trip bit for bit in the published byte layout; `.npy`
  arrays are read without unpickling and raw complex float32 as GNU Radio writes it. Malformed
  files are refused in words. A recording goes through every path a scene does: the block never
  exceeds the record, and its detections are named by the blind estimates in theory's notation.
- **Detection.** The standardised statistic is Exp(1) under the null, in both mean and tail, for
  white and bandlimited noise, non-conjugate and conjugate. Stationary signals raise no false
  alarms. Detections are exactly the strong theoretical features, each explained by one, with no
  copies leaking in from a band at the Nyquist edge, and none from an impulsive signal's fourth
  cumulant, whose excess over the Gaussian null is measured from the strip's null cells, nor
  from a record with only a few dozen impacts, because each peak must have the same complex
  value in every eighth of the record. DSSS is found 14 dB under the noise. The search samples α
  twice as finely as its resolution, so a cycle frequency half a cell off the grid keeps its
  statistic (1.5 dB lost without), and the null is the same function between the grid lines.
- **Devices.** MPS/CUDA results equal CPU results (on Apple GPUs this holds from torch 2.10; on
  2.7–2.9 the blind-rate test catches silently wrong statistics).
- **Engine.** Every scene goes through every session path a browser drives on every available
  device: snapshots, drafts, both selection branches, the fingerprint, live ticks, Fast-SC.
  The test asserts finite output, catching plumbing bugs such as float64 reaching MPS. A new
  seed reuses the theory plane (an expectation does not depend on the realisation). A scene
  whose exact theory exceeds a 25 s budget shows estimates only, says why, and never retries. The server
  answers malformed messages and bad uploads in words, over a real socket.

## External validation (`pytest validation`, a few minutes)

Against data nobody here produced, fetched on demand and pinned by SHA-256, never redistributed
(`pip install -e .[validation]` for scipy and matplotlib; `python -m validation.spooner` prints the tables):

- **Spooner's estimator verification guide.** His own FSM estimates of rect BPSK follow our
  theory of the *sampled* signal to 0.06–0.10 dB median shape error, 3–7× closer than his
  published (continuous-time) theory. His FSM's level attenuates with |α| (−0.62 dB at α = 0.3,
  i.e. 0.62 dB loss); ours (`cyclo.scf_fsm`), with his settings, does not. The cause is his estimator:
  as his own post describes it, it shifts by whole bins of a 2×-padded transform, and run on our
  rendering of his signal it reproduces all six of his losses within 0.035 dB.
- **Spooner's gallery.** Blind rate matches all 34 specified synthetic rate cases (29 rates + 5
  clockless signals; `gfsk` measures 0.2 vs. stated 0.1 and `fm` has no stated message) and all 35
  defined carrier cases (`chirp` undefined). The captured CDMA, GSM, WCDMA (3.84 Mchip/s, above
  fs/2) and ATSC (from its conjugate spacing) signals match their standards' rates to 2 ppm, and
  LTE's 0.5 ms slots show in the lag domain. The EV-DO capture runs 1025/1024 fast.
- **The field, side by side** (`python -m validation.field`). Markowski's libcsp, Leong's FAM,
  PySDR's chapter code and fchirono's cyclic periodogram, each run as published (pinned by
  commit and SHA-256) on the same signals, judged by the exact theory. Ours: calibrated within
  0.1 dB, every feature on its own α line within 0.3 dB on and off the FFT grid, coherence within
  0.02 of theory (of what its own resolution gives, for the SSCA), nothing reported on noise, only
  true features on Spooner's gallery. Not the fastest: with all of the record and α sampled twice
  as finely its SSCA matches libcsp's and its FAM takes 2.4× as long. Theirs: a FAM that books every cycle frequency a line high, at
  1.5·N′ the PSD; whole-bin shifts that cost an off-grid feature 1–7 dB; a "coherence" in the
  thousands; a report pipeline that lists 20 false cycle frequencies on noise at N = 2^14 and
  crashes at 2^16. Each finding comes with its one-line cause ([`docs/landscape.md`](docs/landscape.md)).
  Markowski's signal generator and lessons too: Spooner's figure of his FAM's PSD, recomputed,
  averages 63 α cells per frequency, which hides its 1.5·N′ scale; and his two-BPSK demo (after
  April, 1991) showed that our blind estimates assumed one signal, naming a carrier midway between
  the two. They now name both.
- **Antoni's MATLAB reference, run as published** (`python -m validation.antoni`, needs GNU
  Octave). Fast_SC and CPS_W/SCoh_W, with two Octave–MATLAB differences restored by stand-ins
  (Octave's `hanning` is MATLAB's `hann`). On his own vibration demo, built exactly in our theory,
  and on real BPSK: Fast_SC reads every level 3 dB low when α_max > Fs/4 (one line, shown fixed),
  scallops off its untapered α grid (−1.6 dB at his demo's 2f₀, where ours is within 0.04 dB),
  and has no cells for a real carrier's features. CPS_W and our TSM agree to hundredths of a dB,
  and his variance-reduction factor and ours are the same factor. On steep spectra at coarse
  resolution his coherence off the grid sits nearer the pointwise theory than any estimator at
  that resolution can in expectation: errors that cancel. Ours is within 0.015 of what its own
  kernels converge to (`theory.expected_coherence`). Beside them, Buzzoni's cyclic
  modulation spectrum (read through File Exchange's public viewer) on his own bearing-fault demo:
  its α axis is scaled by (K·R)/N, booking his 30 Hz harmonic a line low, and its coherence is
  not equalised for the window (0.81 where the theory says 0.94). Ours had the same bias; it is
  now equalised, and within 0.006 of the theory.
- **MATLAB's `commP25ssca`, through its published source** (`python -m validation.dacosta`,
  needs GNU Octave). Its help text cites Da Costa's 1996 NPS thesis, whose SSCA listing is read
  from the Internet Archive's scan and run as printed. It reproduces every false cycle frequency
  Spooner found in commP25ssca (0.25, 0.5, 0.75 on white noise; 1/4 ∓ 1/9 on BPSK), and the cause
  is one line: a channelizer decimated by L = N′/4 and held, which images every feature at k/L.
  The listing also multiplies by x*(n) at each frame's start rather than its centre, costing
  6–11 dB of the PSD's margin on noise. With both lines fixed it matches our SSCA within 0.1 dB.

[`docs/landscape.md`](docs/landscape.md) tracks every public implementation, dataset and theory
source found, what we take from each, and where we stand against it.
[`docs/errata.md`](docs/errata.md) is the ledger: each erratum and each credit, resource by
resource (ours included), cited to the line of the version compared and to the test that holds it.

## Continuous integration and releases

`.github/workflows/`: **CI** runs the suite on Linux (Python 3.11–3.13, CPU torch) and macOS,
then builds the wheel, checks its contents, and runs the suite against the installed wheel alone.
**External validation** runs weekly. **Release** runs on a `vX.Y.Z` tag that matches
`pyproject.toml` and `CHANGELOG.md`, attaching the sdist and wheel to a GitHub release (PyPI
publishing is opt-in, through a trusted publisher).

## The visualizer: `cyclo_viz`

- **Backend:** FastAPI. One WebSocket per viewer and one dedicated torch thread for the process.
  MPS does not tolerate tensors being touched from several threads, so compute *and* serialization
  happen there.
- **Request handling:** requests are coalesced latest-first, so dragging a slider sends cheap
  *draft* snapshots (N/4) and never builds a backlog. Higher-order fingerprints arrive
  asynchronously.
- **Wire format:** binary frames, a JSON header followed by raw float32 arrays. The browser reads
  them as zero-copy views.
- **Frontend:** vanilla ES modules, with no build step.
  - **Rendering:** WebGL2 for the surface (lit, iso-contoured, heightfield-picked), the map and the
    waterfall ring buffer; Canvas2D for plots.
  - **Colour:** perceptual colormaps (magma, aurora in OKLab, berlin).
  - **Typesetting:** KaTeX for the equations. KaTeX and the fonts load from public CDNs, and fall
    back to plain text offline.
- **Data & SigMF packaging:** public file uploads are disabled by default (`CYCLO_ALLOW_UPLOADS=0`);
  the **Data** view documents the discrete-time signal model and exports any scene deterministically
  from `n₀ = 0` as a SigMF v1.2 archive (`.sigmf-data`, `.sigmf-meta` with SHA-512 & `cyclo:provenance`,
  `scene.json`, `reproduce.py`, `CITATION.txt`), `.tim`, `.npy`, or `.cf32`. Offline captures load
  in Python via `cyclo.read_tim()` and `cyclo.io.parse_signal()`.
- **Extending:** to add a signal, write a recipe in `cyclo/signals.py` and decorate it with
  `@source(...)`, declaring its `Param`s. The UI picks it up, and its theory comes free if it is
  built from atoms.

## Further reading

- W. A. Gardner, *Statistical Spectral Analysis: A Nonprobabilistic Theory* (1988);
  "Exploitation of spectral redundancy in cyclostationary signals", IEEE SP Magazine (1991).
- R. S. Roberts, W. A. Brown, H. H. Loomis, "Computationally efficient algorithms for cyclic
  spectral analysis", IEEE SP Magazine (1991).
- W. A. Gardner & C. M. Spooner, "The cumulant theory of cyclostationary time-series", IEEE
  Trans. SP (1994).
- W. A. Gardner, A. Napolitano, L. Paura, "Cyclostationarity: half a century of research",
  Signal Processing (2006).
- J. Antoni, "Cyclic spectral analysis in practice", MSSP (2007); "Cyclostationarity by
  examples", MSSP (2009); with G. Xin and N. Hamzaoui, "Fast computation of the spectral
  correlation", MSSP (2017).
- P. A. Laurent, "Exact and approximate construction of digital phase modulations by superposition
  of amplitude modulated pulses (AMP)", IEEE Trans. Comm. (1986).
- A. Napolitano, *Cyclostationary Processes and Time Series* (2019).
- C. M. Spooner, *The Cyclostationary Signal Processing* blog.

## License

MIT — see [LICENSE](LICENSE).
