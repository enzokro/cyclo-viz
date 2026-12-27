# CycloViz

**Discrete-time calibration, analytical theory, and high-performance visualization for cyclostationary signal processing.**

Live instrument: **[cycloviz.com](https://cycloviz.com)** · Companion manuscript: **[paper/cycloviz_paper.md](paper/cycloviz_paper.md)** · Interactive tour: **[notebooks/cycloviz_tour.ipynb](notebooks/cycloviz_tour.ipynb)** · Author: [Chris Kroenke](https://enzokro.dev)

![Bearing fault: periodic impacts ringing a resonance in the bifrequency plane](docs/bearing.png)

---

## Three citable packages in one monorepo

All three packages are versioned together (`0.2.0`), share one mathematical specification, and are covered by a single citation ([`CITATION.cff`](CITATION.cff)):

| Package | Path | Language | Purpose |
|---|---|---|---|
| **`cyclo_learn`** | [`packages/cyclo_learn`](packages/cyclo_learn) | Python / PyTorch | Compositional continuous-time processes, exact discrete-time analytical theory, calibrated estimators, blind detection, higher-order cyclic cumulants, and the `Experiment` facade for notebooks and automated agents |
| **`cyclo_viz`** | [`packages/cyclo_viz`](packages/cyclo_viz) | Python / FastAPI / WebGL2 | Production web instrument (6 linked panels, live streaming, Canvas2D fallback when WebGL2 is absent, SigMF v1.2 export, Cyclo Overview, and pinned Errata) with transparent Rust native acceleration |
| **`cyclo-viz`** | [`crates/cyclo_viz`](crates/cyclo_viz) (+ [`crates/cyclo_viz_py`](crates/cyclo_viz_py)) | Pure Rust (`#![forbid(unsafe_code)]`) | Multi-threaded `rustfft` + `rayon` production estimators (`TSM`, `FSM`, `FAM`, `Fast-SC`, `SSCA`, `CMS`, `CAF`, blind search, streaming probe) with optional PyO3 `abi3` bindings into Python `cyclo_viz` |

A thin compatibility shim in [`cyclo/`](cyclo) transparently re-exports `cyclo_learn` (`import cyclo` and `import cyclo_learn` resolve to the same module objects).

---

## Quick start

### Python (`cyclo_learn` + `cyclo_viz`)

```bash
uv venv && uv pip install -e ".[dev]"        # or: pip install -e ".[dev]"
python -m cyclo_viz --open                   # http://127.0.0.1:8777  (--device auto|cpu|mps|cuda)
pytest                                        # unit, parity, engine, and server tests
```

Requires Python ≥ 3.11 and PyTorch ≥ 2.10 (CPU paths run on earlier PyTorch versions; Apple Silicon MPS requires ≥ 2.10 for complete op coverage).

Individual sub-packages can also be installed directly:

```bash
pip install ./packages/cyclo_learn            # core library for notebooks & research
pip install ./packages/cyclo_viz              # web visualizer & server
```

### Rust (`cyclo-viz` crate & optional native acceleration)

```bash
cargo test -p cyclo-viz --release
cargo run -p cyclo-viz --release --example benchmark
```

To build the optional PyO3 native extension (`cyclo_viz._native`) locally for 3–5× faster CPU planes and slices:

```bash
PYO3_PYTHON=.venv/bin/python cargo build --release -p cyclo-viz-py
# Linux: cp target/release/lib_native.so    packages/cyclo_viz/src/cyclo_viz/_native.abi3.so
# macOS: cp target/release/lib_native.dylib packages/cyclo_viz/src/cyclo_viz/_native.abi3.so
```

Control backend selection with `CYCLO_BACKEND=auto|rust|torch` (default `auto` uses Rust on CPU when built and PyTorch on MPS/CUDA).

---

## Core example (`cyclo_learn`)

```python
import cyclo_learn as cl
from cyclo_learn import Experiment, theory
from cyclo_learn.alphabets import alphabet
from cyclo_learn.pulses import RootRaisedCosine

# Compose a continuous-time process; waveform and exact discrete-time theory transform together
T = 10.0
bpsk = cl.pam(alphabet("bpsk"), RootRaisedCosine(T, 0.35), T, key=1, seed=0)
proc = bpsk.delay(2.5).mix(0.05) * 0.8 + cl.awgn(0.1, seed=0)
x = proc.render(1 << 16)                          # deterministic at any absolute n0

# Estimate and compare against exact sampled theory
f, S, C, E = cl.scf_slice(x, alpha=0.1, nchan=256, err=True)
plane = cl.fam(x, nchan=64)
dets = cl.search(x, conj=True)

for ft in theory.features(proc, f, conj=True, alpha_range=(-0.5, 0.5)):
    print(f"{ft.label:12s}  alpha={ft.alpha:+.3f}  |C|_max={ft.strength:.3f}")

# Notebook / agent-friendly experiment facade
exp = Experiment.from_preset("bearing", n=32768)
cmp = exp.compare(alpha=0.008, conj=False)
print(cmp.to_dict())
```

---

## Mathematical & architectural principles

- **Deterministic fraction-of-time streams.** Every symbol, timing offset, and noise sample is a counter-based function of `(seed, stream, index)` evaluated on float64 times with fractional-cycle phase arithmetic (`2π·frac(f·t)`). Any window `[n₀, n₀ + N)` renders identically across CPU, MPS, and CUDA, even $10^{10}$ samples deep. Infinite-memory processes (CPM phase walks and Wiener oscillator phase noise) use dyadic bridge trees for $O(\log t)$ random access.
- **Compositional exact discrete-time theory.** Every modulation is represented as PAM atoms $g\,e^{i2\pi f_0 t}\sum_k b_k\,\tilde{p}(t - kT - \varepsilon_k)$ (including Laurent's exact PAM decomposition for CPM/GMSK, per-subcarrier OFDM with cyclic prefix, DSSS, AM, and non-cumulative i.i.d. jittered bearing impacts). Operators (`mix`, `delay`, `filter`, `conj`, `timescale`, `vibrate`, `phase_noise`, `+`, `×`) transform waveform and atoms together. Sampling aliases are summed explicitly, and at short rational $T$ the periodic discrete autocorrelation is evaluated directly so theory matches sampled waveforms without truncation bias.
- **Calibrated estimators and blind detection.** `scf_slice` (TSM, with Gaussian improper $|S_c(2f)|^2$ and delete-one-block jackknife error bars), `scf_fsm`, `fam`, `fast_sc` (window-equalised by $R_w(\delta)$), `ssca` (2× padded, full-record `smooth_len`), `cms` (window-equalised), `cyclic_autocorrelation`, `subband_probe`, and higher-order `cyclic_cumulants` share one symmetric phase convention. Blind `search` normalises every cell against its exact Gaussian null variance (inflated per $\alpha$-block under impulsive excess) and screens candidates across 8 time segments via an approximate $F(2, 14)$ consistency test.

![Rectangular pulses on the bifrequency map: estimate left, exact discrete-time theory right](docs/rect-wipe.png)

---

## The visualizer (`cyclo_viz`)

| Panel | Shows | Backing primitive |
|---|---|---|
| **Spectral correlation plane** | 3-D WebGL2 surface or 2-D map (`\|C^α(f)\|` or `\|S^α(f)\|`, non-conjugate or conjugate) with an interactive *est ⟷ theory* wipe and Canvas2D fallback when WebGL2 is unavailable | `fam` or `fast_sc` (Rust or PyTorch) |
| **Cycle-domain profile** | $\max_f |C^\alpha(f)|$ with bounded-Beta $H_0$ guide, blind SSCA detections (`J`/`K` to step), and theory markers | `search` + active plane profile |
| **α-slice** | $S^\alpha(f)$ and $C^\alpha(f)$ at the selected $\alpha$ with calibrated $\pm 2\sigma$ Welch band and exact theory | `scf_slice(..., err=True)` |
| **Higher order** | Cyclic-cumulant fingerprint $|C(n,m)|^{2/n}/P$ with 8-block batch-means standard errors, blind $f_0$ and $1/T$, and multi-signal candidates | `blind.estimates` + `cyclic_cumulants` |
| **Channelizer** | Welch PSD + scrolling waterfall; click two sub-bands to correlate them | `psd` + `spectrogram` |
| **Sub-band probe** | Frame-by-frame demodulate products converging to $C^\alpha(f)$ inside the $1/\sqrt{K}$ null circle | `subband_probe` / `ProbeStream` |
| **Cyclic moments** | Time-varying autocorrelation $R(t, \tau)$ synthesised from detected cycle frequencies, instantaneous power $R(t, 0)$, and mean $m(t)$ | `cyclic_autocorrelation` / `CAFStream` |

Sixteen curated scenes span RF modulations (BPSK, QPSK, rectangular pulses, excess bandwidth, MSK, GMSK, OFDM, DSSS, co-channel mixtures), machinery and analog diagnostics (AM, Antoni's bearing fault), channel effects (vibrating platform Bessel sidebands, slow Doppler breathing, I/Q imbalance, Wiener phase noise), and the stationary noise null. Public uploads are disabled by default (`CYCLO_ALLOW_UPLOADS=0`); any scene exports deterministically from $n_0 = 0$ as a SigMF v1.2 archive (`.sigmf.zip`), `.tim`, `.npy`, `.cf32`, JSON, or Python script.

---

## Validation and cross-implementation errata

- **Offline test suite (`pytest`):** Verifies primitives, analytical theory against independent discrete constructions, estimator calibration across 14 signal scenarios, CPM Laurent identities, Wiener phase noise, blind estimation across 32 cases, detection null statistics, Rust-vs-PyTorch cross-language parity (`tests/test_rust_parity.py`), session engine paths, and HTTP/WebSocket APIs.
- **External validation (`pytest validation`):** Fetches pinned third-party datasets and public implementations on demand (verified by SHA-256, never redistributed) — Antoni's `CPS_W` (zero-errata cross-check anchor) and `Fast_SC`, Buzzoni's `CMSfun`, Markowski's `libcsp`, Leong's `phwl/cyclostationary`, `PySDR` Ch. 22, Casagrande Hirono's `cyclostationarity_analysis`, Da Costa's (1996) `AUTOSSCA`/`AUTOFAM`, and Spooner's Verification Guide and Gallery.
- **Errata ledger:** [`docs/errata.md`](docs/errata.md) (rendered live at `https://cycloviz.com/#errata`) documents 64 pinned entries (34 external, 30 internal to CycloViz) under a four-tier verification taxonomy (*Measured & held*, *Inferred from output*, *Source only*, *Open*). [`docs/landscape.md`](docs/landscape.md) holds the full comparative notes.

---

## Reproducing the paper and figures

```bash
python paper/generate_figures.py              # regenerates paper/figures/* and paper/results.json
```

See [`paper/cycloviz_paper.md`](paper/cycloviz_paper.md) and [`paper/references.bib`](paper/references.bib) for the full manuscript and bibliography.

## Citation

If you use `cyclo_learn`, `cyclo_viz`, or the Rust `cyclo-viz` crate, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{kroenke2026cycloviz,
  author  = {Chris Kroenke},
  title   = {{CycloViz}: Discrete-Time Calibration, Analytical Theory, and High-Performance Visualization for Cyclostationary Signal Processing},
  year    = {2026},
  version = {0.2.0},
  license = {MIT},
  url     = {https://cycloviz.com},
  note    = {Packages: cyclo\_learn (Python), cyclo\_viz (Python), cyclo-viz (Rust). Source: https://github.com/enzokro/cyclo-viz}
}
```

## License

MIT — see [LICENSE](LICENSE).
