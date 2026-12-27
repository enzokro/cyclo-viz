# CycloViz

**Calibrated theory, estimators, and interactive visualization for cyclostationary signal processing.**

Live app: **[cycloviz.com](https://cycloviz.com)** · Manuscript: **[paper/cycloviz_paper.md](paper/cycloviz_paper.md)** · Notebook tour: **[notebooks/cycloviz_tour.ipynb](notebooks/cycloviz_tour.ipynb)** · Author: [Chris Kroenke](https://enzokro.dev)

![Bearing fault: periodic impacts ringing a resonance in the bifrequency plane](docs/bearing.png)

---

## Three citable packages

All three packages share version `0.2.0`, one mathematical specification, and a single citation ([`CITATION.cff`](CITATION.cff)):

| Package | Path | Stack | Role |
|---|---|---|---|
| **`cyclo_learn`** | [`packages/cyclo_learn`](packages/cyclo_learn) | Python, PyTorch | Signal composition, exact theory for sampled waveforms, calibrated estimators, blind detection, cyclic cumulants, and the `Experiment` class for notebooks and agents |
| **`cyclo_viz`** | [`packages/cyclo_viz`](packages/cyclo_viz) | Python, FastAPI, WebGL2 | Production web visualizer with six linked panels, live streaming, Canvas2D fallback when WebGL2 is unavailable, SigMF v1.2 export, Cyclo Overview, and pinned Errata |
| **`cyclo-viz`** | [`crates/cyclo_viz`](crates/cyclo_viz) (+ [`crates/cyclo_viz_py`](crates/cyclo_viz_py)) | Rust (`#![forbid(unsafe_code)]`) | Multithreaded `rustfft` and `rayon` estimators (`TSM`, `FSM`, `FAM`, `Fast-SC`, `SSCA`, `CMS`, `CAF`, blind search, streaming probe) with optional PyO3 `abi3` bindings into Python `cyclo_viz` |

A thin compatibility shim in [`cyclo/`](cyclo) forwards imports straight to `cyclo_learn`, so `import cyclo` and `import cyclo_learn` resolve to the same module objects.

---

## Quick start

### Python (`cyclo_learn` and `cyclo_viz`)

```bash
uv venv && uv pip install -e ".[dev]"        # or: pip install -e ".[dev]"
python -m cyclo_viz --open                   # http://127.0.0.1:8777  (--device auto|cpu|mps|cuda)
pytest                                        # unit, parity, engine, and server tests
```

Requires Python ≥ 3.11 and PyTorch ≥ 2.10. CPU paths also run on older PyTorch releases, while Apple Silicon MPS requires PyTorch ≥ 2.10 for complete op coverage.

Each Python subpackage can be installed on its own:

```bash
pip install ./packages/cyclo_learn            # core library for notebooks and research
pip install ./packages/cyclo_viz              # web visualizer and server
```

### Rust (`cyclo-viz` crate and optional native backend)

```bash
cargo test -p cyclo-viz --release
cargo run -p cyclo-viz --release --example benchmark
```

To build the optional PyO3 native extension (`cyclo_viz._native`) locally for 3× to 8× faster CPU planes and searches:

```bash
PYO3_PYTHON=.venv/bin/python cargo build --release -p cyclo-viz-py
# Linux: cp target/release/lib_native.so    packages/cyclo_viz/src/cyclo_viz/_native.abi3.so
# macOS: cp target/release/lib_native.dylib packages/cyclo_viz/src/cyclo_viz/_native.abi3.so
```

Select the compute backend with `CYCLO_BACKEND=auto|rust|torch`. The default (`auto`) uses Rust on CPU whenever `_native` is installed and PyTorch on MPS or CUDA.

---

## Core example (`cyclo_learn`)

```python
import cyclo_learn as cl
from cyclo_learn import Experiment, theory
from cyclo_learn.alphabets import alphabet
from cyclo_learn.pulses import RootRaisedCosine

# Compose a continuous signal; waveform and exact sampled theory transform together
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

# Notebook and agent experiment facade
exp = Experiment.from_preset("bearing", n=32768)
cmp = exp.compare(alpha=0.008, conj=False)
print(cmp.to_dict())
```

---

## Design principles

- **Deterministic fraction of time streams.** Every symbol, timing offset, and noise sample is a counter hashed function of `(seed, stream, index)` evaluated on float64 times with fractional cycle phase arithmetic (`2π·frac(f·t)`). Any window `[n₀, n₀ + N)` renders identically across CPU, MPS, and CUDA, even $10^{10}$ samples deep. Processes with infinite phase memory (CPM phase walks and Wiener oscillator phase noise) use dyadic bridge trees for $O(\log t)$ random access.
- **Compositional theory for sampled waveforms.** Every modulation reduces to PAM atoms $g\,e^{i2\pi f_0 t}\sum_k b_k\,\tilde{p}(t - kT - \varepsilon_k)$, including Laurent's exact PAM decomposition for CPM and GMSK, per subcarrier OFDM with cyclic prefix, DSSS, AM, and bearing impacts with independent timing jitter. Channel operators (`mix`, `delay`, `filter`, `conj`, `timescale`, `vibrate`, `phase_noise`, `+`, `×`) transform the waveform and its atoms together. Sampling aliases are summed explicitly, and at short rational $T$ the periodic sampled autocorrelation is evaluated directly so theory matches sampled waveforms without truncation error.
- **Calibrated estimators and blind detection.** `scf_slice` (TSM, with Gaussian improper $|S_c(2f)|^2$ and block jackknife error bars), `scf_fsm`, `fam`, `fast_sc` (window equalized by $R_w(\delta)$), `ssca` (padded 2× in $\alpha$ with full record `smooth_len`), `cms` (window equalized), `cyclic_autocorrelation`, `subband_probe`, and higher-order `cyclic_cumulants` share one symmetric phase convention. Blind `search` normalizes every cell against its exact Gaussian null variance (inflated per $\alpha$ block under impulsive excess) and screens candidates across eight time segments with an approximate $F(2, 14)$ consistency test.

![Rectangular pulses on the bifrequency map: estimate left, exact sampled theory right](docs/rect-wipe.png)

---

## The visualizer (`cyclo_viz`)

| Panel | Shows | Backing primitive |
|---|---|---|
| **Spectral correlation plane** | 3D WebGL2 surface or 2D map (`\|C^α(f)\|` or `\|S^α(f)\|`, non-conjugate or conjugate) with an interactive *est ⟷ theory* wipe and Canvas2D fallback when WebGL2 is absent | `fam` or `fast_sc` (Rust or PyTorch) |
| **Cycle domain profile** | $\max_f |C^\alpha(f)|$ with bounded Beta $H_0$ guide, blind SSCA detections (`J`/`K` to step), and theory markers | `search` + active plane profile |
| **α slice** | $S^\alpha(f)$ and $C^\alpha(f)$ at the selected $\alpha$ with calibrated $\pm 2\sigma$ Welch band and exact theory | `scf_slice(..., err=True)` |
| **Higher order** | Cyclic cumulant fingerprint $|C(n,m)|^{2/n}/P$ with batch standard errors over eight blocks, blind $f_0$ and $1/T$, and candidate signals | `blind.estimates` + `cyclic_cumulants` |
| **Channelizer** | Welch PSD and scrolling waterfall; click two subbands to correlate them | `psd` + `spectrogram` |
| **Subband probe** | Frame by frame demodulate products converging to $C^\alpha(f)$ inside the $1/\sqrt{K}$ null circle | `subband_probe` / `ProbeStream` |
| **Cyclic moments** | Time varying autocorrelation $R(t, \tau)$ synthesized from detected cycle frequencies, instantaneous power $R(t, 0)$, and mean $m(t)$ | `cyclic_autocorrelation` / `CAFStream` |

Sixteen curated scenes cover radio modulations (BPSK, QPSK, rectangular pulses, excess bandwidth, MSK, GMSK, OFDM, DSSS, overlapping mixtures), machinery and analog diagnostics (AM, Antoni's bearing fault), channel effects (vibrating platform Bessel sidebands, slow Doppler breathing, I/Q imbalance, Wiener phase noise), and stationary noise. Public uploads are disabled by default (`CYCLO_ALLOW_UPLOADS=0`). Any scene exports deterministically from $n_0 = 0$ as a SigMF v1.2 archive (`.sigmf.zip`), `.tim`, `.npy`, `.cf32`, JSON, or Python script.

---

## Validation and errata

- **Offline suite (`pytest`):** Tests primitives, analytical theory against independent discrete constructions, estimator calibration across 14 signal scenarios, CPM Laurent identities, Wiener phase noise, blind estimation across 32 cases, detection null statistics, Python and Rust numerical parity (`tests/test_rust_parity.py`), session engine paths, and HTTP/WebSocket endpoints.
- **External validation (`pytest validation`):** Fetches pinned public datasets and implementations on demand (verified by SHA-256, never redistributed): Antoni's `CPS_W` (independent anchor with zero discrepancies) and `Fast-SC`, Buzzoni's `CMSfun`, Markowski's `libcsp`, Leong's `phwl/cyclostationary`, `PySDR` Ch. 22, Casagrande Hirono's `cyclostationarity_analysis`, Da Costa's (1996) `AUTOSSCA` and `AUTOFAM`, and Spooner's Verification Guide and Gallery.
- **Errata ledger:** [`docs/errata.md`](docs/errata.md) (rendered live at `https://cycloviz.com/#errata`) records 64 pinned entries (34 external, 30 internal to CycloViz) across four verification classes (*Measured and held*, *Inferred from output*, *Source only*, *Open*). Full comparative notes live in [`docs/landscape.md`](docs/landscape.md).

---

## Reproducing the paper and figures

```bash
python paper/generate_figures.py              # regenerates paper/figures/* and paper/results.json
```

See [`paper/cycloviz_paper.md`](paper/cycloviz_paper.md) and [`paper/references.bib`](paper/references.bib) for the manuscript and bibliography.

## Citation

If you use `cyclo_learn`, `cyclo_viz`, or the Rust `cyclo-viz` crate, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{kroenke2026cycloviz,
  author  = {Chris Kroenke},
  title   = {Calibrating Cyclostationary Signal Analysis: Exact Sampled Theory, Errata, and the {CycloViz} Suite},
  year    = {2026},
  version = {0.2.0},
  license = {MIT},
  url     = {https://cycloviz.com},
  note    = {Packages: cyclo\_learn (Python), cyclo\_viz (Python), cyclo-viz (Rust). Source: https://github.com/enzokro/cyclo-viz}
}
```

## License

MIT. See [LICENSE](LICENSE).
