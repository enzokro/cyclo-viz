# CycloViz

**Calibrated theory, estimators, and interactive visualization for cyclostationary signal processing.**

**[cycloviz.com](https://cycloviz.com)** · **[Paper](paper/cycloviz_paper.md)** · **[Quick tour](notebooks/cycloviz_tour.ipynb)** · **[Full tutorial](notebooks/cyclostationarity_tutorial.ipynb)** · **[Errata](docs/errata.md)** · [Chris Kroenke](https://enzokro.dev)

![Bearing fault in the CycloViz 3D spectral coherence plane](docs/bearing.png)

## Packages

All three packages share version `0.2.0`, one mathematical specification, and one citation ([`CITATION.cff`](CITATION.cff)):

| Package | Path | Stack | Purpose |
|---|---|---|---|
| **`cyclo_learn`** | [`packages/cyclo_learn`](packages/cyclo_learn) | Python, PyTorch | Signal composition, exact sampled theory, calibrated estimators, blind detection, cyclic cumulants, and the `Experiment` API for notebooks and agents |
| **`cyclo_viz`** | [`packages/cyclo_viz`](packages/cyclo_viz) | Python, FastAPI, WebGL2 | Interactive visualizer (six linked panels, live streaming, Canvas2D fallback, SigMF v1.2 export, Cyclo Overview, Errata) |
| **`cyclo-viz`** | [`crates/cyclo_viz`](crates/cyclo_viz) | Rust (`#![forbid(unsafe_code)]`) | Multithreaded `rustfft` + `rayon` estimators (`TSM`, `FSM`, `FAM`, `Fast-SC`, `SSCA`, `CMS`, `CAF`, blind search) with optional PyO3 bindings ([`crates/cyclo_viz_py`](crates/cyclo_viz_py)) |

Existing imports (`import cyclo`) continue to work through a thin shim in [`cyclo/`](cyclo) that aliases `cyclo_learn`.

## Quick start

```bash
# Python (requires Python >= 3.11, PyTorch >= 2.10 for MPS)
uv venv && uv pip install -e ".[dev]"        # or install ./packages/cyclo_learn or ./packages/cyclo_viz
python -m cyclo_viz --open                   # http://127.0.0.1:8777  (--device auto|cpu|mps|cuda)
pytest                                       # unit, parity, engine, and server tests
```

```bash
# Rust crate and optional 3x to 8x faster CPU native backend for cyclo_viz
cargo test -p cyclo-viz --release
cargo run -p cyclo-viz --release --example benchmark

PYO3_PYTHON=.venv/bin/python cargo build --release -p cyclo-viz-py
# Copy lib_native.{so,dylib} to packages/cyclo_viz/src/cyclo_viz/_native.abi3.so (CYCLO_BACKEND=auto|rust|torch)
```

## Example (`cyclo_learn`)

```python
import cyclo_learn as cl
from cyclo_learn import Experiment, theory
from cyclo_learn.alphabets import alphabet
from cyclo_learn.pulses import RootRaisedCosine

# Compose a signal; waveform and exact sampled theory transform together
T = 10.0
bpsk = cl.pam(alphabet("bpsk"), RootRaisedCosine(T, 0.35), T, key=1, seed=0)
proc = bpsk.delay(2.5).mix(0.05) * 0.8 + cl.awgn(0.1, seed=0)
x = proc.render(1 << 16)

# Estimate and check against exact theory
f, S, C, E = cl.scf_slice(x, alpha=0.1, nchan=256, err=True)
dets = cl.search(x, conj=True)
for ft in theory.features(proc, f, conj=True, alpha_range=(-0.5, 0.5)):
    print(f"{ft.label:12s}  alpha={ft.alpha:+.3f}  |C|_max={ft.strength:.3f}")

# Curated preset experiment (16 RF and machinery scenes)
exp = Experiment.from_preset("bearing", n=32768)
print(exp.compare(alpha=0.008).to_dict())
```

## What makes it calibrated

- **Deterministic streams.** Samples are counter hashed functions of `(seed, stream, index)` on float64 times, with dyadic bridges for CPM phase walks and Wiener phase noise. Any window renders identically on CPU, MPS, and CUDA.
- **Exact sampled theory.** Every modulation reduces to PAM atoms (including Laurent CPM/GMSK, OFDM, DSSS, AM, and bearing impacts with independent timing jitter). Channel operators transform waveform and atoms together, summing sampling aliases explicitly and evaluating periodic discrete correlation directly at short rational `T`.
- **Unified estimators and blind detection.** `TSM`, `FSM`, `FAM`, `Fast-SC`, `SSCA`, `CMS`, `CAF`, and cyclic cumulants share one symmetric lag convention, full record `smooth_len`, 2× $\alpha$ padding, and $R_w(\delta)$ strip equalization. `scf_slice(..., err=True)` includes improper $|S_c(2f)|^2$ variance pairings; blind `search` calibrates every cell against its Gaussian null variance with empirical excess inflation and an eight segment consistency screen.

![Rectangular pulses in 2D Map mode with the 50/50 estimate and theory wipe](docs/rect-wipe.png)

## Visualizer (`cyclo_viz`)

| Panel | View | Backing call |
|---|---|---|
| **Spectral correlation plane** | 3D WebGL2 surface or 2D map (`\|C\|` / `\|S\|`, NC / Conj) with *est ⟷ theory* wipe and Canvas2D fallback | `fam`, `fast_sc` |
| **Cycle domain profile** | $\max_f \|C^\alpha(f)\|$ with Beta $H_0$ guide, blind detections, and theory markers | `search` |
| **α slice & Higher order** | Single $\alpha$ cross spectrum with $\pm 2\sigma$ Welch band, or sixth order cyclic cumulants | `scf_slice`, `cyclic_cumulants` |
| **Channelizer & Probe** | Welch PSD, waterfall, and frame by frame demodulate products inside the $1/\sqrt{K}$ null circle | `psd`, `subband_probe` |
| **Cyclic moments** | Time varying autocorrelation $R(t, \tau)$, instantaneous power $R(t, 0)$, and mean $m(t)$ | `cyclic_autocorrelation` |

Sixteen scenes span RF modulations, bearing faults, channel warps, I/Q imbalance, phase noise, and stationary noise. Public uploads stay disabled (`CYCLO_ALLOW_UPLOADS=0`); any scene exports deterministically from $n_0 = 0$ as SigMF v1.2 (`.sigmf.zip`), `.tim`, `.npy`, `.cf32`, JSON, or Python.

## Validation, errata, and reproduction

- **Tests (`pytest`, `cargo test -p cyclo-viz --release`):** Covers exact theory, 14 estimator scenarios, CPM, phase noise, 32 blind cases, null statistics, Python/Rust parity (`7.7e-8` coherence RMS), and server endpoints.
- **External audit (`pytest validation`, [`docs/errata.md`](docs/errata.md)):** 64 pinned entries (34 across ten public codebases and datasets, 30 internal fixes) anchored independently against Antoni's `CPS_W` (zero discrepancies). Full notes in [`docs/landscape.md`](docs/landscape.md).
- **Paper and figures:** Run `python paper/generate_figures.py` to regenerate `paper/figures/*` and `paper/results.json` for [`paper/cycloviz_paper.md`](paper/cycloviz_paper.md).

## Citation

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

MIT License. See [LICENSE](LICENSE).
