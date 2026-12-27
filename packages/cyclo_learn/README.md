# `cyclo_learn`

**Principled cyclostationary signal processing in Python & PyTorch — built for notebooks, research, and agentic experimentation.**

`cyclo_learn` pairs compositional continuous-time signal synthesis with **exact discrete-time analytical theory**, calibrated second-order spectral correlation estimators (TSM, FSM, FAM, SSCA, CMS, Fast-SC), blind cycle-frequency and parameter estimation, and higher-order cyclic cumulants.

Every signal is an infinite deterministic function of absolute sample time (`n0`), built from PAM atoms and exact operators (`delay`, `mix`, `filter`, `conj`, `timescale`, `vibrate`, `phase_noise`, `iq_imbalance`). Because operators transform waveform and atoms together, `cyclo_learn.theory` computes the exact sampled-signal spectral correlation — including discrete-time aliasing — for any scene you compose.

## Quickstart

```python
import cyclo_learn as cl

# 1. One-line curated benchmark experiment (16 RF & machinery scenes)
exp = cl.Experiment.from_preset("bearing", n=32768)
report = exp.compare(alpha=0.008)          # TSM slice ± 2σ vs exact sampled theory
print(report.to_dict())

# 2. Or compose signals algebraically
T = 10.0
bpsk = cl.pam(cl.alphabet("bpsk"), cl.pulses.RootRaisedCosine(T, 0.35), T, key=1, seed=0)
proc = bpsk.delay(2.5).mix(0.05) * 0.8 + cl.awgn(0.1, seed=0)
x = proc.render(1 << 16)

# 3. Estimate and detect blindly
plane = cl.fam(x, nchan=64)
dets = cl.search(x, nchan=64, conj=True)
est = cl.blind.estimates(x)
```

In Jupyter notebooks, `Process`, `Plane`, `Slice`, `SearchResult`, `Experiment`, and `ComparisonResult` render compact HTML summary cards automatically, and `.plot()` draws publication-ready figures when `matplotlib` is installed.

## Companion packages

- **`cyclo_learn`** (this package): Reference PyTorch theory, signal composition, estimators, and notebook/agent experimentation.
- **`cyclo_viz`** (Python): Live interactive WebGL2/Canvas2D dashboard and FastAPI server ([https://cycloviz.com](https://cycloviz.com)).
- **`cyclo-viz`** (Rust crate): Multi-core Rayon + RustFFT production DSP estimators calibrated against `cyclo_learn` theory.

## License & Citation

MIT License — see `LICENSE` and `CITATION.cff` at [https://github.com/enzokro/cyclo-viz](https://github.com/enzokro/cyclo-viz).
