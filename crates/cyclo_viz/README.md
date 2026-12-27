# `cyclo-viz` (Rust)

Calibrated, multithreaded cyclostationary signal processing estimators in Rust (`rustfft` and `rayon`, `#![forbid(unsafe_code)]`, with zero Python or C runtime dependencies).

Every estimator matches the sampled signal conventions and calibration verified in `cyclo_learn`:

- Time in samples, frequency in cycles per sample (`fs = 1`), and symmetric lag products `x(t + τ/2) x*(t − τ/2)` referenced to absolute sample time `n0`.
- Full record `smooth_len` (2·3·5 smooth) frame lengths and configurable $\alpha$ zero padding (`pad = 2` default) so features between grid bins are not scalloped or truncated.
- Strip offset window equalization `R_w(δ)` in FAM, Fast-SC, and CMS, paired with periodic Catmull–Rom PSD interpolation for bounded coherence.
- Calibrated Gaussian and improper Isserlis `H₀` variance models (`null_variance`, bounded Beta quantiles `fam_guide` and `fast_sc_guide`, and eight segment `F(2, 14)` consistency confirmation in `search`).

## Quickstart

```rust
use cyclo_viz::{fam_image, fam_guide, scf_slice, search, signals};

let x = signals::bpsk_rect(65536, 0.1, 0.05, -10.0, 1);

// Single-α slice with ±1σ Welch standard error (including improper pairing)
let sl = scf_slice(&x, 0.1, 256, None, cyclo_viz::Window::Hann, false, 0, true).unwrap();

// Display-grid FAM plane and calibrated H₀ coherence guide
let img = fam_image(&x, 64, false, 256, 64, (0.0, 0.5), 2048, 0, 2).unwrap();
let guide = fam_guide(&img, 1e-3);

// Blind SSCA cycle-frequency search
let res = search(&x, 64, false, 1e-3, 2).unwrap();
println!("{} detections (H0 guide = {:.3})", res.detections.len(), guide);
```

## Tests and benchmarks

```bash
cargo test -p cyclo-viz --release
cargo run -p cyclo-viz --release --example benchmark
```

## License

MIT. See `LICENSE` and `CITATION.cff` in the repository root.
