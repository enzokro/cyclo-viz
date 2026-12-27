//! Deterministic counter-based synthetic signals (SplitMix64) for standalone Rust testing,
//! examples, and cross-language benchmarks.

use num_complex::Complex32;

use crate::util::{cis_cycles_f64, hash_normal_pair, hash_uniform, TAU};

/// Circular complex white Gaussian noise with total power `power` (PSD = `power`, `fs = 1`).
pub fn awgn(n: usize, power: f64, seed: u64) -> Vec<Complex32> {
    let s = (0.5 * power).sqrt();
    (0..n)
        .map(|i| {
            let (g1, g2) = hash_normal_pair(seed, 9999, i as i64);
            Complex32::new((s * g1) as f32, (s * g2) as f32)
        })
        .collect()
}

/// Rectangular-pulse BPSK at symbol rate `rate` and carrier `carrier`, with additive AWGN at `noise_db`.
pub fn bpsk_rect(n: usize, rate: f64, carrier: f64, noise_db: f64, seed: u64) -> Vec<Complex32> {
    let t_sym = 1.0 / rate;
    let n_pow = 10.0f64.powf(noise_db / 10.0);
    let n_sd = (0.5 * n_pow).sqrt();
    (0..n)
        .map(|i| {
            let t = i as f64;
            let k = ((t + 0.5 * t_sym) / t_sym).floor() as i64;
            let sym = if hash_uniform(seed, 1, k) < 0.5 { -1.0 } else { 1.0 };
            let sig = cis_cycles_f64(carrier * t) * sym;
            let (g1, g2) = hash_normal_pair(seed, 9999, i as i64);
            Complex32::new((sig.re + n_sd * g1) as f32, (sig.im + n_sd * g2) as f32)
        })
        .collect()
}

/// Bearing-fault impact train ringing a damped structural resonance (`f_r`, `damping`) with
/// i.i.d. non-cumulative timing jitter `t_k = kT + ε_k`, plus AWGN at `noise_db`.
#[allow(clippy::too_many_arguments)]
pub fn bearing_impacts(
    n: usize,
    rate: f64,
    resonance: f64,
    damping: f64,
    jitter_frac: f64,
    noise_db: f64,
    seed: u64,
) -> Vec<Complex32> {
    let t_sym = 1.0 / rate;
    let a = std::f64::consts::PI * damping;
    let hi = 9.0 / a;
    let amp_norm = (4.0 * a * t_sym * (1.0 + (a / (TAU * resonance)).powi(2))).sqrt();
    let sigma = jitter_frac * t_sym;
    let jmax = 4.0 * sigma;
    let n_pow = 10.0f64.powf(noise_db / 10.0);
    let n_sd = (0.5 * n_pow).sqrt();

    let mut out = vec![Complex32::new(0.0, 0.0); n];
    let k_lo = (-(hi + jmax) / t_sym).floor() as i64;
    let k_hi = ((n as f64 + jmax) / t_sym).ceil() as i64;
    for k in k_lo..=k_hi {
        let (j_raw, _) = hash_normal_pair(seed, 50001, k);
        let tk = (k as f64) * t_sym + (j_raw * sigma).clamp(-jmax, jmax);
        let ak = if hash_uniform(seed, 1, k) < 0.5 { 0.8 } else { 1.2 } / (1.0 + 0.04f64).sqrt();
        let i0 = tk.ceil().max(0.0) as usize;
        let i1 = ((tk + hi).floor() as usize + 1).min(n);
        for (i, slot) in out.iter_mut().enumerate().take(i1).skip(i0) {
            let dt = i as f64 - tk;
            let val = ak * amp_norm * (-a * dt).exp() * (TAU * resonance * dt).sin();
            slot.re += val as f32;
        }
    }
    for (i, c) in out.iter_mut().enumerate() {
        let (g1, g2) = hash_normal_pair(seed, 9999, i as i64);
        c.re += (n_sd * g1) as f32;
        c.im += (n_sd * g2) as f32;
    }
    out
}
