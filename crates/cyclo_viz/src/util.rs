//! Core numeric primitives: analysis windows, smooth FFT lengths, exact modular phase rotations,
//! periodic Catmull–Rom PSD interpolation, and counter-based SplitMix64 randomness.

use std::f64::consts::PI;

use num_complex::{Complex32, Complex64};

pub const TAU: f64 = 2.0 * PI;

/// Supported periodic analysis windows, matching `cyclo_learn._util.window`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Window {
    Hann,
    Hamming,
    Blackman,
    Rect,
}

impl Window {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "hann" | "hanning" => Ok(Self::Hann),
            "hamming" => Ok(Self::Hamming),
            "blackman" => Ok(Self::Blackman),
            "rect" | "boxcar" => Ok(Self::Rect),
            other => Err(format!(
                "unknown window {other:?}; expected hann, hamming, blackman, or rect"
            )),
        }
    }
}

/// Periodic window of length `n` in `f64` (matches PyTorch `periodic=True` windows).
pub fn make_window_f64(kind: Window, n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let nf = n as f64;
    match kind {
        Window::Rect => vec![1.0; n],
        Window::Hann => (0..n)
            .map(|k| 0.5 * (1.0 - (TAU * (k as f64) / nf).cos()))
            .collect(),
        Window::Hamming => (0..n)
            .map(|k| 0.54 - 0.46 * (TAU * (k as f64) / nf).cos())
            .collect(),
        Window::Blackman => (0..n)
            .map(|k| {
                let p = TAU * (k as f64) / nf;
                0.42 - 0.5 * p.cos() + 0.08 * (2.0 * p).cos()
            })
            .collect(),
    }
}

/// Periodic window of length `n` in `f32`.
pub fn make_window(kind: Window, n: usize) -> Vec<f32> {
    make_window_f64(kind, n).into_iter().map(|v| v as f32).collect()
}

/// `e^{i 2π cycles}` with argument reduced modulo 1 in `f64` so phases stay exact at `n0 ~ 10^10`.
#[inline]
pub fn cis_cycles_f64(cycles: f64) -> Complex64 {
    let theta = TAU * cycles.rem_euclid(1.0);
    Complex64::new(theta.cos(), theta.sin())
}

/// `e^{i 2π cycles}` returned as `Complex32`.
#[inline]
pub fn cis_cycles_f32(cycles: f64) -> Complex32 {
    let c = cis_cycles_f64(cycles);
    Complex32::new(c.re as f32, c.im as f32)
}

/// Centred DFT frequency bins `(k - n/2) / n` for `k = 0..n` in `f64`.
pub fn centered_freqs(n: usize) -> Vec<f64> {
    let half = (n / 2) as f64;
    let nf = n as f64;
    (0..n).map(|k| (k as f64 - half) / nf).collect()
}

/// Largest multiple of `unit` not exceeding `n` whose cofactor is 5-smooth (factors 2, 3, 5).
pub fn smooth_len(n: usize, unit: usize) -> usize {
    let unit = unit.max(1);
    let m = (n / unit).max(1);
    let mut best = 1usize;
    let mut p2 = 1usize;
    while p2 <= m {
        let mut p3 = p2;
        while p3 <= m {
            let mut p5 = p3;
            while p5 <= m {
                if p5 > best {
                    best = p5;
                }
                match p5.checked_mul(5) {
                    Some(next) => p5 = next,
                    None => break,
                }
            }
            match p3.checked_mul(3) {
                Some(next) => p3 = next,
                None => break,
            }
        }
        match p2.checked_mul(2) {
            Some(next) => p2 = next,
            None => break,
        }
    }
    best * unit
}

/// Periodic Catmull–Rom cubic interpolation of a centred Welch PSD `s0` (length `nchan`) at `f`.
#[inline]
pub fn psd_at(s0: &[f32], f: f32) -> f32 {
    let n = s0.len() as isize;
    let u = f * (n as f32) + ((n / 2) as f32);
    let jf = u.floor();
    let t = u - jf;
    let j = jf as isize;
    let idx = |k: isize| -> usize { (j + k).rem_euclid(n) as usize };
    let p0 = s0[idx(-1)];
    let p1 = s0[idx(0)];
    let p2 = s0[idx(1)];
    let p3 = s0[idx(2)];
    let v = p1
        + 0.5
            * t
            * (p2 - p0
                + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3
                    + t * (3.0 * (p1 - p2) + p3 - p0)));
    v.max(p1.min(p2) * 0.5)
}

/// Bounded `H₀` coherence² quantile for mean `μ = E[|C|²] ∈ [0, 1)` across `cells` tests.
pub fn beta_guide(mu: f64, cells: f64, pfa: f64) -> f64 {
    if mu <= 0.0 || cells <= 0.0 {
        return 0.0;
    }
    if mu >= 0.999 {
        return 1.0;
    }
    let p = (pfa / cells.max(1.0)).clamp(1e-300, 1.0);
    1.0 - p.powf(mu / (1.0 - mu))
}

/// `fftshift` of a 1-D slice into a newly allocated `Vec`.
pub fn fftshift<T: Copy>(src: &[T]) -> Vec<T> {
    let n = src.len();
    let split = n - n / 2; // matches numpy.fft.fftshift for both even and odd n
    let mut out = Vec::with_capacity(n);
    out.extend_from_slice(&src[split..]);
    out.extend_from_slice(&src[..split]);
    out
}

/// In-place `fftshift` on a slice.
pub fn fftshift_in_place<T>(buf: &mut [T]) {
    let n = buf.len();
    if n > 1 {
        buf.rotate_left(n - n / 2);
    }
}

/// SplitMix64 hash mixer producing deterministic 64-bit integers.
#[inline]
pub fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Uniform `[0, 1)` sample addressed by `(seed, key, index)`.
#[inline]
pub fn hash_uniform(seed: u64, key: u64, index: i64) -> f64 {
    let base = splitmix64(seed ^ splitmix64(key));
    let z = splitmix64((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(base));
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Standard normal draw via Box–Muller from two counter-addressed SplitMix64 uniforms.
#[inline]
pub fn hash_normal_pair(seed: u64, key: u64, index: i64) -> (f64, f64) {
    let u1 = hash_uniform(seed, key, index * 2).max(1e-16);
    let u2 = hash_uniform(seed, key, index * 2 + 1);
    let r = (-2.0 * u1.ln()).sqrt();
    let th = TAU * u2;
    (r * th.cos(), r * th.sin())
}
