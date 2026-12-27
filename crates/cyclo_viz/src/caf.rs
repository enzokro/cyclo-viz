//! Time-domain cyclic moments: cyclic mean, symmetric cyclic autocorrelation `R^α(τ)`,
//! streaming `CAFStream`, time-varying synthesis `tv_autocorr`, and first-order line extraction.

use std::collections::VecDeque;

use num_complex::{Complex32, Complex64};
use rayon::prelude::*;
use rustfft::FftPlanner;

use crate::util::{cis_cycles_f32, cis_cycles_f64, fftshift_in_place, make_window, Window};

/// First-order additive sine wave detected by `find_lines`.
#[derive(Debug, Clone, Copy)]
pub struct Line {
    pub freq: f64,
    pub amp: Complex64,
    pub stat: f64,
}

/// First-order cyclic moments `M^α = ⟨x(t) · e^{-i 2π α t}⟩`.
pub fn cyclic_mean(x: &[Complex32], alphas: &[f64], n0: i64) -> Vec<Complex32> {
    let n = x.len();
    if n == 0 {
        return vec![Complex32::new(0.0, 0.0); alphas.len()];
    }
    let nf = n as f64;
    alphas
        .par_iter()
        .map(|&a| {
            let mut acc = Complex64::new(0.0, 0.0);
            for (i, &xi) in x.iter().enumerate() {
                let e = cis_cycles_f64(-a * ((n0 + i as i64) as f64));
                acc += Complex64::new(xi.re as f64, xi.im as f64) * e;
            }
            Complex32::new((acc.re / nf) as f32, (acc.im / nf) as f32)
        })
        .collect()
}

/// Symmetric cyclic autocorrelation `R^α(τ) = ⟨x(t + τ/2) x^{(*)}(t − τ/2) e^{-i 2π α t}⟩`,
/// returned row-major with shape `(alphas.len(), taus.len())`.
pub fn caf(
    x: &[Complex32],
    alphas: &[f64],
    taus: &[i64],
    conj: bool,
    n0: i64,
) -> Result<Vec<Complex32>, String> {
    let n = x.len();
    if alphas.is_empty() || taus.is_empty() {
        return Ok(Vec::new());
    }
    let tmax = taus.iter().map(|t| t.unsigned_abs() as usize).max().unwrap_or(0);
    if tmax >= n {
        return Err(format!("max lag |τ| = {tmax} must be strictly less than record length {n}"));
    }

    // Precompute one rotated sequence per α, then accumulate pure dot products across all lags τ
    let rows: Vec<Vec<Complex32>> = alphas
        .par_iter()
        .map(|&a| {
            let x_rot: Vec<Complex32> = x
                .iter()
                .enumerate()
                .map(|(i, &xi)| {
                    let y = if conj { xi } else { xi.conj() };
                    let e = cis_cycles_f64(-a * ((n0 + i as i64) as f64));
                    y * Complex32::new(e.re as f32, e.im as f32)
                })
                .collect();
            let mut row = Vec::with_capacity(taus.len());
            for &tau in taus {
                let t_abs = tau.unsigned_abs() as usize;
                let len = n - t_abs;
                let count = len as f64;
                let (xs, xr) = if tau >= 0 {
                    (&x[t_abs..n], &x_rot[..len])
                } else {
                    (&x[..len], &x_rot[t_abs..n])
                };
                // Chunked f32→f64 dot product keeps full accuracy while enabling SIMD vectorisation
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (cs, cr) in xs.chunks(256).zip(xr.chunks(256)) {
                    let (mut bre, mut bim) = (0.0f32, 0.0f32);
                    for (&a_v, &b_v) in cs.iter().zip(cr.iter()) {
                        bre += a_v.re * b_v.re - a_v.im * b_v.im;
                        bim += a_v.re * b_v.im + a_v.im * b_v.re;
                    }
                    re += bre as f64;
                    im += bim as f64;
                }
                let sym = cis_cycles_f64(-0.5 * a * (tau as f64));
                let v = Complex64::new(re / count, im / count) * sym;
                row.push(Complex32::new(v.re as f32, v.im as f32));
            }
            row
        })
        .collect();

    Ok(rows.into_iter().flatten().collect())
}

/// Streaming zero-padding-free symmetric cyclic autocorrelation accumulator.
pub struct CafStream {
    pub alphas: Vec<f64>,
    pub taus: Vec<i64>,
    pub conj: bool,
    tmax: usize,
    sym: Vec<Complex64>,
    hist: Vec<Complex32>,
    hist_n0: i64,
    sum: Vec<Complex64>,
    pub count: usize,
}

impl CafStream {
    pub fn new(alphas: Vec<f64>, taus: Vec<i64>, conj: bool) -> Self {
        let tmax = taus.iter().map(|t| t.unsigned_abs() as usize).max().unwrap_or(0);
        let mut sym = Vec::with_capacity(alphas.len() * taus.len());
        for &a in &alphas {
            for &t in &taus {
                sym.push(cis_cycles_f64(-0.5 * a * (t as f64)));
            }
        }
        let sz = alphas.len() * taus.len();
        Self {
            alphas,
            taus,
            conj,
            tmax,
            sym,
            hist: Vec::new(),
            hist_n0: 0,
            sum: vec![Complex64::new(0.0, 0.0); sz],
            count: 0,
        }
    }

    pub fn push(&mut self, x_new: &[Complex32], n0: i64) -> Option<(Vec<Complex32>, usize)> {
        if self.alphas.is_empty() || self.taus.is_empty() {
            return None;
        }
        if self.hist.is_empty() {
            self.hist_n0 = n0;
        }
        self.hist.extend_from_slice(x_new);
        let lo = self.tmax;
        let hi = self.hist.len().saturating_sub(self.tmax);
        if hi <= lo {
            return None;
        }
        let n = hi - lo;
        let nt = self.taus.len();
        for (ai, &a) in self.alphas.iter().enumerate() {
            for (ti, &tau) in self.taus.iter().enumerate() {
                let mut acc = Complex64::new(0.0, 0.0);
                for k in 0..n {
                    let idx = lo + k;
                    let idx_lag = (idx as isize + tau as isize) as usize;
                    let y = if self.conj { self.hist[idx] } else { self.hist[idx].conj() };
                    let p = self.hist[idx_lag] * y;
                    let e = cis_cycles_f64(-a * ((self.hist_n0 + idx as i64) as f64));
                    acc += Complex64::new(p.re as f64, p.im as f64) * e;
                }
                self.sum[ai * nt + ti] += acc * self.sym[ai * nt + ti];
            }
        }
        self.count += n;
        let drop_n = hi - self.tmax;
        self.hist.drain(..drop_n);
        self.hist_n0 += drop_n as i64;
        let inv = 1.0 / (self.count as f64);
        let out: Vec<Complex32> = self
            .sum
            .iter()
            .map(|c| Complex32::new((c.re * inv) as f32, (c.im * inv) as f32))
            .collect();
        Some((out, self.count))
    }
}

/// Synthesise `R(t, τ) = Σ_α R^α(τ) e^{i 2π α t}`, returned row-major `(t.len(), n_taus)`.
pub fn tv_autocorr(coef: &[Complex32], alphas: &[f64], n_taus: usize, t: &[f64]) -> Vec<Complex32> {
    let mut out = vec![Complex32::new(0.0, 0.0); t.len() * n_taus];
    for (ti, &tt) in t.iter().enumerate() {
        let row = &mut out[ti * n_taus..(ti + 1) * n_taus];
        for (ai, &a) in alphas.iter().enumerate() {
            let e = cis_cycles_f32(a * tt);
            let src = &coef[ai * n_taus..(ai + 1) * n_taus];
            for j in 0..n_taus {
                row[j] += src[j] * e;
            }
        }
    }
    out
}

/// Detect additive first-order sine waves standing out of a running-median periodogram floor.
pub fn find_lines(
    x: &[Complex32],
    pfa: f64,
    pad: usize,
    smooth: usize,
    max_lines: Option<usize>,
    n0: i64,
) -> Vec<Line> {
    let n = x.len();
    if n < 8 {
        return Vec::new();
    }
    let m = n * pad.max(1);
    let w = make_window(Window::Blackman, n);
    let w2: f32 = w.iter().map(|&v| v * v).sum();
    let mut buf = vec![Complex32::new(0.0, 0.0); m];
    for i in 0..n {
        buf[i] = x[i] * w[i];
    }
    let mut planner = FftPlanner::<f32>::new();
    planner.plan_fft_forward(m).process(&mut buf);
    fftshift_in_place(&mut buf);
    let p: Vec<f32> = buf.iter().map(|c| c.norm_sqr() / w2).collect();

    let mut sm = smooth.min(m);
    if sm % 2 == 0 {
        sm = sm.saturating_sub(1).max(1);
    }
    let half = sm / 2;
    let ln2 = std::f32::consts::LN_2;
    let thresh_fac = ((m as f64) / pfa).ln() as f32;

    // Running median via small sorted sliding window (sm <= 257)
    let mut floor = vec![1e-30f32; m];
    let mut win: Vec<f32> = Vec::with_capacity(sm);
    let mut queue: VecDeque<f32> = VecDeque::with_capacity(sm);
    for j in 0..sm {
        let v = p[(m + j - half) % m];
        queue.push_back(v);
        let pos = win.partition_point(|&z| z < v);
        win.insert(pos, v);
    }
    for i in 0..m {
        floor[i] = (win[half] / ln2).max(1e-30);
        if i + 1 < m {
            let old = queue.pop_front().unwrap();
            let old_pos = win.partition_point(|&z| z < old);
            win.remove(old_pos);
            let nv = p[(i + half + 1) % m];
            queue.push_back(nv);
            let new_pos = win.partition_point(|&z| z < nv);
            win.insert(new_pos, nv);
        }
    }

    let mut idx: Vec<usize> = Vec::new();
    for i in 0..m {
        let left = p[(i + m - 1) % m];
        let right = p[(i + 1) % m];
        if p[i] > left && p[i] >= right && p[i] > floor[i] * thresh_fac {
            idx.push(i);
        }
    }
    idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
    if let Some(lim) = max_lines {
        idx.truncate(lim);
    }

    let nf = n as f64;
    let mf = m as f64;
    idx.into_iter()
        .map(|i| {
            let a = p[(i + m - 1) % m].sqrt() as f64;
            let b = p[i].sqrt() as f64;
            let c = p[(i + 1) % m].sqrt() as f64;
            let den = a - 2.0 * b + c;
            let d = if den.abs() > 1e-30 { 0.5 * (a - c) / den } else { 0.0 };
            let freq = ((i as f64 + d) / mf).rem_euclid(1.0) - 0.5;
            let mut amp = Complex64::new(0.0, 0.0);
            for (k, &xk) in x.iter().enumerate() {
                let e = cis_cycles_f64(-freq * ((n0 + k as i64) as f64));
                amp += Complex64::new(xk.re as f64, xk.im as f64) * e;
            }
            Line {
                freq,
                amp: amp / nf,
                stat: (p[i] / floor[i]) as f64,
            }
        })
        .collect()
}
