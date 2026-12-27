//! Second-order spectral correlation and coherence estimators:
//! TSM (`scf_slice`), FSM (`scf_fsm`), FAM (`fam_image` / `fam_guide`),
//! Fast-SC (`fast_sc_image` / `fast_sc_guide`), SSCA (`ssca`), CMS (`cms`),
//! and streaming sub-band probes (`subband_probe`, `ProbeStream`).

use std::sync::Arc;

use num_complex::{Complex32, Complex64};
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};

use crate::spectral::{demod_table, demodulate, stft};
use crate::util::{
    beta_guide, centered_freqs, cis_cycles_f32, cis_cycles_f64, fftshift_in_place, make_window,
    make_window_f64, psd_at, smooth_len, Window,
};

/// Single-α spectral correlation and coherence slice (`scf_slice`, `scf_fsm`).
#[derive(Debug, Clone)]
pub struct Slice {
    pub f: Vec<f64>,
    pub s: Vec<Complex32>,
    pub c: Vec<Complex32>,
    pub err: Option<Vec<f32>>,
    pub alpha: f64,
    pub conj: bool,
    pub method: &'static str,
}

/// Summary of in-view null-cell coherence² statistics used by `fam_guide` and `fast_sc_guide`.
#[derive(Debug, Clone, Copy)]
pub struct GuideNull {
    pub mu: f64,
    pub cells: f64,
    pub mu_self: f64,
    pub self_cells: f64,
}

/// Display-grid pooled bifrequency plane (`rows × cols` row-major) plus cycle-domain profile.
#[derive(Debug, Clone)]
pub struct PlaneImage {
    pub s: Vec<f32>,
    pub c: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub alpha: Vec<f64>,
    pub f: Vec<f64>,
    pub profile: Vec<f32>,
    pub profile_alpha: Vec<f64>,
    pub df: f64,
    pub dalpha: f64,
    pub dt: f64,
    pub k: f64,
    pub null: GuideNull,
}

/// Full SSCA strip plane `(m_rows × nchan)` row-major, used directly or fed to `detect::search`.
#[derive(Debug, Clone)]
pub struct SscaPlane {
    pub s: Vec<Complex32>,
    pub c_abs: Vec<f32>,
    pub fk: Vec<f64>,
    pub n_eff: usize,
    pub m_rows: usize,
    pub nchan: usize,
    pub conj: bool,
    pub df: f64,
    pub dalpha: f64,
    pub dt: f64,
    pub k: f64,
}

/// Cyclic modulation spectrum plane `(n_alpha × nchan)` row-major.
#[derive(Debug, Clone)]
pub struct CmsPlane {
    pub s: Vec<Complex32>,
    pub c: Vec<Complex32>,
    pub alpha: Vec<f64>,
    pub f: Vec<f64>,
    pub df: f64,
    pub dalpha: f64,
    pub dt: f64,
    pub k: f64,
}

#[inline]
fn coherence_val(s: Complex32, d1: f32, d2: f32, floor: f32) -> Complex32 {
    let den = (d1.max(0.0) * d2.max(0.0)).sqrt();
    if den > floor {
        s / den.max(1e-30)
    } else {
        Complex32::new(0.0, 0.0)
    }
}

fn shifted(x: &[Complex32], alpha: f64, conj: bool, n0: i64) -> (Vec<Complex32>, Vec<Complex32>) {
    let half_a = 0.5 * alpha;
    let mut u = Vec::with_capacity(x.len());
    let mut v = Vec::with_capacity(x.len());
    for (i, &xi) in x.iter().enumerate() {
        let t = (n0 + i as i64) as f64;
        let e = cis_cycles_f32(-half_a * t);
        u.push(xi * e);
        let y = if conj { xi.conj() } else { xi };
        v.push(y * e.conj());
    }
    (u, v)
}

/// Welch variance-reduction factor `V` of `frames` overlapping windowed cross-periodograms.
pub fn welch_variance(window: Window, nfft: usize, hop: usize, frames: usize) -> f64 {
    let w = make_window_f64(window, nfft);
    let w2: f64 = w.iter().map(|&v| v * v).sum();
    let mut rho = Vec::new();
    let mut m = 0usize;
    while m < nfft {
        let mut s = 0.0f64;
        for i in 0..(nfft - m) {
            s += w[i] * w[i + m];
        }
        rho.push(s / w2);
        m += hop.max(1);
    }
    let kf = frames as f64;
    let mut acc = rho[0] * rho[0];
    for (j, &r) in rho.iter().enumerate().skip(1) {
        let wt = (1.0 - (j as f64) / kf).max(0.0);
        acc += 2.0 * wt * r * r;
    }
    acc / kf
}

/// Time-smoothed cyclic periodogram (TSM) at a single cycle frequency `alpha`, with optional
/// Gaussian + improper Isserlis Welch standard error (`err = true`).
#[allow(clippy::too_many_arguments)]
pub fn scf_slice(
    x: &[Complex32],
    alpha: f64,
    nchan: usize,
    hop: Option<usize>,
    window: Window,
    conj: bool,
    n0: i64,
    err: bool,
) -> Result<Slice, String> {
    let hop_val = hop.unwrap_or_else(|| (nchan / 4).max(1)).max(1);
    let (u, v) = shifted(x, alpha, conj, n0);
    let su_stft = stft(&u, nchan, Some(hop_val), window, n0, false)?;
    let sv_stft = stft(&v, nchan, Some(hop_val), window, n0, false)?;
    let w = make_window(window, nchan);
    let w2: f32 = w.iter().map(|&val| val * val).sum();
    let nf = su_stft.frames;
    let inv = 1.0 / (w2 * nf as f32);

    let mut s = vec![Complex32::new(0.0, 0.0); nchan];
    let mut su = vec![0.0f32; nchan];
    let mut sv = vec![0.0f32; nchan];
    for m in 0..nf {
        let ru = &su_stft.data[m * nchan..(m + 1) * nchan];
        let rv = &sv_stft.data[m * nchan..(m + 1) * nchan];
        for k in 0..nchan {
            s[k] += ru[k] * rv[k].conj();
            su[k] += ru[k].norm_sqr();
            sv[k] += rv[k].norm_sqr();
        }
    }
    for k in 0..nchan {
        s[k] *= inv;
        su[k] *= inv;
        sv[k] *= inv;
    }
    let max_psd = su
        .iter()
        .chain(sv.iter())
        .copied()
        .fold(0.0f32, f32::max);
    let floor = 1e-4 * max_psd;
    let c: Vec<Complex32> = (0..nchan)
        .map(|k| coherence_val(s[k], su[k], sv[k], floor))
        .collect();

    let err_vec = if err {
        let vr = welch_variance(window, nchan, hop_val, nf) as f32;
        let tbl = demod_table(nchan);
        let mut sc = vec![Complex32::new(0.0, 0.0); nchan];
        for m in 0..nf {
            let r = su_stft.starts[m].rem_euclid(nchan as i64) as usize;
            let drow = &tbl[r * nchan..(r + 1) * nchan];
            let ru = &su_stft.data[m * nchan..(m + 1) * nchan];
            let rv = &sv_stft.data[m * nchan..(m + 1) * nchan];
            for k in 0..nchan {
                let d2 = drow[k] * drow[k];
                sc[k] += ru[k] * rv[k] * d2;
            }
        }
        Some(
            (0..nchan)
                .map(|k| {
                    let sc2 = (sc[k] * inv).norm_sqr();
                    let base = su[k] * sv[k];
                    let extra = (sc2 - vr * base).max(0.0);
                    (vr * (base + extra)).max(0.0).sqrt()
                })
                .collect(),
        )
    } else {
        None
    };

    Ok(Slice {
        f: su_stft.f,
        s,
        c,
        err: err_vec,
        alpha,
        conj,
        method: "tsm",
    })
}

fn smooth_circ_complex(z: &[Complex32], l: usize) -> Vec<Complex32> {
    if l <= 1 || z.is_empty() {
        return z.to_vec();
    }
    let n = z.len();
    let half = l / 2;
    let mut acc = Complex64::new(0.0, 0.0);
    for j in 0..l {
        let idx = (n + j - half) % n;
        acc += Complex64::new(z[idx].re as f64, z[idx].im as f64);
    }
    let inv = 1.0 / (l as f64);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(Complex32::new((acc.re * inv) as f32, (acc.im * inv) as f32));
        let leave = z[(n + i - half) % n];
        let enter = z[(n + i + l - half) % n];
        acc += Complex64::new((enter.re - leave.re) as f64, (enter.im - leave.im) as f64);
    }
    out
}

fn smooth_circ_real(z: &[f32], l: usize) -> Vec<f32> {
    if l <= 1 || z.is_empty() {
        return z.to_vec();
    }
    let n = z.len();
    let half = l / 2;
    let mut acc = 0.0f64;
    for j in 0..l {
        acc += z[(n + j - half) % n] as f64;
    }
    let inv = 1.0 / (l as f64);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push((acc * inv) as f32);
        acc += (z[(n + i + l - half) % n] - z[(n + i - half) % n]) as f64;
    }
    out
}

/// Frequency-smoothed cyclic periodogram (FSM) with exact time-domain frequency shifts.
pub fn scf_fsm(
    x: &[Complex32],
    alpha: f64,
    df: f64,
    conj: bool,
    window: Window,
    n0: i64,
    points: Option<usize>,
) -> Result<Slice, String> {
    let n = x.len();
    if n < 4 {
        return Err(format!("FSM needs at least 4 samples, got {n}"));
    }
    let (mut u, mut v) = shifted(x, alpha, conj, n0);
    let w = make_window(window, n);
    let w2: f32 = w.iter().map(|&val| val * val).sum();
    for i in 0..n {
        u[i] *= w[i];
        v[i] *= w[i];
    }
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);
    fft.process(&mut u);
    fft.process(&mut v);
    fftshift_in_place(&mut u);
    fftshift_in_place(&mut v);

    let l = ((df * n as f64).round() as usize).max(1);
    let uv: Vec<Complex32> = (0..n).map(|i| u[i] * v[i].conj()).collect();
    let uu: Vec<f32> = u.iter().map(|c| c.norm_sqr()).collect();
    let vv: Vec<f32> = v.iter().map(|c| c.norm_sqr()).collect();
    let inv = 1.0 / w2;
    let s_all: Vec<Complex32> = smooth_circ_complex(&uv, l).into_iter().map(|c| c * inv).collect();
    let su_all: Vec<f32> = smooth_circ_real(&uu, l).into_iter().map(|z| z * inv).collect();
    let sv_all: Vec<f32> = smooth_circ_real(&vv, l).into_iter().map(|z| z * inv).collect();

    let max_psd = su_all.iter().chain(sv_all.iter()).copied().fold(0.0f32, f32::max);
    let floor = 1e-4 * max_psd;
    let target_pts = points.unwrap_or_else(|| ((4.0 / df).round() as usize).max(256));
    let step = (n / target_pts.max(1)).max(1);

    let mut f = Vec::new();
    let mut s = Vec::new();
    let mut c = Vec::new();
    let half = (n / 2) as f64;
    let nf = n as f64;
    let mut i = 0;
    while i < n {
        f.push((i as f64 - half) / nf);
        s.push(s_all[i]);
        c.push(coherence_val(s_all[i], su_all[i], sv_all[i], floor));
        i += step;
    }

    Ok(Slice {
        f,
        s,
        c,
        err: None,
        alpha,
        conj,
        method: "fsm",
    })
}

fn centres(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    let span = hi - lo;
    let nf = n as f64;
    (0..n).map(|i| lo + (i as f64 + 0.5) * span / nf).collect()
}

/// FFT Accumulation Method (FAM) pooled directly onto a `(rows × cols)` display grid, parallelised
/// across channel pairs via Rayon. Matches `cyclo_learn.scf.fam_image` in window equalisation
/// (`R_w(δ)`), Catmull–Rom PSD interpolation, narrow-span `α > 4 Δα` null exclusion, and self-pair
/// `2μ` variance handling.
#[allow(clippy::too_many_arguments)]
pub fn fam_image(
    x: &[Complex32],
    nchan: usize,
    conj: bool,
    rows: usize,
    cols: usize,
    alpha_range: (f64, f64),
    profile_bins: usize,
    n0: i64,
    pad: usize,
) -> Result<PlaneImage, String> {
    if nchan < 4 || nchan % 4 != 0 {
        return Err(format!("FAM channel count nchan must be a multiple of 4 (≥ 4), not {nchan}"));
    }
    if x.len() < 2 * nchan {
        return Err(format!("FAM with {nchan} channels needs at least {} samples, not {}", 2 * nchan, x.len()));
    }
    let pad = pad.max(1);
    let np = nchan;
    let l = np / 4;
    let p_frames = smooth_len((x.len() - np) / l + 1, 4);
    let m = pad * p_frames;
    let seg_len = (p_frames - 1) * l + np;

    let st = stft(&x[..seg_len], np, Some(l), Window::Hann, n0, true)?;
    let w_f64 = make_window_f64(Window::Hann, np);
    let w2_sum: f64 = w_f64.iter().map(|&v| v * v).sum();
    let inv_w = (1.0 / w2_sum.sqrt()) as f32;
    let x_mat: Vec<Complex32> = st.data.into_iter().map(|c| c * inv_w).collect();

    let mut g = make_window(Window::Hamming, p_frames);
    let g_sum: f32 = g.iter().sum();
    for v in &mut g {
        *v /= g_sum;
    }

    let mut s0 = vec![0.0f32; np];
    for frame in 0..p_frames {
        let gf = g[frame];
        let row = &x_mat[frame * np..(frame + 1) * np];
        for k in 0..np {
            s0[k] += gf * row[k].norm_sqr();
        }
    }
    let floor = 1e-4 * s0.iter().copied().fold(0.0f32, f32::max);

    // Detect real / improper non-conjugate self-pairs (2f ≡ 0 mod 1)
    let improper_null = if conj {
        false
    } else {
        let mut imp = false;
        for k in 0..np {
            let neg = (np - k) % np;
            let mut acc = Complex32::new(0.0, 0.0);
            for frame in 0..p_frames {
                let row = &x_mat[frame * np..(frame + 1) * np];
                acc += row[k] * row[neg] * g[frame];
            }
            if s0[k] > floor && acc.norm() > 0.25 * s0[k] {
                imp = true;
                break;
            }
        }
        imp
    };

    // Transpose X and X*g to column-major `(np × p_frames)` for cache-hot pair products
    let mut x_col = vec![Complex32::new(0.0, 0.0); np * p_frames];
    let mut xg_col = vec![Complex32::new(0.0, 0.0); np * p_frames];
    for frame in 0..p_frames {
        let gf = g[frame];
        let row = &x_mat[frame * np..(frame + 1) * np];
        for k in 0..np {
            let v = row[k];
            x_col[k * p_frames + frame] = v;
            xg_col[k * p_frames + frame] = v * gf;
        }
    }

    let (lo, hi) = alpha_range;
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for k in 0..np {
        for ll in 0..=k {
            let c_idx = if conj {
                (k + ll) as f64 - np as f64
            } else {
                (k - ll) as f64
            };
            if (c_idx + 1.0) / (np as f64) >= lo - 1e-6 && (c_idx - 1.0) / (np as f64) <= hi + 1e-6 {
                pairs.push((k, ll));
            }
        }
    }

    let m_half = m / 2;
    let m_quarter = m / 4;
    let n_rows = if conj { np * m / 2 } else { np * m / 4 };
    let ml = (m * l) as f64;
    let dalpha = 1.0 / ((p_frames * l) as f64);

    // Window equalisation `ref / R_w(δ)` per q ∈ [-M/4, M/4)
    let mut eq_ref = Vec::with_capacity(m_half);
    let mut keep_rows = Vec::with_capacity(m_half);
    let mut d_pos = vec![0.0f32; m_half * np];
    let mut d_neg = vec![0.0f32; m_half * np];
    let half_np = (np / 2) as f64;
    for qi in 0..m_half {
        let q = qi as isize - m_quarter as isize;
        let ph = -(((q as i128 * (n0 as i128 + (np / 2) as i128)).rem_euclid((m * l) as i128)) as f64) / ml;
        let ref_c = cis_cycles_f64(ph);
        let delta = (q as f64) / ml;
        let mut rw = Complex64::new(0.0, 0.0);
        for (idx, &wv) in w_f64.iter().enumerate() {
            let tn = idx as f64 - half_np;
            rw += cis_cycles_f64(delta * tn) * (wv * wv);
        }
        rw /= w2_sum;
        let ratio = ref_c / rw;
        eq_ref.push(Complex32::new(ratio.re as f32, ratio.im as f32));
        keep_rows.push(q.rem_euclid(m as isize) as usize);

        let off = (2.0 * q as f64 / m as f64) as f32;
        for ch in 0..np {
            let fp = (ch as f32 + off) / (np as f32) - 0.5;
            let fn_ = if conj { fp } else { (ch as f32 - off) / (np as f32) - 0.5 };
            d_pos[qi * np + ch] = psd_at(&s0, fp);
            d_neg[qi * np + ch] = psd_at(&s0, fn_);
        }
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft: Arc<dyn Fft<f32>> = planner.plan_fft_forward(m);
    let inv_span = 1.0 / (hi - lo);
    let has_self = conj || improper_null;

    // Parallel reduction over chunks of channel pairs
    struct Acc {
        s_img: Vec<f32>,
        c_img: Vec<f32>,
        prof: Vec<f32>,
        q_sum: Vec<f64>,
        q_cnt: Vec<u64>,
        self_sum: f64,
        self_cnt: u64,
    }
    let make_acc = || Acc {
        s_img: vec![0.0f32; rows * cols],
        c_img: vec![0.0f32; rows * cols],
        prof: vec![0.0f32; profile_bins],
        q_sum: vec![0.0f64; m_half],
        q_cnt: vec![0u64; m_half],
        self_sum: 0.0,
        self_cnt: 0,
    };

    let acc = pairs
        .par_chunks(64)
        .map(|chunk| {
            let mut local = make_acc();
            let mut buf = vec![Complex32::new(0.0, 0.0); m];
            let mut scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
            // Per-chunk c2 for 2-pass clipped null estimation per q row
            let mut row_c2_norm: Vec<Vec<f32>> = vec![Vec::new(); m_half];
            let mut row_c2_self: Vec<f32> = Vec::new();

            for &(k, ll) in chunk {
                let xk = &xg_col[k * p_frames..(k + 1) * p_frames];
                let xl = &x_col[ll * p_frames..(ll + 1) * p_frames];
                if conj {
                    for i in 0..p_frames {
                        buf[i] = xk[i] * xl[i];
                    }
                } else {
                    for i in 0..p_frames {
                        buf[i] = xk[i] * xl[i].conj();
                    }
                }
                for v in &mut buf[p_frames..m] {
                    *v = Complex32::new(0.0, 0.0);
                }
                fft.process_with_scratch(&mut buf, &mut scratch);

                let base_row: isize = if conj {
                    ((k + ll) as isize - np as isize) * (m_quarter as isize) + (np * m_quarter) as isize
                } else {
                    (k as isize - ll as isize) * (m_quarter as isize)
                };
                let is_self = if conj {
                    k == ll
                } else if improper_null {
                    (k + ll) % np == 0
                } else {
                    false
                };

                // Columns on the 2*Np grid mapped to display `cols`
                let col_pair: [usize; 2] = if conj {
                    let c1 = np + k - ll;
                    let c2 = np - (k - ll);
                    [c1, c2]
                } else {
                    [k + ll, k + ll]
                };
                let n_cols_pair = if conj && col_pair[0] != col_pair[1] { 2 } else { 1 };
                let disp_cols: [usize; 2] = [
                    ((col_pair[0] as f64 / (2 * np) as f64) * cols as f64).floor().clamp(0.0, (cols - 1) as f64) as usize,
                    ((col_pair[1] as f64 / (2 * np) as f64) * cols as f64).floor().clamp(0.0, (cols - 1) as f64) as usize,
                ];

                for qi in 0..m_half {
                    let q = qi as isize - m_quarter as isize;
                    let rb = base_row + q;
                    if rb < 0 || rb >= n_rows as isize {
                        continue;
                    }
                    let a_val = if conj {
                        (rb as f64 - (np * m_quarter) as f64) / ml
                    } else {
                        (rb as f64) / ml
                    };
                    if a_val < lo || a_val >= hi {
                        continue;
                    }
                    let z = buf[keep_rows[qi]] * eq_ref[qi];
                    let zs = z.norm();
                    let cz = coherence_val(z, d_pos[qi * np + k], d_neg[qi * np + ll], floor).norm();

                    let u = (a_val - lo) * inv_span;
                    let r_idx = (u * rows as f64).floor() as isize;
                    if r_idx >= 0 && (r_idx as usize) < rows {
                        let ru = r_idx as usize;
                        for &dc in disp_cols.iter().take(n_cols_pair) {
                            let idx = ru * cols + dc;
                            if zs > local.s_img[idx] {
                                local.s_img[idx] = zs;
                            }
                            if cz > local.c_img[idx] {
                                local.c_img[idx] = cz;
                            }
                        }
                    }
                    let pb = (u * profile_bins as f64).floor() as isize;
                    if pb >= 0 && (pb as usize) < profile_bins {
                        let pu = pb as usize;
                        if cz > local.prof[pu] {
                            local.prof[pu] = cz;
                        }
                    }

                    if conj || a_val > 4.0 * dalpha {
                        let c2 = cz * cz;
                        if has_self && is_self {
                            row_c2_self.push(c2);
                        } else {
                            row_c2_norm[qi].push(c2);
                        }
                    }
                }
            }

            // Two-pass 10× clipping on null cells matching `fam_image`
            for (qi, vals) in row_c2_norm.iter().enumerate() {
                if vals.is_empty() {
                    continue;
                }
                let mut mask = vec![true; vals.len()];
                for _ in 0..2 {
                    let (mut sum, mut cnt) = (0.0f64, 0u64);
                    for (&v, &ok) in vals.iter().zip(mask.iter()) {
                        if ok {
                            sum += v as f64;
                            cnt += 1;
                        }
                    }
                    let thr = 10.0 * (sum / (cnt.max(1) as f64));
                    for (&v, ok) in vals.iter().zip(mask.iter_mut()) {
                        if *ok && (v as f64) >= thr {
                            *ok = false;
                        }
                    }
                }
                for (&v, &ok) in vals.iter().zip(mask.iter()) {
                    if ok {
                        local.q_sum[qi] += v as f64;
                        local.q_cnt[qi] += 1;
                    }
                }
            }
            if !row_c2_self.is_empty() {
                let mut mask = vec![true; row_c2_self.len()];
                for _ in 0..2 {
                    let (mut sum, mut cnt) = (0.0f64, 0u64);
                    for (&v, &ok) in row_c2_self.iter().zip(mask.iter()) {
                        if ok {
                            sum += v as f64;
                            cnt += 1;
                        }
                    }
                    let thr = 10.0 * (sum / (cnt.max(1) as f64));
                    for (&v, ok) in row_c2_self.iter().zip(mask.iter_mut()) {
                        if *ok && (v as f64) >= thr {
                            *ok = false;
                        }
                    }
                }
                for (&v, &ok) in row_c2_self.iter().zip(mask.iter()) {
                    if ok {
                        local.self_sum += v as f64;
                        local.self_cnt += 1;
                    }
                }
            }
            local
        })
        .reduce(make_acc, |mut a, b| {
            for (dst, &src) in a.s_img.iter_mut().zip(b.s_img.iter()) {
                if src > *dst {
                    *dst = src;
                }
            }
            for (dst, &src) in a.c_img.iter_mut().zip(b.c_img.iter()) {
                if src > *dst {
                    *dst = src;
                }
            }
            for (dst, &src) in a.prof.iter_mut().zip(b.prof.iter()) {
                if src > *dst {
                    *dst = src;
                }
            }
            for qi in 0..m_half {
                a.q_sum[qi] += b.q_sum[qi];
                a.q_cnt[qi] += b.q_cnt[qi];
            }
            a.self_sum += b.self_sum;
            a.self_cnt += b.self_cnt;
            a
        });

    let mut mu = 0.0f64;
    let mut cells = 0.0f64;
    for qi in 0..m_half {
        if acc.q_cnt[qi] > 0 {
            let m_q = acc.q_sum[qi] / (acc.q_cnt[qi] as f64);
            if m_q > mu {
                mu = m_q;
            }
            cells += acc.q_cnt[qi] as f64;
        }
    }
    let self_cells = acc.self_cnt as f64;
    let mu_self = acc.self_sum / self_cells.max(1.0);

    Ok(PlaneImage {
        s: acc.s_img,
        c: acc.c_img,
        rows,
        cols,
        alpha: centres(rows, lo, hi),
        f: centres(cols, -0.5, 0.5),
        profile: acc.prof,
        profile_alpha: centres(profile_bins, lo, hi),
        df: 1.0 / (np as f64),
        dalpha,
        dt: (p_frames * l) as f64,
        k: (p_frames as f64) / 4.0,
        null: GuideNull {
            mu,
            cells,
            mu_self,
            self_cells,
        },
    })
}

/// Calibrated bounded-Beta `H₀` coherence guide for a `fam_image`.
pub fn fam_guide(img: &PlaneImage, pfa: f64) -> f64 {
    let mut g2 = beta_guide(img.null.mu, img.null.cells, pfa);
    if img.null.self_cells > 0.0 {
        g2 = g2.max(beta_guide(img.null.mu_self, img.null.self_cells, pfa));
    }
    g2.sqrt()
}

fn fsc_strip_pairs(nw: usize, conj: bool, p: isize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if conj {
        let c2 = 2 * (nw / 2) as isize;
        let khi = if nw % 2 == 0 && p >= (nw as isize - 1) {
            nw as isize
        } else {
            nw as isize - 1
        };
        let lo = (p + c2 - khi).max(0);
        let hi = (p + c2).min(khi);
        for k1 in lo..=hi {
            let k2 = p + c2 - k1;
            out.push((k1 as usize, k2 as usize));
        }
    } else {
        let lo = (-p).max(0);
        let hi = (nw as isize).min(nw as isize - p);
        for k2 in lo..hi {
            out.push(((k2 + p) as usize, k2 as usize));
        }
    }
    out
}

/// Fast Spectral Correlation (Antoni, Xin & Hamzaoui 2017) pooled directly onto a `(rows × cols)`
/// display grid with exact `R_w(δ)` equalisation and Rayon strip parallelism.
#[allow(clippy::too_many_arguments)]
pub fn fast_sc_image(
    x: &[Complex32],
    nchan: usize,
    conj: bool,
    rows: usize,
    cols: usize,
    alpha_range: (f64, f64),
    profile_bins: usize,
    n0: i64,
    pad: usize,
) -> Result<PlaneImage, String> {
    let nw = nchan;
    let r_hop = (nw / 4).max(1);
    if x.len() < nw + r_hop {
        return Err(format!(
            "Fast-SC with {nw} channels (hop {r_hop}) needs at least {} samples, not {}",
            nw + r_hop,
            x.len()
        ));
    }
    let pad = pad.max(1);
    let (lo, hi) = alpha_range;
    let st = stft(x, nw, Some(r_hop), Window::Hann, n0, true)?;
    let n_frames = st.frames;
    let w_f64 = make_window_f64(Window::Hann, nw);
    let w2_sum: f64 = w_f64.iter().map(|&v| v * v).sum();
    let mut g = make_window(Window::Hamming, n_frames);
    let g_sum: f32 = g.iter().sum();
    for v in &mut g {
        *v /= g_sum;
    }

    let mut s0 = vec![0.0f32; nw];
    for (frame, &gv) in g.iter().enumerate() {
        let gf = gv / (w2_sum as f32);
        let row = &st.data[frame * nw..(frame + 1) * nw];
        for k in 0..nw {
            s0[k] += gf * row[k].norm_sqr();
        }
    }
    let floor = 1e-4 * s0.iter().copied().fold(0.0f32, f32::max);

    let improper_nc = if conj {
        false
    } else {
        let mut sxx = Complex64::new(0.0, 0.0);
        let mut pwr = 0.0f64;
        for &c in x {
            let z = Complex64::new(c.re as f64, c.im as f64);
            sxx += z * z;
            pwr += z.norm_sqr();
        }
        (sxx.norm() / pwr.max(1e-30)) > 0.25
    };

    // Transpose STFT to column-major `(nw × n_frames)`
    let mut x_col = vec![Complex32::new(0.0, 0.0); nw * n_frames];
    for frame in 0..n_frames {
        let row = &st.data[frame * nw..(frame + 1) * nw];
        for k in 0..nw {
            x_col[k * n_frames + frame] = row[k];
        }
    }

    let p_lo = if conj { -(nw as isize) } else { -(nw as isize - 1) };
    let p_hi = if conj { nw as isize } else { nw as isize - 1 };
    let mut pairs: Vec<(usize, usize, isize)> = Vec::new();
    for p in p_lo..=p_hi {
        if (p as f64 + 0.5) / (nw as f64) > lo && (p as f64 - 0.5) / (nw as f64) < hi {
            for (k1, k2) in fsc_strip_pairs(nw, conj, p) {
                pairs.push((k1, k2, p));
            }
        }
    }
    if pairs.is_empty() {
        return Err(format!("no Fast-SC strip meets α ∈ [{lo}, {hi})"));
    }

    let m = (pad * n_frames).next_power_of_two().max((2 * nw) / r_hop);
    let q_half = ((m * r_hop) / (2 * nw)).max(1);
    let n_q = 2 * q_half;
    let mr = (m * r_hop) as f64;
    let dalpha = 1.0 / ((n_frames * r_hop) as f64);

    let mut eq = Vec::with_capacity(n_q);
    let mut keep_rows = Vec::with_capacity(n_q);
    let mut deltas = Vec::with_capacity(n_q);
    for qi in 0..n_q {
        let q = qi as isize - q_half as isize;
        let delta = (q as f64) / mr;
        deltas.push(delta);
        let ref_cyc = -(((q as i128 * n0 as i128).rem_euclid((m * r_hop) as i128)) as f64) / mr;
        let mut rw = Complex64::new(0.0, 0.0);
        for (idx, &wv) in w_f64.iter().enumerate() {
            rw += cis_cycles_f64(delta * (idx as f64)) * (wv * wv);
        }
        let ratio = cis_cycles_f64(ref_cyc) / rw;
        eq.push(Complex32::new(ratio.re as f32, ratio.im as f32));
        keep_rows.push(q.rem_euclid(m as isize) as usize);
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft: Arc<dyn Fft<f32>> = planner.plan_fft_forward(m);
    let inv_span = 1.0 / (hi - lo);
    let c_off = (nw / 2) as f64;

    struct FscAcc {
        s_img: Vec<f32>,
        c_img: Vec<f32>,
        prof: Vec<f32>,
        row_c2: Vec<Vec<f32>>,
        self_cells: u64,
    }
    let make_acc = || FscAcc {
        s_img: vec![0.0f32; rows * cols],
        c_img: vec![0.0f32; rows * cols],
        prof: vec![0.0f32; profile_bins],
        row_c2: vec![Vec::new(); n_q],
        self_cells: 0,
    };

    let acc = pairs
        .par_chunks(32)
        .map(|chunk| {
            let mut local = make_acc();
            let mut buf = vec![Complex32::new(0.0, 0.0); m];
            let mut scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
            for &(k1, k2, p) in chunk {
                let a_col = &x_col[(k1 % nw) * n_frames..((k1 % nw) + 1) * n_frames];
                let b_col = &x_col[(k2 % nw) * n_frames..((k2 % nw) + 1) * n_frames];
                if conj {
                    for i in 0..n_frames {
                        buf[i] = a_col[i] * b_col[i] * g[i];
                    }
                } else {
                    for i in 0..n_frames {
                        buf[i] = a_col[i] * b_col[i].conj() * g[i];
                    }
                }
                for v in &mut buf[n_frames..m] {
                    *v = Complex32::new(0.0, 0.0);
                }
                fft.process_with_scratch(&mut buf, &mut scratch);

                let nu1 = (k1 as f64 - c_off) / (nw as f64);
                let nu2 = (k2 as f64 - c_off) / (nw as f64);
                let f_val = if conj { 0.5 * (nu1 - nu2) } else { 0.5 * (nu1 + nu2) };
                let c_idx = ((f_val + 0.5) * cols as f64).floor().clamp(0.0, (cols - 1) as f64) as usize;
                let is_self = (conj || improper_nc)
                    && (f_val.abs() < 0.5 / (nw as f64) || (f_val + 0.5).abs() < 0.5 / (nw as f64));
                let a_base = (p as f64) / (nw as f64);

                for qi in 0..n_q {
                    let a_val = a_base + deltas[qi];
                    if a_val < lo || a_val >= hi {
                        continue;
                    }
                    let z = buf[keep_rows[qi]] * eq[qi];
                    let zs = z.norm();
                    let f1 = (f_val + 0.5 * a_val) as f32;
                    let f2 = (if conj { 0.5 * a_val - f_val } else { f_val - 0.5 * a_val }) as f32;
                    let cz = coherence_val(z, psd_at(&s0, f1), psd_at(&s0, f2), floor).norm();

                    let u = (a_val - lo) * inv_span;
                    let r_idx = (u * rows as f64).floor() as isize;
                    if r_idx >= 0 && (r_idx as usize) < rows {
                        let idx = (r_idx as usize) * cols + c_idx;
                        if zs > local.s_img[idx] {
                            local.s_img[idx] = zs;
                        }
                        if cz > local.c_img[idx] {
                            local.c_img[idx] = cz;
                        }
                    }
                    let pb = (u * profile_bins as f64).floor() as isize;
                    if pb >= 0 && (pb as usize) < profile_bins {
                        let pu = pb as usize;
                        if cz > local.prof[pu] {
                            local.prof[pu] = cz;
                        }
                    }
                    if conj || a_val > 4.0 * dalpha {
                        if is_self {
                            local.self_cells += 1;
                        } else {
                            local.row_c2[qi].push(cz * cz);
                        }
                    }
                }
            }
            local
        })
        .reduce(make_acc, |mut a, mut b| {
            for (dst, &src) in a.s_img.iter_mut().zip(b.s_img.iter()) {
                if src > *dst {
                    *dst = src;
                }
            }
            for (dst, &src) in a.c_img.iter_mut().zip(b.c_img.iter()) {
                if src > *dst {
                    *dst = src;
                }
            }
            for (dst, &src) in a.prof.iter_mut().zip(b.prof.iter()) {
                if src > *dst {
                    *dst = src;
                }
            }
            for qi in 0..n_q {
                a.row_c2[qi].append(&mut b.row_c2[qi]);
            }
            a.self_cells += b.self_cells;
            a
        });

    let mut max_med = 0.0f64;
    let mut total_cells = 0.0f64;
    for mut v in acc.row_c2 {
        if v.is_empty() {
            continue;
        }
        total_cells += v.len() as f64;
        let mid = v.len() / 2;
        let (_, med, _) = v.select_nth_unstable_by(mid, |x, y| x.total_cmp(y));
        if (*med as f64) > max_med {
            max_med = *med as f64;
        }
    }
    let mu = max_med / std::f64::consts::LN_2;

    Ok(PlaneImage {
        s: acc.s_img,
        c: acc.c_img,
        rows,
        cols,
        alpha: centres(rows, lo, hi),
        f: centres(cols, -0.5, 0.5),
        profile: acc.prof,
        profile_alpha: centres(profile_bins, lo, hi),
        df: 1.0 / (nw as f64),
        dalpha,
        dt: (n_frames * r_hop) as f64,
        k: (n_frames * r_hop) as f64 / (nw as f64),
        null: GuideNull {
            mu,
            cells: total_cells,
            mu_self: (2.0 * mu).min(0.999),
            self_cells: acc.self_cells as f64,
        },
    })
}

/// Calibrated bounded-Beta `H₀` coherence guide for a `fast_sc_image`.
pub fn fast_sc_guide(img: &PlaneImage, pfa: f64) -> f64 {
    fam_guide(img, pfa)
}

/// Column-major SSCA strip output used internally by `search` to avoid a full `m × nchan` transpose.
pub(crate) struct SscaCols {
    pub strip_cols: Vec<(Vec<Complex32>, Vec<f32>)>,
    pub fk: Vec<f64>,
    pub n_eff: usize,
    pub m_rows: usize,
    pub nchan: usize,
    pub df: f64,
    pub dalpha: f64,
    pub k: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn ssca_cols(
    x: &[Complex32],
    nchan: usize,
    conj: bool,
    window: Window,
    twin: Window,
    n0: i64,
    pad: usize,
) -> Result<SscaCols, String> {
    let np = nchan;
    let c = np / 2;
    if x.len() < 2 * np {
        return Err(format!(
            "SSCA with {np} channels needs at least {} samples, not {}",
            2 * np,
            x.len()
        ));
    }
    let pad = pad.max(1);
    let n_eff = smooth_len(x.len() - np + 1, np);
    let m = pad * n_eff;
    let seg = &x[..n_eff + np - 1];
    let st = stft(seg, np, Some(1), window, n0, true)?;
    let w = make_window(window, np);
    let w2: f32 = w.iter().map(|&v| v * v).sum();
    let wc = w[c];

    let mut g = make_window(twin, n_eff);
    let g_sum: f32 = g.iter().sum();
    for v in &mut g {
        *v /= g_sum;
    }

    let mut s0 = vec![0.0f32; np];
    for (n, &gv) in g.iter().enumerate() {
        let gn = gv / w2;
        let row = &st.data[n * np..(n + 1) * np];
        for k in 0..np {
            s0[k] += gn * row[k].norm_sqr();
        }
    }
    let floor = 1e-4 * s0.iter().copied().fold(0.0f32, f32::max);

    // Precompute weighted centre sequence `yg[n] = g[n] * x^{(*)}(c + n)`
    let yg: Vec<Complex32> = (0..n_eff)
        .map(|n| {
            let yn = seg[c + n];
            (if conj { yn } else { yn.conj() }) * g[n]
        })
        .collect();

    let m_half = (m / 2) as isize;
    let mf = m as f64;
    let mut ref_scale = Vec::with_capacity(m);
    let mut keep_rows = Vec::with_capacity(m);
    let mut d2_row = Vec::with_capacity(m);
    for qi in 0..m {
        let q = qi as isize - m_half;
        let ph = -(((q as i128 * (n0 as i128 + c as i128)).rem_euclid(m as i128)) as f64) / mf;
        ref_scale.push(cis_cycles_f32(ph) / wc);
        keep_rows.push(q.rem_euclid(m as isize) as usize);
        let qm = (q as f32) / (m as f32);
        let f2 = if conj { qm } else { -qm };
        d2_row.push(psd_at(&s0, f2));
    }
    let d1_col: Vec<f32> = st.f.iter().map(|&fk| psd_at(&s0, fk as f32)).collect();

    let mut planner = FftPlanner::<f32>::new();
    let fft: Arc<dyn Fft<f32>> = planner.plan_fft_forward(m);

    // Compute all `np` strips in parallel (column-major first, then transpose to row-major `m × np`)
    let strip_cols: Vec<(Vec<Complex32>, Vec<f32>)> = (0..np)
        .into_par_iter()
        .map(|k| {
            let mut buf = vec![Complex32::new(0.0, 0.0); m];
            for n in 0..n_eff {
                buf[n] = st.data[n * np + k] * yg[n];
            }
            let mut scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
            fft.process_with_scratch(&mut buf, &mut scratch);
            let mut s_col = Vec::with_capacity(m);
            let mut c_col = Vec::with_capacity(m);
            let d1 = d1_col[k];
            for qi in 0..m {
                let z = buf[keep_rows[qi]] * ref_scale[qi];
                s_col.push(z);
                c_col.push(coherence_val(z, d1, d2_row[qi], floor).norm());
            }
            (s_col, c_col)
        })
        .collect();

    Ok(SscaCols {
        strip_cols,
        fk: st.f,
        n_eff,
        m_rows: m,
        nchan: np,
        df: 1.0 / (np as f64),
        dalpha: 1.0 / (n_eff as f64),
        k: (n_eff as f64) / (np as f64),
    })
}

/// Strip Spectral Correlation Analyzer (Brown & Loomis 1993): full-rate channelizer (`L = 1`)
/// multiplying `x*(n)` at each frame's centre (free of Da Costa DC-1 decimation images and
/// DC-2 frame-start attenuation), parallelised over strips with Rayon.
pub fn ssca(
    x: &[Complex32],
    nchan: usize,
    conj: bool,
    window: Window,
    twin: Window,
    n0: i64,
    pad: usize,
) -> Result<SscaPlane, String> {
    let cols = ssca_cols(x, nchan, conj, window, twin, n0, pad)?;
    let m = cols.m_rows;
    let np = cols.nchan;
    let mut s_mat = vec![Complex32::new(0.0, 0.0); m * np];
    let mut c_mat = vec![0.0f32; m * np];
    for (k, (sc, cc)) in cols.strip_cols.into_iter().enumerate() {
        for qi in 0..m {
            s_mat[qi * np + k] = sc[qi];
            c_mat[qi * np + k] = cc[qi];
        }
    }

    Ok(SscaPlane {
        s: s_mat,
        c_abs: c_mat,
        fk: cols.fk,
        n_eff: cols.n_eff,
        m_rows: m,
        nchan: np,
        conj,
        df: cols.df,
        dalpha: cols.dalpha,
        dt: cols.n_eff as f64,
        k: cols.k,
    })
}

/// Antoni's Cyclic Modulation Spectrum (CMS) with optional `R_w(α)` window equalisation.
pub fn cms(
    x: &[Complex32],
    nchan: usize,
    hop: Option<usize>,
    window: Window,
    twin: Window,
    n0: i64,
    equalise: bool,
) -> Result<CmsPlane, String> {
    let hop = hop.unwrap_or_else(|| (nchan / 4).max(1)).max(1);
    let st = stft(x, nchan, Some(hop), window, n0, false)?;
    let w_f64 = make_window_f64(window, nchan);
    let w2: f64 = w_f64.iter().map(|&v| v * v).sum();
    let m = st.frames;
    let m_half = m / 2;
    let mut g = make_window(twin, m);
    let g_sum: f32 = g.iter().sum();
    for v in &mut g {
        *v /= g_sum;
    }

    let mut s0 = vec![0.0f32; nchan];
    for (frame, &gv) in g.iter().enumerate() {
        let gf = gv / (w2 as f32);
        let row = &st.data[frame * nchan..(frame + 1) * nchan];
        for k in 0..nchan {
            s0[k] += gf * row[k].norm_sqr();
        }
    }
    let floor = 1e-4 * s0.iter().copied().fold(0.0f32, f32::max);

    let mh_f = (m * hop) as f64;
    let alpha: Vec<f64> = (0..m_half).map(|q| (q as f64) / mh_f).collect();
    let half_n = (nchan / 2) as f64;
    let mut eq = Vec::with_capacity(m_half);
    for (q, &a) in alpha.iter().enumerate() {
        let ph = -(((q as i128 * (n0 as i128 + (nchan / 2) as i128)).rem_euclid((m * hop) as i128)) as f64) / mh_f;
        let mut factor = cis_cycles_f64(ph);
        if equalise {
            let mut rw = Complex64::new(0.0, 0.0);
            for (idx, &wv) in w_f64.iter().enumerate() {
                rw += cis_cycles_f64(a * (idx as f64 - half_n)) * (wv * wv);
            }
            rw /= w2;
            let mag = rw.norm();
            let clamped = mag.max(0.5);
            let denom = if mag > 1e-12 {
                rw * (clamped / mag)
            } else {
                Complex64::new(clamped, 0.0)
            };
            factor /= denom;
        }
        eq.push(Complex32::new(factor.re as f32, factor.im as f32));
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft: Arc<dyn Fft<f32>> = planner.plan_fft_forward(m);
    let cols: Vec<(Vec<Complex32>, Vec<Complex32>)> = (0..nchan)
        .into_par_iter()
        .map(|k| {
            let mut buf = vec![Complex32::new(0.0, 0.0); m];
            for frame in 0..m {
                let e = st.data[frame * nchan + k].norm_sqr() / (w2 as f32);
                buf[frame] = Complex32::new(e * g[frame], 0.0);
            }
            let mut scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
            fft.process_with_scratch(&mut buf, &mut scratch);
            let mut sc = Vec::with_capacity(m_half);
            let mut cc = Vec::with_capacity(m_half);
            let sk = s0[k];
            for q in 0..m_half {
                let z = buf[q] * eq[q];
                sc.push(z);
                cc.push(coherence_val(z, sk, sk, floor));
            }
            (sc, cc)
        })
        .collect();

    let mut s_mat = vec![Complex32::new(0.0, 0.0); m_half * nchan];
    let mut c_mat = vec![Complex32::new(0.0, 0.0); m_half * nchan];
    for (k, (sc, cc)) in cols.into_iter().enumerate() {
        for q in 0..m_half {
            s_mat[q * nchan + k] = sc[q];
            c_mat[q * nchan + k] = cc[q];
        }
    }

    Ok(CmsPlane {
        s: s_mat,
        c: c_mat,
        alpha,
        f: centered_freqs(nchan),
        df: 1.0 / (nchan as f64),
        dalpha: 1.0 / mh_f,
        dt: mh_f,
        k: mh_f / (nchan as f64),
    })
}

/// Sub-band product stream `z_m = X_m(f₁)·X_m^{(*)}(f₂) / √(P₁ P₂)` and its running mean.
#[allow(clippy::too_many_arguments)]
pub fn subband_probe(
    x: &[Complex32],
    f1: f64,
    f2: f64,
    nchan: usize,
    hop: Option<usize>,
    conj: bool,
    window: Window,
    n0: i64,
) -> Result<(Vec<Complex32>, Vec<Complex32>), String> {
    let hop = hop.unwrap_or_else(|| (nchan / 2).max(1)).max(1);
    let x1 = demodulate(x, f1, nchan, Some(hop), window, n0)?;
    let x2 = demodulate(x, f2, nchan, Some(hop), window, n0)?;
    let m = x1.len() as f64;
    let p1: f64 = x1.iter().map(|c| c.norm_sqr() as f64).sum::<f64>() / m;
    let p2: f64 = x2.iter().map(|c| c.norm_sqr() as f64).sum::<f64>() / m;
    let norm = (p1 * p2).sqrt().max(1e-20) as f32;
    let mut z = Vec::with_capacity(x1.len());
    let mut mean = Vec::with_capacity(x1.len());
    let mut acc = Complex64::new(0.0, 0.0);
    for (i, (&a, &b)) in x1.iter().zip(x2.iter()).enumerate() {
        let p = (a * if conj { b } else { b.conj() }) / norm;
        z.push(p);
        acc += Complex64::new(p.re as f64, p.im as f64);
        let d = (i + 1) as f64;
        mean.push(Complex32::new((acc.re / d) as f32, (acc.im / d) as f32));
    }
    Ok((z, mean))
}

/// Streaming sub-band correlation probe matching `subband_probe` across arbitrary chunk sizes.
pub struct ProbeStream {
    pub f1: f64,
    pub f2: f64,
    pub nchan: usize,
    pub hop: usize,
    pub conj: bool,
    pub window: Window,
    tail: Vec<Complex32>,
    tail_n0: i64,
    sum: Complex64,
    p1: f64,
    p2: f64,
    pub count: usize,
}

impl ProbeStream {
    pub fn new(f1: f64, f2: f64, nchan: usize, hop: Option<usize>, conj: bool, window: Window) -> Self {
        Self {
            f1,
            f2,
            nchan,
            hop: hop.unwrap_or_else(|| (nchan / 2).max(1)).max(1),
            conj,
            window,
            tail: Vec::new(),
            tail_n0: 0,
            sum: Complex64::new(0.0, 0.0),
            p1: 0.0,
            p2: 0.0,
            count: 0,
        }
    }

    pub fn push(&mut self, x_new: &[Complex32], n0: i64) -> Option<(Vec<Complex32>, Complex64, usize)> {
        if self.tail.is_empty() {
            self.tail_n0 = n0;
        }
        self.tail.extend_from_slice(x_new);
        if self.tail.len() < self.nchan {
            return None;
        }
        let m = (self.tail.len() - self.nchan) / self.hop + 1;
        let seg_len = (m - 1) * self.hop + self.nchan;
        let seg = &self.tail[..seg_len];
        let x1 = demodulate(seg, self.f1, self.nchan, Some(self.hop), self.window, self.tail_n0).ok()?;
        let x2 = demodulate(seg, self.f2, self.nchan, Some(self.hop), self.window, self.tail_n0).ok()?;
        let used = m * self.hop;
        self.tail.drain(..used);
        self.tail_n0 += used as i64;

        let mut prod = Vec::with_capacity(m);
        for (&a, &b) in x1.iter().zip(x2.iter()) {
            let p = a * if self.conj { b } else { b.conj() };
            prod.push(p);
            self.p1 += a.norm_sqr() as f64;
            self.p2 += b.norm_sqr() as f64;
            self.sum += Complex64::new(p.re as f64, p.im as f64);
        }
        self.count += m;
        let norm = ((self.p1 / self.count as f64).max(1e-30) * (self.p2 / self.count as f64).max(1e-30)).sqrt();
        let norm32 = norm as f32;
        for p in &mut prod {
            *p /= norm32;
        }
        Some((prod, self.sum / (self.count as f64 * norm), self.count))
    }
}
