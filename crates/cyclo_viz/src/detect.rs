//! Calibrated blind cycle-frequency search (`search`), exact Gaussian + improper Isserlis null
//! variance (`null_variance`), empirical non-Gaussian excess (`excess`), and 8-segment `F(2, 14)`
//! time-coherence screening (`time_coherence`).

use std::sync::Arc;

use num_complex::{Complex32, Complex64};
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};

use crate::scf::ssca_cols;
use crate::spectral::stft;
use crate::util::{centered_freqs, cis_cycles_f64, fftshift_in_place, make_window, make_window_f64, Window};

/// One blindly detected cycle frequency.
#[derive(Debug, Clone)]
pub struct Detection {
    pub alpha: f64,
    pub conj: bool,
    pub strength: f64,
    pub score: f64,
    pub f: f64,
}

/// Output of `search`: detected cycle frequencies, cycle-domain coherence profile, and `H₀` guide.
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub detections: Vec<Detection>,
    pub alpha: Vec<f64>,
    pub profile: Vec<f32>,
    pub threshold: f64,
}

/// Coherence-magnitude guide for `k_eff` effective averages and `n_tests` cells (`Beta(1, K-1)`).
pub fn threshold(k_eff: f64, n_tests: f64, pfa: f64) -> f64 {
    let k = k_eff.max(2.0);
    (1.0 - (pfa / n_tests.max(1.0)).powf(1.0 / (k - 1.0))).max(0.0).sqrt()
}

/// Periodic linear interpolation of `(fx, fy)` on `[−0.5, 0.5)` at `x`.
fn interp_periodic(fx: &[f64], fy: &[f64], x: f64) -> f64 {
    let n = fx.len();
    let step = 1.0 / (n as f64);
    let u = ((x - fx[0]).rem_euclid(1.0)) / step;
    let i0 = (u.floor() as usize) % n;
    let i1 = (i0 + 1) % n;
    let t = u - u.floor();
    fy[i0] * (1.0 - t) + fy[i1] * t
}

/// Exact `H₀` variance per strip column `k` on the `mc`-point grid (avoids expanding `m × nchan`).
fn null_variance_cols(
    x: &[Complex32],
    nchan: usize,
    n_eff: usize,
    conj: bool,
    window: Window,
    twin: Window,
    pad: usize,
) -> Result<(Vec<Vec<f32>>, usize), String> {
    let m = pad.max(1) * n_eff;
    let c = nchan / 2;
    let n_psd = (1usize << (usize::BITS - 1 - x.len().leading_zeros())).min(1024);
    let hop_psd = (n_psd / 4).max(1);
    let st_w = stft(x, n_psd, Some(hop_psd), Window::Hann, 0, false)?;
    let w_p = make_window(Window::Hann, n_psd);
    let w2_p: f64 = w_p.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let kp = st_w.frames;
    let mut s_w = vec![0.0f64; n_psd];
    for frame in 0..kp {
        let row = &st_w.data[frame * n_psd..(frame + 1) * n_psd];
        for k in 0..n_psd {
            s_w[k] += (row[k].norm_sqr() as f64) / (w2_p * kp as f64);
        }
    }

    // Improper cross-PSD for non-conjugate real/improper noise
    let mut sc_re: Option<Vec<f64>> = None;
    let mut sc_im: Option<Vec<f64>> = None;
    if !conj {
        let mut sc_w = vec![Complex64::new(0.0, 0.0); n_psd];
        for frame in 0..kp {
            let row = &st_w.data[frame * n_psd..(frame + 1) * n_psd];
            for k in 0..n_psd {
                let neg = (n_psd - k) % n_psd;
                let a = Complex64::new(row[k].re as f64, row[k].im as f64);
                let b = Complex64::new(row[neg].re as f64, row[neg].im as f64);
                sc_w[k] += a * b / (w2_p * kp as f64);
            }
        }
        let mut any_sig = false;
        let mut re = vec![0.0f64; n_psd];
        let mut im = vec![0.0f64; n_psd];
        for k in 0..n_psd {
            let neg = (n_psd - k) % n_psd;
            if sc_w[k].norm_sqr() > (4.0 / kp.max(1) as f64) * s_w[k] * s_w[neg] {
                any_sig = true;
                re[k] = sc_w[k].re;
                im[k] = sc_w[k].im;
            }
        }
        if any_sig {
            sc_re = Some(re);
            sc_im = Some(im);
        }
    }

    let min_step = ((4 * n_psd + nchan - 1) / nchan.max(1)).max(64).next_power_of_two();
    let mc = if m > min_step * nchan && m % nchan == 0 {
        min_step * nchan
    } else {
        m
    };

    let nu: Vec<f64> = centered_freqs(mc);
    let s0: Vec<f32> = nu.iter().map(|&v| interp_periodic(&st_w.f, &s_w, v) as f32).collect();
    let sc0: Option<Vec<Complex32>> = match (&sc_re, &sc_im) {
        (Some(re), Some(im)) => Some(
            nu.iter()
                .map(|&v| {
                    Complex32::new(
                        interp_periodic(&st_w.f, re, v) as f32,
                        interp_periodic(&st_w.f, im, v) as f32,
                    )
                })
                .collect(),
        ),
        _ => None,
    };

    let w = make_window(window, nchan);
    let wc_val = w[c] as f64;
    let mut wbuf = vec![Complex32::new(0.0, 0.0); mc];
    for (i, &wi) in w.iter().enumerate() {
        let idx = (i as isize - c as isize).rem_euclid(mc as isize) as usize;
        wbuf[idx] = Complex32::new(wi, 0.0);
    }
    let mut planner = FftPlanner::<f32>::new();
    let fft_f: Arc<dyn Fft<f32>> = planner.plan_fft_forward(mc);
    let fft_i: Arc<dyn Fft<f32>> = planner.plan_fft_inverse(mc);
    fft_f.process(&mut wbuf);
    fftshift_in_place(&mut wbuf);
    let wc_spec: Vec<f32> = wbuf.iter().map(|z| z.re).collect();

    let g = make_window_f64(twin, n_eff);
    let g_sum: f64 = g.iter().sum();
    let g2_sum: f64 = g.iter().map(|&v| v * v).sum();
    let scale = ((g2_sum / (g_sum * g_sum)) / (wc_val * wc_val) / (mc as f64)) as f32;
    let inv_mc = 1.0 / (mc as f32);

    let mut fs0: Vec<Complex32> = s0.iter().map(|&v| Complex32::new(v, 0.0)).collect();
    fft_f.process(&mut fs0);

    // Parallel per-channel convolution
    let cols_mc: Vec<Vec<f32>> = (0..nchan)
        .into_par_iter()
        .map(|k| {
            let sh = (((k as f64 - c as f64) * (mc as f64) / (nchan as f64)).round()) as isize;
            let mut a_buf = vec![Complex32::new(0.0, 0.0); mc];
            let mut b_buf = if conj { vec![Complex32::new(0.0, 0.0); mc] } else { Vec::new() };
            let mut scratch = vec![Complex32::new(0.0, 0.0); fft_f.get_inplace_scratch_len().max(fft_i.get_inplace_scratch_len())];

            for j in 0..mc {
                let wk = wc_spec[(j as isize - sh).rem_euclid(mc as isize) as usize];
                a_buf[j] = Complex32::new(wk * wk * s0[j], 0.0);
                if conj {
                    b_buf[j] = Complex32::new(wk * s0[j], 0.0);
                }
            }
            fft_f.process_with_scratch(&mut a_buf, &mut scratch);
            if conj {
                fft_f.process_with_scratch(&mut b_buf, &mut scratch);
                for j in 0..mc {
                    a_buf[j] = a_buf[j] * fs0[j] + b_buf[j] * b_buf[j];
                }
            } else {
                for j in 0..mc {
                    a_buf[j] *= fs0[j].conj();
                }
                if let Some(ref sc) = sc0 {
                    let mut p1 = vec![Complex32::new(0.0, 0.0); mc];
                    let mut p2 = vec![Complex32::new(0.0, 0.0); mc];
                    for j in 0..mc {
                        let wk = wc_spec[(j as isize - sh).rem_euclid(mc as isize) as usize];
                        p1[j] = sc[j] * wk;
                        p2[j] = sc[j].conj() * wk;
                    }
                    fft_f.process_with_scratch(&mut p1, &mut scratch);
                    fft_f.process_with_scratch(&mut p2, &mut scratch);
                    for j in 0..mc {
                        a_buf[j] += p1[j] * p2[j];
                    }
                }
            }
            fft_i.process_with_scratch(&mut a_buf, &mut scratch);
            let half_mc = (mc / 2) as isize;
            (0..mc)
                .map(|qi| {
                    let q = qi as isize - half_mc;
                    let idx = (sh + q).rem_euclid(mc as isize) as usize;
                    (a_buf[idx].re * inv_mc).max(0.0) * scale
                })
                .collect()
        })
        .collect();

    Ok((cols_mc, mc))
}

/// Exact `H₀` variance of every SSCA cell `(m_rows × nchan)` under "stationary Gaussian with the
/// measured PSD" (including conjugate `X·X` self-pairs and real/improper non-conjugate `2f ≡ 0`
/// Isserlis cross-PSD pairings).
pub fn null_variance(
    x: &[Complex32],
    nchan: usize,
    n_eff: usize,
    conj: bool,
    window: Window,
    twin: Window,
    pad: usize,
) -> Result<Vec<f32>, String> {
    let m = pad.max(1) * n_eff;
    let (cols_mc, mc) = null_variance_cols(x, nchan, n_eff, conj, window, twin, pad)?;
    let mut out = vec![0.0f32; m * nchan];
    if mc == m {
        for (k, col) in cols_mc.iter().enumerate() {
            for r in 0..m {
                out[r * nchan + k] = col[r];
            }
        }
    } else {
        let ratio = (mc as f32) / (m as f32);
        for r in 0..m {
            let pos = (r as f32) * ratio;
            let i0 = (pos as usize) % mc;
            let i1 = (i0 + 1) % mc;
            let frac = pos - pos.floor();
            let dst = &mut out[r * nchan..(r + 1) * nchan];
            for k in 0..nchan {
                let v0 = cols_mc[k][i0];
                let v1 = cols_mc[k][i1];
                dst[k] = v0 + frac * (v1 - v0);
            }
        }
    }
    Ok(out)
}

/// Apply per-block empirical non-Gaussian excess variance inflation in-place on one contiguous strip column.
fn inflate_excess_col(t_col: &mut [f32], gamma: f32, block: usize, guard: usize) {
    let m = t_col.len();
    let nb = (m / block).max(1);
    let n = m / nb;
    let ln2 = std::f64::consts::LN_2;

    let mut hot = vec![false; m];
    for (r, &tv) in t_col.iter().enumerate() {
        if tv > gamma {
            let lo = r.saturating_sub(guard);
            let hi = (r + guard + 1).min(m);
            for h in &mut hot[lo..hi] {
                *h = true;
            }
        }
    }
    let mut vals = Vec::with_capacity(n);
    for b in 0..nb {
        vals.clear();
        let r0 = b * n;
        for r in r0..(r0 + n) {
            if !hot[r] {
                vals.push(t_col[r]);
            }
        }
        let valid = vals.len();
        let f_blk = if valid >= n / 4 && valid > 0 {
            let mid = (valid - 1) / 2;
            let (_, med, _) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
            let m_hat = (*med as f64) / ln2;
            let se = 1.0 / ((valid as f64).sqrt() * ln2);
            if m_hat > 1.0 + 3.0 * se { m_hat as f32 } else { 1.0 }
        } else {
            1.0
        };
        if f_blk > 1.0 {
            let end = if b + 1 == nb { m } else { r0 + n };
            for tv in &mut t_col[r0..end] {
                *tv /= f_blk;
            }
        }
    }
}

/// 8-segment `F(2, 14)` time-coherence p-value over `±2/N` quarter-bin de-rotation offsets.
pub fn time_coherence(
    x: &[Complex32],
    alpha: f64,
    f: f64,
    conj: bool,
    nfft: usize,
    segments: usize,
) -> f64 {
    let n = x.len();
    let hop = (nfft / 4).max(1);
    if n < nfft {
        return 0.0;
    }
    let m_tot = (n - nfft) / hop + 1;
    let m_seg = m_tot / segments;
    if m_seg < 2 {
        return 0.0;
    }
    let k_used = m_seg * segments;
    let fr = centered_freqs(nfft);
    let fi = fr
        .iter()
        .copied()
        .min_by(|&a, &b| {
            let da = ((a - f + 0.5).rem_euclid(1.0) - 0.5).abs();
            let db = ((b - f + 0.5).rem_euclid(1.0) - 0.5).abs();
            da.total_cmp(&db)
        })
        .unwrap_or(0.0);
    let f1 = fi + 0.5 * alpha;
    let f2 = if conj { 0.5 * alpha - fi } else { fi - 0.5 * alpha };
    let w = make_window_f64(Window::Hann, nfft);
    let w1: Vec<Complex64> = (0..nfft).map(|r| cis_cycles_f64(-f1 * r as f64) * w[r]).collect();
    let w2: Vec<Complex64> = (0..nfft).map(|r| cis_cycles_f64(-f2 * r as f64) * w[r]).collect();

    let mut z = Vec::with_capacity(k_used);
    for frame in 0..k_used {
        let s = frame * hop;
        let mut u = Complex64::new(0.0, 0.0);
        let mut v = Complex64::new(0.0, 0.0);
        for r in 0..nfft {
            let xr = Complex64::new(x[s + r].re as f64, x[s + r].im as f64);
            u += xr * w1[r];
            v += xr * w2[r];
        }
        let rot = cis_cycles_f64(-(s as f64) * alpha);
        z.push(u * (if conj { v } else { v.conj() }) * rot);
    }

    let reach = 2.0f64;
    let mut best_stat = 0.0f64;
    let b_f = segments as f64;
    for step_i in -8..=8 {
        let d = (step_i as f64) * 0.25 / (n as f64);
        let mut zb = vec![Complex64::new(0.0, 0.0); segments];
        for (seg, slot) in zb.iter_mut().enumerate() {
            let mut acc = Complex64::new(0.0, 0.0);
            for j in 0..m_seg {
                let frame = seg * m_seg + j;
                let s = (frame * hop) as f64;
                acc += z[frame] * cis_cycles_f64(-d * s);
            }
            *slot = acc / (m_seg as f64);
        }
        let mean: Complex64 = zb.iter().copied().sum::<Complex64>() / b_f;
        let s2: f64 = zb.iter().map(|&v| (v - mean).norm_sqr()).sum::<f64>() / (b_f - 1.0);
        let stat = b_f * mean.norm_sqr() / s2.max(1e-300);
        if stat > best_stat {
            best_stat = stat;
        }
    }
    (2.0 * reach * (1.0 + best_stat / (b_f - 1.0)).powf(-(b_f - 1.0))).min(1.0)
}

fn pick_peaks(alpha: &[f64], score: &[f32], thresh: f32, min_sep: f64, max_peaks: usize) -> Vec<(f64, f64)> {
    let n = score.len();
    if n < 3 {
        return Vec::new();
    }
    // 17-bin max filter for prominence
    let pm: Vec<f32> = if n > 17 {
        (0..n)
            .map(|i| {
                let lo = i.saturating_sub(8);
                let hi = (i + 9).min(n);
                score[lo..hi].iter().copied().fold(0.0f32, f32::max)
            })
            .collect()
    } else {
        score.to_vec()
    };
    let mut idx: Vec<usize> = (1..n - 1)
        .filter(|&i| score[i] > score[i - 1] && score[i] >= score[i + 1] && score[i] > thresh)
        .collect();
    idx.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
    idx.truncate(400);

    let da = if n > 1 { alpha[1] - alpha[0] } else { 0.0 };
    let mut found: Vec<(f64, f64)> = Vec::new();
    let mut kept: Vec<usize> = Vec::new();

    for i in idx {
        if !kept.is_empty() {
            let pos = kept.partition_point(|&k| k < i);
            let mut rejected = false;
            if pos > 0 {
                let k = kept[pos - 1];
                let mn = pm[k..=i].iter().copied().fold(f32::INFINITY, f32::min);
                if mn > 0.5 * score[i] {
                    rejected = true;
                }
            }
            if !rejected && pos < kept.len() {
                let k = kept[pos];
                let mn = pm[i..=k].iter().copied().fold(f32::INFINITY, f32::min);
                if mn > 0.5 * score[i] {
                    rejected = true;
                }
            }
            if rejected {
                continue;
            }
        }
        let (y0, y1, y2) = (score[i - 1] as f64, score[i] as f64, score[i + 1] as f64);
        let den = y0 - 2.0 * y1 + y2;
        let d = if den.abs() > 1e-30 { 0.5 * (y0 - y2) / den } else { 0.0 };
        let al = alpha[i] + d * da;
        if found.iter().any(|&(g, _)| (al - g).abs() < min_sep) {
            continue;
        }
        found.push((al, y1));
        let pos = kept.partition_point(|&k| k < i);
        kept.insert(pos, i);
        if found.len() >= max_peaks {
            break;
        }
    }
    found
}

/// Blind SSCA cycle-frequency search matching `cyclo_learn.detect.search`.
pub fn search(
    x: &[Complex32],
    nchan: usize,
    conj: bool,
    pfa: f64,
    pad: usize,
) -> Result<SearchResult, String> {
    let pad = pad.max(1);
    let cols = ssca_cols(x, nchan, conj, Window::Hann, Window::Hamming, 0, pad)?;
    let n_eff = cols.n_eff;
    let m = cols.m_rows;
    let np = cols.nchan;
    let (v_cols, mc) = null_variance_cols(x, np, n_eff, conj, Window::Hann, Window::Hamming, pad)?;
    let v_max = v_cols
        .iter()
        .flat_map(|col| col.iter().copied())
        .fold(0.0f32, f32::max);
    let floor = 1e-6 * v_max;

    let n_tests = (m * np) as f64 / if conj { 1.0 } else { 2.0 };
    let gamma = (n_tests / pfa).ln() as f32;
    let df = cols.df;
    let m_half = (m / 2) as isize;
    let ratio = (mc as f32) / (m as f32);

    let bad_row: Vec<bool> = (0..m)
        .map(|r| {
            let qm = (r as isize - m_half) as f64 / (m as f64);
            let c2 = if conj { qm } else { -qm };
            ((c2 + 0.5).rem_euclid(1.0) - 0.5).abs() > 0.5 - df
        })
        .collect();
    let bad_col: Vec<bool> = cols
        .fk
        .iter()
        .map(|&fk| ((fk + 0.5).rem_euclid(1.0) - 0.5).abs() > 0.5 - df)
        .collect();

    // Compute per-channel standardised statistics and excess inflation in parallel on contiguous columns
    let t_cols: Vec<Vec<f32>> = (0..np)
        .into_par_iter()
        .map(|k| {
            let s_col = &cols.strip_cols[k].0;
            let vc = &v_cols[k];
            let mut t_col = Vec::with_capacity(m);
            if mc == m {
                for r in 0..m {
                    t_col.push(s_col[r].norm_sqr() / vc[r].max(floor));
                }
            } else {
                for (r, &z) in s_col.iter().enumerate() {
                    let pos = (r as f32) * ratio;
                    let i0 = (pos as usize) % mc;
                    let i1 = (i0 + 1) % mc;
                    let frac = pos - pos.floor();
                    let vv = vc[i0] + frac * (vc[i1] - vc[i0]);
                    t_col.push(z.norm_sqr() / vv.max(floor));
                }
            }
            inflate_excess_col(&mut t_col, gamma, 256 * pad, 3 * pad);
            if bad_col[k] {
                t_col.fill(0.0);
            } else {
                for (tv, &bad) in t_col.iter_mut().zip(bad_row.iter()) {
                    if bad {
                        *tv = 0.0;
                    }
                }
            }
            t_col
        })
        .collect();

    // Exact integer-lattice max-profile
    let bins = if conj { 2 * n_eff } else { n_eff };
    let lo = if conj { -1.0 } else { 0.0 };
    let tot = bins * pad;
    let s_step = (m / np) as isize;
    let cc = (np / 2) as isize;
    let base = if conj { m_half } else { -m_half };

    let mut fine_t = vec![0.0f32; tot];
    let mut fine_c = vec![0.0f32; tot];
    for k in 0..np {
        if bad_col[k] {
            continue;
        }
        let off_k = base + (k as isize - cc) * s_step;
        let r0 = (-off_k).max(0) as usize;
        let r1 = (m as isize).min(tot as isize - off_k).max(0) as usize;
        let tc = &t_cols[k];
        let cc_col = &cols.strip_cols[k].1;
        for r in r0..r1 {
            if bad_row[r] {
                continue;
            }
            let dst = (off_k + r as isize) as usize;
            let tv = tc[r];
            if tv > fine_t[dst] {
                fine_t[dst] = tv;
            }
            let cv = cc_col[r];
            if cv > fine_c[dst] {
                fine_c[dst] = cv;
            }
        }
    }

    let mut alpha = Vec::with_capacity(bins);
    let mut score = Vec::with_capacity(bins);
    let mut prof = Vec::with_capacity(bins);
    for b in 0..bins {
        let a_c = lo + (b as f64 + 0.5) * (1.0 - lo) / (bins as f64);
        alpha.push(a_c);
        let mut mt = 0.0f32;
        let mut mc_v = 0.0f32;
        for p in 0..pad {
            mt = mt.max(fine_t[b * pad + p]);
            mc_v = mc_v.max(fine_c[b * pad + p]);
        }
        let keep = a_c.abs() < 1.0 - 2.0 * df && (conj || a_c.abs() > 4.0 * cols.dalpha);
        score.push(if keep { mt } else { 0.0 });
        prof.push(mc_v);
    }

    let found = pick_peaks(&alpha, &score, gamma, 3.0 * cols.dalpha, 512);
    let mut cands = Vec::with_capacity(found.len());
    for &(a, sc) in &found {
        let bi = (((a - lo) / (1.0 - lo) * bins as f64 - 0.5).round() as isize)
            .clamp(0, (bins - 1) as isize) as usize;
        let mut best_s = -1.0f32;
        let mut f_peak = 0.0f64;
        let mut best_t = -1.0f32;
        let mut f_test = 0.0f64;

        for &shift in &[0.0f64, -1.0, 1.0] {
            let a_lo = a + shift - 1.5 * cols.dalpha;
            let a_hi = a + shift + 1.5 * cols.dalpha;
            for (k, &fk_v) in cols.fk.iter().enumerate() {
                let i0 = ((m as f64 * (a_lo - fk_v)).ceil() as isize + m_half).clamp(0, m as isize) as usize;
                let i1 = ((m as f64 * (a_hi - fk_v)).floor() as isize + m_half + 1).clamp(0, m as isize) as usize;
                let tc = &t_cols[k];
                let sc_col = &cols.strip_cols[k].0;
                for r in i0..i1 {
                    let tv = tc[r];
                    let sv = sc_col[r].norm();
                    let a_cell = fk_v + (r as isize - m_half) as f64 / (m as f64);
                    let f_cell = fk_v - 0.5 * a_cell;
                    if shift == 0.0 && tv > best_t {
                        best_t = tv;
                        f_test = f_cell;
                    }
                    if tv > gamma && sv > best_s {
                        best_s = sv;
                        f_peak = (f_cell - 0.5 * shift + 0.5).rem_euclid(1.0) - 0.5;
                    }
                }
            }
        }
        let strength = prof[bi.saturating_sub(1)..=(bi + 1).min(bins - 1)]
            .iter()
            .copied()
            .fold(0.0f32, f32::max) as f64;
        cands.push((a, sc, strength, f_peak, f_test));
    }

    let limit = pfa / (found.len().max(1) as f64);
    let detections: Vec<Detection> = cands
        .into_par_iter()
        .filter_map(|(a, sc, strength, f_peak, f_test)| {
            let pv = time_coherence(x, a, f_test, conj, np, 8);
            if pv <= limit {
                Some(Detection {
                    alpha: a,
                    conj,
                    strength,
                    score: sc,
                    f: f_peak,
                })
            } else {
                None
            }
        })
        .collect();

    Ok(SearchResult {
        detections,
        alpha,
        profile: prof,
        threshold: threshold(1.9 * cols.k, n_tests, pfa),
    })
}
