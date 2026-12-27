//! Channelizers and ordinary (`α = 0`) spectral analysis: STFT, Welch PSD, spectrogram,
//! and arbitrary-frequency complex demodulates.

use std::sync::Arc;

use num_complex::Complex32;
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};

use crate::util::{centered_freqs, cis_cycles_f32, fftshift_in_place, make_window, Window};

/// Welch power spectral density estimate at normalised sample rate `fs = 1`.
#[derive(Debug, Clone)]
pub struct Spectrum {
    pub f: Vec<f64>,
    pub s: Vec<f32>,
}

/// Output of `stft`: row-major `(frames, nfft)` matrix of complex demodulates.
#[derive(Debug, Clone)]
pub struct Stft {
    pub data: Vec<Complex32>,
    pub frames: usize,
    pub nfft: usize,
    pub f: Vec<f64>,
    pub starts: Vec<i64>,
}

/// Build the `(nfft × nfft)` absolute-time demodulation table `e^{-i 2π f_k r}` for `r = 0..nfft`.
pub(crate) fn demod_table(nfft: usize) -> Vec<Complex32> {
    let c = (nfft / 2) as isize;
    let nf = nfft as f64;
    let mut tbl = vec![Complex32::new(0.0, 0.0); nfft * nfft];
    for r in 0..nfft {
        let row = &mut tbl[r * nfft..(r + 1) * nfft];
        for (k, slot) in row.iter_mut().enumerate() {
            let phase_idx = ((k as isize - c) * (r as isize)).rem_euclid(nfft as isize);
            let cycles = -(phase_idx as f64) / nf;
            *slot = cis_cycles_f32(cycles);
        }
    }
    tbl
}

/// Short-time Fourier transform filter bank.
///
/// With `absolute = true`, each frame `m` starting at `n_m = n0 + m * hop` is phase-referenced
/// to absolute time `0` via integer-mod arithmetic (`e^{-i 2π f_k n_m}`), yielding exact complex
/// demodulates ready for cross-channel correlation in FAM, SSCA, and Fast-SC.
pub fn stft(
    x: &[Complex32],
    nfft: usize,
    hop: Option<usize>,
    window: Window,
    n0: i64,
    absolute: bool,
) -> Result<Stft, String> {
    if nfft == 0 {
        return Err("nfft must be positive".to_string());
    }
    if x.len() < nfft {
        return Err(format!(
            "a record of {} samples is shorter than one {nfft}-sample frame",
            x.len()
        ));
    }
    let hop = hop.unwrap_or_else(|| (nfft / 4).max(1)).max(1);
    let n_frames = (x.len() - nfft) / hop + 1;
    let w = make_window(window, nfft);
    let mut planner = FftPlanner::<f32>::new();
    let fft: Arc<dyn Fft<f32>> = planner.plan_fft_forward(nfft);
    let demod = if absolute {
        Some(demod_table(nfft))
    } else {
        None
    };

    let mut data = vec![Complex32::new(0.0, 0.0); n_frames * nfft];
    let starts: Vec<i64> = (0..n_frames)
        .map(|m| n0 + (m as i64) * (hop as i64))
        .collect();

    data.par_chunks_mut(nfft)
        .enumerate()
        .for_each_init(
            || vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()],
            |scratch, (m, out)| {
                let s = m * hop;
                for i in 0..nfft {
                    out[i] = x[s + i] * w[i];
                }
                fft.process_with_scratch(out, scratch);
                fftshift_in_place(out);
                if let Some(ref tbl) = demod {
                    let r = starts[m].rem_euclid(nfft as i64) as usize;
                    let row = &tbl[r * nfft..(r + 1) * nfft];
                    for k in 0..nfft {
                        out[k] *= row[k];
                    }
                }
            },
        );

    Ok(Stft {
        data,
        frames: n_frames,
        nfft,
        f: centered_freqs(nfft),
        starts,
    })
}

/// Complex demodulate of a single sub-band centred at arbitrary frequency `fc` (cycles/sample).
pub fn demodulate(
    x: &[Complex32],
    fc: f64,
    nchan: usize,
    hop: Option<usize>,
    window: Window,
    n0: i64,
) -> Result<Vec<Complex32>, String> {
    if nchan == 0 || x.len() < nchan {
        return Err(format!(
            "a record of {} samples is shorter than one {nchan}-sample frame",
            x.len()
        ));
    }
    let hop = hop.unwrap_or_else(|| (nchan / 2).max(1)).max(1);
    let n_frames = (x.len() - nchan) / hop + 1;
    let w = make_window(window, nchan);

    // Shift to baseband once: u[n] = x[n] * e^{-i 2π fc (n0 + n)}
    let u: Vec<Complex32> = x
        .par_iter()
        .enumerate()
        .map(|(i, &xi)| xi * cis_cycles_f32(-fc * ((n0 + i as i64) as f64)))
        .collect();

    let out: Vec<Complex32> = (0..n_frames)
        .into_par_iter()
        .map(|m| {
            let s = m * hop;
            let mut acc = Complex32::new(0.0, 0.0);
            for i in 0..nchan {
                acc += u[s + i] * w[i];
            }
            acc
        })
        .collect();
    Ok(out)
}

/// Welch power spectral density (density scaling at `fs = 1`).
pub fn psd(
    x: &[Complex32],
    nchan: usize,
    hop: Option<usize>,
    window: Window,
) -> Result<Spectrum, String> {
    let st = stft(x, nchan, hop, window, 0, false)?;
    let w = make_window(window, nchan);
    let w2: f32 = w.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (w2 * st.frames as f32);
    let mut s = vec![0.0f32; nchan];
    for m in 0..st.frames {
        let row = &st.data[m * nchan..(m + 1) * nchan];
        for k in 0..nchan {
            s[k] += row[k].norm_sqr();
        }
    }
    for v in &mut s {
        *v *= inv;
    }
    Ok(Spectrum { f: st.f, s })
}

/// Power spectrogram averaged into up to `rows` waterfall rows (`(f, data, actual_rows, row_len)`).
pub fn spectrogram(
    x: &[Complex32],
    nfft: usize,
    rows: usize,
    window: Window,
) -> Result<(Vec<f64>, Vec<f32>, usize, f64), String> {
    if rows == 0 {
        return Err("rows must be positive".to_string());
    }
    let hop = ((x.len().saturating_sub(nfft)) / (rows * 2)).max(1);
    let st = stft(x, nfft, Some(hop), window, 0, false)?;
    let w = make_window(window, nfft);
    let w2: f32 = w.iter().map(|&v| v * v).sum();
    let per = st.frames / rows;
    if per >= 1 {
        let mut out = vec![0.0f32; rows * nfft];
        let inv = 1.0 / (w2 * per as f32);
        for r in 0..rows {
            let dst = &mut out[r * nfft..(r + 1) * nfft];
            for j in 0..per {
                let src = &st.data[(r * per + j) * nfft..(r * per + j + 1) * nfft];
                for k in 0..nfft {
                    dst[k] += src[k].norm_sqr();
                }
            }
            for v in dst {
                *v *= inv;
            }
        }
        Ok((st.f, out, rows, x.len() as f64 / rows as f64))
    } else {
        let inv = 1.0 / w2;
        let out: Vec<f32> = st.data.iter().map(|c| c.norm_sqr() * inv).collect();
        Ok((st.f, out, st.frames, x.len() as f64 / st.frames as f64))
    }
}
