//! `cyclo-viz`: calibrated, multi-threaded cyclostationary signal processing estimators in Rust.
//!
//! Conventions match `cyclo_learn`:
//! - Time in samples, frequency in cycles/sample (`fs = 1`).
//! - Symmetric convention `x(t + τ/2) x^{(*)}(t − τ/2)` referenced to absolute sample time `n0`.
//! - Full-record `smooth_len` frame lengths, `R_w(δ)` window equalisation, periodic Catmull–Rom
//!   PSD interpolation, and calibrated `H₀` thresholds.

#![forbid(unsafe_code)]

pub mod caf;
pub mod detect;
pub mod io;
pub mod scf;
pub mod signals;
pub mod spectral;
pub mod util;

pub use caf::{caf as cyclic_autocorrelation, cyclic_mean, find_lines, tv_autocorr, CafStream, Line};
pub use detect::{null_variance, search, threshold, time_coherence, Detection, SearchResult};
pub use io::{encode_cf32, encode_tim, parse_cf32, parse_tim, read_tim, write_tim};
pub use scf::{
    cms, fam_guide, fam_image, fast_sc_guide, fast_sc_image, scf_fsm, scf_slice, ssca,
    subband_probe, welch_variance, CmsPlane, GuideNull, PlaneImage, ProbeStream, Slice, SscaPlane,
};
pub use spectral::{demodulate, psd, spectrogram, stft, Spectrum, Stft};
pub use util::{centered_freqs, make_window, smooth_len, Window};

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex32;

    fn median_f32(vals: &[f32]) -> f32 {
        let mut v = vals.to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    }

    #[test]
    fn tim_and_cf32_roundtrip() {
        let x = signals::bpsk_rect(256, 0.1, 0.05, -10.0, 1);
        let raw_tim = encode_tim(&x);
        assert_eq!(parse_tim(&raw_tim).unwrap(), x);
        let raw_cf = encode_cf32(&x);
        assert_eq!(parse_cf32(&raw_cf).unwrap(), x);
    }

    #[test]
    fn unit_white_noise_psd_is_calibrated() {
        let x = signals::awgn(1 << 15, 1.0, 42);
        let sp = psd(&x, 256, None, Window::Hann).unwrap();
        let med = median_f32(&sp.s);
        assert!((med - 1.0).abs() < 0.06, "PSD median {med}");

        let sl = scf_slice(&x, 0.0, 256, None, Window::Hann, false, 0, true).unwrap();
        let mags: Vec<f32> = sl.s.iter().map(|c| c.norm()).collect();
        assert!((median_f32(&mags) - 1.0).abs() < 0.06);
        assert!(sl.err.as_ref().unwrap().iter().all(|&e| e.is_finite() && e > 0.0));

        let fsm = scf_fsm(&x, 0.0, 1.0 / 128.0, false, Window::Hann, 0, Some(256)).unwrap();
        let fmags: Vec<f32> = fsm.s.iter().map(|c| c.norm()).collect();
        assert!((median_f32(&fmags) - 1.0).abs() < 0.06);
    }

    #[test]
    fn bpsk_detects_rate_and_carrier_and_noise_stays_empty() {
        let x = signals::bpsk_rect(1 << 15, 0.1, 0.05, -10.0, 1);
        let nc = search(&x, 64, false, 1e-3, 2).unwrap();
        assert!(
            nc.detections.iter().any(|d| (d.alpha - 0.1).abs() < 5e-4),
            "missed 1/T = 0.1 in {:?}",
            nc.detections
        );
        let cj = search(&x, 64, true, 1e-3, 2).unwrap();
        assert!(
            cj.detections.iter().any(|d| (d.alpha - 0.1).abs() < 5e-4),
            "missed 2f0 = 0.1 in {:?}",
            cj.detections
        );

        let w = signals::awgn(1 << 15, 1.0, 7);
        assert!(search(&w, 64, false, 1e-3, 2).unwrap().detections.is_empty());
        assert!(search(&w, 64, true, 1e-3, 2).unwrap().detections.is_empty());
    }

    #[test]
    fn fam_and_fast_sc_guides_hold_on_noise_and_clear_on_bpsk() {
        let w = signals::awgn(1 << 15, 1.0, 9);
        let fam_w = fam_image(&w, 64, false, 256, 64, (0.0, 0.5), 1024, 0, 2).unwrap();
        let fg = fam_guide(&fam_w, 1e-3);
        let top_w = fam_w.profile[8..].iter().copied().fold(0.0f32, f32::max) as f64;
        assert!(top_w < 1.05 * fg, "noise peak {top_w} exceeded guide {fg}");

        let fsc_w = fast_sc_image(&w, 64, false, 256, 64, (0.0, 0.5), 1024, 0, 2).unwrap();
        let sg = fast_sc_guide(&fsc_w, 1e-3);
        let top_fw = fsc_w.profile[8..].iter().copied().fold(0.0f32, f32::max) as f64;
        assert!(top_fw < 1.05 * sg, "Fast-SC noise peak {top_fw} exceeded guide {sg}");

        let x = signals::bpsk_rect(1 << 15, 0.1, 0.05, -10.0, 1);
        let fam_x = fam_image(&x, 64, false, 256, 64, (0.0, 0.5), 1024, 0, 2).unwrap();
        let top_x = fam_x.profile[8..].iter().copied().fold(0.0f32, f32::max) as f64;
        assert!(top_x > 2.0 * fam_guide(&fam_x, 1e-3));
    }

    #[test]
    fn bearing_fault_harmonics_detected() {
        let x = signals::bearing_impacts(1 << 15, 0.008, 0.22, 0.03, 0.01, -10.0, 9);
        let res = search(&x, 64, false, 1e-3, 2).unwrap();
        assert!(
            res.detections.iter().any(|d| (d.alpha - 0.008).abs() < 4e-4),
            "missed bearing fault rate 0.008 in {:?}",
            res.detections
        );
    }

    #[test]
    fn streaming_probe_and_caf_match_batch() {
        let x = signals::bpsk_rect(8192, 0.1, 0.05, -10.0, 3);
        let (zb, mb) = subband_probe(&x, 0.1, 0.0, 128, Some(64), false, Window::Hann, 1000).unwrap();
        let mut ps = ProbeStream::new(0.1, 0.0, 128, Some(64), false, Window::Hann);
        let mut last = None;
        let mut pos = 0usize;
        for &sz in &[137usize, 500, 1777, 2500, 4000] {
            if pos >= x.len() {
                break;
            }
            let end = (pos + sz).min(x.len());
            if let Some(r) = ps.push(&x[pos..end], 1000 + pos as i64) {
                last = Some(r);
            }
            pos = end;
        }
        let (_, mean_s, cnt) = last.unwrap();
        assert_eq!(cnt, zb.len());
        let last_b = mb.last().unwrap();
        assert!((mean_s.re - last_b.re as f64).abs() < 1e-4);
        assert!((mean_s.im - last_b.im as f64).abs() < 1e-4);

        let taus: Vec<i64> = (-4..=4).collect();
        let alphas = vec![-0.1, 0.0, 0.1];
        let mut cs = CafStream::new(alphas.clone(), taus.clone(), false);
        let mut pos = 0;
        let mut last_c = None;
        for &sz in &[50usize, 300, 1500, 3000, 4000] {
            if pos >= x.len() {
                break;
            }
            let end = (pos + sz).min(x.len());
            if let Some(r) = cs.push(&x[pos..end], 1000 + pos as i64) {
                last_c = Some(r);
            }
            pos = end;
        }
        let (r_s, cnt_c) = last_c.unwrap();
        assert_eq!(cnt_c, x.len() - 8);
        let batch = cyclic_autocorrelation(&x, &alphas, &taus, false, 1000).unwrap();
        for (a, b) in r_s.iter().zip(batch.iter()) {
            let diff = (*a - *b).norm();
            assert!(diff < 2e-3, "CAF stream vs batch diff {diff}");
        }
    }

    #[test]
    fn find_lines_recovers_tone() {
        let n = 1 << 14;
        let mut x = signals::awgn(n, 0.09, 0);
        for (i, c) in x.iter_mut().enumerate() {
            let e = util::cis_cycles_f32(0.15 * i as f64);
            *c += e;
        }
        let lines = find_lines(&x, 1e-4, 2, 257, Some(8), 0);
        assert!(!lines.is_empty());
        assert!((lines[0].freq - 0.15).abs() < 1e-4);
        assert!((lines[0].amp.norm() - 1.0).abs() < 0.05);
        let _ = Complex32::new(0.0, 0.0);
    }
}
