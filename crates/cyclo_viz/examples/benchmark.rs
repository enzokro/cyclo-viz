//! Benchmark Rust `cyclo-viz` estimators across standard record lengths.
//!
//! Run with: `cargo run -p cyclo-viz --release --example benchmark`

use std::time::Instant;

use cyclo_viz::{
    cms, cyclic_autocorrelation, fam_image, fast_sc_image, scf_slice, search, signals, ssca, Window,
};

fn time_ms<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    f(); // warm-up
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

fn main() {
    println!("| N | FAM image (64) | Fast-SC image (64) | SSCA (64) | Blind search (64) | TSM slice (256) | CMS (128) | CAF (9×33) |");
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|");
    let taus: Vec<i64> = (-16..=16).collect();
    let alphas = vec![-0.2, -0.1, 0.0, 0.1, 0.2, -0.3, 0.3, -0.4, 0.4];
    for &n in &[32768usize, 65536, 131072] {
        let x = signals::bpsk_rect(n, 0.1, 0.05, -10.0, 1);
        let t_fam = time_ms(3, || {
            let _ = fam_image(&x, 64, false, 256, 64, (0.0, 0.5), 2048, 0, 2).unwrap();
        });
        let t_fsc = time_ms(3, || {
            let _ = fast_sc_image(&x, 64, false, 256, 64, (0.0, 0.5), 2048, 0, 2).unwrap();
        });
        let t_ssca = time_ms(3, || {
            let _ = ssca(&x, 64, false, Window::Hann, Window::Hamming, 0, 2).unwrap();
        });
        let t_search = time_ms(3, || {
            let _ = search(&x, 64, false, 1e-3, 2).unwrap();
        });
        let t_tsm = time_ms(5, || {
            let _ = scf_slice(&x, 0.1, 256, None, Window::Hann, false, 0, true).unwrap();
        });
        let t_cms = time_ms(3, || {
            let _ = cms(&x, 128, None, Window::Hann, Window::Hann, 0, true).unwrap();
        });
        let t_caf = time_ms(3, || {
            let _ = cyclic_autocorrelation(&x, &alphas, &taus, false, 0).unwrap();
        });
        println!(
            "| {n} | {t_fam:.1} ms | {t_fsc:.1} ms | {t_ssca:.1} ms | {t_search:.1} ms | {t_tsm:.2} ms | {t_cms:.1} ms | {t_caf:.1} ms |"
        );
    }
}
