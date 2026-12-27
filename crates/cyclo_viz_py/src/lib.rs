//! PyO3 native bindings exposing `cyclo_viz` (Rust) to Python `cyclo_viz` with GIL release
//! across Rayon worker threads.
//!
//! Complex64 inputs arrive as little-endian interleaved float32 byte buffers (`x.view(float32)`
//! or raw `.cf32` bytes), avoiding NumPy C-API version coupling while keeping transfers fast.

use num_complex::Complex32;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use cyclo_viz::{
    caf as rs_caf, fam_guide as rs_fam_guide, fam_image as rs_fam_image,
    fast_sc_guide as rs_fast_sc_guide, fast_sc_image as rs_fast_sc_image, psd as rs_psd,
    scf_slice as rs_scf_slice, search as rs_search, spectrogram as rs_spectrogram,
    subband_probe as rs_subband_probe, Window,
};

fn decode_c64(raw: &[u8]) -> PyResult<Vec<Complex32>> {
    if raw.len() % 8 != 0 {
        return Err(PyValueError::new_err(
            "expected complex64 byte buffer (length multiple of 8)",
        ));
    }
    Ok(raw
        .chunks_exact(8)
        .map(|c| {
            Complex32::new(
                f32::from_le_bytes(c[0..4].try_into().unwrap()),
                f32::from_le_bytes(c[4..8].try_into().unwrap()),
            )
        })
        .collect())
}

fn f32_bytes<'py>(py: Python<'py>, v: &[f32]) -> Bound<'py, PyBytes> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    PyBytes::new(py, &out)
}

fn f64_bytes<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyBytes> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    PyBytes::new(py, &out)
}

fn c32_bytes<'py>(py: Python<'py>, v: &[Complex32]) -> Bound<'py, PyBytes> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for &c in v {
        out.extend_from_slice(&c.re.to_le_bytes());
        out.extend_from_slice(&c.im.to_le_bytes());
    }
    PyBytes::new(py, &out)
}

fn plane_to_py<'py>(py: Python<'py>, img: cyclo_viz::PlaneImage) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("S", f32_bytes(py, &img.s))?;
    d.set_item("C", f32_bytes(py, &img.c))?;
    d.set_item("rows", img.rows)?;
    d.set_item("cols", img.cols)?;
    d.set_item("alpha", f64_bytes(py, &img.alpha))?;
    d.set_item("f", f64_bytes(py, &img.f))?;
    d.set_item("profile", f32_bytes(py, &img.profile))?;
    d.set_item("profile_alpha", f64_bytes(py, &img.profile_alpha))?;
    d.set_item("df", img.df)?;
    d.set_item("dalpha", img.dalpha)?;
    d.set_item("dt", img.dt)?;
    d.set_item("K", img.k)?;
    let null = PyDict::new(py);
    null.set_item("mu", img.null.mu)?;
    null.set_item("cells", img.null.cells)?;
    null.set_item("mu_self", img.null.mu_self)?;
    null.set_item("self_cells", img.null.self_cells)?;
    d.set_item("null", null)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (x_bytes, nchan=64, conj=false, rows=256, cols=None, alpha_lo=0.0, alpha_hi=1.0, profile_bins=2048, n0=0, pad=2, pfa=1e-3))]
#[allow(clippy::too_many_arguments)]
fn fam_image<'py>(
    py: Python<'py>,
    x_bytes: &[u8],
    nchan: usize,
    conj: bool,
    rows: usize,
    cols: Option<usize>,
    alpha_lo: f64,
    alpha_hi: f64,
    profile_bins: usize,
    n0: i64,
    pad: usize,
    pfa: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let x = decode_c64(x_bytes)?;
    let cols = cols.unwrap_or(nchan);
    let (img, guide) = py
        .allow_threads(|| {
            let img = rs_fam_image(
                &x,
                nchan,
                conj,
                rows,
                cols,
                (alpha_lo, alpha_hi),
                profile_bins,
                n0,
                pad,
            )?;
            let g = rs_fam_guide(&img, pfa);
            Ok::<_, String>((img, g))
        })
        .map_err(PyValueError::new_err)?;
    let d = plane_to_py(py, img)?;
    d.set_item("guide", guide)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (x_bytes, nchan=128, conj=false, rows=256, cols=None, alpha_lo=0.0, alpha_hi=1.0, profile_bins=2048, n0=0, pad=2, pfa=1e-3))]
#[allow(clippy::too_many_arguments)]
fn fast_sc_image<'py>(
    py: Python<'py>,
    x_bytes: &[u8],
    nchan: usize,
    conj: bool,
    rows: usize,
    cols: Option<usize>,
    alpha_lo: f64,
    alpha_hi: f64,
    profile_bins: usize,
    n0: i64,
    pad: usize,
    pfa: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let x = decode_c64(x_bytes)?;
    let cols = cols.unwrap_or(nchan);
    let (img, guide) = py
        .allow_threads(|| {
            let img = rs_fast_sc_image(
                &x,
                nchan,
                conj,
                rows,
                cols,
                (alpha_lo, alpha_hi),
                profile_bins,
                n0,
                pad,
            )?;
            let g = rs_fast_sc_guide(&img, pfa);
            Ok::<_, String>((img, g))
        })
        .map_err(PyValueError::new_err)?;
    let d = plane_to_py(py, img)?;
    d.set_item("guide", guide)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (x_bytes, alpha, nchan=256, conj=false, n0=0, err=true))]
fn scf_slice<'py>(
    py: Python<'py>,
    x_bytes: &[u8],
    alpha: f64,
    nchan: usize,
    conj: bool,
    n0: i64,
    err: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let x = decode_c64(x_bytes)?;
    let sl = py
        .allow_threads(|| rs_scf_slice(&x, alpha, nchan, None, Window::Hann, conj, n0, err))
        .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("f", f64_bytes(py, &sl.f))?;
    d.set_item("S", c32_bytes(py, &sl.s))?;
    d.set_item("C", c32_bytes(py, &sl.c))?;
    if let Some(ref e) = sl.err {
        d.set_item("E", f32_bytes(py, e))?;
    }
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (x_bytes, nchan=64, conj=false, pfa=1e-3, pad=2))]
fn search<'py>(
    py: Python<'py>,
    x_bytes: &[u8],
    nchan: usize,
    conj: bool,
    pfa: f64,
    pad: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let x = decode_c64(x_bytes)?;
    let res = py
        .allow_threads(|| rs_search(&x, nchan, conj, pfa, pad))
        .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    let dets: Vec<(f64, bool, f64, f64, f64)> = res
        .detections
        .into_iter()
        .map(|det| (det.alpha, det.conj, det.strength, det.score, det.f))
        .collect();
    d.set_item("detections", dets)?;
    d.set_item("alpha", f64_bytes(py, &res.alpha))?;
    d.set_item("profile", f32_bytes(py, &res.profile))?;
    d.set_item("threshold", res.threshold)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (x_bytes, nchan=256))]
fn psd<'py>(py: Python<'py>, x_bytes: &[u8], nchan: usize) -> PyResult<Bound<'py, PyDict>> {
    let x = decode_c64(x_bytes)?;
    let sp = py
        .allow_threads(|| rs_psd(&x, nchan, None, Window::Hann))
        .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("f", f64_bytes(py, &sp.f))?;
    d.set_item("S", f32_bytes(py, &sp.s))?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (x_bytes, nfft=256, rows=256))]
fn spectrogram<'py>(
    py: Python<'py>,
    x_bytes: &[u8],
    nfft: usize,
    rows: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let x = decode_c64(x_bytes)?;
    let (f, data, actual_rows, row_len) = py
        .allow_threads(|| rs_spectrogram(&x, nfft, rows, Window::Hann))
        .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("f", f64_bytes(py, &f))?;
    d.set_item("P", f32_bytes(py, &data))?;
    d.set_item("rows", actual_rows)?;
    d.set_item("cols", nfft)?;
    d.set_item("row_len", row_len)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (x_bytes, alphas, taus, conj=false, n0=0))]
fn caf<'py>(
    py: Python<'py>,
    x_bytes: &[u8],
    alphas: Vec<f64>,
    taus: Vec<i64>,
    conj: bool,
    n0: i64,
) -> PyResult<Bound<'py, PyBytes>> {
    let x = decode_c64(x_bytes)?;
    let out = py
        .allow_threads(|| rs_caf::caf(&x, &alphas, &taus, conj, n0))
        .map_err(PyValueError::new_err)?;
    Ok(c32_bytes(py, &out))
}

#[pyfunction]
#[pyo3(signature = (x_bytes, f1, f2, nchan=128, hop=None, conj=false, n0=0))]
#[allow(clippy::too_many_arguments)]
fn subband_probe<'py>(
    py: Python<'py>,
    x_bytes: &[u8],
    f1: f64,
    f2: f64,
    nchan: usize,
    hop: Option<usize>,
    conj: bool,
    n0: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let x = decode_c64(x_bytes)?;
    let (z, mean) = py
        .allow_threads(|| rs_subband_probe(&x, f1, f2, nchan, hop, conj, Window::Hann, n0))
        .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("z", c32_bytes(py, &z))?;
    d.set_item("mean", c32_bytes(py, &mean))?;
    Ok(d)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(fam_image, m)?)?;
    m.add_function(wrap_pyfunction!(fast_sc_image, m)?)?;
    m.add_function(wrap_pyfunction!(scf_slice, m)?)?;
    m.add_function(wrap_pyfunction!(search, m)?)?;
    m.add_function(wrap_pyfunction!(psd, m)?)?;
    m.add_function(wrap_pyfunction!(spectrogram, m)?)?;
    m.add_function(wrap_pyfunction!(caf, m)?)?;
    m.add_function(wrap_pyfunction!(subband_probe, m)?)?;
    Ok(())
}
