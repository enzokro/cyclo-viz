//! Binary signal I/O: CSP Blog `.tim` format and raw interleaved little-endian `.cf32` I/Q.
//!
//! Layout matches `cyclo_learn.io` byte for byte:
//! - `.tim`: little-endian `i32` kind (`1` = real, `2` = complex), `i32` count `N`,
//!   followed by `N` (real) or `2N` (interleaved `Re, Im`) little-endian `f32` samples.
//! - `.cf32`: headerless interleaved little-endian `f32` `(Re, Im)` pairs.

use std::fs;
use std::path::Path;

use num_complex::Complex32;

/// Decode `.tim` bytes into a 1-D `Vec<Complex32>` (real inputs carry zero imaginary part).
pub fn parse_tim(raw: &[u8]) -> Result<Vec<Complex32>, String> {
    if raw.len() < 8 {
        return Err(format!("{} bytes: too short for a .tim header", raw.len()));
    }
    let kind = i32::from_le_bytes(raw[0..4].try_into().unwrap());
    let n_i32 = i32::from_le_bytes(raw[4..8].try_into().unwrap());
    if kind != 1 && kind != 2 {
        return Err(format!("type flag {kind}, expected 1 (real) or 2 (complex)"));
    }
    if n_i32 < 0 {
        return Err(format!("negative sample count {n_i32}"));
    }
    let n = n_i32 as usize;
    let expected = 8 + 4 * (kind as usize) * n;
    if raw.len() != expected {
        return Err(format!(
            "{} bytes for {n} {} samples, expected {expected}",
            raw.len(),
            if kind == 2 { "complex" } else { "real" }
        ));
    }
    let body = &raw[8..];
    let mut out = Vec::with_capacity(n);
    if kind == 2 {
        for chunk in body.chunks_exact(8) {
            let re = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let im = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
            out.push(Complex32::new(re, im));
        }
    } else {
        for chunk in body.chunks_exact(4) {
            let re = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
            out.push(Complex32::new(re, 0.0));
        }
    }
    Ok(out)
}

/// Encode complex samples into `.tim` bytes (kind = 2, complex little-endian `f32`).
pub fn encode_tim(x: &[Complex32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + 8 * x.len());
    out.extend_from_slice(&2i32.to_le_bytes());
    out.extend_from_slice(&(x.len() as i32).to_le_bytes());
    for c in x {
        out.extend_from_slice(&c.re.to_le_bytes());
        out.extend_from_slice(&c.im.to_le_bytes());
    }
    out
}

/// Read a `.tim` file from disk.
pub fn read_tim(path: impl AsRef<Path>) -> Result<Vec<Complex32>, String> {
    let raw = fs::read(path.as_ref()).map_err(|e| format!("{}: {e}", path.as_ref().display()))?;
    parse_tim(&raw)
}

/// Write complex samples to a `.tim` file on disk.
pub fn write_tim(path: impl AsRef<Path>, x: &[Complex32]) -> Result<(), String> {
    fs::write(path.as_ref(), encode_tim(x))
        .map_err(|e| format!("{}: {e}", path.as_ref().display()))
}

/// Decode raw interleaved little-endian `.cf32` bytes into `Vec<Complex32>`.
pub fn parse_cf32(raw: &[u8]) -> Result<Vec<Complex32>, String> {
    if raw.len() % 8 != 0 {
        return Err(format!(
            "{} bytes is not a whole number of complex float32 samples",
            raw.len()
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

/// Encode complex samples into raw interleaved little-endian `.cf32` bytes.
pub fn encode_cf32(x: &[Complex32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 * x.len());
    for c in x {
        out.extend_from_slice(&c.re.to_le_bytes());
        out.extend_from_slice(&c.im.to_le_bytes());
    }
    out
}
