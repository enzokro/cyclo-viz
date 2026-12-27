"""Compute backend dispatch for `cyclo_viz`: Rust (`_native`) on CPU with PyTorch (`cyclo_learn`) fallback.

Controlled by `CYCLO_BACKEND`:
- `auto` (default): use the compiled Rust `_native` extension on CPU when present, and PyTorch on MPS/CUDA.
- `rust`: require the compiled Rust `_native` extension.
- `torch`: force the pure-Python/PyTorch `cyclo_learn` backend.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

import cyclo_learn
from cyclo_learn import caf as cl_caf
from cyclo_learn import detect as cl_detect
from cyclo_learn.detect import Detection
from cyclo_learn.registry import ESTIMATORS
from cyclo_learn import scf as cl_scf
from cyclo_learn import spectral as cl_spectral

try:
    from . import _native as _NATIVE  # type: ignore[attr-defined]
except ImportError:
    _NATIVE = None


def has_native() -> bool:
    """Return True when the compiled Rust PyO3 extension (`cyclo_viz._native`) is importable."""
    return _NATIVE is not None


def active_backend(device: torch.device | str | None = None) -> str:
    """Return `'rust'` or `'torch'` for the requested device and `CYCLO_BACKEND` setting."""
    mode = os.environ.get("CYCLO_BACKEND", "auto").strip().lower()
    if mode == "torch":
        return "torch"
    if mode == "rust":
        if _NATIVE is None:
            raise RuntimeError("CYCLO_BACKEND=rust requested, but cyclo_viz._native is not built")
        return "rust"
    dev = cyclo_learn.get_device(device)
    if dev.type == "cpu" and _NATIVE is not None:
        return "rust"
    return "torch"


def backend_info(device: torch.device | str | None = None) -> dict[str, Any]:
    """Summary of active compute backend and native extension availability."""
    dev = cyclo_learn.get_device(device)
    return {
        "backend": active_backend(dev),
        "device": str(dev),
        "rust_available": _NATIVE is not None,
        "rust_version": getattr(_NATIVE, "__version__", None),
    }


def _c64_bytes(x: torch.Tensor) -> bytes:
    xc = x.detach().cpu().to(torch.complex64).contiguous()
    return torch.view_as_real(xc).numpy().astype("<f4", copy=False).tobytes()


def _f32(raw: bytes, *shape: int) -> torch.Tensor:
    arr = np.frombuffer(raw, dtype="<f4").copy()
    return torch.from_numpy(arr.reshape(shape) if shape else arr)


def _f64(raw: bytes, *shape: int) -> torch.Tensor:
    arr = np.frombuffer(raw, dtype="<f8").copy()
    return torch.from_numpy(arr.reshape(shape) if shape else arr)


def _c64(raw: bytes, *shape: int) -> torch.Tensor:
    arr = np.frombuffer(raw, dtype="<c8").copy()
    return torch.from_numpy(arr.reshape(shape) if shape else arr)


def _use_rust(x: torch.Tensor, device: torch.device | str | None = None) -> bool:
    return active_backend(x.device if device is None else device) == "rust"


def psd(x: torch.Tensor, nchan: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    if _use_rust(x):
        out = _NATIVE.psd(_c64_bytes(x), int(nchan))
        return _f64(out["f"]), _f32(out["S"])
    return cl_spectral.psd(x, nchan)


def spectrogram(x: torch.Tensor, nfft: int = 256, rows: int = 256) -> tuple[torch.Tensor, torch.Tensor, int]:
    if _use_rust(x):
        out = _NATIVE.spectrogram(_c64_bytes(x), int(nfft), int(rows))
        return _f64(out["f"]), _f32(out["P"], int(out["rows"]), int(out["cols"])), int(out["row_len"])
    return cl_spectral.spectrogram(x, nfft, rows)


def plane_image(
    estimator: str,
    x: torch.Tensor,
    nchan: int,
    *,
    conj: bool = False,
    rows: int = 256,
    cols: int | None = None,
    alpha_range: tuple[float, float] = (0.0, 1.0),
    profile_bins: int = 2048,
    n0: int = 0,
    pad: int = 2,
    pfa: float = 1e-3,
    _stft: torch.Tensor | None = None,
) -> tuple[dict[str, Any], float]:
    """Compute a bifrequency plane (`'fam'` or `'fast-sc'`) and its calibrated H₀ coherence guide."""
    cols_eff = nchan if cols is None else int(cols)
    if _use_rust(x) and estimator in ("fam", "fast-sc"):
        fn = _NATIVE.fast_sc_image if estimator == "fast-sc" else _NATIVE.fam_image
        out = fn(
            _c64_bytes(x),
            int(nchan),
            bool(conj),
            int(rows),
            cols_eff,
            float(alpha_range[0]),
            float(alpha_range[1]),
            int(profile_bins),
            int(n0),
            int(pad),
            float(pfa),
        )
        r, c = int(out["rows"]), int(out["cols"])
        img: dict[str, Any] = {
            "S": _f32(out["S"], r, c),
            "C": _f32(out["C"], r, c),
            "alpha": _f64(out["alpha"]),
            "f": _f64(out["f"]),
            "profile": _f32(out["profile"]),
            "profile_alpha": _f64(out["profile_alpha"]),
            "df": float(out["df"]),
            "dalpha": float(out["dalpha"]),
            "dt": float(out["dt"]),
            "K": float(out["K"]),
            "null": dict(out["null"]),
        }
        return img, float(out["guide"])

    est = ESTIMATORS["fast-sc" if estimator == "fast-sc" else "fam"]
    assert est.image is not None and est.guide is not None
    kw: dict[str, Any] = dict(
        conj=conj,
        rows=rows,
        cols=cols_eff,
        alpha_range=alpha_range,
        profile_bins=profile_bins,
        n0=n0,
        pad=pad,
    )
    if _stft is not None and estimator != "fast-sc":
        kw["_stft"] = _stft
    img = est.image(x, nchan, **kw)
    return img, float(est.guide(img, pfa))


def scf_slice(
    x: torch.Tensor,
    alpha: float,
    nchan: int = 256,
    *,
    conj: bool = False,
    n0: int = 0,
    err: bool = True,
) -> tuple[torch.Tensor, ...]:
    if _use_rust(x):
        out = _NATIVE.scf_slice(_c64_bytes(x), float(alpha), int(nchan), bool(conj), int(n0), bool(err))
        f, s, c = _f64(out["f"]), _c64(out["S"]), _c64(out["C"])
        if err:
            return f, s, c, _f32(out["E"])
        return f, s, c
    return cl_scf.scf_slice(x, alpha, nchan, conj=conj, n0=n0, err=err)


def search(
    x: torch.Tensor,
    nchan: int = 64,
    *,
    conj: bool = False,
    pfa: float = 1e-3,
    pad: int = 2,
    _stft: Any = None,
    _psd_cache: dict[str, Any] | None = None,
) -> tuple[list[Detection], torch.Tensor, torch.Tensor, float]:
    if _use_rust(x):
        out = _NATIVE.search(_c64_bytes(x), int(nchan), bool(conj), float(pfa), int(pad))
        dets = [
            Detection(alpha=float(a), conj=bool(cj), strength=float(st), score=float(sc), f=float(fv))
            for a, cj, st, sc, fv in out["detections"]
        ]
        return dets, _f64(out["alpha"]), _f32(out["profile"]), float(out["threshold"])
    return cl_detect.search(x, nchan, conj=conj, pfa=pfa, pad=pad, _stft=_stft, _psd_cache=_psd_cache)


def cyclic_autocorrelation(
    x: torch.Tensor,
    alphas: list[float],
    taus: torch.Tensor,
    *,
    conj: bool = False,
    n0: int = 0,
) -> torch.Tensor:
    if _use_rust(x):
        tau_list = [int(t) for t in taus.tolist()]
        raw = _NATIVE.caf(_c64_bytes(x), [float(a) for a in alphas], tau_list, bool(conj), int(n0))
        return _c64(raw, len(alphas), len(tau_list))
    return cl_caf.caf(x, alphas, taus, conj=conj, n0=n0)


def subband_probe(
    x: torch.Tensor,
    f1: float,
    f2: float,
    *,
    nchan: int = 128,
    hop: int | None = None,
    conj: bool = False,
    n0: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _use_rust(x):
        out = _NATIVE.subband_probe(_c64_bytes(x), float(f1), float(f2), int(nchan), hop, bool(conj), int(n0))
        return _c64(out["z"]), _c64(out["mean"])
    return cl_scf.subband_probe(x, f1, f2, nchan=nchan, hop=hop, conj=conj, n0=n0)
