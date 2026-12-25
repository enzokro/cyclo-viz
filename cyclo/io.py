"""Recorded signals in and out, so the toolbox can analyse the signals the literature publishes
(Spooner's gallery, the CSPB.ML datasets) and the ones a receiver captures, not only its own.

  .tim           the CSP Blog's format: int32 type (1 real, 2 complex) · int32 count N · N float32
                 (real) or N interleaved re, im pairs, little-endian, as the published files are
  .npy           a 1-D NumPy array, real or complex (never unpickled)
  .cf32, .cfile  raw interleaved little-endian float32 re, im: GNU Radio's file sink, and most SDRs
"""
import hashlib
import io as _io
import json
import pprint
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

RAW = (".cf32", ".cfile", ".fc32")
EXPORT_FORMATS = ("tim", "npy", "cf32", "bundle")


def parse_tim(raw: bytes, name: str = ".tim") -> torch.Tensor:
    "A .tim file's bytes as a 1-D tensor: complex64 if it holds complex samples, else float32."
    if len(raw) < 8:
        raise ValueError(f"{name}: {len(raw)} bytes, too short for a .tim header")
    kind, n = (int(v) for v in np.frombuffer(raw, dtype="<i4", count=2))
    if kind not in (1, 2):
        raise ValueError(f"{name}: type flag {kind}, expected 1 (real) or 2 (complex)")
    if len(raw) != 8 + 4 * kind * n:
        raise ValueError(f"{name}: {len(raw)} bytes for {n} {'complex' if kind == 2 else 'real'} samples, "
                         f"expected {8 + 4 * kind * n}")
    out = torch.from_numpy(np.frombuffer(raw, dtype="<f4", offset=8).copy())
    return torch.complex(out[0::2], out[1::2]) if kind == 2 else out


def read_tim(path) -> torch.Tensor:
    "A .tim file as a 1-D tensor: complex64 if it holds complex samples, else float32."
    return parse_tim(Path(path).read_bytes(), str(path))


def encode_tim(x) -> bytes:
    "Serialise a 1-D real or complex signal as .tim bytes (float32, little-endian)."
    x = torch.as_tensor(x).detach().cpu().flatten()
    if x.is_complex():
        body = torch.stack([x.real, x.imag], 1).flatten().to(torch.float32).numpy()
        kind = 2
    else:
        body, kind = x.to(torch.float32).numpy(), 1
    return np.array([kind, x.numel()], dtype="<i4").tobytes() + body.astype("<f4").tobytes()


def write_tim(path, x) -> None:
    "Write a 1-D real or complex signal as a .tim file (float32, little-endian)."
    Path(path).write_bytes(encode_tim(x))


def encode_signal(x, fmt: str = "tim") -> tuple[bytes, str, str]:
    """Encode a 1-D signal into `(bytes, extension, media_type)` for `tim`, `npy`, or `cf32`."""
    fmt = fmt.lower().lstrip(".")
    x = torch.as_tensor(x).detach().cpu().flatten()
    if fmt == "tim":
        return encode_tim(x), ".tim", "application/octet-stream"
    if fmt == "npy":
        buf = _io.BytesIO()
        arr = x.to(torch.complex64 if x.is_complex() else torch.float32).numpy()
        np.save(buf, arr, allow_pickle=False)
        return buf.getvalue(), ".npy", "application/octet-stream"
    if fmt in ("cf32", "cfile", "fc32"):
        xc = x.to(torch.complex64)
        body = torch.stack([xc.real, xc.imag], 1).flatten().to(torch.float32).numpy().astype("<f4").tobytes()
        return body, ".cf32", "application/octet-stream"
    raise ValueError(f"unknown export format {fmt!r}; expected tim, npy, or cf32")


def encode_sigmf_bundle(x, stem: str = "signal", *, spec: dict | None = None,
                        analysis: dict | None = None, description: str = "") -> bytes:
    """Package a 1-D signal as a self-contained SigMF v1.2 `.zip` bundle:
      <stem>.sigmf-data  raw little-endian complex float32 (cf32_le)
      <stem>.sigmf-meta  SigMF JSON sidecar with SHA-512 integrity hash & cyclo provenance
      scene.json         canonical declarative spec + spec SHA-256 (when provided)
      reproduce.py       standalone script to regenerate and verify the signal with `cyclo`
      CITATION.txt       human-readable provenance, checksum verification, and references
    """
    safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in stem).strip("_") or "signal"
    data_bytes, _, _ = encode_signal(x, "cf32")
    n_samples = len(data_bytes) // 8
    sha512 = hashlib.sha512(data_bytes).hexdigest()
    spec_canon = json.dumps(spec, sort_keys=True, separators=(",", ":")) if spec is not None else None
    spec_sha256 = hashlib.sha256(spec_canon.encode("utf-8")).hexdigest() if spec_canon else None
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    provenance = {
        "generator": "CycloViz / cyclo",
        "version": "0.1.0",
        "license": "MIT",
        "rng": "counter-based deterministic PRNG f(seed, key, absolute sample index n0=0)",
        "sample_convention": "normalized discrete-time complex baseband (fs = 1, f in [-0.5, 0.5), alpha in [-1, 1))",
        "samples": n_samples,
        **({"spec_sha256": spec_sha256} if spec_sha256 else {}),
        "references": [
            "W. A. Gardner, Statistical Spectral Analysis: A Nonprobabilistic Theory (1988)",
            "R. S. Roberts, W. A. Brown, H. H. Loomis, IEEE SP Magazine (1991) — FAM",
            "J. Antoni, G. Xin, N. Hamzaoui, MSSP (2017) — Fast Spectral Correlation",
            "W. A. Gardner & C. M. Spooner, IEEE Trans. SP (1994) — Cyclic Cumulants",
            "SigMF Specification v1.2.0 (https://sigmf.org/)",
        ],
    }
    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": 1.0,
            "core:version": "1.2.0",
            "core:extensions": [{"name": "cyclo", "version": "0.1.0", "optional": True}],
            "core:num_channels": 1,
            "core:sha512": sha512,
            "core:license": "MIT",
            "core:recorder": "CycloViz",
            "core:description": description or f"Exported from CycloViz ({n_samples} complex64 samples, fs=1 normalized)",
            "cyclo:provenance": provenance,
            **({"cyclo:spec": spec} if spec else {}),
            **({"cyclo:analysis": analysis} if analysis else {}),
        },
        "captures": [{"core:sample_start": 0, "core:datetime": now_iso}],
        "annotations": [],
    }
    citation = (
        f"CycloViz Signal Package — {safe}\n"
        f"Generated:   {now_iso}\n"
        f"Format:      SigMF v1.2.0 (cf32_le, 1 channel, {n_samples} complex64 samples, fs = 1 normalized)\n"
        f"Data SHA512: {sha512}\n"
        + (f"Spec SHA256: {spec_sha256}\n" if spec_sha256 else "")
        + "\nVerify integrity:\n"
        f"  shasum -a 512 {safe}.sigmf-data\n\n"
        "Provenance & Attribution:\n"
        "  Synthesised deterministically from absolute sample index n0 = 0 using cyclo's\n"
        "  counter-based PRNG and closed-form cyclostationary signal models (MIT License).\n"
        "  See https://cycloviz.app/#data and https://cycloviz.app/#errata for conventions.\n"
    )
    buf = _io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{safe}.sigmf-data", data_bytes)
        zf.writestr(f"{safe}.sigmf-meta", json.dumps(meta, indent=2) + "\n")
        zf.writestr("CITATION.txt", citation)
        if spec is not None:
            zf.writestr("scene.json", json.dumps({"spec": spec, "analysis": analysis or {}, "spec_sha256": spec_sha256}, indent=2) + "\n")
            repro = (
                "import hashlib\n"
                "import cyclo\n\n"
                f"EXPECTED_SHA512 = {sha512!r}\n"
                f"spec = {pprint.pformat(spec, indent=2, sort_dicts=False)}\n\n"
                "proc = cyclo.build(spec)\n"
                f"x = proc.render({n_samples}, 0, 'cpu')\n"
                "raw, _, _ = cyclo.io.encode_signal(x, 'cf32')\n"
                "digest = hashlib.sha512(raw).hexdigest()\n"
                "print('SHA-512 match:', digest == EXPECTED_SHA512)\n\n"
                "dets, *_ = cyclo.search(x, 64)\n"
                "for d in dets:\n"
                "    print(f'alpha={d.alpha:.5f}  |C|={d.strength:.3f}  score={d.score:.1f}')\n"
            )
            zf.writestr("reproduce.py", repro)
    return buf.getvalue()


def parse_signal(raw: bytes, name: str) -> torch.Tensor:
    """A recording's bytes as a 1-D tensor (complex64, or float32 if real), by the extension of
    `name`: .tim, .npy, or raw complex float32 (.cf32, .cfile, .fc32). Refuses anything else, or a
    file that is not what its name says, in words."""
    ext = Path(name).suffix.lower()
    if ext == ".tim":
        return parse_tim(raw, name)
    if ext == ".npy":
        try:
            a = np.load(_io.BytesIO(raw), allow_pickle=False)
        except ValueError as e:
            raise ValueError(f"{name}: not a plain .npy array ({e})") from None
        if a.ndim != 1 or not (np.issubdtype(a.dtype, np.floating) or np.issubdtype(a.dtype, np.complexfloating)):
            raise ValueError(f"{name}: a {a.ndim}-D {a.dtype} array; expected 1-D real or complex")
        return torch.from_numpy(a.astype(np.complex64 if np.iscomplexobj(a) else np.float32))
    if ext in RAW:
        if len(raw) % 8:
            raise ValueError(f"{name}: {len(raw)} bytes is not a whole number of complex float32 samples")
        out = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
        return torch.complex(out[0::2], out[1::2])
    raise ValueError(f"{name}: unknown format {ext or '(no extension)'}; expected .tim, .npy, {', '.join(RAW)}")
