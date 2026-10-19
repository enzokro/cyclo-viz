"""Recorded signals in and out, so the toolbox can analyse the signals the literature publishes
(Spooner's gallery, the CSPB.ML datasets) and the ones a receiver captures, not only its own.

  .tim           the CSP Blog's format: int32 type (1 real, 2 complex) · int32 count N · N float32
                 (real) or N interleaved re, im pairs, little-endian, as the published files are
  .npy           a 1-D NumPy array, real or complex (never unpickled)
  .cf32, .cfile  raw interleaved little-endian float32 re, im: GNU Radio's file sink, and most SDRs
"""
import io as _io
from pathlib import Path

import numpy as np
import torch

RAW = (".cf32", ".cfile", ".fc32")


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


def write_tim(path, x) -> None:
    "Write a 1-D real or complex signal as a .tim file (float32, little-endian)."
    x = torch.as_tensor(x).detach().cpu().flatten()
    if x.is_complex():
        body = torch.stack([x.real, x.imag], 1).flatten().to(torch.float32).numpy()
        kind = 2
    else:
        body, kind = x.to(torch.float32).numpy(), 1
    Path(path).write_bytes(np.array([kind, x.numel()], dtype="<i4").tobytes() + body.astype("<f4").tobytes())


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
