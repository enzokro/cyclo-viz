"""Recorded signals in and out: the CSP Blog's binary .tim format, so the toolbox can analyse the
signals the literature publishes (Spooner's gallery, the CSPB.ML datasets), not only its own.

    int32 type (1 real, 2 complex) · int32 count N · N float32 (real) or N interleaved re, im pairs

little-endian, as the published files are.
"""
from pathlib import Path

import numpy as np
import torch


def read_tim(path) -> torch.Tensor:
    "A .tim file as a 1-D tensor: complex64 if it holds complex samples, else float32."
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: {len(raw)} bytes, too short for a .tim header")
    kind, n = (int(v) for v in np.frombuffer(raw, dtype="<i4", count=2))
    if kind not in (1, 2):
        raise ValueError(f"{path}: type flag {kind}, expected 1 (real) or 2 (complex)")
    if len(raw) != 8 + 4 * kind * n:
        raise ValueError(f"{path}: {len(raw)} bytes for {n} {'complex' if kind == 2 else 'real'} samples, "
                         f"expected {8 + 4 * kind * n}")
    data = np.frombuffer(raw, dtype="<f4", offset=8).copy()
    out = torch.from_numpy(data)
    return torch.complex(out[0::2], out[1::2]) if kind == 2 else out


def write_tim(path, x) -> None:
    "Write a 1-D real or complex signal as a .tim file (float32, little-endian)."
    x = torch.as_tensor(x).detach().cpu().flatten()
    if x.is_complex():
        body = torch.stack([x.real, x.imag], 1).flatten().to(torch.float32).numpy()
        kind = 2
    else:
        body, kind = x.to(torch.float32).numpy(), 1
    Path(path).write_bytes(np.array([kind, x.numel()], dtype="<i4").tobytes() + body.astype("<f4").tobytes())
