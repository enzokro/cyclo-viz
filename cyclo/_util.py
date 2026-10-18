"""Shared helpers: devices, windows, exact complex exponentials.

Conventions used everywhere in `cyclo`:
  * time is measured in samples, frequency in cycles/sample (fs = 1);
  * signals are complex tensors (a real signal is a complex one with zero imaginary part);
  * phases of e^{i2πft} are computed as 2π·frac(f·t) in float64 so that they stay exact even
    when t is enormous (a live stream may be billions of samples in).
"""
import math

import torch

TAU = 2 * math.pi


def get_device(device=None) -> torch.device:
    "Resolve `None`/'auto' to the best available accelerator."
    if device not in (None, "auto"):
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cis(phase: torch.Tensor) -> torch.Tensor:
    "e^{i·phase}"
    return torch.polar(torch.ones_like(phase), phase)


def cis_cycles(cycles: torch.Tensor) -> torch.Tensor:
    "e^{i2π·cycles}, reducing `cycles` mod 1 first (float64 in, complex128 out)."
    return cis(TAU * torch.frac(cycles))


def ramp(freq: float, n: int, n0: int = 0, device=None) -> torch.Tensor:
    "e^{i2π·freq·k} for k = n0 … n0+n−1, exact in float64, returned as complex64 on `device`."
    k = torch.arange(n, dtype=torch.float64) + n0
    return cis_cycles(freq * k).to(torch.complex64).to(device)


def window(name: str, n: int, device=None) -> torch.Tensor:
    "Periodic analysis window (symmetric about n/2), float32."
    name = name.lower()
    kw = dict(periodic=True, dtype=torch.float64)
    if name in ("rect", "boxcar", "none"):
        w = torch.ones(n, dtype=torch.float64)
    elif name == "hann":
        w = torch.hann_window(n, **kw)
    elif name == "hamming":
        w = torch.hamming_window(n, **kw)
    elif name == "blackman":
        w = torch.blackman_window(n, **kw)
    elif name.startswith("kaiser"):
        beta = float(name[6:] or 8.0)
        w = torch.kaiser_window(n, beta=beta, **kw)
    else:
        raise ValueError(f"unknown window {name!r}")
    return w.to(torch.float32).to(device)


def centered_freqs(n: int) -> torch.Tensor:
    "Bin frequencies of an fftshift-ed n-point DFT: (k − n//2)/n."
    return (torch.arange(n, dtype=torch.float64) - n // 2) / n


def db(x, floor=1e-12):
    "10·log10 of a power-like quantity."
    return 10 * torch.log10(torch.clamp(x, min=floor))


def db2amp(p_db: float) -> float:
    return 10 ** (p_db / 20)


def db2pow(p_db: float) -> float:
    return 10 ** (p_db / 10)
