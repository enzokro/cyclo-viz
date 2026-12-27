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


def as_signal(x) -> torch.Tensor:
    """x as the convention above has it: a 1-D complex64 tensor (a real one, or complex128 — what
    `read_tim` and NumPy hand over — is converted; the device is kept)."""
    x = torch.as_tensor(x)
    if x.ndim != 1:
        raise ValueError(f"a signal is one-dimensional: got shape {tuple(x.shape)}")
    return x if x.dtype == torch.complex64 else x.to(torch.complex64)


def f64(t) -> torch.Tensor:
    "t as a float64 tensor (exact time and frequency arithmetic)."
    return torch.as_tensor(t, dtype=torch.float64)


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
    if name in ("rect", "boxcar", "none"):
        w = torch.ones(n, dtype=torch.float64)
    elif name == "hann":
        w = torch.hann_window(n, periodic=True, dtype=torch.float64)
    elif name == "hamming":
        w = torch.hamming_window(n, periodic=True, dtype=torch.float64)
    elif name == "blackman":
        w = torch.blackman_window(n, periodic=True, dtype=torch.float64)
    elif name.startswith("kaiser"):
        beta = float(name[6:] or 8.0)
        w = torch.kaiser_window(n, periodic=True, beta=beta, dtype=torch.float64)
    else:
        raise ValueError(f"unknown window {name!r}")
    return w.to(torch.float32).to(device)


def cumsum(z: torch.Tensor, dim: int) -> torch.Tensor:
    "torch.cumsum that also runs on MPS for complex z (summing real and imaginary parts apart)."
    if z.is_complex():
        return torch.complex(torch.cumsum(z.real, dim), torch.cumsum(z.imag, dim))
    return torch.cumsum(z, dim)


def centered_freqs(n: int) -> torch.Tensor:
    "Bin frequencies of an fftshift-ed n-point DFT: (k − n//2)/n."
    return (torch.arange(n, dtype=torch.float64) - n // 2) / n


def db(x, floor=1e-12):
    "10·log10 of a power-like quantity."
    return 10 * torch.log10(torch.clamp(x, min=floor))


def db2amp(p_db: float) -> float:
    return float(10.0 ** (p_db / 20))


def db2pow(p_db: float) -> float:
    return float(10.0 ** (p_db / 10))


def bessel_j(M: int, z) -> torch.Tensor:
    """J_0(z) … J_M(z) for real z of any shape, float64 → (M+1, *z.shape).

    Miller's backward recurrence J_{k−1} = (2k/z)·J_k − J_{k+1}, started far above both M and |z|
    and normalised by J_0 + 2·Σ_k J_{2k} = 1: stable for every order and argument, accurate to
    ~1e-16 (torch.special only offers J_0 and J_1, and those to ~4e-7 in float64)."""
    z = torch.as_tensor(z, dtype=torch.float64)
    a = z.abs()
    top = max(M, math.ceil(float(a.max())) if a.numel() else 0)
    K = 2 * ((top + 24 + int(math.sqrt(48 * (top + 1)))) // 2)
    safe = torch.where(a > 0, a, torch.ones_like(a))
    tiny, one = a.new_tensor(1e-100), a.new_tensor(1.0)          # float64 (a bare 1e-100 is float32: 0)
    out = torch.zeros((M + 1,) + a.shape, dtype=torch.float64)
    nxt, cur, norm = torch.zeros_like(a), torch.full_like(a, 1e-200), torch.zeros_like(a)
    for k in range(K, 0, -1):
        if k <= M:
            out[k] = cur
        if k % 2 == 0:
            norm = norm + 2 * cur
        nxt, cur = cur, (2 * k / safe) * cur - nxt
        big = cur.abs() > 1e100
        if bool(big.any()):
            s = torch.where(big, tiny, one)
            cur, nxt, norm, out = cur * s, nxt * s, norm * s, out * s
    out[0] = cur
    out = out / (norm + cur)
    order = torch.arange(M + 1, dtype=torch.float64).reshape((-1,) + (1,) * a.dim())
    out = torch.where(a > 0, out, (order == 0).to(torch.float64))
    return out * torch.where(z < 0, -one, one) ** order          # J_m(−z) = (−1)^m·J_m(z)
