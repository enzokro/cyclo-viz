"""Time-domain view: cyclic moments and the time-varying moments they synthesise.

For a cyclostationary signal the moments themselves depend on time. Their Fourier series
coefficients are the cyclic moments:

    first order   m_x(t)   = E{x(t)}                  = Σ_α M_x^α · e^{i2παt}
    second order  R_x(t,τ) = E{x(t+τ/2)·x*(t−τ/2)}    = Σ_α R_x^α(τ) · e^{i2παt}

R_x^α(τ) is the cyclic autocorrelation (CAF); its Fourier transform over τ is the SCF S_x^α(f)
(the cyclic Wiener relation). In the fraction-of-time view the expectation E{·} is the
'sine-wave extraction' operator — keep only the finite-strength additive sine waves of the lag
product — and that is exactly what these estimators compute.
"""
import math
from typing import NamedTuple

import numpy as np
import torch

from ._util import as_signal, cis_cycles
from .registry import estimator


def exp_matrix(alphas, N, n0=0, device=None):
    "e^{−i2πα(n0+n)} for each α (rows), n = 0 … N − 1: exact in float64, complex64 on `device`."
    n = torch.arange(N, dtype=torch.float64) + n0
    a = torch.as_tensor(alphas, dtype=torch.float64)
    return cis_cycles(-a[:, None] * n[None, :]).to(torch.complex64).to(device)


_exp_matrix = exp_matrix


@estimator("cyclic_mean", "moments", legacy=("n0",), conj=False)
def cyclic_mean(x: torch.Tensor, alphas, *, n0: int = 0) -> torch.Tensor:
    "First-order cyclic moments M^α = ⟨x(t)·e^{−i2παt}⟩."
    return exp_matrix(alphas, len(x), n0, x.device) @ x / len(x)


@estimator("cyclic_autocorrelation", "moments", legacy=("conj", "n0", "block"))
def caf(x: torch.Tensor, alphas, taus, *, conj: bool = False, n0: int = 0, block: int = 64) -> torch.Tensor:
    """Cyclic autocorrelation R^α(τ) (symmetric convention) for each α in `alphas` and integer
    lag in `taus`: ⟨x(t+τ/2)·x^(*)(t−τ/2)·e^{−i2παt}⟩. Returns (len(alphas), len(taus)) complex."""
    N = len(x)
    alphas = torch.as_tensor(alphas, dtype=torch.float64)
    taus = torch.as_tensor(taus, dtype=torch.long)
    if taus.numel() == 0 or alphas.numel() == 0:
        return torch.empty(len(alphas), len(taus), dtype=torch.complex64, device=x.device)
    tmax = int(taus.abs().max())
    if tmax >= N:
        raise ValueError(f"max lag |τ| = {tmax} must be strictly less than record length {N}")
    E = exp_matrix(alphas, N, n0, x.device).T                  # (N, A); time index = 2nd factor
    y = x if conj else x.conj()
    xpad = torch.cat([x.new_zeros(tmax), x, x.new_zeros(tmax)])
    lagged = xpad.unfold(0, N, 1)                                 # row j: x[n + j − tmax], zero outside
    out = []
    for b in range(0, len(taus), block):
        tb = taus[b:b + block]
        Z = lagged[(tb + tmax).to(x.device)] * y[None, :]          # (B, N) lag products x(n+τ)·y(n)
        counts = (N - tb.abs()).to(torch.float32).to(x.device)
        out.append((Z @ E) / counts[:, None])                       # (B, A)
    Ra = torch.cat(out, 0).T                                       # asymmetric: ⟨x(t+τ)x*(t)e^{−i2παt}⟩
    sym = cis_cycles(-alphas[:, None] * taus.to(torch.float64)[None, :] / 2)
    return Ra * sym.to(torch.complex64).to(x.device)


class CAFStream:
    """Streaming cyclic autocorrelation accumulator R^α(τ) (symmetric convention, non-conjugate or
    conjugate): ingests chunks of samples in order with exact lag continuity and zero-padding-free
    interior sums."""

    def __init__(self, alphas, taus, *, conj: bool = False):
        self.alphas = torch.as_tensor(alphas, dtype=torch.float64).flatten()
        self.taus = torch.as_tensor(taus, dtype=torch.long).flatten()
        self.conj = bool(conj)
        self.tmax = int(self.taus.abs().max()) if len(self.taus) else 0
        self._sym = cis_cycles(-self.alphas[:, None] * self.taus.to(torch.float64)[None, :] / 2).to(torch.complex64)
        self._hist: torch.Tensor | None = None
        self._hist_n0: int = 0
        self._sum: torch.Tensor | None = None
        self.count: int = 0

    def push(self, x_new, n0: int) -> tuple[torch.Tensor, int] | None:
        "Ingest samples starting at `n0`; returns (current R^α(τ), settled sample count) or None."
        if len(self.alphas) == 0 or len(self.taus) == 0:
            return None
        x_new = as_signal(x_new)
        if self._hist is None:
            seg, seg_n0 = x_new, int(n0)
        else:
            seg, seg_n0 = torch.cat([self._hist.to(x_new.device), x_new]), self._hist_n0
        lo, hi = self.tmax, len(seg) - self.tmax
        if hi <= lo:
            self._hist, self._hist_n0 = seg, seg_n0
            return None
        n = hi - lo
        E = exp_matrix(self.alphas, n, seg_n0 + lo, seg.device)
        y = seg[lo:hi] if self.conj else seg[lo:hi].conj()
        Z = torch.stack([seg[lo + int(t): hi + int(t)] * y for t in self.taus.tolist()], 1)
        inc = (E @ Z) * self._sym.to(seg.device)
        self._sum = inc if self._sum is None else self._sum.to(seg.device) + inc
        self.count += n
        self._hist = seg[hi - self.tmax:] if self.tmax else None
        self._hist_n0 = seg_n0 + hi - self.tmax
        return self._sum / self.count, self.count


def tv_autocorr(coef: torch.Tensor, alphas, taus, t: torch.Tensor) -> torch.Tensor:
    "R(t, τ) = Σ_α R^α(τ)·e^{i2παt}: synthesise the time-varying autocorrelation. (len(t), len(taus))."
    a = torch.as_tensor(alphas, dtype=torch.float64)
    E = cis_cycles(torch.as_tensor(t, dtype=torch.float64)[:, None] * a[None, :]).to(coef.dtype).to(coef.device)
    return E @ coef


class Line(NamedTuple):
    "An additive sine wave: its frequency, complex amplitude, and periodogram-to-floor ratio λ."
    freq: float
    amp: complex
    stat: float


def find_lines(x: torch.Tensor, pfa: float = 1e-4, pad: int = 2, smooth: int = 257,
               max_lines: int | None = 32, *, n0: int = 0):
    """First-order cycle frequencies: additive sine waves standing out of the local noise floor.
    Periodogram (zero-padded, Blackman) vs. a running-median floor; under 'no sine wave' the ratio
    λ is Exp(1)-distributed, so the threshold is ln(n_bins/pfa). Returns [Line], strongest first,
    each with its λ: e^{−λ} is the chance that one bin of noise alone reaches it. `max_lines=None`
    keeps every line over the threshold (a count cap cuts a comb asymmetrically)."""
    x = as_signal(x)
    N = len(x)
    w = torch.blackman_window(N, periodic=True, device=x.device)
    X = torch.fft.fftshift(torch.fft.fft(x * w, n=pad * N))
    P = X.abs() ** 2 / (w ** 2).sum()
    Pc = P.cpu()
    smooth = min(smooth, len(Pc) if len(Pc) % 2 else max(1, len(Pc) - 1))
    k = smooth // 2
    padded = torch.cat([Pc[-k:], Pc, Pc[:k]]) if k > 0 else Pc
    floor = padded.unfold(0, smooth, 1).median(-1).values / math.log(2)   # median of Exp(1) = ln 2
    floor = floor.clamp(min=1e-30)
    thresh = floor * torch.log(torch.tensor(len(P) / pfa))
    left, right = Pc.roll(1), Pc.roll(-1)                              # circular: a line at ±½ is a line
    loc = (Pc > left) & (Pc >= right) & (Pc > thresh)
    idx = torch.nonzero(loc).flatten()
    idx = idx[torch.argsort(Pc[idx], descending=True)][:max_lines]
    if not len(idx):
        return []
    a, b, c = left[idx].sqrt(), Pc[idx].sqrt(), right[idx].sqrt()
    den = (a - 2 * b + c).double()
    d = torch.where(den != 0, 0.5 * (a - c).double() / torch.where(den != 0, den, 1.0), 0.0)
    freq = ((idx.double() + d) / len(P)) % 1 - 0.5                     # bin 0 of the shifted axis is −½
    xc = x if x.is_complex() else x.to(torch.complex64)
    t = torch.arange(N, dtype=torch.float64) + n0
    amp = torch.cat([(cis_cycles(-fr[:, None] * t[None, :]).to(xc.dtype).to(x.device) @ xc).cpu() / N
                     for fr in freq.split(32)])                         # exact phases, 32 lines at a time
    stat = Pc[idx] / floor[idx]
    return [Line(float(f), complex(A), float(l)) for f, A, l in zip(freq, amp, stat)]


GOLD = (math.sqrt(5) - 1) / 2


def ml_frequency(z: torch.Tensor, f0: float, half_width: float, tol: float = 1e-4):
    """argmax_f Σ_rows |Σ_t z[row, t]·e^{−i2πft}|² on [f0 − w, f0 + w]: a grid at a quarter of
    the 1/N main-lobe width, then golden-section inside the best cell. Rows (several lag
    products) add incoherently; their common frequency is the one being estimated."""
    Z = np.atleast_2d(z.detach().cpu().numpy().astype(np.complex128))
    N = Z.shape[-1]
    t = np.arange(N, dtype=np.float64)

    def power(fr):
        e = np.exp(-2j * np.pi * np.mod(fr * t, 1.0))
        return float((np.abs(Z @ e) ** 2).sum())
    step = 0.25 / N
    grid = f0 + step * np.arange(-math.ceil(half_width / step), math.ceil(half_width / step) + 1)
    best = grid[int(np.argmax([power(g) for g in grid]))]
    a, b = best - step, best + step
    c, d = b - GOLD * (b - a), a + GOLD * (b - a)
    pc, pd = power(c), power(d)
    while b - a > tol / N:
        if pc > pd:
            b, d, pd = d, c, pc
            c = b - GOLD * (b - a)
            pc = power(c)
        else:
            a, c, pc = c, d, pd
            d = a + GOLD * (b - a)
            pd = power(d)
    return float(a + b) / 2
