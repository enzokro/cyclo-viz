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
from typing import NamedTuple

import torch

from ._util import cis_cycles, ramp


def _exp_matrix(alphas, N, n0, device):
    "e^{−i2πα(n0+n)} for each α (rows), exact in float64, complex64 on device."
    n = torch.arange(N, dtype=torch.float64) + n0
    a = torch.as_tensor(alphas, dtype=torch.float64)
    return cis_cycles(-a[:, None] * n[None, :]).to(torch.complex64).to(device)


def cyclic_mean(x: torch.Tensor, alphas, n0: int = 0) -> torch.Tensor:
    "First-order cyclic moments M^α = ⟨x(t)·e^{−i2παt}⟩."
    return _exp_matrix(alphas, len(x), n0, x.device) @ x / len(x)


def caf(x: torch.Tensor, alphas, taus, conj: bool = False, n0: int = 0, block: int = 64) -> torch.Tensor:
    """Cyclic autocorrelation R^α(τ) (symmetric convention) for each α in `alphas` and integer
    lag in `taus`: ⟨x(t+τ/2)·x^(*)(t−τ/2)·e^{−i2παt}⟩. Returns (len(alphas), len(taus)) complex."""
    N = len(x)
    alphas = torch.as_tensor(alphas, dtype=torch.float64)
    taus = torch.as_tensor(taus, dtype=torch.long)
    E = _exp_matrix(alphas, N, n0, x.device).T                  # (N, A); time index = 2nd factor
    y = x if conj else x.conj()
    tmax = int(taus.abs().max())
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


def find_lines(x: torch.Tensor, pfa: float = 1e-4, pad: int = 2, smooth: int = 257, max_lines: int = 32):
    """First-order cycle frequencies: additive sine waves standing out of the local noise floor.
    Periodogram (zero-padded, Blackman) vs. a running-median floor; under 'no sine wave' the ratio
    λ is Exp(1)-distributed, so the threshold is ln(n_bins/pfa). Returns [Line], strongest first,
    each with its λ: e^{−λ} is the chance that one bin of noise alone reaches it."""
    N = len(x)
    w = torch.blackman_window(N, periodic=True, device=x.device)
    X = torch.fft.fftshift(torch.fft.fft(x * w, n=pad * N))
    P = X.abs() ** 2 / (w ** 2).sum()
    Pc = P.cpu()
    k = smooth // 2
    padded = torch.cat([Pc[-k:], Pc, Pc[:k]])
    floor = padded.unfold(0, smooth, 1).median(-1).values / 0.693     # median of Exp(1) = ln 2
    thresh = floor * torch.log(torch.tensor(len(P) / pfa))
    left, right = Pc.roll(1), Pc.roll(-1)                              # circular: a line at ±½ is a line
    loc = (Pc > left) & (Pc >= right) & (Pc > thresh)
    idx = torch.nonzero(loc).flatten()
    idx = idx[torch.argsort(Pc[idx], descending=True)][:max_lines]
    M = len(P)
    out = []
    for i in idx.tolist():
        a, b, c = (left[i].sqrt(), Pc[i].sqrt(), right[i].sqrt())
        d = 0.5 * float(a - c) / float(a - 2 * b + c) if float(a - 2 * b + c) != 0 else 0.0
        freq = ((i + d) / M) % 1 - 0.5                                 # bin 0 of the shifted axis is −½
        amp = complex(((x * ramp(-freq, N, 0, x.device)).mean()))
        out.append(Line(freq, amp, float(Pc[i] / floor[i])))
    return out
