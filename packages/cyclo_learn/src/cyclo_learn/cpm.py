"""Continuous-phase modulation — CPFSK, MSK, GMSK — and Laurent's exact decomposition.

    s(t) = exp(i·2πh·Σ_n α_n·q(t − nT)),    α_n = ±1 i.i.d.,    q = ∫g,  q(LT) = ½

is nonlinear and its phase remembers every symbol ever sent. Yet Laurent (1986) showed that it is
*exactly* a sum of 2^{L−1} PAM trains,

    s(t) = Σ_K Σ_n a_{K,n}·C_K(t − nT),    a_{K,n} = exp(iπh·(S_n − Σ_{j=1}^{L−1} α_{n−j}·ε_{K,j})),

with S_n = Σ_{m≤n} α_m and ε_{K,j} the bits of K — whose pseudo-symbols are *correlated*. The theory
engine needs only their second-order statistics, and those are closed-form: in a product of
pseudo-symbols every bit appears with an integer coefficient c, and E[e^{iπhcα}] = cos(πhc).

Conjugate statistics carry the whole past (coefficient 2 on every old bit): they vanish unless
cos 2πh = −1, i.e. h ∈ {½, 3/2, …}, where the past contributes only a sign that alternates with n —
which is why MSK and GMSK have conjugate features at 2f₀ ± 1/(2T).
"""
import math
from fractions import Fraction
from typing import Any

import torch

from ._util import TAU, f64 as _f64
from .process import Atom, Process, source_id
from .pulses import Truncated
from .rng import Walk


def phase_pulse(shape: str, L: int, T: float, bt: float = 0.3):
    "q(t) for an L-symbol frequency pulse g on [0, LT] — rec · rc · gaussian (BT) — with ∫g = ½."
    LT = L * T
    if shape == "rec":
        core = lambda t: t / (2 * LT)
    elif shape == "rc":
        core = lambda t: t / (2 * LT) - torch.sin(TAU * t / LT) / (4 * math.pi)
    elif shape == "gaussian":                       # GMSK: rect(T) ⊛ Gaussian, cut to LT, renormalised
        sig = T * math.sqrt(math.log(2)) / (TAU * bt)

        def G(u):                                   # ∫ [Φ((u+T/2)/σ) − Φ((u−T/2)/σ)] du
            def I(m):
                z = (u - m) / sig
                return (u - m) * torch.special.ndtr(z) + sig * torch.exp(-z * z / 2) / math.sqrt(TAU)
            return I(-T / 2) - I(T / 2)
        g0, g1 = G(_f64(-LT / 2)), G(_f64(LT / 2))
        core = lambda t: 0.5 * (G(t - LT / 2) - g0) / (g1 - g0)
    else:
        raise ValueError(shape)

    def q(t):
        t = _f64(t)
        return torch.where(t <= 0, t.new_zeros(()), torch.where(t >= LT, t.new_tensor(0.5), core(t.clamp(0, LT))))
    return q


class LaurentPulse(Truncated):
    "C_K(t) = S₀(t)·Π_{j=1}^{L−1} S₀(t + jT + ε_{K,j}·LT), with S₀ = sin(2πh·q)/sin(πh) rising then falling."

    def __init__(self, q, h: float, L: int, T: float, K: int):
        self.T, self.K, self._q, self._h, self._L = T, K, q, h, L
        LT = L * T
        self._shifts = [j * T + ((K >> (j - 1)) & 1) * LT for j in range(1, L)]
        self.lo, self.hi = 0.0, min([2 * LT] + [2 * LT - d for d in self._shifts])

    def _s0(self, t):
        h, LT, q = self._h, self._L * self.T, self._q
        up = torch.sin(TAU * h * q(t)) / math.sin(math.pi * h)
        down = torch.sin(math.pi * h - TAU * h * q(t - LT)) / math.sin(math.pi * h)
        return torch.where((t >= 0) & (t < LT), up, torch.where((t >= LT) & (t < 2 * LT), down, torch.zeros_like(t)))

    def time(self, t):
        t = _f64(t)
        v = self._s0(t)
        for d in self._shifts:
            v = v * self._s0(t + d)
        return v * ((t >= self.lo) & (t < self.hi))


class CPMSource:
    """The pseudo-symbol streams a_{K,n} of binary CPM with index h and memory L, as a source for
    `cyclo.theory`: zero means, and covariances E[x_k·y_{k−l}] (x, y = a_K or a_K*) from the product
    of cos(πh·c_m) over the bits that do not cancel. Conjugate-type products are periodic in k with
    period 2 (h ∈ ½ + ℤ) or vanish."""

    def __init__(self, h: Fraction, L: int):
        self.h, self.L = h, L
        self.half = h.denominator == 2                            # cos 2πh = −1 (h ∈ ½ + ℤ)
        self._cache: dict[tuple[int, bool, int, bool], Any] = {}

    def mean_of(self, stream=0, conj=False):
        return torch.zeros(1, dtype=torch.complex128)             # the past randomises the phase

    def cov(self, si, ci, sj, cj):
        key = (si, ci, sj, cj)
        if key not in self._cache:
            self._cache[key] = self._cov(*key)
        return self._cache[key]

    def _cov(self, K1, c1, K2, c2):
        s1, s2 = (-1 if c1 else 1), (-1 if c2 else 1)
        h, L = float(self.h), self.L
        tail = s1 + s2
        if tail and not self.half:
            return torch.zeros(1, dtype=torch.long), torch.zeros(1, 1, dtype=torch.complex128)
        Q = 2 if tail else 1
        ch = abs(math.cos(math.pi * h))
        lmax = 2 * L + 2 if ch < 1e-12 else min(2 * L + int(math.log(1e-15) / math.log(ch)) + 1, 400)
        eps = lambda K, j: (K >> (j - 1)) & 1
        lags, cols = [], []
        for l in range(-lmax, lmax + 1):
            col = []
            for p in range(Q):
                k = p + 2 * (lmax + L)                            # any k ≡ p (mod Q) will do
                lo_m, hi_m = min(k, k - l) - L + 1, max(k, k - l)
                c = {m: s1 * (m <= k) + s2 * (m <= k - l) for m in range(lo_m, hi_m + 1)}
                for j in range(1, L):
                    c[k - j] -= s1 * eps(K1, j)
                    c[k - l - j] -= s2 * eps(K2, j)
                v = math.prod(math.cos(math.pi * h * cm) for cm in c.values())
                if tail:                                          # bits before lo_m: (cos 2πh)^count,
                    v *= (-1) ** (lo_m % 2)                       # count = lo_m − (even walk origin)
                col.append(v)
            if max(abs(v) for v in col) > 1e-15:
                lags.append(l)
                cols.append(col)
        if not lags:
            return torch.zeros(1, dtype=torch.long), torch.zeros(Q, 1, dtype=torch.complex128)
        return torch.tensor(lags), torch.tensor(cols, dtype=torch.complex128).T.contiguous()


def cpm(h, L: int, shape: str, T: float, *, key: int, seed: int, bt: float = 0.3, sub: int = 0,
        tag: str = "") -> Process:
    """Binary CPM, exactly, as a function of absolute time: the phase πh·S_{k−L} of all symbols
    older than the pulse comes from a `Walk` (prefix sums mod 2M for h = p/M), the rest from q.
    Its atoms are Laurent's 2^{L−1} components on one correlated pseudo-symbol source."""
    h = Fraction(h).limit_denominator(64)
    if h.denominator == 1:
        raise ValueError("integer h: CPM collapses (sin πh = 0), Laurent's decomposition does not exist")
    p, M = h.numerator, h.denominator
    q = phase_pulse(shape, L, T, bt)
    src = source_id(key, sub)
    walk = Walk(2 * M, seed, src)

    def fn(t):
        k = torch.floor(t / T).long()
        k0, k1 = int(k.min()) - L + 1, int(k.max()) + 1
        alpha, s0 = walk.get(k0, k1)
        pre = (s0 + torch.cumsum(alpha, 0) - alpha) % (2 * M)       # Σ_{j<k} α_j, k = k0 …
        theta = math.pi * p * pre[k - L + 1 - k0].double() / M         # πh·Σ_{j≤k−L} α_j, exactly
        for j in range(L):
            theta = theta + TAU * float(h) * alpha[k - j - k0].double() * q(t - (k - j).double() * T)
        return torch.polar(torch.ones_like(theta), theta)

    pulses = [LaurentPulse(q, float(h), L, T, K) for K in range(1 << (L - 1))]
    atoms = [Atom(src, T, c.freq, c.time, stream=c.K, tag=tag, support=(c.lo, c.hi)) for c in pulses]
    return Process(fn, atoms, {src: CPMSource(h, L)}, real=False, name=tag)
