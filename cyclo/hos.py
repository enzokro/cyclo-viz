"""Higher-order statistics: set partitions, the moment→cumulant formula, cyclic cumulants.

A cumulant is a moment with every lower-order 'explained' part removed:

    C(n,m) = Σ_P (−1)^{p−1} (p−1)! Π_{ν∈P} R(|ν|, m_ν)          (sum over set partitions P)

where R(k, j) is the k-th order moment with j conjugated factors. Cyclostationarity enters
because, for a cyclostationary signal, the moments are almost-periodic functions of time; the
*cyclic* cumulants are the Fourier coefficients of the time-varying cumulant (Spooner & Gardner).
Gaussian noise has no cumulants above order 2, which is why these features see through noise.
"""
import math
from functools import lru_cache
from typing import Any

import torch

from ._util import cis_cycles
from .registry import estimator


@lru_cache(maxsize=None)
def partitions(n: int) -> tuple:
    "All set partitions of {0, …, n−1} (Bell(n) of them) as tuples of blocks."
    if n == 0:
        return ((),)
    out = []
    for p in partitions(n - 1):
        blocks = [tuple(b) for b in p]
        for i in range(len(blocks)):
            out.append(tuple(sorted(blocks[:i] + [blocks[i] + (n - 1,)] + blocks[i + 1:])))
        out.append(tuple(sorted(blocks + [(n - 1,)])))
    return tuple(out)


def cumulant(n: int, m: int, moment, zero_mean: bool = False, taus=None):
    """Moment→cumulant formula for C(n,m) with the last m of n factors conjugated.
    When `taus` is None (zero lag), `moment(k, j)` returns the k-th order moment with j conjugations
    (scalar or time series). When `taus` is a length-n lag sequence, `moment(spec)` receives the
    canonical tuple `((tau_i, is_conj_i), ...)` for each block of the partition.
    With zero_mean=True, partitions containing odd-order blocks are skipped (they vanish
    for symmetric constellations, and estimating them only adds noise)."""
    conj = set(range(n - m, n))
    if taus is not None and len(taus) != n:
        raise ValueError(f"lag vector length {len(taus)} must equal cumulant order {n}")
    total: Any = 0
    cache: dict[Any, Any] = {}
    for p in partitions(n):
        if zero_mean and any(len(b) % 2 for b in p):
            continue
        term: Any = (-1) ** (len(p) - 1) * math.factorial(len(p) - 1)
        for b in p:
            if taus is None:
                key: Any = (len(b), sum(i in conj for i in b))
                if key not in cache:
                    cache[key] = moment(*key)
            else:
                key = tuple(sorted((int(taus[i]), i in conj) for i in b))
                if key not in cache:
                    cache[key] = moment(key)
            term = term * cache[key]
        total = total + term
    return total


def lag_power(x: torch.Tensor, k: int, j: int) -> torch.Tensor:
    "Zero-lag k-th order lag product x^{k−j}·(x*)^{j}."
    return x ** (k - j) * x.conj() ** j


def lag_product(x: torch.Tensor, spec: tuple[tuple[int, bool], ...], lo: int, hi: int) -> torch.Tensor:
    "General k-th order lag product Π_{(τ,c)∈spec} x^{(*)}(t + τ) on t ∈ [lo, hi)."
    out = torch.ones(hi - lo, dtype=x.dtype, device=x.device)
    for tau, is_conj in spec:
        seg = x[lo + tau: hi + tau]
        out = out * (seg.conj() if is_conj else seg)
    return out


def sine_waves(z: torch.Tensor, alphas, n0: int = 0) -> torch.Tensor:
    "Fourier coefficients ⟨z(t)·e^{−i2παt}⟩ for each α (the 'sine-wave extraction' of z)."
    t = torch.arange(len(z), dtype=torch.float64) + n0
    a = torch.as_tensor(alphas, dtype=torch.float64)
    E = cis_cycles(-a[:, None] * t).to(torch.complex64).to(z.device)
    return (E @ z.to(torch.complex64)) / len(z)


def synthesize(coef: torch.Tensor, alphas, n: int, n0: int = 0) -> torch.Tensor:
    "Σ_α coef_α·e^{i2παt} on t = n0 … n0+n−1."
    t = torch.arange(n, dtype=torch.float64) + n0
    a = torch.as_tensor(alphas, dtype=torch.float64)
    E = cis_cycles(a[None, :] * t[:, None]).to(torch.complex64).to(coef.device)
    return E @ coef


def cycle_set(k: int, j: int, f0: float, rate: float, harmonics: int):
    "Cycle frequencies of a k-th order, j-conjugate lag product of a PAM-type signal."
    return [(k - 2 * j) * f0 + h * rate for h in range(-harmonics, harmonics + 1)]


def moment_set(k: int, j: int, f0: float, rate: float, harmonics: int, tol: float = 1e-9):
    """Every sampled cycle frequency that lag product can have, each once mod 1. A sampled signal
    lives in |f| < ½, so its k-th power in |f| < k/2: |h·rate| ≤ k/2 (at integer T, the whole
    DFT set of T frequencies). Short pulses fill it — a Gaussian pulse of BT = 1 has 4th-order
    harmonics far past |h| = k. Once each: a moment built from two copies of one sine wave
    (2/3 ≡ −1/3 at T = 3) counts it twice. `tol` is the record's resolution: an estimated rate a
    hair off 1/4 puts h = ±2 1e-7 apart, one sine wave to any record shorter than 10⁷."""
    out = []
    for a in cycle_set(k, j, f0, rate, max(harmonics, math.ceil(k / (2 * rate)))):
        if all(abs((a - b + 0.5) % 1 - 0.5) > tol for b in out):
            out.append(a)
    return out


@estimator("cyclic_cumulants", "moments", legacy=("harmonics", "zero_mean", "n0"))
def cyclic_cumulants(x: torch.Tensor, f0: float, rate: float, orders=((2, 0), (2, 1), (4, 0), (4, 1), (4, 2)), *,
                     harmonics: int = 3, zero_mean: bool | None = None, n0: int = 0, taus=None) -> dict:
    """Cyclic cumulants C_x^α(n, m; τ) at α = (n−2m)f₀ + h·rate, |h| ≤ harmonics.

    Method (time-domain, after Spooner): estimate each lower-order temporal moment function by
    sine-wave extraction at all of its cycle frequencies (`moment_set`), combine the time-varying
    moments with the moment→cumulant formula pointwise in t, then extract the cumulant's own sine
    waves. Returns {(n, m): (alphas, values)}; harmonics that alias onto one sampled frequency
    (k and k ± T at integer T) share its value.

    `taus` selects the lag vector τ = (τ₀, …, τ_{n−1}) of integer sample lags (None: zero lag;
    a dict `{(n, m): lags}` per order, or a single sequence shared by every requested order).
    `zero_mean=None` (default) skips odd-order partitions only when x has no significant
    first-order spectral lines, so non-zero-mean signals (OOK, AM) automatically subtract their
    time-varying mean while symmetric constellations (PSK, QAM) avoid odd-order estimation noise."""
    if zero_mean is None:
        from .caf import find_lines
        zero_mean = not bool(find_lines(x))
    out, tmf = {}, {}

    def lags_of(n, m):
        if taus is None:
            return None
        v = taus[n, m] if isinstance(taus, dict) else taus
        v = tuple(int(t) for t in v)
        if len(v) != n:
            raise ValueError(f"lag vector for order ({n}, {m}) has length {len(v)}, expected {n}")
        return None if all(t == 0 for t in v) else v

    def moment_zero(k, j):
        if (k, j) not in tmf:
            A = moment_set(k, j, f0, rate, harmonics, 0.5 / len(x))
            coef = sine_waves(lag_power(x, k, j), A, n0)
            tmf[k, j] = synthesize(coef, A, len(x), n0)
        return tmf[k, j]

    for n, m in orders:
        lv = lags_of(n, m)
        A = cycle_set(n, m, f0, rate, harmonics)
        if lv is None:
            tcf = cumulant(n, m, moment_zero, zero_mean)
            out[n, m] = (torch.tensor(A, dtype=torch.float64), sine_waves(tcf, A, n0).cpu())
        else:
            lo = max(0, -min(lv))
            hi = len(x) - max(0, max(lv))
            if hi <= lo:
                raise ValueError(f"lag vector {lv} exceeds record length {len(x)}")
            M = hi - lo
            local = {}

            def moment_lag(spec):
                if spec not in local:
                    k, j = len(spec), sum(c for _, c in spec)
                    Am = moment_set(k, j, f0, rate, harmonics, 0.5 / M)
                    coef = sine_waves(lag_product(x, spec, lo, hi), Am, n0 + lo)
                    local[spec] = synthesize(coef, Am, M, n0 + lo)
                return local[spec]

            tcf = cumulant(n, m, moment_lag, zero_mean, taus=lv)
            out[n, m] = (torch.tensor(A, dtype=torch.float64), sine_waves(tcf, A, n0 + lo).cpu())
    return out
