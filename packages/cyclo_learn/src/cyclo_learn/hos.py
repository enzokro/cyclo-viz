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


def _nufft_params(N: int):
    "2×-oversampled 1-D Gaussian-spreading NUFFT grid (Greengard & Lee): ~7e-8 kernel accuracy."
    M = 1 << (int(math.ceil(math.log2(max(N, 16)))) + 1)
    J = 7
    b = (4.0 / 3.0) * (J / math.pi)
    return M, J, b, N // 2


def sine_waves(z: torch.Tensor, alphas, n0: int = 0) -> torch.Tensor:
    "Fourier coefficients ⟨z(t)·e^{−i2παt}⟩ for each α (the 'sine-wave extraction' of z)."
    N = len(z)
    a = torch.as_tensor(alphas, dtype=torch.float64)
    if len(a) == 0:
        return torch.empty(0, dtype=torch.complex64, device=z.device)
    if len(a) >= 16 and N >= 256:
        M, J, b, nc = _nufft_params(N)
        n = torch.arange(N, dtype=torch.float64) - nc
        tau = n / M
        deconv = (torch.exp((math.pi ** 2 * b) * (tau * tau)) / (N * math.sqrt(math.pi * b))).to(torch.float32)
        buf = torch.zeros(M, dtype=torch.complex64)
        buf[n.long() % M] = z.detach().cpu().to(torch.complex64) * deconv
        F = torch.fft.fft(buf).to(torch.complex128)
        xi = (a % 1.0) * M
        base = torch.floor(xi).long()[:, None] + torch.arange(-J, J + 1)[None, :]
        w = torch.exp(-((base.double() - xi[:, None]) ** 2) / b)
        val = (w * F[base % M]).sum(-1) * cis_cycles(-a * (n0 + nc))
        return val.to(torch.complex64).to(z.device)
    t = torch.arange(N, dtype=torch.float64) + n0
    E = cis_cycles(-a[:, None] * t).to(torch.complex64).to(z.device)
    return (E @ z.to(torch.complex64)) / N


def synthesize(coef: torch.Tensor, alphas, n: int, n0: int = 0) -> torch.Tensor:
    "Σ_α coef_α·e^{i2παt} on t = n0 … n0+n−1."
    a = torch.as_tensor(alphas, dtype=torch.float64)
    if len(a) == 0:
        return torch.zeros(n, dtype=torch.complex64, device=coef.device)
    if len(a) >= 16 and n >= 256:
        M, J, b, nc = _nufft_params(n)
        c_sh = coef.detach().cpu().to(torch.complex128) * cis_cycles(a * (n0 + nc))
        xi = (a % 1.0) * M
        base = torch.floor(xi).long()[:, None] + torch.arange(-J, J + 1)[None, :]
        w = torch.exp(-((base.double() - xi[:, None]) ** 2) / b)
        G = torch.zeros(M, dtype=torch.complex128)
        G.index_add_(0, (base % M).reshape(-1), (c_sh[:, None] * w).reshape(-1))
        f_time = torch.fft.ifft(G.to(torch.complex64)) * M
        idx = torch.arange(n, dtype=torch.float64) - nc
        tau = idx / M
        deconv = (torch.exp((math.pi ** 2 * b) * (tau * tau)) / math.sqrt(math.pi * b)).to(torch.float32)
        return (f_time[idx.long() % M] * deconv).to(torch.complex64).to(coef.device)
    t = torch.arange(n, dtype=torch.float64) + n0
    E = cis_cycles(a[None, :] * t[:, None]).to(torch.complex64).to(coef.device)
    return E @ coef


def project_sines(z: torch.Tensor, alphas, n0: int = 0) -> torch.Tensor:
    """Orthogonal L² projection coefficients onto span{e^{i2παt} : α ∈ alphas}.
    Solves G·c = ⟨z·e^{−i2παt}⟩ using the closed-form Dirichlet Gram matrix G_{pq} in O(|A|²),
    preventing correlated or near-aliased cycle frequencies from double-counting a moment."""
    y = sine_waves(z, alphas, n0)
    m = len(alphas)
    if m <= 1 or m > 512:
        return y
    N = len(z)
    a = torch.as_tensor(alphas, dtype=torch.float64)
    d = ((a[:, None] - a[None, :] + 0.5) % 1.0) - 0.5
    small = d.abs() < 1e-12
    ds = torch.where(small, torch.ones_like(d) * 0.25, d)
    ratio = torch.where(small, torch.ones_like(d), torch.sin(math.pi * ds * N) / (N * torch.sin(math.pi * ds)))
    y64 = y.cpu().to(torch.complex128)
    if m >= 48:
        r_off = ratio.masked_fill(small, 0.0)
        if float(r_off.abs().sum(1).max()) < 0.35:
            G_off = cis_cycles(-d * (n0 + 0.5 * (N - 1))) * r_off
            c_it, term = y64, y64
            for _ in range(4):
                term = -(G_off @ term)
                c_it = c_it + term
            return c_it.to(torch.complex64).to(z.device)
    G = cis_cycles(-d * (n0 + 0.5 * (N - 1))) * ratio
    G = G + 1e-10 * torch.eye(m, dtype=G.dtype)
    c = torch.linalg.solve(G, y64)
    return c.to(torch.complex64).to(z.device)


def cycle_set(k: int, j: int, f0: float, rate: float, harmonics: int):
    "Cycle frequencies of a k-th order, j-conjugate lag product of a PAM-type signal."
    return [(k - 2 * j) * f0 + h * rate for h in range(-harmonics, harmonics + 1)]


def moment_set(k: int, j: int, f0: float, rate: float, harmonics: int, tol: float = 1e-9,
               extra_signals: list[tuple[float, float]] | None = None):
    """Every sampled cycle frequency that lag product can have, each once mod 1. Harmonics are
    ordered by ascending |h| (0, 1, −1, 2, −2, …) so low-order terms with minimal rate-error
    magnification win as canonical representatives rather than ±H splitting a single alias."""
    sigs = [(f0, rate)] + [s for s in (extra_signals or ()) if s[0] is not None and s[1]]
    out: list[float] = []
    nb = max(1, int(math.floor(1.0 / max(tol, 1e-12))))
    buckets: dict[int, list[float]] = {}
    for f_s, r_s in sigs:
        if not r_s or r_s <= 0:
            continue
        H = max(harmonics, math.ceil(k / (2 * r_s)))
        ordered_h = sorted(range(-H, H + 1), key=lambda h: (abs(h), h < 0))
        for h in ordered_h:
            a = (k - 2 * j) * f_s + h * r_s
            bi = int((a % 1.0) * nb) % nb
            dup = False
            for off in (-1, 0, 1):
                for b in buckets.get((bi + off) % nb, ()):
                    if abs((a - b + 0.5) % 1 - 0.5) <= tol:
                        dup = True
                        break
                if dup:
                    break
            if not dup:
                out.append(a)
                buckets.setdefault(bi, []).append(a)
    return out


@estimator("cyclic_cumulants", "moments", legacy=("harmonics", "zero_mean", "n0"))
def cyclic_cumulants(x: torch.Tensor, f0: float, rate: float, orders=((2, 0), (2, 1), (4, 0), (4, 1), (4, 2)), *,
                     harmonics: int = 3, zero_mean: bool | None = None, n0: int = 0, taus=None,
                     extra_signals: list[tuple[float, float]] | None = None) -> dict:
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
    from .caf import find_lines, ml_frequency
    found_lines = find_lines(x, n0=n0) if (zero_mean is None or not zero_mean) else []
    if found_lines and all(n >= 2 for n, _ in orders):
        lat1 = moment_set(1, 0, f0, rate, harmonics, 1.0 / len(x), extra_signals=extra_signals)
        off = [ml_frequency(x, l.freq, 1.5 / len(x)) for l in found_lines
               if all(abs((l.freq - b + 0.5) % 1 - 0.5) > 2.0 / len(x) for b in lat1)]
        if off:
            x = x - synthesize(project_sines(x, off, n0), off, len(x), n0)
            if zero_mean is None:
                found_lines = [l for l in found_lines
                               if any(abs((l.freq - b + 0.5) % 1 - 0.5) <= 2.0 / len(x) for b in lat1)]
    if zero_mean is None:
        zero_mean = not bool(found_lines)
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
            A = moment_set(k, j, f0, rate, harmonics, 1.0 / len(x), extra_signals=extra_signals)
            coef = project_sines(lag_power(x, k, j), A, n0)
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
                    Am = moment_set(k, j, f0, rate, harmonics, 1.0 / M, extra_signals=extra_signals)
                    coef = project_sines(lag_product(x, spec, lo, hi), Am, n0 + lo)
                    local[spec] = synthesize(coef, Am, M, n0 + lo)
                return local[spec]

            tcf = cumulant(n, m, moment_lag, zero_mean, taus=lv)
            out[n, m] = (torch.tensor(A, dtype=torch.float64), sine_waves(tcf, A, n0 + lo).cpu())
    return out
