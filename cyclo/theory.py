"""Exact theory for processes built from atoms — what the estimators *should* converge to.

The whole module rests on one formula (Gardner): for s(t) = Σ_k b_k·p̃(t − kT),

    S_s^β(ν) = (1/T)·E[b·b^(*)]·P̃(ν + β/2)·P̃^(*)(±(ν − β/2)),      β = k/T,

generalised to pairs of atoms (i, j) that share a symbol source, with carriers f_i, f_j:

    non-conjugate  α = (f_i − f_j) + k/T,   S^α(f) = g_i g_j*·(c_ij/T)·P̃_i(f − f̄ + β/2)·P̃_j*(f − f̄ − β/2)
    conjugate      α = (f_i + f_j) + k/T,   S^α(f) = g_i g_j ·(c_ij/T)·P̃_i(f − δ + β/2)·P̃_j(β/2 − f + δ)

with f̄ = (f_i+f_j)/2, δ = (f_i−f_j)/2 and c_ij the symbol covariance. Independent sources add.
Symbols need not be i.i.d.: for sequences whose covariance c(k, l) = E[b_{i,k}·b_{j,k−l}^(*)] is
periodic in k with period Q (Laurent's CPM pseudo-symbols, coded symbols), c_ij/T becomes

    (1/T)·Σ_l c_m(l)·e^{∓i2πν₂lT},    c_m(l) = (1/Q)·Σ_k c(k, l)·e^{−i2πmk/Q},    β = h/(QT), m = h mod Q,

with ν₂ the second pulse's frequency argument: cycle frequencies fall on the finer grid 1/(QT).
PSK, QAM, MSK (as OQPSK), OFDM (one atom per subcarrier), DSSS (one atom with a spread pulse),
AM, and jittered impulse trains all fall out of it, through any multipath, delay, Doppler
scaling or I/Q imbalance. Sampling enters through the cycle/frequency aliasing sum

    S_d^α(f) = Σ_{r,q} S^{α+r}(f + q − r/2),

taken over just the terms whose two spectral components can reach the atoms' bands. That sum is
exact for bandlimited pulses, but when T is a small ratio of samples (integer T above all) every
symbol is sampled at the same few phases and the aliases of a slowly decaying spectrum add
coherently, first order in its tails: a rect pulse's edges land on samples. There the theory
takes the sampled correlation itself, periodic in n, whose average over one period and finite
sum over lags give S^α(f) to rounding (see `_sampled`).

Phase noise e^{iφ}, φ a Wiener process of linewidth β, multiplies a pair's lag product by
e^{i(s_iφ(t+τ/2) ∓ s_jφ(t−τ/2))}: if the exponents cancel it is E = e^{−πs²β|τ|} — the feature is
smoothed by a Lorentzian of that width (stage by stage, with any filter applied after it on top) —
and otherwise the phase wanders without bound and the pair contributes nothing. Lines become
Lorentzian lumps.
"""
import contextlib
import contextvars
import math
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import torch

from ._util import TAU
from .alphabets import Alphabet
from .process import Atom, Process


class TheoryTimeout(RuntimeError):
    "The theory of this process would take longer than the time allowed (see `budget`)."


_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar("theory_deadline", default=None)


@contextlib.contextmanager
def budget(seconds: float | None):
    """Within the block, theory evaluations give up with TheoryTimeout once `seconds` have passed
    (checked between atom pairs). Exact theory can be costly — a periodic time warp turns each of
    OFDM's subcarriers into dozens of Bessel-sideband atoms, a thousand atoms paired — and an
    interactive caller must not wait minutes for it. None: no limit (the default everywhere)."""
    tok = _DEADLINE.set(None if seconds is None else time.perf_counter() + seconds)
    try:
        yield
    finally:
        _DEADLINE.reset(tok)


def _on_time():
    d = _DEADLINE.get()
    if d is not None and time.perf_counter() > d:
        raise TheoryTimeout("the exact theory of this scene exceeds its time budget")


@dataclass
class Feature:
    "One cycle frequency of a process, with its spectral correlation and coherence on a grid."
    alpha: float
    conj: bool
    S: torch.Tensor           # S^α(f)  (complex, on the requested f grid)
    C: torch.Tensor | None    # C^α(f)  spectral coherence
    label: str
    strength: float = 0.0     # max_f |C^α(f)| — the height of this feature in a cycle profile


def _phi(x, sigma):
    "Characteristic function of Gaussian timing jitter: E[e^{−i2πxε}]."
    return torch.exp(-2 * (math.pi * sigma * x) ** 2) if sigma > 0 else 1.0


def _stats(src, ai, aj, conj):
    """The pair's symbol statistics as Fourier coefficients over the source's period Q:
    (Q, lags, c_m(l) of the covariance, M_m of the same-time mean product)."""
    cx, cy = ai.conj, (aj.conj if conj else not aj.conj)      # second factor b_j* (non-conj) or b_j
    lags, C = src.cov(ai.stream, cx, aj.stream, cy)
    Q = C.shape[0]
    mx, my = src.mean_of(ai.stream, cx), src.mean_of(aj.stream, cy)
    k = torch.arange(Q)
    mm = mx[k % len(mx)] * my[k % len(my)]                    # means tiled onto the period
    return Q, lags, torch.fft.fft(C, dim=0) / Q, torch.fft.fft(mm) / Q


def _pairs(proc: Process):
    by_src: dict[Any, list[Atom]] = {}
    for a in proc.atoms:
        by_src.setdefault(a.src, []).append(a)
    for atoms in by_src.values():
        for ai in atoms:
            for aj in atoms:
                yield ai, aj


def _wrap(f):
    return (f + 0.5) % 1.0 - 0.5


_LEAK_CACHE: dict[Any, tuple[float, float]] = {}


def _band(a) -> tuple:
    """(b₀, b₁): the absolute band f₀ + ν that holds all but 1e-7 of this atom's energy (that, over
    its share, for warp branches) — wider than (−½, ½) when the spectrum wraps. Slow decay is cut at
    f₀ ± 16.5 (rect pulses: tails fall off like 1/ν², and the alias sum is truncated there)."""
    key = a  # atoms are hashable; holding the key keeps the cache entry valid
    if len(_LEAK_CACHE) > 4096:
        _LEAK_CACHE.clear()
    if key not in _LEAK_CACHE:
        eps = min(1e-7 / max(a.share, 1e-300), 0.5) / 2                      # per side

        def edges(span):
            nu = torch.linspace(-span, span, int(8000 * span) + 1, dtype=torch.float64)
            c = torch.cumsum(a.ft(nu).abs() ** 2, 0)
            c = c / c[-1]
            outer = float(c[(nu < 0.5 - span)].max()) + 1 - float(c[nu < span - 0.5].max())
            i0, i1 = int((c < eps).sum()), int((c <= 1 - eps).sum())
            return float(nu[max(i0 - 1, 0)]), float(nu[min(i1, len(nu) - 1)]), outer < 0.1 * eps
        lo, hi, ok = edges(3.0)                # the outermost half unit is quiet: the tails end here
        if not ok:                             # slow decay: look further out (but warp branches
            lo, hi = (-16.5, 16.5) if a.side else edges(17.5)[:2]    # would regrow their Bessel tables)
            lo, hi = max(lo, -16.5), min(hi, 16.5)
        _LEAK_CACHE[key] = (a.f0 + lo, a.f0 + hi)
    return _LEAK_CACHE[key]


def _aliases(bi, bj, conj, f, lo, hi):
    """The terms (r, q) of S_d^α(f) = Σ S^{α+r}(f + q − r/2) that can be non-zero for some f on the
    grid (or in [−½, ½]) and α ∈ [lo, hi], grouped by r: those whose two components, f + α/2 + q
    and f − α/2 + q − r (conjugate: α/2 − f − q + r), can lie in the atoms' bands bᵢ and bⱼ. On the
    fundamental domain |f| + |α|/2 ≤ ½ and with bands inside (−½, ½) that is the one term r = q = 0."""
    f_lo, f_hi = min(float(f.min()), -0.5), max(float(f.max()), 0.5)      # at least a period: which α
    inside = lambda u, v: range(math.floor(u) + 1, math.ceil(v))             # exist must not depend on f
    out = {}
    for q in inside(bi[0] - f_hi - hi / 2, bi[1] - f_lo - lo / 2):
        rs = inside(bj[0] - hi / 2 + f_lo + q, bj[1] - lo / 2 + f_hi + q) if conj else \
            inside(f_lo - hi / 2 + q - bj[1], f_hi - lo / 2 + q - bj[0])
        for r in rs:
            out.setdefault(r, []).append(q)
    return dict(sorted(out.items()))


def _carrier(a):
    "The atom's carrier before any periodic-warp sideband shift."
    return a.f0 - sum(m / P for P, m in a.side)


def _sidebands(ai, aj, conj):
    "Sideband suffix of a pair of warp branches: α moves by (m_i ∓ m_j)/P."
    n = {}
    for P, m in ai.side:
        n[P] = n.get(P, 0) + m
    for P, m in aj.side:
        n[P] = n.get(P, 0) + (m if conj else -m)
    return "".join(f"{v:+d}/P" for v in n.values() if v)


def _harm(h, Q, signed):
    "h/(QT) as text: '1/T', '−2/T', '+1/(2T)' …"
    r = Fraction(h, Q)
    num = f"{r.numerator:+d}" if signed else ("−" + str(-r.numerator) if r.numerator < 0 else str(r.numerator))
    return num + ("/T" if r.denominator == 1 else f"/({r.denominator}T)")


def _label(ai, aj, h, Q, conj):
    tag = f"{ai.tag}·" if ai.tag else ""
    same = abs(_carrier(ai) - _carrier(aj)) < 1e-12
    if conj:
        base = ("2f₀" if same else "f_i+f_j") + (_harm(h, Q, True) if h else "")
    elif not same:
        base = "Δf" + (_harm(h, Q, True) if h else "")
    else:
        base = _harm(h, Q, False)
    sb = _sidebands(ai, aj, conj)
    return tag + (base if base != "0/T" or not sb else "") + sb


def _pn_stages(ai, aj, conj):
    """Phase-noise stages of a pair: [] if neither has phase noise; None if the phases do not cancel
    (the pair decorrelates); else [(Lorentzian FWHM Σe²β, post_i, post_j)]."""
    if not ai.pn and not aj.pn:
        return []
    tot = {}
    for a, sgn in ((ai, 1), (aj, 1 if conj else -1)):
        for noises, _ in a.pn:
            for k, e, _w in noises:
                tot[k] = tot.get(k, 0) + sgn * e
    if any(tot.values()):
        return None
    if len(ai.pn) != 1 or len(aj.pn) != 1:                               # Process marks these inexact
        raise NotImplementedError("phase noise in several stages")
    return [(sum(e * e * w for _, e, w in ni), pi, pj) for (ni, pi), (nj, pj) in zip(ai.pn, aj.pn)]


def _args(ai, aj, conj, beta, nu):
    "The two pulses' baseband frequency arguments for cycle frequency β (baseband) at ν."
    if conj:
        return nu - (ai.f0 - aj.f0) / 2 + beta / 2, beta / 2 - nu + (ai.f0 - aj.f0) / 2
    return nu - (ai.f0 + aj.f0) / 2 + beta / 2, nu - (ai.f0 + aj.f0) / 2 - beta / 2


def _lag_reach(ai, aj, lags, T):
    "A bound on the lag content of the pair's S(ν): pulse supports, symbol lags, jitter."
    lo_i, hi_i = ai.support
    lo_j, hi_j = aj.support
    r = max(abs(lo_i - hi_j), abs(hi_i - lo_j))
    if not math.isfinite(r):
        r = 4096.0
    return r + float(lags.abs().max()) * T + 8 * ai.jitter + 1


def _smooth(X0, w, post, nus, reach, cap=1 << 20):
    """L_w ⊛ X, then × post, read back at each ν in `nus` (the near aliases). X is sampled on a fine
    ν-grid that resolves its lags to 16× their reach; the Lorentzian is exact, e^{−πw|τ|} in the lag
    domain; values return by Hermite interpolation with the FFT derivative. Also returns X's centre
    and first moments M_m = ∫X(ν)(ν − c)^m dν, for the far-field tails (see `_far`)."""
    lo = min(float(n.min()) for n in nus) - 2
    hi = max(float(n.max()) for n in nus) + 2
    n = min(1 << int(math.ceil(math.log2((hi - lo) * 32 * reach + 2))), cap)
    h = (hi - lo) / (n - 1)
    grid = lo + h * torch.arange(n, dtype=torch.float64)
    X = X0(grid[None, :])
    wt = X.abs().sum(0)
    c = float((wt * grid).sum() / wt.sum().clamp(min=1e-300))
    M = torch.stack([(X * (grid - c) ** m).sum(1) * h for m in range(5)], 1)
    k = torch.fft.fftfreq(n, d=1.0 / n, dtype=torch.float64)
    FX = torch.fft.fft(X) * torch.exp(-math.pi * w * (k / (n * h)).abs())
    X = torch.fft.ifft(FX)
    if post is None:
        dX = torch.fft.ifft(FX * (2j * math.pi * k / n))
    else:
        X = X * post(grid[None, :])
        dX = torch.fft.ifft(torch.fft.fft(X) * (2j * math.pi * k / n))
    out = []
    for nu in nus:
        u = (nu - lo) / h
        i = torch.floor(u).long().clamp(0, n - 2)
        t = (u - i).clamp(0, 1)
        t2, t3 = t * t, t * t * t
        g = lambda A, j: torch.gather(A, 1, j.expand(A.shape[0], -1))
        out.append((2 * t3 - 3 * t2 + 1) * g(X, i) + (t3 - 2 * t2 + t) * g(dX, i)
                   + (3 * t2 - 2 * t3) * g(X, i + 1) + (t3 - t2) * g(dX, i + 1))
    return out, c, M


def _far(c, M, w, post, f, r, q_lo, q_hi, Qmax=512):
    """The Lorentzian tails' aliases outside q_lo ≤ q ≤ q_hi: far from X's support, L_w ⊛ X =
    (w/2π)·Σ_m (m+1)·M_m/(ν − c)^{m+2} + O(w³), so Σ_{|q|≤Qmax} post(ν)·(that) at ν = f + q − r/2."""
    q = torch.cat([torch.arange(-Qmax, q_lo), torch.arange(q_hi + 1, Qmax + 1)]).double()
    nu = (f[None, :] + q[:, None] - r / 2).reshape(1, -1)
    inv = 1 / (nu - c)
    dm, series = inv * inv, 0
    for m in range(5):                                       # (m+1)·M_m/d^{m+2}, by running products
        series = series + (m + 1) * M[:, m:m + 1] * dm
        dm = dm * inv
    return (w / (2 * math.pi) * series * post(nu)).reshape(M.shape[0], len(q), -1).sum(1)


@dataclass
class _Line:
    "A sine wave dissolved by phase noise: frequency, amplitude before it, and its stages (posts of δ)."
    f: float
    A: complex
    pn: tuple
    tag: str


def _pn_lines(proc):
    out = [_Line(z.f, z.pre, z.pn, z.tag or "tone") for z in proc.tones if z.pn]
    for a in proc.atoms:
        if not a.pn:
            continue
        mu = proc.sources[a.src].mean_of(a.stream, a.conj)
        if float(mu.abs().max()) < 1e-12:
            continue
        Q = len(mu)
        hs = torch.arange(-int(1.5 * a.T * Q) - 1, int(1.5 * a.T * Q) + 2)
        beta = hs.double() / (Q * a.T)
        muh = (mu[None, :] * torch.exp(-2j * math.pi * hs[:, None].double() * torch.arange(Q)[None, :] / Q)).sum(1) / Q
        amps = a.g * muh * a.pre(beta) * _phi(beta, a.jitter) / a.T
        for b, A in zip(beta.tolist(), amps.tolist()):
            if abs(A) > 1e-9:
                pn = tuple((nz, None if p is None else (lambda d, p=p, b=b: p(b + d))) for nz, p in a.pn)
                out.append(_Line(a.f0 + b, A, pn, a.tag or "line"))
    return out


def _period(T, Qs, max_den=64, max_len=8192):
    """(K, L): the fewest symbols K, a multiple of the source period Q_s, that span a whole number L
    of samples — the period of a sampled train's correlation. None unless T = p/q with q ≤ max_den."""
    fr = Fraction(T).limit_denominator(max_den)
    if abs(float(fr) - T) > 1e-12 * T:
        return None
    K = math.lcm(fr.denominator, Qs)
    L = int(K * fr)
    return (K, L) if L <= max_len else None


_CORR_CACHE: dict[Any, Any] = {}
_CORR_BUDGET = 1 << 23      # cached correlations, in complex128 elements (128 MB)


def _sampled(ai, aj, conj, src, lo, hi, f):
    """A pair's spectral correlation straight from its samples, exactly — no alias sum. With the
    carriers taken out, c(n, τ) = E[x_i[n+τ]·x_j^(*)[n]] = Σ_{k,l} c_k(l)·p̃_i(n+τ−kT)·p̃_j^(*)(n−(k−l)T)
    is periodic in n with period L, so R^α[τ] is its average over one period and, the pulses being
    time-limited, S^α(f) = Σ_τ R^α[τ]·e^{−i2π(f+α/2)τ} a finite sum. It sees the samples as rendered
    — a jump sampled exactly on its edge, every first-order alias of a slowly decaying spectrum —
    where truncating Σ_{r,q} cannot. None when the pair is outside it (untracked or untimed pulse,
    jitter, T not a small ratio) or too costly."""
    key = (ai, aj, conj, id(src))               # the atoms, held, keep the key valid; the source is
    if key not in _CORR_CACHE or _CORR_CACHE[key][0] is not src:   # held in the value and checked,
        if sum(v[1][2].numel() for v in _CORR_CACHE.values() if v[1]) > _CORR_BUDGET:   # so its id
            _CORR_CACHE.clear()                                                         # is never reused
        _CORR_CACHE[key] = (src, _sampled_corr(ai, aj, conj, src))
    if _CORR_CACHE[key][1] is None:
        return None
    L, tau_lo, Cb, Qs = _CORR_CACHE[key][1]
    T = ai.T
    D = ai.f0 + aj.f0 if conj else ai.f0 - aj.f0
    ms = torch.arange(math.ceil((lo - D) * L - 1e-9), math.floor((hi - D) * L + 1e-9) + 1)
    peak = float(Cb.abs().max())
    ms = ms[Cb[ms % L].abs().amax(1) > 1e-13 * peak] if peak > 0 else ms[:0]
    alpha = D + ms.double() / L
    tau = tau_lo + torch.arange(Cb.shape[1], dtype=torch.float64)
    R = Cb[ms % L] * torch.exp(-2j * math.pi * torch.frac(alpha[:, None] * tau[None, :] / 2))   # e^{−iπατ}
    S = ai.g * (aj.g if conj else aj.g.conjugate()) * _dtft(R, tau_lo, f - ai.f0)
    names = []
    for m in ms.tolist():                    # the continuous harmonic h/(Q_s·T) − r that lands here
        h = r = None
        for rr in sorted(range(-8, 9), key=abs):
            hh = (m / L + rr) * Qs * T
            if abs(hh - round(hh)) < 1e-6:
                h, r = round(hh), rr
                break
        names.append((_label(ai, aj, h, Qs, conj) + (f"{-r:+d}" if r else ""), r == 0) if h is not None
                     else ((ai.tag + "·" if ai.tag else "") + f"α={float(D + m / L):.4f}", False))
    return alpha, S, names


def _dtft(R, t0, nu):
    """Σ_j R[:, j]·e^{−i2πν(t₀ + j)} at every ν, exactly. On a uniform grid of spacing 1/n (every grid
    the views use) fold the lags mod n and take one FFT; elsewhere a matrix product, chunked."""
    J = R.shape[1]
    if len(nu) > 1:
        d = float(nu[1] - nu[0])
        n = round(1 / d) if d > 0 else 0
        if n >= len(nu) and abs(n * d - 1) < 1e-12 and \
                float((nu - (nu[0] + d * torch.arange(len(nu), dtype=torch.float64))).abs().max()) < 1e-12:
            j = torch.arange(J, dtype=torch.float64)
            Y = R * torch.exp(-2j * math.pi * torch.frac(float(nu[0]) * j))[None, :]
            Z = torch.zeros(R.shape[0], n, dtype=R.dtype).index_add_(1, torch.arange(J) % n, Y)
            return torch.fft.fft(Z, dim=1)[:, :len(nu)] * torch.exp(-2j * math.pi * torch.frac(nu * t0))[None, :]
    step = max(1, (1 << 21) // max(J, 1))                                # bounded memory
    t = t0 + torch.arange(J, dtype=torch.float64)
    return torch.cat([R @ torch.exp(-2j * math.pi * torch.frac(c[None, :] * t[:, None])) for c in nu.split(step)], 1) \
        if len(nu) else R[:, :0]


def _sampled_corr(ai, aj, conj, src, cap=1 << 23):
    "(L, τ₀, R^{m/L}[τ₀ + j], Q_s) for `_sampled`: the period average of c(n, τ), as a DFT over n."
    if ai.tf is None or aj.tf is None or ai.jitter or aj.jitter:
        return None
    (lo_i, hi_i), (lo_j, hi_j) = ai.support, aj.support
    if not all(map(math.isfinite, (lo_i, hi_i, lo_j, hi_j))):
        return None
    T = ai.T
    lags, C = src.cov(ai.stream, ai.conj, aj.stream, aj.conj if conj else not aj.conj)
    Qs = C.shape[0]
    per = _period(T, Qs)
    if per is None:
        return None
    _, L = per
    spans = []
    for l in lags.tolist():
        t0, t1 = math.floor(lo_i - hi_j + l * T), math.ceil(hi_i - lo_j + l * T)
        k0, k1 = math.floor((l * T - hi_j) / T), math.ceil((L - 1 + l * T - lo_j) / T)
        spans.append((l, t0, t1, k0, k1))
    if sum(L * (k1 - k0 + 1) * (t1 - t0 + 1) for _, t0, t1, k0, k1 in spans) > cap:
        return None
    tau_lo, tau_hi = min(s[1] for s in spans), max(s[2] for s in spans)
    n = torch.arange(L, dtype=torch.float64)
    cb = torch.zeros(L, tau_hi - tau_lo + 1, dtype=torch.complex128)
    if T == round(T):                  # integer T: every argument is an integer, so read the pulses'
        Ti = int(T)                    # samples from one table each (bit-identical: k·T is exact)
        tab = lambda a: (math.floor(a.support[0]), a.tf(torch.arange(math.floor(a.support[0]),
                         math.ceil(a.support[1]) + 1, dtype=torch.float64)).to(torch.complex128))
        (mi, ti), (mj, tj) = tab(ai), tab(aj)

        def at(m0, t, idx):
            j = idx - m0
            ok = (j >= 0) & (j < len(t))
            return torch.where(ok, t[j.clamp(0, len(t) - 1)], torch.zeros((), dtype=torch.complex128))
        ev_i = lambda k, tau: at(mi, ti, torch.arange(L)[:, None, None] + tau.long()[None, None, :] - k[None, :, None] * Ti)
        ev_j = lambda k, l: at(mj, tj, torch.arange(L)[:, None] - (k[None, :] - l) * Ti)
    else:                              # a fractional T: evaluate as the renderer does, t − k·T in float64
        ev_i = lambda k, tau: ai.tf(n[:, None, None] + tau[None, None, :] - (k.double() * T)[None, :, None]).to(torch.complex128)
        ev_j = lambda k, l: aj.tf(n[:, None] - (k.double() * T)[None, :] + l * T).to(torch.complex128)
    for li, (l, t0, t1, k0, k1) in enumerate(spans):
        k = torch.arange(k0, k1 + 1)
        tau = torch.arange(t0, t1 + 1, dtype=torch.float64)
        pj = ev_j(k, l)                                                                  # (n, k)
        pi = ev_i(k, tau)                                                                # (n, k, τ)
        w = C[k % Qs, li]
        cb[:, t0 - tau_lo:t1 - tau_lo + 1] += torch.einsum("nkt,nk,k->nt", pi, pj if conj else pj.conj(), w)
    return L, tau_lo, torch.fft.fft(cb, dim=0) / L, Qs                  # R^β[τ] at β = m/L


def _sampled_mean(a, mu):
    """The sine waves of a train with non-zero mean symbols, exactly from its samples: the mean
    g·e^{i2πf₀n}·Σ_k μ_k·p̃(n − kT) is periodic once the carrier is out, so its lines at f₀ + m/L are
    the DFT of one period. [(frequency, amplitude, h)], h the harmonic h/(Q·T) or None; None if outside."""
    lo, hi = a.support
    if a.tf is None or a.jitter or not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    per = _period(a.T, len(mu))
    if per is None:
        return None
    _, L = per
    n = torch.arange(L, dtype=torch.float64)
    k = torch.arange(math.floor(-hi / a.T) - 1, math.ceil((L - lo) / a.T) + 2)
    s = (a.tf(n[:, None] - k.double()[None, :] * a.T).to(torch.complex128) * mu[k % len(mu)][None, :]).sum(1)
    M = torch.fft.fft(s) / L
    out = []
    for m in range(L):
        mm = m if m <= L // 2 else m - L                        # the principal harmonic
        h = mm / L * len(mu) * a.T
        out.append((a.f0 + mm / L, complex(a.g * M[m]), round(h) if abs(h - round(h)) < 1e-6 else None))
    return out


def _lorentz(x, w):
    return (w / (2 * math.pi)) / (x * x + (w / 2) ** 2)


def _accumulate(proc, conj, lo, hi, f, alias=1, tol=1e-7):
    "Σ over atom pairs and aliases of S^α(f), for every cycle frequency α ∈ [lo, hi]."
    keys, alphas, rows, names = [], [], [], []
    for ai, aj in _pairs(proc):
        _on_time()
        T, src = ai.T, proc.sources[ai.src]
        if abs(ai.T - aj.T) > 1e-9 * T:
            continue
        sigma = ai.jitter
        stages = _pn_stages(ai, aj, conj)
        if stages is None:                                                # the phase noise decorrelates them
            continue
        exact = _sampled(ai, aj, conj, src, lo, hi, f) if alias and not stages else None
        if exact is not None:
            a_d, S, nm = exact
            keys.append(torch.round(a_d / tol).long())
            alphas.append(a_d)
            rows.append(S)
            names += nm
            continue
        Q, lags, Cm, Mm = _stats(src, ai, aj, conj)
        live = (Cm.abs().amax(1) > 1e-15) | (Mm.abs() > 1e-15)          # harmonics m carrying anything
        if not bool(live.any()):
            continue
        Pi, Pj = (ai.pre, aj.pre) if stages else (ai.ft, aj.ft)
        D = ai.f0 + aj.f0 if conj else ai.f0 - aj.f0
        G = ai.g * (aj.g if conj else aj.g.conjugate()) / T
        bi, bj = (_band(ai), _band(aj)) if alias else ((-0.5, 0.5), (-0.5, 0.5))
        if stages:                     # Lorentzian tails reach every q, so every copy α_c − r in range
            a0, a1 = (bi[0] + bj[0], bi[1] + bj[1]) if conj else (bi[0] - bj[1], bi[1] - bj[0])
            rq = {r: None for r in range(math.floor(a0 - hi) + 1, math.ceil(a1 - lo))} if alias else {0: None}
        else:                          # of the pair's cycle frequencies α_c ∈ (a0, a1) takes them all
            rq = _aliases(bi, bj, conj, f, lo, hi) if alias else {0: [0]}
        sgn = 1 if conj else -1
        for r, qs in rq.items():
            h_lo = math.ceil((lo + r - D) * Q * T - 1e-9)
            h_hi = math.floor((hi + r - D) * Q * T + 1e-9)
            if h_hi < h_lo:
                continue
            hs = torch.arange(h_lo, h_hi + 1)
            hs = hs[live[hs % Q]]
            if sigma > 0:                      # jitter scales every term by ≤ φ(β/2): beyond this, < 1e-16
                hs = hs[(hs.double() / (Q * T)).abs() < 2 * math.sqrt(math.log(1e16) / 2) / (math.pi * sigma)]
            if not len(hs):
                continue
            beta = (hs.double() / (Q * T))[:, None]
            Ch, Mh = Cm[hs % Q], Mm[hs % Q][:, None]

            def X(nu):                                                   # G·P_i·P_j^(*)·(symbol statistics)
                u1, u2 = _args(ai, aj, conj, beta, nu)
                p = Pi(u1) * (Pj(u2) if conj else Pj(u2).conj())
                both = _phi(u1, sigma) * _phi(u2, sigma)                  # independent jitters (k ≠ k′)
                core = Mh * (_phi(beta, sigma) - both)
                at = {l: i for i, l in enumerate(lags.tolist())}
                if 0 in at:
                    core = core + Ch[:, at[0]:at[0] + 1] * _phi(beta, sigma)
                reach = max(map(abs, at), default=0)
                if reach:                      # e^{±i2π·u2·lT} = z^l: one exp, then running powers
                    z = torch.exp(sgn * 2j * math.pi * u2 * T)           # (|z| = 1, so z* = 1/z)
                    acc = torch.zeros_like(z * Ch[:, :1])
                    for side, zz in ((1, z), (-1, z.conj())):
                        zl = torch.ones_like(z)
                        for l in range(1, reach + 1):
                            zl = zl * zz
                            if side * l in at:
                                acc += Ch[:, at[side * l]:at[side * l] + 1] * zl
                    core = core + acc * both                              # the same jitter factor for every l ≠ 0
                return G * p * core

            if stages:                                                    # one phase-noise stage
                (w, pi, pj), = stages
                has_post = pi is not None or pj is not None

                def post(nu):
                    u1, u2 = _args(ai, aj, conj, beta, nu)
                    a = 1.0 if pi is None else pi(u1)
                    b = 1.0 if pj is None else (pj(u2) if conj else pj(u2).conj())
                    return a * b
                post_fn = post if has_post else None
                if alias:
                    Qn = max(3, math.ceil(max(map(abs, bi + bj))))           # near: around ν = f + q − r/2 ≈ 0
                    q_lo, q_hi = math.floor(r / 2) - Qn, math.ceil(r / 2) + Qn
                    near, c, M = _smooth(X, w, post_fn, [(f + q - r / 2)[None, :] for q in range(q_lo, q_hi + 1)],
                                         _lag_reach(ai, aj, lags, T))
                    S = sum(near) + _far(c, M, w, post if has_post else (lambda nu: 1.0), f, r, q_lo, q_hi)
                else:
                    near, _, _ = _smooth(X, w, post_fn, [f[None, :]], _lag_reach(ai, aj, lags, T))
                    S = near[0]
            else:                      # all q at once (a leading axis, summed), in blocks of ≤ 2²² values
                qt = torch.as_tensor(list(qs), dtype=torch.float64)
                step = max(1, (1 << 22) // (len(hs) * len(f)))
                S = sum(X(f[None, None, :] + qc[:, None, None] - r / 2).sum(0) for qc in qt.split(step))
            a_d = D + hs.double() / (Q * T) - r
            keys.append(torch.round(a_d / tol).long())
            alphas.append(a_d)
            rows.append(S)
            names += [(_label(ai, aj, h, Q, conj) + (f"{-r:+d}" if r else ""), r == 0) for h in hs.tolist()]
    lines_ = _pn_lines(proc)
    for li in lines_:
        for lj in lines_:
            stages = _pn_stages(li, lj, conj)
            if not stages:
                continue
            (w, pi, pj), = stages
            a_c = li.f + lj.f if conj else li.f - lj.f
            fc = (li.f - lj.f) / 2 if conj else (li.f + lj.f) / 2
            amp = li.A * (lj.A if conj else lj.A.conjugate())
            rs = range(math.ceil(a_c - hi - 1e-9), math.floor(a_c - lo + 1e-9) + 1) if alias else \
                ([0] if lo - 1e-9 <= a_c <= hi + 1e-9 else [])
            for r in rs:
                x = f - r / 2 - fc
                if not alias:
                    v = _lorentz(x, w).to(torch.complex128)
                    if pi is not None:
                        v = v * pi(x)
                    if pj is not None:
                        v = v * (pj(-x) if conj else pj(x).conj())
                    S = amp * v
                elif pi is None and pj is None:                           # Σ_q L_w(x + q), in closed form
                    S = amp * math.sinh(math.pi * w) / (math.cosh(math.pi * w) - torch.cos(TAU * x))
                else:
                    xq = x[None, :] + torch.arange(-512, 513, dtype=torch.float64)[:, None]
                    v = _lorentz(xq, w).to(torch.complex128)
                    if pi is not None:
                        v = v * pi(xq)
                    if pj is not None:
                        v = v * (pj(-xq) if conj else pj(xq).conj())
                    S = amp * v.sum(0)
                a_d = torch.tensor([a_c - r], dtype=torch.float64)
                keys.append(torch.round(a_d / tol).long())
                alphas.append(a_d)
                rows.append(S.reshape(1, -1).to(torch.complex128))
                names.append((f"{li.tag}·{lj.tag} (phase noise)", r == 0))
    if not keys:
        return {}
    keys, alphas, rows = torch.cat(keys), torch.cat(alphas), torch.cat(rows)
    uniq, inv = torch.unique(keys, return_inverse=True)
    total = torch.zeros(len(uniq), len(f), dtype=torch.complex128).index_add_(0, inv, rows)
    alpha_of = torch.zeros(len(uniq), dtype=torch.float64).scatter_(0, inv, alphas)
    label_of = {}
    for i, (name, principal) in zip(inv.tolist(), names):   # prefer the un-aliased term's name
        if i not in label_of or (principal and not label_of[i][1]):
            label_of[i] = (name, principal)
    return {int(uniq[i]): [float(alpha_of[i]), total[i], label_of[i][0]] for i in range(len(uniq))}


def psd(proc: Process, f: torch.Tensor, alias: int = 1) -> torch.Tensor:
    "S^0(f): power spectral density of the continuous part (atoms) plus the white noise floor."
    f = torch.as_tensor(f, dtype=torch.float64)
    acc = _accumulate(proc, False, 0.0, 0.0, _wrap(f.flatten()), alias)
    S = sum((v[1] for v in acc.values()), torch.zeros(f.numel(), dtype=torch.complex128))
    return (S.real + proc.noise).reshape(f.shape)


def psd_interp(proc: Process, n: int = 4096, alias: int = 1):
    "A fast PSD evaluator: exact PSD on a fine grid, linearly interpolated (periodic in f)."
    widths = [sum(e * e * w for _, e, w in nz) for ln in _pn_lines(proc) for nz, _ in ln.pn[:1]]
    if widths:                                                            # resolve the narrowest lump
        n = min(1 << 17, max(n, 1 << int(math.ceil(math.log2(8 / min(widths))))))
    grid = torch.arange(n, dtype=torch.float64) / n - 0.5
    S = psd(proc, grid, alias)

    def ev(f):
        x = (_wrap(torch.as_tensor(f, dtype=torch.float64)) + 0.5) * n
        i0 = torch.floor(x).long() % n
        w = x - torch.floor(x)
        return S[i0] * (1 - w) + S[(i0 + 1) % n] * w
    return ev


def features(proc: Process, f: torch.Tensor, conj: bool = False, alpha_range=(0.0, 1.0),
             alias: int = 1, min_strength: float = 1e-4, coherence: bool = True,
             fundamental: bool = True) -> list[Feature]:
    """Every cycle frequency α in `alpha_range` with its S^α(f) and C^α(f) on the grid `f`. The sampled
    plane repeats, S^{α+1}(f) = S^α(f + ½), so each feature has one copy in the fundamental domain
    |f| + |α|/2 ≤ ½ (a conjugate α spans (−1, 1)); when `fundamental=True` (default), C is zeroed
    outside it. Set `fundamental=False` for full periodic 1-D slices across f ∈ [−½, ½)."""
    f = torch.as_tensor(f, dtype=torch.float64)
    lo, hi = alpha_range
    acc = _accumulate(proc, conj, lo, hi, f, alias)
    S0 = psd_interp(proc, alias=alias) if coherence else None
    out = []
    for a, S, label in sorted(acc.values(), key=lambda v: v[0]):
        if not conj and abs(a) < 1e-9:
            S = S + proc.noise
            label = "PSD"
        C = None
        in_fund = f.abs() + abs(a) / 2 <= 0.5 + 1e-9
        if S0 is not None:
            f1, f2 = f + a / 2, (a / 2 - f) if conj else (f - a / 2)
            den = torch.sqrt(S0(f1) * S0(f2))
            floor = 1e-4 * S0(f).max()
            C_full = torch.where(den > floor, S / den.clamp(min=1e-30), torch.zeros_like(S))
            C_fund = torch.where(in_fund, C_full, torch.zeros_like(C_full))
            C = C_fund if fundamental else C_full
            strength = float(C_fund.abs().max())
        else:
            strength = float(S.abs().max())
        if strength >= min_strength or (not conj and abs(a) < 1e-9):
            out.append(Feature(a, conj, S, C, label, strength))
    return out


def lines(proc: Process, tol: float = 1e-9) -> list[tuple[float, complex, str]]:
    "First-order features: additive sine waves (tones, plus spectral lines of non-zero-mean symbols)."
    acc: dict[int, list[Any]] = {}

    def add(fr, A, tag):
        fr = float(_wrap(torch.tensor(fr, dtype=torch.float64)))
        key = round(fr / tol)
        if key in acc:
            acc[key][1] += A
        else:
            acc[key] = [fr, A, tag]
    for z in proc.tones:
        if not z.pn:                                                      # phase noise dissolves sine waves
            add(z.f, z.A, z.tag or "tone")
    for a in proc.atoms:
        _on_time()
        if a.pn:
            continue
        mu = proc.sources[a.src].mean_of(a.stream, a.conj)              # E[b_k] over one period
        if float(mu.abs().max()) < 1e-12:
            continue
        exact = _sampled_mean(a, mu)
        if exact is not None:
            for fr, A, h in exact:
                if abs(A) > 1e-9:
                    add(fr, A, (a.tag + "·" if a.tag else "") + ("DC line" if h == 0 else
                               _harm(h, len(mu), False) + " line" if h is not None else "line"))
            continue
        Q = len(mu)
        K = int(1.5 * a.T * Q) + 1
        hs = torch.arange(-K, K + 1)
        hs = hs[torch.argsort(hs.abs(), stable=True)]                     # principal harmonics name the line
        beta = hs.double() / (Q * a.T)
        muh = (mu[None, :] * torch.exp(-2j * math.pi * hs[:, None].double() * torch.arange(Q)[None, :] / Q)).sum(1) / Q
        amps = a.g * muh * a.ft(beta) * _phi(beta, a.jitter) / a.T
        for h, A in zip(hs.tolist(), amps.tolist()):
            if abs(A) > 1e-9:
                add(a.f0 + h / (Q * a.T), A, (a.tag + "·" if a.tag else "") + (_harm(h, Q, False) + " line" if h else "DC line"))
    return [(float(v[0]), complex(v[1]), str(v[2])) for v in acc.values() if abs(v[1]) > 1e-6]


def _window_response(nchan: int, window: str, v: torch.Tensor) -> torch.Tensor:
    "W(ν) = Σ_n w[n]·e^{−i2πνn} of the periodic analysis window (as `cyclo.scf` uses), complex128."
    from ._util import window as make_window
    w = make_window(window, nchan).double()
    n = torch.arange(nchan, dtype=torch.float64)
    return (w[None, :] * torch.exp(-2j * math.pi * v[:, None] * n[None, :])).sum(1)


def expected(proc: Process, alpha: float, conj: bool, f: torch.Tensor, nchan: int, delta: float = 0.0,
             kernel: str = "strip", window: str = "hann", over: int = 8, reach: int = 6) -> torch.Tensor:
    """What an estimator at resolution 1/nchan gives in expectation at each f: the exact S^α (the
    PSD with its spectral lines, for α = 0 non-conjugate) smoothed by the estimator's own kernel.

      "strip"  K_δ(μ) = W(μ − δ/2)·W*(μ + δ/2), normalised to unit sum: a product of two windowed
               channels whose offset from α is δ, equalised by R_w(δ) (Fast-SC, FAM; δ = 0 is the
               Welch / TSM kernel |W|²/Σw²)
      "ssca"   W(μ)/w[c]: one windowed channel times the unwindowed x*(n) (the SSCA's strip)

    Validation compares an estimate with this, the bias, and separately with the pointwise theory,
    the resolution: an estimator at Δf cannot resolve a spectrum's curvature finer than Δf.
    The quadrature samples μ at 1/(over·nchan) out to ±reach/nchan."""
    f = torch.as_tensor(f, dtype=torch.float64).flatten()
    mu = torch.arange(-reach * over, reach * over + 1, dtype=torch.float64) / (over * nchan)
    if kernel == "strip":
        K = _window_response(nchan, window, mu - delta / 2) * _window_response(nchan, window, mu + delta / 2).conj()
    elif kernel == "ssca":
        K = _window_response(nchan, window, mu) * torch.exp(2j * math.pi * mu * (nchan // 2))   # centred
    else:
        raise ValueError(f"unknown kernel {kernel!r}: 'strip' or 'ssca'")
    K = K / K.sum()
    F = (f[:, None] - mu[None, :]).flatten()
    if not conj and abs(alpha) < 1e-12:
        S = psd(proc, F).to(torch.complex128)
    else:
        fe = features(proc, F, conj, (alpha - 1e-9, alpha + 1e-9), coherence=False, min_strength=0)
        S = fe[0].S if fe else torch.zeros_like(F, dtype=torch.complex128)
    out = (S.reshape(len(f), len(mu)) * K[None, :]).sum(1)
    lns = lines(proc)
    if lns:
        from ._util import window as make_window
        w = make_window(window, nchan).double()
        denom_rw = (complex((w ** 2 * torch.exp(2j * math.pi * delta * torch.arange(nchan, dtype=torch.float64))).sum())
                    if delta else float((w ** 2).sum()))
        for f1, A1, _ in lns:
            for f2, A2, _ in lns:
                diff = (f1 + f2 if conj else f1 - f2) - alpha
                r = round(diff)
                if abs(diff - r) < 1e-9:
                    fc = ((f1 - f2) - r) / 2.0 if conj else ((f1 + f2) - r) / 2.0
                    df = _wrap(f - fc)
                    if kernel == "ssca":
                        lk = _window_response(nchan, window, df) * torch.exp(2j * math.pi * df * (nchan // 2)) / float(w[nchan // 2])
                    else:
                        lk = _window_response(nchan, window, df - delta / 2) * _window_response(nchan, window, df + delta / 2).conj() / denom_rw
                    out = out + (A1 * (A2 if conj else A2.conjugate())) * lk
    return out


def expected_coherence(proc: Process, alpha: float, conj: bool, f: torch.Tensor, nchan: int,
                       delta: float = 0.0, kernel: str = "strip", window: str = "hann") -> torch.Tensor:
    """The coherence an estimator at resolution 1/nchan converges to: its smoothed S^α over the
    Welch PSDs (|W|²) at the two components f ± α/2 (conjugate: f + α/2, α/2 − f), as `cyclo.scf`
    computes it. |·| ≤ 1 wherever the kernels are those of one estimate."""
    f = torch.as_tensor(f, dtype=torch.float64).flatten()
    S = expected(proc, alpha, conj, f, nchan, delta, kernel, window)
    f2 = (alpha / 2 - f) if conj else (f - alpha / 2)
    d1 = expected(proc, 0.0, False, f + alpha / 2, nchan, window=window).real
    d2 = expected(proc, 0.0, False, f2, nchan, window=window).real
    return S / torch.sqrt((d1 * d2).clamp(min=1e-300))


def plane(proc: Process, alpha_edges: torch.Tensor, f: torch.Tensor, conj: bool = False, alias: int = 1):
    """Theory rendered onto a display grid: rows are α-bins (edges), columns the f grid.
    Returns (|S| image, |C| image, features). Rows take the max over the features they contain."""
    a_lo, a_hi = float(alpha_edges[0]), float(alpha_edges[-1])
    feats = features(proc, f, conj, (a_lo, a_hi), alias)
    nrow = len(alpha_edges) - 1
    S_img = torch.zeros(nrow, len(f), dtype=torch.float64)
    C_img = torch.zeros_like(S_img)
    f_t = torch.as_tensor(f, dtype=torch.float64)
    for ft in feats:
        r = int(torch.searchsorted(alpha_edges, torch.tensor(ft.alpha, dtype=alpha_edges.dtype), right=True)) - 1
        if 0 <= r < nrow:
            in_fund = f_t.abs() + abs(ft.alpha) / 2 <= 0.5 + 1e-9
            S_img[r] = torch.maximum(S_img[r], torch.where(in_fund, ft.S.abs(), torch.zeros_like(S_img[r])))
            if ft.C is not None:
                C_img[r] = torch.maximum(C_img[r], ft.C.abs())
    return S_img, C_img, feats


def cyclic_cumulant(proc: Process, n: int, m: int, alpha: float, tol: float = 1e-7, steps: int = 64, taus=None):
    """Cyclic cumulant C_x^α(n, m; τ) of the sampled signal (Spooner): cumulants of independent
    terms add, so it is Σ over atoms of C_a(n, m)·g^{n−m}·g*^m·e^{i2πf₀(Σ_{nc}τ − Σ_cτ)} times the
    cyclic mean of the pulse product Σ_k Π_{r<n−m} p̃(t + τ_r − kT)·Π_{r≥n−m} p̃*(t + τ_r − kT) at
    β = α − (n−2m)f₀. `taus` is a length-n lag vector (None: zero lag). With T a small ratio of
    samples that mean is the DFT of one period of samples, exactly; otherwise (1/T)∫ (pulse product)
    ·e^{−i2πkt/T} dt, summed over every k/T ≡ β (mod 1). None outside the model (shared sources,
    jitter, untracked pulse, post-filtered or non-zero-lag phase noise)."""
    if taus is not None:
        taus = tuple(float(t) for t in taus)
        if len(taus) != n:
            raise ValueError(f"lag vector length {len(taus)} must equal cumulant order {n}")
        if all(t == 0.0 for t in taus):
            taus = None
    counts: dict[Any, int] = {}
    for a in proc.atoms:
        counts[a.src] = counts.get(a.src, 0) + 1
    if any(c > 1 for c in counts.values()) or any(a.jitter or a.tf is None for a in proc.atoms) \
            or any(not isinstance(proc.sources[a.src], Alphabet) for a in proc.atoms) \
            or any(post is not None for a in proc.atoms for _, post in a.pn) \
            or (taus is not None and any(a.pn for a in proc.atoms)):
        return None
    total = 0j
    for a in proc.atoms:
        if a.pn and n != 2 * m:          # e^{i(n−2m)φ(t)} wanders without bound: vanishes in the infinite-time limit
            continue
        alph = proc.sources[a.src]
        ca = alph.cumulant(n, n - m) if a.conj else alph.cumulant(n, m)
        if abs(ca) < 1e-12:
            continue
        beta = alpha - (n - 2 * m) * a.f0
        lo, hi = a.support
        tmin = min(taus) if taus is not None else 0.0
        tmax = max(taus) if taus is not None else 0.0
        lo_eff, hi_eff = lo - tmax, hi - tmin
        tau_phase = 1.0 + 0j
        if taus is not None:
            dtau = sum(taus[: n - m]) - sum(taus[n - m:])
            tau_phase = complex(torch.exp(1j * TAU * torch.frac(torch.tensor(a.f0 * dtau, dtype=torch.float64))))
        per = _period(a.T, 1) if math.isfinite(lo) and math.isfinite(hi) else None
        if per is not None:                                # the sampled pulse product, one period
            _, L = per
            if abs(beta * L - round(beta * L)) > tol * L:
                continue
            t = torch.arange(L, dtype=torch.float64)
            k = torch.arange(math.floor(-hi_eff / a.T) - 1, math.ceil((L - lo_eff) / a.T) + 2).double()
            base = t[:, None] - k[None, :] * a.T
            if taus is None:
                p = a.tf(base).to(torch.complex128)
                prod = p ** (n - m) * p.conj() ** m
            else:
                prod = torch.ones_like(base, dtype=torch.complex128)
                for r, tau in enumerate(taus):
                    pr = a.tf(base + tau).to(torch.complex128)
                    prod = prod * (pr if r < n - m else pr.conj())
            mean = (prod.sum(1) * torch.exp(-1j * TAU * torch.frac(beta * t))).mean()
        else:
            if not (math.isfinite(lo_eff) and math.isfinite(hi_eff)):
                lo_eff, hi_eff = -24 * a.T - tmax, 24 * a.T - tmin
            dt = min(a.T / steps, 0.1)
            t = torch.arange(lo_eff, hi_eff, dt, dtype=torch.float64)
            if taus is None:
                pt = a.tf(t).to(torch.complex128)
                pw = pt ** (n - m) * pt.conj() ** m
            else:
                pw = torch.ones_like(t, dtype=torch.complex128)
                for r, tau in enumerate(taus):
                    pr = a.tf(t + tau).to(torch.complex128)
                    pw = pw * (pr if r < n - m else pr.conj())
            mean = 0j
            r0 = round(-beta)
            for r in range(r0 - 8, r0 + 9):                 # every continuous harmonic landing on β
                k = (beta + r) * a.T
                if abs(k - round(k)) <= tol * max(1.0, a.T):
                    mean += complex((pw * torch.exp(-1j * TAU * round(k) * t / a.T)).sum()) * dt / a.T
        total += ca * a.g ** (n - m) * a.g.conjugate() ** m * tau_phase * complex(mean)
    return total
