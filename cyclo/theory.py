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
scaling or I/Q imbalance. Sampling is handled exactly by the cycle/frequency aliasing sum

    S_d^α(f) = Σ_{r,q} S^{α+r}(f + q − r/2).
"""
import math
from dataclasses import dataclass

import torch

from fractions import Fraction

from ._util import TAU
from .alphabets import Alphabet
from .process import Process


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
    by_src = {}
    for a in proc.atoms:
        by_src.setdefault(a.src, []).append(a)
    for atoms in by_src.values():
        for ai in atoms:
            for aj in atoms:
                yield ai, aj


def _wrap(f):
    return (f + 0.5) % 1.0 - 0.5


_LEAK_CACHE = {}


def _alias_order(a) -> int:
    """How many cycle-aliases r this atom needs: 0 if it is bandlimited inside (−½, ½), 1 if a
    little energy leaks out, 16 for slowly-decaying spectra (rect pulses: the alias sum over r
    falls off only like 1/r)."""
    key = a  # atoms are hashable; holding the key keeps the cache entry valid
    if len(_LEAK_CACHE) > 4096:
        _LEAK_CACHE.clear()
    if key not in _LEAK_CACHE:
        nu = torch.linspace(-3, 3, 24001, dtype=torch.float64)
        e = a.ft(nu).abs() ** 2
        out = a.share * float((e * ((nu + a.f0).abs() >= 0.5)).sum() / e.sum())   # absolute leakage
        _LEAK_CACHE[key] = 0 if out < 1e-7 else 1 if out < 1e-2 else 16
    return _LEAK_CACHE[key]


def _q_set(r, R):
    "Frequency aliases q for cycle alias r (the full square: slow spectra matter even in nulls)."
    return range(-R, R + 1)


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


def _accumulate(proc, conj, lo, hi, f, alias=1, tol=1e-7):
    "Σ over atom pairs and aliases of S^α(f), for every cycle frequency α ∈ [lo, hi]."
    keys, alphas, rows, names = [], [], [], []
    for ai, aj in _pairs(proc):
        T, src = ai.T, proc.sources[ai.src]
        if abs(ai.T - aj.T) > 1e-9 * T:
            continue
        sigma = ai.jitter
        Q, lags, Cm, Mm = _stats(src, ai, aj, conj)
        live = (Cm.abs().amax(1) > 1e-15) | (Mm.abs() > 1e-15)          # harmonics m carrying anything
        if not bool(live.any()):
            continue
        D = ai.f0 + aj.f0 if conj else ai.f0 - aj.f0
        G = ai.g * (aj.g if conj else aj.g.conjugate()) / T
        A = min(alias, 1) * max(_alias_order(ai), _alias_order(aj)) if alias else 0
        sgn = 1 if conj else -1
        for r in range(-A, A + 1):
            h_lo = math.ceil((lo + r - D) * Q * T - 1e-9)
            h_hi = math.floor((hi + r - D) * Q * T + 1e-9)
            if h_hi < h_lo:
                continue
            hs = torch.arange(h_lo, h_hi + 1)
            hs = hs[live[hs % Q]]
            if not len(hs):
                continue
            beta = (hs.double() / (Q * T))[:, None]
            Ch, Mh = Cm[hs % Q], Mm[hs % Q][:, None]
            S = 0
            for q in _q_set(r, A):
                nu = (f + q - r / 2)[None, :]
                if conj:
                    u1 = nu - (ai.f0 - aj.f0) / 2 + beta / 2
                    u2 = beta / 2 - nu + (ai.f0 - aj.f0) / 2
                    p = ai.ft(u1) * aj.ft(u2)
                else:
                    u1 = nu - (ai.f0 + aj.f0) / 2 + beta / 2
                    u2 = nu - (ai.f0 + aj.f0) / 2 - beta / 2
                    p = ai.ft(u1) * aj.ft(u2).conj()
                both = _phi(u1, sigma) * _phi(u2, sigma)                  # independent jitters (k ≠ k′)
                core = Mh * (_phi(beta, sigma) - both)
                for i, l in enumerate(lags.tolist()):
                    w = _phi(beta, sigma) if l == 0 else both
                    e = 1.0 if l == 0 else torch.exp(sgn * 2j * math.pi * u2 * (l * T))
                    core = core + Ch[:, i:i + 1] * e * w
                S = S + G * p * core
            a_d = D + hs.double() / (Q * T) - r
            keys.append(torch.round(a_d / tol).long())
            alphas.append(a_d)
            rows.append(S)
            names += [(_label(ai, aj, h, Q, conj) + (f"{-r:+d}" if r else ""), r == 0) for h in hs.tolist()]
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
    grid = torch.arange(n, dtype=torch.float64) / n - 0.5
    S = psd(proc, grid, alias)

    def ev(f):
        x = (_wrap(torch.as_tensor(f, dtype=torch.float64)) + 0.5) * n
        i0 = torch.floor(x).long() % n
        w = x - torch.floor(x)
        return S[i0] * (1 - w) + S[(i0 + 1) % n] * w
    return ev


def features(proc: Process, f: torch.Tensor, conj: bool = False, alpha_range=(0.0, 1.0),
             alias: int = 1, min_strength: float = 1e-4, coherence: bool = True) -> list[Feature]:
    """Every cycle frequency α in `alpha_range` with its S^α(f) and C^α(f) on the grid `f`.
    The non-conjugate α = 0 'feature' is the PSD (included only if 0 is in range)."""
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
        if coherence:
            f1, f2 = f + a / 2, (a / 2 - f) if conj else (f - a / 2)
            den = torch.sqrt(S0(f1) * S0(f2))
            floor = 1e-4 * S0(f).max()
            C = torch.where(den > floor, S / den.clamp(min=1e-30), torch.zeros_like(S))
            C = torch.where(f.abs() + abs(a) / 2 <= 0.5 + 1e-9, C, torch.zeros_like(C))
        strength = float(C.abs().max()) if C is not None else float(S.abs().max())
        if strength >= min_strength or (not conj and abs(a) < 1e-9):
            out.append(Feature(a, conj, S, C, label, strength))
    return out


def lines(proc: Process, tol: float = 1e-9) -> list[tuple[float, complex, str]]:
    "First-order features: additive sine waves (tones, plus spectral lines of non-zero-mean symbols)."
    acc = {}

    def add(fr, A, tag):
        fr = float(_wrap(torch.tensor(fr, dtype=torch.float64)))
        key = round(fr / tol)
        if key in acc:
            acc[key][1] += A
        else:
            acc[key] = [fr, A, tag]
    for z in proc.tones:
        add(z.f, z.A, z.tag or "tone")
    for a in proc.atoms:
        mu = proc.sources[a.src].mean_of(a.stream, a.conj)              # E[b_k] over one period
        if float(mu.abs().max()) < 1e-12:
            continue
        Q = len(mu)
        K = int(1.5 * a.T * Q) + 1
        hs = torch.arange(-K, K + 1)
        beta = hs.double() / (Q * a.T)
        muh = (mu[None, :] * torch.exp(-2j * math.pi * hs[:, None].double() * torch.arange(Q)[None, :] / Q)).sum(1) / Q
        amps = a.g * muh * a.ft(beta) * _phi(beta, a.jitter) / a.T
        for h, A in zip(hs.tolist(), amps.tolist()):
            if abs(A) > 1e-9:
                add(a.f0 + h / (Q * a.T), A, (a.tag + "·" if a.tag else "") + (_harm(h, Q, False) + " line" if h else "DC line"))
    return [tuple(v) for v in acc.values() if abs(v[1]) > 1e-6]


def plane(proc: Process, alpha_edges: torch.Tensor, f: torch.Tensor, conj: bool = False, alias: int = 1):
    """Theory rendered onto a display grid: rows are α-bins (edges), columns the f grid.
    Returns (|S| image, |C| image, features). Rows take the max over the features they contain."""
    a_lo, a_hi = float(alpha_edges[0]), float(alpha_edges[-1])
    feats = features(proc, f, conj, (a_lo, a_hi), alias)
    nrow = len(alpha_edges) - 1
    S_img = torch.zeros(nrow, len(f), dtype=torch.float64)
    C_img = torch.zeros_like(S_img)
    for ft in feats:
        r = int(torch.searchsorted(alpha_edges, torch.tensor(ft.alpha, dtype=alpha_edges.dtype), right=True)) - 1
        if 0 <= r < nrow:
            S_img[r] = torch.maximum(S_img[r], ft.S.abs())
            if ft.C is not None:
                C_img[r] = torch.maximum(C_img[r], ft.C.abs())
    return S_img, C_img, feats


def cyclic_cumulant(proc: Process, n: int, m: int, alpha: float, tol: float = 1e-7, steps: int = 64):
    """Zero-lag cyclic cumulant C_x^α(n,m) (Spooner): for each atom whose cycle-frequency set
    (n−2m)f₀ + k/T contains α,  C_a(n,m)·g^{n−m}·g*^m·(1/T)∫ p̃^{n−m}·p̃*^m·e^{−i2πkt/T} dt.
    Returns None when the process is outside the model (shared sources, jitter, untracked pulse)."""
    counts = {}
    for a in proc.atoms:
        counts[a.src] = counts.get(a.src, 0) + 1
    if any(c > 1 for c in counts.values()) or any(a.jitter or a.tf is None for a in proc.atoms) \
            or any(not isinstance(proc.sources[a.src], Alphabet) for a in proc.atoms):
        return None
    total = 0j
    for a in proc.atoms:
        cyc = (n - 2 * m) * a.f0
        k = (alpha - cyc) * a.T
        if abs(k - round(k)) > tol * max(1.0, a.T):
            continue
        k = round(k)
        alph = proc.sources[a.src]
        ca = alph.cumulant(n, n - m) if a.conj else alph.cumulant(n, m)
        if abs(ca) < 1e-12:
            continue
        lo, hi = a.support
        if not (math.isfinite(lo) and math.isfinite(hi)):
            lo, hi = -24 * a.T, 24 * a.T
        dt = min(a.T / steps, 0.1)
        t = torch.arange(lo, hi, dt, dtype=torch.float64)
        p = a.tf(t).to(torch.complex128)
        integ = (p ** (n - m) * p.conj() ** m * torch.exp(-1j * TAU * k * t / a.T)).sum() * dt
        total += ca * a.g ** (n - m) * a.g.conjugate() ** m * complex(integ) / a.T
    return total
