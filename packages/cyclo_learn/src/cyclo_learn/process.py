"""Processes: signals as functions of continuous time, composed with operators.

A `Process` is two things kept in lock-step:

  1. a function of time  t ↦ x(t)  (float64 times in samples → complex128 values), so a signal
     can be rendered over *any* window of the infinite time series — the FOT view;
  2. a list of `Atom`s, the PAM trains  g·e^{i2πf₀t}·Σ_k b_k·p̃(t − kT)  it is built from, plus
     additive `Tone`s and a white-noise level. This is everything Gardner's formula needs to
     predict the spectral correlation exactly (see `cyclo.theory`).

Every operator (mix, delay, filter, conj, timescale, vibrate, +, ×) transforms both views, so
theory and waveform can never drift apart. Operators that leave the almost-cyclostationary world
(a general time warp) simply mark the process `exact=False`.
"""
import cmath
import math
from dataclasses import dataclass, replace
from typing import Any, Callable

import torch

from ._util import TAU, bessel_j, cis_cycles
from .alphabets import Alphabet
from .pulses import Pulse
from .rng import Stream, Wiener, seed_of


def _pn_push(pn: tuple, pre, base, pid: int, linewidth: float) -> dict:
    "Append a phase-noise oscillator to a component's stage list (shared by Atom and Tone)."
    if not pn:
        return dict(pre=base, pn=((((pid, 1, linewidth),), None),))
    *head, (noises, post) = pn
    if post is not None:
        return dict(pn=(*pn, (((pid, 1, linewidth),), None)))
    d = {k: [e, w] for k, e, w in noises}
    d.setdefault(pid, [0, linewidth])[0] += 1
    return dict(pn=(*head, (tuple((k, e, w) for k, (e, w) in d.items()), None)))


def _pn_map(pn: tuple, fn, exp: int = 1, beta: float = 1.0) -> tuple:
    "Transform every phase-noise stage's post-filter, exponents, and linewidths (shared by Atom and Tone)."
    return tuple((tuple((k, exp * e, beta * w) for k, e, w in noises), None if post is None else fn(post))
                 for noises, post in pn)


def _rf_response(taps, offset: float = 0.0):
    "Frequency response Σ_i h_i·e^{−i2π(ν + offset)d_i} of an LTI tap list."
    return lambda nu: sum(h * torch.exp(-1j * TAU * (nu + offset) * d) for d, h in taps)


# ---------------------------------------------------------------------------- atoms & tones
@dataclass(frozen=True)
class Atom:
    """One PAM train  g·e^{i2πf₀t}·Σ_k b_k·p̃(t − kT − ε_k),  b_k = a_k (or a_k* if conj).

    Atoms sharing `src` use the same symbol sequence (their features interfere); atoms with
    different sources are independent (their features simply add)."""
    src: int
    T: float
    ft: Callable              # P̃(ν): baseband pulse spectrum, timing + LTI channel folded in
    tf: Callable | None       # p̃(t): the same pulse in time (None if not tracked)
    f0: float = 0.0
    g: complex = 1 + 0j
    conj: bool = False
    jitter: float = 0.0       # std of i.i.d. Gaussian timing jitter ε_k (samples)
    tag: str = ""
    support: tuple = (-math.inf, math.inf)   # where p̃(t) lives
    stream: int = 0           # which symbol sequence of the source (Laurent pseudo-symbols, …)
    side: tuple = ()          # ((P, m), …): this atom is Bessel branch m of a period-P warp
    share: float = 1.0        # the fraction of its parent's energy it carries (for truncation only)
    pre: Callable | None = None   # P̃ before the first phase noise
    pn: tuple = ()            # phase-noise stages ((noises, post), …): noises = ((id, exponent, β), …),
                              # post = the filter applied after that stage (None: nothing yet)

    def _then(self, H):
        "ft·H — and, under phase noise, H joins the latest stage's post-filter."
        ft, out = self.ft, {}
        out["ft"] = lambda nu: ft(nu) * H(nu)
        if self.pn:
            *head, (noises, post) = self.pn
            out["pn"] = (*head, (noises, H if post is None else (lambda nu: post(nu) * H(nu))))
        return out

    def _map(self, fn, exp=1, beta=1.0):
        "Apply a spectral change of variable to pre and every post; scale exponents and linewidths."
        if not self.pn:
            return {}
        return dict(pre=fn(self.pre), pn=_pn_map(self.pn, fn, exp, beta))

    def mix(self, f, phase=0.0):
        return replace(self, f0=self.f0 + f, g=self.g * cmath.exp(1j * phase))

    def scale(self, c):
        return replace(self, g=self.g * c)

    def delay(self, d):
        tf = self.tf
        return replace(self, g=self.g * cmath.exp(-1j * TAU * self.f0 * d),
                       **self._then(lambda nu: torch.exp(-1j * TAU * nu * d)),
                       tf=None if tf is None else (lambda t: tf(t - d)),
                       support=(self.support[0] + d, self.support[1] + d))

    def filter(self, taps):
        "Pass through Σ_i h_i·δ(t − d_i) (applied at RF, i.e. with this atom's carrier)."
        tf, f0 = self.tf, self.f0
        H = _rf_response(taps, f0)
        ds = [d for d, _ in taps]
        return replace(self, **self._then(H),
                       tf=None if tf is None else
                       (lambda t: sum(h * cmath.exp(-1j * TAU * f0 * d) * tf(t - d) for d, h in taps)),
                       support=(self.support[0] + min(ds), self.support[1] + max(ds)))

    def conjugate(self):
        ft, tf = self.ft, self.tf
        flip = lambda h: (lambda nu: h(-nu).conj())
        return replace(self, conj=not self.conj, f0=-self.f0, g=self.g.conjugate(),
                       ft=flip(ft), tf=None if tf is None else (lambda t: tf(t).conj()),
                       side=tuple((P, -m) for P, m in self.side), **self._map(flip, exp=-1))

    def timescale(self, a):
        ft, tf = self.ft, self.tf
        out = replace(self, T=self.T / a, f0=self.f0 * a, jitter=self.jitter / a,
                      ft=lambda nu: ft(nu / a) / a, tf=None if tf is None else (lambda t: tf(a * t)),
                      support=(self.support[0] / a, self.support[1] / a),
                      side=tuple((P / a, m) for P, m in self.side),
                      **self._map(lambda h: (lambda nu: h(nu / a)), beta=a))
        if out.pre is not None:
            pre = out.pre
            out = replace(out, pre=lambda nu: pre(nu) / a)
        return out

    def phase_noise(self, pid, linewidth):
        "Multiply by e^{iφ}: a new stage, or — with no filter since the last one — the same stage."
        return replace(self, **_pn_push(self.pn, self.pre, self.ft, pid, linewidth))

    def branch(self, m, eps, period, phase=0.0, bank=None, share=1.0):
        "Branch m of the warp t ↦ t + ε·sin(2πt/P + φ): the filter J_m(2π(f₀+ν)ε), then a shift by m/P."
        ft, bank = self.ft, bank or BesselBank(abs(m), self.f0, eps)
        return replace(self, ft=lambda nu: ft(nu) * bank(m, nu),
                       tf=None, f0=self.f0 + m / period, g=self.g * cmath.exp(1j * m * phase),
                       side=self.side + ((period, m),), share=self.share * share,
                       support=(self.support[0] - abs(eps), self.support[1] + abs(eps)))


@dataclass(frozen=True)
class Tone:
    """An additive sine wave A·e^{i2πft}: the carrier of first-order cyclostationarity. Under phase
    noise it is a sine wave no more: `pre` is its amplitude before the first stage, and each stage's
    post-filter is a function of the offset δ from f."""
    f: float
    A: complex
    tag: str = ""
    pre: complex | None = None
    pn: tuple = ()

    def _then(self, H):                                       # H(ρ) at absolute frequency ρ
        out, f = {"A": self.A * complex(H(torch.tensor(self.f, dtype=torch.float64)))}, self.f
        if self.pn:
            *head, (noises, post) = self.pn
            Hd = lambda d: H(f + d)
            out["pn"] = (*head, (noises, Hd if post is None else (lambda d: post(d) * Hd(d))))
        return out

    def mix(self, f, phase=0.0):
        c = cmath.exp(1j * phase)
        return replace(self, f=self.f + f, A=self.A * c, pre=None if self.pre is None else self.pre * c)

    def scale(self, c):
        return replace(self, A=self.A * c, pre=None if self.pre is None else self.pre * c)

    def delay(self, d):
        return replace(self, **self._then(lambda r: torch.exp(-1j * TAU * r * d)))

    def filter(self, taps):
        return replace(self, **self._then(_rf_response(taps)))

    def conjugate(self):
        flip = lambda h: (lambda d: h(-d).conj())
        return replace(self, f=-self.f, A=self.A.conjugate(), pre=None if self.pre is None else self.pre.conjugate(),
                       pn=_pn_map(self.pn, flip, exp=-1))

    def timescale(self, a):
        return replace(self, f=self.f * a, pn=_pn_map(self.pn, lambda p: (lambda d, p=p: p(d / a)), beta=a))

    def phase_noise(self, pid, linewidth):
        return replace(self, **_pn_push(self.pn, self.pre, self.A, pid, linewidth))

    def branch(self, m, eps, period, phase=0.0):
        J = float(bessel_j(abs(m), TAU * self.f * eps)[abs(m)]) * (-1 if m < 0 and m % 2 else 1)
        return replace(self, f=self.f + m / period, A=self.A * J * cmath.exp(1j * m * phase),
                       tag=self.tag + (f"{m:+d}/P" if m else ""))


# ---------------------------------------------------------------------------- the process
class Process:
    """x(t) as a function of continuous time, plus what it is made of.

    Compose with + and ×, and with the chainable operators below, e.g.
        pam(bpsk, rrc, T).delay(3.2).mix(0.05) * 0.5 + tone(0.2)"""

    def __init__(self, fn, atoms=(), sources=None, tones=(), noise=0.0, exact=True, real=False, name=""):
        self.fn, self.atoms, self.tones = fn, tuple(atoms), tuple(tones)
        self.sources: dict[int, Any] = dict(sources or {})
        self.noise, self.exact, self.real, self.name = float(noise), exact, real, name

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        return self.fn(t)

    def _derive(self, fn, op=None, *, noise=None, exact=None, real=None):
        "New process with `fn`; `op` (name, args) is applied to every atom and tone."
        atoms, tones = self.atoms, self.tones
        if op is not None:
            name, *args = op
            atoms = tuple(getattr(a, name)(*args) for a in atoms)
            tones = tuple(getattr(z, name)(*args) for z in tones)
        return Process(fn, atoms, self.sources, tones,
                       self.noise if noise is None else noise,
                       self.exact if exact is None else exact,
                       self.real if real is None else real, self.name)

    # -- arithmetic ----------------------------------------------------------------------
    def __add__(self, o):
        if isinstance(o, (int, float)) and o == 0:
            return self
        for k in self.sources.keys() & o.sources.keys():   # one id, one source: shared on purpose (z + z*)
            if self.sources[k] is not o.sources[k] and self.sources[k] != o.sources[k]:
                raise ValueError(f"source id {k} names two different symbol sources")
        return Process(lambda t: self(t) + o(t), self.atoms + o.atoms, {**self.sources, **o.sources},
                       self.tones + o.tones, self.noise + o.noise, self.exact and o.exact,
                       self.real and o.real, " + ".join(n for n in (self.name, o.name) if n))

    __radd__ = __add__

    def __mul__(self, c):
        c = complex(c)
        return self._derive(lambda t: self(t) * c, ("scale", c), noise=self.noise * abs(c) ** 2,
                            real=self.real and c.imag == 0)

    __rmul__ = __mul__

    # -- operators -----------------------------------------------------------------------
    def mix(self, f: float, phase: float = 0.0):
        "Frequency shift by f (cycles/sample) with phase (radians): x(t)·e^{i(2πft+φ)}."
        if f == 0 and phase == 0:
            return self
        return self._derive(lambda t: self(t) * cis_cycles(f * t + phase / TAU), ("mix", f, phase), real=False)

    def delay(self, d: float):
        "x(t − d), d in (fractional) samples."
        if d == 0:
            return self
        return self._derive(lambda t: self(t - d), ("delay", d))

    def filter(self, taps):
        "LTI channel Σ_i h_i·x(t − d_i); taps = [(delay, complex gain), …]."
        taps = [(float(d), complex(h)) for d, h in taps]
        fn = lambda t: sum(h * self(t - d) for d, h in taps)
        return self._derive(fn, ("filter", taps), exact=self.exact and self.noise == 0,
                            real=self.real and all(h.imag == 0 for _, h in taps))

    def conj(self):
        return self._derive(lambda t: self(t).conj(), ("conjugate",))

    def timescale(self, a: float):
        "x(a·t): a constant Doppler compression (a > 1) or dilation (0 < a < 1)."
        if a <= 0 or not math.isfinite(a):
            raise ValueError(f"timescale factor must be positive and finite, not {a}")
        if a == 1:
            return self
        return self._derive(lambda t: self(a * t), ("timescale", a), exact=self.exact and self.noise == 0)

    def warp(self, psi: Callable):
        "x(ψ(t)) for an arbitrary time warp ψ. Generally not almost-cyclostationary any more."
        return self._derive(lambda t: self(psi(t)), exact=False)

    def vibrate(self, eps: float, period: float, phase: float = 0.0, tol: float = 1e-10, max_order: int = 40):
        """x(t + ε·sin(2πt/P + φ)): a periodic time warp — a vibrating platform, an oscillating Doppler.

        It is linear and periodically time-varying, so it keeps the process almost-cyclostationary.
        By Jacobi–Anger, e^{i2πρε·sin θ} = Σ_m J_m(2πρε)·e^{imθ} at every absolute frequency ρ: the
        warp is a bank of filters J_m(2πρε), each followed by a shift m/P. Each atom becomes its
        branches on the same symbol source, so every cycle frequency α grows Bessel sidebands
        α + n/P and the theory stays exact. If a branch bank of `max_order` cannot hold the warp
        (slow and deep: sidebands finer than any window) it is the plain warp, `exact=False`."""
        P = float(period)
        if P <= 0 or not math.isfinite(P):
            raise ValueError(f"vibration period must be positive and finite, not {period}")
        fn = lambda t: self(t + eps * torch.sin(TAU * torch.frac(t / P) + phase))
        if any(z.pn for z in self.atoms + self.tones):               # a warped Wiener phase: no longer Lorentzian
            return self._derive(fn, exact=False)
        orders = [_branch_order(a.ft, a.f0, eps, tol, max_order) for a in self.atoms]
        t_orders = [_branch_order(None, z.f, eps, tol, max_order) for z in self.tones]
        if eps == 0 or any(o is None for o in orders + t_orders):
            return self._derive(fn, exact=self.exact and eps == 0)
        atoms = tuple(a.branch(m, eps, P, phase, BesselBank(len(eta) - 1, a.f0, eps), eta[abs(m)])
                      for a, eta in zip(self.atoms, orders) for m in range(1 - len(eta), len(eta)))
        tones = tuple(z.branch(m, eps, P, phase) for z, eta in zip(self.tones, t_orders)
                      for m in range(1 - len(eta), len(eta)))
        return Process(fn, atoms, self.sources, tones, self.noise, self.exact and self.noise == 0,
                       self.real, self.name)

    def phase_noise(self, linewidth: float, *, seed: int, key: int = 7777):
        """x(t)·e^{iφ(t)} with φ a Wiener process, E[(φ(t+τ) − φ(t))²] = 2πβ|τ|: an oscillator of
        Lorentzian linewidth β (FWHM, cycles/sample). A lag product keeps e^{i(φ(t+τ/2) ∓ φ(t−τ/2))}:
        non-conjugate features see only the phase *difference*, E = e^{−πβ|τ|}, and survive smoothed
        by the Lorentzian; conjugate features and spectral lines see the phase itself, which wanders
        without bound, and vanish (in the fraction-of-time limit — a short record still shows them).

        Each (seed, key) is one oscillator; use a new key for an independent one. The same (seed, key)
        twice is the same path rescaled, √(β₂/β₁)·φ — possibly time-warped in between — which the
        theory does not track (`exact=False`)."""
        if linewidth <= 0:
            return self
        pid = seed_of(seed, key)
        w = Wiener(TAU * linewidth, seed, key)
        fn = lambda t: self(t) * torch.polar(torch.ones_like(t), w.at(t))
        zs = self.atoms + self.tones
        staged = any(z.pn and z.pn[-1][1] is not None for z in zs)       # a filter between two stages
        reused = any(k == pid for z in zs for noises, _ in z.pn for k, _, _ in noises)
        return Process(fn, tuple(a.phase_noise(pid, linewidth) for a in self.atoms), self.sources,
                       tuple(z.phase_noise(pid, linewidth) for z in self.tones), self.noise,
                       self.exact and not staged and not reused, False, self.name)

    def iq_imbalance(self, gain_db: float = 0.0, phase_deg: float = 0.0):
        "Receiver I/Q imbalance y = K₁x + K₂x*: lets a conjugate image leak in."
        g, ph = 10 ** (gain_db / 20), math.radians(phase_deg)
        k1, k2 = (1 + g * cmath.exp(-1j * ph)) / 2, (1 - g * cmath.exp(1j * ph)) / 2

        def fn(t):
            y = self(t)
            return k1 * y + k2 * y.conj()
        atoms = tuple(a.scale(k1) for a in self.atoms) + tuple(a.conjugate().scale(k2) for a in self.atoms)
        tones = tuple(z.scale(k1) for z in self.tones) + tuple(z.conjugate().scale(k2) for z in self.tones)
        return Process(fn, atoms, self.sources, tones, self.noise * (abs(k1) ** 2 + abs(k2) ** 2),
                       self.exact and (self.noise == 0 or k2 == 0), False, self.name)   # noise turns improper

    # -- rendering -----------------------------------------------------------------------
    def render(self, n: int, n0: int = 0, device=None, block: int = 1 << 14) -> torch.Tensor:
        "Samples x[n0 … n0+n−1] as complex64 on `device` (evaluated in float64 blocks on CPU)."
        t = torch.arange(n0, n0 + n, dtype=torch.float64)
        out = torch.cat([self.fn(t[i:i + block]).to(torch.complex128) for i in range(0, n, block)])
        return out.to(torch.complex64).to(device)

    def __repr__(self):
        return (f"Process({self.name or 'anonymous'}: {len(self.atoms)} atoms, {len(self.tones)} tones, "
                f"noise={self.noise:.3g}, exact={self.exact})")

    def _repr_html_(self):
        import html as _html
        name = _html.escape(self.name or "anonymous")
        return (f"<code>Process(<b>{name}</b>: {len(self.atoms)} atoms, {len(self.tones)} tones, "
                f"noise={self.noise:.3g}, exact={self.exact})</code>")


class BesselBank:
    """ν ↦ J_m(2π(f₀+ν)ε) for |m| ≤ M, shared by the branches of one atom: tabulated on a uniform
    ν-grid that grows to cover every request, and read back by cubic Hermite interpolation with
    the exact derivatives J_m′ = (J_{m−1} − J_{m+1})/2, so the error is ≤ (hc)⁴/384 ≈ 1e-12
    (c = 2πε). Evaluating the recurrence afresh for every call would be ~30× slower."""

    def __init__(self, M: int, f0: float, eps: float, hc: float = 4e-3, budget: int = 1 << 22):
        self.M, self.f0, self.c = M, f0, TAU * eps
        self.h = hc / max(abs(self.c), 1e-9)
        self.budget = budget
        self.lo: float = 0.0
        self.hi: float = 0.0
        self.J: torch.Tensor | None = None
        self.dJ: torch.Tensor | None = None

    def _cover(self, lo, hi):
        if self.J is not None and self.lo <= lo and hi <= self.hi:
            return
        if self.J is not None:
            lo, hi = min(lo, self.lo), max(hi, self.hi)
        lo, hi = lo - 0.25, hi + 0.25                                 # room to grow
        n = int(math.ceil((hi - lo) / self.h)) + 2
        if n * (self.M + 2) > self.budget:                           # too fine: coarsen gracefully
            self.h = (hi - lo) / (self.budget // (self.M + 2) - 2)
            n = int(math.ceil((hi - lo) / self.h)) + 2
        nu = lo + self.h * torch.arange(n, dtype=torch.float64)
        J = bessel_j(self.M + 1, self.c * (nu + self.f0))
        dJ = torch.cat([-J[1:2], (J[:-2] - J[2:]) / 2]) * (self.c * self.h)   # d/dν, scaled by h
        self.lo, self.hi, self.J, self.dJ = lo, lo + (n - 1) * self.h, J[:-1], dJ

    def __call__(self, m: int, nu: torch.Tensor) -> torch.Tensor:
        nu = torch.as_tensor(nu, dtype=torch.float64)
        self._cover(float(nu.min()), float(nu.max()))
        assert self.J is not None and self.dJ is not None
        M = abs(m)
        x = (nu - self.lo) / self.h
        i = x.floor().long().clamp(0, self.J.shape[1] - 2)
        t = x - i
        t2, t3 = t * t, t * t * t
        J, dJ = self.J[M], self.dJ[M]
        v = ((2 * t3 - 3 * t2 + 1) * J[i] + (t3 - 2 * t2 + t) * dJ[i]
             + (3 * t2 - 2 * t3) * J[i + 1] + (t3 - t2) * dJ[i + 1])
        return -v if m < 0 and M % 2 else v                          # J_{−m} = (−1)^m·J_m


def _branch_order(ft, f0, eps, tol, max_order):
    """The energy share η_m of each branch 0…M, for the fewest branches M with Σ_{|m|>M} η_m < tol,
    where η_m = ⟨J_m(2π(f₀+ν)ε)²⟩ over the spectrum |P̃(ν)|² (a tone if ft is None); None if more
    than `max_order` would be needed."""
    if ft is None:
        z, e = torch.tensor([TAU * f0 * eps], dtype=torch.float64), torch.ones(1, dtype=torch.float64)
    else:
        nu = torch.linspace(-3, 3, 24001, dtype=torch.float64)
        e = ft(nu).abs() ** 2
        keep = e > 1e-16 * e.max()
        nu, e = nu[keep], e[keep] / e[keep].sum()
        z = TAU * (nu + f0) * eps
    if float((e * z ** 2).sum()) / 2 > max_order ** 2:           # Σ_m m²·J_m(z)² = z²/2: rms order
        return None
    eta = bessel_j(max_order, z) ** 2 @ e
    held = torch.cat([eta[:1], eta[:1] + 2 * torch.cumsum(eta[1:], 0)])   # energy within |m| ≤ M
    ok = torch.nonzero(1 - held <= tol).flatten()
    return eta[:int(ok[0]) + 1].tolist() if len(ok) else None


# ---------------------------------------------------------------------------- primitives
def pam_train(t: torch.Tensor, T: float, pulse: Pulse, symbols, jitter: Stream | None = None,
              jmax: float = 0.0) -> torch.Tensor:
    """Σ_k a_k·p(t − kT − ε_k) evaluated exactly at arbitrary times t (no resampling filters:
    any rate, any fractional timing, any time warp). Symbols may be vectors (a pulse *bank*)."""
    lo, hi = pulse.lo - jmax, pulse.hi + jmax
    kmax = torch.floor((t - lo) / T).long()                    # last k with t − kT ≥ lo
    J = int(math.ceil((hi - lo) / T)) + 1
    k = kmax[:, None] - torch.arange(J)                        # (n, J) candidate symbols
    k0, k1 = int(k.min()), int(k.max()) + 1
    tau = t[:, None] - k.to(torch.float64) * T                  # (int64 × float would be float32!)
    if jitter is not None:
        tau = tau - jitter.get(k0, k1)[k - k0]
    a = symbols.get(k0, k1)[k - k0]                            # (n, J, *bank)
    p = pulse.time(tau)                                        # (n, J, *bank)
    return (a * p).flatten(1).sum(1)


def source_id(key: int, sub: int = 0) -> int:
    return key * 65536 + sub


def pam(alph: Alphabet, pulse: Pulse, T: float, *, key: int, seed: int, sub: int = 0,
        jitter: float = 0.0, tag: str = "") -> Process:
    """The atom of the toolbox: an i.i.d. symbol stream through a pulse, Σ_k a_k·p(t − kT).
    A pulse *bank* (e.g. OFDM subcarriers) yields one independent atom per member."""
    members = getattr(pulse, "members", None)
    if members is None:
        sym = Stream(alph.draw, seed, source_id(key, sub))
        srcs = [source_id(key, sub)]
        atoms = [Atom(srcs[0], T, pulse.freq, pulse.time, jitter=jitter, tag=tag, support=(pulse.lo, pulse.hi))]
    else:
        M = len(members)
        sym = Stream(lambda g, n: alph.draw(g, n * M).reshape(n, M), seed, source_id(key, sub), chunk=256)
        srcs = [source_id(key, sub + 1 + m) for m in range(M)]
        atoms = [Atom(s, T, p.freq, p.time, tag=tag, support=(p.lo, p.hi)) for s, p in zip(srcs, members)]
    jit = None
    if jitter > 0:
        jit = Stream(lambda g, n: (jitter * torch.randn(n, generator=g, dtype=torch.float64)).clamp(-4 * jitter, 4 * jitter),
                     seed, source_id(key, sub + 50000))
    fn = lambda t: pam_train(t, T, pulse, sym, jit, 4 * jitter)
    return Process(fn, atoms, {s: alph for s in srcs}, real=alph.real and pulse.real, name=tag)


def const(c: complex = 1.0, tag: str = "") -> Process:
    "A constant — mix it to get a carrier (a Tone at f = 0 before mixing)."
    c = complex(c)
    return Process(lambda t: torch.full(t.shape, c, dtype=torch.complex128), tones=[Tone(0.0, c, tag)],
                   real=c.imag == 0, name=tag)


def awgn(power: float, *, seed: int, key: int = 9999) -> Process:
    "Circular complex white Gaussian noise of total power `power` (PSD = power, fs = 1)."
    s = math.sqrt(power)
    st = Stream(lambda g, n: torch.randn(n, generator=g, dtype=torch.complex128), seed, key, chunk=8192)

    def fn(t):
        k = torch.round(t).long()
        k0 = int(k.min())
        return s * st.get(k0, int(k.max()) + 1)[k - k0]
    return Process(fn, noise=power, name="noise")


ZERO = Process(lambda t: torch.zeros(t.shape, dtype=torch.complex128), real=True)
