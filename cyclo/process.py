"""Processes: signals as functions of continuous time, composed with operators.

A `Process` is two things kept in lock-step:

  1. a function of time  t ↦ x(t)  (float64 times in samples → complex128 values), so a signal
     can be rendered over *any* window of the infinite time series — the FOT view;
  2. a list of `Atom`s, the PAM trains  g·e^{i2πf₀t}·Σ_k b_k·p̃(t − kT)  it is built from, plus
     additive `Tone`s and a white-noise level. This is everything Gardner's formula needs to
     predict the spectral correlation exactly (see `cyclo.theory`).

Every operator (mix, delay, filter, conj, timescale, +, ×) transforms both views, so theory and
waveform can never drift apart. Operators that leave the almost-cyclostationary world (a
non-linear time warp) simply mark the process `exact=False`.
"""
import cmath
import math
from dataclasses import dataclass, replace
from typing import Callable

import torch

from ._util import TAU, cis_cycles
from .alphabets import Alphabet
from .pulses import Pulse
from .rng import Stream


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

    def mix(self, f, phase=0.0):
        return replace(self, f0=self.f0 + f, g=self.g * cmath.exp(1j * phase))

    def scale(self, c):
        return replace(self, g=self.g * c)

    def delay(self, d):
        ft, tf = self.ft, self.tf
        return replace(self, g=self.g * cmath.exp(-1j * TAU * self.f0 * d),
                       ft=lambda nu: ft(nu) * torch.exp(-1j * TAU * nu * d),
                       tf=None if tf is None else (lambda t: tf(t - d)),
                       support=(self.support[0] + d, self.support[1] + d))

    def filter(self, taps):
        "Pass through Σ_i h_i·δ(t − d_i) (applied at RF, i.e. with this atom's carrier)."
        ft, tf, f0 = self.ft, self.tf, self.f0
        H = lambda nu: sum(h * torch.exp(-1j * TAU * (nu + f0) * d) for d, h in taps)
        ds = [d for d, _ in taps]
        return replace(self, ft=lambda nu: ft(nu) * H(nu),
                       tf=None if tf is None else
                       (lambda t: sum(h * cmath.exp(-1j * TAU * f0 * d) * tf(t - d) for d, h in taps)),
                       support=(self.support[0] + min(ds), self.support[1] + max(ds)))

    def conjugate(self):
        ft, tf = self.ft, self.tf
        return replace(self, conj=not self.conj, f0=-self.f0, g=self.g.conjugate(),
                       ft=lambda nu: ft(-nu).conj(), tf=None if tf is None else (lambda t: tf(t).conj()))

    def timescale(self, a):
        ft, tf = self.ft, self.tf
        return replace(self, T=self.T / a, f0=self.f0 * a, jitter=self.jitter / a,
                       ft=lambda nu: ft(nu / a) / a, tf=None if tf is None else (lambda t: tf(a * t)),
                       support=(self.support[0] / a, self.support[1] / a))


@dataclass(frozen=True)
class Tone:
    "An additive sine wave A·e^{i2πft}: the carrier of first-order cyclostationarity."
    f: float
    A: complex
    tag: str = ""

    def mix(self, f, phase=0.0):
        return replace(self, f=self.f + f, A=self.A * cmath.exp(1j * phase))

    def scale(self, c):
        return replace(self, A=self.A * c)

    def delay(self, d):
        return replace(self, A=self.A * cmath.exp(-1j * TAU * self.f * d))

    def filter(self, taps):
        return replace(self, A=self.A * sum(h * cmath.exp(-1j * TAU * self.f * d) for d, h in taps))

    def conjugate(self):
        return replace(self, f=-self.f, A=self.A.conjugate())

    def timescale(self, a):
        return replace(self, f=self.f * a)


# ---------------------------------------------------------------------------- the process
class Process:
    """x(t) as a function of continuous time, plus what it is made of.

    Compose with + and ×, and with the chainable operators below, e.g.
        pam(bpsk, rrc, T).delay(3.2).mix(0.05) * 0.5 + tone(0.2)"""

    def __init__(self, fn, atoms=(), sources=None, tones=(), noise=0.0, exact=True, real=False, name=""):
        self.fn, self.atoms, self.tones = fn, tuple(atoms), tuple(tones)
        self.sources: dict[int, Alphabet] = dict(sources or {})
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
        "x(a·t): a constant Doppler compression (a > 1) or dilation (a < 1)."
        if a == 1:
            return self
        return self._derive(lambda t: self(a * t), ("timescale", a), exact=self.exact and self.noise == 0)

    def warp(self, psi: Callable):
        "x(ψ(t)) for an arbitrary time warp ψ. Generally not almost-cyclostationary any more."
        return self._derive(lambda t: self(psi(t)), exact=False)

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
                       self.exact, False, self.name)

    # -- rendering -----------------------------------------------------------------------
    def render(self, n: int, n0: int = 0, device=None, block: int = 1 << 14) -> torch.Tensor:
        "Samples x[n0 … n0+n−1] as complex64 on `device` (evaluated in float64 blocks on CPU)."
        t = torch.arange(n0, n0 + n, dtype=torch.float64)
        out = torch.cat([self.fn(t[i:i + block]).to(torch.complex128) for i in range(0, n, block)])
        return out.to(torch.complex64).to(device)

    def __repr__(self):
        return (f"Process({self.name or 'anonymous'}: {len(self.atoms)} atoms, {len(self.tones)} tones, "
                f"noise={self.noise:.3g}, exact={self.exact})")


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
