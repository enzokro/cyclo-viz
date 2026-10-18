"""Pulses: a continuous-time shape p(t) *and* its Fourier transform P(f), as one object.

Every linear modulation in `cyclo` is a train of pulses, and Gardner's spectral-correlation
formula for such a train needs only P(f). Keeping both views together is what lets the
toolbox render a signal in time *and* predict its spectral correlation exactly.

Conventions: t in samples, f in cycles/sample, support [lo, hi) (time() is zero outside),
and every pulse normalised to energy T (∫|p|²dt = T) so unit-variance symbols give unit power.
"""
import cmath
import math

import torch

from ._util import TAU


def _f64(t):
    return torch.as_tensor(t, dtype=torch.float64)


def _taper(x: torch.Tensor, span: float, frac: float = 0.3) -> torch.Tensor:
    "Cosine taper on the outer `frac` of |x| ≤ span (softens truncation of infinite pulses)."
    a = span * (1 - frac)
    r = ((x.abs() - a) / (span - a)).clamp(0, 1)
    return 0.5 * (1 + torch.cos(math.pi * r)) * (x.abs() < span)


def rc_shape(nu: torch.Tensor, beta: float) -> torch.Tensor:
    "Raised-cosine spectrum shape vs. normalised frequency ν = fT (1 in the passband)."
    a = nu.abs()
    lo, hi = (1 - beta) / 2, (1 + beta) / 2
    if beta == 0:
        return (a < 0.5).to(torch.float64)
    mid = 0.5 * (1 + torch.cos(math.pi / beta * (a - lo)))
    return torch.where(a <= lo, torch.ones_like(a), torch.where(a <= hi, mid, torch.zeros_like(a)))


class Pulse:
    "Base class. Subclasses set T, lo, hi and implement time(t) and freq(f)."
    T: float
    lo: float
    hi: float

    def time(self, t: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def freq(self, f: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    def real(self) -> bool:
        return True

    def __repr__(self):
        args = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in vars(self).items() if not k.startswith("_") and k not in ("lo", "hi"))
        return f"{type(self).__name__}({args})"


def numeric_ft(p: Pulse, per_T: int = 64, oversample: int = 32):
    """P(f) of the pulse *as generated* (truncated and tapered), from finely sampled, zero-padded FFTs.
    Theory built on this matches the waveform exactly — even where an ideal formula would not (a
    truncated 'ideal' sinc still has a sliver of excess bandwidth).

    Sampling at dt aliases the spectrum's tails, an O(dt²) error where p has kinks (Laurent's CPM
    pulses); sampling at dt/2 too and Richardson-combining (4·X_{dt/2} − X_dt)/3 cancels it. The
    table is read back by cubic Hermite interpolation with the exact derivative dP/df (the FFT of
    −i2πt·p): with ω = 2π·support·step the error is ≲ ω⁴/384 ≈ 4e-6 at 32× padding. (Linear
    interpolation at 8×, as before, erred by ~2% on short pulses.)"""
    def table(dt, M):
        t = torch.arange(p.lo, p.hi, dt, dtype=torch.float64)
        x = p.time(t).to(torch.complex128)
        grid = (torch.arange(M, dtype=torch.float64) - M // 2) / (M * dt)
        ref = torch.exp(-1j * TAU * grid * float(t[0]))                   # time origin at t[0]
        X = torch.fft.fftshift(torch.fft.fft(x, M)) * dt * ref
        dX = torch.fft.fftshift(torch.fft.fft(-1j * TAU * (t - t[0]) * x, M)) * dt * ref - 1j * TAU * float(t[0]) * X
        return grid, X, dX

    dt = p.T / per_T
    M = 1 << int(math.ceil(math.log2((p.hi - p.lo) / dt * oversample)))
    grid, X1, D1 = table(dt, M)
    _, X2, D2 = table(dt / 2, 2 * M)                                       # same step, twice the span
    X, dX = (4 * X2[M // 2: M // 2 + M] - X1) / 3, (4 * D2[M // 2: M // 2 + M] - D1) / 3
    step, f0 = 1 / (M * dt), float(grid[0])
    dX = dX * step                                                         # per grid step

    def ev(f):
        f = _f64(f)
        u = (f - f0) / step
        i = torch.floor(u).long().clamp(0, M - 2)
        w = (u - i).clamp(0, 1)
        w2, w3 = w * w, w * w * w
        v = ((2 * w3 - 3 * w2 + 1) * X[i] + (w3 - 2 * w2 + w) * dX[i]
             + (3 * w2 - 2 * w3) * X[i + 1] + (w3 - w2) * dX[i + 1])
        return torch.where((u >= 0) & (u <= M - 1), v, torch.zeros_like(v))
    return ev


class Truncated(Pulse):
    "An infinite pulse cut to ±span symbols: its spectrum is computed from what is generated."

    def freq(self, f):
        if getattr(self, "_ft", None) is None:
            self._ft = numeric_ft(self)
        return self._ft(f)

    def ideal_freq(self, f):
        "The textbook spectrum of the untruncated pulse."
        raise NotImplementedError


class Rect(Pulse):
    "Rectangle of width T centred on 0.  P(f) = T·sinc(fT)."

    def __init__(self, T):
        self.T, self.lo, self.hi = T, -T / 2, T / 2

    def time(self, t):
        return ((t >= self.lo) & (t < self.hi)).to(torch.float64)

    def freq(self, f):
        return (self.T * torch.sinc(_f64(f) * self.T)).to(torch.complex128)


class RootRaisedCosine(Truncated):
    "Root-raised-cosine with roll-off β (β = 0 is the ideal sinc), truncated to ±span symbols."

    def __init__(self, T, beta=0.35, span=8):
        self.T, self.beta, self.span = T, float(beta), span
        self.lo, self.hi = -span * T, span * T

    def time(self, t):
        b, x = self.beta, _f64(t) / self.T
        if b == 0:
            p = torch.sinc(x)
        else:
            sx = torch.where(x == 0, torch.ones_like(x), x)
            num = torch.sin(math.pi * x * (1 - b)) + 4 * b * x * torch.cos(math.pi * x * (1 + b))
            den = math.pi * sx * (1 - (4 * b * x) ** 2)
            sing = (4 * b * x).abs().sub(1).abs() < 1e-9
            den = torch.where(sing, torch.ones_like(den), den)
            p = num / den
            at_sing = b / math.sqrt(2) * ((1 + 2 / math.pi) * math.sin(math.pi / (4 * b))
                                          + (1 - 2 / math.pi) * math.cos(math.pi / (4 * b)))
            p = torch.where(sing, torch.full_like(p, at_sing), p)
            p = torch.where(x == 0, torch.full_like(p, 1 - b + 4 * b / math.pi), p)
        return p * _taper(x, self.span)

    def ideal_freq(self, f):
        return (self.T * torch.sqrt(rc_shape(_f64(f) * self.T, self.beta))).to(torch.complex128)


class RaisedCosine(Truncated):
    "Raised-cosine (Nyquist) pulse, energy-normalised to T."

    def __init__(self, T, beta=0.35, span=8):
        self.T, self.beta, self.span = T, float(beta), span
        self.lo, self.hi = -span * T, span * T
        self._k = 1 / math.sqrt(1 - self.beta / 4)

    def time(self, t):
        b, x = self.beta, _f64(t) / self.T
        if b == 0:
            p = torch.sinc(x)
        else:
            den = 1 - (2 * b * x) ** 2
            sing = den.abs() < 1e-9
            p = torch.sinc(x) * torch.cos(math.pi * b * x) / torch.where(sing, torch.ones_like(den), den)
            p = torch.where(sing, torch.full_like(p, math.pi / 4 * math.sin(math.pi / (2 * b)) / (math.pi / (2 * b))), p)
        return self._k * p * _taper(x, self.span)

    def ideal_freq(self, f):
        return (self._k * self.T * rc_shape(_f64(f) * self.T, self.beta)).to(torch.complex128)


class HalfSine(Pulse):
    "√2·cos(πt/T) on [−T/2, T/2): the MSK pulse (MSK = OQPSK with half-sine shaping)."

    def __init__(self, T):
        self.T, self.lo, self.hi = T, -T / 2, T / 2

    def time(self, t):
        t = _f64(t)
        return math.sqrt(2) * torch.cos(math.pi * t / self.T) * ((t >= self.lo) & (t < self.hi))

    def freq(self, f):
        u = 2 * _f64(f) * self.T
        den = 1 - u ** 2
        sing = den.abs() < 1e-9
        val = torch.cos(math.pi * u / 2) / torch.where(sing, torch.ones_like(den), den)
        val = torch.where(sing, torch.full_like(val, math.pi / 4), val)
        return (math.sqrt(2) * 2 * self.T / math.pi * val).to(torch.complex128)


class Gaussian(Truncated):
    "Gaussian pulse with bandwidth-time product BT (as in GMSK filters)."

    def __init__(self, T, bt=0.5, span=4):
        self.T, self.bt, self.span = T, float(bt), span
        self.lo, self.hi = -span * T, span * T
        self._s = T * math.sqrt(math.log(2)) / (TAU * bt)
        self._a = math.sqrt(T / (self._s * math.sqrt(math.pi)))

    def time(self, t):
        t = _f64(t)
        return self._a * torch.exp(-t ** 2 / (2 * self._s ** 2)) * ((t >= self.lo) & (t < self.hi))

    def ideal_freq(self, f):
        f = _f64(f)
        return (self._a * self._s * math.sqrt(TAU) * torch.exp(-2 * (math.pi * self._s * f) ** 2)).to(torch.complex128)


class Resonance(Pulse):
    """Damped real sinusoid e^{−at}·sin(2πf_r t), t ≥ 0: the impulse response of a structural
    resonance (a bearing fault 'rings' the machine once per impact). a = π·bandwidth."""

    def __init__(self, T, fr=0.25, bandwidth=0.02):
        self.T, self.fr, self.bandwidth = T, float(fr), float(bandwidth)
        self._a = math.pi * bandwidth
        self.lo, self.hi = 0.0, 9 / self._a
        self._A = math.sqrt(4 * self._a * T * (1 + (self._a / (TAU * fr)) ** 2))

    def time(self, t):
        t = _f64(t)
        return self._A * torch.exp(-self._a * t) * torch.sin(TAU * self.fr * t) * ((t >= 0) & (t < self.hi))

    def freq(self, f):
        s = self._a + 1j * TAU * _f64(f).to(torch.complex128)
        w0 = TAU * self.fr
        return self._A * w0 / (s ** 2 + w0 ** 2)


class Spread(Pulse):
    "A spreading code of chips: q(t) = Σ_c code_c·p(t − c·Tc). One data symbol of DSSS."

    def __init__(self, chip: Pulse, code: torch.Tensor):
        self.chip, self.code = chip, code.to(torch.complex128)
        self.Tc, n = chip.T, len(code)
        self.T = n * self.Tc
        self.lo, self.hi = chip.lo, chip.hi + (n - 1) * self.Tc
        self._d = torch.arange(n, dtype=torch.float64) * self.Tc

    @property
    def real(self):
        return bool((self.code.imag == 0).all())

    def time(self, t):
        t = _f64(t)
        return (self.chip.time(t[..., None] - self._d) * self.code).sum(-1)

    def freq(self, f):
        f = _f64(f)
        return self.chip.freq(f) * (self.code * torch.exp(-1j * TAU * f[..., None] * self._d)).sum(-1)


class Subcarrier(Pulse):
    "OFDM subcarrier m: e^{i2πf_m(t − Tcp)} on [0, Tu + Tcp) — the cyclic prefix is built in."

    def __init__(self, Tu, Tcp, fm, scale=1.0):
        self.Tu, self.Tcp, self.fm, self.scale = Tu, Tcp, float(fm), scale
        self.T = Tu + Tcp
        self.lo, self.hi = 0.0, self.T

    @property
    def real(self):
        return False

    def time(self, t):
        t = _f64(t)
        on = (t >= 0) & (t < self.T)
        return self.scale * torch.exp(1j * TAU * self.fm * (t - self.Tcp)) * on

    def freq(self, f):
        d = _f64(f) - self.fm
        return (self.scale * self.T * torch.sinc(d * self.T) * torch.exp(-1j * math.pi * d * self.T)
                * cmath.exp(-1j * TAU * self.fm * self.Tcp)).to(torch.complex128)


class OFDMBank(Pulse):
    """All M subcarriers at once: time(t) → (..., M). An OFDM signal is literally a PAM train
    whose 'pulse' is this bank and whose symbols are length-M vectors."""

    def __init__(self, Tu, Tcp, freqs):
        self.Tu, self.Tcp = Tu, Tcp
        self.freqs = torch.as_tensor(freqs, dtype=torch.float64)
        self.T = Tu + Tcp
        self.lo, self.hi = 0.0, self.T
        self._scale = 1 / math.sqrt(len(self.freqs))
        self.members = [Subcarrier(Tu, Tcp, fm, self._scale) for fm in self.freqs.tolist()]

    @property
    def real(self):
        return False

    def time(self, t):
        t = _f64(t)[..., None]
        on = (t >= 0) & (t < self.T)
        return self._scale * torch.exp(1j * TAU * self.freqs * (t - self.Tcp)) * on

    def freq(self, f):
        raise TypeError("an OFDMBank has one spectrum per member; use .members[m].freq")


PULSES = {
    "rect": lambda T, rolloff, span: Rect(T),
    "rrc": lambda T, rolloff, span: RootRaisedCosine(T, rolloff, span),
    "rc": lambda T, rolloff, span: RaisedCosine(T, rolloff, span),
    "half-sine": lambda T, rolloff, span: HalfSine(T),
    "gaussian": lambda T, rolloff, span: Gaussian(T, max(rolloff, 0.1), max(span // 2, 3)),
    "sinc": lambda T, rolloff, span: RootRaisedCosine(T, 0.0, span),
}


def make_pulse(name: str, T: float, rolloff: float = 0.35, span: int = 8) -> Pulse:
    "Pulse by name: rect · rrc · rc · half-sine · gaussian (rolloff = BT) · sinc."
    return PULSES[name](T, rolloff, span)
