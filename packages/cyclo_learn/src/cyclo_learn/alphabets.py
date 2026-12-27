"""Symbol alphabets (constellations) and their exact statistics.

Cyclostationary features depend on symbols only through a few moments:
    mean   E[a]       → first-order features (additive sine waves, spectral lines)
    var    E[|a|²]    → non-conjugate second-order features
    pvar   E[a²]      → conjugate features (zero for QPSK/QAM, one for BPSK/ASK)
and, at higher order, the cumulants C(n,m) used for modulation fingerprints.
"""
import math
from dataclasses import dataclass, field

import torch

from .hos import cumulant


@dataclass
class Alphabet:
    name: str
    points: torch.Tensor | None = None       # finite alphabet (complex128), else Gaussian
    real_gaussian: bool = False
    mean: complex = field(init=False)
    var: float = field(init=False)
    pvar: complex = field(init=False)

    def __post_init__(self):
        self.mean, self.var, self.pvar = self.moment(1, 0), self.moment(2, 1).real, self.moment(2, 0)

    def draw(self, g: torch.Generator, n: int) -> torch.Tensor:
        if self.points is not None:
            return self.points[torch.randint(len(self.points), (n,), generator=g)]
        if self.real_gaussian:
            return torch.randn(n, generator=g, dtype=torch.float64).to(torch.complex128)
        return torch.randn(n, generator=g, dtype=torch.complex128)   # circular, E|a|² = 1

    def moment(self, k: int, j: int) -> complex:
        "E[a^{k−j}·(a*)^{j}] (exact zeros stay exactly zero despite round-off)"
        if self.points is not None:
            p = self.points
            m = complex((p ** (k - j) * p.conj() ** j).mean())
            return complex(round(m.real, 12), round(m.imag, 12))
        if self.real_gaussian:
            return float(math.prod(range(k - 1, 0, -2))) if k % 2 == 0 else 0.0
        return float(math.factorial(j)) if k - j == j else 0.0

    # -- the source interface used by `cyclo.theory` (i.i.d.: period 1, only lag 0) -----------
    period = 1

    def mean_of(self, stream: int = 0, conj: bool = False) -> torch.Tensor:
        "E[b_k] over one period, b = a or a*."
        return torch.tensor([self.mean.conjugate() if conj else self.mean], dtype=torch.complex128)

    def cov(self, si: int, ci: bool, sj: int, cj: bool):
        """Covariance E[x_k·y_{k−l}] − E[x_k]·E[y_{k−l}] of x = a^(*), y = a^(*) (ci, cj: conjugated),
        as (lags, C[k mod period, lag]). I.i.d. symbols correlate only with themselves."""
        mx = self.mean.conjugate() if ci else self.mean
        my = self.mean.conjugate() if cj else self.mean
        c = self.moment(2, int(ci) + int(cj)) - mx * my
        return torch.zeros(1, dtype=torch.long), torch.tensor([[c]], dtype=torch.complex128)

    def cumulant(self, n: int, m: int) -> complex:
        "Symbol cumulant C_a(n,m) (n factors, last m conjugated)."
        return complex(cumulant(n, m, self.moment))

    @property
    def real(self) -> bool:
        return self.real_gaussian or (self.points is not None and bool((self.points.imag == 0).all()))


def _norm(p):
    p = torch.as_tensor(p, dtype=torch.complex128)
    return p / p.abs().pow(2).mean().sqrt()


def _psk(M, offset=0.0):
    return _norm(torch.exp(1j * (2 * math.pi * torch.arange(M, dtype=torch.float64) / M + offset)))


def _qam(M):
    r = int(math.isqrt(M))
    lv = torch.arange(r) * 2 - (r - 1.0)
    return _norm((lv[:, None] + 1j * lv[None, :]).flatten())


ALPHABETS = {
    "bpsk": Alphabet("bpsk", _psk(2)),
    "qpsk": Alphabet("qpsk", _psk(4, math.pi / 4)),
    "8psk": Alphabet("8psk", _psk(8)),
    "16qam": Alphabet("16qam", _qam(16)),
    "64qam": Alphabet("64qam", _qam(64)),
    "4ask": Alphabet("4ask", _norm([-3.0, -1.0, 1.0, 3.0])),
    "ook": Alphabet("ook", torch.tensor([0.0, math.sqrt(2)], dtype=torch.complex128)),
    "gaussian": Alphabet("gaussian"),
    "gaussian-real": Alphabet("gaussian-real", real_gaussian=True),
}


def alphabet(name: str) -> Alphabet:
    return ALPHABETS[name]
