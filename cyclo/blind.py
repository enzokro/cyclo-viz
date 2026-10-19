"""Blind CSP: the carrier offset and symbol rate of a PAM-type signal from the data alone.

The higher-order fingerprint lives at the cycle frequencies (n − 2m)·f₀ + k/T, and those must be
known to far better than 1/N: a sine wave extracted over N samples at a frequency error Δα is
attenuated by |sinc(N·Δα)|, so an error of 1/N in the rate erases the k = ±1 harmonics outright.
Each estimate therefore goes in two steps — find the feature, then maximise its periodogram,
which is the maximum-likelihood frequency estimate of a sine wave in noise:

  rate     second order. The SSCA search finds the non-conjugate cycle frequencies; the strongest
           is m/T for a small m, and the smallest detection it is a multiple of is 1/T. It is
           refined on the lag products x(t+τ)·x*(t) at the lags where |R^α(τ)| is largest.
  carrier  n-th order. xⁿ carries additive sine waves at n·f₀ + k/T as soon as E[aⁿ] ≠ 0: n = 2
           for BPSK/ASK, 4 for QPSK/QAM/OQPSK, 8 for 8PSK. Take the n whose strongest line is the
           most significant (λ against the running-median floor of its periodogram), refine them,
           and take n·f₀ as the centre about which they are symmetric (a symmetric pulse makes the
           line set symmetric; usually the centre is itself the strongest line, but for MSK the
           lines sit at 2f₀ ± R_b/2 with nothing at 2f₀). On the circle the centre is known only
           up to its antipode, c + ½, and n·f₀ up to n: resolve f₀ = (c + h + j)/n, h ∈ {0, ½},
           with the centre of the signal band.

Out-of-band noise only hurts a power-law nonlinearity, so both work on the signal band, found
from the PSD and cut out by an FFT mask — an LTI filter, which moves no cycle frequency — made
symmetric about the band centre, so that it weights the mirror lines of xⁿ alike. The
fingerprint itself is then measured on the unfiltered signal.
"""
import math

import numpy as np
import torch

from ._util import ramp
from .caf import caf, find_lines
from .detect import search
from .hos import cyclic_cumulants
from .spectral import psd

GOLD = (math.sqrt(5) - 1) / 2


def band(x: torch.Tensor, nfft: int = 256, above_db: float = 3.0):
    """The occupied band: Welch PSD bins more than `above_db` over the noise floor (the mean of
    the lowest fifth of the bins), widened by two bins. Returns (f, mask, centre), the centre
    being the circular power-weighted mean frequency of the excess over the floor."""
    f, S = psd(x, nfft)
    f, S = f.double(), S.cpu().double()
    floor = S.sort().values[: max(nfft // 5, 1)].mean()
    mask = S > floor * 10 ** (above_db / 10)
    mask = torch.nn.functional.max_pool1d(mask.double()[None, None], 5, 1, 2)[0, 0] > 0
    w = (S - floor).clamp(min=0) * mask
    centre = float(torch.angle((w * torch.exp(2j * math.pi * f)).sum())) / (2 * math.pi)
    return f, mask, centre


def bandpass(x: torch.Tensor, f: torch.Tensor, mask: torch.Tensor, centre: float | None = None) -> torch.Tensor:
    """Zero every FFT bin of x whose nearest PSD bin (on grid f) is outside `mask`. With a `centre`,
    a bin is also kept if its mirror 2·centre − f is: the filter is then symmetric about the centre,
    and so is what it does to the lines of xⁿ (a ragged mask would weight a line's mirror partners
    unequally, and their equality is the evidence for the carrier)."""
    if bool(mask.all()):
        return x
    N, n = len(x), len(f)
    fb = torch.fft.fftfreq(N, dtype=torch.float64)
    at = lambda g: mask[torch.round((g + 0.5) * n).long() % n]
    keep = at(fb) if centre is None else at(fb) | at(2 * centre - fb)
    return torch.fft.ifft(torch.fft.fft(x) * keep.to(x.device))


def ml_frequency(z: torch.Tensor, f0: float, half_width: float, tol: float = 1e-4):
    """argmax_f Σ_rows |Σ_t z[row, t]·e^{−i2πft}|² on [f0 − w, f0 + w]: a grid at a quarter of
    the 1/N main-lobe width, then golden-section inside the best cell. Rows (several lag
    products) add incoherently; their common frequency is the one being estimated."""
    Z = np.atleast_2d(z.detach().cpu().numpy().astype(np.complex128))
    N = Z.shape[-1]
    t = np.arange(N, dtype=np.float64)

    def power(fr):
        e = np.exp(-2j * np.pi * np.mod(fr * t, 1.0))
        return float((np.abs(Z @ e) ** 2).sum())
    step = 0.25 / N
    grid = f0 + step * np.arange(-math.ceil(half_width / step), math.ceil(half_width / step) + 1)
    best = grid[int(np.argmax([power(g) for g in grid]))]
    a, b = best - step, best + step
    c, d = b - GOLD * (b - a), a + GOLD * (b - a)
    pc, pd = power(c), power(d)
    while b - a > tol / N:
        if pc > pd:
            b, d, pd = d, c, pc
            c = b - GOLD * (b - a)
            pc = power(c)
        else:
            a, c, pc = c, d, pd
            d = a + GOLD * (b - a)
            pd = power(d)
    return float(a + b) / 2


def _prepared(x, filtered):
    f, mask, centre = band(x)
    return (bandpass(x, f, mask, centre) if filtered else x), centre


def rate_candidates(x: torch.Tensor, nchan: int = 64, pfa: float = 1e-3, coarse: int = 1 << 15,
                    lags: int = 4, filtered: bool = True, families: int = 3):
    """Every distinct symbol-rate family among the non-conjugate cycle frequencies, strongest first,
    each refined: [] if there are none. A family's fundamental is the smallest detection its
    strongest member is a multiple of (≤ 6); the refinement is the ML frequency of that member's
    lag products over all of x, divided by its harmonic number."""
    xb, _ = _prepared(x, filtered)
    seg = xb[: min(coarse, len(xb))]
    dets, *_ = search(seg, nchan, conj=False, pfa=pfa)
    dets = sorted([d for d in dets if 0 < d.alpha < 0.5], key=lambda d: -d.strength)
    tol, out, fund = 3 / len(seg), [], []
    for top in dets:
        if any(abs(top.alpha / F - round(top.alpha / F)) * F < round(top.alpha / F) * tol for F in fund):
            continue                                 # a harmonic of a family already found
        m = 1
        for d in dets:
            k = round(top.alpha / d.alpha)
            if 1 < k <= 6 and abs(top.alpha - k * d.alpha) < k * tol and k > m:
                m = k
        fund.append(top.alpha / m)
        T = m / top.alpha
        taus = torch.arange(0, int(math.ceil(1.5 * T)) + 1)
        R = caf(seg, [top.alpha], taus)[0].abs().cpu()
        best = taus[torch.argsort(R, descending=True)[:lags]].tolist()
        L = len(xb) - max(best)
        z = torch.stack([xb[tau:tau + L] * xb[:L].conj() for tau in best])
        z = z - z.mean(-1, keepdim=True)
        out.append(ml_frequency(z, top.alpha, 2 / len(seg)) / m)
        if len(out) == families:
            break
    return out


def estimate_rate(x: torch.Tensor, nchan: int = 64, pfa: float = 1e-3, coarse: int = 1 << 15,
                  lags: int = 4, filtered: bool = True):
    """Symbol rate 1/T of the strongest non-conjugate feature family, or None if there are none."""
    c = rate_candidates(x, nchan, pfa, coarse, lags, filtered, families=1)
    return c[0] if c else None


def _wrap(f):
    return (f + 0.5) % 1 - 0.5


def symmetry_centre(lines, tol, top: int = 6):
    """The lines (indices) whose centre c — one of the first `top` lines, or the circular midpoint
    of two — makes a set of (frequency, power) lines most symmetric, scored over all of them: the
    power its mirror pairs explain, Σ_i min(P_i, P_mirror(i)), less the power of the lines it
    leaves without a mirror (a lone line is symmetric about itself, but if it is not the centre its
    partners are missing — OQPSK, MSK).

    Positions alone cannot decide on a lattice: lines at c + kΔ (OQPSK's x², a pulse train's comb)
    are symmetric about every c + mΔ/2. Their powers can, because the envelope is centred on the
    true c: there the mirrors are equal, while any other lattice point pairs unequal powers and
    Σ min(P_i, P_mirror) falls short. The score sees this only if it sees every line — a cap on
    their number cuts a comb asymmetrically (an even count of a flat comb is exactly symmetric
    about a half-spacing point). On the circle a set symmetric about c is symmetric about c + ½
    too (f ↦ 2c − f is the same map): that ambiguity is the caller's."""
    f = np.array([l[0] for l in lines], dtype=np.float64)
    P = np.array([l[1] for l in lines], dtype=np.float64)

    def score(c):
        match = np.abs(_wrap((2 * c - f)[:, None] - f[None, :])) < tol
        mirror = np.where(match, P[None, :], -np.inf).max(1)
        return float(np.where(np.isfinite(mirror), np.minimum(P, mirror), -P).sum())

    def centre(ij):
        a, b = f[ij[0]], f[ij[-1]]
        return float(_wrap(a + _wrap(b - a) / 2))
    k = min(top, len(lines))
    cands = [(i,) for i in range(k)] + [(i, j) for i in range(k) for j in range(i + 1, k)]
    return max(cands, key=lambda ij: score(centre(ij)))


def estimate_carrier(x: torch.Tensor, orders=(2, 4, 8), pfa: float = 1e-4, filtered: bool = True,
                     min_share: float = 1e-6, max_lines: int | None = None):
    """Carrier offset f₀ from the power xⁿ whose strongest line is most significant (largest λ),
    n·f₀ being the lines' centre of symmetry. Returns (f₀, n), or None if no power in `orders` has
    a significant line. Not simply the lowest order with lines: the bandpass itself puts weak lines
    in x² of rect OQPSK (Σₖ g²(t − kT) is no longer constant once the pulse is filtered), on a
    lattice symmetric about every multiple of 1/(2T) — while its x⁴ is a pure tone at 4f₀.

    Two thresholds, because there are two questions. Is there a line anywhere? That is a search
    over all M periodogram bins: λ > ln(M/pfa). Is there a line where a mirror would be? That is
    one predicted bin: λ > ln(1/pfa). Only significant lines can define a centre; every peak above
    the single-bin level is evidence for or against it (at low SNR the k = ±1 harmonics can sit
    between the two, and without them a centre line plus one harmonic looks like a mirror pair).
    Besides λ, a line must carry a share of E|xⁿ|² above `min_share`: outside n× the masked band
    xⁿ is exactly zero, where a running-median floor of ~0 would pass numerical dust."""
    xb, centre = _prepared(x, filtered)
    N, pad = len(xb), 2
    strong = math.log(pad * N / pfa)
    best = None
    for n in orders:
        z = xb.to(torch.complex128) ** n if xb.device.type == "cpu" else xb ** n
        power = float((z.abs() ** 2).mean())
        peaks = [l for l in find_lines(z.to(torch.complex64), pfa=pfa * pad * N, pad=pad, max_lines=max_lines)
                 if abs(l.amp) ** 2 > min_share * power]                 # pfa·M: the single-bin level
        sig = [l for l in peaks if l.stat > strong]
        if sig and (best is None or sig[0].stat > best[2][0].stat):
            best = n, z, sig + [l for l in peaks if l.stat <= strong]
    if best is None:
        return None
    n, z, found = best
    lines = [(l.freq, abs(l.amp) ** 2) for l in found]
    k = sum(l.stat > strong for l in found)
    ij = symmetry_centre(lines, 4 / N, top=min(6, k))               # on the coarse frequencies, then
    fr = [ml_frequency(z, lines[i][0], 1 / N) for i in ij]         # refine just the defining lines
    c = _wrap(fr[0] + _wrap(fr[-1] - fr[0]) / 2)                    # (no mean removal: a line may be DC)
    cands = [_wrap((c + h + j) / n) for h in (0.0, 0.5) for j in range(n)]     # n·f₀ ≡ c or its antipode
    return min(cands, key=lambda g: abs(_wrap(g - centre))), n


def blind_cumulants(x: torch.Tensor, orders=((2, 0), (2, 1), (4, 0), (4, 1), (4, 2)), harmonics: int = 2,
                    n0: int = 0, nchan: int = 64, pfa: float = 1e-3):
    """The cyclic-cumulant fingerprint with f₀ and 1/T estimated from x itself (see the module
    docstring). Returns dict(f0, rate, order, cumulants={(n, m): (alphas, values)}), where `order`
    is the power n whose line gave the carrier — or None when x shows no symbol rate or no
    carrier line (stationary noise, OFDM): nothing is invented."""
    rates = rate_candidates(x, nchan, pfa)
    if not rates:
        return None
    car = estimate_carrier(x)
    if car is None:
        return None
    f0, n = car
    rate = rates[0]
    if len(rates) > 1:                               # several signals: the rate whose harmonics are
        xb, _ = _prepared(x, True)                   # sine waves of the same xⁿ that gave the carrier
        z = (xb.to(torch.complex128) ** n if xb.device.type == "cpu" else xb ** n).to(torch.complex64)

        def side(r):
            return sum(float((z * ramp(-(n * f0 + s * r), len(z), 0, z.device)).mean().abs()) for s in (-1, 1))
        rate = max(rates, key=side)
    return dict(f0=f0, rate=rate, order=n,
                cumulants=cyclic_cumulants(x, f0, rate, orders, harmonics=harmonics, n0=n0))
