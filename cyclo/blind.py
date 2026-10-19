"""Blind CSP: the carrier offset and symbol rate of a PAM-type signal from the data alone.

The higher-order fingerprint lives at the cycle frequencies (n − 2m)·f₀ + k/T, and those must be
known to far better than 1/N: a sine wave extracted over N samples at a frequency error Δα is
attenuated by |sinc(N·Δα)|, so an error of 1/N in the rate erases the k = ±1 harmonics outright.
Each estimate therefore goes in two steps — find the feature, then maximise its periodogram,
which is the maximum-likelihood frequency estimate of a sine wave in noise:

  rate     second order. The SSCA search finds the non-conjugate cycle frequencies, each read
           through the occupied band (a sampled signal knows α only mod 1); the strongest is m/T
           for a small m, and the smallest detection it is a multiple of is 1/T. It is refined on
           the lag products x(t+τ)·x*(t) at the lags where |R^α(τ)| is largest. With no
           non-conjugate feature, the rate is the spacing of the conjugate ones (SRRC SQPSK,
           8-VSB); with neither, the lines of the lag products where R⁰(τ) stands out (OFDM).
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
from .detect import lag_search, search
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
    return (bandpass(x, f, mask, centre) if filtered else x), centre, gap_cut(f, mask)


def gap_cut(f: torch.Tensor, mask: torch.Tensor) -> float:
    """The centre of the widest unoccupied arc of the circle (PSD grid `f`, occupancy `mask`): where
    the circle is cut to picture the band as one contiguous interval. ½ if nothing is unoccupied."""
    free = (~mask.cpu().bool()).tolist()
    n = len(free)
    if all(free) or not any(free):
        return 0.5
    start = free.index(False)                       # an occupied bin, so no run wraps past it
    best, mid, i = 0, 0.0, 0
    while i < n:
        if free[(start + i) % n]:
            j = i
            while j < n and free[(start + j) % n]:
                j += 1
            if j - i > best:
                best, mid = j - i, start + (i + j - 1) / 2
            i = j
        else:
            i += 1
    return float(_wrap(float(f[0]) + mid / n))


def unaliased(alpha: float, f: float, conj: bool, cut: float) -> float:
    """A cycle frequency read through the occupied band. A sampled signal knows α only mod 1: the
    cell (f, α) correlates the components f + α/2 and f − α/2 (conjugate: α/2 − f), and they are α
    apart one way round the circle and 1 − α the other. The physical reading is the way through the
    band: place both components on the arc (cut − 1, cut] (`gap_cut`) and difference them (sum
    them, for the conjugate). A chip rate above fs/2 (WCDMA: 3.84 Mchip/s at 6.25 MHz) then reads as
    itself, a band centred on ±½ reads the other way, and a conjugate pair 2f₀ ± R/2 may span > 1."""
    place = lambda g: cut - (cut - g) % 1.0
    f1 = place(f + alpha / 2)
    f2 = place((alpha / 2 - f) if conj else (f - alpha / 2))
    return f1 + f2 if conj else abs(f1 - f2)


def _refine(xb, a, conj, coarse_len, lags, period):
    "ML frequency near a of the lag products x(t+τ)·x^(*)(t) at the lags where |R^a(τ)| is largest."
    seg = xb[:coarse_len]
    taus = torch.arange(0, int(math.ceil(1.5 * period)) + 1)
    R = caf(seg, [a], taus, conj=conj)[0].abs().cpu()
    best = taus[torch.argsort(R, descending=True)[:lags]].tolist()
    L = len(xb) - max(best)
    y = xb[:L] if conj else xb[:L].conj()
    z = torch.stack([xb[tau:tau + L] * y for tau in best])
    if not conj:                                     # the non-conjugate α = 0 line is R⁰(τ), not a
        z = z - z.mean(-1, keepdim=True)             # feature; a conjugate one at 0 may be (SQPSK)
    return ml_frequency(z, a, 2 / coarse_len)


def lag_period(found, tol: float, lines: int = 4):
    """The repetition rate R of a waveform that repeats whole, from the lag domain
    (`detect.lag_search`): a lag τ at which x correlates with itself a whole number of periods
    later (τ·R within 0.05 of an integer ≥ 1), whose lag product's lines (at least `lines`) are all
    multiples of R. R is the smallest line or line spacing divided by the smallest j ≤ 12 that
    leaves no line more than R/10 off its multiple (sparse lines: DSSS's at 9, 14, 25 and 31 code
    harmonics), then least squares; the lag with the most lines wins. None if no lag qualifies —
    CPM's lag products carry tones at multiples of h/(2T), but at lags that are no period."""
    by = {}
    for tau, line in found:
        by.setdefault(tau, []).append(abs(line.freq))
    best = None
    for tau, fs in by.items():
        f = []
        for v in sorted(v for v in fs if v > tol):       # ±f give each line twice
            if not f or v - f[-1] > tol:
                f.append(v)
        f = np.array(f)
        if len(f) < lines:
            continue
        d = np.diff(f)
        R0 = min(f[0], d.min()) if len(d) else f[0]
        for j in range(1, 13):
            R, n = R0 / j, []
            for i, v in enumerate(f):                     # upward, each line assigned its multiple by
                n.append(round(v / R))                    # R fitted on the lines below it: a 0.2% error
                if n[-1] < 1 or abs(v - n[-1] * R) > 0.1 * R:   # in the first is half a spacing by the 250th
                    break
                nn = np.array(n, dtype=float)
                R = float((nn * f[: i + 1]).sum() / (nn * nn).sum())
            else:
                k = round(tau * R)
                if k >= 1 and abs(tau * R - k) < 0.05 and (best is None or len(f) > best[0]):
                    best = (len(f), R)
                break
    return best[1] if best else None


def complete_comb(alpha: torch.Tensor, prof: torch.Tensor, thresh: float, R: float, K: int, frac: float = 0.5) -> bool:
    """Whether the cycle profile (`search`'s α axis and coherence profile) has a line over `thresh`
    within a bin of at least `frac` of the multiples j·R, 0 < j < K: a comb all the way up, as a
    waveform that repeats whole makes. A TDMA frame's lines cluster at 0 (the burst envelope) and
    about the symbol clock (its sidebands), with nothing between: GSM's symbol rate is its frame
    rate's 1250th harmonic, but the symbol clock is the rate."""
    p = prof.detach().cpu().double().numpy()
    a0, da, n = float(alpha[0]), float(alpha[1] - alpha[0]), len(p)
    i = np.rint(((np.arange(1, K) * R) % 1.0 - a0) / da).astype(int)
    line = np.maximum.reduce([p[(i + s).clip(0, n - 1)] for s in (-1, 0, 1)])
    return bool((line > thresh).mean() >= frac)


def rate_candidates(x: torch.Tensor, nchan: int = 64, pfa: float = 1e-3, coarse: int = 1 << 15,
                    lags: int = 4, filtered: bool = True, families: int = 3):
    """Every distinct symbol-rate family, strongest first, each refined: [] if there is none. Three
    readings, each consulted only when the one before finds nothing:

      non-conjugate  the cycle frequencies themselves, read through the band (`unaliased`). A
                     family's fundamental is the smallest detection its strongest member is a
                     multiple of (≤ 12: read up to α = 1, a rect pulse at 1/T = 0.1 shows nine
                     harmonics of nearly equal coherence) — or, for a waveform that repeats whole
                     (identical pulses: every harmonic is there, all of coherence ≈ 1, so the
                     strongest may be any, Spooner's chirp train's 573rd), its repetition rate in
                     the lag domain (`lag_period`), when the strongest is a multiple of it and the
                     comb is there all the way up (`complete_comb`; not a TDMA frame's). The
                     refinement is the ML frequency of that member's lag products over all of x,
                     divided by its harmonic number.
      conjugate      the spacing of the conjugate cycle frequencies 2f₀ + kR, or 2f₀ ± R/2 (SQPSK
                     with SRRC pulses, and 8-VSB, have no non-conjugate features at all): the
                     strongest one and its nearest neighbour, each refined.
      lag domain     lines in the lag products where R⁰(τ) stands out (`detect.lag_search`):
                     OFDM's cyclic prefix, spread too thin over the (f, α) plane."""
    xb, _, cut = _prepared(x, filtered)
    seg = xb[: min(coarse, len(xb))]
    tol = 3 / len(seg)
    dets, alpha, prof, th = search(seg, nchan, conj=False, pfa=pfa)
    nc = [a for a, _ in sorted(((unaliased(d.alpha, d.f, False, cut), d.strength) for d in dets),
                               key=lambda ad: -ad[1]) if a > tol]
    out, fund = [], []
    R = lag_period(lag_search(seg, pfa=pfa), tol) if nc else None
    for top in nc:
        if any(abs(top / F - round(top / F)) * F < round(top / F) * tol for F in fund):
            continue                                 # a harmonic of a family already found
        m = max([k for a in nc for k in [round(top / a)] if 1 < k <= 12 and abs(top - k * a) < k * tol], default=1)
        if R:                                        # a repetition rate it is a multiple of, and m is too
            a = _refine(xb, top, False, len(seg), lags, 1 / top)
            K = round(a / R)
            if K > m and K % m == 0 and abs(a / R - K) < 0.1 and complete_comb(alpha, prof, th, R, K):
                m = K
        fund.append(top / m)
        out.append(_refine(xb, top, False, len(seg), lags, m / top) / m)
        if len(out) == families:
            break
    if out:
        return out
    cdets, *_ = search(seg, nchan, conj=True, pfa=pfa)
    cf = [unaliased(d.alpha, d.f, True, cut) for d in sorted(cdets, key=lambda d: -d.strength)]
    if len(cf) >= 2:
        a1 = cf[0]
        a2 = min(cf[1:], key=lambda a: abs(a - a1))
        if abs(a2 - a1) > tol:
            r1, r2 = (_refine(xb, a, True, len(seg), lags, 1 / abs(a2 - a1)) for a in (a1, a2))
            return [abs(r2 - r1)]
    found = lag_search(seg, pfa=pfa)
    if not found:
        return []
    tau, top = found[0]
    a = abs(top.freq)
    same = [abs(l.freq) for t, l in found if t == tau]
    m = max([k for b in same for k in [round(a / b)] if 1 < k <= 6 and abs(a - k * b) < k * tol], default=1)
    z = xb[tau:] * xb[: len(xb) - tau].conj()
    return [ml_frequency(z - z.mean(), a, 2 / len(seg)) / m]


def estimate_rate(x: torch.Tensor, nchan: int = 64, pfa: float = 1e-3, coarse: int = 1 << 15,
                  lags: int = 4, filtered: bool = True):
    """Symbol rate 1/T of the strongest feature family (see `rate_candidates`), or None."""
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
                     min_share: float = 1e-6, max_lines: int | None = None, evidence: bool = False):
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
    xⁿ is exactly zero, where a running-median floor of ~0 would pass numerical dust.

    With `evidence`, returns (f₀, n, λ): λ of the strongest line, against ln(M/pfa) ≈ 21 for
    the defaults. A carrier resting on one line barely over that (WCDMA's many code channels sum
    to nearly Gaussian: one x⁴ line at λ 25, 0.1% of the power) is significant, not necessarily
    physical; the evidence lets a reader tell."""
    xb, centre, _ = _prepared(x, filtered)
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
    f0 = min(cands, key=lambda g: abs(_wrap(g - centre)))
    return (f0, n, found[0].stat) if evidence else (f0, n)


def label(alpha: float, conj: bool, f0: float | None, rate: float | None, tol: float) -> str:
    """A second-order cycle frequency explained by blind estimates, in theory's notation: k/T
    (non-conjugate), 2f₀ + k/T, or 2f₀ + (2k+1)/(2T) — the offset and minimum-shift family
    (OQPSK, MSK, 8-VSB). "" if nothing explains α to within `tol`, compared mod 1 (a sampled
    signal knows α no further). The explanation is a hypothesis the estimates support, not a fact
    about the signal: theory, when there is one, labels instead."""
    if not rate:
        return ""
    near = lambda pred: abs(_wrap(alpha - pred)) < tol
    sign = lambda k: f"{k:+d}"                      # as theory writes it: '2f₀-1/T', '2f₀+1/(2T)'
    if not conj:
        k = round(abs(alpha) / rate)
        return f"{k}/T" if k and near(k * rate * (1 if alpha >= 0 else -1)) else ""
    if f0 is None:
        return ""
    k = round((alpha - 2 * f0) / rate)
    if near(2 * f0 + k * rate):
        return "2f₀" + (f"{sign(k)}/T" if k else "")
    h = round(2 * (alpha - 2 * f0) / rate)
    if h % 2 and near(2 * f0 + h * rate / 2):
        return f"2f₀{sign(h)}/(2T)"
    return ""


def estimates(x: torch.Tensor, nchan: int = 64, pfa: float = 1e-3) -> dict:
    """What the data say on their own: dict(rate, f0, order, rates, carrier_stat). `rates` are every family
    found; `rate` is the one that belongs with the carrier — with several signals, the family whose
    harmonics are sine waves of the same xⁿ that gave f₀ — or the strongest if there is no carrier.
    Entries are None where the data are silent (no rate, or no carrier line): nothing is invented."""
    rates = rate_candidates(x, nchan, pfa)
    car = estimate_carrier(x, evidence=True) if rates else None
    f0, n, lam = car if car else (None, None, None)
    rate = rates[0] if rates else None
    if car and len(rates) > 1:
        xb, *_ = _prepared(x, True)
        z = (xb.to(torch.complex128) ** n if xb.device.type == "cpu" else xb ** n).to(torch.complex64)

        def side(r):
            return sum(float((z * ramp(-(n * f0 + s * r), len(z), 0, z.device)).mean().abs()) for s in (-1, 1))
        rate = max(rates, key=side)
    return dict(rate=rate, f0=f0, order=n, rates=rates, carrier_stat=lam)


def blind_cumulants(x: torch.Tensor, orders=((2, 0), (2, 1), (4, 0), (4, 1), (4, 2)), harmonics: int = 2,
                    n0: int = 0, nchan: int = 64, pfa: float = 1e-3, est: dict | None = None):
    """The cyclic-cumulant fingerprint with f₀ and 1/T estimated from x itself (see the module
    docstring, and `estimates`, whose result may be passed in as `est`). Returns dict(f0, rate,
    order, cumulants={(n, m): (alphas, values)}), where `order` is the power n whose line gave the
    carrier — or None when x shows no symbol rate or no carrier line (stationary noise, OFDM)."""
    est = est or estimates(x, nchan, pfa)
    if est["rate"] is None or est["f0"] is None:
        return None
    f0, rate = est["f0"], est["rate"]
    return dict(f0=f0, rate=rate, order=est["order"],
                cumulants=cyclic_cumulants(x, f0, rate, orders, harmonics=harmonics, n0=n0))
