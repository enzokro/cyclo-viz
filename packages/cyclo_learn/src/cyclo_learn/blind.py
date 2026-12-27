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
import itertools
import math

import numpy as np
import torch

from ._util import as_signal, ramp
from .caf import caf, find_lines, ml_frequency
from .detect import lag_search, search
from .hos import cyclic_cumulants
from .spectral import psd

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
    by: dict[int, list[float]] = {}
    for tau, line in found:
        by.setdefault(tau, []).append(abs(line.freq))
    best = None
    for tau, fs in by.items():
        uniq: list[float] = []
        for v in sorted(v for v in fs if v > tol):       # ±f give each line twice
            if not uniq or v - uniq[-1] > tol:
                uniq.append(v)
        f = np.array(uniq)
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
    line = np.stack([p[(i + s).clip(0, n - 1)] for s in (-1, 0, 1)]).max(axis=0)
    return bool((line > thresh).mean() >= frac)


def rate_candidates(x: torch.Tensor, nchan: int = 64, pfa: float = 1e-3, coarse: int = 1 << 15,
                    lags: int = 4, filtered: bool = True, families: int = 3):
    """Every distinct symbol-rate family, strongest first, each refined: [] if there is none. Three
    readings, each consulted only when the one before finds nothing:

      non-conjugate  the cycle frequencies themselves, read through the band (`unaliased`). A
                     family's fundamental is the smallest detection its strongest member is a
                     multiple of (≤ 12: read up to α = 1, a rect pulse at 1/T = 0.1 shows nine
                     harmonics of nearly equal coherence), if at least half of that comb's
                     multiples are detections (with every peak over the threshold reported, GSM's
                     TDMA lines include one at its symbol rate / 12) — or, for a waveform that repeats whole
                     (identical pulses: every harmonic is there, all of coherence ≈ 1, so the
                     strongest may be any, Spooner's chirp train's 637th), its repetition rate in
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
    raw = as_signal(x)[: len(seg)]       # the lag domain takes the record unfiltered: an LTI filter moves
                                         # no cycle frequency, and an FFT mask a few bins wide (a tone's
                                         # band) leaves a sliver of noise and numerical dust whose lag
                                         # products read as lines once the tone itself is subtracted
    tol = 3 / len(seg)
    dets, alpha, prof, th = search(seg, nchan, conj=False, pfa=pfa)
    nc = [a for a, _ in sorted(((unaliased(d.alpha, d.f, False, cut), d.strength) for d in dets),
                               key=lambda ad: -ad[1]) if a > tol]
    out: list[float] = []
    fund: list[float] = []
    R = lag_period(lag_search(raw, pfa=pfa), tol) if nc else None
    for top in nc:
        if any(abs(top / F - round(top / F)) * F < round(top / F) * tol for F in fund):
            continue                                 # a harmonic of a family already found
        comb = lambda R, K: sum(any(abs(a - j * R) < j * tol for a in nc) for j in range(1, K + 1)) >= K / 2
        m = max([k for a in nc for k in [round(top / a)] if 1 < k <= 12 and abs(top - k * a) < k * tol
                 and comb(top / k, k)], default=1)          # a fundamental has its comb, not one line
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
    found = lag_search(raw, pfa=pfa)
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
    physical; the evidence lets a reader tell.

    One signal is assumed; `carriers` separates several."""
    found = carriers(x, (), orders, pfa, filtered, min_share, max_lines)
    if not found:
        return None
    f0, n, lam = found[0]
    return (f0, n, lam) if evidence else (f0, n)


def _order_lines(x, orders, pfa, filtered, min_share, max_lines):
    """{n: (xⁿ, its lines, the significant ones first)} for the orders with a significant line;
    the band centre; the whole-spectrum threshold ln(M/pfa); N."""
    xb, centre, _ = _prepared(x, filtered)
    N, pad = len(xb), 2
    strong = math.log(pad * N / pfa)
    out = {}
    for n in orders:
        z = xb.to(torch.complex128) ** n if xb.device.type == "cpu" else xb ** n
        power = float((z.abs() ** 2).mean())
        peaks = [l for l in find_lines(z.to(torch.complex64), pfa=pfa * pad * N, pad=pad, max_lines=max_lines)
                 if abs(l.amp) ** 2 > min_share * power]                 # pfa·M: the single-bin level
        sig = [l for l in peaks if l.stat > strong]
        if sig:
            out[n] = z, sig + [l for l in peaks if l.stat <= strong]
    return out, centre, strong, N


def _apart(a: float, b: float, rates, tol: float) -> bool:
    """Lines of one power xⁿ at a and b cannot be one signal's: one signal's sit on its own lattice
    nf₀ + k/(2T), and a − b is no multiple of R/2, mod 1 (a rate read through the band, as ATSC's
    1.72, has its multiples wrap), for any rate family R, to within `tol` or a fortieth of R. A
    real signal's lines need not sit exactly on its ideal lattice: GSM's two x² lines are 0.16% of
    R off theirs; two signals' are 5–10% off in every mixture tried. False without rates."""
    if not rates:
        return False
    d = _wrap(a - b)
    for R in rates:
        k = np.arange(-int(2 / R) - 2, int(2 / R) + 3)
        if np.abs((d - k * R / 2 + 0.5) % 1 - 0.5).min() <= max(tol, R / 40):
            return False
    return True


def _cross_term(lines, n, strong, N, rates):
    """The two significant lines of x^(n/2) whose sum is xⁿ's strongest line, when they cannot be
    one signal's (`_apart`). Then xⁿ's line is a mixing product of two signals: x⁴ of x₁ + x₂
    holds 6x₁²x₂² at 2f₁ + 2f₂, six times either's own line. None if there are no such two."""
    if n % 2 or n // 2 not in lines:
        return None
    c = lines[n][1][0].freq
    low = [l for l in lines[n // 2][1] if l.stat > strong][:6]
    for a, b in itertools.combinations(low, 2):
        if abs(_wrap(a.freq + b.freq - c)) < 4 / N and _apart(a.freq, b.freq, rates, 4 / N):
            return a, b
    return None


def _centre(z, lines, strong, N):
    """The centre of symmetry of `lines` (significant first) on the coarse frequencies, refined on
    just the defining lines (no mean removal: a line may be DC); and those lines' indices."""
    spec = [(l.freq, abs(l.amp) ** 2) for l in lines]
    ij = symmetry_centre(spec, 4 / N, top=max(1, min(6, sum(l.stat > strong for l in lines))))
    fr = [ml_frequency(z, spec[i][0], 1 / N) for i in ij]
    return _wrap(fr[0] + _wrap(fr[-1] - fr[0]) / 2), ij


def _carriers(x, rates, orders, pfa, filtered, min_share, max_lines):
    "`carriers`, with each one's n·f₀ (mod 1) as a fourth entry; plus order lines and metadata."
    lines, centre, strong, N = _order_lines(x, orders, pfa, filtered, min_share, max_lines)
    if not lines:
        return [], lines, centre, strong, N
    tol = 4 / N

    def f0(c, n, antipode):          # n·f₀ ≡ c, or ≡ c + ½ too for a centre of symmetry on the circle
        return min((_wrap((c + h + j) / n) for h in ((0.0, 0.5) if antipode else (0.0,)) for j in range(n)),
                   key=lambda g: abs(_wrap(g - centre)))
    n = max(lines, key=lambda k: lines[k][1][0].stat)
    pair = _cross_term(lines, n, strong, N, rates)
    m = n // 2 if pair else n
    z, found = lines[m]
    if pair is None:
        c, ij = _centre(z, found, strong, N)
        if len(ij) == 2 and _apart(found[ij[0]].freq, found[ij[1]].freq, rates, tol):
            pair = found[ij[0]], found[ij[1]]               # a "mirror pair" of two signals' lines
        else:
            out = [(f0(c, m, True), m, found[0].stat, c)]
    if pair is not None:
        out = []
        for l in sorted(pair, key=lambda l: -l.stat):              # each line is its signal's m·f₀
            c = ml_frequency(z, l.freq, 1 / N)
            out.append((f0(c, m, False), m, l.stat, c))
    return out, lines, centre, strong, N


def carriers(x: torch.Tensor, rates=(), orders=(2, 4, 8), pfa: float = 1e-4, filtered: bool = True,
             min_share: float = 1e-6, max_lines: int | None = None):
    """The carriers the powers xⁿ show, as [(f₀, n, λ)], strongest first: `estimate_carrier`'s one,
    or two where the rate families `rates` prove that one a mixture. One signal's lines of one
    power sit on its own lattice nf₀ + k/(2T) (`_apart`), so the most significant order's choice is
    two signals when its line is a mixing product of two lines of x^(n/2) that are no one signal's
    (`_cross_term`: two BPSK's x⁴ is strongest at 2f₁ + 2f₂), or its centre of symmetry the midpoint
    of two lines that are no mirror pair. Then each of the two lines is a carrier.

    A line off the lattice is not by itself another signal: captures carry lines of other
    periodicities (ATSC's pilot, GSM's TDMA frame, CDMA's code structure), so a weaker signal whose
    lines do not displace the strongest one's is not listed. [] if no power has a significant line."""
    return [o[:3] for o in _carriers(x, rates, orders, pfa, filtered, min_share, max_lines)[0]]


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
        for r in (0, -1, 1, -2, 2):                     # prefer direct k/T in [0, 1) before mod-1 aliases
            au = alpha + r
            k = round(abs(au) / rate)
            if k and near(k * rate * (1 if au >= 0 else -1)):
                return f"{k}/T"
        return ""
    if f0 is None:
        return ""
    for r in (0, -1, 1, -2, 2):                         # prefer unaliased r = 0 before mod-1 wraps
        au = alpha + r
        k = round((au - 2 * f0) / rate)
        if near(2 * f0 + k * rate):
            return "2f₀" + (f"{sign(k)}/T" if k else "")
    for r in (0, -1, 1, -2, 2):
        au = alpha + r
        h = round(2 * (au - 2 * f0) / rate)
        if h % 2 and near(2 * f0 + h * rate / 2):
            return f"2f₀{sign(h)}/(2T)"
    return ""


def estimates(x: torch.Tensor, nchan: int = 64, pfa: float = 1e-3, coarse: int = 1 << 15) -> dict:
    """What the data say on their own: dict(rate, f0, order, rates, carrier_stat, signals). `rates`
    are every family found. `signals` are the carriers (`carriers`), strongest first, each a dict
    (f0, order, rate, carrier_stat) with the rate that belongs with it; rate, f0, order and
    carrier_stat are the first's, or the strongest family's rate if there is no carrier.

    With one carrier, its rate is the family whose harmonics are sine waves of the same xⁿ that gave
    f₀ (another signal's rate may be the stronger feature). With several, the families may nest —
    two BPSK at 1/16 and 1/32 show one non-conjugate family, 1/32 — so each signal's rate is read
    from its own lattice: the finest m·R (R a family, m ≤ 4) with a line of xⁿ, or at n = 2 a
    conjugate feature, at an odd point nf₀ ± R′ or ± 3R′ (one with only even points is a lattice
    of 2R′). A signal with no such evidence has rate None; the first falls back to its family.
    Entries are None where the data are silent (no rate, or no carrier line): nothing is invented."""
    rates = rate_candidates(x, nchan, pfa)
    cars, lines, *_ = _carriers(x, rates, (2, 4, 8), 1e-4, True, 1e-6, None) if rates else ([], {})
    if not cars:
        return dict(rate=rates[0] if rates else None, f0=None, order=None, rates=rates, carrier_stat=None, signals=[])
    xb, _, cut = _prepared(x, True)
    zs: dict[int, torch.Tensor] = {}
    conj: list[float] | None = None

    def side(f0, n, r):
        if n not in zs:
            zs[n] = (xb.to(torch.complex128) ** n if xb.device.type == "cpu" else xb ** n).to(torch.complex64)
        z = zs[n]
        return sum(float((z * ramp(-(n * f0 + s * r), len(z), 0, z.device)).mean().abs()) for s in (-1, 1))

    signals = []
    for i, (f0, n, lam, c) in enumerate(cars):
        rate = rates[0] if len(rates) == 1 else max(rates, key=lambda r: side(f0, n, r))
        if len(cars) > 1:
            if n == 2 and conj is None:
                seg = xb[: min(coarse, len(xb))]
                conj = [unaliased(d.alpha, d.f, True, cut) for d in search(seg, nchan, conj=True, pfa=pfa)[0]]
            at = [l.freq for l in lines[n][1]] + (conj if (n == 2 and conj is not None) else [])
            tol = max(4 / len(xb), 3 / min(coarse, len(xb)))
            odd = [r for r in sorted({m * R for R in rates for m in range(1, 5)})
                   if any(abs(_wrap(a - c - s * k * r)) < tol for a in at for s in (-1, 1) for k in (1, 3))]
            rate = odd[0] if odd else rate if i == 0 else None
        signals.append(dict(f0=f0, order=n, rate=rate, carrier_stat=lam))
    s = signals[0]
    return dict(rate=s["rate"], f0=s["f0"], order=s["order"], rates=rates, carrier_stat=s["carrier_stat"],
                signals=signals)


def candidates(x: torch.Tensor, est: dict | None = None, nchan: int = 64, pfa: float = 1e-3, most: int = 4,
               conj_dets=None) -> list:
    """Further signals the data suggest beyond `estimates`' (which lists only what it can prove: one
    signal, or a proven mixture of two of one order): hypotheses with their evidence, never used to
    name a detection. [dict(f0, order, rate, carrier_stat, why)].

    A candidate is a significant line of some xⁿ that no listed signal explains: not on any one's
    lattice (its n/m-th harmonic, (n/m)·c + kR/2, or n·f₀ + kR/2) nor a cross term p·c_s + q·c_t of
    two. It is a new signal's own line at order n (`why` 'own'), or the cross term of a listed
    signal's line with a new one's at a lower order k (BPSK beside QPSK: QPSK's x⁴ line is buried
    in BPSK's x⁴ self-noise, but x⁸ holds C(8,4)·x_b⁴x_q⁴ at their sum; then the new signal's own
    line must show at x^k at the single-bin level). Either way it needs its own rate lattice: at
    least two distinct odd lattice points (c' ± R′ or ± 3R′) of x^k lines or (at k = 2) conjugate
    features for an R′ = m·R (R a family, m ≤ 4) that is neither a listed signal's rate nor its
    half/quarter subharmonic. It is centred on
    the strongest line of its lattice within ±2.5R′ by power (a PAM's |∫pⁿe^{−i2πkt/T}| peaks at
    k = 0), or between two equal ones R′ apart (the offset family).

    Measured: a second BPSK or QPSK 3 or 6 dB down, and QPSK beside BPSK, are found with their
    carriers and rates; 42 of Spooner's 43 signals and captures get none. GSM's capture gets two
    (x² lines at 0.0256 and −0.0551, claiming the families 0.0022 and 0.0455): its TDMA framing makes
    lines of other periodicities on combs of their own, and no test on lines alone tells them
    from a weaker signal's. So these are candidates, to be looked at."""
    est = est or estimates(x, nchan, pfa)
    rates = est["rates"]
    sig = [dict(s) for s in est["signals"]]
    if not sig or not rates:
        return []
    cars, lines, centre, strong, N = _carriers(x, rates, (2, 4, 8), 1e-4, True, 1e-6, None)
    tol = 4 / N
    for s, (_, m, _, c) in zip(sig, cars):
        s["c"], s["m"] = c, m
    xb, _, cut = _prepared(x, True)
    seg = xb[: min(1 << 15, len(xb))]
    conj: list[float] | None = None
    ctol = max(tol, 3 / len(seg))
    n_listed = len(sig)

    def conj_features():
        nonlocal conj
        if conj is None:
            dets = conj_dets if conj_dets is not None else search(seg, nchan, conj=True, pfa=pfa)[0]
            conj = [unaliased(d.alpha, d.f, True, cut) for d in dets]
        return conj

    def own_rate(at, c):
        """The finest R′ = m·R, apart from every listed signal's rate (and its half/quarter
        subharmonics, such as a TDMA framing rate), with symmetric sidebands c ± k·R′ (k ∈ {1, 3})
        or at least two distinct odd lattice points around c."""
        taken = [s["rate"] for s in sig if s.get("rate")]

        def commensurate(r, t):
            for mult in (1, 2, 4):
                q = mult * max(r, t) / min(r, t)
                if abs(q - round(q)) * min(r, t) < max(ctol, min(r, t) / 40):
                    return True
            return False
        for r in sorted({k * R for R in rates for k in range(1, 5)}):
            if any(commensurate(r, t) for t in taken):
                continue
            hits = [(sg, kk) for sg in (1, -1) for kk in (1, 3)
                    if any(abs(_wrap(a - c - sg * kk * r)) < ctol for a in at)]
            if len(hits) >= 2:
                return r
        return None

    def explained(f, n):
        for s in sig:
            base = (n // s["m"]) * s["c"] if n % s["m"] == 0 else n * s["f0"]
            if not _apart(f, base, rates, tol) or not _apart(f, n * s["f0"], rates, tol):
                return True
        for s, t in itertools.combinations(sig, 2):
            for p in range(1, n // s["m"] + 1):
                for q in range(1, n // t["m"] + 1):
                    if p * s["m"] + q * t["m"] == n and not _apart(f, p * s["c"] + q * t["c"], rates, tol):
                        return True
        return False

    for n in sorted(lines):
        _, ls = lines[n]
        for l in [l for l in ls if l.stat > strong]:
            if len(sig) >= most or explained(l.freq, n):
                continue
            hyps = [(l.freq, n, "own")]
            for i, s in enumerate(sig):
                for p in range(1, n // s["m"]):
                    k = n - p * s["m"]
                    if k in (2, 4, 8):
                        hyps.append((_wrap(l.freq - p * s["c"]), k, f"cross term with #{i + 1}"))
            got: tuple[float, int, float, str] | None = None
            for c, k, why in sorted(hyps, key=lambda h: h[1]):          # the lowest order first
                own = [a.freq for a in lines[k][1]] if k in lines else []
                at = own + (conj_features() if k == 2 else [])
                if why != "own":
                    if not any(abs(_wrap(a - c)) < ctol for a in own):
                        continue                                       # its own line must show at x^k
                    at = at + [_wrap(a.freq - l.freq + c) for a in ls]  # and its sidebands ride on l
                r = own_rate(at, c)
                if r:
                    got = (c, k, r, why)
                    break
            if not got:
                continue
            c, k, r, why = got
            if k in lines:                                             # centre it on its own lattice
                group = [a for a in lines[k][1] if not _apart(a.freq, c, [r], tol) and not explained(a.freq, k)
                         and abs(_wrap(a.freq - c)) <= 2.5 * r]
                if group:
                    g = sorted(group, key=lambda a: -abs(a.amp) ** 2)
                    c = g[0].freq
                    if len(g) > 1 and abs(g[1].amp) ** 2 > abs(g[0].amp) ** 2 / 2 \
                            and abs(abs(_wrap(g[1].freq - c)) - r) < max(ctol, r / 40):
                        c = _wrap(c + _wrap(g[1].freq - c) / 2)
            f0 = min((_wrap((c + j) / k) for j in range(k)), key=lambda v: abs(_wrap(v - centre)))
            sig.append(dict(f0=f0, order=k, rate=r, carrier_stat=l.stat, c=c, m=k, why=why))
    return [{k: v for k, v in s.items() if k not in ("c", "m")} for s in sig[n_listed:]]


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
