"""Blind cycle-frequency search: cycle-domain profiles, a principled detector, peak picking.

The detector standardises every SSCA cell by its exact variance under the null hypothesis
'x is stationary Gaussian with the PSD we measured'. For strip k (channel response W, centred
at f_k) and cycle frequency α, the strip product z = B_k·x* (or B_k·x) has null variance

    non-conjugate  V = (Σg²/w_c²)·∫ |W(ν−f_k)|²·S⁰(ν)·S⁰(ν−α) dν
    conjugate      V = (Σg²/w_c²)·[∫ |W(ν−f_k)|²·S⁰(ν)·S⁰(α−ν) dν + ∫ W(ν−f_k)W(α−ν−f_k)·S⁰(ν)S⁰(α−ν) dν]

(the second conjugate term is the 'same component twice' X·X near f = 0). Then |Z|²/V ~ Exp(1)
and testing n cells at overall false-alarm p_fa means |Z|²/V > ln(n/p_fa). Unlike a plain
coherence threshold this stays calibrated at steep band edges, where SSCA's one-sided filtering
otherwise inflates the coherence.
"""
import bisect
import math
from dataclasses import dataclass

import torch

from ._util import window as make_window
from .scf import Plane, _shifted, ssca
from .spectral import psd, stft


@dataclass
class Detection:
    alpha: float
    conj: bool
    strength: float      # peak |C| at this cycle frequency (spectral coherence)
    score: float = 0.0   # peak standardised statistic |Z|²/V
    label: str = ""      # matched theoretical label, if any
    f: float = 0.0       # spectral frequency of the strongest cell: with α, it places the two
                         # correlated components f ± α/2 (or α/2 − f), which `alpha` alone does not


def threshold(K: float, n_tests: float, pfa: float = 1e-3) -> float:
    "Coherence-magnitude threshold for K effective averages and n tests (Beta(1, K−1) null)."
    K = max(K, 2.0)
    return math.sqrt(1 - (pfa / max(n_tests, 1)) ** (1 / (K - 1)))


def peaks(alpha: torch.Tensor, prof: torch.Tensor, thresh: float, min_sep: float, exclude=(), prominence=0.5):
    """Local maxima above `thresh`, strongest first, at least `min_sep` apart, refined parabolically.
    A peak is kept only if the profile dips below `prominence` × its height on the way to the
    nearest stronger peak on either side — so a smeared (non-ACS) feature reads as one mountain,
    not a ridge of summits."""
    p = prof.detach().float().cpu()
    a = alpha.detach().cpu().double()
    # prominence is judged on a lightly max-filtered profile, so noise dips do not split a ridge
    pm = (torch.nn.functional.max_pool1d(p[None, None], 17, 1, 8)[0, 0] if len(p) > 17 else p).numpy()
    loc = torch.zeros_like(p, dtype=torch.bool)
    loc[1:-1] = (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]) & (p[1:-1] > thresh)
    idx = torch.nonzero(loc).flatten()
    idx = idx[torch.argsort(p[idx], descending=True)][:400]
    da = float(a[1] - a[0]) if len(a) > 1 else 0.0
    found, kept = [], []
    for i in idx.tolist():
        if prominence and kept:
            j = bisect.bisect(kept, i)
            near = [kept[j - 1]] if j > 0 else []
            near += [kept[j]] if j < len(kept) else []
            if any(pm[min(i, k):max(i, k) + 1].min() > prominence * float(p[i]) for k in near):
                continue
        y0, y1, y2 = float(p[i - 1]), float(p[i]), float(p[i + 1])
        den = y0 - 2 * y1 + y2
        d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        al = float(a[i]) + d * da
        if any(abs(al - e) < min_sep for e in exclude) or any(abs(al - g) < min_sep for g, _ in found):
            continue
        found.append((al, y1))
        bisect.insort(kept, i)
    return found


def null_variance(x: torch.Tensor, nchan: int, N: int, conj: bool, window="hann", twin="hamming",
                  pad: int = 1) -> torch.Tensor:
    """Exact H0 variance of every SSCA cell (shape (pad·N, nchan), same layout as `ssca` with that
    `pad`): a smooth function of α, here sampled every 1/(pad·N).

    A strip cell is the time-windowed transform of Y(n) = X_k(n)·x*(n): its variance is Y's
    spectral density over α, R(α) = ∫ W_k(ν)²·S⁰(ν)·S⁰(ν − α) dν, times Σg²/(Σg)². (Exactly, it is
    R seen through the window's power response |G|²; but Y's correlation lasts only N′ samples plus
    the band's correlation time, over which g's lag response is 1, so it is R itself. On a brick-wall
    band-limited record the cells keep mean |Z|²/V at 0.9 – 1.0 down to 10⁻⁶ of the largest V, near
    a band edge erring safe through the Welch PSD's own smoothing.)"""
    dev, c, M = x.device, nchan // 2, pad * N
    f_w, S_w = psd(x, 1024, 256)
    nu = (torch.arange(M, dtype=torch.float64) - M // 2) / M                  # fine grid ν_j
    S0 = torch.from_numpy(__import__("numpy").interp(nu.numpy(), f_w.numpy(), S_w.cpu().double().numpy(),
                                                     period=1.0)).to(dev, torch.float32)
    w = make_window(window, nchan, dev)
    wc = torch.zeros(M, device=dev)
    wc[:nchan] = w
    Wc = torch.fft.fftshift(torch.fft.fft(torch.roll(wc, -c)).real)          # W(ν) on the ν_j grid
    g = make_window(twin, N, dev)
    scale = float((g ** 2).sum() / g.sum() ** 2) / float(w[c]) ** 2 / M
    F = torch.fft.fft
    fS0 = F(S0)
    V = torch.empty(M, nchan, device=dev)
    q = torch.arange(M, device=dev) - M // 2
    for k in range(nchan):
        sh = (k - c) * M // nchan                                             # f_k on the fine grid
        Wk = torch.roll(Wc, sh)
        A = Wk ** 2 * S0
        if conj:
            R = torch.fft.ifft(F(A) * fS0).real                                # Σ_j A(j)·S0(a − j)
            B = Wk * S0
            R = R + torch.fft.ifft(F(B) ** 2).real                             # X·X self-term
        else:
            R = torch.fft.ifft(F(A) * fS0.conj()).real                         # Σ_j A(j)·S0(j − a)
        a = (sh + q) % M                                                       # α-index of each strip cell
        V[:, k] = R[a].clamp(min=0)
    return V * scale


def excess(T: torch.Tensor, gamma: float, block: int = 256, z: float = 3.0, guard: int = 3) -> torch.Tensor:
    """The null's non-Gaussian excess, measured: for each block of `block` cells along a strip's α
    (dim 0), the median of T = |Z|²/V over its null cells, divided by ln 2 — 1 for an Exp(1)
    statistic. It is kept where it exceeds 1 by more than z standard errors of that median
    (1/(√n·ln 2) for n null cells), else 1. Null cells are those farther than `guard` cells from
    any cell over the threshold `gamma`; a block with fewer than a quarter of its cells null cannot
    measure its null, and keeps the Gaussian level.

    V is exact for a Gaussian null. An impulsive signal is not Gaussian: sparse impacts ringing a
    resonance have a large fourth cumulant, which adds a term to the variance of every cyclic
    periodogram cell, and the statistic then crosses a Gaussian threshold far off any feature.
    Each cell still sums thousands of samples, so off the features T stays exponential, with a
    larger mean, which the median of the null cells measures. Features can be dense — a pulse
    train puts one every 1/PRI, every 8 cells for 8 pulses of Spooner's radar — and then no cell
    is null and nothing is measured. Only an excess is applied, never a lower level."""
    N, K = T.shape
    hot = torch.nn.functional.max_pool1d((T > gamma).T.float()[None], 2 * guard + 1, 1, guard)[0].T > 0
    nb = max(N // block, 1)
    n = N // nb
    cells = torch.where(hot, torch.full_like(T, float("nan")), T)[: nb * n].reshape(nb, n, K)
    m = cells.nanmedian(dim=1).values / math.log(2)
    valid = (~cells.isnan()).sum(1)
    se = 1 / (valid.clamp(min=1).float().sqrt() * math.log(2))
    ok = (valid >= n // 4) & (m > 1 + z * se)
    fac = torch.where(ok, m, torch.ones_like(m)).repeat_interleave(n, 0)
    return torch.cat([fac, fac[-1:].expand(N - len(fac), K)]) if len(fac) < N else fac


def time_coherence(x: torch.Tensor, alpha: float, f: float, conj: bool, nfft: int = 64, segments: int = 8,
                   reach: float = 2.0) -> float:
    """p-value that the cyclic cross-spectrum at (f, α) has one complex mean in every part of the
    record: what a cycle frequency is, and what a fluke of the whole record is not.

    One STFT of the frequency-shifted pair (phases referenced to absolute time, so a feature's
    product U·V* is the same complex number in every frame on average); the frames are grouped
    into `segments` contiguous parts, z_b their means. For complex Gaussian z_b with no common
    mean, x = B·|z̄|²/s² ~ F(2, 2(B−1)), p = (1 + x/(B−1))^−(B−1). The variance s² is measured per
    cell, across time, so the test needs no model of the signal's statistics: it holds for an
    impulsive signal whose few dozen bursts make every cell of the record-wide statistic
    heavy-tailed.

    A search peak knows α to about a cell, and an error δ turns the frame products by e^{i2πδn}:
    over the record, 2πδN. So the frame products are de-rotated over δ ∈ ±reach/N in quarter
    steps and the best is kept, its p-value multiplied by the 2·reach independent offsets searched."""
    N, B = len(x), segments
    u, v = _shifted(x, alpha, conj, 0)
    U, fr, starts = stft(u, nfft, absolute=False)
    V, _, _ = stft(v, nfft, absolute=False)
    i = int(((fr.cpu().double() - f + 0.5) % 1 - 0.5).abs().argmin())
    z = (U[:, i] * V[:, i].conj()).cpu().to(torch.complex128)
    M = len(z) // B
    if M < 2:
        return 0.0                                      # too short to split: no evidence against it
    n = starts.cpu().double()[: M * B]
    d = torch.arange(-4 * reach, 4 * reach + 1, dtype=torch.float64) * 0.25 / N
    zr = z[None, : M * B] * torch.exp(-2j * math.pi * d[:, None] * n[None, :])  # (offsets, frames)
    zb = zr.reshape(len(d), B, M).mean(2)
    m = zb.mean(1)
    s2 = (zb - m[:, None]).abs().pow(2).sum(1) / (B - 1)
    stat = float((B * m.abs() ** 2 / s2.clamp(min=1e-300)).max())
    return min(1.0, 2 * reach * (1 + stat / (B - 1)) ** -(B - 1))


def search(x: torch.Tensor, nchan: int = 64, conj: bool = False, pfa: float = 1e-3, max_peaks: int = 24,
           plane: Plane | None = None, confirm: bool = True, pad: int = 2):
    """Blind cycle-frequency search with the SSCA and the standardised null statistic (the exact
    Gaussian null variance, inflated where the data show a non-Gaussian excess: `excess`). Each
    peak is then confirmed by `time_coherence` at level p_fa: a cycle frequency is the same in
    every part of the record (`confirm=False` skips it). The SSCA samples α every 1/(pad·N), so a
    cycle frequency between its grid lines is not lost to scalloping (`ssca`); a given `plane`
    brings its own.
    Returns (detections, α axis, coherence profile, coherence guide threshold). The plane's tips
    (|α| → 1, which alias α ≈ 0), the α ≈ 0 PSD itself and the cells at the Nyquist edge are excluded."""
    pl = plane or ssca(x, nchan, conj, pad=pad)
    N = int(round(pl.dt))
    pad = pl.S.shape[0] // N
    V = null_variance(x, nchan, N, conj, pad=pad)
    floor = 1e-6 * float(V.max())
    T = pl.S.abs() ** 2 / V.clamp(min=floor)
    # Bonferroni over every cell looked at, padded ones included: a bound for any correlation. (With
    # N·N′ tests instead, pad = 2 meets p_fa = 0.2 almost exactly — 0.19, 0.20 in 150 noise records —
    # as its cells approach the continuous maximum over α.)
    n_tests = pl.S.numel() / (1 if conj else 2)
    gamma = math.log(n_tests / pfa)
    T = T / excess(T, gamma, 256 * pad, guard=3 * pad).to(T.device)   # a non-Gaussian null, measured
    # A cell whose component f + α/2 or f ∓ α/2 lies within a channel width of ±½ also correlates
    # the component one period over, and books it one unit off in α: a copy of a feature that its
    # inner cells show in place. (The strip at f_k = −½ is the strip at +½.)
    A, F = torch.broadcast_tensors(pl.alpha, pl.f)
    c1, c2 = F + A / 2, (A / 2 - F) if conj else (F - A / 2)
    near = lambda c: ((c + 0.5) % 1 - 0.5).abs() > 0.5 - pl.df
    edge = (near(c1) | near(c2)).to(T.device)
    T = T.masked_fill(edge, 0.0)
    lo = -1.0 if conj else 0.0
    alpha, score = pl.profile(T, (lo, 1.0))
    _, prof = pl.profile(pl.C.abs().masked_fill(edge, 0.0), (lo, 1.0))
    keep = alpha.abs() < 1 - 2 * pl.df
    if not conj:
        keep &= alpha.abs() > 4 * pl.dalpha
    score = torch.where(keep.to(score.device), score, torch.zeros_like(score))
    found = peaks(alpha, score, gamma, min_sep=3 * pl.dalpha)[:max_peaks]
    Tf, Af, Ff = T.reshape(-1), A.reshape(-1).to(T.device), F.reshape(-1).to(T.device)
    dets = []
    for a, sc in found:
        i = min(max(int(round((a - lo) / (1.0 - lo) * len(alpha) - 0.5)), 0), len(alpha) - 1)
        near_a = (Af - a).abs() <= 1.5 * pl.dalpha
        f_peak = float(Ff[near_a][Tf[near_a].argmax()]) if bool(near_a.any()) else 0.0
        if confirm and time_coherence(x, a, f_peak, conj, nchan) > pfa:
            continue                                   # not the same in every part of the record
        dets.append(Detection(a, conj, float(prof[max(i - 1, 0): i + 2].max()), sc, f=f_peak))
    return dets, alpha, prof, threshold(1.9 * pl.K, n_tests, pfa)


def match(dets, truth, tol):
    "Attach theoretical labels to detections within `tol` of a predicted cycle frequency."
    for d in dets:
        best = min(truth, key=lambda t: abs(t.alpha - d.alpha), default=None)
        if best is not None and abs(best.alpha - d.alpha) < tol:
            d.label = best.label
    return dets


def lag_search(x: torch.Tensor, max_lag: int | None = None, n_lags: int = 4, pfa: float = 1e-3, nfft: int = 256):
    """Cycle frequencies found in the lag domain, for features the (f, α) plane spreads too thin.

    OFDM's cyclic prefix repeats the last T_cp samples of every symbol at its start, so
    x(t + T_u)·x*(t) has a mean wherever t is in a prefix: a periodic pulse train in t, with
    lines at k/(T_u + T_cp), and a peak in the time-averaged autocorrelation R⁰(τ) at τ = T_u.
    In the plane that feature is weak per cell and spread over the whole band; at its one lag it
    is a set of sine waves, resolved to 1/N.

    So: standardise each lag of R̂⁰(τ) = (1/n)Σ_t x(t + τ)x*(t) by its variance under 'stationary
    Gaussian with the measured PSD', ∫S⁰(f)² df / n (not P²/n: a band-limited process's samples are
    correlated); take the lags past R⁰'s main lobe where the standardised |R̂⁰|² is a local
    maximum over ln(L/p_fa); and look for lines in their lag products (find_lines, calibrated on
    its own). The α = 0 line is R⁰(τ) itself and is not reported. A stationary echo also makes a
    lag stand out, but its lag product has no other line, so it reports nothing.

    Returns [(τ, Line)], strongest λ first."""
    from .caf import find_lines
    N = len(x)
    L = min(max_lag or N // 4, N - 1)
    X = torch.fft.fft(x.to(torch.complex64), n=2 * N)
    r = torch.fft.ifft(X.abs() ** 2)[: L + 1].cpu().to(torch.complex128)    # Σ_t x(t + τ)·x*(t)
    n = torch.arange(N, N - L - 1, -1, dtype=torch.float64)                    # overlap at each lag
    _, S = psd(x, nfft)
    Z = r.abs() ** 2 / (n * float((S.cpu().double() ** 2).mean()))             # ~ Exp(1) per lag under the null
    gamma = math.log(L / pfa)
    below = torch.nonzero(Z[1:] < gamma).flatten()
    if not len(below):
        return []
    first = int(below[0]) + 1                                                   # the end of the main lobe
    mid = Z[first + 1:L]
    peak = (mid > Z[first:L - 1]) & (mid >= Z[first + 2:L + 1]) & (mid > gamma)
    cand = torch.nonzero(peak).flatten() + first + 1
    cand = cand[torch.argsort(Z[cand], descending=True)][:n_lags].tolist()
    out = []
    for tau in cand:
        z = x[tau:] * x[: N - tau].conj()
        out += [(tau, line) for line in find_lines(z, pfa=pfa) if abs(line.freq) > 2 / N]
    return sorted(out, key=lambda tl: -tl[1].stat)
