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
from typing import NamedTuple

import torch

from ._util import as_signal, cis_cycles, window as make_window
from .registry import estimator
from .scf import Plane, shifted, ssca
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
    found: list[tuple[float, float]] = []
    kept: list[int] = []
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
    n_psd = min(1024, 1 << (len(x).bit_length() - 1))
    hop_psd = max(1, n_psd // 4)
    f_w, S_w = psd(x, n_psd, hop=hop_psd)
    nu = (torch.arange(M, dtype=torch.float64) - M // 2) / M                  # fine grid ν_j
    np_mod = __import__("numpy")
    S0 = torch.from_numpy(np_mod.interp(nu.numpy(), f_w.numpy(), S_w.cpu().double().numpy(),
                                        period=1.0)).to(dev, torch.float32)
    Sc0: torch.Tensor | None = None
    if not conj:
        from .spectral import stft
        Xw, _, _ = stft(x, n_psd, hop_psd, "hann", absolute=False)
        w2_p = float((make_window("hann", n_psd, dev) ** 2).sum())
        neg_p = (-torch.arange(n_psd, device=dev)) % n_psd
        Sc_w = (Xw * Xw[:, neg_p]).mean(0) / w2_p
        K_p = max(1, Xw.shape[0])
        sig_mask = Sc_w.abs() ** 2 > (4.0 / K_p) * S_w * S_w[neg_p]
        if bool(sig_mask.any()):
            sc_np = torch.where(sig_mask, Sc_w, torch.zeros_like(Sc_w)).cpu().to(torch.complex128).numpy()
            re_i = np_mod.interp(nu.numpy(), f_w.numpy(), sc_np.real, period=1.0)
            im_i = np_mod.interp(nu.numpy(), f_w.numpy(), sc_np.imag, period=1.0)
            Sc0 = torch.complex(torch.from_numpy(re_i), torch.from_numpy(im_i)).to(dev, torch.complex64)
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
        sh = round((k - c) * M / nchan)                                       # f_k on the fine grid
        Wk = torch.roll(Wc, sh)
        A = Wk ** 2 * S0
        if conj:
            R = torch.fft.ifft(F(A) * fS0).real                                # Σ_j A(j)·S0(a − j)
            B = Wk * S0
            R = R + torch.fft.ifft(F(B) ** 2).real                             # X·X self-term
        else:
            R = torch.fft.ifft(F(A) * fS0.conj()).real                         # Σ_j A(j)·S0(j − a)
            if Sc0 is not None:                                                # improper / real pairing
                R = R + torch.fft.ifft(F(Wk * Sc0) * F(Wk * Sc0.conj())).real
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
    u, v = shifted(x, alpha, conj, 0)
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


def _cell_finder(A: torch.Tensor):
    """The flat indices of a plane's cells with lo ≤ α ≤ hi, for a plane whose α ascends along each
    column (each strip: SSCA, FAM, Fast-SC): a binary search per column, not a scan of every cell
    (a scan per detection cost seconds on dense scenes). Any other layout is scanned."""
    Af = A.reshape(-1)
    if A.ndim != 2:
        return lambda lo, hi: torch.nonzero((Af >= lo) & (Af <= hi)).flatten()
    cols = A.T.contiguous()                                                   # (columns, rows)
    if not bool((cols[:, 1:] >= cols[:, :-1]).all()):
        return lambda lo, hi: torch.nonzero((Af >= lo) & (Af <= hi)).flatten()
    C = cols.shape[0]
    c = torch.arange(C)

    def find(lo, hi):
        i0 = torch.searchsorted(cols, torch.full((C, 1), lo, dtype=cols.dtype)).flatten()
        i1 = torch.searchsorted(cols, torch.full((C, 1), hi, dtype=cols.dtype), right=True).flatten()
        n = int((i1 - i0).max())
        if n <= 0:
            return torch.empty(0, dtype=torch.long)
        r = i0[:, None] + torch.arange(n)[None, :]
        return (r * C + c[:, None])[r < i1[:, None]]
    return find


class SearchResult(NamedTuple):
    "What `search` found: the detections, and the cycle-domain profile (α, max_f |C|) with its H₀ guide level."
    detections: list
    alpha: torch.Tensor
    profile: torch.Tensor
    threshold: float


@estimator("search", "search", legacy=("conj", "pfa", "max_peaks", "plane", "confirm", "pad"))
def search(x: torch.Tensor, nchan: int = 64, *, conj: bool = False, pfa: float = 1e-3, max_peaks: int = 512,
           plane: Plane | None = None, confirm: bool = True, pad: int = 2) -> SearchResult:
    """Blind cycle-frequency search with the SSCA and the standardised null statistic (the exact
    Gaussian null variance, inflated where the data show a non-Gaussian excess: `excess`). Every
    peak over the threshold is reported (`max_peaks` only bounds the work: a cap of 24 once cut
    two rect BPSK's 66 conjugate cycle frequencies to their 24 most coherent, dropping one of
    theory's three strongest). Each is confirmed by `time_coherence`: a cycle frequency is the same
    in every part of the record (`confirm=False` skips it), at level p_fa over all the peaks
    confirmed (Bonferroni, as the plane's threshold is: in a heavy-tailed scene, 65 impacts in the
    record, many peaks reach the threshold and a per-peak p_fa let one fluke through). The SSCA samples
    α every 1/(pad·N), so a cycle frequency between its grid lines is not lost to scalloping
    (`ssca`); a given `plane` brings its own.

    Each detection's f is where its feature is strongest: the cell of largest |S| among the
    significant ones on its α line and on the lines α ± 1, which a sampled signal's S^α(f) repeats
    (S^(α±1)(g) = S^α(g ± ½)). A feature at high |α| lives mostly on the alias line: an α line
    covers only an arc 1 − |α| of f, and at α = 0.9 rect BPSK's is all sinc² tail.
    Returns a `SearchResult` (detections, α axis, coherence profile, coherence guide threshold),
    which unpacks as the 4-tuple it once was. The plane's tips
    (|α| → 1, which alias α ≈ 0), the α ≈ 0 PSD itself and the cells at the Nyquist edge are excluded."""
    if plane is not None:
        if plane.method != "ssca":
            raise ValueError(f"search expects an SSCA plane, got {plane.method!r}")
        if plane.conj != conj:
            raise ValueError(f"plane has conj={plane.conj}, but search was called with conj={conj}")
        pl, nchan = plane, plane.S.shape[1]
    else:
        pl = ssca(x, nchan, conj=conj, pad=pad)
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
    Tf, Ff = T.reshape(-1).cpu(), F.reshape(-1)                          # the axes are exact: float64, CPU
    Sf = pl.S.abs().reshape(-1).cpu()
    cells = _cell_finder(A)
    dets = []
    for a, sc in found:
        i = min(max(int(round((a - lo) / (1.0 - lo) * len(alpha) - 0.5)), 0), len(alpha) - 1)
        f_peak: float = 0.0
        best: float | None = None
        for shift in (0.0, -1.0, 1.0):              # the line itself and its aliases α ∓ 1, at f ± ½
            on = cells(a + shift - 1.5 * pl.dalpha, a + shift + 1.5 * pl.dalpha)
            if not len(on):
                continue
            sig = on[Tf[on] > gamma]
            pick = sig if len(sig) else (on if shift == 0.0 else None)
            if pick is None:
                continue
            j = int(pick[Sf[pick].argmax()])
            if best is None or float(Sf[j]) > best:
                best, f_peak = float(Sf[j]), float((Ff[j] - shift / 2 + 0.5) % 1 - 0.5)
        near_a = cells(a - 1.5 * pl.dalpha, a + 1.5 * pl.dalpha)   # the evidence: the cell whose
        f_test = float(Ff[near_a[Tf[near_a].argmax()]]) if len(near_a) else f_peak   # statistic found it
        if confirm and time_coherence(x, a, f_test, conj, nchan) > pfa / len(found):
            continue                                   # not the same in every part of the record
        dets.append(Detection(a, conj, float(prof[max(i - 1, 0): i + 2].max()), sc, f=f_peak))
    return SearchResult(dets, alpha, prof, threshold(1.9 * pl.K, n_tests, pfa))


def match(dets, truth, tol, rel=0.0):
    """Attach theoretical labels to detections within tol + rel·|α| of a predicted cycle frequency.
    `truth` holds features (with .alpha, .label) or dicts with those keys."""
    get = lambda t, k: t[k] if isinstance(t, dict) else getattr(t, k)
    for d in dets:
        best = min(truth, key=lambda t: abs(get(t, "alpha") - d.alpha), default=None)
        if best is not None and abs(get(best, "alpha") - d.alpha) < tol + rel * abs(d.alpha):
            d.label = get(best, "label")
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

    A spectral line would hide all of it: a sine wave's R⁰(τ) never decays, so no lag is past the
    main lobe (DVB-T's continual pilots would hide its prefix), and its products are deterministic,
    not part of a Gaussian null. So x's own sine waves (first-order lines, each refined to its ML
    frequency) are subtracted first, as the first-order moments are before a cumulant.

    Returns [(τ, Line)], strongest λ first."""
    from .caf import find_lines, ml_frequency
    x = as_signal(x)
    N = len(x)
    t = torch.arange(N, dtype=torch.float64)
    for line in find_lines(x, pfa=pfa):
        fr = ml_frequency(x, line.freq, 1 / N)
        e = cis_cycles(fr * t).to(torch.complex64).to(x.device)
        x = x - (x * e.conj()).mean() * e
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
    cand_lags = cand[torch.argsort(Z[cand], descending=True)][:n_lags].tolist()
    out = []
    for tau in cand_lags:
        z = x[tau:] * x[: N - tau].conj()
        out += [(tau, line) for line in find_lines(z, pfa=pfa) if abs(line.freq) > 2 / N]
    return sorted(out, key=lambda tl: -tl[1].stat)
