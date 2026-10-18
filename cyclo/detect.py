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
from .scf import Plane, ssca
from .spectral import psd


@dataclass
class Detection:
    alpha: float
    conj: bool
    strength: float      # peak |C| at this cycle frequency (spectral coherence)
    score: float = 0.0   # peak standardised statistic |Z|²/V
    label: str = ""      # matched theoretical label, if any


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


def null_variance(x: torch.Tensor, nchan: int, N: int, conj: bool, window="hann", twin="hamming") -> torch.Tensor:
    "Exact H0 variance of every SSCA cell (shape (N, nchan), same layout as `ssca`)."
    dev, c = x.device, nchan // 2
    f_w, S_w = psd(x, 1024, 256)
    nu = (torch.arange(N, dtype=torch.float64) - N // 2) / N                  # fine grid ν_j
    S0 = torch.from_numpy(__import__("numpy").interp(nu.numpy(), f_w.numpy(), S_w.cpu().double().numpy(),
                                                     period=1.0)).to(dev, torch.float32)
    w = make_window(window, nchan, dev)
    wc = torch.zeros(N, device=dev)
    wc[:nchan] = w
    Wc = torch.fft.fftshift(torch.fft.fft(torch.roll(wc, -c)).real)          # W(ν) on the ν_j grid
    g = make_window(twin, N, dev)
    scale = float((g ** 2).sum() / g.sum() ** 2) / float(w[c]) ** 2 / N
    F = torch.fft.fft
    fS0 = F(S0)
    V = torch.empty(N, nchan, device=dev)
    q = torch.arange(N, device=dev) - N // 2
    for k in range(nchan):
        sh = (k - c) * N // nchan                                             # f_k on the fine grid
        Wk = torch.roll(Wc, sh)
        A = Wk ** 2 * S0
        if conj:
            R = torch.fft.ifft(F(A) * fS0).real                                # Σ_j A(j)·S0(a − j)
            B = Wk * S0
            R = R + torch.fft.ifft(F(B) ** 2).real                             # X·X self-term
        else:
            R = torch.fft.ifft(F(A) * fS0.conj()).real                         # Σ_j A(j)·S0(j − a)
        a = (sh + q) % N                                                       # α-index of each strip cell
        V[:, k] = R[a].clamp(min=0)
    return V * scale


def search(x: torch.Tensor, nchan: int = 64, conj: bool = False, pfa: float = 1e-3, max_peaks: int = 24,
           plane: Plane | None = None):
    """Blind cycle-frequency search with the SSCA and the standardised null statistic.
    Returns (detections, α axis, coherence profile, coherence guide threshold). The plane's tips
    (|α| → 1, which alias α ≈ 0), the α ≈ 0 PSD itself and the cells at the Nyquist edge are excluded."""
    pl = plane or ssca(x, nchan, conj)
    N = pl.S.shape[0]
    V = null_variance(x, nchan, N, conj)
    floor = 1e-6 * float(V.max())
    T = pl.S.abs() ** 2 / V.clamp(min=floor)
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
    n_tests = pl.S.numel() / (1 if conj else 2)
    gamma = math.log(n_tests / pfa)
    keep = alpha.abs() < 1 - 2 * pl.df
    if not conj:
        keep &= alpha.abs() > 4 * pl.dalpha
    score = torch.where(keep.to(score.device), score, torch.zeros_like(score))
    found = peaks(alpha, score, gamma, min_sep=3 * pl.dalpha)[:max_peaks]
    dets = []
    for a, sc in found:
        i = min(max(int(round((a - lo) / (1.0 - lo) * len(alpha) - 0.5)), 0), len(alpha) - 1)
        dets.append(Detection(a, conj, float(prof[max(i - 1, 0): i + 2].max()), sc))
    return dets, alpha, prof, threshold(1.9 * pl.K, n_tests, pfa)


def match(dets, truth, tol):
    "Attach theoretical labels to detections within `tol` of a predicted cycle frequency."
    for d in dets:
        best = min(truth, key=lambda t: abs(t.alpha - d.alpha), default=None)
        if best is not None and abs(best.alpha - d.alpha) < tol:
            d.label = best.label
    return dets
