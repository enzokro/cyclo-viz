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
from typing import Any, NamedTuple

import numpy as np
import torch

from ._util import as_signal, cis_cycles, window as make_window
from .registry import estimator
from .scf import Plane, _ssca_core
from .spectral import centered_freqs, frames, psd, stft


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
                  pad: int = 1, _psd_cache: dict[str, Any] | None = None) -> torch.Tensor:
    """Exact H0 variance of every SSCA cell (shape (pad·N, nchan), same layout as `ssca` with that
    `pad`): a smooth function of α, here sampled every 1/(pad·N).

    A strip cell is the time-windowed transform of Y(n) = X_k(n)·x*(n): its variance is Y's
    spectral density over α, R(α) = ∫ W_k(ν)²·S⁰(ν)·S⁰(ν − α) dν, times Σg²/(Σg)². Because S⁰(ν) is
    estimated at `n_psd ≤ 1024` channels and w has length `nchan`, R(α) is strictly bandlimited in
    lag to `n_psd + nchan` samples, so evaluating all `nchan` convolutions in one batched FFT on an
    oversampled grid `Mc` (multiple of `nchan`, ≥ 4·n_psd) and linearly interpolating onto `pad·N`
    agrees to < 10⁻³ (~0.004 dB) in O(nchan · Mc log Mc) instead of O(nchan · M log M)."""
    dev, c, M = x.device, nchan // 2, pad * N
    n_psd = min(1024, 1 << (len(x).bit_length() - 1))
    hop_psd = max(1, n_psd // 4)
    if _psd_cache is not None and "f_w" in _psd_cache:
        f_w, S_w, Xw = _psd_cache["f_w"], _psd_cache["S_w"], _psd_cache["Xw"]
    else:
        Xw, f_w, _ = stft(x, n_psd, hop_psd, "hann", absolute=False)
        w2_p0 = (make_window("hann", n_psd, dev) ** 2).sum()
        S_w = (Xw.abs() ** 2).mean(0) / w2_p0
        if _psd_cache is not None:
            _psd_cache["f_w"], _psd_cache["S_w"], _psd_cache["Xw"] = f_w, S_w, Xw
    step = 1 << int(math.ceil(math.log2(max(64, math.ceil(4 * n_psd / max(nchan, 1))))))
    Mc = step * nchan if (M > step * nchan and M % nchan == 0) else M
    nu = (torch.arange(Mc, dtype=torch.float64) - Mc // 2) / Mc                  # fine grid ν_j
    S0 = torch.from_numpy(np.interp(nu.numpy(), f_w.numpy(), S_w.cpu().double().numpy(),
                                    period=1.0)).to(dev, torch.float32)
    Sc0: torch.Tensor | None = None
    if not conj:
        w2_p = float((make_window("hann", n_psd, dev) ** 2).sum())
        neg_p = (-torch.arange(n_psd, device=dev)) % n_psd
        Sc_w = (Xw * Xw[:, neg_p]).mean(0) / w2_p
        K_p = max(1, Xw.shape[0])
        sig_mask = Sc_w.abs() ** 2 > (4.0 / K_p) * S_w * S_w[neg_p]
        if bool(sig_mask.any()):
            sc_np = torch.where(sig_mask, Sc_w, torch.zeros_like(Sc_w)).cpu().to(torch.complex128).numpy()
            re_i = np.interp(nu.numpy(), f_w.numpy(), sc_np.real, period=1.0)
            im_i = np.interp(nu.numpy(), f_w.numpy(), sc_np.imag, period=1.0)
            Sc0 = torch.complex(torch.from_numpy(re_i), torch.from_numpy(im_i)).to(dev, torch.complex64)
    w = make_window(window, nchan, dev)
    wc = torch.zeros(Mc, device=dev)
    wc[:nchan] = w
    Wc = torch.fft.fftshift(torch.fft.fft(torch.roll(wc, -c)).real)          # W(ν) on the ν_j grid
    g = make_window(twin, N, dev)
    scale = float((g ** 2).sum() / g.sum() ** 2) / float(w[c]) ** 2 / Mc
    sh = torch.round((torch.arange(nchan, dtype=torch.float64) - c) * (Mc / nchan)).long().to(dev)
    j_idx = torch.arange(Mc, device=dev)[None, :]
    Wk = Wc[(j_idx - sh[:, None]) % Mc]
    F = torch.fft.fft
    fS0 = F(S0)[None, :]
    A = (Wk * Wk) * S0[None, :]
    if conj:
        B = Wk * S0[None, :]
        R = torch.fft.ifft(F(A, dim=-1) * fS0, dim=-1).real + torch.fft.ifft(F(B, dim=-1) ** 2, dim=-1).real
    else:
        R = torch.fft.ifft(F(A, dim=-1) * fS0.conj(), dim=-1).real
        if Sc0 is not None:
            R = R + torch.fft.ifft(F(Wk * Sc0[None, :], dim=-1) * F(Wk * Sc0.conj()[None, :], dim=-1), dim=-1).real
    qc = torch.arange(Mc, device=dev) - Mc // 2
    Vc = (R.gather(1, (sh[:, None] + qc[None, :]) % Mc).clamp(min=0) * scale).T.contiguous()
    if Mc == M:
        return Vc
    pos = torch.arange(M, device=dev, dtype=torch.float32) * (Mc / M)
    i0 = pos.long()
    frac = (pos - i0.float())[:, None]
    return Vc[i0] + frac * (Vc[(i0 + 1) % Mc] - Vc[i0])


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
    if not bool((T > gamma).any()):
        hot = None
    else:
        hot = torch.nn.functional.max_pool1d((T > gamma).T.float()[None], 2 * guard + 1, 1, guard)[0].T > 0
    nb = max(N // block, 1)
    n = N // nb
    if hot is None:
        cells = T[: nb * n].reshape(nb, n, K)
        s = torch.sort(cells, dim=1).values
        m = s[:, (n - 1) // 2, :] / math.log(2)
        valid = torch.full((nb, K), n, device=T.device, dtype=torch.long)
    else:
        cells = torch.where(hot, torch.full_like(T, float("inf")), T)[: nb * n].reshape(nb, n, K)
        s = torch.sort(cells, dim=1).values
        valid = (~hot[: nb * n].reshape(nb, n, K)).sum(1)
        mid = ((valid - 1).clamp(min=0) // 2)[:, None, :]
        m = s.gather(1, mid).squeeze(1) / math.log(2)
    se = 1 / (valid.clamp(min=1).float().sqrt() * math.log(2))
    ok = (valid >= n // 4) & (m > 1 + z * se)
    fac = torch.where(ok, m, torch.ones_like(m)).repeat_interleave(n, 0)
    return torch.cat([fac, fac[-1:].expand(N - len(fac), K)]) if len(fac) < N else fac


def _batch_time_coherence(x: torch.Tensor, pairs: list[tuple[float, float]], conj: bool, nfft: int = 64,
                          segments: int = 8, reach: float = 2.0) -> list[float]:
    "Evaluate `time_coherence` across multiple `(alpha, f)` candidates in one batched sub-band GEMM."
    if not pairs:
        return []
    xs = as_signal(x)
    N, B, hop = len(xs), segments, max(1, nfft // 4)
    M_tot = (N - nfft) // hop + 1 if N >= nfft else 0
    M = M_tot // B
    if M < 2:
        return [0.0] * len(pairs)
    K_used = M * B
    X_fr = frames(xs, nfft, hop)[:K_used]
    fr = centered_freqs(nfft)
    r = torch.arange(nfft, dtype=torch.float64)
    w = make_window("hann", nfft).double()
    cols = []
    alphas = []
    for alpha, f in pairs:
        i = int(((fr - f + 0.5) % 1 - 0.5).abs().argmin())
        fi = float(fr[i])
        f1 = fi + alpha / 2
        f2 = (alpha / 2 - fi) if conj else (fi - alpha / 2)
        cols.append(w * cis_cycles(-f1 * r))
        cols.append(w * cis_cycles(-f2 * r))
        alphas.append(alpha)
    W = torch.stack(cols, dim=1).to(torch.complex64).to(xs.device)
    UV = (X_fr @ W).cpu().to(torch.complex128).reshape(K_used, len(pairs), 2)
    n = hop * torch.arange(K_used, dtype=torch.float64)
    a_vec = torch.tensor(alphas, dtype=torch.float64)
    z = (UV[:, :, 0] * (UV[:, :, 1] if conj else UV[:, :, 1].conj())) * cis_cycles(-n[:, None] * a_vec[None, :])
    d = torch.arange(-4 * reach, 4 * reach + 1, dtype=torch.float64) * 0.25 / N
    rot = cis_cycles(-d[:, None] * n[None, :])                      # (offsets, frames)
    # zr: (offsets, frames, peaks) -> (offsets, B, M, peaks) -> mean over M -> (offsets, B, peaks)
    zb = (rot[:, :, None] * z[None, :, :]).reshape(len(d), B, M, len(pairs)).mean(2)
    m = zb.mean(1)                                                  # (offsets, peaks)
    s2 = (zb - m[:, None, :]).abs().pow(2).sum(1) / (B - 1)
    stats = (B * m.abs() ** 2 / s2.clamp(min=1e-300)).amax(0)
    return [min(1.0, 2 * reach * (1 + float(st) / (B - 1)) ** -(B - 1)) for st in stats]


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
    return _batch_time_coherence(x, [(alpha, f)], conj, nfft=nfft, segments=segments, reach=reach)[0]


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

    def _repr_html_(self):
        top = ", ".join(f"{d.alpha:+.4f} (|C|={d.strength:.2f})" for d in self.detections[:5])
        more = f" +{len(self.detections) - 5} more" if len(self.detections) > 5 else ""
        return (f"<code>SearchResult(<b>{len(self.detections)} detections</b>, "
                f"H₀ guide={self.threshold:.3f}" + (f": {top}{more}" if top else "") + ")</code>")


def _ssca_lattice_profile(Vm: torch.Tensor, N: int, pad: int, conj: bool) -> tuple[torch.Tensor, torch.Tensor]:
    "Exact integer-lattice cycle-domain max-profile for an SSCA plane (`M = pad·N`, `M % Np == 0`)."
    M, Np = Vm.shape
    S_step = M // Np
    cc = Np // 2
    bins = 2 * N if conj else N
    lo = -1.0 if conj else 0.0
    tot = bins * pad
    base = M // 2 if conj else -M // 2
    fine = torch.zeros(tot, dtype=Vm.dtype, device=Vm.device)
    for k in range(Np):
        off_k = base + (k - cc) * S_step
        r0 = max(0, -off_k)
        r1 = min(M, tot - off_k)
        if r0 < r1:
            dst = fine[off_k + r0: off_k + r1]
            torch.maximum(dst, Vm[r0:r1, k], out=dst)
    centres = lo + (torch.arange(bins, dtype=torch.float64) + 0.5) * (1.0 - lo) / bins
    return centres, fine.reshape(bins, pad).amax(-1)


@estimator("search", "search", legacy=("conj", "pfa", "max_peaks", "plane", "confirm", "pad"))
def search(x: torch.Tensor, nchan: int = 64, *, conj: bool = False, pfa: float = 1e-3, max_peaks: int = 512,
           plane: Plane | None = None, confirm: bool = True, pad: int = 2,
           _stft=None, _psd_cache: dict[str, Any] | None = None) -> SearchResult:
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
        S_pl, C_pl = pl.S, pl.C
        N = int(round(pl.dt))
        M = S_pl.shape[0]
        pad = M // N
        df, dalpha, K_eff = pl.df, pl.dalpha, pl.K
        fk = None
    else:
        S_pl, C_pl, fk, N, M = _ssca_core(x, nchan, conj=conj, pad=pad, _stft=_stft, full_axes=False)
        df, dalpha, K_eff = 1.0 / nchan, 1.0 / N, N / nchan
        pl = None

    V = null_variance(x, nchan, N, conj, pad=pad, _psd_cache=_psd_cache)
    floor = 1e-6 * float(V.max())
    S_abs = S_pl.abs()
    T = (S_abs * S_abs) / V.clamp(min=floor)
    # Bonferroni over every cell looked at, padded ones included: a bound for any correlation. (With
    # N·N′ tests instead, pad = 2 meets p_fa = 0.2 almost exactly — 0.19, 0.20 in 150 noise records —
    # as its cells approach the continuous maximum over α.)
    n_tests = S_pl.numel() / (1 if conj else 2)
    gamma = math.log(n_tests / pfa)
    T = T / excess(T, gamma, 256 * pad, guard=3 * pad).to(T.device)   # a non-Gaussian null, measured
    lo = -1.0 if conj else 0.0

    # Fast exact 1-D edge masking & integer-lattice profile when running on SSCA's native grid
    if pl is None and fk is not None and M % nchan == 0:
        qm = (torch.arange(M, dtype=torch.float64) - M // 2) / M
        bad_col = (((fk + 0.5) % 1 - 0.5).abs() > 0.5 - df).to(T.device)
        c2_1d = qm if conj else -qm
        bad_row = (((c2_1d + 0.5) % 1 - 0.5).abs() > 0.5 - df).to(T.device)
        T[bad_row, :] = 0.0
        T[:, bad_col] = 0.0
        C_abs = C_pl.clone() if not C_pl.is_complex() else C_pl.abs()
        C_abs[bad_row, :] = 0.0
        C_abs[:, bad_col] = 0.0
        alpha, score = _ssca_lattice_profile(T, N, pad, conj)
        _, prof = _ssca_lattice_profile(C_abs, N, pad, conj)
        k_col = torch.arange(nchan)

        def cells_fn(lo_a: float, hi_a: float) -> torch.Tensor:
            i0 = torch.ceil(M * (lo_a - fk) + M // 2).long().clamp(0, M)
            i1 = (torch.floor(M * (hi_a - fk) + M // 2).long() + 1).clamp(0, M)
            cnt = int((i1 - i0).max())
            if cnt <= 0:
                return torch.empty(0, dtype=torch.long)
            r = i0[:, None] + torch.arange(cnt)[None, :]
            return (r * nchan + k_col[:, None])[r < i1[:, None]]

        def f_at(flat_j: int) -> float:
            r_j, k_j = divmod(flat_j, nchan)
            fk_v = float(fk[k_j])
            a_j = fk_v + (r_j - M // 2) / M
            return fk_v - 0.5 * a_j

        cells = cells_fn
    else:
        assert pl is not None
        A, F = torch.broadcast_tensors(pl.alpha, pl.f)
        c1, c2 = F + A / 2, (A / 2 - F) if conj else (F - A / 2)
        near = lambda c: ((c + 0.5) % 1 - 0.5).abs() > 0.5 - df
        edge = (near(c1) | near(c2)).to(T.device)
        T = T.masked_fill(edge, 0.0)
        alpha, score = pl.profile(T, (lo, 1.0))
        _, prof = pl.profile(C_pl.abs().masked_fill(edge, 0.0), (lo, 1.0))
        Ff = F.reshape(-1)
        f_at = lambda flat_j: float(Ff[flat_j])
        cells = _cell_finder(A)

    keep = alpha.abs() < 1 - 2 * df
    if not conj:
        keep &= alpha.abs() > 4 * dalpha
    score = torch.where(keep.to(score.device), score, torch.zeros_like(score))
    found = peaks(alpha, score, gamma, min_sep=3 * dalpha)[:max_peaks]
    Tf = T.reshape(-1).cpu()
    Sf = S_abs.reshape(-1).cpu()
    raw_cands: list[tuple[float, float, float, float, int]] = []
    for a, sc in found:
        i = min(max(int(round((a - lo) / (1.0 - lo) * len(alpha) - 0.5)), 0), len(alpha) - 1)
        f_peak: float = 0.0
        best: float | None = None
        for shift in (0.0, -1.0, 1.0):              # the line itself and its aliases α ∓ 1, at f ± ½
            on = cells(a + shift - 1.5 * dalpha, a + shift + 1.5 * dalpha)
            if not len(on):
                continue
            sig = on[Tf[on] > gamma]
            pick = sig if len(sig) else (on if shift == 0.0 else None)
            if pick is None:
                continue
            j = int(pick[Sf[pick].argmax()])
            if best is None or float(Sf[j]) > best:
                best, f_peak = float(Sf[j]), (f_at(j) - shift / 2 + 0.5) % 1 - 0.5
        near_a = cells(a - 1.5 * dalpha, a + 1.5 * dalpha)   # the evidence: the cell whose
        f_test = f_at(int(near_a[Tf[near_a].argmax()])) if len(near_a) else f_peak
        raw_cands.append((a, sc, f_peak, f_test, i))

    if confirm and raw_cands:
        pvals = _batch_time_coherence(x, [(a, ft) for a, _, _, ft, _ in raw_cands], conj, nchan)
        limit = pfa / len(found)
        dets = [Detection(a, conj, float(prof[max(i - 1, 0): i + 2].max()), sc, f=fp)
                for (a, sc, fp, _, i), pv in zip(raw_cands, pvals) if pv <= limit]
    else:
        dets = [Detection(a, conj, float(prof[max(i - 1, 0): i + 2].max()), sc, f=fp)
                for a, sc, fp, _, i in raw_cands]
    return SearchResult(dets, alpha, prof, threshold(1.9 * K_eff, n_tests, pfa))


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
