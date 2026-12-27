"""Spectral correlation estimators.

The spectral correlation function (SCF) measures how strongly the spectral components of x at
f + α/2 and f − α/2 are correlated:

    S_x^α(f)  = lim  Δf·⟨ X_Δf(t, f + α/2) · X_Δf*(t, f − α/2) ⟩_Δt          (non-conjugate)
    S_x*^α(f) = lim  Δf·⟨ X_Δf(t, f + α/2) · X_Δf (t, α/2 − f) ⟩_Δt          (conjugate)

and the spectral coherence normalises it by the two powers, C^α(f) = S^α(f)/√(S⁰(f+α/2)·S⁰(f∓α/2)),
so |C| ∈ [0, 1] is a correlation coefficient between two sub-bands. For a stationary signal every
α ≠ 0 gives zero; a cyclostationary signal has a discrete set of α (cycle frequencies) where it
does not.

Estimators here (all torch, any device; Δf = spectral resolution, Δt = integration time, and
reliability needs Δt·Δf ≫ 1 — Gardner's resolution product):

  scf_slice  one α, time-smoothed: Welch cross-spectrum of u = x·e^{−iπαt} and v = x·e^{+iπαt}
             (Gardner's frequency-shift view: shift both components to f, then cross-correlate)
  scf_fsm    one α, frequency-smoothed cyclic periodogram (high α-resolution 1/N)
  fam        the whole (f, α) plane: FFT Accumulation Method (Roberts, Brown & Loomis 1991)
  ssca       the whole plane at α-resolution 1/N: Strip Spectral Correlation Analyzer
             (Brown & Loomis 1993) — the workhorse for blind cycle-frequency search
  cms        cyclic modulation spectrum (Antoni): the spectrum of each band's squared envelope,
             the fast low-α estimator used for machinery diagnostics
  fast_sc    Fast Spectral Correlation (Antoni, Xin & Hamzaoui 2017): the cyclic modulation
             spectra of every pair of channels p bins apart, each equalised for its offset from
             the strip centre p·Δf — the whole plane at α-resolution 1/N for the cost of P CMSs
"""
import math
from dataclasses import dataclass

import torch

from ._util import as_signal, cis_cycles, cumsum, ramp, window as make_window
from .registry import attach, contract, estimator
from .spectral import demod, demodulate, stft


@dataclass
class Plane:
    """A sampled (f, α) plane. `alpha` and `f` broadcast against S (FAM: a column and a row;
    SSCA: full 2-D arrays, because its strips are slanted)."""
    S: torch.Tensor
    C: torch.Tensor
    alpha: torch.Tensor
    f: torch.Tensor
    conj: bool
    method: str
    df: float
    dalpha: float
    dt: float
    K: float              # effective number of averages ≈ Δt·Δf (sets the coherence noise floor)

    def __post_init__(self):              # the axes are exact: float64, on the CPU (MPS has no float64)
        self.alpha = torch.as_tensor(self.alpha).detach().to("cpu", torch.float64)
        self.f = torch.as_tensor(self.f).detach().to("cpu", torch.float64)

    def axes(self, device=None, dtype=torch.float32):
        "(α, f) broadcast to S's shape, for computing beside S on `device` (float32: MPS has no float64)."
        A, F = torch.broadcast_tensors(self.alpha, self.f)
        return (torch.broadcast_to(A, self.S.shape).to(device or self.S.device, dtype),
                torch.broadcast_to(F, self.S.shape).to(device or self.S.device, dtype))

    def _flat(self, use):
        V = use if torch.is_tensor(use) else (self.C if use == "C" else self.S).abs()
        A, F = torch.broadcast_tensors(self.alpha.to(V.device, torch.float32), self.f.to(V.device, torch.float32))
        A, F = torch.broadcast_to(A, V.shape), torch.broadcast_to(F, V.shape)
        return V.reshape(-1), A.reshape(-1), F.reshape(-1)

    def profile(self, use="C", alpha_range=(0.0, 1.0), bins=None):
        "Cycle-domain profile: max over f of |C| (or |S|, or a given magnitude tensor) per α-bin."
        lo, hi = alpha_range
        bins = bins or max(1, int(round((hi - lo) / self.dalpha)))
        V, A, _ = self._flat(use)
        idx = torch.floor((A - lo) / (hi - lo) * bins).long()
        ok = (idx >= 0) & (idx < bins)
        out = torch.zeros(bins, device=V.device).scatter_reduce_(0, idx[ok], V[ok], "amax")
        centres = lo + (torch.arange(bins, dtype=torch.float64) + 0.5) * (hi - lo) / bins
        return centres, out

    def image(self, rows=512, cols=128, alpha_range=(0.0, 1.0), use="C"):
        "Max-pooled |C| (or |S|) on a display grid: rows over α_range, cols over f ∈ [−½, ½)."
        lo, hi = alpha_range
        V, A, F = self._flat(use)
        r = torch.floor((A - lo) / (hi - lo) * rows).long()
        c = torch.floor((F + 0.5) * cols).long()
        ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
        img = torch.zeros(rows * cols, device=V.device).scatter_reduce_(0, (r * cols + c)[ok], V[ok], "amax")
        return img.reshape(rows, cols)

    def _repr_html_(self):
        kind = "conjugate" if self.conj else "non-conjugate"
        return (f"<code>Plane(<b>{self.method}</b>, {kind}, shape={tuple(self.S.shape)}, "
                f"Δf={self.df:.4g}, Δα={self.dalpha:.4g}, K={self.K:.1f})</code>")


@dataclass
class Slice:
    """One cycle frequency's estimate: f, S^α(f), C^α(f), and (with `err`) each cell's standard
    error E. It unpacks, and indexes, as the tuple it replaces: (f, S, C), or (f, S, C, E)."""
    f: torch.Tensor
    S: torch.Tensor
    C: torch.Tensor
    E: torch.Tensor | None = None
    alpha: float = 0.0
    conj: bool = False
    method: str = "tsm"

    def _tuple(self):
        return (self.f, self.S, self.C) if self.E is None else (self.f, self.S, self.C, self.E)

    def __iter__(self):
        return iter(self._tuple())

    def __getitem__(self, i):
        return self._tuple()[i]

    def __len__(self):
        return len(self._tuple())

    def _repr_html_(self):
        kind = "conj" if self.conj else "NC"
        peak = float(self.C.abs().max()) if self.C.numel() else 0.0
        return (f"<code>Slice(<b>{self.method}</b>, {kind} α={self.alpha:+.5f}, "
                f"n={len(self.f)}, max|C|={peak:.3f}, err={self.E is not None})</code>")


def _coherence(S, d1, d2, floor):
    den = torch.sqrt(d1 * d2)
    return torch.where(den > floor, S / den.clamp(min=1e-30), torch.zeros_like(S))


def shifted(x, alpha, conj=False, n0=0):
    "u = x·e^{−iπαn},  v = x·e^{+iπαn}  (or x*·e^{+iπαn} for the conjugate SCF)."
    u = x * ramp(-alpha / 2, len(x), n0, x.device)
    v = (x.conj() if conj else x) * ramp(alpha / 2, len(x), n0, x.device)
    return u, v


_shifted = shifted


def welch_variance(window: str, nfft: int, hop: int, frames: int) -> float:
    """Welch's variance-reduction factor V of an average of `frames` windowed cross-periodograms
    at hop `hop`: E|Ŝ − S|² ≈ V·S_u(f)·S_v(f) for Gaussian data whose spectra are smooth over the
    window's resolution. 1/frames without overlap; with overlap the frames correlate through the
    window's autocorrelation ρ(m): V = (1/K)·Σ_|j|<K (1 − |j|/K)·ρ(j·hop)². (Antoni's CPS_W
    reports the same factor for its confidence intervals.)"""
    w = make_window(window, nfft).double()
    rho = torch.stack([(w[: nfft - m] * w[m:]).sum() for m in range(0, nfft, hop)]) / (w ** 2).sum()
    j = torch.arange(len(rho), dtype=torch.float64)
    return float((rho[0] ** 2 + 2 * ((1 - j[1:] / frames).clamp(min=0) * rho[1:] ** 2).sum()) / frames)


@estimator("scf_slice", "slice", legacy=("hop", "window", "conj", "n0", "err"), aliases={"nfft": "nchan"})
def scf_slice(x, alpha, nchan=256, *, hop=None, window="hann", conj=False, n0=0, err=False):
    """S^α(f) and C^α(f) at one cycle frequency by time smoothing (TSM), `nchan`-point frames.
    Returns a `Slice` (f, S, C), with `err` also E, each cell's standard error:

      err=True          the Gaussian error bar, E|Ŝ − S|² = E² for Gaussian data, proper or not:
                        V·(S_u·S_v + |S_c|²), V Welch's variance-reduction factor
                        (`welch_variance`), S_c the conjugate SCF at 2f (an improper signal's
                        second pairing; BPSK's spread exceeds V·S_u·S_v by 63% where 2f is one of
                        its conjugate cycle frequencies). A sub-Gaussian signal (PSK, QAM) has a
                        negative fourth cumulant, so E overstates its spread, by 6–19% for rect
                        BPSK: it errs safe.
      err="jackknife"   a delete-one-block jackknife over the frames: model-free, calibrated on
                        average (1.00–1.08 for BPSK and QPSK), noisier per cell.

    Gardner's frequency-shift view, literally: the spectral components at f ± α/2 are both
    moved to f by u = x·e^{−iπαt}, v = x·e^{+iπαt}, and the SCF is just their cross-spectrum."""
    u, v = _shifted(x, alpha, conj, n0)
    U, f, starts = stft(u, nchan, hop, window, n0=n0, absolute=False)
    V, _, _ = stft(v, nchan, hop, window, n0=n0, absolute=False)
    w2 = (make_window(window, nchan, x.device) ** 2).sum()
    S = (U * V.conj()).mean(0) / w2
    Su, Sv = (U.abs() ** 2).mean(0) / w2, (V.abs() ** 2).mean(0) / w2
    C = _coherence(S, Su, Sv, 1e-4 * torch.maximum(Su.max(), Sv.max()))
    E = None
    if err == "jackknife":
        E = _jackknife(U * V.conj() / w2)
    elif err:
        Vr = welch_variance(window, nchan, hop or nchan // 4, U.shape[0])
        # an improper signal (BPSK: E[x·x] ≠ 0) adds Isserlis' second pairing, |E[U·V]|², the
        # conjugate SCF at 2f: frame products referenced to absolute time accumulate it, and its
        # excess over its own noise floor V·Su·Sv is the term (0 for a proper signal)
        D = demod(nchan, starts, x.device)
        Sc2 = ((U * V * (D * D)).mean(0) / w2).abs() ** 2
        E = torch.sqrt(Vr * (Su * Sv + (Sc2 - Vr * Su * Sv).clamp(min=0)))
    return Slice(f, S, C, E, float(alpha), conj, "tsm")


def _jackknife(P, blocks: int = 16):
    """Delete-one-block jackknife standard error of the mean over frames of P (frames, cells), the
    frames in `blocks` contiguous blocks (Thomson & Chave, 1991): model-free, so it carries what a
    Gaussian error bar cannot (a fourth-order cumulant, an improper pairing), at the price of a
    noisier E per cell (relative spread about √(2/(B − 1)))."""
    K = P.shape[0]
    B = max(2, min(blocks, K // 2))
    b = torch.arange(K, device=P.device) * B // K
    Sb = torch.zeros(B, P.shape[1], dtype=P.dtype, device=P.device).index_add_(0, b, P)
    nb = torch.bincount(b, minlength=B).to(P.real.dtype)
    loo = (P.sum(0)[None, :] - Sb) / (K - nb)[:, None]
    return torch.sqrt((B - 1) / B * (loo - loo.mean(0)).abs().pow(2).sum(0))


def _smooth_circ(z, L):
    "Circular moving average over L bins along the last axis (via cumulative sums)."
    if L <= 1:
        return z
    n = z.shape[-1]
    zz = torch.cat([z[..., -(L // 2):], z, z[..., : L - L // 2]], -1)
    c = cumsum(zz, -1)
    c = torch.cat([torch.zeros_like(c[..., :1]), c], -1)
    return (c[..., L: L + n] - c[..., :n]) / L


@estimator("scf_fsm", "slice", legacy=("df", "conj", "window", "n0", "points"))
def scf_fsm(x, alpha, *, df=1 / 128, conj=False, window="hann", n0=0, points=None):
    """S^α(f) and C^α(f) at one α by frequency smoothing: the cyclic periodogram U·V*/N of the
    whole block, averaged over Δf. α-resolution ≈ 1/N, reliability N·Δf. Returns a `Slice` (f, S, C)."""
    N = len(x)
    u, v = _shifted(x, alpha, conj, n0)
    w = make_window(window, N, x.device)
    w2 = (w ** 2).sum()
    U = torch.fft.fftshift(torch.fft.fft(u * w))
    V = torch.fft.fftshift(torch.fft.fft(v * w))
    L = max(1, int(round(df * N)))
    S = _smooth_circ(U * V.conj(), L) / w2
    Su, Sv = _smooth_circ(U.abs() ** 2, L) / w2, _smooth_circ(V.abs() ** 2, L) / w2
    C = _coherence(S, Su, Sv, 1e-4 * torch.maximum(Su.max(), Sv.max()))
    f = (torch.arange(N, dtype=torch.float64) - N // 2) / N
    step = max(1, N // (points or max(256, int(4 / df))))
    return Slice(f[::step], S[::step], C[::step], None, float(alpha), conj, "fsm")


def smooth_len(n: int, unit: int = 1) -> int:
    """The largest multiple of `unit` not above n whose other factors are 2, 3 or 5: nearly all of
    a record, at a length the FFT is fast for. (Rounding down to a power of two discards up to half
    of it: our FAM and SSCA once did, as phwl's and PySDR's FAMs do.)"""
    m = max(n // unit, 1)
    best = 1
    p2 = 1
    while p2 <= m:
        p3 = p2
        while p3 <= m:
            p5 = p3
            while p5 <= m:
                best = max(best, p5)
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return best * unit


_smooth_len = smooth_len


def _psd_at(S0, nchan):
    """The Welch PSD at any frequency, from its values S0 at the nchan channel centres k/nchan − ½
    (periodic in f), by a periodic Catmull–Rom cubic: a chord of a convex PSD lies above it.

    The coherences' denominators. An estimator at resolution Δf gives its smoothed numerator over
    the PSD smoothed by the window's power response at the two components (what
    tests/test_fastsc.py holds every FAM cell to): that ratio keeps |C| ≤ 1. Its distance from the
    pointwise coherence on a steep spectrum is the resolution (Δf·T), not a bias: on real rect
    BPSK at Nw = 128, fast_sc reads 0.903 / 0.881 (on / off the grid) where its kernels converge to
    0.905 / 0.896 and the pointwise theory says 0.942 / 0.964 (`theory.expected_coherence`;
    validation/antoni.py). Deconvolving the
    denominators alone toward the pointwise PSD was tried and rejected: it reads closer there, but
    breaks that bound (|C| = 1.33 at a sinc² null)."""
    S = S0

    def at(fr):
        u = fr.to(torch.float32) * nchan + (nchan // 2)
        j = torch.floor(u)
        t = u - j
        j = j.long()
        p0, p1, p2, p3 = (S[(j + k) % nchan] for k in (-1, 0, 1, 2))
        v = p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)))
        return torch.maximum(v, torch.minimum(p1, p2) * 0.5)
    return at


def _fam_index(Np, M, conj, k, l):
    "Rows of FAM's rectangular (α, f) grid for pairs (k, l) and the M/2 strip offsets kept; columns."
    q = torch.arange(-M // 4, M // 4, device=k.device)
    if conj:
        rows = (k + l - Np)[None, :] * (M // 4) + q[:, None] + Np * M // 4
        n_rows, cols = Np * M // 2, [Np + (k - l), Np - (k - l)]
    else:
        rows = (k - l)[None, :] * (M // 4) + q[:, None]
        n_rows, cols = Np * M // 4, [k + l]
    return rows, cols, (rows >= 0) & (rows < n_rows), n_rows


def _fam_blocks(x, nchan, conj, frames_, window, twin, n0, block, pad=1, alpha_range=None, _stft=None):
    """The FAM pipeline, one block of channel pairs at a time: yields (Z, C, rows, cols, ok, own).
    Every frame of the record is used (P a multiple of 4, its other factors 2, 3, 5); the frame
    FFT is padded to M = pad·P, sampling α every 1/(pad·P·L) at the resolution 1/(P·L): Hamming
    over frames otherwise scallops a cycle frequency between grid lines by up to 0.87 dB."""
    Np = nchan
    if Np < 4 or Np % 4:
        raise ValueError(f"FAM channel count nchan must be a multiple of 4 (≥ 4), not {Np}")
    L = Np // 4
    if len(x) < 2 * Np:
        raise ValueError(f"FAM with {Np} channels needs at least {2 * Np} samples, not {len(x)}")
    x = as_signal(x)                                        # the plane is accumulated in complex64
    P = frames_ or _smooth_len((len(x) - Np) // L + 1, 4)
    M = pad * P
    if _stft is not None:
        X = _stft
    else:
        x_seg = x[: (P - 1) * L + Np]
        X, _, _ = stft(x_seg, Np, L, window, n0=n0, absolute=True)
        w2 = (make_window(window, Np, x.device) ** 2).sum()
        X = X / torch.sqrt(w2)
    g = make_window(twin, P, x.device)
    g = g / g.sum()
    S0 = (g[:, None] * X.abs() ** 2).sum(0)
    k, l = torch.tril_indices(Np, Np)                       # pairs with k ≥ l
    n_rows = Np * M // 2 if conj else Np * M // 4
    if alpha_range is not None:
        lo, hi = alpha_range
        c_idx = (k + l - Np) if conj else (k - l)           # strip spans [(c_idx − 1)/Np, (c_idx + 1)/Np)
        keep = ((c_idx + 1) / Np >= lo - 1e-6) & ((c_idx - 1) / Np <= hi + 1e-6)
        k, l = k[keep], l[keep]
    k, l = k.to(x.device), l.to(x.device)
    q = torch.arange(-M // 4, M // 4)
    # reference each product to its frame centre in absolute time: e^{−i2π·q·(n0 + Np/2)/(ML)}
    ph = ((q * (n0 + Np // 2)) % (M * L)).to(torch.float64) * (-2 * math.pi / (M * L))
    ref = torch.polar(torch.ones_like(ph), ph).to(torch.complex64).to(x.device)[:, None]
    # a cell's two channels sit δ = q/(ML) off its α, so E[Z] = R_w(δ)/R_w(0)·S^α (Hann: 2/3 at the
    # strip's edge, every other column of the grid): equalise, as Fast-SC does (Antoni 2017)
    wd = make_window(window, Np).double() ** 2
    tn = torch.arange(Np, dtype=torch.float64) - Np // 2
    Rw = (wd[None, :] * cis_cycles((q[:, None].double() / (M * L)) * tn[None, :])).sum(1) / wd.sum()
    ref = ref / Rw.to(torch.complex64).to(x.device)[:, None]
    floor = 1e-4 * S0.max()
    Xg = X * g[:, None]
    neg_idx = (-torch.arange(Np, device=x.device)) % Np
    Sc0 = (g[:, None] * X * X[:, neg_idx]).sum(0).abs()
    improper_null = bool(((Sc0 > 0.25 * S0) & (S0 > floor)).any())
    meta = dict(P=P, L=L, M=M, n_rows=n_rows, improper_null=improper_null)
    # …and its components are at f_k + δ/2 and f_l ∓ δ/2, i.e. ±2q/M channels off the centres.
    # Precompute the (M/2, Np) PSD & rsqrt tables once across all Np channels instead of per pair.
    off = (2 * q.double() / M).to(torch.float32).to(x.device)[:, None]
    psd_at = _psd_at(S0, Np)
    ch_all = torch.arange(Np, device=x.device, dtype=torch.float32)[None, :]
    d_pos = psd_at((ch_all + off) / Np - 0.5)
    d_neg = d_pos if conj else psd_at((ch_all - off) / Np - 0.5)
    keep_rows = (q % M).to(x.device)

    def blocks():                    # a generator: only one block of channel pairs is alive at a time
        for b in range(0, len(k), block):
            kb, lb = k[b:b + block], l[b:b + block]
            Y = Xg[:, kb] * (X[:, lb] if conj else X[:, lb].conj())
            Z = torch.fft.fft(Y, n=M, dim=0)[keep_rows] * ref
            Cz = _coherence(Z, d_pos[:, kb], d_neg[:, lb], floor)
            rb, cols, okb, _ = _fam_index(Np, M, conj, kb, lb)
            is_self = (kb == lb) if conj else (((kb + lb) % Np == 0) if improper_null else torch.zeros_like(kb, dtype=torch.bool))
            yield Z, Cz, rb, cols, okb, is_self
    return meta, blocks()


def _fam_axes(Np, M, L, n_rows, conj):
    if conj:
        alpha = (torch.arange(n_rows, dtype=torch.float64) - Np * M // 4) / (M * L)
    else:
        alpha = torch.arange(n_rows, dtype=torch.float64) / (M * L)
    return alpha, (torch.arange(2 * Np, dtype=torch.float64) - Np) / (2 * Np)


@estimator("fam", "plane", legacy=("conj", "frames_", "window", "twin", "n0", "block", "pad"))
def fam(x, nchan=64, *, conj=False, frames_=None, window="hann", twin="hamming", n0=0, block=2048, pad=2):
    """FFT Accumulation Method: the whole bifrequency plane.

    1. channelize with nchan-point windowed FFTs, hop L = nchan/4, phases on absolute time;
    2. multiply every pair of channels, X_k·X_l* (or X_k·X_l), giving P-sample product sequences;
    3. an FFT over time of each product resolves the fine cycle frequency α = f_k − f_l + q/(PL),
       each cell equalised by the window's R_w(q/(PL)) for its channels' offset from α.
    Δf = 1/nchan, Δα = 1/(PL) sampled every 1/(pad·PL), Δt·Δf = P/4. Grid: α ∈ [0,1) (or [−1,1)
    conj), f ∈ [−½, ½) in Δf/2 steps. All of the record is used (`_fam_blocks`)."""
    Np = nchan
    meta, blocks = _fam_blocks(x, nchan, conj, frames_, window, twin, n0, block, pad)
    P, L, M, n_rows = meta["P"], meta["L"], meta["M"], meta["n_rows"]
    Sg = torch.zeros(n_rows * 2 * Np, dtype=torch.complex64, device=x.device)
    Cg = torch.zeros_like(Sg)
    for Z, Cz, rb, cols, okb, _ in blocks:
        for col in cols:
            flat = rb * (2 * Np) + col[None, :]
            Sg[flat[okb]], Cg[flat[okb]] = Z[okb], Cz[okb]
    alpha, f = _fam_axes(Np, M, L, n_rows, conj)
    return Plane(Sg.reshape(n_rows, 2 * Np), Cg.reshape(n_rows, 2 * Np), alpha[:, None], f[None, :],
                 conj, "fam", 1 / Np, 1 / (P * L), P * L, P / 4)


@contract("fam_image", legacy=("conj", "rows", "cols", "alpha_range", "profile_bins", "frames_", "window",
                               "twin", "n0", "block", "pad", "_stft"))
def fam_image(x, nchan=64, *, conj=False, rows=256, cols=None, alpha_range=(0.0, 1.0), profile_bins=2048,
              frames_=None, window="hann", twin="hamming", n0=0, block=2048, pad=2, _stft=None):
    """FAM pooled straight onto a display grid (max-pooling keeps peak heights), without ever
    materialising the full-resolution plane; pairs of half-bin columns are pooled together
    (cols = nchan by default). Returns dict(S, C (rows, cols) magnitudes; alpha, f centres;
    profile = max_f |C| per α-bin; null = the H₀ levels of |C|² behind `fam_guide`)."""
    Np = nchan
    cols = cols or Np
    lo, hi = alpha_range
    meta, blocks = _fam_blocks(x, nchan, conj, frames_, window, twin, n0, block, pad, alpha_range=alpha_range, _stft=_stft)
    P, L, M, n_rows = meta["P"], meta["L"], meta["M"], meta["n_rows"]
    a_all, f_all = _fam_axes(Np, M, L, n_rows, conj)
    a_all, f_all = a_all.to(torch.float32).to(x.device), f_all.to(torch.float32).to(x.device)
    # Extra sentinel slot at the end absorbs out-of-range cells so scatter_reduce_ avoids boolean-mask GPU syncs
    S_img = torch.zeros(rows * cols + 1, device=x.device)
    C_img = torch.zeros(rows * cols + 1, device=x.device)
    prof = torch.zeros(profile_bins + 1, device=x.device)
    q_sum = torch.zeros(M // 2, device=x.device)            # per offset δ (row q): clipped Σ|C|², count
    q_cnt = torch.zeros(M // 2, device=x.device)
    self_sum = torch.zeros((), device=x.device)             # conjugate k = l cells: X·X, twice the variance
    self_cnt = torch.zeros((), device=x.device)
    dalpha = 1.0 / (P * L)
    has_self = conj or bool(meta.get("improper_null"))
    inv_span = 1.0 / (hi - lo)
    for Z, Cz, rb, col_list, okb, own in blocks:
        ar = a_all[rb.clamp(0, n_rows - 1)]
        view = okb & (ar >= lo) & (ar < hi)
        null_view = view if conj else (view & (ar > 4.0 * dalpha))
        zs = Z.abs()
        zc = Cz.abs()
        c2 = zc * zc
        groups = [(null_view & ~own[None, :], False), (null_view & own[None, :], True)] if has_self else [(null_view, False)]
        for sel, is_self in groups:
            for _ in range(2):                               # two-pass clip rejects dense ridge rows too
                m1 = (c2 * sel).sum(1) / sel.sum(1).clamp(min=1)
                sel = sel & (c2 < 10 * m1[:, None])
            if is_self:
                self_sum += (c2 * sel).sum()
                self_cnt += sel.sum()
            else:
                q_sum += (c2 * sel).sum(1)
                q_cnt += sel.sum(1)
        u = (ar - lo) * inv_span
        r = torch.floor(u * rows).long()
        good = okb & (r >= 0) & (r < rows)
        zs_f, zc_f = zs.reshape(-1), zc.reshape(-1)
        pb = torch.floor(u * profile_bins).long()
        gp = okb & (pb >= 0) & (pb < profile_bins)
        prof.scatter_reduce_(0, torch.where(gp, pb, profile_bins).reshape(-1), zc_f, "amax")
        for col in col_list:
            c = torch.floor((f_all[col] + 0.5) * cols).long().clamp(0, cols - 1)
            idx = torch.where(good, r * cols + c[None, :], rows * cols).reshape(-1)
            S_img.scatter_reduce_(0, idx, zs_f, "amax")
            C_img.scatter_reduce_(0, idx, zc_f, "amax")
    S_img, C_img, prof = S_img[:rows * cols], C_img[:rows * cols], prof[:profile_bins]
    centres = lambda n, a, b: a + (torch.arange(n, dtype=torch.float64) + 0.5) * (b - a) / n
    mu = q_sum / q_cnt.clamp(min=1)
    sc = float(self_cnt)
    null = dict(mu=float(mu[q_cnt > 0].max()) if bool((q_cnt > 0).any()) else 0.0, cells=float(q_cnt.sum()),
                mu_self=float(self_sum) / max(sc, 1.0), self_cells=sc)
    return dict(S=S_img.reshape(rows, cols), C=C_img.reshape(rows, cols), alpha=centres(rows, lo, hi),
                f=centres(cols, -0.5, 0.5), profile=prof, profile_alpha=centres(profile_bins, lo, hi),
                df=1 / Np, dalpha=1 / (P * L), dt=P * L, K=P / 4, null=null)


def _beta_guide(mu: float, cells: float, pfa: float) -> float:
    "Bounded H₀ coherence² quantile for mean μ = E[|C|²] ∈ [0, 1): reduces to μ·ln(cells/pfa) at small μ."
    if mu <= 0.0 or cells <= 0.0:
        return 0.0
    if mu >= 0.999:
        return 1.0
    p = min(max(pfa / max(cells, 1.0), 1e-300), 1.0)
    return 1.0 - p ** (mu / (1.0 - mu))


def fam_guide(img, pfa):
    """The H₀ level of a FAM coherence profile for overall false-alarm probability `pfa`: noise |C|² has
    mean μ per cell offset δ (equalisation lifts the off-centre cells, so the largest μ), and self-pairs
    (conjugate X·X at f = 0, or real/improper X·X* at 2f ≡ 0) have mean 2μ; Bonferroni over in-view cells."""
    n = img["null"]
    g2 = _beta_guide(n["mu"], n["cells"], pfa)
    if n["self_cells"]:
        g2 = max(g2, _beta_guide(n["mu_self"], n["self_cells"], pfa))
    return math.sqrt(g2)


def _ssca_core(x, nchan=64, *, conj=False, window="hann", twin="hamming", n0=0, N=None, pad=2,
               _stft=None, full_axes=True):
    Np, c = nchan, nchan // 2
    if len(x) < 2 * Np:
        raise ValueError(f"SSCA with {Np} channels needs at least {2 * Np} samples, not {len(x)}")
    N = N or _smooth_len(len(x) - Np + 1, Np)
    M = pad * N
    seg = x[: N + Np - 1]
    if _stft is not None:
        X, fk, S0 = _stft
    else:
        X, fk, _ = stft(seg, Np, 1, window, n0=n0, absolute=True)
        S0 = None
    w = make_window(window, Np, x.device)
    y = seg[c: c + N]
    g = make_window(twin, N, x.device)
    g = g / g.sum()
    if S0 is None:
        S0 = (g[:, None] * X[:N].abs() ** 2).sum(0) / (w ** 2).sum()
    Y = X[:N] * ((y if conj else y.conj()) * g)[:, None]
    q = torch.arange(M) - M // 2
    # FFT time index n is absolute time n0 + c + n: reference to absolute zero
    ph = ((q * (n0 + c)) % M).to(torch.float64) * (-2 * math.pi / M)
    ref = torch.polar(torch.ones_like(ph), ph).to(torch.complex64).to(x.device)[:, None]
    keep_rows = (q % M).to(x.device)
    # E[strip] = Σ_τ w[τ+c]·e^{−i2πf_kτ}·R^α(τ) = (W ⊛ S)(f_k), and ∫W = w[c]: normalise by w[c]
    Z = torch.fft.fft(Y, n=M, dim=0)[keep_rows] * (ref / w[c])
    fk32 = fk.to(torch.float32).to(x.device)
    q_m = (q.to(torch.float32) / M).to(x.device)
    f2_1d = q_m if conj else -q_m
    at = _psd_at(S0, Np)
    d1, d2 = at(fk32)[None, :], at(f2_1d)[:, None]
    fl = 1e-4 * S0.max()
    if not full_axes:
        den = torch.sqrt(d1 * d2)
        C_abs = torch.where(den > fl, Z.abs() / den.clamp(min=1e-30), torch.zeros_like(den))
        return Z, C_abs, fk.double().cpu(), N, M
    C = _coherence(Z, d1, d2, fl)
    alpha64 = fk.double().cpu()[None, :] + q.double()[:, None] / M                 # the plane's exact axes
    f64 = fk.double().cpu()[None, :] - alpha64 / 2
    return Plane(Z, C, alpha64, f64, conj, "ssca", 1 / Np, 1 / N, N, N / Np)


@estimator("ssca", "plane", legacy=("conj", "window", "twin", "n0", "N", "pad"))
def ssca(x, nchan=64, *, conj=False, window="hann", twin="hamming", n0=0, N=None, pad=2):
    """Strip Spectral Correlation Analyzer: each channel's complex demodulate X_k(n), at full rate,
    times x*(n) (or x(n)) at its window's centre, then one long FFT over n. Strip k covers
    α = f_k + q/N at f = f_k − α/2 for all q: the full plane at α-resolution 1/N with N/nchan
    averages. Both matter (validation/dacosta.py): a demodulate computed every L samples and held
    copies every feature to α + k/L (Da Costa's SSCA, which MATLAB's commP25ssca follows); and
    x*(n) at the window's start puts lag 0 on its taper, bending the spectrum.

    `pad` zero-pads that FFT to pad·N, sampling α every 1/(pad·N) at the same resolution 1/N: a
    cycle frequency between grid lines is otherwise seen through the time window's scalloping
    (Hamming: |S|² is 1.5 dB low half a cell off; 0.1 dB at pad = 2, the default). The plane has
    pad·N rows. N is all of the record (`_smooth_len`: a multiple of nchan whose other factors are
    2, 3, 5); the coherence divides by the PSD weighted over time as the strip is (g), at the exact
    second component (`_psd_at`)."""
    return _ssca_core(x, nchan, conj=conj, window=window, twin=twin, n0=n0, N=N, pad=pad, full_axes=True)


@estimator("cms", "plane", legacy=("hop", "window", "twin", "n0", "equalise"), aliases={"nfft": "nchan"}, conj=False)
def cms(x, nchan=128, *, hop=None, window="hann", twin="hann", n0=0, equalise=True):
    """Cyclic modulation spectrum (Antoni): Fourier transform over time of each band's squared
    envelope |X(t, f)|². Coherence normalisation by S⁰(f) gives Antoni's 'cyclic modulation
    coherence'. A band's envelope sees the feature at α through the window's power response,
    R_w(α) = Σ w²[n]·e^{i2παn}, so the plain CMS reads low as α nears Δf (−13% in coherence at
    0.6 of a bin); `equalise` divides each α by |R_w(α)|/R_w(0) while that is at least ½ — this is
    Fast-SC's centre strip, equalised as there. Past that, about Δf/2, the CMS is attenuated and
    `fast_sc`, which adds the neighbouring strips, is the estimator."""
    nfft = nchan
    hop = hop or nfft // 4
    X, f, starts = stft(x, nfft, hop, window, absolute=False)
    w = make_window(window, nfft, x.device)
    w2 = (w ** 2).sum()
    E = X.abs() ** 2 / w2
    M = E.shape[0]
    g = make_window(twin, M, x.device)
    g = g / g.sum()
    S0 = (g[:, None] * E).sum(0)
    Z = torch.fft.fft(E * g[:, None], dim=0)[: M // 2]
    qa = torch.arange(M // 2)
    ph = ((qa * (n0 + nfft // 2)) % (M * hop)).to(torch.float64) * (-2 * math.pi / (M * hop))
    Z = Z * torch.polar(torch.ones_like(ph), ph).to(torch.complex64).to(x.device)[:, None]
    alpha = qa.to(torch.float64) / (M * hop)
    if equalise:
        w2d = w.cpu().double() ** 2
        tn = torch.arange(nfft, dtype=torch.float64) - nfft // 2
        Rw = (w2d[None, :] * cis_cycles(alpha[:, None] * tn[None, :])).sum(1) / w2d.sum()
        mag = Rw.abs().clamp(min=0.5)
        eq = torch.where(Rw.abs() > 1e-12, Rw * (mag / Rw.abs().clamp(min=1e-12)), mag.to(torch.complex128))
        Z = Z / eq.to(torch.complex64).to(x.device)[:, None]
    C = _coherence(Z, S0[None, :], S0[None, :], 1e-4 * S0.max())
    return Plane(Z.to(torch.complex64), C, alpha[:, None], f[None, :], False, "cms", 1 / nfft,
                 1 / (M * hop), M * hop, M * hop / nfft)


_FSC_STRIPS: dict[tuple[int, bool, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _fsc_strip(Nw, conj, p):
    "Channel pairs (k₁, k₂) of strip p: k₁ − k₂ = p (non-conjugate) or k₁ + k₂ − 2⌊Nw/2⌋ = p. Cached."
    key = (Nw, conj, p)
    if key not in _FSC_STRIPS:
        if conj:
            c2 = 2 * (Nw // 2)
            khi = Nw if (Nw % 2 == 0 and p >= Nw - 1) else Nw - 1   # k = Nw wraps channel 0 (−½) to +½
            k1 = torch.arange(max(0, p + c2 - khi), min(khi, p + c2) + 1)
            k2 = p + c2 - k1
        else:
            k2 = torch.arange(max(0, -p), min(Nw, Nw - p))
            k1 = k2 + p
        _FSC_STRIPS[key] = (k1, k2)
    return _FSC_STRIPS[key]


def _fsc_pairs(Nw, conj, lo, hi):
    "All pairs of the strips whose α-band [p/Nw − Δf/2, p/Nw + Δf/2) meets [lo, hi), with their p."
    p_rng = range(-Nw, Nw + 1) if conj else range(-(Nw - 1), Nw)
    ps = [p for p in p_rng if (p + 0.5) / Nw > lo and (p - 0.5) / Nw < hi and len(_fsc_strip(Nw, conj, p)[0])]
    if not ps:
        raise ValueError(f"no Fast-SC strip meets α ∈ [{lo}, {hi})")
    k1, k2 = zip(*(_fsc_strip(Nw, conj, p) for p in ps))
    pp = torch.cat([torch.full_like(a, p) for a, p in zip(k1, ps)])
    return torch.cat(k1), torch.cat(k2), pp


@estimator("fast-sc", "plane", legacy=("conj", "hop", "window", "alpha_range", "pad", "n0", "twin", "alphas",
                                       "equalise", "block"))
def fast_sc(x, nchan=128, *, conj=False, hop=None, window="hann", alpha_range=None, pad=4, n0=0,
            twin="hamming", alphas=None, equalise=True, block=1024):
    """Fast Spectral Correlation (Antoni, Xin & Hamzaoui 2017): the (f, α) plane, strip by strip.

    Channelize with an Nw-point window w at hop R on absolute time (frame starts s_i). For a pair
    of channels at ν₁, ν₂ (strip centre a = ν₁ ∓ ν₂ = p/Nw, f = (ν₁ ± ν₂)/2) the frame products
    Z_i = X_i(ν₁)·X_i^(*)(ν₂) carry each cycle frequency α as e^{i2π(α−a)s_i}, so an FFT over
    frames at δ = α − a resolves it, with expectation

        Σ_i g_i Z_i e^{−i2πδ s_i}  →  ∫ S^α(λ)·K_δ(f − λ) dλ,   K_δ(μ) = W(μ − δ/2)·W*(μ + δ/2),

    (the same kernel for the conjugate SCF, w being real). K_δ integrates to
    R_w(δ) = Σ_n w[n]²·e^{i2πδn}: the strip's response falls (and turns: |δ| ≤ Δf/2 rotates it by
    up to 90°, the frame-start reference) away from its centre. Dividing by R_w(δ) — Antoni's
    equalisation — makes every cell an unbiased Welch-normalised S^α(f) for any |δ| ≤ Δf/2, so the
    strips tile the α axis. Δf = 1/Nw, α-resolution 1/(I·R) ≈ 1/N (sampled `pad`× finer),
    Δt·Δf ≈ N/Nw. `alphas` evaluates exactly at given cycle frequencies (one DFT over frames
    each) instead of the FFT grid; `equalise=False` returns the raw strips (for comparison)."""
    Nw = nchan
    R = hop or max(1, Nw // 4)
    if R > Nw:
        raise ValueError(f"the frame FFT must reach |δ| = Δf/2: hop ≤ nchan, not {R} > {Nw}")
    if len(x) < Nw + R:
        raise ValueError(f"Fast-SC with {Nw} channels (hop {R}) needs at least {Nw + R} samples, not {len(x)}")
    X, fk, starts = stft(x, Nw, R, window, n0=n0, absolute=True)
    I, dev = X.shape[0], x.device
    w = make_window(window, Nw, dev)
    w2 = (w ** 2).sum()
    g = make_window(twin, I, dev)
    g = g / g.sum()
    S0 = (g[:, None] * X.abs() ** 2).sum(0) / w2       # Welch PSD at channel centres, weighted as the strips are
    w64sq = w.cpu().double() ** 2
    Rw = lambda d: (w64sq[None, :] * cis_cycles(d[:, None] * torch.arange(Nw, dtype=torch.float64))).sum(1)

    if alphas is None:
        rng = alpha_range or ((-1.0, 1.0) if conj else (0.0, 1.0))
        k1, k2, pp = _fsc_pairs(Nw, conj, *rng)
        M = max(1 << int(math.ceil(math.log2(pad * I))), 2 * Nw // R)
        Q = max(1, int(M * R // (2 * Nw)))
        q = torch.arange(-Q, Q)
        delta = q.to(torch.float64) / (M * R)
        ref = (-((q * n0) % (M * R)).to(torch.float64) / (M * R))          # e^{−i2πδ·n0}, exact
        eq = cis_cycles(ref) / (Rw(delta) if equalise else w64sq.sum())
        eq = eq.to(torch.complex64).to(dev)[:, None]
        rows = (q % M).to(dev)
        S = torch.empty(2 * Q, len(k1), dtype=torch.complex64, device=dev)
        for b in range(0, len(k1), block):
            a_, b_ = (k1[b:b + block] % Nw).to(dev), (k2[b:b + block] % Nw).to(dev)
            Y = X[:, a_] * (X[:, b_] if conj else X[:, b_].conj()) * g[:, None]
            S[:, b:b + block] = torch.fft.fft(Y, n=M, dim=0)[rows] * eq
        alpha = (pp.to(torch.float64) / Nw)[None, :] + delta[:, None]
    else:                                                              # exact: one strip per α
        alphas = torch.as_tensor(alphas, dtype=torch.float64).flatten()
        Ss, As, idx = [], [], []
        si = starts.to(torch.float64)
        for al in alphas.tolist():
            p = round(al * Nw)
            k1, k2 = _fsc_strip(Nw, conj, p)
            d = torch.tensor([al - p / Nw], dtype=torch.float64)
            e = cis_cycles(-d * si) * g.cpu().double()
            e = (e / (Rw(d)[0] if equalise else w64sq.sum())).to(torch.complex64).to(dev)
            a_, b_ = (k1 % Nw).to(dev), (k2 % Nw).to(dev)
            Ss.append(e @ (X[:, a_] * (X[:, b_] if conj else X[:, b_].conj())))
            As.append(torch.full((len(k1),), al, dtype=torch.float64))
            idx.append((k1, k2))
        S, alpha = torch.cat(Ss), torch.cat(As)
        k1, k2 = (torch.cat(v) for v in zip(*idx))
    c_off = Nw // 2
    nu1 = (k1.to(fk.dtype) - c_off) / Nw
    nu2 = (k2.to(fk.dtype) - c_off) / Nw
    f = ((nu1 - nu2) / 2 if conj else (nu1 + nu2) / 2)
    f = f[None, :] if alphas is None else f
    A32, F32 = alpha.to(torch.float32).to(dev), f.to(torch.float32).to(dev)
    f2 = A32 / 2 - F32 if conj else F32 - A32 / 2

    S0_at = _psd_at(S0, Nw)                                    # at the exact components
    C = _coherence(S, S0_at(F32 + A32 / 2), S0_at(f2), 1e-4 * S0.max())
    return Plane(S, C, alpha, f, conj, "fast-sc", 1 / Nw, 1 / (I * R), I * R, I * R / Nw)


@contract("fast_sc_image", legacy=("conj", "rows", "cols", "alpha_range", "profile_bins", "n0", "pad"))
def fast_sc_image(x, nchan=128, *, conj=False, rows=256, cols=None, alpha_range=(0.0, 1.0), profile_bins=2048,
                  n0=0, pad=2):
    """Fast-SC on a display grid, as `fam_image` gives the FAM: dict(S, C (rows, cols) magnitudes;
    alpha, f centres; profile = max_f |C| per α-bin; null = what `fast_sc_guide` needs)."""
    pl = fast_sc(x, nchan, conj=conj, alpha_range=alpha_range, pad=pad, n0=n0)
    cols = cols or nchan
    lo, hi = alpha_range
    centres = lambda n, a, b: a + (torch.arange(n, dtype=torch.float64) + 0.5) * (b - a) / n
    c2 = pl.C.abs() ** 2
    in_view = ((pl.alpha >= lo) & (pl.alpha < hi) & (pl.alpha > 4.0 * pl.dalpha if not conj else True)).to(c2.device)
    improper_nc = False
    if not conj:
        xc = as_signal(x)
        improper_nc = float((xc * xc).mean().abs() / (xc.abs() ** 2).mean().clamp(min=1e-30)) > 0.25
    if conj or improper_nc:
        f_row = pl.f[0]
        self_col = ((f_row.abs() < 0.5 / nchan) | ((f_row + 0.5).abs() < 0.5 / nchan)).to(c2.device)
        other = in_view & ~self_col[None, :]
        own = in_view & self_col[None, :]
        med = max((float(row[m].median()) for row, m in zip(c2, other) if bool(m.any())), default=0.0)
        null = dict(median=med, cells=float(other.sum()), self_cells=float(own.sum()))
    else:
        med = max((float(row[m].median()) for row, m in zip(c2, in_view) if bool(m.any())), default=0.0)
        null = dict(median=med, cells=float(in_view.sum()), self_cells=0.0)
    return dict(S=pl.image(rows, cols, alpha_range, "S"), C=pl.image(rows, cols, alpha_range, "C"),
                alpha=centres(rows, lo, hi), f=centres(cols, -0.5, 0.5),
                profile=pl.profile("C", alpha_range, bins=profile_bins)[1],
                profile_alpha=centres(profile_bins, lo, hi), df=pl.df, dalpha=pl.dalpha, dt=pl.dt, K=pl.K,
                null=null)


def fast_sc_guide(img, pfa):
    """The H₀ level of a Fast-SC coherence image for overall false-alarm probability `pfa`: each
    strip offset δ has its own null level (the equalisation lifts strip edges), and the largest
    per-δ median of |C|² over non-self cells estimates μ = median/ln 2 (features are sparse);
    self-pairs (f = 0 or −½, twice the variance 2μ) are bounded separately; Bonferroni over in-view cells."""
    n = img["null"]
    mu = n["median"] / math.log(2)
    g2 = _beta_guide(mu, n["cells"], pfa)
    if n.get("self_cells"):
        g2 = max(g2, _beta_guide(min(2 * mu, 0.999), n["self_cells"], pfa))
    return math.sqrt(g2)


def subband_probe(x, f1: float, f2: float, nchan: int = 128, *, hop: int | None = None, conj: bool = False,
                  window: str = "hann", n0: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Sub-band product stream z_m = X_m(f₁)·X_m^(*)(f₂)/√(P₁P₂) and its cumulative mean (converging
    to the spectral coherence C^α(f) at f = (f₁ ± f₂)/2, α = f₁ ∓ f₂). Returns (z, running_mean)."""
    x = as_signal(x)
    hop = hop or max(1, nchan // 2)
    X1 = demodulate(x, f1, nchan, hop=hop, window=window, n0=n0)
    X2 = demodulate(x, f2, nchan, hop=hop, window=window, n0=n0)
    norm = torch.sqrt((X1.abs() ** 2).mean() * (X2.abs() ** 2).mean()).clamp(min=1e-20)
    z = X1 * (X2 if conj else X2.conj()) / norm
    mean = cumsum(z, 0) / torch.arange(1, len(z) + 1, device=z.device)
    return z, mean


class ProbeStream:
    """Streaming sub-band correlation probe: accumulates X_m(f₁)·X_m^(*)(f₂) across arbitrary chunks
    with exact frame continuity, matching `subband_probe` on the full stream."""

    def __init__(self, f1: float, f2: float, nchan: int = 128, *, hop: int | None = None, conj: bool = False,
                 window: str = "hann"):
        self.f1, self.f2, self.nchan = float(f1), float(f2), int(nchan)
        self.hop = hop or max(1, self.nchan // 2)
        self.conj, self.window = bool(conj), window
        self._tail: torch.Tensor | None = None
        self._tail_n0: int = 0
        self.sum: complex = 0j
        self.p1: float = 0.0
        self.p2: float = 0.0
        self.count: int = 0

    def push(self, x_new, n0: int) -> tuple[torch.Tensor, complex, int] | None:
        "Ingest samples starting at `n0`; returns (normalised products, running mean, total frames) or None."
        x_new = as_signal(x_new)
        if self._tail is None:
            seg, seg_n0 = x_new, int(n0)
        else:
            seg, seg_n0 = torch.cat([self._tail.to(x_new.device), x_new]), self._tail_n0
        M = (len(seg) - self.nchan) // self.hop + 1
        if M < 1:
            self._tail, self._tail_n0 = seg, seg_n0
            return None
        X1 = demodulate(seg, self.f1, self.nchan, hop=self.hop, window=self.window, n0=seg_n0)
        X2 = demodulate(seg, self.f2, self.nchan, hop=self.hop, window=self.window, n0=seg_n0)
        used = M * self.hop
        self._tail, self._tail_n0 = seg[used:], seg_n0 + used
        prod = X1 * (X2 if self.conj else X2.conj())
        self.p1 += float((X1.abs() ** 2).sum())
        self.p2 += float((X2.abs() ** 2).sum())
        self.sum += complex(prod.sum())
        self.count += M
        norm = math.sqrt(max(self.p1 / self.count, 1e-30) * max(self.p2 / self.count, 1e-30))
        return prod / norm, self.sum / self.count / norm, self.count


attach("fam", image=fam_image, guide=fam_guide)
attach("fast-sc", image=fast_sc_image, guide=fast_sc_guide)
