"""Antoni's MATLAB reference, and Buzzoni's cyclic modulation spectrum, run as published in GNU
Octave beside our estimators, and judged by the exact theory of the sampled signal.

    python -m validation.antoni      the tables
    pytest validation                the facts docs/landscape.md cites (skipped without Octave)

  Fast_SC.m          File Exchange 60561 (J. Antoni, 2016, BSD): the fast spectral correlation of
                     a real signal, or its coherence (opt.coh = 1); Antoni, Xin & Hamzaoui (2017)
  CPS_W.m, SCoh_W.m  File Exchange 48909 (2014, BSD): Welch's cyclic power spectrum and coherence
                     at one α, with a variance-reduction factor for confidence intervals
  CMSfun.m           File Exchange 71457 (M. Buzzoni, 2019, BSD), after Antoni (2009): the cyclic
                     modulation spectrum and coherence. Its Download needs a sign-in, so its files
                     are read through File Exchange's public viewer (validation/fetch.py). It is
                     Octave code (`endfor`), so it runs in its own environment, without stand-ins.

Octave is not MATLAB in two places this code touches. Both are restored to MATLAB's documented
behaviour by stand-ins put first on the path; nothing of his is edited. Octave's `hanning` keeps
the window's zero end points (it is MATLAB's `hann`; MATLAB's `hanning` drops them), so his code
run unmodified in Octave would use another window. And `xcorr` lives in Octave's signal package.

Fast_SC keeps positive frequencies only: it is for real signals, the vibration analyst's. So
its scenes are real, x = (z + z*)/2 of a complex scene with real noise added, whose theory stays
exact (every atom of z and of z*, and their cross terms): Antoni's own demo, a resonance's noise
amplitude-modulated by 1 + sin(2πf₀t) at about 0 dB SNR, and rect BPSK on a real carrier.

  calibration()   unit white noise: the PSD each reports at α = 0 (dB from the truth, 0)
  planes()        Fast_SC and our fast_sc on the real scenes, per feature: the α line holding it
                  (cells of 1/N), its level against the theory (band medians over the PSD's, as in
                  validation/field.py), and its coherence against the theory's, both on the cells
                  where the theory's |S^α| is within 3 dB of its peak
  welch()         CPS_W and SCoh_W beside our TSM on complex rect BPSK, on and off the FFT grid
  cms()           CMSfun and our cms on Buzzoni's own demo, built in our theory: the line holding
                  each impact-rate harmonic, and the coherence against the theory's (cms_axis():
                  where CMSfun's α labels put a feature)
  error_bars()    CPS_W's variance-reduction factor, and ours (`scf.welch_variance`), against the
                  spread of the estimates over seeds, at an α with no feature and at one with
  speed()         Fast_SC (in Octave, timed inside it) and our fast_sc, same signal and settings
"""
import functools
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

import cyclo
from cyclo import theory

from . import field
from .fetch import addon, archive

SEEDS = 4
N = 1 << 15

SHIMS = {
    "hanning.m": """function w = hanning(n)
% MATLAB's hanning: the Hann window without its zero end points, 0.5*(1 - cos(2*pi*k/(n+1))), k = 1..n.
% (Octave's own hanning keeps the zeros, as MATLAB's hann does.)
w = 0.5 * (1 - cos(2 * pi * (1:n)' / (n + 1)));
end
""",
    "xcorr.m": """function r = xcorr(x)
% MATLAB's xcorr(x) of a vector: the raw autocorrelation at lags -(N-1) .. N-1, sum_n x(n+m)*conj(x(n)).
x = x(:);
r = conv(x, flipud(conj(x)));
end
""",
}


class OctaveMissing(RuntimeError):
    pass


def octave_exe():
    return shutil.which("octave-cli") or shutil.which("octave")


# The one line that makes Fast_SC read every level 3 dB low at a hop of one sample: the scanning
# window's image one cyclic sampling rate Fa away is added to its main lobe; with Fa = Fs, a sampled
# window's response being periodic, the image *is* the main lobe. Shown fixed beside the original.
FAST_SC_FIX = ("W = W1 + W2;", "W = W1 + W2*(Fa < Fs);")


def octave(code: str, inputs: dict, outputs, timeout: float = 1800, fixed: bool = False,
           matlab: bool = True, files: dict | None = None, packages: bool = True) -> dict:
    """Run `code` in Octave with `inputs` loaded and return `outputs`: Antoni's two packages,
    Buzzoni's (unless not `packages`), and (with `matlab`, for code written for MATLAB) the MATLAB
    stand-ins first on the path, in an empty working directory holding `files` ({name: text}).
    With `fixed`, a copy of Fast_SC.m with FAST_SC_FIX applied shadows his (the cache is untouched)."""
    from scipy.io import loadmat, savemat
    exe = octave_exe()
    if exe is None:
        raise OctaveMissing("GNU Octave is not installed")
    paths = [archive("antoni_fast_sc"), archive("antoni_cps"), addon("buzzoni_cms")] if packages else []
    with tempfile.TemporaryDirectory() as d:
        shim, work = Path(d) / "shim", Path(d) / "work"
        shim.mkdir()
        work.mkdir()
        for name, text in SHIMS.items():
            (shim / name).write_text(text)
        for name, text in (files or {}).items():
            (work / name).write_text(text)
        if fixed:
            src = (paths[0] / "Fast_SC.m").read_text()
            assert src.count(FAST_SC_FIX[0]) == 1
            (shim / "Fast_SC.m").write_text(src.replace(*FAST_SC_FIX))
        savemat(work / "in.mat", inputs)
        script = ("warning('off', 'all'); " + "".join(f"addpath('{p}'); " for p in paths)
                  + (f"addpath('{shim}'); " if matlab else "")
                  + "load('in.mat'); " + code + "; save('-v6', 'out.mat', " + ", ".join(f"'{o}'" for o in outputs) + ");")
        r = subprocess.run([exe, "--norc", "--no-gui", "--quiet", "--no-window-system", "--eval", script],
                           cwd=work, capture_output=True, text=True, timeout=timeout)
        if r.returncode:
            raise RuntimeError(f"Octave failed:\n{r.stderr[-2000:]}")
        out = loadmat(work / "out.mat")
    return {k: np.asarray(out[k]).squeeze() if np.asarray(out[k]).size > 1 else np.asarray(out[k]).item()
            for k in outputs}


def fast_sc_antoni(x, Nw: int, alpha_max: float, fixed: bool = False) -> dict:
    """Antoni's Fast_SC(x, Nw, alpha_max, 1, opt), the correlation S and the coherence C (opt.coh),
    over positive f (the lower of the two correlated components: S(f, α) ~ X(f + α)·X*(f)) and α,
    with its own run time t (the correlation's, timed inside Octave)."""
    return octave("opt.coh = 0; tic; [S, alpha, f] = Fast_SC(x, Nw, alpha_max, 1, opt); t = toc; "
                  "opt.coh = 1; C = Fast_SC(x, Nw, alpha_max, 1, opt)",
                  {"x": np.asarray(x, float).reshape(-1, 1), "Nw": float(Nw), "alpha_max": float(alpha_max)},
                  ["S", "C", "alpha", "f", "t"], fixed=fixed)


# --- real scenes with exact theory ---------------------------------------------------------------
def _real(z, noise_power, seed):
    "(z + z*)/2 plus real white noise of variance noise_power/2: a real scene, its theory exact."
    w = cyclo.awgn(noise_power, seed=seed)
    return (z + z.conj()) * 0.5 + (w + w.conj()) * 0.5


def vibration(seed: int = 0, f0: float = 0.01):
    """Antoni's Fast_SC demo, in our theory: a resonance's noise (a band at ±0.2), amplitude-
    modulated by 1 + sin(2πf₀t), in white noise. Features at α = f₀ and 2f₀."""
    n = cyclo.build({"seed": seed, "noise": False, "sources": [{"type": "noise_band", "center": 0.2, "bandwidth": 0.04}]})
    z = n + n.mix(f0) * -0.5j + n.mix(-f0) * 0.5j                    # (1 + sin 2πf₀t)·n, n then made real
    return _real(z, 1.0, seed)


def real_bpsk(grid, seed: int = 0):
    """Rect BPSK on a real carrier, 1/T and f_c as `grid`, at 10 dB SNR. Its non-conjugate features
    are k/T and, the signal being real, 2f_c + k/T."""
    rate, fc = grid
    z = cyclo.build({"seed": seed, "noise": False, "sources": [
        {"type": "linear", "constellation": "bpsk", "rate": rate, "carrier": fc, "pulse": "rect"}]})
    return _real(z, 0.1, seed)


GRIDS = (("on grid", (1 / 16, 5 / 32)), ("off grid", (0.05, 0.15)))      # αN integer at N = 2^15, or not
SCENES = {"vibration (Antoni's demo)": (vibration, (0.01, 0.02), 0.05, 256)}
SCENES.update({f"real rect BPSK, {g}": (functools.partial(real_bpsk, grid), (grid[0], 2 * grid[1]), 0.35, 128)
               for g, grid in GRIDS})


def _db(v):
    return 10 * math.log10(max(float(v), 1e-300))


# --- 1. calibration ------------------------------------------------------------------------------
@functools.cache
def calibration():
    """[(implementation, estimator, level dB)]: unit-variance white noise (real for Fast_SC and ours
    beside it, complex for CPS_W), N = 2^15, the median PSD over 0.02 < f < 0.48 at α = 0."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(N)
    xc = field.noise(N)
    rows = []
    for amax in (0.05, 0.2, 0.35):
        hop = max(1, min(int(0.5 / amax), 128 // 4))
        for fixed in (False, True):
            r = fast_sc_antoni(x, 128, amax, fixed)
            m = (r["f"] > 0.02) & (r["f"] < 0.48)
            rows.append(("Antoni", f"Fast_SC, α_max = {amax} (hop {hop})" + (", W₂ fixed" if fixed else ""),
                         _db(np.median(np.abs(r["S"][m, 0])))))
    p = octave("Sp = CPS_W(x, x, 0, 512, 170, hanning(256), 'sym'); S = Sp.S",
               {"x": xc.reshape(-1, 1)}, ["S"])
    rows.append(("Antoni", "CPS_W (Hann 256, 2/3 overlap)", _db(np.median(np.abs(p["S"])))))
    pl = cyclo.fast_sc(torch.tensor(x, dtype=torch.complex64), 128, alpha_range=(0.0, 0.35))
    A, F = (np.broadcast_to(v.numpy(), pl.S.shape) for v in (pl.alpha, pl.f))
    m = field._line(A, 0.0, N) & (np.abs(F) > 0.02) & (np.abs(F) < 0.48)
    rows.append(("cyclo", "fast_sc (128), α to 0.35", _db(np.median(np.abs(pl.S.numpy()[m])))))
    f, S, _ = cyclo.scf_slice(torch.tensor(xc, dtype=torch.complex64), 0.0, 256)
    rows.append(("cyclo", "scf_slice (Hann 256)", _db(np.median(np.abs(S.numpy())))))
    return rows


# --- 2. Fast_SC and ours on real scenes ----------------------------------------------------------
def _assess(truth, proc, a, A, F, S, C, n, nchan=None):
    """(line, level dB, coherence median, theory median, theory at resolution median) of feature
    α = a in a plane given as broadcast α, symmetric f, S, C arrays; level and coherence None where
    the plane has no cells. The theory at resolution is what a Fast-SC strip of `nchan` channels
    converges to (`theory.expected_coherence`): an estimate's distance from it is its bias, its
    distance from the pointwise theory beyond that is its resolution."""
    lines = [field._line(A, a + d / n, n) for d in range(-3, 4)]
    peaks = [np.abs(S[m]).max() if m.any() else 0.0 for m in lines]
    best = int(np.argmax(peaks))
    m = lines[best]
    m0 = field._line(A, 0.0, n)
    f, s, c = F[m], S[m], C[m]
    t = truth.at(a, False, f)
    strong = t >= truth.S[a, False].max() * 0.5
    if not strong.any():
        return best - 3, None, None, None, None
    level = _db(np.median(np.abs(s[strong]) / t[strong]) / truth.ratio(0.0, False, F[m0], S[m0]))
    band = strong & np.isfinite(c)
    th = field._feature(proc, a, False, f[band]).C.abs().numpy()
    res = None
    if nchan:
        fb = torch.tensor(np.asarray(f[band], dtype=np.float64))
        res = float(np.median(theory.expected_coherence(proc, a, False, fb, nchan,
                                                        delta=a - round(a * nchan) / nchan).abs().numpy()))
    return best - 3, level, float(np.median(np.abs(c[band]))), float(np.median(th)), res


@functools.cache
def planes(seeds: int = SEEDS):
    """[(scene, α, implementation, estimator, line, level dB, coherence, theory's coherence,
    theory's at the estimator's resolution)],
    means over seeds (the line: the most frequent). Fast_SC's f is the lower component, so its
    symmetric f is f + α/2; it has no cells with the lower component below 0 (|f| < α/2)."""
    acc = {}
    for scene, (make, alphas, amax, Nw) in SCENES.items():
        for seed in range(seeds):
            proc = make(seed=seed)
            truth = field.Truth(proc, [(a, False) for a in alphas])
            x = proc.render(N).real.double().numpy()
            r = fast_sc_antoni(x, Nw, amax)
            A = np.broadcast_to(r["alpha"][None, :], r["S"].shape)
            F = r["f"][:, None] + A / 2
            pl = cyclo.fast_sc(torch.tensor(x, dtype=torch.complex64), Nw, alpha_range=(0.0, amax))
            A2, F2 = (np.broadcast_to(v.numpy(), pl.S.shape) for v in (pl.alpha, pl.f))
            for a in alphas:
                for key, args in ((("Antoni", f"Fast_SC (Nw {Nw})"), (A, F, r["S"], r["C"], N, Nw)),
                                  (("cyclo", f"fast_sc ({Nw})"), (A2, F2, pl.S.numpy(), pl.C.numpy(), N, Nw))):
                    acc.setdefault((scene, a, *key), []).append(_assess(truth, proc, a, *args))
    rows = []
    for k, v in acc.items():
        lines = [o for o, *_ in v]
        vals = [[x for x in col if x is not None] for col in zip(*[r[1:] for r in v])]
        rows.append((*k, max(set(lines), key=lines.count), *(float(np.mean(c)) if c else None for c in vals)))
    return rows


# --- 3. Welch: CPS_W and SCoh_W beside our TSM ---------------------------------------------------------
WELCH = "Sp = CPS_W(x, x, 0, 512, 170, hanning(256), 'sym'); S0 = Sp.S; " \
        "Sp = CPS_W(x, x, a, 512, 170, hanning(256), 'sym'); Sn = Sp.S; V = Sp.Var_Reduc; " \
        "Sp = CPS_W(x, conj(x), c, 512, 170, hanning(256), 'sym'); Sc = Sp.S; " \
        "Co = SCoh_W(x, x, a, 512, 170, hanning(256), 'sym'); Cn = Co.C"
WELCH_F = (np.arange(512) / 512 + 0.5) % 1 - 0.5          # his f = (0 … nfft−1)/nfft, as (−½, ½)


@functools.cache
def welch(seeds: int = SEEDS):
    """[(grid, implementation, estimator, nc level dB, conj level dB, coherence, theory's)] on complex
    rect BPSK at N = 2^16 (field.bpsk), levels as in validation/field.py, means over seeds."""
    acc = {}
    for gname, grid in field.GRIDS:
        a, c = grid[0], 2 * grid[1]
        for seed in range(seeds):
            proc = field.bpsk(grid, seed)
            truth = field.Truth(proc, grid)
            z = proc.render(field.N).numpy().astype(complex)
            r = octave(WELCH, {"x": z.reshape(-1, 1), "a": a, "c": c}, ["S0", "Sn", "Sc", "Cn", "V"])
            zt = torch.tensor(z, dtype=torch.complex64)
            f0, S0, _ = cyclo.scf_slice(zt, 0.0, 256)
            f1, S1, C1 = cyclo.scf_slice(zt, a, 256)
            f2, S2, _ = cyclo.scf_slice(zt, c, 256, conj=True)
            for key, (fs, s0, sn, sc, cn) in (
                    (("Antoni", "CPS_W, SCoh_W (Hann 256, 2/3 overlap)"), (WELCH_F, r["S0"], r["Sn"], r["Sc"], r["Cn"])),
                    (("cyclo", "scf_slice (Hann 256)"), (f0.numpy(), S0.numpy(), S1.numpy(), S2.numpy(), C1.numpy()))):
                ref = truth.ratio(0.0, False, fs, s0)
                band = (truth.at(a, False, fs) >= 0.5 * truth.S[a, False].max()) & np.isfinite(cn)
                acc.setdefault((gname, *key), []).append((
                    _db(truth.ratio(a, False, fs, sn) / ref), _db(truth.ratio(c, True, fs, sc) / ref),
                    float(np.median(np.abs(cn[band]))),
                    float(np.median(field._feature(proc, a, False, fs[band]).C.abs().numpy()))))
    return [(*k, *(float(np.mean(col)) for col in zip(*v))) for k, v in acc.items()]


# --- 3b. Buzzoni's cyclic modulation spectrum beside ours ---------------------------------------
def buzzoni_demo(seed: int = 0, snr_db: float = -16.0):
    """Buzzoni's CMS demo, in our theory: impacts at 10 Hz (fs = 25600) with zero-mean random
    amplitudes, each ringing a resonance at 4000 Hz with ζ = 0.05, in real white noise at −16 dB."""
    from cyclo.pulses import Resonance
    from cyclo.process import pam
    T = 25600 / 10
    z = pam(cyclo.alphabet("bpsk"), Resonance(T, 4000 / 25600, 2 * 0.05 * 4000 / 25600), T, key=1, seed=seed, tag="Impacts")
    w = cyclo.awgn(2 * 10 ** (-snr_db / 10), seed=seed)                       # real noise of variance 10^(−SNR/10)
    return z + (w + w.conj()) * 0.5


CMS_N, CMS_NWIN, CMS_HOP = 1 << 17, 500, 125                                  # his demo: 5 s, Nwin 500, overlap 0.75


@functools.cache
def cms(seeds: int = SEEDS, harmonics: int = 3):
    """[(SNR, α, implementation, line, coherence, theory)]: the cyclic modulation coherence of
    Buzzoni's CMSfun (cohFlag = 1, his settings) and our cms at the impact rate's first harmonics,
    the line (cells of 1/(K·R), K frames at hop R) on which each puts the feature by its own α
    labels, and the median coherence on the cells where the theory's |S^α| is within 3 dB of its
    peak, against the theory's there; means over seeds. His f axis is j/Nwin for column j (his own
    `ff` is one bin short)."""
    T = 25600 / 10
    K = (CMS_N - CMS_NWIN) // CMS_HOP + 1
    n = K * CMS_HOP
    acc = {}
    for snr in (-16.0, 0.0):
        for seed in range(seeds):
            proc = buzzoni_demo(seed, snr)
            alphas = [k / T for k in range(1, harmonics + 1)]
            truth = field.Truth(proc, [(a, False) for a in alphas])
            x = proc.render(CMS_N).real.double().numpy()
            r = octave("[Sxx, Cxx, tt, ff, alpha] = CMSfun(x, x, 1, Nwin, 0.75, 1, 0, 0)",
                       {"x": x.reshape(-1, 1), "Nwin": float(CMS_NWIN)}, ["Cxx", "alpha"], matlab=False)
            C = r["Cxx"]
            A = np.broadcast_to(r["alpha"][:, None], C.shape)
            F = np.broadcast_to((np.arange(C.shape[1]) / CMS_NWIN)[None, :], C.shape)
            pl = cyclo.cms(torch.tensor(x, dtype=torch.complex64), CMS_NWIN, hop=CMS_HOP)
            A2, F2 = (np.broadcast_to(v.numpy(), pl.S.shape) for v in (pl.alpha, pl.f))
            for a in alphas:
                for who, (AA, FF, CC) in (("Buzzoni", (A, F, C)), ("cyclo", (A2, F2, pl.C.numpy()))):
                    lines = [field._line(AA, a + d / n, n) for d in range(-3, 4)]
                    peaks = [np.abs(CC[m]).max() if m.any() else 0.0 for m in lines]
                    best = int(np.argmax(peaks))
                    m = lines[best]
                    f, c = FF[m], np.abs(CC[m])
                    strong = truth.at(a, False, f) >= 0.5 * truth.S[a, False].max()
                    th = field._feature(proc, a, False, f[strong]).C.abs().numpy()
                    acc.setdefault((snr, a, who), []).append((best - 3, np.median(c[strong]), np.median(th)))
    rows = []
    for (snr, a, who), v in acc.items():
        lines = [o for o, _, _ in v]
        rows.append((snr, a, who, max(set(lines), key=lines.count), float(np.mean([c for _, c, _ in v])),
                     float(np.mean([t for _, _, t in v]))))
    return rows


@functools.cache
def cms_axis():
    """(label ÷ truth, predicted (K·R)/N): where CMSfun's α labels put a feature it finds in the
    right bin. It takes its frames to tile the record (L/K apart) where they are R apart."""
    p = vibration(0, f0=0.01)
    x = p.render(N).real.double().numpy()
    Nwin = 64
    r = octave("[Sxx, Cxx, tt, ff, alpha] = CMSfun(x, x, 1, Nwin, 0.75, 1, 0, 0)",
               {"x": x.reshape(-1, 1), "Nwin": float(Nwin)}, ["Cxx", "alpha"], matlab=False)
    R = Nwin - int(np.floor(Nwin * 0.75))
    K = (N - Nwin) // R + 1
    prof = r["Cxx"].max(1)
    m = (r["alpha"] > 0.008) & (r["alpha"] < 0.012)
    i = np.nonzero(m)[0][np.argmax(prof[m])]
    return float(r["alpha"][i] / (i / (K * R))), K * R / N


# --- 4. error bars ------------------------------------------------------------------------------------
@functools.cache
def error_bars(seeds: int = 16):
    """[(implementation, α, ratio)]: each cell's variance over seeds of the Welch estimate (CPS_W's,
    our scf_slice's, both Hann 256) against the Gaussian prediction V·S⁰(f + α/2)·S⁰(f − α/2) with
    the theory's PSD and each one's own variance-reduction factor V: mean over the cells where both
    components are within 15 dB of the PSD's peak. 1 if the error bars are calibrated. At α = 0.2,
    where rect BPSK (1/T = 1/8) has no feature, and at α = 1/T, where it has one (and is not
    Gaussian there)."""
    grid = field.ON
    proc0 = field.bpsk(grid, 0)
    ev = theory.psd_interp(proc0)
    est = {}
    for seed in range(seeds):
        z = field.bpsk(grid, seed).render(field.N).numpy().astype(complex)
        zt = torch.tensor(z, dtype=torch.complex64)
        for a in (0.2, grid[0]):
            r = octave("Sp = CPS_W(x, x, a, 512, 170, hanning(256), 'sym'); Sn = Sp.S; V = Sp.Var_Reduc",
                       {"x": z.reshape(-1, 1), "a": a}, ["Sn", "V"])
            est.setdefault(("Antoni", "CPS_W (Hann 256, 2/3 overlap)", a), [WELCH_F, [], r["V"]])[1].append(r["Sn"])
            f, S, _ = cyclo.scf_slice(zt, a, 256)
            V = cyclo.scf.welch_variance("hann", 256, 64, (field.N - 256) // 64 + 1)
            est.setdefault(("cyclo", "scf_slice (Hann 256, hop 64)", a), [f.numpy(), [], V])[1].append(S.numpy())
    rows = []
    for (who, name, a), (f, ss, V) in est.items():
        ss = np.array(ss)
        var = (np.abs(ss - ss.mean(0)) ** 2).sum(0) / (len(ss) - 1)
        ft = torch.tensor(np.asarray(f, float))
        pred = (V * ev(ft + a / 2) * ev(ft - a / 2)).numpy()
        band = field._band(proc0, f, a)
        rows.append((who, name, a, float(np.mean(var[band] / pred[band]))))
    return rows


# --- 5. speed ------------------------------------------------------------------------------------------
@functools.cache
def speed():
    "[(scene settings, Fast_SC s, fast_sc s)]: Antoni's timed inside Octave; ours median of 3, 4 threads."
    rows = []
    for name, n, Nw, amax in (("N = 2^16, Nw 256, α ≤ 0.05", 1 << 16, 256, 0.05),
                              ("N = 2^15, Nw 128, α ≤ 0.35 (hop 1)", 1 << 15, 128, 0.35)):
        x = np.random.default_rng(1).standard_normal(n)
        t_a = fast_sc_antoni(x, Nw, amax)["t"]
        xt = torch.tensor(x, dtype=torch.complex64)
        t_o = field._clock(lambda: cyclo.fast_sc(xt, Nw, alpha_range=(0.0, amax)))
        rows.append((name, float(t_a), t_o))
    return rows


def main():
    torch.set_num_threads(4)
    print("## Calibration: unit white noise, the PSD each reports at α = 0 (dB; truth 0)\n")
    print("| implementation | estimator | level dB |\n|---|---|---|")
    for who, est, lev in calibration():
        print(f"| {who} | {est} | {lev:+.2f} |")
    print(f"\n## Fast_SC and fast_sc on real scenes ({SEEDS} seeds): line (1/N), level vs theory (dB), coherence vs theory\n")
    print("Theory at Nw: what a Fast-SC strip of Nw channels converges to (`theory.expected_coherence`).\n")
    print("| scene | α | implementation | estimator | line | level dB | coherence | theory | theory at Nw |\n"
          "|---|---|---|---|---|---|---|---|---|")
    fmt = lambda v, s: "—" if v is None else s.format(v)
    for scene, a, who, est, line, lev, coh, th, res in planes():
        print(f"| {scene} | {a:g} | {who} | {est} | {line:+d} | {fmt(lev, '{:+.2f}')} | {fmt(coh, '{:.3f}')} | "
              f"{fmt(th, '{:.3f}')} | {fmt(res, '{:.3f}')} |")
    print(f"\n## CPS_W and SCoh_W beside our TSM, complex rect BPSK ({SEEDS} seeds)\n")
    print("| grid | implementation | estimator | nc level dB | conj level dB | coherence | theory |\n|---|---|---|---|---|---|---|")
    for g, who, est, ln, lc, coh, th in welch():
        print(f"| {g} | {who} | {est} | {ln:+.2f} | {lc:+.2f} | {coh:.3f} | {th:.3f} |")
    ratio, pred = cms_axis()
    K = (CMS_N - CMS_NWIN) // CMS_HOP + 1
    print(f"\n## Buzzoni's CMSfun beside our cms, on his demo ({SEEDS} seeds)\n\nHis α labels: ×{ratio:.5f} the truth "
          f"where (K·R)/N = {pred:.5f} (Nwin 64, N = 2^15); at his demo's settings (K·R)/N = {K * CMS_HOP / CMS_N:.5f}.\n")
    print("| SNR dB | α (impact-rate harmonic) | implementation | line | coherence | theory |\n|---|---|---|---|---|---|")
    for snr, a, who, line, coh, th in cms():
        print(f"| {snr:g} | {a * 25600:g} Hz | {who} | {line:+d} | {coh:.3f} | {th:.3f} |")
    print("\n## Error bars: each cell's variance over 16 seeds / the Gaussian V·S⁰S⁰ (1 = calibrated)\n")
    print("| implementation | estimator | α | ratio |\n|---|---|---|---|")
    for who, est, a, ratio in error_bars():
        print(f"| {who} | {est} | {a:g}{' (no feature)' if a == 0.2 else ' (1/T)'} | {ratio:.3f} |")
    print("\n## Speed: Fast_SC (timed inside Octave) and fast_sc, real white noise\n")
    print("| settings | Fast_SC (Octave) s | fast_sc s |\n|---|---|---|")
    for name, ta, to in speed():
        print(f"| {name} | {ta:.2f} | {to:.3f} |")


if __name__ == "__main__":
    main()
