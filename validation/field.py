"""The field: other open implementations of CSP, run as published on the same signals as this
toolbox, and judged by the exact theory of the sampled signal.

    python -m validation.field      every table, as Markdown
    pytest validation               the facts docs/landscape.md cites, as pass/fail bounds

  calibration()    unit white noise: the PSD level each estimator reports (dB from the truth, 0)
  placement()      rect BPSK, full-plane estimators: the cell (of 1/N) where each puts a feature,
                   and the feature's level relative to its own PSD, against the theory's
  slices()         single-α estimators, on and off the FFT grid: the same relative level
  coherence()      what each reports as coherence: on noise (a coherence is at most 1), and in
                   the band of a feature, against the theory's coherence on the same cells
  noise_reports()  libcsp's report pipeline and our `search` on white noise: what each reports
  gallery()        the same two on Spooner's gallery, where the truth is k/T₀ and 2f_c + k/T₀
  blog_psd()       Markowski's lesson script's PSD comparison (Spooner's figure of it), recomputed
                   as it computes it, each curve against the theory
  rate_rounding()  mksig's symbol rates against those asked for, read by our blind estimate
  april_dual()     mksig's two-BPSK demo through both pipelines, and our blind estimates
  speed()          full-plane SSCA and FAM, seconds

Levels are medians, over the cells where the theory is within 3 dB of its peak, of estimate over
theory, averaged over seeds: the PSD's the same way, so a tool's scale convention cancels and
what is left is its bias. (Peaks of single records are biased up by their own noise.)

The implementations: Markowski's libcsp (SSCA, FAM, FSM, TSM, and the `csp` report program's
blind pipeline), Leong's FAM (phwl/cyclostationary, derived from avian2's spectrum-sensing code),
PySDR's chapter 22 (its code blocks, run verbatim with only `alphas`-like parameter lines
replaced), and Casagrande Hirono's cyclic periodogram (fchirono/cyclostationarity_analysis).
Each is fetched at a pinned commit and verified by SHA-256 (validation/fetch.py), executed from
the cache (never put on sys.path), and never redistributed. Where a defect stops or bends one,
the tables also show it with that one line fixed, so the method is judged and not only the slip.

Signals: rect BPSK at noise −10 dB, on the FFT grid (1/T = 1/8, f_c = 1/16: every αN/2 an
integer at N = 2^16) and off it (Spooner's 1/T = 0.1, f_c = 0.05).
"""
import ast
import contextlib
import functools
import importlib.machinery
import importlib.util
import io
import math
import sys
import tempfile
import textwrap
import time
import types
from pathlib import Path

import numpy as np
import torch

import cyclo
from cyclo import theory

from .fetch import archive, source

N = 1 << 16
ON, OFF = (0.125, 0.0625), (0.1, 0.05)             # (1/T, f_c)
GRIDS = (("on grid", ON), ("off grid", OFF))
SEEDS = 4
FINE = np.arange(8192) / 8192 - 0.5


# --- loading the published code ----------------------------------------------------------------
def _module(name: str, path: Path, deps: dict | None = None):
    "Execute a fetched file as a fresh module, with `deps` importable under their names meanwhile."
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    saved = {k: sys.modules.get(k) for k in deps or {}}
    sys.modules.update(deps or {})
    try:
        loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return mod


def libcsp(fixed: bool = False):
    """libcsp as published; with `fixed`, binArrays returns an empty index list for empty input
    (as published it returns `([], [])`, which binAlpha cannot index with)."""
    util = _module("util", source("libcsp_util.py"))
    lib = _module("libcsp", source("libcsp.py"), {"util": util})
    if fixed:
        published = lib.binArrays
        lib.binArrays = lambda x, y, eps: [] if len(x) == 0 else published(x, y, eps)
    return lib, util


@functools.cache
def libcsp_cli(fixed: bool = False):
    "The `csp` report program, for its analyze(); plotting, LaTeX and .mat reading are stubbed (unused)."
    lib, util = libcsp(fixed)
    stub = types.ModuleType("unused")
    return _module("libcsp_cli", source("libcsp_cli.py"),
                   {"util": util, "libcsp": lib, "cspPlot": stub, "matlab5": stub, "tex": stub})


def _quiet_plots():
    import matplotlib
    matplotlib.use("Agg")


@functools.cache
def phwl():
    _quiet_plots()
    return _module("phwl_fam", source("phwl_fam.py"))


FCHIRONO_T = "t_block = np.linspace(n_start/fs, (n_start+Ndft)/fs, Ndft)"   # Ndft points over Ndft + 1 samples


@functools.cache
def fchirono(fixed: bool = False):
    """Its two estimator functions, verbatim, with the file's imports (the file is also a demo
    script, which plots, and fails on matplotlib ≥ 3.9's removal of cm.get_cmap). With `fixed`, each
    block's time axis is n_start + 0 … Ndft − 1 rather than a linspace that includes its end."""
    _quiet_plots()
    text = source("fchirono.py").read_text()
    assert text.count(FCHIRONO_T) == 1
    if fixed:
        text = text.replace(FCHIRONO_T, "t_block = (n_start + np.arange(Ndft))/fs")
    tree = ast.parse(text)
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
            or (isinstance(n, ast.FunctionDef) and n.name in ("calc_xspec_block", "cyclic_periodogram"))]
    mod = types.ModuleType("fchirono")
    exec(compile(ast.Module(keep, []), str(source("fchirono.py")), "exec"), mod.__dict__)
    return mod


class _NoPlot:
    "Stands in for matplotlib.pyplot in PySDR's blocks: every attribute and call is a no-op."
    def __getattr__(self, name):
        return self

    def __call__(self, *a, **kw):
        return self

    def __iter__(self):
        return iter((self, self))


PYSDR = {"fsm": 264, "tsm": 306, "coherence": 618, "conj": 739, "fam": 835}   # line of each block's directive


@functools.cache
def _pysdr_blocks():
    lines = source("pysdr.rst").read_text().splitlines()
    out = {}
    for i, ln in enumerate(lines):
        if ln.strip() == ".. code-block:: python":
            body = []
            for nxt in lines[i + 1:]:
                if nxt.strip() and not nxt.startswith((" ", "\t")):
                    break
                body.append(nxt)
            out[i + 1] = textwrap.dedent("\n".join(body))
    return out


def pysdr(block: str, samples, **params) -> dict:
    "Run one of PySDR's code blocks on `samples`, with the named parameter lines replaced; its namespace."
    code = _pysdr_blocks()[PYSDR[block]].splitlines()
    for k, v in params.items():
        i = next(j for j, ln in enumerate(code) if ln.split("=")[0].strip() == k)
        code[i] = f"{k} = {v}"
    ns = {"np": np, "samples": samples, "plt": _NoPlot()}
    exec(compile("\n".join(code), f"PySDR:{block}", "exec"), ns)
    return ns


# --- signals, theory, and the band-median level ----------------------------------------------------
def bpsk(grid, seed: int = 3):
    rate, fc = grid
    return cyclo.build({"seed": seed, "noise_db": -10, "sources": [
        {"type": "linear", "constellation": "bpsk", "rate": rate, "carrier": fc, "pulse": "rect"}]})


def noise(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def _feature(proc, alpha, conj, f):
    return theory.features(proc, torch.as_tensor(np.asarray(f, float)), conj, (alpha - 1e-9, alpha + 1e-9),
                           min_strength=0)[0]


class Truth:
    """The exact |S^α| of a scene on a fine periodic grid: the PSD, and each (α, conj) of `features`
    (a (1/T, f_c) grid: the non-conjugate 1/T and the conjugate 2f_c)."""
    def __init__(self, proc, features):
        if len(features) == 2 and not isinstance(features[0], tuple):
            features = [(features[0], False), (2 * features[1], True)]
        self.proc = proc
        self.S = {(0.0, False): theory.psd(proc, torch.tensor(FINE)).numpy()}
        for a, conj in features:
            self.S[a, conj] = _feature(proc, a, conj, FINE).S.abs().numpy()

    def at(self, alpha, conj, f):
        return np.interp(np.asarray(f, float), FINE, self.S[alpha, conj], period=1.0)

    def ratio(self, alpha, conj, f, est, within_db=3.0):
        "Median of |estimate| over theory, on the cells where the theory is within `within_db` of its peak."
        f, est = np.asarray(f, float).ravel(), np.abs(np.asarray(est)).ravel()
        t = self.at(alpha, conj, f)
        m = (t >= self.S[alpha, conj].max() * 10 ** (-within_db / 10)) & np.isfinite(est)
        return float(np.median(est[m] / t[m]))


def _db(v):
    return 10 * math.log10(max(float(v), 1e-300))


def _line(A, alpha, n):
    "Mask of the cells on the α grid line nearest `alpha`, if one lies within half a cell (1/2n) of it."
    A = np.asarray(A, float)
    d = np.abs(A - alpha)
    dmin = float(d.min())
    return (d <= dmin + 1e-12) if dmin <= 0.5 / n else np.zeros(A.shape, bool)


def _psd_line(A, S, n):
    "The mask of the α = 0 line — whichever of the lines labelled −1/n, 0, +1/n holds it — and the label."
    best = None
    for d in (-1, 0, 1):
        m = _line(A, d / n, n)
        if m.any() and (best is None or np.median(np.abs(S[m])) > best[0]):
            best = (np.median(np.abs(S[m])), m, d)
    return best[1], best[2]


# --- 1. calibration ----------------------------------------------------------------------------
@functools.cache
def calibration():
    "[(implementation, estimator, level dB, note)] on unit-PSD complex white noise, N = 2^16."
    x = noise(N + 64)
    xt = torch.tensor(x, dtype=torch.complex64)
    lib, _ = libcsp()
    med = lambda v: float(np.median(np.abs(v)))
    rows = []
    X = lib.cyperInit(x[:N])
    rows.append(("libcsp", "FSM (cyper, smooth N/100)", med(lib.smooth(lib.cyper(X, 0), N // 100)), ""))
    rows.append(("libcsp", "TSM (512, its report's default)", med(lib.scfTsm(x[:N], 512, 0)), ""))
    f, A, S = lib.ssca(x, 64, N=N)
    rows.append(("libcsp", "SSCA (N′ = 64)", med(S[_psd_line(A, S, N)[0]]), ""))
    fj, A, S = lib.fam(x[:N], 8)
    A = np.broadcast_to(A, S.shape)
    m, d = _psd_line(A, S, N)
    rows.append(("libcsp", "FAM (L = 8, N′ = 32)", med(S[m]), f"= 1.5·N′; and α = 0 is the line it labels {d:+d}/N"))
    Sx = phwl().scd_fam(x[:N], 64, 16)
    rows.append(("phwl", "FAM (N′ = 64, L = 16)", med(Sx[:, Sx.shape[1] // 2]), ""))
    ns = pysdr("fsm", x[:N], alphas="np.array([0.0, 0.0])")
    rows.append(("PySDR", "FSM", med(ns["SCF"][1]), "unnormalised (teaching code)"))
    ns = pysdr("tsm", x[:N], alphas="np.array([0.0, 0.0])")
    rows.append(("PySDR", "TSM", med(ns["SCF"][1]), "unnormalised (teaching code)"))
    Sxy, _ = fchirono().cyclic_periodogram(x[:N], x[:N], np.array([0.0]), 256, 1.0)
    rows.append(("fchirono", "TSM (256)", med(Sxy[0]), ""))
    rows.append(("cyclo", "FSM (Δf = 0.01)", med(cyclo.scf_fsm(xt[:N], 0.0, df=0.01)[1].numpy()), ""))
    rows.append(("cyclo", "TSM (256)", med(cyclo.scf_slice(xt[:N], 0.0, 256)[1].numpy()), ""))
    for name, pl in (("SSCA (N′ = 64)", cyclo.ssca(xt, 64)), ("FAM (N′ = 64)", cyclo.fam(xt[:N], 64)),
                     ("Fast-SC (128)", cyclo.fast_sc(xt[:N], 128))):
        A, S = np.broadcast_to(pl.alpha.numpy(), pl.S.shape), pl.S.numpy()
        rows.append(("cyclo", name, med(S[_psd_line(A, S, N)[0]]), ""))
    return [(who, est, _db(v), note) for who, est, v, note in rows]


# --- 2. placement of a feature in full-plane estimators ----------------------------------------
def _planes(x, xt, conj):
    "{(implementation, estimator): (α, f, S, cells per unit α)}, broadcast to S's shape, every full-plane estimator."
    lib, _ = libcsp()
    out = {}
    f, A, S = lib.ssca(x, 64, N=N, conj=conj)
    out["libcsp", "SSCA (N′ = 64)"] = (A, f, S, N)
    fj, A, S = lib.fam(x[:N], 8, conj=conj)
    out["libcsp", "FAM (L = 8)"] = (A, fj, S, N)
    if not conj:
        Sx = phwl().scd_fam(x[:N], 64, 16)                     # rows f_i = i/N′ − ½, columns α = a/n − 1
        n2 = Sx.shape[1] // 2
        out["phwl", "FAM (N′ = 64, L = 16)"] = ((np.arange(2 * n2) / n2 - 1)[None, :],
                                                 (np.arange(64) / 64 - 0.5)[:, None], Sx, n2)
        ns = pysdr("fam", x)                                    # rows α = a/n − 1, columns f_i = i/N′ − ½
        n3, Np = ns["N"], ns["Np"]
        out["PySDR", f"FAM (its N = {n3})"] = ((np.arange(2 * n3) / n3 - 1)[:, None],
                                               (np.arange(Np) / Np - 0.5)[None, :], np.sqrt(ns["SCF"]), n3)
    for name, pl in (("SSCA (N′ = 64, pad 1)", cyclo.ssca(xt, 64, conj=conj, pad=1)),
                     ("SSCA (N′ = 64; pad 2, the default)", cyclo.ssca(xt, 64, conj=conj)),
                     ("FAM (N′ = 64)", cyclo.fam(xt[:N], 64, conj=conj)), ("Fast-SC (128)", cyclo.fast_sc(xt[:N], 128, conj=conj))):
        out["cyclo", name] = (pl.alpha.numpy(), pl.f.numpy(), pl.S.numpy(), N)
    return {k: (*(np.broadcast_to(v, np.shape(S)) for v in (A, F)), S, n) for k, (A, F, S, n) in out.items()}


@functools.cache
def placement(seeds: int = SEEDS):
    """[(grid, conj, implementation, estimator, cell, level dB)]: the α line (in cells of 1/n from the
    true α, −3 … +3) holding the feature's largest value, most often over the seeds; and the
    feature's band-median level there over the PSD's, against the theory, in dB (mean over seeds)."""
    acc = {}
    for gname, grid in GRIDS:
        for seed in range(seeds):
            proc = bpsk(grid, seed)
            truth = Truth(proc, grid)
            x = proc.render(N + 64).numpy().astype(complex)
            xt = torch.tensor(x, dtype=torch.complex64)
            nc = _planes(x, xt, False)
            r0 = {k: truth.ratio(0.0, False, F[m], S[m]) for k, (A, F, S, n) in nc.items()
                  for m in [_psd_line(A, S, n)[0]]}
            for conj in (False, True):
                a0 = 2 * grid[1] if conj else grid[0]
                for key, (A, F, S, n) in (_planes(x, xt, True) if conj else nc).items():
                    lines = [_line(A, a0 + d / n, n) for d in range(-3, 4)]
                    peaks = [np.abs(S[m]).max() if m.any() else 0.0 for m in lines]
                    best = int(np.argmax(peaks))
                    m = lines[best]
                    level = _db(truth.ratio(a0, conj, F[m], S[m]) / r0[key])
                    acc.setdefault((gname, conj, *key), []).append((best - 3, level))
    return [(*k, max(set(o for o, _ in v), key=[o for o, _ in v].count), float(np.mean([lv for _, lv in v])))
            for k, v in acc.items()]


# --- 3. single-α estimators ----------------------------------------------------------------------
def _slices(x, grid, conj):
    "{(implementation, estimator): ((f, Ŝ^α), (f, Ŝ⁰))} for the single-α estimators."
    lib, _ = libcsp()
    xt = torch.tensor(x, dtype=torch.complex64)
    a = 2 * grid[1] if conj else grid[0]
    fN, f512, f256, fdec = ((np.arange(L) - L // 2) / L for L in (N, 512, 256, N))
    fdec = fdec[::256]
    X = lib.cyperInit(x)
    out = {("libcsp", "FSM (cyper, smooth N/100)"): ((fN, lib.smooth(lib.cyper(X, a, conj), N // 100)),
                                                    (fN, lib.smooth(lib.cyper(X, 0), N // 100))),
           ("libcsp", "TSM (512)"): ((f512, lib.scfTsm(x, 512, a, conj)), (f512, lib.scfTsm(x, 512, 0)))}
    py = pysdr("fsm", x, alphas=f"np.array([0.0, 0.0, {grid[0]}])")
    if conj:
        out["PySDR", "FSM, conjugate"] = ((fdec, pysdr("conj", x, alphas=f"np.array([{a}])")["SCF"][0]), (fdec, py["SCF"][1]))
    else:
        out["PySDR", "FSM"] = ((fdec, py["SCF"][2]), (fdec, py["SCF"][1]))
        pyt = pysdr("tsm", x, alphas=f"np.array([0.0, 0.0, {a}])")
        out["PySDR", "TSM"] = ((f256, pyt["SCF"][2]), (f256, pyt["SCF"][1]))
    for fixed in (False, True):
        fch = fchirono(fixed)
        S0, _ = fch.cyclic_periodogram(x, x, np.array([0.0]), 256, 1.0)
        S1, _ = fch.cyclic_periodogram(x, x, np.array([a]), 256, 1.0, mode="conj" if conj else "non-conj")
        out["fchirono", "TSM (256)" + (", time axis fixed" if fixed else "")] = ((f256, S1[0]), (f256, S0[0]))
    for name, fn in (("FSM (Δf = 0.01)", lambda al, c: cyclo.scf_fsm(xt, al, df=0.01, conj=c)),
                     ("TSM (256)", lambda al, c: cyclo.scf_slice(xt, al, 256, conj=c))):
        f1, S1, _ = fn(a, conj)
        f0, S0, _ = fn(0.0, False)
        out["cyclo", name] = ((f1.numpy(), S1.numpy()), (f0.numpy(), S0.numpy()))
    return out


@functools.cache
def slices(seeds: int = SEEDS):
    "[(grid, conj, implementation, estimator, level dB)]: band-median level of Ŝ^α over Ŝ⁰'s, against the theory."
    acc = {}
    for gname, grid in GRIDS:
        for seed in range(seeds):
            proc = bpsk(grid, seed)
            truth = Truth(proc, grid)
            x = proc.render(N).numpy().astype(complex)
            for conj in (False, True):
                a = 2 * grid[1] if conj else grid[0]
                for key, ((fa, Sa), (f0, S0)) in _slices(x, grid, conj).items():
                    lv = _db(truth.ratio(a, conj, fa, Sa) / truth.ratio(0.0, False, f0, S0))
                    acc.setdefault((gname, conj, *key), []).append(lv)
    return [(*k, float(np.mean(v))) for k, v in acc.items()]


# --- 4. coherence --------------------------------------------------------------------------------
def _band(proc, f, a, within_db=15.0):
    "Frequencies (non-conjugate α) whose two components both have PSD within `within_db` of the peak."
    f = torch.as_tensor(np.asarray(f, float), dtype=torch.float64)
    ev = theory.psd_interp(proc)
    lo = float(theory.psd(proc, torch.tensor(FINE)).max()) * 10 ** (-within_db / 10)
    return ((ev(f + a / 2) >= lo) & (ev(f - a / 2) >= lo) & (f.abs() + a / 2 <= 0.5)).numpy()


def _coherences(x, a):
    "{(implementation, estimator): (f, |C|)} at one non-conjugate α."
    lib, _ = libcsp()
    xt = torch.tensor(x[:N], dtype=torch.complex64)
    out = {}
    out["libcsp", "FSM (sc)"] = ((np.arange(N) - N // 2) / N, np.abs(lib.sc(x[:N], a)))
    f, A, S = lib.ssca(x, 64, N=N)
    m = _line(A, a, N)
    out["libcsp", "SSCA (sscaSc)"] = (f[m], np.abs(lib.sscaSc(x, S)[m]))
    ns = pysdr("coherence", x[:N], alphas=f"np.array([0.0, {a}])")
    out["PySDR", "COH"] = ((np.arange(N)[::256] - N // 2) / N, ns["COH"][1])
    for fixed in (False, True):
        _, coh = fchirono(fixed).cyclic_periodogram(x[:N], x[:N], np.array([a]), 256, 1.0)
        out["fchirono", "TSM (256)" + (", time axis fixed" if fixed else "")] = (np.arange(256) / 256 - 0.5, np.abs(coh[0]))
    f, _, C = cyclo.scf_fsm(xt, a, df=0.01)
    out["cyclo", "FSM (Δf = 0.01)"] = (f.numpy(), C.abs().numpy())
    f, _, C = cyclo.scf_slice(xt, a, 256)
    out["cyclo", "TSM (256)"] = (f.numpy(), C.abs().numpy())
    for pad in (1, 2):
        pl = cyclo.ssca(torch.tensor(x, dtype=torch.complex64), 64, pad=pad)
        A, F = (np.broadcast_to(v.numpy(), pl.S.shape) for v in (pl.alpha, pl.f))
        m = _line(A, a, N)
        out["cyclo", "SSCA (N′ = 64, pad 1)" if pad == 1 else "SSCA (N′ = 64; pad 2, the default)"] = \
            (F[m], pl.C.abs().numpy()[m])
    return out


RESOLUTION = {("cyclo", "TSM (256)"): ("strip", 256), ("cyclo", "SSCA (N′ = 64, pad 1)"): ("ssca", 64),
              ("cyclo", "SSCA (N′ = 64; pad 2, the default)"): ("ssca", 64)}     # each one's own kernels


@functools.cache
def coherence(seeds: int = SEEDS):
    """[(grid, implementation, estimator, max |C| on noise, median |C| in band, theory's median on
    the same cells, the theory at the estimator's resolution there or None)] at α = 1/T, N = 2^16; the
    band: both components within 15 dB of the PSD's peak. The theory at resolution is what an
    estimator with those kernels converges to (`theory.expected_coherence`): the distance from it is
    the bias, the rest of the distance from the pointwise theory is the resolution."""
    rows = []
    for gname, grid in GRIDS:
        a = grid[0]
        on_noise = _coherences(noise(N + 64), a)
        acc = {}
        for seed in range(seeds):
            proc = bpsk(grid, seed)
            for key, (f, C) in _coherences(proc.render(N + 64).numpy().astype(complex), a).items():
                f = np.asarray(f, float)
                m = _band(proc, f, a) & np.isfinite(C)
                th = _feature(proc, a, False, f[m]).C.abs().numpy()
                res = None
                if key in RESOLUTION:
                    kind, nchan = RESOLUTION[key]
                    fs = f[m][:: max(1, int(m.sum()) // 128)]
                    res = float(np.median(theory.expected_coherence(proc, a, False, torch.tensor(fs), nchan,
                                                                    kernel=kind).abs().numpy()))
                acc.setdefault(key, []).append((np.median(C[m]), np.median(th), res))
        rows += [(gname, *k, float(np.nanmax(on_noise[k][1])), float(np.mean([c for c, *_ in v])),
                  float(np.mean([t for _, t, _ in v])),
                  None if v[0][2] is None else float(np.mean([r for *_, r in v]))) for k, v in acc.items()]
    return rows


# --- 5. blind pipelines --------------------------------------------------------------------------
def libcsp_report(x: np.ndarray, fixed: bool = False) -> dict:
    "The cycle frequencies libcsp's `csp` program reports for x (its defaults: SSCA, TSM, coherence > 0.1)."
    cli = libcsp_cli(fixed)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "signal.iq"
        x.astype(np.complex64).tofile(p)
        cfg = {"fc_Hz": 0, "fs_Hz": 1, "blind": "ssca", "scf": "tsm", "sig": str(p), "thresh": 0.1, "win": None}
        with contextlib.redirect_stdout(io.StringIO()):
            res, _ = cli.analyze(cfg)
    return {"nc": [float(a) for a in res["alphaN"]], "conj": [float(a) for a in res["alphaC"]]}


def _report(x, fixed=False):
    try:
        return libcsp_report(x, fixed)
    except Exception as e:                       # the published pipeline's own failure, recorded
        return {"error": f"{type(e).__name__}: {e}"}


def ours_report(x) -> dict:
    xt = torch.as_tensor(x).to(torch.complex64)
    return {"nc": [d.alpha for d in cyclo.search(xt, conj=False)[0]],
            "conj": [d.alpha for d in cyclo.search(xt, conj=True)[0]]}


@functools.cache
def noise_reports(sizes=(1 << 14, 1 << 16), seeds: int = 4):
    "{N: [(libcsp's report, ours)]} on complex white noise: every cycle frequency reported is false."
    return {n: [(_report(noise(n, s)), ours_report(noise(n, s))) for s in range(seeds)] for n in sizes}


GALLERY = ["bpsk", "bpskrect", "qpsk", "qpskrect", "8psk", "8pskrect", "16qam", "16qamrect", "dqpsk", "dqpskrect",
           "ook", "ookrect"]
REAL = {"bpsk", "bpskrect", "ook", "ookrect"}     # real constellations: conjugate features at 2f_c + k/T₀


def truth(stem: str, alpha: float, conj: bool, tol: float) -> bool:
    "Is α a cycle frequency of the gallery signal `stem` (1/T₀ = 0.1, f_c = 0.05)?"
    if conj:
        k = round((alpha - 0.1) * 10)
        return stem in REAL and abs(alpha - 0.1 - k / 10) < tol
    k = round(alpha * 10)
    return k != 0 and abs(alpha - k / 10) < tol


def _score(stem, rep, tol):
    if "error" in rep:
        return rep
    true = sum(truth(stem, a, False, tol) for a in rep["nc"]) + sum(truth(stem, a, True, tol) for a in rep["conj"])
    return {"true": true, "reported": len(rep["nc"]) + len(rep["conj"]),
            "fundamental": any(abs(a - 0.1) < tol for a in rep["nc"])}


@functools.cache
def gallery():
    "{stem: {'libcsp': score, 'libcsp, fixed': score, 'cyclo': score}} on the PSK/QAM/ASK gallery signals."
    root = archive("gallery")
    out = {}
    for s in GALLERY:
        x = cyclo.read_tim(root / f"scene_{s}.tim")
        tol = 3 / len(x)
        xn = x.numpy().astype(complex)
        out[s] = {"libcsp": _score(s, _report(xn), tol), "libcsp, fixed": _score(s, _report(xn, True), tol),
                  "cyclo": _score(s, ours_report(x), tol)}
    return out


# --- 6. Markowski's companion scripts: the signal generator and the lesson script ------------------
@functools.cache
def mksig():
    "Markowski's signal generator, `mksig.py`, as published; its .mat writer (matlab5) is stubbed, unused here."
    _quiet_plots()
    return _module("mksig", source("libcsp_mksig.py"), {"matlab5": types.ModuleType("matlab5")})


@functools.cache
def _blog_prep_psd():
    "The lesson script's prepPsd, verbatim: it is nested in the script's main(), so it is taken out by the AST."
    tree = ast.parse(source("libcsp_blog.py").read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "prepPsd")
    ns = {"np": np, "csp": libcsp()[0]}
    exec(compile(ast.Module([fn], []), str(source("libcsp_blog.py")), "exec"), ns)
    return ns["prepPsd"]


def blog_signal(seed: int = 0, n_sym: int = 6560, T0: int = 10):
    """The lesson script's study signal, made the way it makes it: mksig's rect BPSK at f_c = 0.05
    and 10 dB. It sets c['bps'] = 1/T0, a key mkSig never reads (it reads 'baud'), so the rate is
    mksig's default 0.1 whatever T0 is."""
    ms = mksig()
    c = ms.configDefault()
    c.update(bps=1 / T0, fc_Hz=0.05, nSym=n_sym, snr_dB=10.0)
    np.random.seed(seed)
    return ms.mkSig(c)


@functools.cache
def blog_psd(seed: int = 0):
    """{curve: dB against the theory}: Figure 3 of Spooner's post on the companion (13 Aug 2026), the
    lesson script's 'PSD Comparison' of FAM, SSCA and TSM, recomputed as the script computes it (its
    FAM with L = 8, N′ = 32; its SSCA with N′ = 64; `scfFilter(…, alpha0=0)` and its prepPsd); and,
    beside them, libcsp's FAM α = 0 line itself, the cells the plotted FAM curve averages at each
    frequency, and that curve without the α = 0 line."""
    lib, _ = libcsp()
    n, Np = N, 64
    sig = blog_signal(seed, int(np.ceil((n + Np) / 10)))
    truth = Truth(bpsk(OFF, 0), OFF)
    db = lambda f, s: _db(truth.ratio(0.0, False, f, s))
    prep = _blog_prep_psd()
    x = sig[: n + Np]
    fS, aS, ssca = lib.ssca(x, Np, n, conj=False)
    qS = lib.scfFilter(fS, aS, lib.sscaSc(x, ssca, conj=False), ssca, threshold=0, top=0, alpha0=0)
    x = sig[:n]
    fF, aF, fam = lib.fam(x, 8, conj=False)
    qF = lib.scfFilter(fF, aF, lib.famSc(x, fF, aF, fam, conj=False), fam, threshold=0, top=0, alpha0=0)
    tsm = np.abs(lib.scfTsm(x, 64, 0, taper=False))
    A, F = np.broadcast_to(aF, fam.shape), np.broadcast_to(fF, fam.shape)
    m, d = _psd_line(A, fam, n)
    line = np.abs(qF[:, 1] - d / (n + 32 - 8)) < 0.5 / n          # its α axis divides by the padded length
    fo, So = (v.numpy() for v in cyclo.scf_slice(torch.tensor(x, dtype=torch.complex64), 0.0, 256)[:2])
    out = {"FAM, as plotted": db(*prep(qF)), "SSCA, as plotted": db(*prep(qS)),
           "TSM (64, taper=False)": db(np.fft.fftshift(np.fft.fftfreq(len(tsm))), tsm),
           f"FAM, its α = 0 line (labelled {d:+d}/N)": db(F[m], fam[m]),
           "FAM as plotted, without its α = 0 line": db(*prep(qF[~line])),
           "ours, TSM (256), on the same signal": db(fo, So)}
    return out, int(np.median(np.unique(qF[:, 0], return_counts=True)[1]))


def rate_rounding(bauds=(0.1, 0.3, 0.07), seed: int = 0):
    "[(baud asked, samples per symbol mksig uses, rate our blind estimate reads)]: mksig's sps = int(fs/baud)."
    ms = mksig()
    rows = []
    for baud in bauds:
        c = ms.configDefault()
        c.update(baud=baud, fc_Hz=0.05, nSym=int(N * baud) + 16, snr_dB=10.0)
        np.random.seed(seed)
        x = ms.mkSig(c)
        rows.append((baud, c["sps"], cyclo.blind.estimate_rate(torch.tensor(x[:N], dtype=torch.complex64))))
    return rows


APRIL = ((1 / 16, 3.3 / 32), (1 / 32, 4 / 32))                  # mksig.bpskDual: (rate, carrier) of each BPSK


def _april_true(alpha, conj, tol):
    if conj:
        return any(abs((alpha - 2 * fc) / r - round((alpha - 2 * fc) / r)) * r < tol for r, fc in APRIL)
    k = round(alpha * 32)
    return k % 32 != 0 and abs(alpha - k / 32) < tol


@functools.cache
def april_dual(seed: int = 0):
    """mksig's two-BPSK demo (after April, 1991; the companion page's showcase): rates 1/16 and
    1/32 at carriers 3.3/32 and 4/32, overlapping. {pipeline: (true, reported)} for libcsp's report
    and our search, both planes; and our blind estimates."""
    np.random.seed(seed)
    x = mksig().bpskDual(writeFile=False)
    tol = 3 / len(x)
    score = lambda r: (sum(_april_true(a, False, tol) for a in r["nc"]) + sum(_april_true(a, True, tol) for a in r["conj"]),
                       len(r["nc"]) + len(r["conj"]))
    est = cyclo.blind.estimates(torch.tensor(x, dtype=torch.complex64))
    return {"libcsp": score(_report(x)), "cyclo": score(ours_report(x))}, est


# --- 7. speed -----------------------------------------------------------------------------------
def _clock(fn, reps=3):
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return float(np.median(times))


@functools.cache
def speed():
    "[(implementation, estimator, seconds)] for the whole plane of N = 2^16 samples (median of 3)."
    lib, _ = libcsp()
    x = noise(N + 64)
    xt = torch.tensor(x, dtype=torch.complex64)
    b = bpsk(ON).render(N + 64).numpy().astype(complex)
    return [("libcsp", "SSCA (N′ = 64)", _clock(lambda: lib.ssca(x, 64, N=N))),
            ("cyclo", "SSCA (N′ = 64)", _clock(lambda: cyclo.ssca(xt, 64))),
            ("libcsp", "FAM (L = 16, N′ = 64)", _clock(lambda: lib.fam(x[:N], 16))),
            ("phwl", "FAM (N′ = 64, L = 16; uses 2^15 of the 2^16)", _clock(lambda: phwl().scd_fam(x[:N], 64, 16))),
            ("cyclo", "FAM (N′ = 64)", _clock(lambda: cyclo.fam(xt[:N], 64))),
            ("PySDR", "FAM (N′ = 512; uses 2^13 of its 2^14)", _clock(lambda: pysdr("fam", x), reps=1)),
            ("cyclo", "Fast-SC (128)", _clock(lambda: cyclo.fast_sc(xt[:N], 128))),
            ("libcsp", "report pipeline, rect BPSK (both planes)", _clock(lambda: libcsp_report(b[:N]), reps=1)),
            ("cyclo", "`search`, rect BPSK (both planes, padded, confirmed)", _clock(lambda: ours_report(b[:N]), reps=1))]


# --- tables ---------------------------------------------------------------------------------------
def _fmt_report(r):
    if "error" in r:
        return f"crash ({r['error'].split(':')[0]})"
    return f"{r['true']}/{r['reported']}, {'yes' if r['fundamental'] else 'no'}"


def main():
    torch.set_num_threads(4)
    feat = lambda conj: "c 2f_c" if conj else "nc 1/T"
    print("## Calibration: unit white noise, the PSD level each reports (dB; truth 0)\n")
    print("| implementation | estimator | level dB | note |\n|---|---|---|---|")
    for who, est, lev, note in calibration():
        print(f"| {who} | {est} | {lev:+.2f} | {note} |")
    print(f"\n## Full-plane estimators: the α line holding the feature, and its level vs theory (dB, {SEEDS} seeds)\n")
    print("| grid | feature | implementation | estimator | line (1/N) | level dB |\n|---|---|---|---|---|---|")
    for g, conj, who, est, off, lev in placement():
        print(f"| {g} | {feat(conj)} | {who} | {est} | {off:+d} | {lev:+.2f} |")
    print(f"\n## Single-α estimators: level of the feature over the PSD's, vs theory (dB, {SEEDS} seeds)\n")
    print("| grid | feature | implementation | estimator | dB |\n|---|---|---|---|---|")
    for g, conj, who, est, lev in slices():
        print(f"| {g} | {feat(conj)} | {who} | {est} | {lev:+.2f} |")
    print(f"\n## Coherence at α = 1/T: on noise, and in the band of rect BPSK ({SEEDS} seeds)\n")
    print("| grid | implementation | estimator | max on noise | median in band | theory, same cells | theory at its resolution |\n"
          "|---|---|---|---|---|---|---|")
    for g, who, est, mx, med, th, res in coherence():
        print(f"| {g} | {who} | {est} | {mx:.3g} | {med:.3g} | {th:.3f} | {'—' if res is None else f'{res:.3f}'} |")
    print("\n## White noise: cycle frequencies reported (all false)\n")
    print("| N | libcsp's report | ours |\n|---|---|---|")
    for n, runs in noise_reports().items():
        lib = ", ".join("crash" if "error" in r else str(len(r["nc"]) + len(r["conj"])) for r, _ in runs)
        ours = ", ".join(str(len(o["nc"]) + len(o["conj"])) for _, o in runs)
        print(f"| {n} | {lib} | {ours} |")
    print("\n## Spooner's gallery: true/reported cycle frequencies, and whether 1/T₀ is among them\n")
    print("| signal | libcsp | libcsp, binArrays fixed | ours |\n|---|---|---|---|")
    for s, r in gallery().items():
        print(f"| {s} | {_fmt_report(r['libcsp'])} | {_fmt_report(r['libcsp, fixed'])} | {_fmt_report(r['cyclo'])} |")
    curves, cells = blog_psd()
    print(f"\n## Markowski's lesson script, 'PSD Comparison' (Spooner's Figure 3): each curve vs theory, dB\n\n"
          f"The plotted FAM curve averages {cells} α cells at each frequency.\n")
    print("| curve | dB |\n|---|---|")
    for name, v in curves.items():
        print(f"| {name} | {v:+.2f} |")
    print("\n## mksig: the rate asked for, the samples per symbol it uses, the rate our blind estimate reads\n")
    print("| baud | sps = int(1/baud) | blind rate |\n|---|---|---|")
    for baud, sps, r in rate_rounding():
        print(f"| {baud:g} | {sps} | {r:.6f} |")
    (scores, est) = april_dual()
    print("\n## mksig's two-BPSK demo (rates 1/16, 1/32; carriers 0.103125, 0.125): true/reported, and our blind\n")
    print("| pipeline | true / reported |\n|---|---|")
    for who, (t, r) in scores.items():
        print(f"| {who} | {t} / {r} |")
    sig = "; ".join(f"f₀ {s['f0']:.6f}, 1/T {s['rate']:.6f}" if s["rate"] else f"f₀ {s['f0']:.6f}"
                    for s in est.get("signals", [])) or f"f₀ {est['f0']}, 1/T {est['rate']}"
    print(f"\nOur blind estimates: {sig} (rate families {[round(r, 6) for r in est['rates']]}).")
    print("\n## Speed: the whole plane, N = 2^16 (s, median of 3; this machine, 4 threads)\n")
    print("| implementation | estimator | s |\n|---|---|---|")
    for who, est, s in speed():
        print(f"| {who} | {est} | {s:.3f} |")


if __name__ == "__main__":
    main()
