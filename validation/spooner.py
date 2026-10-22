"""Validation against the CSP Blog's published data (C. M. Spooner, https://cyclostationary.blog).

    python -m validation.spooner        every table, as Markdown
    pytest validation                   the same numbers as pass/fail bounds

  verification()  his theory and FSM estimates for rect BPSK (T₀ = 10, f_c = 0.05) against our
                  theory of the sampled signal and the continuous-time formula
  our_fsm()       our FSM with his settings on our rendering of his signal: the level offset per α
  fsm_mechanism() his FSM as his post describes it, on our rendering: it reproduces his α-dependence
  gallery()       blind rate and carrier for the 36 textbook signals, against what is stated
  captures()      blind rates of the 7 captured signals, against their standards' published rates

His results are a reference, not an answer key: where we disagree, the disagreement is reported
and argued on first principles (docs/landscape.md). The data are downloaded on demand and never
redistributed (validation/fetch.py); reading his .mat needs scipy (`pip install -e .[validation]`).
"""
import functools
import math
import re

import numpy as np
import torch

import cyclo
from cyclo import blind, theory

from .fetch import archive

SIGNAL = {"seed": 1, "noise_db": -10, "sources": [{"type": "linear", "constellation": "bpsk", "rate": 0.1,
                                                    "carrier": 0.05, "pulse": "rect"}]}
WIDTH = 0.02                                    # his smoothing width, confirmed by a fit at α = 0
FEATURES = [  # name, α, conjugate, his theory key, his FSM key, his frequency grid key
    ("PSD", 0.0, False, "psd_theory", "psd_fsm", "f_meas_psd"),
    ("nc 1/T", 0.1, False, "scf_nc_theory_1", "scf_nc_fsm_1", "f_meas_nc"),
    ("nc 2/T", 0.2, False, "scf_nc_theory_2", "scf_nc_fsm_2", "f_meas_nc"),
    ("nc 3/T", 0.3, False, "scf_nc_theory_3", "scf_nc_fsm_3", "f_meas_nc"),
    ("c 2f_c − 1/T", 0.0, True, "scf_c_theory_n1", "scf_c_fsm_n1", "f_meas_c"),
    ("c 2f_c", 0.1, True, "scf_c_theory_0", "scf_c_fsm_0", "f_meas_c"),
    ("c 2f_c + 1/T", 0.2, True, "scf_c_theory_p1", "scf_c_fsm_p1", "f_meas_c"),
]


def _db(v):
    return 10 * np.log10(np.maximum(np.abs(v), 1e-30))


def _smooth(v, W):
    "Circular moving average of width W bins, centred: his frequency-smoothing window."
    n = len(v)
    c = np.concatenate([[0.0], np.cumsum(np.concatenate([v[-(W // 2):], v, v[: W - W // 2]]))])
    return (c[W: W + n] - c[:n]) / W


def _ours(x, f, alpha, conj, alias):
    if not conj and alpha == 0:
        return theory.psd(x, f, alias=alias).numpy()
    ft = theory.features(x, f, conj, (alpha - 1e-9, alpha + 1e-9), alias=alias, coherence=False, min_strength=0)
    return np.abs(ft[0].S.numpy()) if ft else np.zeros(len(f))


def _fit(theory_db, est_db):
    "Level offset (median signed difference) and the shape error left after removing it (median, p95)."
    d = theory_db - est_db
    off = float(np.median(d))
    return off, float(np.median(np.abs(d - off))), float(np.percentile(np.abs(d - off), 95))


@functools.cache
def verification(margin: float = 0.05):
    """Per feature, (offset, shape median, shape p95) in dB of each smoothed theory against his FSM
    estimate, inside the fundamental domain |f| + |α|/2 ≤ ½ − margin; and the largest difference
    between his theory and our continuous-time formula on cells within 20 dB of the peak."""
    from scipy.io import loadmat
    m = loadmat(archive("verification") / "theory_and_meas_functions_3.mat")
    x = cyclo.build(SIGNAL)
    ft = m["f_theory_nc"].ravel()
    rows = []
    for name, a, conj, tkey, ekey, fkey in FEATURES:
        fm = m[fkey].ravel()
        est = m[ekey].ravel()
        W = int(round(WIDTH * len(fm)))
        dom = np.isfinite(est) & (np.abs(fm) + abs(a) / 2 <= 0.5 - margin)
        f = torch.tensor(fm, dtype=torch.float64)
        his = 10 ** (m[tkey].ravel() / 10)
        fits = {label: _fit(_db(_smooth(th, W))[dom], est[dom])
                for label, th in (("his theory", np.interp(fm, ft, his)), ("ours, continuous", _ours(x, f, a, conj, 0)),
                                  ("ours, sampled", _ours(x, f, a, conj, 1)))}
        cont = _ours(x, torch.tensor(ft, dtype=torch.float64), a, conj, 0)
        strong = his > 1e-2 * his.max()
        fits["his theory vs continuous, max dB"] = float(np.abs(_db(cont) - _db(his))[strong].max())
        rows.append((name, fits))
    return rows


@functools.cache
def our_fsm(seeds: int = 4):
    """Our FSM with his settings (N = 65536, rect data window, rect smoothing 0.02) on our rendering
    of his signal, against our smoothed sampled theory: (mean offset, offset spread, shape) in dB."""
    N, W = 65536, int(round(WIDTH * 65536))
    out = {}
    for seed in range(seeds):
        x = cyclo.build({**SIGNAL, "seed": seed})
        s = x.render(N)
        for name, a, conj, *_ in FEATURES[1:]:
            f, S, _ = cyclo.scf_fsm(s, a, df=WIDTH, conj=conj, window="rect", points=N)
            th = _smooth(_ours(x, f.double(), a, conj, 1), W)
            dom = (np.abs(f.numpy()) + a / 2 <= 0.45) & (th > 1e-3 * th.max())
            d = (_db(th) - _db(S.abs().double().numpy()))[dom]
            out.setdefault(name, []).append((np.median(d), np.median(np.abs(d - np.median(d)))))
    return {k: (float(np.mean([o for o, _ in v])), float(np.std([o for o, _ in v])), float(np.mean([s for _, s in v])))
            for k, v in out.items()}


def his_fsm(x, alpha: float, conj: bool = False, width: float = WIDTH):
    """His FSM as his post on it describes it (CSP Blog, "CSP Estimators: The Frequency-Smoothing
    Method", 2015): the record zero-padded "by a factor of two" and transformed; X(f + α/2) and
    X(f − α/2) (conjugate: X(α/2 − f)) taken by whole bins of 1/(2N), "only by multiples of the
    discrete frequency", their separation α·2N rounded down; the cyclic periodogram over N; a
    unit-area rectangle of width `width`. Returns (f, Ŝ) on f = −½ … ½ − 1/(2N)."""
    x = np.asarray(x, dtype=complex)
    N = len(x)
    M = 2 * N
    X = np.fft.fft(x, M)
    k = np.arange(M)
    tot = int(np.floor(alpha * M))
    a1, a2 = tot // 2, tot - tot // 2
    I = np.fft.fftshift(X[(k + a1) % M] * (X[(a2 - k) % M] if conj else np.conj(X[(k - a2) % M])) / N)
    W = int(round(width * M))
    return (k - M // 2) / M, _smooth(I.real, W) + 1j * _smooth(I.imag, W)


@functools.cache
def fsm_mechanism(seeds: int = 3):
    """{feature: (his published loss, his FSM as described run on our rendering, the same with exact
    shifts)}: dB against our smoothed sampled theory, by `verification`'s metric, the first two as
    losses from each one's own baseline (his published PSD offset; the exact-shift estimate on our
    rendering of his signal). His FSM
    evaluates each feature at the whole-bin separation (a₁ + a₂)/(2N), up to one bin short of α,
    attenuating it by sinc(N·miss); at N = 2^16 and α = 0.1k that miss is 0.1k bins of 1/N, which
    looks like a level growing as α²."""
    pub = {name: fits["ours, sampled"][0] for name, fits in verification()}
    N = 65536
    f = torch.tensor((np.arange(2 * N) - N) / (2 * N), dtype=torch.float64)
    W = int(round(WIDTH * 2 * N))
    x0 = cyclo.build(SIGNAL)
    out = {}
    for name, a, conj, *_ in FEATURES[1:]:
        th = _db(_smooth(_ours(x0, f, a, conj, 1), W))
        dom = np.abs(f.numpy()) + abs(a) / 2 <= 0.45
        sims = {"his": [], "exact": []}
        for seed in range(seeds):
            s = cyclo.build({**SIGNAL, "seed": seed}).render(N).numpy().astype(complex)
            _, his = his_fsm(s, a, conj)
            sims["his"].append(_fit(th[dom], _db(np.abs(his))[dom])[0])
            g, S, _ = cyclo.scf_fsm(torch.tensor(s, dtype=torch.complex64), a, df=WIDTH, conj=conj, window="rect",
                                    points=2 * N)
            ex = np.interp(f.numpy(), g.numpy(), np.abs(S.numpy()), period=1.0)
            sims["exact"].append(_fit(th[dom], _db(ex)[dom])[0])
        ex = float(np.mean(sims["exact"]))
        out[name] = (pub[name] - pub["PSD"], float(np.mean(sims["his"])) - ex, ex)
    return out


# --- the gallery: what is stated, translated into this toolbox's conventions ------------------
DIGITAL = ["16qam", "16qamrect", "2fsk", "4fsk", "8psk", "8pskrect", "bpsk", "bpsk_man", "bpsk_man_bl", "bpskrect",
           "cpm", "dqpsk", "dqpskrect", "gmsk", "msk", "ook", "ookrect", "qpsk", "qpsk_man", "qpsk_man_bl", "qpskrect"]
RATE = {**{s: (0.1, "stated: 1/T₀ = 0.1") for s in DIGITAL},
        "sqpsk": (0.2, "bit rate 2/T₀: the half-symbol offset cancels odd harmonics of 1/T₀ (rate from conjugate features)"),
        "sqpskrect": (0.2, "bit rate 2/T₀: the half-symbol offset cancels odd harmonics of 1/T₀"),
        **{s: (1 / 124, "code period: 31 chips × 4 samples; the chip rate ¼ is its 31st harmonic")
           for s in ("dsssbpsk", "dsssqpsk", "dssssqpsk")},
        "chirp": (1 / 4096, "stated pulse repetition interval 4096"),
        "phasecoded": (1 / 4096, "stated pulse repetition interval 4096"),
        "ofdm": (1 / 1152, "T_u + T_cp = 1024 + 128, measured on the lag product at τ = 1024"),
        **{s: (None, "no symbol clock") for s in ("noise", "tone", "amdsbsc", "amdsblc", "ssb")}}
UNSTATED_RATE = {"gfsk": "observed 1/T = 0.2 (features at 0.2 and 2f_c ± 0.2); stated 0.1",
                 "fm": "the message is not stated"}
STEMS = sorted({*RATE, *UNSTATED_RATE})                         # the 36 textbook signals
NO_CARRIER = {"noise": "stationary", "ofdm": "a sum of many subcarriers has no xⁿ lines",
              "ssb": "no conjugate cyclostationarity", "cpm": "no xⁿ lines for this h",
              "fm": "analog FM: no xⁿ lines"}
CARRIER_UNDEFINED = {"chirp": "the carrier of a chirp train is not defined"}


@functools.cache
def gallery():
    "{stem: (rate, carrier, order)} from blind analysis of each textbook signal."
    root = archive("gallery")
    out = {}
    for p in sorted(root.glob("scene_*.tim")):
        x = cyclo.read_tim(p)
        rates = blind.rate_candidates(x)
        car = blind.estimate_carrier(x)
        out[p.stem[6:]] = (rates[0] if rates else None, *(car if car else (None, None)))
    return out


# --- captured signals: the standards' published rates are the ground truth --------------------
STANDARD = {
    "gsm": ("GMSK symbol rate 13 MHz/48", 13e6 / 48),
    "cdma": ("IS-95 chip rate", 1.2288e6),
    "cdma_evdo": ("EV-DO chip rate", 1.2288e6),
    "wcdma": ("UMTS chip rate", 3.84e6),
    "atsc_dtv": ("8-VSB symbol rate 4.5 MHz·684/286", 4.5e6 * 684 / 286),
    "lte_5MHz": ("OFDM slot rate (7 symbols per 0.5 ms)", 2e3),
    "lte_10MHz": ("OFDM slot rate (7 symbols per 0.5 ms)", 2e3),
}


@functools.cache
def captures(n: int = 1 << 18):
    "{name: dict(fs, rates, conj, lags=[(τ, Hz)], standard)} from the first n samples of each capture."
    root = archive("gallery")
    out = {}
    for p in sorted(root.glob("*_fs_*MHz.tim")):
        name, fs = re.match(r"(.*)_fs_([\d.]+)MHz", p.stem).groups()
        fs = float(fs) * 1e6
        x = cyclo.read_tim(p)[:n]
        dets, *_ = cyclo.search(x[: 1 << 16], 64, conj=True)
        lags = [(tau, line.freq * fs) for tau, line in cyclo.detect.lag_search(x)]
        out[name] = dict(fs=fs, rates=[r * fs for r in blind.rate_candidates(x)],
                         conj=sorted(d.alpha * fs for d in dets), lags=lags, standard=STANDARD[name])
    return out


def nearest_ppm(values, target):
    "The value nearest `target` and its distance from it in parts per million."
    if not values:
        return None, math.inf
    v = min(values, key=lambda r: abs(r - target))
    return v, 1e6 * abs(v - target) / target


def main():
    torch.set_num_threads(4)
    print("## Verification guide: smoothed theory vs Spooner's FSM (dB, inside the domain, margin 0.05)\n")
    print("| feature | his theory: offset, shape, p95 | ours continuous | ours sampled | his theory − continuous, max |")
    print("|---|---|---|---|---|")
    for name, fits in verification():
        cell = lambda k: "{:+.2f}, {:.2f}, {:.2f}".format(*fits[k])
        print(f"| {name} | {cell('his theory')} | {cell('ours, continuous')} | {cell('ours, sampled')} "
              f"| {fits['his theory vs continuous, max dB']:.3f} |")
    print("\n## Our FSM with his settings, against our sampled theory (dB)\n")
    print("| feature | offset (mean ± sd over seeds) | shape |")
    print("|---|---|---|")
    for name, (off, sd, shape) in our_fsm().items():
        print(f"| {name} | {off:+.3f} ± {sd:.3f} | {shape:.3f} |")
    print("\n## Why his FSM's level grows with α: his estimator as his post describes it, on our rendering (dB)\n")
    print("Whole-bin shifts of a 2×-padded transform, the separation α·2N rounded down; losses from each one's α = 0.\n")
    print("| feature | his published loss | his FSM, simulated | the same with exact shifts |")
    print("|---|---|---|---|")
    for name, (his, sim, exact) in fsm_mechanism().items():
        print(f"| {name} | {his:+.3f} | {sim:+.3f} | {exact:+.3f} |")
    print("\n## Gallery, textbook signals: blind estimates vs what is stated (f_c = 0.05)\n")
    print("| signal | rate | expected | carrier (order) | note |")
    print("|---|---|---|---|---|")
    for s, (r, f0, n) in gallery().items():
        exp, why = RATE.get(s, (None, UNSTATED_RATE.get(s, "")))
        rs = f"{r:.6f}" if r else "—"
        es = f"{exp:.6f}" if exp else "—"
        cs = f"{f0:+.6f} (x^{n})" if f0 is not None else "—"
        note = CARRIER_UNDEFINED.get(s) or (NO_CARRIER.get(s) if f0 is None else None) or why
        print(f"| {s} | {rs} | {es} | {cs} | {note} |")
    print("\n## Gallery, captured signals: blind rates vs the standards\n")
    print("| capture | fs | standard | nearest blind rate | ppm | conjugate cycle frequencies |")
    print("|---|---|---|---|---|---|")
    for name, c in captures().items():
        lab, rate = c["standard"]
        v, ppm = nearest_ppm(c["rates"], rate)
        vs = f"{v / 1e3:.3f} kHz" if v else "—"
        print(f"| {name} | {c['fs'] / 1e6:.4g} MHz | {lab}: {rate / 1e3:.3f} kHz | {vs} | {ppm:.0f} | "
              f"{', '.join(f'{a / 1e3:+.1f}k' for a in c['conj']) or '—'} |")


if __name__ == "__main__":
    main()
