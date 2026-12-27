#!/usr/bin/env python3
"""Generate publication figures and verified numerical tables for the CycloViz paper.

Runs directly against `cyclo_learn` (PyTorch) and `cyclo_viz` (Rust + PyTorch), writing
high-DPI PNG + vector SVG figures to `paper/figures/` and machine-readable metrics to
`paper/results.json`. Every number cited in `paper/cycloviz_paper.md` traces directly to
this script.

Usage:
    python paper/generate_figures.py
"""
from __future__ import annotations

import json
import math
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cyclo_mpl_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import cyclo_learn as cl
from cyclo_learn import scf, theory
from cyclo_viz import backend

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"

# Paper + Obsidian visual palette matching cycloviz.com
BG = "#ffffff"
PANEL_BG = "#faf9f6"
INK = "#16181d"
MUTED = "#5d6370"
GRID = "#e5e3dc"
VIOLET = "#5b3fd6"
AMBER = "#c97a16"
TEAL = "#137a7f"
CORAL = "#c44536"
SLATE = "#3c4659"


def _style():
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL_BG,
        "axes.edgecolor": "#d4d1c8",
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "grid.color": GRID,
        "grid.linewidth": 0.65,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#dcd9d0",
        "savefig.dpi": 300,
    })


def _save(fig: plt.Figure, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def _with_backend(mode: str, fn):
    prev = os.environ.get("CYCLO_BACKEND")
    os.environ["CYCLO_BACKEND"] = mode
    try:
        return fn()
    finally:
        if prev is None:
            os.environ.pop("CYCLO_BACKEND", None)
        else:
            os.environ["CYCLO_BACKEND"] = prev


def _time_ms(fn, warmup: int = 1, repeats: int = 5) -> float:
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    return round(best, 2)


# ---------------------------------------------------------------------------
# Figure 1: Continuous-time vs exact discrete-time theory on sampled rect BPSK
# ---------------------------------------------------------------------------
def figure_1_aliasing() -> dict:
    T = 10.0
    rate = 1.0 / T
    f0 = 0.05
    N = 65536
    proc = cl.build({
        "seed": 1,
        "noise_db": -10,
        "sources": [{"type": "linear", "constellation": "bpsk", "rate": rate, "carrier": f0, "pulse": "rect"}],
    })
    x = proc.render(N, 0, "cpu")
    # Extract exact atom scaling to form the unaliased (m = 0 only) continuous-time baseline
    atom = proc.atoms[0]
    amp_sq = abs(atom.g) ** 2

    def ct_single_term(f_arr: np.ndarray, alpha: float) -> np.ndarray:
        """Single-alias (m=0) continuous-time Gardner formula (1/T)|g|² P(f+α/2-f0) P*(f-α/2-f0)."""
        f_t = torch.from_numpy(f_arr).to(torch.float64)
        p1 = atom.ft(f_t + 0.5 * alpha - f0)
        p2 = atom.ft(f_t - 0.5 * alpha - f0)
        return ((amp_sq / T) * p1 * p2.conj()).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=False)
    stats = {}
    for ax, (harm, alpha, title) in zip(axes, [
        (1, 1.0 * rate, r"(a) Fundamental $\alpha = 1/T = 0.10$"),
        (3, 3.0 * rate, r"(b) Third harmonic $\alpha = 3/T = 0.30$"),
    ]):
        f_t, s_est, _, e_est = cl.scf_slice(x, alpha, nchan=256, conj=False, n0=0, err=True)
        feats = theory.features(proc, f_t, conj=False, alpha_range=(alpha - 1e-7, alpha + 1e-7), fundamental=False)
        s_dt = feats[0].S.abs().numpy()
        s_ct = np.abs(ct_single_term(f_t.numpy(), alpha))
        s_hat = s_est.abs().numpy()
        se = e_est.numpy()
        f = f_t.numpy()

        # Peak and mid-band aliasing discrepancy (S^α(f) is a power density → 10 log10 dB)
        band = np.abs(f - f0) <= 0.35
        pk_dt = int(np.argmax(s_dt))
        gap_edge_idx = int(np.argmax(np.abs(s_dt - s_ct) * band))
        dt_db_err = 10.0 * np.log10((s_hat[pk_dt] + 1e-12) / (s_dt[pk_dt] + 1e-12))
        ct_db_err_pk = 10.0 * np.log10((s_ct[pk_dt] + 1e-12) / (s_dt[pk_dt] + 1e-12))
        ct_db_err_max = 10.0 * np.log10((s_ct[gap_edge_idx] + 1e-12) / (s_dt[gap_edge_idx] + 1e-12))
        # Median in-band shape error (matching docs/errata.md SP-1 convention: band ≥ 50% of peak)
        in_band = s_dt >= 0.5 * s_dt.max()
        diff_dt_band = 10.0 * np.log10((s_hat[in_band] + 1e-12) / (s_dt[in_band] + 1e-12))
        diff_ct_band = 10.0 * np.log10((s_hat[in_band] + 1e-12) / (s_ct[in_band] + 1e-12))
        shape_dt_db = float(np.median(np.abs(diff_dt_band - np.median(diff_dt_band))))
        shape_ct_db = float(np.median(np.abs(diff_ct_band - np.median(diff_ct_band))))
        # Empirical fraction of bins where exact discrete-time theory lies inside ±2σ band
        cover_dt = float(np.mean(np.abs(s_est.numpy() - feats[0].S.numpy()) <= 2.0 * se))

        stats[f"h{harm}"] = {
            "alpha": alpha,
            "peak_f": round(float(f[pk_dt]), 4),
            "est_vs_dt_peak_db": round(float(dt_db_err), 3),
            "ct_vs_dt_peak_db": round(float(ct_db_err_pk), 3),
            "ct_vs_dt_max_gap_db": round(float(ct_db_err_max), 3),
            "shape_err_vs_dt_db": round(shape_dt_db, 3),
            "shape_err_vs_ct_db": round(shape_ct_db, 3),
            "dt_inside_2sigma_frac": round(cover_dt, 3),
        }

        s_hat_db = 10.0 * np.log10(np.maximum(s_hat, 1e-6))
        s_dt_db = 10.0 * np.log10(np.maximum(s_dt, 1e-6))
        s_ct_db = 10.0 * np.log10(np.maximum(s_ct, 1e-6))
        lo_db = 10.0 * np.log10(np.maximum(s_hat - 2.0 * se, 1e-6))
        hi_db = 10.0 * np.log10(np.maximum(s_hat + 2.0 * se, 1e-6))

        ax.fill_between(f, lo_db, hi_db, color=TEAL, alpha=0.18, label=r"TSM estimate $\pm 2\sigma$")
        ax.plot(f, s_hat_db, color=TEAL, lw=1.3, label=r"TSM slice $|\hat{S}^{\alpha}(f)|$")
        ax.plot(f, s_dt_db, color=VIOLET, lw=1.8, ls="-", label="Exact discrete-time theory")
        ax.plot(f, s_ct_db, color=CORAL, lw=1.4, ls="--", label=r"Continuous-time ($m=0$ only)")
        ax.set_title(title, pad=8)
        ax.set_xlabel("Spectral frequency $f$ (cycles/sample)")
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(-26.0, 8.0 if harm == 1 else 1.5)
        ax.grid(True)
        if harm == 1:
            ax.set_ylabel(r"$10\log_{10}|S_x^{\alpha}(f)|$ (dB)")
            ax.legend(loc="lower center", frameon=True, ncol=2, fontsize=8.0)
        else:
            ax.annotate(
                f"Peak gap: {ct_db_err_pk:+.2f} dB\n(sidelobes off 3–5 dB)",
                xy=(f[pk_dt], s_ct_db[pk_dt]),
                xytext=(-0.47, -2.2),
                fontsize=8.1,
                color=CORAL,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#e6d6d3", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9),
            )

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig1_discrete_vs_continuous")
    return stats


# ---------------------------------------------------------------------------
# Figure 2: Estimator calibration (on-grid / off-grid) and coherence vs SNR
# ---------------------------------------------------------------------------
def figure_2_calibration() -> dict:
    N = 65536
    nchan_cal = 64
    estimators = ["TSM", "FSM", "FAM", "Fast-SC", "SSCA", "CMS"]
    err_table: dict[str, dict[str, float]] = {}

    # Broadband rect BPSK at matched resolution Δf = 1/64 (4-seed median), compared against each
    # estimator's exact discrete-time finite-resolution expectation (`theory.expected`);
    # CMS is evaluated inside its valid low-α regime (bearing fault at Nw = 16, α ≤ Δf/2).
    for key, rate, rate_cms in [
        ("on_grid", 0.125, 1.0 / 128.0),
        ("off_grid", 0.0731, 0.008),
    ]:
        f_ref = (torch.arange(nchan_cal, dtype=torch.float64) - nchan_cal // 2) / nchan_cal
        proc_ref = cl.build({
            "seed": 1,
            "noise_db": -12,
            "sources": [{"type": "linear", "constellation": "bpsk", "rate": rate, "carrier": 0.0, "pulse": "rect"}],
        })
        s_exp_strip = theory.expected(proc_ref, rate, False, f_ref, nchan_cal, delta=0.0, kernel="strip").abs()
        band = s_exp_strip >= 0.5 * s_exp_strip.max()

        proc_cms = cl.build({
            "seed": 1,
            "noise_db": -12,
            "sources": [{"type": "impacts", "rate": rate_cms, "resonance": 0.22, "jitter_pct": 1.0}],
        })
        f_cms = (torch.arange(16, dtype=torch.float64) - 8) / 16.0
        s_exp_cms = theory.expected(proc_cms, rate_cms, False, f_cms, 16, delta=0.0, kernel="strip").abs()
        band_cms = s_exp_cms >= 0.5 * s_exp_cms.max()

        acc: dict[str, list[float]] = {e: [] for e in estimators}
        for sd in range(1, 5):
            proc = cl.build({
                "seed": sd,
                "noise_db": -12,
                "sources": [{"type": "linear", "constellation": "bpsk", "rate": rate, "carrier": 0.0, "pulse": "rect"}],
            })
            x = proc.render(N, 0, "cpu")

            def med_db(est_vec: torch.Tensor, ref_vec: torch.Tensor, mask: torch.Tensor) -> float:
                d = 10.0 * (torch.log10(est_vec[mask].clamp(min=1e-12)) - torch.log10(ref_vec[mask].clamp(min=1e-12)))
                return float(d.median())

            # TSM
            _, s_tsm, _ = cl.scf_slice(x, rate, nchan_cal, conj=False)
            acc["TSM"].append(med_db(s_tsm.abs().double(), s_exp_strip, band))
            # FSM
            f_fsm, s_fsm, _ = cl.scf_fsm(x, rate, df=1.0 / nchan_cal, conj=False, points=nchan_cal)
            s_exp_fsm = theory.expected(proc_ref, rate, False, f_fsm.double(), nchan_cal, delta=0.0, kernel="strip").abs()
            acc["FSM"].append(med_db(s_fsm.abs().double(), s_exp_fsm, s_exp_fsm >= 0.5 * s_exp_fsm.max()))
            # FAM
            img_fam = scf.fam_image(x, nchan_cal, conj=False, rows=256, cols=nchan_cal, alpha_range=(0.0, 0.25), pad=2)
            ri = int(np.argmin(np.abs(img_fam["alpha"].numpy() - rate)))
            s_fam_row = img_fam["S"][max(0, ri - 1):min(256, ri + 2)].amax(0).double()
            acc["FAM"].append(med_db(s_fam_row, s_exp_strip, band))
            # Fast-SC
            img_fsc = scf.fast_sc_image(x, nchan_cal, conj=False, rows=256, cols=nchan_cal, alpha_range=(0.0, 0.25), pad=2)
            ri_f = int(np.argmin(np.abs(img_fsc["alpha"].numpy() - rate)))
            s_fsc_row = img_fsc["S"][max(0, ri_f - 1):min(256, ri_f + 2)].amax(0).double()
            acc["Fast-SC"].append(med_db(s_fsc_row, s_exp_strip, band))
            # SSCA (evaluate each channel k at its closest α bin to `rate`)
            p_s = cl.ssca(x, nchan_cal, conj=False, pad=2)
            idx_r = (p_s.alpha - rate).abs().argmin(0)
            s_ssca_row = p_s.S[idx_r, torch.arange(nchan_cal)].abs().double()
            f_ssca_row = p_s.f[idx_r, torch.arange(nchan_cal)].double()
            s_exp_s = theory.expected(proc_ref, rate, False, f_ssca_row, nchan_cal, delta=0.0, kernel="ssca").abs()
            acc["SSCA"].append(med_db(s_ssca_row, s_exp_s, s_exp_s >= 0.5 * s_exp_s.max()))
            # CMS (bearing fault at Nw = 16, equalised)
            xb = cl.build({
                "seed": sd,
                "noise_db": -12,
                "sources": [{"type": "impacts", "rate": rate_cms, "resonance": 0.22, "jitter_pct": 1.0}],
            }).render(N, 0, "cpu")
            p_cms = cl.cms(xb, 16, equalise=True)
            ci = int(np.argmin(np.abs(p_cms.alpha.numpy() - rate_cms)))
            s_cms_row = p_cms.S[max(0, ci - 1):min(len(p_cms.alpha), ci + 2)].abs().amax(0).double()
            acc["CMS"].append(med_db(s_cms_row, s_exp_cms, band_cms))

        err_table[key] = {e: round(float(np.mean(acc[e])), 3) for e in estimators}

    # Right panel: Coherence vs SNR comparing empirical TSM against finite-channel + finite-K theory
    snrs = [-16, -12, -8, -4, 0, 4, 8, 12]
    c_emp, c_th_inf, c_th_k = [], [], []
    n_coh = 32768
    nchan_c = 128
    hop_c = nchan_c // 4  # default hop for scf_slice
    m_frames = (n_coh - nchan_c) // hop_c + 1
    k_eff = 1.0 / scf.welch_variance("hann", nchan_c, hop_c, m_frames)
    for snr_db in snrs:
        vals = []
        proc_s = cl.build({
            "seed": 1,
            "noise_db": -snr_db,
            "sources": [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05, "rolloff": 0.35}],
        })
        f_c = (torch.arange(nchan_c, dtype=torch.float64) - nchan_c // 2) / nchan_c
        ft = theory.features(proc_s, f_c, conj=False, alpha_range=(0.1 - 1e-6, 0.1 + 1e-6), fundamental=False)[0]
        pk = int(ft.S.abs().argmax())
        c_true = float(ft.C[pk].abs())
        c_kern = float(theory.expected_coherence(proc_s, 0.1, False, f_c[pk:pk + 1], nchan_c, delta=0.0, kernel="strip").abs().item())
        c_th_inf.append(c_true)
        # Finite-K Rice/Goodman magnitude floor combining channel-width expectation and K independent averages
        c_th_k.append(float(math.sqrt(c_kern ** 2 + (math.pi / 4.0) * ((1.0 - c_kern ** 2) ** 2) / k_eff)))
        for sd in range(1, 9):
            p_sd = cl.build({
                "seed": sd,
                "noise_db": -snr_db,
                "sources": [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05, "rolloff": 0.35}],
            })
            xs = p_sd.render(n_coh, 0, "cpu")
            _, _, cs = cl.scf_slice(xs, 0.1, nchan_c, conj=False)
            vals.append(float(cs[pk].abs()))
        c_emp.append(float(np.mean(vals)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))
    x_pos = np.arange(len(estimators))
    w = 0.34
    on_vals = [err_table["on_grid"][e] for e in estimators]
    off_vals = [err_table["off_grid"][e] for e in estimators]
    ax1.axhline(0.0, color=INK, lw=0.9)
    ax1.axhspan(-0.25, 0.25, color=TEAL, alpha=0.09, label=r"$\pm 0.25$ dB target band")
    ax1.bar(x_pos - w / 2, on_vals, width=w, color=VIOLET, label="On-grid")
    ax1.bar(x_pos + w / 2, off_vals, width=w, color=AMBER, label="Off-grid")
    ax1.set_xticks(x_pos, estimators)
    ax1.set_ylabel("Band-median error vs matched theory (dB)")
    ax1.set_title("(a) Level calibration across all six estimators", pad=8)
    ax1.set_ylim(-0.75, 0.75)
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower left")

    ax2.plot(snrs, c_th_inf, color=SLATE, lw=1.4, ls="--", label=r"Pointwise asymptotic $|C^{\alpha}(f)|$")
    ax2.plot(snrs, c_th_k, color=VIOLET, lw=1.9, label=rf"Finite-$\Delta f$ & $K$ theory ($K \approx {k_eff:.0f}$)")
    ax2.scatter(snrs, c_emp, color=AMBER, edgecolor=INK, linewidth=0.7, s=42, zorder=5,
                label="Measured TSM mean (8 seeds)")
    ax2.set_xlabel("Signal-to-noise ratio (dB)")
    ax2.set_ylabel("Spectral coherence $|\\hat{C}^{1/T}(f)|$")
    ax2.set_title("(b) Finite-resolution coherence vs SNR", pad=8)
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True)
    ax2.legend(loc="lower right")

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig2_estimator_calibration")
    return {
        "calibration_db": err_table,
        "coherence_snr": {
            "snrs_db": snrs,
            "empirical": [round(v, 4) for v in c_emp],
            "theory_asymptotic": [round(v, 4) for v in c_th_inf],
            "theory_finite_k": [round(v, 4) for v in c_th_k],
            "k_eff": round(k_eff, 1),
        },
    }


# ---------------------------------------------------------------------------
# Figure 3: Detection ROC (FAR + PD vs SNR) & Bearing Jitter vs Cumulative Slip
# ---------------------------------------------------------------------------
def _simulate_bearing_cumulative_slip(
    n: int,
    rate: float = 0.008,
    resonance: float = 0.22,
    damp: float = 0.03,
    slip_frac: float = 0.01,
    noise_db: float = -10.0,
    seed: int = 9,
) -> torch.Tensor:
    """Cumulative random-walk bearing slip: t_k = t_{k-1} + T + ε_k, ε_k ~ N(0, (slip_frac·T)²)."""
    rng = np.random.default_rng(seed)
    T = 1.0 / rate
    sigma = slip_frac * T
    # Generate arrival times spanning [-200, n + 200]
    n_imp = int(n / T) + 60
    dt_steps = T + rng.normal(0.0, sigma, size=n_imp)
    dt_steps = np.maximum(dt_steps, 0.2 * T)
    times = np.cumsum(dt_steps) - 20.0 * T
    times = times[(times > -150.0) & (times < n + 150.0)]

    hi = math.ceil(-math.log(1e-4) / damp)
    # Match unit mean power of cyclo_learn.signals.Impacts
    t_grid = np.arange(0, hi + 1, dtype=np.float64)
    h_unit = np.exp(-damp * t_grid) * np.sin(2.0 * math.pi * resonance * t_grid)
    e_pulse = float(np.sum(h_unit ** 2))
    amp_norm = math.sqrt(T / max(e_pulse, 1e-12))

    out = np.zeros(n, dtype=np.float64)
    amps = rng.choice([0.8, 1.2], size=len(times)) / math.sqrt(1.04)
    for tk, ak in zip(times, amps):
        i0 = max(0, int(math.ceil(tk)))
        i1 = min(n, int(math.floor(tk + hi)) + 1)
        if i0 >= i1:
            continue
        dt = np.arange(i0, i1, dtype=np.float64) - tk
        out[i0:i1] += ak * amp_norm * np.exp(-damp * dt) * np.sin(2.0 * math.pi * resonance * dt)

    n_pow = 10.0 ** (noise_db / 10.0)
    n_sd = math.sqrt(0.5 * n_pow)
    re = out + rng.normal(0.0, n_sd, size=n)
    im = rng.normal(0.0, n_sd, size=n)
    return torch.complex(torch.from_numpy(re.astype(np.float32)), torch.from_numpy(im.astype(np.float32)))


def figure_3_detection_and_bearing() -> dict:
    # (a) Blind detection PD vs SNR (BPSK N=32768 and DSSS N=65536) + FAR check on Gaussian noise
    far_trials = 60
    far_pfas = [1e-1, 1e-2, 1e-3]
    far_emp = {}
    for pfa in far_pfas:
        fa = 0
        for sd in range(1, far_trials + 1):
            p = cl.build({
                "seed": 500 + sd,
                "noise_db": 0,
                "sources": [{"type": "noise_band", "center": 0.0, "bandwidth": 0.35}],
            })
            xn = p.render(16384, 0, "cpu")
            dets, *_ = _with_backend("rust" if backend.has_native() else "torch",
                                     lambda: backend.search(xn, 64, conj=False, pfa=pfa))
            if dets:
                fa += 1
        far_emp[str(pfa)] = round(fa / far_trials, 4)

    snr_grid = [-16, -15, -14, -13, -12, -11, -10, -8]
    pd_bpsk, pd_dsss = [], []
    trials_pd = 12
    for snr in snr_grid:
        hits_b = 0
        for sd in range(1, trials_pd + 1):
            pb = cl.build({
                "seed": 100 + sd,
                "noise_db": -snr,
                "sources": [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05, "rolloff": 0.35}],
            })
            xb = pb.render(32768, 0, "cpu")
            dets, *_ = _with_backend("rust" if backend.has_native() else "torch",
                                     lambda: backend.search(xb, 64, conj=False, pfa=1e-3))
            if any(abs(d.alpha - 0.1) < 5e-4 for d in dets):
                hits_b += 1
        pd_bpsk.append(hits_b / trials_pd)

        hits_d = 0
        for sd in range(1, trials_pd + 1):
            pd_proc = cl.build({
                "seed": 200 + sd,
                "noise_db": 0,
                "sources": [{"type": "dsss", "chip_rate": 0.25, "code_length": 31, "power_db": snr}],
            })
            xd = pd_proc.render(65536, 0, "cpu")
            dets, *_ = _with_backend("rust" if backend.has_native() else "torch",
                                     lambda: backend.search(xd, 64, conj=False, pfa=1e-3))
            if any(abs(d.alpha - 0.25) < 5e-4 or abs(d.alpha - 0.25 / 31) < 5e-4 for d in dets):
                hits_d += 1
        pd_dsss.append(hits_d / trials_pd)

    # (b) Bearing fault: i.i.d. non-cumulative jitter (CS2) vs cumulative random-walk slip (pseudo-CS2)
    ns_bearing = [8192, 16384, 32768, 65536, 131072, 262144]
    impacts_count = [round(n * 0.008) for n in ns_bearing]
    coh_iid, coh_slip = [], []
    # Exact theory for i.i.d. jitter at resonance f = 0.22, α = 0.008
    p_bear = cl.build({
        "seed": 9,
        "noise_db": -10,
        "sources": [{"type": "impacts", "rate": 0.008, "resonance": 0.22, "jitter_pct": 1.0}],
    })
    f_b = (torch.arange(256, dtype=torch.float64) - 128) / 256.0
    ft_b = theory.features(p_bear, f_b, conj=False, alpha_range=(0.008 - 1e-6, 0.008 + 1e-6), fundamental=False)[0]
    pk_b = int(ft_b.S.abs().argmax())
    c_bear_th = float(ft_b.C[pk_b].abs())

    for n_val in ns_bearing:
        vals_i, vals_s = [], []
        for sd in range(1, 7):
            p_i = cl.build({
                "seed": sd,
                "noise_db": -10,
                "sources": [{"type": "impacts", "rate": 0.008, "resonance": 0.22, "jitter_pct": 1.0}],
            })
            xi = p_i.render(n_val, 0, "cpu")
            _, _, ci = cl.scf_slice(xi, 0.008, 256, conj=False)
            vals_i.append(float(ci[pk_b].abs()))

            xs = _simulate_bearing_cumulative_slip(n_val, rate=0.008, resonance=0.22, slip_frac=0.01, noise_db=-10.0, seed=sd)
            _, _, cs = cl.scf_slice(xs, 0.008, 256, conj=False)
            vals_s.append(float(cs[pk_b].abs()))
        coh_iid.append(float(np.mean(vals_i)))
        coh_slip.append(float(np.mean(vals_s)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))
    ax1.plot(snr_grid, pd_bpsk, marker="o", color=VIOLET, lw=1.8, label="BPSK ($N=32\\text{k}$, $p_{\\text{fa}}=10^{-3}$)")
    ax1.plot(snr_grid, pd_dsss, marker="s", color=TEAL, lw=1.8, label="DSSS ($N=64\\text{k}$, $p_{\\text{fa}}=10^{-3}$)")
    ax1.set_xlabel("Input SNR (dB)")
    ax1.set_ylabel("Empirical detection probability $P_D$")
    ax1.set_title("(a) Blind SSCA detection below 0 dB SNR", pad=8)
    ax1.set_ylim(-0.04, 1.06)
    ax1.grid(True)
    ax1.legend(loc="lower right")
    ax1.text(
        0.04, 0.92,
        f"Noise FAR ($n={far_trials}$): $p_{{fa}}=10^{{-3}} \\to {far_emp['0.001']:.3f}$",
        transform=ax1.transAxes,
        fontsize=8.2,
        color=SLATE,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffffff", edgecolor="#dcd9d0"),
    )

    ax2.axhline(c_bear_th, color=VIOLET, lw=1.4, ls="--", label=rf"Exact CS2 theory ($|C| = {c_bear_th:.3f}$)")
    ax2.plot(impacts_count, coh_iid, marker="o", color=TEAL, lw=1.9, label="Non-cumulative jitter $t_k = kT + \\varepsilon_k$ (1%)")
    ax2.plot(impacts_count, coh_slip, marker="^", color=CORAL, lw=1.9, label="Cumulative slip $t_k = t_{k-1} + T + \\varepsilon_k$ (1%)")
    ax2.set_xscale("log")
    ax2.set_xlabel("Number of bearing impacts in record ($N / T$)")
    ax2.set_ylabel(r"Fundamental coherence $|\hat{C}^{1/T}(f_{\mathrm{res}})|$")
    ax2.set_title("(b) Bearing fault: CS2 jitter vs cumulative slip", pad=8)
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, which="both", alpha=0.7)
    ax2.legend(loc="lower left")

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig3_detection_and_bearing")
    return {
        "far_empirical": far_emp,
        "far_trials": far_trials,
        "pd_snr_db": snr_grid,
        "pd_bpsk": [round(v, 3) for v in pd_bpsk],
        "pd_dsss": [round(v, 3) for v in pd_dsss],
        "bearing": {
            "n_samples": ns_bearing,
            "impacts": impacts_count,
            "theory_cs2": round(c_bear_th, 4),
            "iid_jitter": [round(v, 4) for v in coh_iid],
            "cumulative_slip": [round(v, 4) for v in coh_slip],
        },
    }


# ---------------------------------------------------------------------------
# Figure 4: Throughput benchmark — cyclo_learn (PyTorch CPU) vs cyclo_viz (Rust)
# ---------------------------------------------------------------------------
def figure_4_benchmarks() -> dict:
    ns = [32768, 65536, 131072]
    ops = ["FAM image", "Fast-SC image", "Blind search", "TSM slice", "CAF (9×33)"]
    taus = torch.arange(-16, 17)
    alphas = [-0.2, -0.1, -0.05, -0.008, 0.0, 0.008, 0.05, 0.1, 0.2]

    rows: dict[str, dict[str, dict[str, float]]] = {}
    for N in ns:
        proc = cl.build({
            "seed": 1,
            "noise_db": -10,
            "sources": [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05, "rolloff": 0.35}],
        })
        x = proc.render(N, 0, "cpu")
        rows[str(N)] = {}

        benchmarks = {
            "FAM image": lambda: backend.plane_image("fam", x, 64, conj=False, rows=256, cols=64, alpha_range=(0.0, 0.5)),
            "Fast-SC image": lambda: backend.plane_image("fast-sc", x, 64, conj=False, rows=256, cols=64, alpha_range=(0.0, 0.5)),
            "Blind search": lambda: backend.search(x, 64, conj=False, pfa=1e-3),
            "TSM slice": lambda: backend.scf_slice(x, 0.1, 256, conj=False, err=True),
            "CAF (9×33)": lambda: backend.cyclic_autocorrelation(x, alphas, taus, conj=False),
        }
        for op_name, fn in benchmarks.items():
            t_pt = _with_backend("torch", lambda: _time_ms(fn, warmup=1, repeats=3))
            t_rs = _with_backend("rust", lambda: _time_ms(fn, warmup=1, repeats=5)) if backend.has_native() else None
            rows[str(N)][op_name] = {
                "pytorch_cpu_ms": t_pt,
                "rust_ms": t_rs,
                "speedup": round(t_pt / t_rs, 2) if t_rs else None,
            }

    # Plot N = 65536 comparison + scaling across N for FAM & Fast-SC
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))
    y = np.arange(len(ops))
    h = 0.35
    pt_64 = [rows["65536"][op]["pytorch_cpu_ms"] for op in ops]
    rs_64 = [rows["65536"][op]["rust_ms"] or 0.0 for op in ops]
    ax1.barh(y + h / 2, pt_64, height=h, color=SLATE, alpha=0.85, label="cyclo_learn (PyTorch CPU)")
    ax1.barh(y - h / 2, rs_64, height=h, color=TEAL, label="cyclo_viz (Rust + Rayon)")
    for idx, (tp, tr) in enumerate(zip(pt_64, rs_64)):
        if tr > 0:
            sp = tp / tr
            ax1.text(max(tp, tr) * 1.04, idx, f"{sp:.1f}×", va="center", fontsize=8.5, fontweight="bold", color=TEAL)
    ax1.set_yticks(y, ops)
    ax1.invert_yaxis()
    ax1.set_xlabel("Wall-clock latency at $N = 65{,}536$ (ms, lower is better)")
    ax1.set_xlim(0, max(max(pt_64), max(rs_64)) * 1.25)
    ax1.set_title("(a) Operation latency ($N = 65{,}536$, CPU)", pad=8)
    ax1.grid(True, axis="x")
    ax1.legend(loc="lower right")

    n_k = [n // 1024 for n in ns]
    for op, col, mk in [("FAM image", VIOLET, "o"), ("Fast-SC image", AMBER, "s")]:
        ax2.plot(n_k, [rows[str(n)][op]["pytorch_cpu_ms"] for n in ns],
                 color=col, marker=mk, ls="--", lw=1.4, alpha=0.8, label=f"{op} · PyTorch")
        ax2.plot(n_k, [rows[str(n)][op]["rust_ms"] for n in ns],
                 color=col, marker=mk, ls="-", lw=2.0, label=f"{op} · Rust")
    ax2.set_xticks(n_k, ["32k", "64k", "128k"])
    ax2.set_xlabel("Record length $N$ (samples)")
    ax2.set_ylabel("Wall-clock latency (ms)")
    ax2.set_title("(b) Plane estimator scaling across record length", pad=8)
    ax2.grid(True)
    ax2.legend(loc="upper left", ncol=1)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig4_rust_vs_pytorch_perf")
    return {
        "host": f"{platform.system()} {platform.machine()}",
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "rust_native": backend.has_native(),
        "timings": rows,
    }


def main():
    _style()
    print("Generating Figure 1 (discrete vs continuous-time aliasing)...")
    r1 = figure_1_aliasing()
    print("Generating Figure 2 (estimator calibration & finite-K coherence)...")
    r2 = figure_2_calibration()
    print("Generating Figure 3 (blind detection & bearing jitter vs slip)...")
    r3 = figure_3_detection_and_bearing()
    print("Generating Figure 4 (Rust vs PyTorch CPU benchmarks)...")
    r4 = figure_4_benchmarks()

    payload = {
        "figure_1_aliasing": r1,
        "figure_2_calibration": r2,
        "figure_3_detection_and_bearing": r3,
        "figure_4_benchmarks": r4,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote figures to {FIG_DIR} and metrics to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
