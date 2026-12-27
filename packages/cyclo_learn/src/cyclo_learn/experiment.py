"""Notebook- and agent-native experiment facade for `cyclo_learn`.

Provides structured, JSON-serialisable summaries, HTML representations for Jupyter notebooks,
quantitative estimate-vs-theory comparisons, and optional Matplotlib plots without coupling the
core PyTorch math modules to any UI framework.
"""
from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass
from typing import Any

import torch

from . import blind, detect, theory
from .presets import preset as get_preset
from .process import Process
from .scf import Plane, Slice, fam, fast_sc, scf_slice, ssca
from .spec import build


@dataclass
class ComparisonResult:
    """Quantitative comparison of a single-α estimator (`scf_slice`) against exact sampled theory."""
    alpha: float
    conj: bool
    n: int
    nchan: int
    slice: Slice
    S_theory: torch.Tensor | None
    C_theory: torch.Tensor | None
    label: str
    median_offset_db: float | None
    shape_error_db: float | None
    coherence_mae: float | None
    within_2sigma_frac: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "conj": self.conj,
            "n": self.n,
            "nchan": self.nchan,
            "label": self.label,
            "median_offset_db": self.median_offset_db,
            "shape_error_db": self.shape_error_db,
            "coherence_mae": self.coherence_mae,
            "within_2sigma_frac": self.within_2sigma_frac,
        }

    def _repr_html_(self) -> str:
        rows = [
            ("Cycle frequency α", f"{self.alpha:+.6f} ({'conj' if self.conj else 'NC'})"),
            ("Theory label", html.escape(self.label or "none")),
            ("Block / Channels", f"N = {self.n:,} · N′ = {self.nchan}"),
            ("Median level offset", "—" if self.median_offset_db is None else f"{self.median_offset_db:+.3f} dB"),
            ("Median shape error", "—" if self.shape_error_db is None else f"{self.shape_error_db:.3f} dB"),
            ("In-band |C| MAE", "—" if self.coherence_mae is None else f"{self.coherence_mae:.4f}"),
            ("Within ±2σ band", "—" if self.within_2sigma_frac is None else f"{100 * self.within_2sigma_frac:.1f}%"),
        ]
        body = "".join(
            f"<tr><th style='text-align:left;padding:3px 10px 3px 0;color:#666;font-weight:500'>{k}</th>"
            f"<td style='font-family:monospace;padding:3px 0'>{v}</td></tr>"
            for k, v in rows
        )
        return (
            "<div style='border:1px solid #d4d4d8;border-radius:8px;padding:10px 14px;display:inline-block'>"
            "<div style='font-weight:600;margin-bottom:6px'>cyclo_learn · Estimate vs. Exact Sampled Theory</div>"
            f"<table style='border-collapse:collapse;font-size:12.5px'>{body}</table></div>"
        )

    def plot(self, quantity: str = "C", ax=None):
        "Plot the estimated α-slice with its ±2σ Welch band against exact discrete-time theory."
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7.5, 3.2))
        f = self.slice.f.cpu().numpy()
        if quantity.upper() == "C":
            est = self.slice.C.abs().cpu().numpy()
            ax.plot(f, est, lw=1.4, label="Estimate |C|")
            if self.C_theory is not None:
                ax.plot(f, self.C_theory.abs().cpu().numpy(), "--", lw=1.3, label="Exact theory")
            ax.set_ylabel("|C^α(f)|")
            ax.set_ylim(0, 1.05)
        else:
            sm = self.slice.S.abs().cpu().numpy()
            ax.plot(f, 10 * torch.log10(torch.tensor(sm).clamp(min=1e-12)).numpy(), lw=1.4, label="Estimate |S| (dB)")
            if self.slice.E is not None:
                e = self.slice.E.cpu().numpy()
                lo = 10 * torch.log10(torch.tensor(sm - 2 * e).clamp(min=1e-12)).numpy()
                hi = 10 * torch.log10(torch.tensor(sm + 2 * e).clamp(min=1e-12)).numpy()
                ax.fill_between(f, lo, hi, alpha=0.18, label="±2σ Welch")
            if self.S_theory is not None:
                st = self.S_theory.abs().cpu().numpy()
                ax.plot(f, 10 * torch.log10(torch.tensor(st).clamp(min=1e-12)).numpy(), "--", lw=1.3, label="Exact theory")
            ax.set_ylabel("|S^α(f)| (dB)")
        ax.set_xlabel("Spectral frequency f (cycles/sample)")
        ax.set_title(f"{'Conjugate ' if self.conj else ''}α = {self.alpha:+.5f}" + (f" · {self.label}" if self.label else ""))
        ax.legend(frameon=False)
        ax.grid(True, alpha=0.25)
        return ax


class Experiment:
    """Composable runner pairing a `Process` (or preset/spec) with estimators, blind detection, and theory."""

    def __init__(self, proc: Process, *, n: int = 32768, nchan: int = 64, estimator: str = "fam",
                 alpha_max: float = 0.5, pfa: float = 1e-3, n0: int = 0, device: str | torch.device | None = None,
                 title: str = "", spec: dict | None = None):
        self.proc = proc
        self.n = int(n)
        self.nchan = int(nchan)
        self.estimator = estimator
        self.alpha_max = float(alpha_max)
        self.pfa = float(pfa)
        self.n0 = int(n0)
        self.device = device
        self.title = title or proc.name or "Custom process"
        self.spec = spec
        self._x: torch.Tensor | None = None

    @classmethod
    def from_spec(cls, spec: dict, **kw) -> Experiment:
        return cls(build(spec), spec=spec, **kw)

    @classmethod
    def from_preset(cls, name: str, **overrides) -> Experiment:
        p = get_preset(name)
        view = p.get("view", {})
        kw: dict[str, Any] = {
            "n": view.get("n", 32768),
            "nchan": view.get("nchan", 64),
            "alpha_max": view.get("alpha_max", 0.5),
            "title": p["title"],
            "spec": p["spec"],
        }
        kw.update(overrides)
        return cls(build(p["spec"]), **kw)

    def render(self, n: int | None = None, n0: int | None = None) -> torch.Tensor:
        "Render (and cache for default `(n, n0)`) the complex64 signal window."
        if n is None and n0 is None and self._x is not None:
            return self._x
        x = self.proc.render(self.n if n is None else int(n), self.n0 if n0 is None else int(n0), self.device)
        if n is None and n0 is None:
            self._x = x
        return x

    def plane(self, *, conj: bool = False, estimator: str | None = None, nchan: int | None = None,
              alpha_range: tuple[float, float] | None = None, pad: int = 2) -> Plane:
        x = self.render()
        est = (estimator or self.estimator).lower()
        nc = nchan or self.nchan
        rng = alpha_range or ((-self.alpha_max, self.alpha_max) if conj else (0.0, self.alpha_max))
        if est == "fast-sc":
            return fast_sc(x, nc, conj=conj, alpha_range=rng, n0=self.n0, pad=pad)
        if est == "ssca":
            return ssca(x, nc, conj=conj, n0=self.n0, pad=pad)
        return fam(x, nc, conj=conj, n0=self.n0, pad=pad)

    def detect(self, *, conj: bool = False, nchan: int | None = None, pfa: float | None = None) -> detect.SearchResult:
        nc = min(nchan or self.nchan, 64)
        x_ext = self.proc.render(self.n + 2 * nc, self.n0, self.device)
        res = detect.search(x_ext, nc, conj=conj, pfa=self.pfa if pfa is None else pfa)
        if self.proc.exact:
            f = torch.linspace(-0.5, 0.5, 128, dtype=torch.float64)
            rng = (-1.0, 1.0) if conj else (0.0, 1.0)
            feats = theory.features(self.proc, f, conj=conj, alpha_range=rng, min_strength=0.02)
            detect.match(res.detections, feats, 4 / max(self.n, 1), rel=1e-4)
        return res

    def compare(self, alpha: float, *, conj: bool = False, nchan: int = 256, err: bool | str = True) -> ComparisonResult:
        "Measure `scf_slice` against exact sampled theory at `alpha` and return calibration metrics."
        x = self.render()
        sl = scf_slice(x, alpha, nchan, conj=conj, n0=self.n0, err=err)
        S_th, C_th, label = None, None, ""
        med_off = shape_err = coh_mae = cov_2s = None
        if self.proc.exact:
            feats = theory.features(self.proc, sl.f.double(), conj=conj,
                                    alpha_range=(alpha - 1e-6, alpha + 1e-6), fundamental=False, min_strength=0.0)
            if feats:
                ft = feats[0]
                S_th, C_th, label = ft.S, ft.C, ft.label
                s_est = sl.S.abs().cpu().double()
                s_th = S_th.abs().cpu().double()
                band = s_th >= 0.5 * s_th.max()
                if bool(band.any()):
                    diff_db = 10.0 * (torch.log10(s_est[band].clamp(min=1e-30)) - torch.log10(s_th[band].clamp(min=1e-30)))
                    med_off = float(diff_db.median())
                    shape_err = float((diff_db - med_off).abs().median())
                    if C_th is not None:
                        coh_mae = float((sl.C.abs().cpu().double()[band] - C_th.abs().cpu().double()[band]).abs().mean())
                    if sl.E is not None:
                        E_band = sl.E.cpu().double()[band].clamp(min=1e-30)
                        cov_2s = float(((sl.S.cpu().to(torch.complex128)[band] - S_th.cpu()[band]).abs() <= 2.0 * E_band).double().mean())
        return ComparisonResult(
            alpha=float(alpha), conj=bool(conj), n=self.n, nchan=int(nchan), slice=sl,
            S_theory=S_th, C_theory=C_th, label=label,
            median_offset_db=med_off, shape_error_db=shape_err, coherence_mae=coh_mae, within_2sigma_frac=cov_2s,
        )

    def summary(self, *, include_blind: bool = True) -> dict[str, Any]:
        "Structured JSON-ready summary of detections, theory features, and blind estimates (ideal for agents)."
        nc = self.detect(conj=False)
        cj = self.detect(conj=True)
        out: dict[str, Any] = {
            "title": self.title,
            "n": self.n,
            "nchan": self.nchan,
            "estimator": self.estimator,
            "exact": self.proc.exact,
            "noise_power": self.proc.noise,
            "detections_nc": [
                {"alpha": round(d.alpha, 6), "f": round(d.f, 5), "coherence": round(d.strength, 4),
                 "score": round(d.score, 2), "label": d.label}
                for d in nc.detections if 0.0 <= d.alpha <= self.alpha_max
            ],
            "detections_conj": [
                {"alpha": round(d.alpha, 6), "f": round(d.f, 5), "coherence": round(d.strength, 4),
                 "score": round(d.score, 2), "label": d.label}
                for d in cj.detections if -self.alpha_max <= d.alpha <= self.alpha_max
            ],
        }
        if include_blind:
            est = blind.estimates(self.render()[: min(self.n, 32768)])
            out["blind"] = {
                "f0": est["f0"],
                "rate": est["rate"],
                "order": est["order"],
                "signals": [
                    {"f0": s["f0"], "rate": s["rate"], "order": s["order"]}
                    for s in est.get("signals", [])
                ],
            }
        return out

    def to_json(self, **kw) -> str:
        return json.dumps(self.summary(**kw), indent=2)

    def _repr_html_(self) -> str:
        noise_db = "−∞ dB" if self.proc.noise <= 0 else f"{10 * math.log10(self.proc.noise):.1f} dB"
        return (
            "<div style='border:1px solid #d4d4d8;border-radius:8px;padding:10px 14px;display:inline-block'>"
            f"<div style='font-weight:600;margin-bottom:4px'>Experiment · {html.escape(self.title)}</div>"
            f"<div style='font-family:monospace;font-size:12px;color:#555'>"
            f"N={self.n:,} · nchan={self.nchan} · {html.escape(self.estimator)} · "
            f"atoms={len(self.proc.atoms)} · noise={noise_db} · exact={self.proc.exact}</div></div>"
        )
