"""Cross-language parity tests verifying the Rust `cyclo_viz._native` backend against
`cyclo_learn` (PyTorch) and exact discrete-time analytical theory."""
from __future__ import annotations

import os
import pytest
import torch

import cyclo_learn as cl
from cyclo_learn import theory
from cyclo_viz import backend
from cyclo_viz.engine import Session

pytestmark = pytest.mark.skipif(not backend.has_native(), reason="Rust cyclo_viz._native extension not built")


def _bpsk_block(n: int = 16384, seed: int = 1) -> tuple[cl.Process, torch.Tensor]:
    proc = cl.build({
        "seed": seed,
        "noise_db": -10,
        "sources": [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05, "rolloff": 0.35}],
    })
    return proc, proc.render(n, 0, "cpu")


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


def test_psd_and_spectrogram_parity():
    _, x = _bpsk_block(16384)
    f_rs, s_rs = _with_backend("rust", lambda: backend.psd(x, 512))
    f_pt, s_pt = _with_backend("torch", lambda: backend.psd(x, 512))
    assert torch.allclose(f_rs, f_pt, atol=1e-12)
    rel = (s_rs - s_pt).abs().max().item() / s_pt.max().item()
    assert rel < 1e-4, f"PSD max relative diff {rel:.2e}"

    fw_rs, p_rs, rl_rs = _with_backend("rust", lambda: backend.spectrogram(x, 256, 64))
    fw_pt, p_pt, rl_pt = _with_backend("torch", lambda: backend.spectrogram(x, 256, 64))
    assert rl_rs == rl_pt
    assert torch.allclose(fw_rs, fw_pt, atol=1e-12)
    assert p_rs.shape == p_pt.shape
    rel_w = (p_rs - p_pt).abs().max().item() / p_pt.max().item()
    assert rel_w < 1e-4, f"Spectrogram max relative diff {rel_w:.2e}"


@pytest.mark.parametrize("conj,alpha", [(False, 0.1), (True, 0.1), (True, 0.2)])
def test_scf_slice_parity_and_theory(conj: bool, alpha: float):
    proc, x = _bpsk_block(32768)
    f_rs, s_rs, c_rs, e_rs = _with_backend("rust", lambda: backend.scf_slice(x, alpha, 256, conj=conj, err=True))
    f_pt, s_pt, c_pt, e_pt = _with_backend("torch", lambda: backend.scf_slice(x, alpha, 256, conj=conj, err=True))
    assert torch.allclose(f_rs, f_pt, atol=1e-12)
    s_rel = (s_rs - s_pt).abs().max().item() / max(s_pt.abs().max().item(), 1e-6)
    c_diff = (c_rs - c_pt).abs().max().item()
    e_rel = (e_rs - e_pt).abs().max().item() / max(e_pt.max().item(), 1e-6)
    assert s_rel < 2e-4, f"SCF slice S relative diff {s_rel:.2e}"
    assert c_diff < 5e-4, f"SCF slice C max diff {c_diff:.2e}"
    assert e_rel < 5e-3, f"SCF slice E relative diff {e_rel:.2e}"

    # Verify against exact discrete-time theory at the slice peak
    feats = theory.features(proc, f_rs, conj=conj, alpha_range=(alpha - 1e-7, alpha + 1e-7), fundamental=False)
    assert feats
    peak = int(feats[0].S.abs().argmax())
    th_val = abs(complex(feats[0].S[peak]))
    rs_val = abs(complex(s_rs[peak]))
    assert abs(rs_val - th_val) / th_val < 0.08


@pytest.mark.parametrize("estimator", ["fam", "fast-sc"])
@pytest.mark.parametrize("conj", [False, True])
def test_plane_and_guide_parity(estimator: str, conj: bool):
    _, x = _bpsk_block(16384)
    rng = (-0.5, 0.5) if conj else (0.0, 0.5)
    img_rs, g_rs = _with_backend(
        "rust", lambda: backend.plane_image(estimator, x, 64, conj=conj, rows=256, cols=64, alpha_range=rng, pfa=1e-3)
    )
    img_pt, g_pt = _with_backend(
        "torch", lambda: backend.plane_image(estimator, x, 64, conj=conj, rows=256, cols=64, alpha_range=rng, pfa=1e-3)
    )
    assert img_rs["C"].shape == img_pt["C"].shape
    assert img_rs["S"].shape == img_pt["S"].shape
    assert img_rs["profile"].shape == img_pt["profile"].shape
    # Guides match tightly
    assert abs(g_rs - g_pt) < 0.02, f"{estimator} conj={conj} guide diff: rs={g_rs:.4f} pt={g_pt:.4f}"
    # Plane coherence RMS difference is sub-percent
    rms = float(((img_rs["C"] - img_pt["C"]) ** 2).mean().sqrt())
    assert rms < 5e-3, f"{estimator} conj={conj} C RMS diff {rms:.4e}"
    prof_rms = float(((img_rs["profile"] - img_pt["profile"]) ** 2).mean().sqrt())
    assert prof_rms < 5e-3, f"{estimator} conj={conj} profile RMS diff {prof_rms:.4e}"


@pytest.mark.parametrize("conj", [False, True])
def test_search_caf_and_probe_parity(conj: bool):
    _, x = _bpsk_block(32768)
    d_rs, a_rs, p_rs, th_rs = _with_backend("rust", lambda: backend.search(x, 64, conj=conj, pfa=1e-3))
    d_pt, a_pt, p_pt, th_pt = _with_backend("torch", lambda: backend.search(x, 64, conj=conj, pfa=1e-3))
    assert abs(th_rs - th_pt) / max(th_pt, 1e-6) < 0.05
    expected_alpha = 0.1
    assert any(abs(d.alpha - expected_alpha) < 5e-4 for d in d_rs), f"Rust missed α={expected_alpha}: {d_rs}"
    assert any(abs(d.alpha - expected_alpha) < 5e-4 for d in d_pt), f"Torch missed α={expected_alpha}: {d_pt}"

    alphas = [-0.1, 0.0, 0.1]
    taus = torch.arange(-12, 13)
    r_rs = _with_backend("rust", lambda: backend.cyclic_autocorrelation(x, alphas, taus, conj=conj, n0=37))
    r_pt = _with_backend("torch", lambda: backend.cyclic_autocorrelation(x, alphas, taus, conj=conj, n0=37))
    assert (r_rs - r_pt).abs().max().item() < 2e-4

    z_rs, m_rs = _with_backend("rust", lambda: backend.subband_probe(x, 0.1, 0.0, nchan=128, hop=64, conj=conj, n0=37))
    z_pt, m_pt = _with_backend("torch", lambda: backend.subband_probe(x, 0.1, 0.0, nchan=128, hop=64, conj=conj, n0=37))
    assert (z_rs - z_pt).abs().max().item() < 5e-4
    assert (m_rs - m_pt).abs().max().item() < 5e-4


def test_session_cpu_uses_rust_backend():
    def _run(mode: str):
        sess = Session("cpu")
        meta, arrays = sess.snapshot()
        sel_meta, sel_arrays = sess.select(meta["selection"]["f"], meta["selection"]["alpha"], meta["selection"]["conj"])
        return meta, arrays, sel_meta, sel_arrays

    m_rs, a_rs, _, _ = _with_backend("rust", lambda: _run("rust"))
    m_pt, a_pt, _, _ = _with_backend("torch", lambda: _run("torch"))
    assert m_rs["backend"] == "rust"
    assert m_pt["backend"] == "torch"
    assert a_rs["nc_C"].shape == a_pt["nc_C"].shape
    # Bearing fault fundamental 0.008 detected in both backends
    assert any(abs(d["alpha"] - 0.008) < 5e-4 for d in m_rs["nc_detections"])
    assert any(abs(d["alpha"] - 0.008) < 5e-4 for d in m_pt["nc_detections"])
