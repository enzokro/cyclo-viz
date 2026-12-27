"""Fast-SC (Antoni, Xin & Hamzaoui 2017) against exact theory, its own FFT grid, SSCA, the null and the CPU.

The strip estimator at offset δ = α − p/Nw from its strip centre has the kernel
K_δ(μ) = W(μ − δ/2)·W*(μ + δ/2), which integrates to R_w(δ) = Σ w²e^{i2πδn}; Fast-SC divides by it.
So E[Ŝ^α(f)] = ∫ S^α(λ)·K_δ(f − λ) dλ / R_w(δ): the exact theory, smoothed by that kernel."""
import math

import pytest
import torch

import cyclo
from cyclo import theory
from test_theory import GRID, N, expected, scene

NW = 128


def strip_kernel(delta, over=8, reach=6, nw=NW):
    "K_δ sampled on μ_j = j/(over·Nw), |μ| ≤ reach/Nw, normalised to sum 1 (its integral is R_w(δ))."
    w = cyclo.scf.make_window("hann", nw).double()
    mu = torch.arange(-reach * over, reach * over + 1, dtype=torch.float64) / (over * nw)
    n = torch.arange(nw, dtype=torch.float64)
    W = lambda v: (w[None, :] * torch.exp(-2j * math.pi * v[:, None] * n[None, :])).sum(1)
    K = W(mu - delta / 2) * W(mu + delta / 2).conj()
    Rw = (w ** 2 * torch.exp(2j * math.pi * delta * n)).sum()
    assert abs(complex(K.sum() / (over * nw) - Rw)) < 1e-4 * abs(complex(Rw))   # the window is captured
    return mu, K / K.sum()


def expected_fsc(x, alpha, conj, f, delta, nw=NW):
    "E[Ŝ^α(f)] for Fast-SC: exact theory smoothed by the normalised strip kernel."
    mu, k = strip_kernel(delta, nw=nw)
    F = (f[:, None] - mu[None, :]).flatten()
    fe = theory.features(x, F, conj, (alpha - 1e-9, alpha + 1e-9), coherence=False, min_strength=0)
    S = fe[0].S if fe else torch.zeros_like(F, dtype=torch.complex128)
    return (S.reshape(len(f), len(mu)) * k[None, :]).sum(1)


def fsc_error(x, s, alpha, conj, n0=0, equalise=True):
    "Max over f of |Ŝ − E[Ŝ]|/√(S⁰S⁰) (coherence units) at exactly α, and the strip offset δ in bins."
    pl = cyclo.fast_sc(s, NW, conj=conj, alphas=[alpha], n0=n0, equalise=equalise)
    f = pl.f.double()
    delta = alpha - round(alpha * NW) / NW
    E = expected_fsc(x, alpha, conj, f, delta)
    f2 = (alpha / 2 - f) if conj else (f - alpha / 2)
    den = torch.sqrt(expected(x, 0.0, False, f + alpha / 2, NW).real * expected(x, 0.0, False, f2, NW).real)
    return float(((pl.S.to(torch.complex128) - E) / den).abs().max()), delta * NW


FEATURES = [                                # (scene, conj, α): strong features over the whole strip range
    ("bpsk-rrc", False, 0.1), ("bpsk-rrc", True, 0.0), ("bpsk-rrc", True, 0.1), ("bpsk-rrc", True, 0.2),
    ("bpsk-rect", False, 0.0731), ("bpsk-rect", False, 0.1462), ("bpsk-rect", False, 0.2924),
    ("bpsk-rect", False, 0.4883), ("bpsk-rect", True, 0.1131), ("bpsk-rect", True, 0.3324),
    ("vibration", False, 0.098), ("vibration", False, 0.102), ("vibration", True, 0.198),
]
_cache = {}


def rendered(name, n0=0):
    if (name, n0) not in _cache:
        x = cyclo.build(scene(name))
        assert x.exact and not theory.lines(x)                      # no spectral lines to mask
        _cache[name, n0] = x, x.render(N, n0)
    return _cache[name, n0]


def exact_alpha(x, alpha, conj):
    "The theory's cycle frequency nearest the rounded value."
    return min((ft.alpha for ft in theory.features(x, torch.zeros(1, dtype=torch.float64), conj,
                                                   (alpha - 1e-3, alpha + 1e-3), coherence=False, min_strength=0)),
               key=lambda a: abs(a - alpha))


@pytest.mark.parametrize("name,conj,alpha", FEATURES)
def test_fast_sc_matches_theory(name, conj, alpha):
    x, s = rendered(name)
    err, d = fsc_error(x, s, exact_alpha(x, alpha, conj), conj)
    assert err < 0.15, (name, conj, alpha, d, err)                   # ≈ 4.7σ at K ≈ N/Nw


def test_fast_sc_absolute_time():
    "Phases are referenced to absolute time: a block a billion samples in matches the same theory."
    n0 = 10 ** 9 + 7
    x, s = rendered("bpsk-rect", n0)
    for conj, alpha in ((False, 0.2924), (True, 0.1131)):
        err, _ = fsc_error(x, s, exact_alpha(x, alpha, conj), conj, n0=n0)
        assert err < 0.15, (conj, alpha, err)


def test_equalisation_is_needed_off_centre():
    "Without dividing by R_w(δ), features far from their strip centre come out attenuated and rotated."
    for name, conj, alpha in [("bpsk-rrc", True, 0.2), ("bpsk-rect", False, 0.2924),
                              ("bpsk-rect", True, 0.1131), ("vibration", False, 0.098)]:
        x, s = rendered(name)
        a = exact_alpha(x, alpha, conj)
        good, d = fsc_error(x, s, a, conj)
        raw, _ = fsc_error(x, s, a, conj, equalise=False)
        assert abs(d) > 0.35 and good < 0.15 and raw > 0.3 and raw > 3 * good, (name, alpha, d, good, raw)


def test_fft_grid_equals_exact_dft():
    "The plane's FFT over frames and the exact per-α DFT agree cell for cell (absolute phases too)."
    n0 = 123_456_789
    x = cyclo.build(scene("bpsk-rrc"))
    s = x.render(1 << 15, n0)
    for conj in (False, True):
        pl = cyclo.fast_sc(s, NW, conj=conj, alpha_range=(0.095, 0.105), n0=n0)
        for row in (3, pl.S.shape[0] // 2, pl.S.shape[0] - 5):
            for col in (0, pl.S.shape[1] // 2):
                a = float(pl.alpha[row, col])
                ex = cyclo.fast_sc(s, NW, conj=conj, alphas=[a], n0=n0)
                j = int((ex.f - pl.f[0, col]).abs().argmin())
                assert abs(float(ex.f[j] - pl.f[0, col])) < 1e-9
                assert abs(complex(ex.S[j] - pl.S[row, col])) < 1e-3 * float(pl.S.abs().max()), (conj, row, col)


def _peaks(pl, rng, thresh):
    a, prof = pl.profile("C", rng, bins=2000)
    return cyclo.detect.peaks(a, prof.cpu(), thresh, min_sep=0.004)


@pytest.mark.parametrize("name", ["bpsk-rrc", "bpsk-rect"])
def test_agrees_with_ssca(name):
    """Every SSCA peak is a Fast-SC peak at the same α (within 2 profile bins) and similar height;
    every Fast-SC peak is a theoretical feature (it may resolve a weak one SSCA misses)."""
    x = cyclo.build(scene(name))
    s = x.render(1 << 16)
    for conj, rng in ((False, (0.02, 0.5)), (True, (-0.5, 0.5))):
        tol = 2 * (rng[1] - rng[0]) / 2000
        pf = _peaks(cyclo.fast_sc(s, NW, conj=conj, alpha_range=rng), rng, 0.3)
        ps = _peaks(cyclo.ssca(s, NW, conj=conj), rng, 0.3)
        th = [ft.alpha for ft in theory.features(x, GRID, conj, rng) if ft.strength > 0.1]
        assert len(ps) >= 1 and len(pf) >= len(ps), (name, conj)
        for a, h in ps:
            af, hf = min(pf, key=lambda p: abs(p[0] - a))
            assert abs(af - a) <= tol and abs(hf - h) < 0.15, (name, conj, a, af, h, hf)
        for a, _ in pf:
            assert min(abs(a - t) for t in th) <= tol, (name, conj, a)


def _standardised(pl, keep):
    """|C|² per cell over its δ-row median/ln 2. Under H0 a cell is ≈ complex Gaussian, so |C|² is
    exponential; its scale depends only on δ (through the 1/|R_w(δ)|² equalisation gain), so the
    row median calibrates it robustly even with a few features present."""
    z = pl.C.abs() ** 2
    med = torch.stack([row[k].median() for row, k in zip(z, keep)])
    return (z / (med[:, None] / math.log(2)))[keep]


def test_null_is_calibrated():
    """Stationary band noise: the standardised statistic is Exp(1) in mean and tail, and never exceeds
    ln(n/p_fa) for p_fa = 1e-3 (conservative: the n cells are correlated, so fewer tests than n).
    The same statistic on BPSK exceeds it by orders of magnitude."""
    noise = cyclo.build({"seed": 12, "noise_db": -10, "sources": [{"type": "noise_band", "center": 0.0, "bandwidth": 0.3}]})
    bpsk = cyclo.build(scene("bpsk-rrc"))
    for conj, rng in ((False, (0.02, 0.5)), (True, (-0.5, 0.5))):
        pl = cyclo.fast_sc(noise.render(1 << 16), NW, conj=conj, alpha_range=rng)
        keep = (pl.alpha >= rng[0]) & (pl.alpha < rng[1])
        if conj:
            keep &= (pl.f.abs() >= 2 / NW)                         # X(ν)·X(ν) self-pairs: twice the variance
        z = _standardised(pl, keep)
        thr = math.log(z.numel() / 1e-3)
        assert 0.9 < float(z.mean()) < 1.1, conj
        assert 0.005 < float((z > math.log(100)).float().mean()) < 0.02, conj
        assert float(z.max()) < thr, (conj, float(z.max()), thr)
        plb = cyclo.fast_sc(bpsk.render(1 << 16), NW, conj=conj, alpha_range=rng)
        kb = (plb.alpha >= rng[0]) & (plb.alpha < rng[1]) & ((plb.f.abs() >= 2 / NW) if conj else True)
        assert float(_standardised(plb, kb).max()) > 10 * thr, conj


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_matches_cpu():
    x = cyclo.build(scene("bpsk-rrc"))
    s = x.render(1 << 15, 10 ** 8)
    for conj in (False, True):
        a = cyclo.fast_sc(s, 64, conj=conj, alpha_range=(0.05, 0.25), n0=10 ** 8)
        b = cyclo.fast_sc(s.to("mps"), 64, conj=conj, alpha_range=(0.05, 0.25), n0=10 ** 8)
        assert torch.allclose(a.C, b.C.cpu(), atol=2e-3, rtol=1e-3)
        assert torch.allclose(a.S, b.S.cpu(), atol=2e-3 * float(a.S.abs().max()), rtol=1e-3)
        e = cyclo.fast_sc(s, 64, conj=conj, alphas=[0.1, 0.2], n0=10 ** 8)
        m = cyclo.fast_sc(s.to("mps"), 64, conj=conj, alphas=[0.1, 0.2], n0=10 ** 8)
        assert torch.allclose(e.S, m.S.cpu(), atol=2e-3 * float(e.S.abs().max()), rtol=1e-3)


@pytest.mark.parametrize("conj,alpha", [(False, 0.125), (False, 0.25), (True, 0.125), (True, 0.25)])
def test_fam_cells_are_unbiased(conj, alpha):
    """A FAM cell pairs channels f_k, f_l whose difference (sum, conjugate) misses its α by δ, up to a
    channel: it has the strip kernel K_δ, gain R_w(δ) — Hann's 2/3 on every other column — and must
    be equalised by it, as Fast-SC is. Every cell of the row, against the theory under its own K_δ."""
    Np = 64
    x = cyclo.build({"seed": 3, "noise_db": -10, "sources": [{"type": "linear", "constellation": "bpsk",
                                                               "rate": 0.125, "carrier": 0.0625}]})
    pl = cyclo.fam(x.render(N), Np, conj=conj)
    row = int((pl.alpha[:, 0] - alpha).abs().argmin())
    assert abs(float(pl.alpha[row, 0]) - alpha) < 1e-12                # on the grid: no cycle leakage
    S, f = pl.S[row], pl.f[0].double()
    ok = S != 0
    S, f = S[ok].to(torch.complex128), f[ok]
    c = torch.round(2 * f * Np).long()                                 # f_k ± f_l = 2f, in half channels
    m = math.floor(alpha * Np)
    D = torch.where((m - c) % 2 == 0, torch.full_like(c, m), torch.full_like(c, m + 1))   # parity of 2f
    delta = alpha - D.double() / Np                                    # ∈ (−1/Np, 1/Np]
    E = torch.zeros_like(S)
    for d in delta.unique():
        sel = delta == d
        E[sel] = expected_fsc(x, alpha, conj, f[sel], float(d), nw=Np)
    f2 = (alpha / 2 - f) if conj else (f - alpha / 2)
    den = torch.sqrt(expected(x, 0.0, False, f + alpha / 2, Np).real * expected(x, 0.0, False, f2, Np).real)
    assert float(((S - E) / den).abs().max()) < 0.15
    C = pl.C[row][ok].to(torch.complex128)                             # and the coherence it shows,
    strong = den > 0.1 * den.max()                                     # over the PSDs at its components
    assert float((C - E / den)[strong].abs().max()) < 0.15


@pytest.mark.parametrize("conj", [False, True])
def test_fam_guide_is_calibrated(conj):
    """The engine's H₀ guide over FAM's coherence profile: noise |C|² is Exp(μ) per cell offset (the
    equalisation lifts off-centre cells), self-pairs Exp(2μ), each level measured. Band noise stays
    under it at p_fa = 1e-3 — about 0.83 of it, as the maximum of n Exp cells should — and BPSK
    clears it. (The former fixed Beta(1, 1.9·P/4) guide was crossed by most conjugate noise planes.)"""
    rng = (-0.5, 0.5) if conj else (0.0, 0.5)
    for seed in range(4):
        x = cyclo.build({"seed": seed, "noise_db": -20, "sources": [{"type": "noise_band", "center": 0.1, "bandwidth": 0.3}]})
        img = cyclo.scf.fam_image(x.render(1 << 16), 128, conj=conj, rows=256, cols=128, alpha_range=rng)
        a = img["profile_alpha"]
        top = float(img["profile"][(a.abs() > 4e-4).to(img["profile"].device)].max())
        assert 0.6 < top / cyclo.scf.fam_guide(img, 1e-3) < 1.0, (seed, top / cyclo.scf.fam_guide(img, 1e-3))
    img = cyclo.scf.fam_image(cyclo.build(scene("bpsk-rrc")).render(1 << 16), 128, conj=conj, rows=256, cols=128,
                                  alpha_range=rng)
    assert float(img["profile"].max()) > 2 * cyclo.scf.fam_guide(img, 1e-3)


@pytest.mark.parametrize("conj", [False, True])
def test_fast_sc_guide_is_calibrated(conj):
    """Fast-SC's H₀ guide accounts for conjugate self-pairs (f = 0, X·X, twice the variance) as
    `fam_guide` does: band noise stays under it at p_fa = 1e-3, and BPSK clears it."""
    rng = (-0.5, 0.5) if conj else (0.0, 0.5)
    for seed in range(4):
        x = cyclo.build({"seed": seed, "noise_db": -20, "sources": [{"type": "noise_band", "center": 0.1, "bandwidth": 0.3}]})
        img = cyclo.scf.fast_sc_image(x.render(1 << 15), 64, conj=conj, rows=256, cols=64, alpha_range=rng)
        a = img["profile_alpha"]
        top = float(img["profile"][(a.abs() > 4e-3).to(img["profile"].device)].max())
        assert 0.55 < top / cyclo.scf.fast_sc_guide(img, 1e-3) < 1.0, (seed, top / cyclo.scf.fast_sc_guide(img, 1e-3))
    img = cyclo.scf.fast_sc_image(cyclo.build(scene("bpsk-rrc")).render(1 << 15), 64, conj=conj, rows=256, cols=64,
                                  alpha_range=rng)
    assert float(img["profile"].max()) > 2 * cyclo.scf.fast_sc_guide(img, 1e-3)


def test_guides_at_narrow_alpha_and_real_noise_and_odd_nchan():
    """H₀ guides exclude the α = 0 PSD main lobe at narrow alpha_max (bearing/OFDM spans), calibrate
    real-valued non-conjugate f = 0 self-pairs, and Fast-SC handles odd nchan and α → 1."""
    noise = cyclo.build({"seed": 12, "noise_db": -10, "sources": [{"type": "noise_band", "center": 0.0, "bandwidth": 0.3}]}).render(1 << 16)
    for amax in (0.05, 0.01):
        fg = cyclo.scf.fam_guide(cyclo.scf.fam_image(noise, 128, alpha_range=(0.0, amax)), 1e-3)
        sg = cyclo.scf.fast_sc_guide(cyclo.scf.fast_sc_image(noise, 128, alpha_range=(0.0, amax)), 1e-3)
        assert 0.10 < fg < 0.35 and 0.10 < sg < 0.35, (amax, fg, sg)

    torch.manual_seed(0)
    rw = torch.randn(1 << 16)
    pl_r = cyclo.ssca(rw, 64, conj=False, pad=1)
    V_r = cyclo.detect.null_variance(rw, 64, pl_r.S.shape[0], False, pad=1)
    f0_mask = (pl_r.f.abs() < 1e-6) & (pl_r.alpha.abs() > 0.02) & (pl_r.alpha.abs() < 0.98)
    assert 0.80 < float((pl_r.S.abs() ** 2 / V_r)[f0_mask].mean()) < 1.20

    bp = cyclo.build(scene("bpsk-rrc")).render(1 << 14)
    s64 = float(cyclo.fast_sc(bp, 64, conj=True, alphas=[0.2]).S.abs().max())
    s65 = float(cyclo.fast_sc(bp, 65, conj=True, alphas=[0.2]).S.abs().max())
    assert abs(s64 - s65) / s64 < 0.06
    assert cyclo.fast_sc(bp, 64, conj=True, alpha_range=(0.98, 1.0)).S.numel() > 0


def test_fam_and_ssca_use_full_record():
    "CY-15: fam and ssca use smooth_len instead of truncating N = 2^16 down to 2^15."
    N_rec = 1 << 16
    x = cyclo.build(scene("bpsk-rrc")).render(N_rec)
    pf = cyclo.fam(x, 64, pad=1)
    ps = cyclo.ssca(x, 64, pad=1)
    assert pf.dt > 0.9 * N_rec, pf.dt
    assert ps.dt > 0.9 * N_rec, ps.dt
