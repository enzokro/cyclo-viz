"""Estimators against exact theory.

Errors are measured in coherence units, |Ŝ − S|/√(S⁰(f₁)S⁰(f₂)), because an SCF estimate's noise
scales with the PSD at the two components; that makes one tolerance meaningful everywhere."""
import pytest
import torch

import cyclo
from cyclo import theory

N = 1 << 17
GRID = torch.linspace(-0.5, 0.5, 257, dtype=torch.float64)[:-1]

CASES = {
    "bpsk-rrc": [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05}],
    "qpsk-rrc": [{"type": "linear", "constellation": "qpsk", "rate": 0.125, "carrier": -0.08, "rolloff": 0.5}],
    "bpsk-rect": [{"type": "linear", "constellation": "bpsk", "rate": 0.0731, "carrier": 0.02, "pulse": "rect"}],
    "msk": [{"type": "offset", "rate": 0.1, "carrier": 0.03}],
    "dsss": [{"type": "dsss", "chip_rate": 0.25, "code_length": 15}],
    "ook": [{"type": "linear", "constellation": "ook", "rate": 0.1}],
    "impacts": [{"type": "impacts"}],
    "cochannel": [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.0},
                  {"type": "linear", "constellation": "qpsk", "rate": 0.0731, "carrier": 0.03, "power_db": -3}],
}
CHANNELS = {
    "multipath": ("bpsk-rrc", [{"type": "multipath", "delay": 3.3, "level_db": -4}]),
    "iq": ("qpsk-rrc", [{"type": "iq", "gain_db": 1.5, "phase_deg": 8}]),
    "doppler": ("bpsk-rrc", [{"type": "doppler", "scale_pct": 2}]),
    "cfo": ("msk", [{"type": "cfo", "offset": 0.013}]),
    "vibration": ("bpsk-rrc", [{"type": "wobble", "depth_pct": 2.0, "period": 500}]),
}


def scene(name):
    if name in CASES:
        return {"seed": 3, "noise_db": -10, "sources": CASES[name]}
    base, ch = CHANNELS[name]
    return {"seed": 3, "noise_db": -10, "sources": CASES[base], "channel": ch}


def kernel(nfft, window="hann", over=8, reach=6):
    "Spectral window |W(ν)|²/Σw² sampled on ν_j = j/(over·nfft), |ν| ≤ reach/nfft (sums to 1)."
    w = torch.hann_window(nfft, periodic=True, dtype=torch.float64)
    nu = torch.arange(-reach * over, reach * over + 1, dtype=torch.float64) / (over * nfft)
    n = torch.arange(nfft, dtype=torch.float64)
    W = (w[None, :] * torch.exp(-2j * torch.pi * nu[:, None] * n[None, :])).sum(1)
    k = W.abs() ** 2
    return nu, k / k.sum()


def expected(x, alpha, conj, f, nfft):
    "E[Ŝ^α(f)] for a Welch-type estimate: theory convolved with the analysis window's |W|²."
    nu, k = kernel(nfft)
    F = (f[:, None] - nu[None, :]).flatten()
    if not conj and abs(alpha) < 1e-12:
        S = theory.psd(x, F).to(torch.complex128)
        lines = sum((abs(A) ** 2 * line_kernel(f - fl, nfft) for fl, A, _ in theory.lines(x)), 0)
    else:
        fe = theory.features(x, F, conj, (alpha - 1e-9, alpha + 1e-9), coherence=False, min_strength=0)
        S = fe[0].S if fe else torch.zeros_like(F, dtype=torch.complex128)
        lines = 0
    return (S.reshape(len(f), len(nu)) * k[None, :]).sum(1) + lines


def line_kernel(d, nfft):
    "Expected Welch PSD of a unit sine wave at offset d: |W(d)|²/Σw²."
    w = torch.hann_window(nfft, periodic=True, dtype=torch.float64)
    n = torch.arange(nfft, dtype=torch.float64)
    W = (w[None, :] * torch.exp(-2j * torch.pi * d[:, None] * n[None, :])).sum(1)
    return W.abs() ** 2 / (w ** 2).sum()


def normalised_error(x, s, ft, nfft=256):
    f, S, _ = cyclo.scf_slice(s, ft.alpha, nfft, conj=ft.conj)
    E = expected(x, ft.alpha, ft.conj, GRID, nfft)
    f2 = (ft.alpha / 2 - GRID) if ft.conj else (GRID - ft.alpha / 2)
    den = torch.sqrt(expected(x, 0.0, False, GRID + ft.alpha / 2, nfft).real * expected(x, 0.0, False, f2, nfft).real)
    near = torch.zeros_like(GRID, dtype=torch.bool)               # spectral lines are not in S: mask
    for fl, A, _ in theory.lines(x):                              # the bins where one is significant
        for g in (GRID + ft.alpha / 2, f2):
            d = ((g - fl + 0.5) % 1 - 0.5).abs()
            near |= (d < 4 / nfft) & (abs(A) ** 2 * nfft > 0.05 * theory.psd(x, torch.tensor([fl])).item())
    err = ((S.to(torch.complex128) - E) / den).abs()
    return float(err[~near].max()) if (~near).any() else 0.0


@pytest.mark.parametrize("name", list(CASES) + list(CHANNELS))
def test_scf_matches_theory(name):
    x = cyclo.build(scene(name))
    assert x.exact
    s = x.render(N)
    feats = theory.features(x, GRID, False, (0.0, 0.5)) + theory.features(x, GRID, True, (-0.5, 0.5))
    strong = [ft for ft in feats if ft.strength > 0.2]
    assert strong, "every case has features"
    for ft in sorted(strong, key=lambda f: -f.strength)[:6]:
        assert normalised_error(x, s, ft) < 0.15, (ft.label, ft.alpha, ft.conj)    # ≈ 4.7σ at K ≈ 1000


def test_psd_matches_theory():
    for name in ("bpsk-rect", "msk", "dsss", "cochannel", "impacts"):
        x = cyclo.build(scene(name))
        f, S = cyclo.psd(x.render(N), 256)
        E = expected(x, 0.0, False, f, 256).real
        assert float(((S.double() - E) / E).abs().max()) < 0.1, name


def test_ofdm_cp_features():
    "Cyclic prefix ⇒ features at k/(T_u+T_cp) across the occupied band; matches theory in detail."
    x = cyclo.build({"seed": 1, "noise_db": -10, "sources": [{"type": "ofdm", "subcarriers": 32, "spacing": 1 / 64, "cp": 0.25}]})
    s = x.render(1 << 18)
    for k in (1, 2, 3):
        ft = theory.features(x, GRID, False, (k / 80 - 1e-9, k / 80 + 1e-9))[0]
        assert normalised_error(x, s, ft, nfft=256) < 0.1
    # without a CP the rectangular symbol windows still leave features, but only at the band edges
    no_cp = cyclo.build({"seed": 1, "noise_db": -10, "sources": [{"type": "ofdm", "cp": 0.0}]})
    inband = GRID.abs() < 0.2
    for xx, big in ((x, True), (no_cp, False)):
        ft = theory.features(xx, GRID, False, (0.001, 0.05))[0]
        ratio = float(ft.S.abs()[inband].mean() / theory.psd(xx, GRID)[inband].mean())
        assert (ratio > 0.15) if big else (ratio < 0.05)


def test_qpsk_has_no_conjugate_features_until_iq_imbalance():
    q = cyclo.build(scene("qpsk-rrc"))
    assert theory.features(q, GRID, True, (-1, 1)) == []
    iq = cyclo.build(scene("iq"))
    assert max(ft.strength for ft in theory.features(iq, GRID, True, (-1, 1))) > 0.5


def test_estimators_agree_with_each_other():
    "FAM, SSCA and the time-smoothed slice all see the feature at α = 1/T, at the same α."
    x = cyclo.build(scene("bpsk-rrc"))
    s = x.render(1 << 16)
    peaks = {}
    for name, pl in (("fam", cyclo.fam(s, 32)), ("ssca", cyclo.ssca(s, 32))):
        a, prof = pl.profile("C", (0.08, 0.12), bins=400)
        peaks[name] = (float(a[prof.argmax()]), float(prof.max()))
    f, S, C = cyclo.scf_slice(s, 0.1, 32)
    for name, (a, h) in peaks.items():
        assert abs(a - 0.1) < 2e-4, name
        assert 0.3 < h <= 1.05, name
    assert abs(peaks["fam"][1] - float(C.abs().max())) < 0.25


def test_cyclic_wiener_relation():
    "The Fourier transform over τ of the cyclic autocorrelation is the spectral correlation."
    x = cyclo.build(scene("bpsk-rect"))
    s = x.render(N)
    alpha = 0.0731                                           # 1/T
    taus = torch.arange(-200, 201)
    R = cyclo.cyclic_autocorrelation(s, [alpha], taus)[0].cpu().to(torch.complex128)
    f = GRID
    S_from_R = (R[None, :] * torch.exp(-2j * torch.pi * f[:, None] * taus[None, :].double())).sum(1)
    ft = theory.features(x, f, False, (alpha - 1e-6, alpha + 1e-6))[0]
    assert float((S_from_R - ft.S).abs().max()) < 0.12 * float(ft.S.abs().max())


def test_first_order_lines():
    x = cyclo.build({"seed": 0, "noise_db": -10, "sources": [{"type": "am", "carrier": 0.1}, {"type": "tone", "freq": -0.2, "power_db": -6}]})
    s = x.render(N)
    found = cyclo.find_lines(s)
    th = theory.lines(x)
    for f0, A, _ in th:
        best = min(found, key=lambda z: abs(z[0] - f0))
        assert abs(best[0] - f0) < 1e-4 and abs(abs(best[1]) - abs(A)) < 0.05 * abs(A) + 0.01


def test_cyclic_cumulants_match_theory():
    for c, pulse in [("bpsk", "rect"), ("qpsk", "rrc"), ("16qam", "rrc")]:
        x = cyclo.build({"seed": 2, "noise_db": -10, "sources": [{"type": "linear", "constellation": c, "rate": 0.1,
                                                                   "carrier": 0.03, "pulse": pulse}]})
        est = cyclo.cyclic_cumulants(x.render(N), 0.03, 0.1, ((4, 0), (4, 2), (6, 3)), harmonics=2)
        for (n, m), (A, V) in est.items():
            for i in (2, 3):
                th = theory.cyclic_cumulant(x, n, m, float(A[i]))
                assert abs(abs(complex(V[i])) - abs(th)) < 0.06 * max(abs(th), 1) + 0.03, (c, n, m, i)


def test_cms_finds_bearing_fault_harmonics():
    "Antoni's cyclic modulation spectrum: the fault rate and its harmonics, in the resonance band."
    x = cyclo.build({"seed": 0, "noise_db": -6, "sources": [{"type": "impacts", "rate": 0.008, "resonance": 0.22}]})
    pl = cyclo.cms(x.render(1 << 17), 64)
    a, prof = pl.profile("C", (0.004, 0.04), bins=900)
    found = [al for al, _ in cyclo.detect.peaks(a, prof, 0.0, min_sep=0.002)[:3]]
    assert sorted(round(al / 0.008) for al in found) == [1, 2, 3]
    assert all(abs(al / 0.008 - round(al / 0.008)) < 0.02 for al in found)


def test_periodic_warp_is_cyclostationary():
    """A vibrating platform x(t + ε·sin 2πt/P) is LPTV, so still ACS: each α grows sidebands α + n/P.
    The estimates confirm the theory's sidebands (asymmetric ones included), and they refute the
    theory of the same signal without the warp."""
    x = cyclo.build(scene("vibration"))
    x0 = cyclo.build(scene("bpsk-rrc"))
    assert x.exact
    s = x.render(N)
    P = 500
    for conj, a0 in ((False, 0.1), (True, 0.1)):
        for n in (-2, -1, 1, 2):
            ft = theory.features(x, GRID, conj, (a0 + n / P - 1e-9, a0 + n / P + 1e-9))[0]
            assert ft.strength > 0.1 and normalised_error(x, s, ft) < 0.15, (conj, n)
        main = theory.features(x0, GRID, conj, (a0 - 1e-9, a0 + 1e-9))[0]
        assert normalised_error(x0, s, main) > 0.2, conj          # the unwarped theory is wrong
    # the FM index is ∝ α: the conjugate feature at α = 0 does not vibrate at all
    still = theory.features(x, GRID, True, (-1e-9, 1e-9))[0]
    assert abs(still.strength - theory.features(x0, GRID, True, (-1e-9, 1e-9))[0].strength) < 1e-6


def test_slow_warp_sidebands_follow_neumann():
    """As P → ∞ at fixed ε the frequency shifts m/P vanish and Neumann's addition theorem
    Σ_m J_{m+n}(z₁)·J_m(z₂) = J_n(z₁ − z₂) collapses the branch sum: sideband n of α carries exactly
    J_n(2παε) times the unwarped feature, with an O(1/P) correction. An independent check of the
    branch-pair machinery."""
    from cyclo._util import bessel_j
    x0 = cyclo.build({"seed": 1, "sources": CASES["bpsk-rrc"]})
    eps, a0 = 1.6, 0.1
    base = theory.features(x0, GRID, False, (a0 - 1e-9, a0 + 1e-9), coherence=False)[0].S
    J = bessel_j(3, torch.tensor(2 * torch.pi * a0 * eps, dtype=torch.float64))

    def deviation(P):
        x = x0.vibrate(eps, P)
        dev = 0.0
        for n in range(-3, 4):
            S = theory.features(x, GRID, False, (a0 + n / P - 1e-9, a0 + n / P + 1e-9), coherence=False)[0].S
            Jn = float(J[abs(n)]) * (-1) ** (n % 2 if n < 0 else 0)
            dev = max(dev, float((S - Jn * base).abs().max() / base.abs().max()))
        return dev
    d4, d5 = deviation(2e4), deviation(2e5)
    assert d5 < 2e-4 and 0.08 < d5 / d4 < 0.12, (d4, d5)


def test_vibrating_carrier_is_fm():
    "First order: a vibrated tone is FM, lines at f + m/P with amplitudes |A·J_m(2πfε)| (Jacobi–Anger)."
    from cyclo._util import bessel_j
    x = cyclo.build({"seed": 0, "noise_db": -10, "sources": [{"type": "tone", "freq": 0.1, "power_db": 0}],
                     "channel": [{"type": "wobble", "depth_pct": 2.0, "period": 500}]})
    assert x.exact
    J = bessel_j(4, torch.tensor(2 * torch.pi * 0.1 * 0.02 * 500 / (2 * torch.pi), dtype=torch.float64))
    th = {round(f0 * 500) - 50: abs(A) for f0, A, _ in theory.lines(x)}
    for m in range(-3, 4):
        assert abs(th[m] - float(J[abs(m)].abs())) < 1e-9, m
    found = cyclo.find_lines(x.render(N))
    for m in range(-2, 3):
        f0 = 0.1 + m / 500
        best = min(found, key=lambda z: abs(z[0] - f0))
        assert abs(best[0] - f0) < 1e-4 and abs(abs(best[1]) - th[m]) < 0.03, m


def test_improper_noise_is_flagged():
    """White noise through I/Q imbalance is improper: E[y·y] = 2K₁K₂·N, a conjugate feature at α = 0
    that a PSD level cannot express. The estimate shows it, so the process must not claim exactness."""
    noise = cyclo.build({"seed": 2, "sources": [], "noise_db": 0})
    y = noise.iq_imbalance(2.0, 10.0)
    S = cyclo.scf_slice(y.render(1 << 16), 0.0, 256, conj=True)[1]
    assert float(S.abs().mean()) > 0.3 and not y.exact
    assert noise.iq_imbalance(0.0, 0.0).exact                          # K₂ = 0: still proper
