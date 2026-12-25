"""Estimators against exact theory, and the theory against independent constructions of it.

Errors are measured in coherence units, |Ŝ − S|/√(S⁰(f₁)S⁰(f₂)), because an SCF estimate's noise
scales with the PSD at the two components; that makes one tolerance meaningful everywhere."""
import math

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
    "bpsk-rect-10": [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.02, "pulse": "rect"}],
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


def expected(x, alpha, conj, f, nfft, over=8):
    """E[Ŝ^α(f)] for a Welch-type estimate: theory convolved with the analysis window's |W|².
    The quadrature samples ν at 1/(over·nfft): raise `over` for spectra narrower than a few
    1/nfft (a DSSS band 0.0024 wide needs 64, or the smoothed theory is 21% off at its edge)."""
    nu, k = kernel(nfft, over=over)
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


def test_slice_error_bars_are_calibrated():
    """scf_slice's standard error E, against each cell's spread over 256 independent records of rect
    BPSK at 10 dB (24 records once passed by luck: a block of 24 ranges 0.77–1.21).

    E is the Gaussian error bar: Welch's variance-reduction factor times the two PSDs, plus
    Isserlis' second pairing for an improper signal, |E[U·V]|², the conjugate SCF at 2f. Without
    that term BPSK's spread exceeded E by 63% at the three cells where 2f is a conjugate cycle
    frequency; with it they read 0.90. Over the band E overstates PSK's spread (0.81 at 1/T, 0.91
    at α = 0.2): sub-Gaussian symbols have a negative fourth cumulant (BPSK's κ = −2), which a
    Gaussian bar cannot know, so it errs safe. err="jackknife" knows it: a delete-one-block
    jackknife over the frames reads 1.00 and 1.05, noisier per cell. Without overlap the Welch
    factor is 1/K exactly."""
    assert cyclo.scf.welch_variance("hann", 64, 64, 50) == pytest.approx(1 / 50, rel=1e-12)
    for a, (lo, hi), (jlo, jhi) in ((0.125, (0.75, 0.88), (0.93, 1.08)), (0.2, (0.85, 0.97), (0.97, 1.12))):
        est, E, J = [], [], []
        for seed in range(256):
            s = cyclo.build({"seed": seed, "noise_db": -10, "sources": [
                {"type": "linear", "constellation": "bpsk", "rate": 0.125, "carrier": 0.0625, "pulse": "rect"}]}).render(1 << 14)
            sl = cyclo.scf_slice(s, a, 128, err=True)
            est.append(sl.S)
            E.append(sl.E)
            J.append(cyclo.scf_slice(s, a, 128, err="jackknife").E)
        est = torch.stack(est)
        var = (est - est.mean(0)).abs().pow(2).sum(0) / (len(est) - 1)
        E2, J2 = torch.stack(E).pow(2).mean(0), torch.stack(J).pow(2).mean(0)
        strong = E2.sqrt() > 0.3 * E2.sqrt().max()
        assert lo < float((var[strong] / E2[strong]).mean()) < hi, a
        assert jlo < float((var[strong] / J2[strong]).mean()) < jhi, a
        assert float((var[strong] / E2[strong]).max()) < 1.4, a          # no cell understated as before (1.6)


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



@pytest.mark.parametrize("rate", [1 / 3, 0.25], ids=["T3", "T4"])
def test_cyclic_cumulants_where_harmonics_alias(rate):
    """At short T the harmonics k/T wrap onto each other (2/3 ≡ −1/3 at T = 3, ±½ at T = 4). The
    estimate must extract each sampled sine wave once and every one a moment has (|h| ≤ n), and the
    theory must sum the continuous harmonics that land together — at every k, aliased or not."""
    x = cyclo.build({"seed": 3, "sources": [{"type": "linear", "constellation": "bpsk", "rate": rate, "carrier": 0.05}]})
    est = cyclo.cyclic_cumulants(x.render(N), 0.05, rate, ((2, 0), (4, 0), (6, 3)), harmonics=2)
    tol = {2: 0.01, 4: 0.03, 6: 0.25}
    for (n, m), (A, V) in est.items():
        for a, v in zip(A.tolist(), V.tolist()):
            assert abs(abs(v) - abs(theory.cyclic_cumulant(x, n, m, a))) < tol[n], (n, m, a)



@pytest.mark.parametrize("src", [{"timing": 0.3}, {"pulse": "gaussian", "rolloff": 1.0}], ids=["timing", "short-pulse"])
def test_cyclic_cumulants_are_complex_and_complete(src):
    """In phase, not just magnitude: a timing offset turns every harmonic, and C(β), C(−β) of a real
    pulse power are conjugates, so only the complex value checks the sign. A short pulse (Gaussian,
    BT = 1, ~1.3 samples) gives the moments harmonics far past |h| = n, all of which must be used."""
    x = cyclo.build({"seed": 3, "sources": [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05, **src}]})
    est = cyclo.cyclic_cumulants(x.render(N), 0.05, 0.1, ((2, 0), (4, 0), (6, 3)), harmonics=2)
    for (n, m), (A, V) in est.items():
        scale = abs(theory.cyclic_cumulant(x, n, m, float(A[2])))
        for a, v in zip(A.tolist(), V.tolist()):
            assert abs(v - theory.cyclic_cumulant(x, n, m, a)) < 0.02 * scale, (n, m, a)


def test_non_zero_lag_cyclic_cumulants_match_theory():
    """General lag-vector cyclic cumulants C_x^α(n, m; τ) match exact theory in magnitude and phase,
    and at (n, m) = (2, 1), τ = (3, 0) agree with the cyclic autocorrelation."""
    for const, pulse, lv4 in [("bpsk", "rect", (0, 2, 0, -2)), ("qpsk", "rrc", (0, 1, -1, 2)),
                              ("16qam", "rrc", (0, 3, -1, 1))]:
        x = cyclo.build({"seed": 2, "noise_db": -10, "sources": [
            {"type": "linear", "constellation": const, "rate": 0.1, "carrier": 0.03, "pulse": pulse}]})
        s = x.render(N)
        est = cyclo.cyclic_cumulants(s, 0.03, 0.1, ((2, 1), (4, 0), (4, 2)), harmonics=1,
                                     taus={(2, 1): (3, 0), (4, 0): lv4, (4, 2): lv4})
        for (n, m), (A, V) in est.items():
            lv = (3, 0) if (n, m) == (2, 1) else lv4
            for a, v in zip(A.tolist(), V.tolist()):
                th = theory.cyclic_cumulant(x, n, m, a, taus=lv)
                assert abs(v - th) < 0.06 * max(abs(th), 1.0) + 0.03, (const, n, m, a)
        R3 = cyclo.cyclic_autocorrelation(s, [0.1], [3])[0, 0]
        ph = complex(math.cos(math.pi * 0.1 * 3), math.sin(math.pi * 0.1 * 3))
        assert abs(complex(est[2, 1][1][2]) - complex(R3) * ph) < 1e-3, const


def test_non_zero_mean_cyclic_cumulants_match_theory():
    """OOK has a non-zero mean (E[a] = √2/2): auto mean handling subtracts its first-order lines so
    every order matches exact theory, whereas forcing zero_mean=True returns raw moments (~2× off)."""
    x = cyclo.build({"seed": 1, "noise_db": -20, "sources": [
        {"type": "linear", "constellation": "ook", "rate": 0.1, "carrier": 0.05}]})
    s = x.render(1 << 16)
    auto = cyclo.cyclic_cumulants(s, 0.05, 0.1, ((2, 1), (4, 0), (4, 2), (6, 3)), harmonics=0)
    raw = cyclo.cyclic_cumulants(s, 0.05, 0.1, ((2, 1), (4, 2)), harmonics=0, zero_mean=True)
    for nm in ((2, 1), (4, 0), (4, 2), (6, 3)):
        th = theory.cyclic_cumulant(x, nm[0], nm[1], (nm[0] - 2 * nm[1]) * 0.05)
        v = complex(auto[nm][1][0]) - (0.01 if nm == (2, 1) else 0)
        assert abs(v - th) < 0.05 * max(abs(th), 1.0), (nm, v, th)
    assert abs(complex(raw[2, 1][1][0]) - complex(auto[2, 1][1][0])) > 0.4


def test_expected_ssca_handles_spectral_lines():
    "theory.expected at α = 0 with kernel='ssca' applies the SSCA window kernel W(Δf)/w[c] to lines."
    x = cyclo.build({"seed": 0, "sources": [{"type": "tone", "freq": 0.125, "power_db": 0}]})
    f = torch.tensor([0.125], dtype=torch.float64)
    w = cyclo.spectral.window("hann", 64).double()
    want = float(w.sum() / w[32])
    assert abs(complex(theory.expected(x, 0.0, False, f, 64, kernel="ssca")[0]) - want) < 1e-6


def test_cms_finds_bearing_fault_harmonics():
    "Antoni's cyclic modulation spectrum: the fault rate and its harmonics, in the resonance band."
    x = cyclo.build({"seed": 0, "noise_db": -6, "sources": [{"type": "impacts", "rate": 0.008, "resonance": 0.22}]})
    pl = cyclo.cms(x.render(1 << 17), 64)
    a, prof = pl.profile("C", (0.004, 0.04), bins=900)
    found = [al for al, _ in cyclo.detect.peaks(a, prof, 0.0, min_sep=0.002)[:3]]
    assert sorted(round(al / 0.008) for al in found) == [1, 2, 3]
    assert all(abs(al / 0.008 - round(al / 0.008)) < 0.02 for al in found)


def test_cms_is_equalised_for_its_window():
    """A band's envelope sees a feature at α through the window's power response R_w(α): at 0.6
    of a bin the plain CMS's coherence is 13% low (as Buzzoni's CMSfun, validation/antoni.py, and
    ours were). Equalised, as Fast-SC's centre strip is, it is the theory's, within 0.02."""
    f0, nfft = 0.6 / 256, 256
    n = cyclo.build({"seed": 1, "noise": False, "sources": [{"type": "noise_band", "center": 0.2, "bandwidth": 0.05}]})
    x = n + n.mix(f0) * -0.5j + n.mix(-f0) * 0.5j + cyclo.awgn(0.01, seed=1)    # (1 + sin 2πf₀t)·n, in noise
    s = x.render(1 << 18)
    for equalise, lo, hi in ((True, -0.02, 0.02), (False, -0.15, -0.06)):
        pl = cyclo.cms(s, nfft, equalise=equalise)
        row = int((pl.alpha[:, 0] - f0).abs().argmin())
        f = pl.f[0].double()
        th = theory.features(x, f, False, (f0 - 1e-9, f0 + 1e-9), min_strength=0)[0]
        strong = th.S.abs() >= 0.5 * th.S.abs().max()
        d = float(pl.C[row].abs()[strong].median() - th.C.abs()[strong].median())
        assert lo < d < hi, (equalise, d)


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


def gardner_discrete(x, alpha, f, conj=False):
    """Gardner's formula for sampled trains with integer T, straight from the pulse samples — no alias
    sum, no theory code: Σ over atoms (independent sources, uncorrelated symbols) of g·g^(*)·(c/T)·
    P_d(f + α/2 − f₀)·P_d^(*)(±(f − α/2) ∓ f₀) at α = k/T (+ 2f₀ if conjugate), P_d(ν) = Σ_n p̃(n)·e^{−i2πνn}."""
    S = torch.zeros(len(f), dtype=torch.complex128)
    for a in x.atoms:
        k = (alpha - (2 * a.f0 if conj else 0.0)) * a.T
        if abs(k - round(k)) > 1e-9:
            continue
        n = torch.arange(math.floor(a.support[0]), math.ceil(a.support[1]) + 1, dtype=torch.float64)
        p = a.tf(n).to(torch.complex128)
        Pd = lambda nu: (p[None, :] * torch.exp(-2j * math.pi * nu[:, None] * n[None, :])).sum(1)
        c = x.sources[a.src].cov(a.stream, a.conj, a.stream, a.conj if conj else not a.conj)[1][0, 0]
        if conj:
            S += a.g * a.g * c / a.T * Pd(f + alpha / 2 - a.f0) * Pd(alpha / 2 - f - a.f0)
        else:
            S += abs(a.g) ** 2 * c / a.T * Pd(f + alpha / 2 - a.f0) * Pd(f - alpha / 2 - a.f0).conj()
    return S


@pytest.mark.parametrize("src", [
    {"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.02, "pulse": "rect"},
    {"type": "linear", "constellation": "ook", "rate": 0.125, "carrier": -0.1, "pulse": "half-sine"},
    {"type": "ofdm", "subcarriers": 16, "spacing": 1 / 64, "cp": 0.25, "carrier": 0.05}],
    ids=["rect-T10", "halfsine-T8", "ofdm-T80"])
def test_sampled_trains_are_gardners_discrete_formula(src):
    """At integer T every symbol is sampled at the same phase — a rect's edges land exactly on samples,
    and every alias of a slowly decaying spectrum adds coherently — so the signal is exactly a discrete
    PAM train. The theory must be Gardner's discrete formula to rounding (the truncated alias sum
    missed rect by 31 % at α = 1/T, OFDM by 4 %, the half-sine by 1e-3)."""
    x = cyclo.build({"seed": 1, "sources": [src]})
    T = x.atoms[0].T
    for conj, alphas in ((False, [0.0, 1 / T, 2 / T]), (True, [2 * x.atoms[0].f0 + k / T for k in (-1, 0, 1)])):
        for al in alphas:
            ref = gardner_discrete(x, al, GRID, conj)
            fe = theory.features(x, GRID, conj, (al - 1e-9, al + 1e-9), coherence=False, min_strength=0)
            S = fe[0].S if fe else torch.zeros_like(ref)
            assert float((S - ref).abs().max()) <= 1e-11 * max(float(ref.abs().max()), 1.0), (conj, al)


@pytest.fixture
def frequency_path(monkeypatch):
    "The theory with its sampled path switched off: Gardner's formula and the alias sum alone."
    monkeypatch.setattr(theory, "_sampled", lambda *a, **k: None)
    monkeypatch.setattr(theory, "_sampled_mean", lambda *a, **k: None)


def _plane(x, f):
    F = theory.features(x, f, True, (-1.0, 1.0), coherence=False, min_strength=0) + \
        theory.features(x, f, False, (0.0, 1.0), coherence=False, min_strength=0)
    return {(ft.conj, round(ft.alpha, 8)): ft.S for ft in F}


def _distance(A, B):
    scale = max(float(v.abs().max()) for v in B.values())
    return max(float((A.get(k, 0 * v) - v).abs().max()) for k, v in B.items()) / scale


EDGE = {"rrc": {"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.45, "rolloff": 0.35},
        "gmsk": {"type": "cpm", "index": "1/2", "shape": "gaussian", "memory": 3, "rate": 0.1, "carrier": 0.4}}


@pytest.mark.parametrize("name", EDGE)
def test_alias_terms_are_complete(name, frequency_path, monkeypatch):
    """Spectra across the Nyquist edge wrap, and a feature's two components can wrap by different
    counts: the alias set must hold every term that reaches the bands, as a brute-force square does."""
    x = cyclo.build({"seed": 1, "sources": [EDGE[name]]})
    f = torch.linspace(-0.5, 0.5, 129, dtype=torch.float64)[:-1]
    ours = _plane(x, f)
    monkeypatch.setattr(theory, "_aliases", lambda *a: {r: list(range(-6, 7)) for r in range(-12, 13)})
    monkeypatch.setattr(theory, "_band", lambda a: (-6.5, 6.5))
    assert _distance(ours, _plane(x, f)) < 2e-5


def test_two_constructions_agree():
    """Where both are exact — bandlimited pulses, carriers, I/Q image, multipath, correlated CPM
    pseudo-symbols — the frequency-domain formula and the sampled correlation are the same theory."""
    f = torch.linspace(-0.5, 0.5, 129, dtype=torch.float64)[:-1]
    for spec in [scene("qpsk-rrc") | {"channel": [{"type": "iq", "gain_db": 1.5, "phase_deg": 8},
                                                   {"type": "multipath", "delay": 3.3, "level_db": -4}]},
                 {"seed": 1, "sources": [EDGE["gmsk"]]}]:
        x = cyclo.build(spec)
        sampled = _plane(x, f)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(theory, "_sampled", lambda *a, **k: None)
            freq = _plane(x, f)
        assert _distance(sampled, freq) < 3e-5 and _distance(freq, sampled) < 3e-5


def test_hos_resists_blind_rate_jitter_off_lattice_tones_and_cochannel():
    """Canonical |h|-ordered moment_set + Dirichlet Gram projection prevents sub-bin blind rate error
    from splitting ±H aliases, subtracts off-lattice additive tones, and tracks co-channel mixtures."""
    # 1. Sub-bin perturbed rate (+4e-7 off 0.1) + off-lattice tone at -0.2 must not inflate C(4,2) or C(6,3)
    x = cyclo.build({"seed": 0, "noise_db": -15, "sources": [
        {"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05},
        {"type": "tone", "freq": -0.2, "power_db": -3},
    ]})
    x_clean = cyclo.build({"seed": 0, "noise_db": -15, "sources": [
        {"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05},
    ]})
    s = x.render(1 << 16)
    est = cyclo.cyclic_cumulants(s, 0.05, 0.1 + 4e-7, ((2, 1), (4, 0), (4, 2), (6, 3)), harmonics=0)
    for nm in ((4, 0), (4, 2), (6, 3)):
        th = theory.cyclic_cumulant(x_clean, nm[0], nm[1], (nm[0] - 2 * nm[1]) * 0.05)
        assert abs(abs(complex(est[nm][1][0])) - abs(th)) < 0.12 * max(abs(th), 1.0), (nm, est[nm][1][0], th)

    # 2. Co-channel dual-signal cumulants with extra_signals match joint theory at n = 2m
    co = cyclo.build({"seed": 7, "noise_db": -12, "sources": [
        {"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": -0.04},
        {"type": "linear", "constellation": "qpsk", "rate": 0.0625, "carrier": 0.03, "power_db": -2},
    ]})
    sc = co.render(1 << 16)
    be = cyclo.blind.estimates(sc)
    extra = [(sg["f0"], sg["rate"]) for sg in be["signals"][1:] if sg["f0"] is not None and sg["rate"]]
    c_co = cyclo.cyclic_cumulants(sc, be["f0"], be["rate"], ((4, 2), (6, 3)), harmonics=0, extra_signals=extra)
    for nm in ((4, 2), (6, 3)):
        th = theory.cyclic_cumulant(co, nm[0], nm[1], 0.0)
        assert abs(abs(complex(c_co[nm][1][0])) - abs(th)) < 0.15 * abs(th), (nm, c_co[nm][1][0], th)


def test_expected_coherence_includes_general_spectral_line_pairs():
    "theory.expected and expected_coherence include first-order line pairs at α ≠ 0 and conj=True (AM carrier at 2f₀)."
    am = cyclo.build({"seed": 6, "noise_db": -15, "sources": [
        {"type": "am", "carrier": 0.1, "bandwidth": 0.03, "index": 0.7}]})
    ec = float(theory.expected_coherence(am, 0.2, True, torch.tensor([0.0]), 128).abs()[0])
    assert ec > 0.95
    assert cyclo.blind.label(0.04, True, f0=0.40, rate=0.12, tol=1e-3) == "2f₀+2/T"
    assert cyclo.blind.label(0.9269, False, f0=0.0, rate=0.0731, tol=1e-3) == "1/T"
