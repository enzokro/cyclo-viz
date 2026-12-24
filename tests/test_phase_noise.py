"""Oscillator phase noise: a Wiener phase, Lorentzian smoothing, and what it erases."""
import math

import pytest
import torch

import cyclo
from cyclo import theory
from cyclo.rng import Wiener
from test_theory import GRID, N, expected, normalised_error

LW = 1e-2
SIG = [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05},
       {"type": "tone", "freq": -0.2, "power_db": -3}]
PN = {"type": "phase_noise", "linewidth": LW}
ECHO = {"type": "multipath", "delay": 40, "level_db": -3}


def test_wiener_phase():
    "Increments of variance 2πβ|τ|, so E[e^{iΔφ}] = e^{−πβ|τ|}; one path, any window, any depth."
    w = Wiener(2 * math.pi * LW, seed=1, key=3)
    W = w.at(torch.arange(0, 200_000, dtype=torch.float64))
    for tau in (1, 10, 100):
        d = W[tau:] - W[:-tau]
        assert abs(float(d.var()) / (w.var * tau) - 1) < 0.03
        assert abs(float(torch.cos(d).mean()) - math.exp(-math.pi * LW * tau)) < 0.01
    assert float((w.at(torch.arange(5000, 6000, dtype=torch.float64)) - W[5000:6000]).abs().max()) == 0
    assert torch.isfinite(w.at(torch.tensor([1e10, 1e10 + 1], dtype=torch.float64))).all()


def test_dissolved_line_is_the_discrete_lorentzian():
    "A tone under phase noise has the PSD of e^{−πβ|k|}: (1 − ρ²)/(1 − 2ρcos 2π(f − f₀) + ρ²)."
    x = cyclo.build({"seed": 3, "sources": [{"type": "tone", "freq": -0.2, "power_db": 0}], "channel": [PN]})
    rho = math.exp(-math.pi * LW)
    f = torch.linspace(-0.5, 0.5, 2001, dtype=torch.float64)
    exact = (1 - rho ** 2) / (1 - 2 * rho * torch.cos(2 * math.pi * (f + 0.2)) + rho ** 2)
    assert float(((theory.psd(x, f) - exact) / exact).abs().max()) < 1e-10
    assert theory.lines(x) == []                                        # no longer a sine wave


@pytest.mark.parametrize("src", [SIG[0], {"type": "linear", "constellation": "qpsk", "rate": 0.0731, "carrier": -0.1,
                                          "pulse": "rect"},
                                 {"type": "cpm", "index": "1/2", "shape": "gaussian", "memory": 3, "rate": 0.1}])
def test_smoothing_is_wiener_khinchin(src):
    """Independent route: phase noise multiplies the discrete autocorrelation by e^{−πβ|k|}. The
    theory's near-zone convolution plus far-field alias series must agree with it."""
    x0 = cyclo.build({"seed": 1, "sources": [src]})
    x = cyclo.build({"seed": 1, "sources": [src], "channel": [PN]})
    n = 1 << 14
    g = torch.arange(n, dtype=torch.float64) / n - 0.5
    R = torch.fft.ifft(torch.fft.ifftshift(theory.psd(x0, g)))
    k = torch.fft.fftfreq(n, d=1.0 / n, dtype=torch.float64)
    S = torch.fft.fftshift(torch.fft.fft(R * torch.exp(-math.pi * LW * k.abs()))).real
    assert float((theory.psd(x, g) - S).abs().max() / S.max()) < 1e-4


@pytest.mark.parametrize("after", [[], [ECHO]], ids=["alone", "then-multipath"])
def test_phase_noise_matches_estimates(after):
    """The estimates follow the theory, PSD and 1/T feature, and refute both the theory without
    phase noise and the theory with the echo applied *before* it (order matters: the echo's
    notches stay sharp)."""
    spec = {"seed": 3, "noise_db": -10, "sources": SIG, "channel": [PN] + after}
    x = cyclo.build(spec)
    assert x.exact
    s = x.render(N)
    f, S = cyclo.psd(s, 256)
    E = expected(x, 0.0, False, f, 256).real
    assert float(((S.double() - E) / E).abs().max()) < 0.12
    ft = theory.features(x, GRID, False, (0.1 - 1e-9, 0.1 + 1e-9))[0]
    assert normalised_error(x, s, ft) < 0.15
    clean = cyclo.build({**spec, "channel": after})
    assert normalised_error(clean, s, theory.features(clean, GRID, False, (0.1 - 1e-9, 0.1 + 1e-9))[0]) > 0.3
    if after:
        swapped = cyclo.build({**spec, "channel": after + [PN]})
        assert normalised_error(swapped, s, theory.features(swapped, GRID, False, (0.1 - 1e-9, 0.1 + 1e-9))[0]) > 0.2


def test_conjugate_features_vanish_in_the_long_run():
    """Theory (fraction of time, infinite record) has no conjugate features at all. A record that
    wanders by many radians agrees; one much shorter than 1/(2πβ) still shows the BPSK feature."""
    x = cyclo.build({"seed": 3, "noise_db": -10, "sources": SIG[:1], "channel": [PN]})
    assert theory.features(x, GRID, True, (-0.5, 0.5)) == []
    assert float(cyclo.scf_slice(x.render(N), 0.1, 256, conj=True)[2].abs().max()) < 0.15
    slow = cyclo.build({"seed": 3, "noise_db": -10, "sources": SIG[:1],
                        "channel": [{"type": "phase_noise", "linewidth": 1e-7}]})
    assert float(cyclo.scf_slice(slow.render(1 << 16), 0.1, 256, conj=True)[2].abs().max()) > 0.5


def test_two_oscillators_add_their_linewidths():
    """Two phase-noise ops are two independent oscillators, back to back one stage: the tone's
    autocorrelation decays as e^{−π(β₁+β₂)|k|}. Measured on the signal, not on the theory."""
    x = cyclo.build({"seed": 3, "sources": [SIG[1]], "channel": [PN, {"type": "phase_noise", "linewidth": 1e-3}]})
    assert x.exact
    s = x.render(1 << 18).to(torch.complex128)
    n = 1 << 14
    R = torch.fft.ifft(torch.fft.ifftshift(theory.psd(x, torch.arange(n, dtype=torch.float64) / n - 0.5)))
    for k in (5, 20):                                                  # ρ ≈ 0.84, 0.50: std ≲ 2 %
        assert abs(float((s[k:] * s[:-k].conj()).mean().abs()) / float(R[k].abs()) - 1) < 0.05


def test_what_the_theory_does_not_claim():
    """A warped Wiener phase, two stages with a filter between, or one oscillator applied twice
    (the same path rescaled) are marked inexact."""
    x = cyclo.build({"seed": 0, "sources": SIG[:1], "channel": [PN, {"type": "wobble", "depth_pct": 1, "period": 500}]})
    assert not x.exact
    y = cyclo.build({"seed": 0, "sources": SIG[:1], "channel": [PN, ECHO, {"type": "phase_noise", "linewidth": 1e-3}]})
    assert not y.exact
    z = cyclo.build({"seed": 0, "sources": SIG[:1]}).phase_noise(1e-2, seed=0).phase_noise(1e-3, seed=0)
    assert not z.exact


def test_phase_noise_cyclic_cumulants_and_alias_zero():
    """Phase noise erases every non-conjugate-balanced cumulant (n ≠ 2m) in the infinite-time limit,
    leaves zero-lag C(n, n/2) invariant when no filter follows, and returns None after a post-filter
    or at non-zero lags. Also `alias=0` omits the discrete-time Lorentzian tail aliases."""
    x = cyclo.build({"seed": 3, "sources": SIG[:1], "channel": [PN]})
    clean = cyclo.build({"seed": 3, "sources": SIG[:1]})
    assert theory.cyclic_cumulant(x, 4, 0, 0.2) == 0j
    assert theory.cyclic_cumulant(x, 2, 0, 0.1) == 0j
    assert theory.cyclic_cumulant(x, 4, 2, 0.0) == pytest.approx(theory.cyclic_cumulant(clean, 4, 2, 0.0))
    assert theory.cyclic_cumulant(x, 4, 2, 0.0, taus=(0, 1, 0, -1)) is None
    with_echo = cyclo.build({"seed": 3, "sources": SIG[:1], "channel": [PN, ECHO]})
    assert theory.cyclic_cumulant(with_echo, 4, 2, 0.0) is None
    f = torch.linspace(-0.5, 0.5, 129, dtype=torch.float64)[:-1]
    assert float((theory.psd(x, f, alias=1) - theory.psd(x, f, alias=0)).min()) > 0.0
