"Blind detection: a calibrated null, and the right cycle frequencies."
import pytest
import torch

import cyclo
from cyclo import theory
from cyclo.detect import null_variance

GRID = torch.linspace(-0.5, 0.5, 257, dtype=torch.float64)[:-1]


@pytest.mark.parametrize("conj", [False, True])
@pytest.mark.parametrize("kind", ["white", "band"])
def test_standardised_statistic_is_exp1_under_h0(kind, conj):
    if kind == "white":
        s = torch.randn(1 << 16, dtype=torch.complex64, generator=torch.Generator().manual_seed(1))
    else:
        s = cyclo.build({"seed": 1, "noise_db": -20, "sources": [{"type": "noise_band", "center": 0.1, "bandwidth": 0.3}]}).render(1 << 16)
    pl = cyclo.ssca(s, 64, conj=conj)
    V = null_variance(s, 64, pl.S.shape[0], conj)
    T = (pl.S.abs() ** 2 / V.clamp(min=1e-6 * float(V.max())))
    m = (pl.alpha.abs() > 0.002) & (pl.alpha.abs() < 0.97)
    T = T[m]
    assert float(T.mean()) == pytest.approx(1.0, abs=0.03)
    assert float((T > 9.21).float().mean()) == pytest.approx(1e-4, rel=0.35)


@pytest.mark.parametrize("seed", range(4))
def test_no_false_alarms_on_stationary_signals(seed):
    for src in ({"type": "noise_band", "center": -0.1, "bandwidth": 0.4}, {"type": "linear", "constellation": "qpsk", "rate": 0.125}):
        s = cyclo.build({"seed": seed, "noise_db": -10, "sources": [src]}).render(1 << 16)
        dets, *_ = cyclo.search(s, 64, conj=True)
        assert dets == [], src
        if src["type"] == "noise_band":
            assert cyclo.search(s, 64, conj=False)[0] == []


@pytest.mark.parametrize("spec", [
    [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05}],
    [{"type": "offset", "rate": 0.08, "carrier": -0.04}],
    [{"type": "linear", "constellation": "bpsk", "rate": 0.1}, {"type": "linear", "constellation": "qpsk", "rate": 0.0731, "carrier": 0.03}],
], ids=["bpsk", "msk", "cochannel"])
def test_detections_are_exactly_the_strong_theoretical_features(spec):
    x = cyclo.build({"seed": 4, "noise_db": -6, "sources": spec})
    s = x.render(1 << 16)
    for conj in (False, True):
        dets, *_ = cyclo.search(s, 64, conj=conj)
        truth = [ft for ft in theory.features(x, GRID, conj, (-0.98, 0.98) if conj else (0.002, 0.98))]
        tol = 3 / (1 << 15)
        for d in dets:                                  # everything found is real …
            assert min(abs(d.alpha - t.alpha) for t in truth) < tol, (conj, d)
        for t in truth:                                 # … and every strong feature is found
            if t.strength > 0.6:
                assert any(abs(d.alpha - t.alpha) < tol for d in dets), (conj, t.label)


def test_spread_spectrum_below_the_noise_floor():
    "A DSSS signal 14 dB under the noise is all but invisible in the PSD, but not in the cycle domain."
    x = cyclo.build({"seed": 0, "noise_db": 0, "sources": [{"type": "dsss", "chip_rate": 0.25, "code_length": 31, "power_db": -14}]})
    s = x.render(1 << 17)
    f, S = cyclo.psd(s, 256)
    assert float(S.max() / S.median()) < 1.5                    # PSD: barely a ripple
    dets, *_ = cyclo.search(s, 64)
    code_rate = 0.25 / 31
    assert any(abs(d.alpha / code_rate - round(d.alpha / code_rate)) < 0.01 for d in dets)
