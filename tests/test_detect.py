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


@pytest.mark.parametrize("conj", [False, True])
def test_padded_null_is_the_same_function_of_alpha(conj):
    """With the SSCA's α sampled twice as finely, the null variance is the same smooth function:
    equal on the shared grid lines, and the statistic between them still Exp(1)."""
    s = torch.randn(1 << 15, dtype=torch.complex64, generator=torch.Generator().manual_seed(2))
    N = 1 << 14
    V1, V2 = null_variance(s, 64, N, conj), null_variance(s, 64, N, conj, pad=2)
    assert torch.allclose(V2[::2], V1, rtol=1e-4)
    pl = cyclo.ssca(s, 64, conj=conj, N=N, pad=2)
    T = (pl.S.abs() ** 2 / V2)[1::2]                  # the cells between the unpadded grid lines
    m = (pl.alpha[1::2].abs() > 0.002) & (pl.alpha[1::2].abs() < 0.97)
    assert float(T[m].mean()) == pytest.approx(1.0, abs=0.03)


def test_padding_recovers_a_cycle_frequency_between_grid_lines():
    """A rate half a cell off the SSCA's grid is seen through the time window's scalloping: its
    statistic |S|²/V is ~1.5 dB low at pad 1, and back at pad 2 (as the search uses)."""
    N, ratios = 1 << 15, []
    rate = (round(0.1 * N) - 0.5) / N
    for seed in range(3):
        x = cyclo.build({"seed": seed, "noise_db": 10, "sources": [{"type": "linear", "constellation": "bpsk",
                                                                     "rate": rate, "pulse": "rrc"}]})
        s = x.render(N + 64)
        best = []
        for pad in (1, 2):
            pl = cyclo.ssca(s, 64, pad=pad)
            T = pl.S.abs() ** 2 / null_variance(s, 64, N, False, pad=pad)
            best.append(float(T[(pl.alpha - rate).abs() < 1 / N].max()))
        ratios.append(best[1] / best[0])
    assert sum(ratios) / len(ratios) > 1.25, ratios


@pytest.mark.parametrize("pad", [1, 2])
def test_the_null_holds_beside_a_stopband(pad):
    """A band-limited record (an FFT mask, as `blind` cuts the band out: 100 dB down outside) puts
    most cells' second component in the stopband. Their null variance stays right, or errs safe by
    ~10% near the edge, down to 10⁻⁶ of the largest (below it, the floor), and nothing is found."""
    N = 1 << 15
    keep = ((torch.fft.fftfreq(N) > -0.034) & (torch.fft.fftfreq(N) < 0.132)).to(torch.complex64)
    s = torch.fft.ifft(torch.fft.fft(torch.randn(N, dtype=torch.complex64, generator=torch.Generator().manual_seed(7))) * keep)
    pl = cyclo.ssca(s, 64, pad=pad)
    V = null_variance(s, 64, int(pl.dt), False, pad=pad)
    r = V / V.max()
    T = pl.S.abs() ** 2 / V.clamp(min=1e-30)
    for lo, hi in ((1e-6, 1e-4), (1e-4, 1e-2)):
        m = (r >= lo) & (r < hi) & (pl.alpha.abs() > 0.002)
        assert 0.8 <= float(T[m].mean()) <= 1.1, (lo, hi, float(T[m].mean()))
    for conj in (False, True):
        assert cyclo.search(s, 64, conj=conj, pad=pad)[0] == []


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
    [{"type": "linear", "constellation": "bpsk", "rate": 0.125, "carrier": 0.4, "rolloff": 0.5}],
    [{"type": "impacts", "rate": 0.0167, "damping": 0.003, "jitter": 0.08, "spread": 0.47}],
    [{"type": "impacts", "rate": 0.001, "resonance": 0.02, "damping": 0.022, "jitter": 0.054}],
], ids=["bpsk", "msk", "cochannel", "band-at-nyquist", "impulsive", "few-events"])
def test_detections_are_exactly_the_strong_theoretical_features(spec):
    """Everything found is real and explained, and every strong feature is found. 'impulsive':
    jittered impacts ringing a narrow resonance, at high SNR, have a fourth cumulant that a
    Gaussian null ignores — 20 false alarms at |C| ≈ 0.19, until the excess is measured.
    'few-events': 65 impacts in the record, so every cell sums a few dozen bursts and the
    record-wide statistic is heavy-tailed everywhere — 20 false alarms at |C| ≈ 0.4 between the
    harmonics, fading as N grows, until each peak must be the same in every part of the record."""
    x = cyclo.build({"seed": 4, "noise_db": -19 if spec[0]["type"] == "impacts" else -6, "sources": spec})
    s = x.render(1 << 16)
    for conj in (False, True):
        dets, *_ = cyclo.search(s, 64, conj=conj)
        truth = [ft for ft in theory.features(x, GRID, conj, (-0.98, 0.98) if conj else (5e-4, 0.98))]
        tol = 3 / (1 << 15)
        for d in dets:                                  # everything found is real, and explained:
            t = min(truth, key=lambda t: abs(d.alpha - t.alpha))   # a theory near-zero is not a match
            assert abs(d.alpha - t.alpha) < tol and t.strength > 0.3 * d.strength, (conj, d, t.strength)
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


def test_no_copies_from_the_nyquist_edge():
    """A band that reaches ½ leaks into cells whose second component wraps: they would book its
    conjugate features one unit low (2f₀ = 0.8 again at −0.2, coherence 0.5). Only the features."""
    x = cyclo.build({"seed": 5, "noise_db": -10, "sources": [{"type": "linear", "constellation": "bpsk",
                                                               "rate": 0.125, "carrier": 0.4, "rolloff": 0.5}]})
    dets, *_ = cyclo.search(x.render((1 << 16) + 256), 64, conj=True)
    assert sorted(round(d.alpha, 4) for d in dets) == [0.675, 0.8, 0.925]
