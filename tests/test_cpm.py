"""Continuous-phase modulation: Laurent's decomposition, correlated pseudo-symbols, and the walk.

CPM is the one family here that is *not* linear in its symbols. These tests check that the exact
waveform equals Laurent's sum of PAM trains, that the correlated-source theory matches the
estimators, and that the correlations are what make it match."""
import math
from fractions import Fraction

import torch

import cyclo
from cyclo import theory
from cyclo.alphabets import alphabet
from cyclo.cpm import cpm
from cyclo.process import Process, source_id
from cyclo.rng import Walk
from test_theory import GRID, N, normalised_error

GMSK = {"type": "cpm", "index": "1/2", "shape": "gaussian", "bt": 0.3, "memory": 3, "rate": 0.1, "carrier": 0.05}
CASES = [GMSK,
         {"type": "cpm", "index": "1/3", "shape": "rec", "memory": 1, "rate": 0.1, "carrier": 0.05},
         {"type": "cpm", "index": "1/2", "shape": "rc", "memory": 2, "rate": 0.125, "carrier": -0.03}]


def _laurent(x, h, L, T, n0, n, key=1, seed=0):
    "Σ_K Σ_k a_{K,k}·C_K(t − kT), pseudo-symbols built from the same walk the waveform uses."
    h = Fraction(h).limit_denominator(64)
    walk = Walk(2 * h.denominator, seed, source_id(key, 0))
    t = torch.arange(n0, n0 + n, dtype=torch.float64)
    k_lo, k_hi = math.floor(n0 / T) - 3 * L - 2, math.floor((n0 + n) / T) + 1
    alpha, s0 = walk.get(k_lo - L, k_hi + 1)
    S = (s0 + torch.cumsum(alpha, 0)).double()                       # Σ_{m ≤ k}
    out = torch.zeros(n, dtype=torch.complex128)
    for a in x.atoms:
        for k in range(k_lo, k_hi + 1):
            i = k - (k_lo - L)
            ph = S[i] - sum(float(alpha[i - j]) * ((a.stream >> (j - 1)) & 1) for j in range(1, L))
            out += torch.exp(1j * math.pi * float(h) * ph) * a.tf(t - k * T)
    return out


def test_laurent_decomposition_is_exact():
    "The nonlinear CPM waveform equals Laurent's 2^{L−1} PAM trains to round-off, a billion samples in."
    for h, L, shape in [(0.5, 1, "rec"), (0.5, 3, "gaussian"), (1 / 3, 3, "rc")]:
        x = cpm(h, L, shape, 8.0, key=1, seed=0)
        for n0 in (0, 10 ** 9 + 3):
            s = x(torch.arange(n0, n0 + 300, dtype=torch.float64))
            assert float((s.abs() - 1).abs().max()) < 1e-12                 # constant envelope
            assert float((s - _laurent(x, h, L, 8.0, n0, 300)).abs().max()) < 1e-12


def test_walk_is_iid_and_consistent():
    for W in (4, 6):
        w = Walk(W, seed=2, key=5)
        a, s = w.get(0, 100_000)
        for lag in (0, 1, 2, 7):
            v = float((a[lag:] * a[:len(a) - lag]).double().mean()) if lag else float(a.double().mean())
            assert abs(v) < 0.015, (W, lag)                                  # ≈ 4.7σ at n = 1e5
        b, sb = w.get(40_000, 41_000)
        assert bool((b == a[40_000:41_000]).all()) and sb == (s + int(a[:40_000].sum())) % W


def test_cpm_matches_theory():
    "Correlated-source Gardner formula vs the TSM slice, for GMSK, CPFSK h = 1/3 and 2RC."
    for src in CASES:
        x = cyclo.build({"seed": 3, "noise_db": -10, "sources": [src]})
        assert x.exact
        s = x.render(N)
        feats = theory.features(x, GRID, False, (0.0, 0.5)) + theory.features(x, GRID, True, (-0.5, 0.5))
        for ft in sorted([f for f in feats if f.strength > 0.2], key=lambda f: -f.strength)[:6]:
            assert normalised_error(x, s, ft) < 0.15, (src, ft.label)


def test_pseudo_symbol_correlations_are_the_conjugate_features():
    """Negative control: Laurent's atoms with i.i.d. circular symbols predict no conjugate features;
    the signal has them at 2f₀ ± 1/(2T) with coherence ≈ 1, because a_{K,k}² alternates in sign."""
    x = cyclo.build({"seed": 3, "noise_db": -10, "sources": [GMSK]})
    s = x.render(N)
    ft = theory.features(x, GRID, True, (0.15 - 1e-9, 0.15 + 1e-9))[0]
    assert ft.strength > 0.9 and normalised_error(x, s, ft) < 0.15
    iid = Process(x.fn, x.atoms, {k: alphabet("qpsk") for k in x.sources}, x.tones, x.noise)
    assert theory.features(iid, GRID, True, (-0.5, 0.5)) == []
    no = cyclo.scf_slice(s, 0.15, 256, conj=True)[2]
    assert float(no.abs().max()) > 0.8                                      # what i.i.d. theory denies


def test_cpm_index_one_third_has_no_conjugate_features():
    "cos 2πh ≠ −1: the whole past randomises a_k², so conjugate features vanish."
    x = cyclo.build({"seed": 3, "noise_db": -10, "sources": [CASES[1]]})
    assert theory.features(x, GRID, True, (-1, 1)) == []


def test_msk_two_ways():
    """MSK as CPM (h = ½, 1REC: one Laurent pulse, correlated pseudo-symbols) and as OQPSK with
    half-sine pulses (two independent BPSK rails) are the same signal statistically. Agreement to
    1e-3 (2e-6 on the main features) also pins down the numeric pulse spectra this theory runs on."""
    a = cyclo.build({"seed": 0, "sources": [{"type": "cpm", "index": "1/2", "shape": "rec", "memory": 1,
                                              "rate": 0.1, "carrier": 0.05}]})
    b = cyclo.build({"seed": 0, "sources": [{"type": "offset", "rate": 0.1, "carrier": 0.05}]})
    for conj in (False, True):
        fa = [f for f in theory.features(a, GRID, conj, (-0.5, 0.5)) if f.strength > 0.01]
        fb = [f for f in theory.features(b, GRID, conj, (-0.5, 0.5)) if f.strength > 0.01]
        assert [round(f.alpha, 6) for f in fa] == [round(f.alpha, 6) for f in fb]
        for u, v in zip(fa, fb):
            assert float((u.S.abs() - v.S.abs()).abs().max()) < 1e-3 * float(v.S.abs().max()), u.label
