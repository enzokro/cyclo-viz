"Primitives: pulses are Fourier pairs, statistics are exact, signals are functions of time."
import math

import pytest
import torch

import cyclo
from cyclo.hos import partitions
from cyclo.pulses import (Gaussian, HalfSine, RaisedCosine, Rect, Resonance, RootRaisedCosine,
                          Spread, Subcarrier)
from cyclo.signals import m_sequence

PULSES = [Rect(10.0), RootRaisedCosine(10.0, 0.35), RootRaisedCosine(7.3, 0.0, 16), RaisedCosine(8.0, 0.5),
          HalfSine(12.0), Gaussian(10.0, 0.3), Resonance(100.0, 0.2, 0.02),
          Spread(RootRaisedCosine(4.0, 0.5), m_sequence(7)), Subcarrier(64.0, 16.0, 3 / 64)]


@pytest.mark.parametrize("p", PULSES, ids=lambda p: type(p).__name__)
def test_pulse_energy_is_T(p):
    t = torch.arange(p.lo, p.hi, 0.01, dtype=torch.float64)
    E = float((p.time(t).abs() ** 2).sum() * 0.01)
    assert E == pytest.approx(p.T, rel=0.01)


@pytest.mark.parametrize("p", PULSES, ids=lambda p: type(p).__name__)
def test_pulse_time_and_freq_are_a_fourier_pair(p):
    dt = 0.02
    t = torch.arange(p.lo, p.hi, dt, dtype=torch.float64)
    f = torch.linspace(-0.4, 0.4, 41, dtype=torch.float64)
    numeric = (p.time(t)[None, :] * torch.exp(-2j * math.pi * f[:, None] * t[None, :])).sum(1) * dt
    exact = p.freq(f)
    # 4%: a sinc truncated at ±16 symbols has ~3% Gibbs ripple at its band edge — that is real
    assert float((numeric - exact).abs().max()) < 0.04 * float(exact.abs().max())


def test_bell_numbers():
    assert [len(partitions(n)) for n in range(1, 7)] == [1, 2, 5, 15, 52, 203]


@pytest.mark.parametrize("name,c40,c42,c63", [("bpsk", -2, -2, 16), ("qpsk", -1, -1, 4), ("8psk", 0, -1, 4),
                                              ("16qam", -0.68, -0.68, 2.08), ("gaussian", 0, 0, 0)])
def test_symbol_cumulants_match_literature(name, c40, c42, c63):
    a = cyclo.alphabet(name)
    assert a.cumulant(4, 0).real == pytest.approx(c40, abs=1e-6)
    assert a.cumulant(4, 2).real == pytest.approx(c42, abs=1e-6)
    assert a.cumulant(6, 3).real == pytest.approx(c63, abs=1e-6)
    assert a.var == pytest.approx(1.0)


def test_constellation_statistics_are_exact():
    "Exact zeros must be exactly zero (a float32 angle once gave BPSK a 1e-8 mean — phantom lines)."
    assert cyclo.alphabet("bpsk").mean == 0 and cyclo.alphabet("qpsk").pvar == 0 and cyclo.alphabet("8psk").mean == 0
    assert cyclo.alphabet("bpsk").pvar == 1


@pytest.mark.parametrize("L", [7, 15, 31, 63, 127, 255])
def test_m_sequences_are_maximal(L):
    c = m_sequence(L)
    assert len(c) == L and float(c.sum()) == -1.0                     # balance: one more −1 than +1
    ac = [float((c * torch.roll(c, s)).sum()) for s in range(1, L)]
    assert all(v == -1.0 for v in ac)                                 # two-valued autocorrelation


SPECS = [
    {"sources": [{"type": "linear", "constellation": "qpsk", "rate": 0.0731, "carrier": 0.11}]},
    {"sources": [{"type": "offset", "rate": 0.1}]},
    {"sources": [{"type": "ofdm"}]},
    {"sources": [{"type": "dsss"}]},
    {"sources": [{"type": "am"}]},
    {"sources": [{"type": "impacts"}]},
    {"sources": [{"type": "linear"}], "channel": [{"type": "wobble"}, {"type": "multipath"}]},
]


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s["sources"][0]["type"])
def test_a_signal_is_a_function_of_absolute_time(spec):
    "Any window of the infinite series renders identically, whatever order windows are drawn in."
    x = cyclo.build(dict(spec, seed=5, noise_db=-20))
    whole = x.render(6000, n0=10_000)
    parts = torch.cat([x.render(2500, n0=10_000 + 3500), x.render(3500, n0=10_000)][::-1])
    assert torch.allclose(whole, parts, atol=1e-5)
    far = x.render(64, n0=10_000_000_000)                             # deep into the series …
    t = torch.arange(10_000_000_000, 10_000_000_064, dtype=torch.float64)
    assert torch.allclose(far, x(t).to(torch.complex64), atol=1e-5)   # … still exactly the function


@pytest.mark.parametrize("spec", SPECS[:-1], ids=lambda s: s["sources"][0]["type"])
def test_power_is_normalised(spec):
    x = cyclo.build(dict(spec, seed=1))
    s = x.render(1 << 17)
    assert float((s.abs() ** 2).mean()) == pytest.approx(1.0, rel=0.06)


@pytest.mark.parametrize("n0", [0, 10 ** 10])
def test_msk_has_constant_envelope(n0):
    "Exact constant envelope — also ten billion samples in, which needs float64 pulse timing."
    s = cyclo.build({"seed": 0, "sources": [{"type": "offset", "rate": 0.0917, "carrier": 0.02}]}).render(5000, n0)
    assert float((s.abs() - 1).abs().max()) < 1e-6


def test_estimators_state_their_limits():
    """A record shorter than one frame is refused in words (it once surfaced as 'math domain error'),
    and any complex dtype is accepted (complex128 once crashed FAM's accumulation)."""
    short = torch.randn(50, dtype=torch.complex64)
    for fn in (lambda v: cyclo.psd(v, 256), lambda v: cyclo.scf_slice(v, 0.1, 256), lambda v: cyclo.fam(v, 64),
               lambda v: cyclo.ssca(v, 64), lambda v: cyclo.fast_sc(v, 128), lambda v: cyclo.cms(v, 128),
               lambda v: cyclo.search(v, 64)):
        with pytest.raises(ValueError, match="samples"):
            fn(short)
    x = torch.randn(1 << 14, dtype=torch.complex128, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(cyclo.fam(x, 32).C, cyclo.fam(x.to(torch.complex64), 32).C)


def test_numeric_spectra_match_closed_forms():
    """The theory's spectra of generated pulses (Laurent's, truncated RRCs) come from numeric_ft. On
    a pulse with an exact closed form, the half-sine, it must agree to 1e-4 within its table (3e-5
    measured; without the Richardson step 3e-4), whatever T."""
    from cyclo.pulses import HalfSine, numeric_ft
    for T in (10.0, 13.7):
        p = HalfSine(T)
        f = torch.linspace(-0.9 * 32 / T, 0.9 * 32 / T, 4001, dtype=torch.float64)
        ex = p.freq(f)
        assert float((numeric_ft(p)(f) - ex).abs().max() / ex.abs().max()) < 1e-4, T


def test_frequency_smoothing_matches_theory():
    """scf_fsm, the cyclic periodogram smoothed over Δf: unit white noise reads 1 within 2%, and
    rect BPSK's 1/T feature reads the theory within 0.3 dB in its band (Δf = 1/256 is far finer
    than the feature's sinc² shape), its coherence never above 1."""
    g = torch.Generator().manual_seed(4)
    w = torch.complex(torch.randn(1 << 16, generator=g), torch.randn(1 << 16, generator=g)) / math.sqrt(2)
    f, S, C = cyclo.scf_fsm(w, 0.0, df=1 / 256)
    assert abs(float(S.real.median()) - 1) < 0.02
    x = cyclo.build({"seed": 2, "noise_db": -10, "sources": [{"type": "linear", "constellation": "bpsk",
                                                               "rate": 0.1, "carrier": 0.05, "pulse": "rect"}]})
    f, S, C = cyclo.scf_fsm(x.render(1 << 16), 0.1, df=1 / 256)
    th = cyclo.theory.features(x, f.double(), False, (0.1 - 1e-9, 0.1 + 1e-9), min_strength=0)[0].S.abs()
    band = th > 0.5 * th.max()
    assert abs(10 * math.log10(float((S.abs()[band] / th[band]).median()))) < 0.3
    assert float(C.abs().max()) <= 1.0 + 1e-6


def test_time_varying_autocorrelation_is_synthesised_from_the_cyclic_one():
    """tv_autocorr is the Fourier series R(t, τ) = Σ_α R^α(τ)·e^{i2παt}. For x = a(t)·cos(2πf₀t)
    with white a, R(t, 0) = cos²(2πf₀t): cycle frequencies 0 and ±2f₀ (1/2, 1/4, 1/4)."""
    g = torch.Generator().manual_seed(5)
    n = 1 << 17
    t = torch.arange(n, dtype=torch.float64)
    x = (torch.randn(n, generator=g, dtype=torch.float64) * torch.cos(2 * math.pi * 0.05 * t)).to(torch.complex64)
    alphas = [-0.1, 0.0, 0.1]
    R = cyclo.cyclic_autocorrelation(x, alphas, torch.tensor([0]))
    tt = torch.arange(40, dtype=torch.float64)
    synth = cyclo.tv_autocorr(R, alphas, torch.tensor([0]), tt)[:, 0].real
    assert torch.allclose(synth.double(), torch.cos(2 * math.pi * 0.05 * tt) ** 2, atol=0.02)


def test_streaming_probe_and_caf_match_batch():
    "ProbeStream and CAFStream match batch subband_probe and interior CAF across irregular chunks."
    x = cyclo.build({"seed": 3, "noise_db": -10, "sources": [
        {"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05}]}).render(1 << 14, n0=4096)
    chunks = (100, 333, 1024, 2500, 4096, len(x))
    for conj, f1, f2 in ((False, 0.1, 0.0), (True, 0.1, 0.0)):
        zb, mb = cyclo.subband_probe(x, f1, f2, nchan=128, hop=64, conj=conj, n0=4096)
        ps = cyclo.ProbeStream(f1, f2, nchan=128, hop=64, conj=conj)
        pos, last = 0, None
        for sz in chunks:
            if pos >= len(x):
                break
            res = ps.push(x[pos:pos + sz], 4096 + pos)
            if res is not None:
                last = res
            pos += sz
        assert last is not None and last[2] == len(zb) and abs(last[1] - complex(mb[-1])) < 1e-5
    taus = torch.arange(-8, 9)
    alphas = [-0.1, 0.0, 0.1]
    for conj in (False, True):
        cs = cyclo.CAFStream(alphas, taus, conj=conj)
        pos, last = 0, None
        for sz in (12, 55, 777, 3000, 5000, len(x)):
            if pos >= len(x):
                break
            res = cs.push(x[pos:pos + sz], 4096 + pos)
            if res is not None:
                last = res
            pos += sz
        assert last is not None
        R_s, cnt = last
        tmax = 8
        n = len(x) - 2 * tmax
        assert cnt == n
        E = cyclo.caf.exp_matrix(alphas, n, 4096 + tmax, x.device)
        y = x[tmax:tmax + n] if conj else x[tmax:tmax + n].conj()
        Z = torch.stack([x[tmax + int(t):tmax + n + int(t)] * y for t in taus.tolist()], 1)
        sym = cyclo._util.cis_cycles(-torch.tensor(alphas, dtype=torch.float64)[:, None] * taus.double()[None, :] / 2)
        R_ref = (E @ Z) * sym.to(torch.complex64) / n
        assert torch.allclose(R_s, R_ref, atol=1e-5, rtol=1e-4), conj


def test_defensive_limits_and_short_records():
    "Invalid parameters raise ValueError; short records and precomputed planes work without crashing."
    p = cyclo.build({"seed": 0, "sources": [{"type": "linear", "rate": 0.1}]})
    with pytest.raises(ValueError, match="positive"):
        p.timescale(-1.0)
    with pytest.raises(ValueError, match="positive"):
        p.vibrate(0.1, 0.0)
    short = torch.randn(256, dtype=torch.complex64, generator=torch.Generator().manual_seed(0))
    with pytest.raises(ValueError, match="multiple of 4"):
        cyclo.fam(short, 6)
    with pytest.raises(ValueError, match="strictly less"):
        cyclo.cyclic_autocorrelation(short, [0.0], [256])
    pl = cyclo.ssca(short, 32)
    dets, *_ = cyclo.search(short, 64, plane=pl)       # derives nchan=32 from plane
    assert isinstance(dets, list)
    assert isinstance(cyclo.find_lines(short[:64]), list)


def test_fam_blocks_streams_as_generator():
    "CY-09: _fam_blocks yields channel-pair blocks lazily as a generator rather than materialising all blocks."
    import inspect
    x = cyclo.build({"seed": 1, "noise_db": -10, "sources": [{"type": "linear", "rate": 0.1}]}).render(1 << 13)
    meta, blocks = cyclo.scf._fam_blocks(x, 32, False, None, "hann", "hamming", 0, block=64, pad=1)
    assert inspect.isgenerator(blocks)
    count = sum(1 for _ in blocks)
    assert count >= 4 and meta["P"] > 0


def test_estimator_registry_and_contract():
    "CY-19: estimators share the registry contract, typed outputs, float64 axes, and legacy deprecation warnings."
    import warnings
    x = cyclo.build({"seed": 2, "noise_db": -10, "sources": [{"type": "linear", "rate": 0.1, "carrier": 0.05}]}).render(1 << 13)
    for name in ("psd", "scf_slice", "scf_fsm", "fam", "ssca", "cms", "fast-sc", "search",
                 "cyclic_mean", "cyclic_autocorrelation", "cyclic_cumulants"):
        assert name in cyclo.ESTIMATORS
    sp = cyclo.psd(x, 128)
    assert isinstance(sp, cyclo.Spectrum) and sp.f.dtype == torch.float64
    sl = cyclo.scf_slice(x, 0.1, 128)
    assert isinstance(sl, cyclo.Slice) and sl.f.dtype == torch.float64
    pl = cyclo.fam(x, 32, pad=1)
    assert isinstance(pl, cyclo.Plane) and pl.alpha.dtype == torch.float64 and pl.f.dtype == torch.float64
    sr = cyclo.search(x, 32, pad=1)
    assert isinstance(sr, cyclo.SearchResult) and sr.alpha.dtype == torch.float64
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", DeprecationWarning)
        sp_alias = cyclo.psd(x, nfft=128)
        assert any(issubclass(w.category, DeprecationWarning) for w in rec)
        assert torch.allclose(sp.S, sp_alias.S)
