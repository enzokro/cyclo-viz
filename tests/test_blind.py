"""Blind carrier and symbol-rate estimation, and the fingerprint built on them.

The bound that matters: a sine wave extracted over N samples at a frequency error Δα keeps
|sinc(N·Δα)| ≈ 1 − (πNΔα)²/6 of its amplitude. The fingerprint's worst cycle frequency is
6f₀ ± 2/T (C(6,0) at the second harmonic), whose error is 6Δf₀ + 2Δ(1/T); keeping it under 1%
attenuation needs N·(6|Δf₀| + 2|Δr|) < 0.078."""
import itertools
import math

import pytest
import torch

import cyclo
from cyclo import blind, theory

N = 1 << 17
ORDER = {"bpsk": 2, "qpsk": 4, "8psk": 8, "16qam": 4}            # lowest n with E[aⁿ] ≠ 0


def linear(constellation, pulse, carrier, seed=5, rate=0.1):
    return cyclo.build({"seed": seed, "noise_db": -10, "sources": [{"type": "linear", "constellation": constellation,
                                                                     "rate": rate, "carrier": carrier, "pulse": pulse}]})


@pytest.mark.parametrize("c,pulse,f0", list(itertools.product(ORDER, ["rrc", "rect"], [0.0, 0.05, -0.13, 0.21])))
def test_blind_estimates_are_far_finer_than_one_over_N(c, pulse, f0):
    s = linear(c, pulse, f0).render(N)
    rate = blind.estimate_rate(s)
    f0_hat, n = blind.estimate_carrier(s)
    assert n == ORDER[c]
    err = N * (6 * abs(f0_hat - f0) + 2 * abs(rate - 0.1))
    assert err < 0.078, (rate, f0_hat, err)                    # ≤ 1% loss at 6f₀ ± 2/T
    assert abs(math.sin(math.pi * err) / (math.pi * err) if err else 1.0) > 0.99


@pytest.mark.parametrize("c,pulse", [("bpsk", "rect"), ("qpsk", "rrc"), ("16qam", "rrc"), ("qpsk", "half-sine")])
def test_blind_cumulants_match_theory(c, pulse):
    "Every harmonic k = −2…2, measured blind, against theory at the TRUE cycle frequencies."
    x = cyclo.build({"seed": 2, "noise_db": -10, "sources": [{"type": "linear", "constellation": c, "rate": 0.1,
                                                               "carrier": 0.03, "pulse": pulse}]})
    out = blind.blind_cumulants(x.render(N), orders=((4, 0), (4, 2), (6, 3)), harmonics=2)
    assert out["order"] == ORDER[c]
    for (n, m), (_, V) in out["cumulants"].items():
        for i, k in enumerate(range(-2, 3)):
            th = theory.cyclic_cumulant(x, n, m, (n - 2 * m) * 0.03 + k * 0.1)
            assert abs(abs(complex(V[i])) - abs(th)) < 0.06 * max(abs(th), 1) + 0.03, (c, n, m, k)


def test_rate_precision_is_what_keeps_the_harmonics():
    """Negative control: the same signal with the rate off by 1/N. The k = ±2 harmonics are then
    extracted 2/N off frequency (|sinc(2)| = 0) and collapse, while blind ones match theory."""
    x = cyclo.build({"seed": 2, "noise_db": -10, "sources": [{"type": "linear", "constellation": "qpsk", "rate": 0.1,
                                                               "carrier": 0.03, "pulse": "half-sine"}]})
    s = x.render(N)
    out = blind.blind_cumulants(s, orders=((4, 0), (6, 3)), harmonics=2)
    off = cyclo.cyclic_cumulants(s, out["f0"], out["rate"] + 1 / N, ((4, 0), (6, 3)), harmonics=2)
    for key in ((4, 0), (6, 3)):
        n, m = key
        for i, k in ((0, -2), (4, 2)):
            th = abs(theory.cyclic_cumulant(x, n, m, (n - 2 * m) * 0.03 + k * 0.1))
            good, bad = abs(complex(out["cumulants"][key][1][i])), abs(complex(off[key][1][i]))
            assert th > 0.2 and abs(good - th) < 0.1 * th and bad < 0.3 * th, (key, k, th, good, bad)


def test_no_rate_no_fingerprint():
    "Nothing is invented: stationary noise has no rate; OFDM has a (real) rate but no carrier line."
    noise = cyclo.build({"seed": 12, "noise_db": -10, "sources": [{"type": "noise_band", "center": 0.0, "bandwidth": 0.3}]})
    s = noise.render(N)
    assert blind.estimate_rate(s) is None and blind.blind_cumulants(s) is None
    ofdm = cyclo.build({"seed": 5, "noise_db": -10, "sources": [{"type": "ofdm", "subcarriers": 32, "spacing": 1 / 64,
                                                                  "cp": 0.25}]})
    s = ofdm.render(N)
    assert abs(blind.estimate_rate(s) - 1 / 80) < 0.1 / N         # genuine: the OFDM symbol rate 1/(T_u + T_cp)
    assert blind.estimate_carrier(s) is None and blind.blind_cumulants(s) is None


def test_msk_carrier_is_the_centre_of_its_lines():
    "MSK's x² lines sit at 2f₀ ± R_b/2 with nothing at 2f₀: the carrier is their centre of symmetry."
    x = cyclo.build({"seed": 4, "noise_db": -10, "sources": [{"type": "offset", "rate": 0.1, "carrier": 0.05}]})
    f0, n = blind.estimate_carrier(x.render(N))
    assert n == 2 and abs(f0 - 0.05) < 0.01 / N


def test_works_on_the_accelerator():
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else None
    if dev is None:
        pytest.skip("no accelerator")
    s = linear("16qam", "rrc", -0.13).render(1 << 16, device=dev)
    rate, (f0, n) = blind.estimate_rate(s), blind.estimate_carrier(s)
    assert n == 4 and (1 << 16) * (6 * abs(f0 + 0.13) + 2 * abs(rate - 0.1)) < 0.078


def test_rate_and_carrier_belong_to_one_signal():
    """Two signals in one band: BPSK (1/T = 0.1, f₀ = 0) under QPSK (1/T = 0.0731, f₀ = 0.03). The
    carrier comes from BPSK's x² lines; the rate must be the family whose harmonics are sine waves
    of that same x² (n·f₀ ± 1/T), not merely the strongest second-order feature."""
    x = cyclo.build({"seed": 7, "noise_db": -10, "sources": [
        {"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.0},
        {"type": "linear", "constellation": "qpsk", "rate": 0.0731, "carrier": 0.03, "power_db": -3}]}).render(1 << 16)
    assert len(blind.rate_candidates(x)) == 2
    b = blind.blind_cumulants(x, ((2, 0), (4, 0)))
    assert b["order"] == 2 and abs(b["f0"]) < 1e-5 and abs(b["rate"] - 0.1) < 1e-5


TWO = {  # two signals of one order: (sources, [(f₀, 1/T)])
    "April's two rect BPSK": ([{"type": "linear", "constellation": "bpsk", "rate": 1 / 16, "carrier": 3.3 / 32, "pulse": "rect"},
                              {"type": "linear", "constellation": "bpsk", "rate": 1 / 32, "carrier": 4 / 32, "pulse": "rect"}],
                             [(3.3 / 32, 1 / 16), (4 / 32, 1 / 32)]),
    "two RRC BPSK": ([{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05, "pulse": "rrc"},
                      {"type": "linear", "constellation": "bpsk", "rate": 0.0731, "carrier": -0.08, "pulse": "rrc"}],
                     [(-0.08, 0.0731), (0.05, 0.1)]),
    "two RRC QPSK": ([{"type": "linear", "constellation": "qpsk", "rate": 0.1, "carrier": 0.05, "pulse": "rrc"},
                      {"type": "linear", "constellation": "qpsk", "rate": 0.0731, "carrier": -0.08, "pulse": "rrc"}],
                     [(-0.08, 0.0731), (0.05, 0.1)]),
}


@pytest.mark.parametrize("name", TWO)
def test_two_signals_of_one_order_are_two_carriers(name):
    """Two signals of one order, of equal power, where one signal assumed names neither carrier.
    April's (1991) two overlapping BPSK, the demo of Markowski's mksig: x⁴ is strongest at
    2f₁ + 2f₂, the mixing product 6x₁²x₂², six times either's own line. Two RRC BPSK (or QPSK): the
    two x² (x⁴) lines look like one signal's mirror pair, centred midway. The rate families say
    neither pair is one signal's (April's x² lines are 0.04375 apart, no multiple of 1/64), so each
    line is a carrier, and each rate is read from its own lattice although April's non-conjugate
    families nest (1/16 = 2/32)."""
    srcs, want = TWO[name]
    x = cyclo.build({"seed": 1, "noise_db": -10, "sources": srcs}).render(1 << 16)
    got = sorted((s["f0"], s["rate"]) for s in blind.estimates(x)["signals"])
    assert len(got) == 2, got
    for (f0, r), (f0_true, r_true) in zip(got, want):
        assert abs(f0 - f0_true) < 1e-5 and abs(r - r_true) < 1e-5, (got, want)
    one = blind.estimate_carrier(x)[0]                  # one signal assumed: neither carrier
    assert all(abs(one - f0_true) > 0.01 for f0_true, _ in want), one


def test_a_weaker_signal_is_not_invented():
    """3 dB down, the second RRC BPSK's x² line displaces nothing: the strongest signal is named,
    alone, as before (a line off its lattice is not by itself a signal: captures carry pilots and
    frame lines)."""
    x = cyclo.build({"seed": 1, "noise_db": -10, "sources": [
        {"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05, "pulse": "rrc"},
        {"type": "linear", "constellation": "bpsk", "rate": 0.0731, "carrier": -0.08, "pulse": "rrc",
         "power_db": -3}]}).render(1 << 16)
    sig = blind.estimates(x)["signals"]
    assert len(sig) == 1 and abs(sig[0]["f0"] - 0.05) < 1e-5 and abs(sig[0]["rate"] - 0.1) < 1e-5


def test_a_line_at_nyquist_is_a_line():
    """±½ is one frequency on the circle, and the peak search wraps there: 8PSK at f₀ = 0.05,
    1/T = 0.1 has x⁸ lines at 0.4 + k/10, one of them at ½, and missing it once left 0.3 without
    its mirror and moved the carrier to 0.0438 (found on the CSP Blog's gallery 8PSK)."""
    g = torch.Generator().manual_seed(0)
    n = torch.arange(1 << 14)
    x = torch.exp(1j * math.pi * n) + 0.3 * torch.randn(1 << 14, dtype=torch.complex64, generator=g)
    top = cyclo.find_lines(x)[0]
    assert abs(abs(top.freq) - 0.5) < 1e-6 and abs(abs(top.amp) - 1) < 0.02 and top.stat > 1e3


def test_offset_qpsk_carrier_is_its_fourth_power_tone():
    """Rect OQPSK has no x² lines at all (I² − Q² ≡ 0), but its bandpassed version has weak ones:
    Σₖ g²(t − kT) is no longer constant once the pulse is filtered. They lie on a lattice that is
    symmetric about every multiple of 1/(2T), so noise picks the centre; x⁴ is a pure tone at 4f₀,
    and the most significant line, not the lowest order, decides."""
    for seed in range(1, 7):
        x = cyclo.build({"seed": seed, "noise_db": -10, "sources": [{"type": "offset", "rate": 0.2, "carrier": 0.05,
                                                                      "pulse": "rect"}]})
        f0, n = blind.estimate_carrier(x.render(1 << 16))
        assert n == 4 and abs(f0 - 0.05) < 0.1 / (1 << 16), (seed, f0, n)


def test_a_pulse_train_carrier_is_the_centre_of_its_comb():
    """A coded pulse train's xⁿ lines are a comb n·f₀ + k/PRI under a broad envelope, so positions
    alone are as symmetric about every half-spacing point as about n·f₀ (the CSP Blog's phase-coded
    radar once came out 1/(4·PRI) off). The envelope decides: its power centroid sits on n·f₀."""
    g = torch.Generator().manual_seed(3)
    barker = torch.tensor([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1], dtype=torch.float64)
    pulse = torch.zeros(4096, dtype=torch.float64)
    pulse[:130] = barker.repeat_interleave(10)                      # 13 chips × 10 samples, duty 3%
    n = torch.arange(1 << 17, dtype=torch.float64)
    x = pulse.repeat(32) * torch.exp(2j * math.pi * (0.05 * n + 0.3))
    x = (x + 0.1 * torch.randn(len(x), dtype=torch.complex128, generator=g)).to(torch.complex64)
    f0, k = blind.estimate_carrier(x)
    assert k == 2 and abs(f0 - 0.05) < 0.1 / len(x), f0


def test_mirror_evidence_needs_only_a_single_bin_test():
    """8PSK at 0 dB: only x⁸'s lines at 8f₀ = 0.4 and 0.5 clear the whole-spectrum threshold, and
    alone they are a perfect mirror pair about 0.45. The k = −1, −2 harmonics at 0.3 and 0.2 sit
    just under it (λ ≈ 20 and 11), far above ln(1/p_fa) — the test a predicted position needs."""
    s = cyclo.build({"seed": 2, "noise_db": 0, "sources": [{"type": "linear", "constellation": "8psk", "rate": 0.1,
                                                             "carrier": 0.05, "pulse": "rect"}]}).render(1 << 16)
    f0, n = blind.estimate_carrier(s)
    assert n == 8 and abs(f0 - 0.05) < 0.1 / (1 << 16), f0


@pytest.mark.parametrize("rate,carrier,rolloff", [(0.6, -0.1, 0.22), (0.3, 0.5, 0.35)])
def test_a_rate_is_read_through_the_band(rate, carrier, rolloff):
    """A sampled signal knows α only mod 1. Rate 0.6 (WCDMA's 3.84 Mchip/s at 6.25 MHz is 0.614)
    correlates components 0.6 apart through the band and 0.4 apart through Nyquist, where nothing
    is; a band centred on ½ is the other way round. Both are read through the band."""
    x = cyclo.build({"seed": 1, "noise_db": -10, "sources": [{"type": "linear", "constellation": "qpsk", "rate": rate,
                                                               "rolloff": rolloff, "carrier": carrier}]})
    r = blind.estimate_rate(x.render(1 << 16))
    assert r is not None and abs(r - rate) < 0.1 / (1 << 16), r


def test_rate_from_conjugate_spacing():
    """SRRC OQPSK has no non-conjugate features (2/T_rail lies outside its band); the rate is the
    spacing of its conjugate pair 2f₀ ± R_b/2 — one of which sits at α = 0, a DC line that must
    survive the refinement."""
    x = cyclo.build({"seed": 1, "noise_db": -10, "sources": [{"type": "offset", "rate": 0.2, "pulse": "rrc",
                                                               "rolloff": 0.35, "carrier": 0.05}]}).render(1 << 16)
    assert not cyclo.search(x[: 1 << 15], 64)[0]
    assert abs(blind.estimate_rate(x) - 0.2) < 0.1 / (1 << 16)


def test_ofdm_rate_from_the_lag_domain():
    """128 subcarriers: the CP feature is thin per cell, and the plane search sees at most a harmonic
    or two of its rate (none while the SSCA used only half the record), but at τ = T_u the lag
    product is a pulse train with lines at k/(T_u + T_cp), resolved to 1/N."""
    x = cyclo.build({"seed": 1, "noise_db": -10, "sources": [{"type": "ofdm", "subcarriers": 128, "spacing": 1 / 512,
                                                               "cp": 0.125}]}).render(1 << 16)
    dets = cyclo.search(x[: 1 << 15], 64)[0]
    assert len(dets) <= 2 and all(abs(d.alpha * 576 - round(d.alpha * 576)) < 0.02 for d in dets)
    tau, line = cyclo.detect.lag_search(x)[0]
    assert tau == 512 and abs(abs(line.freq) * 576 - round(abs(line.freq) * 576)) < 0.01
    assert abs(blind.estimate_rate(x) - 1 / 576) < 0.1 / (1 << 16)


@pytest.mark.parametrize("P", [300, 777])
@pytest.mark.parametrize("seed", [0, 1])
def test_a_waveform_repeating_whole_is_read_at_its_period(P, seed):
    """A random waveform repeated whole (identical pulses: radar) has every harmonic k/P, all of
    coherence ≈ 1, so its strongest is any of them (the 170th, the 87th …) and the ≤ 12 rule has
    nothing below it. In the lag domain it correlates with itself one period later, and that lag
    product's lines are all multiples of 1/P: its repetition rate."""
    g = torch.Generator().manual_seed(seed)
    n = 1 << 17
    x = torch.randn(P, dtype=torch.complex64, generator=g).repeat(n // P + 1)[:n]
    x = x + torch.randn(n, dtype=torch.complex64, generator=g)
    assert abs(blind.estimate_rate(x) * P - 1) < 1e-4


def test_lag_period_needs_a_lag_that_is_a_period():
    """Lines at multiples of R are a repetition rate only at a lag that is a whole number of
    periods: CPM's lag products have tones at multiples of h/(2T), at lags that are no period."""
    lines = [cyclo.caf.Line(k / 300, 1.0, 50.0) for k in (1, 7, 12, 40, 161)]
    assert abs(blind.lag_period([(600, ln) for ln in lines], 1e-4) * 300 - 1) < 1e-9
    assert blind.lag_period([(10, ln) for ln in lines], 1e-4) is None
    sparse = [cyclo.caf.Line(k / 124, 1.0, 50.0) for k in (9, 14, 25, 31)]      # DSSS's code harmonics
    assert abs(blind.lag_period([(248, ln) for ln in sparse], 1e-4) * 124 - 1) < 1e-9


def test_a_tdma_frame_is_not_a_complete_comb():
    """GSM's symbol rate is its frame rate's 1250th harmonic, and its lag domain shows the frame.
    But its lines cluster at 0 (the burst envelope) and about the clock: only a comb all the way up
    is a waveform repeating whole, whose rate is R."""
    n, R, K = 1 << 15, 1 / 1250, 1250
    alpha = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    full, tdma = torch.full((n,), 0.05), torch.full((n,), 0.05)
    for j in range(1, K + 9):
        i = int(j * R * n) % n
        full[i] = 0.9
        if j < 9 or abs(j - K) < 9:
            tdma[i] = 0.9
    assert blind.complete_comb(alpha, full, 0.3, R, K)
    assert not blind.complete_comb(alpha, tdma, 0.3, R, K)


def test_lag_search_is_quiet_on_stationary_signals():
    "Noise with a band, and a stationary echo (a lag that stands out, but carries no other line)."
    for spec in ({"type": "noise_band", "center": 0.1, "bandwidth": 0.2},
                 {"type": "noise_band", "center": -0.2, "bandwidth": 0.4}):
        s = cyclo.build({"seed": 3, "noise_db": -10, "sources": [spec],
                         "channel": [{"type": "multipath", "delay": 300, "level_db": -3}]}).render(1 << 16)
        assert cyclo.detect.lag_search(s) == []


def test_blind_labels_read_like_theory():
    "The notation theory uses, compared mod 1; nothing where the estimates explain nothing."
    lab = lambda a, conj, f0=0.05: blind.label(a, conj, f0, 0.1, 1e-4)
    assert [lab(0.3, False), lab(0.9, False, None), lab(0.0, True), lab(0.1, True), lab(0.15, True)] == \
           ["3/T", "9/T", "2f₀-1/T", "2f₀", "2f₀+1/(2T)"]
    assert lab(0.123, False) == "" and lab(0.1, True, None) == "" and blind.label(0.1, False, 0.05, None, 1e-4) == ""
    f = torch.linspace(-0.5, 0.5, 512, dtype=torch.float64)
    for src, same in (({"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05, "pulse": "rect"}, True),
                      ({"type": "offset", "rate": 0.1, "carrier": 0.05}, False)):
        x = cyclo.build({"seed": 1, "noise_db": -10, "sources": [src]})
        for ft in theory.features(x, f, True, (-0.5, 0.5)):
            # BPSK: the same T both ways, the same name. MSK: theory's T is its rail's, 2/R_b, and
            # the blind T is 1/R_b — '2f₀+1/T' there is '2f₀+1/(2T)' here; both must explain α
            name = lab(ft.alpha, True)
            assert name == ft.label.split("·")[-1] if same else name.endswith("/(2T)"), (ft.alpha, ft.label, name)


@pytest.mark.parametrize("name,srcs,want", [
    ("BPSK 6 dB down", [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05, "pulse": "rrc"},
                        {"type": "linear", "constellation": "bpsk", "rate": 0.0731, "carrier": -0.08, "pulse": "rrc",
                         "power_db": -6}], (-0.08, 2, 0.0731)),
    ("QPSK 3 dB down", [{"type": "linear", "constellation": "qpsk", "rate": 0.1, "carrier": 0.05, "pulse": "rrc"},
                        {"type": "linear", "constellation": "qpsk", "rate": 0.0731, "carrier": -0.08, "pulse": "rrc",
                         "power_db": -3}], (-0.08, 4, 0.0731)),
    ("QPSK beside BPSK", [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.0},
                          {"type": "linear", "constellation": "qpsk", "rate": 0.0731, "carrier": 0.03, "power_db": -3}],
     (0.03, 4, 0.0731)),
    ("one RRC 16QAM", [{"type": "linear", "constellation": "16qam", "rate": 0.1, "carrier": -0.13, "pulse": "rrc"}], None),
])
def test_candidates_beyond_what_is_proven(name, srcs, want):
    """`estimates` lists only what it can prove; `candidates` offers further signals on evidence: a
    line no listed signal explains, with a rate lattice of its own. A weaker one of the same order
    (its line displaces nothing), and one first showing at another order (QPSK's x⁴ line under
    BPSK's x⁴ self-noise, found through their x⁸ cross term), with carrier and rate; and nothing
    for one signal."""
    x = cyclo.build({"seed": 1, "noise_db": -10, "sources": srcs}).render(1 << 16)
    est = blind.estimates(x)
    assert len(est["signals"]) == 1
    cand = blind.candidates(x, est)
    if want is None:
        assert cand == []
    else:
        (c,) = cand
        assert abs(c["f0"] - want[0]) < 1e-5 and c["order"] == want[1] and abs(c["rate"] - want[2]) < 1e-5, c


def test_isolated_subharmonic_does_not_hijack_rate():
    """CY-18: an isolated weaker subharmonic at rate/12 (like GSM's TDMA burst line) without >=50%
    of its harmonic comb present must not displace the stronger symbol rate."""
    n = 1 << 16
    rate = 0.12
    sub = rate / 12                                   # 0.01: an isolated subharmonic line
    x = cyclo.build({"seed": 3, "noise_db": -10, "sources": [
        {"type": "linear", "constellation": "bpsk", "rate": rate, "carrier": 0.05, "pulse": "rrc", "rolloff": 0.5},
    ]}).render(n)
    t = torch.arange(n, dtype=torch.float64)
    # Mild sinusoidal amplitude modulation adds a weaker cycle frequency at `sub` (|C| ~ 0.25 < 0.9)
    env = (1.0 + 0.25 * torch.cos(2 * math.pi * sub * t)).to(torch.complex64)
    y = x * env
    dets = cyclo.search(y[: 1 << 15], 64)[0]
    assert any(abs(d.alpha - sub) < 2e-4 for d in dets)   # subharmonic IS detected in the plane
    r = blind.estimate_rate(y)
    assert r is not None and abs(r - rate) < 1e-4, r
