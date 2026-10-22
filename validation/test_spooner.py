"""The toolbox against the CSP Blog's published data and against the standards' rates.

Run with `pytest validation` (downloads about 85 MB once; skipped offline). Known gaps are strict
xfails: when one is fixed, the suite says so, and the mark comes off."""
import urllib.error

import pytest

from validation import spooner
from validation.fetch import archive

N = 65536                                                    # every gallery textbook signal


@pytest.fixture(scope="module", autouse=True)
def data():
    try:
        archive("verification"), archive("gallery")
    except (urllib.error.URLError, TimeoutError) as e:
        pytest.skip(f"external data unavailable: {e}")


def _rows():
    return dict(spooner.verification())


def test_estimates_track_the_sampled_theory():
    """His own FSM estimates follow the theory of the *sampled* signal: shape error ≤ 0.12 dB median
    and ≤ 1.3 dB p95 in every feature, at least 2.5× closer (median) than the continuous formula."""
    for name, fits in _rows().items():
        _, med, p95 = fits["ours, sampled"]
        _, med_c, _ = fits["ours, continuous"]
        assert med <= 0.12 and p95 <= 1.3, (name, med, p95)
        assert med_c >= 2.5 * med, (name, med, med_c)


def test_his_theory_is_the_continuous_formula():
    """His published theory is the continuous-time formula: on the conjugate features it equals our
    alias = 0 evaluation up to one constant scale (−0.078 dB, 1.8%) to within 0.01 dB."""
    for name, fits in _rows().items():
        if name.startswith("c "):
            assert fits["his theory vs continuous, max dB"] < 0.09, name


def test_his_fsm_level_depends_on_alpha():
    """Against the sampled theory his FSM's level offset grows with |α| (about −0.03, +0.04, +0.26,
    +0.62 dB at 0, 0.1, 0.2, 0.3), while ours, run with his settings on our rendering of his signal,
    stays within 0.05 dB of zero at every α. Why: test_his_fsm_shifts_by_whole_bins."""
    off = {name: fits["ours, sampled"][0] for name, fits in _rows().items()}
    assert off["nc 3/T"] > off["nc 2/T"] + 0.2 > off["nc 1/T"] + 0.2 and off["c 2f_c + 1/T"] > 0.15
    for name, (mean, sd, shape) in spooner.our_fsm().items():
        assert abs(mean) < 0.05 and shape < 0.2, (name, mean, shape)


def test_his_fsm_shifts_by_whole_bins():
    """His FSM as his own post on it describes it, run on our rendering of his signal: X(f ± α/2)
    by whole bins of a 2×-padded transform, each αN rounded down, so each feature is evaluated up to
    a bin short of its α and attenuated by sinc(N·miss). Its losses reproduce his six published ones
    (each from its own α = 0 baseline) within 0.05 dB, including the conjugate pattern no pulse or
    filter could make (2f_c − 1/T flat, 2f_c + 1/T +0.27 dB); the same estimate with exact shifts is
    flat within 0.05 dB. The α-dependence is in his estimator, not his signal, our theory or the
    comparison."""
    rows = spooner.fsm_mechanism()
    for name, (his, sim, exact) in rows.items():
        assert abs(sim - his) < 0.05, (name, his, sim)
    ex = [e for *_, e in rows.values()]
    assert max(ex) - min(ex) < 0.05, ex


@pytest.mark.parametrize("stem", sorted(spooner.RATE))
def test_gallery_rates(stem):
    """The stated 1/T₀ = 0.1, or what the signal's construction implies, to 0.1/N; no rate where
    none is. SQPSK (SRRC) needs the conjugate spacing, OFDM the lag domain."""
    rate = spooner.gallery()[stem][0]
    exp = spooner.RATE[stem][0]
    assert (rate is None) if exp is None else (rate is not None and abs(rate - exp) < 0.1 / N), (rate, exp)


@pytest.mark.parametrize("stem", sorted(set(spooner.STEMS) - set(spooner.CARRIER_UNDEFINED)))
def test_gallery_carriers(stem):
    "Stated f_c = 0.05 wherever xⁿ has lines; none invented where it cannot (noise, OFDM, SSB, …)."
    _, f0, _ = spooner.gallery()[stem]
    if stem in spooner.NO_CARRIER:
        assert f0 is None, spooner.NO_CARRIER[stem]
    else:
        assert f0 is not None and abs(f0 - 0.05) < 0.1 / N, f0


def _ppm(name, target=None):
    c = spooner.captures()[name]
    return spooner.nearest_ppm(c["rates"], target or c["standard"][1])[1]


@pytest.mark.parametrize("name", ["cdma", "gsm"])
def test_captured_rates_are_the_standards(name):
    assert _ppm(name) < 5


def test_evdo_capture_runs_fast_by_1025_over_1024():
    """The EV-DO capture's chip rate measures 1230.000 kHz, not 1228.8: exactly 1228.8 × 1025/1024
    (Spooner's post also reports "1.230 MHz"). Two estimators agree, so the recording is the
    likely cause: a sample clock of 12.5 MHz × 1024/1025, or a resampling ratio that is off by one."""
    assert _ppm("cdma_evdo", 1.2288e6 * 1025 / 1024) < 5 and _ppm("cdma_evdo") > 900


def test_wcdma_chip_rate_above_half_the_sample_rate():
    "3.84 Mchip/s at 6.25 MHz is α = 0.614 > ½: read through the band, not as 1 − α = 0.386."
    assert _ppm("wcdma") < 5


def test_atsc_symbol_rate_from_conjugate_spacing():
    "8-VSB has no non-conjugate features; R/fs = 1.72 is the spacing of its conjugate pair."
    assert _ppm("atsc_dtv") < 5


@pytest.mark.parametrize("name", ["lte_5MHz", "lte_10MHz"])
def test_lte_slot_structure_in_the_lag_domain(name):
    """LTE's 0.5 ms slots (7 OFDM symbols, the first with a longer prefix) put lines at k·2 kHz in
    the lag products. Short lags only: at the 10 ms frame lag the lines sit a few hertz off, by
    as much as the capture's carrier wanders between frames. Within a tenth of a bin, fs/n."""
    c = spooner.captures()[name]
    short = [f for tau, f in c["lags"] if tau < 1e-3 * c["fs"]][:8]
    assert len(short) >= 4
    for f in short:
        k = round(f / 2e3)
        assert k != 0 and abs(f - 2e3 * k) < 0.1 * c["fs"] / (1 << 18), (f, k)


def test_atsc_conjugate_pair_spans_the_symbol_rate():
    "8-VSB's conjugate features are 2f_c ± R/2, and their spacing, unwrapped in (−1, 1), is R."
    c = spooner.captures()["atsc_dtv"]
    lo, hi = min(c["conj"]), max(c["conj"])
    R = c["standard"][1]
    assert abs((hi - lo) - R) / R < 2e-4
