"""The toolbox beside the field's other open implementations, on the same signals, judged by the
exact theory (validation/field.py): every fact docs/landscape.md states about them, and about us.

Run with `pytest validation` (fetches about 250 kB of pinned source once; skipped offline). The
sources are pinned by commit and SHA-256, so these are facts about those versions."""
import math
import urllib.error

import pytest
import torch

import cyclo
from validation import field
from validation.fetch import SOURCES, archive, source


@pytest.fixture(scope="module", autouse=True)
def data():
    try:
        for name in SOURCES:
            source(name)
        archive("gallery")
    except (urllib.error.URLError, TimeoutError) as e:
        pytest.skip(f"external code or data unavailable: {e}")


def test_calibration():
    """On unit white noise every estimator here reads 0 dB within 0.1 dB, as do libcsp's FSM, TSM
    and SSCA, phwl's FAM and fchirono's TSM. libcsp's FAM reads 1.5·N′ (+16.8 dB at N′ = 32), and
    in the cell it labels α = +1/N. PySDR's teaching code is unnormalised."""
    got = {(w, e): (lev, note) for w, e, lev, note in field.calibration()}
    for (w, e), (lev, note) in got.items():
        if w == "PySDR":
            assert lev > 40, (e, lev)
        elif e.startswith("FAM (L = 8"):
            assert lev == pytest.approx(10 * math.log10(1.5 * 32), abs=0.2) and "+1/N" in note
        else:
            assert abs(lev) <= 0.1, (w, e, lev)


def test_placement():
    """Every full-plane estimator here puts each feature on its own α line, on and off the grid,
    within 0.15 dB on it and 0.3 dB off it (the SSCA without padding, pad = 1: its window's
    scalloping, −0.3 to −0.9 dB). libcsp's FAM books every cycle frequency one line high (two, off
    the grid: its strips keep ±1/N′, twice the standard, and its α axis uses the padded length)."""
    for grid, conj, who, est, off, lev in field.placement():
        if who == "cyclo":
            assert off == 0, (grid, conj, est)
            if grid == "on grid":
                assert abs(lev) <= 0.15, (grid, conj, est, lev)
            elif est == "SSCA (N′ = 64, pad 1)":
                assert -0.9 <= lev <= -0.3, (grid, conj, est, lev)
            else:
                assert abs(lev) <= 0.3, (grid, conj, est, lev)
        elif est.startswith("FAM (L = 8"):
            assert off == (1 if grid == "on grid" else 2), (grid, conj, off)
        else:
            assert off == 0, (grid, conj, who, est)


def test_single_alpha_estimators():
    """Our FSM and TSM are within 0.2 dB of the theory at any α: they shift by e^{∓iπαn}. Shifting
    by whole bins costs PySDR's FSM 7 dB at α = 0.1 (N = 2^16: 1.6 bins off) and libcsp's FSM
    1.2 dB (0.4 bins); fchirono's TSM is within 0.1 dB once its time axis stops at Ndft − 1."""
    rows = {(g, c, w, e): lev for g, c, w, e, lev in field.slices()}
    for (g, c, w, e), lev in rows.items():
        if w == "cyclo" or e.endswith("time axis fixed"):
            assert abs(lev) <= 0.2 if w == "cyclo" else abs(lev) <= 0.1, (g, c, w, e, lev)
    assert rows["off grid", False, "PySDR", "FSM"] < -4
    assert rows["off grid", False, "libcsp", "FSM (cyper, smooth N/100)"] < -0.8


def test_coherence():
    """A coherence is at most 1: on noise every estimator's is, except PySDR's COH (thousands — it
    divides by √(X(f+α/2)·X(f−α/2)), the raw transform, not the PSDs). In the band of rect BPSK our
    FSM and TSM match the theory's coherence within 0.02 on and off the grid; our TSM and SSCA match
    what their own kernels converge to (`theory.expected_coherence`) within 0.02, the SSCA's
    distance from the pointwise theory beyond that being its resolution (N′ = 64). (Unpadded, off
    the grid, the SSCA's α line is also scalloped by its time window: 0.75 against 0.85, which is
    why pad = 2 is the default.)"""
    for grid, who, est, mx, med, th, res in field.coherence():
        if who == "PySDR":
            assert mx > 100, (grid, mx)
            continue
        assert mx <= 1.0, (grid, who, est, mx)
        if who == "cyclo" and not est.startswith("SSCA"):
            assert abs(med - th) <= 0.02, (grid, est, med, th)
        if res is not None and not (est.endswith("pad 1)") and grid == "off grid"):
            assert abs(med - res) <= 0.02, (grid, est, med, res)


def test_white_noise_reports():
    """On white noise our search reports nothing. libcsp's report pipeline reports 10 + 10 cycle
    frequencies at N = 2^14 (its coherence threshold 0.1 is below the noise maxima there) and
    crashes at N = 2^16, once no conjugate candidate passes it (binArrays returns `([], [])`)."""
    runs = field.noise_reports()
    for n, rs in runs.items():
        for lib, ours in rs:
            assert ours == {"nc": [], "conj": []}, (n, ours)
            if n == 1 << 14:
                assert "error" not in lib and len(lib["nc"]) + len(lib["conj"]) >= 10, (n, lib)
            else:
                assert "IndexError" in lib.get("error", ""), (n, lib)


def test_gallery():
    """On Spooner's PSK/QAM/ASK signals we report only true cycle frequencies, 1/T₀ among them,
    in every one. libcsp's pipeline crashes on six of the eight with no conjugate features (in the
    other two, 8PSK and 16QAM, a false conjugate candidate passes its threshold); with binArrays
    fixed it runs, finds 1/T₀ in all twelve, and reports false ones in 8PSK, 16QAM and OOK."""
    res = field.gallery()
    crashed = {s for s, r in res.items() if "error" in r["libcsp"]}
    assert crashed == {"qpsk", "qpskrect", "8pskrect", "16qamrect", "dqpsk", "dqpskrect"}
    false = set()
    for s, r in res.items():
        ours, fixed = r["cyclo"], r["libcsp, fixed"]
        assert ours["true"] == ours["reported"] and ours["fundamental"], (s, ours)
        assert "error" not in fixed and fixed["fundamental"], (s, fixed)
        if fixed["true"] < fixed["reported"]:
            false.add(s)
    assert false == {"8psk", "16qam", "ook"}


def test_spooners_figure_of_the_companion():
    """Spooner's post on the companion (Figure 3) shows libcsp's FAM PSD on its SSCA and TSM ones.
    Recomputed as the lesson script computes it, the plotted FAM curve averages 63 α cells at each
    frequency, one of them the α = 0 line at 1.5·N′ (+16.8 dB at N′ = 32): the curves meet by that
    arithmetic (FAM and SSCA within 0.3 dB of each other), and without the α = 0 line the plotted
    FAM still reads −2.7 dB, the other cells' estimation noise. mksig's BPSK is the signal it says:
    our TSM reads it within 0.15 dB of the theory of rect BPSK at 10 dB."""
    curves, cells = field.blog_psd()
    line = next(v for k, v in curves.items() if k.startswith("FAM, its α = 0 line"))
    assert cells == 63 and line == pytest.approx(10 * math.log10(1.5 * 32), abs=0.5)
    assert abs(curves["FAM, as plotted"] - curves["SSCA, as plotted"]) < 0.3
    assert curves["FAM as plotted, without its α = 0 line"] < -2
    assert abs(curves["ours, TSM (256), on the same signal"]) < 0.15


def test_mksig_rates_are_whole_samples():
    """mksig makes each symbol int(fs/baud) samples long, so a rate that does not divide the sample
    rate is replaced, silently: asked 0.3 it makes 1/3, asked 0.07 it makes 1/14, and our blind
    estimate reads what it made. The lesson script's c['bps'] = 1/T0 is a key mkSig never reads:
    its rate is mksig's default 0.1 at any T0."""
    for baud, sps, r in field.rate_rounding():
        assert sps == int(1 / baud) and abs(r - 1 / sps) < 1e-5, (baud, sps, r)
    x = torch.tensor(field.blog_signal(T0=8, n_sym=7000)[: 1 << 16], dtype=torch.complex64)
    assert abs(cyclo.blind.estimate_rate(x) - 0.1) < 1e-5


def test_aprils_two_bpsk():
    """mksig's two-BPSK demo (after April, 1991): libcsp's report and our search report only true
    cycle frequencies. Our blind estimates name both signals, carriers and rates, though their
    non-conjugate families nest (tests/test_blind.py, on our own rendering of the same scene)."""
    scores, est = field.april_dual()
    for who, (true, reported) in scores.items():
        assert reported >= 10 and true == reported, (who, true, reported)
    got = sorted((s["f0"], s["rate"]) for s in est["signals"])
    want = sorted((fc, r) for r, fc in field.APRIL)
    assert len(got) == 2 and all(abs(a - b) < 1e-5 and abs(c - d) < 1e-5 for (a, c), (b, d) in zip(got, want)), got


def test_power_of_two_frame_counts():
    """phwl's and PySDR's FAMs round their frame count down to a power of two, so half the record
    goes unused whenever it falls just short: phwl's uses 2^15 of our 2^16 samples (its α axis
    is a/2^15 − 1), PySDR's 2^13 of its own 2^14. Da Costa's AUTOFAM, their ancestor, rounds up
    with nextpow2 and zero-pads instead."""
    Sx = field.phwl().scd_fam(field.noise(field.N), 64, 16)
    assert Sx.shape[1] // 2 == field.N // 2
    assert field.pysdr("fam", field.noise(1 << 14))["N"] == 1 << 13
