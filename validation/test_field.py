"""The toolbox beside the field's other open implementations, on the same signals, judged by the
exact theory (validation/field.py): every fact docs/landscape.md states about them, and about us.

Run with `pytest validation` (fetches about 150 kB of pinned source once; skipped offline). The
sources are pinned by commit and SHA-256, so these are facts about those versions."""
import math
import urllib.error

import pytest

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
    within 0.15 dB on it and 0.3 dB off it (the SSCA without padding: its window's scalloping,
    −0.3 to −0.9 dB). libcsp's FAM books every cycle frequency one line high (two, off the grid:
    its strips keep ±1/N′, twice the standard, and its α axis uses the padded length)."""
    for grid, conj, who, est, off, lev in field.placement():
        if who == "cyclo":
            assert off == 0, (grid, conj, est)
            if grid == "on grid":
                assert abs(lev) <= 0.15, (grid, conj, est, lev)
            elif est == "SSCA (N′ = 64)":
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
    divides by √(X(f+α/2)·X(f−α/2)), the raw transform, not the PSDs). In the band of rect BPSK
    our FSM and TSM match the theory's coherence within 0.02 on and off the grid, our SSCA on it."""
    for grid, who, est, mx, med, th in field.coherence():
        if who == "PySDR":
            assert mx > 100, (grid, mx)
            continue
        assert mx <= 1.0, (grid, who, est, mx)
        if who == "cyclo" and (not est.startswith("SSCA") or grid == "on grid"):
            assert abs(med - th) <= 0.02, (grid, est, med, th)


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
