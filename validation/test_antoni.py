"""The toolbox beside Antoni's MATLAB reference (Fast_SC, CPS_W, SCoh_W) and Buzzoni's cyclic
modulation spectrum (CMSfun), run as published in GNU Octave and judged by the exact theory
(validation/antoni.py): every fact docs/landscape.md states.

Run with `pytest validation` (fetches about 0.8 MB of BSD-licensed code once; skipped without
Octave or offline). Every file is pinned by SHA-256, so these are facts about those versions."""
import math
import urllib.error

import pytest

from validation import antoni
from validation.fetch import addon, archive


@pytest.fixture(scope="module", autouse=True)
def data():
    if antoni.octave_exe() is None:
        pytest.skip("GNU Octave is not installed")
    try:
        archive("antoni_fast_sc"), archive("antoni_cps"), addon("buzzoni_cms")
    except (urllib.error.URLError, TimeoutError) as e:
        pytest.skip(f"Antoni's code unavailable: {e}")


def test_calibration():
    """On unit white noise Fast_SC reads +0.09 dB at a hop of 2 or more samples: its scanning
    window, mirrored about the window's first maximum, drops one peak sample of an even-length
    window (2% at 128). At a hop of one sample (α_max > Fs/4) it reads −2.9 dB: the window's image
    one cyclic sampling rate away is its main lobe, counted twice; with that line fixed, +0.09 dB.
    CPS_W, our fast_sc and our TSM read 0 within 0.06 dB."""
    rows = {est: lev for _, est, lev in antoni.calibration()}
    for est, lev in rows.items():
        if est.startswith("Fast_SC") and "hop 1)" in est and "fixed" not in est:
            assert lev == pytest.approx(10 * math.log10(0.5) + 0.09, abs=0.1), est
        elif est.startswith("Fast_SC"):
            assert 0.05 < lev < 0.15, (est, lev)
        else:
            assert abs(lev) <= 0.06, (est, lev)


def test_fast_sc_planes():
    """On every feature of the real scenes our fast_sc puts it on its α line within 0.15 dB of the
    theory. Fast_SC reads Antoni's own demo's 2f₀ 1.6 dB low (its α grid, 1/(N − Nw + R), is not
    tapered over frames, and 2f₀ falls 0.4 of a cell off it), where ours matches the theory's
    coherence within 0.02. Its plane, positive f only, has no cells for a real carrier's 2f_c
    feature, which correlates +f_c with −f_c.

    Coherence on a steep spectrum: ours is within 0.02 of what a strip of 128 channels converges
    to (`theory.expected_coherence`) at every feature; the rest of its distance from the pointwise
    theory (0.04–0.08 on rect BPSK's 1/T) is that resolution's, not a bias. Fast_SC matches its
    resolution on the grid, and off it reads 0.05 above it: nearer the pointwise theory, by errors
    that cancel."""
    for scene, a, who, est, line, lev, coh, th, res in antoni.planes():
        if who == "cyclo":
            assert line == 0 and abs(lev) <= 0.15, (scene, a, lev)
            assert abs(coh - res) <= 0.02, (scene, a, coh, res)
        if who == "Antoni" and scene.startswith("real") and coh is not None:
            assert (coh - res > 0.04) if "off" in scene else abs(coh - res) <= 0.02, (scene, a, coh, res)
        if "BPSK" in scene and a > 0.25:
            assert (lev is None) == (who == "Antoni"), (scene, a, who)
        if scene.startswith("vibration") and a == 0.02:
            if who == "Antoni":
                assert lev < -1.0, lev
            else:
                assert abs(coh - th) <= 0.02, (coh, th)


def test_welch_agrees():
    """CPS_W and SCoh_W and our TSM slice, on complex rect BPSK on and off the FFT grid: levels
    within 0.15 dB of the theory, coherence within 0.01 of it, and of each other."""
    rows = antoni.welch()
    for g, who, est, ln, lc, coh, th in rows:
        assert abs(ln) <= 0.15 and abs(lc) <= 0.15 and abs(coh - th) <= 0.01, (g, who, ln, lc, coh, th)


def test_error_bars():
    """CPS_W's variance-reduction factor and ours (`scf.welch_variance`) are the same factor: on the
    same 16 records they predict each cell's spread alike, within 0.03, at an α with no feature and
    at rect BPSK's 1/T. The absolute level over 16 records is only good to about ±0.1 (blocks of 16
    range 0.79–1.13; over 192 records the Gaussian factor reads 0.96 and 0.94, overstating a
    sub-Gaussian PSK's spread: tests/test_theory.py)."""
    rows = {(who, a): r for who, _, a, r in antoni.error_bars()}
    for (who, a), r in rows.items():
        assert 0.8 <= r <= 1.2, (who, a, r)
    assert abs(rows["Antoni", 0.2] - rows["cyclo", 0.2]) < 0.03
    assert abs(rows["Antoni", 0.125] - rows["cyclo", 0.125]) < 0.03


def test_buzzoni_cms():
    """CMSfun labels α as k/L where its frames are R apart: ×(K·R)/N, exactly, so on his own demo
    the third impact-rate harmonic is booked a line low. Its cyclic modulation coherence is not
    equalised for the window: 0.81 at that harmonic, where the theory says 0.94 (at 0 dB). Ours,
    equalised, puts every harmonic on its line and matches the theory's coherence within 0.02."""
    ratio, pred = antoni.cms_axis()
    assert ratio == pytest.approx(pred, rel=1e-9) and pred < 0.999
    rows = antoni.cms()
    harm = sorted({a for _, a, *_ in rows})
    for snr, a, who, line, coh, th in rows:
        if who == "cyclo":
            assert line == 0 and abs(coh - th) <= (0.02 if snr == 0 else 0.03), (snr, a, coh, th)
        elif a == harm[-1]:
            assert line == -1, (snr, line)
            if snr == 0:
                assert th - coh > 0.08, (coh, th)
