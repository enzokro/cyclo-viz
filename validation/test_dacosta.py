"""MATLAB's commP25ssca through its published source, Da Costa's AUTOSSCA (1996), run as printed in
GNU Octave beside our ssca and judged by the exact theory (validation/dacosta.py): every fact
docs/landscape.md states.

Run with `pytest validation` (fetches the thesis's 93 kB OCR text once; skipped without Octave or
offline; about four minutes, the listing's own loops). The text is pinned by SHA-256."""
import math
import urllib.error

import numpy as np
import pytest

from validation import antoni, dacosta
from validation.fetch import source


@pytest.fixture(scope="module", autouse=True)
def data():
    if antoni.octave_exe() is None:
        pytest.skip("GNU Octave is not installed")
    try:
        source("dacosta_1996.txt")
    except (urllib.error.URLError, TimeoutError) as e:
        pytest.skip(f"the thesis text is unavailable: {e}")


def _quarter(a):
    return abs(a * 4 - round(a * 4)) < 1e-9 and round(a * 4) != 0


def test_listing():
    """Every line of the listing is read, its OCR slips corrected, and the two lines at issue are
    as printed: the channelizer's hop L = Np/4, and x*(n) taken from the start of each frame."""
    src = dacosta.listing()
    assert len(src.splitlines()) == len(dacosta.CODE)
    for line in ("L=Np/4;", "XR(:,(k-1)*L+1:k*L)=XD(:,k)*ones(1,L);", "xc=ones(Np,1)*x';", dacosta.RUN[0]):
        assert src.count(line) == 1, line


def test_false_cycle_frequencies_come_from_decimation():
    """On white noise at Spooner's settings (df = 1/16, so L = 4) the listing as printed reports
    lines at ±1/4 and ½, 9.9 and 8.6 dB over the plane's floor, 4–6 dB under its own PSD: Spooner's
    0.25, 0.5 and 0.75 for commP25ssca (0.75 is −0.25). Centring x*(n) keeps them; L = 1 removes them,
    leaving only noise maxima (under 5 dB), as in ours."""
    rows = {name: (psd, lines) for name, psd, lines in dacosta.noise_lines()}
    for name in ("as printed", "centred"):
        top = rows[name][1][:3]
        assert all(_quarter(a) and z >= 7.5 for a, z, _ in top), (name, top)
        assert {round(abs(a), 6) for a, *_ in top} == {0.25, 0.5}, (name, top)
    assert all(p > -7 for _, _, p in rows["as printed"][1][:3])
    for name in ("L = 1", "L = 1, centred", "cyclo ssca"):
        assert rows[name][1][0][1] < 5.0 and not any(_quarter(a) for a, *_ in rows[name][1]), (name, rows[name][1])


def test_alignment_costs_the_window_value():
    """x*(n) at the start of each frame, where Hamming(16) is 0.08, puts lag 0 on the window's
    tail: on white noise the PSD stands lower over the floor by a(start)/a(centre) exactly, 10.9 dB
    at L = 1 and 5.9 dB at L = 4 (the mean over the four held samples). Both fixed, the listing
    matches ours within 0.3 dB."""
    psd = {name: p for name, p, _ in dacosta.noise_lines()}
    a = np.hamming(16)
    assert psd["L = 1, centred"] - psd["L = 1"] == pytest.approx(10 * math.log10(a[8] / a[0]), abs=0.5)
    assert psd["centred"] - psd["as printed"] == pytest.approx(10 * math.log10(a[8:12].mean() / a[0:4].mean()), abs=0.5)
    assert abs(psd["L = 1, centred"] - psd["cyclo ssca"]) <= 0.3


def test_images_follow_df():
    """At df = 1/32 (L = 8) the k/8 lines stand out (7 of 8 above every other line), as Spooner
    found the set changing with df; at the P25 example's own call (2^14 samples, df = 1/64, L = 16)
    its k/16 lines are there but weak on noise (1.2 dB over the floor, 2 of 16 above every other
    line). Ours has none at either."""
    rows = {(s.split(",")[0], who): (L, img, other) for s, who, L, img, other in dacosta.settings()}
    (L, (z, p, above), other), = [v for k, v in rows.items() if k == ("df = 1/32", "as printed")]
    assert L == 8 and above >= 6 and z > other
    (L, (z, p, above), other), = [v for k, v in rows.items() if k[0].startswith("the P25") and k[1] == "as printed"]
    assert L == 16 and z >= 0.8 and above >= 1
    for k, (L, (z, p, above), other) in rows.items():
        if k[1] == "cyclo ssca":
            assert abs(z) <= 0.4 and above == 0, (k, z, above)


def test_bpsk_false_lines_rival_the_true_one():
    """On Spooner's rect BPSK (1/T = 1/9) the listing as printed reports 1/4 − 1/9, 1/4 and
    1/4 + 1/9 at 9–12 dB over the floor, the last as strong against the PSD as the true 1/T (within
    1 dB). With L = 1 they are under 3 dB, as in ours, and 1/T stays."""
    rows = dict(dacosta.bpsk_lines())
    r, a = rows["as printed"], dacosta.SPOONER[0]
    for alpha in (0.25 - a, 0.25, 0.25 + a):
        assert r[alpha][0] >= 8.5, (alpha, r[alpha])
    assert abs(r[0.25 + a][1] - r[a][1]) <= 1.0
    for name in ("L = 1", "L = 1, centred", "cyclo ssca"):
        assert all(rows[name][alpha][0] <= 3.0 for alpha in (0.25 - a, 0.25, 0.25 + a)), (name, rows[name])
        assert rows[name][a][0] >= 13.0


def test_both_fixed_is_ours():
    """At N′ = 64, against the theory: both lines fixed, the listing's 1/T level and PSD shape are
    ours (within 0.1 and 0.03 dB). The misalignment bends the PSD: 1.56 dB median shape error at
    L = 1, 0.37 as printed (its hold averages the tail over 16 samples), against 0.18."""
    rows = {name: (lev, shape) for name, lev, shape in dacosta.levels()}
    (lf, sf), (lo, so) = rows["L = 1, centred"], rows["cyclo ssca"]
    assert abs(lf - lo) <= 0.1 and abs(sf - so) <= 0.03
    assert rows["L = 1"][1] >= 5 * so and rows["as printed"][1] >= 1.5 * so
