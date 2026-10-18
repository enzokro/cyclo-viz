"""The visualizer's engine, end to end: every scene through every session path, on every device.

The estimator tests check numbers; this checks plumbing — a float64 tensor moved onto MPS, an
unhandled scene, a NaN in a frame — in the paths a browser actually drives."""
import math

import pytest
import torch

from cyclo_viz.engine import Session
from cyclo_viz.presets import PRESETS

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + \
          (["cuda"] if torch.cuda.is_available() else [])


def _finite(arrays):
    for k, v in arrays.items():
        if torch.is_tensor(v) and v.is_floating_point() or torch.is_tensor(v) and v.is_complex():
            assert bool(torch.isfinite(v).all()), k


@pytest.fixture(scope="module", params=DEVICES)
def session(request):
    return Session(device=request.param)


@pytest.mark.parametrize("preset", PRESETS, ids=[p["id"] for p in PRESETS])
def test_every_path(session, preset):
    s = session
    s.configure(preset["spec"], {**preset["view"], "n": 16384}, keep_selection=False)
    meta, arrays = s.snapshot()
    _finite(arrays)
    assert math.isfinite(meta["selection"]["alpha"]) and math.isfinite(meta["selection"]["f"])
    s.snapshot(draft=True)
    for conj in (False, True):                          # both default-selection branches
        assert math.isfinite(s._peak_f(0.1, conj))
        for d in meta["c_detections" if conj else "nc_detections"][:2]:
            m, a = s.select(0.0, d["alpha"], conj)
            _finite(a)
    h, _ = s.hos()
    assert h["hos"] is None or all(math.isfinite(r["est"]) for r in h["hos"]["rows"])
    for _ in range(2):
        s.live_tick()
    _, a = s.snapshot(from_stream=True)
    _finite(a)


def test_fast_sc_plane(session):
    p = PRESETS[0]
    session.configure(p["spec"], {**p["view"], "n": 16384, "estimator": "fast-sc"}, keep_selection=False)
    meta, arrays = session.snapshot()
    _finite(arrays)
    assert meta["nc_threshold"] > 0 and meta["c_threshold"] > 0
