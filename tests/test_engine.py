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
            assert "slice_E" in a
    h, _ = s.hos()
    assert h["hos"] is None or all(math.isfinite(r["est"]) for r in h["hos"]["rows"])
    assert "candidates" in h["blind"]
    for _ in range(2):
        _, la = s.live_tick()
        _finite(la)
    _, a = s.snapshot(from_stream=True)
    _finite(a)


def test_fast_sc_plane(session):
    p = PRESETS[0]
    session.configure(p["spec"], {**p["view"], "n": 16384, "estimator": "fast-sc"}, keep_selection=False)
    meta, arrays = session.snapshot()
    _finite(arrays)
    assert meta["nc_threshold"] > 0 and meta["c_threshold"] > 0


@pytest.mark.parametrize("rate", [1 / 3, 0.1], ids=["T3", "T10"])
def test_fingerprint_error_bars_are_honest(rate):
    """The standard errors are batch means over the record, so |estimate − theory| is a few of them
    at most — at every order, aliased harmonics included (a formula √(E|x|^{2n}/N_sym) overstated
    the 2nd order fivefold and understated the 6th almost threefold)."""
    s = Session(device="cpu")
    s.configure({"seed": 3, "noise_db": -10, "sources": [{"type": "linear", "constellation": "bpsk", "rate": rate,
                                                           "carrier": 0.05}]}, {"n": 65536}, keep_selection=False)
    s.snapshot()
    rows = s.hos()[0]["hos"]["rows"]
    z = [abs(r["est"] - r["theory"]) / r["se"] for r in rows if r["theory"] is not None]
    assert len(z) == 45 and max(z) < 4.5


def test_a_recording_is_a_scene(session, tmp_path):
    """A capture goes through every path a recipe does. No theory is drawn; the detections are
    explained by the blind estimates instead (rect BPSK, 1/T = 0.1, f₀ = 0.05, as Spooner's gallery
    signal); the block never exceeds the record, which looping would make periodic in its length."""
    import cyclo
    from cyclo_viz.recording import STORE
    x = cyclo.build({"seed": 4, "noise_db": -10, "sources": [{"type": "linear", "constellation": "bpsk", "rate": 0.1,
                                                               "carrier": 0.05, "pulse": "rect"}]}).render(40000)
    cyclo.write_tim(tmp_path / "bpsk.tim", x)
    key, rec = STORE.add((tmp_path / "bpsk.tim").read_bytes(), "bpsk.tim")
    s = session
    s.configure({"recording": key}, {"n": 65536, "nchan": 64}, keep_selection=False)
    meta, arrays = s.snapshot()
    _finite(arrays)
    assert meta["n"] == 32768 and not meta["exact"] and "nc_C_theory" not in arrays
    assert meta["recording"]["name"] == "bpsk.tim" and meta["recording"]["n"] == 40000
    out, _ = s.hos()
    b = out["blind"]
    assert abs(b["rate"] - 0.1) < 1e-5 and abs(b["f0"] - 0.05) < 1e-5 and out["hos"] is not None
    assert out["hos"]["carrier_stat"] > 1e3                    # BPSK's x² tone: overwhelming evidence
    got = {(l["conj"], l["label"]) for l in b["labels"]}
    assert {(False, "1/T"), (True, "2f₀"), (True, "2f₀+1/T"), (True, "2f₀-1/T")} <= got, got
    s.live_tick()
    with pytest.raises(KeyError, match="open it again"):
        s.configure({"recording": "0123456789abcdef"})


def test_theory_is_reused_across_realisations():
    "A new seed changes the realisation, not the expectation: the theory plane is not recomputed."
    s = Session("cpu")
    spec = {"seed": 1, "noise_db": -10, "sources": [{"type": "linear", "rate": 0.1, "carrier": 0.05}]}
    s.configure(spec, {"n": 16384, "nchan": 64})
    first, _ = s.snapshot()
    s.configure({**spec, "seed": 2})
    again, _ = s.snapshot()
    assert len(s.theory_cache) == 2 and again["nc_theory"] == first["nc_theory"]
    s.configure({**spec, "noise_db": -3})                       # the noise level is part of the scene
    s.snapshot()
    assert len(s.theory_cache) == 4


def test_a_scene_whose_theory_is_too_costly_goes_without(monkeypatch):
    """Exact theory can take minutes (a periodic warp on OFDM pairs a thousand Bessel-sideband
    atoms). Past the budget the scene shows estimates only, says why, and does not try again."""
    import cyclo_viz.engine as engine
    monkeypatch.setattr(engine, "THEORY_BUDGET", 0.0)
    s = Session("cpu")
    s.configure({"seed": 1, "noise_db": -10, "sources": [{"type": "linear", "rate": 0.1}]},
                {"n": 16384, "nchan": 64, "alpha_max": 0.5})
    meta, arrays = s.snapshot()
    assert not meta["exact"] and "estimates only" in meta["theory_note"]
    assert not any(k.endswith("_theory") for k in arrays) and "nc_C" in arrays and meta["nc_detections"]
    monkeypatch.setattr(engine, "THEORY_BUDGET", 60.0)            # remembered: not retried per snapshot
    meta, _ = s.snapshot()
    assert not meta["exact"] and len(s.theory_cache) == 0
    m, a = s.select(0.0, 0.1, False)
    assert "slice_C_theory" not in a


def test_replacing_source_matches_preset_and_flushes_live_buffer():
    """Starting in BPSK, playing live, then replacing BPSK with default Impacts and adapted analysis
    flushes the old BPSK live buffer and produces the exact same theoretical coherences as Bearing fault."""
    import cyclo
    pmap = {p["id"]: p for p in PRESETS}
    schema_src = {e["name"]: {p["name"]: p["default"] for p in e["params"]} for e in cyclo.schema()["sources"]}

    # Session A: BPSK -> live_tick -> remove BPSK -> add default Impacts with adapted (alpha_max=0.05, n=16384)
    sA = Session("cpu")
    sA.configure(pmap["bpsk"]["spec"], {**pmap["bpsk"]["view"], "n": 16384}, keep_selection=False)
    sA.snapshot()
    sA.live_tick()
    assert sA.live["buf"] is not None

    composed_spec = {"seed": 1, "noise_db": pmap["bpsk"]["spec"]["noise_db"], "noise": True,
                     "sources": [{"type": "impacts", **schema_src["impacts"]}]}
    sA.configure(composed_spec, {"alpha_max": 0.05, "n": 16384}, keep_selection=False)
    assert sA.live["buf"] is None                                  # old BPSK live samples flushed immediately
    mA, aA = sA.snapshot()

    # Session B: direct Bearing fault preset at same N
    sB = Session("cpu")
    sB.configure(pmap["bearing"]["spec"], {**pmap["bearing"]["view"], "n": 16384}, keep_selection=False)
    mB, aB = sB.snapshot()

    assert torch.allclose(aA["nc_C_theory"], aB["nc_C_theory"], atol=1e-6)
    assert [round(t["strength"], 4) for t in mA["nc_theory"]] == [round(t["strength"], 4) for t in mB["nc_theory"]]
    assert abs(mA["selection"]["alpha"] - 0.008) < 1e-3 and abs(mB["selection"]["alpha"] - 0.008) < 1e-3


def test_cpu_live_tick_uses_smooth_len():
    "CY-23: on CPU, live_tick uses smooth_len frames rather than truncating to a power of two."
    s = Session("cpu")
    s.configure(PRESETS[0]["spec"], {"n": 16384, "nchan": 64, "live_chunk": 2048, "live_frames": 512}, keep_selection=False)
    s.snapshot()
    for _ in range(3):
        m, _ = s.live_tick()
    # buf = 6144 samples -> frames_avail = (6144 - 64)//16 + 1 = 381 -> smooth_len(381, 4) = 360 (not pow2 256)
    dt = m["resolution"]["dt"]
    assert dt > 256 * 16, dt
