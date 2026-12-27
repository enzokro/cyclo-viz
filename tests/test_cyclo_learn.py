"""Tests for `cyclo_learn` notebook/agent API and backwards-compatible `cyclo` alias shim."""
import json

import pytest

import cyclo
import cyclo.scf
import cyclo.theory
import cyclo_learn as cl


def test_cyclo_shim_aliases_exact_cyclo_learn_modules():
    assert cyclo.scf is cl.scf
    assert cyclo.theory is cl.theory
    assert cyclo.blind is cl.blind
    assert cyclo.detect is cl.detect
    assert cyclo.hos is cl.hos


def test_presets_catalog_and_experiment_compare():
    ids = cl.list_presets()
    assert len(ids) == 16 and "bearing" in ids and "bpsk" in ids
    exp = cl.Experiment.from_preset("bpsk", n=16384, nchan=64)
    cmp = exp.compare(0.1, conj=False, nchan=256)
    assert cmp.median_offset_db is not None and abs(cmp.median_offset_db) < 0.5
    assert cmp.coherence_mae is not None and cmp.coherence_mae < 0.05
    assert cmp.within_2sigma_frac is not None and cmp.within_2sigma_frac > 0.7
    assert "cyclo_learn" in cmp._repr_html_()
    assert "Experiment" in exp._repr_html_()

    summary = json.loads(exp.to_json())
    assert summary["title"] == "BPSK" and summary["exact"] is True
    assert any(abs(d["alpha"] - 0.1) < 1e-3 for d in summary["detections_nc"])
    assert summary["blind"]["rate"] == pytest.approx(0.1, abs=1e-4)
    assert summary["blind"]["f0"] == pytest.approx(0.05, abs=1e-4)

    with pytest.raises(KeyError, match="unknown preset"):
        cl.preset("nonexistent")
