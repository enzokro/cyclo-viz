"""The CSP Blog's .tim format: what is written is read back bit for bit, the bytes are the published
layout (int32 type, int32 count, little-endian float32), and a malformed file is refused in words."""
import struct

import pytest
import torch

import cyclo


def test_round_trip(tmp_path):
    x = cyclo.build({"seed": 1, "noise_db": -10, "sources": [{"type": "linear", "rate": 0.1}]}).render(1000)
    cyclo.write_tim(tmp_path / "c.tim", x)
    y = cyclo.read_tim(tmp_path / "c.tim")
    assert y.dtype == torch.complex64 and torch.equal(y, x.to(torch.complex64))
    r = torch.randn(77)
    cyclo.write_tim(tmp_path / "r.tim", r)
    assert torch.equal(cyclo.read_tim(tmp_path / "r.tim"), r)


def test_layout(tmp_path):
    cyclo.write_tim(tmp_path / "a.tim", torch.tensor([1 + 2j, -3.5 + 0.25j]))
    raw = (tmp_path / "a.tim").read_bytes()
    assert raw == struct.pack("<ii4f", 2, 2, 1.0, 2.0, -3.5, 0.25)


@pytest.mark.parametrize("raw,words", [(b"\x02\x00", "too short"), (struct.pack("<ii", 3, 0), "type flag"),
                                       (struct.pack("<ii3f", 2, 2, 1, 2, 3), "expected 24")])
def test_malformed_is_refused(tmp_path, raw, words):
    (tmp_path / "bad.tim").write_bytes(raw)
    with pytest.raises(ValueError, match=words):
        cyclo.read_tim(tmp_path / "bad.tim")


def test_other_formats(tmp_path):
    "NumPy arrays (never unpickled) and raw complex float32, the format of GNU Radio's file sink."
    import io

    import numpy as np
    x = torch.randn(300, dtype=torch.complex64)
    buf = io.BytesIO()
    np.save(buf, x.numpy())
    assert torch.equal(cyclo.io.parse_signal(buf.getvalue(), "a.npy"), x)
    assert torch.equal(cyclo.io.parse_signal(torch.view_as_real(x).numpy().astype("<f4").tobytes(), "a.cf32"), x)
    obj = io.BytesIO()
    np.save(obj, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    for raw, name, words in [(obj.getvalue(), "o.npy", "not a plain"), (b"\0" * 12, "a.cf32", "whole number"),
                             (b"", "a.wav", "unknown format")]:
        with pytest.raises(ValueError, match=words):
            cyclo.io.parse_signal(raw, name)
