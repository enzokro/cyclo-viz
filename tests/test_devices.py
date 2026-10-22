"The estimators are device-agnostic: an accelerator gives the CPU's answer."
import pytest
import torch

import cyclo

DEVICES = [d for d in ("mps", "cuda") if (d == "mps" and torch.backends.mps.is_available()) or
           (d == "cuda" and torch.cuda.is_available())]


@pytest.mark.skipif(not DEVICES, reason="no accelerator")
@pytest.mark.parametrize("dev", DEVICES)
def test_accelerator_matches_cpu(dev):
    x = cyclo.build({"seed": 1, "noise_db": -10, "sources": [{"type": "linear", "rate": 0.1, "carrier": 0.05}]})
    s = x.render(1 << 15)
    for fn in (lambda v: cyclo.fam(v, 32).C, lambda v: cyclo.ssca(v, 32, conj=True).C,
               lambda v: cyclo.scf_slice(v, 0.1, 128)[2], lambda v: cyclo.cms(v, 64).C):
        a, b = fn(s), fn(s.to(dev)).cpu()
        assert torch.allclose(a, b, atol=2e-3, rtol=1e-3)
    taus = torch.arange(-32, 33)
    R0, R1 = cyclo.cyclic_autocorrelation(s, [0, 0.1], taus), cyclo.cyclic_autocorrelation(s.to(dev), [0, 0.1], taus).cpu()
    assert (R0 - R1).abs().max() < 3e-3 * R0.abs().max()           # float32 accumulation order differs
    d0, *_ = cyclo.search(s, 32)
    d1, *_ = cyclo.search(s.to(dev), 32)
    assert [round(d.alpha, 4) for d in d0] == [round(d.alpha, 4) for d in d1]


def test_inputs_of_any_dtype_give_the_complex64_answer():
    """Signals are complex64 by convention, but the public estimators take what callers hand them:
    a real float32 record (what `read_tim` returns for a real file), complex128, or a NumPy array.
    The cyclic moments once failed on all three ("expected m1 and m2 to have the same dtype")."""
    g = torch.Generator().manual_seed(2)
    xr = torch.randn(4096, generator=g)
    taus = torch.arange(-8, 9)
    ref = {"caf": cyclo.cyclic_autocorrelation(xr.to(torch.complex64), [0.0, 0.1], taus),
           "mean": cyclo.cyclic_mean(xr.to(torch.complex64), [0.0, 0.1]),
           "fam": cyclo.fam(xr.to(torch.complex64), 16).S, "slice": cyclo.scf_slice(xr.to(torch.complex64), 0.1, 64)[1]}
    for x in (xr, xr.to(torch.complex128), xr.numpy()):
        got = {"caf": cyclo.cyclic_autocorrelation(x, [0.0, 0.1], taus), "mean": cyclo.cyclic_mean(x, [0.0, 0.1]),
               "fam": cyclo.fam(torch.as_tensor(x), 16).S, "slice": cyclo.scf_slice(torch.as_tensor(x), 0.1, 64)[1]}
        for k in ref:
            assert torch.allclose(got[k].to(ref[k].dtype), ref[k], atol=1e-5, rtol=1e-4), (type(x), k)
