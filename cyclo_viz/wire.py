"""Binary frames: [u32 header length][JSON header][pad to 8][raw little-endian arrays].

The header's `arrays` maps name → {dtype, shape, offset, complex}. Complex tensors travel as
interleaved float32 (…, 2). The browser reads them as zero-copy Float32Array views.
"""
import json
import struct

import numpy as np
import torch


def _np(a):
    if torch.is_tensor(a):
        a = a.detach().cpu()
        if a.is_complex():
            a = torch.view_as_real(a.to(torch.complex64).contiguous())
            return a.numpy(), True
        return a.to(torch.float32).numpy(), False
    a = np.asarray(a)
    if np.iscomplexobj(a):
        return np.stack([a.real, a.imag], -1).astype(np.float32), True
    return a.astype(np.float32), False


def pack(kind: str, meta: dict, arrays: dict) -> bytes:
    bufs, spec, off = [], {}, 0
    for name, a in arrays.items():
        arr, cplx = _np(a)
        arr = np.ascontiguousarray(arr, dtype="<f4")
        spec[name] = {"shape": list(arr.shape), "offset": off, "complex": cplx}
        bufs.append(arr.tobytes())
        off += arr.nbytes
    header = json.dumps({"type": kind, "meta": meta, "arrays": spec}, default=_json_default).encode()
    pad = (-(4 + len(header))) % 8
    return struct.pack("<I", len(header) + pad) + header + b" " * pad + b"".join(bufs)


def _json_default(o):
    if isinstance(o, complex):
        return [o.real, o.imag]
    if torch.is_tensor(o):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))
