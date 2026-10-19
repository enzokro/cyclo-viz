"""Recorded signals as scenes: the visualizer analyses a capture exactly as it analyses a recipe.

A `Recording` offers the part of the `Process` interface the engine reads. `render` is the record
itself, looped, so the live stream plays it forward without end. `exact` is False and there are no
atoms, so no theory is drawn and no theory labels the detections. The blind estimates do instead
(`cyclo.blind.label`). Uploads are kept in memory, newest first, within a byte budget.
"""
import secrets
import threading
from collections import OrderedDict

import torch

import cyclo

MAX_BYTES = 256 << 20            # what one upload may be, and what the store keeps in all
MIN_SAMPLES = 1 << 14            # the smallest analysis block


class Recording:
    exact = False
    noise = 0.0
    atoms = ()
    sources = ()

    def __init__(self, x: torch.Tensor, name: str):
        x = torch.as_tensor(x).flatten()
        if len(x) < MIN_SAMPLES:
            raise ValueError(f"{name}: {len(x)} samples; the analysis needs at least {MIN_SAMPLES}")
        if not bool(torch.isfinite(torch.view_as_real(x) if x.is_complex() else x).all()):
            raise ValueError(f"{name}: contains NaN or infinite samples")
        self.x = x.to(torch.complex64).cpu()
        self.name = name

    def render(self, n: int, n0: int = 0, device=None) -> torch.Tensor:
        "Samples n0 … n0 + n − 1 of the record repeated end to end."
        idx = (torch.arange(n) + n0) % len(self.x)
        return self.x[idx].to(device or "cpu")

    def info(self) -> dict:
        p = float((self.x.abs() ** 2).mean())
        return dict(name=self.name, n=len(self.x), power_db=10 * torch.log10(torch.tensor(p + 1e-30)).item())


class Store:
    "Uploaded recordings by id: newest first, evicting the oldest past `budget` bytes."

    def __init__(self, budget: int = MAX_BYTES):
        self.budget = budget
        self.items: OrderedDict[str, Recording] = OrderedDict()
        self.lock = threading.Lock()              # uploads parse off the event loop; sessions read on the torch thread

    def add(self, raw: bytes, name: str) -> tuple[str, Recording]:
        if len(raw) > self.budget:
            raise OverflowError(f"{name}: {len(raw) >> 20} MB, more than the {self.budget >> 20} MB a recording may be")
        rec = Recording(cyclo.io.parse_signal(raw, name), name)
        key = secrets.token_hex(8)
        with self.lock:
            self.items[key] = rec
            while sum(r.x.numel() * 8 for r in self.items.values()) > self.budget and len(self.items) > 1:
                self.items.popitem(last=False)
        return key, rec

    def get(self, key: str) -> Recording:
        with self.lock:
            if key not in self.items:
                raise KeyError(f"recording {key!r} is not loaded (the server restarted, or it was evicted): open it again")
            self.items.move_to_end(key)
            return self.items[key]


STORE = Store()
