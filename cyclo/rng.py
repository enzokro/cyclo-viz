"""Counter-based random streams: item k depends only on (seed, key, k).

This is what makes every `cyclo` signal a deterministic function of absolute time — a single
realisation of an infinite time series (the fraction-of-time view) that can be rendered over
any window, in any order, with perfect continuity between windows. Live streaming, zooming
into a stretch of time, and re-rendering after a parameter change all see the *same* symbols.
"""
from collections import OrderedDict

import torch

_MASK = (1 << 64) - 1


def seed_of(*keys: int) -> int:
    "Mix integers into a 63-bit seed (SplitMix64 finaliser per key)."
    z = 0x9E3779B97F4A7C15
    for k in keys:
        z = ((z ^ (int(k) & _MASK)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 31)) * 0x94D049BB133111EB) & _MASK
        z ^= z >> 29
    return z & ((1 << 63) - 1)


class Stream:
    """An infinite random-access sequence of i.i.d. draws, generated in cached chunks.
    `draw(generator, n)` must return a tensor whose first dimension is n."""

    def __init__(self, draw, seed: int, key: int, chunk: int = 2048, cache: int = 64):
        self.draw, self.seed, self.key, self.chunk, self.cache = draw, seed, key, chunk, cache
        self._blocks = OrderedDict()

    def _block(self, c: int) -> torch.Tensor:
        if c in self._blocks:
            self._blocks.move_to_end(c)
            return self._blocks[c]
        g = torch.Generator().manual_seed(seed_of(self.seed, self.key, c))
        b = self.draw(g, self.chunk)
        self._blocks[c] = b
        if len(self._blocks) > self.cache:
            self._blocks.popitem(last=False)
        return b

    def get(self, k0: int, k1: int) -> torch.Tensor:
        "Items k0 … k1−1 (k may be negative: the series extends to −∞ too)."
        C = self.chunk
        c0, c1 = k0 // C, (k1 - 1) // C
        blk = torch.cat([self._block(c) for c in range(c0, c1 + 1)])
        return blk[k0 - c0 * C: k1 - c0 * C]


class Spread:
    "Chip stream of a direct-sequence spread signal: chip k = data[k // N] · code[k mod N]."

    def __init__(self, data: Stream, code: torch.Tensor):
        self.data, self.code = data, code.to(torch.complex128)

    def get(self, k0: int, k1: int) -> torch.Tensor:
        N = len(self.code)
        k = torch.arange(k0, k1)
        d0 = k0 // N
        d = self.data.get(d0, (k1 - 1) // N + 1)
        return d[torch.div(k, N, rounding_mode="floor") - d0] * self.code[k % N]
