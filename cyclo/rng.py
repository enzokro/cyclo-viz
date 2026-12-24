"""Counter-based random streams: item k depends only on (seed, key, k).

This is what makes every `cyclo` signal a deterministic function of absolute time — a single
realisation of an infinite time series (the fraction-of-time view) that can be rendered over
any window, in any order, with perfect continuity between windows. Live streaming, zooming
into a stretch of time, and re-rendering after a parameter change all see the *same* symbols.
"""
import math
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
        self._blocks: OrderedDict[int, torch.Tensor] = OrderedDict()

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


def hash_uniform(seed: int, key: int, level: int, idx) -> torch.Tensor:
    "Uniforms in [0, 1) addressed by (seed, key, level, idx): SplitMix64 on uint64, vectorised."
    import numpy as np
    z = np.asarray(idx, dtype=np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        z = z * np.uint64(0x9E3779B97F4A7C15) + np.uint64(seed_of(seed, key, level))
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return torch.from_numpy((z >> np.uint64(11)).astype(np.float64) * 2.0 ** -53)


class Walk:
    """An infinite i.i.d. ±1 sequence α_k whose prefix sums S_k = Σ_{j<k} α_j are known *mod W*
    at any k in O(log k) — what continuous-phase modulation needs to be a function of absolute time
    (its phase remembers every symbol ever sent).

    A dyadic tree over 2^D symbols, k ∈ [−2^{D−1}, 2^{D−1}): each node holds its block's sum mod W.
    The root is drawn from the exact law of a 2^D-step walk mod W; each left child from its exact
    law given the parent, P(u | v) = P_n(u)·P_n(v − u)/P_{2n}(v) with P_n(v) = (1/W)·Σ_j cos^n(2πj/W)
    ·e^{i2πjv/W}; the right child is v − u. Every draw is addressed by (level, node), so the leaves
    are i.i.d. fair ±1 and any window is consistent with every other. W must be ≥ 3."""

    def __init__(self, W: int, seed: int, key: int, D: int = 48):
        if W < 3:
            raise ValueError(f"the walk's modulus must be at least 3, not {W}")
        self.W, self.seed, self.key, self.D = W, seed, key, D
        j = torch.arange(W, dtype=torch.float64)
        v = torch.arange(W, dtype=torch.float64)
        E = torch.exp(2j * torch.pi * j[:, None] * v[None, :] / W)          # (j, v)

        def law(n):                                                          # P_n over v, n = 2^ℓ
            c = torch.cos(2 * torch.pi * j / W).to(torch.complex128)
            cn = torch.where(c.abs() < 1, c ** min(n, 1 << 60), c ** (n % 2 + 2))  # |c| < 1 underflows
            return (cn[:, None] * E).sum(0).real.clamp(min=0) / W
        self._cdf = {}
        for lvl in range(1, D + 1):
            Ph = law(1 << (lvl - 1))
            V, U = v.long()[:, None], v.long()[None, :]                       # rows: parent, cols: left
            joint = Ph[U] * Ph[(V - U) % W]                                   # P_n(u)·P_n(v − u)
            cond = joint / joint.sum(1, keepdim=True).clamp(min=1e-300)
            self._cdf[lvl] = torch.cumsum(cond, 1)
        self._root = torch.cumsum(law(1 << D), 0)

    def get(self, k0: int, k1: int):
        "(α_k for k0 ≤ k < k1 as ±1 int64, S_{k0} = Σ_{j<k0} α_j mod W)."
        W, D = self.W, self.D
        leaf = torch.arange(k0, k1, dtype=torch.int64) + (1 << (D - 1))
        u0 = hash_uniform(self.seed, self.key, D + 1, [0])
        v = torch.searchsorted(self._root, u0).clamp(max=W - 1).expand(len(leaf)).clone()
        pre = torch.zeros_like(leaf)                                         # Σ of blocks left of the leaf
        for lvl in range(D, 0, -1):
            node = leaf >> lvl
            u = hash_uniform(self.seed, self.key, lvl, node.numpy())
            left = torch.searchsorted(self._cdf[lvl][v], u[:, None]).squeeze(1).clamp(max=W - 1)
            right = (leaf >> (lvl - 1)) & 1
            pre = torch.where(right == 1, (pre + left) % W, pre)
            v = torch.where(right == 1, (v - left) % W, left)
        alpha = torch.where(v == 1, 1, -1)
        return alpha, int(pre[0]) if len(pre) else 0


class Wiener:
    """A Wiener process W(t) at any real time t (samples): E[(W(t+τ) − W(t))²] = var·|τ|, the same
    path whatever window or order it is evaluated in. Lévy's construction on a dyadic tree over
    [−2^{D−1}, 2^{D−1}): given W at an interval's ends, its midpoint is their mean plus
    N(0, var·ℓ/4), drawn from (level, node). Refined to 2^{−fine} of a sample and linear below."""

    def __init__(self, var: float, seed: int, key: int, D: int = 44, fine: int = 4):
        self.var, self.seed, self.key, self.D, self.F = float(var), seed, key, D, fine

    def _normal(self, level, idx):
        u = hash_uniform(self.seed, self.key, level, idx.numpy()).clamp(2.0 ** -54, 1 - 2.0 ** -54)
        return math.sqrt(2) * torch.erfinv(2 * u - 1)

    def at(self, t: torch.Tensor) -> torch.Tensor:
        D, F = self.D, self.F
        x = (torch.as_tensor(t, dtype=torch.float64) + 2.0 ** (D - 1)) * 2.0 ** F   # in finest cells
        a = torch.zeros_like(x)
        b = math.sqrt(self.var * 2.0 ** D) * self._normal(D + F + 1, torch.zeros(1, dtype=torch.int64)).expand_as(x)
        for lvl in range(D + F, 0, -1):                       # interval of 2^lvl finest cells
            node = torch.floor(x / 2.0 ** lvl).long()
            mid = (a + b) / 2 + math.sqrt(self.var * 2.0 ** (lvl - F) / 4) * self._normal(lvl, node)
            right = (torch.floor(x / 2.0 ** (lvl - 1)).long() & 1) == 1
            a, b = torch.where(right, mid, a), torch.where(right, b, mid)
        w = x - torch.floor(x)
        return a + (b - a) * w
