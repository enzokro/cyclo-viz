"""Recorded signals as scenes: the visualizer analyses a capture exactly as it analyses a recipe.

A `Recording` offers the part of the `Process` interface the engine reads. `render` is the record
itself, looped, so the live stream plays it forward without end. `exact` is False and there are no
atoms, so no theory is drawn and no theory labels the detections. The blind estimates do instead
(`cyclo.blind.label`). Uploads are kept newest-first within a byte budget and TTL, optionally backed
by a shared directory (`CYCLO_STORE_DIR`) so multi-worker deployments share uploaded captures.
"""
import json
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path

import torch

import cyclo_learn

MAX_BYTES = int(os.environ.get("CYCLO_MAX_UPLOAD_MB", "256")) << 20
STORE_TTL = float(os.environ.get("CYCLO_STORE_TTL", "3600"))
MIN_SAMPLES = 1 << 14            # the smallest analysis block
_KEY_RE = re.compile(r"^[0-9a-f]{16}$")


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
        self.name = Path(name).name or "recording"

    def render(self, n: int, n0: int = 0, device=None) -> torch.Tensor:
        "Samples n0 … n0 + n − 1 of the record repeated end to end."
        idx = (torch.arange(n) + n0) % len(self.x)
        return self.x[idx].to(device or "cpu")

    def info(self) -> dict:
        p = float((self.x.abs() ** 2).mean())
        return dict(name=self.name, n=len(self.x), power_db=10 * torch.log10(torch.tensor(p + 1e-30)).item())


class Store:
    """Uploaded recordings by id: newest first, evicting expired entries and oldest past `budget` bytes.

    When `root` is set (e.g. `CYCLO_STORE_DIR=/tmp/cyclo-recordings`), parsed complex64 buffers and
    JSON metadata are persisted atomically (pickle-free) so multiple server workers share uploads.
    """

    def __init__(self, budget: int = MAX_BYTES, root: str | Path | None = None, ttl: float = STORE_TTL):
        self.budget = budget
        self.ttl = ttl
        self.root = Path(root) if root else None
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
        self.items: OrderedDict[str, tuple[Recording, float]] = OrderedDict()
        self.lock = threading.Lock()              # uploads parse off the event loop; sessions read on the torch thread

    def _unlink(self, key: str) -> None:
        if self.root is None:
            return
        for ext in (".cf32", ".json"):
            try:
                (self.root / f"{key}{ext}").unlink()
            except FileNotFoundError:
                pass

    def _prune_locked(self, now: float, keep: str | None = None) -> None:
        if self.ttl > 0:
            expired = [k for k, (_, ts) in self.items.items() if k != keep and now - ts > self.ttl]
            for k in expired:
                self.items.pop(k, None)
                self._unlink(k)
        while sum(r.x.numel() * 8 for r, _ in self.items.values()) > self.budget and len(self.items) > 1:
            k, _ = self.items.popitem(last=False)
            if k == keep:
                break
            self._unlink(k)
        if self.root is None:
            return
        entries: list[tuple[float, int, str]] = []
        for p in self.root.glob("*.cf32"):
            key = p.stem
            if not _KEY_RE.match(key):
                continue
            try:
                st = p.stat()
            except FileNotFoundError:
                continue
            if self.ttl > 0 and key != keep and now - st.st_mtime > self.ttl:
                self.items.pop(key, None)
                self._unlink(key)
            else:
                entries.append((st.st_mtime, st.st_size, key))
        entries.sort()
        total = sum(sz for _, sz, _ in entries)
        for _, sz, key in entries:
            if total <= self.budget or key == keep:
                break
            self.items.pop(key, None)
            self._unlink(key)
            total -= sz

    def _write_disk(self, key: str, rec: Recording) -> None:
        if self.root is None:
            return
        data_tmp = self.root / f".{key}.{secrets.token_hex(4)}.cf32.tmp"
        meta_tmp = self.root / f".{key}.{secrets.token_hex(4)}.json.tmp"
        try:
            data_tmp.write_bytes(rec.x.contiguous().numpy().tobytes())
            meta_tmp.write_text(json.dumps({"name": rec.name}), encoding="utf-8")
            os.replace(data_tmp, self.root / f"{key}.cf32")
            os.replace(meta_tmp, self.root / f"{key}.json")
        except Exception:
            for p in (data_tmp, meta_tmp):
                p.unlink(missing_ok=True)
            raise

    def _read_disk(self, key: str, now: float) -> Recording | None:
        if self.root is None:
            return None
        data_p, meta_p = self.root / f"{key}.cf32", self.root / f"{key}.json"
        if not (data_p.is_file() and meta_p.is_file()):
            return None
        try:
            st = data_p.stat()
            if self.ttl > 0 and now - st.st_mtime > self.ttl:
                self._unlink(key)
                return None
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            raw = bytearray(data_p.read_bytes())
            if len(raw) % 8 != 0:
                return None
            x = torch.frombuffer(raw, dtype=torch.complex64).clone()
            os.utime(data_p, (now, now))
            return Recording(x, str(meta.get("name", "recording")))
        except (OSError, ValueError, json.JSONDecodeError):
            return None

    def add(self, raw: bytes, name: str) -> tuple[str, Recording]:
        safe_name = Path(name).name or "recording"
        if len(raw) > self.budget:
            raise OverflowError(f"{safe_name}: {len(raw) >> 20} MB, more than the {self.budget >> 20} MB a recording may be")
        rec = Recording(cyclo_learn.io.parse_signal(raw, safe_name), safe_name)
        key = secrets.token_hex(8)
        now = time.time()
        with self.lock:
            self._write_disk(key, rec)
            self.items[key] = (rec, now)
            self._prune_locked(now, keep=key)
        return key, rec

    def get(self, key: str) -> Recording:
        if not isinstance(key, str) or not _KEY_RE.match(key):
            raise KeyError(f"recording {key!r} is not loaded (the server restarted, or it was evicted): open it again")
        now = time.time()
        with self.lock:
            hit = self.items.get(key)
            if hit is not None:
                rec, ts = hit
                if self.ttl > 0 and now - ts > self.ttl:
                    self.items.pop(key, None)
                    self._unlink(key)
                else:
                    self.items[key] = (rec, now)
                    self.items.move_to_end(key)
                    if self.root is not None:
                        data_p = self.root / f"{key}.cf32"
                        if data_p.is_file():
                            try:
                                os.utime(data_p, (now, now))
                            except OSError:
                                pass
                    return rec
            disk_rec = self._read_disk(key, now)
            if disk_rec is not None:
                self.items[key] = (disk_rec, now)
                self._prune_locked(now, keep=key)
                return disk_rec
        raise KeyError(f"recording {key!r} is not loaded (the server restarted, or it was evicted): open it again")

    def delete(self, key: str) -> bool:
        if not isinstance(key, str) or not _KEY_RE.match(key):
            return False
        removed = False
        with self.lock:
            if key in self.items:
                self.items.pop(key, None)
                removed = True
            if self.root is not None and (self.root / f"{key}.cf32").exists():
                self._unlink(key)
                removed = True
        return removed

    def list(self) -> dict:
        "Inventory of active captures (newest first) and current storage budget/TTL status."
        now = time.time()
        rows: dict[str, dict] = {}
        with self.lock:
            self._prune_locked(now)
            for key, (rec, ts) in self.items.items():
                rows[key] = {
                    "id": key,
                    **rec.info(),
                    "bytes": rec.x.numel() * 8,
                    "age_s": round(max(0.0, now - ts), 1),
                    "ttl_s": round(max(0.0, self.ttl - (now - ts)), 1) if self.ttl > 0 else None,
                }
            if self.root is not None:
                for p in self.root.glob("*.cf32"):
                    key = p.stem
                    if not _KEY_RE.match(key) or key in rows:
                        continue
                    meta_p = self.root / f"{key}.json"
                    if not meta_p.is_file():
                        continue
                    try:
                        st = p.stat()
                        meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    rows[key] = {
                        "id": key,
                        "name": str(meta.get("name", "recording")),
                        "n": st.st_size // 8,
                        "power_db": None,
                        "bytes": st.st_size,
                        "age_s": round(max(0.0, now - st.st_mtime), 1),
                        "ttl_s": round(max(0.0, self.ttl - (now - st.st_mtime)), 1) if self.ttl > 0 else None,
                    }
        items = sorted(rows.values(), key=lambda r: r["age_s"])
        used = sum(r["bytes"] for r in items)
        return {
            "items": items,
            "used_bytes": used,
            "budget_bytes": self.budget,
            "ttl_s": self.ttl if self.ttl > 0 else None,
            "backing": "disk" if self.root is not None else "memory",
        }


STORE = Store(budget=MAX_BYTES, root=os.environ.get("CYCLO_STORE_DIR") or None, ttl=STORE_TTL)
