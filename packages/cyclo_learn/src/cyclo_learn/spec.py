"""Declarative signals: parameter schemas, registries, and `build(spec) → Process`.

A spec is plain data (JSON-able), so a UI, a config file or a test can describe a scene:

    {"seed": 1, "noise_db": -10,
     "sources": [{"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05}],
     "channel": [{"type": "multipath", "delay": 3.5, "level_db": -6}]}

Sources are summed, the channel operators applied in order, then white noise is added.
Every recipe declares its parameters (`Param`) — high-level knobs first, low-level ones
flagged `advanced` — and the UI renders controls straight from that schema.
"""
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from ._util import db2pow
from .process import ZERO, Process, awgn


@dataclass
class Param:
    name: str
    default: Any
    label: str = ""
    kind: str = "float"            # float · int · choice · bool
    lo: float | None = None
    hi: float | None = None
    step: float | None = None
    log: bool = False
    choices: list | None = None
    unit: str = ""
    advanced: bool = False
    doc: str = ""

    def __post_init__(self):
        self.label = self.label or self.name
        if self.choices is not None:
            self.kind = "choice"
        elif isinstance(self.default, bool):
            self.kind = "bool"
        elif isinstance(self.default, int) and self.kind == "float":
            self.kind = "int"

    def coerce(self, v):
        if self.kind in ("float", "int"):                  # lo/hi bound the UI's slider, not the
            x = float(v)                                   # physics; a non-number is never valid
            if not math.isfinite(x):
                raise ValueError(f"{self.name}: {v!r} is not a finite number")
            return x if self.kind == "float" else int(round(x))
        if self.kind == "bool":
            return bool(v)
        if v not in self.choices:
            raise ValueError(f"{self.name}: {v!r} not in {self.choices}")
        return v


@dataclass
class Entry:
    name: str
    fn: Callable
    params: list[Param]
    label: str
    group: str = ""
    doc: str = ""
    extra: dict = field(default_factory=dict)

    def schema(self):
        return {"name": self.name, "label": self.label, "group": self.group, "doc": self.doc,
                "params": [asdict(p) for p in self.params], **self.extra}

    def resolve(self, given: dict) -> dict:
        known = {p.name: p for p in self.params}
        out = {p.name: p.default for p in self.params}
        for k, v in given.items():
            if k in known:
                out[k] = known[k].coerce(v)
        return out


SOURCES: dict[str, Entry] = {}
CHANNELS: dict[str, Entry] = {}


def source(name, label, params, group="", doc="", **extra):
    "Register a signal recipe  fn(**params, key=, seed=) → Process."
    def deco(fn):
        SOURCES[name] = Entry(name, fn, params, label, group, doc, extra)
        return fn
    return deco


def channel(name, label, params, doc="", **extra):
    "Register a channel operator  fn(process, **params) → Process."
    def deco(fn):
        CHANNELS[name] = Entry(name, fn, params, label, "channel", doc, extra)
        return fn
    return deco


def build(spec: dict) -> Process:
    "Turn a declarative spec into a Process (sources → channel → noise)."
    from . import channel as _c, signals as _s  # noqa: F401  (populate registries)
    if not isinstance(spec, dict):
        raise ValueError("spec must be a dictionary")
    seed = int(spec.get("seed", 0))
    raw_sources = spec.get("sources", [])
    raw_channels = spec.get("channel", [])
    if not isinstance(raw_sources, list) or len(raw_sources) > 16:
        raise ValueError("sources must be a list of at most 16 items")
    if not isinstance(raw_channels, list) or len(raw_channels) > 16:
        raise ValueError("channel must be a list of at most 16 items")
    procs, keys = [], set()
    for i, src in enumerate(raw_sources):
        if not isinstance(src, dict):
            raise ValueError(f"source #{i} must be an object")
        if not src.get("enabled", True):
            continue
        if src.get("type") not in SOURCES:
            raise KeyError(f"unknown source type {src.get('type')!r}")
        e = SOURCES[src["type"]]
        key = int(src.get("key", i + 1))
        if key in keys:                     # a key names a source's random streams: two sources sharing
            raise ValueError(f"two sources share key {key}: their streams would be one")   # one are one
        keys.add(key)
        procs.append(e.fn(**e.resolve(src), key=key, seed=seed))
    x: Process = sum(procs[1:], procs[0]) if procs else ZERO
    for i, op in enumerate(raw_channels):                              # a seeded op draws its own
        if not isinstance(op, dict):
            raise ValueError(f"channel #{i} must be an object")
        if not op.get("enabled", True):                                 # randomness, keyed by position
            continue
        if op.get("type") not in CHANNELS:
            raise KeyError(f"unknown channel type {op.get('type')!r}")
        e = CHANNELS[op["type"]]
        x = e.fn(x, **e.resolve(op), **({"seed": seed, "key": i} if e.extra.get("seeded") else {}))
    if spec.get("noise", True) and spec.get("noise_db") is not None:
        ndb = float(spec["noise_db"])
        if not math.isfinite(ndb):
            raise ValueError("noise_db must be finite")
        x = x + awgn(db2pow(ndb), seed=seed)
    return x


def schema() -> dict:
    "Everything a UI needs to render controls for every recipe and channel operator."
    from . import channel as _c, signals as _s  # noqa: F401
    return {"sources": [e.schema() for e in SOURCES.values()],
            "channel": [e.schema() for e in CHANNELS.values()]}
