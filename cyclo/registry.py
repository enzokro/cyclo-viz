"""One contract for the estimators, and the registry the visualizer chooses them from.

Every estimator takes the signal first, then its defining arguments positionally (the cycle
frequency of a slice, the channel count of a plane), then every option by keyword. The signal is
converted at that boundary (`_util.as_signal`: 1-D complex64 on its device, whatever array-like
it arrives as). The channel count is `nchan` everywhere: `nfft=` is still accepted where it was
the name, and options once passed positionally still are, each with a DeprecationWarning.

`ESTIMATORS` maps a name to an `Estimator`: the function, what it returns ('plane', 'slice',
'spectrum', 'moments', 'search'), and for the planes the visualizer shows, how to draw one
(`image`, pooled onto a display grid) and its H₀ guide level for a false-alarm probability
(`guide`)."""
import functools
import inspect
import warnings
from dataclasses import dataclass, replace
from typing import Callable

from ._util import as_signal


@dataclass(frozen=True)
class Estimator:
    name: str
    kind: str
    fn: Callable
    conj: bool = True                      # has a conjugate form
    image: Callable | None = None          # (x, nchan, *, conj, rows, cols, alpha_range, n0) -> dict
    guide: Callable | None = None          # (image dict, pfa) -> |C| level


ESTIMATORS: dict[str, Estimator] = {}


def contract(name: str, legacy=(), aliases=None):
    """Give `fn` the contract above: its signal converted, `legacy` (in order, the options its
    earlier signature took positionally after its defining arguments) and `aliases` (old keyword
    names to current ones) still accepted, each with a DeprecationWarning."""
    aliases = aliases or {}

    def deco(fn):
        n_pos = sum(p.kind is p.POSITIONAL_OR_KEYWORD for p in inspect.signature(fn).parameters.values())

        @functools.wraps(fn)
        def wrapper(*args, **kw):
            if len(args) > n_pos:
                extra = args[n_pos:]
                if len(extra) > len(legacy):
                    raise TypeError(f"{name}() takes {n_pos} positional arguments but {len(args)} were given")
                names = legacy[:len(extra)]
                warnings.warn(f"cyclo.{name}: pass {', '.join(names)} by keyword", DeprecationWarning, stacklevel=2)
                for k, v in zip(names, extra):
                    if k in kw:
                        raise TypeError(f"{name}() got multiple values for argument {k!r}")
                    kw[k] = v
                args = args[:n_pos]
            for old, new in aliases.items():
                if old in kw:
                    warnings.warn(f"cyclo.{name}: {old}= is now {new}=", DeprecationWarning, stacklevel=2)
                    if new in kw:
                        raise TypeError(f"{name}() got both {old}= and {new}=")
                    kw[new] = kw.pop(old)
            if args:
                args = (as_signal(args[0]),) + tuple(args[1:])
            elif "x" in kw:
                kw["x"] = as_signal(kw["x"])
            return fn(*args, **kw)
        return wrapper
    return deco


def estimator(name: str, kind: str, legacy=(), aliases=None, conj: bool = True):
    "`contract`, and register the function in ESTIMATORS as `name`."
    def deco(fn):
        wrapper = contract(name, legacy, aliases)(fn)
        ESTIMATORS[name] = Estimator(name, kind, wrapper, conj)
        return wrapper
    return deco


def attach(name: str, **views):
    "Add display views (`image`, `guide`) to a registered estimator."
    ESTIMATORS[name] = replace(ESTIMATORS[name], **views)
