"""Backwards-compatible alias for `cyclo_learn`.

The core PyTorch library now lives in `cyclo_learn`. Importing `cyclo` or any submodule
(`cyclo.scf`, `cyclo.theory`, `cyclo.blind`, …) resolves directly to the corresponding
`cyclo_learn` module object so existing code, tests, and notebooks keep working unchanged.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys

import cyclo_learn as _target
from cyclo_learn import *  # noqa: F401, F403
from cyclo_learn import __all__, __version__  # noqa: F401


class _CycloAliasLoader(importlib.abc.Loader):
    def __init__(self, target_name: str):
        self.target_name = target_name
        self._orig_spec = None
        self._orig_pkg = None

    def create_module(self, spec):
        mod = importlib.import_module(self.target_name)
        self._orig_spec = getattr(mod, "__spec__", None)
        self._orig_pkg = getattr(mod, "__package__", None)
        sys.modules[spec.name] = mod
        return mod

    def exec_module(self, module):
        # Restore the target module's own __spec__/__package__ so relative imports inside
        # `cyclo_learn.*` never see a mismatched `cyclo` parent spec.
        if self._orig_spec is not None:
            module.__spec__ = self._orig_spec
        if self._orig_pkg is not None:
            module.__package__ = self._orig_pkg
        return None


class _CycloAliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith("cyclo."):
            return None
        target_name = "cyclo_learn." + fullname.removeprefix("cyclo.")
        try:
            target_spec = importlib.util.find_spec(target_name)
        except (ImportError, ValueError):
            return None
        if target_spec is None:
            return None
        return importlib.machinery.ModuleSpec(
            fullname,
            _CycloAliasLoader(target_name),
            is_package=target_spec.submodule_search_locations is not None,
        )


if not any(isinstance(f, _CycloAliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _CycloAliasFinder())


def __getattr__(name: str):
    return getattr(_target, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_target)))
