"""Package build hooks: bundle docs/errata.md into cyclo_viz/static/data/errata.md inside
both sdist and wheel archives while keeping docs/errata.md the single source of truth in git."""
import shutil
from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py
from setuptools.command.sdist import sdist as _sdist


def _find_errata() -> Path | None:
    here = Path(__file__).resolve().parent
    for cand in (
        here.parents[1] / "docs" / "errata.md" if len(here.parents) > 1 else None,
        here / "src" / "cyclo_viz" / "static" / "data" / "errata.md",
    ):
        if cand is not None and cand.is_file():
            return cand
    return None


class sdist(_sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        src = _find_errata()
        if src is not None:
            dst = Path(base_dir) / "src" / "cyclo_viz" / "static" / "data" / "errata.md"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


class build_py(_build_py):
    def run(self):
        super().run()
        src = _find_errata()
        if src is not None:
            dst = Path(self.build_lib) / "cyclo_viz" / "static" / "data" / "errata.md"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


setup(cmdclass={"sdist": sdist, "build_py": build_py})
