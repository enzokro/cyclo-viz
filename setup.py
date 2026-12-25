"""Package build hook: bundle docs/errata.md into cyclo_viz/static/data/errata.md inside wheels
while keeping docs/errata.md as the single source of truth in the repository."""
import shutil
from pathlib import Path
from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class build_py(_build_py):
    def run(self):
        super().run()
        src = Path(__file__).resolve().parent / "docs" / "errata.md"
        if src.is_file():
            dst = Path(self.build_lib) / "cyclo_viz" / "static" / "data" / "errata.md"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


setup(cmdclass={"build_py": build_py})
