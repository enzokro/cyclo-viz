"""External reference data, fetched on demand into a cache and verified — never redistributed.

The cache is `$CYCLO_CACHE`, else `~/.cache/cyclo`. Every archive is pinned by its SHA-256: if a
publisher changes a file, validation stops and says so rather than comparing against something
else. Archives are unpacked member by member, by base name only, so no path inside one can
write outside the cache.
"""
import hashlib
import os
import urllib.request
import zipfile
from pathlib import Path

ARCHIVES = {
    "verification": ("https://cyclostationary.blog/wp-content/uploads/2022/12/theory_and_meas_functions_3.zip",
                     "c8686df7da38673d5d8776606d17d33a16bb69bc15e0dcf8e7667fe6d27f386a"),
    "gallery": ("https://cyclostationary.blog/wp-content/uploads/2019/04/gallery_signal_files_2.zip",
                "4cea806a543d260cbfe43f045b5cf63a5ca388a822c15f9e9e6dbc0f3f7ac382"),
}


def cache() -> Path:
    return Path(os.environ.get("CYCLO_CACHE", Path.home() / ".cache" / "cyclo"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def archive(name: str) -> Path:
    "The directory holding the unpacked archive `name`, downloading and verifying it first if need be."
    url, digest = ARCHIVES[name]
    root = cache() / name
    done = root / ".verified"
    if done.exists() and done.read_text() == digest:
        return root
    root.mkdir(parents=True, exist_ok=True)
    z = root.with_suffix(".zip")
    if not z.exists() or _sha256(z) != digest:
        req = urllib.request.Request(url, headers={"User-Agent": "cyclo-validation"})
        with urllib.request.urlopen(req, timeout=120) as r, open(z, "wb") as fh:
            while block := r.read(1 << 20):
                fh.write(block)
        got = _sha256(z)
        if got != digest:
            z.unlink()
            raise RuntimeError(f"{url}: SHA-256 {got}, pinned {digest}. The published file has changed; "
                               "check it before re-pinning.")
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():
            base = Path(m.filename).name
            if m.is_dir() or not base or base.startswith("."):
                continue
            (root / base).write_bytes(zf.read(m))
    done.write_text(digest)
    return root
