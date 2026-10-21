"""External reference data and code, fetched on demand into a cache and verified — never
redistributed.

The cache is `$CYCLO_CACHE`, else `~/.cache/cyclo`. Every archive and source file is pinned by its
SHA-256 (code also by its commit): if a publisher changes a file, validation stops and says so
rather than comparing against something else. Archives are unpacked member by member, by base
name only, so no path inside one can write outside the cache.
"""
import hashlib
import json
import os
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ARCHIVES = {
    "verification": ("https://cyclostationary.blog/wp-content/uploads/2022/12/theory_and_meas_functions_3.zip",
                     "c8686df7da38673d5d8776606d17d33a16bb69bc15e0dcf8e7667fe6d27f386a"),
    "gallery": ("https://cyclostationary.blog/wp-content/uploads/2019/04/gallery_signal_files_2.zip",
                "4cea806a543d260cbfe43f045b5cf63a5ca388a822c15f9e9e6dbc0f3f7ac382"),
    # J. Antoni's MATLAB on the File Exchange (BSD): Fast_SC (60561, v1, 2016), CPS_W and SCoh_W (48909, v3, 2014)
    "antoni_fast_sc": ("https://www.mathworks.com/matlabcentral/mlc-downloads/downloads/submissions/60561/versions/1/download/zip",
                       "19a8f2d680fca895b9204ef448cea504f4fafa2bfb07785fa001a94cae58101b"),
    "antoni_cps": ("https://www.mathworks.com/matlabcentral/mlc-downloads/downloads/submissions/48909/versions/3/download/zip",
                   "fdc17e77a109e89faa3f77927fe66520bcea4bf45351200342a223754aa1537c"),
}

_GH = "https://raw.githubusercontent.com/"
SOURCES = {  # other implementations, as published at a pinned commit (validation/field.py)
    "libcsp.py": (_GH + "ab3ap/libcsp/7bc924c30bb5cd12272ed34fb45cc05babb15857/libcsp.py",
                  "b7de15e92ea2a40833e1c601a00bd0b4dcbe66e54ae8f8d6a6855db7ef53482e"),
    "libcsp_util.py": (_GH + "ab3ap/libcsp/7bc924c30bb5cd12272ed34fb45cc05babb15857/util.py",
                       "3a2f7ed7a98fcf156bab5bb6d85f64d70bb0bd0c5aab391906fe80363fc56502"),
    "libcsp_cli.py": (_GH + "ab3ap/libcsp/7bc924c30bb5cd12272ed34fb45cc05babb15857/csp",
                      "a8ae767b8a1fc86dc8e5981cfc939d36ffef31e87538581c7290331969dbece9"),
    # the companion's signal generator and lesson script (identical to udel.edu/~mm/csp's cspCode.tar.bz2)
    "libcsp_mksig.py": (_GH + "ab3ap/libcsp/7bc924c30bb5cd12272ed34fb45cc05babb15857/mksig.py",
                        "8a08d25554e6d6ec93540120b4a29baa50f4cf5c3e732f8217469314205f23e4"),
    "libcsp_blog.py": (_GH + "ab3ap/libcsp/7bc924c30bb5cd12272ed34fb45cc05babb15857/blog",
                       "07901b47b0ac8c2ef34088d151c08da5f444ad5fa9be0ab537de6e3d76708e8e"),
    "phwl_fam.py": (_GH + "phwl/cyclostationary/3c8c17abda0aa66b45a458cdc312fb8ca97b4475/analysis/src/cyclostationary.py",
                    "1de639f2304fb91d28c2b84677f854617eb9cbafad545a3dcac91573a77931d2"),
    "pysdr.rst": (_GH + "777arc/PySDR/63dbadba6aec685b4a847ffb47755ad153d9a235/content/cyclostationary.rst",
                  "b0e4d1eb36d9fe2170d788845f98a1c99963206597c2f5cd9b66590d4dc84dbc"),
    "fchirono.py": (_GH + "fchirono/cyclostationarity_analysis/0775d79513f4ade45f1d3be737a6869c7ced5083/"
                    "cyclostationary_analysis.py",
                    "5f9817b498a2ab19120a9cb4192ced3f22565c9b93b541d04192bf770cff6c66"),
    # E. L. Da Costa's NPS thesis (1996), as the Internet Archive's OCR of its scan reads it: Appendix C
    # prints AUTOSSCA, the SSCA that MATLAB's commP25ssca follows (validation/dacosta.py)
    "dacosta_1996.txt": ("https://archive.org/download/detectionndident109458241/detectionndident109458241_djvu.txt",
                         "ea301d1d0bf5d3936f99c37a46585d4b6e80d2ffa995d613b25f63b190cc9384"),
}

# File Exchange submissions whose Download needs a MathWorks sign-in are read, file by file, through
# File Exchange's public file viewer (each page's "Open in new tab"), by the same requests a browser
# makes there; each file is pinned by the SHA-256 that the viewer's own listing reports for it.
VIEWER = "https://viewer.mathworks.com"
ADDONS = {
    # M. Buzzoni's cyclic modulation spectrum (File Exchange 71457, v1.0.0, 2019, BSD)
    "buzzoni_cms": ("71457", "1.0.0", {
        "CMSfun.m": "48a0ed27a3a26f7e77caf3c70b6d04cbb7845903c535ba4fb3c88ed18baa4350",
        "CMS_demo.m": "0b7af78819c53dee7b9ffd18e6b720d838fc39e11325c531515267822079f5bd",
        "SES.m": "268a7d5a103b8f82c65bcb0cd4739ba2b4b1e44323317ee587ff40147a9280e4",
        "README.md": "500c501065d902220b7142127db731f0838c5f60bd8da4bce606b52401cc2107",
        "license.txt": "7db5d24db5b2c53226fd81a2b1673a0ec31b3ca78bcbf1248c97389f8a7917c5",
    }),
}


def cache() -> Path:
    return Path(os.environ.get("CYCLO_CACHE", Path.home() / ".cache" / "cyclo"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path, digest: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "cyclo-validation"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:
        while block := r.read(1 << 20):
            fh.write(block)
    got = _sha256(dest)
    if got != digest:
        dest.unlink()
        raise RuntimeError(f"{url}: SHA-256 {got}, pinned {digest}. The published file has changed; "
                           "check it before re-pinning.")


def source(name: str) -> Path:
    "The verified file `name` of SOURCES, downloading it first if need be."
    url, digest = SOURCES[name]
    p = cache() / "field" / name
    if not p.exists() or _sha256(p) != digest:
        p.parent.mkdir(parents=True, exist_ok=True)
        _download(url, p, digest)
    return p


def addon(name: str) -> Path:
    "The directory holding the pinned files of the File Exchange add-on `name` (ADDONS), verified."
    fx_id, version, files = ADDONS[name]
    root = cache() / name
    if all((root / f).exists() and _sha256(root / f) == d for f, d in files.items()):
        return root
    root.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"mwtype": "viewer/ContainerDetails", "client": "addons", "id": fx_id,
                       "version": version, "domain": ""}).encode()
    req = urllib.request.Request(VIEWER + "/renderer/container/api", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": "cyclo-validation"})
    with urllib.request.urlopen(req, timeout=60) as r:
        mrn = json.load(r)["mrn"]
    for f, digest in files.items():
        url = f"{VIEWER}/artifact-web/api/v1/directory/{urllib.parse.quote(mrn, safe='')}/{urllib.parse.quote(f, safe='')}"
        _download(url, root / f, digest)
    return root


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
        _download(url, z, digest)
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():
            base = Path(m.filename).name
            if m.is_dir() or not base or base.startswith("."):
                continue
            (root / base).write_bytes(zf.read(m))
    done.write_text(digest)
    return root
