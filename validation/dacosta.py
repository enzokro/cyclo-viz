"""MATLAB's commP25ssca, through its published source: Da Costa's AUTOSSCA (1996), run as printed in
GNU Octave beside our ssca, and judged by the exact theory of the sampled signal.

    python -m validation.dacosta     the tables
    pytest validation                the facts docs/landscape.md cites (skipped without Octave)

MATLAB's Communications Toolbox ships `commP25ssca.m` as an example helper with its P25
spectrum-sensing example (proprietary licensed source, not publicly published; not run here). Its
help text, as Spooner quotes it (CSP Blog, 14 Jan 2019), says it "is written according to (1) Figure 3 and Figure 5 of" E. L. Da Costa,
"Detection and Identification of Cyclostationary Signals", MS thesis, Naval Postgraduate School,
1996, "(2) Section 3.2 of" E. April (1994), and the example cites the thesis for its
implementation. The thesis prints that SSCA in full, as AUTOSSCA (Appendix C). Spooner found that
commP25ssca reports false cycle frequencies, 0.25, 0.5 and 0.75 on white noise and also
0.25 ± 1/9 on BPSK of rate 1/9, a set that changes with df. Here the published ancestor is run
on the same inputs, and each cause is shown by fixing one line.

The listing is read from the Internet Archive's OCR text of the thesis scan (pinned by SHA-256 in
validation/fetch.py; "Approved for public release; distribution is unlimited", copyright reserved
by its owner, so it is fetched on demand and never redistributed). CODE lists the lines that are
code and corrects the OCR's misreadings in them, each checked against the scan. One change is
needed to run it at all: its row subscript k = 1 + Np·(f + ½) is generally fractional, which
Octave and today's MATLAB refuse, so it is rounded (RUN). Hamming is MATLAB's and Octave's alike.

Two things in it, each shown by fixing one line (VARIANTS):

  decimation   The channelizer advances L = Np/4 samples per frame, and each demodulate is held
               for L samples ("replication") before multiplying x*(n). A held sequence carries
               images at multiples of 1/L, so every feature, α = 0 included, is copied to α + k/L.
               L = 1 removes them, as Zack Pyatt previously diagnosed in the comments on Spooner's
               2019 post (citing April §3.1).
  alignment    Each held demodulate multiplies x*(n) at the *start* of its window, where the
               Hamming taper is 0.08, not at its centre. The estimate is then the cyclic
               correlation weighted by the window with lag 0 on its tail: on white noise the PSD
               stands lower over the plane's noise by a(start)/a(centre), and a broadband spectrum
               is bent.

  noise_lines()   white noise, Spooner's settings: the strongest α lines holding no feature, over
                  the plane's local noise, per variant and ours; and the PSD's margin over it
  settings()      the listing as printed at df = 1/32, and at the P25 example's own settings: the
                  lines that stand out, and their level against the listing's own PSD
  bpsk_lines()    Spooner's rect BPSK (1/T = 1/9, f_c = 0.05): the true 1/T line and the false ones
  levels()        the same BPSK at N′ = 64: the 1/T feature's level over the PSD's, against the
                  theory (band medians as in validation/field.py), and the PSD's shape error
"""
import functools

import numpy as np
import torch

import cyclo

from . import antoni, field
from .fetch import source

# Line (counted from the "APPENDIX C" heading of the OCR text) -> its OCR misreadings, corrected
# against the scan (leaves 109-112 of the Internet Archive's item): `l` read for `1` and back,
# `{` for `(`, `;` for `:`, a dropped `;` at the end of a statement. Comment lines are left out.
CODE = {
    3: [], 45: [("-=", "~=")], 47: [], 49: [], 58: [], 72: [], 75: [("))/", "));")], 78: [],
    104: [], 105: [], 107: [], 108: [], 110: [], 111: [], 112: [], 115: [],
    117: [("(P-l)", "(P-1)")], 120: [("XX=X", "xx=x")], 122: [("XX(", "xx(")], 123: [], 125: [],
    126: [("P-l", "P-1")], 128: [("X ( :,k+1)=xx{k*L+l:k*L+Np) /", "X(:,k+1)=xx(k*L+1:k*L+Np);")], 130: [],
    139: [], 140: [], 151: [("XFl", "XF1")], 153: [("XFl", "XF1")], 155: [("(;,", "(:,"), ("XFl", "XF1")],
    167: [("E= 2 eros", "E=zeros")], 168: [("-l", "-1")], 169: [],
    171: [("+l,m+l)", "+1,m+1)"), ("L/Np)", "L/Np);")], 173: [], 176: [], 179: [],
    190: [("2eros", "zeros")], 191: [("l;P", "1:P")], 193: [("(k-l)*L+l", "(k-1)*L+1"), ("ones(l,L)", "ones(1,L)")],
    195: [], 207: [], 208: [], 210: [], 216: [], 218: [], 220: [("+l;", "+1:")], 222: [], 224: [("l/N", "1/N")],
    226: [], 228: [], 229: [("kl=l:", "k1=1:")], 232: [("k2=l:", "k2=1:")],
    234: [("(kl-1)", "(k1-1)"), ("(k2-l)", "(k2-1)")], 235: [("f={(k2-l)", "f=((k2-1)"), ("(kl-1)", "(k1-1)")],
    236: [("k=l+", "k=1+")], 238: [("1=1+", "l=1+")], 239: [("M(kl,", "M(k1,")], 241: [], 244: [],
}
RUN = ("k=1+Np*(f+.5);", "k=round(1+Np*(f+.5));")
DECIMATION = ("L=Np/4;", "L=1;")
ALIGNMENT = ("xc=ones(Np,1)*x';", "xc=ones(Np,1)*xx(Np/2+1:Np/2+N)';")   # x*(n) at the window's centre
VARIANTS = {"as printed": (), "L = 1": (DECIMATION,), "centred": (ALIGNMENT,),
            "L = 1, centred": (DECIMATION, ALIGNMENT)}

N = 1 << 16
SPOONER = (1 / 9, 0.05)            # his commP25ssca post's rect BPSK: (1/T, f_c)
P25 = (1 / 64, 1 / 16384, 1 << 14)  # the P25 example's call: df, dalpha, and its input's length


@functools.cache
def listing() -> str:
    "AUTOSSCA as printed, from the OCR text with its misreadings corrected (CODE)."
    text = source("dacosta_1996.txt").read_text().splitlines()
    s = next(i for i, ln in enumerate(text) if ln.startswith("APPENDIX C. FUNCTION AUTOSSCA"))
    out = []
    for j, fixes in CODE.items():
        ln = text[s + j].strip()
        for old, new in fixes:
            assert old in ln, (j, old, ln)
            ln = ln.replace(old, new)
        out.append(ln)
    return "\n".join(out) + "\n"


def autossca(x, df: float, dalpha: float, fixes=()) -> dict:
    """[Sx, alphao, fo] = autossca(x, 1, df, dalpha) in Octave, with RUN and `fixes` applied to a copy
    of the listing; and its run time t, timed inside Octave."""
    src = listing()
    for old, new in (RUN, *fixes):
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    return antoni.octave("tic; [Sx, alphao, fo] = autossca(x, 1, df, dalpha); t = toc",
                         {"x": np.asarray(x, complex).reshape(-1, 1), "df": float(df), "dalpha": float(dalpha)},
                         ["Sx", "alphao", "fo", "t"], files={"autossca.m": src}, packages=False)


def cells(o):
    "(α, f, |S|) of the cells AUTOSSCA fills; it leaves the rest of its (Np + 1) × (2N + 1) grid at 0."
    Sx = o["Sx"]
    m = Sx > 0
    return (np.broadcast_to(o["alphao"][None, :], Sx.shape)[m], np.broadcast_to(o["fo"][:, None], Sx.shape)[m],
            Sx[m])


def ours(x, Np: int):
    """Our ssca with AUTOSSCA's windows (Hamming channelizer, no time window) and its α grid, 1/N
    (pad = 1, not our default 2), as (α, f, |S|) cells."""
    pl = cyclo.ssca(torch.tensor(np.asarray(x), dtype=torch.complex64), Np, window="hamming", twin="rect", pad=1)
    return pl.alpha.numpy().ravel(), pl.f.numpy().ravel(), np.abs(pl.S.numpy()).ravel()


def _lines(A, S, n, true, excl: int = 8, width: float = 0.01):
    """Each α line (cells of 1/n) with |α| ≤ ½: its median |S|, that over the median of the lines
    within `width` holding no feature (dB, 'over the floor'), and whether it holds one (within
    `excl` lines of `true`). Lines past ½ repeat these (α − 1 at f + ½) on ever fewer cells."""
    keep = np.abs(np.asarray(A)) <= 0.5 + 1e-12
    A, S = np.asarray(A)[keep], np.asarray(S)[keep]
    key = np.round(A * n).astype(np.int64)
    order = np.argsort(key, kind="stable")
    key, S = key[order], np.abs(np.asarray(S))[order]
    u, start = np.unique(key, return_index=True)
    med = np.array([np.median(s) for s in np.split(S, start[1:])])
    a = u / n
    feat = np.zeros(len(u), bool)
    for t in true:
        feat |= np.abs(a - t) <= excl / n
    b = np.floor(a / width).astype(np.int64)
    z = np.full(len(u), np.nan)
    for bb in np.unique(b):
        m = b == bb
        if (m & ~feat).any():
            z[m] = 10 * np.log10(med[m] / np.median(med[m & ~feat]))
    return a, med, z, feat


def _false(A, S, n, true, top: int = 6):
    "[(α, dB over the floor, dB over the PSD)] of the `top` strongest lines holding no feature."
    a, med, z, feat = _lines(A, S, n, true)
    psd = med[np.argmin(np.abs(a))]
    i = np.where(~feat & np.isfinite(z))[0]
    j = i[np.argsort(z[i])[::-1][:top]]
    return [(float(a[k]), float(z[k]), field._db(med[k] / psd)) for k in j]


def _at(A, S, n, true, alpha):
    "(dB over the floor, dB over the PSD) of the line nearest `alpha`."
    a, med, z, _ = _lines(A, S, n, true)
    k = int(np.argmin(np.abs(a - alpha)))
    return float(z[k]), field._db(med[k] / med[np.argmin(np.abs(a))])


def _bpsk_true(rate):
    return sorted({k * rate + s for k in range(-int(1 / rate) - 1, int(1 / rate) + 2) for s in (-1, 0, 1)
                   if abs(k * rate + s) <= 1})


# --- 1. white noise ------------------------------------------------------------------------------------
@functools.cache
def noise_lines():
    """[(variant, PSD over the floor dB, [(α, dB over the floor, dB over the PSD)])]: unit complex
    white noise, N = 2^16, Spooner's df = 1/16 (N′ = 16) and dα = 1/N, every variant and ours."""
    x = field.noise(N + 64, 1)
    rows = []
    for name, fixes in VARIANTS.items():
        A, F, S = cells(autossca(x[:N], 1 / 16, 1 / N, fixes))
        rows.append((name, _at(A, S, N, [0.0, 1.0, -1.0], 0.0)[0], _false(A, S, N, [0.0, 1.0, -1.0])))
    A, F, S = ours(x, 16)
    rows.append(("cyclo ssca", _at(A, S, N, [0.0, 1.0, -1.0], 0.0)[0], _false(A, S, N, [0.0, 1.0, -1.0])))
    return rows


@functools.cache
def settings():
    """[(settings, L, images, other)] for the listing as printed on white noise at Spooner's other
    df and at the P25 example's own call, beside ours: `images`, the lines k/L (0 < |k/L| ≤ ½) as
    (mean dB over the floor, mean dB against the PSD, how many stand above every other line);
    `other`, the strongest other line holding no feature, dB over the floor."""
    rows = []
    for name, df, dalpha, n in (("df = 1/32, dα = 1/2^16", 1 / 32, 1 / N, N),
                                ("the P25 example's: df = 1/64, dα = 1/16384, 2^14 samples", *P25)):
        x = field.noise(n + 64, 2)
        L = round(1 / df) // 4
        for who, (A, F, S) in (("as printed", cells(autossca(x[:n], df, dalpha))), ("cyclo ssca", ours(x, round(1 / df)))):
            a, med, z, feat = _lines(A, S, n, [0.0])
            psd = med[np.argmin(np.abs(a))]
            img = np.isclose(a * L, np.round(a * L), atol=0.5 * L / n) & (np.abs(a) > 0.5 / n)
            other = float(np.nanmax(z[~img & ~feat]))
            rows.append((name, who, L, (float(np.mean(z[img])), field._db(np.mean(med[img]) / psd),
                                        int(np.sum(z[img] > other))), other))
    return rows


# --- 2. Spooner's BPSK --------------------------------------------------------------------------------
@functools.cache
def bpsk_lines(seed: int = 0):
    """[(implementation, {α: (dB over the floor, dB over the PSD)})] on Spooner's rect BPSK
    (1/T = 1/9, f_c = 0.05, noise −10 dB), N = 2^16, df = 1/16: the true 1/T line, and 1/4 and
    1/4 ± 1/T, where he found commP25ssca's false ones."""
    x = field.bpsk(SPOONER, seed).render(N + 64).numpy().astype(complex)
    true = _bpsk_true(SPOONER[0])
    probe = (SPOONER[0], 0.25 - SPOONER[0], 0.25, 0.25 + SPOONER[0])
    rows = []
    for name in ("as printed", "L = 1", "L = 1, centred"):
        A, F, S = cells(autossca(x[:N], 1 / 16, 1 / N, VARIANTS[name]))
        rows.append((name, {a: _at(A, S, N, true, a) for a in probe}))
    A, F, S = ours(x, 16)
    rows.append(("cyclo ssca", {a: _at(A, S, N, true, a) for a in probe}))
    return rows


@functools.cache
def levels(seeds: int = 2, n: int = 1 << 15, Np: int = 64):
    """[(implementation, 1/T level dB, PSD shape error dB)] on Spooner's BPSK at N′ = 64 (the P25
    example's df), N = 2^15, where 1/9 is 0.11 of a cell from a grid line: the feature's band-median
    level over the PSD's, against the theory, and the median |dB| by which the α = 0 line departs
    from the theory's shape within 10 dB of its peak; means over seeds."""
    acc = {}
    for seed in range(seeds):
        proc = field.bpsk(SPOONER, seed)
        truth = field.Truth(proc, [(SPOONER[0], False)])
        x = proc.render(n + 64).numpy().astype(complex)
        planes = {name: cells(autossca(x[:n], 1 / Np, 1 / n, fixes)) for name, fixes in VARIANTS.items()}
        planes["cyclo ssca"] = ours(x, Np)
        for name, (A, F, S) in planes.items():
            m0 = field._line(A, 0.0, n)
            r0 = truth.ratio(0.0, False, F[m0], S[m0])
            t0 = truth.at(0.0, False, F[m0])
            band = t0 >= truth.S[0.0, False].max() / 10
            shape = float(np.median(np.abs(10 * np.log10(S[m0][band] / (r0 * t0[band])))))
            m1 = field._line(A, SPOONER[0], n)
            acc.setdefault(name, []).append((field._db(truth.ratio(SPOONER[0], False, F[m1], S[m1]) / r0), shape))
    return [(name, *np.mean(v, axis=0).tolist()) for name, v in acc.items()]


def _fmt(lines):
    return ", ".join(f"{a:+.4f} ({z:.1f}; {p:+.1f})" for a, z, p in lines)


def main():
    torch.set_num_threads(4)
    print("## White noise, Spooner's settings (N = 2^16, N′ = 16): strongest lines holding no feature\n")
    print("Each: α (dB over the plane's local floor; dB against the estimator's own PSD).\n")
    print("| variant | PSD over the floor dB | strongest lines holding no feature |\n|---|---|---|")
    for name, psd, lines in noise_lines():
        print(f"| {name} | {psd:.1f} | {_fmt(lines)} |")
    print("\n## White noise, other settings: the lines k/L (|α| ≤ ½), as printed and in ours\n")
    print("| settings | implementation | L | k/L lines: dB over the floor | dB against the PSD | above every other line "
          "| strongest other line dB |\n|---|---|---|---|---|---|---|")
    for name, who, L, (z, p, above), other in settings():
        print(f"| {name} | {who} | {L} | {z:.1f} | {p:+.1f} | {above} of {L} | {other:.1f} |")
    print("\n## Spooner's rect BPSK (1/T = 1/9, f_c = 0.05), N′ = 16: dB over the floor; dB against the PSD\n")
    rows = bpsk_lines()
    probe = list(rows[0][1])
    print("| implementation | " + " | ".join(f"α = {a:.4f}" for a in probe) + " |\n|---|" + "---|" * len(probe))
    for name, d in rows:
        print(f"| {name} | " + " | ".join(f"{d[a][0]:.1f}; {d[a][1]:+.1f}" for a in probe) + " |")
    print("\n## The same BPSK at N′ = 64 (the P25 example's df), N = 2^15: against the theory\n")
    print("| implementation | 1/T level dB | PSD shape error dB |\n|---|---|---|")
    for name, lev, shape in levels():
        print(f"| {name} | {lev:+.2f} | {shape:.2f} |")


if __name__ == "__main__":
    main()
