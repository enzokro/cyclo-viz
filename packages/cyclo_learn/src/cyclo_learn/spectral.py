"""Channelizers and ordinary (α = 0) spectral analysis.

The STFT is a filter bank: column k of X[m, k] is the output of a bandpass channel centred
at f_k, sampled every `hop` samples. Cyclostationary analysis is about *correlating those
channels with each other*, which needs their phases referenced to a common clock. With
`absolute=True` each channel is a 'complex demodulate' referenced to absolute time n:

    X[m, k] = Σ_n w[n − n_m]·x[n]·e^{−i2πf_k·n}

computed exactly with integer arithmetic, however large n is.
"""
from typing import NamedTuple

import torch

from ._util import as_signal, centered_freqs, cumsum, ramp, window, window as make_window
from .registry import estimator

__all__ = ["Spectrum", "cumsum", "demod", "demodulate", "frames", "psd", "ramp", "spectrogram", "stft", "window"]


class Spectrum(NamedTuple):
    "A power spectral density: frequencies f (cycles/sample) and S(f)."
    f: torch.Tensor
    S: torch.Tensor


def frames(x: torch.Tensor, n: int, hop: int) -> torch.Tensor:
    "(…, M, n) view of overlapping frames."
    if x.shape[-1] < n:
        raise ValueError(f"a record of {x.shape[-1]} samples is shorter than one {n}-sample frame")
    return x.unfold(-1, n, hop)


_DEMOD_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def demod(nfft: int, starts: torch.Tensor, device=None) -> torch.Tensor:
    "e^{−i2πf_k·n_m} for centred bins f_k = (k − nfft//2)/nfft, exact (integer phase index, period `nfft`)."
    dev = torch.device(device) if device is not None else starts.device
    key = (nfft, dev)
    tbl = _DEMOD_CACHE.get(key)
    if tbl is None:
        if len(_DEMOD_CACHE) >= 32:
            _DEMOD_CACHE.clear()
        k = torch.arange(nfft) - nfft // 2
        r = torch.arange(nfft)
        ph = ((k[None, :] * r[:, None]) % nfft).to(torch.float32) * (-2 * torch.pi / nfft)
        tbl = _DEMOD_CACHE[key] = torch.polar(torch.ones_like(ph), ph).to(dev)
    return tbl[(starts.long() % nfft).to(dev)]


def demodulate(x: torch.Tensor, fc: float, nchan: int, *, hop: int | None = None, window: str = "hann",
               n0: int = 0) -> torch.Tensor:
    "Complex demodulate of the sub-band at arbitrary frequency `fc`: Σ_n w[n − n_m]·x[n]·e^{−i2πf_c·n}."
    x = as_signal(x)
    hop = hop or max(1, nchan // 2)
    w = make_window(window, nchan, x.device).to(torch.complex64)
    u = x * ramp(-fc, len(x), n0, x.device)
    return frames(u, nchan, hop) @ w


def stft(x: torch.Tensor, nfft: int, hop: int | None = None, window: str = "hann", n0: int = 0,
         absolute: bool = True):
    "Channelize: returns (X[m, k] complex (M, nfft), f_k (float64), frame starts n_m (int64))."
    x = as_signal(x)
    hop = hop or nfft // 4
    w = make_window(window, nfft, x.device)
    X = torch.fft.fftshift(torch.fft.fft(frames(x, nfft, hop) * w, dim=-1), dim=-1)
    starts = n0 + hop * torch.arange(X.shape[-2])
    if absolute:
        X = X * demod(nfft, starts, x.device)
    return X, centered_freqs(nfft), starts


@estimator("psd", "spectrum", legacy=("hop", "window"), aliases={"nfft": "nchan"}, conj=False)
def psd(x: torch.Tensor, nchan: int = 256, *, hop: int | None = None, window: str = "hann") -> Spectrum:
    "Welch power spectral density (density scaling, fs = 1), `nchan`-point frames: a `Spectrum` (f, S)."
    X, f, _ = stft(x, nchan, hop, window, absolute=False)
    w = make_window(window, nchan, x.device)
    return Spectrum(f, (X.abs() ** 2).mean(0) / (w ** 2).sum())


def spectrogram(x: torch.Tensor, nfft: int = 256, rows: int = 256, window: str = "hann"):
    "|STFT|² averaged into `rows` time rows (a waterfall): returns (f, P (rows, nfft), row length)."
    x = as_signal(x)
    hop = max(1, (len(x) - nfft) // (rows * 2))
    X, f, _ = stft(x, nfft, hop, window, absolute=False)
    w2 = (make_window(window, nfft, x.device) ** 2).sum()
    P = X.abs() ** 2 / w2
    per = P.shape[0] // rows
    if per >= 1:
        P = P[: per * rows].reshape(rows, per, nfft).mean(1)
    return f, P, (len(x) / P.shape[0])
