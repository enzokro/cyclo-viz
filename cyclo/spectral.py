"""Channelizers and ordinary (α = 0) spectral analysis.

The STFT is a filter bank: column k of X[m, k] is the output of a bandpass channel centred
at f_k, sampled every `hop` samples. Cyclostationary analysis is about *correlating those
channels with each other*, which needs their phases referenced to a common clock. With
`absolute=True` each channel is a 'complex demodulate' referenced to absolute time n:

    X[m, k] = Σ_n w[n − n_m]·x[n]·e^{−i2πf_k·n}

computed exactly with integer arithmetic, however large n is.
"""
import torch

from ._util import centered_freqs, window as make_window


def frames(x: torch.Tensor, n: int, hop: int) -> torch.Tensor:
    "(…, M, n) view of overlapping frames."
    if x.shape[-1] < n:
        raise ValueError(f"a record of {x.shape[-1]} samples is shorter than one {n}-sample frame")
    return x.unfold(-1, n, hop)


def demod(nfft: int, starts: torch.Tensor, device=None) -> torch.Tensor:
    "e^{−i2πf_k·n_m} for centred bins f_k = (k − nfft//2)/nfft, exact (integer phase index)."
    k = torch.arange(nfft) - nfft // 2
    idx = (k[None, :] * starts.long()[:, None]) % nfft
    ph = idx.to(torch.float32) * (-2 * torch.pi / nfft)
    return torch.polar(torch.ones_like(ph), ph).to(device)


def stft(x: torch.Tensor, nfft: int, hop: int | None = None, window: str = "hann", n0: int = 0,
         absolute: bool = True):
    "Channelize: returns (X[m, k] complex (M, nfft), f_k (float64), frame starts n_m (int64))."
    hop = hop or nfft // 4
    w = make_window(window, nfft, x.device)
    X = torch.fft.fftshift(torch.fft.fft(frames(x, nfft, hop) * w, dim=-1), dim=-1)
    starts = n0 + hop * torch.arange(X.shape[-2])
    if absolute:
        X = X * demod(nfft, starts, x.device)
    return X, centered_freqs(nfft), starts


def psd(x: torch.Tensor, nfft: int = 256, hop: int | None = None, window: str = "hann"):
    "Welch power spectral density (density scaling, fs = 1): returns (f, S)."
    X, f, _ = stft(x, nfft, hop, window, absolute=False)
    w = make_window(window, nfft, x.device)
    return f, (X.abs() ** 2).mean(0) / (w ** 2).sum()


def csd(x: torch.Tensor, y: torch.Tensor, nfft: int = 256, hop: int | None = None, window: str = "hann"):
    "Welch cross-spectral density S_xy(f) = ⟨X·Y*⟩: returns (f, S_xy, S_xx, S_yy)."
    X, f, _ = stft(x, nfft, hop, window, absolute=False)
    Y, _, _ = stft(y, nfft, hop, window, absolute=False)
    w2 = (make_window(window, nfft, x.device) ** 2).sum()
    return f, (X * Y.conj()).mean(0) / w2, (X.abs() ** 2).mean(0) / w2, (Y.abs() ** 2).mean(0) / w2


def spectrogram(x: torch.Tensor, nfft: int = 256, rows: int = 256, window: str = "hann"):
    "|STFT|² averaged into `rows` time rows (a waterfall): returns (f, P (rows, nfft), row length)."
    hop = max(1, (len(x) - nfft) // (rows * 2))
    X, f, _ = stft(x, nfft, hop, window, absolute=False)
    w2 = (make_window(window, nfft, x.device) ** 2).sum()
    P = X.abs() ** 2 / w2
    per = P.shape[0] // rows
    if per >= 1:
        P = P[: per * rows].reshape(rows, per, nfft).mean(1)
    return f, P, (len(x) / P.shape[0])
