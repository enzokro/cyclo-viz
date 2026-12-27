"""cyclo_learn — principled cyclostationary signal processing in Python & PyTorch.

Designed for interactive experimentation in Jupyter notebooks, reproducible scientific research,
and structured agentic workflows. Every signal is a continuous-time function paired with its exact
PAM-atom representation so discrete-time analytical theory never drifts from the waveform.

Layers (each builds only on the ones above it):

  pulses, alphabets, rng     pulse shapes with their spectra · symbol statistics · counter-based streams
  io                         recorded signals (.tim, .npy, .cf32) & reproducible SigMF v1.2 bundles
  process                    continuous-time signals composed with operators + exact PAM atoms
  cpm                        continuous-phase modulation and Laurent's exact PAM decomposition
  signals, channel, spec     recipes (PSK, MSK, GMSK, OFDM, DSSS, AM, impacts …) & declarative specs
  spectral, scf, caf, hos    STFT/PSD · TSM, FSM, FAM, SSCA, CMS, Fast-SC · CAF · cyclic cumulants
  detect, blind, theory      calibrated blind search, carrier/rate estimation, exact discrete-time theory
  presets, experiment        16 curated RF/machinery benchmark scenes and the `Experiment` facade

Units: time in samples, frequency in cycles/sample (fs = 1).
"""
from importlib.metadata import PackageNotFoundError, version as _version

from . import (
    alphabets,
    blind,
    caf,
    channel,
    cpm,
    detect,
    experiment,
    hos,
    io,
    presets,
    pulses,
    registry,
    signals,
    spectral,
    theory,
)
from ._util import get_device
from .alphabets import ALPHABETS, Alphabet, alphabet
from .blind import blind_cumulants, estimate_carrier, estimate_rate
from .caf import CAFStream, caf as cyclic_autocorrelation, cyclic_mean, find_lines, tv_autocorr
from .detect import Detection, SearchResult, search, threshold
from .experiment import ComparisonResult, Experiment
from .hos import cyclic_cumulants
from .io import read_tim, write_tim
from .presets import DEFAULT as DEFAULT_PRESET, PRESETS, list_presets, preset
from .process import Atom, Process, Tone, awgn, const, pam, pam_train
from .pulses import make_pulse
from .registry import ESTIMATORS, Estimator
from .scf import Plane, ProbeStream, Slice, cms, fam, fast_sc, scf_fsm, scf_slice, ssca, subband_probe
from .spec import CHANNELS, SOURCES, build, schema
from .spectral import Spectrum, demodulate, psd, stft

__all__ = [
    "Atom", "Alphabet", "Process", "Tone", "Plane", "Slice", "Spectrum", "Detection", "SearchResult",
    "Estimator", "ESTIMATORS", "CAFStream", "ProbeStream", "Experiment", "ComparisonResult",
    "ALPHABETS", "SOURCES", "CHANNELS", "PRESETS", "DEFAULT_PRESET",
    "alphabets", "blind", "caf", "channel", "cpm", "detect", "experiment", "hos", "io",
    "presets", "pulses", "registry", "signals", "spectral", "theory",
    "alphabet", "awgn", "blind_cumulants", "build", "cms", "const", "cyclic_autocorrelation",
    "cyclic_cumulants", "cyclic_mean", "demodulate", "estimate_carrier", "estimate_rate",
    "fam", "fast_sc", "find_lines", "get_device", "list_presets", "make_pulse", "pam", "pam_train",
    "preset", "psd", "read_tim", "schema", "scf_fsm", "scf_slice", "search", "ssca", "stft",
    "subband_probe", "threshold", "tv_autocorr", "write_tim",
]

for _pkg in ("cyclo-learn", "cyclo-viz"):
    try:
        __version__ = _version(_pkg)
        break
    except PackageNotFoundError:
        continue
else:
    __version__ = "0.2.0"
