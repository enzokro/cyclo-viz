"""cyclo — a small, principled toolbox for cyclostationary signal processing in PyTorch.

Layers (each builds only on the ones above it):

  pulses, alphabets, rng     the raw material: pulse shapes with their spectra, symbol statistics,
                             counter-based random streams and walks
  io                         recorded signals in the CSP Blog's .tim format
  process                    signals as functions of continuous time, composed with operators,
                             tracking the PAM 'atoms' they are made of
  cpm                        continuous-phase modulation and Laurent's decomposition
  signals, channel, spec     recipes (PSK, MSK, GMSK, OFDM, DSSS, AM, impacts …), channel operators,
                             and declarative specs → Process
  spectral, scf, caf, hos    estimators: channelizers, SCF/coherence (TSM, FSM, FAM, SSCA, CMS, Fast-SC),
                             cyclic moments, cyclic cumulants
  detect, blind, theory      blind cycle-frequency search, blind carrier/rate estimation, and the
                             exact theory to check it all

Units: time in samples, frequency in cycles/sample.
"""
from importlib.metadata import PackageNotFoundError, version as _version

from . import alphabets, blind, caf, channel, cpm, detect, hos, io, pulses, registry, signals, spectral, theory
from ._util import get_device
from .alphabets import ALPHABETS, alphabet
from .blind import blind_cumulants, estimate_carrier, estimate_rate
from .caf import CAFStream, caf as cyclic_autocorrelation, cyclic_mean, find_lines, tv_autocorr
from .detect import SearchResult, search, threshold
from .hos import cyclic_cumulants
from .io import read_tim, write_tim
from .process import Atom, Process, Tone, awgn, const, pam, pam_train
from .pulses import make_pulse
from .registry import ESTIMATORS, Estimator
from .scf import Plane, ProbeStream, Slice, cms, fam, fast_sc, scf_fsm, scf_slice, ssca, subband_probe
from .spec import SOURCES, CHANNELS, build, schema
from .spectral import Spectrum, demodulate, psd, stft

__all__ = [
    "Atom", "Process", "Tone", "Plane", "Slice", "Spectrum", "SearchResult", "Estimator", "ESTIMATORS",
    "CAFStream", "ProbeStream",
    "ALPHABETS", "SOURCES", "CHANNELS", "alphabets", "channel", "detect", "hos", "pulses", "registry", "signals",
    "spectral",
    "alphabet", "awgn", "blind", "blind_cumulants", "build", "caf", "cms", "const", "cpm",
    "cyclic_autocorrelation", "cyclic_cumulants", "cyclic_mean", "demodulate", "estimate_carrier", "estimate_rate",
    "fam", "fast_sc", "find_lines", "get_device", "io", "make_pulse", "pam", "pam_train", "psd", "read_tim",
    "schema", "scf_fsm", "scf_slice", "search", "ssca", "stft", "subband_probe", "threshold", "theory",
    "tv_autocorr", "write_tim",
]

try:
    __version__ = _version("cyclo-viz")
except PackageNotFoundError:                     # a source tree that was never installed
    __version__ = "0+unknown"
