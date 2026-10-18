"""cyclo — a small, principled toolbox for cyclostationary signal processing in PyTorch.

Layers (each builds only on the ones above it):

  pulses, alphabets, rng     the raw material: pulse shapes with their spectra, symbol statistics,
                             counter-based random streams
  process                    signals as functions of continuous time, composed with operators,
                             tracking the PAM 'atoms' they are made of
  signals, channel, spec     recipes (PSK, MSK, OFDM, DSSS, AM, impacts …), channel operators,
                             and declarative specs → Process
  spectral, scf, caf, hos    estimators: channelizers, SCF/coherence (TSM, FSM, FAM, SSCA, CMS),
                             cyclic moments, cyclic cumulants
  detect, blind, theory      blind cycle-frequency search, blind carrier/rate estimation, and the
                             exact theory to check it all

Units: time in samples, frequency in cycles/sample.
"""
from . import alphabets, blind, caf, channel, detect, hos, pulses, signals, spectral, theory
from ._util import get_device
from .alphabets import ALPHABETS, alphabet
from .blind import blind_cumulants, estimate_carrier, estimate_rate
from .caf import caf as cyclic_autocorrelation, cyclic_mean, find_lines, tv_autocorr
from .detect import search, threshold
from .hos import cyclic_cumulants
from .process import Atom, Process, Tone, awgn, const, pam, pam_train
from .pulses import make_pulse
from .scf import Plane, cms, fam, scf_fsm, scf_slice, ssca
from .spec import SOURCES, CHANNELS, build, schema
from .spectral import psd, stft

__all__ = [
    "Atom", "Process", "Tone", "Plane", "ALPHABETS", "SOURCES", "CHANNELS",
    "alphabet", "awgn", "blind", "blind_cumulants", "build", "caf", "cms", "const", "cyclic_autocorrelation",
    "cyclic_cumulants", "cyclic_mean", "estimate_carrier", "estimate_rate", "fam", "find_lines", "get_device",
    "make_pulse", "pam", "pam_train", "psd",
    "schema", "scf_fsm", "scf_slice", "search", "ssca", "stft", "threshold", "theory", "tv_autocorr",
]
