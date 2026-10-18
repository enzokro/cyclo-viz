"""Channel operators: what happens between transmitter and receiver.

All of them except `wobble` keep the process almost-cyclostationary (and its theory exact):
a carrier offset slides every feature; multipath reshapes S^α(f) but never moves α; a constant
Doppler scale stretches every cycle frequency; I/Q imbalance leaks a conjugate image. A
time-varying Doppler (`wobble`) makes the cycle frequencies themselves breathe — the signal is
no longer ACS (Napolitano's generalised almost-cyclostationary territory).
"""
import cmath
import math

import torch

from .spec import Param as P, channel


@channel("cfo", "Carrier offset", [P("offset", 0.0, "Offset", lo=-0.1, hi=0.1, step=0.0001, unit="cyc/sample")],
         doc="Frequency shift: every non-conjugate feature slides in f, every conjugate one in α (by 2Δf).")
def cfo(x, offset):
    return x.mix(offset)


@channel("multipath", "Multipath echo",
         [P("delay", 4.0, "Echo delay", lo=0.0, hi=64.0, step=0.1, unit="samples"),
          P("level_db", -6.0, "Echo level", lo=-40.0, hi=0.0, step=0.5, unit="dB"),
          P("phase_deg", 90.0, "Echo phase", lo=-180, hi=180, step=1, unit="°", advanced=True)],
         doc="Two-ray channel h(t) = δ(t) + ρ·δ(t − d). Frequency-selective fading reshapes S^α(f) by "
             "H(f+α/2)·H*(f−α/2), but cycle frequencies are untouched.")
def multipath(x, delay, level_db, phase_deg):
    rho = 10 ** (level_db / 20) * cmath.exp(1j * math.radians(phase_deg))
    return x.filter([(0.0, 1.0), (delay, rho)])


@channel("doppler", "Doppler scale", [P("scale_pct", 0.5, "Time compression", lo=-5.0, hi=5.0, step=0.01, unit="%")],
         doc="x(a·t) with a = 1 + ε: every cycle frequency is multiplied by a.")
def doppler(x, scale_pct):
    return x.timescale(1 + scale_pct / 100)


@channel("wobble", "Oscillating Doppler",
         [P("depth_pct", 0.5, "Depth", lo=0.0, hi=5.0, step=0.01, unit="%"),
          P("period", 2 ** 16, "Period", lo=1024, hi=2 ** 20, log=True, unit="samples")],
         doc="Time warp ψ(t) = t + (D/2πν)·sin(2πνt): the instantaneous time-scale 1 + D·cos(2πνt) "
             "makes cycle frequencies oscillate — not ACS any more. Watch it live.")
def wobble(x, depth_pct, period):
    D, nu = depth_pct / 100, 1 / period
    return x.warp(lambda t: t + D / (2 * math.pi * nu) * torch.sin(2 * math.pi * nu * t))


@channel("iq", "I/Q imbalance",
         [P("gain_db", 1.0, "Gain mismatch", lo=-3.0, hi=3.0, step=0.05, unit="dB"),
          P("phase_deg", 5.0, "Phase mismatch", lo=-20.0, hi=20.0, step=0.1, unit="°")],
         doc="y = K₁x + K₂x*. The conjugate image gives even QPSK a conjugate feature at 2f₀.")
def iq(x, gain_db, phase_deg):
    return x.iq_imbalance(gain_db, phase_deg)
