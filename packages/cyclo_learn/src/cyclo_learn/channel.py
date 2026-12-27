"""Channel operators: what happens between transmitter and receiver.

All of them keep the process almost-cyclostationary: a carrier offset slides every feature;
multipath reshapes S^α(f) but never moves α; a constant Doppler scale stretches every cycle
frequency; I/Q imbalance leaks a conjugate image; phase noise smooths non-conjugate features and
erases conjugate ones. An oscillating Doppler (`wobble`) is a
periodic time warp, hence linear and periodically time-varying: every cycle frequency α grows FM
sidebands α + n/P. When P is long the sidebands are finer than any window can resolve, and what
you see instead is the instantaneous cycle frequency α·(1 + D·cos 2πt/P) breathing — one
phenomenon, seen as a line spectrum or as an instantaneous frequency, exactly like FM.
"""
import cmath
import math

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
    if delay < 0 or delay > 4096:
        raise ValueError(f"multipath delay must be in [0, 4096], got {delay}")
    rho = 10 ** (level_db / 20) * cmath.exp(1j * math.radians(phase_deg))
    return x.filter([(0.0, 1.0), (delay, rho)])


@channel("doppler", "Doppler scale", [P("scale_pct", 0.5, "Time compression", lo=-5.0, hi=5.0, step=0.01, unit="%")],
         doc="x(a·t) with a = 1 + ε: every cycle frequency is multiplied by a.")
def doppler(x, scale_pct):
    a = 1 + scale_pct / 100
    if not (0.1 <= a <= 10.0):
        raise ValueError(f"doppler scale factor 1 + ε must be in [0.1, 10], got {a}")
    return x.timescale(a)


@channel("wobble", "Oscillating Doppler",
         [P("depth_pct", 0.5, "Depth", lo=0.0, hi=5.0, step=0.01, unit="%"),
          P("period", 2 ** 16, "Period", lo=64, hi=2 ** 20, log=True, unit="samples")],
         doc="Time warp ψ(t) = t + (DP/2π)·sin(2πt/P), instantaneous time-scale 1 + D·cos(2πt/P). Each "
             "cycle frequency α grows Bessel sidebands α + n/P (FM index ≈ αDP). Short P: you see the "
             "comb. Long P: the comb is too fine to resolve and α breathes instead — press play.")
def wobble(x, depth_pct, period):
    if period <= 0:
        raise ValueError(f"wobble period must be positive, got {period}")
    D = depth_pct / 100
    return x.vibrate(D * period / (2 * math.pi), period)


@channel("phase_noise", "Phase noise",
         [P("linewidth", 1e-3, "Linewidth β", lo=1e-6, hi=0.05, log=True, unit="cyc/sample")],
         doc="An oscillator's random-walk phase: x·e^{iφ}, Lorentzian linewidth β. Non-conjugate features "
             "see only phase differences over τ and survive, smoothed by the Lorentzian; conjugate features "
             "and spectral lines see the phase itself and vanish — in the long run: a record shorter than "
             "~1/(2πβ) still shows them.", seeded=True)
def phase_noise(x, linewidth, *, seed, key=0):
    if linewidth < 0:
        raise ValueError(f"phase_noise linewidth must be ≥ 0, got {linewidth}")
    return x.phase_noise(linewidth, seed=seed, key=7777 + key)                   # each op its own oscillator


@channel("iq", "I/Q imbalance",
         [P("gain_db", 1.0, "Gain mismatch", lo=-3.0, hi=3.0, step=0.05, unit="dB"),
          P("phase_deg", 5.0, "Phase mismatch", lo=-20.0, hi=20.0, step=0.1, unit="°")],
         doc="y = K₁x + K₂x*. The conjugate image gives even QPSK conjugate features at α = k/T₀ (centred at f = ±f₀).")
def iq(x, gain_db, phase_deg):
    return x.iq_imbalance(gain_db, phase_deg)
