"""Signal recipes: each one is a few lines composing the primitives.

Read them as the math: a PSK signal *is* a pulse train, delayed, mixed to its carrier and
scaled; MSK *is* OQPSK with half-sine pulses; OFDM *is* a PAM train whose pulse is a bank of
subcarriers; DSSS *is* PSK whose symbols are spread by a code; AM *is* a carrier plus a
bandlimited message. Because every recipe is built from atoms, `cyclo.theory` knows their exact
spectral correlation without any per-recipe derivation.
"""
import math
from fractions import Fraction
from typing import Any

import torch

from ._util import db2amp
from .alphabets import ALPHABETS, Alphabet, alphabet
from .cpm import cpm
from .process import Atom, Process, const, pam, pam_train, source_id
from .pulses import PULSES, OFDMBank, RaisedCosine, Resonance, Spread, make_pulse
from .rng import Spread as SpreadStream, Stream
from .spec import Param as P, source

_CONST = [k for k in ALPHABETS if not k.startswith("gaussian")]
_PULSE = list(PULSES)
RATE: dict[str, Any] = dict(lo=0.002, hi=0.5, log=True, unit="cyc/sample")
FREQ: dict[str, Any] = dict(lo=-0.5, hi=0.5, step=0.0005, unit="cyc/sample")
POWER = P("power_db", 0.0, "Power", lo=-30, hi=10, step=0.5, unit="dB")
PHASE = P("phase_deg", 0.0, "Carrier phase", lo=-180, hi=180, step=1, unit="°", advanced=True)
SPAN = P("span", 8, "Pulse span", lo=2, hi=24, step=1, unit="symbols", advanced=True,
         doc="Truncation of infinite pulses (RRC/RC/sinc), in symbols either side.")


def _check_pos(name: str, val: float, lo: float = 1e-5, hi: float = 10.0) -> float:
    if not (lo <= val <= hi):
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {val}")
    return val


def _check_span(span: int, hi: int = 64) -> int:
    s = int(span)
    if not (1 <= s <= hi):
        raise ValueError(f"span must be in [1, {hi}], got {s}")
    return s


def _finish(x: Process, carrier, phase_deg, power_db, tag) -> Process:
    x = x.mix(carrier, math.radians(phase_deg)) * db2amp(power_db)
    x.name = tag
    return x


def gaussian_band(width: float, alph="gaussian", *, key, seed, rolloff=0.25, span=12, tag="") -> Process:
    """Stationary Gaussian noise with a raised-cosine spectrum of (−6 dB) width `width`.
    Built as a PAM train at *twice* the Nyquist rate: copies of the pulse spectrum shifted by the
    symbol rate never overlap, so no cycle frequency survives (a Nyquist-rate sinc would leave a
    faint one at the band edges — the detector finds it)."""
    x = pam(alphabet(alph), RaisedCosine(1 / width, rolloff, span), 1 / (2 * width), key=key, seed=seed, tag=tag)
    return x * math.sqrt(0.5)


@source("linear", "PSK · QAM · ASK", group="Linear modulation",
        doc="x(t) = g·e^{i2πf₀t}·Σₖ aₖ·p(t − kT₀ − t₀).  Non-conjugate features at α = k/T₀ "
            "(only |k| ≤ 1 survive a bandlimited pulse — the excess bandwidth is the feature); "
            "conjugate features at α = 2f₀ + k/T₀ only if E[a²] ≠ 0 (BPSK, ASK — not QPSK/QAM).",
        params=[P("constellation", "bpsk", "Constellation", choices=_CONST),
                P("rate", 0.1, "Symbol rate 1/T₀", **RATE),
                P("carrier", 0.05, "Carrier f₀", **FREQ),
                POWER,
                P("pulse", "rrc", "Pulse", choices=_PULSE),
                P("rolloff", 0.35, "Roll-off β", lo=0.0, hi=1.0, step=0.01,
                  doc="Excess bandwidth of RRC/RC pulses (BT for Gaussian)."),
                PHASE,
                P("timing", 0.0, "Timing offset t₀", lo=0.0, hi=1.0, step=0.01, unit="T₀", advanced=True),
                SPAN])
def linear(constellation, rate, carrier, power_db, pulse, rolloff, phase_deg, timing, span, *, key, seed):
    _check_pos("rate", rate)
    span = _check_span(span)
    T = 1 / rate
    tag = f"{constellation.upper()}"
    x = pam(alphabet(constellation), make_pulse(pulse, T, rolloff, span), T, key=key, seed=seed, tag=tag)
    return _finish(x.delay(timing * T), carrier, phase_deg, power_db, tag)


@source("offset", "MSK · OQPSK", group="Linear modulation",
        doc="Two BPSK rails, the Q rail delayed by half a rail-symbol. With half-sine pulses this "
            "is exactly MSK (constant envelope). The offset cancels the odd non-conjugate harmonics "
            "and moves the conjugate features to 2f₀ ± R_b/2.",
        params=[P("rate", 0.1, "Bit rate R_b", **RATE),
                P("carrier", 0.05, "Carrier f₀", **FREQ),
                POWER,
                P("pulse", "half-sine", "Pulse", choices=_PULSE),
                P("rolloff", 0.35, "Roll-off β", lo=0.0, hi=1.0, step=0.01, advanced=True),
                PHASE, SPAN])
def offset(rate, carrier, power_db, pulse, rolloff, phase_deg, span, *, key, seed):
    _check_pos("rate", rate)
    span = _check_span(span)
    T = 2 / rate                                   # each rail carries every other bit
    p = make_pulse(pulse, T, rolloff, span)
    tag = "MSK" if pulse == "half-sine" else "OQPSK"
    i = pam(alphabet("bpsk"), p, T, key=key, seed=seed, sub=0, tag=tag)
    q = pam(alphabet("bpsk"), p, T, key=key, seed=seed, sub=1, tag=tag).delay(T / 2)
    return _finish((i + q * 1j) * math.sqrt(0.5), carrier, phase_deg, power_db, tag)


@source("cpm", "CPM · GMSK · CPFSK", group="Continuous phase",
        doc="s(t) = exp(i·2πh·Σₙαₙq(t − nT)): constant envelope, and a phase that remembers every "
            "symbol. Exactly Laurent's sum of 2^{L−1} PAM trains with correlated pseudo-symbols. "
            "Non-conjugate features at k/T; conjugate ones at 2f₀ ± 1/(2T), only for h = ½ (MSK, GMSK).",
        params=[P("index", "1/2", "Modulation index h", choices=["1/2", "1/3", "1/4", "2/3", "3/4", "1/5", "3/8", "5/16"]),
                P("rate", 0.1, "Symbol rate 1/T", **RATE),
                P("carrier", 0.05, "Carrier f₀", **FREQ),
                POWER,
                P("shape", "gaussian", "Frequency pulse", choices=["gaussian", "rec", "rc"],
                  doc="gaussian: GMSK's rect ⊛ Gaussian (BT) · rec: CPFSK (L = 1 and h = ½ is MSK) · rc: raised cosine."),
                P("bt", 0.3, "Gaussian BT", lo=0.15, hi=1.0, step=0.01),
                P("memory", 3, "Pulse length L", lo=1, hi=4, step=1, unit="symbols"),
                PHASE])
def cpm_source(index, rate, carrier, power_db, shape, bt, memory, phase_deg, *, key, seed):
    _check_pos("rate", rate)
    mem = int(memory)
    if not (1 <= mem <= 6):
        raise ValueError(f"CPM memory L must be in [1, 6], got {mem}")
    h = Fraction(index)
    if h == Fraction(1, 2):
        tag = "GMSK" if shape == "gaussian" else "MSK" if (shape == "rec" and memory == 1) else "CPM"
    else:
        tag = f"CPM h={index}"
    x = cpm(h, int(memory), shape, 1 / rate, key=key, seed=seed, bt=bt, tag=tag)
    return _finish(x, carrier, phase_deg, power_db, tag)


@source("ofdm", "OFDM", group="Multicarrier",
        doc="M subcarriers spaced Δf, each a PAM train of rectangular pulses e^{i2πf_m(t−T_cp)} on "
            "[0, T_u+T_cp). The cyclic prefix copies the symbol tail, so x(t) and x(t+T_u) correlate "
            "once per symbol: features at α = k/(T_u+T_cp); without a CP they nearly vanish.",
        params=[P("subcarriers", 32, "Subcarriers M", lo=4, hi=128, step=1),
                P("spacing", 1 / 64, "Spacing Δf", lo=1 / 512, hi=1 / 8, log=True, unit="cyc/sample"),
                P("cp", 0.25, "Cyclic prefix", lo=0.0, hi=0.5, step=0.01, unit="× T_u"),
                P("carrier", 0.0, "Carrier f₀", **FREQ),
                POWER,
                P("constellation", "qpsk", "Subcarrier constellation", choices=_CONST, advanced=True),
                P("dc_null", True, "Null DC subcarrier", advanced=True)])
def ofdm(subcarriers, spacing, cp, carrier, power_db, constellation, dc_null, *, key, seed):
    _check_pos("spacing", spacing, 1e-5, 1.0)
    sc = int(subcarriers)
    if not (1 <= sc <= 512):
        raise ValueError(f"OFDM subcarriers must be in [1, 512], got {sc}")
    Tu = 1 / spacing
    m = torch.arange(subcarriers + int(dc_null)) - subcarriers // 2
    if dc_null:
        m = m[m != 0]
    bank = OFDMBank(Tu, cp * Tu, m.double() * spacing)
    x = pam(alphabet(constellation), bank, bank.T, key=key, seed=seed, tag="OFDM")
    return _finish(x, carrier, 0.0, power_db, "OFDM")


_TAPS = {3: (3, 2), 4: (4, 3), 5: (5, 3), 6: (6, 5), 7: (7, 6), 8: (8, 6, 5, 4), 9: (9, 5), 10: (10, 7)}


def m_sequence(length: int) -> torch.Tensor:
    "Maximal-length ±1 sequence of length 2ⁿ−1 from a Fibonacci LFSR."
    n = round(math.log2(length + 1))
    state, out = [1] * n, []
    for _ in range(2 ** n - 1):
        out.append(state[-1])
        fb = 0
        for t in _TAPS[n]:
            fb ^= state[t - 1]
        state = [fb] + state[:-1]
    return torch.tensor([1.0 - 2 * b for b in out])


@source("dsss", "Direct-sequence spread spectrum", group="Spread spectrum",
        doc="Each data symbol is multiplied by a length-N code at the chip rate. Spread far below the "
            "noise floor, invisible in the PSD — yet the chip rate and the code period (k/(N·T_c)) "
            "remain as cycle frequencies. Gardner's classic demonstration.",
        params=[P("chip_rate", 0.25, "Chip rate 1/T_c", **RATE),
                P("code_length", 31, "Code length N", choices=[7, 15, 31, 63, 127, 255]),
                P("carrier", 0.0, "Carrier f₀", **FREQ),
                POWER,
                P("constellation", "bpsk", "Data constellation", choices=_CONST, advanced=True),
                P("pulse", "rrc", "Chip pulse", choices=_PULSE, advanced=True),
                P("rolloff", 0.5, "Roll-off β", lo=0.0, hi=1.0, step=0.01, advanced=True),
                PHASE, SPAN])
def dsss(chip_rate, code_length, carrier, power_db, constellation, pulse, rolloff, phase_deg, span, *, key, seed):
    _check_pos("chip_rate", chip_rate)
    span = _check_span(span)
    Tc, code = 1 / chip_rate, m_sequence(code_length)
    alph, chip = alphabet(constellation), make_pulse(pulse, 1 / chip_rate, rolloff, span)
    data = Stream(alph.draw, seed, source_id(key))
    chips = SpreadStream(data, code)
    sp = Spread(chip, code)
    atom = Atom(source_id(key), sp.T, sp.freq, sp.time, tag="DSSS", support=(sp.lo, sp.hi))
    x = Process(lambda t: pam_train(t, Tc, chip, chips), [atom], {source_id(key): alph}, name="DSSS")
    return _finish(x, carrier, phase_deg, power_db, "DSSS")


@source("am", "AM · DSB", group="Analog",
        doc="A carrier plus a real bandlimited Gaussian message: x = A(1 + μ·m(t))·e^{i2πf₀t}. The "
            "carrier is an additive sine wave — first-order cyclostationarity, a periodic *mean*. "
            "The real message gives conjugate features at α = 2f₀. Suppressed carrier = DSB-SC.",
        params=[P("bandwidth", 0.03, "Message bandwidth B", lo=0.002, hi=0.2, log=True, unit="cyc/sample"),
                P("carrier", 0.1, "Carrier f₀", **FREQ),
                P("index", 0.7, "Modulation index μ", lo=0.0, hi=2.0, step=0.01),
                POWER,
                P("suppressed", False, "Suppress carrier (DSB-SC)"),
                PHASE,
                P("span", 12, "Message filter span", lo=4, hi=32, step=1, advanced=True)])
def am(bandwidth, carrier, index, power_db, suppressed, phase_deg, span, *, key, seed):
    _check_pos("bandwidth", bandwidth, 1e-4, 0.5)
    span = _check_span(span)
    msg = gaussian_band(2 * bandwidth, "gaussian-real", key=key, seed=seed, span=span, tag="AM")  # real, |f| < B
    if suppressed:
        x, norm = msg, 1.0
    else:
        x, norm = const(1.0, "AM carrier") + msg * index, 1 / math.sqrt(1 + index ** 2)
    return _finish(x * norm, carrier, phase_deg, power_db, "DSB" if suppressed else "AM")


@source("tone", "Tone", group="Analog",
        doc="A pure sine wave: the simplest first-order cyclostationary signal. Its mean is "
            "A·e^{i2πft} — a time-varying first moment.",
        params=[P("freq", 0.15, "Frequency", **FREQ), POWER, PHASE])
def tone(freq, power_db, phase_deg, *, key, seed):
    return _finish(const(1.0, "tone"), freq, phase_deg, power_db, "Tone")


@source("noise_band", "Bandlimited noise", group="Stationary",
        doc="Circular Gaussian noise through an ideal bandpass filter: wide-sense *stationary*. Same "
            "PSD shape as a modulated signal can have — and nothing at all in the cycle domain. The "
            "null hypothesis.",
        params=[P("center", 0.0, "Center", **FREQ),
                P("bandwidth", 0.25, "Bandwidth", lo=0.005, hi=1.0, log=True, unit="cyc/sample"),
                POWER,
                P("rolloff", 0.25, "Edge roll-off", lo=0.0, hi=1.0, step=0.01, advanced=True),
                P("span", 12, "Filter span", lo=4, hi=32, step=1, advanced=True)])
def noise_band(center, bandwidth, power_db, rolloff, span, *, key, seed):
    _check_pos("bandwidth", bandwidth, 1e-4, 1.0)
    span = _check_span(span)
    x = gaussian_band(bandwidth, key=key, seed=seed, rolloff=rolloff, span=span, tag="noise band")
    return _finish(x, center, 0.0, power_db, "Noise band")


@source("impacts", "Impacts (bearing fault)", group="Machinery",
        doc="Periodic impacts ringing a structural resonance with random amplitudes and i.i.d. "
            "non-cumulative timing jitter t_k = kT + ε_k — a strictly CS2 model with exact closed-form "
            "theory (distinct from Antoni & Randall's cumulative random-walk slip t_k = t_{k−1} + T + δ_k, "
            "which broadens higher harmonics into pseudo-cyclostationarity). Jitter damps the periodic mean "
            "as e^{−2π²σ²f²} while leaving the *energy* periodic at the fault rate and its harmonics.",
        params=[P("rate", 0.008, "Fault rate", lo=0.001, hi=0.05, log=True, unit="cyc/sample"),
                P("resonance", 0.22, "Resonance f_r", lo=0.02, hi=0.48, step=0.001, unit="cyc/sample"),
                P("damping", 0.03, "Resonance bandwidth", lo=0.002, hi=0.2, log=True, unit="cyc/sample"),
                P("jitter", 0.01, "Timing jitter", lo=0.0, hi=0.1, step=0.001, unit="× T"),
                POWER,
                P("spread", 0.2, "Amplitude spread", lo=0.0, hi=1.0, step=0.01, advanced=True)])
def impacts(rate, resonance, damping, jitter, power_db, spread, *, key, seed):
    _check_pos("rate", rate, 1e-5, 0.5)
    _check_pos("damping", damping, 1e-4, 1.0)
    T = 1 / rate
    amps = Alphabet("impact", torch.tensor([1 - spread, 1 + spread], dtype=torch.complex128))
    x = pam(amps, Resonance(T, resonance, damping), T, key=key, seed=seed, jitter=jitter * T, tag="Impacts")
    return _finish(x * (1 / math.sqrt(1 + spread ** 2)), 0.0, 0.0, power_db, "Impacts")
