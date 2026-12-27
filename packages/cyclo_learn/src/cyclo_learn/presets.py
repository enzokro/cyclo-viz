"""Curated benchmark scenes spanning RF communications, analog modulation, and rotating machinery."""
from copy import deepcopy
from typing import Any

PRESETS: list[dict[str, Any]] = [
    dict(id="bpsk", title="BPSK", category="Linear", tagline="The canonical cyclostationary signal",
         story="Spectral components separated by the symbol rate are correlated (non-conjugate feature "
               "at α = 1/T₀). Because the symbols are real, components mirrored about the carrier are "
               "correlated too: conjugate features at 2f₀ and 2f₀ ± 1/T₀.",
         spec={"seed": 1, "noise_db": -10, "sources": [
             {"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05, "rolloff": 0.35}]},
         view={"alpha_max": 0.5}),
    dict(id="qpsk", title="QPSK", category="Linear", tagline="Conjugate features vanish",
         story="Same pulse, same rate — but E[a²] = 0 for QPSK, so every conjugate feature is gone. The "
               "non-conjugate symbol-rate feature remains: it only needs E[|a|²].",
         spec={"seed": 1, "noise_db": -10, "sources": [
             {"type": "linear", "constellation": "qpsk", "rate": 0.1, "carrier": 0.05, "rolloff": 0.35}]},
         view={"alpha_max": 0.5}),
    dict(id="rect", title="Rectangular pulses", category="Linear", tagline="Infinite harmonics",
         story="A rectangular pulse has unlimited bandwidth, so P(f + α/2)·P*(f − α/2) never vanishes: "
               "features at every harmonic k/T₀ — and, because sampling aliases them, beyond.",
         spec={"seed": 2, "noise_db": -10, "sources": [
             {"type": "linear", "constellation": "bpsk", "rate": 0.0731, "carrier": 0.0, "pulse": "rect"}]},
         view={"alpha_max": 0.5}),
    dict(id="rolloff", title="Excess bandwidth", category="Linear", tagline="Drag the roll-off to zero",
         story="With an RRC pulse the symbol-rate feature lives only where the two shifted spectra overlap — "
               "the roll-off bands. Drag β → 0 and the ridge narrows to a sliver (what is left of it stays "
               "coherent: wherever both components exist, a clean PAM signal correlates them perfectly).",
         spec={"seed": 3, "noise_db": -15, "sources": [
             {"type": "linear", "constellation": "bpsk", "rate": 0.125, "carrier": 0.0, "rolloff": 0.25}]},
         view={"alpha_max": 0.4}),
    dict(id="msk", title="MSK", category="Continuous phase", tagline="OQPSK in disguise",
         story="Two BPSK rails, offset by half a symbol, with half-sine pulses: a constant-envelope signal. "
               "The offset cancels the odd non-conjugate harmonics; the conjugate features move to 2f₀ ± R_b/2.",
         spec={"seed": 4, "noise_db": -10, "sources": [{"type": "offset", "rate": 0.1, "carrier": 0.05}]},
         view={"alpha_max": 0.5}),
    dict(id="gmsk", title="GMSK", category="Continuous phase", tagline="Nonlinear, yet exactly PAM",
         story="GSM's modulation: a Gaussian-smoothed frequency pulse, a constant envelope, and a phase that "
               "remembers every bit ever sent. It is not linear in its symbols, but Laurent showed it is exactly a "
               "sum of PAM trains whose pseudo-symbols are correlated; that is how its theory is computed here. "
               "The pseudo-symbols alternate between real and imaginary, so a_k² flips sign every symbol: "
               "conjugate features at 2f₀ ± 1/(2T), with coherence ≈ 1.",
         spec={"seed": 14, "noise_db": -10, "sources": [
             {"type": "cpm", "index": "1/2", "shape": "gaussian", "bt": 0.3, "memory": 3, "rate": 0.1, "carrier": 0.05}]},
         view={"alpha_max": 0.5}),
    dict(id="ofdm", title="OFDM", category="Multicarrier & spread", tagline="The cyclic prefix is the feature",
         story="Each OFDM symbol repeats its tail as a prefix, so x(t) and x(t + T_u) correlate once per "
               "symbol: features at multiples of 1/(T_u + T_cp), across the band. Set the prefix to zero and "
               "they leave its interior, where the subcarriers' rectangular symbol windows cancel; only the "
               "band edges keep features, at multiples of 1/T_u.",
         spec={"seed": 5, "noise_db": -10, "sources": [{"type": "ofdm", "subcarriers": 32, "spacing": 1 / 64, "cp": 0.25}]},
         view={"alpha_max": 0.08, "nchan": 128}),
    dict(id="dsss", title="Spread spectrum", category="Multicarrier & spread", tagline="Hidden under the noise",
         story="A direct-sequence signal 14 dB below the noise: the PSD barely ripples. Its chip rate and "
               "code period still stand out in the cycle domain — Gardner's classic argument for CSP.",
         spec={"seed": 6, "noise_db": 0, "sources": [
             {"type": "dsss", "chip_rate": 0.25, "code_length": 31, "power_db": -14}]},
         view={"alpha_max": 0.3, "n": 65536}),
    dict(id="cochannel", title="Two signals, one band", category="Multicarrier & spread", tagline="Separated by cycle frequency",
         story="BPSK and QPSK on top of each other: one lump in the PSD. In the cycle domain each signal "
               "has its own symbol rate — the features separate cleanly.",
         spec={"seed": 7, "noise_db": -10, "sources": [
             {"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.0},
             {"type": "linear", "constellation": "qpsk", "rate": 0.0731, "carrier": 0.03, "power_db": -3}]},
         view={"alpha_max": 0.3}),
    dict(id="am", title="AM", category="Machinery & analog", tagline="First-order cyclostationarity",
         story="The carrier is an additive sine wave: the *mean* of the signal oscillates — a first-order "
               "cycle frequency. The real message adds a conjugate feature at 2f₀.",
         spec={"seed": 8, "noise_db": -10, "sources": [{"type": "am", "carrier": 0.1, "bandwidth": 0.03, "index": 0.7}]},
         view={"alpha_max": 0.5}),
    dict(id="bearing", title="Bearing fault", category="Machinery & analog", tagline="Antoni's second-order cyclostationarity",
         story="Impacts at the fault rate ring a resonance with i.i.d. non-cumulative timing jitter "
               "t_k = kT + ε_k (strictly CS2 with exact closed-form theory, distinct from cumulative "
               "random-walk slip). Jitter damps the periodic mean as e^{−2π²σ²f²} (to ~22% in the "
               "resonance band here) while leaving the *energy* periodic at the fault rate and its harmonics.",
         spec={"seed": 9, "noise_db": -10, "sources": [{"type": "impacts", "rate": 0.008, "resonance": 0.22}]},
         view={"alpha_max": 0.05}),
    dict(id="vibration", title="Vibrating platform", category="Channels", tagline="Cycle frequencies grow FM sidebands",
         story="The receiver shakes, so time itself is warped: t + ε·sin(2πt/P). That is a linear periodically "
               "time-varying system, so the signal stays cyclostationary, but every cycle frequency α grows "
               "Bessel sidebands at α ± n/P, with FM index ≈ α·D·P. Higher α, wider comb: the conjugate feature "
               "at 2f₀ + 1/T spreads twice as far as the one at 1/T, and the one at α = 0 does not move.",
         spec={"seed": 13, "noise_db": -10, "sources": [
             {"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05}],
             "channel": [{"type": "wobble", "depth_pct": 4.0, "period": 250}]},
         view={"alpha_max": 0.25}),
    dict(id="doppler", title="Doppler breathing", category="Channels", tagline="Press play",
         story="The same warp, slowed to a period of 2¹⁹ samples. Strictly it is still cyclostationary: each α "
               "is a comb of Bessel sidebands. But they are 1/P ≈ 2·10⁻⁶ apart, finer than any window can "
               "resolve, so what you see is the instantaneous cycle frequency α·(1 + D·cos 2πt/P) sweeping. "
               "Line spectrum or instantaneous frequency: the FM duality, for cycle frequencies.",
         spec={"seed": 10, "noise_db": -10, "sources": [
             {"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05}],
             "channel": [{"type": "wobble", "depth_pct": 3.0, "period": 2 ** 19}]},
         view={"alpha_max": 0.15, "selection": {"alpha": 0.1, "f": 0.05, "conj": False}}),
    dict(id="iq", title="I/Q imbalance", category="Channels", tagline="A conjugate feature from nowhere",
         story="QPSK has no conjugate features — until the receiver's I and Q arms mismatch. The image "
               "y = K₁x + K₂x* correlates mirrored frequencies: conjugate features at α = k/T₀.",
         spec={"seed": 11, "noise_db": -15, "sources": [
             {"type": "linear", "constellation": "qpsk", "rate": 0.125, "carrier": -0.08, "rolloff": 0.5}],
             "channel": [{"type": "iq", "gain_db": 1.5, "phase_deg": 8}]},
         view={"alpha_max": 0.5, "conj": True}),
    dict(id="phasenoise", title="Phase noise", category="Channels", tagline="What a free-running oscillator erases",
         story="The oscillator's phase random-walks. Non-conjugate features see only its change over the lag τ: "
               "they survive, blurred by a Lorentzian of width β. Conjugate features and the pilot tone's spectral "
               "line see the phase itself, which wanders without bound, so they vanish and the line melts into a "
               "Lorentzian. That 'vanish' is a statement about infinite time: drag β down toward 10⁻⁶, where "
               "the phase wanders less than a radian over this record (2πβN < 1), and the conjugate features "
               "come back.",
         spec={"seed": 15, "noise_db": -10, "sources": [
             {"type": "linear", "constellation": "bpsk", "rate": 0.1, "carrier": 0.05},
             {"type": "tone", "freq": -0.2, "power_db": -6}],
             "channel": [{"type": "phase_noise", "linewidth": 0.005}]},
         view={"alpha_max": 0.5}),
    dict(id="noise", title="Stationary noise", category="Null", tagline="The null hypothesis",
         story="Bandlimited Gaussian noise with a modulated-looking PSD. In the cycle domain: nothing. "
               "The detector's threshold is calibrated so this stays empty.",
         spec={"seed": 12, "noise_db": -10, "sources": [{"type": "noise_band", "center": 0.0, "bandwidth": 0.3}]},
         view={"alpha_max": 0.5}),
]

DEFAULT: dict[str, Any] = next(p for p in PRESETS if p["id"] == "bearing")
_BY_ID: dict[str, dict[str, Any]] = {str(p["id"]): p for p in PRESETS}


def list_presets() -> list[str]:
    "Return all curated benchmark preset IDs."
    return [str(p["id"]) for p in PRESETS]


def preset(name: str) -> dict[str, Any]:
    "Return a fresh copy of curated preset metadata, declarative spec, and default view."
    key = name.strip().lower()
    if key not in _BY_ID:
        raise KeyError(f"unknown preset {name!r}; choose from {', '.join(_BY_ID)}")
    return deepcopy(_BY_ID[key])
