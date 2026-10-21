"""The session engine: a spec in, everything the visualizer draws out.

Three products, all computed with `cyclo`:
  snapshot   a high-resolution analysis of one block: PSD, waterfall, FAM planes (non-conjugate and
             conjugate, |S| and |C|), the exact theory on the same grid, a blind SSCA search with
             cycle-domain profiles, cyclic autocorrelations for the time-varying moments, first-order
             lines and higher-order cyclic cumulants;
  selection  one (f, α) cell explained: the slice S^α(f), C^α(f) against theory, and the two
             sub-band demodulates whose products average to the coherence (the 'probe');
  live       the infinite time series played forward: waterfall rows, a sliding-window FAM, the
             probe and the cyclic autocorrelations accumulating as integration time grows.
"""
import copy
import json
import math
import time
from collections import OrderedDict

import torch

import cyclo
from cyclo import theory
from cyclo._util import cumsum, ramp, window as make_window
from cyclo.caf import _exp_matrix
from cyclo.scf import fam_guide, fam_image, scf_slice
from cyclo.spec import Param, build
from cyclo.spectral import frames, psd, spectrogram

from .presets import DEFAULT
from .recording import STORE, Recording

ANALYSIS = [
    Param("n", 65536, "Block length N", choices=[16384, 32768, 65536, 131072, 262144], unit="samples",
          doc="Integration time Δt of the snapshot. Reliability needs Δt·Δf ≫ 1."),
    Param("nchan", 128, "Channels 1/Δf", choices=[32, 64, 128, 256],
          doc="Spectral resolution Δf of the bifrequency plane: the FAM channelizer size."),
    Param("alpha_max", 0.5, "Cycle-frequency span", lo=0.01, hi=1.0, log=True, unit="cyc/sample",
          doc="Show α ∈ [0, α_max] (non-conjugate) and [−α_max, α_max] (conjugate)."),
    Param("estimator", "fam", "Plane estimator", choices=["fam", "fast-sc"],
          doc="FFT Accumulation Method (Roberts, Brown & Loomis) or Antoni's Fast-SC: frequency-shifted "
              "channel pairs, FFT over frames, each strip equalised by its window's response."),
    Param("pfa", 1e-3, "False-alarm probability", choices=[1e-6, 1e-4, 1e-3, 1e-2], advanced=True,
          doc="Overall p_fa of the blind search across every cell of the plane."),
    Param("live_chunk", 4096, "Live speed", choices=[1024, 2048, 4096, 8192, 16384], unit="samples/frame"),
    Param("live_frames", 1024, "Live integration P", choices=[128, 256, 512, 1024, 2048], advanced=True,
          doc="Frames in the live FAM window: Δt = P·Δf⁻¹/4 samples."),
]
ROWS = 256
LIVE_NCHAN = 64
THEORY_BUDGET = 25.0       # seconds of exact theory one snapshot may spend before the scene goes without
WF_NFFT = 256


def _db(x, floor=1e-12):
    return 10 * torch.log10(torch.clamp(torch.as_tensor(x, dtype=torch.float32), min=floor))


def _ms(t0):
    return round((time.perf_counter() - t0) * 1000, 1)


def _demodulate(x, fc, nfft, hop, n0):
    "Complex demodulate of the sub-band at fc (any frequency): Σ_n w[n − n_m]·x[n]·e^{−i2πf_c·n}."
    w = make_window("hann", nfft, x.device).to(torch.complex64)
    u = x * ramp(-fc, len(x), n0, x.device)
    return frames(u, nfft, hop) @ w


class Session:
    def __init__(self, device=None):
        self.device = cyclo.get_device(device)
        self.analysis = {p.name: p.default for p in ANALYSIS}
        self.spec = copy.deepcopy(DEFAULT.get("spec"))
        self.analysis.update({k: v for k, v in DEFAULT.get("view", {}).items() if k in self.analysis})
        self.proc = build(self.spec)
        self.version = 0
        self.cursor = 0                      # absolute sample index of the live stream head
        self.block = None                    # (x, n0) of the latest snapshot
        self.cycles = {False: [0.0], True: []}
        self.taus = torch.arange(-16, 17)
        self.sel = None
        self.theory_cache = OrderedDict()   # theory depends on the scene, not its realisation
        self.theory_off = {}                 # scenes whose exact theory exceeds the budget: why
        self._deadline = None
        self._reset_live()

    # ------------------------------------------------------------------ configuration
    def configure(self, spec=None, analysis=None, keep_selection=True):
        if spec is not None:
            proc = STORE.get(spec["recording"]) if isinstance(spec, dict) and "recording" in spec else build(spec)
            self.spec, self.proc = spec, proc
        if not keep_selection:
            self.sel = None
        if analysis:
            known = {p.name: p for p in ANALYSIS}
            for k, v in analysis.items():
                if k in known:
                    self.analysis[k] = known[k].coerce(v)
        self.version += 1
        self._reset_live(keep_stream=True)

    def _reset_live(self, keep_stream=False):
        A = self.analysis
        self.live = dict(buf=None if not keep_stream else (self.live or {}).get("buf"),
                         probe=None, caf=None, psd=None, ticks=0, started=time.perf_counter())

    # ------------------------------------------------------------------ snapshot
    def snapshot(self, from_stream=False, draft=False):
        "Everything for one block. A `draft` (while a slider is dragged) uses a quarter of the block."
        A, P = self.analysis, self.proc
        N, nchan, amax = A["n"], A["nchan"], A["alpha_max"]
        if isinstance(P, Recording):          # a block longer than the record would repeat it, and
            N = min(N, 1 << (len(P.x).bit_length() - 1))       # invent cycle frequencies at k/len
        N //= 4 if draft else 1
        t_all, tm = time.perf_counter(), {}
        n0 = max(self.cursor - N, 0) if from_stream else 0
        t0 = time.perf_counter()
        x_ext = P.render(N + 2 * nchan, n0, self.device)       # a little extra so the SSCA spans all N
        x = x_ext[:N]
        self.block = (x, n0)
        tm["render"] = _ms(t0)
        arrays, meta = {}, {}

        # --- spectra
        t0 = time.perf_counter()
        f, S = psd(x, 512)
        arrays["psd_f"], arrays["psd"] = f, _db(S)
        self._deadline = time.perf_counter() + THEORY_BUDGET
        S_th = self._theory(theory.psd, P, f)
        if S_th is not None:
            arrays["psd_theory"] = _db(S_th)
        lines_th = self._theory(theory.lines, P) or []
        wf_f, wf, row_len = spectrogram(x, WF_NFFT, ROWS)
        arrays["wf"] = _db(wf)
        tm["spectra"] = _ms(t0)

        # --- planes: FAM estimate and exact theory on the same display grid
        ranges = {False: (0.0, amax), True: (-amax, amax)}
        res = None
        for conj in (False, True):
            t0 = time.perf_counter()
            key = "c" if conj else "nc"
            if A["estimator"] == "fast-sc":
                pl = cyclo.fast_sc(x, nchan, conj, alpha_range=ranges[conj], pad=2, n0=n0)
                img = dict(C=pl.image(ROWS, nchan, ranges[conj], "C"), S=pl.image(ROWS, nchan, ranges[conj], "S"),
                           profile=pl.profile("C", ranges[conj], bins=2048)[1],
                           df=pl.df, dalpha=pl.dalpha, dt=pl.dt, K=pl.K)
                # H0 guide: each strip offset δ has its own null level (the equalisation lifts strip
                # edges); the per-δ median of |C|² estimates it (features are sparse), Exp(1) above
                med = float((pl.C.abs() ** 2).median(dim=1).values.max())
                meta[f"{key}_threshold"] = math.sqrt(med / math.log(2) * math.log(pl.C.numel() / A["pfa"]))
            else:
                img = fam_image(x, nchan, conj, ROWS, nchan, ranges[conj], n0=n0)
                # H0 guide for the displayed (FAM) profile: |C|² is Exp(μ) per cell offset, the
                # conjugate self-pairs Exp(2μ), each level measured; Bonferroni over the cells in view
                meta[f"{key}_threshold"] = fam_guide(img, A["pfa"])
            arrays[f"{key}_C"], arrays[f"{key}_S"] = img["C"], _db(img["S"])
            arrays[f"{key}_cdp"] = img["profile"]
            res = dict(df=img["df"], dalpha=img["dalpha"], dt=img["dt"], K=img["K"])
            tm[f"plane_{key}"] = _ms(t0)
            t0 = time.perf_counter()
            lo, hi = ranges[conj]
            edges = torch.linspace(lo, hi, ROWS + 1, dtype=torch.float64)
            sub = (torch.arange(2 * nchan, dtype=torch.float64) + 0.5) / (2 * nchan) - 0.5
            th = self._theory(self._theory_plane, P, edges, sub, conj, (nchan, amax))
            if th is not None:
                S_t, C_t, feats = th
                arrays[f"{key}_C_theory"] = C_t.reshape(ROWS, nchan, 2).amax(-1)
                arrays[f"{key}_S_theory"] = _db(S_t.reshape(ROWS, nchan, 2).amax(-1))
                meta[f"{key}_theory"] = [dict(alpha=ft.alpha, strength=ft.strength, label=ft.label,
                                              f=float(sub[int(ft.C.abs().argmax())]) if ft.C is not None else 0.0)
                                         for ft in feats if ft.strength > 0.02 and (conj or ft.alpha > 1e-9)][:256]
                tm[f"theory_{key}"] = _ms(t0)

        exact = self._exact()
        if not exact:                        # a budget that ran out part-way: no theory at all, not half
            for k in [k for k in arrays if k.endswith("_theory")]:
                del arrays[k]
            for k in ("nc_theory", "c_theory"):
                meta.pop(k, None)
            lines_th = []
        meta["theory_note"] = self.theory_off.get(self._scene())

        # --- blind search (SSCA, standardised null) and cycle-domain profiles
        dets_all = self.dets = {}
        for conj in (False, True):
            t0 = time.perf_counter()
            key = "c" if conj else "nc"
            dets, cd_alpha, cd, th = cyclo.search(x_ext, min(nchan, 64), conj, A["pfa"])
            lo, hi = ranges[conj]
            prof = arrays[f"{key}_cdp"].float().cpu()             # displayed profile: the plane's own (FAM)
            bins = len(prof)
            truth = meta.get(f"{key}_theory", [])
            tol = 4 / max(N, 1)
            out = []
            for d in dets:
                if not lo <= d.alpha < hi:
                    continue
                best = min(truth, key=lambda t: abs(t["alpha"] - d.alpha), default=None)
                label = best["label"] if best and abs(best["alpha"] - d.alpha) < tol + 1e-4 * abs(d.alpha) else ""
                i = int((d.alpha - lo) / (hi - lo) * bins)
                height = float(prof[max(i - 2, 0): i + 3].max())
                out.append(dict(alpha=d.alpha, strength=height, coherence=d.strength, score=d.score, label=label))
            meta[f"{key}_detections"] = out
            dets_all[conj] = dets
            tm[f"search_{key}"] = _ms(t0)

        # --- time-varying moments: cyclic autocorrelations at the detected cycle frequencies
        t0 = time.perf_counter()
        meta["moments"] = self._moments(x, n0, dets_all, arrays, S)
        tm["moments"] = _ms(t0)

        # --- first-order: additive sine waves
        lines = cyclo.find_lines(x)
        power = float((x.abs() ** 2).mean())
        meta["lines"] = [dict(f=fl, re=a.real, im=a.imag, db=10 * math.log10(abs(a) ** 2 + 1e-30))
                         for fl, a, _ in lines if abs(a) ** 2 > 1e-4 * power]
        meta["lines_theory"] = [dict(f=fl, re=a.real, im=a.imag, label=lab) for fl, a, lab in lines_th]

        tm["total"] = _ms(t_all)
        meta.update(dict(
            version=self.version, n=N, n0=n0, nchan=nchan, draft=draft, rows=ROWS, alpha_max=amax, exact=exact,
            device=str(self.device), resolution=res, timings=tm, power_db=10 * math.log10(power + 1e-30),
            noise_db=10 * math.log10(P.noise) if P.noise > 0 else None, wf_row_len=row_len,
            components=[dict(tag=a.tag, T=a.T, f0=a.f0) for a in _first_atoms(P)],
            recording=P.info() if isinstance(P, Recording) else None,
            selection=self._default_selection(meta)))
        return meta, arrays

    def _scene(self):
        "The scene, without its realisation: what the theory depends on."
        spec = {k: v for k, v in self.spec.items() if k != "seed"} if isinstance(self.spec, dict) else self.spec
        return json.dumps(spec, sort_keys=True, default=str)

    def _exact(self):
        return self.proc.exact and self._scene() not in self.theory_off

    def _theory(self, fn, *args, **kw):
        """A theory evaluation within this snapshot's budget. Past it, None — and the scene goes
        without theory from then on (estimates, detections and blind labels carry on), rather than
        freeze the session: a periodic warp on OFDM pairs a thousand Bessel-sideband atoms."""
        if not self._exact():
            return None
        left = (self._deadline or time.perf_counter() + THEORY_BUDGET) - time.perf_counter()
        try:
            with theory.budget(max(left, 0.0)):
                return fn(*args, **kw)
        except theory.TheoryTimeout:
            self.theory_off[self._scene()] = (f"its exact theory needs more than {THEORY_BUDGET:.0f} s "
                                              f"({len(self.proc.atoms)} atoms); estimates only")
            return None

    def _theory_plane(self, P, edges, sub, conj, grid):
        "theory.plane, remembered for the last few scenes: a new seed, a pause or a new p_fa reuse it."
        key = (self._scene(), grid, conj)
        if key not in self.theory_cache:
            self.theory_cache[key] = theory.plane(P, edges, sub, conj)
            while len(self.theory_cache) > 8:
                self.theory_cache.popitem(last=False)
        self.theory_cache.move_to_end(key)
        return self.theory_cache[key]

    def _default_selection(self, meta):
        if self.sel is not None:
            return self.sel
        for key, conj in (("nc", False), ("c", True)):
            d = meta.get(f"{key}_detections")
            if d:
                best = max(d, key=lambda v: v["strength"])
                return dict(alpha=best["alpha"], f=self._peak_f(best["alpha"], conj), conj=conj)
        return dict(alpha=0.1, f=0.0, conj=False)

    def _peak_f(self, alpha, conj):
        "Where along f the correlation at α is strongest (|S|: coherence alone favours band edges)."
        x, n0 = self.block
        f, S, C = scf_slice(x, alpha, 256, conj=conj, n0=n0)
        m, f = S.abs().cpu(), f.cpu()                     # f is float64: MPS cannot hold it
        if conj:                             # skip the f ≈ 0 diagonal, where a component pairs with itself
            m = torch.where(f.abs() < 4 / 256, torch.zeros_like(m), m)
        return float(f[int(m.argmax())])

    def _moments(self, x, n0, dets, arrays, S_psd):
        # lag range from the data: where the autocorrelation (inverse FFT of the PSD) has decayed
        R0 = torch.fft.ifft(torch.fft.ifftshift(S_psd.cpu().to(torch.complex64))).abs()[:257]
        ref = float(R0[1:].max())
        live = torch.nonzero(R0[1:] > 0.1 * ref).flatten()
        tau_c = int(live.max()) + 1 if len(live) else 8
        out = {}
        for conj in (False, True):
            key = "c" if conj else "nc"
            top = sorted(dets[conj], key=lambda d: -d.score)[:8]
            if conj:
                alphas = sorted({round(d.alpha, 9) for d in top})
            else:
                alphas = sorted({0.0} | {round(s * d.alpha, 9) for d in top for s in (1, -1)})
            pos = [abs(a) for a in alphas if abs(a) > 1e-9]
            fund = min(pos) if pos else 0.05
            if not conj:
                self.cycles[False] = alphas
            else:
                self.cycles[True] = alphas
            tmax = int(min(128, max(8, round(1.25 * tau_c))))
            taus = torch.arange(-tmax, tmax + 1)
            if not conj:
                self.taus = taus
            if alphas:
                R = cyclo.cyclic_autocorrelation(x, alphas, taus, conj=conj, n0=n0)
                arrays[f"{key}_caf"] = R
            out[key] = dict(alphas=alphas, taus=[int(taus[0]), int(taus[-1])], period=1 / fund)
        return out

    def hos(self):
        "Higher-order cyclic-cumulant fingerprint, blind: carrier and symbol rate from the data alone."
        if self.block is None:
            self.snapshot()
        x, n0 = self.block
        t0 = time.perf_counter()
        est = cyclo.blind.estimates(x.cpu())             # many small steps: ~7× faster on the CPU than MPS
        out = self._hos(x.cpu(), n0, est)
        if out is not None and len(est["signals"]) > 1:  # the fingerprint is the first signal's; name the rest
            out["others"] = [dict(f0=s["f0"], rate=s["rate"], order=s["order"]) for s in est["signals"][1:]]
        tol = 4 / len(x)
        sigs = est["signals"] or [dict(f0=est["f0"], rate=est["rate"])]

        def name(alpha, conj):           # the first signal that explains α; numbered when there are several
            for i, s in enumerate(sigs):
                lab = cyclo.blind.label(alpha, conj, s["f0"], s["rate"], tol)
                if lab:
                    return f"#{i + 1}·{lab}" if len(sigs) > 1 else lab
            return ""
        labels = [dict(alpha=d.alpha, conj=conj, label=name(d.alpha, conj))
                  for conj, dets in getattr(self, "dets", {}).items() for d in dets]
        blind = dict(rate=est["rate"], f0=est["f0"], order=est["order"], labels=[l for l in labels if l["label"]],
                     signals=[dict(f0=s["f0"], rate=s["rate"], order=s["order"]) for s in est["signals"]])
        return dict(version=self.version, hos=out, blind=blind, ms=_ms(t0)), {}

    def _truth(self, f0, rate):
        "The scene's finite-alphabet component that the blind estimates found, if it is exactly known."
        if not self._exact():
            return None
        cand = [a for a in self.proc.atoms
                if a.tf is not None and getattr(self.proc.sources[a.src], "points", None) is not None]
        tol = 20 / self.analysis["n"]
        hits = [a for a in cand if abs(1 / a.T - rate) < tol and abs((a.f0 - f0 + 0.5) % 1 - 0.5) < tol]
        return min(hits, key=lambda a: abs(1 / a.T - rate), default=None)

    def _hos(self, x, n0, est=None):
        orders = [(2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (6, 0), (6, 1), (6, 2), (6, 3)]
        H = 2
        b = cyclo.blind_cumulants(x, orders, harmonics=H, n0=n0, est=est)
        lam = (est or {}).get("carrier_stat")            # (est is reused for the cumulants below)
        if b is None:
            return None
        est, a = b["cumulants"], self._truth(b["f0"], b["rate"])
        P_ref = theory.cyclic_cumulant(self.proc, 2, 1, 0.0) if a is not None else None
        noise = self.proc.noise
        if P_ref is None or abs(P_ref) < 1e-9:
            P_ref = abs(complex(est[2, 1][1][H])) - noise
        P_ref = max(abs(P_ref), 1e-9)
        rows = []
        B, L = 8, len(x) // 8                # standard errors by batch means: the same f₀ and 1/T on
        parts = [cyclo.cyclic_cumulants(x[i * L:(i + 1) * L], b["f0"], b["rate"], orders,   # 8 blocks,
                                        harmonics=H, n0=n0 + i * L) for i in range(B)]       # sd/√B
        for (n, m) in orders:
            A, V = est[n, m]
            spread = torch.stack([p[n, m][1] for p in parts]).to(torch.complex128)
            ses = ((spread - spread.mean(0)).abs() ** 2).sum(0).div(B - 1).sqrt() / math.sqrt(B)
            for i, k in enumerate(range(-H, H + 1)):
                se = float(ses[i]) / P_ref ** (n / 2)
                th = None if a is None else theory.cyclic_cumulant(self.proc, n, m, (n - 2 * m) * a.f0 + k / a.T)
                at_zero = abs((k * b["rate"] + 0.5) % 1 - 0.5) < 0.5 / len(x)       # k/T ≡ 0: the noise too
                val = complex(V[i]) - (noise if (n, m) == (2, 1) and at_zero else 0)
                rows.append(dict(n=n, m=m, k=k, alpha=float(A[i]), est=abs(val) / P_ref ** (n / 2), se=se,
                                 theory=None if th is None else abs(th) / P_ref ** (n / 2)))
        return dict(tag=a.tag if a is not None else "blind", f0=b["f0"], rate=b["rate"], order=b["order"],
                    carrier_stat=lam,
                    true_f0=None if a is None else a.f0, true_rate=None if a is None else 1 / a.T,
                    rows=rows, power_db=10 * math.log10(P_ref))

    # ------------------------------------------------------------------ selection
    def select(self, f, alpha, conj):
        if self.block is None:
            self.snapshot()
        x, n0 = self.block
        if self._exact():                    # snap onto an exact cycle frequency within resolution
            tol = 3 / len(x) + 1e-4 * abs(alpha)
            self._deadline = time.perf_counter() + THEORY_BUDGET
            near = self._theory(theory.features, self.proc, torch.zeros(1, dtype=torch.float64), conj,
                                (alpha - tol, alpha + tol), coherence=False, min_strength=0) or []
            if near:
                alpha = min(near, key=lambda ft: abs(ft.alpha - alpha)).alpha
        self.sel = dict(f=float(f), alpha=float(alpha), conj=bool(conj))
        nchan = self.analysis["nchan"]
        pow2 = lambda v, lo, hi: int(min(hi, max(lo, 2 ** math.ceil(math.log2(max(v, 1))))))
        sep = abs(alpha) if not conj else abs(2 * f)                # spacing of the two components
        nfft_slice = pow2(4 / max(abs(alpha), 1e-9), 256, 2048)       # resolve the slice's structure
        fs, S, C = scf_slice(x, alpha, nfft_slice, conj=conj, n0=n0)
        arrays = {"slice_f": fs, "slice_S": S, "slice_C": C}
        meta = dict(self.sel)
        feats = self._theory(theory.features, self.proc, fs, conj, (alpha - 1e-7, alpha + 1e-7)) or []
        if feats:
            arrays["slice_S_theory"], arrays["slice_C_theory"] = feats[0].S, feats[0].C
            meta["theory_label"] = feats[0].label
        meta["f1"] = f + alpha / 2
        meta["f2"] = (alpha / 2 - f) if conj else (f - alpha / 2)
        nfft = pow2(2 / max(sep, 1e-9), min(nchan, 128), 1024)      # channels narrower than their spacing
        z, mean, k = self._probe(x, n0, meta["f1"], meta["f2"], conj, nfft)
        arrays["probe_z"], arrays["probe_mean"] = z, mean
        meta["probe"] = dict(nfft=nfft, hop=nfft // 2, count=k)
        self.live["probe"] = None
        return meta, arrays

    def _probe(self, x, n0, f1, f2, conj, nfft):
        X1 = _demodulate(x, f1, nfft, nfft // 2, n0)
        X2 = _demodulate(x, f2, nfft, nfft // 2, n0)
        p = torch.sqrt((X1.abs() ** 2).mean() * (X2.abs() ** 2).mean()).clamp(min=1e-20)
        z = X1 * (X2 if conj else X2.conj()) / p
        mean = cumsum(z, 0) / torch.arange(1, len(z) + 1, device=z.device)
        stride = max(1, len(z) // 2048)
        return z[::stride], mean[::stride], len(z)

    # ------------------------------------------------------------------ live
    def live_tick(self):
        A, P, L = self.analysis, self.proc, self.live
        chunk = A["live_chunk"]
        t0 = time.perf_counter()
        x_new = P.render(chunk, self.cursor, self.device)
        n_new0 = self.cursor
        self.cursor += chunk
        Lh = LIVE_NCHAN // 4
        W = (A["live_frames"] - 1) * Lh + LIVE_NCHAN
        buf = x_new if L["buf"] is None else torch.cat([L["buf"].to(x_new.device), x_new])[-W:]
        L["buf"] = buf
        buf_n0 = self.cursor - len(buf)
        arrays, meta = {}, {}

        # waterfall rows for the new chunk
        rows = max(1, chunk // 1024)
        _, P_wf, _ = spectrogram(x_new, WF_NFFT, rows)
        arrays["wf_rows"] = _db(P_wf)
        ema = P_wf.mean(0)
        L["psd"] = ema if L["psd"] is None else 0.9 * L["psd"] + 0.1 * ema
        arrays["psd"] = _db(L["psd"])

        # sliding-window FAM (integration grows until the window is full)
        amax = A["alpha_max"]
        frames_avail = (len(buf) - LIVE_NCHAN) // Lh + 1
        Pf = 2 ** int(math.floor(math.log2(max(frames_avail, 16))))
        if frames_avail >= 16:
            seg = buf[-((Pf - 1) * Lh + LIVE_NCHAN):]
            seg_n0 = self.cursor - len(seg)
            for conj in (False, True):
                key = "c" if conj else "nc"
                img = fam_image(seg, LIVE_NCHAN, conj, ROWS, LIVE_NCHAN, (-amax, amax) if conj else (0.0, amax),
                                profile_bins=1024, n0=seg_n0)
                arrays[f"{key}_C"], arrays[f"{key}_S"] = img["C"], _db(img["S"])
                arrays[f"{key}_cdp"] = img["profile"]
                meta[f"{key}_threshold"] = fam_guide(img, A["pfa"])      # this frame's own H₀ level
            meta["resolution"] = dict(df=1 / LIVE_NCHAN, dalpha=1 / (Pf * Lh), dt=Pf * Lh, K=Pf / 4)

        # probe and cyclic autocorrelations, accumulated since the last reset
        if self.sel is not None:
            arrays.update(self._live_probe(x_new, n_new0))
        caf = self._live_caf(x_new, n_new0)
        if caf is not None:
            arrays["nc_caf"], meta["caf_count"] = caf
        L["ticks"] += 1
        meta.update(dict(version=self.version, cursor=self.cursor, chunk=chunk, compute_ms=_ms(t0),
                         ticks=L["ticks"]))
        return meta, arrays

    def _live_probe(self, x_new, n_new0):
        s = self.sel
        sep = abs(s["alpha"]) if not s["conj"] else abs(2 * s["f"])
        nfft = int(min(1024, max(min(self.analysis["nchan"], 128), 2 ** math.ceil(math.log2(max(2 / max(sep, 1e-9), 1))))))
        hop = nfft // 2
        f1 = s["f"] + s["alpha"] / 2
        f2 = (s["alpha"] / 2 - s["f"]) if s["conj"] else (s["f"] - s["alpha"] / 2)
        st = self.live["probe"]
        if st is None or st["key"] != (f1, f2, s["conj"]):
            st = self.live["probe"] = dict(key=(f1, f2, s["conj"]), tail=None, tail_n0=n_new0,
                                           sum=0j, p1=0.0, p2=0.0, k=0)
        seg = x_new if st["tail"] is None else torch.cat([st["tail"], x_new])
        seg_n0 = n_new0 if st["tail"] is None else st["tail_n0"]
        M = (len(seg) - nfft) // hop + 1
        if M < 1:
            st["tail"], st["tail_n0"] = seg, seg_n0
            return {}
        X1 = _demodulate(seg, f1, nfft, hop, seg_n0)
        X2 = _demodulate(seg, f2, nfft, hop, seg_n0)
        used = M * hop
        st["tail"], st["tail_n0"] = seg[used:], seg_n0 + used
        prod = X1 * (X2 if s["conj"] else X2.conj())
        st["p1"] += float((X1.abs() ** 2).sum())
        st["p2"] += float((X2.abs() ** 2).sum())
        st["sum"] += complex(prod.sum())
        st["k"] += M
        norm = math.sqrt(max(st["p1"] / st["k"], 1e-30) * max(st["p2"] / st["k"], 1e-30))
        mean = st["sum"] / st["k"] / norm
        return {"probe_z": prod / norm, "probe_mean": torch.tensor([mean.real, mean.imag]),
                "probe_count": torch.tensor([float(st["k"])])}

    def _live_caf(self, x_new, n_new0):
        alphas = self.cycles[False]
        if not alphas:
            return None
        taus = self.taus
        tmax = int(taus[-1])
        st = self.live["caf"]
        if st is None or st["alphas"] != alphas or st["tmax"] != tmax:
            st = self.live["caf"] = dict(alphas=alphas, tmax=tmax, hist=None, hist_n0=n_new0,
                                         sum=torch.zeros(len(alphas), len(taus), dtype=torch.complex64,
                                                         device=x_new.device), count=0)
        seg = x_new if st["hist"] is None else torch.cat([st["hist"], x_new])
        seg_n0 = n_new0 if st["hist"] is None else st["hist_n0"]
        # settled region: lag products need tmax samples either side
        lo, hi = tmax, len(seg) - tmax
        if hi <= lo:
            st["hist"], st["hist_n0"] = seg, seg_n0
            return None
        n = hi - lo
        E = _exp_matrix(alphas, n, seg_n0 + lo, seg.device)
        y = seg[lo:hi].conj()
        Z = torch.stack([seg[lo + int(t): hi + int(t)] * y for t in taus.tolist()], 1)
        sym = torch.exp(-1j * math.pi * torch.tensor(alphas, dtype=torch.float64)[:, None]
                        * taus.double()[None, :]).to(torch.complex64).to(seg.device)
        st["sum"] += (E @ Z) * sym
        st["count"] += n
        st["hist"], st["hist_n0"] = seg[hi - tmax:], seg_n0 + hi - tmax
        return st["sum"] / st["count"], st["count"]


def _first_atoms(P):
    seen, out = set(), []
    for a in P.atoms:
        if a.tag not in seen:
            seen.add(a.tag)
            out.append(a)
    return out
