// Live Agentic Signal Brief & Python reproducibility generator.
// Synthesizes a serene, single-row diagnostic bar with clickable detected features,
// contextual physics-grounded actions, and an expandable formatted scene note.
import { hz } from "./panels.js";
import { bindScrollFade, el, fmtA } from "./util.js";

export function toPythonSnippet(spec, analysis) {
  if (!spec || spec.recording) {
    return [
      "import cyclo_learn as cl",
      "# Load a recorded signal (.tim, .npy, .cf32):",
      'x = cl.read_tim("recording.tim")',
      `dets, alpha, prof, th = cl.search(x, ${Math.min(analysis?.nchan || 64, 64)}, pfa=${analysis?.pfa ?? 1e-3})`,
      "est = cl.blind.estimates(x)",
      "print(est)",
    ].join("\n");
  }
  const pySpec = JSON.stringify(spec, null, 2)
    .replaceAll(": true", ": True")
    .replaceAll(": false", ": False")
    .replaceAll(": null", ": None");
  const estName = analysis?.estimator === "fast-sc" ? "fast_sc" : "fam";
  return [
    "import cyclo_learn as cl",
    "from cyclo_learn import theory",
    "",
    `spec = ${pySpec}`,
    "proc = cl.build(spec)",
    `x = proc.render(${analysis?.n || 32768})`,
    `plane = cl.${estName}(x, ${analysis?.nchan || 64})`,
    `dets, *_ = cl.search(x, ${Math.min(analysis?.nchan || 64, 64)}, pfa=${analysis?.pfa ?? 1e-3})`,
    "print([(round(d.alpha, 5), round(d.strength, 3)) for d in dets[:6]])",
  ].join("\n");
}

function buildSuggestions(S, meta, blind) {
  const out = [];
  const spec = S.spec;
  const isRec = !!(spec && spec.recording);
  const src0 = !isRec ? spec?.sources?.[0] : null;
  const ch = (!isRec ? spec?.channel : []) || [];
  const hasCh = (t) => ch.some((c) => c.type === t && c.enabled !== false);
  const dN = meta?.nc_detections || [];
  const dC = meta?.c_detections || [];

  if (isRec) {
    if (dC.length && !S.view.conj) {
      const top = [...dC].sort((a, b) => b.strength - a.strength)[0];
      out.push({ label: `Inspect ${(top.label || fmtA(top.alpha)).replace(/^[^·]*·/, "")}`, run: (api) => api.select({ alpha: top.alpha, f: top.f ?? 0, conj: true }) });
    }
    if (blind?.f0 != null) {
      out.push({ label: "Blind fingerprint", run: (api) => api.setTab("hos") });
    }
    if ((S.analysis?.estimator || "fam") === "fam") {
      out.push({ label: "Try Fast-SC", run: (api) => api.setAnalysis({ estimator: "fast-sc" }) });
    }
    return out.slice(0, 2);
  }

  if (src0?.type === "linear" && src0.constellation === "bpsk" && !S.view.conj && dC.length) {
    const top = [...dC].sort((a, b) => b.strength - a.strength)[0];
    const shortLab = (top.label || fmtA(top.alpha)).replace(/^[^·]*·/, "");
    out.push({ label: `Inspect conj ${shortLab}`, run: (api) => api.select({ alpha: top.alpha, f: top.f ?? 0, conj: true }) });
  }
  if (src0?.type === "linear" && src0.constellation === "bpsk" && spec.sources.length === 1 && !hasCh("phase_noise") && !hasCh("wobble")) {
    out.push({ label: "Compare QPSK", run: (api) => api.mutateSpec((sp) => { sp.sources[0].constellation = "qpsk"; }) });
  }
  if (src0?.type === "linear" && src0.constellation === "qpsk" && !hasCh("iq")) {
    out.push({ label: "Add I/Q", run: (api) => api.addChannel("iq", { gain_db: 1.5, phase_deg: 8 }) });
  }
  if (src0?.type === "linear" && (src0.pulse || "rrc") === "rrc" && (src0.rolloff ?? 0.35) > 0.05) {
    out.push({ label: "Set β → 0", run: (api) => api.mutateSpec((sp) => { sp.sources[0].rolloff = 0.0; }) });
  }
  if (src0?.type === "ofdm" && (src0.cp ?? 0.25) > 0) {
    out.push({ label: "Zero CP", run: (api) => api.mutateSpec((sp) => { sp.sources[0].cp = 0.0; }) });
  }
  if (src0?.type === "impacts") {
    if ((S.analysis?.estimator || "fam") !== "fast-sc") {
      out.push({ label: "Try Fast-SC", run: (api) => api.setAnalysis({ estimator: "fast-sc" }) });
    }
    out.push({ label: "Synthesize", run: (api) => api.synthesizeMoments() });
  }
  if (hasCh("phase_noise")) {
    const pn = ch.find((c) => c.type === "phase_noise" && c.enabled !== false);
    if ((pn?.linewidth ?? 0.005) > 1e-4) {
      out.push({ label: "Drop β → 10⁻⁶", run: (api) => api.mutateSpec((sp) => { const op = sp.channel.find((c) => c.type === "phase_noise"); if (op) op.linewidth = 1e-6; }) });
    }
    if (!hasCh("multipath")) {
      out.push({ label: "Add echo", run: (api) => api.addChannel("multipath", { delay: 12, level_db: -4 }) });
    }
  }
  if (hasCh("wobble") && !S.playing) {
    out.push({ label: "Play live", run: (api) => api.togglePlay() });
  }
  if (blind?.candidates?.length) {
    out.push({ label: `Inspect ${blind.candidates.length} candidate${blind.candidates.length > 1 ? "s" : ""}`, run: (api) => api.setTab("hos") });
  }
  if (meta?.exact && S.view.mode === "3d") {
    out.push({ label: "50/50 split", run: (api) => api.showSplit(0.5) });
  }
  if (dN.length === 0 && dC.length === 0 && src0?.type === "noise_band") {
    out.push({ label: "Load BPSK", run: (api) => api.loadPresetById("bpsk") });
  }
  return out.slice(0, 2);
}

function formatInline(s) {
  let out = String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replace(/\*([^*]+)\*/g, "<em>$1</em>");
  // Render concise TeX-style superscripts/subscripts and keep compact math tokens unbroken across line wraps
  out = out.replace(/([A-Za-z0-9)\]])\^\{([^}]+)\}/g, '<span class="nowrap">$1<sup>$2</sup></span>');
  out = out.replace(/([A-Za-zα-ωΑ-Ω])_\{([^}]+)\}/g, "$1<sub>$2</sub>");
  out = out.replace(/(?<![A-Za-z0-9_])([RTatεf])_([a-z0-9]{1,2})\b/g, "$1<sub>$2</sub>");
  out = out.replace(/E\[[^\]]+\](?:\s*=\s*0)?/g, '<span class="nowrap">$&</span>');
  out = out.replace(/t<sub>k<\/sub>\s*=\s*kT\s*\+\s*ε<sub>k<\/sub>/g, '<span class="nowrap">$&</span>');
  return out;
}

export class AgentBrief {
  constructor(root, api) {
    this.root = root;
    this.api = api;
    this.collapsed = true;
  }

  toggleNote(S) {
    this.collapsed = !this.collapsed;
    this.render(S, { busy: S.busy });
  }

  render(S, { busy = false } = {}) {
    const meta = S.snap?.meta;
    const blind = S.blind;
    const dN = meta?.nc_detections || [];
    const dC = meta?.c_detections || [];
    const totalDets = dN.length + dC.length;

    let statusText = "Computing…";
    let statusClass = "busy";
    if (S.bootError && !meta) {
      statusText = "Backend error";
      statusClass = "warn";
    } else if (S.connState === "reconnecting") {
      statusText = "Reconnecting…";
      statusClass = "warn";
    } else if (S.connState === "idle") {
      statusText = "Paused";
      statusClass = "null";
    } else if (!meta && S.connState === "connecting") {
      statusText = "Connecting…";
      statusClass = "busy";
    } else if (busy || !meta) {
      statusText = S.progress > 0.05 && S.progress < 1 ? `Computing · ${Math.round(S.progress * 100)}%` : "Computing…";
      statusClass = "busy";
    } else if (S.playing) {
      statusText = "Live";
      statusClass = "live";
    } else if (meta?.recording) {
      statusText = "Blind capture";
      statusClass = "blind";
    } else if (meta && !meta.exact) {
      statusText = meta.theory_note ? "Theory budget" : "Estimates only";
      statusClass = "warn";
    } else if (meta && totalDets === 0) {
      statusText = "Stationary null";
      statusClass = "null";
    } else if (meta?.exact) {
      statusText = "Exact theory";
      statusClass = "ok";
    }

    // Compact, non-redundant telemetry summary (omits scene title already shown in topbar)
    const parts = [];
    if (!meta) {
      const n = S.analysis?.n;
      const nStr = n >= 1024 ? `${n / 1024}k` : `${n || ""}`;
      const nchan = S.analysis?.nchan;
      if (nStr) parts.push(`${nStr} samples`);
      if (nchan) parts.push(`Δf = 1/${nchan}`);
    }
    if (meta?.recording && S.fs) parts.push(`fs ${hz(S.fs)}`);
    if (meta) {
      if (totalDets === 0) parts.push("0 features");
      else {
        const seg = [];
        if (dN.length) seg.push(`${dN.length} NC`);
        if (dC.length) seg.push(`${dC.length} conj`);
        parts.push(seg.join(" · "));
      }
    }
    if (blind?.rate != null) {
      const rStr = S.fs ? hz(blind.rate * S.fs) : blind.rate.toFixed(4);
      parts.push(`1/T ${rStr}`);
    }
    if (blind?.f0 != null) {
      const fStr = S.fs ? hz(blind.f0 * S.fs) : (Math.abs(blind.f0) < 5e-5 ? "0" : fmtA(blind.f0));
      parts.push(`f₀ ${fStr}`);
    }
    if (blind?.candidates?.length) {
      parts.push(`+${blind.candidates.length} cand`);
    }

    // Top 8 unique clickable detected features (horizontally scrollable with edge-fade cues)
    const allDets = [
      ...dN.map((d) => ({ ...d, conj: false })),
      ...dC.map((d) => ({ ...d, conj: true })),
    ].sort((a, b) => b.strength - a.strength);
    const seen = new Set();
    const topDets = [];
    for (const d of allDets) {
      const k = `${d.conj ? "c" : "n"}_${Math.round(d.alpha * 1e5)}`;
      if (seen.has(k)) continue;
      seen.add(k);
      topDets.push(d);
      if (topDets.length >= 8) break;
    }

    const multi = new Set((meta?.components || []).map((c) => c.tag)).size > 1 || (blind?.signals?.length || 0) > 1;
    const detStrip = el("div", { class: "brief-dets" });
    for (const d of topDets) {
      const isSel = S.sel && S.sel.conj === d.conj && Math.abs(S.sel.alpha - d.alpha) < 1e-3;
      const shortLab = d.label ? (multi ? d.label : d.label.replace(/^[^·]*·/, "")) : fmtA(d.alpha);
      detStrip.append(el("button", {
        type: "button",
        class: `det-pill ${d.conj ? "cj" : "nc"}${isSel ? " on" : ""}`,
        title: `${d.label ? `${d.label} · ` : ""}${d.conj ? "Conjugate" : "Non-conjugate"} α = ${fmtA(d.alpha)} · |C| ≈ ${d.strength.toFixed(2)} (click to focus)`,
        onclick: () => this.api.select({ alpha: d.alpha, f: d.f ?? this.api.peakF(d.alpha, d.conj), conj: d.conj }),
      }, el("i"), shortLab));
    }

    const suggestions = buildSuggestions(S, meta, blind);
    const actStrip = el("div", { class: "brief-acts" });
    for (const sug of suggestions) {
      actStrip.append(el("button", {
        type: "button",
        class: "sug-pill",
        onclick: () => sug.run(this.api),
      }, sug.label));
    }

    const storyDetail = S.preset && !S.custom ? S.preset.story : (meta?.theory_note ? `Exact theory skipped: ${meta.theory_note}` : "");
    const toggleBtn = storyDetail ? el("button", {
      type: "button",
      class: `brief-more${this.collapsed ? "" : " on"}`,
      title: this.collapsed ? "Show scene note (N)" : "Hide scene note (N)",
      "aria-expanded": this.collapsed ? "false" : "true",
      onclick: () => this.toggleNote(S),
    }, this.collapsed ? "Note ▾" : "Note ▴") : null;

    const row = el("div", { class: "brief-row" },
      el("span", { class: `status-pill ${statusClass}` }, el("i"), el("span", { class: "status-lbl" }, statusText)),
      parts.length ? el("span", { class: "brief-summary", title: parts.join(" · ") }, parts.join(" · ")) : null,
      topDets.length ? el("span", { class: "brief-sep", "aria-hidden": "true" }) : null,
      topDets.length ? detStrip : null,
      el("div", { class: "brief-right" }, actStrip, toggleBtn),
    );

    const children = [row];
    if (storyDetail && !this.collapsed) {
      const lead = S.preset && !S.custom && S.preset.tagline ? `<strong>${formatInline(S.preset.tagline)}.</strong> ` : "";
      children.push(el("div", { class: "brief-story", html: lead + formatInline(storyDetail) }));
    }
    this._detFade?.disconnect();
    this.root.classList.toggle("is-busy", Boolean(busy || !meta));
    this.root.replaceChildren(...children);
    if (topDets.length) this._detFade = bindScrollFade(detStrip, { wheelX: true });
  }
}
