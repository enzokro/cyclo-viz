// Full-page Data, Signal Packaging & Provenance Hub: explains CycloViz's deterministic data model,
// packages active & benchmark scenes into verifiable SigMF v1.2 / .tim / .npy / .cf32 downloads,
// provides editable declarative scene JSON + Python repro scripts, and cites full provenance.
import { toPythonSnippet } from "./agent.js";
import { el } from "./util.js";

const EXPORT_NS = [
  [16384, "16k"],
  [65536, "64k"],
  [131072, "128k"],
  [262144, "256k"],
  [524288, "512k"],
];

const DATA_PILLARS = [
  [
    "Infinite deterministic time series",
    "Every synthetic signal is a pure function of (seed, source key, absolute sample index n) via counter-based PRNG (cyclo.rng). Rendering [0, N) or [10⁹, 10⁹ + N) reproduces identically across CPU, MPS, and CUDA — implementing Gardner's fraction-of-time model literally.",
  ],
  [
    "Normalized discrete-time baseband",
    "All signals are complex64 (cf32_le) at normalized sample rate fs = 1 cycle/sample: spectral frequency f ∈ [−0.5, 0.5) and cycle frequency α ∈ [0, 0.5] (non-conjugate) or [−0.5, 0.5] (conjugate). Discrete-time aliasing is computed exactly, never approximated by continuous-time formulas.",
  ],
  [
    "Paired closed-form exact theory",
    "Every recipe constructs both the sample generator (Process.render) and its exact analytical atoms (theory.plane, theory.features, theory.cyclic_cumulant). Every downloaded signal carries a canonical spec SHA-256 and data SHA-512 so results can be independently audited.",
  ],
];

const FORMAT_DOCS = [
  [".sigmf.zip", "SigMF v1.2 bundle", "Self-contained archive: <stem>.sigmf-data (cf32_le), <stem>.sigmf-meta (SHA-512, core:license, cyclo:provenance & cyclo:spec), scene.json, SHA-512-verifying reproduce.py, and CITATION.txt."],
  [".tim", "CSP Blog binary", "int32 kind (1 real, 2 complex) · int32 count N · N float32 (real) or interleaved I/Q float32 pairs, little-endian (C. M. Spooner's gallery format)."],
  [".npy", "NumPy 1-D array", "Standard 1-D complex64 NumPy binary array; safe allow_pickle=False format."],
  [".cf32 / .cfile", "Raw GNU Radio I/Q", "Headerless interleaved little-endian float32 (Re, Im) pairs — compatible with GNU Radio, Inspectrum, and standard SDR tooling."],
  [".json", "Declarative scene", "Pure JSON {spec, analysis} encoding sources, channel operators, noise floor, and deterministic seed for zero-ambiguity reproduction."],
];

const PROVENANCE_REFS = [
  ["SigMF Specification v1.2.0", "GNU Radio / Signal Metadata Format (MIT)", "https://sigmf.org/", "Defines the .sigmf-data / .sigmf-meta container, cf32_le datatype, and core:sha512 integrity fields used by CycloViz exports."],
  ["C. M. Spooner — CSP Blog", "Verification Guide (c8686df7…) & Signal Gallery (4cea806a…)", "https://cyclostationary.blog/2016/01/28/a-gallery-of-spectral-correlation/", "Origin of the .tim binary convention and the 36 textbook / 7 captured reference signals used in offline validation."],
  ["J. Antoni — Fast_SC & CPS_W", "File Exchange 60561 (19a8f2d6…) & 48909 (fdc17e77…), BSD", "https://www.mathworks.com/matlabcentral/fileexchange/60561-fast_sc-x-nw-alpha_max-fs-opt", "Fast Spectral Correlation (Antoni, Xin & Hamzaoui, MSSP 2017) and Welch cyclic periodogram variance-reduction reference."],
  ["M. Buzzoni — CMSfun", "File Exchange 71457 (48a0ed27…), BSD", "https://www.mathworks.com/matlabcentral/fileexchange/71457-cyclic-modulation-spectrum", "Cyclic modulation spectrum & rotating-machinery bearing-fault benchmark scene."],
  ["E. L. Da Costa (1996)", "NPS MS Thesis (Internet Archive, ea301d1d…)", "https://archive.org/details/detectionndident109458241", "Public-release source of AUTOSSCA and AUTOFAM used to trace decimation-image artifacts."],
  ["Open-source reference field", "Markowski libcsp (7bc924c) · Leong phwl (3c8c17a) · PySDR (63dbadb) · Casagrande Hirono (0775d79)", "https://github.com/ab3ap/libcsp/tree/7bc924c30bb5cd12272ed34fb45cc05babb15857", "Pinned open implementations audited side-by-side against exact sampled theory in the Errata ledger."],
];

function fmtBytes(b) {
  if (b == null) return "—";
  if (b >= 1 << 20) return `${(b / (1 << 20)).toFixed(1)} MB`;
  if (b >= 1024) return `${(b / 1024).toFixed(0)} KB`;
  return `${b} B`;
}

function fmtSamples(n) {
  if (!n) return "—";
  if (n >= 1 << 20) return `${(n / (1 << 20)).toFixed(2)}M`;
  if (n >= 1024 && Number.isInteger(Math.log2(n))) return `${n / 1024}k`;
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`;
}

function canonicalJson(v) {
  if (v === null || typeof v !== "object") return JSON.stringify(v);
  if (Array.isArray(v)) return `[${v.map(canonicalJson).join(",")}]`;
  return `{${Object.keys(v).sort().map((k) => `${JSON.stringify(k)}:${canonicalJson(v[k])}`).join(",")}}`;
}

async function shortSha256(str) {
  if (!window.crypto?.subtle) return "—";
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(str));
  return [...new Uint8Array(buf)].slice(0, 4).map((b) => b.toString(16).padStart(2, "0")).join("");
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export class DataPage {
  constructor(root, api) {
    this.root = root;
    this.api = api;
    this.exportN = 65536;
    this.codeTab = "json";
    this.busyExport = false;
    this._specHash = "—";
    this._built = false;
    this._tocLinks = [];
    this._build();
  }

  refresh() { this.syncActive(); }

  syncActive() {
    if (!this._built) return;
    this.renderDynamic();
  }

  async _exportSignal({ spec, analysis, n, fmt, name }) {
    if (this.busyExport) return;
    this.busyExport = true;
    this.api.toast(`Packaging ${name} (${fmt === "bundle" ? "SigMF v1.2 .zip" : `.${fmt}`})…`);
    try {
      const r = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ spec, analysis, n, fmt, name }),
      });
      if (!r.ok) {
        const err = await r.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${r.status}`);
      }
      const disp = r.headers.get("Content-Disposition") || "";
      const match = /filename="([^"]+)"/.exec(disp);
      const fname = match ? match[1] : `${name}.${fmt === "bundle" ? "zip" : fmt}`;
      triggerDownload(await r.blob(), fname);
      this.api.toast(`Downloaded ${fname}`);
    } catch (e) {
      this.api.toast(`Export failed: ${e.message || e}`, true);
    } finally {
      this.busyExport = false;
    }
  }

  _applyJsonText(text) {
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (e) {
      this.api.toast(`JSON syntax error: ${e.message}`, true);
      return;
    }
    const spec = parsed?.spec && typeof parsed.spec === "object" ? parsed.spec : parsed;
    if (!spec || typeof spec !== "object" || !Array.isArray(spec.sources)) {
      this.api.toast('Expected a declarative scene object with a "sources" array', true);
      return;
    }
    const analysis = parsed?.analysis && typeof parsed.analysis === "object" ? parsed.analysis : null;
    this.api.importSceneJson(spec, analysis);
    this.api.toast("Applied declarative scene JSON to Instrument");
  }

  _build() {
    const chapters = [
      ["01", "d-model", "Data model"],
      ["02", "d-package", "SigMF & exports"],
      ["03", "d-spec", "Spec & Python"],
      ["04", "d-presets", "Benchmarks (16)"],
      ["05", "d-provenance", "Formats & provenance"],
    ];

    const tocNav = el("nav", { class: "doc-toc-list", "aria-label": "Data sections" });
    this._tocLinks = chapters.map(([num, id, label]) => {
      const b = el("button", {
        type: "button", class: "toc-link", "data-target": id,
        onclick: () => document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" }),
      }, el("span", { class: "toc-num" }, num), el("span", {}, label));
      tocNav.append(b);
      return b;
    });

    this._kpiWrap = el("div", { class: "errata-kpis" });
    this._activeCard = el("div", { class: "data-active-body" });
    this._specArea = el("div", { class: "data-spec-body" });
    this._presetsWrap = el("div", { class: "data-presets-wrap" });

    // 01 Data model cards
    const pillarGrid = el("div", { class: "data-pillars" }, ...DATA_PILLARS.map(([title, body], idx) =>
      el("div", { class: "pillar-card" },
        el("div", { class: "pillar-num" }, `0${idx + 1}`),
        el("h3", {}, title),
        el("p", {}, body),
      ),
    ));

    const secModel = el("article", { class: "errata-sec", id: "d-model" },
      el("div", { class: "errata-sec-head" },
        el("h2", {}, "01 · How CycloViz generates & represents data"),
        el("span", { class: "sec-pill ok" }, "Stateless · Zero uploads"),
      ),
      el("p", { class: "errata-lead" }, "CycloViz synthesises every signal on demand from a compact declarative recipe — no server-side user uploads, no hidden state, and exact bitwise reproducibility from seed and sample index."),
      pillarGrid,
    );

    const secPackage = el("article", { class: "errata-sec", id: "d-package" },
      el("div", { class: "errata-sec-head" },
        el("h2", {}, "02 · Active signal package (SigMF & binary downloads)"),
        el("span", { class: "sec-pill" }, "SHA-512 verified"),
      ),
      el("p", { class: "errata-lead" }, "Export the current Instrument signal from absolute sample index n₀ = 0 as a self-contained SigMF v1.2 bundle (including SHA-512 data checksum, spec SHA-256, CITATION.txt, and a standalone reproduce.py verifier) or as a raw binary array."),
      this._activeCard,
    );

    const secSpec = el("article", { class: "errata-sec", id: "d-spec" },
      el("div", { class: "errata-sec-head" },
        el("h2", {}, "03 · Declarative scene spec & reproducible Python"),
        el("span", { class: "sec-pill ours" }, "Client-side JSON"),
      ),
      el("p", { class: "errata-lead" }, "Every CycloViz scene is fully specified by pure JSON. Edit and apply directly to the Instrument, save scene.json, or copy the matching Python script to run offline with cyclo."),
      this._specArea,
    );

    const secPresets = el("article", { class: "errata-sec", id: "d-presets" },
      el("div", { class: "errata-sec-head" },
        el("h2", {}, "04 · Curated benchmark signals"),
        el("span", { class: "sec-pill" }, `${this.api.presets().length} reference scenes`),
      ),
      el("p", { class: "errata-lead" }, "All built-in signal scenes with exact closed-form theory — inspect any scene live in the Instrument or download a deterministic 64k SigMF v1.2 bundle or .tim binary."),
      this._presetsWrap,
    );

    // 05 Formats & Provenance
    const fmtTable = el("table", { class: "errata-table" },
      el("thead", {}, el("tr", {}, el("th", {}, "Format"), el("th", {}, "Standard"), el("th", {}, "Layout & guarantees"))),
      el("tbody", {}, ...FORMAT_DOCS.map(([ext, std, desc]) =>
        el("tr", {},
          el("td", { class: "col-id" }, el("span", { class: "id-badge" }, ext)),
          el("td", {}, el("strong", {}, std)),
          el("td", {}, desc),
        ),
      )),
    );

    const provList = el("ul", { class: "prov-list" }, ...PROVENANCE_REFS.map(([name, meta, url, desc]) =>
      el("li", {},
        el("div", { class: "prov-head" },
          el("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, name),
          el("span", { class: "prov-meta" }, meta),
        ),
        el("p", {}, desc),
      ),
    ));

    const secProv = el("article", { class: "errata-sec", id: "d-provenance" },
      el("div", { class: "errata-sec-head" },
        el("h2", {}, "05 · Export formats, provenance & attribution"),
        el("span", { class: "sec-pill ok" }, "SHA-256 pinned"),
      ),
      el("div", { class: "table-scroll" }, fmtTable),
      el("div", { class: "errata-credit prov-box" },
        el("div", { class: "credit-title" }, "External reference data & attribution"),
        provList,
      ),
      el("div", { class: "errata-callout" },
        el("strong", {}, "Redistribution & verification policy: "),
        "External validation corpora (Spooner's gallery, Antoni's and Buzzoni's File Exchange archives, Da Costa's thesis) are never hosted or redistributed by CycloViz. Offline validation (`pytest validation`) downloads them directly from their original publishers into a local cache and verifies every file by SHA-256 (`validation/fetch.py`). For local offline analysis of your own `.tim`, `.npy`, or `.cf32` files, use `cyclo.read_tim()` / `cyclo.io.parse_signal()` in Python.",
      ),
    );

    const mainCol = el("div", { class: "doc-main errata-main" },
      el("header", { class: "doc-hero" },
        el("div", { class: "doc-kicker" }, "DATA MODEL · SIGMF PACKAGING & PROVENANCE"),
        el("h1", {}, "Data, Formats & Provenance"),
        el("p", { class: "doc-lead" }, "Every signal in CycloViz is deterministically synthesised from a declarative recipe and paired with exact discrete-time theory. Package any scene into a checksummed SigMF v1.2 archive, reproduce it in Python, and trace every external reference to its pinned source."),
        el("div", { class: "doc-hero-acts" },
          el("button", { type: "button", class: "primer-try primary", onclick: () => document.getElementById("d-package")?.scrollIntoView({ behavior: "smooth" }) }, "Package active signal", el("span", {}, "↓")),
          el("button", { type: "button", class: "primer-try subtle", onclick: () => this.api.openErrata() }, "View Errata & Audit Ledger", el("span", {}, "→")),
          el("button", { type: "button", class: "primer-try subtle", onclick: () => this.api.setPage("instrument") }, "Return to Instrument", el("span", {}, "→")),
        ),
        this._kpiWrap,
      ),
      secModel,
      secPackage,
      secSpec,
      secPresets,
      secProv,
    );

    const rail = el("aside", { class: "doc-toc" },
      el("div", { class: "doc-toc-title" }, "Data & Provenance"),
      tocNav,
    );

    this.root.replaceChildren(el("div", { class: "doc-shell" }, rail, mainCol));
    this._built = true;
    this._renderPresets();

    const nodes = [secModel, secPackage, secSpec, secPresets, secProv];
    const setActive = (id) => { for (const l of this._tocLinks) l.classList.toggle("on", l.dataset.target === id); };
    setActive(chapters[0][1]);
    const io = new IntersectionObserver((entries) => {
      const vis = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
      if (vis[0]) setActive(vis[0].target.id);
    }, { root: this.root, rootMargin: "-12% 0px -70% 0px", threshold: 0 });
    for (const n of nodes) io.observe(n);
  }

  _renderPresets() {
    const presets = this.api.presets();
    const tbody = el("tbody");
    for (const p of presets) {
      tbody.append(el("tr", {},
        el("td", {}, el("strong", {}, p.title)),
        el("td", { class: "col-id" }, el("span", { class: "id-badge" }, p.category || "Scene")),
        el("td", {}, p.tagline || ""),
        el("td", { class: "data-row-acts" },
          el("button", { type: "button", class: "mini-pill primary", onclick: () => this.api.loadPreset(p, true) }, "Inspect →"),
          el("button", { type: "button", class: "mini-pill", title: `Download 64k SigMF v1.2 bundle for ${p.title}`,
            onclick: () => this._exportSignal({ spec: p.spec, analysis: p.view || {}, n: 65536, fmt: "bundle", name: p.id }) }, "↓ SigMF"),
          el("button", { type: "button", class: "mini-pill", title: `Download 64k .tim for ${p.title}`,
            onclick: () => this._exportSignal({ spec: p.spec, analysis: p.view || {}, n: 65536, fmt: "tim", name: p.id }) }, "↓ .tim"),
        ),
      ));
    }
    const tbl = el("table", { class: "errata-table" },
      el("thead", {}, el("tr", {}, el("th", {}, "Scene"), el("th", {}, "Category"), el("th", {}, "Signal model & purpose"), el("th", { class: "col-st" }, "Actions"))),
      tbody,
    );
    this._presetsWrap.replaceChildren(el("div", { class: "table-scroll" }, tbl));
  }

  renderDynamic() {
    const S = this.api.state();
    const sceneName = S.preset ? S.preset.title : "Custom scene";
    const stem = (S.preset?.id || "custom_scene").replace(/[^a-z0-9_-]+/gi, "_");
    const seed = S.spec?.seed ?? 0;

    if (S.spec) {
      shortSha256(canonicalJson(S.spec)).then((h) => {
        if (h !== this._specHash) {
          this._specHash = h;
          const elHash = this.root.querySelector("#data-spec-hash");
          if (elHash) elHash.textContent = h;
        }
      });
    }

    const nDisp = fmtSamples(S.analysis?.n || 65536);
    const pwr = S.snap?.meta?.power_db != null ? `${S.snap.meta.power_db.toFixed(1)} dB` : "—";
    this._kpiWrap.replaceChildren(
      el("div", { class: "kpi-card nc" }, el("b", {}, sceneName.length > 14 ? `${sceneName.slice(0, 13)}…` : sceneName), el("span", {}, "Active signal"), el("small", {}, S.custom ? "Modified recipe" : "Exact theory active")),
      el("div", { class: "kpi-card" }, el("b", {}, nDisp), el("span", {}, "Analysis block N"), el("small", {}, `Power ${pwr} · complex64`)),
      el("div", { class: "kpi-card fix" }, el("b", { id: "data-spec-hash" }, this._specHash), el("span", {}, "Spec SHA-256"), el("small", {}, `Seed ${seed} · n₀ = 0`)),
      el("div", { class: "kpi-card open" }, el("b", {}, "SigMF 1.2"), el("span", {}, "Export standard"), el("small", {}, "cf32_le · SHA-512 · MIT")),
    );

    const nSeg = el("div", { class: "seg" }, ...EXPORT_NS.map(([val, lbl]) =>
      el("button", { type: "button", class: this.exportN === val ? "on" : "", onclick: () => { this.exportN = val; this.renderDynamic(); } }, lbl),
    ));
    const estSize = fmtBytes(this.exportN * 8);
    const exportRow = el("div", { class: "data-export-bar" },
      el("div", { class: "data-n-pick" },
        el("span", { class: "data-lbl" }, "Export length"),
        nSeg,
        el("span", { class: "data-size-hint" }, `${this.exportN.toLocaleString()} samples · ${estSize} raw cf32`),
      ),
      el("div", { class: "data-fmt-btns" },
        el("button", { type: "button", class: "primer-try primary",
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "bundle", name: stem }) }, "↓ SigMF v1.2 Bundle (.zip)"),
        el("button", { type: "button", class: "primer-try",
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "tim", name: stem }) }, "↓ .tim"),
        el("button", { type: "button", class: "primer-try subtle",
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "npy", name: stem }) }, "↓ .npy"),
        el("button", { type: "button", class: "primer-try subtle",
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "cf32", name: stem }) }, "↓ .cf32"),
      ),
      el("div", { class: "bundle-manifest" },
        el("span", { class: "data-lbl" }, "Bundle contents:"),
        el("code", {}, `${stem}.sigmf-data`),
        el("code", {}, `${stem}.sigmf-meta`),
        el("code", {}, "scene.json"),
        el("code", {}, "reproduce.py"),
        el("code", {}, "CITATION.txt"),
      ),
    );
    this._activeCard.replaceChildren(exportRow);

    const codeTabs = el("div", { class: "seg" },
      el("button", { type: "button", class: this.codeTab === "json" ? "on" : "", onclick: () => { this.codeTab = "json"; this.renderDynamic(); } }, "Scene JSON"),
      el("button", { type: "button", class: this.codeTab === "python" ? "on" : "", onclick: () => { this.codeTab = "python"; this.renderDynamic(); } }, "Python snippet"),
    );

    if (this.codeTab === "json") {
      const jsonText = JSON.stringify({ spec: S.spec, analysis: S.analysis }, null, 2);
      const ta = el("textarea", { class: "data-editor", spellcheck: "false", "aria-label": "Declarative scene JSON" });
      ta.value = jsonText;
      this._specArea.replaceChildren(
        el("div", { class: "data-code-bar" },
          codeTabs,
          el("div", { class: "data-code-acts" },
            el("button", { type: "button", class: "primer-try", onclick: () => this._applyJsonText(ta.value) }, "Apply to Instrument →"),
            el("button", { type: "button", class: "primer-try subtle", onclick: () => this.api.copyJson() }, "Copy JSON"),
            el("button", { type: "button", class: "primer-try subtle", onclick: () => triggerDownload(new Blob([ta.value + "\n"], { type: "application/json" }), `${stem}_scene.json`) }, "↓ scene.json"),
          ),
        ),
        ta,
      );
    } else {
      const py = toPythonSnippet(S.spec, S.analysis);
      this._specArea.replaceChildren(
        el("div", { class: "data-code-bar" },
          codeTabs,
          el("div", { class: "data-code-acts" },
            el("button", { type: "button", class: "primer-try", onclick: () => this.api.copyPython() }, "Copy Python"),
            el("button", { type: "button", class: "primer-try subtle", onclick: () => triggerDownload(new Blob([py + "\n"], { type: "text/x-python" }), `${stem}_reproduce.py`) }, "↓ reproduce.py"),
          ),
        ),
        el("pre", { class: "data-code" }, el("code", {}, py)),
      );
    }
  }
}
