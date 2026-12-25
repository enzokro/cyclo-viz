// Data & Provenance page: CycloViz's signal model, SigMF v1.2 / binary export, declarative
// scene JSON / Python, curated benchmarks, and reference attribution.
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
    "Counter-based time series",
    "Every symbol, jitter, and noise draw is a pure function of (seed, key, n). A block at n₀ = 0 or n₀ = 10⁹ reproduces identically across CPU, MPS, and CUDA.",
  ],
  [
    "Discrete-time baseband",
    "Signals are complex64 at normalized fs = 1 cycle/sample: f ∈ [−½, ½), α ∈ [−1, 1). Exact theory sums discrete-time aliases explicitly rather than quoting continuous-time formulas.",
  ],
  [
    "Paired analytical truth",
    "Each recipe defines both a sample stream and its exact moments, spectra, and cumulants, so every estimator can be checked directly against theory.",
  ],
];

const FORMAT_DOCS = [
  [".sigmf.zip", "SigMF v1.2", "Archive containing .sigmf-data (cf32_le), .sigmf-meta (SHA-512, license, provenance, spec), scene.json, reproduce.py, and CITATION.txt."],
  [".tim", "CSP Blog", "int32 kind (1 real, 2 complex) · int32 count N · N float32 or interleaved I/Q pairs, little-endian."],
  [".npy", "NumPy", "1-D complex64 array written with allow_pickle=False."],
  [".cf32", "Raw I/Q", "Headerless little-endian interleaved float32 (Re, Im) pairs for GNU Radio and SDR tools."],
  [".json", "Scene spec", "Declarative {spec, analysis} describing sources, channel operators, noise, and seed."],
];

const PROVENANCE_REFS = [
  ["SigMF Specification v1.2.0", "GNU Radio / MIT", "https://sigmf.org/", "Metadata container, cf32_le datatype, and core:sha512 integrity fields."],
  ["C. M. Spooner — CSP Blog", "Verification Guide (c8686df7…) · Gallery (4cea806a…)", "https://cyclostationary.blog/2016/01/28/a-gallery-of-spectral-correlation/", "Origin of the .tim format and the 36 textbook / 7 captured signals used in offline validation."],
  ["J. Antoni — Fast_SC & CPS_W", "FE 60561 (19a8f2d6…) · FE 48909 (fdc17e77…), BSD", "https://www.mathworks.com/matlabcentral/fileexchange/60561-fast_sc-x-nw-alpha_max-fs-opt", "Fast Spectral Correlation (MSSP 2017) and Welch cyclic periodogram reference."],
  ["M. Buzzoni — CMSfun", "FE 71457 (48a0ed27…), BSD", "https://www.mathworks.com/matlabcentral/fileexchange/71457-cyclic-modulation-spectrum", "Cyclic modulation spectrum and bearing-fault benchmark."],
  ["E. L. Da Costa (1996)", "NPS MS Thesis (ea301d1d…)", "https://archive.org/details/detectionndident109458241", "Source of AUTOSSCA and AUTOFAM."],
  ["Open implementations", "Markowski libcsp (7bc924c) · Leong (3c8c17a) · PySDR (63dbadb) · Casagrande Hirono (0775d79)", "https://github.com/ab3ap/libcsp/tree/7bc924c30bb5cd12272ed34fb45cc05babb15857", "Pinned references compared against exact theory in the Errata ledger."],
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
    this.api.toast(`Exporting ${name} (${fmt === "bundle" ? "SigMF .zip" : `.${fmt}`})…`);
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
      this.api.toast('Expected a scene object with a "sources" array', true);
      return;
    }
    const analysis = parsed?.analysis && typeof parsed.analysis === "object" ? parsed.analysis : null;
    this.api.importSceneJson(spec, analysis);
    this.api.toast("Applied scene JSON");
  }

  _build() {
    const chapters = [
      ["01", "d-model", "Signal model"],
      ["02", "d-package", "Export"],
      ["03", "d-spec", "Spec & Python"],
      ["04", "d-presets", "Benchmarks"],
      ["05", "d-provenance", "Formats & citations"],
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

    const pillarGrid = el("div", { class: "data-pillars" }, ...DATA_PILLARS.map(([title, body], idx) =>
      el("div", { class: "pillar-card" },
        el("div", { class: "pillar-num" }, `0${idx + 1}`),
        el("h3", {}, title),
        el("p", {}, body),
      ),
    ));

    const secModel = el("article", { class: "errata-sec", id: "d-model" },
      el("div", { class: "errata-sec-head" }, el("h2", {}, "01 · Signal model")),
      pillarGrid,
    );

    const secPackage = el("article", { class: "errata-sec", id: "d-package" },
      el("div", { class: "errata-sec-head" }, el("h2", {}, "02 · Export active signal")),
      el("p", { class: "errata-lead" }, "Rendered from n₀ = 0 as complex64. SigMF bundles include the binary data, metadata with SHA-512, scene JSON, a verification script, and citation text."),
      this._activeCard,
    );

    const secSpec = el("article", { class: "errata-sec", id: "d-spec" },
      el("div", { class: "errata-sec-head" }, el("h2", {}, "03 · Scene specification")),
      el("p", { class: "errata-lead" }, "Edit the JSON directly and apply it to the instrument, or copy the equivalent Python."),
      this._specArea,
    );

    const secPresets = el("article", { class: "errata-sec", id: "d-presets" },
      el("div", { class: "errata-sec-head" },
        el("h2", {}, "04 · Benchmark scenes"),
        el("span", { class: "sec-pill" }, `${this.api.presets().length} scenes`),
      ),
      this._presetsWrap,
    );

    const fmtTable = el("table", { class: "errata-table" },
      el("thead", {}, el("tr", {}, el("th", {}, "Format"), el("th", {}, "Standard"), el("th", {}, "Layout"))),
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
      el("div", { class: "errata-sec-head" }, el("h2", {}, "05 · Formats and provenance")),
      el("div", { class: "table-scroll" }, fmtTable),
      el("div", { class: "errata-credit prov-box" },
        el("div", { class: "credit-title" }, "References & external data"),
        provList,
      ),
      el("div", { class: "errata-callout" },
        "External validation corpora are never hosted or redistributed here; ",
        el("code", {}, "pytest validation"),
        " fetches them from their publishers and checks each file's SHA-256 (",
        el("code", {}, "validation/fetch.py"),
        "). To analyse local ",
        el("code", {}, ".tim"), ", ", el("code", {}, ".npy"), ", or ", el("code", {}, ".cf32"),
        " files offline, use ", el("code", {}, "cyclo.read_tim()"), " or ", el("code", {}, "cyclo.io.parse_signal()"), ".",
      ),
    );

    const mainCol = el("div", { class: "doc-main errata-main" },
      el("header", { class: "doc-hero" },
        el("h1", {}, "Data and provenance"),
        el("p", { class: "doc-lead" }, "Every signal in CycloViz is synthesised on demand from a declarative recipe and paired with its exact discrete-time theory. Nothing is uploaded to the server; any scene can be exported as a SigMF v1.2 archive, raw binary, or standalone Python."),
        this._kpiWrap,
      ),
      secModel,
      secPackage,
      secSpec,
      secPresets,
      secProv,
    );

    const rail = el("aside", { class: "doc-toc" },
      el("div", { class: "doc-toc-title" }, "Contents"),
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
      const nExp = p.view?.n || 65536;
      const nLbl = fmtSamples(nExp);
      tbody.append(el("tr", {},
        el("td", {}, el("strong", {}, p.title)),
        el("td", { class: "col-id" }, el("span", { class: "id-badge" }, p.category || "Scene")),
        el("td", {}, p.tagline || ""),
        el("td", { class: "data-row-acts" },
          el("button", { type: "button", class: "mini-pill primary", onclick: () => this.api.loadPreset(p, true) }, "Open →"),
          el("button", { type: "button", class: "mini-pill", title: `Download ${nLbl} SigMF bundle for ${p.title}`,
            onclick: () => this._exportSignal({ spec: p.spec, analysis: p.view || {}, n: nExp, fmt: "bundle", name: p.id }) }, "SigMF"),
          el("button", { type: "button", class: "mini-pill", title: `Download ${nLbl} .tim for ${p.title}`,
            onclick: () => this._exportSignal({ spec: p.spec, analysis: p.view || {}, n: nExp, fmt: "tim", name: p.id }) }, ".tim"),
        ),
      ));
    }
    const tbl = el("table", { class: "errata-table" },
      el("thead", {}, el("tr", {}, el("th", {}, "Scene"), el("th", {}, "Category"), el("th", {}, "Description"), el("th", { class: "col-st" }, "Export"))),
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
    const sceneSub = S.custom ? "Modified" : (S.snap?.meta?.exact === false ? "Estimates only" : "Exact theory");
    this._kpiWrap.replaceChildren(
      el("div", { class: "kpi-card nc" }, el("b", {}, sceneName.length > 14 ? `${sceneName.slice(0, 13)}…` : sceneName), el("span", {}, "Active scene"), el("small", {}, sceneSub)),
      el("div", { class: "kpi-card" }, el("b", {}, nDisp), el("span", {}, "Block length N"), el("small", {}, `${pwr} · complex64`)),
      el("div", { class: "kpi-card fix" }, el("b", { id: "data-spec-hash" }, this._specHash), el("span", {}, "Spec SHA-256"), el("small", {}, `seed ${seed} · n₀ = 0`)),
      el("div", { class: "kpi-card open" }, el("b", {}, "SigMF 1.2"), el("span", {}, "Archive format"), el("small", {}, "cf32_le · SHA-512")),
    );

    const nSeg = el("div", { class: "seg" }, ...EXPORT_NS.map(([val, lbl]) =>
      el("button", { type: "button", class: this.exportN === val ? "on" : "", onclick: () => { this.exportN = val; this.renderDynamic(); } }, lbl),
    ));
    const estSize = fmtBytes(this.exportN * 8);
    const exportRow = el("div", { class: "data-export-bar" },
      el("div", { class: "data-n-pick" },
        el("span", { class: "data-lbl" }, "Length"),
        nSeg,
        el("span", { class: "data-size-hint" }, `${this.exportN.toLocaleString()} samples · ${estSize}`),
      ),
      el("div", { class: "data-fmt-btns" },
        el("button", { type: "button", class: "primer-try primary",
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "bundle", name: stem }) }, "↓ SigMF (.zip)"),
        el("button", { type: "button", class: "primer-try",
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "tim", name: stem }) }, "↓ .tim"),
        el("button", { type: "button", class: "primer-try subtle",
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "npy", name: stem }) }, "↓ .npy"),
        el("button", { type: "button", class: "primer-try subtle",
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "cf32", name: stem }) }, "↓ .cf32"),
      ),
      el("div", { class: "bundle-manifest" },
        el("span", { class: "data-lbl" }, "Archive"),
        el("code", {}, `${stem}.sigmf-data`),
        el("code", {}, `${stem}.sigmf-meta`),
        el("code", {}, "scene.json"),
        el("code", {}, "reproduce.py"),
        el("code", {}, "CITATION.txt"),
      ),
    );
    this._activeCard.replaceChildren(exportRow);

    const codeTabs = el("div", { class: "seg" },
      el("button", { type: "button", class: this.codeTab === "json" ? "on" : "", onclick: () => { this.codeTab = "json"; this.renderDynamic(); } }, "JSON"),
      el("button", { type: "button", class: this.codeTab === "python" ? "on" : "", onclick: () => { this.codeTab = "python"; this.renderDynamic(); } }, "Python"),
    );

    if (this.codeTab === "json") {
      const jsonText = JSON.stringify({ spec: S.spec, analysis: S.analysis }, null, 2);
      const ta = el("textarea", { class: "data-editor", spellcheck: "false", "aria-label": "Scene JSON" });
      ta.value = jsonText;
      this._specArea.replaceChildren(
        el("div", { class: "data-code-bar" },
          codeTabs,
          el("div", { class: "data-code-acts" },
            el("button", { type: "button", class: "primer-try", onclick: () => this._applyJsonText(ta.value) }, "Apply →"),
            el("button", { type: "button", class: "primer-try subtle", onclick: () => this.api.copyJson() }, "Copy"),
            el("button", { type: "button", class: "primer-try subtle", onclick: () => triggerDownload(new Blob([ta.value + "\n"], { type: "application/json" }), `${stem}_scene.json`) }, "↓ .json"),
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
            el("button", { type: "button", class: "primer-try", onclick: () => this.api.copyPython() }, "Copy"),
            el("button", { type: "button", class: "primer-try subtle", onclick: () => triggerDownload(new Blob([py + "\n"], { type: "text/x-python" }), `${stem}_reproduce.py`) }, "↓ .py"),
          ),
        ),
        el("pre", { class: "data-code" }, el("code", {}, py)),
      );
    }
  }
}
