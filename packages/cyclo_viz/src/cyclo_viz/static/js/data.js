// Signals and export page: discrete-time signal conventions, SigMF / binary downloads,
// editable scene JSON & Python, benchmark scenes, and literature references.
import { toPythonSnippet } from "./agent.js";
import { bindDocScrollSpy, bindScrollFade, centerTocChip, debounce, el, scrollContainerTo } from "./util.js";

const EXPORT_NS = [
  [16384, "16k"],
  [65536, "64k"],
  [131072, "128k"],
  [262144, "256k"],
  [524288, "512k"],
];

const MODEL_NOTES = [
  [
    "Indexed by sample time",
    "Symbols, timing jitter, and white noise are functions of (seed, stream, n). Rendering any window [n₀, n₀ + N) gives the same samples on CPU, Apple Silicon MPS, and CUDA.",
  ],
  [
    "Sampled complex baseband",
    "Signals are complex64 at unit sample rate (fs = 1): spectral frequency f ∈ [−½, ½), cycle frequency α ∈ [−1, 1). Theoretical curves sum discrete-time aliases directly rather than evaluating continuous-time formulas.",
  ],
  [
    "Analytical ground truth",
    "Each source and channel operator transforms both the sample generator and its exact moments, spectral correlation, and cyclic cumulants, so every plot compares an estimate against the true sampled process.",
  ],
];

const FORMAT_DOCS = [
  [".sigmf.zip", "SigMF v1.2", "ZIP containing .sigmf-data (cf32_le), .sigmf-meta, scene.json, reproduce.py, and CITATION.txt."],
  [".tim", "CSP Blog", "Little-endian int32 type (1 real, 2 complex), int32 sample count N, then float32 real or interleaved I/Q samples."],
  [".npy", "NumPy", "1-D complex64 array saved without pickle."],
  [".cf32", "Raw I/Q", "Headerless little-endian interleaved float32 (Re, Im) pairs used by GNU Radio and SDR tools."],
  [".json", "Scene spec", "JSON object {spec, analysis} specifying sources, channel effects, noise floor, and seed."],
];

const REFS = [
  ["SigMF Specification v1.2.0", "GNU Radio · MIT", "https://sigmf.org/", "Standard metadata sidecar and cf32_le binary sample layout."],
  ["C. M. Spooner — Cyclostationary Signal Processing Blog", "2016–2026", "https://cyclostationary.blog/2016/01/28/a-gallery-of-spectral-correlation/", "Source of the .tim file format, the Second-Order Estimator Verification Guide, and the 36 synthetic and 7 captured gallery signals."],
  ["J. Antoni — Fast_SC & CPS_W", "MathWorks File Exchange 60561 & 48909 · BSD", "https://www.mathworks.com/matlabcentral/fileexchange/60561-fast_sc-x-nw-alpha_max-fs-opt", "Reference MATLAB implementations for Fast Spectral Correlation (MSSP 2017) and the Welch cyclic periodogram."],
  ["M. Buzzoni — CMSfun", "MathWorks File Exchange 71457 · BSD", "https://www.mathworks.com/matlabcentral/fileexchange/71457-cyclic-modulation-spectrum", "Cyclic modulation spectrum and rolling-element bearing fault benchmark."],
  ["E. L. Da Costa", "Naval Postgraduate School MS Thesis, 1996", "https://archive.org/details/detectionndident109458241", "Original AUTOSSCA and AUTOFAM listings underlying later MATLAB and Python ports."],
  ["Open Python implementations", "Markowski libcsp · Leong phwl · PySDR · Casagrande Hirono", "https://github.com/ab3ap/libcsp", "Public implementations compared against sampled-signal theory in the Errata appendix."],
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
  constructor(root, api, { onJumpSection } = {}) {
    this.root = root;
    this.api = api;
    this.onJumpSection = onJumpSection;
    this.exportN = 65536;
    this.codeTab = "json";
    this.busyExport = false;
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
    if (this.api.importSceneJson(spec, analysis)) {
      this.api.toast("Applied scene JSON");
    }
  }

  _build() {
    const chapters = [
      ["01", "d-model", "Signal model"],
      ["02", "d-package", "Export"],
      ["03", "d-spec", "JSON & Python"],
      ["04", "d-presets", "Scenes"],
      ["05", "d-provenance", "Formats & sources"],
      ["06", "d-cite", "Code & citation"],
    ];

    const tocNav = el("nav", { class: "doc-toc-list", "aria-label": "Data sections" });
    this._tocLinks = chapters.map(([num, id, label]) => {
      const b = el("button", {
        type: "button", class: "toc-link", "data-target": id,
        onclick: () => {
          if (this.onJumpSection) this.onJumpSection(id);
          else scrollContainerTo(this.root, document.getElementById(id));
        },
      }, el("span", { class: "toc-num" }, num), el("span", {}, label));
      tocNav.append(b);
      return b;
    });

    this._activeCard = el("div", { class: "data-active-body" });
    this._specArea = el("div", { class: "data-spec-body" });
    this._presetsWrap = el("div", { class: "data-presets-wrap" });

    const pillarGrid = el("div", { class: "data-pillars" }, ...MODEL_NOTES.map(([title, body], idx) =>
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
      el("div", { class: "errata-sec-head" }, el("h2", {}, "02 · Export active scene")),
      el("p", { class: "errata-lead" }, "Renders samples starting at n₀ = 0 as little-endian complex64. The SigMF archive bundles the raw I/Q data, .sigmf-meta sidecar, scene JSON, a standalone reproduction script, and citation notes."),
      this._activeCard,
    );

    const secSpec = el("article", { class: "errata-sec", id: "d-spec" },
      el("div", { class: "errata-sec-head" }, el("h2", {}, "03 · Scene JSON and Python")),
      el("p", { class: "errata-lead" }, "Edit the active specification directly and apply it to the visualizer, or copy the equivalent Python script."),
      this._specArea,
    );

    const secPresets = el("article", { class: "errata-sec", id: "d-presets" },
      el("div", { class: "errata-sec-head" },
        el("h2", {}, "04 · Benchmark scenes"),
        el("span", { class: "sec-pill" }, `${this.api.presets().length} scenes`),
      ),
      this._presetsWrap,
    );

    const fmtTable = el("table", { class: "errata-table data-fmt-tbl" },
      el("thead", {}, el("tr", {}, el("th", {}, "Extension"), el("th", {}, "Format"), el("th", {}, "Contents"))),
      el("tbody", {}, ...FORMAT_DOCS.map(([ext, std, desc]) =>
        el("tr", {},
          el("td", { class: "col-id col-ext" }, el("span", { class: "id-badge" }, ext)),
          el("td", { class: "col-fmt" }, el("strong", {}, std)),
          el("td", { class: "col-desc" }, desc),
        ),
      )),
    );

    const provList = el("ul", { class: "prov-list" }, ...REFS.map(([name, meta, url, desc]) =>
      el("li", {},
        el("div", { class: "prov-head" },
          el("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, name),
          el("span", { class: "prov-meta" }, meta),
        ),
        el("p", {}, desc),
      ),
    ));

    const secProv = el("article", { class: "errata-sec", id: "d-provenance" },
      el("div", { class: "errata-sec-head" }, el("h2", {}, "05 · Formats and external datasets")),
      el("div", { class: "table-scroll" }, fmtTable),
      el("div", { class: "errata-credit prov-box" },
        el("div", { class: "credit-title" }, "Referenced specifications & corpora"),
        provList,
      ),
      el("div", { class: "errata-callout" },
        "Third-party datasets are not hosted or redistributed here; ",
        el("code", {}, "pytest validation"),
        " downloads them directly from their publishers when run locally. To inspect your own ",
        el("code", {}, ".tim"), ", ", el("code", {}, ".npy"), ", or ", el("code", {}, ".cf32"),
        " captures in Python, use ", el("code", {}, "cyclo_learn.read_tim()"), " or ", el("code", {}, "cyclo_learn.io.parse_signal()"), ".",
      ),
    );

    const bibtex = [
      "@software{kroenke2026cycloviz,",
      "  author  = {Chris Kroenke},",
      "  title   = {Calibrating Cyclostationary Signal Analysis: Exact Sampled Theory, Errata, and the {CycloViz} Suite},",
      "  year    = {2026},",
      "  version = {0.2.0},",
      "  license = {MIT},",
      "  url     = {https://cycloviz.com},",
      "  note    = {Packages: cyclo\\_learn (Python), cyclo\\_viz (Python), cyclo-viz (Rust). Source: https://github.com/enzokro/cyclo-viz}",
      "}",
    ].join("\n");

    const copyBibBtn = el("button", {
      type: "button", class: "primer-try subtle",
      onclick: () => this.api.copyText?.(bibtex, "BibTeX citation"),
    }, "Copy BibTeX");

    const cmdBlock = (cmd, label) => {
      const btn = el("button", {
        type: "button", class: "cite-cmd-copy", title: `Copy ${label} command`, "aria-label": `Copy ${label} command`,
        onclick: () => {
          this.api.copyText?.(cmd, `${label} command`);
          btn.textContent = "Copied";
          clearTimeout(btn._t);
          btn._t = setTimeout(() => { btn.textContent = "Copy"; }, 1400);
        },
      }, "Copy");
      return el("div", { class: "cite-cmd-wrap" },
        el("pre", { class: "cite-cmd" }, el("code", {}, cmd)),
        btn,
      );
    };

    const secCite = el("article", { class: "errata-sec", id: "d-cite" },
      el("div", { class: "errata-sec-head" },
        el("h2", {}, "06 · Code, packages & citation"),
        el("span", { class: "sec-pill ok" }, "MIT · v0.2.0"),
      ),
      el("p", { class: "errata-lead" },
        "Authored by ",
        el("a", { href: "https://enzokro.dev", target: "_blank", rel: "noopener noreferrer" }, "Chris Kroenke"),
        ". Source, validation suite, and three citable packages live at ",
        el("a", { href: "https://github.com/enzokro/cyclo-viz", target: "_blank", rel: "noopener noreferrer" }, "github.com/enzokro/cyclo-viz"),
        ": ",
        el("code", {}, "cyclo_learn"), " (Python reference & notebook library), ",
        el("code", {}, "cyclo_viz"), " (Python server & dashboard), and ",
        el("code", {}, "cyclo-viz"), " (Rust production DSP crate).",
      ),
      el("div", { class: "cite-grid" },
        el("div", { class: "pillar-card" },
          el("div", { class: "pillar-num" }, "PYTHON · LEARN"),
          el("h3", {}, "cyclo_learn"),
          el("p", {}, "Exact discrete-time theory, compositional processes, calibrated estimators, blind detection, and HOS for notebooks and agents."),
          cmdBlock('pip install "git+https://github.com/enzokro/cyclo-viz.git#subdirectory=packages/cyclo_learn"', "cyclo_learn install"),
        ),
        el("div", { class: "pillar-card" },
          el("div", { class: "pillar-num" }, "PYTHON · APP"),
          el("h3", {}, "cyclo_viz"),
          el("p", {}, "Production FastAPI + WebGL2/Canvas2D interactive visualizer with optional Rust native acceleration."),
          cmdBlock('pip install "cyclo-viz[viz] @ git+https://github.com/enzokro/cyclo-viz.git" && python -m cyclo_viz', "cyclo_viz install"),
        ),
        el("div", { class: "pillar-card" },
          el("div", { class: "pillar-num" }, "RUST · CRATE"),
          el("h3", {}, "cyclo-viz (Rust)"),
          el("p", {}, "Zero-Python multi-core Rayon + RustFFT production estimators (FAM, Fast-SC, SSCA, TSM, FSM, CMS, CAF, blind search)."),
          cmdBlock("git clone https://github.com/enzokro/cyclo-viz && cd cyclo-viz && cargo test -p cyclo-viz --release", "Rust crate test"),
        ),
      ),
      el("div", { class: "data-code-bar", style: { marginTop: "14px" } },
        el("span", { class: "data-lbl" }, "BibTeX (CITATION.cff)"),
        el("div", { class: "data-code-acts" },
          copyBibBtn,
          el("a", { class: "primer-try subtle", href: "https://github.com/enzokro/cyclo-viz/blob/main/CITATION.cff", target: "_blank", rel: "noopener noreferrer" }, "CITATION.cff ↗"),
        ),
      ),
      el("pre", { class: "data-code" }, el("code", {}, bibtex)),
    );

    const docFooter = el("footer", { class: "doc-footer" },
      el("span", {}, "CycloViz v0.2.0 · MIT License · "),
      el("a", { href: "https://enzokro.dev", target: "_blank", rel: "noopener noreferrer" }, "Chris Kroenke"),
      el("span", {}, " · "),
      el("a", { href: "https://github.com/enzokro/cyclo-viz", target: "_blank", rel: "noopener noreferrer" }, "github.com/enzokro/cyclo-viz"),
    );

    const mainCol = el("div", { class: "doc-main errata-main" },
      el("header", { class: "doc-hero" },
        el("h1", {}, "Signals and export"),
        el("p", { class: "doc-lead" }, "CycloViz generates signals on the fly from explicit parameter specs rather than stored audio or I/Q files, and computes their exact discrete-time theory from the same parameters. No files are uploaded to the server; any scene can be downloaded as a SigMF v1.2 archive, raw binary, or Python script."),
      ),
      secModel,
      secPackage,
      secSpec,
      secPresets,
      secProv,
      secCite,
      docFooter,
    );

    const rail = el("aside", { class: "doc-toc" },
      el("div", { class: "doc-toc-title" }, "Contents"),
      tocNav,
    );

    this.root.replaceChildren(el("div", { class: "doc-shell" }, rail, mainCol));
    bindScrollFade(tocNav);
    this._built = true;
    this._renderPresets();

    const nodes = [secModel, secPackage, secSpec, secPresets, secProv, secCite];
    const setActive = (id) => {
      for (const l of this._tocLinks) {
        const on = l.dataset.target === id;
        l.classList.toggle("on", on);
        if (on) centerTocChip(l);
      }
    };
    setActive(chapters[0][1]);
    bindDocScrollSpy(this.root, () => nodes, setActive);
  }

  _renderPresets() {
    const presets = this.api.presets();
    const baseAn = this.api.defaultAnalysis?.() || {};
    const tbody = el("tbody");
    for (const p of presets) {
      const mergedAn = { ...baseAn, ...(p.view || {}) };
      const nExp = mergedAn.n || 65536;
      const nLbl = fmtSamples(nExp);
      tbody.append(el("tr", {},
        el("td", { class: "col-scene" }, el("strong", {}, p.title)),
        el("td", { class: "col-id col-grp" }, el("span", { class: "id-badge" }, p.category || "Scene")),
        el("td", { class: "col-sum" }, p.tagline || ""),
        el("td", { class: "data-row-acts" },
          el("button", { type: "button", class: "mini-pill primary", onclick: () => this.api.loadPreset(p, true) }, "Open →"),
          el("button", { type: "button", class: "mini-pill", title: `Download ${nLbl} SigMF bundle for ${p.title}`,
            onclick: () => this._exportSignal({ spec: p.spec, analysis: mergedAn, n: nExp, fmt: "bundle", name: p.id }) }, "SigMF"),
          el("button", { type: "button", class: "mini-pill", title: `Download ${nLbl} .tim for ${p.title}`,
            onclick: () => this._exportSignal({ spec: p.spec, analysis: mergedAn, n: nExp, fmt: "tim", name: p.id }) }, ".tim"),
        ),
      ));
    }
    const tbl = el("table", { class: "errata-table data-presets-tbl" },
      el("thead", {}, el("tr", {}, el("th", {}, "Scene"), el("th", {}, "Group"), el("th", {}, "Summary"), el("th", { class: "col-st" }, "Actions"))),
      tbody,
    );
    this._presetsWrap.replaceChildren(el("div", { class: "table-scroll" }, tbl));
  }

  renderDynamic() {
    this._renderExportCard();
    this._renderCodeArea();
  }

  _renderExportCard() {
    const S = this.api.state();
    const isRec = Boolean(S.spec?.recording);
    const sceneName = this.api.sceneTitle ? this.api.sceneTitle() : (S.preset ? (S.custom ? `${S.preset.title} (modified)` : S.preset.title) : "Custom scene");
    const stem = (S.preset?.id || "custom_scene").replace(/[^a-z0-9_-]+/gi, "_");
    const seed = S.spec?.seed ?? 0;

    const nSeg = el("div", { class: "seg" }, ...EXPORT_NS.map(([val, lbl]) =>
      el("button", { type: "button", class: this.exportN === val ? "on" : "", onclick: () => { this.exportN = val; this._renderExportCard(); } }, lbl),
    ));
    const estSize = fmtBytes(this.exportN * 8);
    const exportRow = el("div", { class: "data-export-bar" },
      el("div", { class: "data-scene-line" },
        el("strong", {}, sceneName),
        el("span", { class: "data-size-hint" }, isRec ? "recorded capture (synthetic export unavailable)" : `seed ${seed} · fs = 1`),
      ),
      el("div", { class: "data-n-pick" },
        el("span", { class: "data-lbl" }, "Samples"),
        nSeg,
        el("span", { class: "data-size-hint" }, `${this.exportN.toLocaleString()} complex64 (${estSize})`),
      ),
      el("div", { class: "data-fmt-btns" },
        el("button", { type: "button", class: "primer-try primary", disabled: isRec,
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "bundle", name: stem }) }, "↓ SigMF (.zip)"),
        el("button", { type: "button", class: "primer-try", disabled: isRec,
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "tim", name: stem }) }, "↓ .tim"),
        el("button", { type: "button", class: "primer-try subtle", disabled: isRec,
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "npy", name: stem }) }, "↓ .npy"),
        el("button", { type: "button", class: "primer-try subtle", disabled: isRec,
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "cf32", name: stem }) }, "↓ .cf32"),
      ),
      el("div", { class: "bundle-manifest" },
        el("span", { class: "data-lbl" }, "SigMF zip"),
        el("code", {}, `${stem}.sigmf-data`),
        el("code", {}, `${stem}.sigmf-meta`),
        el("code", {}, "scene.json"),
        el("code", {}, "reproduce.py"),
        el("code", {}, "CITATION.txt"),
      ),
    );
    this._activeCard.replaceChildren(exportRow);
  }

  _renderCodeArea() {
    const S = this.api.state();
    const stem = (S.preset?.id || "custom_scene").replace(/[^a-z0-9_-]+/gi, "_");
    if (this.codeTab === "json" && document.activeElement?.classList?.contains("data-editor") && this._specArea.contains(document.activeElement)) {
      return;
    }

    const codeTabs = el("div", { class: "seg" },
      el("button", { type: "button", class: this.codeTab === "json" ? "on" : "", onclick: () => { this.codeTab = "json"; this._renderCodeArea(); } }, "JSON"),
      el("button", { type: "button", class: this.codeTab === "python" ? "on" : "", onclick: () => { this.codeTab = "python"; this._renderCodeArea(); } }, "Python"),
    );

    const flashCopied = (btn) => {
      if (!btn.dataset.origLabel) btn.dataset.origLabel = btn.textContent;
      btn.textContent = "Copied ✓";
      clearTimeout(btn._copyT);
      btn._copyT = setTimeout(() => { btn.textContent = btn.dataset.origLabel; }, 1400);
    };

    const baseline = JSON.stringify({ spec: S.spec, analysis: S.analysis }, null, 2);
    if (this._draftBaseline !== baseline) {
      this._draftBaseline = baseline;
      this._draftJson = null;
    }

    if (this.codeTab === "json") {
      const ta = el("textarea", { class: "data-editor", spellcheck: "false", "aria-label": "Scene JSON" });
      ta.value = this._draftJson != null ? this._draftJson : baseline;
      const statusEl = el("span", { class: "data-edit-status synced" }, "Synced");
      const applyBtn = el("button", { type: "button", class: "primer-try", disabled: true, title: "Apply JSON to visualizer (⌘↵)", onclick: () => { this._draftJson = null; this._applyJsonText(ta.value); } }, "Apply →");
      const revertBtn = el("button", {
        type: "button", class: "primer-try subtle", hidden: true,
        onclick: () => { ta.value = baseline; this._draftJson = null; validate(); },
      }, "Revert");
      const copyBtn = el("button", {
        type: "button", class: "primer-try subtle",
        onclick: () => {
          this.api.copyText ? this.api.copyText(ta.value, "scene JSON") : this.api.copyJson();
          flashCopied(copyBtn);
        },
      }, "Copy");
      const validate = () => {
        const dirty = ta.value !== baseline;
        this._draftJson = dirty ? ta.value : null;
        revertBtn.hidden = !dirty;
        if (!dirty) {
          statusEl.className = "data-edit-status synced";
          statusEl.textContent = "Synced";
          statusEl.title = "";
          applyBtn.disabled = true;
          return;
        }
        try {
          const parsed = JSON.parse(ta.value);
          const spec = parsed?.spec || parsed;
          if (!spec || typeof spec !== "object" || !Array.isArray(spec.sources)) {
            throw new Error('Missing "sources" array');
          }
          statusEl.className = "data-edit-status dirty";
          statusEl.textContent = "Unsaved";
          statusEl.title = "";
          applyBtn.disabled = false;
        } catch (err) {
          statusEl.className = "data-edit-status err";
          statusEl.textContent = "Invalid JSON";
          statusEl.title = err.message;
          applyBtn.disabled = true;
        }
      };
      validate();
      ta.addEventListener("input", debounce(validate, 120));
      ta.addEventListener("keydown", (e) => {
        if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
          validate();
          if (!applyBtn.disabled) {
            e.preventDefault();
            this._draftJson = null;
            this._applyJsonText(ta.value);
          }
        }
      });
      this._specArea.replaceChildren(
        el("div", { class: "data-code-bar" },
          el("div", { class: "data-code-left" }, codeTabs, statusEl),
          el("div", { class: "data-code-acts" },
            applyBtn,
            revertBtn,
            copyBtn,
            el("button", { type: "button", class: "primer-try subtle", onclick: () => triggerDownload(new Blob([ta.value + "\n"], { type: "application/json" }), `${stem}_scene.json`) }, "↓ .json"),
          ),
        ),
        ta,
      );
    } else {
      const py = toPythonSnippet(S.spec, S.analysis);
      const copyBtn = el("button", {
        type: "button", class: "primer-try",
        onclick: () => { this.api.copyPython(); flashCopied(copyBtn); },
      }, "Copy");
      this._specArea.replaceChildren(
        el("div", { class: "data-code-bar" },
          codeTabs,
          el("div", { class: "data-code-acts" },
            copyBtn,
            el("button", { type: "button", class: "primer-try subtle", onclick: () => triggerDownload(new Blob([py + "\n"], { type: "text/x-python" }), `${stem}_reproduce.py`) }, "↓ .py"),
          ),
        ),
        el("pre", { class: "data-code" }, el("code", {}, py)),
      );
    }
  }
}
