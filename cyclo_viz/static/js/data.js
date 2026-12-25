// Full-page Data & Signal Packaging Hub: export SigMF bundles / .tim / .npy / .cf32, manage
// uploaded captures in STORE, edit/import declarative scene JSON, and browse all 16 benchmarks.
import { toPythonSnippet } from "./agent.js";
import { FORMATS } from "./composer.js";
import { $, el } from "./util.js";

const EXPORT_NS = [
  [16384, "16k"],
  [65536, "64k"],
  [131072, "128k"],
  [262144, "256k"],
  [524288, "512k"],
];

const FORMAT_DOCS = [
  [".sigmf.zip", "SigMF v1.2 bundle", "Portable archive: <stem>.sigmf-data (cf32_le), <stem>.sigmf-meta with SHA-512 checksum & cyclo:spec, scene.json, and reproduce.py."],
  [".tim", "CSP Blog binary", "int32 kind (1 real, 2 complex) · int32 count N · N float32 (real) or interleaved I/Q float32 pairs, little-endian."],
  [".npy", "NumPy 1-D array", "Standard 1-D real or complex floating-point NumPy binary; loaded strictly with allow_pickle=False."],
  [".cf32 / .cfile", "Raw GNU Radio I/Q", "Headerless interleaved little-endian float32 (Re, Im) pairs — compatible with GNU Radio, Inspectrum, and SDR tools."],
  [".json", "Declarative scene", "Pure JSON {spec, analysis} describing sources, channel operators, noise, and deterministic seed for exact reproduction."],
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

function fmtTtl(s) {
  if (s == null) return "no expiry";
  if (s >= 3600) return `${(s / 3600).toFixed(1)}h`;
  if (s >= 60) return `${Math.round(s / 60)}m`;
  return `${Math.max(0, Math.round(s))}s`;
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
    this.store = { items: [], used_bytes: 0, budget_bytes: 256 << 20, ttl_s: 3600, backing: "memory" };
    this.busyExport = false;
    this._built = false;
    this._tocLinks = [];
    this._build();
    this.refresh();
  }

  async refresh() {
    try {
      const r = await fetch("/api/recordings");
      if (r.ok) this.store = await r.json();
    } catch { /* offline / transient */ }
    this.renderDynamic();
  }

  syncActive() {
    if (!this._built) return;
    this.renderDynamic();
  }

  async _exportSignal({ spec, analysis, n, fmt, name }) {
    if (this.busyExport) return;
    this.busyExport = true;
    this.api.toast(`Packaging ${name} (${fmt === "bundle" ? "SigMF .zip" : `.${fmt}`})…`);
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

  async _snapshotToStore() {
    const S = this.api.state();
    if (!S.spec || S.spec.recording) return;
    const stem = (S.preset?.id || "custom_scene").replace(/[^a-z0-9_-]+/gi, "_");
    const fname = `${stem}_${fmtSamples(this.exportN)}.tim`;
    this.api.toast(`Rendering ${fname} into Capture Library…`);
    try {
      const r = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "tim", name: stem }),
      });
      if (!r.ok) throw new Error(`Render failed (${r.status})`);
      const buf = await r.arrayBuffer();
      const up = await fetch(`/api/recording?name=${encodeURIComponent(fname)}`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: buf,
      });
      const info = await up.json();
      if (!up.ok) throw new Error(info.error || `Upload failed (${up.status})`);
      await this.refresh();
      this.api.toast(`Saved ${info.name} to Capture Library`);
    } catch (e) {
      this.api.toast(String(e.message || e), true);
    }
  }

  async _handleFile(file) {
    if (!file) return;
    if (file.name.toLowerCase().endsWith(".json")) {
      try {
        const text = await file.text();
        this._applyJsonText(text, file.name);
      } catch (e) {
        this.api.toast(`Invalid JSON file: ${e.message}`, true);
      }
      return;
    }
    await this.api.openRecordingFile(file, { stayOnData: true });
    await this.refresh();
  }

  _applyJsonText(text, sourceLabel = "JSON") {
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (e) {
      this.api.toast(`JSON syntax error: ${e.message}`, true);
      return;
    }
    const spec = parsed?.spec && typeof parsed.spec === "object" ? parsed.spec : parsed;
    if (!spec || typeof spec !== "object" || (!Array.isArray(spec.sources) && !spec.recording)) {
      this.api.toast(`${sourceLabel}: expected a scene spec with "sources" array`, true);
      return;
    }
    const analysis = parsed?.analysis && typeof parsed.analysis === "object" ? parsed.analysis : null;
    this.api.importSceneJson(spec, analysis);
    this.api.toast(`Loaded scene from ${sourceLabel}`);
  }

  async _deleteCapture(id, name) {
    try {
      const r = await fetch(`/api/recordings/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      await this.refresh();
      this.api.toast(`Removed ${name}`);
    } catch (e) {
      this.api.toast(`Could not remove capture: ${e.message}`, true);
    }
  }

  _build() {
    const chapters = [
      ["01", "d-active", "Active signal"],
      ["02", "d-captures", "Capture library"],
      ["03", "d-spec", "Spec & Python"],
      ["04", "d-presets", "Benchmarks (16)"],
      ["05", "d-formats", "Formats & spec"],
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
    this._captureList = el("div", { class: "data-cap-list" });
    this._specArea = el("div", { class: "data-spec-body" });
    this._presetsWrap = el("div", { class: "data-presets-wrap" });

    // File input supporting recordings + JSON specs
    this._fileInput = el("input", { type: "file", accept: `${FORMATS},.json`, style: { display: "none" } });
    this._fileInput.onchange = () => {
      const f = this._fileInput.files?.[0];
      this._fileInput.value = "";
      if (f) this._handleFile(f);
    };

    const dropzone = el("div", {
      class: "data-dropzone",
      tabindex: "0",
      role: "button",
      "aria-label": "Upload a recording or scene JSON file",
      onclick: () => this._fileInput.click(),
      onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); this._fileInput.click(); } },
    },
      el("div", { class: "dz-title" }, "Drop a capture or scene JSON here, or click to browse"),
      el("div", { class: "dz-sub" }, "Accepts .tim · .npy · .cf32 / .cfile / .fc32 · .json scene specs"),
      this._fileInput,
    );
    for (const ev of ["dragenter", "dragover"]) {
      dropzone.addEventListener(ev, (e) => { e.preventDefault(); e.stopPropagation(); dropzone.classList.add("over"); });
    }
    for (const ev of ["dragleave", "drop"]) {
      dropzone.addEventListener(ev, (e) => { e.preventDefault(); e.stopPropagation(); dropzone.classList.remove("over"); });
    }
    dropzone.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) this._handleFile(f);
    });

    // Formats reference table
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

    const secActive = el("article", { class: "errata-sec", id: "d-active" },
      el("div", { class: "errata-sec-head" },
        el("h2", {}, "01 · Active signal package"),
        el("span", { class: "sec-pill" }, "Deterministic export"),
      ),
      el("p", { class: "errata-lead" }, "Render the live Instrument signal deterministically from absolute time n₀ = 0 and package it as a self-contained SigMF v1.2 bundle (with SHA-512 hash + Python repro script) or raw binary."),
      this._activeCard,
    );

    const secCaptures = el("article", { class: "errata-sec", id: "d-captures" },
      el("div", { class: "errata-sec-head" },
        el("h2", {}, "02 · Capture library"),
        el("span", { class: "sec-pill ours", id: "data-store-pill" }, "0 captures"),
      ),
      el("p", { class: "errata-lead" }, "Uploaded recordings live in the server's bounded capture store (shared across workers when disk-backed). Inspect any capture blind in the Instrument, convert between formats, or remove it cleanly."),
      dropzone,
      this._captureList,
    );

    const secSpec = el("article", { class: "errata-sec", id: "d-spec" },
      el("div", { class: "errata-sec-head" },
        el("h2", {}, "03 · Declarative scene spec & Python"),
        el("span", { class: "sec-pill ok" }, "Reproducible"),
      ),
      el("p", { class: "errata-lead" }, "Every synthetic scene is pure JSON. Edit and apply directly to the Instrument, download as scene.json, or copy the equivalent Python script."),
      this._specArea,
    );

    const secPresets = el("article", { class: "errata-sec", id: "d-presets" },
      el("div", { class: "errata-sec-head" },
        el("h2", {}, "04 · Built-in benchmark scenes"),
        el("span", { class: "sec-pill" }, `${this.api.presets().length} curated`),
      ),
      el("p", { class: "errata-lead" }, "All curated scenes from the Instrument — inspect any scene live or export a deterministic 64k .tim reference file in one click."),
      this._presetsWrap,
    );

    const secFormats = el("article", { class: "errata-sec", id: "d-formats" },
      el("div", { class: "errata-sec-head" },
        el("h2", {}, "05 · Supported formats & reproducibility"),
      ),
      el("div", { class: "table-scroll" }, fmtTable),
    );

    const mainCol = el("div", { class: "doc-main errata-main" },
      el("header", { class: "doc-hero" },
        el("div", { class: "doc-kicker" }, "SIGNAL PACKAGING · CAPTURES & REPRODUCIBILITY"),
        el("h1", {}, "Data & Signal Hub"),
        el("p", { class: "doc-lead" }, "Package live synthetic signals as standards-compliant SigMF bundles, manage uploaded I/Q recordings, convert between binary formats, and import or export declarative scene specifications."),
        el("div", { class: "doc-hero-acts" },
          el("button", { type: "button", class: "primer-try primary", onclick: () => this._fileInput.click() }, "Import capture or JSON…"),
          el("button", { type: "button", class: "primer-try subtle", onclick: () => this.api.setPage("instrument") }, "Return to Instrument", el("span", {}, "→")),
        ),
        this._kpiWrap,
      ),
      secActive,
      secCaptures,
      secSpec,
      secPresets,
      secFormats,
    );

    const rail = el("aside", { class: "doc-toc" },
      el("div", { class: "doc-toc-title" }, "Data Hub"),
      tocNav,
    );

    this.root.replaceChildren(el("div", { class: "doc-shell" }, rail, mainCol));
    this._built = true;

    // Render static benchmark catalog once
    this._renderPresets();

    // Scroll-spy
    const nodes = [secActive, secCaptures, secSpec, secPresets, secFormats];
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
          el("button", { type: "button", class: "mini-pill", title: `Export 64k .tim for ${p.title}`,
            onclick: () => this._exportSignal({ spec: p.spec, analysis: p.view || {}, n: 65536, fmt: "tim", name: p.id }) }, "↓ .tim"),
          el("button", { type: "button", class: "mini-pill", title: `Export 64k SigMF bundle for ${p.title}`,
            onclick: () => this._exportSignal({ spec: p.spec, analysis: p.view || {}, n: 65536, fmt: "bundle", name: p.id }) }, "↓ SigMF"),
        ),
      ));
    }
    const tbl = el("table", { class: "errata-table" },
      el("thead", {}, el("tr", {}, el("th", {}, "Scene"), el("th", {}, "Category"), el("th", {}, "What it demonstrates"), el("th", { class: "col-st" }, "Actions"))),
      tbody,
    );
    this._presetsWrap.replaceChildren(el("div", { class: "table-scroll" }, tbl));
  }

  renderDynamic() {
    const S = this.api.state();
    const st = this.store;
    const isRec = !!S.spec?.recording;
    const sceneName = isRec ? (S.snap?.meta?.recording?.name || "Uploaded capture") : (S.preset ? S.preset.title : "Custom scene");
    const stem = (isRec ? sceneName.replace(/\.[^.]+$/, "") : (S.preset?.id || "custom_scene")).replace(/[^a-z0-9_-]+/gi, "_");

    // Topbar count pill
    const cntEl = $("#data-count");
    if (cntEl) cntEl.textContent = st.items.length ? `${st.items.length}` : "";

    // KPIs
    const nDisp = fmtSamples(S.analysis?.n || 65536);
    const pwr = S.snap?.meta?.power_db != null ? `${S.snap.meta.power_db.toFixed(1)} dB` : "—";
    this._kpiWrap.replaceChildren(
      el("div", { class: "kpi-card nc" }, el("b", {}, sceneName.length > 14 ? `${sceneName.slice(0, 13)}…` : sceneName), el("span", {}, "Active signal"), el("small", {}, isRec ? "Blind capture mode" : (S.custom ? "Modified recipe" : "Exact theory active"))),
      el("div", { class: "kpi-card" }, el("b", {}, nDisp), el("span", {}, "Analysis block N"), el("small", {}, `Power ${pwr} · complex64`)),
      el("div", { class: "kpi-card fix" }, el("b", {}, `${st.items.length}`), el("span", {}, "Stored captures"), el("small", {}, `${fmtBytes(st.used_bytes)} / ${fmtBytes(st.budget_bytes)}`)),
      el("div", { class: "kpi-card open" }, el("b", {}, st.backing === "disk" ? "Shared" : "RAM"), el("span", {}, "Store backing"), el("small", {}, `TTL ${fmtTtl(st.ttl_s)}`)),
    );

    // 01 Active signal export controls
    const nSeg = el("div", { class: "seg" }, ...EXPORT_NS.map(([val, lbl]) =>
      el("button", { type: "button", class: this.exportN === val ? "on" : "", onclick: () => { this.exportN = val; this.renderDynamic(); } }, lbl),
    ));
    const exportRow = el("div", { class: "data-export-bar" },
      el("div", { class: "data-n-pick" }, el("span", { class: "data-lbl" }, "Export length"), nSeg),
      el("div", { class: "data-fmt-btns" },
        el("button", { type: "button", class: "primer-try primary",
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "bundle", name: stem }) }, "↓ SigMF + Repro (.zip)"),
        el("button", { type: "button", class: "primer-try",
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "tim", name: stem }) }, "↓ .tim"),
        el("button", { type: "button", class: "primer-try subtle",
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "npy", name: stem }) }, "↓ .npy"),
        el("button", { type: "button", class: "primer-try subtle",
          onclick: () => this._exportSignal({ spec: S.spec, analysis: S.analysis, n: this.exportN, fmt: "cf32", name: stem }) }, "↓ .cf32"),
        !isRec ? el("button", { type: "button", class: "primer-try subtle", title: "Render this synthetic signal into the Capture Library to test blind estimation",
          onclick: () => this._snapshotToStore() }, "+ Store as blind capture") : null,
      ),
    );
    this._activeCard.replaceChildren(exportRow);

    // 02 Capture library table
    const storePill = this.root.querySelector("#data-store-pill");
    if (storePill) storePill.textContent = `${st.items.length} capture${st.items.length === 1 ? "" : "s"} · ${fmtBytes(st.used_bytes)}`;
    if (!st.items.length) {
      this._captureList.replaceChildren(el("div", { class: "data-empty-inline" },
        "No captures loaded yet. Drop a .tim, .npy, or .cf32 file above — or click “+ Store as blind capture” in section 01 to test the blind pipeline on the active signal."));
    } else {
      const tbody = el("tbody");
      for (const item of st.items) {
        const active = S.spec?.recording === item.id;
        tbody.append(el("tr", {},
          el("td", {}, el("strong", {}, item.name), active ? el("span", { class: "status-chip st-fix", style: { marginLeft: "7px" } }, "Active") : null),
          el("td", { class: "col-id" }, el("code", {}, fmtSamples(item.n))),
          el("td", {}, item.power_db != null ? `${item.power_db.toFixed(1)} dB` : "—"),
          el("td", {}, fmtBytes(item.bytes)),
          el("td", {}, fmtTtl(item.ttl_s)),
          el("td", { class: "data-row-acts" },
            el("button", { type: "button", class: "mini-pill primary", onclick: () => this.api.openStoredRecording(item) }, "Inspect →"),
            el("a", { class: "mini-pill", href: `/api/recordings/${item.id}/download?fmt=tim`, download: "" }, ".tim"),
            el("a", { class: "mini-pill", href: `/api/recordings/${item.id}/download?fmt=cf32`, download: "" }, ".cf32"),
            el("a", { class: "mini-pill", href: `/api/recordings/${item.id}/download?fmt=bundle`, download: "" }, "SigMF"),
            el("button", { type: "button", class: "mini-pill danger", title: `Remove ${item.name}`, onclick: () => this._deleteCapture(item.id, item.name) }, "×"),
          ),
        ));
      }
      this._captureList.replaceChildren(el("div", { class: "table-scroll" },
        el("table", { class: "errata-table" },
          el("thead", {}, el("tr", {}, el("th", {}, "Capture"), el("th", {}, "Samples"), el("th", {}, "Power"), el("th", {}, "Size"), el("th", {}, "TTL"), el("th", { class: "col-st" }, "Actions"))),
          tbody,
        ),
      ));
    }

    // 03 Scene JSON / Python tab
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
            el("button", { type: "button", class: "primer-try", onclick: () => this._applyJsonText(ta.value, "editor") }, "Apply to Instrument →"),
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
