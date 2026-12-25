// Full-page Adversarial Errata & Credit Ledger — fed live from /api/errata (docs/errata.md).
import { $, el } from "./util.js";

function esc(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

// Safe minimal inline Markdown renderer for docs/errata.md (links, code, bold, italic)
function mdInline(raw) {
  if (!raw) return "";
  const tokens = [];
  const hold = (html) => { tokens.push(html); return `\u0000${tokens.length - 1}\u0000`; };
  let s = String(raw);
  // Protect inline code first so *, _, [ inside code are untouched
  s = s.replace(/`([^`]+)`/g, (_, c) => hold(`<code>${esc(c)}</code>`));
  // Links [label](https://...)
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, (_, label, url) => {
    const inner = label.replace(/\u0000(\d+)\u0000/g, (__, i) => tokens[+i]);
    const clean = inner.includes("<code>") ? inner : esc(inner);
    return hold(`<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${clean}</a>`);
  });
  s = esc(s);
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => tokens[+i]);
}

const STATUS_META = {
  verified: { label: "Verified", cls: "st-ver" },
  fixed: { label: "Fixed", cls: "st-fix" },
  read: { label: "Source read", cls: "st-read" },
  open: { label: "Open", cls: "st-open" },
};

const FILTERS = [
  ["all", "All entries"],
  ["external", "External literature"],
  ["ours", "Ours (cyclo)"],
  ["open", "Open items"],
  ["read", "Source-read"],
];

export async function initErrataPage(root, { onOpenInstrument, onOpenPrimer }) {
  let data;
  try {
    const r = await fetch("/api/errata");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    data = await r.json();
  } catch (e) {
    root.replaceChildren(el("div", { class: "doc-empty" }, `Could not load Errata ledger: ${e.message}`));
    return null;
  }

  const countEl = $("#errata-count");
  if (countEl) countEl.textContent = `${data.summary.total_entries}`;

  const state = { filter: "all", query: "" };
  const searchInput = $("#errata-search");

  const tocNav = el("nav", { class: "doc-toc-list", "aria-label": "Audited resources" });
  const tocMap = new Map();
  for (const sec of data.sections) {
    const badge = sec.no_errata
      ? el("span", { class: "toc-badge ok" }, "✓ 0")
      : el("span", { class: `toc-badge${sec.kind === "ours" ? " ours" : ""}` }, `${sec.rows.length}`);
    const btn = el("button", {
      type: "button", class: "toc-link errata-toc-link", "data-target": `er-${sec.id}`,
      onclick: () => document.getElementById(`er-${sec.id}`)?.scrollIntoView({ behavior: "smooth", block: "start" }),
    }, el("span", { class: "toc-lbl" }, sec.short), badge);
    tocMap.set(sec.id, btn);
    tocNav.append(btn);
  }

  const filterBar = el("div", { class: "errata-filters", role: "tablist", "aria-label": "Filter errata" });
  const filterBtns = {};
  for (const [id, label] of FILTERS) {
    const b = el("button", {
      type: "button", class: `ef-pill${id === "all" ? " on" : ""}`,
      onclick: () => { state.filter = id; syncFilters(); renderSections(); },
    }, label);
    filterBtns[id] = b;
    filterBar.append(b);
  }
  const syncFilters = () => {
    for (const [id, b] of Object.entries(filterBtns)) b.classList.toggle("on", state.filter === id);
  };

  const sum = data.summary;
  const kpis = el("div", { class: "errata-kpis" },
    el("div", { class: "kpi-card" }, el("b", {}, `${sum.external_resources}`), el("span", {}, "External resources audited"), el("small", {}, `${sum.no_errata_resources} with zero errata`)),
    el("div", { class: "kpi-card nc" }, el("b", {}, `${sum.external_errata}`), el("span", {}, "External findings"), el("small", {}, "Pinned by commit & SHA-256")),
    el("div", { class: "kpi-card fix" }, el("b", {}, `${sum.ours_fixed}`), el("span", {}, "Fixed in cyclo"), el("small", {}, "Self-errata caught & held by tests")),
    el("div", { class: "kpi-card open" }, el("b", {}, `${sum.open_items}`), el("span", {}, "Open items"), el("small", {}, "Explicitly unverified / closed-source")),
  );

  const listWrap = el("div", { class: "errata-sections" });
  const matchCount = el("div", { class: "errata-match-info" });

  function rowMatches(sec, row) {
    if (state.filter === "external" && sec.kind !== "external") return false;
    if (state.filter === "ours" && sec.kind !== "ours") return false;
    if (state.filter === "open" && row.status !== "open") return false;
    if (state.filter === "read" && row.status !== "read") return false;
    const q = state.query.trim().toLowerCase();
    if (!q) return true;
    const hay = `${sec.title} ${sec.short} ${row.id} ${row.cells.join(" ")}`.toLowerCase();
    return q.split(/\s+/).every((tok) => hay.includes(tok));
  }

  let io = null;

  function renderSections() {
    const frag = document.createDocumentFragment();
    let shownRows = 0, shownSecs = 0;
    const activeNodes = [];

    for (const sec of data.sections) {
      const filteredRows = sec.rows.filter((r) => rowMatches(sec, r));
      const q = state.query.trim().toLowerCase();
      const showNoErrata = sec.no_errata && (state.filter === "all" || state.filter === "external") &&
        (!q || `${sec.title} ${sec.lead.join(" ")} ${sec.notes.join(" ")}`.toLowerCase().includes(q));
      const visible = filteredRows.length > 0 || showNoErrata;
      const tocBtn = tocMap.get(sec.id);
      if (tocBtn) tocBtn.classList.toggle("dimmed", !visible);
      if (!visible) continue;

      shownSecs++;
      shownRows += filteredRows.length;

      const secBadge = sec.no_errata
        ? el("span", { class: "sec-pill ok" }, "No errata found")
        : el("span", { class: `sec-pill${sec.kind === "ours" ? " ours" : ""}` },
            sec.kind === "ours" ? `${filteredRows.length} self-audit entries` : `${filteredRows.length} finding${filteredRows.length === 1 ? "" : "s"}`);

      const art = el("article", { class: `errata-sec${sec.kind === "ours" ? " is-ours" : ""}`, id: `er-${sec.id}` },
        el("div", { class: "errata-sec-head" },
          el("h2", {}, sec.title),
          secBadge,
        ),
        ...sec.lead.map((p) => el("p", { class: "errata-lead", html: mdInline(p) })),
      );

      if (filteredRows.length) {
        const isOurs = sec.kind === "ours";
        const table = el("table", { class: `errata-table${isOurs ? " ours-tbl" : ""}` });
        const thead = el("thead", {}, el("tr", {},
          ...sec.columns.map((c) => el("th", {}, c)),
          el("th", { class: "col-st" }, "status"),
        ));
        const tbody = el("tbody");
        for (const row of filteredRows) {
          const st = STATUS_META[row.status] || STATUS_META.verified;
          const tr = el("tr", { class: `row-${row.status}` });
          row.cells.forEach((cell, ci) => {
            const td = el("td", { "data-col": sec.columns[ci] || "" });
            if (!isOurs && ci === 0) {
              td.className = "col-id";
              td.append(el("span", { class: "id-badge" }, cell));
            } else if (sec.columns[ci]?.toLowerCase() === "held by") {
              td.className = "col-held";
              td.innerHTML = mdInline(cell);
            } else {
              td.innerHTML = mdInline(cell);
            }
            tr.append(td);
          });
          tr.append(el("td", { class: "col-st" }, el("span", { class: `status-chip ${st.cls}` }, st.label)));
          tbody.append(tr);
        }
        table.append(thead, tbody);
        art.append(el("div", { class: "table-scroll" }, table));
      }

      for (const note of sec.notes) {
        art.append(el("div", { class: `errata-callout${sec.no_errata ? " ok" : ""}`, html: mdInline(note) }));
      }

      if (sec.done_well.length) {
        const box = el("div", { class: "errata-credit" },
          el("div", { class: "credit-title" }, "Done well"),
          sec.done_well.length === 1
            ? el("p", { html: mdInline(sec.done_well[0]) })
            : el("ul", {}, ...sec.done_well.map((item) => el("li", { html: mdInline(item) }))),
        );
        art.append(box);
      }

      frag.append(art);
      activeNodes.push(art);
    }

    if (!shownSecs) {
      frag.append(el("div", { class: "doc-empty" }, "No errata entries match the current filter."));
    }
    listWrap.replaceChildren(frag);
    matchCount.textContent = state.filter === "all" && !state.query.trim()
      ? `Showing all ${sum.total_entries} entries across ${data.sections.length} sections · source: docs/errata.md`
      : `Showing ${shownRows} matching entr${shownRows === 1 ? "y" : "ies"} in ${shownSecs} section${shownSecs === 1 ? "" : "s"}`;

    io?.disconnect();
    io = new IntersectionObserver((entries) => {
      const vis = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
      if (!vis[0]) return;
      const targetId = vis[0].target.id;
      for (const b of tocMap.values()) b.classList.toggle("on", b.dataset.target === targetId);
    }, { root, rootMargin: "-12% 0px -70% 0px", threshold: 0 });
    for (const n of activeNodes) io.observe(n);
    if (activeNodes[0]) {
      for (const b of tocMap.values()) b.classList.toggle("on", b.dataset.target === activeNodes[0].id);
    }
  }

  if (searchInput) {
    searchInput.addEventListener("input", () => {
      state.query = searchInput.value;
      renderSections();
    });
  }

  const mainCol = el("div", { class: "doc-main errata-main" },
    el("header", { class: "doc-hero" },
      el("div", { class: "doc-kicker" }, "ADVERSARIAL AUDIT · REPRODUCIBLE LEDGER"),
      el("h1", {}, data.title),
      ...data.intro.map((p) => el("p", { class: "doc-lead", html: mdInline(p) })),
      el("div", { class: "doc-hero-acts" },
        el("button", { type: "button", class: "primer-try primary", onclick: () => onOpenInstrument?.() }, "Verify live in Instrument", el("span", {}, "→")),
        el("button", { type: "button", class: "primer-try subtle", onclick: () => onOpenPrimer?.() }, "Read Cyclostationarity Primer", el("span", {}, "→")),
      ),
      kpis,
    ),
    el("div", { class: "errata-toolbar" }, filterBar, matchCount),
    listWrap,
  );

  const rail = el("aside", { class: "doc-toc" },
    el("div", { class: "doc-toc-title" }, "Audited resources"),
    tocNav,
  );

  root.replaceChildren(el("div", { class: "doc-shell" }, rail, mainCol));
  renderSections();
  return { focusSearch: () => searchInput?.focus() };
}
