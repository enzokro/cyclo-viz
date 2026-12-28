// Errata appendix — rendered from /api/errata (docs/errata.md) in a 3-column publication layout.
import { $, bindDocScrollSpy, bindScrollFade, centerTocChip, el, isContainerScrollable, scrollContainerTo } from "./util.js";

function esc(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function mdInline(raw) {
  if (!raw) return "";
  const tokens = [];
  const hold = (html) => { tokens.push(html); return `\u0000${tokens.length - 1}\u0000`; };
  let s = String(raw);
  s = s.replace(/`([^`]+)`/g, (_, c) => hold(`<code>${esc(c)}</code>`));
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

function formatChipHtml(name) {
  return esc(name).replace(/::/g, "::<wbr>").replace(/_/g, "_<wbr>");
}

// Split a verification cell ("`test_a::b`, `test_c`") into discrete wrapping test chips
function parseTestChips(raw) {
  if (!raw) return [];
  const trimmed = String(raw).trim();
  if (!trimmed || trimmed === "—" || trimmed === "-") return [];
  const matches = [...trimmed.matchAll(/`([^`]+)`/g)].map((m) => m[1].trim()).filter(Boolean);
  if (matches.length) return matches;
  return trimmed.split(/\s*,\s*/).map((t) => t.trim()).filter((t) => t && t !== "—");
}

// Extract trailing (`test_...`) citations from an internal resolution cell so they render as clean chips
function splitTrailingTests(raw) {
  if (!raw) return { prose: "", tests: [] };
  const s = String(raw).trim();
  const m = s.match(/^(.*?)\s*\(((?:`[^`]+`(?:,\s*)?)+)\)\s*$/);
  if (!m) return { prose: s, tests: [] };
  return { prose: m[1].trim(), tests: parseTestChips(m[2]) };
}

const REPO_BLOB = "https://github.com/enzokro/cyclo-viz/blob/main";
const VALIDATION_MODS = new Set(["test_field", "test_antoni", "test_dacosta", "test_spooner"]);

function testChipHref(name) {
  const clean = String(name || "").trim();
  if (!clean) return null;
  if (clean.startsWith("tests/") || clean.startsWith("validation/")) {
    const filePath = clean.split("::")[0];
    return `${REPO_BLOB}/${filePath}`;
  }
  const mod = clean.split("::")[0].replace(/\.py$/, "");
  if (!mod.startsWith("test_")) return null;
  const dir = VALIDATION_MODS.has(mod) ? "validation" : "tests";
  return `${REPO_BLOB}/${dir}/${mod}.py`;
}

function renderTestChip(name) {
  const href = testChipHref(name);
  if (href) {
    return el("a", {
      class: "er-test-chip link",
      href,
      target: "_blank",
      rel: "noopener noreferrer",
      title: `Open ${name} on GitHub`,
      html: formatChipHtml(name),
    });
  }
  return el("code", { class: "er-test-chip", html: formatChipHtml(name) });
}

function cleanEffectText(raw) {
  if (!raw) return "";
  const s = String(raw).trim();
  if (/^\*\*source (?:only|inspection)\*\*$/i.test(s)) return "Inspected in source; not executed.";
  return s
    .replace(/^\*\*source (?:only|inspection)\*\*\s*/i, "Inspected in source ")
    .replace(/^\*\*inferred from output\*\*:\s*/i, "Inferred from output: ");
}

export async function initErrataPage(root, { onJumpSection } = {}) {
  let data;
  try {
    const r = await fetch("/api/errata");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    data = await r.json();
  } catch (e) {
    root.replaceChildren(el("div", { class: "doc-empty" }, `Could not load errata appendix: ${e.message}`));
    return null;
  }

  const sum = data.summary;
  const countEl = $("#errata-count");
  if (countEl) countEl.textContent = `${sum.total_entries}`;

  const state = { filter: "all", query: "", targeted: null };
  const searchInput = el("input", {
    type: "search", id: "errata-search", class: "errata-search",
    placeholder: "Filter ID, source, or test…", "aria-label": "Filter errata",
  });
  const searchKbd = el("kbd", {}, "/");
  const clearBtn = el("button", {
    type: "button", class: "errata-clear", "aria-label": "Clear filter", title: "Clear filter", hidden: true,
    onclick: () => {
      state.query = "";
      searchInput.value = "";
      syncSearchChrome();
      renderSections();
      if (!window.matchMedia?.("(pointer: coarse)").matches) searchInput.focus();
    },
  }, "×");
  const syncSearchChrome = () => {
    const hasQ = Boolean(searchInput.value.trim());
    clearBtn.hidden = !hasQ;
    searchKbd.hidden = hasQ;
  };
  const searchWrap = el("div", { class: "errata-search-wrap" },
    el("svg", { viewBox: "0 0 16 16", "aria-hidden": "true", html: '<circle cx="7" cy="7" r="4.5"/><path d="m10.5 10.5 3 3"/>' }),
    searchInput,
    clearBtn,
    searchKbd,
  );

  const tocNav = el("nav", { class: "doc-toc-list", "aria-label": "References" });
  const tocMap = new Map();
  for (const sec of data.sections) {
    const badge = sec.no_errata
      ? el("span", { class: "toc-badge ok" }, "0")
      : el("span", { class: `toc-badge${sec.kind === "ours" ? " ours" : ""}` }, `${sec.rows.length}`);
    const targetId = `er-${sec.id}`;
    const btn = el("button", {
      type: "button", class: "toc-link errata-toc-link", "data-target": targetId,
      onclick: () => {
        state.targeted = null;
        if (!document.getElementById(targetId) && (state.filter !== "all" || state.query)) {
          state.filter = "all";
          state.query = "";
          if (searchInput) { searchInput.value = ""; syncSearchChrome(); }
          syncFilters();
          renderSections();
        } else {
          listWrap.querySelectorAll(".er-row.is-targeted").forEach((r) => r.classList.remove("is-targeted"));
        }
        if (onJumpSection) onJumpSection(targetId);
        else scrollContainerTo(root, document.getElementById(targetId));
      },
    }, el("span", { class: "toc-lbl" }, sec.short), badge);
    tocMap.set(sec.id, btn);
    tocNav.append(btn);
  }

  const oursTotal = sum.total_entries - sum.external_errata;
  const FILTERS = [
    ["all", "All", sum.total_entries],
    ["external", "External", sum.external_errata],
    ["ours", "CycloViz", oursTotal],
    ...(sum.inferred ? [["inferred", "Inferred", sum.inferred]] : []),
    ["open", "Open", sum.open_items],
    ["read", "Source only", sum.read_only],
  ];

  const filterBar = el("div", { class: "errata-filters", role: "tablist", "aria-label": "Filter entries" });
  const filterBtns = {};
  for (const [id, label, cnt] of FILTERS) {
    const b = el("button", {
      type: "button", class: `ef-pill${id === "all" ? " on" : ""}`,
      onclick: () => { state.filter = id; syncFilters(); renderSections(); },
    }, label, el("span", { class: "ef-cnt" }, `${cnt}`));
    filterBtns[id] = b;
    filterBar.append(b);
  }
  const syncFilters = () => {
    for (const [id, b] of Object.entries(filterBtns)) b.classList.toggle("on", state.filter === id);
  };

  const listWrap = el("div", { class: "errata-sections" });
  const matchCount = el("div", { class: "errata-match-info" });

  function rowMatches(sec, row) {
    if (state.filter === "external" && sec.kind !== "external") return false;
    if (state.filter === "ours" && sec.kind !== "ours") return false;
    if (state.filter === "inferred" && row.status !== "inferred") return false;
    if (state.filter === "open" && row.status !== "open") return false;
    if (state.filter === "read" && row.status !== "read") return false;
    const q = state.query.trim().toLowerCase();
    if (!q) return true;
    const hay = `${sec.title} ${sec.short} ${row.id} ${row.cells.join(" ")}`.toLowerCase();
    return q.split(/\s+/).every((tok) => hay.includes(tok));
  }

  let spy = null;
  let currentNodes = [];

  const setActiveToc = (targetId) => {
    for (const b of tocMap.values()) {
      const on = b.dataset.target === targetId;
      b.classList.toggle("on", on);
      if (on) centerTocChip(b);
    }
  };

  function renderRow(sec, row) {
    const isOurs = sec.kind === "ours";
    const cols = sec.columns.map((c) => c.toLowerCase());
    const isTargeted = state.targeted && state.targeted.toLowerCase() === row.id.toLowerCase();
    const tr = el("tr", {
      class: `er-row row-${row.status}${isTargeted ? " is-targeted" : ""}`,
      id: `er-id-${row.id.toLowerCase()}`,
      "data-entry-id": row.id,
    });

    // Column 1: ID anchor + optional exception tag (only for "open", "inferred", or "read")
    const idAnchor = el("a", {
      class: "id-badge id-anchor",
      href: `/errata/${encodeURIComponent(row.id)}`,
      title: `Link to ${row.id}`,
      onclick: (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
        e.preventDefault();
        if (onJumpSection) onJumpSection(row.id);
        else focusTarget(row.id, { smooth: true });
      },
    }, row.id);
    const tdId = el("td", { class: "er-id-col" }, idAnchor);
    if (row.status === "open") {
      tdId.append(el("span", { class: "er-subtag open" }, "open"));
    } else if (row.status === "inferred") {
      tdId.append(el("span", { class: "er-subtag inferred" }, "inferred"));
    } else if (row.status === "read") {
      tdId.append(el("span", { class: "er-subtag read" }, "source"));
    }

    // Column 2: Source location / context header + discrepancy prose
    const tdFind = el("td", { class: "er-find-col" });
    // Column 3: Measured effect / resolution + unbroken verification test pills
    const tdEff = el("td", { class: "er-eff-col" });

    if (isOurs) {
      const [ctxRaw, findRaw, resRaw] = row.cells;
      if (ctxRaw && ctxRaw !== "—") {
        tdFind.append(el("div", { class: "er-origin", html: mdInline(ctxRaw) }));
      }
      tdFind.append(el("div", { class: "er-body", html: mdInline(findRaw || "") }));

      const { prose, tests } = splitTrailingTests(resRaw || "");
      if (prose && prose !== "—") {
        tdEff.append(el("div", { class: "er-effect", html: mdInline(prose) }));
      } else {
        tdEff.append(el("div", { class: "er-effect muted" }, "Pending online capture check."));
      }
      if (tests.length) {
        tdEff.append(el("div", { class: "er-tests" }, ...tests.map((t) => renderTestChip(t))));
      }
    } else {
      const hasLoc = cols[1] === "where" || cols[1] === "location";
      const locRaw = hasLoc ? row.cells[1] : "";
      const findRaw = hasLoc ? row.cells[2] : row.cells[1];
      const effRaw = hasLoc ? row.cells[3] : row.cells[2];
      const verRaw = hasLoc ? row.cells[4] : row.cells[3];

      if (locRaw && locRaw !== "—") {
        tdFind.append(el("div", { class: "er-loc", html: mdInline(locRaw) }));
      }
      tdFind.append(el("div", { class: "er-body", html: mdInline(findRaw || "") }));

      const effClean = cleanEffectText(effRaw);
      if (effClean) {
        tdEff.append(el("div", {
          class: `er-effect${row.status === "read" && effClean.startsWith("Inspected") ? " muted" : ""}`,
          html: mdInline(effClean),
        }));
      }
      const chips = parseTestChips(verRaw);
      if (chips.length) {
        tdEff.append(el("div", { class: "er-tests" }, ...chips.map((t) => renderTestChip(t))));
      }
    }

    tr.append(tdId, tdFind, tdEff);
    return tr;
  }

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
        ? el("span", { class: "sec-pill ok" }, "0 discrepancies")
        : el("span", { class: `sec-pill${sec.kind === "ours" ? " ours" : ""}` },
            `${filteredRows.length} ${filteredRows.length === 1 ? "entry" : "entries"}`);

      const art = el("article", { class: `errata-sec${sec.kind === "ours" ? " is-ours" : ""}`, id: `er-${sec.id}` },
        el("div", { class: "errata-sec-head" },
          el("h2", { html: mdInline(sec.title) }),
          secBadge,
        ),
        ...sec.lead.map((p) => el("p", { class: "errata-lead", html: mdInline(p) })),
      );

      if (filteredRows.length) {
        const isOurs = sec.kind === "ours";
        const table = el("table", { class: `errata-table er-tbl${isOurs ? " ours-tbl" : ""}` });
        const thead = el("thead", {}, el("tr", {},
          el("th", { class: "er-id-col" }, "ID"),
          el("th", { class: "er-find-col" }, isOurs ? "Context & defect" : "Source & discrepancy"),
          el("th", { class: "er-eff-col" }, isOurs ? "Resolution & test" : "Measured effect & test"),
        ));
        const tbody = el("tbody", {}, ...filteredRows.map((row) => renderRow(sec, row)));
        table.append(thead, tbody);
        art.append(el("div", { class: "table-scroll" }, table));
      }

      for (const note of sec.notes) {
        art.append(el("div", { class: `errata-callout${sec.no_errata ? " ok" : ""}`, html: mdInline(note) }));
      }

      if (sec.done_well.length) {
        const box = el("div", { class: "errata-credit" },
          el("div", { class: "credit-title" }, "Verified properties"),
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
      frag.append(el("div", { class: "doc-empty" },
        el("div", {}, "No entries match the current filter."),
        el("button", {
          type: "button", class: "primer-try subtle", style: { marginTop: "10px" },
          onclick: () => {
            state.filter = "all";
            state.query = "";
            searchInput.value = "";
            syncSearchChrome();
            syncFilters();
            renderSections();
          },
        }, "Reset filters"),
      ));
    }
    listWrap.replaceChildren(frag);
    matchCount.textContent = state.filter === "all" && !state.query.trim()
      ? `${sum.total_entries} entries · ${data.sections.length} sections`
      : `${shownRows} of ${sum.total_entries} entries`;

    currentNodes = activeNodes;
    if (!spy) spy = bindDocScrollSpy(root, () => currentNodes, setActiveToc);
    else spy.refresh();
    if (activeNodes[0]) setActiveToc(activeNodes[0].id);
    if (isContainerScrollable(root)) {
      if (root.scrollTop > 0 && root.scrollTop + root.clientHeight > root.scrollHeight + 4) root.scrollTop = 0;
    } else if (!root.hidden && window.scrollY > 0 && window.scrollY + window.innerHeight > document.documentElement.scrollHeight + 4) {
      window.scrollTo(0, 0);
    }
  }

  if (searchInput) {
    searchInput.addEventListener("input", () => {
      state.query = searchInput.value;
      syncSearchChrome();
      renderSections();
    });
  }

  const docFooter = el("footer", { class: "doc-footer" },
    el("span", {}, "CycloViz v0.2.0 · MIT License · "),
    el("a", { href: "https://enzokro.dev", target: "_blank", rel: "noopener noreferrer" }, "Chris Kroenke"),
    el("span", {}, " · "),
    el("a", { href: "https://github.com/enzokro/cyclo-viz", target: "_blank", rel: "noopener noreferrer" }, "github.com/enzokro/cyclo-viz"),
    el("span", {}, " · "),
    el("a", { href: "https://github.com/enzokro/cyclo-viz/blob/main/docs/errata.md", target: "_blank", rel: "noopener noreferrer" }, "docs/errata.md"),
  );

  const renderIntroBlock = (blk) => {
    if (blk.startsWith("- ")) {
      const items = blk.split("\n").map((ln) => ln.replace(/^-\s+/, "").trim()).filter(Boolean);
      return el("ul", { class: "doc-lead-list" }, ...items.map((it) => el("li", { html: mdInline(it) })));
    }
    return el("p", { class: "doc-lead", html: mdInline(blk) });
  };

  const mainCol = el("div", { class: "doc-main errata-main" },
    el("header", { class: "doc-hero" },
      el("h1", {}, data.title),
      ...data.intro.map(renderIntroBlock),
    ),
    el("div", { class: "errata-toolbar" },
      filterBar,
      el("div", { class: "errata-toolbar-right" }, searchWrap, matchCount),
    ),
    listWrap,
    docFooter,
  );

  const rail = el("aside", { class: "doc-toc" },
    el("div", { class: "doc-toc-title" }, "References"),
    tocNav,
  );

  function focusTarget(rawTarget, { smooth = false, scroll = true } = {}) {
    listWrap.querySelectorAll(".er-row.is-targeted").forEach((r) => r.classList.remove("is-targeted"));
    if (!rawTarget) {
      state.targeted = null;
      return null;
    }
    let clean = String(rawTarget).trim();
    try { clean = decodeURIComponent(clean); } catch { /* ignore malformed escape */ }
    const low = clean.toLowerCase();

    // 1. Match individual errata entry ID (e.g. "DC-1", "dc-1", "er-id-dc-1", "CY-01")
    const bareId = low.startsWith("er-id-") ? low.slice(6) : low;
    for (const sec of data.sections) {
      const matched = sec.rows.find((r) => r.id.toLowerCase() === bareId);
      if (matched) {
        const domId = `er-id-${matched.id.toLowerCase()}`;
        state.targeted = matched.id;
        let tr = document.getElementById(domId);
        if (!tr && (state.filter !== "all" || state.query)) {
          state.filter = "all";
          state.query = "";
          if (searchInput) { searchInput.value = ""; syncSearchChrome(); }
          syncFilters();
          renderSections();
          tr = document.getElementById(domId);
        }
        if (tr) {
          tr.classList.add("is-targeted");
          const top = scroll ? scrollContainerTo(root, tr, { smooth, offset: 76 }) : null;
          setActiveToc(`er-${sec.id}`);
          return { kind: "entry", id: matched.id, sectionId: `er-${sec.id}`, top };
        }
      }
    }

    // 2. Match section ID (e.g. "er-da-costa-1996" or "da-costa-1996")
    const bareSec = low.startsWith("er-") ? low.slice(3) : low;
    const sec = data.sections.find((s) => s.id.toLowerCase() === bareSec);
    if (sec) {
      state.targeted = null;
      const domId = `er-${sec.id}`;
      let art = document.getElementById(domId);
      if (!art && (state.filter !== "all" || state.query)) {
        state.filter = "all";
        state.query = "";
        if (searchInput) { searchInput.value = ""; syncSearchChrome(); }
        syncFilters();
        renderSections();
        art = document.getElementById(domId);
      }
      if (art) {
        const top = scroll ? scrollContainerTo(root, art, { smooth }) : null;
        setActiveToc(domId);
        return { kind: "section", id: domId, top };
      }
    }

    state.targeted = null;
    return null;
  }

  root.replaceChildren(el("div", { class: "doc-shell" }, rail, mainCol));
  bindScrollFade(tocNav);
  renderSections();
  return {
    focusSearch: () => {
      if (!searchInput) return;
      scrollContainerTo(root, searchInput, { smooth: true, offset: 24 });
      requestAnimationFrame(() => searchInput.focus({ preventScroll: true }));
    },
    focusTarget,
  };
}
