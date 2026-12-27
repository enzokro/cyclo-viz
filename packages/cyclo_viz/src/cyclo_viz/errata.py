"""Parse docs/errata.md into structured JSON for the live Errata page.

Single source of truth: the web view reads the repository's `docs/errata.md` directly so the
scholarly ledger and the live dashboard never drift out of sync.
"""
import functools
import os
import re
from pathlib import Path

_SHORT_NAMES = {
    "Markowski": "Markowski · libcsp",
    "Leong": "Leong · phwl",
    "PySDR": "PySDR Ch. 22",
    "Casagrande": "Casagrande Hirono",
    "Antoni, Fast_SC": "Antoni · Fast_SC",
    "Antoni, CPS_W": "Antoni · CPS_W",
    "Buzzoni": "Buzzoni · CMSfun",
    "Da Costa": "Da Costa (1996)",
    "MathWorks": "MathWorks · P25",
    "Spooner": "Spooner · CSP Blog",
    "Ours": "CycloViz (cyclo)",
    "Internal errata": "CycloViz (cyclo)",
    "CycloViz": "CycloViz (cyclo)",
}


def _errata_path() -> Path:
    here = Path(__file__).resolve()
    candidates = []
    if env_p := os.environ.get("CYCLO_ERRATA_PATH"):
        candidates.append(Path(env_p))
    candidates.extend([
        Path.cwd() / "docs" / "errata.md",
        here.parent.parent / "docs" / "errata.md",
        here.parents[4] / "docs" / "errata.md" if len(here.parents) > 4 else here.parent / "docs" / "errata.md",
        here.parent / "static" / "data" / "errata.md",
    ])
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("docs/errata.md not found (set CYCLO_ERRATA_PATH or run from repo root)")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _short(title: str) -> str:
    for prefix, name in _SHORT_NAMES.items():
        if title.startswith(prefix):
            return name
    return title


def _split_row(line: str) -> list[str]:
    # Split Markdown table cells while respecting escaped \| pipes inside cells
    inner = line.strip()
    if inner.startswith("|"):
        inner = inner[1:]
    if inner.endswith("|"):
        inner = inner[:-1]
    parts = re.split(r"(?<!\\)\|", inner)
    return [c.strip().replace(r"\|", "|") for c in parts]


def _classify_row(cells: list[str], kind: str) -> str:
    joined = " ".join(cells).lower()
    if "**open" in joined:
        return "open"
    if "**inferred from output" in joined:
        return "inferred"
    if "**read**" in joined or "**source inspection**" in joined or "**source only**" in joined:
        return "read"
    return "fixed" if kind == "ours" else "verified"


def _parse_blocks(lines: list[str], kind: str) -> dict:
    lead: list[str] = []
    columns: list[str] = []
    rows: list[dict] = []
    notes: list[str] = []
    done_well: list[str] = []

    i, n = 0, len(lines)
    seen_table = False
    in_done_well = False

    while i < n:
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue

        # Markdown table
        if line.lstrip().startswith("|") and i + 1 < n and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1]):
            columns = _split_row(line)
            i += 2
            while i < n and lines[i].lstrip().startswith("|"):
                cells = _split_row(lines[i])
                if len(cells) < len(columns):
                    cells += [""] * (len(columns) - len(cells))
                status = _classify_row(cells, kind)
                row_id = cells[0] if kind == "external" and columns and columns[0].lower() == "id" else f"CY-{len(rows) + 1:02d}"
                rows.append({"id": row_id, "cells": cells[: len(columns)], "status": status})
                i += 1
            seen_table = True
            in_done_well = False
            continue

        # Bullet list
        if line.lstrip().startswith("- "):
            while i < n and lines[i].lstrip().startswith("- "):
                item = [lines[i].lstrip()[2:].strip()]
                i += 1
                while i < n and lines[i].strip() and not lines[i].lstrip().startswith(("- ", "|", "## ")):
                    item.append(lines[i].strip())
                    i += 1
                (done_well if in_done_well else notes).append(" ".join(item))
            continue

        # Paragraph
        para_lines = [line.strip()]
        i += 1
        while i < n and lines[i].strip() and not lines[i].lstrip().startswith(("- ", "|", "## ")):
            para_lines.append(lines[i].strip())
            i += 1
        para = " ".join(para_lines)

        if para.startswith(("**Done well.**", "**Verified properties.**")):
            in_done_well = True
            prefix = "**Done well.**" if para.startswith("**Done well.**") else "**Verified properties.**"
            rest = para[len(prefix) :].strip()
            if rest:
                done_well.append(rest)
        elif in_done_well and para.startswith(("Held by", "Verified by")):
            done_well.append(para)
            in_done_well = False
        elif not seen_table and not para.startswith(("**No errata found.**", "**No discrepancies identified.**")):
            lead.append(para)
        else:
            in_done_well = False
            notes.append(para)

    return dict(lead=lead, columns=columns, rows=rows, notes=notes, done_well=done_well)


@functools.lru_cache(maxsize=4)
def _load_cached(path_str: str, mtime_ns: int) -> dict:
    text = Path(path_str).read_text(encoding="utf-8")
    lines = text.splitlines()
    title = "Estimator errata and discrete-time calibration"
    intro_lines: list[str] = []
    raw_sections: list[tuple[str, list[str]]] = []

    cur_title: str | None = None
    cur_lines: list[str] = []
    for line in lines:
        if line.startswith("# ") and cur_title is None:
            title = line[2:].strip()
        elif line.startswith("## "):
            if cur_title is not None:
                raw_sections.append((cur_title, cur_lines))
            cur_title = line[3:].strip()
            cur_lines = []
        else:
            if cur_title is None:
                intro_lines.append(line)
            else:
                cur_lines.append(line)
    if cur_title is not None:
        raw_sections.append((cur_title, cur_lines))

    intro = []
    for block in "\n".join(intro_lines).split("\n\n"):
        blk = block.strip()
        if not blk:
            continue
        if blk.startswith("- "):
            intro.append("\n".join(ln.strip() for ln in blk.splitlines() if ln.strip()))
        else:
            intro.append(blk.replace("\n", " "))
    sections = []
    for sec_title, sec_lines in raw_sections:
        kind = "ours" if sec_title.startswith(("Ours", "Internal errata", "CycloViz")) else "external"
        parsed = _parse_blocks(sec_lines, kind)
        no_errata = kind == "external" and not parsed["rows"]
        sections.append({
            "id": _slug(_short(sec_title)),
            "title": sec_title,
            "short": _short(sec_title),
            "kind": kind,
            "no_errata": no_errata,
            **parsed,
        })

    ext_rows = [r for s in sections if s["kind"] == "external" for r in s["rows"]]
    ours_rows = [r for s in sections if s["kind"] == "ours" for r in s["rows"]]
    summary = {
        "external_resources": sum(1 for s in sections if s["kind"] == "external"),
        "external_errata": len(ext_rows),
        "ours_fixed": sum(1 for r in ours_rows if r["status"] != "open"),
        "open_items": sum(1 for s in sections for r in s["rows"] if r["status"] == "open"),
        "inferred": sum(1 for s in sections for r in s["rows"] if r["status"] == "inferred"),
        "read_only": sum(1 for s in sections for r in s["rows"] if r["status"] == "read"),
        "no_errata_resources": sum(1 for s in sections if s["no_errata"]),
        "total_entries": len(ext_rows) + len(ours_rows),
    }
    return {"title": title, "intro": intro, "summary": summary, "sections": sections}


def load_errata() -> dict:
    "Return structured errata payload, automatically re-parsing if docs/errata.md changes."
    p = _errata_path()
    return _load_cached(str(p), p.stat().st_mtime_ns)
