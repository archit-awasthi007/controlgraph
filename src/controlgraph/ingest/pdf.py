"""PDF -> logical lines with page numbers.

Problems handled here (all of them show up in real vendor manuals):
1. Running headers/footers ("Manual XYZ | Page 12") pollute every chunk and
   inflate BM25 scores for unrelated queries -> removed by frequency analysis.
2. Hyphenated line breaks ("insula-\\ntion") -> re-joined.
3. Visual line wrapping splits one sentence into several lines -> lines are
   merged back into logical lines unless the next line starts a new structural
   element (fault header, "Cause:", "Step 2:", numbered heading ...).
4. Entries that cross a page break -> we keep a page number per line instead of
   chunking per page, so a fault entry stays in one chunk but still cites pages.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pymupdf

from .models import Line, Manual

STRUCTURAL = re.compile(
    r"^("
    r"(Cause|Action|Severity|Description|NOTE|Note|Warning|WARNING)\s*:"
    r"|Step\s+\d+\s*:"
    r"|F\d{2,5}\b"
    r"|PR-\d{2}\b"
    r"|P\d{1,2}\.\d{2}\b"
    r"|\d+(\.\d+)*\s+[A-Z]"
    r"|[-*•]\s"
    r")"
)
HEADING = re.compile(r"^(\d+(\.\d+)*\s+[A-Z]|F\d{2,5}\s+\S|PR-\d{2}\s+\S)")
FAMILY_RE =re.compile(r"\b([A-Z]{1,5}-?\d{2,4}[A-Z]?)\b")


def _digit_norm(s: str) -> str:
    return re.sub(r"\d+", "#", s.strip().lower())


def _raw_pages(path: Path) -> list[list[str]]:
    with pymupdf.open(path) as doc:
        return [
            [l.rstrip() for l in page.get_text("text", sort=True).splitlines() if l.strip()]
            for page in doc
        ]


def _strip_running_lines(pages: list[list[str]], min_share: float = 0.6, zone: int = 2) -> list[list[str]]:
    """Drop lines that repeat in the header/footer zone of most pages.

    Only the first/last `zone` lines of a page are candidates: body sentences such
    as the standard "wait 5 minutes" safety step repeat on many pages too and
    must survive.
    """
    if len(pages) < 3:
        return pages
    counts: Counter[str] = Counter()
    for page in pages:
        for key in {_digit_norm(l) for l in page[:zone] + page[-zone:]}:
            counts[key] += 1
    running = {k for k, c in counts.items() if c / len(pages) >= min_share}
    cleaned = []
    for page in pages:
        n = len(page)
        cleaned.append([
            l for i, l in enumerate(page)
            if not ((i < zone or i >= n - zone) and _digit_norm(l) in running)
        ])
    return cleaned


def _is_heading(text: str) -> bool:
    return len(text) <= 80 and bool(HEADING.match(text)) and not text.endswith(".")


def _logical_lines(pages: list[list[str]]) -> list[Line]:
    out: list[Line] = []
    for pno, page in enumerate(pages, start=1):
        for raw in page:
            text = raw.strip()
            if out and out[-1].text.endswith("-") and text[:1].islower():
                out[-1].text = out[-1].text[:-1] + text            # de-hyphenate
                continue
            prev = out[-1].text if out else ""
            continuation = (
                out
                and not STRUCTURAL.match(text)
                and not _is_heading(prev)                           # headings never absorb body text
                and not re.search(r"[.:!?]$", prev)
            )
            if continuation:
                out[-1].text = f"{prev} {text}"
            else:
                out.append(Line(page=pno, text=text))
    return out


def parse_pdf(path: str | Path, family: str | None = None, manual_id: str | None = None) -> Manual:
    path = Path(path)
    with pymupdf.open(path) as doc:
        meta = doc.metadata or {}
    pages = _strip_running_lines(_raw_pages(path))
    lines = _logical_lines(pages)
    title = meta.get("title") or (lines[0].text if lines else path.stem)
    if not family:
        family = meta.get("subject") or ""
        if not family:
            m = FAMILY_RE.search(title)
            family = m.group(1) if m else path.stem.upper()
    return Manual(
        id=manual_id or re.sub(r"[^a-z0-9]+", "", path.stem.lower()),
        title=title,
        family=family,
        source=str(path),
        lines=lines,
    )
