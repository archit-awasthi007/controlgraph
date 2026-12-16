"""Structure-aware chunking with page-level provenance.

Fixed-size chunking (e.g. 512 tokens) cuts fault entries in half: the cause ends
up in one chunk and its corrective action in the next. Troubleshooting manuals
have a strong, regular structure, so we chunk on it instead:

  * every fault entry (F0001 ...) is one chunk,
  * every maintenance procedure (PR-03 ...) is one chunk,
  * other numbered sections are chunks, split with line overlap if too long.

Every chunk gets a context header ("[XD-200 | 6 Fault List > F0001 Overcurrent]")
so a chunk retrieved in isolation still says which product and section it is
from. This is the same idea as "contextual chunk headers" / contextual retrieval.
"""
from __future__ import annotations

import hashlib
import re

from ..tokens import count_tokens
from .models import Chunk, Line, Manual

SECTION_RE = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z].{2,80})$")
FAULT_RE = re.compile(r"^(F\d{2,5})\s+(.{3,80})$")
PROC_RE = re.compile(r"^(PR-\d{2})\s+(.{3,80})$")


def _heading(line: str) -> tuple[str, str] | None:
    if FAULT_RE.match(line):
        return "fault", line
    if PROC_RE.match(line):
        return "procedure", line
    m = SECTION_RE.match(line)
    if m and not line.rstrip().endswith("."):
        return "section", line
    return None


def _make_id(manual_id: str, idx: int, text: str) -> str:
    return f"{manual_id}-{idx:03d}-{hashlib.sha1(text.encode()).hexdigest()[:6]}"


def chunk_manual(manual: Manual, max_tokens: int = 350, overlap_lines: int = 1) -> list[Chunk]:
    sections: list[tuple[str, str, list[Line]]] = []   # (kind, breadcrumb, lines)
    top_section = ""
    cur_kind, cur_title, cur_lines = "section", "Front matter", []

    for line in manual.lines:
        h = _heading(line.text)
        if h:
            if cur_lines:
                sections.append((cur_kind, cur_title, cur_lines))
            kind, title = h
            if kind == "section":
                top_section = title
                cur_title = title
            else:
                cur_title = f"{top_section} > {title}" if top_section else title
            cur_kind, cur_lines = kind, [line]
        else:
            cur_lines.append(line)
    if cur_lines:
        sections.append((cur_kind, cur_title, cur_lines))

    chunks: list[Chunk] = []
    for kind, title, lines in sections:
        if len(lines) == 1 and _heading(lines[0].text):
            continue                                    # bare heading, e.g. "6 Fault List"
        header = f"[{manual.family} | {title}]"
        windows: list[list[Line]] = []
        cur: list[Line] = []
        for ln in lines:
            if cur and count_tokens("\n".join(l.text for l in cur + [ln])) > max_tokens:
                windows.append(cur)
                cur = cur[-overlap_lines:] if overlap_lines else []
            cur.append(ln)
        if cur:
            windows.append(cur)
        for win in windows:
            body = "\n".join(l.text for l in win)
            text = f"{header}\n{body}"
            chunks.append(
                Chunk(
                    id=_make_id(manual.id, len(chunks), text),
                    manual_id=manual.id,
                    family=manual.family,
                    section=title,
                    kind=kind,
                    page_start=win[0].page,
                    page_end=win[-1].page,
                    text=text,
                )
            )
    return chunks
