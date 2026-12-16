"""Render the fictional ExampleDrive manuals in data/source/*.txt into real PDFs.

Why PDFs instead of feeding the text directly? Real drive manuals arrive as PDFs
with running headers/footers, page breaks in the middle of fault entries and
wrapped lines. Rendering our demo corpus the same way means the ingestion code
is exercised against the same problems it will meet on vendor manuals.

Usage:  python scripts/make_sample_manuals.py [--src data/source] [--out data/manuals]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pymupdf

PAGE_W, PAGE_H = 595, 842          # A4 in points
MARGIN_X, TOP, BOTTOM = 56, 80, 780
FONT, BOLD, SIZE, LEAD = "helv", "hebo", 10, 14
HEADING = re.compile(r"^(\d+(\.\d+)*\s+[A-Z]|F\d{4}\s|PR-\d{2}\s)")


def wrap(text: str, width: float, font: str, size: float) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if pymupdf.get_text_length(trial, fontname=font, fontsize=size) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def render(src: Path, out_dir: Path) -> Path:
    raw = src.read_text(encoding="utf-8").splitlines()
    meta = {k: v for k, v in (l[1:].split(" ", 1) for l in raw if l.startswith("#"))}
    body = [l for l in raw if not l.startswith("#")]

    doc = pymupdf.open()
    doc.set_metadata({"title": meta["TITLE"], "subject": meta["FAMILY"], "keywords": meta["DOC"]})
    page, y, page_no = None, BOTTOM + 1, 0

    def new_page():
        nonlocal page, y, page_no
        page_no += 1
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        # Running header/footer: repeated on every page, removed again by the parser.
        page.insert_text((MARGIN_X, 40), f"{meta['TITLE']}  |  {meta['DOC']}", fontname=FONT, fontsize=8)
        page.insert_text((MARGIN_X, 815), f"ExampleDrive confidential demo data - Page {page_no}", fontname=FONT, fontsize=8)
        y = TOP

    new_page()
    page.insert_text((MARGIN_X, y), meta["TITLE"], fontname=BOLD, fontsize=16)
    y += 30
    for line in body:
        if not line.strip():
            y += LEAD / 2
            continue
        is_head = bool(HEADING.match(line))
        if is_head and y > BOTTOM - 4 * LEAD:   # avoid orphan headings, like a real typesetter
            new_page()
        font = BOLD if is_head else FONT
        for wl in wrap(line, PAGE_W - 2 * MARGIN_X, font, SIZE):
            if y > BOTTOM:
                new_page()
            page.insert_text((MARGIN_X, y), wl, fontname=font, fontsize=SIZE)
            y += LEAD
        if is_head:
            y += 2

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{src.stem}.pdf"
    doc.save(out)
    print(f"wrote {out} ({page_no} pages)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/source")
    ap.add_argument("--out", default="data/manuals")
    args = ap.parse_args()
    for f in sorted(Path(args.src).glob("*.txt")):
        render(f, Path(args.out))


if __name__ == "__main__":
    main()
