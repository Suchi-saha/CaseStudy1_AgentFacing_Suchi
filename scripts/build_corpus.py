"""Render the synthetic manuals and release notes from plain-text sources into PDFs.

Source:  data/manuals_src/<doc_id>.txt   (SECTION headings, PAGE_BREAK page separators)
Output:  data/manuals/<doc_id>.pdf       (paths taken from data/catalog.csv)

The PDFs are then read back with PyMuPDF during ingestion, so the PDF extraction path
is exercised exactly as it would be for real manuals.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from copilot import config  # noqa: E402

PAGE = pymupdf.paper_rect("letter")
MARGIN = 54
BODY = pymupdf.Rect(MARGIN, MARGIN, PAGE.width - MARGIN, PAGE.height - MARGIN)


def render(src: Path, out: Path) -> int:
    text = src.read_text(encoding="utf-8")
    pages = [p.strip("\n") for p in text.split("PAGE_BREAK")]
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for page_text in pages:
        if not page_text.strip():
            continue
        page = doc.new_page(width=PAGE.width, height=PAGE.height)
        rc = page.insert_textbox(BODY, page_text, fontsize=10, fontname="helv", align=0)
        if rc < 0:
            raise RuntimeError(f"{src.name}: page text overflows the page box; split the page")
    doc.set_metadata({"title": src.stem, "author": "Synthetic corpus", "subject": "Synthetic support documentation"})
    doc.save(out)
    doc.close()
    return len(pages)


def main() -> None:
    catalog = pd.read_csv(config.CATALOG_PATH, dtype=str, keep_default_na=False)
    pdf_rows = catalog[catalog["doc_type"].isin(["manual", "release_note"])]
    for row in pdf_rows.itertuples():
        src = config.MANUALS_SRC_DIR / f"{row.doc_id}.txt"
        out = config.DATA_DIR / row.file
        n = render(src, out)
        print(f"rendered {row.doc_id:<20} -> {out.relative_to(ROOT)} ({n} page blocks)")


if __name__ == "__main__":
    main()
