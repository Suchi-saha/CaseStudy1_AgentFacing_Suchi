"""Document loading, text extraction, metadata attachment and source-aware chunking.

Source-aware rules (see docs/hyperparameters.md, "Chunking"):
- Manuals / release notes (PDF): chunks follow SECTION boundaries; procedure steps
  ("1. ...") and error-code headers ("E102 ...") start new blocks and are never split
  across chunks unless a single block exceeds CHUNK_MAX_CHARS.
- Knowledge-base articles (Markdown): chunks follow "## " section headers; paragraphs
  are the blocks.
- Historical tickets (CSV): one ticket = one chunk when it fits; otherwise blocks are
  Problem / Diagnostics / Resolution fields.
Every chunk carries a contextual header "[doc_id] title | section | product version"
so that the product identifier and error code are present in the embedded text.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import pymupdf

from . import config

REQUIRED_CATALOG_COLUMNS = [
    "doc_id", "title", "doc_type", "product", "product_version", "published_date",
    "revised_date", "source_ref", "access_tier", "status", "supersedes",
    "superseded_by", "conflict_group", "file",
]
CHUNK_META_FIELDS = [
    "doc_id", "title", "doc_type", "product", "product_version", "published_date",
    "revised_date", "source_ref", "access_tier", "status", "superseded_by",
    "conflict_group", "section", "pages",
]

SECTION_RE = re.compile(r"^SECTION\s+(\d+):\s*(.+)$")
STEP_RE = re.compile(r"^\d+\.\s")
CODE_HEADER_RE = re.compile(r"^(E\d{3}\b|E-0x[0-9A-Fa-f]+\b)")
MD_H2_RE = re.compile(r"^##\s+(.+)$")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str          # text used for embedding and BM25 (includes contextual header)
    body: str          # chunk body without the header (what is shown as the source text)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ catalog
def load_catalog(path: Path = config.CATALOG_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in REQUIRED_CATALOG_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"catalog is missing columns: {missing}")
    if df["doc_id"].duplicated().any():
        raise ValueError("catalog contains duplicate doc_id values")
    return df


def load_tickets(path: Path = config.TICKETS_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df["ticket_id"].duplicated().any():
        raise ValueError("tickets.csv contains duplicate ticket_id values")
    return df.set_index("ticket_id", drop=False)


# ------------------------------------------------------------------ extraction
def extract_pdf_pages(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text)] using PyMuPDF."""
    with pymupdf.open(path) as pdf:
        return [(i + 1, page.get_text("text")) for i, page in enumerate(pdf)]


def parse_pdf_sections(pages: list[tuple[int, str]]) -> list[dict]:
    """Group extracted PDF lines into sections of (text, page) blocks."""
    sections: list[dict] = []
    current = {"section": "Front matter", "number": "", "blocks": []}
    for page_no, raw in pages:
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            m = SECTION_RE.match(line)
            if m:
                if current["blocks"]:
                    sections.append(current)
                current = {"section": m.group(2).strip(), "number": m.group(1), "blocks": []}
                continue
            starts_block = bool(STEP_RE.match(line) or CODE_HEADER_RE.match(line))
            if current["blocks"] and not starts_block:
                text, page = current["blocks"][-1]
                current["blocks"][-1] = (f"{text}\n{line}", page)
            else:
                current["blocks"].append((line, page_no))
    if current["blocks"]:
        sections.append(current)
    return sections


def parse_markdown_sections(text: str) -> list[dict]:
    """Split a KB article on '## ' headers; paragraphs (blank-line separated) are blocks."""
    sections: list[dict] = []
    current = {"section": "Overview", "blocks": []}
    paragraph: list[str] = []

    def flush():
        if paragraph:
            current["blocks"].append((" ".join(paragraph).strip(), None))
            paragraph.clear()

    for raw in text.splitlines():
        line = raw.rstrip()
        m = MD_H2_RE.match(line)
        if m:
            flush()
            if current["blocks"]:
                sections.append(current)
            current = {"section": m.group(1).strip(), "blocks": []}
        elif line.startswith("# "):
            continue  # article title is carried in metadata
        elif not line.strip():
            flush()
        else:
            if line.lstrip().startswith(("- ", "* ")) or STEP_RE.match(line.strip()):
                flush()
            paragraph.append(line.strip())
    flush()
    if current["blocks"]:
        sections.append(current)
    return sections


# ------------------------------------------------------------------ chunking
def _hard_split(text: str, max_chars: int, overlap: int) -> list[str]:
    pieces, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            cut = text.rfind(" ", start + max_chars // 2, end)
            if cut > start:
                end = cut
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def pack_blocks(blocks: list[tuple[str, int | None]], max_chars: int | None = None,
                overlap: int | None = None) -> list[tuple[str, list[int]]]:
    """Greedily pack whole blocks into chunks <= max_chars; only oversized blocks are split."""
    max_chars = config.CHUNK_MAX_CHARS if max_chars is None else max_chars
    overlap = config.CHUNK_OVERLAP_CHARS if overlap is None else overlap
    out: list[tuple[str, list[int]]] = []
    cur_text, cur_pages = "", []

    def page_list(p):
        return [p] if p is not None else []

    for text, page in blocks:
        if len(text) > max_chars:
            if cur_text:
                out.append((cur_text, cur_pages))
                cur_text, cur_pages = "", []
            for piece in _hard_split(text, max_chars, overlap):
                out.append((piece, page_list(page)))
            continue
        if cur_text and len(cur_text) + 2 + len(text) > max_chars:
            out.append((cur_text, cur_pages))
            cur_text, cur_pages = text, page_list(page)
        else:
            cur_text = f"{cur_text}\n\n{text}" if cur_text else text
            cur_pages = sorted(set(cur_pages + page_list(page)))
    if cur_text:
        out.append((cur_text, cur_pages))
    return out


def _format_pages(pages: list[int]) -> str:
    if not pages:
        return ""
    return str(pages[0]) if len(pages) == 1 else f"{min(pages)}-{max(pages)}"


def _make_chunks(row: dict, sections: list[dict], max_chars: int | None = None) -> list[Chunk]:
    chunks: list[Chunk] = []
    n = 0
    for section in sections:
        for body, pages in pack_blocks(section["blocks"], max_chars):
            n += 1
            header = (f"[{row['doc_id']}] {row['title']} | {section['section']} | "
                      f"{row['product']} {row['product_version']}")
            meta = {k: row.get(k, "") for k in CHUNK_META_FIELDS if k in row}
            meta["section"] = section["section"]
            meta["section_number"] = section.get("number", "")
            meta["pages"] = _format_pages(pages)
            chunks.append(Chunk(
                chunk_id=f"{row['doc_id']}#{n:02d}",
                doc_id=row["doc_id"],
                text=f"{header}\n{body}",
                body=body,
                metadata=meta,
            ))
    return chunks


def build_chunks(catalog: pd.DataFrame | None = None, data_dir: Path = config.DATA_DIR,
                 max_chars: int | None = None) -> list[Chunk]:
    """Load every catalogued document, extract text and return source-aware chunks."""
    catalog = load_catalog() if catalog is None else catalog
    tickets = None
    chunks: list[Chunk] = []
    for row in catalog.to_dict("records"):
        doc_type = row["doc_type"]
        path = data_dir / row["file"]
        if doc_type in ("manual", "release_note"):
            if not path.exists():
                raise FileNotFoundError(f"{row['doc_id']}: PDF not found at {path}. Run scripts/build_corpus.py.")
            sections = parse_pdf_sections(extract_pdf_pages(path))
        elif doc_type == "kb":
            sections = parse_markdown_sections(path.read_text(encoding="utf-8"))
        elif doc_type == "ticket":
            if tickets is None:
                tickets = load_tickets(data_dir / "tickets" / "tickets.csv")
            t = tickets.loc[row["doc_id"]]
            blocks = [(f"Problem: {t['problem']}", None),
                      (f"Diagnostics: {t['diagnostics']}", None),
                      (f"Resolution: {t['resolution']}", None)]
            sections = [{"section": f"Ticket {t['error_code']}", "blocks": blocks}]
            row = {**row, "product_version": t["product_version"]}
        else:
            raise ValueError(f"unknown doc_type {doc_type!r} for {row['doc_id']}")
        chunks.extend(_make_chunks(row, sections, max_chars))
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk ids generated")
    return chunks
