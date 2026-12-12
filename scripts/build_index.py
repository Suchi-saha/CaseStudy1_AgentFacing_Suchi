"""Ingest the corpus, print a summary and build the persistent ChromaDB + BM25 index.

Usage:  python scripts/build_index.py
Run scripts/build_corpus.py first if the PDFs under data/manuals/ are missing.
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from copilot import config  # noqa: E402
from copilot.corpus import build_chunks  # noqa: E402
from copilot.index import CorpusIndex  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    chunks = build_chunks()
    by_type = Counter(c.metadata["doc_type"] for c in chunks)
    docs = {c.doc_id for c in chunks}
    print(f"ingested {len(docs)} documents into {len(chunks)} chunks: {dict(by_type)}")
    index = CorpusIndex(config.INDEX_DIR)
    index.build(chunks)
    print(f"embedding model: {config.EMBEDDING_MODEL}")
    print(f"index written to {config.INDEX_DIR.relative_to(ROOT)} ({len(chunks)} vectors, BM25 over the same chunks)")
    print(f"done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
