"""Persistent vector index (ChromaDB) plus an in-memory BM25 index over the same chunks.

Dense: Sentence-Transformers embeddings stored in a local persistent ChromaDB collection (cosine space).
Keyword: BM25Okapi over the same chunk text (identifier-preserving tokeniser).
Access tiers are applied as a filter on both indexes *before* ranking.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from . import config
from .corpus import Chunk
from .text_utils import tokenize

COLLECTION = "support_chunks"


class SentenceTransformerEmbedder:
    """Local embedding model. No API key is needed; the model is downloaded once from Hugging Face."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False))


_EMBEDDER: SentenceTransformerEmbedder | None = None


def get_embedder() -> SentenceTransformerEmbedder:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformerEmbedder()
    return _EMBEDDER


class CorpusIndex:
    def __init__(self, index_dir: Path = config.INDEX_DIR, embedder=None):
        self.index_dir = Path(index_dir)
        self.embedder = embedder or get_embedder()
        self.chunks: list[Chunk] = []
        self._by_id: dict[str, Chunk] = {}
        self._bm25 = None
        self._collection = None
        self._known_ids: set[str] | None = None

    # ------------------------------------------------------------ build / load
    @property
    def chunks_path(self) -> Path:
        return self.index_dir / "chunks.jsonl"

    @property
    def chroma_path(self) -> Path:
        return self.index_dir / "chroma"

    def build(self, chunks: list[Chunk]) -> None:
        import chromadb
        if self.chroma_path.exists():
            shutil.rmtree(self.chroma_path)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.chroma_path))
        collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
        vectors = self.embedder.encode([c.text for c in chunks])
        collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=vectors.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[_chroma_meta(c) for c in chunks],
        )
        with self.chunks_path.open("w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        self._set_chunks(chunks)
        self._collection = collection

    def load(self) -> "CorpusIndex":
        import chromadb
        if not self.chunks_path.exists():
            raise FileNotFoundError(f"No index at {self.index_dir}. Run scripts/build_index.py first.")
        chunks = []
        with self.chunks_path.open(encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                chunks.append(Chunk(**d))
        client = chromadb.PersistentClient(path=str(self.chroma_path))
        self._collection = client.get_collection(COLLECTION)
        self._set_chunks(chunks)
        self.embedder.encode(["warm-up"])  # load the model now so request timings exclude one-off start-up
        return self

    def _set_chunks(self, chunks: list[Chunk]) -> None:
        from rank_bm25 import BM25Okapi
        self.chunks = list(chunks)
        self._known_ids = None
        self._by_id = {c.chunk_id: c for c in self.chunks}
        self._bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

    # ------------------------------------------------------------ search
    def known_identifiers(self) -> set[str]:
        """Every error code / product ID / firmware version that appears in at least one chunk."""
        if self._known_ids is None:
            from .text_utils import extract_identifiers
            known: set[str] = set()
            for c in self.chunks:
                known.update(extract_identifiers(c.text))
            self._known_ids = known
        return self._known_ids

    def get_chunk(self, chunk_id: str) -> Chunk:
        return self._by_id[chunk_id]

    def dense_search(self, query: str, n: int, allowed_tiers: tuple[str, ...]) -> list[tuple[str, float]]:
        """Return [(chunk_id, cosine_similarity)] sorted by similarity, restricted to allowed tiers."""
        if self._collection is None:
            raise RuntimeError("index is not loaded")
        n = min(n, len(self.chunks))
        qvec = self.embedder.encode([query])[0]
        res = self._collection.query(
            query_embeddings=[qvec.tolist()],
            n_results=n,
            where={"access_tier": {"$in": list(allowed_tiers)}},
        )
        ids = res["ids"][0]
        dists = res["distances"][0]
        return [(cid, float(1.0 - d)) for cid, d in zip(ids, dists)]

    def bm25_search(self, query: str, n: int, allowed_tiers: tuple[str, ...]) -> list[tuple[str, float]]:
        """Return [(chunk_id, bm25_score)] for chunks with score > 0, restricted to allowed tiers."""
        q = tokenize(query)
        if not q or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(q)
        order = np.argsort(-scores)
        out = []
        for idx in order:
            c = self.chunks[idx]
            if scores[idx] <= 0 or c.metadata.get("access_tier") not in allowed_tiers:
                continue
            out.append((c.chunk_id, float(scores[idx])))
            if len(out) >= n:
                break
        return out


def _chroma_meta(c: Chunk) -> dict:
    keep = {"doc_id", "doc_type", "access_tier", "status", "product", "product_version", "section", "section_number", "pages"}
    return {k: str(c.metadata.get(k, "")) for k in keep}
