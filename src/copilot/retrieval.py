"""Retrieval strategies.

V1 (DenseRetriever):  dense vector search only.
V2 (HybridRetriever): dense + BM25, fused with Reciprocal Rank Fusion
                      score(d) = sum_r 1 / (RRF_K + rank_r(d)).

Each retriever returns a RetrievalResult with an evidence gate decision:
- V1 passes if the best dense similarity >= MIN_DENSE_SIMILARITY.
- V2 passes if the best dense similarity >= MIN_DENSE_SIMILARITY, OR the query contains an
  exact identifier (error code / product ID / firmware version) that appears in the top-ranked chunk.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import config
from .text_utils import extract_identifiers


class RetrieverFailure(RuntimeError):
    """Raised when a retriever cannot produce results (used by fallback logic)."""


@dataclass
class Hit:
    rank: int
    chunk_id: str
    doc_id: str
    score: float
    dense_sim: float | None
    bm25_score: float | None
    method: str
    metadata: dict
    text: str
    body: str


@dataclass
class RetrievalResult:
    retriever: str
    hits: list[Hit]
    gate_passed: bool
    gate_reason: str
    elapsed_ms: float
    query_identifiers: list[str] = field(default_factory=list)


def rrf_fuse(rankings: list[list[str]], k: int = config.RRF_K) -> dict[str, float]:
    """Reciprocal Rank Fusion over several ranked lists of ids (ties broken by id for determinism)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return dict(sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])))


def unknown_identifiers(index, identifiers: list[str]) -> list[str]:
    """Query identifiers (error codes, product IDs, versions) that appear nowhere in the corpus.

    Evidence for an identifier that does not exist cannot exist, so such a query fails the gate
    regardless of dense similarity (dense models score lookalike names such as 'RX-900' highly).
    """
    known = index.known_identifiers()
    return [i for i in identifiers if i not in known]


def _hit(index, rank, chunk_id, score, dense_sim, bm25_score, method) -> Hit:
    c = index.get_chunk(chunk_id)
    return Hit(rank=rank, chunk_id=chunk_id, doc_id=c.doc_id, score=float(score),
               dense_sim=dense_sim, bm25_score=bm25_score, method=method,
               metadata=dict(c.metadata), text=c.text, body=c.body)


class DenseRetriever:
    name = "V1-dense"

    def __init__(self, index, pool: int = config.CANDIDATE_POOL):
        self.index = index
        self.pool = pool

    def search(self, query: str, k: int, allowed_tiers: tuple[str, ...]) -> RetrievalResult:
        t0 = time.perf_counter()
        dense = self.index.dense_search(query, max(k, 1), allowed_tiers)
        hits = [_hit(self.index, i + 1, cid, sim, sim, None, "dense") for i, (cid, sim) in enumerate(dense[:k])]
        best = dense[0][1] if dense else float("-inf")
        identifiers = extract_identifiers(query)
        unknown = unknown_identifiers(self.index, identifiers)
        if unknown:
            passed = False
            reason = f"identifier(s) {unknown} do not appear anywhere in the corpus"
        else:
            passed = best >= config.MIN_DENSE_SIMILARITY
            reason = (f"best dense similarity {best:.3f} >= {config.MIN_DENSE_SIMILARITY}" if passed
                      else f"best dense similarity {best:.3f} < {config.MIN_DENSE_SIMILARITY}")
        return RetrievalResult(self.name, hits, passed, reason,
                               (time.perf_counter() - t0) * 1000, identifiers)


class HybridRetriever:
    name = "V2-hybrid-rrf"

    def __init__(self, index, pool: int = config.CANDIDATE_POOL):
        self.index = index
        self.pool = pool

    def search(self, query: str, k: int, allowed_tiers: tuple[str, ...]) -> RetrievalResult:
        t0 = time.perf_counter()
        dense = self.index.dense_search(query, self.pool, allowed_tiers)
        keyword = self.index.bm25_search(query, self.pool, allowed_tiers)
        fused = rrf_fuse([[cid for cid, _ in dense], [cid for cid, _ in keyword]])
        dense_map = dict(dense)
        bm25_map = dict(keyword)
        top_ids = list(fused)[:k]
        hits = [
            _hit(self.index, i + 1, cid, fused[cid], dense_map.get(cid), bm25_map.get(cid), "hybrid-rrf")
            for i, cid in enumerate(top_ids)
        ]
        identifiers = extract_identifiers(query)
        best_dense = max(dense_map.values()) if dense_map else float("-inf")
        dense_ok = best_dense >= config.MIN_DENSE_SIMILARITY
        identifier_ok = False
        if config.IDENTIFIER_BOOST_ENABLED and hits and identifiers:
            top_text = hits[0].text.lower()
            identifier_ok = any(i in top_text for i in identifiers)
        unknown = unknown_identifiers(self.index, identifiers)
        if unknown:
            passed = False
            reason = f"identifier(s) {unknown} do not appear anywhere in the corpus"
        elif dense_ok or identifier_ok:
            passed = True
            reason = (f"dense similarity {best_dense:.3f} >= {config.MIN_DENSE_SIMILARITY}" if dense_ok
                      else f"exact identifier {identifiers} found in top-ranked chunk")
        else:
            passed = False
            reason = (f"best dense similarity {best_dense:.3f} < {config.MIN_DENSE_SIMILARITY} "
                      f"and no exact identifier match in top-ranked chunk")
        return RetrievalResult(self.name, hits, passed, reason,
                               (time.perf_counter() - t0) * 1000, identifiers)
