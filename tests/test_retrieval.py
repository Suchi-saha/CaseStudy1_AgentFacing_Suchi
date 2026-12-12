import pytest

from copilot import config
from copilot.retrieval import DenseRetriever, HybridRetriever, rrf_fuse, unknown_identifiers

PUBLIC = config.ROLE_TIERS["tier1"]
TIER2 = config.ROLE_TIERS["tier2"]


def test_rrf_rewards_agreement_between_rankings():
    fused = rrf_fuse([["a", "b", "c"], ["b", "d", "a"]])
    assert list(fused)[0] == "b"          # ranked 2nd and 1st
    assert fused["a"] > fused["c"]        # present in both lists beats single-list c
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_v1_dense_returns_top_k_with_similarity_and_metadata(index):
    res = DenseRetriever(index).search("What does error E102 mean on the RX-400?", 5, PUBLIC)
    assert res.retriever == "V1-dense" and len(res.hits) == 5
    assert all(h.dense_sim is not None and h.bm25_score is None for h in res.hits)
    assert res.gate_passed
    assert res.hits[0].doc_id == "MAN-RX400-TS-2025"


def test_v2_hybrid_returns_fused_hits_with_both_signals(index):
    res = HybridRetriever(index).search("ERR_DRV_0x80070005 install failure", 5, PUBLIC)
    assert res.retriever == "V2-hybrid-rrf" and len(res.hits) == 5
    assert any(h.bm25_score is not None for h in res.hits), "BM25 contributed to fused results"
    assert res.gate_passed


def test_v2_finds_exact_hex_error_code_in_top_three(index):
    res = HybridRetriever(index).search("E-0x7F3A", 5, PUBLIC)
    assert "TKT-22112" in [h.doc_id for h in res.hits[:3]]


def test_access_tier_excludes_restricted_document_for_tier1(index):
    q = "What is the RMA approval threshold and escalation matrix for RX-400 units?"
    for retriever in (DenseRetriever(index), HybridRetriever(index)):
        res = retriever.search(q, 8, PUBLIC)
        assert "KB-1090" not in [h.doc_id for h in res.hits]


def test_access_tier_allows_restricted_document_for_tier2(index):
    q = "What is the RMA approval threshold and escalation matrix for RX-400 units?"
    res = DenseRetriever(index).search(q, 8, TIER2)
    assert "KB-1090" in [h.doc_id for h in res.hits]


def test_unknown_identifier_fails_gate_even_with_high_dense_similarity(index):
    # 'RX-900' is a look-alike of 'RX-400'; dense similarity is high but the identifier does not exist.
    for retriever in (DenseRetriever(index), HybridRetriever(index)):
        res = retriever.search("How do I configure the RX-900 quantum router?", 5, PUBLIC)
        assert not res.gate_passed
        assert "rx-900" in res.gate_reason


def test_unknown_identifier_helper(index):
    assert unknown_identifiers(index, ["rx-400", "e999"]) == ["e999"]


def test_off_topic_query_fails_dense_gate(index):
    res = DenseRetriever(index).search("What is the CEO's favourite coffee blend?", 5, PUBLIC)
    assert not res.gate_passed
