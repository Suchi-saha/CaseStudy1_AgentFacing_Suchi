import pandas as pd

from copilot import config
from copilot.corpus import build_chunks, load_catalog

REQUIRED_META = ["doc_id", "title", "doc_type", "product", "product_version", "published_date",
                 "revised_date", "source_ref", "access_tier", "status", "section"]


def test_catalog_is_complete_and_files_exist():
    catalog = load_catalog()
    assert catalog["doc_id"].is_unique
    for row in catalog.itertuples():
        path = config.DATA_DIR / row.file
        assert path.exists(), f"{row.doc_id}: missing {path}"


def test_all_three_document_categories_are_indexed():
    chunks = build_chunks()
    types = {c.metadata["doc_type"] for c in chunks}
    assert {"manual", "release_note", "kb", "ticket"} <= types
    assert {c.doc_id for c in chunks if c.metadata["doc_type"] == "ticket"}


def test_every_chunk_keeps_source_metadata():
    for c in build_chunks():
        for key in REQUIRED_META:
            assert key in c.metadata, f"{c.chunk_id} lacks {key}"
            assert c.metadata[key] not in (None,), f"{c.chunk_id} has None for {key}"
        assert c.metadata["doc_id"] == c.doc_id
        assert c.text.startswith(f"[{c.doc_id}]"), "contextual header carries the document ID"


def test_chunk_ids_are_unique():
    ids = [c.chunk_id for c in build_chunks()]
    assert len(ids) == len(set(ids))


def test_pdf_chunks_have_page_references_and_keep_procedure_steps_together():
    chunks = [c for c in build_chunks() if c.doc_id == "MAN-RX400-TS-2025"]
    e102 = [c for c in chunks if "Recommended procedure" in c.body and "E102" in c.body]
    assert e102, "E102 procedure chunk not found"
    body = e102[0].body
    for step in ["1. Power down", "2. Open", "3. Unseat", "4. Reconnect", "5. If E102 returns"]:
        assert step in body, f"procedure step split or lost: {step}"
    assert all(c.metadata["pages"] for c in chunks), "PDF chunks must carry page numbers"


def test_kb_chunks_preserve_section_headers():
    sections = {c.metadata["section"] for c in build_chunks() if c.doc_id == "KB-1041"}
    assert {"Symptoms", "Cause", "Resolution", "Escalation"} <= sections


def test_ticket_chunk_keeps_problem_and_resolution():
    chunk = next(c for c in build_chunks() if c.doc_id == "TKT-22019")
    assert "Problem:" in chunk.body and "Resolution:" in chunk.body


def test_conflicting_pair_is_marked_with_status_and_group():
    catalog = load_catalog().set_index("doc_id")
    assert catalog.loc["MAN-RX400-TS-2022", "status"] == "superseded"
    assert catalog.loc["MAN-RX400-TS-2025", "status"] == "current"
    assert catalog.loc["MAN-RX400-TS-2022", "conflict_group"] == catalog.loc["MAN-RX400-TS-2025", "conflict_group"] != ""


def test_restricted_document_is_tier2_only():
    catalog = load_catalog().set_index("doc_id")
    assert catalog.loc["KB-1090", "access_tier"] == "tier2"
    assert catalog.loc["KB-1091", "access_tier"] == "tier2"
    assert (catalog["access_tier"] == "public").sum() == len(catalog) - 2  # KB-1090 and KB-1091 are tier2
