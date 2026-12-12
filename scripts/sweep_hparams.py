"""Retrieval-only hyperparameter comparison on the golden set (no LLM calls).

Compares:
  - chunk size: 600 / 900 (shipped) / 1200 characters, embedding model fixed to all-MiniLM-L6-v2
  - embedding model at the shipped chunk size: all-MiniLM-L6-v2 (shipped) vs bge-small-en-v1.5
Metrics (answerable golden questions, K = TOP_K): Precision@K and Recall@K for V1 and V2, plus the
top dense similarity of answerable vs unanswerable questions (the basis for MIN_DENSE_SIMILARITY).

Outputs: reports/hparam_sweep.csv and reports/hparam_sweep.md
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from copilot import config  # noqa: E402
from copilot.corpus import build_chunks  # noqa: E402
from copilot.index import CorpusIndex, SentenceTransformerEmbedder  # noqa: E402
from copilot.retrieval import DenseRetriever, HybridRetriever  # noqa: E402

PUBLIC = config.ROLE_TIERS["tier1"]
K = config.TOP_K
CONFIGS = [
    {"name": "chunk 600 / MiniLM", "chunk": 600, "model": "sentence-transformers/all-MiniLM-L6-v2"},
    {"name": "chunk 900 / MiniLM (shipped)", "chunk": 900, "model": "sentence-transformers/all-MiniLM-L6-v2"},
    {"name": "chunk 1200 / MiniLM", "chunk": 1200, "model": "sentence-transformers/all-MiniLM-L6-v2"},
    {"name": "chunk 900 / bge-small-en-v1.5", "chunk": 900, "model": "BAAI/bge-small-en-v1.5"},
]


def evaluate(index: CorpusIndex, golden: pd.DataFrame) -> dict:
    dense, hybrid = DenseRetriever(index), HybridRetriever(index)
    p_v1, r_v1, p_v2, r_v2, ans_sims, unans_sims = [], [], [], [], [], []
    for q in golden.to_dict("records"):
        d = dense.search(q["question"], K, PUBLIC)
        h = hybrid.search(q["question"], K, PUBLIC)
        top_sim = d.hits[0].dense_sim if d.hits else 0.0
        if q["answerable"] != "yes":
            unans_sims.append(top_sim)
            continue
        expected = {e for e in q["expected_doc_ids"].split("|") if e}
        ans_sims.append(top_sim)
        for hits, ps, rs in ((d.hits, p_v1, r_v1), (h.hits, p_v2, r_v2)):
            docs = [x.doc_id for x in hits]
            ps.append(sum(1 for x in docs if x in expected) / K)
            rs.append(len({x for x in docs if x in expected}) / len(expected))
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    return {
        "V1_precision_at_5": round(mean(p_v1), 4), "V1_recall_at_5": round(mean(r_v1), 4),
        "V2_precision_at_5": round(mean(p_v2), 4), "V2_recall_at_5": round(mean(r_v2), 4),
        "answerable_top_sim_min": round(min(ans_sims), 4), "answerable_top_sim_median": round(sorted(ans_sims)[len(ans_sims) // 2], 4),
        "unanswerable_top_sim_max": round(max(unans_sims), 4),
    }


def main() -> None:
    golden = pd.read_csv(config.GOLDEN_SET_PATH, dtype=str, keep_default_na=False)
    rows = []
    embedders: dict[str, SentenceTransformerEmbedder] = {}
    for cfg in CONFIGS:
        print(f"building index: {cfg['name']} ...")
        if cfg["model"] not in embedders:
            embedders[cfg["model"]] = SentenceTransformerEmbedder(cfg["model"])
        chunks = build_chunks(max_chars=cfg["chunk"])
        with tempfile.TemporaryDirectory() as tmp:
            idx = CorpusIndex(Path(tmp), embedder=embedders[cfg["model"]])
            idx.build(chunks)
            metrics = evaluate(idx, golden)
        rows.append({"configuration": cfg["name"], "chunks": len(chunks), **metrics})
        print(f"  V1 P@5={metrics['V1_precision_at_5']} R@5={metrics['V1_recall_at_5']}  "
              f"V2 P@5={metrics['V2_precision_at_5']} R@5={metrics['V2_recall_at_5']}")

    out_csv = config.REPORTS_DIR / "hparam_sweep.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    lines = ["# Hyperparameter sweep (retrieval only, golden set)", "",
             "Answerable questions only for Precision/Recall (K = 5). Similarity columns cover all questions.", "",
             df.to_markdown(index=False), "",
             "The shipped configuration is marked. Differences of a few hundredths on 21 questions are within noise; "
             "a difference is only treated as real if it is consistent across V1, V2 and the similarity separation.", ""]
    (config.REPORTS_DIR / "hparam_sweep.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_csv.relative_to(ROOT)} and reports/hparam_sweep.md")


if __name__ == "__main__":
    main()
