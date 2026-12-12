"""Golden-set evaluation: runs V1 and V2 on identical questions and writes reports/.

Outputs
  reports/evaluation_results.csv     one row per question x version (full-answer run, K = TOP_K)
  reports/topk_sweep.csv             retrieval-only Precision@k / Recall@k for k in {1, 3, 5, 8}
  reports/similarity_calibration.csv top dense similarity per question (basis for MIN_DENSE_SIMILARITY)
  reports/evaluation_summary.json    KPI values, targets, pass/fail, run metadata
  reports/evaluation_summary.md      human-readable KPI table and per-category breakdown

Denominators (stated in the report):
  Precision@K / Recall@K      answerable questions only (unanswerable questions have no expected source)
  Citation accuracy / groundedness / hallucination  claims in the DRAFT (before the citation gate),
                              pooled over all drafts; a draft is a non-refusal model output
  Refusal correctness         unanswerable questions; correct = final status insufficient or withheld
  P95 latency                 end-to-end total_ms over all 2 x N full-answer runs
  Agent override rate         N/A (no agent-review data exists)
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from copilot import config  # noqa: E402
from copilot.citations import is_refusal  # noqa: E402
from copilot.control import ControlPlane  # noqa: E402
from copilot.index import CorpusIndex  # noqa: E402
from copilot.llm import get_provider  # noqa: E402
from copilot.observability import EventLog, RequestLog  # noqa: E402
from copilot.pipeline import CopilotPipeline  # noqa: E402
from copilot.retrieval import DenseRetriever  # noqa: E402

VERSIONS = ["V1", "V2"]
SWEEP_KS = [1, 3, 5, 8]
ROLE = "tier1"
REPORTS = config.REPORTS_DIR


def split_list(value: str) -> list[str]:
    return [v.strip() for v in str(value).split("|") if v.strip()]


def precision_recall(hits_doc_ids: list[str], expected: set[str], k: int) -> tuple[float, float]:
    top = hits_doc_ids[:k]
    relevant = sum(1 for d in top if d in expected)
    precision = relevant / k
    recall = len({d for d in top if d in expected}) / len(expected)
    return precision, recall


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    golden = pd.read_csv(config.GOLDEN_SET_PATH, dtype=str, keep_default_na=False)
    index = CorpusIndex(config.INDEX_DIR).load()
    provider = get_provider()
    log_dir = config.LOGS_DIR / "evaluation"
    pipeline = CopilotPipeline(index, provider, ControlPlane("V2", EventLog(log_dir)),
                               request_log=RequestLog(log_dir))
    mode = "REAL LLM" if provider.real else "SIMULATED (no LLM credentials; extractive generator)"
    print(f"generator mode: {mode}")

    rows, sweep_rows, calib_rows = [], [], []
    t_start = time.perf_counter()
    for q in golden.to_dict("records"):
        answerable = q["answerable"] == "yes"
        expected = set(split_list(q["expected_doc_ids"]))
        forbidden = split_list(q["forbidden_facts"])
        facts = split_list(q["expected_facts"])
        role = q.get("access_role") or ROLE

        # Retrieval-only pass (k = 8) for the top-K sweep; the same retrieval also drives the K=5 answer.
        dense_top_sim = None
        for version in VERSIONS:
            outcome = pipeline.retrieve(q["question"], role=role, version=version, k=max(SWEEP_KS))
            doc_ids = [h.doc_id for h in outcome.result.hits]
            if version == "V1" and outcome.result.hits:
                dense_top_sim = outcome.result.hits[0].dense_sim
            if answerable:
                for k in SWEEP_KS:
                    p, r = precision_recall(doc_ids, expected, k)
                    sweep_rows.append({"question_id": q["question_id"], "version": version, "k": k,
                                       "precision_at_k": round(p, 4), "recall_at_k": round(r, 4)})

        calib_rows.append({"question_id": q["question_id"], "answerable": q["answerable"],
                           "category": q["category"], "top_dense_similarity": round(dense_top_sim or 0.0, 4)})

        for version in VERSIONS:
            resp = pipeline.answer(q["question"], role=role, version=version, k=config.TOP_K)
            top_doc_ids = [r["doc_id"] for r in resp.retrieval]
            p, r = precision_recall(top_doc_ids, expected, config.TOP_K) if answerable else (None, None)
            g = resp.grounding or {}
            draft = resp.draft_answer or ""
            answer_text = resp.answer
            fact_hits = [f for f in facts if f.lower() in answer_text.lower()]
            rows.append({
                "question_id": q["question_id"], "category": q["category"], "answerable": q["answerable"],
                "version": version, "executed_retriever": resp.executed_retriever,
                "fallback": resp.fallback is not None, "question": q["question"],
                "model_configuration": resp.routing["model_name"], "routing_class": resp.routing["classification"],
                "top_doc_ids": "|".join(top_doc_ids), "expected_doc_ids": "|".join(sorted(expected)),
                "precision_at_k": None if p is None else round(p, 4),
                "recall_at_k": None if r is None else round(r, 4),
                "evidence_status": resp.evidence_status,
                "draft_is_refusal": is_refusal(draft),
                "refusal_correct": (resp.evidence_status in ("insufficient", "withheld")) if not answerable else None,
                "claims_total": g.get("claims_total", 0),
                "claims_grounded": g.get("claims_grounded", 0),
                "claims_cited_supported": g.get("claims_cited_supported", 0),
                "citation_valid": g.get("citation_valid"),
                "facts_expected": len(facts), "facts_found": len(fact_hits),
                "forbidden_fact_present": any(f.lower() in answer_text.lower() for f in forbidden),
                "total_ms": resp.timings_ms.get("total"), "retrieval_ms": resp.timings_ms.get("retrieval"),
                "generation_ms": resp.timings_ms.get("generation"),
                "llm_real": resp.llm.get("real", False) if resp.llm else False,
                "llm_model_id": resp.llm.get("model_id", "") if resp.llm else "",
                "request_id": resp.request_id,
            })
        print(f"  {q['question_id']} done")

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "evaluation_results.csv", index=False)
    pd.DataFrame(sweep_rows).to_csv(REPORTS / "topk_sweep.csv", index=False)
    pd.DataFrame(calib_rows).to_csv(REPORTS / "similarity_calibration.csv", index=False)

    summary = summarise(df, pd.DataFrame(sweep_rows), mode, provider, index, time.perf_counter() - t_start)
    (REPORTS / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (REPORTS / "evaluation_summary.md").write_text(to_markdown(summary), encoding="utf-8")
    print(f"wrote {REPORTS.relative_to(ROOT)}/evaluation_summary.md")


def summarise(df: pd.DataFrame, sweep: pd.DataFrame, mode: str, provider, index, elapsed_s: float) -> dict:
    out = {"generator_mode": mode, "generator_is_real": provider.real,
           "chunks_indexed": len(index.chunks), "documents_indexed": len({c.doc_id for c in index.chunks}),
           "questions": int(df["question_id"].nunique()), "runs": int(len(df)),
           "embedding_model": config.EMBEDDING_MODEL, "top_k": config.TOP_K,
           "min_dense_similarity": config.MIN_DENSE_SIMILARITY, "temperature": config.TEMPERATURE,
           "max_tokens": config.MAX_TOKENS, "elapsed_s": round(elapsed_s, 1), "versions": {}}
    models = sorted({m for m in df["llm_model_id"].dropna().unique() if m})
    out["models_called"] = models
    for version in VERSIONS:
        v = df[df["version"] == version]
        ans = v[v["answerable"] == "yes"]
        unans = v[v["answerable"] == "no"]
        drafts = v[(v["draft_is_refusal"] == False) & (v["claims_total"] > 0)]  # noqa: E712
        claims = drafts["claims_total"].sum()
        grounded = drafts["claims_grounded"].sum()
        cited = drafts["claims_cited_supported"].sum()
        sw = sweep[(sweep["version"] == version) & (sweep["k"] == config.TOP_K)]
        kpis = {
            "precision_at_k": _mean(ans["precision_at_k"]),
            "recall_at_k": _mean(ans["recall_at_k"]),
            "citation_accuracy": _ratio(cited, claims),
            "groundedness": _ratio(grounded, claims),
            "hallucination_rate": _ratio(claims - grounded, claims),
            "refusal_correctness": _mean(unans["refusal_correct"].astype(float)),
            "p95_latency_ms": float(np.percentile(v["total_ms"].astype(float), 95)),
            "agent_override_rate": None,
        }
        out["versions"][version] = {
            "kpis": kpis,
            "n": {"answerable": int(len(ans)), "unanswerable": int(len(unans)),
                  "drafts_with_claims": int(len(drafts)), "claims": int(claims)},
            "answer_rate_answerable": _mean((ans["evidence_status"] == "sufficient").astype(float)),
            "false_answer_rate_unanswerable": _mean((unans["evidence_status"] == "sufficient").astype(float)),
            "withheld_count": int((v["evidence_status"] == "withheld").sum()),
            "forbidden_fact_violations": int(v["forbidden_fact_present"].sum()),
            "mean_fact_coverage": _mean(ans["facts_found"].astype(float) / ans["facts_expected"].astype(float).clip(lower=1)),
            "median_total_ms": float(v["total_ms"].astype(float).median()),
            "sweep_at_k": {str(k): {"precision_at_k": _mean(sweep[(sweep['version'] == version) & (sweep['k'] == k)]['precision_at_k']),
                                    "recall_at_k": _mean(sweep[(sweep['version'] == version) & (sweep['k'] == k)]['recall_at_k'])}
                           for k in SWEEP_KS},
        }
        out["versions"][version]["kpi_checks"] = {
            name: _check(name, value) for name, value in kpis.items()
        }
    return out


def _check(name, value):
    spec = config.KPI_TARGETS[name]
    if spec["op"] == "n/a" or value is None:
        return {"target": spec["target"], "op": spec["op"], "meets": None}
    target = spec["target"]
    meets = value >= target if spec["op"] == ">=" else value <= target
    return {"target": target, "op": spec["op"], "meets": bool(meets)}


def _mean(series):
    series = pd.Series(series).dropna().astype(float)
    return float(series.mean()) if len(series) else None


def _ratio(num, den):
    return float(num) / float(den) if den else None


def _fmt(v, pct=True):
    if v is None:
        return "N/A"
    return f"{v * 100:.1f}%" if pct else f"{v:,.0f} ms"


def to_markdown(s: dict) -> str:
    lines = [
        "# Golden-set evaluation summary",
        "",
        f"- Generator: **{s['generator_mode']}**",
        f"- Models called: {', '.join(s['models_called']) or 'none (no provider call made)'}",
        f"- Corpus: {s['documents_indexed']} documents / {s['chunks_indexed']} chunks; questions: {s['questions']}; runs: {s['runs']} (V1 and V2 on identical questions)",
        f"- Hyperparameters: top-K={s['top_k']}, MIN_DENSE_SIMILARITY={s['min_dense_similarity']}, temperature={s['temperature']}, max_tokens={s['max_tokens']}, embedding={s['embedding_model']}",
        "",
        "## KPI results (targets fixed in `src/copilot/config.py` before the run)",
        "",
        "| KPI | Target | V1 result | V1 meets | V2 result | V2 meets |",
        "|---|---|---|---|---|---|",
    ]
    labels = {
        "precision_at_k": ("Retrieval Precision@5", True), "recall_at_k": ("Retrieval Recall@5", True),
        "citation_accuracy": ("Citation accuracy (draft)", True), "groundedness": ("Answer groundedness (draft)", True),
        "hallucination_rate": ("Hallucination rate (draft)", True), "refusal_correctness": ("Refusal correctness (unanswerable)", True),
        "p95_latency_ms": ("P95 end-to-end latency", False), "agent_override_rate": ("Agent override rate", True),
    }
    v1, v2 = s["versions"]["V1"], s["versions"]["V2"]
    for key, (label, pct) in labels.items():
        spec = config.KPI_TARGETS[key]
        tgt = "N/A" if spec["target"] is None else (f"{spec['op']} {spec['target'] * 100:.0f}%" if pct and key != "p95_latency_ms" else f"{spec['op']} {spec['target']:,} ms")
        def cell(ver):
            val = ver["kpis"][key]
            chk = ver["kpi_checks"][key]
            shown = _fmt(val, pct=(key != "p95_latency_ms"))
            meets = "N/A" if chk["meets"] is None else ("yes" if chk["meets"] else "no")
            return shown, meets
        a, am = cell(v1)
        b, bm = cell(v2)
        lines.append(f"| {label} | {tgt} | {a} | {am} | {b} | {bm} |")
    lines += [
        "",
        "## Supporting measures",
        "",
        "| Measure | V1 | V2 |",
        "|---|---|---|",
        f"| Answer rate, answerable questions | {_fmt(v1['answer_rate_answerable'])} | {_fmt(v2['answer_rate_answerable'])} |",
        f"| False-answer rate, unanswerable | {_fmt(v1['false_answer_rate_unanswerable'])} | {_fmt(v2['false_answer_rate_unanswerable'])} |",
        f"| Drafts withheld by citation gate | {v1['withheld_count']} | {v2['withheld_count']} |",
        f"| Expected-fact coverage (answerable) | {_fmt(v1['mean_fact_coverage'])} | {_fmt(v2['mean_fact_coverage'])} |",
        f"| Forbidden-fact violations | {v1['forbidden_fact_violations']} | {v2['forbidden_fact_violations']} |",
        f"| Median end-to-end latency | {v1['median_total_ms']:,.0f} ms | {v2['median_total_ms']:,.0f} ms |",
        "",
        "## Top-K sweep (retrieval only, answerable questions)",
        "",
        "| K | V1 Precision@K | V1 Recall@K | V2 Precision@K | V2 Recall@K |",
        "|---|---|---|---|---|",
    ]
    for k in SWEEP_KS:
        a = v1["sweep_at_k"][str(k)]
        b = v2["sweep_at_k"][str(k)]
        lines.append(f"| {k} | {_fmt(a['precision_at_k'])} | {_fmt(a['recall_at_k'])} | {_fmt(b['precision_at_k'])} | {_fmt(b['recall_at_k'])} |")
    lines += [
        "",
        "Denominators: Precision/Recall use answerable questions only. Citation accuracy, groundedness and hallucination use "
        "claims from non-refusal drafts (before the citation gate). Refusal correctness uses unanswerable questions only. "
        "Agent override rate is N/A because no agent-review data exists.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
