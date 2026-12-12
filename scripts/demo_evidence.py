"""Record live-demo evidence: V2 query -> rollback -> same query on V1 -> injected V2 failure -> fallback -> routing.

Writes reports/demo_evidence.md (human-readable) and reports/demo_evidence.json (raw). Every value is
taken from the running pipeline and its logs; nothing is hard-coded.

Run:  python scripts/demo_evidence.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from copilot import config  # noqa: E402
from copilot.control import ControlPlane  # noqa: E402
from copilot.index import CorpusIndex  # noqa: E402
from copilot.llm import get_provider  # noqa: E402
from copilot.observability import EventLog, RequestLog  # noqa: E402
from copilot.pipeline import CopilotPipeline  # noqa: E402
from copilot.router import route  # noqa: E402

QUERY = "What does error E-0x7F3A mean on the LX-200 and how do I fix it?"
ROUTING_QUERIES = [
    "What does error E102 mean?",
    "Compare errors E102 and E205 and recommend troubleshooting steps.",
    "The router power light is amber and the box keeps shutting off. What should I check?",
    "How do I configure the RX-900 quantum router?",
]
LOG_DIR = config.LOGS_DIR / "demo"


def retrieval_table(resp) -> list[dict]:
    return [{"rank": r["rank"], "document": r["doc_id"], "section": r["section"], "method": r["method"],
             "score": round(r["score"], 4), "dense_sim": None if r["dense_sim"] is None else round(r["dense_sim"], 3)}
            for r in resp.retrieval]


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    provider = get_provider()
    index = CorpusIndex(config.INDEX_DIR).load()
    control = ControlPlane("V2", EventLog(LOG_DIR))
    pipe = CopilotPipeline(index, provider, control, request_log=RequestLog(LOG_DIR))
    record: dict = {"generator": "REAL LLM" if provider.real else "SIMULATED (no LLM credentials)"}

    # 1. V2 query
    r1 = pipe.answer(QUERY, role="tier1")
    record["1_v2_query"] = {"active_version": r1.requested_version, "executed": r1.executed_retriever,
                            "status": r1.evidence_status, "retrieval": retrieval_table(r1),
                            "sources": [s["doc_id"] for s in r1.sources], "request_id": r1.request_id,
                            "answer_excerpt": r1.answer[:300]}

    # 2. Manual rollback
    event = control.rollback(reason="demo: V2 ranking judged regressive for the hex code query")
    record["2_rollback"] = event

    # 3. Same query on V1
    r2 = pipe.answer(QUERY, role="tier1")
    record["3_v1_same_query"] = {"active_version": r2.requested_version, "executed": r2.executed_retriever,
                                 "status": r2.evidence_status, "retrieval": retrieval_table(r2),
                                 "sources": [s["doc_id"] for s in r2.sources], "request_id": r2.request_id}

    # 4. Re-enable V2 and inject a primary failure
    control.set_version("V2", reason="demo: re-enable V2 after rollback")
    control.arm_primary_failure()
    r3 = pipe.answer(QUERY, role="tier1")
    record["4_injected_v2_failure"] = {"active_version": r3.requested_version, "executed": r3.executed_retriever,
                                       "fallback": r3.fallback, "status": r3.evidence_status,
                                       "retrieval": retrieval_table(r3), "request_id": r3.request_id}

    # 5. Routing decisions
    record["5_routing"] = [{"query": q, **route(q).as_dict()} for q in ROUTING_QUERIES]

    # 6. Insufficient evidence path (unknown product ID)
    r4 = pipe.answer(ROUTING_QUERIES[3], role="tier1")
    record["6_insufficient_evidence"] = {"status": r4.evidence_status, "gate": r4.retrieval_gate,
                                         "answer": r4.answer, "request_id": r4.request_id}

    out_json = config.REPORTS_DIR / "demo_evidence.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    out_md = config.REPORTS_DIR / "demo_evidence.md"
    out_md.write_text(to_markdown(record), encoding="utf-8")
    print(f"wrote {out_md.relative_to(ROOT)} and {out_json.relative_to(ROOT)}")


def to_markdown(rec: dict) -> str:
    def table(rows):
        if not rows:
            return "_no rows_\n"
        cols = list(rows[0].keys())
        out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
        return "\n".join(out) + "\n"

    a, b, c = rec["1_v2_query"], rec["3_v1_same_query"], rec["4_injected_v2_failure"]
    lines = [
        "# Live-demo evidence",
        "",
        f"Generator: **{rec['generator']}**. Captured by `scripts/demo_evidence.py`; request IDs match `logs/demo/requests.jsonl`.",
        "",
        f"## 1. V2 (hybrid) query: `{QUERY}`",
        f"- Active version: {a['active_version']}; retriever executed: **{a['executed']}**; status: {a['status']}; request {a['request_id']}",
        "", table(a["retrieval"]),
        f"## 2. Rollback V2 -> V1",
        f"- previous: {rec['2_rollback']['previous_version']}, new: **{rec['2_rollback']['new_version']}**, "
        f"timestamp: {rec['2_rollback']['timestamp']}, reason: {rec['2_rollback']['reason']}",
        "",
        "## 3. Same query after rollback (V1 dense)",
        f"- Active version: {b['active_version']}; retriever executed: **{b['executed']}**; status: {b['status']}; request {b['request_id']}",
        "", table(b["retrieval"]),
        "## 4. Injected primary (V2) failure -> automatic fallback to V1",
        f"- Failure injected: {c['fallback']['failure_reason']}",
        f"- Primary: {c['fallback']['primary']}; fallback: {c['fallback']['fallback']}; outcome: {c['fallback']['outcome']}; timestamp: {c['fallback']['timestamp']}",
        f"- Retriever executed: **{c['executed']}**; status: {c['status']}; request {c['request_id']}",
        "", table(c["retrieval"]),
        "## 5. Model-router decisions",
        "",
        "| Query | Classification | Selected model | Model id | Reason |",
        "|---|---|---|---|---|",
    ]
    for r in rec["5_routing"]:
        lines.append(f"| {r['query']} | {r['classification']} | {r['model_name']} | `{r['model_id']}` | {r['reason']} |")
    ins = rec["6_insufficient_evidence"]
    lines += ["", "## 6. Insufficient-evidence path (unknown product ID)",
              f"- Status: **{ins['status']}**; gate: {ins['gate']['reason']}; request {ins['request_id']}",
              f"- Answer shown to agent: {ins['answer']}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
