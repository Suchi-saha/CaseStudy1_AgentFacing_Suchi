"""Router evaluation: always-Model-A vs always-Model-B vs the routed policy, on the same answerable questions.

Each policy runs the full pipeline (V1, which is the baseline version) with real model calls. Reported:
groundedness and citation accuracy of the draft, delivered-answer rate, P95 latency, total cost (from
OpenRouter's usage.cost), route mix, and cascades. Target from the plan: routed reaches >= 95% of
always-Model-B quality at <= 40% of its cost. Results are reported whether or not the target is met.

Outputs: reports/router_eval.csv and reports/router_eval.md
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from copilot import config  # noqa: E402
from copilot.control import ControlPlane  # noqa: E402
from copilot.index import CorpusIndex  # noqa: E402
from copilot.llm import get_provider  # noqa: E402
from copilot.observability import EventLog, RequestLog  # noqa: E402
from copilot.pipeline import CopilotPipeline  # noqa: E402

POLICIES = {"always_a": "always Model A", "always_b": "always Model B", "routed": "routed (policy)"}


def main() -> None:
    golden = pd.read_csv(config.GOLDEN_SET_PATH, dtype=str, keep_default_na=False)
    golden = golden[golden["answerable"] == "yes"]
    index = CorpusIndex(config.INDEX_DIR).load()
    provider = get_provider()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for policy, label in POLICIES.items():
            # A fresh pipeline per policy, so the session cost cap starts from zero for each comparison.
            pipe = CopilotPipeline(index, provider, ControlPlane("V1", EventLog(Path(tmp) / policy)),
                                   request_log=RequestLog(Path(tmp) / policy), route_policy=policy,
                                   cost_cap_usd=float("inf"))
            for q in golden.to_dict("records"):
                resp = pipe.answer(q["question"], role="tier1", version="V1")
                g = resp.grounding or {}
                cascaded = any(t["step"] == "cascade" for t in resp.trace)
                rows.append({
                    "policy": policy, "question_id": q["question_id"], "model_used": resp.llm.get("model_id", ""),
                    "route_reason": resp.routing["reason"], "cascaded": cascaded,
                    "status": resp.evidence_status,
                    "delivered": resp.evidence_status in ("sufficient", "extractive"),
                    "claims_total": g.get("claims_total", 0), "claims_grounded": g.get("claims_grounded", 0),
                    "citation_valid": g.get("citation_valid"),
                    "total_ms": resp.timings_ms.get("total"),
                    "cost_usd": resp.llm.get("cost_usd", 0.0),
                })
            print(f"{policy}: {sum(1 for r in rows if r['policy'] == policy)} questions done, "
                  f"session cost ${pipe.session_cost:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(config.REPORTS_DIR / "router_eval.csv", index=False)

    summary = []
    for policy in POLICIES:
        d = df[df["policy"] == policy]
        claims = d["claims_total"].sum()
        grounded = d["claims_grounded"].sum()
        drafted = d[d["claims_total"] > 0]
        summary.append({
            "policy": POLICIES[policy],
            "groundedness": round(grounded / claims, 4) if claims else None,
            "citation_valid_rate": round(float(drafted["citation_valid"].astype(bool).mean()), 4) if len(drafted) else None,
            "delivered_rate": round(float(d["delivered"].mean()), 4),
            "p95_ms": round(float(np.percentile(d["total_ms"].astype(float), 95)), 0),
            "total_cost_usd": round(float(d["cost_usd"].sum()), 5),
            "cost_per_question_usd": round(float(d["cost_usd"].mean()), 6),
            "model_mix": ", ".join(f"{m}: {n}" for m, n in d["model_used"].value_counts().items()),
            "cascades": int(d["cascaded"].sum()),
        })
    s = pd.DataFrame(summary)
    b = s[s["policy"] == POLICIES["always_b"]].iloc[0]
    r = s[s["policy"] == POLICIES["routed"]].iloc[0]
    quality_ratio = r["groundedness"] / b["groundedness"] if b["groundedness"] else float("nan")
    cost_ratio = r["total_cost_usd"] / b["total_cost_usd"] if b["total_cost_usd"] else float("nan")
    md = ["# Router evaluation (V1, answerable golden questions, real models)", "",
          f"Generator: **{'REAL LLM' if provider.real else 'SIMULATED'}**. Costs are OpenRouter-reported usage.cost.", "",
          s.to_markdown(index=False), "",
          f"Routed vs always-Model-B: groundedness ratio {quality_ratio:.2f} (target >= 0.95), "
          f"cost ratio {cost_ratio:.2f} (target <= 0.40).", "",
          f"Target met: **{'yes' if quality_ratio >= 0.95 and cost_ratio <= 0.40 else 'no'}**.", "",
          "Sample size is 21 questions; differences of one or two questions are not meaningful.", ""]
    (config.REPORTS_DIR / "router_eval.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
