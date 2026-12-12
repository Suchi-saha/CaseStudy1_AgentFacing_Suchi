"""Live-evidence capture for the resilience behaviours added in the hardening round.

1. Primary model outage  -> retry, then backup model (real call to the backup if REAL LLM).
2. All models down        -> extractive excerpts (no LLM), still verified by the grounding check.
3. Bad V2 deployment      -> every V2 call falls back; the health monitor rolls V2 back automatically
                             and the registry records the rollback. Uses a temporary registry file so the
                             project registry is not modified by the demo.
Writes reports/resilience_demo.md and .json
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from copilot import config  # noqa: E402
from copilot.control import ControlPlane  # noqa: E402
from copilot.health import HealthMonitor  # noqa: E402
from copilot.index import CorpusIndex  # noqa: E402
from copilot.llm import get_provider  # noqa: E402
from copilot.observability import EventLog, RequestLog  # noqa: E402
from copilot.pipeline import CopilotPipeline  # noqa: E402
from copilot.versioning import VersionRegistry  # noqa: E402

Q = "What does error E102 mean on the RX-400?"


def trace_lines(resp):
    return [f"{t['step']} [{t['status']}] {t['detail']}" for t in resp.trace]


def main() -> None:
    provider = get_provider()
    index = CorpusIndex(config.INDEX_DIR).load()
    tmp = Path(tempfile.mkdtemp())
    record = {"generator": "REAL LLM" if provider.real else "SIMULATED"}

    control = ControlPlane("V1", EventLog(tmp))
    pipe = CopilotPipeline(index, provider, control, request_log=RequestLog(tmp))

    control.set_llm_failure("primary")
    r1 = pipe.answer(Q, role="tier1")
    record["1_primary_outage"] = {"status": r1.evidence_status, "generation_fallback": r1.llm.get("generation_fallback"),
                                  "model_used": r1.llm.get("model_id"), "trace": trace_lines(r1)}
    control.set_llm_failure("all")
    pipe.breakers.clear()
    r2 = pipe.answer(Q, role="tier1")
    record["2_all_models_down"] = {"status": r2.evidence_status, "answer": r2.answer, "trace": trace_lines(r2)}
    control.set_llm_failure(None)

    registry = VersionRegistry(tmp / "registry.json")
    registry.promote("V2", None, None, force=True, reason="demo: forced to arm bad-deploy rollback")
    control = ControlPlane("V2", EventLog(tmp))
    control.registry = registry
    health = HealthMonitor()
    pipe = CopilotPipeline(index, provider, control, request_log=RequestLog(tmp), health=health)
    control.set_bad_deploy(True)
    rows = []
    for i in range(config.HEALTH["min_samples"] + 1):
        r = pipe.answer(Q, role="tier1")
        rows.append({"request": i + 1, "active_before": r.requested_version, "executed": r.executed_retriever,
                     "fallback": r.fallback is not None, "status": r.evidence_status,
                     "auto_rollback_in_trace": any(t["step"] == "health" for t in r.trace)})
    record["3_bad_deploy_auto_rollback"] = {"requests": rows, "active_after": control.active_version,
                                            "registry_active_after": registry.active,
                                            "rollback_events": [e for e in registry.history() if e["kind"] == "rollback_auto"],
                                            "health_breaches": health.breaches()}

    out_json = config.REPORTS_DIR / "resilience_demo.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    md = [f"# Resilience demonstration ({record['generator']})", "",
          "## 1. Primary model outage (SIMULATE_LLM_FAILURE=primary)",
          f"- Status: **{r1.evidence_status}**; generation fallback: {r1.llm.get('generation_fallback')}; model used: `{r1.llm.get('model_id')}`",
          "", *[f"    {line}" for line in trace_lines(r1)], "",
          "## 2. All models down (SIMULATE_LLM_FAILURE=all)",
          f"- Status: **{r2.evidence_status}**; answer shown to the agent:", "", f"    {r2.answer.splitlines()[0][:300]}", "",
          *[f"    {line}" for line in trace_lines(r2)], "",
          "## 3. Bad V2 deployment: automatic rollback",
          "| Request | Active before | Executed | Fallback | Status | Auto-rollback in trace |", "|---|---|---|---|---|---|"]
    for row in rows:
        md.append(f"| {row['request']} | {row['active_before']} | {row['executed']} | {row['fallback']} | {row['status']} | {row['auto_rollback_in_trace']} |")
    md += ["", f"- Active after: **{control.active_version}** (registry: {registry.active})",
           f"- Health breaches: {health.breaches() or 'none (window reset after rollback)'}",
           f"- Registry rollback events: {[ (e['previous_version'], e['new_version'], e['reason']) for e in record['3_bad_deploy_auto_rollback']['rollback_events']]}", ""]
    (config.REPORTS_DIR / "resilience_demo.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote reports/resilience_demo.md; active after bad deploy: {control.active_version}")


if __name__ == "__main__":
    main()
