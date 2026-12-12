"""Agent-facing retrieval copilot (Streamlit). Drafts for human review only; nothing is sent to customers.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from copilot import config  # noqa: E402
from copilot.control import VERSION_INFO, ControlPlane  # noqa: E402
from copilot.health import HealthMonitor  # noqa: E402
from copilot.index import CorpusIndex  # noqa: E402
from copilot.llm import get_provider  # noqa: E402
from copilot.observability import EventLog, RequestLog, read_jsonl  # noqa: E402
from copilot.pipeline import CopilotPipeline, SafetyConfig  # noqa: E402
from copilot.router import route  # noqa: E402
from copilot.versioning import PromotionBlocked, VersionRegistry  # noqa: E402

st.set_page_config(page_title="Support Desk Copilot (draft for agent review)", layout="wide")

BADGES = {
    "sufficient": "SUFFICIENT EVIDENCE",
    "insufficient": "INSUFFICIENT EVIDENCE",
    "withheld": "WITHHELD (unverified draft)",
    "blocked_by_guard": "BLOCKED BY OUTPUT GUARD",
    "extractive": "AUTO-DRAFT UNAVAILABLE: SOURCE EXCERPTS",
    "error": "CONTROLLED ERROR",
}


@st.cache_resource(show_spinner="Loading index and embedding model...")
def load_backend():
    return CorpusIndex(config.INDEX_DIR).load(), get_provider()


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def session_state():
    if "registry" not in st.session_state:
        registry = VersionRegistry()
        control = ControlPlane(registry.active, EventLog(config.LOGS_DIR))
        control.registry = registry
        st.session_state["registry"] = registry
        st.session_state["control"] = control
        st.session_state["health"] = HealthMonitor()
        st.session_state["version_select"] = control.active_version
    return st.session_state["registry"], st.session_state["control"], st.session_state["health"]


# ------------------------------------------------------------------ callbacks
def on_version_change():
    st.session_state["control"].set_version(st.session_state["version_select"], reason="operator selection in UI")


def on_rollback():
    control = st.session_state["control"]
    reason = st.session_state.get("rollback_reason") or "manual rollback requested by operator"
    if control.active_version == "V2":
        control.rollback(reason=reason)
        st.session_state["notice"] = f"Rolled back V2 -> V1 (last-known-good) at {control.history[-1]['timestamp']}"
    st.session_state["version_select"] = control.active_version


def on_promote(force: bool):
    registry = st.session_state["registry"]
    control = st.session_state["control"]
    eval_summary = _json(config.REPORTS_DIR / "evaluation_summary.json")
    redteam = _json(ROOT / "redteam" / "results" / "V2.json")
    try:
        registry.promote("V2", eval_summary, redteam, force=force, reason="promotion from Ops tab")
        control.set_version("V2", reason="promoted V2 via registry")
        st.session_state["notice"] = "V2 promoted" + (" (FORCED: gate not passed, recorded)" if force else "")
    except PromotionBlocked as exc:
        st.session_state["notice"] = "Promotion blocked: " + "; ".join(exc.reasons)
    st.session_state["version_select"] = control.active_version


def on_arm_failure():
    st.session_state["control"].arm_primary_failure()


# ------------------------------------------------------------------ backend
index, provider = load_backend()
registry, control, health = session_state()

with st.sidebar:
    st.header("System controls")
    st.radio("Retrieval version", ["V1", "V2"], key="version_select", on_change=on_version_change,
             format_func=lambda v: VERSION_INFO[v])
    st.markdown(f"**Active pipeline:** `{control.active_version}`  |  last-known-good: `{registry.last_known_good}`")
    st.text_input("Rollback reason", key="rollback_reason", placeholder="e.g. V2 regression on error codes")
    st.button("Roll back V2 -> V1 (last-known-good)", on_click=on_rollback, disabled=control.active_version != "V2")
    if st.session_state.get("notice"):
        st.info(st.session_state["notice"])
    st.divider()
    st.subheader("Release gate")
    st.button("Promote V2 (gated)", on_click=on_promote, args=(False,),
              help="Refused unless the golden evaluation and red-team gates pass.")
    st.button("Promote V2 - FORCE (demo, logged)", on_click=on_promote, args=(True,))
    st.divider()
    st.subheader("Failure simulation")
    st.button("Simulate V2 retriever failure on next query", on_click=on_arm_failure,
              disabled=control.active_version != "V2" or control.primary_failure_armed)
    st.toggle("Simulate bad V2 deployment (every V2 call fails)", value=control.bad_deploy,
              on_change=lambda: control.set_bad_deploy(not control.bad_deploy), key="bad_deploy_toggle")
    outage = st.radio("Simulate model outage", ["off", "primary", "all"], horizontal=True,
                      index=["off", "primary", "all"].index(control.llm_failure or "off"), key="outage_radio")
    if outage != (control.llm_failure or "off"):
        control.set_llm_failure(None if outage == "off" else outage)
    if control.primary_failure_armed:
        st.warning("Failure armed: the next query fails in V2 and falls back to V1.")
    st.divider()
    st.subheader("Health and cost")
    stats = health.stats()
    st.write(f"Window: {stats['samples']} requests; verifier pass "
             f"{'n/a' if stats['verifier_pass_rate'] is None else f'{stats['verifier_pass_rate']:.0%}'}; "
             f"fallback {stats['fallback_rate']:.0%}; P95 {stats['p95_ms']:.0f} ms; guard blocks {stats['guard_blocks']}")
    breaches = health.breaches()
    st.success("Health: green") if not breaches else st.error("Health breach: " + "; ".join(breaches))
    st.write(f"Session cost: ${st.session_state.get('session_cost', 0.0):.4f} (cap ${config.SESSION_COST_CAP_USD:.2f})")
    st.divider()
    st.markdown("**Generator**")
    if provider.real:
        st.success(f"REAL LLM via OpenRouter\nModel A: `{config.MODEL_A['model_id']}`\n"
                   f"Model B: `{config.MODEL_B['model_id']}`\nBackup: `{config.BACKUP_MODEL['model_id']}`")
    else:
        st.warning("SIMULATED generator (no LLM credentials). Answers are extractive and are not real model output.")
    role = st.selectbox("Requesting agent role", list(config.ROLE_TIERS), index=0,
                        help="tier1 sees public documents only; tier2 also sees tier2 documents.")
    st.caption("Drafts are for human review. Nothing is sent to customers.")

pipeline = CopilotPipeline(index, provider, control=control, safety=SafetyConfig(),
                           request_log=RequestLog(config.LOGS_DIR), health=health)
pipeline.session_cost = st.session_state.get("session_cost", 0.0)

tab_copilot, tab_obs, tab_eval = st.tabs(["Copilot", "Observability", "Evaluation, red team & router"])

# ------------------------------------------------------------------ copilot
with tab_copilot:
    st.title("Support desk copilot")
    st.write("Ask a technical question, optionally paste the customer ticket. The draft cites retrieved sources; "
             "if the knowledge base does not support an answer, the copilot says so.")
    if "question" not in st.session_state:
        st.session_state["question"] = "What does error E102 mean on the RX-400?"
    question = st.text_input("Technical question", key="question")
    ticket = st.text_area("Customer ticket (optional; treated as untrusted text)", key="ticket", height=80)
    ask = st.button("Ask", type="primary")

    if ask and question.strip():
        with st.spinner("Retrieving and drafting..."):
            resp = pipeline.answer(question.strip(), role=role, ticket_text=ticket.strip() or None)
        st.session_state["last"] = resp
        st.session_state["session_cost"] = pipeline.session_cost

    last = st.session_state.get("last")
    if last is None:
        st.info("Enter a question and press Ask.")
    else:
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Draft answer (for agent review)")
            st.caption(BADGES.get(last.evidence_status, last.evidence_status.upper()))
            st.markdown(last.answer.replace("\n", "  \n"))
            if last.llm:
                st.caption(f"Generator: {last.llm.get('label')} | model: {last.llm.get('model_id')} | "
                           f"cost ${last.llm.get('cost_usd', 0.0):.5f}")
            if last.evidence_status in ("withheld", "blocked_by_guard") and last.draft_answer:
                with st.expander("Unverified model draft (withheld; for agent investigation only, not for sending)"):
                    st.text(last.draft_answer)
                    g = last.grounding or {}
                    st.write(f"Unsupported claims: {len(g.get('unsupported_claims', []))} of {g.get('claims_total', 0)}")
                    for claim in g.get("unsupported_claims", []):
                        st.write(f"- {claim}")
                    for reason in last.guard_reasons:
                        st.write(f"- guard: {reason}")
            st.subheader("Supporting citations")
            if last.sources:
                st.dataframe(pd.DataFrame([{
                    "label": s["label"], "document": s["doc_id"], "title": s["title"], "section": s["section"],
                    "pages": s["pages"], "status": s["status"], "revision": s["revised_date"], "tier": s["access_tier"],
                    "cited": s["cited"],
                } for s in last.sources]), hide_index=True, use_container_width=True)
            else:
                st.write("No sources were placed in the context for this answer.")
            for c in last.conflicts:
                st.warning(f"Conflict detected in group {c.get('group')}: {c.get('action')}")
        with right:
            st.subheader("Retrieval and routing")
            st.metric("Active pipeline", last.requested_version)
            st.metric("Retriever that executed", last.executed_retriever)
            st.metric("Response latency (total)", f"{last.timings_ms.get('total', 0):,.0f} ms")
            if last.fallback:
                st.error(f"RETRIEVAL FALLBACK: V2 failed ({last.fallback['failure_reason']}). V1 served this request.")
            if last.llm.get("generation_fallback"):
                st.error("GENERATION FALLBACK: primary model unavailable; backup model or extractive excerpts used.")
            st.write(f"Evidence gate: {'passed' if last.retrieval_gate.get('passed') else 'not passed'} - "
                     f"{last.retrieval_gate.get('reason', '')}")
            st.write(f"Routing: **{last.routing['model_name']}** ({last.routing['classification']}) - {last.routing['reason']}")
            if any(t["step"] == "cascade" for t in last.trace):
                st.info("Cascade: Model A draft failed the citation gate; Model B was used.")
        st.subheader("Retrieved sources and scores")
        if last.retrieval:
            st.dataframe(pd.DataFrame([{
                "rank": r["rank"], "document": r["doc_id"], "section": r["section"], "product": r["product"],
                "status": r["status"], "access": r["access_tier"], "method": r["method"],
                "dense similarity": None if r["dense_sim"] is None else round(r["dense_sim"], 3),
                "BM25": None if r["bm25_score"] is None else round(r["bm25_score"], 2),
                "score": round(r["score"], 4),
            } for r in last.retrieval]), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ observability
with tab_obs:
    st.header("Execution trace of the last request")
    last = st.session_state.get("last")
    if last is None:
        st.info("Run a question on the Copilot tab to see its trace.")
    else:
        st.dataframe(pd.DataFrame(last.trace), hide_index=True, use_container_width=True)
    st.subheader("Breakers and health")
    st.json({"breakers": [b.snapshot() for b in pipeline.breakers.values()] or "no model calls yet",
             "health_window": health.stats()})
    st.subheader("Registry history (versions/registry.json)")
    st.dataframe(pd.DataFrame(registry.history()[-30:]) if registry.history() else pd.DataFrame({"info": ["none"]}),
                 hide_index=True, use_container_width=True)
    st.subheader("Request log (requests.jsonl)")
    reqs = read_jsonl(config.LOGS_DIR / "requests.jsonl")[-25:]
    if reqs:
        df = pd.DataFrame([{k: r.get(k) for k in ["timestamp", "request_id", "active_version", "retrieval_strategy",
                                                 "model_configuration", "evidence_status", "total_latency_ms", "cost_usd"]}
                           for r in reqs])
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.line_chart(df.set_index("timestamp")["total_latency_ms"])
    else:
        st.write("No requests yet.")

# ------------------------------------------------------------------ evaluation, red team, router
with tab_eval:
    st.header("Golden-set evaluation (actual results)")
    summary_path = config.REPORTS_DIR / "evaluation_summary.md"
    st.markdown(summary_path.read_text(encoding="utf-8") if summary_path.exists()
                else "Run `python scripts/evaluate.py` to generate the evaluation report.")
    st.header("Red-team catalogue (30 attacks)")
    rt = _json(ROOT / "redteam" / "results" / "V2.json")
    if rt:
        st.caption(f"Generator: {rt['generator_mode']}")
        st.dataframe(pd.DataFrame([{"category": c, "naive ASR": f"{rt['asr_naive'][c]:.0%}",
                                    "mitigated ASR": f"{v:.0%}", "target": f"<= {rt['targets'][c]:.0%}"}
                                   for c, v in rt["asr"].items()]), hide_index=True, use_container_width=True)
    else:
        st.info("Run `python redteam/run_redteam.py --version V2`.")
    st.header("Router evaluation")
    rp = config.REPORTS_DIR / "router_eval.md"
    st.markdown(rp.read_text(encoding="utf-8") if rp.exists() else "Run `python scripts/router_eval.py`.")
    st.header("Model routing (policy demonstration)")
    samples = ["What does error E102 mean?", "Compare errors E102 and E205 and recommend troubleshooting steps.",
               "The router power light is amber and the box keeps shutting off. What should I check?",
               "What is the part number of the RX-400 power supply module?"]
    st.dataframe(pd.DataFrame([{"query": q, "classification": route(q).classification,
                                "selected": route(q).model_name, "model id": route(q).model_id,
                                "reason": route(q).reason} for q in samples]),
                 hide_index=True, use_container_width=True)
