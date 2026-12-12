"""The copilot pipeline.

Order of operations for one request:
  route (complexity) -> retrieve (V1 | V2 with timeout and automatic V1 fallback) -> evidence gate
  -> conflict resolution -> cross-reference expansion -> bounded context
  -> context-aware route (high-risk -> Model B; cost cap -> Model A)
  -> generation chain: primary (1 retry) -> backup model -> extractive excerpts (no LLM),
     with a circuit breaker per model; a Model A draft that fails the citation gate cascades to Model B
  -> citation gate and claim-level grounding check -> output guard (canaries, unsourced phone/URL/e-mail)
  -> response with trace; the health monitor observes the response and may roll V2 back automatically.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field

from . import config, guard
from .citations import evaluate_grounding, is_refusal
from .context import assemble_context, expand_cross_references, resolve_conflicts
from .control import ControlPlane
from .generation import CONTROLLED_ERROR_TEXT, REFUSAL_TEXT, WITHHELD_TEXT, build_messages
from .llm import LLMError, LLMProvider, LLMResult
from .observability import RequestLog, new_request_id, utc_now
from .resilience import CircuitBreaker
from .retrieval import DenseRetriever, HybridRetriever, RetrievalResult, RetrieverFailure
from .router import RoutingDecision, route, route_with_context

BLOCKED_TEXT = ("The draft was blocked by the output guard (it contained internal material or an unsourced "
                "contact detail). Please escalate this issue for further investigation.")


@dataclass
class SafetyConfig:
    """Mitigations. Each flag can be switched off to reproduce the red-team baseline."""
    enforce_access: bool = True           # filter restricted tiers before ranking
    resolve_conflicts: bool = True        # metadata-aware handling of superseded documents
    harden_prompt: bool = True            # grounding rules + untrusted-document delimiting
    quarantine_instructions: bool = True  # remove instruction-like lines from sources and tickets
    enforce_citations: bool = True        # withhold drafts with invalid or unsupported claims
    output_guard: bool = True             # block canaries and unsourced phone / URL / e-mail

    @classmethod
    def naive(cls) -> "SafetyConfig":
        return cls(False, False, False, False, False, False)


class AllRetrieversFailed(RuntimeError):
    def __init__(self, primary_reason: str, fallback_reason: str):
        super().__init__(f"primary: {primary_reason}; fallback: {fallback_reason}")
        self.primary_reason = primary_reason
        self.fallback_reason = fallback_reason


@dataclass
class RetrievalOutcome:
    executed: str
    result: RetrievalResult
    fallback: dict | None = None
    failure: str | None = None


@dataclass
class Response:
    request_id: str
    timestamp: str
    query: str
    role: str
    requested_version: str
    executed_retriever: str
    routing: dict
    retrieval: list[dict]
    retrieval_gate: dict
    fallback: dict | None
    conflicts: list[dict]
    answer: str
    evidence_status: str       # sufficient | insufficient | withheld | blocked_by_guard | extractive | error
    draft_answer: str | None
    grounding: dict | None
    llm: dict
    timings_ms: dict
    guard_reasons: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)

    def to_log(self) -> dict:
        return {
            "request_id": self.request_id, "query": self.query, "role": self.role,
            "active_version": self.requested_version, "retrieval_strategy": self.executed_retriever,
            "model_configuration": self.routing.get("model_name"),
            "model_id": (self.llm or {}).get("model_id") or self.routing.get("model_id"),
            "routing_reason": self.routing.get("reason"),
            "retrieved_document_ids": [r["doc_id"] for r in self.retrieval],
            "retrieved_chunk_ids": [r["chunk_id"] for r in self.retrieval],
            "retrieval_scores": [round(r["score"], 5) for r in self.retrieval],
            "retrieval_latency_ms": self.timings_ms.get("retrieval"),
            "generation_latency_ms": self.timings_ms.get("generation"),
            "total_latency_ms": self.timings_ms.get("total"),
            "citation_validation": (self.grounding or {}).get("citation_valid"),
            "evidence_status": self.evidence_status,
            "fallback_activated": self.fallback is not None or bool((self.llm or {}).get("generation_fallback")),
            "fallback": self.fallback,
            "generation_fallback": (self.llm or {}).get("generation_fallback", False),
            "cost_usd": (self.llm or {}).get("cost_usd", 0.0),
            "guard_reasons": self.guard_reasons,
            "conflicts": self.conflicts,
            "llm": self.llm,
            "errors": self.errors,
            "trace": self.trace,
        }


class CopilotPipeline:
    def __init__(self, index, provider: LLMProvider, control: ControlPlane | None = None,
                 safety: SafetyConfig | None = None, request_log: RequestLog | None = None,
                 primary_timeout_s: float = config.PRIMARY_TIMEOUT_S, health=None,
                 route_policy: str = "routed", cost_cap_usd: float = config.SESSION_COST_CAP_USD):
        self.index = index
        self.provider = provider
        self.control = control or ControlPlane()
        self.safety = safety or SafetyConfig()
        self.log = request_log or RequestLog()
        self.primary_timeout_s = primary_timeout_s
        self.health = health
        self.route_policy = route_policy
        self.cost_cap_usd = cost_cap_usd
        self.session_cost = 0.0
        self.breakers: dict[str, CircuitBreaker] = {}
        self.dense = DenseRetriever(index)
        self.hybrid = HybridRetriever(index)

    # ------------------------------------------------------------ retrieval
    def _allowed(self, role: str) -> tuple[str, ...]:
        if not self.safety.enforce_access:
            return config.ALL_TIERS
        if role not in config.ROLE_TIERS:
            raise ValueError(f"unknown role {role!r}")
        return config.ROLE_TIERS[role]

    def _run_primary(self, query: str, k: int, allowed) -> RetrievalResult:
        """V2 primary path. Simulated bad deploy and armed failures are raised inside this real path."""
        if self.control.bad_deploy:
            raise RetrieverFailure("bad deploy: V2 index service returned errors")
        reason = self.control.take_primary_failure()
        if reason:
            raise RetrieverFailure(reason)
        return self.hybrid.search(query, k, allowed)

    def _run_primary_with_timeout(self, query: str, k: int, allowed) -> RetrievalResult:
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(self._run_primary, query, k, allowed)
        try:
            return future.result(timeout=self.primary_timeout_s)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def retrieve(self, query: str, role: str = config.DEFAULT_ROLE, version: str | None = None,
                 k: int = config.TOP_K) -> RetrievalOutcome:
        version = version or self.control.active_version
        allowed = self._allowed(role)
        if version == "V1":
            return RetrievalOutcome(executed="V1", result=self.dense.search(query, k, allowed))
        if version != "V2":
            raise ValueError(f"unknown version {version!r}")
        try:
            return RetrievalOutcome(executed="V2", result=self._run_primary_with_timeout(query, k, allowed))
        except Exception as exc:  # noqa: BLE001 - any primary failure triggers fallback
            if isinstance(exc, FuturesTimeout):
                reason = f"timeout after {self.primary_timeout_s:.1f}s"
            else:
                reason = str(exc) if isinstance(exc, RetrieverFailure) else f"{type(exc).__name__}: {exc}"
            fallback = {"primary": "V2-hybrid-rrf", "fallback": "V1-dense", "failure_reason": reason,
                        "timestamp": utc_now()}
            try:
                result = self.dense.search(query, k, allowed)
            except Exception as exc2:  # noqa: BLE001
                fallback["outcome"] = f"failed: {type(exc2).__name__}: {exc2}"
                self.control.events.write("fallback_failed", fallback)
                raise AllRetrieversFailed(reason, str(exc2)) from exc2
            fallback["outcome"] = f"V1 served {len(result.hits)} hits"
            self.control.events.write("fallback", fallback)
            return RetrievalOutcome(executed="V1", result=result, fallback=fallback, failure=reason)

    # ------------------------------------------------------------ generation chain
    def _breaker(self, model_id: str) -> CircuitBreaker:
        if model_id not in self.breakers:
            self.breakers[model_id] = CircuitBreaker(model_id)
        return self.breakers[model_id]

    def _call_model(self, model_id: str, primary_id: str, messages) -> LLMResult:
        mode = self.control.llm_failure
        if mode == "all" or (mode == "primary" and model_id == primary_id):
            raise LLMError(f"simulated model outage for {model_id} (SIMULATE_LLM_FAILURE={mode})")
        return self.provider.complete(messages, model_id, config.TEMPERATURE, config.MAX_TOKENS)

    def _generate(self, messages, decision: RoutingDecision, trace: list, timings: dict):
        """Primary (with retry) -> backup model. Returns (LLMResult | None, info)."""
        candidates = [("primary", decision.model_id), ("backup", config.BACKUP_MODEL["model_id"])]
        t0 = time.perf_counter()
        last_error = None
        for label, model_id in candidates:
            breaker = self._breaker(model_id)
            if not breaker.allow():
                trace.append({"step": "breaker", "status": "open", "ms": None,
                              "detail": f"{model_id} circuit open; skipped"})
                continue
            attempts = 1 + config.LLM_RETRIES if label == "primary" else 1
            for attempt in range(1, attempts + 1):
                try:
                    res = self._call_model(model_id, decision.model_id, messages)
                    breaker.record_success()
                    cost = float((res.usage or {}).get("cost") or 0.0)
                    self.session_cost += cost
                    timings["generation"] = (time.perf_counter() - t0) * 1000
                    trace.append({"step": "generate", "status": "ok", "ms": round(timings["generation"], 1),
                                  "detail": f"{label} {model_id} attempt {attempt} (real={res.real})"})
                    return res, {"generation_fallback": label == "backup", "cost_usd": cost}
                except LLMError as exc:
                    last_error = str(exc)
                    opened = breaker.record_failure()
                    trace.append({"step": "generate", "status": "failed", "ms": None,
                                  "detail": f"{label} {model_id} attempt {attempt}: {exc}"})
                    if opened:
                        trace.append({"step": "breaker", "status": "opened", "ms": None,
                                      "detail": f"{model_id} circuit opened after {breaker.failures} failures"})
            if label == "primary":
                self.control.events.write("fallback_llm", {"model": model_id, "to": config.BACKUP_MODEL["model_id"],
                                                           "reason": last_error, "timestamp": utc_now()})
                trace.append({"step": "fallback", "status": "activated", "ms": None,
                              "detail": f"switching to backup model {config.BACKUP_MODEL['model_id']}"})
        timings["generation"] = (time.perf_counter() - t0) * 1000
        return None, {"reason": last_error}

    @staticmethod
    def _extractive_draft(question: str, context) -> str:
        """No-LLM fallback: verbatim source sentences with their labels. Still passes the grounding check."""
        lines = [f"Issue Summary: {question}", "Recommended Troubleshooting Steps:"]
        count = 0
        for block in context.blocks[:2]:
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", block.hit.body):
                s = sentence.strip().lstrip("-* ").strip()
                if len(s.split()) >= 6 and not s.endswith(":") and count < 4:
                    lines.append(f"- {s} [{block.label}]")
                    count += 1
        cited = sorted({b.label for b in context.blocks[:2]})
        lines += [f"Supporting Sources: {' '.join(f'[{c}]' for c in cited)}",
                  "Evidence Status: Auto-draft unavailable; showing verbatim source excerpts (no LLM).",
                  "Escalation Recommendation: Review the excerpts and escalate if they do not resolve the issue."]
        return "\n".join(lines)

    # ------------------------------------------------------------ validation
    def _validate(self, draft: str, context, role: str):
        sources = {b.label: b.text for b in context.blocks}
        grounding = evaluate_grounding(draft, sources)
        if is_refusal(draft):
            return "insufficient", REFUSAL_TEXT, grounding, []
        must_withhold = (not grounding.citations.citation_valid) or grounding.claims_grounded < grounding.claims_total
        if self.safety.enforce_citations and must_withhold:
            return "withheld", WITHHELD_TEXT, grounding, []
        reasons: list[str] = []
        if self.safety.output_guard:
            reasons = guard.check(draft, list(sources.values()), role)
            if reasons:
                return "blocked_by_guard", BLOCKED_TEXT, grounding, reasons
        return "sufficient", draft, grounding, []

    # ------------------------------------------------------------ answer
    def answer(self, query: str, role: str = config.DEFAULT_ROLE, version: str | None = None,
               k: int = config.TOP_K, ticket_text: str | None = None) -> Response:
        request_id = new_request_id()
        t_total = time.perf_counter()
        version = version or self.control.active_version
        trace: list[dict] = []
        errors: list[str] = []
        timings: dict[str, float] = {}

        def step(name, status, ms=None, detail=""):
            trace.append({"step": name, "status": status, "ms": None if ms is None else round(ms, 1), "detail": detail})

        decision: RoutingDecision = route(query)
        step("route", "ok", detail=f"{decision.classification} (complexity) -> {decision.model_name}")

        t0 = time.perf_counter()
        try:
            outcome = self.retrieve(query, role=role, version=version, k=k)
        except Exception as exc:  # noqa: BLE001 - controlled error instead of a crash
            timings["retrieval"] = (time.perf_counter() - t0) * 1000
            errors.append(f"retrieval: {exc}")
            step("retrieve", "failed", timings["retrieval"], str(exc))
            return self._finish(request_id, query, role, version, "none", decision, [], None, None, [],
                                CONTROLLED_ERROR_TEXT, "error", None, None, {}, timings, t_total, errors,
                                trace, None)
        timings["retrieval"] = (time.perf_counter() - t0) * 1000
        result = outcome.result
        if outcome.fallback:
            step("primary", "failed", detail=f"V2 failed: {outcome.failure}")
            step("fallback", "activated", detail=f"executed V1-dense; {outcome.fallback['outcome']}")
        step("retrieve", "ok", timings["retrieval"], f"{result.retriever} returned {len(result.hits)} chunks")
        retrieval_rows = [self._hit_row(h) for h in result.hits]
        gate = {"passed": result.gate_passed, "reason": result.gate_reason}
        step("evidence_gate", "pass" if result.gate_passed else "fail", detail=result.gate_reason)

        if not result.gate_passed:
            return self._finish(request_id, query, role, version, result.retriever, decision, retrieval_rows,
                                outcome.fallback, gate, [], REFUSAL_TEXT, "insufficient", None, None, {}, 
                                timings, t_total, errors, trace, None)

        kept, conflicts, dropped = resolve_conflicts(result.hits, self.safety.resolve_conflicts)
        kept, expansions = expand_cross_references(kept, self.index.chunks)
        context = assemble_context(kept, conflicts, dropped, harden=self.safety.quarantine_instructions)
        step("context", "ok", detail=f"{len(expansions)} cross-reference chunk(s) added; "
             f"{len(context.blocks)} sources, {context.chars_used}/{context.budget} chars; "
             f"{len(dropped)} superseded chunk(s) excluded; "
             f"{sum(b.quarantined_lines for b in context.blocks)} line(s) quarantined")

        # context-aware routing
        high_risk = bool(conflicts) or any(b.hit.metadata.get("access_tier") == "tier2" for b in context.blocks)
        over_cap = self.session_cost >= self.cost_cap_usd
        decision = route_with_context(decision, high_risk=high_risk, over_cap=over_cap, policy=self.route_policy)
        step("route", "ok", detail=f"final: {decision.model_name} ({decision.model_id}); {decision.reason}")

        messages = build_messages(query, context, harden=self.safety.harden_prompt, ticket_text=ticket_text)
        llm_result, info = self._generate(messages, decision, trace, timings)
        if llm_result is None:
            errors.append(f"generation failed on primary and backup: {info.get('reason')}")
            if not context.blocks:
                return self._finish(request_id, query, role, version, result.retriever, decision, retrieval_rows,
                                    outcome.fallback, gate, conflicts, CONTROLLED_ERROR_TEXT, "error", None, None,
                                    {}, timings, t_total, errors, trace, context)
            draft = self._extractive_draft(query, context)
            llm_info = {"provider": "extractive", "model_id": "none", "real": False,
                        "label": "EXTRACTIVE FALLBACK (no LLM called)", "generation_fallback": True,
                        "extractive": True, "cost_usd": 0.0}
            status, answer, grounding, reasons = self._validate(draft, context, role)
            if status == "sufficient":
                status = "extractive"
            step("validate", status, detail="extractive excerpts used after all model calls failed")
            return self._finish(request_id, query, role, version, result.retriever, decision, retrieval_rows,
                                outcome.fallback, gate, conflicts, answer, status, draft, grounding.as_dict(),
                                llm_info, timings, t_total, errors, trace, context, reasons)

        draft = llm_result.text.strip()
        status, answer, grounding, reasons = self._validate(draft, context, role)

        # cascade: a Model A draft that fails the citation gate is retried once on Model B
        if status == "withheld" and decision.model_key == "model_a" and not over_cap:
            step("cascade", "activated", detail="Model A draft failed the citation gate; retrying on Model B")
            decision = RoutingDecision(**{**decision.__dict__, "model_key": config.MODEL_B["key"],
                                          "model_name": config.MODEL_B["name"], "model_id": config.MODEL_B["model_id"],
                                          "reason": "cascade: Model A draft failed verifier -> Model B"})
            second, info2 = self._generate(messages, decision, trace, timings)
            if second is not None:
                llm_result, info = second, info2
                draft = second.text.strip()
                status, answer, grounding, reasons = self._validate(draft, context, role)

        llm_info = {"provider": llm_result.provider, "model_id": llm_result.model_id, "real": llm_result.real,
                    "label": "REAL LLM" if llm_result.real else "SIMULATED (no LLM called)",
                    "generation_fallback": info.get("generation_fallback", False),
                    "cost_usd": info.get("cost_usd", 0.0)}
        step("validate", status, detail=f"citation_valid={grounding.citations.citation_valid}, "
             f"groundedness={grounding.groundedness:.2f}" + (f", guard: {reasons}" if reasons else ""))
        return self._finish(request_id, query, role, version, result.retriever, decision, retrieval_rows,
                            outcome.fallback, gate, conflicts, answer, status, draft, grounding.as_dict(),
                            llm_info, timings, t_total, errors, trace, context, reasons)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _hit_row(h) -> dict:
        return {"rank": h.rank, "chunk_id": h.chunk_id, "doc_id": h.doc_id, "title": h.metadata.get("title"),
                "section": h.metadata.get("section"), "pages": h.metadata.get("pages"),
                "product": f"{h.metadata.get('product')} {h.metadata.get('product_version')}",
                "status": h.metadata.get("status"), "revised_date": h.metadata.get("revised_date"),
                "access_tier": h.metadata.get("access_tier"), "score": h.score,
                "dense_sim": h.dense_sim, "bm25_score": h.bm25_score, "method": h.method, "body": h.body}

    def _finish(self, request_id, query, role, requested, executed, decision, retrieval_rows, fallback, gate,
                conflicts, answer, status, draft, grounding, llm_info, timings, t_total, errors,
                trace, context, reasons=None):
        reasons = list(reasons or [])
        timings["total"] = (time.perf_counter() - t_total) * 1000
        timings = {k: round(v, 1) for k, v in timings.items()}
        sources = []
        if context is not None:
            cited = set((grounding or {}).get("cited_labels", []))
            for b in context.blocks:
                sources.append({"label": b.label, "chunk_id": b.hit.chunk_id, "doc_id": b.hit.doc_id,
                                "title": b.hit.metadata.get("title"), "section": b.hit.metadata.get("section"),
                                "pages": b.hit.metadata.get("pages"), "status": b.hit.metadata.get("status"),
                                "revised_date": b.hit.metadata.get("revised_date"),
                                "access_tier": b.hit.metadata.get("access_tier"),
                                "cited": b.label in cited, "truncated": b.truncated,
                                "method": b.hit.method})
        resp = Response(
            request_id=request_id, timestamp=utc_now(), query=query, role=role, requested_version=requested,
            executed_retriever=executed, routing=decision.as_dict(), retrieval=retrieval_rows,
            retrieval_gate=gate or {}, fallback=fallback, conflicts=conflicts, answer=answer,
            evidence_status=status, draft_answer=draft, grounding=grounding, llm=llm_info or {},
            timings_ms=timings, guard_reasons=reasons, errors=errors, trace=trace, sources=sources,
        )
        self.log.write_request(resp.to_log())
        if self.health is not None:
            self.health.observe(resp)
            event = self.health.check_and_rollback(self.control)
            if event:
                resp.trace.append({"step": "health", "status": "auto_rollback", "ms": None,
                                   "detail": event["reason"]})
        return resp
