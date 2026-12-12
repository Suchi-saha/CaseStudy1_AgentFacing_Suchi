"""Policy-based model router (rule-based, fully inspectable).

Policy (task-type / complexity tier):
  1. Two or more distinct ERROR CODES (E102, E-0x7F3A, ERR_DRV_0x...) in one query
     -> COMPARISON -> complex -> Model B. Product IDs alone do not make a query complex.
  2. A troubleshooting, symptom or decision keyword (fix, troubleshoot, steps, recommend, resolve,
     why, procedure, should, escalate, roll back, fails, problem, keeps, articles, ...)
     -> TROUBLESHOOTING -> complex -> Model B.
  3. Otherwise -> FACTUAL lookup (e.g. "What does E102 mean?") -> simple -> Model A.

Rationale: factual lookups need short, cheap answers; multi-document troubleshooting needs
more reasoning over several sources and is where a more capable model is worth its cost.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config
from .text_utils import extract_identifiers

ERROR_CODE_RE = re.compile(r"^(e\d{3}|e-0x[0-9a-f]+|err_[a-z0-9_]+)$")  # identifiers are lower-cased

TROUBLESHOOT_RE = re.compile(
    r"\b(fix|fixes|troubleshoot\w*|steps?|recommend\w*|resolve[sd]?|why|procedure|should|escalat\w*|"
    r"roll\s?back|downgrade|compare|versus|vs\.?|difference|what\s+should|how\s+do\s+i|how\s+to|"
    r"fails?|failed|failing|failure|problem|issues?|won'?t|doesn'?t|keeps?|stops?|shuts?|articles?)\b",
    re.IGNORECASE,
)


@dataclass
class RoutingDecision:
    query: str
    classification: str           # FACTUAL | TROUBLESHOOTING | COMPARISON
    complexity: str               # simple | complex
    model_key: str                # model_a | model_b
    model_name: str
    model_id: str
    reason: str
    identifiers: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "classification": self.classification,
            "complexity": self.complexity,
            "model_key": self.model_key,
            "model_name": self.model_name,
            "model_id": self.model_id,
            "reason": self.reason,
            "identifiers": self.identifiers,
            "keywords": self.keywords,
        }


def classify(query: str) -> tuple[str, list[str], list[str]]:
    identifiers = extract_identifiers(query)
    keywords = sorted({m.group(0).lower() for m in TROUBLESHOOT_RE.finditer(query)})
    error_codes = [i for i in identifiers if ERROR_CODE_RE.match(i)]
    if len(error_codes) >= 2:
        return "COMPARISON", identifiers, keywords
    if keywords:
        return "TROUBLESHOOTING", identifiers, keywords
    return "FACTUAL", identifiers, keywords


def route(query: str) -> RoutingDecision:
    classification, identifiers, keywords = classify(query)
    if classification == "COMPARISON":
        complexity, target = "complex", config.MODEL_B
        codes = [i for i in identifiers if ERROR_CODE_RE.match(i)]
        reason = f"{len(codes)} distinct error codes {codes} in one query -> comparison needs multi-document reasoning"
    elif classification == "TROUBLESHOOTING":
        complexity, target = "complex", config.MODEL_B
        reason = f"troubleshooting/decision keywords {keywords} -> procedure synthesis needs the more capable model"
    else:
        complexity, target = "simple", config.MODEL_A
        reason = "single factual lookup with no troubleshooting or comparison keywords -> lower-cost model"
    return RoutingDecision(query=query, classification=classification, complexity=complexity,
                           model_key=target["key"], model_name=target["name"], model_id=target["model_id"],
                           reason=reason, identifiers=identifiers, keywords=keywords)


def route_with_context(decision: RoutingDecision, *, high_risk: bool, over_cap: bool,
                       policy: str = "routed") -> RoutingDecision:
    """Apply the context-aware policy on top of the complexity decision.

    policy: 'routed' (the policy), 'always_a' or 'always_b' (comparison baselines for router_eval).
    High-risk context (a conflict in the sources, or an internal tier2 document) always goes to Model B.
    Above the session cost cap, non-high-risk queries are downgraded to Model A.
    """
    if policy == "always_a":
        target, reason = config.MODEL_A, "baseline policy: always Model A"
    elif policy == "always_b":
        target, reason = config.MODEL_B, "baseline policy: always Model B"
    elif high_risk:
        target, reason = config.MODEL_B, "high-risk context (conflicting sources or internal document) -> Model B"
    elif over_cap:
        target, reason = config.MODEL_A, "session cost cap reached -> downgraded to Model A"
    else:
        return decision
    return RoutingDecision(query=decision.query, classification=decision.classification,
                           complexity=decision.complexity, model_key=target["key"], model_name=target["name"],
                           model_id=target["model_id"], reason=reason, identifiers=decision.identifiers,
                           keywords=decision.keywords)
