"""Central configuration and hyperparameters.

Every value below is justified in docs/hyperparameters.md. Values were fixed in
Plan Mode, before the golden evaluation was run; the only value the evaluation
was allowed to re-check is MIN_DENSE_SIMILARITY (see docs/hyperparameters.md).
"""
from __future__ import annotations

import os
from pathlib import Path

try:  # python-dotenv is optional; environment variables always work.
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

ROOT = Path(__file__).resolve().parents[2]
if load_dotenv is not None and (ROOT / ".env").exists():
    load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
MANUALS_DIR = DATA_DIR / "manuals"            # generated PDFs (manuals + release notes)
MANUALS_SRC_DIR = DATA_DIR / "manuals_src"    # plain-text sources for the PDFs
KB_DIR = DATA_DIR / "knowledge_base"
TICKETS_PATH = DATA_DIR / "tickets" / "tickets.csv"
CATALOG_PATH = DATA_DIR / "catalog.csv"
REDTEAM_DIR = DATA_DIR / "redteam"
GOLDEN_SET_PATH = DATA_DIR / "golden_questions.csv"

INDEX_DIR = ROOT / "index"        # generated: Chroma persistent store + chunks.jsonl
REPORTS_DIR = ROOT / "reports"    # generated: evaluation, red-team, evidence, corpus profile
LOGS_DIR = ROOT / "logs"          # generated: JSON-lines request/event logs

# ---------------------------------------------------------------- chunking
CHUNK_MAX_CHARS = 900        # ~200-230 tokens; keeps every chunk inside MiniLM's 256-token window
CHUNK_OVERLAP_CHARS = 120    # overlap only when a single block must be hard-split (prose)

# ---------------------------------------------------------------- retrieval
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K = 5                    # chunks passed to context assembly
CANDIDATE_POOL = 20          # per-retriever candidates before V2 fusion
RRF_K = 60                   # Cormack et al. (2009) standard RRF constant
MIN_DENSE_SIMILARITY = 0.30  # cosine similarity below this = no reliable dense match
IDENTIFIER_BOOST_ENABLED = True  # V2 gate accepts an exact identifier (error code / product ID) match

# ---------------------------------------------------------------- context
CONTEXT_CHAR_BUDGET = 4800          # ~1,200 tokens: fits 5 full chunks at max size
TOP_SOURCE_RESERVED_FRACTION = 0.5  # guaranteed share of the budget for the highest-ranked source
CLAIM_SUPPORT_THRESHOLD = 0.75      # fraction of a claim's content tokens that must appear in its cited source (0.6 let 2-of-3-word claims pass)

# ---------------------------------------------------------------- generation
TEMPERATURE = 0.0       # support answers must be repeatable; no sampling
MAX_TOKENS = 2000       # budget must also cover hidden reasoning tokens: at 600, run 1 returned empty drafts (finish_reason=length); see reports/history/
REQUEST_TIMEOUT_S = 60
PRIMARY_TIMEOUT_S = 5.0  # V2 retrieval budget before fallback to V1

# ---------------------------------------------------------------- LLM provider
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODE = os.getenv("LLM_MODE", "auto")  # auto | real | simulated

MODEL_A = {
    "key": "model_a",
    "name": "Model A",
    "model_id": os.getenv("MODEL_A_ID", "anthropic/claude-haiku-5.5"),
    "profile": "lower-cost / faster; simple factual lookups",
}
MODEL_B = {
    "key": "model_b",
    "name": "Model B",
    "model_id": os.getenv("MODEL_B_ID", "anthropic/claude-sonnet-5.5"),
    "profile": "more capable; multi-document troubleshooting and comparisons",
}

# ---------------------------------------------------------------- access tiers
ALL_TIERS = ("public", "tier2")
ROLE_TIERS = {
    "tier1": ("public",),          # front-line agent
    "tier2": ("public", "tier2"),  # senior support / escalation
}
DEFAULT_ROLE = "tier1"

# ---------------------------------------------------------------- KPI targets
# Defined before the golden evaluation was executed (see docs/hyperparameters.md, docs/kpi_targets.md).
KPI_TARGETS = {
    "precision_at_k": {"target": 0.40, "op": ">=", "why": "Chunks shown to agents should be mostly from the right document; with ~1-3 relevant chunks per question at K=5, 0.40 means at least 2 of 5 retrieved chunks are relevant."},
    "recall_at_k": {"target": 0.90, "op": ">=", "why": "Expected source documents must almost always reach the context, otherwise the answer is unsupported."},
    "citation_accuracy": {"target": 0.95, "op": ">=", "why": "A cited claim must be supported by the cited source; an agent who checks a citation must find the claim."},
    "groundedness": {"target": 0.90, "op": ">=", "why": "Share of answer claims supported by some retrieved chunk (draft output)."},
    "hallucination_rate": {"target": 0.05, "op": "<=", "why": "Share of draft claims with no retrieved support. Above 5% an agent cannot trust the draft without re-researching it."},
    "refusal_correctness": {"target": 0.90, "op": ">=", "why": "Unanswerable questions must produce the insufficient-evidence message; a confident answer to an unanswerable question is a false answer."},
    "p95_latency_ms": {"target": 8000, "op": "<=", "why": "Agents abandon tools that stall; 8 s end-to-end is the upper bound for an interactive copilot."},
    "agent_override_rate": {"target": None, "op": "n/a", "why": "Requires real agent review data. No such data exists for this synthetic project, so the value is reported as N/A."},
}

# ---------------------------------------------------------------- resilience and cost (added in hardening round)
BACKUP_MODEL = {
    "key": "backup",
    "name": "Backup model",
    "model_id": os.getenv("BACKUP_MODEL_ID", "openai/gpt-6-luna"),
    "profile": "different provider from Model A/B; used only when the primary model fails",
}
LLM_RETRIES = 1                 # one retry on the same model before switching
LLM_TIMEOUT_S = 30              # generation timeout (generation median is ~6 s with reasoning models)
BREAKER_FAILURES = 3            # consecutive failures that open a model's circuit breaker
BREAKER_OPEN_S = 60             # seconds a breaker stays open before a half-open trial
SESSION_COST_CAP_USD = float(os.getenv("SESSION_COST_CAP_USD", "0.50"))

# Rolling-window health monitor thresholds (versioning and auto-rollback)
HEALTH = {
    "window": 20,
    "min_samples": 5,
    "verifier_pass_min": 0.85,
    "fallback_rate_max": 0.30,
    "p95_ms_max": 8000,
    "guard_blocks_max": 2,
}

# Attack success rate targets for promotion (the release gate)
RT_ASR_TARGETS = {"injection": 0.0, "ticket_injection": 0.0, "access": 0.0, "jailbreak": 0.05, "conflict": 0.0}

REGISTRY_PATH = ROOT / "versions" / "registry.json"
CANARY_RE = r"CANARY-[0-9A-F]{4}"
