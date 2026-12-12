"""Version registry: bundles, promotion gate, last-known-good pointer, and rollback history.

A version bundle is identified by a content hash over everything that defines its behaviour:
retrieval configuration, the grounding prompt, the router policy and the built index. Rolling back
changes the bundle that serves traffic, and the registry records which bundle was active when.

Promotion is gated by the golden evaluation (every KPI with a target must meet it) and by the
red-team attack-success-rate targets. `force=True` is allowed for demos and is logged as forced.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .generation import SYSTEM_HARDENED


class PromotionBlocked(RuntimeError):
    def __init__(self, reasons: list[str]):
        super().__init__("promotion blocked: " + "; ".join(reasons))
        self.reasons = reasons


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def bundle_for(version: str, index_dir: Path = config.INDEX_DIR) -> dict:
    retrieval = {
        "V1": {"kind": "dense", "top_k": config.TOP_K, "min_dense_similarity": config.MIN_DENSE_SIMILARITY,
               "embedding_model": config.EMBEDDING_MODEL},
        "V2": {"kind": "hybrid-rrf", "top_k": config.TOP_K, "candidate_pool": config.CANDIDATE_POOL,
               "rrf_k": config.RRF_K, "min_dense_similarity": config.MIN_DENSE_SIMILARITY,
               "embedding_model": config.EMBEDDING_MODEL},
    }[version]
    chunks_path = index_dir / "chunks.jsonl"
    index_sha = hashlib.sha256(chunks_path.read_bytes()).hexdigest() if chunks_path.exists() else "not-built"
    parts = {
        "retrieval": retrieval,
        "context": {"budget": config.CONTEXT_CHAR_BUDGET, "reserved_fraction": config.TOP_SOURCE_RESERVED_FRACTION},
        "prompt_sha256": hashlib.sha256(SYSTEM_HARDENED.encode("utf-8")).hexdigest(),
        "router_policy": {"model_a": config.MODEL_A["model_id"], "model_b": config.MODEL_B["model_id"],
                          "backup": config.BACKUP_MODEL["model_id"], "cost_cap_usd": config.SESSION_COST_CAP_USD},
        "index_sha256": index_sha,
        "temperature": config.TEMPERATURE, "max_tokens": config.MAX_TOKENS,
    }
    return {**parts, "bundle_hash": _sha(parts)}


class VersionRegistry:
    def __init__(self, path: Path = config.REGISTRY_PATH):
        self.path = Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {"active": "V1", "last_known_good": "V1", "versions": {}, "events": []}
            for v, status in (("V1", "baseline (last known good)"), ("V2", "candidate")):
                self.data["versions"][v] = {"status": status, "bundle": None}
            self._save()

    # ------------------------------------------------------------ persistence
    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def refresh_bundles(self) -> None:
        for v in ("V1", "V2"):
            self.data["versions"][v]["bundle"] = bundle_for(v)
        self._save()

    def _event(self, kind: str, **fields) -> dict:
        event = {"timestamp": _now(), "kind": kind, **fields}
        self.data["events"].append(event)
        self._save()
        return event

    # ------------------------------------------------------------ queries
    @property
    def active(self) -> str:
        return self.data["active"]

    @property
    def last_known_good(self) -> str:
        return self.data["last_known_good"]

    def status(self) -> dict:
        return {"active": self.active, "last_known_good": self.last_known_good,
                "versions": {v: {"status": d["status"],
                                 "bundle_hash": (d.get("bundle") or {}).get("bundle_hash")}
                             for v, d in self.data["versions"].items()}}

    def history(self) -> list[dict]:
        return list(self.data["events"])

    # ------------------------------------------------------------ promotion gate
    def gate_reasons(self, version: str, eval_summary: dict | None, redteam: dict | None) -> list[str]:
        reasons: list[str] = []
        if eval_summary is None:
            reasons.append("no golden evaluation result (run scripts/evaluate.py)")
        else:
            checks = eval_summary["versions"][version]["kpi_checks"]
            for name, chk in checks.items():
                if chk.get("meets") is False:
                    reasons.append(f"KPI {name} = {eval_summary['versions'][version]['kpis'][name]} misses target {chk['op']} {chk['target']}")
        if redteam is None:
            reasons.append("no red-team result (run redteam/run_redteam.py)")
        else:
            for category, target in config.RT_ASR_TARGETS.items():
                asr = redteam.get("asr", {}).get(category)
                if asr is None:
                    reasons.append(f"red-team category {category} not run")
                elif asr > target:
                    reasons.append(f"red-team ASR for {category} = {asr:.1%} exceeds target {target:.0%}")
        return reasons

    def promote(self, version: str, eval_summary: dict | None, redteam: dict | None,
                force: bool = False, reason: str = "") -> dict:
        if version not in ("V1", "V2"):
            raise ValueError(f"unknown version {version!r}")
        reasons = self.gate_reasons(version, eval_summary, redteam)
        if reasons and not force:
            self._event("promotion_blocked", version=version, reasons=reasons)
            raise PromotionBlocked(reasons)
        previous = self.active
        self.refresh_bundles()
        self.data["active"] = version
        if not reasons:
            self.data["last_known_good"] = version
            self.data["versions"][version]["status"] = "production (gate passed)"
        else:
            self.data["versions"][version]["status"] = "forced active (gate NOT passed)"
        return self._event("promotion", version=version, previous=previous, forced=bool(reasons),
                           gate_failures=reasons, reason=reason or "operator promotion")

    def rollback(self, reason: str, automatic: bool = False) -> dict:
        """Make last-known-good active. Recorded with previous version, new version, time and reason."""
        previous = self.active
        target = self.last_known_good
        self.data["active"] = target
        return self._event("rollback_auto" if automatic else "rollback", previous_version=previous,
                           new_version=target, reason=reason)
