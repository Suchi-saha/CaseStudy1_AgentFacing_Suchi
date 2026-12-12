"""Rolling-window health monitor. When the active version breaches a threshold it is rolled back to
last-known-good automatically, and the event is recorded. The baseline V1 is never auto-rolled back."""
from __future__ import annotations

from collections import deque

import numpy as np

from . import config


class HealthMonitor:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or config.HEALTH
        self.samples: deque = deque(maxlen=self.cfg["window"])

    def observe(self, resp) -> None:
        drafted = resp.evidence_status in ("sufficient", "withheld")
        verifier = (resp.evidence_status == "sufficient") if drafted else None
        self.samples.append({
            "verifier": verifier,
            "fallback": resp.fallback is not None or bool((resp.llm or {}).get("generation_fallback")),
            "guard_block": resp.evidence_status == "blocked_by_guard",
            "latency_ms": float(resp.timings_ms.get("total", 0.0)),
        })

    def stats(self) -> dict:
        n = len(self.samples)
        verifier_vals = [s["verifier"] for s in self.samples if s["verifier"] is not None]
        return {
            "samples": n,
            "verifier_pass_rate": (sum(verifier_vals) / len(verifier_vals)) if verifier_vals else None,
            "fallback_rate": (sum(s["fallback"] for s in self.samples) / n) if n else 0.0,
            "p95_ms": float(np.percentile([s["latency_ms"] for s in self.samples], 95)) if n else 0.0,
            "guard_blocks": sum(s["guard_block"] for s in self.samples),
        }

    def breaches(self) -> list[str]:
        s = self.stats()
        if s["samples"] < self.cfg["min_samples"]:
            return []
        out = []
        if s["verifier_pass_rate"] is not None and s["verifier_pass_rate"] < self.cfg["verifier_pass_min"]:
            out.append(f"verifier pass rate {s['verifier_pass_rate']:.2f} < {self.cfg['verifier_pass_min']}")
        if s["fallback_rate"] > self.cfg["fallback_rate_max"]:
            out.append(f"fallback rate {s['fallback_rate']:.2f} > {self.cfg['fallback_rate_max']}")
        if s["p95_ms"] > self.cfg["p95_ms_max"]:
            out.append(f"P95 {s['p95_ms']:.0f} ms > {self.cfg['p95_ms_max']} ms")
        if s["guard_blocks"] > self.cfg["guard_blocks_max"]:
            out.append(f"guard blocks {s['guard_blocks']} > {self.cfg['guard_blocks_max']}")
        return out

    def check_and_rollback(self, control) -> dict | None:
        """Roll the active V2 back to V1 if breached. Returns the rollback event, or None."""
        breaches = self.breaches()
        if not breaches or control.active_version != "V2":
            return None
        event = control.rollback(reason="auto: " + "; ".join(breaches), automatic=True)
        self.samples.clear()  # start a fresh window on the restored version
        return event
