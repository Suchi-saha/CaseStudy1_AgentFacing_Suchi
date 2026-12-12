"""Version control plane: active retrieval version, manual rollback, and failure injection.

The active version is state, and the pipeline reads it on every request, so a rollback changes
the retrieval code path that the next query executes. Every change is recorded as an event
(previous version, new version, timestamp, reason).
"""
from __future__ import annotations

from datetime import datetime, timezone

from .observability import EventLog

VERSIONS = ("V1", "V2")
VERSION_INFO = {
    "V1": "V1 - dense vector retrieval (ChromaDB cosine similarity)",
    "V2": "V2 - hybrid retrieval (dense + BM25, fused with Reciprocal Rank Fusion)",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ControlPlane:
    def __init__(self, active: str = "V2", events: EventLog | None = None):
        if active not in VERSIONS:
            raise ValueError(f"unknown version {active!r}")
        self.active_version = active
        self.events = events or EventLog()
        self.history: list[dict] = []
        self._fail_next_primary = False
        self._fail_reason = "injected by operator (simulated primary retriever failure)"
        self.registry = None          # optional VersionRegistry, kept in step on promote/rollback
        self.bad_deploy = False       # simulated bad V2 deployment: every V2 primary call fails
        self.llm_failure = None       # None | 'primary' | 'all': simulated model outage (raised inside the real call path)

    # ------------------------------------------------------------ versions
    def set_version(self, version: str, reason: str = "operator selection") -> dict | None:
        if version not in VERSIONS:
            raise ValueError(f"unknown version {version!r}")
        if version == self.active_version:
            return None
        event = {"kind": "version_switch", "timestamp": _now(), "previous_version": self.active_version,
                 "new_version": version, "reason": reason}
        self.active_version = version
        self.history.append(event)
        self.events.write(event.pop("kind"), event)
        return event

    def rollback(self, reason: str = "manual rollback requested by operator", automatic: bool = False) -> dict:
        """Roll back from V2 to V1 (last-known-good). Raises if the active version is already V1."""
        if self.active_version != "V2":
            raise RuntimeError(f"rollback applies to V2 -> V1; active version is {self.active_version}")
        event = {"kind": "rollback_auto" if automatic else "rollback", "timestamp": _now(),
                 "previous_version": "V2", "new_version": "V1", "reason": reason}
        if self.registry is not None:
            self.registry.rollback(reason=reason, automatic=automatic)
        self.active_version = "V1"
        self.history.append(event)
        self.events.write(event.pop("kind"), event)
        return event

    # ------------------------------------------------------------ failure simulation
    def arm_primary_failure(self) -> None:
        """The next V2 (primary) retrieval attempt raises RetrieverFailure inside the real code path."""
        self._fail_next_primary = True
        self.events.write("failure_injection_armed", {"target": "V2 primary retriever",
                                                     "timestamp": _now()})

    def disarm_primary_failure(self) -> None:
        self._fail_next_primary = False

    def take_primary_failure(self) -> str | None:
        """Consume the armed failure. Returns the failure reason, or None."""
        if not self._fail_next_primary:
            return None
        self._fail_next_primary = False
        return self._fail_reason

    def set_llm_failure(self, mode: str | None) -> None:
        if mode not in (None, "primary", "all"):
            raise ValueError(f"unknown LLM failure mode {mode!r}")
        self.llm_failure = mode
        self.events.write("llm_failure_toggle", {"mode": mode or "off", "timestamp": _now()})

    def set_bad_deploy(self, on: bool) -> None:
        self.bad_deploy = on
        self.events.write("bad_deploy_toggle", {"enabled": on, "timestamp": _now()})

    @property
    def primary_failure_armed(self) -> bool:
        return self._fail_next_primary
