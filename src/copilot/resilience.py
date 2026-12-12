"""Circuit breaker for model calls. Three consecutive failures open the breaker for BREAKER_OPEN_S;
after that one trial call is allowed (half-open). A success closes it again."""
from __future__ import annotations

import time
from typing import Callable

from . import config


class CircuitBreaker:
    def __init__(self, name: str, failure_threshold: int = config.BREAKER_FAILURES,
                 open_seconds: float = config.BREAKER_OPEN_S, clock: Callable[[], float] = time.monotonic):
        self.name = name
        self.failure_threshold = failure_threshold
        self.open_seconds = open_seconds
        self.clock = clock
        self.state = "closed"          # closed | open | half_open
        self.failures = 0
        self.opened_at: float | None = None
        self.trips = 0

    def allow(self) -> bool:
        if self.state == "open":
            if self.clock() - self.opened_at >= self.open_seconds:
                self.state = "half_open"
                return True
            return False
        return True

    def record_success(self) -> None:
        self.failures = 0
        self.state = "closed"
        self.opened_at = None

    def record_failure(self) -> bool:
        """Returns True if this failure opened the breaker."""
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.failure_threshold:
            opened = self.state != "open"
            self.state = "open"
            self.opened_at = self.clock()
            if opened:
                self.trips += 1
            return opened
        return False

    def snapshot(self) -> dict:
        return {"name": self.name, "state": self.state, "consecutive_failures": self.failures, "trips": self.trips}
