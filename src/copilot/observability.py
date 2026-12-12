"""Structured JSON-lines logging. No external monitoring service is used.

Two files are written under logs/:
  requests.jsonl - one record per answered request (the execution trace)
  events.jsonl   - version switches, rollbacks, failure injections, fallbacks and errors
Keys that look like secrets are removed before anything is written.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import config

SECRET_KEY_RE = re.compile(r"(api[_-]?key|token|secret|authorization|password|credential)", re.IGNORECASE)


def scrub(obj):
    if isinstance(obj, dict):
        return {k: ("<redacted>" if SECRET_KEY_RE.search(str(k)) else scrub(v)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub(v) for v in obj]
    return obj


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class EventLog:
    def __init__(self, directory: Path | None = None, name: str = "events.jsonl"):
        self.path = Path(directory or config.LOGS_DIR) / name
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, kind: str, payload: dict) -> dict:
        record = {"timestamp": utc_now(), "kind": kind, **scrub(payload)}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        return record


class RequestLog(EventLog):
    def __init__(self, directory: Path | None = None):
        super().__init__(directory, name="requests.jsonl")

    def write_request(self, record: dict) -> dict:
        out = {"timestamp": utc_now(), **scrub(record)}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(out, ensure_ascii=False, default=str) + "\n")
        return out


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
