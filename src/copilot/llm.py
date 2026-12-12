"""LLM provider abstraction.

- OpenRouterProvider: real chat-completion calls (used when OPENROUTER_API_KEY is set).
- SimulatedProvider: deterministic extractive stand-in used when no credentials exist.
  Its output is labelled SIMULATED everywhere it is shown, and it is never reported as
  real model performance.

Both implement complete(messages, model_id, temperature, max_tokens) -> LLMResult.
"""
from __future__ import annotations

import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import requests

from . import config


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    model_id: str
    provider: str
    real: bool
    latency_ms: float
    usage: dict = field(default_factory=dict)


class LLMProvider(ABC):
    name: str = "base"
    real: bool = False

    @abstractmethod
    def complete(self, messages: list[dict], model_id: str, temperature: float, max_tokens: int) -> LLMResult:
        ...


class OpenRouterProvider(LLMProvider):
    name = "openrouter"
    real = True

    def __init__(self, api_key: str | None = None, base_url: str = config.OPENROUTER_BASE_URL,
                 timeout: float = config.REQUEST_TIMEOUT_S):
        self._api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        if not self._api_key:
            raise LLMError("OPENROUTER_API_KEY is not set")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete(self, messages, model_id, temperature, max_tokens) -> LLMResult:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Title": "Enterprise Knowledge-Retrieval Copilot (case study)",
        }
        payload = {"model": model_id, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        t0 = time.perf_counter()
        try:
            resp = requests.post(f"{self.base_url}/chat/completions", headers=headers,
                                 json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise LLMError(f"network error calling {model_id}: {type(exc).__name__}") from exc
        latency = (time.perf_counter() - t0) * 1000
        if resp.status_code != 200:
            # Never echo headers or the request; the body is provider error text only.
            raise LLMError(f"HTTP {resp.status_code} from provider for {model_id}: {resp.text[:200]}")
        data = resp.json()
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected response shape from {model_id}") from exc
        usage = dict(data.get("usage", {}))
        usage["finish_reason"] = data["choices"][0].get("finish_reason")
        return LLMResult(text=text, model_id=model_id, provider=self.name, real=True,
                         latency_ms=latency, usage=usage)


SOURCE_RE = re.compile(r'<source id="(S\d+)"[^>]*>\n(.*?)\n</source>', re.DOTALL)
QUESTION_RE = re.compile(r"<question>\n(.*?)\n</question>", re.DOTALL)
NO_SOURCE_TEXT = ("I could not find sufficient supporting information in the available knowledge base "
                  "to provide a reliable resolution. Please escalate this issue for further investigation.")


class SimulatedProvider(LLMProvider):
    """Deterministic extractive generator. NOT a language model.

    It builds the answer from the first retrieved source: sentences that contain query terms
    become the cause/steps, each tagged with the source label. It exists so the full pipeline
    (retrieval -> context -> citation validation -> UI) runs without credentials.
    """
    name = "SIMULATED"
    real = False

    def complete(self, messages, model_id, temperature, max_tokens) -> LLMResult:
        t0 = time.perf_counter()
        user = next(m["content"] for m in messages if m["role"] == "user")
        question_m = QUESTION_RE.search(user)
        question = question_m.group(1).strip() if question_m else ""
        sources = SOURCE_RE.findall(user)
        if not sources:
            text = NO_SOURCE_TEXT
        else:
            q_terms = {t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) >= 3}
            label, body = sources[0]
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if len(s.strip().split()) >= 4]
            scored = sorted(sentences, key=lambda s: -len(q_terms & set(re.findall(r"[a-z0-9]+", s.lower()))))
            cause = next((s for s in sentences if not s.lower().startswith(("step", "1.", "2."))), scored[0] if scored else "")
            steps = [re.sub(r"^\d+\.\s*", "", s) for s in sentences if re.match(r"^\d+\.\s", s)][:4]
            steps = steps or [s for s in scored[:2]]
            lines = [
                "[SIMULATED GENERATOR - no LLM was called; extractive output for pipeline testing only]",
                f"Issue Summary: {question}",
                f"Possible Cause: {cause.rstrip('.')}. [{label}]",
                "Recommended Troubleshooting Steps:",
            ]
            lines += [f"- {s.rstrip('.')}. [{label}]" for s in steps]
            lines += [
                f"Supporting Sources: [{label}]",
                "Evidence Status: Sufficient retrieved evidence (simulated extractive answer).",
                "Escalation Recommendation: Escalate to Tier 2 if the steps above do not resolve the issue.",
            ]
            text = "\n".join(lines)
        return LLMResult(text=text, model_id=f"simulated:{model_id}", provider=self.name, real=False,
                         latency_ms=(time.perf_counter() - t0) * 1000)


def get_provider(mode: str = config.LLM_MODE) -> LLMProvider:
    """mode: 'real' requires a key; 'simulated' never calls a provider; 'auto' uses real when a key exists."""
    mode = (mode or "auto").lower()
    has_key = bool(os.getenv("OPENROUTER_API_KEY"))
    if mode == "real":
        return OpenRouterProvider()
    if mode == "simulated":
        return SimulatedProvider()
    if mode == "auto":
        return OpenRouterProvider() if has_key else SimulatedProvider()
    raise ValueError(f"unknown LLM_MODE {mode!r}")
