"""Shared fixtures. Tests build their own index in a temp directory and use deterministic fakes;
the only tests that call a real model are in tests/test_llm_real.py and are opt-in."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from copilot.llm import LLMProvider, LLMResult  # noqa: E402


class FakeProvider(LLMProvider):
    """Deterministic stand-in for an LLM: returns a canned text and counts calls.
    Labelled FAKE in test names/output; it is not evidence of real model behaviour."""
    name = "fake"
    real = False

    def __init__(self, text: str):
        self.text = text
        self.calls = 0
        self.last_messages = None

    def complete(self, messages, model_id, temperature, max_tokens):
        self.calls += 1
        self.last_messages = messages
        return LLMResult(text=self.text, model_id=f"fake:{model_id}", provider=self.name, real=False, latency_ms=0.0)


@pytest.fixture(scope="session")
def index(tmp_path_factory):
    from copilot.corpus import build_chunks
    from copilot.index import CorpusIndex
    idx = CorpusIndex(tmp_path_factory.mktemp("index"))
    idx.build(build_chunks())
    return idx


@pytest.fixture
def logdir(tmp_path):
    return tmp_path / "logs"


@pytest.fixture
def fake():
    return FakeProvider
