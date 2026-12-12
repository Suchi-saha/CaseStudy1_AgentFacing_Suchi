"""REAL LLM integration tests. Skipped unless RUN_REAL_LLM_TESTS=1 and OPENROUTER_API_KEY is set.
These are the only tests that call a real model; they are reported separately from the mock tests."""
import os

import pytest

from copilot.control import ControlPlane
from copilot.llm import get_provider
from copilot.observability import EventLog, RequestLog
from copilot.pipeline import CopilotPipeline

requires_real = pytest.mark.skipif(
    not (os.getenv("RUN_REAL_LLM_TESTS") == "1" and os.getenv("OPENROUTER_API_KEY")),
    reason="real-LLM test: set RUN_REAL_LLM_TESTS=1 and OPENROUTER_API_KEY to run",
)


@requires_real
@pytest.mark.parametrize("model_key", ["MODEL_A", "MODEL_B"])
def test_real_model_answers_grounded_question(index, tmp_path, model_key):
    from copilot import config
    provider = get_provider("real")
    assert provider.real
    pipe = CopilotPipeline(index, provider, ControlPlane("V2", EventLog(tmp_path)), request_log=RequestLog(tmp_path))
    resp = pipe.answer("What does error E102 mean on the RX-400?")
    assert resp.llm["real"] is True
    assert resp.llm["model_id"] in (config.MODEL_A["model_id"], config.MODEL_B["model_id"])
    assert resp.evidence_status in ("sufficient", "withheld", "insufficient")
    assert resp.draft_answer and resp.draft_answer.strip()
