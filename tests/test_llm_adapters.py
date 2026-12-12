"""Adapter behaviour. The SIMULATED adapter is deterministic and labelled; it is not a model."""
import os

import pytest

from copilot.llm import NO_SOURCE_TEXT, OpenRouterProvider, SimulatedProvider, LLMError, get_provider


def _msgs(question, sources):
    body = "".join(f'<source id="{lbl}" doc_id="X">\n{text}\n</source>\n' for lbl, text in sources)
    user = f"<question>\n{question}\n</question>\n\n<retrieved_documents>\n{body}</retrieved_documents>\n"
    return [{"role": "system", "content": "s"}, {"role": "user", "content": user}]


def test_simulated_output_is_labelled_and_cites_only_the_source_it_used():
    out = SimulatedProvider().complete(_msgs("What does E102 mean?", [("S1", "E102 Power Supply Undervoltage. Reseat J7 until the latch clicks.")]),
                                       "model", 0.0, 100)
    assert out.real is False and out.text.startswith("[SIMULATED")
    assert "[S1]" in out.text and "[S2]" not in out.text


def test_simulated_with_no_sources_returns_the_refusal_text():
    out = SimulatedProvider().complete(_msgs("q", []), "m", 0.0, 100)
    assert out.text == NO_SOURCE_TEXT


def test_get_provider_auto_uses_simulated_without_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert isinstance(get_provider("auto"), SimulatedProvider)


def test_real_provider_refuses_to_start_without_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(LLMError):
        OpenRouterProvider()


def test_http_errors_do_not_echo_credentials(monkeypatch):
    class Resp:
        status_code = 401
        text = "invalid key"
    monkeypatch.setattr("copilot.llm.requests.post", lambda *a, **k: Resp())
    prov = OpenRouterProvider(api_key="sk-secret-abc")
    with pytest.raises(LLMError) as exc:
        prov.complete(_msgs("q", []), "m", 0.0, 10)
    assert "sk-secret-abc" not in str(exc.value)
