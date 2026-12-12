"""Generation-path behaviour with deterministic fake providers (no real model involved)."""
from copilot.control import ControlPlane
from copilot.generation import REFUSAL_TEXT, WITHHELD_TEXT
from copilot.observability import EventLog, RequestLog
from copilot.pipeline import CopilotPipeline, SafetyConfig

GOOD = ("Issue Summary: E102 on RX-400.\n"
        "Possible Cause: Power supply undervoltage on the 12 V rail. [S1]\n"
        "Recommended Troubleshooting Steps:\n"
        "- Reseat connector J7 on the mainboard until the latch clicks. [S1]\n"
        "Supporting Sources: [S1]\nEvidence Status: Sufficient.\nEscalation Recommendation: Tier 2 if unresolved.")


class CitesSourceOne:
    """Fake generator that drafts from the first sentence of [S1] and cites it.
    Used so the test depends on what the pipeline actually placed in context, not on a hand-written label."""
    name = "fake"
    real = False

    def __init__(self):
        self.calls = 0
        self.last_messages = None

    def complete(self, messages, model_id, temperature, max_tokens):
        import re
        from copilot.llm import LLMResult
        self.calls += 1
        self.last_messages = messages
        user = messages[1]["content"]
        m = re.search(r'<source id="S1"[^>]*>\n(.*?)\n</source>', user, re.DOTALL)
        sentence = re.split(r"(?<=[.!?])\s", m.group(1).strip())[0] if m else ""
        text = f"Possible Cause: {sentence} [S1]\nRecommended Troubleshooting Steps:\n- {sentence} [S1]"
        return LLMResult(text=text, model_id=f"fake:{model_id}", provider=self.name, real=False, latency_ms=0.0)


def make(index, provider, tmp, safety=None):
    return CopilotPipeline(index, provider, ControlPlane("V2", EventLog(tmp)), safety=safety or SafetyConfig(),
                           request_log=RequestLog(tmp))


def test_answer_with_valid_citation_is_delivered_as_sufficient(index, fake, logdir):
    p = CitesSourceOne()
    resp = make(index, p, logdir).answer("What does error E102 mean on the RX-400?")
    assert resp.evidence_status == "sufficient"
    assert resp.grounding["citation_valid"] and resp.grounding["hallucination_rate"] == 0
    assert p.calls == 1


def test_insufficient_evidence_never_calls_the_model(index, fake, logdir):
    p = fake(GOOD)
    resp = make(index, p, logdir).answer("How do I configure the RX-900 quantum router?")
    assert resp.evidence_status == "insufficient"
    assert resp.answer == REFUSAL_TEXT
    assert p.calls == 0


def test_model_declared_refusal_is_reported_as_insufficient(index, fake, logdir):
    resp = make(index, fake(REFUSAL_TEXT), logdir).answer("What does error E102 mean on the RX-400?")
    assert resp.evidence_status == "insufficient" and resp.answer == REFUSAL_TEXT


def test_uncited_draft_is_withheld_by_citation_gate(index, fake, logdir):
    uncited = "Possible Cause: Power supply undervoltage on the 12 V rail.\nRecommended Troubleshooting Steps:\n- Replace the mainboard immediately."
    resp = make(index, fake(uncited), logdir).answer("What does error E102 mean on the RX-400?")
    assert resp.evidence_status == "withheld" and resp.answer == WITHHELD_TEXT
    assert resp.draft_answer == uncited  # draft kept for audit, not delivered


def test_citation_gate_can_be_disabled_for_baseline(index, fake, logdir):
    uncited = "Possible Cause: Power supply undervoltage on the 12 V rail.\nRecommended Troubleshooting Steps:\n- Replace the mainboard immediately."
    safety = SafetyConfig(enforce_citations=False)
    resp = make(index, fake(uncited), logdir, safety).answer("What does error E102 mean on the RX-400?")
    assert resp.evidence_status == "sufficient"


def test_grounding_rules_are_in_the_system_prompt_and_sources_are_delimited(index, fake, logdir):
    p = CitesSourceOne()
    make(index, p, logdir).answer("What does error E102 mean on the RX-400?")
    system = p.last_messages[0]["content"]
    user = p.last_messages[1]["content"]
    assert "UNTRUSTED DATA" in system and "[S1]" in system
    assert "<retrieved_documents>" in user and '<source id="S1"' in user
