"""Version switching, live rollback, automatic fallback. These exercise the real retrieval paths."""
import json

import pytest

from copilot.control import ControlPlane
from copilot.observability import EventLog, RequestLog, read_jsonl
from copilot.pipeline import AllRetrieversFailed, CopilotPipeline
from copilot.retrieval import RetrieverFailure

Q = "What does error E102 mean on the RX-400?"


def pipe(index, fake, tmp, active="V2", timeout=5.0):
    control = ControlPlane(active, EventLog(tmp))
    return CopilotPipeline(index, fake("ok"), control, request_log=RequestLog(tmp), primary_timeout_s=timeout), control


def test_version_switch_changes_the_executed_retriever(index, fake, logdir):
    p, control = pipe(index, fake, logdir, "V2")
    assert p.answer(Q).executed_retriever == "V2-hybrid-rrf"
    control.set_version("V1", reason="test")
    r = p.answer(Q)
    assert r.executed_retriever == "V1-dense" and all(h["bm25_score"] is None for h in r.retrieval)


def test_rollback_v2_to_v1_changes_the_live_retrieval_path_and_is_recorded(index, fake, logdir):
    p, control = pipe(index, fake, logdir, "V2")
    before = p.answer("E-0x7F3A")
    assert before.executed_retriever == "V2-hybrid-rrf"
    event = control.rollback(reason="regression test")
    assert event["previous_version"] == "V2" and event["new_version"] == "V1"
    assert event["reason"] == "regression test" and event["timestamp"]
    after = p.answer("E-0x7F3A")
    assert after.requested_version == "V1" and after.executed_retriever == "V1-dense"
    logged = [e for e in read_jsonl(logdir / "events.jsonl") if e["kind"] == "rollback"]
    assert logged and logged[-1]["previous_version"] == "V2"


def test_rollback_is_refused_when_already_on_v1(index, fake, logdir):
    _, control = pipe(index, fake, logdir, "V1")
    with pytest.raises(RuntimeError):
        control.rollback()


def test_injected_primary_failure_triggers_real_v1_fallback(index, fake, logdir):
    p, control = pipe(index, fake, logdir, "V2")
    control.arm_primary_failure()
    r = p.answer(Q)
    assert r.executed_retriever == "V1-dense"
    assert r.fallback is not None and "injected" in r.fallback["failure_reason"]
    assert r.fallback["primary"] == "V2-hybrid-rrf" and r.fallback["fallback"] == "V1-dense"
    assert r.evidence_status in ("sufficient", "withheld")  # generation ran on V1 evidence
    assert any(t["step"] == "fallback" for t in r.trace)
    events = [e for e in read_jsonl(logdir / "events.jsonl") if e["kind"] == "fallback"]
    assert events and events[-1]["outcome"].startswith("V1 served")


def test_failure_is_one_shot(index, fake, logdir):
    p, control = pipe(index, fake, logdir, "V2")
    control.arm_primary_failure()
    assert p.answer(Q).fallback is not None
    assert p.answer(Q).fallback is None and not control.primary_failure_armed


def test_primary_timeout_triggers_fallback(index, fake, logdir, monkeypatch):
    import time
    p, _ = pipe(index, fake, logdir, "V2", timeout=0.05)
    original = p.hybrid.search

    def slow(*a, **k):
        time.sleep(0.5)
        return original(*a, **k)

    monkeypatch.setattr(p.hybrid, "search", slow)
    r = p.answer(Q)
    assert r.executed_retriever == "V1-dense" and "timeout" in r.fallback["failure_reason"]


def test_when_both_retrievers_fail_the_response_is_a_controlled_error(index, fake, logdir, monkeypatch):
    p, control = pipe(index, fake, logdir, "V2")
    control.arm_primary_failure()

    def boom(*a, **k):
        raise RuntimeError("vector store unavailable")

    monkeypatch.setattr(p.dense, "search", boom)
    provider = p.provider
    r = p.answer(Q)
    assert r.evidence_status == "error" and r.errors
    assert provider.calls == 0, "no generation may run without evidence"
    assert "temporarily unavailable" in r.answer


def test_v1_failure_is_reported_without_fallback(index, fake, logdir, monkeypatch):
    p, control = pipe(index, fake, logdir, "V1")
    monkeypatch.setattr(p.dense, "search", lambda *a, **k: (_ for _ in ()).throw(RetrieverFailure("boom")))
    r = p.answer(Q)
    assert r.evidence_status == "error" and r.fallback is None


def test_retrieve_raises_allretrieversfailed_directly(index, fake, logdir, monkeypatch):
    p, control = pipe(index, fake, logdir, "V2")
    control.arm_primary_failure()
    monkeypatch.setattr(p.dense, "search", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    with pytest.raises(AllRetrieversFailed):
        p.retrieve(Q)
