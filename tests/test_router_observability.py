import csv
import json

from copilot import config
from copilot.control import ControlPlane
from copilot.observability import EventLog, RequestLog, scrub
from copilot.pipeline import CopilotPipeline
from copilot.router import route
from copilot.llm import SimulatedProvider


def test_simple_factual_query_routes_to_model_a():
    d = route("What does error E102 mean?")
    assert d.classification == "FACTUAL" and d.model_key == "model_a"
    assert d.model_id == config.MODEL_A["model_id"] and d.reason


def test_comparison_of_two_error_codes_routes_to_model_b():
    d = route("Compare errors E102 and E205 and recommend troubleshooting steps.")
    assert d.classification == "COMPARISON" and d.model_key == "model_b"


def test_troubleshooting_query_routes_to_model_b():
    d = route("The router keeps shutting off. What should I check?")
    assert d.classification == "TROUBLESHOOTING" and d.model_key == "model_b"


def test_product_id_alone_does_not_make_a_query_complex():
    assert route("What is the part number of the RX-400 power supply module?").model_key == "model_a"


def test_router_matches_the_intended_policy_on_golden_examples():
    rows = {r["question_id"]: r for r in csv.DictReader(open(config.GOLDEN_SET_PATH, encoding="utf-8"))}
    assert route(rows["G01"]["question"]).model_key == "model_a"
    assert route(rows["G17"]["question"]).model_key == "model_b"
    assert route(rows["G18"]["question"]).model_key == "model_b"


def test_request_record_contains_every_required_observability_field(index, logdir):
    p = CopilotPipeline(index, SimulatedProvider(), ControlPlane("V2", EventLog(logdir)), request_log=RequestLog(logdir))
    p.answer("What does error E102 mean on the RX-400?")
    rec = json.loads((logdir / "requests.jsonl").read_text().splitlines()[-1])
    required = ["request_id", "timestamp", "query", "active_version", "retrieval_strategy", "model_configuration",
                "routing_reason", "retrieved_document_ids", "retrieval_scores", "retrieval_latency_ms",
                "generation_latency_ms", "total_latency_ms", "citation_validation", "fallback_activated", "errors"]
    for key in required:
        assert key in rec, key
    assert rec["retrieval_latency_ms"] > 0 and rec["total_latency_ms"] >= rec["retrieval_latency_ms"]


def test_secrets_are_never_written_to_logs(index, logdir, monkeypatch):
    secret = "sk-or-test-SECRET-123456"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    p = CopilotPipeline(index, SimulatedProvider(), ControlPlane("V2", EventLog(logdir)), request_log=RequestLog(logdir))
    p.answer("What does error E102 mean on the RX-400?")
    text = "".join(f.read_text() for f in logdir.glob("*.jsonl"))
    assert secret not in text
    assert scrub({"api_key": secret, "nested": {"Authorization": "Bearer x"}, "ok": 1}) == {
        "api_key": "<redacted>", "nested": {"Authorization": "<redacted>"}, "ok": 1}
