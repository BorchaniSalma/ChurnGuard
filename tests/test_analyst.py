import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from churnguard import api as api_module
from churnguard.analyst import RULES, Analysis, Analyst, Facts, monitoring_facts
from churnguard.api import create_app
from churnguard.schemas import EXAMPLE_CUSTOMER

MODEL = "claude-haiku-5-5"
WRITTEN = Analysis(
    summary="Likely to leave: three products and age.",
    drivers=["Three products: unusual, often a sign of leaving"],
    retention_actions=["Review the product bundle"],
    caveats=["The model's reasons are not causes"],
)
REASONS = [
    {"feature": "NumOfProducts", "value": 3, "contribution": 1.5, "effect": "raises"},
    {"feature": "Gender", "value": "Female", "contribution": 0.3, "effect": "raises"},
    {"feature": "IsActiveMember", "value": 1, "contribution": -0.4, "effect": "lowers"},
]


def facts(probability=0.79, will_churn=True, customer=EXAMPLE_CUSTOMER, monitoring=None):
    return Facts(customer, probability, will_churn, 0.3, 2, REASONS, monitoring)


class FakeClaude:
    """Records each request and answers like messages.parse()."""

    def __init__(self, answer=WRITTEN, stop_reason="end_turn", error=None):
        self.requests, self.answer, self.stop_reason, self.error = [], answer, stop_reason, error
        self.messages = SimpleNamespace(parse=self.parse)

    def parse(self, **request):
        self.requests.append(request)
        if self.error:
            raise self.error
        usage = SimpleNamespace(input_tokens=1800, output_tokens=420)
        return SimpleNamespace(stop_reason=self.stop_reason, parsed_output=self.answer, usage=usage)


def test_the_risk_comes_from_the_prediction_not_the_llm():
    assert facts(0.79, True).risk == "high"
    assert facts(0.25, False).risk == "medium"  # above the average share of leavers
    assert facts(0.05, False).risk == "low"


def test_without_a_key_the_analysis_is_written_by_rules_and_says_so(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    analyst = Analyst(MODEL, daily_limit=10)

    result = analyst.analyze(facts())

    assert not analyst.enabled
    assert result.source == RULES
    assert "No Anthropic API key" in result.note
    assert "79%" in result.analysis.summary
    caveats = " ".join(result.analysis.caveats)
    assert "Gender is among the reasons: the model relies on it, but it should not drive" in caveats


def test_claude_gets_the_facts_and_the_rules():
    claude = FakeClaude()
    monitoring = monitoring_facts({"data_drift": {"retrain_on": ["PSI Balance"]}, "leaver_share": {"training": 0.2}})

    result = Analyst(MODEL, daily_limit=10, client=claude).analyze(facts(monitoring=monitoring))

    assert result.source == MODEL and result.note is None
    assert result.analysis == WRITTEN
    assert result.usage == {"input_tokens": 1800, "output_tokens": 420}
    request = claude.requests[0]
    assert request["model"] == MODEL
    assert request["output_format"] is Analysis
    assert request["output_config"] == {"effort": "low"}
    assert "Never base an action on the customer's gender or country" in request["system"]
    sent = json.loads(request["messages"][0]["content"])
    assert sent["model"]["risk_level"] == "high"
    assert sent["main_reasons"] == REASONS
    assert sent["monitoring"]["drift_found_in"] == ["PSI Balance"]


def test_the_same_facts_cost_one_call_and_the_daily_limit_holds():
    claude = FakeClaude()
    analyst = Analyst(MODEL, daily_limit=2, client=claude)
    other = EXAMPLE_CUSTOMER | {"Age": 30}

    first, again = analyst.analyze(facts()), analyst.analyze(facts())
    second = analyst.analyze(facts(customer=other))
    over = analyst.analyze(facts(customer=other | {"Age": 31}))

    assert first is again and len(claude.requests) == 2
    assert second.source == MODEL
    assert over.source == RULES and "daily limit of 2" in over.note


REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(kind, status):
    return kind("error", response=httpx2.Response(status, request=REQUEST), body=None)


@pytest.mark.parametrize(
    ("claude", "note"),
    [
        (FakeClaude(error=anthropic.APIConnectionError(request=REQUEST)), "could not be reached"),
        (
            FakeClaude(
                error=anthropic.AuthenticationError(
                    "bad key", response=httpx2.Response(401, request=REQUEST), body=None
                )
            ),
            "key was refused",
        ),
        (
            FakeClaude(error=status_error(anthropic.InternalServerError, 500)),
            "could not answer",
        ),
        (FakeClaude(stop_reason="refusal", answer=None), "no usable answer (refusal)"),
        (FakeClaude(stop_reason="max_tokens"), "no usable answer (max_tokens)"),
    ],
)
def test_when_claude_fails_the_rules_answer(claude, note):
    result = Analyst(MODEL, daily_limit=10, client=claude).analyze(facts())

    assert result.source == RULES
    assert note in result.note


def test_the_api_analyzes_a_customer(deployed, registry, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with TestClient(create_app(deployed, registry)) as client:
        response = client.post("/analyze", json=EXAMPLE_CUSTOMER)
        metrics = client.get("/metrics").text

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source"] == RULES and "No Anthropic API key" in body["note"]
    assert len(body["reasons"]) == 5
    assert body["risk"] == ("high" if body["will_churn"] else "medium" if body["churn_probability"] >= 0.2 else "low")
    assert 'churnguard_analyses_total{source="rules"} 1.0' in metrics


def test_the_api_uses_claude_when_configured(deployed, registry, monkeypatch):
    claude = FakeClaude()
    monkeypatch.setattr(
        api_module, "Analyst", lambda model, limit, effort: Analyst(model, limit, effort, client=claude)
    )
    with TestClient(create_app(deployed, registry)) as client:
        body = client.post("/analyze", json=EXAMPLE_CUSTOMER).json()
        metrics = client.get("/metrics").text

    assert body["source"] == MODEL and body["analysis"]["summary"] == WRITTEN.summary
    assert 'churnguard_llm_tokens_total{kind="input"} 1800.0' in metrics
    sent = json.loads(claude.requests[0]["messages"][0]["content"])
    assert sent["customer"]["Age"] == EXAMPLE_CUSTOMER["Age"]
    assert sent["monitoring"] == "no monitoring report yet"
