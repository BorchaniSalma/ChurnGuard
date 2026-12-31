import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from churnguard import incidents
from churnguard.analyst import RULES
from churnguard.api import create_app
from churnguard.incidents import IncidentNote, IncidentWriter, facts, severity, unsupported_numbers
from churnguard.reports import MONITORING_DIR, SUMMARY_FILE

MODEL = "claude-haiku-5-5"
SUMMARY = {
    "generated_at": "2026-12-29T13:52:37+00:00",
    "champion_version": 1,
    "new_files": ["batch_2025_07.csv"],
    "rows": 600,
    "decision": "drift: retrained, the challenger is the new champion",
    "gate": "promoted: on new customers (300), challenger F1 0.681 vs champion 0.699, tolerance 0.045",
    "challenger_version": 2,
    "data_drift": {
        "psi": {"Balance": 0.16, "Age": 0.0106},
        "psi_threshold": 0.1,
        "retrain_on": ["PSI Balance"],
        "evidently": {"Balance": {"score": 0.2178, "drifted": True}, "Age": {"score": 0.0354, "drifted": False}},
    },
    "quality": {"test_data": {"f1": 0.6489, "pr_auc": 0.7057}, "new_files": {"f1": 0.6552, "pr_auc": 0.755}},
    "leaver_share": {"training": 0.2055, "new_files": 0.2767},
}


def note(**changes) -> IncidentNote:
    fields = dict(
        title="Balance drifted: version 2 replaced version 1",
        summary="PSI of Balance reached 0.16 (threshold 0.1) on 600 customers; churn rose to 27.7% from 20.5%.",
        what_happened=["2026-12-29: drift in Balance (PSI 0.16)"],
        impact=["v1 had F1 0.655 on the new customers, 0.649 on the test data"],
        actions_taken=["v2 was promoted: F1 0.681 vs 0.699 on new customers, within 0.045"],
        follow_up=["Check where the higher balances come from"],
    )
    return IncidentNote(**fields | changes)


class FakeClaude:
    """Answers like messages.parse() with each note in turn, and records the requests."""

    def __init__(self, *answers, error=None):
        self.answers, self.error, self.requests = list(answers), error, []
        self.messages = SimpleNamespace(parse=self.parse)

    def parse(self, **request):
        self.requests.append(request | {"messages": list(request["messages"])})
        if self.error:
            raise self.error
        answer = self.answers.pop(0)
        usage = SimpleNamespace(input_tokens=900, output_tokens=300)
        return SimpleNamespace(
            stop_reason="end_turn", parsed_output=answer, content=[f"raw {len(self.requests)}"], usage=usage
        )


def with_drift(retrain_on, gate):
    return SUMMARY | {"gate": gate, "data_drift": SUMMARY["data_drift"] | {"retrain_on": retrain_on}}


def test_the_severity_is_set_by_the_code():
    assert severity(with_drift(["PSI Balance"], "promoted: ...")) == "info"
    assert severity(with_drift(["PSI Balance"], "rejected, less fair by Gender: ...")) == "warning"
    assert severity(with_drift(["F1 drop", "PSI Balance"], "promoted: ...")) == "warning"
    assert severity(with_drift(["F1 drop"], "rejected, worse on test data: ...")) == "critical"
    assert not incidents.needs_incident(with_drift([], None))


def test_numbers_must_come_from_the_report_or_round_one():
    known = facts(SUMMARY)

    assert unsupported_numbers(note_text := incidents.note_text(note()), known) == [], note_text
    # Roundings, percentages, the computed changes and their size
    assert unsupported_numbers("churn 28%, up 7.1 points; F1 changed by 0.006 to 0.66", known) == []
    # Invented: a value, a difference, a date, a version, a count, a multiple
    text = "F1 fell to 0.62, down 0.03, on 2027-01-01; v9 was trained on 1,200 customers, 1.6x the threshold"
    assert unsupported_numbers(text, known) == ["2027-01-01", "0.62", "0.03", "1,200", "1.6x", "v9"]


def test_without_a_key_the_note_is_written_by_rules_and_its_numbers_check():
    writer = IncidentWriter(MODEL)

    incident = writer.write(SUMMARY)

    assert not writer.enabled
    assert incident["source"] == RULES and not incident["llm_tried"]
    assert "No Anthropic API key" in incident["reason"]
    assert incident["severity"] == "info"
    written = incidents.note_text(IncidentNote(**incident["note"]))
    assert unsupported_numbers(written, facts(SUMMARY)) == []
    assert "27.7% in the new data, 20.5% in training" in written


def test_claude_writes_the_note_from_the_facts():
    claude = FakeClaude(note())

    incident = IncidentWriter(MODEL, client=claude).write(SUMMARY)

    assert incident["source"] == MODEL and incident["attempts"] == 1
    assert incident["note"]["title"] == note().title
    request = claude.requests[0]
    assert request["output_format"] is IncidentNote and request["output_config"] == {"effort": "low"}
    assert "Every number you write must be copied from the facts" in request["system"]
    sent = json.loads(request["messages"][0]["content"])
    assert sent["severity"] == "info" and sent["psi_of_drifted_columns"] == {"Balance": 0.16}
    assert sent["evidently_drifted_columns"] == {"Balance": 0.2178}  # only the drifted ones


def test_a_note_with_invented_numbers_is_sent_back_once_naming_them():
    claude = FakeClaude(note(summary="Churn rose by 9 points, 1.6x the threshold."), note())

    incident = IncidentWriter(MODEL, client=claude).write(SUMMARY)

    assert incident["source"] == MODEL and incident["attempts"] == 2
    retry = claude.requests[1]["messages"]
    assert retry[0] == claude.requests[0]["messages"][0]  # append-only
    assert retry[1] == {"role": "assistant", "content": ["raw 1"]}  # the first answer as it came
    assert "9, 1.6x" in retry[2]["content"]
    assert incident["usage"] == {"input_tokens": 1800, "output_tokens": 600}


def test_twice_invented_numbers_fall_back_to_rules():
    wrong = note(summary="Churn doubled to 41%.")

    incident = IncidentWriter(MODEL, client=FakeClaude(wrong, wrong)).write(SUMMARY)

    assert incident["source"] == RULES and incident["llm_tried"]
    assert incident["unsupported_numbers"] == ["41%"]
    assert "not in the report" in incident["reason"]


def test_an_api_failure_falls_back_to_rules():
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    claude = FakeClaude(error=anthropic.APIConnectionError(request=request))

    incident = IncidentWriter(MODEL, client=claude).write(SUMMARY)

    assert incident["source"] == RULES and incident["llm_tried"]


@pytest.fixture
def report_folder(deployed):
    folder = deployed.reports_dir / MONITORING_DIR / "2026-12-29T13-52-37Z"
    folder.mkdir(parents=True)
    (folder / SUMMARY_FILE).write_text(json.dumps(SUMMARY))
    return folder


def test_a_rules_note_is_rewritten_once_a_key_is_configured(report_folder, deployed):
    incidents.write_for(report_folder, IncidentWriter(MODEL))  # written by the loop, without a key
    claude = FakeClaude(note())
    with_key = IncidentWriter(MODEL, client=claude)

    first, again = incidents.latest(deployed.reports_dir, with_key), incidents.latest(deployed.reports_dir, with_key)

    assert first["source"] == again["source"] == MODEL
    assert len(claude.requests) == 1  # saved: not rewritten on every request
    assert json.loads((report_folder / incidents.INCIDENT_FILE).read_text())["source"] == MODEL


def test_the_api_serves_the_latest_note(deployed, registry):
    with TestClient(create_app(deployed, registry)) as client:
        assert client.get("/monitoring/incident").status_code == 404
        folder = deployed.reports_dir / MONITORING_DIR / "2026-12-29T13-52-37Z"
        folder.mkdir(parents=True)
        (folder / SUMMARY_FILE).write_text(json.dumps(SUMMARY))
        incidents.write_for(folder, IncidentWriter(MODEL))
        response = client.get("/monitoring/incident")

    assert response.status_code == 200
    assert response.json()["source"] == RULES and response.json()["report"] == folder.name
