import json

import pytest
import requests

from churnguard import diagnostics
from churnguard.api import create_app
from churnguard.api_client import collect_api_report
from churnguard.promotion import evaluate_and_promote
from churnguard.training import train_candidate


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(diagnostics, "outdated_packages", lambda: [])


def make_client(settings, registry):
    app = create_app(settings, registry)
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture
def client(deployed, registry):
    return make_client(deployed, registry)


def test_scoring_returns_the_champion_score_and_version(client):
    response = client.get("/scoring")
    assert response.status_code == 200
    body = response.get_json()
    assert body["version"] == 1
    assert 0.0 < body["score"] < 1.0


def test_without_a_champion_the_api_says_what_to_do(workspace, registry):
    response = make_client(workspace, registry).get("/scoring")
    assert response.status_code == 503
    assert "churnguard train" in response.get_json()["error"]


def test_a_new_champion_is_served_without_a_restart(client, deployed, registry):
    assert client.get("/scoring").get_json()["version"] == 1

    version = train_candidate(deployed, registry)
    evaluate_and_promote(registry, version, deployed.test_data, tolerance=1.0)

    assert client.get("/scoring").get_json()["version"] == version


def test_summarystats(client):
    response = client.get("/summarystats")
    assert response.status_code == 200
    assert "Age" in response.get_json()


def test_prediction(client, sample_csv):
    response = client.post("/prediction", json={"file_name": str(sample_csv)})
    assert response.status_code == 200
    predictions = response.get_json()
    assert len(predictions) == 200
    assert set(predictions) <= {0, 1}


def test_prediction_with_a_bad_request(client):
    assert client.post("/prediction", json={}).status_code == 400
    assert client.post("/prediction", json={"file_name": "missing.csv"}).status_code == 400


def test_diagnostics_do_not_register_models(client, registry):
    response = client.get("/diagnostics")

    assert response.status_code == 200
    body = response.get_json()
    assert set(body) == {"missing_percentage", "execution_time", "outdated_packages"}
    assert body["execution_time"]["training_time"] > 0
    assert len(registry.versions()) == 1


def test_api_report_calls_every_endpoint(client, deployed, monkeypatch):
    """collect_api_report against the app itself instead of a real server."""

    class Answer:
        def __init__(self, response):
            self.response = response

        def raise_for_status(self):
            assert self.response.status_code == 200

        def json(self):
            return self.response.get_json()

    def fake_request(method, url, timeout, **kwargs):
        return Answer(client.open(url.removeprefix("http://api"), method=method, **kwargs))

    monkeypatch.setattr(requests, "request", fake_request)
    path = collect_api_report("http://api/", deployed.test_data, deployed.reports_dir)

    report = json.loads(path.read_text())
    assert set(report) == {"prediction", "scoring", "summarystats", "diagnostics"}
    assert len(report["prediction"]) == 2000
