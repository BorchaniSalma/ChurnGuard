import pytest

from churnguard import diagnostics
from churnguard.api import create_app


@pytest.fixture
def client(deployed, monkeypatch):
    monkeypatch.setattr(diagnostics, "outdated_packages", lambda: [])  # no network in tests
    app = create_app(deployed)
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_scoring_returns_the_deployed_score(client):
    response = client.get("/scoring")
    assert response.status_code == 200
    assert 0.0 <= response.get_json()["score"] <= 1.0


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


def test_diagnostics_do_not_replace_the_model(client, deployed):
    model = deployed.model_dir / "bettertrainedmodel.pkl"
    before = model.read_bytes()

    response = client.get("/diagnostics")

    assert response.status_code == 200
    body = response.get_json()
    assert set(body) == {"missing_percentage", "execution_time", "outdated_packages"}
    assert body["execution_time"]["training_time"] > 0
    assert model.read_bytes() == before


def test_api_report_calls_every_endpoint(client, deployed, monkeypatch):
    """collect_api_report against the app itself instead of a real server."""
    import requests

    from churnguard.api_client import collect_api_report

    class Answer:
        def __init__(self, response):
            self.response = response

        def raise_for_status(self):
            assert self.response.status_code == 200

        def json(self):
            return self.response.get_json()

    def fake_request(method, url, timeout, **kwargs):
        path = url.removeprefix("http://api")
        return Answer(client.open(path, method=method, **kwargs))

    monkeypatch.setattr(requests, "request", fake_request)
    path = collect_api_report("http://api/", deployed.test_data, deployed.model_dir)

    import json

    report = json.loads(path.read_text())
    assert set(report) == {"prediction", "scoring", "summarystats", "diagnostics"}
    assert len(report["prediction"]) == 2000
