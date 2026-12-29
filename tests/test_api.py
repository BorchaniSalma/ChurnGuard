import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churnguard import diagnostics
from churnguard.api import create_app
from churnguard.api_client import collect_api_report, customers_from_csv
from churnguard.contract import CUSTOMER_SCHEMA
from churnguard.preprocessing import CATEGORY_ORDER, clean_dataset, split_features_target
from churnguard.promotion import evaluate_and_promote
from churnguard.registry import CHAMPION
from churnguard.schemas import EXAMPLE_CUSTOMER, Customer
from churnguard.training import train_candidate
from tests.conftest import TEST_DATA


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(diagnostics, "outdated_packages", lambda: [])


@pytest.fixture
def client(deployed, registry):
    with TestClient(create_app(deployed, registry)) as client:  # "with" runs the startup
        yield client


def predict(client, *customers):
    return client.post("/predict", json={"customers": list(customers)})


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"model_version": 1}


def test_without_a_champion_the_api_is_up_but_not_ready(workspace, registry):
    with TestClient(create_app(workspace, registry)) as client:
        assert client.get("/health").status_code == 200
        response = client.get("/ready")
        assert response.status_code == 503
        assert "churnguard train" in response.json()["detail"]
        assert predict(client, EXAMPLE_CUSTOMER).status_code == 503


def test_predictions_match_the_model(client, registry):
    customers = customers_from_csv(TEST_DATA)[:50]

    response = predict(client, *customers)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_version"] == 1
    model = registry.load(CHAMPION).model
    assert body["threshold"] == pytest.approx(model.best_threshold_, abs=1e-4)
    features, _ = split_features_target(clean_dataset(pd.read_csv(TEST_DATA).head(50)))
    expected = model.predict_proba(features)[:, 1]
    assert [p["churn_probability"] for p in body["predictions"]] == pytest.approx(expected, abs=1e-4)
    assert [p["will_churn"] for p in body["predictions"]] == [bool(x) for x in model.predict(features)]


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"Age": 12}, "Age"),
        ({"Geography": "Italy"}, "Geography"),
        ({"HasCrCard": 2}, "HasCrCard"),
        ({"EstimatedSalary": 0}, "EstimatedSalary"),
        ({"Agee": 40}, "Agee"),  # misspelt field
    ],
)
def test_an_invalid_customer_is_rejected_with_the_field_named(client, change, field):
    response = predict(client, EXAMPLE_CUSTOMER | change)

    assert response.status_code == 422
    assert [error["loc"][-1] for error in response.json()["detail"]] == [field]


def test_a_missing_field_is_rejected(client):
    customer = {k: v for k, v in EXAMPLE_CUSTOMER.items() if k != "Balance"}
    assert predict(client, customer).status_code == 422


def test_request_size_limits(client):
    assert predict(client).status_code == 422  # no customers
    assert predict(client, *[EXAMPLE_CUSTOMER] * 1001).status_code == 422


def test_the_request_model_agrees_with_the_data_contract():
    """A customer the API accepts is one ingestion would accept, and the reverse."""
    contract = CUSTOMER_SCHEMA.columns
    assert set(Customer.model_fields) == set(contract) - {"RowNumber", "CustomerId", "Surname", "Exited"}
    for column, categories in CATEGORY_ORDER.items():
        assert list(Customer.model_fields[column].annotation.__args__) == categories

    # Every test customer passes both
    for row in customers_from_csv(TEST_DATA):
        Customer.model_validate(row)
    # A boundary the contract rejects, the API rejects too
    edge = pd.DataFrame([EXAMPLE_CUSTOMER | {"Age": 17, "RowNumber": 1, "CustomerId": 1, "Surname": "x", "Exited": 0}])
    with pytest.raises(Exception, match="Age"):
        CUSTOMER_SCHEMA.validate(edge)
    with pytest.raises(Exception, match="Age"):
        Customer.model_validate(EXAMPLE_CUSTOMER | {"Age": 17})


def test_model_info(client):
    body = client.get("/model").json()
    assert body["version"] == 1
    assert body["trained_on"] == ["train1.csv"]
    assert 0 < body["test_metrics"]["f1"] < 1
    assert body["run_id"]


def test_a_new_champion_is_served_without_a_restart(client, deployed, registry):
    assert predict(client, EXAMPLE_CUSTOMER).json()["model_version"] == 1

    version = train_candidate(deployed, registry)
    evaluate_and_promote(registry, version, deployed.test_data, tolerance=1.0)

    assert predict(client, EXAMPLE_CUSTOMER).json()["model_version"] == version


def test_openapi_documents_the_example(client):
    schema = client.get("/openapi.json").json()
    assert "/predict" in schema["paths"]
    assert schema["components"]["schemas"]["PredictionRequest"]["examples"][0]["customers"][0] == EXAMPLE_CUSTOMER


def test_summarystats(client):
    response = client.get("/summarystats")
    assert response.status_code == 200
    assert "Age" in response.json()


def test_diagnostics_serve_the_latest_report_without_computing_it(client, deployed, registry):
    response = client.get("/diagnostics")
    assert response.status_code == 404
    assert "churnguard diagnose" in response.json()["detail"]

    saved = diagnostics.run_report(deployed)

    assert client.get("/diagnostics").json() == saved
    assert saved["execution_time"]["training_time"] > 0
    assert len(registry.versions()) == 1  # timing a training run registers nothing


def test_api_report_calls_every_endpoint(client, deployed):
    path = collect_api_report(client, deployed.test_data, deployed.reports_dir)

    report = json.loads(path.read_text())
    assert set(report) == {"predict", "explain", "model", "summarystats", "diagnostics"}
    assert "churnguard diagnose" in report["diagnostics"]["detail"]  # no report yet: recorded, not an error
    assert len(report["predict"]["predictions"]) == 1000


def test_outdated_packages_are_unknown_when_they_cannot_be_checked(deployed, monkeypatch):
    """Neither uv nor pip (as in the Docker image): unknown, not "nothing outdated"."""
    import subprocess

    monkeypatch.undo()  # the real outdated_packages, not the no_network stub
    monkeypatch.setattr(diagnostics.shutil, "which", lambda name: None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, returncode=1))

    assert diagnostics.outdated_packages() is None
    monkeypatch.setattr(diagnostics, "execution_time", lambda *a: {})
    assert diagnostics.run_report(deployed)["outdated_packages"].startswith("unknown")
