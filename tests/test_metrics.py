import pandas as pd
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from churnguard.api import create_app
from churnguard.monitor import run_once
from churnguard.schemas import EXAMPLE_CUSTOMER
from churnguard.simulation import simulate_batches
from tests.conftest import REFERENCE_DATA


def scrape(client) -> dict[tuple, float]:
    """Every sample of /metrics, keyed by (name, sorted labels)."""
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    }


@pytest.fixture
def client(deployed, registry):
    with TestClient(create_app(deployed, registry)) as client:
        yield client


def test_requests_are_counted_by_route_template(client):
    client.get("/health")
    client.get("/health")
    client.get("/no/such/page")

    samples = scrape(client)

    ok = ("method", "GET"), ("route", "/health"), ("status", "200")
    assert samples[("churnguard_http_requests_total", ok)] == 2
    unknown = ("method", "GET"), ("route", "unmatched"), ("status", "404")
    assert samples[("churnguard_http_requests_total", unknown)] == 1
    assert samples[("churnguard_http_request_duration_seconds_count", (("route", "/health"),))] == 2


def test_predictions_are_counted(client):
    customers = [EXAMPLE_CUSTOMER] * 3
    response = client.post("/predict", json={"customers": customers}).json()
    leaving = sum(p["will_churn"] for p in response["predictions"])

    samples = scrape(client)

    assert samples[("churnguard_customers_scored_total", ())] == 3
    assert samples[("churnguard_customers_predicted_to_leave_total", ())] == leaving
    assert samples[("churnguard_churn_probability_count", ())] == 3
    assert samples[("churnguard_champion_version", ())] == 1


def test_no_monitoring_metrics_before_the_first_report(client):
    assert not any(name.startswith("churnguard_monitoring_") for name, _ in scrape(client))


def test_the_latest_monitoring_report_is_exposed(deployed, registry, client):
    simulate_batches(pd.read_csv(REFERENCE_DATA / "train2.csv"), deployed.source_dir, months=1, shock_month=1)
    result = run_once(deployed, registry)

    samples = scrape(client)

    assert samples[("churnguard_monitoring_psi", (("column", "Balance"),))] == pytest.approx(
        result.psi["Balance"], abs=1e-4
    )
    assert samples[("churnguard_monitoring_psi_threshold", ())] == deployed.psi_threshold
    balance = [
        v
        for (name, labels), v in samples.items()
        if name == "churnguard_monitoring_evidently_score" and ("column", "Balance") in labels
    ]
    assert balance and balance[0] >= 0.1
    assert samples[("churnguard_monitoring_f1", (("data", "new_files"),))] == pytest.approx(result.batch_f1, abs=1e-4)
    assert samples[("churnguard_monitoring_new_rows", ())] == 600
    assert samples[("churnguard_monitoring_retrained", ())] == 1
    # The shock: more customers leave than in the training data
    training = samples[("churnguard_monitoring_leaver_share", (("data", "training"),))]
    new = samples[("churnguard_monitoring_leaver_share", (("data", "new_files"),))]
    assert new - training >= 0.05
    assert samples[("churnguard_monitoring_report_timestamp_seconds", ())] > 1.7e9
