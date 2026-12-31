import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churnguard.api import create_app
from churnguard.monitor import Outcome, run_once
from churnguard.reports import as_markdown, latest_summary
from churnguard.simulation import simulate_batches
from tests.conftest import REFERENCE_DATA


@pytest.fixture
def shocked_month(deployed, registry):
    """One simulated month with the economic shock, through the loop."""
    simulate_batches(pd.read_csv(REFERENCE_DATA / "train2.csv"), deployed.source_dir, months=1, shock_month=1)
    return run_once(deployed, registry)


def test_a_run_with_new_data_writes_both_reports_and_a_summary(shocked_month):
    folder = shocked_month.report
    # The shock made the loop retrain, so an incident note comes with the reports
    assert {p.name for p in folder.iterdir()} == {"data_drift.html", "quality.html", "summary.json", "incident.json"}
    assert (folder / "data_drift.html").stat().st_size > 100_000  # a page with its charts

    summary = json.loads((folder / "summary.json").read_text())
    assert summary["champion_version"] == 1
    assert summary["new_files"] == ["batch_2025_01.csv"]
    assert summary["rows"] == 600
    assert summary["decision"] == shocked_month.outcome.value
    drift = summary["data_drift"]
    assert "PSI Balance" in drift["retrain_on"]
    # Both measures see the shock in Balance
    assert drift["psi"]["Balance"] >= drift["psi_threshold"]
    assert drift["evidently"]["Balance"]["drifted"]
    assert set(drift["evidently"]) == set(drift["psi"])  # the same columns, target included
    assert summary["quality"]["new_files"]["f1"] == pytest.approx(shocked_month.batch_f1, abs=1e-4)


def test_the_summary_reads_as_a_table(shocked_month):
    page = as_markdown(shocked_month.report)
    assert page.startswith(f"**{shocked_month.outcome.value}** (600 new customers")
    assert "| Balance |" in page
    assert "## Incident (" in page  # the incident note, in the Prefect UI too
    assert "Gate, version 2:" in page


def test_no_new_data_writes_no_report(deployed, registry):
    result = run_once(deployed, registry)
    assert result.outcome is Outcome.NO_NEW_DATA
    assert result.report is None
    assert latest_summary(deployed.reports_dir) is None


def test_the_api_serves_the_latest_summary(deployed, registry, shocked_month):
    with TestClient(create_app(deployed, registry)) as client:
        response = client.get("/monitoring")
    assert response.status_code == 200
    assert response.json() == latest_summary(deployed.reports_dir)
    assert response.json()["rows"] == 600


def test_the_api_says_when_there_is_no_report_yet(deployed, registry):
    with TestClient(create_app(deployed, registry)) as client:
        response = client.get("/monitoring")
    assert response.status_code == 404
    assert "written when the loop finds new data" in response.json()["detail"]


def test_a_missing_training_file_stops_the_report_loudly(deployed, registry):
    simulate_batches(pd.read_csv(REFERENCE_DATA / "train2.csv"), deployed.source_dir, months=1, shock_month=1)
    (deployed.source_dir / "train1.csv").unlink()  # the champion's training data

    with pytest.raises(FileNotFoundError, match="train1.csv"):
        run_once(deployed, registry)
