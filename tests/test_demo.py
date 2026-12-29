import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churnguard import demo
from churnguard.api import create_app
from churnguard.reports import DRIFT_REPORT, MONITORING_DIR, SUMMARY_FILE
from churnguard.simulation import REPLAY_FILE


@pytest.fixture
def client(deployed, registry, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the replay is read from runs/replay in the working directory
    with TestClient(create_app(deployed, registry)) as client:
        yield client


def test_the_demo_page_is_served_at_the_root(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    assert "<title>ChurnGuard" in page
    assert "<script src" not in page  # everything inline: no third-party script
    assert ".innerHTML" not in page  # the analysis is LLM text: only ever set with textContent


def test_the_timeline_is_the_replay_with_nulls(client):
    assert client.get("/demo/timeline").status_code == 404

    demo.REPLAY_DIR.mkdir(parents=True)
    pd.DataFrame(
        [
            {"month": "2025-01", "outcome": "NO_DRIFT", "challenger": None, "batch_f1": 0.64},
            {"month": "2025-02", "outcome": "PROMOTED", "challenger": 2.0, "batch_f1": 0.52},
        ]
    ).to_csv(demo.REPLAY_DIR / REPLAY_FILE, index=False)
    timeline = client.get("/demo/timeline").json()

    assert [row["month"] for row in timeline] == ["2025-01", "2025-02"]
    assert timeline[0]["challenger"] is None and timeline[1]["challenger"] == 2


def test_the_latest_drift_report_is_served_as_html(client, deployed):
    assert client.get("/monitoring/report").status_code == 404

    for name, html in [("2025-01-01T00-00-00Z", "old"), ("2025-02-01T00-00-00Z", "<html>latest</html>")]:
        folder = deployed.reports_dir / MONITORING_DIR / name
        folder.mkdir(parents=True)
        (folder / SUMMARY_FILE).write_text(json.dumps({"decision": name}))
        (folder / DRIFT_REPORT).write_text(html)
    response = client.get("/monitoring/report")

    assert response.status_code == 200
    assert response.text == "<html>latest</html>"


def test_prepare_does_nothing_once_there_is_a_champion(deployed, registry, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    versions = len(registry.versions())

    demo.prepare(deployed)

    assert len(registry.versions()) == versions
    assert not demo.REPLAY_DIR.exists()
