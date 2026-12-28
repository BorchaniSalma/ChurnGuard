import asyncio

import pandas as pd
import pytest
from prefect.client.schemas.filters import ArtifactCollectionFilter, ArtifactCollectionFilterKey
from prefect.testing.utilities import prefect_test_harness

from churnguard import diagnostics
from churnguard.flows import diagnostics_flow, monitor_flow
from churnguard.monitor import Outcome
from churnguard.registry import CHAMPION, Registry
from tests.conftest import REFERENCE_DATA


@pytest.fixture(scope="module", autouse=True)
def prefect_server():
    """A temporary Prefect server and database for the flows of this module."""
    # 30 seconds by default. On GitHub's runners, while the other test
    # processes train models, the server took longer and the module failed
    # (December 2026), so it gets more time.
    with prefect_test_harness(server_startup_timeout=120):
        yield


async def _latest_artifact(key):
    from prefect.client.orchestration import get_client

    async with get_client() as client:
        artifacts = await client.read_latest_artifacts(
            artifact_filter=ArtifactCollectionFilter(key=ArtifactCollectionFilterKey(any_=[key]))
        )
    return artifacts[0]


def test_monitor_flow_without_new_data(env_settings):
    result = monitor_flow()
    assert result.outcome is Outcome.NO_NEW_DATA
    assert result.champion_version == 1


def test_monitor_flow_keeps_the_champion_on_a_normal_batch(env_settings):
    pd.read_csv(REFERENCE_DATA / "train2.csv").head(1500).to_csv(env_settings.source_dir / "batch.csv", index=False)

    result = monitor_flow()

    assert result.outcome is Outcome.NO_DRIFT
    assert monitor_flow().outcome is Outcome.NO_NEW_DATA  # recorded as checked


def test_monitor_flow_runs_the_gate_on_drift(env_settings):
    """The flow takes the same decision as `churnguard monitor` on the inverted-labels batch."""
    batch = pd.read_csv(REFERENCE_DATA / "train2.csv").head(2000)
    batch["Exited"] = 1 - batch["Exited"]
    batch.to_csv(env_settings.source_dir / "batch.csv", index=False)

    result = monitor_flow()

    assert result.outcome is Outcome.REJECTED
    assert result.challenger_version == 2
    assert Registry.local(env_settings.mlflow_dir).version_of(CHAMPION) == 1
    # The report of the run, also shown in the Prefect UI
    assert (result.report / "summary.json").exists()
    artifact = asyncio.run(_latest_artifact("monitoring-report"))
    assert "rejected" in artifact.data and "| Exited |" in artifact.data


def test_diagnostics_flow_saves_the_report_the_api_serves(env_settings):
    report = diagnostics_flow()

    assert diagnostics.latest_report(env_settings.reports_dir) == report
    assert report["execution_time"]["training_time"] > 0


def test_prefect_and_mlflow_send_no_usage_data():
    """Turned off by importing churnguard (see churnguard/__init__.py)."""
    import os

    from prefect.settings import get_current_settings

    assert get_current_settings().server.analytics_enabled is False
    assert os.environ["MLFLOW_DISABLE_TELEMETRY"] == "true"
    from evidently.telemetry import event_logger

    assert not event_logger.is_enabled()


def test_deployments_run_on_the_configured_intervals(env_settings, monkeypatch):
    from datetime import timedelta

    from churnguard.config import get_settings
    from churnguard.flows import deployments

    monkeypatch.setenv("CHURNGUARD_MONITOR_EVERY_MINUTES", "5")
    get_settings.cache_clear()

    monitor, diagnostic = deployments()

    assert monitor.schedules[0].schedule.interval == timedelta(minutes=5)
    assert diagnostic.schedules[0].schedule.interval == timedelta(minutes=60)
    # The server can compute the next runs (it cannot for cron on Python 3.12)
    from prefect.server.schemas.schedules import IntervalSchedule

    server_schedule = IntervalSchedule(interval=monitor.schedules[0].schedule.interval)
    assert len(list(server_schedule._get_dates_generator(n=3))) == 3
