"""
Prefect flows: the monitoring loop and the diagnostics, on a schedule.

`churnguard schedule` registers both with a Prefect server and runs them on
their schedules (monitor_every_minutes and diagnostics_every_minutes in the
settings).
The Prefect UI then shows every run, each step's duration and logs, and what
failed. This replaces cron.

The monitoring flow runs the same steps as `churnguard monitor`
(monitor.py), as Prefect tasks. Steps that talk to the registry may meet an
MLflow server that is restarting, so they are retried; the others would fail
the same way again, so they are not.
"""

import logging
from datetime import timedelta

from prefect import flow, serve, task
from prefect.artifacts import create_markdown_artifact
from prefect.cache_policies import NO_CACHE

from churnguard import diagnostics, monitor, reports
from churnguard.config import get_settings
from churnguard.ingestion import ingest
from churnguard.registry import CHAMPION, Registry

logger = logging.getLogger(__name__)

# The steps pass models and settings between them, which Prefect cannot hash
# for its cache; nothing here should be cached anyway.
RETRIED = {"cache_policy": NO_CACHE, "retries": 2, "retry_delay_seconds": 20}
ONCE = {"cache_policy": NO_CACHE}


@task(name="connect to the registry", **RETRIED)
def connect(settings) -> Registry:
    return Registry.from_settings(settings)


@task(name="load the champion", **RETRIED)
def load_champion(registry: Registry):
    return registry.load(CHAMPION)


find_new_data = task(monitor.find_new_data, name="find new data", **ONCE)
ingest_data = task(ingest, name="ingest", **ONCE)
check_drift = task(monitor.check_drift, name="check drift", **ONCE)
retrain = task(monitor.retrain, name="train a challenger and run the gate", **RETRIED)
write_reports = task(monitor.report, name="write the monitoring reports", **ONCE)


@flow(name="monitor")
def monitor_flow() -> monitor.MonitorResult:
    """New data, then drift, then a challenger and the promotion gate."""
    s = get_settings()
    registry = connect(s)
    champion = load_champion(registry)
    new_files = find_new_data(s, champion)
    if not new_files:
        return monitor.summarize(champion)
    ingest_data(s.source_dir, s.ingested_dir)
    drift = check_drift(s, champion, new_files)
    if not drift.detected:
        result = monitor.summarize(champion, new_files, drift)
    else:
        result = monitor.summarize(champion, new_files, drift, retrain(s, registry, new_files))
    result = write_reports(s, champion, new_files, result)
    # Shown with the flow run in the Prefect UI
    create_markdown_artifact(reports.as_markdown(result.report), key="monitoring-report")
    logger.info("%s", result.outcome.value)
    return result


@flow(name="diagnostics")
def diagnostics_flow() -> dict:
    """Time the pipeline, check the data and the dependencies; the API serves the result."""
    return diagnostics.run_report(get_settings())


def serve_flows() -> None:  # pragma: no cover - runs until stopped; checked in docker compose
    """Register both flows with the Prefect server and run them on their schedules."""
    serve(*deployments())


def deployments() -> list:
    """
    The two flows with their schedules.

    Intervals, not cron: with Python 3.12, Prefect 3.9.9's server fails to
    compute the dates of a cron schedule (it mixes pendulum and zoneinfo time
    zones; Python 3.13 takes another code path), so a cron deployment never
    runs. An interval is all the loop needs.
    """
    s = get_settings()
    return [
        monitor_flow.to_deployment(name="scheduled", interval=timedelta(minutes=s.monitor_every_minutes)),
        diagnostics_flow.to_deployment(name="scheduled", interval=timedelta(minutes=s.diagnostics_every_minutes)),
    ]
