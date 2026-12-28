# 0016. Orchestrate the loop with Prefect flows instead of cron

**Status:** accepted (step 6)

## Context

Until step 5, a cron line ran `churnguard monitor` every ten minutes and
appended its output to a log file. Cron says nothing when a run fails, keeps
no history of runs, cannot retry a step, and shows nothing of what the loop
decided unless someone reads the log.

## Decision

The monitoring loop and the diagnostics are Prefect flows (`flows.py`), run on
a schedule by `churnguard schedule` against a Prefect server.

- **The same steps as `churnguard monitor`.** The loop is split into step
  functions in `monitor.py` (find new data, check drift, retrain), each making
  its own decisions. `run_once` chains them for the command line; the flow
  runs the same functions as Prefect tasks. The two cannot decide differently,
  and the flow tests repeat the loop's scenarios (no new data, a normal
  batch, a batch with inverted labels).
- **Retries where they help:** connecting to the registry, loading the
  champion and training the challenger talk to the MLflow server, which may be
  restarting: two retries, 20 seconds apart. Ingestion and the drift check
  are not retried: a file that breaks the data contract fails the same way
  every time, and the run should fail loudly.
- **Diagnostics leave the API.** Timing a training run took seconds of CPU
  inside a GET request. A diagnostics flow now runs every hour and saves a
  report that `/diagnostics` serves.
- **Interval schedules** (every 10 minutes, every 60 minutes), not cron: with
  Python 3.12, Prefect 3.9.9's server fails to compute cron dates (it builds
  them with pendulum time zones, then hands them to a library that only
  accepts the standard `zoneinfo` ones). The deployment registers, but never
  runs. Found by the compose smoke test, which now checks that runs are
  scheduled.
- **No usage data:** Prefect's server sends anonymous telemetry by default.
  It is turned off in `churnguard/__init__.py` and in the image.

## Alternatives

- **Keep cron:** nothing to install, but no history, no retries and no view
  of failures; it also does not exist on Windows.
- **Apache Airflow:** the most widely used orchestrator, but heavy to run
  (scheduler, webserver, metadata database, workers) and built around DAG
  files rather than plain Python functions. Too much infrastructure for two
  flows.
- **Dagster:** strong for data assets and lineage, a good fit for the data
  side. Prefect's model (decorated Python functions, called like functions in
  tests) matches a loop that is mostly decisions.
- **Python 3.13** to keep cron schedules: a change of interpreter for CI, the
  image and the dev container, for a library bug that an interval avoids.

## Consequences

- Prefect is a main dependency: 65 more packages, and it pins FastAPI to
  `>=0.165,<0.166` (the version range it is tested with). Prefect 3.8.8, which
  accepted FastAPI 0.169, fails to start its server with it.
- Running the schedule needs a Prefect server: docker compose starts one; on
  its own, `prefect server start` does.
- Each run, step, duration, retry and log line is in the Prefect UI.
