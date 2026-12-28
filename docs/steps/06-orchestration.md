# Step 6: Orchestration and the whole platform

**Branch:** `feat/orchestration` (built on step 5)

## What changed

| Commit | What | Main files |
|---|---|---|
| `feat(orchestration)` | A `tracking_uri` setting (the registry is an MLflow server when set); the loop split into shared steps; the loop and the diagnostics as Prefect flows with retries and interval schedules; `churnguard schedule` and `churnguard bootstrap`; the API serves the latest diagnostics report; MLflow and Prefect telemetry off in one place | `registry.py`, `monitor.py`, `flows.py`, `diagnostics.py`, `api.py`, `config.py`, `cli.py`, `__init__.py` |
| `feat(compose)` | `docker compose up`: MLflow server, Prefect server, bootstrap, API and scheduler; a smoke test of the whole platform in CI; cron removed | `compose.yaml`, `Dockerfile`, `scripts/compose-smoke-test.sh`, `.github/workflows/ci.yml` |
| `test` | Flow tests on a temporary Prefect server, bootstrap, schedule, the settings fixture shared | `tests/` |
| `docs` | README (quick start, architecture diagram), roadmap, decisions 0016 and 0017, this note | `docs/`, `README.md` |

## Why

- **Prefect instead of cron** ([0016](../decisions/0016-prefect-orchestration.md)):
  a history of every run, each step's duration and logs, retries on the steps
  that talk to the registry, and a UI. The flow runs the same step functions
  as `churnguard monitor`, so the two never decide differently.
- **An MLflow server** ([0017](../decisions/0017-mlflow-server-and-compose.md)):
  every container and the host share one registry, and model files travel
  over HTTP, which removes step 5's absolute-path limit.
- **One command for the platform:** `docker compose up` starts the five
  services in the right order, trains a first model if needed, and waits until
  everything is healthy.
- **Diagnostics out of the request:** a scheduled flow writes the report and
  the API serves it.

## Results

- `docker compose up --wait` brings up the whole platform, first model
  included, in about 30 seconds once the image is built.
- In the compose smoke test, a month of simulated shock data arrives, the
  monitoring flow detects the drift, trains version 2, the gate promotes it,
  and the API serves version 2 without a restart. About 50 seconds in all.
- Phase 1 of the roadmap, the production core, is complete.

## Problems found on the way

- **Prefect and FastAPI versions.** uv first chose Prefect 3.8.8, the newest
  release that accepted our FastAPI 0.169, but its server does not start with
  it (`Body()` no longer takes `min_items`). Prefect 3.9.9 declares FastAPI
  `>=0.165,<0.166`; the API was moved to FastAPI 0.165.2, and its tests pass
  unchanged.
- **Cron schedules never ran.** With Python 3.12, Prefect 3.9.9's server
  fails to compute cron dates (pendulum and zoneinfo time zones mixed). The
  deployments registered, the UI showed them, and nothing ran. Interval
  schedules avoid that code; the smoke test now checks that runs are
  scheduled.
- **Telemetry.** Running the flow tests, Prefect tried to reach
  `sens-o-matic.prefect.io` (blocked by the sandbox). Both MLflow's and
  Prefect's usage data are now turned off in `churnguard/__init__.py` and in
  the image, and a test checks it. Run on its own, `prefect server start`
  does not read ChurnGuard's settings, so the README includes the setting in
  the command.
- **Prefect UI.** As a non-root user, the server could not copy its UI files
  into the package folder: they now go to its volume.
- **MLflow 3 refuses unknown host names** (protection against DNS
  rebinding): the server lists `mlflow:5000` as allowed.
- **"Nothing outdated" when nothing was checked.** In the image, there is no
  uv or pip to list outdated packages, and the diagnostics returned an empty
  list, which reads as "up to date". It now says "unknown".

## How it was checked

- Tests: 70 to 79, including four Prefect flow runs on a temporary Prefect
  server, the interval schedules, telemetry settings, bootstrap run twice,
  and the "unknown" outdated-packages case.
- A local MLflow server: train, promote and list through `tracking_uri`.
- Without Docker: `prefect server start` and `churnguard schedule`, then a
  monitoring run triggered from the command line.
- With Docker: both smoke tests, and the Prefect and MLflow UIs answering.

## What to look at when reviewing

- `src/churnguard/flows.py`: the flows, about 60 lines.
- `src/churnguard/monitor.py`: the steps both the command and the flow use.
- `compose.yaml`: the five services and why each setting is there.
- Run `docker compose up --build`, then open http://localhost:4200 and
  http://localhost:5000.

## How to talk about it

"The loop used to run from a cron line that said nothing when it failed. I
moved it to Prefect: the same step functions the command line uses run as
tasks, with retries only where they help, and every run, step and log line is
in the UI. The registry moved to an MLflow server, so every container shares
it, and `docker compose up` starts the whole platform: MLflow, Prefect, a
bootstrap job that trains the first model, the API and the scheduler. CI runs
the full scenario: shock data arrives, the scheduled flow detects drift, a
challenger passes the gate and the API serves it. On the way, the end-to-end
test caught a Prefect bug where cron schedules silently never ran on Python
3.12, and I switched to interval schedules and made the test check that runs
are scheduled."
