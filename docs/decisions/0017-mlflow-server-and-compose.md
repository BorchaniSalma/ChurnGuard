# 0017. Run the platform with docker compose, around an MLflow server

**Status:** accepted (step 6)

## Context

After step 5, the registry was a SQLite file and a folder of model files. MLflow
records absolute paths, so a registry written on the host could not be read in
a container, and two containers could not share one safely. Starting the
platform meant several commands in several terminals.

## Decision

`docker compose up` starts five services, all from the ChurnGuard image:

| Service | Runs | Why |
|---|---|---|
| `mlflow` | `mlflow server`, SQLite and model files on a volume | one registry for every container and for the host; clients upload and download model files over HTTP, so paths no longer matter |
| `prefect` | `prefect server start`, its database on a volume | schedules, run history, logs, UI |
| `bootstrap` | `churnguard bootstrap`, then exits | trains and promotes a first model only if there is no champion, so the API is ready on a fresh start and a restart changes nothing |
| `api` | `churnguard serve` | predictions; starts after bootstrap |
| `scheduler` | `churnguard schedule` | the monitoring and diagnostics flows |

- **One image for every service,** servers included: the MLflow and Prefect
  servers always run the same versions as their clients.
- **`tracking_uri`** is a new setting: when set, the registry is that server;
  when not, it is the local folder as before. The same code runs in both.
- **Ports published on 127.0.0.1 only,** and the MLflow server accepts only the
  host names it is reached by (`--allowed-hosts`), as MLflow 3 requires.
- **Health checks and start order:** the API waits for bootstrap, which waits
  for a healthy MLflow server; the scheduler also waits for Prefect.
  `docker compose up --wait` returns when everything is healthy.
- **Checked end to end in CI** (`scripts/compose-smoke-test.sh`): start the
  platform, check that Prefect has scheduled runs, drop a month of simulated
  shock data, run the monitoring flow, check that a challenger was trained
  and that the API serves the champion.

## Alternatives

- **Kubernetes manifests or Helm:** the target for a real deployment, but a
  cluster to run for a demo on one machine. Compose files translate to it.
- **The official MLflow and Prefect images:** smaller and maintained by their
  projects, but their versions would have to be kept in step with the client
  libraries by hand.
- **PostgreSQL and MinIO (S3) for the servers:** what a shared deployment
  needs. On one machine, SQLite files on volumes do the same job with two
  fewer services.

## Consequences

- The whole platform starts in about 30 seconds after the image is built,
  and trains the first model on the way.
- The containers write to `data/` and `reports/` as user 1000; another user
  sets `CHURNGUARD_UID` and `CHURNGUARD_GID`.
- The image is about 1.5 GB, since it holds both servers.
- The registry and the Prefect history survive `docker compose down`;
  `docker compose down -v` deletes them.
