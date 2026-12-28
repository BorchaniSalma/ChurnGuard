# 0011. Track every model in an MLflow registry, with champion and challenger aliases

**Status:** accepted (step 4)

## Context

Until step 3, "production" was a folder: `models/production/` held one pickled
model, its score in a text file, its data profile and the list of files it was
trained on. Deploying copied four files. There was no history: once replaced, a
model and its numbers were gone, and nothing recorded which data or settings had
produced it.

## Decision

Use MLflow's tracking and model registry, stored locally in `mlruns/` (a SQLite
database and an artifact folder):

- every training run records its hyperparameters, cross-validated and test
  metrics, confusion matrix, the profile of its training data, the files it was
  trained on and a SHA-256 hash of the merged data;
- its model becomes a new version of the registered model `churnguard`;
- two **aliases** say what a version is for: `challenger` (the latest trained)
  and `champion` (in production). Promoting is moving the `champion` alias: one
  database update, so it is never half done, and a rollback is moving it back
  (`churnguard promote --version N --force`);
- everything that used `models/production/` (the monitoring loop, the API, the
  report) loads the champion from the registry. The API checks the alias on
  each request (a few milliseconds) and reloads only when it has moved, so a
  promoted model is served without a restart.

## Alternatives

- **Keep the folder and add version numbers to file names:** reinvents a
  registry without the history browser, the run metadata or the API.
- **MLflow stages** (`Staging`, `Production`): deprecated in MLflow 2.9 in
  favour of aliases.
- **A remote MLflow server or a managed registry** (SageMaker, Vertex AI,
  Databricks): needed when several services or people share the registry. For
  one machine it adds a service to run and pay for. Step 6 (docker compose) is
  where a server makes sense; the code only needs a different tracking URI.
- **DVC or Weights & Biases:** DVC versions files well but has no promotion
  aliases or run browser; W&B is a hosted service that would receive the data's
  statistics.

## Consequences

- The project gains MLflow and its dependencies (about 20 direct ones). It is
  pinned (`mlflow==3.19.0`) because the registry's database format is tied to
  the version.
- MLflow sends anonymous usage telemetry by default. ChurnGuard turns it off
  (`MLFLOW_DISABLE_TELEMETRY`), including for `churnguard ui`, so the project
  never sends data unasked.
- A fresh clone has no champion: the first run is `ingest`, `train`, `promote`.
  The committed `models/production/` folder is removed, and with it the last
  pickle in the repository.
- Artifact paths in the database are absolute, so moving `mlruns/` to another
  folder breaks them; delete it and retrain instead.
- `churnguard ui` opens MLflow's web interface on the registry.
