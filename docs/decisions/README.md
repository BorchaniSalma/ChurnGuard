# Design decisions

Short records of the main choices: the context, what was decided, the alternatives,
and what it costs. They follow the
[Architecture Decision Record](https://adr.github.io/) format. A decision is never
edited after it is merged; a new record replaces it instead.

| # | Decision | Step |
|---|---|---|
| [0001](0001-installable-package.md) | Make the pipeline an installable package with a src layout | 1 |
| [0002](0002-typed-settings.md) | Typed settings with pydantic-settings, a TOML file and environment variables | 1 |
| [0003](0003-command-line.md) | One `churnguard` command with a sub-command per step (Typer) | 1 |
| [0004](0004-fail-loudly.md) | Steps that change production fail loudly instead of logging and going on | 1 |
| [0005](0005-data-contract.md) | Check every incoming file against a data contract (Pandera) | 2 |
| [0006](0006-two-drift-signals.md) | Detect drift with two signals: F1 on the new files and PSI on the inputs | 2 |
| [0007](0007-simulated-months.md) | Demonstrate drift with clearly labelled simulated months, replayed in a separate workspace | 2 |
| [0008](0008-gradient-boosting.md) | Gradient boosting from scikit-learn, not LightGBM | 3 |
| [0009](0009-threshold-for-f1.md) | Choose the decision threshold by cross-validation to maximise F1 | 3 |
| [0010](0010-tuning-is-an-experiment.md) | Tuning is a reviewed experiment, not part of retraining | 3 |
| [0011](0011-mlflow-registry.md) | Track every model in an MLflow registry, with champion and challenger aliases | 4 |
| [0012](0012-promotion-gate.md) | A promotion gate: the challenger must not be worse than the champion | 4 |
| [0013](0013-skops-not-pickle.md) | Save models with skops and a reviewed list of types, not pickle | 4 |
| [0014](0014-fastapi-json-contract.md) | Serve predictions with FastAPI, from JSON validated against the data contract | 5 |
| [0015](0015-docker-image.md) | One Docker image for every command, built from the lock file | 5 |
| [0016](0016-prefect-orchestration.md) | Orchestrate the loop with Prefect flows instead of cron | 6 |
| [0017](0017-mlflow-server-and-compose.md) | Run the platform with docker compose, around an MLflow server | 6 |
| [0018](0018-judge-on-new-customers.md) | Judge challengers on new customers held out from training | 7 |
| [0019](0019-evidently-reports.md) | Evidently for monitoring reports, PSI for the decision | 8 |
| [0020](0020-prometheus-and-grafana.md) | Prometheus metrics from the API, Grafana for the dashboard | 9 |
| [0021](0021-fairness-in-the-gate.md) | Fairness in the promotion gate: recall gap by gender and by country | 10 |
| [0022](0022-shap-explanations.md) | SHAP explanations, and categories split as numbers so they are exact | 11 |
| [0023](0023-ci-quality-gate.md) | CI applies the promotion gate to every pull request, with PR-AUC | 12 |
| [0024](0024-llm-risk-analyst.md) | An LLM risk analyst: one structured call to Claude Haiku 5.5 over facts the platform gathers | 13 |
| [0025](0025-live-demo.md) | A live demo on a Hugging Face Space, prepared at build time and deployed from GitHub Actions (superseded by 0026) | 14 |
| [0026](0026-demo-on-render.md) | The demo on Render's free tier, built from a committed Dockerfile | 14 |
| [0027](0027-incident-notes.md) | Incident notes by Claude, with every number checked against the report | 15 |
