# ChurnGuard roadmap

ChurnGuard started as the capstone of the Udacity ML DevOps Engineer Nanodegree: a cron
job that retrains a churn model when its score drops. This roadmap turns it, step by
step, into a production-style ML platform.

**The demo it builds towards:** replay 12 months of customer data. In month 7 the
customers change (a simulated economic shock). The dashboard turns red, drift is
detected, a challenger model is trained, it is promoted only if it beats the champion
without being unfair to any group, and an assistant writes the incident note.

Each step is one branch, reviewed and merged on its own. The reasons behind the main
choices are in [decisions/](decisions/), and each step has a short note in
[steps/](steps/).

## Phase 1: production core

| # | Step | Status |
|---|---|---|
| 1 | **Foundation:** fix the retrain-scoring bug; installable `churnguard` package, typed settings, `churnguard` command, tests | Done ([note](steps/01-foundation.md)) |
| 2 | **Data and drift:** `data/` and `models/` layout, a data contract (Pandera) on every incoming file, drift detection on the new files only (F1 and PSI), a simulator with a made-up shock and a month-by-month replay | Done ([note](steps/02-data-and-drift.md)) |
| 3 | **Better model:** candidates compared with cross-validation, gradient boosting tuned with Optuna, a decision threshold chosen for F1; recall on the test data from 0.069 to 0.685 | Done ([note](steps/03-better-model.md)) |
| 4 | **Model registry:** MLflow tracking and registry with champion and challenger aliases, lineage of every model, a promotion gate so a worse model is never deployed, skops instead of pickle | Done ([note](steps/04-model-registry.md)) |
| 5 | **Serving:** FastAPI with JSON requests validated against the data contract, health and readiness checks, a non-root Docker image built from the lock file and checked in CI | In review ([note](steps/05-fastapi-docker.md)) |
| 6 | **Orchestration:** Prefect flows instead of cron, an MLflow server, and `docker compose up` for the whole platform | Planned |

## Phase 2: monitoring and responsible ML

- Drift and model-quality reports with Evidently, on top of the PSI check from step 2.
- Prometheus metrics and a Grafana dashboard with alerts.
- Fairness checks by gender and country, as part of the promotion gate.
- SHAP explanations for each prediction.
- A CI gate: a pull request fails if model quality drops.

## Phase 3: the AI-engineer layer and showcase

- An LLM "risk analyst" that explains, from the SHAP values, why a customer is at risk
  and suggests retention actions.
- An incident agent that turns a drift report into a short incident note, with checks
  that every number it writes comes from the report.
- A live demo, a 2-minute video, an architecture diagram and a case study.

## Known limitations

Found while rebuilding step 1, and left for the step that replaces the code concerned:

| Limitation | Fixed in |
|---|---|
| ~~A retrained model is deployed even if it scores worse than the current one. Replaying a drifted batch deployed a model with F1 0.083 in place of one with 0.119.~~ | Done in step 4 (promotion gate) |
| ~~The drift check compares the deployed model's F1 on all ingested data (which includes its own training data) with its F1 on the test data, and any small dip triggers retraining.~~ | Done in step 2: new files only, a tolerance, and PSI |
| ~~When new files cause no drift they are not recorded, so every run ingests them again.~~ | Done in step 2 (`checkedfiles.txt`) |
| ~~The committed model was pickled with scikit-learn 1.4, which gives a version warning.~~ | Done in step 2 (retrained); in step 4, pickles are replaced by skops files in MLflow |
| ~~The model is weak: it finds 27 of the 393 customers who left (recall 0.069), and its F1 on a month of customers is mostly noise (two false alarms in the replay).~~ | Done in step 3: 269 of 393, no false alarms in the replay |
| The decision threshold maximises F1, which weighs a missed leaver and a false alarm the same. With the real cost of a retention offer and of a lost customer, it should minimise the cost instead. | When real costs are known (a setting) |
| ~~`/prediction` reads a CSV file on the server from a path in the request.~~ | Done in step 5: `/predict` takes validated JSON |
| Retraining uses all the data ever received, with the same weight; after a lasting change, recent months should count more. | Step 6 (training window) |
| After a shock, new models are still scored on the pre-shock test data, so their F1 says little about the new population. The promotion gate compares models on this same data, so it cannot yet tell whether a challenger is better on the new population. | Phase 2 (rolling evaluation set) |
| The registry is a local SQLite file, used by one machine. Several services sharing it need an MLflow server. Because MLflow records absolute paths, a registry written on the host cannot be read in a container. | Step 6 (MLflow server) |
| The Docker image is about 1.35 GB, most of it MLflow's dependencies (pyarrow alone is 170 MB). | Step 6 (`mlflow-skinny` once there is a server) |
| `/diagnostics` times a training run inside the request: a few seconds of CPU on a GET. | Step 6 (a scheduled job) |
| The API has no authentication or rate limit. | Behind a gateway when deployed |
| A rejected challenger's files are recorded as checked, so the next drift will retrain on them along with newer data. | Kept on purpose: the data is not thrown away, only that model |
