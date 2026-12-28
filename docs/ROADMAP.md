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
| 1 | **Foundation:** fix the retrain-scoring bug; installable `churnguard` package, typed settings, `churnguard` command, tests | In review ([note](steps/01-foundation.md)) |
| 2 | **Data:** `data/` folder layout, a data contract (Pandera) checked before training, and a simulator that replays monthly batches with drift you control | Planned |
| 3 | **Better model:** scikit-learn pipeline (one-hot encoding, scaling), logistic regression vs gradient boosting (LightGBM), tuning (Optuna), calibrated probabilities and a decision threshold chosen for the business cost; real before/after results | Planned |
| 4 | **Model registry:** MLflow tracking and registry with champion and challenger; a promotion gate so a worse model is never deployed | Planned |
| 5 | **Serving:** FastAPI with validated JSON requests, Docker image | Planned |
| 6 | **Orchestration:** Prefect flows instead of cron, and `docker compose up` for the whole platform | Planned |

## Phase 2: monitoring and responsible ML

- Drift and model-quality reports with Evidently.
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
| A retrained model is deployed even if it scores worse than the current one. Replaying a drifted batch deployed a model with F1 0.083 in place of one with 0.119. | Step 4 (promotion gate) |
| The drift check compares the deployed model's F1 on all ingested data (which includes its own training data) with its F1 on the test data, and any small dip triggers retraining. | Step 2, then Evidently in phase 2 |
| When new files cause no drift they are not recorded, so every run ingests them again. | Step 6 |
| `/prediction` reads a CSV file on the server from a path in the request. | Step 5 (JSON records) |
| The committed model was pickled with scikit-learn 1.4, which gives a version warning; pickles must never come from untrusted sources. | Step 4 (MLflow) |
| The model is weak: it finds 27 of the 393 customers who left (recall 0.069). Features are not scaled and categories are ordinal codes. | Step 3 |
