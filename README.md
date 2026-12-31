# ChurnGuard: ML model monitoring and re-deployment

**An automated monitoring loop for a deployed ML model.** It ingests new data, checks whether the production model has drifted, and if so trains a challenger, which replaces the champion only if a promotion gate finds it is not worse, on the test data and on new customers held out from its training, and not less fair to any gender or country. Every model is tracked in an MLflow registry with its metrics and lineage. Predictions are served by a FastAPI service that validates every request against the data contract, and Prefect runs the loop on a schedule. Prometheus watches the API and the latest monitoring report, with tested alert rules, and Grafana shows both on one dashboard. `docker compose up` starts the whole platform: MLflow server, Prefect server, API, scheduler, Prometheus and Grafana.

[![CI](https://github.com/BorchaniSalma/ChurnGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/BorchaniSalma/ChurnGuard/actions/workflows/ci.yml)
[![Secret scan](https://github.com/BorchaniSalma/ChurnGuard/actions/workflows/gitleaks.yml/badge.svg)](https://github.com/BorchaniSalma/ChurnGuard/actions/workflows/gitleaks.yml)
[![codecov](https://codecov.io/gh/BorchaniSalma/ChurnGuard/branch/master/graph/badge.svg)](https://codecov.io/gh/BorchaniSalma/ChurnGuard)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)

The model predicts customer churn (`Exited`) from bank-customer data with gradient boosting. It finds 268 of the 393 customers who left in the test data, where the original model found 27. The project is mostly about the **lifecycle around the model**: data checks, drift detection, retraining, a model registry and safe promotion.

> Started as the capstone project of the Udacity **Machine Learning DevOps Engineer** Nanodegree, from Udacity's starter template. It is being rebuilt into a production-style ML platform: see the [roadmap](docs/ROADMAP.md) and the [design decisions](docs/decisions/).

![ChurnGuard architecture: the monitoring loop, serving, and delivery](docs/images/architecture.svg)

The [case study](docs/CASE_STUDY.md) tells the story and the five decisions that mattered most, with what was measured; the [video script](docs/VIDEO_SCRIPT.md) walks through the demo in two minutes.

## Live demo

**[churnguard-srfh.onrender.com](https://churnguard-srfh.onrender.com)** (free instance: if nobody has used it recently, the first visit takes about a minute to wake it up).

The demo page ([`static/demo.html`](src/churnguard/static/demo.html), served by the API at `/`) lets anyone score a customer, read the SHAP reasons and the analyst's write-up, and follow the champion through a replayed simulated year: drift, retraining, and the gate's decisions, including a challenger rejected for being less fair. It runs on Render's free tier ([`render.yaml`](render.yaml)), redeployed on every merge once CI passes, from the same Dockerfile plus one stage that prepares the platform at build time ([`deploy/demo/`](deploy/demo/)). The free instance sleeps when nobody uses it, so the first visit can take a minute. Without an Anthropic API key in the service's environment, analyses are written by rules and say so.

To run it locally:

```bash
docker build -t churnguard:demo -f deploy/demo/Dockerfile .
docker run --rm -p 8000:8000 -e ANTHROPIC_API_KEY churnguard:demo   # then open http://localhost:8000
```

## Contents

1. [Lifecycle](#lifecycle)
2. [Architecture](#architecture)
3. [Features](#features)
4. [Tech stack](#tech-stack)
5. [Results](#results)
6. [How to run](#how-to-run)
7. [API](#api)
8. [Project structure](#project-structure)
9. [Roadmap](#roadmap)

## Lifecycle

```mermaid
flowchart LR
    cron([Prefect, every 10 min]) --> check{New CSV files<br/>in data/source/?}
    check -- no --> stop1([stop])
    check -- yes --> ingest[Ingest<br/>check the data contract,<br/>merge, deduplicate, encode]
    ingest --> drift{Drift on the new files?<br/>F1 drop beyond tolerance<br/>or PSI of a column ≥ 0.1}
    drift -- no --> stop2([keep the champion,<br/>mark files as checked])
    drift -- yes --> hold[Hold out half of<br/>the new customers]
    hold --> train[Train a challenger on the rest<br/>register it in MLflow with its<br/>metrics, data profile and lineage]
    train --> gate{Promotion gate, same customers<br/>for both models: not worse<br/>on the test data − 0.03<br/>and the new customers − 0.045,<br/>recall gap by gender and<br/>country not 0.06 wider?}
    gate -- yes --> promote([challenger becomes champion<br/>the API serves it at once])
    gate -- no --> reject([champion stays,<br/>decision recorded on the version])
```

Each step is a module of the `churnguard` package and a sub-command of the `churnguard` command:

| Step | Command | Module | Output |
|---|---|---|---|
| Ingest | `churnguard ingest` | `ingestion.py`, `contract.py` | `data/ingested/finaldata.csv`, `data/ingested/ingestedfiles.txt` |
| Train | `churnguard train` | `training.py`, `registry.py` | a new model version in the MLflow registry (`mlruns/`, or the server of `tracking_uri`), with the `challenger` alias |
| Promote | `churnguard promote` | `promotion.py` | moves the `champion` alias to the challenger if the promotion gate allows it |
| List models | `churnguard models` | `registry.py` | every version, its aliases, test F1 and gate decision |
| Report | `churnguard report` | `reporting.py` | `reports/confusion_matrix.png` (champion on test data) |
| Bootstrap | `churnguard bootstrap` | `cli.py` | ingest, train and promote a first model, only if there is no champion |
| Diagnose | `churnguard diagnose` | `diagnostics.py` | missing-data %, step timings, outdated packages; saved to `reports/diagnostics.json`, which the API serves |
| Monitor | `churnguard monitor` | `monitor.py`, `drift.py`, `reports.py` | runs the loop above once; with new data, writes a monitoring report in `reports/monitoring/` |
| Schedule | `churnguard schedule` | `flows.py` | runs the loop and the diagnostics as Prefect flows, every 10 minutes and every hour |
| Simulate | `churnguard simulate` | `simulation.py` | monthly batches in `data/simulated/`, with an optional made-up shock |
| Replay | `churnguard replay` | `simulation.py` | runs the loop month by month in `runs/replay/` and prints the timeline |

The folders are set in [`churnguard.toml`](churnguard.toml), and any of them can be overridden with an environment variable such as `CHURNGUARD_SOURCE_DIR` (see [`config.py`](src/churnguard/config.py)).

## Architecture

`docker compose up` runs seven services. The first five come from the ChurnGuard image, so clients and servers always share the same MLflow and Prefect versions; Prometheus and Grafana are their official images:

```mermaid
flowchart LR
    data[(data/source/<br/>new CSV files)] --> scheduler
    subgraph compose [docker compose]
        prefect[Prefect server<br/>schedules, runs, logs<br/>:4200]
        scheduler[scheduler<br/>monitoring flow every 10 min<br/>diagnostics flow every hour]
        mlflow[MLflow server<br/>runs, registry, model files<br/>:5000]
        api[API<br/>FastAPI :8000]
        bootstrap[bootstrap<br/>first model, once]
        prometheus[Prometheus<br/>metrics, alert rules<br/>:9090]
        grafana[Grafana<br/>dashboard<br/>:3000]
    end
    prefect -- runs due --> scheduler
    scheduler -- states and logs --> prefect
    scheduler -- challengers, promotion --> mlflow
    bootstrap -- version 1 --> mlflow
    api -- champion alias --> mlflow
    client([client]) -- POST /predict --> api
    scheduler -- monitoring report --> reports[(reports/)]
    reports --> api
    prometheus -- scrapes /metrics --> api
    grafana -- queries --> prometheus
```

The registry, the Prefect database and the Prometheus and Grafana data are Docker volumes; `data/` and `reports/` are this folder's. Ports are published on this machine only.

## Features

- **New-data detection:** compares the files in `data/source/` with the files the champion was trained on (recorded with it in the registry) or has already checked.
- **Data contract:** every incoming file is checked with Pandera (columns, types, value ranges, known countries, unique customers) before it is used, and a bad file is rejected with one line per broken rule.
- **Drift detection, two signals:**
  - *performance drift:* the deployed model's F1 on the new files is more than `f1_tolerance` (0.05) below its F1 on the test data;
  - *data drift:* a column of the new files has a Population Stability Index of at least `psi_threshold` (0.1) against the profile of the model's training data. PSI needs no labels, so it can warn before anyone knows which customers left.
- **Monitoring reports (Evidently):** whenever the loop finds new data, it writes a folder in `reports/monitoring/` with Evidently's data drift report (the new files against the champion's training data, column by column), its classification report (the champion on the new files against the test data) and a JSON summary with both, the PSI of each column and the loop's decision. The Prefect UI shows the summary as a table with each run, and the API serves the latest at `/monitoring`. Evidently's tests are reported, not acted on: on 40 simulated months without a shock, its default tests flagged a column in 6, PSI in none.
- **Simulation and replay:** simulated monthly batches with a made-up economic shock, and a replay that shows month by month what the loop decides and why.
- **Model:** gradient boosting (scikit-learn's `HistGradientBoostingClassifier`) with hyperparameters tuned by Optuna, and a decision threshold chosen by cross-validation to maximise F1. `churnguard compare` reproduces the comparison with the other candidates, and `churnguard tune` the search.
- **Model registry (MLflow):** every trained model is a version of the `churnguard` model, with its hyperparameters, cross-validated and test metrics, confusion matrix, the profile of its training data, the files it was trained on and a hash of the data. Two aliases mark what each version is for: `champion` (in production) and `challenger` (waiting for the gate). Everything stays local (a SQLite file), and MLflow's usage telemetry is turned off.
- **Promotion gate:** a challenger becomes champion only if it is not worse than the champion, beyond a tolerance, on two sets of customers that neither was trained on:
  - the fixed test data (2,000 customers, tolerance 0.03), so that a new model never forgets the customers the first one was judged on;
  - when the loop retrains on new data, half of the new customers, held out from the challenger's training (tolerance 0.045), so that the gate judges both models on the customers of today. In the first shocked month, over five simulations, the challenger is ahead by up to 0.077 on the new customers, while on the test data the two models differ by at most 0.024.

  - **fairness:** on the test data, the gap between the best and the worst group's recall (the share of leavers it finds), by gender and by country, must not be more than 0.06 wider than the champion's. A missed leaver gets no retention offer, so recall is where unfairness costs a customer. A model trained on labels where half the Spanish leavers were recorded as staying kept its F1 within 0.014 of the champion's, but found 33% of Spanish leavers instead of 64%: only this check rejects it.

  Each tolerance is two standard deviations of the difference between two equally good models on that many customers. The decision and its numbers, and the recall of each group, are recorded on the version. `churnguard promote --force` overrides it, and says so in the record.
- **Explanations:** `POST /explain` answers like `/predict`, with the reasons for each customer: the features that moved the score most, with the customer's value and whether it raises or lowers the risk (SHAP values, in log-odds). Every version also records which features drive it overall, as JSON and as a chart in MLflow. shap's fast tree explainer gave wrong values for scikit-learn's native category splits, silently: gender came out four times too important. The model now splits categories as numbers, which scores the same (F1 0.640 vs 0.639 over five seeds), and every explanation is checked to add up to the model's own score before it is returned.

  ```json
  {"churn_probability": 0.7882, "will_churn": true,
   "reasons": [{"feature": "NumOfProducts", "value": 3, "contribution": 1.5127, "effect": "raises"},
               {"feature": "Age", "value": 58, "contribution": 1.0021, "effect": "raises"}]}
  ```
- **LLM risk analyst:** `POST /analyze` takes one customer and returns the prediction, its five main reasons and a short written analysis for a relationship manager: a summary, the drivers in plain language, one to three retention actions and the caveats. The platform gathers the facts (prediction, SHAP reasons, latest monitoring report) and Claude Haiku 5.5 only writes about them, in a fixed structure; the risk level comes from the prediction, never from the LLM, and the prompt forbids actions based on gender or country. Without an `ANTHROPIC_API_KEY` the same structure is written by rules and the answer says so (`"source": "rules"`). Answers are cached and capped at 200 LLM calls a day (about $0.10); Prometheus counts analyses by source and the tokens used.
- **Incident notes:** when the loop retrains, it writes a note for the team with the report: title, summary, what happened, impact, actions taken and follow-up, with a severity set by the code (critical when quality dropped and no better model replaced the champion). Claude writes it from the report's facts, then every number in the note is checked against the report: a draft with a number that is neither in the report nor a rounding of one (a made-up difference, date, version or "3x") is sent back once, naming them, and a second failure falls back to a note written by rules. `GET /monitoring/incident`, `churnguard incident`, the Prefect UI and the demo page show it.
- **Safe model files:** models are saved with skops, which loads only the types on a reviewed list, instead of pickle, which runs whatever code a file contains. A test fails if a library update needs a type that has not been reviewed.
- **Consistent preprocessing:** a single module ([`preprocessing.py`](src/churnguard/preprocessing.py)) handles cleaning, category encoding and feature selection. Training, scoring, diagnostics and the API all use it, so they always see the same features.
- **Diagnostics:**
  - how long the ingestion and training steps take (measured in a temporary folder, so it never replaces the model);
  - summary statistics and the share of missing values per column;
  - outdated dependencies ("unknown" when they cannot be checked, never an empty list that would read as "up to date").

  They run on a schedule (or `churnguard diagnose`), and the API serves the latest report: a request never waits for a training run.
- **Command line:** one `churnguard` command for every step, built with Typer.
- **Typed settings:** validated with pydantic-settings; a typo in the settings file is an error, not a silent default.
- **FastAPI service:** customers are sent as JSON and checked against the same ranges and categories as the data contract, with an error naming each bad field. It answers with each customer's churn probability and decision, and the model version that answered. It checks the champion alias on each request, so a promoted model is served without a restart. Interactive documentation at `/docs`; `/health` and `/ready` for container orchestrators.
- **Docker image:** one image runs every command (serving by default), built in two stages from `uv.lock`, without build tools, as a non-root user, with a health check. CI builds it and trains, promotes and serves a model in containers on every pull request.
- **Orchestration with Prefect:** the monitoring loop and the diagnostics are Prefect flows, run every 10 minutes and every hour. Each step is a task, so the Prefect UI shows every run, how long each step took, its logs and what failed; the steps that talk to the registry are retried. The monitoring flow and `churnguard monitor` run the same step functions, so they always decide the same way.
- **Whole platform in one command:** `docker compose up` starts an MLflow server (registry and model files, shared by every container), a Prefect server, the API and the scheduler, and trains a first model if there is none. CI starts it, drops a month of shock data, runs the monitoring flow and checks that a challenger was trained.
- **Metrics, alerts and a dashboard:** the API serves Prometheus metrics: requests, response times, customers scored, how many it predicted would leave and their churn probabilities, and, read from the latest monitoring report when Prometheus asks, the PSI and Evidently score of each column, the champion's F1 and the share of customers who left. Six alert rules (API down, server errors, slow predictions, data drift, a rise of churn, a drop of quality) use the loop's own thresholds or measured ones, and `promtool` tests them in CI with the numbers of the simulated shock. The rise of churn, which neither drift measure flags, has its own alert: 5 points above the training data, which 0.2% of normal months and 96% of shocked ones reach.

  ![The Grafana dashboard after a month of simulated shock data: Balance has drifted, more customers leave, three alerts fire](docs/images/grafana-dashboard.png)
  *The dashboard after `docker compose up`, one month of **simulated** shock data and a few minutes of generated prediction requests.*
- **No usage data sent:** MLflow, Prefect, Evidently and Grafana telemetry are turned off, in the package, the image and compose.
- **A pull request cannot make the model worse:** CI trains the model from the pull request's code and settings and applies the promotion gate to it, against [`quality-baseline.json`](quality-baseline.json), the measures of the model trained from `master`: F1 may not drop by more than 0.03, PR-AUC by more than 0.02, and no recall gap by gender or country may widen by more than 0.06. The job summary shows every measure before and after. Tried on real mistakes: dropping a feature (F1 −0.11) and under-training (F1 −0.05) fail; another seed passes. PR-AUC is judged because the tuned threshold hides under-training: trained for 2 rounds, a model lost 0.009 of F1 but 0.055 of PR-AUC. A change that improves the model on purpose runs `churnguard quality --update`, and the new measures show in its diff.
- **Tests and CI:** a pytest suite with coverage (uploaded to Codecov) and a GitHub Actions workflow running ruff and pytest. gitleaks scans every push for secrets, and Dependabot keeps `uv.lock` and the actions up to date.
- **Developer setup:** dependencies locked with uv, pre-commit hooks (ruff, uv-lock, gitleaks) and a dev container.

## Tech stack

| Area | Tools |
|---|---|
| Data and model | pandas, scikit-learn (gradient boosting, tuned threshold), Optuna, Pandera, fairlearn, SHAP |
| LLM | Claude Haiku 5.5 through the Anthropic Python SDK (structured outputs) |
| Model lifecycle | MLflow (tracking, model registry, aliases), skops |
| Monitoring | Evidently (data drift and classification reports), PSI |
| Package and settings | src-layout package (hatchling), Typer, pydantic-settings |
| API | FastAPI, pydantic, uvicorn |
| Packaging | Docker (multi-stage, non-root, health check) |
| Reporting | matplotlib, seaborn |
| Orchestration | Prefect (flows, tasks, retries, schedules), docker compose |
| Observability | Prometheus (metrics, alert rules tested with promtool), Grafana |
| Quality | uv, ruff, pre-commit, pytest + coverage (in parallel with pytest-xdist), Codecov, gitleaks, Dependabot, GitHub Actions |

## Results

### Model

Trained on the 8,000 customers of `data/reference/`, evaluated once on the 2,000 held-out customers of `data/test/`:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Customers who left, found |
|---|---|---|---|---|---|---|
| v1: logistic regression on raw codes | 0.801 | 0.450 | 0.069 | 0.119 | 0.663* | 27 of 393 |
| **Gradient boosting, tuned** | **0.855** | **0.619** | **0.682** | **0.649** | **0.872** | **268 of 393** |

\* cross-validated on the training data; v1's ROC-AUC was not measured on the test data.

19.6% of the test customers left, so predicting "nobody leaves" already scores 0.804 accuracy: v1 was below that. The new model raises 165 false alarms among the 1,607 customers who stayed.

How each candidate did with 5-fold cross-validation on the training data (`churnguard compare`):

| Model | ROC-AUC | PR-AUC | F1 | Brier |
|---|---|---|---|---|
| v1: logistic regression on raw codes | 0.663 | 0.319 | 0.083 | 0.156 |
| Logistic regression, one-hot + scaling, tuned threshold | 0.762 | 0.466 | 0.481 | 0.137 |
| Gradient boosting, default settings, tuned threshold | 0.856 | 0.690 | 0.608 | 0.106 |
| Gradient boosting, tuned settings (`churnguard.toml`), tuned threshold | 0.864 | 0.704 | 0.623 | 0.103 |

LightGBM, tried separately in step 3, scored the same as scikit-learn's gradient boosting (ROC-AUC 0.856), so it is not used. The settings in `churnguard.toml` come from tuning with Optuna (`churnguard tune`, 40 trials): with the numeric splits of step 11 (re-measured here), they raise the cross-validated PR-AUC from 0.690 to 0.704.

### Drift detection (simulated data)

`churnguard simulate && churnguard replay` with the default settings: a first model trained on `data/reference/train1.csv`, then 12 simulated months of 600 customers, with a made-up economic shock in Germany from July:

| Month | Shock | F1 on new data | Highest PSI | Evidently flags (reported only) | Decision |
|---|---|---|---|---|---|
| 2025-01 | | 0.641 | EstimatedSalary 0.015 | | kept |
| 2025-02 | | 0.568 | Age 0.048 | Age 0.105 | kept |
| 2025-03 | | 0.589 | CreditScore 0.019 | | kept |
| 2025-04 | | 0.678 | Tenure 0.020 | | kept |
| 2025-05 | | 0.602 | CreditScore 0.016 | | kept |
| 2025-06 | | 0.652 | Balance 0.029 | | kept |
| 2025-07 | yes | 0.575 | **Balance 0.158** | Balance 0.227, EstimatedSalary 0.155 | PSI Balance: v2 **rejected, less fair by Gender** (F1 on new customers 0.643 vs 0.586) |
| 2025-08 | yes | 0.523 | Balance 0.212 | Balance 0.209 | F1 drop, PSI Balance: v3 promoted (F1 on new customers 0.615 vs 0.563) |
| 2025-09 | yes | 0.671 | Balance 0.127 | Balance 0.155 | PSI Balance: v4 promoted (F1 on new customers 0.595 vs 0.626) |
| 2025-10 | yes | 0.659 | Balance 0.149 | Balance 0.170 | PSI Balance: v5 promoted (F1 on new customers 0.675 vs 0.663) |
| 2025-11 | yes | 0.671 | Balance 0.143 | Balance 0.155 | PSI Balance: v6 promoted (F1 on new customers 0.662 vs 0.671) |
| 2025-12 | yes | 0.628 | Balance 0.091 | Balance 0.133 | kept |

PSI catches the shock in its first month and goes quiet once the model has seen enough of the new population. The gate compares each challenger with the champion on 300 new customers held out from its training (shown above), on the test data, and on fairness. July's challenger was better on the new customers but widened the gap of recall between women and men from 0.024 to 0.086: a change of 0.062 against a tolerance of 0.06, just above the largest change measured between retrainings on the same data (0.057, [decision 0021](docs/decisions/0021-fairness-in-the-gate.md)). The gate kept the champion for a month, and August's challenger passed. A challenger trained on bad data is rejected (see `tests/test_monitor.py`, where the labels of a batch are inverted: on the new customers, inverted too, the challenger looks better, and the test data is what catches it). The model's F1 falls to 0.575 in July, within tolerance, and to 0.523 in August, which the F1 check flags.

The same 12 months without the shock (`--scenario none`) trigger one retraining, in September: the champion's F1 on that month's 600 customers fell to 0.559 with no drift (highest PSI 0.030), and the challenger was promoted. F1 on 600 customers is noisy, so the F1 check can raise a false alarm; a wasted retraining is its cost, and the gate keeps it from doing harm.

Evidently's tests (normed Wasserstein distance for numbers, Jensen-Shannon for categories, threshold 0.1) see the same shock in Balance, and two columns the shock does not touch: Age in February and EstimatedSalary in July. Neither measure flags the shock's other changes, though one matters: in July the share of customers who left rises from 20.3% (the reference data) to 27.7%, and the share of active ones falls from 51.7% to 45.0%, yet PSI scores them 0.030 and 0.018, and Evidently 0.061 and 0.048, all below 0.1. A threshold set for the features misses a change of the target that a business would notice at once (see the roadmap's known limitations). Each month's reports are in `runs/replay/reports/monitoring/`.

## How to run

### Quick start: the whole platform

Requirements: Docker with Compose.

```bash
git clone https://github.com/BorchaniSalma/ChurnGuard.git
cd ChurnGuard
cp data/reference/*.csv data/source/   # the data the first model is trained on
docker compose up --build              # Ctrl+C to stop; add -d to run in the background
```

Then open the API at http://localhost:8000/docs, MLflow at http://localhost:5000, Prefect at http://localhost:4200, the Grafana dashboard at http://localhost:3000 (read-only without signing in) and the alerts at http://localhost:9090/alerts. For analyses written by Claude rather than by rules, export `ANTHROPIC_API_KEY` (an API key from the Claude Console) before `docker compose up`; it is passed to the API container only. To watch the loop react, drop new data into `data/source/` (for example a month from `churnguard simulate`) and run the `monitor` deployment from the Prefect UI, or wait up to 10 minutes.

The containers write to `data/` and `reports/` as user 1000. If `id -u` says otherwise, run `export CHURNGUARD_UID=$(id -u) CHURNGUARD_GID=$(id -g)` first. `docker compose down` stops everything and keeps the registry; `docker compose down -v` deletes it too. [`scripts/compose-smoke-test.sh`](scripts/compose-smoke-test.sh) runs the whole scenario in temporary folders and is what CI runs.

### Or step by step, without Docker

Requirements: Python 3.12.

### 1. Install

```bash
git clone https://github.com/BorchaniSalma/ChurnGuard.git
cd ChurnGuard
uv sync                          # creates .venv from uv.lock (installs Python 3.12 if needed)
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pre-commit install               # ruff, uv-lock and gitleaks before each commit
pytest -q --cov
churnguard --help                # lists every command
```

Without activating the environment, prefix commands with `uv run` (for example `uv run churnguard --help`).

No uv? `pip install -r requirements.txt -e . pytest pytest-xdist` also works: `requirements.txt` is exported from `uv.lock`. You can also open the folder in VS Code and choose **Reopen in Container**.

### 2. Train and promote a first model

Copy the reference data to `data/source/`, where ingestion reads new data:

```bash
cp data/reference/*.csv data/source/
churnguard ingest        # -> data/ingested/finaldata.csv
churnguard train         # -> version 1 in the registry, as the challenger
churnguard promote       # -> the gate: with no champion yet, version 1 becomes champion
churnguard models        # every version, its aliases, test F1 and gate decision
churnguard report        # -> reports/confusion_matrix.png
churnguard diagnose      # prints the diagnostics and saves them for the API
```

To browse the runs, metrics, charts and versions in MLflow's web interface:

```bash
churnguard ui            # http://127.0.0.1:5001
```

It runs `mlflow ui` on `mlruns/mlflow.db` with MLflow's usage telemetry turned off. To run `mlflow` commands yourself, set `MLFLOW_DISABLE_TELEMETRY=true` first.

To see why this model was chosen, or to search hyperparameters again (results go to `reports/`):

```bash
churnguard compare       # cross-validated metrics of each candidate model
churnguard tune          # Optuna search; prints a [model] table for churnguard.toml
```

### 3. Start the API

```bash
churnguard serve         # http://127.0.0.1:8000, documentation at /docs
churnguard api-report    # in a second terminal; writes reports/apireturns.txt
```

### 4. Run the monitoring loop

Drop a new CSV file with the same columns into `data/source/`, then run:

```bash
churnguard monitor
```

It prints what it decided and the numbers behind it (F1 on the new data, highest PSI, and the gate's decision if it trained a challenger).

### 4b. Watch it react to a simulated shock

```bash
churnguard simulate      # 12 months in data/simulated/, shock from month 7
churnguard replay        # runs the loop month by month in runs/replay/
churnguard simulate --scenario none   # the same months without the shock
```

The replay works in its own folder, with its own registry, and never touches `mlruns/`.

### 5. Run it on a schedule with Prefect

```bash
# terminal 1: the Prefect server and its UI (http://127.0.0.1:4200), without usage data
PREFECT_SERVER_ANALYTICS_ENABLED=false prefect server start
# terminal 2: the monitoring flow every 10 minutes, the diagnostics every hour
PREFECT_API_URL=http://127.0.0.1:4200/api churnguard schedule
```

The intervals are `monitor_every_minutes` and `diagnostics_every_minutes` in `churnguard.toml`.

### A single container

Without compose, one image runs any `churnguard` command; without a command, it serves the API. The data and a file registry are mounted into the container:

```bash
docker build -t churnguard .
mkdir -p mlruns && cp data/reference/*.csv data/source/
run="docker run --rm --user $(id -u):$(id -g) -v $PWD/data:/app/data -v $PWD/mlruns:/app/mlruns churnguard"
$run ingest && $run train && $run promote
docker run -d --name churnguard -p 8000:8000 --user $(id -u):$(id -g) \
    -v $PWD/data:/app/data -v $PWD/mlruns:/app/mlruns churnguard
```

`--user` lets the container write to your folders. With a file registry, use the image for every command or none: MLflow stores absolute paths, so a registry written outside the container (in `/home/you/...`) cannot be read inside it (in `/app/...`). With compose, or any MLflow server (`CHURNGUARD_TRACKING_URI=http://...`), this limit does not apply: the server stores the files. [`scripts/docker-smoke-test.sh`](scripts/docker-smoke-test.sh) runs this in a temporary folder.

## API

Interactive documentation, generated from the code, at http://127.0.0.1:8000/docs.

| Method | Endpoint | Returns |
|---|---|---|
| POST | `/predict` with `{"customers": [...]}` (1 to 1,000) | Each customer's churn probability and decision, the threshold and the model version |
| POST | `/explain` | The same, with each customer's main reasons (`?top=`, 1 to 10, default 3): feature, value, SHAP contribution, raises or lowers the risk. 409 if the champion predates decision 0022 |
| POST | `/analyze` | One customer: prediction, five main reasons, risk level and a written analysis (summary, drivers, retention actions, caveats); `source` says whether Claude or rules wrote it |
| GET | `/` | The demo page |
| GET | `/demo/timeline` | The replayed simulated year of the demo, month by month (`churnguard demo-prepare`) |
| GET | `/monitoring/report` | The latest Evidently data drift report, as an HTML page |
| GET | `/monitoring/incident` | The incident note of the latest report, if that run retrained: severity, the note, who wrote it and whether its numbers needed a second draft |
| GET | `/model` | The champion: version, threshold, test metrics, training files, MLflow run |
| GET | `/health` | 200 while the process is up |
| GET | `/ready` | 200 with the model version once a champion is loaded; 503 before |
| GET | `/summarystats` | Mean, median and standard deviation of each feature of the ingested data |
| GET | `/diagnostics` | The latest diagnostics report (missing-data %, step timings, outdated packages); 404 before the first one |
| GET | `/monitoring` | The summary of the latest monitoring report (drift of each column by PSI and by Evidently, quality, the loop's decision); 404 before the first one |
| GET | `/metrics` | Metrics for Prometheus: requests, latency, predictions, and the latest monitoring report |

A customer has the ten model features, with the column names of the data files. Each is checked against the data contract's ranges and categories, and a misspelt or extra field is an error: the answer is a 422 naming every bad field. With no champion yet, the model endpoints answer 503 with the commands to run.

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "customers": [{"CreditScore": 619, "Geography": "Germany", "Gender": "Female", "Age": 58,
                 "Tenure": 2, "Balance": 120000, "NumOfProducts": 3, "HasCrCard": 1,
                 "IsActiveMember": 0, "EstimatedSalary": 101348.88}]}'
```

```json
{"model_version": 1, "threshold": 0.3012, "predictions": [{"churn_probability": 0.96, "will_churn": true}]}
```

## Project structure

```
.
├── churnguard.toml          Folders, drift and promotion thresholds, model settings
├── pyproject.toml, uv.lock  Package, dependencies (uv), pytest, coverage and ruff settings
├── src/churnguard/
│   ├── cli.py               The churnguard command
│   ├── config.py            Typed settings (churnguard.toml, CHURNGUARD_* variables)
│   ├── artifacts.py         Names of the data files the steps share, and file records
│   ├── preprocessing.py     Shared cleaning, encoding and feature selection
│   ├── contract.py          The data contract every incoming file is checked against
│   ├── ingestion.py         Merge new CSV files, find files not seen yet
│   ├── training.py          Train the model (gradient boosting, tuned threshold)
│   ├── experiments.py       Model comparison and hyperparameter tuning (Optuna)
│   ├── scoring.py           F1 and other metrics of a model on a dataset
│   ├── registry.py          MLflow registry: register, load, champion and challenger aliases
│   ├── promotion.py         The promotion gate
│   ├── fairness.py          Recall by gender and by country, for the gate
│   ├── explain.py           SHAP values: each prediction's reasons, each version's feature importance
│   ├── analyst.py           The LLM risk analyst of /analyze, and its fallback by rules
│   ├── demo.py              Prepares the public demo; static/demo.html is its page
│   ├── incidents.py         Incident notes, and the check of every number in them
│   ├── holdout.py           New customers held out from training, to judge the challenger
│   ├── drift.py             Training-data profile and Population Stability Index
│   ├── monitor.py           Monitoring loop (new data -> drift -> challenger -> gate)
│   ├── flows.py             The loop and the diagnostics as Prefect flows, and their schedules
│   ├── simulation.py        Simulated months with a made-up shock, and the replay
│   ├── diagnostics.py       Latency, data integrity and dependency checks
│   ├── reporting.py         Confusion matrix
│   ├── reports.py           Monitoring reports (Evidently) and their summary
│   ├── metrics.py           Prometheus metrics: the API's, and the latest report's
│   ├── api.py               FastAPI service
│   ├── schemas.py           API requests and answers (pydantic), from the data contract
│   └── api_client.py        Calls every endpoint and saves the responses
├── docs/                    Roadmap, design decisions and step notes
├── quality-baseline.json    Measures of the model trained from master: what CI judges a change against
├── compose.yaml             The whole platform: MLflow, Prefect, bootstrap, API, scheduler, Prometheus, Grafana
├── monitoring/
│   ├── prometheus/          Scrape configuration, alert rules and their tests
│   └── grafana/             Data source, dashboard (JSON) and how Grafana loads them
├── Dockerfile               The image: every command and both servers
├── deploy/demo/             The demo image: its stage, and the Dockerfile generated from it
├── render.yaml              The demo on Render (Blueprint)
├── scripts/                 Smoke tests of the image, the whole platform and the demo (run in CI); the diagram's generator
├── data/
│   ├── reference/           Data the first model is trained on (train1.csv, train2.csv)
│   ├── test/                Held-out test data for scoring
│   ├── source/              New data arrives here
│   ├── ingested/            Merged, cleaned data (generated)
│   └── simulated/           Simulated months (generated)
├── mlruns/                  MLflow database and artifacts: every model version (generated)
├── runs/replay/             Replay workspace (generated)
├── reports/                 Confusion matrix, API answers, comparison and tuning results (generated)
└── tests/                   pytest suite
```

## Roadmap

ChurnGuard is being rebuilt step by step into a production-style ML platform. Phase 1 (the production core) is complete; next come drift reports and dashboards, fairness checks, SHAP explanations and an LLM assistant. See [docs/ROADMAP.md](docs/ROADMAP.md) for the plan and its progress, and [docs/decisions/](docs/decisions/) for why each choice was made.

## License

[MIT](LICENSE) © Salma Borchani. The project structure follows the starter template of the Udacity Machine Learning DevOps Engineer Nanodegree.
