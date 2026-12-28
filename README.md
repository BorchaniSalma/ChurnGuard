# ChurnGuard: ML model monitoring and re-deployment

**An automated monitoring loop for a deployed ML model.** It ingests new data, checks whether the production model has drifted, and if so trains a challenger, which replaces the champion only if a promotion gate finds it is not worse. Every model is tracked in an MLflow registry with its metrics and lineage. Predictions are served by a FastAPI service that validates every request against the data contract, packaged as a Docker image; a cron job runs the loop.

[![CI](https://github.com/BorchaniSalma/ChurnGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/BorchaniSalma/ChurnGuard/actions/workflows/ci.yml)
[![Secret scan](https://github.com/BorchaniSalma/ChurnGuard/actions/workflows/gitleaks.yml/badge.svg)](https://github.com/BorchaniSalma/ChurnGuard/actions/workflows/gitleaks.yml)
[![codecov](https://codecov.io/gh/BorchaniSalma/ChurnGuard/branch/master/graph/badge.svg)](https://codecov.io/gh/BorchaniSalma/ChurnGuard)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)

The model predicts customer churn (`Exited`) from bank-customer data with gradient boosting. It finds 269 of the 393 customers who left in the test data, where the original model found 27. The project is mostly about the **lifecycle around the model**: data checks, drift detection, retraining, a model registry and safe promotion.

> Started as the capstone project of the Udacity **Machine Learning DevOps Engineer** Nanodegree, from Udacity's starter template. It is being rebuilt into a production-style ML platform: see the [roadmap](docs/ROADMAP.md) and the [design decisions](docs/decisions/).

## Contents

1. [Lifecycle](#lifecycle)
2. [Features](#features)
3. [Tech stack](#tech-stack)
4. [Results](#results)
5. [How to run](#how-to-run)
6. [API](#api)
7. [Project structure](#project-structure)
8. [Roadmap](#roadmap)

## Lifecycle

```mermaid
flowchart LR
    cron([cron, every 10 min]) --> check{New CSV files<br/>in data/source/?}
    check -- no --> stop1([stop])
    check -- yes --> ingest[Ingest<br/>check the data contract,<br/>merge, deduplicate, encode]
    ingest --> drift{Drift on the new files?<br/>F1 drop beyond tolerance<br/>or PSI of a column ≥ 0.1}
    drift -- no --> stop2([keep the champion,<br/>mark files as checked])
    drift -- yes --> train[Train a challenger<br/>register it in MLflow with its<br/>metrics, data profile and lineage]
    train --> gate{Promotion gate<br/>challenger F1 ≥<br/>champion F1 − 0.03?}
    gate -- yes --> promote([challenger becomes champion<br/>the API serves it at once])
    gate -- no --> reject([champion stays,<br/>decision recorded on the version])
```

Each step is a module of the `churnguard` package and a sub-command of the `churnguard` command:

| Step | Command | Module | Output |
|---|---|---|---|
| Ingest | `churnguard ingest` | `ingestion.py`, `contract.py` | `data/ingested/finaldata.csv`, `data/ingested/ingestedfiles.txt` |
| Train | `churnguard train` | `training.py`, `registry.py` | a new model version in the MLflow registry (`mlruns/`), with the `challenger` alias |
| Promote | `churnguard promote` | `promotion.py` | moves the `champion` alias to the challenger if the promotion gate allows it |
| List models | `churnguard models` | `registry.py` | every version, its aliases, test F1 and gate decision |
| Report | `churnguard report` | `reporting.py` | `reports/confusion_matrix.png` (champion on test data) |
| Diagnose | `churnguard diagnose` | `diagnostics.py` | summary statistics, missing-data %, step timings, outdated packages |
| Orchestrate | `churnguard monitor` | `monitor.py`, `drift.py` | runs the loop above once |
| Simulate | `churnguard simulate` | `simulation.py` | monthly batches in `data/simulated/`, with an optional made-up shock |
| Replay | `churnguard replay` | `simulation.py` | runs the loop month by month in `runs/replay/` and prints the timeline |

The folders are set in [`churnguard.toml`](churnguard.toml), and any of them can be overridden with an environment variable such as `CHURNGUARD_SOURCE_DIR` (see [`config.py`](src/churnguard/config.py)).

## Features

- **New-data detection:** compares the files in `data/source/` with the files the champion was trained on (recorded with it in the registry) or has already checked.
- **Data contract:** every incoming file is checked with Pandera (columns, types, value ranges, known countries, unique customers) before it is used, and a bad file is rejected with one line per broken rule.
- **Drift detection, two signals:**
  - *performance drift:* the deployed model's F1 on the new files is more than `f1_tolerance` (0.05) below its F1 on the test data;
  - *data drift:* a column of the new files has a Population Stability Index of at least `psi_threshold` (0.1) against the profile of the model's training data. PSI needs no labels, so it can warn before anyone knows which customers left.
- **Simulation and replay:** simulated monthly batches with a made-up economic shock, and a replay that shows month by month what the loop decides and why.
- **Model:** gradient boosting (scikit-learn's `HistGradientBoostingClassifier`) with hyperparameters tuned by Optuna, and a decision threshold chosen by cross-validation to maximise F1. `churnguard compare` reproduces the comparison with the other candidates, and `churnguard tune` the search.
- **Model registry (MLflow):** every trained model is a version of the `churnguard` model, with its hyperparameters, cross-validated and test metrics, confusion matrix, the profile of its training data, the files it was trained on and a hash of the data. Two aliases mark what each version is for: `champion` (in production) and `challenger` (waiting for the gate). Everything stays local (a SQLite file), and MLflow's usage telemetry is turned off.
- **Promotion gate:** a challenger becomes champion only if its F1 on the test data is no more than `promotion_tolerance` (0.03) below the champion's: two models that differ only by their random seed already differ by up to 0.03. The decision and its numbers are recorded on the version. `churnguard promote --force` overrides it, and says so in the record.
- **Safe model files:** models are saved with skops, which loads only the types on a reviewed list, instead of pickle, which runs whatever code a file contains. A test fails if a library update needs a type that has not been reviewed.
- **Consistent preprocessing:** a single module ([`preprocessing.py`](src/churnguard/preprocessing.py)) handles cleaning, category encoding and feature selection. Training, scoring, diagnostics and the API all use it, so they always see the same features.
- **Diagnostics:**
  - how long the ingestion and training steps take (measured in a temporary folder, so it never replaces the model);
  - summary statistics and the share of missing values per column;
  - outdated dependencies.
- **Command line:** one `churnguard` command for every step, built with Typer.
- **Typed settings:** validated with pydantic-settings; a typo in the settings file is an error, not a silent default.
- **FastAPI service:** customers are sent as JSON and checked against the same ranges and categories as the data contract, with an error naming each bad field. It answers with each customer's churn probability and decision, and the model version that answered. It checks the champion alias on each request, so a promoted model is served without a restart. Interactive documentation at `/docs`; `/health` and `/ready` for container orchestrators.
- **Docker image:** one image runs every command (serving by default), built in two stages from `uv.lock`, without build tools, as a non-root user, with a health check. CI builds it and trains, promotes and serves a model in containers on every pull request.
- **Scheduling** with cron ([`cronjob.txt`](cronjob.txt)).
- **Tests and CI:** a pytest suite with coverage (uploaded to Codecov) and a GitHub Actions workflow running ruff and pytest. gitleaks scans every push for secrets, and Dependabot keeps `uv.lock` and the actions up to date.
- **Developer setup:** dependencies locked with uv, pre-commit hooks (ruff, uv-lock, gitleaks) and a dev container.

## Tech stack

| Area | Tools |
|---|---|
| Data and model | pandas, scikit-learn (gradient boosting, tuned threshold), Optuna, Pandera |
| Model lifecycle | MLflow (tracking, model registry, aliases), skops |
| Package and settings | src-layout package (hatchling), Typer, pydantic-settings |
| API | FastAPI, pydantic, uvicorn |
| Packaging | Docker (multi-stage, non-root, health check) |
| Reporting | matplotlib, seaborn |
| Scheduling | cron |
| Quality | uv, ruff, pre-commit, pytest + coverage (in parallel with pytest-xdist), Codecov, gitleaks, Dependabot, GitHub Actions |

## Results

### Model

Trained on the 8,000 customers of `data/reference/`, evaluated once on the 2,000 held-out customers of `data/test/`:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Customers who left, found |
|---|---|---|---|---|---|---|
| v1: logistic regression on raw codes | 0.801 | 0.450 | 0.069 | 0.119 | 0.663* | 27 of 393 |
| **Gradient boosting, tuned** | **0.857** | **0.623** | **0.685** | **0.652** | **0.873** | **269 of 393** |

\* cross-validated on the training data; v1's ROC-AUC was not measured on the test data.

19.6% of the test customers left, so predicting "nobody leaves" already scores 0.804 accuracy: v1 was below that. The new model raises 163 false alarms among the 1,607 customers who stayed.

How each candidate did with 5-fold cross-validation on the training data (`churnguard compare`):

| Model | ROC-AUC | PR-AUC | F1 | Brier |
|---|---|---|---|---|
| v1: logistic regression on raw codes | 0.663 | 0.319 | 0.083 | 0.156 |
| Logistic regression, one-hot + scaling, tuned threshold | 0.762 | 0.466 | 0.481 | 0.137 |
| Gradient boosting, default settings, tuned threshold | 0.857 | 0.692 | 0.618 | 0.105 |

LightGBM, tried separately, scored the same as scikit-learn's gradient boosting (ROC-AUC 0.856), so it is not used. Tuning with Optuna (`churnguard tune`, 40 trials) raised the cross-validated PR-AUC from 0.693 to 0.707.

### Drift detection (simulated data)

`churnguard simulate && churnguard replay` with the default settings: a first model trained on `data/reference/train1.csv`, then 12 simulated months of 600 customers, with a made-up economic shock in Germany from July:

| Month | Shock | F1 on new data | Highest PSI | Decision |
|---|---|---|---|---|
| 2025-01 | | 0.656 | EstimatedSalary 0.015 | kept |
| 2025-02 | | 0.608 | Age 0.048 | kept |
| 2025-03 | | 0.623 | CreditScore 0.019 | kept |
| 2025-04 | | 0.656 | Tenure 0.020 | kept |
| 2025-05 | | 0.622 | CreditScore 0.016 | kept |
| 2025-06 | | 0.667 | Balance 0.029 | kept |
| 2025-07 | yes | 0.597 | **Balance 0.158** | PSI Balance: v2 promoted (F1 0.633 vs 0.626) |
| 2025-08 | yes | 0.630 | Balance 0.194 | PSI Balance: v3 promoted (F1 0.633 vs 0.633) |
| 2025-09 | yes | 0.650 | Balance 0.124 | PSI Balance: v4 promoted (F1 0.631 vs 0.633) |
| 2025-10 | yes | 0.665 | Balance 0.144 | PSI Balance: v5 promoted (F1 0.630 vs 0.631) |
| 2025-11 | yes | 0.687 | Balance 0.130 | PSI Balance: v6 promoted (F1 0.633 vs 0.630) |
| 2025-12 | yes | 0.626 | Balance 0.088 | kept |

PSI catches the shock in its first month and goes quiet once the model has seen enough of the new population. Each challenger scores within the 0.03 tolerance of the champion on the test data, so the gate promotes it; a challenger trained on bad data is rejected (see `tests/test_monitor.py`, where half the labels of a batch are flipped). The model's F1 dips to 0.597 under the shock, within the 0.05 tolerance: on its own, the F1 check would have missed it. The same 12 months without the shock (`--scenario none`) trigger no retraining at all.

With the v1 model, the F1 check raised two false alarms in the six months before the shock: its F1 on 600 customers was mostly noise.

## How to run

**Requirements:** Python 3.12 and a Unix-like system for cron (Linux, macOS or WSL), or only Docker (see [Run with Docker](#run-with-docker)).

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
churnguard diagnose      # prints the diagnostics as JSON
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

### 5. Schedule it with cron

1. In [`cronjob.txt`](cronjob.txt), replace `/path/to/ChurnGuard` with the absolute path of your clone.
2. Run `crontab -e` and paste the line.
3. The loop then runs every 10 minutes and appends its output to `monitor.log`.

### Run with Docker

One image runs every `churnguard` command; without a command, it serves the API. The data and the registry stay on your machine and are mounted into the container:

```bash
docker build -t churnguard .
mkdir -p mlruns && cp data/reference/*.csv data/source/
run="docker run --rm --user $(id -u):$(id -g) -v $PWD/data:/app/data -v $PWD/mlruns:/app/mlruns churnguard"
$run ingest && $run train && $run promote
docker run -d --name churnguard -p 8000:8000 --user $(id -u):$(id -g) \
    -v $PWD/data:/app/data -v $PWD/mlruns:/app/mlruns churnguard
```

`--user` lets the container write to your folders. Use the image for every command on a registry, or none: MLflow stores absolute paths, so a registry written outside the container (in `/home/you/...`) cannot be read inside it (in `/app/...`). Step 6 replaces the file registry with an MLflow server, which removes this limit. [`scripts/docker-smoke-test.sh`](scripts/docker-smoke-test.sh) runs all of this in a temporary folder and is what CI runs.

## API

Interactive documentation, generated from the code, at http://127.0.0.1:8000/docs.

| Method | Endpoint | Returns |
|---|---|---|
| POST | `/predict` with `{"customers": [...]}` (1 to 1,000) | Each customer's churn probability and decision, the threshold and the model version |
| GET | `/model` | The champion: version, threshold, test metrics, training files, MLflow run |
| GET | `/health` | 200 while the process is up |
| GET | `/ready` | 200 with the model version once a champion is loaded; 503 before |
| GET | `/summarystats` | Mean, median and standard deviation of each feature of the ingested data |
| GET | `/diagnostics` | Missing-data %, step timings and outdated packages |

A customer has the ten model features, with the column names of the data files. Each is checked against the data contract's ranges and categories, and a misspelt or extra field is an error: the answer is a 422 naming every bad field. With no champion yet, the model endpoints answer 503 with the commands to run. `/diagnostics` times ingestion and training without registering a model, so it takes a few seconds but changes nothing.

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
│   ├── drift.py             Training-data profile and Population Stability Index
│   ├── monitor.py           Monitoring loop (new data -> drift -> challenger -> gate)
│   ├── simulation.py        Simulated months with a made-up shock, and the replay
│   ├── diagnostics.py       Latency, data integrity and dependency checks
│   ├── reporting.py         Confusion matrix
│   ├── api.py               FastAPI service
│   ├── schemas.py           API requests and answers (pydantic), from the data contract
│   └── api_client.py        Calls every endpoint and saves the responses
├── docs/                    Roadmap, design decisions and step notes
├── cronjob.txt              Cron schedule
├── Dockerfile               The image: every command, serving by default
├── scripts/                 docker-smoke-test.sh: train, promote and serve in containers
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

ChurnGuard is being rebuilt step by step into a production-style ML platform: Prefect orchestration with docker compose and an MLflow server, drift reports and dashboards, fairness checks, SHAP explanations and an LLM assistant. See [docs/ROADMAP.md](docs/ROADMAP.md) for the plan and its progress, and [docs/decisions/](docs/decisions/) for why each choice was made.

## License

[MIT](LICENSE) © Salma Borchani. The project structure follows the starter template of the Udacity Machine Learning DevOps Engineer Nanodegree.
