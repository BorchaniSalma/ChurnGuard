# ChurnGuard: ML model monitoring and re-deployment

**An automated monitoring loop for a deployed ML model.** It ingests new data, checks whether the production model has drifted, and if so retrains, re-scores and re-deploys it. Diagnostics (latency, data integrity, dependency staleness) and predictions are served through an API, and a cron job runs the loop.

[![CI](https://github.com/BorchaniSalma/Risk-Assessment-System/actions/workflows/ci.yml/badge.svg)](https://github.com/BorchaniSalma/Risk-Assessment-System/actions/workflows/ci.yml)
[![Secret scan](https://github.com/BorchaniSalma/Risk-Assessment-System/actions/workflows/gitleaks.yml/badge.svg)](https://github.com/BorchaniSalma/Risk-Assessment-System/actions/workflows/gitleaks.yml)
[![codecov](https://codecov.io/gh/BorchaniSalma/Risk-Assessment-System/branch/master/graph/badge.svg)](https://codecov.io/gh/BorchaniSalma/Risk-Assessment-System)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)

The model predicts customer churn (`Exited`) from bank-customer data with a logistic regression. The project is about the **lifecycle around the model**, not the model itself.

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
    cron([cron, every 10 min]) --> check{New CSV files<br/>in sourcedata/?}
    check -- no --> stop1([stop])
    check -- yes --> ingest[Ingest<br/>merge, deduplicate, encode]
    ingest --> drift{Deployed model<br/>scores lower on<br/>the new data?}
    drift -- no --> stop2([keep deployed model])
    drift -- yes --> train[Retrain]
    train --> score[Score<br/>F1 on test data]
    score --> deploy[Re-deploy<br/>model, score, ingested files]
    deploy --> report[Report<br/>confusion matrix]
```

Each step is a module of the `churnguard` package and a sub-command of the `churnguard` command:

| Step | Command | Module | Output |
|---|---|---|---|
| Ingest | `churnguard ingest` | `ingestion.py` | `ingesteddata/finaldata.csv`, `ingesteddata/ingestedfiles.txt` |
| Train | `churnguard train` | `training.py` | `practicemodels/bettertrainedmodel.pkl` |
| Score | `churnguard score` | `scoring.py` | `practicemodels/latestscore.txt` (F1 on `testdata/`) |
| Deploy | `churnguard deploy` | `deployment.py` | copies the model, score and ingested-file list to `production_deployment/` |
| Report | `churnguard report` | `reporting.py` | `practicemodels/confusionmatrix.png` (deployed model on test data) |
| Diagnose | `churnguard diagnose` | `diagnostics.py` | summary statistics, missing-data %, step timings, outdated packages |
| Orchestrate | `churnguard monitor` | `monitor.py` | runs the loop above once |

The folders are set in [`churnguard.toml`](churnguard.toml), and any of them can be overridden with an environment variable such as `CHURNGUARD_MODEL_DIR` (see [`config.py`](src/churnguard/config.py)).

## Features

- **New-data detection:** compares the files in `sourcedata/` with the list of files the deployed model was trained on.
- **Drift detection:** scores the deployed model on the newly ingested data. If its F1 score is lower than the deployed score, it retrains and re-deploys.
- **Safe re-deployment:** the newly trained model is scored before it is deployed, and deployment checks every file before copying any, so production never ends up with a model and a score that don't match.
- **Consistent preprocessing:** a single module ([`preprocessing.py`](src/churnguard/preprocessing.py)) handles cleaning, category encoding and feature selection. Training, scoring, diagnostics and the API all use it, so they always see the same features.
- **Diagnostics:**
  - how long the ingestion and training steps take (measured in a temporary folder, so it never replaces the model);
  - summary statistics and the share of missing values per column;
  - outdated dependencies.
- **Command line:** one `churnguard` command for every step, built with Typer.
- **Typed settings:** validated with pydantic-settings; a typo in the settings file is an error, not a silent default.
- **Flask API** for predictions, the deployed score, summary statistics and diagnostics.
- **Scheduling** with cron ([`cronjob.txt`](cronjob.txt)).
- **Tests and CI:** a pytest suite with coverage (uploaded to Codecov) and a GitHub Actions workflow running ruff and pytest. gitleaks scans every push for secrets, and Dependabot keeps `uv.lock` and the actions up to date.
- **Developer setup:** dependencies locked with uv, pre-commit hooks (ruff, uv-lock, gitleaks) and a dev container.

## Tech stack

| Area | Tools |
|---|---|
| Data and model | pandas, scikit-learn (logistic regression) |
| Package and settings | src-layout package (hatchling), Typer, pydantic-settings |
| API | Flask, gunicorn |
| Reporting | matplotlib, seaborn |
| Scheduling | cron |
| Quality | uv, ruff, pre-commit, pytest + coverage, Codecov, gitleaks, Dependabot, GitHub Actions |

## Results

Baseline (v1, the original logistic regression), trained on the 8,000 customers of `practicedata/` and scored on the 2,000 held-out customers of `testdata/`:

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.801 | 0.450 | 0.069 | 0.119 |

This baseline is weak, and the numbers show why accuracy alone misleads: 19.6% of the test customers left, so predicting "nobody leaves" already scores 0.804 accuracy. The model finds only 27 of the 393 customers who left. Improving it is step 3 of the [roadmap](docs/ROADMAP.md).

## How to run

**Requirements:** Python 3.12 and a Unix-like system for cron (Linux, macOS or WSL).

### 1. Install

```bash
git clone https://github.com/BorchaniSalma/Risk-Assessment-System.git
cd Risk-Assessment-System
uv sync                          # creates .venv from uv.lock (installs Python 3.12 if needed)
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pre-commit install               # ruff, uv-lock and gitleaks before each commit
pytest -q --cov
churnguard --help                # lists every command
```

Without activating the environment, prefix commands with `uv run` (for example `uv run churnguard --help`).

No uv? `pip install -r requirements.txt -e . pytest` also works: `requirements.txt` is exported from `uv.lock`. You can also open the folder in VS Code and choose **Reopen in Container**.

### 2. Train and deploy a first model

Ingestion reads new data from `sourcedata/`. Start with the practice data:

```bash
cp practicedata/*.csv sourcedata/
churnguard ingest        # -> ingesteddata/finaldata.csv
churnguard train         # -> practicemodels/bettertrainedmodel.pkl
churnguard score         # -> practicemodels/latestscore.txt
churnguard deploy        # -> production_deployment/
churnguard report        # -> practicemodels/confusionmatrix.png
churnguard diagnose      # prints the diagnostics as JSON
```

### 3. Start the API

```bash
churnguard serve         # http://localhost:5000
churnguard api-report    # in a second terminal; writes practicemodels/apireturns.txt
```

In production, run it with gunicorn instead: `gunicorn "churnguard.api:create_app()"`.

### 4. Run the monitoring loop

Drop a new CSV file with the same columns into `sourcedata/`, then run:

```bash
churnguard monitor
```

It stops if there is no new data, or if the deployed model does not score worse on it. Otherwise it retrains, re-deploys and reports.

### 5. Schedule it with cron

1. In [`cronjob.txt`](cronjob.txt), replace `/path/to/Risk-Assessment-System` with the absolute path of your clone.
2. Run `crontab -e` and paste the line.
3. The loop then runs every 10 minutes and appends its output to `monitor.log`.

## API

| Method | Endpoint | Returns |
|---|---|---|
| POST | `/prediction` with `{"file_name": "testdata/testdata.csv"}` | Predictions of the deployed model for that file |
| GET | `/scoring` | F1 score of the deployed model |
| GET | `/summarystats` | Mean, median and standard deviation of each numeric column |
| GET | `/diagnostics` | Missing-data %, step timings and outdated packages |

`/diagnostics` times ingestion and training by running them in a temporary folder, so it takes a few seconds but changes nothing.

```bash
curl -X POST -H "Content-Type: application/json" \
     -d '{"file_name": "testdata/testdata.csv"}' localhost:5000/prediction
curl localhost:5000/scoring
```

## Project structure

```
.
├── churnguard.toml          Folder settings
├── pyproject.toml, uv.lock  Package, dependencies (uv), pytest, coverage and ruff settings
├── src/churnguard/
│   ├── cli.py               The churnguard command
│   ├── config.py            Typed settings (churnguard.toml, CHURNGUARD_* variables)
│   ├── artifacts.py         Names of the files the steps share, and how to read and write them
│   ├── preprocessing.py     Shared cleaning, encoding and feature selection
│   ├── ingestion.py         Merge new CSV files, find files not seen yet
│   ├── training.py          Train the logistic regression
│   ├── scoring.py           F1 score of a model on a dataset
│   ├── deployment.py        Copy model, score and file list to production
│   ├── monitor.py           Monitoring loop (new data -> drift -> re-deploy)
│   ├── diagnostics.py       Latency, data integrity and dependency checks
│   ├── reporting.py         Confusion matrix
│   ├── api.py               Flask API
│   └── api_client.py        Calls every endpoint and saves the responses
├── docs/                    Roadmap, design decisions and step notes
├── cronjob.txt              Cron schedule
├── sourcedata/              New data arrives here
├── practicedata/            Training data (train1.csv, train2.csv)
├── testdata/                Test data for scoring
├── ingesteddata/            Merged, cleaned data
├── practicemodels/          Latest trained model, score and report
├── production_deployment/   Deployed model, score and ingested-file list
└── tests/                   pytest suite
```

## Roadmap

ChurnGuard is being rebuilt step by step into a production-style ML platform: a stronger model, data validation, an MLflow model registry with a promotion gate, FastAPI and Docker, Prefect orchestration, drift monitoring with Evidently, fairness checks, SHAP explanations and an LLM assistant. See [docs/ROADMAP.md](docs/ROADMAP.md) for the plan and its progress, and [docs/decisions/](docs/decisions/) for why each choice was made.

## License

[MIT](LICENSE) © Salma Borchani. The project structure follows the starter template of the Udacity Machine Learning DevOps Engineer Nanodegree.
