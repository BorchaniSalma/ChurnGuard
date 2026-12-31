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
| 5 | **Serving:** FastAPI with JSON requests validated against the data contract, health and readiness checks, a non-root Docker image built from the lock file and checked in CI | Done ([note](steps/05-fastapi-docker.md)) |
| 6 | **Orchestration:** the loop and the diagnostics as Prefect flows instead of cron, an MLflow server shared by every container, and `docker compose up` for the whole platform, checked end to end in CI | Done ([note](steps/06-orchestration.md)) |

## Phase 2: monitoring and responsible ML

| # | Step | Status |
|---|---|---|
| 7 | **Judge on new customers:** when the loop retrains, part of the new customers is held out, and the gate compares challenger and champion on them as well as on the test data; recency weighting measured and not adopted | Done ([note](steps/07-judge-on-new-customers.md)) |
| 8 | **Drift and quality reports:** for every run with new data, Evidently's data drift and classification reports and a JSON summary with the PSI and the decision, shown in the Prefect UI and served by the API; PSI stays the trigger | Done ([note](steps/08-drift-reports.md)) |
| 9 | **Metrics and dashboard:** Prometheus metrics from the API and from the latest monitoring report, six alert rules tested with promtool (including a rise of churn), a Grafana dashboard, all in docker compose | Done ([note](steps/09-metrics-dashboard.md)) |
| 10 | **Fairness in the gate:** recall by gender and by country (fairlearn); a challenger whose recall gap between groups is more than 0.06 wider than the champion's is rejected, a tolerance measured on 132 pairs of models | Done ([note](steps/10-fairness-gate.md)) |
| 11 | **Explanations:** `POST /explain` gives each customer's main reasons (SHAP values, checked to add up to the model's score); each version records its feature importance; categories now split as numbers, the only way SHAP explains them exactly | Done ([note](steps/11-shap-explanations.md)) |
| 12 | **CI gate:** CI trains the model from each pull request and applies the promotion gate against a committed baseline (F1, PR-AUC, recall gaps); a pull request that makes the model worse fails | Done ([note](steps/12-ci-quality-gate.md)) |

Step 7 comes first because the gate is what every later step relies on: the fairness checks join it, and the CI gate reuses it.

## Phase 3: the AI-engineer layer and showcase

| Step | What | Status |
|---|---|---|
| 13 | **LLM risk analyst:** `POST /analyze` writes a short analysis of one customer with Claude Haiku 5.5, from facts the platform gathers (prediction, SHAP reasons, latest monitoring report), in a fixed structure; by rules when there is no API key, and it says so; cached and capped per day | Done ([note](steps/13-llm-risk-analyst.md)) |
| 14 | **Live demo:** a demo page served by the API (score a customer, its reasons and analysis, a replayed simulated year, the latest drift report), deployed on Render's free tier on every merge once CI passes; CI builds and tries the same image on every pull request | Done ([note](steps/14-live-demo.md)) |
| 15 | **Incident notes:** when the loop retrains, Claude writes an incident note from the report (severity set by the code); every number in it is checked against the report, a note with invented numbers is sent back once, then written by rules | Done ([note](steps/15-incident-notes.md)) |
| 16 | **Showcase:** an architecture diagram, a [case study](CASE_STUDY.md) and a [script for a 2-minute video](VIDEO_SCRIPT.md); the README's results re-measured with the current model | In review ([note](steps/16-showcase.md)) |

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
| ~~Retraining uses all the data ever received, with the same weight; after a lasting change, recent months should count more.~~ | Measured in step 7 and not adopted: weighting recent months (half-life of 1 or 3 months, or the last 6 months only) did no better on the shocked customers, within noise, and worse on the others |
| ~~After a shock, new models are still scored on the pre-shock test data, so their F1 says little about the new population. The promotion gate compares models on this same data, so it cannot yet tell whether a challenger is better on the new population.~~ | Done in step 7: the gate also compares them on new customers held out from training |
| The gate compares a challenger with the current champion, so small losses on the test data could add up over successive promotions. In the replays they have not (the first champion's test F1 is 0.626; after a year, 0.613 to 0.633), but nothing prevents it. | A floor relative to the first champion |
| The test data is never refreshed: after a lasting change, it describes customers who are no longer there. | With the month of each customer kept at ingestion |
| ~~A rise of churn is not flagged as drift: in the shocked month, the share of customers who left goes from 20.3% to 27.7%, which gives a PSI of 0.03 (and 0.06 for Evidently), far below the 0.1 set for the features.~~ | Done in step 9: an alert at 5 points above the training data. It alerts; the loop does not retrain on it |
| The fairness check compares each challenger with the champion only, so small widenings can add up: in one simulated year, the gap by country went from 0.165 to 0.269 over five promotions (none above 0.048 at once), partly because the shock changes who leaves. | A second check against the first model's gap, or an alert on the champion's gap |
| The CI quality gate compares with the baseline committed on master. A change that moves the measures within the tolerances and does not update the baseline leaves it behind, so small losses could add up over several pull requests. | Fail when the baseline is stale, or update it automatically on master |
| The incident checker verifies numbers only: a note can still state a wrong cause or a wrong direction ("rose" for a fall) with the right numbers. | Checks of direction words against the signs of the changes; an eval set of reports |
| The risk analyst's answers from Claude have not been evaluated yet: the tests check what is sent and every fallback, not the quality of the writing. | An eval set of customers with the facts each analysis must state and must not state (gender- or country-based actions, invented numbers) |
| Alerts are shown (Prometheus, Grafana) but not sent anywhere. | Alertmanager, with a receiver (email, Slack), when someone is on call |
| Grafana's admin password is its default until the first sign-in, when Grafana asks for a new one. Ports are published on this machine only. | A password from a secret when deployed |
| pandas is held at 2.3: Evidently 0.7.23, its newest release, does not import with pandas 3 (it uses a function pandas removed). Dependabot skips pandas 3. | Back to pandas 3 when Evidently supports it |
| Monitoring reports are kept for ever, about 7.6 MB for each run with new data (the HTML pages hold their charts' code). | A retention setting when it matters |
| ~~The registry is a local SQLite file, used by one machine. Several services sharing it need an MLflow server. Because MLflow records absolute paths, a registry written on the host cannot be read in a container.~~ | Done in step 6: an MLflow server stores the files, and every container and the host can use it |
| The Docker image is about 2 GB, most of it MLflow's dependencies (pyarrow alone is 170 MB), Prefect since step 6 and Evidently since step 8 (plotly alone is 95 MB). Grafana's official image adds 2 GB more to the platform. One image runs the servers too, which need the full packages, so `mlflow-skinny` would not help yet. | Separate server and client images, when image size matters (pulls in a cluster) |
| ~~`/diagnostics` times a training run inside the request: a few seconds of CPU on a GET.~~ | Done in step 6: a scheduled flow writes the report, the API serves it |
| With Python 3.12, Prefect 3.9.9's server cannot compute the dates of a cron schedule (it mixes pendulum and zoneinfo time zones), so the flows use interval schedules. | Cron again after a Prefect fix or with Python 3.13 |
| Both servers keep their state in SQLite files on Docker volumes: right for one machine, not for several replicas. | PostgreSQL and object storage (S3) when deployed |
| The API has no authentication or rate limit. | Behind a gateway when deployed |
| A rejected challenger's files are recorded as checked, so the next drift will retrain on them along with newer data. | Kept on purpose: the data is not thrown away, only that model |
