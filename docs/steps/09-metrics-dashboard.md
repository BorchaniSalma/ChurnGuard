# Step 9: Metrics, alerts and a dashboard

**Branch:** `feat/metrics-dashboard`

## What changed

| Commit | What | Main files |
|---|---|---|
| `feat(metrics)` | `/metrics` on the API: the service's metrics and the latest monitoring report's; the share of leavers added to the report | `metrics.py`, `api.py`, `reports.py`, `pyproject.toml` |
| `feat(monitoring)` | Prometheus with six alert rules and their tests, Grafana with a provisioned dashboard, both in docker compose; CI tests the rules; the compose smoke test checks alerts, queries and dashboard | `monitoring/`, `compose.yaml`, `.github/workflows/ci.yml`, `scripts/compose-smoke-test.sh` |
| `test` | The metrics: requests by route template, predictions, the report's numbers | `tests/test_metrics.py` |
| `docs` | README (architecture, dashboard screenshot), roadmap, decision 0020, this note | `docs/`, `README.md` |

## Why

The platform had reports but nothing that watched it. A dashboard answers
"is everything all right?" at a glance, and alerts answer it without anyone
looking. Step 8's reports also found a gap: a seven-point rise of churn that
no drift measure flags. It now has its own alert.

## The choices

- **The API exposes the latest report** instead of a Pushgateway for the
  flows: the numbers on the dashboard are the report's, with one service fewer.
- **Every alert threshold is the loop's or measured.** The churn alert's 5
  points: 0.2% of 400 simulated normal months reach it, 96% of shocked ones.
  The slow-predictions alert's 1 second: 1,000 customers take 0.05 s.
- **Alert rules are code:** in a file, reviewed in pull requests, tested by
  promtool in CI, rather than edited in Grafana's UI.
- **Routes by template,** so unknown paths cannot multiply time series.
- **Colors with a meaning:** blue for values, the warning yellow only above
  a threshold, red only for the 5% error line; no green or red for a series.

## Results

- After a simulated shock month in docker compose, Prometheus fires
  ChurnGuardDataDrift (Balance) and ChurnGuardChurnRateRise, and the
  dashboard shows them with the numbers behind them (screenshot in the README).
- Checked visually: all 14 panels render with live data.

## How it was checked

- Tests: 91 to 95; promtool: 5 test cases over the 6 rules.
- The compose smoke test, now with Prometheus and Grafana: both alerts fire,
  the 14 dashboard queries run, Grafana serves the dashboard.
- Grafana's logs: no calls to grafana.com.

## How to talk about it

"I added Prometheus metrics to the API, both the service's own (requests,
latency, predictions) and the latest monitoring report's, so the batch jobs
need no Pushgateway. Six alert rules use the thresholds the loop already
uses, or ones I measured: the churn-rate alert fires at five points above
the training data, which 0.2% of normal simulated months reach and 96% of
shocked ones. The rules are tested with promtool in CI, and Grafana loads
its dashboard from files, so the whole thing is reviewed like code. It also
closes the gap the drift reports found: a rise in churn that no drift
measure saw now raises an alert."
