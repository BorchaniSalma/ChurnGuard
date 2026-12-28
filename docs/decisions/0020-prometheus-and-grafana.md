# 0020. Prometheus metrics from the API, Grafana for the dashboard

**Status:** accepted (step 9)

## Context

Until step 8, knowing how ChurnGuard was doing meant opening reports one by
one. Nothing watched the API (is it up, how fast, how many errors), and
nothing would tell anyone that the share of customers leaving had risen: the
reports of step 8 showed that neither drift measure flags it.

## Decision

- **The API serves `/metrics`** with `prometheus-client`:
  - the service, counted as requests arrive: requests by route template and
    status, response times, customers scored, how many were predicted to
    leave, the distribution of churn probabilities, the champion's version;
  - the latest monitoring report, read from its `summary.json` each time
    Prometheus scrapes: PSI and Evidently score per column, the champion's
    F1 on the new files and on the test data, the share of leavers in the
    new files and in the training data.
- **No Pushgateway.** The loop runs as short Prefect jobs that Prometheus
  could not scrape. They already leave a report behind, so the API exposes it:
  one service fewer, and the numbers on the dashboard are exactly those of
  the report.
- **Routes by template** (`/predict`, `unmatched` for unknown paths), never
  the raw path: a scanner trying a thousand paths would otherwise create a
  thousand time series.
- **Six alert rules**, each with a threshold that is the loop's own or
  measured:

  | Alert | Fires when | Why that threshold |
  |---|---|---|
  | ChurnGuardAPIDown | Prometheus cannot scrape the API for 1 minute | |
  | ChurnGuardServerErrors | over 5% of requests fail with 5xx for 5 minutes | |
  | ChurnGuardSlowPredictions | the 95th percentile of /predict is over 1 s for 10 minutes | 1,000 customers take 0.05 s (median of 20 calls) |
  | ChurnGuardDataDrift | a column's PSI reaches the loop's threshold | the loop retrains at the same value |
  | ChurnGuardChurnRateRise | 5 points more leavers than in the training data | 3 standard deviations of a normal month of 600 customers: 0.2% of 400 simulated normal months reach it, 96% of shocked ones |
  | ChurnGuardModelQualityDrop | F1 on the new files 0.05 below F1 on the test data | the loop's `f1_tolerance` |

- **Rules are tested** with `promtool test rules`, in CI, on the numbers of
  the simulated shock and of a normal month.
- **Grafana with everything provisioned:** the Prometheus data source and the
  dashboard are files in `monitoring/grafana/`, loaded at start. Anonymous
  read-only access on this machine only; usage reporting, update checks and
  the news feed are off.
- **Both images pinned by digest,** like the ChurnGuard base image, and the
  compose smoke test checks that both alerts of the shocked month fire, that
  every query of the dashboard runs, and that Grafana serves the dashboard.

## Alternatives

- **A Pushgateway for the flows:** the usual answer for batch jobs, but a
  service more, and the summary file already holds the numbers.
- **OpenTelemetry metrics:** the standard to come, but more setup for the
  same Prometheus metrics in the end.
- **Grafana alerting instead of Prometheus rules:** alerts edited in the UI
  are harder to review and to test; rule files go through pull requests and
  promtool.
- **A FastAPI instrumentation library** (prometheus-fastapi-instrumentator):
  one dependency more for about fifteen lines of middleware.

## Consequences

- One look at the dashboard shows the champion, the drift of every column,
  the quality, the share of leavers, the API's health and the firing alerts.
- Alerts are not sent anywhere yet (no Alertmanager): see the known limitations.
- The rise of churn is now caught, as an alert: the loop still retrains on
  F1 and PSI only.
