# 0019. Evidently for monitoring reports, PSI for the decision

**Status:** accepted (step 8)

## Context

After each run, the loop's decision was a log line and a few numbers in the
registry. Someone asked "why did the model change in July?" had to read logs.
A monitoring report, kept for every run, answers that: which columns moved,
by how much, how the model did on the new customers, and what the loop did.

## Decision

Whenever the loop finds new data, it writes a folder in
`reports/monitoring/` with:

- Evidently's data drift report: the new files against the files the
  champion was trained on, every model feature and the target;
- Evidently's classification report: the champion on the new files against
  the champion on the test data;
- `summary.json`: Evidently's test of each column, the PSI of each column,
  quality metrics (computed by ChurnGuard, the same as the gate's) and the
  decision. The API serves the latest at `/monitoring`; the Prefect UI shows
  it as a table with each run. Later steps (the dashboard, the incident
  agent) read this file.

**PSI stays the trigger, Evidently is reported.** Measured with Evidently's
default tests (normed Wasserstein distance for numbers, Jensen-Shannon for
categories, threshold 0.1) on months of 600 customers:

| | months with a column flagged |
|---|---|
| 40 normal months, PSI | 0 |
| 40 normal months, Evidently | 6 (Tenure 4, Age 2, EstimatedSalary 1) |
| 40 shocked months, PSI | 40 (Balance) |
| 40 shocked months, Evidently | 40 (Balance) |

Evidently's dataset-level test (drift in half of the columns) never fired,
even on the shock, which moves one column. Retraining on Evidently's tests
would retrain on 15% of normal months.

**pandas 2.3, not 3.** Evidently 0.7.23, its newest release, does not import
with pandas 3: it imports a function pandas removed, and its main branch
(September 2026) still does. With pandas 2.3.3 every ChurnGuard test passes.
Dependabot skips pandas 3 until Evidently supports it.

**No usage data.** Evidently sends usage data (to a plain-HTTP address)
unless `DO_NOT_TRACK` is set. It is set in `churnguard/__init__.py` and in
the image, with the variable of the library it sends through, and a test
checks that it is off.

**Fail loudly, but last.** The reports are written after the loop's
decision, so a report that cannot be written (for example, the champion's
training files are gone) fails the run, visibly in Prefect, without undoing
or blocking the decision.

## Alternatives

- **Reports built from PSI and matplotlib, no new dependency:** lighter,
  and pandas 3 would stay. But Evidently's reports cover every column with
  several tests and the classification metrics, in a format many teams know.
- **NannyML or other drift libraries:** NannyML estimates performance without
  labels, which this project does not need yet (labels arrive with the data).
- **Evidently's UI service (workspace and dashboards):** a server more to run;
  the dashboard is Grafana's job (step 9).
- **Retraining on Evidently's tests:** measured above; more false alarms.

## Consequences

- About 7.6 MB of reports for each run with new data (the HTML pages carry
  their charts' code), kept for ever for now.
- The image grows from 1.53 GB to 2.0 GB (plotly, statsmodels and the web
  framework Evidently imports).
- Neither measure flags the rise of churn in the simulated shock (20.3% to
  27.7% of customers leaving: PSI 0.03, Evidently 0.06). Found by these
  reports; a check on the target is in the roadmap's known limitations.
