# Step 8: Monitoring reports with Evidently

**Branch:** `feat/drift-reports`

## What changed

| Commit | What | Main files |
|---|---|---|
| `build` | Evidently 0.7.23, pandas 3.1.2 to 2.3.3 (Evidently does not import with pandas 3), Dependabot told to skip pandas 3, Evidently's telemetry off | `pyproject.toml`, `uv.lock`, `__init__.py`, `Dockerfile`, `.github/dependabot.yml` |
| `feat(reports)` | For every run with new data: Evidently's data drift and classification reports and a JSON summary; a loop step and a Prefect task write them; the Prefect UI shows the summary; the API serves it at `/monitoring`; the compose smoke test checks it | `reports.py`, `monitor.py`, `flows.py`, `api.py`, `scripts/compose-smoke-test.sh` |
| `test` | The reports and their summary, the API endpoint, the Prefect artifact, a missing training file, Evidently's telemetry | `tests/` |
| `test` (fix) | Prefect's temporary test server gets 120 seconds to start instead of 30 | `tests/test_flows.py` |
| `docs` | README, roadmap, decision 0019, this note | `docs/`, `README.md` |

## Why

The loop's decisions were log lines. A report for every run answers "why did
the model change in July?" for a person (two HTML pages) and for a program
(the summary, which the dashboard and the incident agent of the later steps
will read).

## The choices

- **Evidently reports, PSI decides.** On 40 normal months, Evidently's
  default tests flagged a column in 6, PSI in none; both caught all 40
  shocked months. Retraining on Evidently would retrain on 15% of normal
  months.
- **pandas 2.3.** Evidently's newest release does not import with pandas 3.
  You chose to downgrade rather than build reports without Evidently; every
  test passes on 2.3, and the roadmap tracks the move back.
- **Reference data:** drift against the files the champion was trained on
  (what it learned), quality against the test data (what it was judged on).
- **Written last:** the reports come after the decision, so a report that
  fails cannot block or undo it, and fails the run where Prefect shows it.

## Results

- The 12-month replay writes 12 reports, about 7.6 MB each; the whole
  replay, five retrainings included, takes 31 seconds.
- Evidently sees the shock in Balance from July, as PSI does, and raises
  two false alarms (Age in February, EstimatedSalary in July).
- **A finding:** neither measure flags the rise of churn under the shock,
  from 20.3% to 27.7% of customers leaving (PSI 0.03, Evidently 0.06, both
  below 0.1). Added to the known limitations: the target needs its own check.

## A CI failure fixed on the way

Master's CI failed after step 7 was merged, as did two Dependabot pull
requests: the six Prefect flow tests timed out waiting for Prefect's
temporary test server (30 seconds), on GitHub's small runners while the other
test processes trained models. Nothing in step 7 caused it, and those tests
had not changed since step 6. They now wait up to 120 seconds; the suite
passes with twice as many test processes as cores.

## How it was checked

- Tests: 85 to 91.
- Both Docker smoke tests; in the compose one, after the shock month, the API
  serves a report in which Evidently flags Balance.
- The 12-month replay, with every month's report read back.

## How to talk about it

"I added Evidently reports for every monitoring run: data drift against the
champion's training data and model quality against the test set, plus a JSON
summary that the API serves and the Prefect UI shows. Before wiring it in, I
measured Evidently's default tests against my PSI check on simulated months:
Evidently raised false alarms in 15% of normal months, PSI in none, and both
caught every shock, so PSI stays the trigger and Evidently is for people to
read. Evidently did not support pandas 3, so I pinned pandas 2.3 and recorded
when to move back. The reports also showed something neither check flags: a
seven-point rise in churn, which is now a known limitation with a fix
planned."
