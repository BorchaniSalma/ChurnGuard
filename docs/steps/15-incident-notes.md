# Step 15: Incident notes

**Branch:** `feat/incident-notes`

## What changed

| Commit | What | Main files |
|---|---|---|
| `feat(incidents)` | Incident notes: facts and severity from the report, a note by Claude, the check of every number, one correction round, the rules fallback; written by the loop, served by `GET /monitoring/incident` and `churnguard incident`, shown in the Prefect UI and on the demo page | `incidents.py`, `monitor.py`, `reports.py`, `api.py`, `cli.py`, `metrics.py`, `static/demo.html` |
| `test` | The severity, the checker (what it accepts and refuses), Claude's path, the correction round, both fallbacks, the rewrite once a key is set, the loop and the API | `tests/test_incidents.py`, `tests/test_monitor.py`, `tests/conftest.py` |
| `docs` | README, roadmap, decision 0027, this note | `docs/`, `README.md` |

## Why

After a retraining, the facts are spread over a JSON summary, two HTML
reports and a long gate reason. A short note helps; a note with a wrong
number is worse than none.

## The choices

- **A workflow, not an agent:** the code gathers the facts, Claude writes.
- **The severity comes from the code,** like the analyst's risk level.
- **Every number is checked against the report,** mechanically: one
  correction round naming the bad numbers, then rules.
- **Written once per event,** with the report; rewritten by Claude once if it
  was written by rules for want of a key.

## Results

On the demo's shock month (rules, no key here): severity info, "PSI Balance:
the loop retrained and the challenger was promoted"; its numbers pass the
checker. The checker on that report:

| Text | Verdict |
|---|---|
| "churn 28%, up 7.1 points; F1 changed by 0.006 to 0.66" | accepted (roundings and computed changes) |
| "F1 fell by 0.019 to 0.630" | refused: F1 rose on that month (0.649 to 0.655) |
| "v9 was promoted on 2027-01-01" | refused: version and date not in the report |
| "3x the threshold", "1.6x the threshold" | refused: no such ratio in the report |

## How it was checked

- Tests: 124 to 133, with a fake Claude: the request (schema, effort, the
  numbers rule, the facts), a note accepted first time, one sent back with
  its numbers named in an append-only conversation, two failures and an API
  error falling back to rules; the rewrite once a key is set; the loop
  writing a note when it retrains; the API.
- The demo page with the note, in Chromium.
- Not checked: Claude's own notes, as there is no API key here.

## How to talk about it

"When the monitoring loop retrains, Claude writes an incident note from the
report, and I don't trust its numbers: code extracts every number in the note
and checks it against the report, allowing roundings. If the model invents a
difference or a date, it gets one retry with the bad numbers named, then the
note falls back to a template. It's a workflow rather than an agent, because
the facts are known up front, and the severity comes from code, not from the
model."
