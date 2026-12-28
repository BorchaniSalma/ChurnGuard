# Step 1: Foundation

**Branch:** `refactor/churnguard-foundation` (merged)

## What changed

1. **Bug fix** (`fix(pipeline)` commit, on the original scripts so the diff is small):
   after retraining, the loop scored the *old* model and recorded its score, and
   deployment, unable to find the new score, logged an error and deployed the new
   model anyway. Replaying a drifted batch showed it: the recorded score was 0.119,
   the deployed model's real score 0.083.
2. **Package** (`refactor` commit): the scripts became modules of `src/churnguard/`:

   | Before | After |
   |---|---|
   | `config.json` | `churnguard.toml` + `config.py` (typed settings) |
   | `preprocessing.py` | `churnguard/preprocessing.py` (unchanged logic) |
   | `ingestion.py` | `churnguard/ingestion.py` (also `find_new_files`, from `fullprocess.py`) |
   | `training.py` | `churnguard/training.py` |
   | `scoring.py` | `churnguard/scoring.py` (also the shared metrics) |
   | `deployment.py` | `churnguard/deployment.py` (all-or-nothing) |
   | `fullprocess.py` | `churnguard/monitor.py` (`run_once` returns what it did) |
   | `diagnostics.py` | `churnguard/diagnostics.py` (no side effects) |
   | `reporting.py` | `churnguard/reporting.py` |
   | `app.py`, `wsgi.py` | `churnguard/api.py` (`create_app()` factory) |
   | `apicalls.py` | `churnguard/api_client.py` (`churnguard api-report`) |
   | file names repeated in 5 scripts | `churnguard/artifacts.py` |
   | `python <script>.py` | `churnguard <command>` (`cli.py`) |

3. **Docs**: README (commands, real baseline results), this roadmap, decision records.

## Why

See decisions [0001](../decisions/0001-installable-package.md) to
[0004](../decisions/0004-fail-loudly.md). In short: later steps (MLflow, FastAPI,
Prefect) import the pipeline as a library, which needs a package; settings must be
overridable by environment variables for Docker; and a scheduled job must fail
visibly rather than leave production half-updated.

## How it was checked

- Tests went from 11 to 23 (coverage of the package 94%), including:
  - a regression test for the bug: it fails if the fix is reverted (checked);
  - an end-to-end drift scenario (a batch where half the labels flip);
  - diagnostics do not replace the model;
  - a typo in `churnguard.toml` is an error; environment variables win over the file.
- End to end on a copy of the repository: `churnguard monitor` detected drift,
  retrained and re-deployed with the matching score; a second run found no new data;
  `churnguard serve` + `churnguard api-report` returned 2,000 predictions.

## What to look at when reviewing

- `src/churnguard/monitor.py`: the loop and the fix.
- `src/churnguard/config.py`: where settings come from.
- `tests/test_monitor.py`: the drift scenario and the regression test.

## How to talk about it

"I found that the retraining loop deployed new models with the previous model's
score, because a default argument pointed at the production folder. I wrote a
regression test that reproduces it, fixed it, and made deployment all-or-nothing.
Then I turned the scripts into a package with typed settings and a CLI, so that
the next steps can build on it."
