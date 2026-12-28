# Step 3: A better model

**Branch:** `feat/better-model` (built on step 2)

## What changed

| Commit | What | Main files |
|---|---|---|
| `feat(model)` | Gradient boosting with a decision threshold chosen for F1; a `[model]` table in the settings; ROC-AUC, PR-AUC and Brier score reported; Optuna in an `experiments` group | `training.py`, `config.py`, `scoring.py` |
| `feat(experiments)` | `churnguard compare` (cross-validated comparison of the candidates) and `churnguard tune` (Optuna search) | `experiments.py`, `cli.py` |
| `feat(model)` | The tuned values committed in `churnguard.toml`, and the production model retrained | `churnguard.toml`, `models/production/` |
| `docs` | README results, roadmap, decisions 0008 to 0010, this note | `docs/` |

## Why

- **Measure first, then choose.** Every choice comes from cross-validation on
  the training data; the test data was used once, at the end.
- **Gradient boosting** ([0008](../decisions/0008-gradient-boosting.md)): ROC-AUC
  0.856 against 0.663; LightGBM scored the same, so no extra dependency.
- **Threshold for F1** ([0009](../decisions/0009-threshold-for-f1.md)): with one
  customer in five leaving, 0.5 is the wrong cut-off.
- **Tuning on demand** ([0010](../decisions/0010-tuning-is-an-experiment.md)):
  +0.014 PR-AUC, reviewed once instead of changing silently at every retraining.

## Results

On the 2,000 test customers: F1 from 0.119 to 0.652, recall from 0.069 to
0.685 (269 of 393 leavers found, against 27), accuracy 0.857, ROC-AUC 0.873.
In the replay, the two F1 false alarms before the shock are gone, and twelve
months without a shock trigger no retraining.

## How it was checked

- Tests: 43 to 48. New: model settings from the TOML table and nested
  environment variables, an unknown model kind is rejected, the comparison
  covers every candidate and metric, tuned values pass validation and format as
  valid TOML.
- Tests train a small model (30 iterations, 2 folds), so the suite takes about
  16 seconds instead of 48.
- `requirements.txt` holds only what the application needs: no Optuna, no test tools.

## What to look at when reviewing

- `src/churnguard/training.py`: the model, about 60 lines.
- `src/churnguard/experiments.py`: how the comparison and the search work.
- Run `uv run churnguard compare`.

## How to talk about it

"The original model found 7% of the customers who left; its 80% accuracy was
below predicting that nobody leaves. I compared five models with
cross-validation, chose scikit-learn's gradient boosting because LightGBM gave
the same result with an extra dependency, tuned it with Optuna, and chose the
decision threshold by cross-validation. On held-out data it now finds 68% of
leavers. Tuning is a reviewed experiment, so retraining in production stays
fast and predictable."
