# Step 12: A pull request cannot make the model worse

**Branch:** `feat/ci-model-gate`

## What changed

| Commit | What | Main files |
|---|---|---|
| `feat(quality)` | `churnguard quality`: trains from the current code and settings, applies the promotion gate (F1, PR-AUC, recall gaps) against `quality-baseline.json`, writes a summary table; `--update` records a new baseline. A `model-quality` CI job runs it on every pull request | `quality.py`, `promotion.py`, `cli.py`, `config.py`, `churnguard.toml`, `.github/workflows/ci.yml`, `quality-baseline.json` |
| `test` | The rules, the summary, and the command end to end, including an under-trained model that fails | `tests/test_quality.py` |
| `docs` | README, roadmap, decision 0023, this note | `docs/`, `README.md` |

## Why

Tests checked that the code runs; nothing checked that the model it trains
is still as good. A dropped feature or a wrong setting would pass CI and
only show once a model was trained, and the promotion gate refused it.

## The choices

- **The promotion gate itself** (`gate()`), with the change's model as the
  challenger and the committed baseline as the champion: one set of rules
  for models from new data and models from new code.
- **PR-AUC judged as well,** because the tuned threshold hides
  under-training from F1. Tolerance 0.02, measured on 16 models trained on
  resampled data.
- **A baseline file,** so that a pull request that improves the model shows
  the new numbers in its diff.

## Results

- Age dropped by mistake: fails (F1 −0.109). Under-trained (10 rounds):
  fails (F1 −0.049). Another seed: passes (F1 within 0.015).
- Two small losses pass, within the noise between equally good models:
  60 rounds instead of 117 (F1 −0.022, PR-AUC −0.016), a threshold tuned
  for balanced accuracy (F1 −0.027).
- About 10 seconds per pull request.

## How it was checked

- Tests: 106 to 109.
- The changes above, made one at a time and measured with `churnguard
  quality`; the noise experiments from scripts outside the repository.

## How to talk about it

"I added a model-quality gate to CI. Every pull request trains the model
from its own code and settings and runs the same promotion gate the
production loop uses, against a baseline file committed on master: F1,
PR-AUC and the fairness gaps. I tested it with realistic mistakes. Dropping
a feature or under-training fails; changing the seed passes. Testing it is
also how I found that F1 alone wasn't enough: because the decision threshold
is tuned, an under-trained model kept almost all its F1 while its PR-AUC
fell by 0.055, so the CI gate judges PR-AUC too, with a tolerance measured
from resampled models."
