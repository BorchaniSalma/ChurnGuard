# 0023. CI applies the promotion gate to every pull request, with PR-AUC

**Status:** accepted (step 12)

## Context

The promotion gate protects production from a worse model trained on new
data. Nothing protected it from a worse model caused by a change of code,
settings or libraries: tests check that the code runs, not that the model
it trains is still as good.

## Decision

- **A `model-quality` job** runs `churnguard quality` on every pull request:
  it trains the model from the pull request's code and `churnguard.toml` on
  the reference data, measures it on the test data, and fails if the
  promotion gate rejects it against `quality-baseline.json`, the measures of
  the model trained from `master`.
- **The same rules as the gate,** through the same `gate()` function: F1 may
  not drop by more than 0.03, no recall gap by gender or country may widen
  by more than 0.06.
- **PR-AUC is judged too,** with a tolerance of 0.02: two standard
  deviations of the difference between models trained on resampled
  training data (16 resamples: sd 0.0103, largest difference 0.0225).
  Changing the seed does not move PR-AUC at all, so resampling is the noise
  a change in data handling could cause. F1 alone is not enough here: the
  threshold is tuned for F1, so a weaker model keeps much of its F1 by
  moving the threshold. Trained for 2 rounds on part of the data, a model
  lost 0.009 of F1 and 0.055 of PR-AUC.
- **The baseline is a file in the repository,** written by
  `churnguard quality --update`. A pull request that improves the model on
  purpose updates it, and its new measures are reviewed in the diff.
- **The job summary** shows every measure, baseline and change side by side.

## What it catches

Each change tried on its own, against the baseline (F1 0.649, PR-AUC 0.706):

| Change | F1 | PR-AUC | Result |
|---|---|---|---|
| Age dropped from the features by mistake | −0.109 | −0.130 | fails (and both recall gaps widen) |
| Under-trained: 10 boosting rounds instead of 117 | −0.049 | −0.076 | fails |
| Under-trained: 60 rounds | −0.022 | −0.016 | passes, within both tolerances |
| Threshold tuned for balanced accuracy instead of F1 | −0.027 | 0 | passes, within the F1 tolerance |
| Another seed (1, 7, 42) | −0.015 to +0.000 | 0 | passes |

The two changes that pass lose less than models that differ only by chance;
a stricter gate would fail pull requests that changed nothing.

## Alternatives

- **No tolerance** (training is deterministic, so any change shows): every
  library update and harmless refactor would need a new baseline, and the
  gate would be updated rather than read.
- **Compare with master by training both in CI:** twice the time, and no
  reviewed record of the numbers.
- **Cross-validated scores instead of the test data:** slower; the gate and
  the registry already use the test data.

## Consequences

- About 10 seconds of training per pull request, Dependabot's included: a
  library update that degrades the model fails like a code change.
- A pull request that moves the measures within the tolerances and keeps
  the old baseline leaves it behind; small losses could add up (in the
  roadmap's known limitations).
