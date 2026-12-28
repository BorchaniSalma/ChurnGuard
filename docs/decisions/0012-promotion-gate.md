# 0012. A promotion gate: the challenger must not be worse than the champion

**Status:** accepted (step 4)

## Context

In step 1, the loop deployed every retrained model. Replaying a batch of
drifted data deployed a model with F1 0.083 in place of one with 0.119 (see the
roadmap's known limitations). A retrained model can be worse: its new data may
be mislabelled, too small, or from a population the test data does not cover.

## Decision

Before a challenger becomes champion, both are scored on the same test data.
The challenger is promoted unless its F1 is more than `promotion_tolerance`
(0.03) below the champion's. With no champion yet, the first model is promoted.

The decision and its numbers ("rejected: challenger F1 0.580, champion F1
0.620, tolerance 0.03") are recorded as a tag on the version, so `churnguard
models` and the MLflow UI show why each version is, or is not, in production.

`churnguard promote --force` promotes anyway (to roll back, or after a human has
looked) and records "forced" in the tag.

When the gate rejects a challenger, the new files are recorded as checked: the
loop does not retrain on the same data every ten minutes. The data is kept, and
the next drift retrains on it along with newer data.

## Why "not worse" and not "better"

Two models trained on the same data score within noise of each other. Trained
on `data/reference/` with 8 random seeds and the same settings, the model's F1
on the 2,000 test customers ranged from 0.624 to 0.652 (standard deviation
0.011). The difference between two such models then has a standard deviation
of about 0.015, and the tolerance is two of those: 0.03. A first choice of 0.02
was below the measured range, and would have rejected equally good models.

Requiring a strictly higher F1 would reject a sound model about half the time,
and the champion would grow stale after a shift in the data (the very case
retraining is for). The tolerance lets equivalent models through and blocks
real regressions: the step 1 regression (0.119 to 0.083) is 0.036. In the replay, all five post-shock
challengers score between 0.630 and 0.633 against champions between 0.626 and
0.633, and are promoted; a model trained on a batch with half its labels
flipped is rejected (see `tests/test_monitor.py`).

## Alternatives

- **Statistical test** (for example McNemar's test on the two models'
  predictions): more rigorous, but on 2,000 customers it rarely tells two good
  models apart, so in practice it behaves like a tolerance.
- **Shadow or canary deployment:** the challenger serves part of the traffic
  before promotion. It needs real traffic and labels that arrive later; this is
  a batch system with a fixed test set. A good next step once there is a
  serving layer and labelled outcomes.
- **Several metrics** (F1 and recall and ROC-AUC): more ways to block a good
  model by noise. Fairness checks will be added to the gate in phase 2.

## Consequences

- A worse model never reaches production without a person deciding so.
- The gate is only as good as the test data. After a lasting shift, the test
  data describes the old population, and both models are judged on it; the
  roadmap lists a rolling evaluation set for phase 2.
