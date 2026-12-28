# 0006. Detect drift with two signals: F1 on the new files and PSI on the inputs

**Status:** accepted (step 2)

## Context

The loop scored the deployed model on all ingested data, which included the
model's own training data, and retrained whenever that F1 was lower than the
test F1. Measured on simulated months of 600 customers, a made-up shock lowered
the current model's F1 by 0.022 on average, while normal months varied by 0.026:
the check could not tell a real change from noise. A stronger model would do
better (0.57 to 0.48 in the same test), but F1 also needs labels, and in real life
you only learn which customers left months later.

## Decision

Retrain when either signal fires, on the new files only:

- **performance drift:** the deployed model's F1 on the new files is more than
  `f1_tolerance` (0.05) below its F1 on the test data;
- **data drift:** a column's Population Stability Index against the profile of
  the training data is at least `psi_threshold` (0.1).

When a model is trained, a profile of its training data (deciles of numeric
columns, shares of each value otherwise) is saved and deployed with it. PSI is
computed for the features and for the target.

## Alternatives

- **Kolmogorov-Smirnov or chi-squared tests:** they give p-values, but with
  large batches tiny, harmless shifts become "significant". PSI measures how big
  the shift is, and is the standard in credit risk, with known thresholds
  (0.1 shifted, 0.25 changed a lot).
- **Evidently now:** gives these tests and HTML reports out of the box. Kept for
  phase 2, for reports and dashboards; the decision logic stays a small,
  testable function.
- **Keep the whole training data to compare with:** simple, but it would ship
  the data with every model. The profile is a few kilobytes of JSON.

## Consequences

- On the simulated replay, PSI never passes 0.05 before the shock and reaches
  0.16 in its first month.
- Both thresholds are settings (`churnguard.toml` or `CHURNGUARD_*`).
- With the current weak model, the F1 signal gives false alarms. Step 3 makes
  it meaningful.
- Files that cause no drift are recorded in `checkedfiles.txt` so they are not
  checked again.
