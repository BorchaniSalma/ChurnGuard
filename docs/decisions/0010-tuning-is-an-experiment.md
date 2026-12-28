# 0010. Tuning is a reviewed experiment, not part of retraining

**Status:** accepted (step 3)

## Context

Hyperparameter search with Optuna raised the cross-validated PR-AUC from 0.693
to 0.707 (the gain held on a second, different split). It takes about
40 seconds; retraining takes about 2. The monitoring loop retrains whenever it
detects drift.

## Decision

- `churnguard tune` runs the search on demand and prints the best values as a
  `[model]` table. A person reviews them and commits them to `churnguard.toml`.
- Retraining always uses the committed values.
- Optuna is in an `experiments` dependency group: installed for local work,
  left out of production installs and of `requirements.txt`.

## Alternatives

- **Tune at every retraining:** slower, and each retraining could change the
  model's settings and the results in ways nobody reviewed, which makes a drop
  in quality harder to trace.
- **Never tune:** leaves an easy, measured gain on the table.

## Consequences

- A change of hyperparameters is a visible, reviewed commit, with the numbers
  that justify it in the comment above `[model]`.
- Step 4 (MLflow) will record each tuning run and each trained model, so they
  can be compared over time.
