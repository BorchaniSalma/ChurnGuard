# Step 7: Judge challengers on new customers

**Branch:** `feat/judge-on-new-customers` (first step of phase 2)

## What changed

| Commit | What | Main files |
|---|---|---|
| `feat(gate)` | When the loop retrains, half of the new customers are held out; the challenger is trained on the rest, and the gate compares it with the champion on them and on the test data, each with its own tolerance; each version records its metrics on the new customers and a fingerprint of its training rows. The replay takes the whole settings, so every setting of `churnguard.toml` applies to it | `holdout.py`, `promotion.py`, `monitor.py`, `training.py`, `simulation.py`, `config.py`, `churnguard.toml` |
| `test` | The holdout, the two-sided gate, and the loop holding out 300 customers | `tests/` |
| `docs` | Decision 0018, roadmap (phase 2 as numbered steps), README, this note | `docs/`, `README.md` |

## Why

The gate is what stands between a retrained model and production, and every
later step in phase 2 builds on it (fairness checks join it, the CI gate
reuses it). Measured before writing any code: after the simulated shock, the
champion and a challenger score the same on the test data (0.627 and 0.627),
while on the next month the challenger is better (0.696 against 0.654). The
gate judged on customers who are no longer there.

## The choices

- **Hold out half of the new customers, not a whole month,** so the newest
  data is both judged and, from the next run, trained on.
- **Keep the test data in the gate.** With a broken feed that inverts the
  labels, the held-out customers are inverted too and the bad challenger
  looks better on them: the test data is what rejects it.
- **0.045 on the new customers, 0.03 on the test data:** the same rule for
  both (two standard deviations of the noise between equally good models),
  applied to 300 and 2000 customers.
- **No recency weighting.** Measured: weighting recent months helped in the
  first shocked month by about two standard deviations, then not at all, and
  made the model worse on the other customers. Recorded in 0018 as measured
  and not adopted.

## Results (five 12-month replays)

- The new gate makes the same decisions as the old one in this simulation:
  no retrained model is worse on today's customers, and all are promoted.
- Holding out half of the new customers costs nothing measurable: the final
  champion's F1 on shocked customers is 0.666, against 0.669 before.
- Each promotion now shows its margin on today's customers: -0.025 to +0.077.

## A bug the tests found

The first version still trained the challenger on the held-out customers:
4,600 rows instead of 4,300. Surnames are encoded by their sorted order in
the data being cleaned, so the same customer had another code once merged
with the reference data, and no row matched. The model does not use surnames,
so its predictions were never affected; rows are now compared without them,
and a test covers the merged case.

## How it was checked

- Tests: 79 to 85.
- Five 12-month replays on `master` and on this branch, with the tuned model;
  also with scikit-learn's default hyperparameters, which is where the 0.03
  tolerance on 300 customers showed its noise.

## How to talk about it

"Before adding dashboards, I checked whether the promotion gate could tell a
good model from a bad one after the population changed. It could not: it
judged on a fixed test set, where the old and new models scored the same. Now
the loop holds out half of the new customers, and a challenger must not be
worse on them or on the test set, with a tolerance for each derived from the
measured noise. I also tested the plan to weight recent months, found it did
not help, and dropped it. In this simulation the decisions did not change,
and I say so: what changed is that each promotion is now backed by evidence
about today's customers."
