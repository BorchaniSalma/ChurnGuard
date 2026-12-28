# 0018. Judge challengers on new customers held out from training

**Status:** accepted (step 7)

## Context

The promotion gate (0012) compared challenger and champion on the fixed test
data only. After a change in the population, that data describes customers
who are no longer there. Measured on the simulated shock, as means over three
simulations:

| F1 of… | test data | test customers, shocked | next month (unseen) |
|---|---|---|---|
| champion, trained before the shock | 0.627 | 0.549 | 0.654 |
| challenger, with the first shocked month | 0.627 | 0.601 | 0.696 |

On the test data the two are equal: the gate could not see what retraining
was for, and would not have seen a challenger that was worse on today's
customers.

## Decision

When the loop retrains, half of the new customers (stratified) are held out:
the challenger is trained on everything else, and the gate scores both models
on these customers as well as on the test data. The challenger is promoted
unless it is worse, beyond a tolerance, on either.

- **Both data sets, not only the new one.** The test data keeps every model
  honest on the customers the first one was judged on. It is also what catches
  a broken feed: with inverted labels, the held-out customers are inverted
  too, the challenger looks better on them, and only the test data shows it
  is worse (a test covers this).
- **A tolerance for each, by the same rule:** two standard deviations of the
  F1 difference between two equally good models scored on the same customers.
  On the 2000 test customers this is 0.03 (0012). On 300 new customers it is
  0.045 (sd 0.022, measured with pairs of models that differ only by their
  random seed). With 0.03 on both, replays with scikit-learn's default
  hyperparameters rejected 3 of 25 post-shock challengers, each by 0.030 to
  0.037: noise, not regressions.
- **Half, and at least 200 customers.** 300 of a month's 600 customers give a
  usable comparison; fewer give mostly noise, so the gate then uses the test
  data alone and the log says so. Holding them out cost nothing measurable:
  over five replays, the final champion's F1 on shocked customers is 0.666
  with the new gate and 0.669 without.
- **Only for this decision.** The held-out customers are part of the
  ingested data, so every later model trains on them.
- **Recorded:** each version stores `held_out_rows`, its metrics on the new
  customers (`new_customers_f1`, ...) and a fingerprint of the rows it was
  trained on; the gate's reason gives both comparisons.

## Not adopted: weighting recent months

The roadmap planned a training window, so that recent months count more after
a lasting change. Measured on the same simulation (three seeds, F1 on the
shocked test customers, sd 0.011 between seeds):

| Months seen | all equal | half-life 3 months | half-life 1 month | last 6 months only |
|---|---|---|---|---|
| 7 (first shocked) | 0.601 | 0.622 | 0.632 | 0.596 |
| 9 | 0.640 | 0.652 | 0.648 | 0.647 |
| 12 | 0.657 | 0.659 | 0.655 | 0.658 |

Weighting helps by about two standard deviations in the first shocked month
and not after; PR-AUC, which does not depend on the threshold, shows no gain
(0.704 against 0.695 in the first month, then lower), and every weighting
lowers F1 on customers like the old ones (0.627 to between 0.581 and 0.609 in
the first month). Not worth a new setting: all data, equal weights.

## Alternatives

- **A held-out month instead of a share of each month:** the newest month
  would be judged, but not trained on, until the next one arrives.
- **A rolling evaluation set kept across runs:** more customers per decision,
  but they would never be trained on.
- **A statistical test (paired bootstrap) instead of fixed tolerances:** more
  exact, harder to read in a decision record. The tolerances follow the rule
  already used for the test data.

## Consequences

- In this simulation the new gate changes no decision: after the shock, no
  challenger is worse on the new customers beyond the tolerance, and both
  gates promote every one (27 decisions over five replays). What changes is
  that each promotion now rests on the customers of today: the challenger's
  margin there is -0.025 to +0.077 (mean +0.021), and in the first shocked
  month up to +0.077, where the test data shows at most 0.024 either way.
- The replay now takes the whole settings, so a changed tolerance or model in
  `churnguard.toml` applies to it as to the loop.
