# 0021. Fairness in the promotion gate: recall gap by gender and by country

**Status:** accepted (step 10)

## Context

The gate compared F1, one number over all customers. A challenger can keep
its F1 and still miss the leavers of one group: those customers get no
retention offer. The data has two sensitive columns, Gender and Geography,
and the groups leave at different rates (test data: 24% of women, 16% of
men; 33% of German customers, 16% of French, 14% of Spanish).

## Decision

- **The measure is recall by group,** and the gap between the best and the
  worst group (fairlearn's equal opportunity difference). A missed leaver is
  the harm here. Rates of predicted leavers (demographic parity) are not
  compared: with base rates this different, equal rates would mean a worse
  model.
- **Relative, not absolute.** The first model already has gaps: 0.04 by
  gender, 0.17 to 0.21 by country (Germany 0.76, France 0.56). A fixed limit
  would either reject every model or be set above today's gap. The gate
  rejects a challenger whose gap is **more than 0.06 wider than the
  champion's**, so things can only get better or stay put.
- **The tolerance is measured,** like the F1 ones: between 12 models trained
  with different seeds (132 pairs), the gap changes with a standard deviation
  of 0.025 by gender and 0.018 by country, and never by more than 0.057.
- **On the test data only** (2,000 customers). Among 300 held-out new
  customers, about 30 are German leavers: a recall on 30 people moves by
  0.1 for three of them.
- **Recorded:** the reason names the gap and each group's recall; the
  recall by group is also a tag on the version (`recall_by_group`).

## What it catches

Measured by training on labels where some leavers of one group were recorded
as staying (label bias), against a champion with F1 0.652:

| Labels (3 training runs each) | F1 | Spain's recall | F1 check rejects | Fairness check rejects |
|---|---|---|---|---|
| Unbiased (the champion) | 0.652 | 0.64 | | |
| Half of Spanish leavers recorded as staying | 0.595, 0.619, 0.638 | 0.22, 0.26, 0.33 | 2 of 3 | **3 of 3** (gaps 0.49 to 0.51 vs 0.17) |
| Three quarters | 0.573 to 0.601 | 0.00 to 0.06 | 3 of 3 | 3 of 3 |
| Nine in ten | 0.590 to 0.593 | 0.00 | 3 of 3 | 3 of 3 |

The third run with half the labels biased loses only 0.014 of F1, within
the F1 tolerance: only the fairness check stops it, a model that misses two
Spanish leavers in three. In the other runs both checks reject, and the
reason now says that one country was left behind.

## Limits

- **A gap can shrink for a bad reason.** When German leavers are
  under-recorded, Germany's recall falls towards the others and the country
  gap narrows (0.17 to 0.08): "levelling down". The F1 check rejects those
  models (F1 0.614 to 0.620), so the two checks are needed together.
- Gender and country are also model features. Dropping them would not remove
  their influence (balance and age correlate with them), and the recall
  check works either way; whether to drop them is a product decision.
- **Small steps add up.** Each challenger is compared with the champion,
  not with the first model. In three simulated years all 15 challengers were
  promoted (none widened a gap by more than 0.048), but in one year the gap
  by country went from 0.165 to 0.269 over five promotions, partly because
  the shock changes who leaves. Noted in the roadmap.
- Intersections (German women, for example) are not checked: groups get too
  small for a stable recall on 2,000 customers.

## Alternatives

- **Demographic parity** (equal rates of predicted leavers): wrong for groups
  that leave at different rates.
- **Equalized odds** (recall and false positive rate): a false positive costs
  an unneeded offer, much less than a missed leaver. The false positive rate
  could be added later.
- **A fixed limit on the gap:** today's model would fail it.
- **Mitigation** (fairlearn's reductions or threshold optimizer): changes the
  model; the gate only judges. A next step if a gap needs to close.
- **Plain pandas instead of fairlearn:** a few lines less of dependency, but
  fairlearn's MetricFrame is the reference implementation and the name
  reviewers know.
