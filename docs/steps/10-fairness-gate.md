# Step 10: Fairness in the promotion gate

**Branch:** `feat/fairness-gate`

## What changed

| Commit | What | Main files |
|---|---|---|
| `build(deps)` | fairlearn 0.16.0 | `pyproject.toml`, `uv.lock`, `requirements.txt` |
| `feat(gate)` | Recall by gender and by country for both models on the test data; the gate rejects a challenger whose gap between groups is more than `fairness_tolerance` (0.06) wider than the champion's; the reason names each group's recall, and the version records it as a tag | `fairness.py`, `promotion.py`, `config.py`, `churnguard.toml`, `cli.py`, `monitor.py`, `simulation.py` |
| `test` | The rules, recall by group, and a model trained on biased labels rejected end to end | `tests/test_fairness.py` |
| `docs` | README, roadmap, decision 0021, this note | `docs/`, `README.md` |

## Why

F1 is one number over all customers. A model can keep it and still miss the
leavers of one group, who then get no retention offer. The gate now checks
that no group is left further behind than with the champion.

## The choices

- **Recall, not rates of predicted leavers.** Groups leave at different
  rates (a third of German customers, a sixth of French ones), so equal
  rates would be a worse model. What hurts a customer is being missed.
- **Relative to the champion, not a fixed limit.** The first model already
  finds German leavers better than French ones (0.76 vs 0.56); a fixed limit
  would reject every model or be set above today's gap.
- **A measured tolerance.** Across 132 pairs of models that differ only by
  their seed, the gap moved by at most 0.057: 0.06 lets noise through and
  nothing more.
- **Test data only:** 300 new customers include about 30 German leavers, too
  few for a recall.
- **fairlearn's MetricFrame** for the measure: the reference implementation,
  and the next step (mitigation) would use the same library.

## Results

- With half the Spanish leavers recorded as staying, one of three trained
  models keeps its F1 within the tolerance (0.638 vs 0.652) but finds 33% of
  Spanish leavers instead of 64%. Only the fairness check rejects it. With
  more bias, both checks reject, and the reason now says why.
- Three simulated years: all 15 challengers promoted, as before; the fairness
  check blocks no good model.
- Two limits found and written down: a gap can shrink because the best group
  got worse (the F1 check catches those), and small widenings can add up
  over promotions (0.165 to 0.269 in one simulated year).

## How it was checked

- Tests: 95 to 99.
- The experiments above (label bias, seeds, three replays), run from
  scripts outside the repository; the numbers are in decision 0021.

## How to talk about it

"I added a fairness check to the promotion gate. It compares recall by
gender and by country, because a missed churner is the one who gets no
retention offer, and rejects a challenger that widens the gap between groups
by more than 0.06, a tolerance I measured from seed noise. I tested it by
training on deliberately biased labels: with half the Spanish churners
recorded as staying, one model kept its overall F1 within tolerance but
found only a third of Spanish churners. The F1 check passed it; the fairness
check didn't. I also documented where it falls short: a gap can shrink
because the best group got worse, which is why it works together with the
F1 check, and small changes can accumulate across promotions."
