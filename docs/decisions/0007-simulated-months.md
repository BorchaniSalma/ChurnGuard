# 0007. Demonstrate drift with clearly labelled simulated months

**Status:** accepted (step 2)

## Context

The dataset is one snapshot of 10,000 customers, with no dates. To show the
monitoring loop at work, it needs new data arriving over time, including a
moment where the customers change.

## Decision

`churnguard simulate` builds monthly batches by sampling, with replacement,
real customers that the first model never saw (`data/reference/train2.csv`),
with new ids. An optional scenario, a made-up economic shock in Germany, changes
the customers from a chosen month. `simulation.json` records that the data is
simulated, the scenario and the seed, so a run can be reproduced.

`churnguard replay` trains a first model in its own folder (`runs/replay`), then
feeds it one month at a time and prints what the loop decided and why.

## Alternatives

- **Synthetic data from a generative model (for example SDV):** more varied
  customers, but a heavy dependency, and its own errors would blur the story.
- **Hand-made drifted files:** fine for tests (the tests use them), not for a
  repeatable demo.

## Consequences

- The shock is invented to be visible; it is not a claim about any real event,
  and the README says so.
- The replay never touches `models/production/`, and it refuses to delete a
  folder it did not create.
- The same simulator feeds the Prefect flow, the dashboard and the incident
  notes in later steps.
