# Step 4: Model registry and promotion gate

**Branch:** `feat/model-registry` (built on step 3)

## What changed

| Commit | What | Main files |
|---|---|---|
| `feat(registry)` | MLflow tracking and registry: every trained model is a version with its metrics, data profile, source files, data hash and confusion matrix; `champion` and `challenger` aliases; models saved with skops and a reviewed list of types | `registry.py`, `training.py`, `scoring.py`, `reporting.py` |
| `feat(promotion)` | The promotion gate, and the monitoring loop, API, report and replay moved to the registry; `models/production/` and `deployment.py` removed | `promotion.py`, `monitor.py`, `api.py`, `simulation.py`, `cli.py` |
| `test` | Registry, gate and loop tests; tests run in parallel | `tests/` |
| `docs` | README, roadmap, decisions 0011 to 0013, this note | `docs/` |

New commands: `churnguard train` now registers a challenger, `churnguard promote
[--version N] [--force]` runs the gate, `churnguard models` lists the versions,
and `churnguard ui` opens MLflow's web interface. `churnguard score` and
`churnguard deploy` are gone: training scores the model, and promoting is
deploying.

## Why

- **A registry instead of a folder** ([0011](../decisions/0011-mlflow-registry.md)):
  every model is kept with what produced it, promotion is one atomic alias move,
  and a rollback is moving it back. Local SQLite, no server to run yet.
- **A promotion gate** ([0012](../decisions/0012-promotion-gate.md)): fixes the
  last step 1 limitation, where a worse model (F1 0.083 against 0.119) was
  deployed. "Not worse by more than 0.03", because the same model on 8 random
  seeds already ranged from 0.624 to 0.652.
- **skops instead of pickle** ([0013](../decisions/0013-skops-not-pickle.md)):
  loading a model file can no longer run arbitrary code; a test catches any new
  type a library update would need.
- **The API follows the champion:** it checks the alias on each request (a few
  milliseconds) and reloads the model only when it moves, so promotion needs no
  restart. With no champion, it answers 503 with the commands to run.
- **No telemetry:** MLflow's usage telemetry is turned off, in the package and
  in `churnguard ui`.

## Results

- The replay with the shock gives the same drift decisions as in step 3, now
  through the gate: five challengers, each within 0.007 of the champion's F1,
  all promoted. Twelve months without the shock train nothing.
- A batch with inverted labels triggers retraining, and the gate rejects the
  challenger (F1 0.328 against 0.602 in the test setup); the champion stays.
- The repository no longer contains any pickled model.

## How it was checked

- Tests: 48 to 61. New: the gate's rules; a worse model is never promoted;
  `--force` promotes and says so; the champion is not promoted again; training
  registers a challenger with its lineage and never promotes; the API serves a
  new champion without a restart, and answers 503 without one; every type the
  model needs is on the reviewed list; `churnguard ui` turns telemetry off.
- The bad-data test first used half-flipped labels taken from the test data.
  It trained on the customers it was scored on, and with the 0.03 tolerance it
  no longer failed the gate. It now uses 2,000 unseen customers with every
  label inverted.
- Tests run in parallel (`pytest -n auto`): each test needs its own registry
  and first model, about 1.7 seconds. One OpenMP thread per worker, or the
  workers fight over the CPUs and the suite hangs. 61 tests in about 30
  seconds on 4 CPUs.
- `churnguard ui` was started against a registry the project wrote, and its
  API listed the model and its versions.

## What to look at when reviewing

- `src/churnguard/promotion.py`: the gate, about 40 lines.
- `src/churnguard/registry.py`: what is recorded with each model, and
  `TRUSTED_TYPES`.
- Run `churnguard ingest && churnguard train && churnguard promote && churnguard models`,
  then `churnguard ui`.

## How to talk about it

"Production used to be a folder of pickles that the retraining job overwrote:
once it deployed a model worse than the one it replaced. I moved the lifecycle
to an MLflow registry. Every model is tracked with its metrics, the data it was
trained on and a hash of that data, and production is the `champion` alias. A
retrained model is a challenger and goes through a promotion gate: it must not
be worse than the champion by more than 0.03 F1. I set that tolerance from a
measurement, the spread of the same model across random seeds, after my first
guess of 0.02 turned out to be inside the noise. The API follows the alias, so
promotion and rollback need no restart. I also replaced pickle with skops and a
reviewed list of trusted types, so a tampered model file cannot run code."
