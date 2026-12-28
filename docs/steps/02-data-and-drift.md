# Step 2: Data and drift

**Branch:** `feat/data-contract-simulator` (built on step 1)

## What changed

| Commit | What | Main files |
|---|---|---|
| `refactor` | Six root folders became `data/` (reference, test, source, ingested, simulated) and `models/` (latest, production). Generated data is no longer committed. | `config.py`, `.gitignore` |
| `feat(data)` | Every incoming file is checked against a data contract; a bad file stops ingestion with one line per broken rule. | `contract.py`, `ingestion.py` |
| `feat(monitoring)` | Drift is measured on the new files only, with two signals: F1 beyond a tolerance, and the PSI of each column against a profile of the training data. Checked files are remembered. The production model is retrained so it has a profile. | `drift.py`, `monitor.py`, `training.py`, `deployment.py` |
| `feat(simulation)` | `churnguard simulate` and `churnguard replay`: monthly batches with a made-up shock, and the loop replayed month by month. | `simulation.py`, `cli.py` |
| `docs` | README results and commands, roadmap, decisions 0005 to 0007, this note. | `docs/` |

## Why

- **Data contract** ([0005](../decisions/0005-data-contract.md)): bad data used to
  go silently into training.
- **Two drift signals** ([0006](../decisions/0006-two-drift-signals.md)): before
  writing any code, a measurement on simulated months showed the old F1 check
  could not tell a shock (-0.022) from normal noise (0.026). PSI could: below
  0.05 in normal months, 0.16 under the shock. PSI also needs no labels.
- **Simulation** ([0007](../decisions/0007-simulated-months.md)): the dataset
  has no time, so monitoring needs simulated months to be shown and tested.

## How it was checked

- Tests went from 23 to 43, coverage 95%. New tests: the real data passes the
  contract and broken files are reported rule by rule; the PSI formula and its
  edge cases (unseen values, empty bins); a normal batch is kept and recorded,
  a label-drift batch triggers retraining; the simulator is reproducible and
  changes German customers only; the replay detects the shock and refuses to
  delete a folder it did not create.
- The replay results are in the README.

## What to look at when reviewing

- `src/churnguard/drift.py`: the profile and the PSI formula (about 60 lines).
- `src/churnguard/monitor.py`: how the two signals make the decision.
- Run `uv run churnguard simulate` then `uv run churnguard replay`.

## How to talk about it

"Before choosing a drift method I measured it: on simulated months, the existing
F1 check could not separate a shock from noise. I added a Population Stability
Index check on the inputs, the standard in credit risk, which needs no labels.
In the replay it stays below 0.05 for six months, catches the shock in its first
month at 0.16, and goes quiet once the retrained model has absorbed the new
population. Every incoming file is also checked against a data contract first."
