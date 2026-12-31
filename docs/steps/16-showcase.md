# Step 16: Showcase

**Branch:** `docs/showcase`

## What changed

| Commit | What | Main files |
|---|---|---|
| `docs(readme)` | The results re-measured with the current model: test metrics, cross-validation, the replayed year (now with July's fairness rejection) and the no-shock year | `README.md` |
| `docs` | An architecture diagram (and its generator), a case study, a script for a 2-minute video, roadmap, this note | `docs/`, `scripts/draw-architecture.py`, `README.md` |

## Why

A reader should see what the project is, why it is built this way, and what
was measured, in a few minutes: a diagram, a story, and a demo they can
follow.

## The choices

- **An SVG drawn by a script,** not a screenshot: sharp at any size, light
  enough for the README, and redrawn when the architecture changes.
- **A case study built on the design records:** five decisions, each with the
  number that justified it, and the limits stated.
- **A video script, not a video:** recorded by the author on the live demo,
  with the timings and what to prepare.
- **Every number re-checked.** Writing the case study showed the README's
  results predated the fairness gate and the numeric splits; they are
  re-measured here with the commands the README gives.

## Results

What changed in the README once re-measured:

| | Before | Now |
|---|---|---|
| Test F1 / leavers found | 0.652 / 269 of 393 | 0.649 / 268 of 393 |
| July of the replayed year | v2 promoted | v2 rejected, less fair by gender (gap 0.024 to 0.086) |
| The year without the shock | no retraining | one retraining in September, from F1 on 600 customers falling to 0.559 with no drift |
| Cross-validated PR-AUC, tuned vs default | 0.707 vs 0.693 | 0.704 vs 0.690 |

The diagram was checked rendered in Chromium; the case study's numbers come
from the step notes, the design records and the runs above.

## How to talk about it

"The project has a case study and an architecture diagram, and writing them
caught something: the README's results were from before I added the fairness
gate, and re-running them showed the gate had changed a decision in the
simulated year, rejecting a more accurate model in July because it widened
the recall gap between women and men. So the documentation is re-measured,
not remembered."
