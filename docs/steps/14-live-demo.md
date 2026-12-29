# Step 14: A live demo

**Branch:** `feat/live-demo`

## What changed

| Commit | What | Main files |
|---|---|---|
| `feat(demo)` | The demo page at `/`, `GET /demo/timeline`, `GET /monitoring/report`, `churnguard demo-prepare`; the replay now gives the gate's reason ("rejected, less fair by Gender") | `static/demo.html`, `demo.py`, `api.py`, `cli.py`, `reports.py`, `simulation.py` |
| `ci(deploy)` | The Space (card, demo stage, `assemble.sh`), the deploy workflow, and a CI job that builds and tries the Space | `deploy/huggingface/`, `.github/workflows/`, `Dockerfile`, `scripts/demo-smoke-test.sh` |
| `test` | The page, the timeline, the report, and that preparing twice does nothing | `tests/test_demo.py` |
| `docs` | README (live demo), roadmap, decision 0025, this note | `docs/`, `README.md` |

## Why

A reader of the repository should see the platform work without installing
it: score a customer, read why, and watch the loop react to drift.

## The choices

- **A page served by the API,** calling the same endpoints as any client.
- **Hugging Face Spaces,** free and public, built from the project's own
  Dockerfile plus one stage.
- **Prepared at build time,** so the Space starts in seconds with a history.
- **Deployed from GitHub Actions on every merge,** and tried in CI on every
  pull request, so a merge cannot break the demo silently.

## Results

Built here as the workflow assembles it: 171 s to build (about a minute of
it preparing the demo), ready 7 s after start, 2.2 GB, running as user 1000.
The prepared platform: champion version 2 (the shock month was flagged for
Balance drift and the challenger passed the gate, fairer by gender: recall
gap 0.053 against 0.093), and a replayed year where July's challenger is
rejected for being less fair by gender despite a better F1 on new customers,
then four promotions as the shock goes on.

## How it was checked

- Tests: 120 to 124; the demo page has no third-party script and never sets
  `innerHTML` (the analysis may be LLM text).
- The page in Chromium, light and dark, with no console errors.
- The Space image built, started and called (page, timeline, report,
  analysis).
- Not checked: the upload to Hugging Face itself, as huggingface.co is not
  reachable from where this was built. The first run of `deploy.yml` checks it.

## How to talk about it

"The project has a live demo on Hugging Face. It's the same Docker image with
one more stage that prepares the platform at build time: it trains the first
model, replays a simulated year of drift through the monitoring loop, and runs
the real loop on the shock month, so the page has a history to show. GitHub
Actions redeploys it on every merge, and CI builds and tries the same Space on
every pull request, so the demo can't drift from the code. Simulated data is
labelled, and the analysis says whether Claude or rules wrote it."
