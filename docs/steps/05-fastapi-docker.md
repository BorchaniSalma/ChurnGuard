# Step 5: FastAPI and Docker

**Branch:** `feat/fastapi-docker` (built on step 4)

## What changed

| Commit | What | Main files |
|---|---|---|
| `feat(api)` | FastAPI replaces Flask: `/predict` takes JSON customers validated against the data contract; `/model`, `/health`, `/ready`; OpenAPI documentation at `/docs`; `churnguard serve` runs uvicorn on port 8000 | `api.py`, `schemas.py`, `contract.py`, `api_client.py`, `cli.py` |
| `feat(docker)` | Two-stage, non-root image built from `uv.lock`, with a health check; a smoke test that trains, promotes and serves in containers; a CI job that builds and runs it; Dependabot for the base image | `Dockerfile`, `.dockerignore`, `scripts/docker-smoke-test.sh`, `.github/` |
| `test` | API tests rewritten for FastAPI | `tests/test_api.py` |
| `docs` | README (also renamed links to ChurnGuard), roadmap, decisions 0014 and 0015, this note | `docs/`, `README.md` |

## Why

- **JSON in, checked against the data contract**
  ([0014](../decisions/0014-fastapi-json-contract.md)): the old endpoint read
  any file path on the server and passed unknown values to the model as -1.
  Now the request model uses the contract's own ranges and categories, so the
  API accepts exactly the customers ingestion would, and says which field is
  wrong.
- **Traceable answers:** each answer gives the model version, so a prediction
  can be traced to its MLflow run.
- **Health and readiness apart:** a container without a model is alive but not
  ready, and orchestrators treat those differently.
- **One image, built from the lock file**
  ([0015](../decisions/0015-docker-image.md)): the same versions as the tests,
  no build tools, not root, base image pinned by digest. Data and the
  registry are mounted, so promoting a model needs no new image.
- **Checked in CI, not only built:** the image is only useful if a model can be
  trained and served in it, so CI does exactly that.

## Results

- `POST /predict` with the full model (trained on `data/reference/`): a
  58-year-old inactive customer in Germany with three products gets a churn
  probability of 0.96.
- A bad customer gets a 422 that lists every bad field, for example `Geography:
  Input should be 'France', 'Germany' or 'Spain'`.
- The Docker smoke test (build, train, promote, serve, predict) takes about 25
  seconds after the build.

## How it was checked

- Tests: 61 to 70. New: predictions equal the model's own; five kinds of bad
  customer are each rejected with the field named; a missing field; request
  size limits; the request model and the data contract have the same fields and
  categories and both reject an age of 17; `/health` answers without a model
  and `/ready` does not; a promoted model is served without a restart; the
  OpenAPI documentation carries the example.
- The real server (`churnguard serve`) was started and queried, and `churnguard
  api-report` was run against it.
- The image was built and the smoke test run with Docker. Training and
  promotion were also run as a user id unknown to the image, as on a CI
  runner; MLflow's warnings for that case are silenced in the image.
- The install without uv (`pip install -r requirements.txt -e . pytest
  pytest-xdist`) was run in a fresh environment. It showed two problems from
  earlier steps: the README did not list pytest-xdist (needed since step 4),
  and the tuning test failed without Optuna, which `requirements.txt` leaves
  out on purpose (step 3). The README is fixed, and the test is now skipped,
  with the reason, when Optuna is not installed.
- Starlette's test client warned that `httpx` is deprecated in favour of
  `httpx2`, its successor by the same author. The project now uses httpx2.

## What to look at when reviewing

- `src/churnguard/schemas.py`: what a valid customer is.
- `src/churnguard/api.py`: `/predict`, about 20 lines.
- `Dockerfile`: the two stages and why each line is there.
- Open http://127.0.0.1:8000/docs after `churnguard serve`, and try the example.

## How to talk about it

"The original API read a CSV file from a path in the request, so the caller
needed access to the server's disk, and bad values went straight into the
model. I rebuilt it with FastAPI: customers come as JSON, validated by pydantic
with the same ranges and categories as the Pandera data contract used at
ingestion, so serving and training agree on what valid data is, and a test
fails if they drift apart. Every answer names the model version that produced
it. It ships as a two-stage, non-root Docker image built from the lock file,
and CI trains, promotes and serves a model in containers on every pull
request. The image is 1.35 GB, mostly MLflow's dependencies; I left that for
the next step, when the registry moves to an MLflow server and the containers
only need the client."
