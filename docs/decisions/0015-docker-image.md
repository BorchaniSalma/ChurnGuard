# 0015. One Docker image for every command, built from the lock file

**Status:** accepted (step 5)

## Context

Running ChurnGuard needed Python 3.12, uv and a clone of the repository. Step 6
adds orchestration with docker compose, which needs an image.

## Decision

One image (`Dockerfile`) for every `churnguard` command: `ENTRYPOINT
["churnguard"]`, serving the API by default (`docker run image train` runs
training).

- **Two stages.** The build stage installs uv and runs `uv sync --locked
  --no-default-groups`: exactly the versions of `uv.lock`, without the dev and
  experiments groups. The dependencies are installed before the source code is
  copied, so changing the code does not reinstall them. The runtime stage
  copies only the environment and `churnguard.toml`: no uv, no compiler, no
  tests.
- **Base image pinned by digest** (`python:3.12-slim@sha256:...`), so the same
  commit always builds the same image; Dependabot proposes updates.
- **Not root:** the image has a `churnguard` user. With `--user "$(id -u):$(id
  -g)"`, the container writes to the mounted folders as their owner.
- **Data and registry are mounted, never copied in.** The image holds the code,
  not the model: promoting a model does not need a new image, and the API picks
  up the new champion by itself.
- **Health check** on `/health`, so `docker ps` and compose see a container
  that stopped answering.
- **Checked in CI:** a job builds the image and runs
  `scripts/docker-smoke-test.sh`, which trains, promotes and serves a model in
  containers and asks for a prediction.

## Alternatives

- **One image per command** (API, training): smaller serving image, but two
  images to build and keep in step for the same code. Worth it once serving
  needs to scale separately.
- **The model inside the image** (built at promotion time): an image is then a
  complete, immutable release, a good pattern for Kubernetes. It turns every
  promotion into a build and a deploy, and the gate and the alias already
  provide the release step here.
- **The official uv image** (`COPY --from=ghcr.io/astral-sh/uv`): uv's
  recommended way. Installing the same pinned uv version with pip works
  everywhere, including networks that cannot reach the GitHub container
  registry, and uv stays out of the final image either way.

## Consequences

- The image is about 1.35 GB, 908 MB of it the Python environment. pyarrow
  (170 MB, needed by MLflow), scipy and pandas are the largest. Step 6 puts the
  registry behind an MLflow server; the containers will then need only MLflow's
  client (`mlflow-skinny`), which is the natural moment to slim the image.
- MLflow records absolute artifact paths, so a registry is readable only at
  the path it was written from: on the host, or in containers at `/app/mlruns`,
  not both. The MLflow server of step 6 removes this limit.
- MLflow records the user name and git commit of each run. In the image there
  is neither a named user for `--user` nor git, so the image sets `USER` and
  turns off the git lookup.
