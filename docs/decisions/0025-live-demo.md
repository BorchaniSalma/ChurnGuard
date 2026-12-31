# 0025. A live demo on a Hugging Face Space, prepared at build time and deployed from GitHub Actions

**Status:** superseded by [0026](0026-demo-on-render.md): Docker Spaces became a paid feature. The page, build-time preparation and CI check stay.

## Context

The platform runs with `docker compose up`, which a reader of the repository
will rarely do. A demo anyone can open should show what the platform does:
score and explain a customer, and the monitoring loop reacting to drift. It
should cost nothing to host, stay in step with `master`, and never show a
number the platform did not compute.

## Decision

- **A page served by the API** (`GET /`, one HTML file with inline script and
  SVG charts): no front-end build, no second service, and it calls the same
  endpoints a client would (`/model`, `/analyze`, `/monitoring`,
  `/demo/timeline`, `/monitoring/report`).
- **Hugging Face Spaces (Docker, free CPU):** a public URL from a Dockerfile,
  no account to manage on a cloud provider, and the usual place to show ML
  work.
- **Prepared at build time** (`churnguard demo-prepare`, about a minute): the
  first champion on the reference data, the monitoring loop replayed over a
  simulated year for the timeline, then the real loop run on the shock month,
  so the deployed API has a drift report and its champion has been through a
  gate. The Space starts in seconds, and every Space restart shows the same
  state: the free tier's disk is not kept between restarts.
- **The same image:** the Space's Dockerfile is the project's Dockerfile with
  one stage appended (`deploy/huggingface/Dockerfile.demo`), assembled by
  `assemble.sh` from committed files only.
- **Deployed by GitHub Actions** (`deploy.yml`) on merges to `master` that
  change it, with `hf upload` and a write token kept as a repository secret.
  The job is skipped until the Space is configured (variable `HF_SPACE`).
- **Tried on every pull request:** a CI job assembles, builds and starts the
  Space, then checks the page, the timeline, the drift report and an analysis.
- **Labelled:** the page says which months are simulated, and whether an
  analysis was written by Claude or by rules.
- **The Anthropic key is a Space secret,** read at run time, never in the
  image. The daily limit of the analyst (decision 0024) caps the cost of a
  public page.

## Alternatives

- **Streamlit or Gradio app:** a second application to maintain beside the
  API, and it would hide the API, which is what the project builds.
- **A cloud VM or container service with compose:** the whole platform with
  MLflow, Prefect and Grafana live, but a monthly bill and a server to keep
  patched.
- **Preparing at start-up:** a minute of blank page after every restart.
- **Publishing the image to a registry and pulling it in the Space:** one
  more moving part, and a package to keep public.

## Consequences

- The demo shows MLflow, Prefect and Grafana only through their effects (the
  registry versions, the replay, a dashboard screenshot), not their UIs.
- Anyone can call `/analyze`: the daily limit bounds the cost, not the
  traffic. Hugging Face's own limits apply to the Space.
