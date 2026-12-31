# 0026. The demo on Render's free tier, built from a committed Dockerfile

**Status:** accepted (step 14, after merge); supersedes [0025](0025-live-demo.md)

## Context

Decision 0025 put the demo on a Hugging Face Space. When the Space was
created, Hugging Face offered Docker and Gradio Spaces only on its paid plan;
the free option is a static page, which cannot score a customer. The demo
container uses about 400 MB of memory (measured idle and after analyses,
pages and the drift report), so it fits a free 512 MB instance.

## Decision

- **Render, free web service.** Deployed from the GitHub repository with a
  Blueprint (`render.yaml`): no server to manage, no card for the free tier.
- **A committed Dockerfile for the demo,** `deploy/demo/Dockerfile`, generated
  by `deploy/demo/generate.sh` from the project's Dockerfile plus the demo
  stage. Render builds from the repository, so the Dockerfile must be in it;
  generating it keeps one source of truth, and CI fails if it is out of date.
- **The build context now includes `data/reference` and `data/test`**
  (`.dockerignore`). The main image still does not copy them.
- **Redeployed by Render on merges to `master` once CI passes**
  (`autoDeployTrigger: checksPass`), so the GitHub Actions deploy workflow and
  its Hugging Face token are gone.
- **The Anthropic key is a secret environment variable of the Render
  service** (`sync: false` in the Blueprint: Render asks for it, nothing is
  committed).

## Alternatives

- **Hugging Face PRO** (about $9 a month): no change needed, but a cost.
- **Google Cloud Run:** a larger free tier, but a billing account with a card
  and more setup (project, registry, a service account for CI).
- **A static Hugging Face Space with precomputed results:** free, but no live
  scoring, which is the point of the demo.

## Consequences

- The free instance sleeps after a period without traffic, and the first
  visit after that waits for it to start (Render's free tier, not measured
  here). Preparing at build time keeps the start itself to seconds.
- The free instance has a fraction of a CPU: scoring and SHAP stay fast for
  one customer, but the drift report (4 MB) is slower to send.
- `render.yaml` was written without access to render.com from the build
  environment: its first sync in the Render dashboard is its test.
