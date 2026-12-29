# Step 13: An LLM risk analyst

**Branch:** `feat/llm-risk-analyst`

## What changed

| Commit | What | Main files |
|---|---|---|
| `build(deps)` | anthropic 2.25.0, the official Python SDK | `pyproject.toml`, `uv.lock`, `requirements.txt` |
| `feat(analyst)` | `POST /analyze`: facts gathered by the platform, a structured analysis by Claude Haiku 5.5 or by rules, cached, capped per day, counted in Prometheus; the API key passed to the API container only | `analyst.py`, `api.py`, `schemas.py`, `metrics.py`, `config.py`, `churnguard.toml`, `compose.yaml`, `scripts/docker-smoke-test.sh` |
| `test` | What Claude is sent, every fallback, the cache and limit, the API with and without a key | `tests/test_analyst.py` |
| `docs` | README, roadmap (phase 3 as steps), decision 0024, this note | `docs/`, `README.md` |

## Why

SHAP values in log-odds are exact but not something a relationship manager
reads. The analyst turns the prediction, its reasons and what the monitoring
loop knows into a few sentences and concrete actions.

## The choices

- **One structured call, not an agent:** the code gathers the facts, Claude
  writes; the answer always has the same four fields.
- **The risk level comes from the prediction,** so the text cannot contradict
  the score.
- **No action based on gender or country,** in the prompt and in the rules.
- **Claude Haiku 5.5 at low effort,** about $0.0005 an analysis; cached, and
  at most 200 calls a day (about $0.10).
- **Rules when there is no key or the API fails,** and the answer says so.

## Results

From the Docker smoke test, without a key (written by rules): the
58-year-old German customer with three products, 79%, high risk; reasons
NumOfProducts, Age, IsActiveMember, Balance, Geography; caveat that
Geography is among the reasons and should not drive how she is treated.

## How it was checked

- Tests: 109 to 120. The Claude path runs against a fake client: the model,
  effort, schema, the gender-and-country rule and the facts sent are checked,
  and each failure (no key, limit, connection, refused key, server error,
  refusal, cut-off answer) falls back to rules with its note.
- Not checked: Claude's writing itself, as there is no API key yet. That
  needs an eval set, listed in the roadmap.

## How to talk about it

"I added an LLM risk analyst on top of the SHAP explanations. The platform
gathers the facts, the prediction, the reasons and what the monitoring loop
knows, and Claude Haiku writes a short analysis in a fixed structure. The risk
level comes from the model, not the LLM, so the text can't contradict the
score, and the prompt forbids retention actions based on gender or country.
It's built to degrade honestly: without a key, over the daily budget or when
the API fails, the same structure is written by rules and the answer says so."
