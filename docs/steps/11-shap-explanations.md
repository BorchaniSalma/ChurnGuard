# Step 11: Explanations with SHAP

**Branch:** `feat/shap-explanations`

## What changed

| Commit | What | Main files |
|---|---|---|
| `build(deps)` | shap 0.54.1 (no numba since 0.54: three small dependencies) | `pyproject.toml`, `uv.lock`, `requirements.txt` |
| `feat(explain)` | SHAP values checked to add up to the model's score; `POST /explain`; each version records its feature importance (JSON and chart); categories split as numbers | `explain.py`, `api.py`, `schemas.py`, `training.py`, `registry.py`, `api_client.py`, `scripts/docker-smoke-test.sh` |
| `test` | Values add up, importance ranks, wrong or unexplainable models refused, the API's answers | `tests/test_explain.py`, `tests/test_api.py` |
| `docs` | README, roadmap, decision 0022, this note | `docs/`, `README.md` |

## Why

Predictions without reasons are hard to act on and hard to trust. Each
prediction can now say which features drove it, and each model version
which features it relies on.

## The choices

- **SHAP, TreeExplainer:** exact Shapley values for trees, fast enough to
  explain a full request of 1,000 customers in 135 ms.
- **Categories split as numbers.** The first try gave silently wrong values
  for scikit-learn's native categorical splits: gender four times too
  important, off by up to 1.9 log-odds. I compared with shap's exact,
  model-agnostic explainer to find out which was right, then measured the
  model without native splits: same F1, same PR-AUC.
- **Checked on every call:** the values must add up to the model's score,
  so a wrong explanation is an error, not an answer.
- **Values as the customer sent them** (Germany, not its code 1).

## Results

- What drives the model, on the test data (mean |SHAP|, log-odds): number of
  products 0.70, age 0.68, active member 0.35, balance 0.21, gender 0.21,
  country 0.15; the four others under 0.03.
- From the Docker smoke test, a 58-year-old German customer with three
  products: probability 0.79, raised by her number of products (+1.51) and
  her age (+1.00).

## How it was checked

- Tests: 99 to 106. Docker smoke test calls `/explain`; compose smoke test.
- The comparison of explainers and of the model with and without native
  splits, run from scripts outside the repository; numbers in decision 0022.

## How to talk about it

"I added SHAP explanations: an /explain endpoint gives each customer's main
reasons, and each model version logs its feature importance in MLflow. The
interesting part was that shap's tree explainer gave wrong values for
scikit-learn's native categorical splits, with no warning: gender came out as
the most important feature. I caught it because SHAP values must add up to
the model's output, and they were off by almost two log-odds. I confirmed
with the exact model-agnostic explainer, measured that the model loses
nothing without native splits, switched, and made the additivity check run
on every request, so a wrong explanation is an error rather than an answer."
