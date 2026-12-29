# 0022. SHAP explanations, and categories split as numbers so they are exact

**Status:** accepted (step 11); changes part of [0008](0008-gradient-boosting.md)

## Context

The API said who would leave, never why. A retention team needs the reasons
(a customer with three products is a different conversation from a customer
who stopped using the account), and a reviewer needs to see what the model
relies on.

## Decision

- **SHAP values** with shap's TreeExplainer: exact for trees, 135 ms for
  1,000 customers. In log-odds, where they add up: the average customer's
  score plus each feature's contribution gives the customer's score.
- **`POST /explain`:** the same request as `/predict`; for each customer the
  probability, the decision and the largest contributions, with the
  customer's value as sent and whether it raises or lowers the risk.
- **Each version records its feature importance** (mean absolute SHAP value
  on the test data) in MLflow, as `feature_importance.json` and a chart.
- **Categories are split as numbers.** shap's TreeExplainer reads scikit-learn's
  native categorical splits wrongly, without a warning: on the champion, the
  values were off the model's score by up to 1.9 log-odds, and gender came
  out as the most important feature (0.875) instead of the fifth (0.204,
  checked with shap's exact model-agnostic explainer). The model now keeps
  categories as integer codes and splits them like numbers. It scores the
  same: over five seeds, F1 0.640 vs 0.639, PR-AUC 0.706 for both, ROC-AUC
  0.872 vs 0.873. With numeric splits, TreeExplainer adds up to 1e-14.
- **Every explanation is checked** to add up to the model's score (within
  1e-6) before it is returned, and a model with native categorical splits is
  refused: the API answers 409 with the reason rather than wrong reasons.

## Alternatives

- **Keep native splits, use the exact model-agnostic explainer:** correct,
  but 0.2 s per customer (200 s for a full request) against 0.135 ms.
- **Write a TreeSHAP that understands categorical splits:** the right fix
  belongs in shap, not here.
- **scikit-learn's permutation importance:** global only, no reason per
  customer.
- **LIME:** approximate, and its explanations change from run to run.

## Consequences

- A champion trained before this step cannot be explained: `/explain` answers
  409 until the next retrain is promoted (`churnguard train` then
  `churnguard promote`, or the loop after drift).
- SHAP values describe the model, not the world: that a feature raises the
  risk says what the model learnt, not that changing it would keep the
  customer.
- Log-odds are exact but not intuitive; the API says so in its schema, and
  the `effect` field gives the direction in words.
