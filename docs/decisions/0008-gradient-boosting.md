# 0008. Gradient boosting from scikit-learn, not LightGBM

**Status:** accepted (step 3); native categorical splits replaced by integer codes in [0022](0022-shap-explanations.md) (step 11)

## Context

The v1 model, a logistic regression on unscaled features with countries as
codes 0, 1, 2, found 27 of the 393 customers who left. The roadmap planned to
compare it with LightGBM.

## Decision

Use scikit-learn's `HistGradientBoostingClassifier`, with country and gender as
native categorical features. Keep a logistic regression with one-hot encoding
and scaling as a baseline (`model.kind = "logistic_regression"`).

The choice comes from 5-fold cross-validation on the training data
(`churnguard compare`):

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| v1 | 0.663 | 0.319 |
| Logistic regression, one-hot + scaling | 0.762 | 0.466 |
| Random forest | 0.852 | 0.680 |
| scikit-learn gradient boosting | 0.856 | 0.690 |
| LightGBM | 0.856 | 0.689 |

## Alternatives

- **LightGBM or XGBoost:** the same results here, at the cost of another
  compiled dependency (and an OpenMP library) to install, scan and update.
  On a larger dataset, their speed and features could make the difference.
- **Logistic regression:** easier to explain, but clearly behind on this data.
  It stays available, and SHAP (phase 2) will explain the boosting model.

## Consequences

- No new dependency for the model; it is one scikit-learn object, pickled with
  the threshold.
- The same comparison runs again with `churnguard compare`.
