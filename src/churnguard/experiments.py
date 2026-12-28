"""
Experiments: compare models and tune hyperparameters, with cross-validation.

These run on demand, not in the monitoring loop. Tuning suggests values for
the [model] table of churnguard.toml; a person reviews them and commits them,
and retraining then always uses those fixed values.

Every number here comes from cross-validation on the training data, so the
test data stays untouched until the final evaluation.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from churnguard.config import ModelSettings
from churnguard.preprocessing import split_features_target
from churnguard.scoring import classification_metrics
from churnguard.training import build_estimator, build_model

logger = logging.getLogger(__name__)


def candidates(model_settings: ModelSettings) -> dict:
    """The models compared by `churnguard compare`."""
    return {
        "v1: logistic regression on raw codes": LogisticRegression(solver="liblinear", random_state=0),
        "logistic regression, one-hot + scaling": build_model(ModelSettings(kind="logistic_regression")),
        "gradient boosting, default settings": build_model(ModelSettings()),
        "gradient boosting, settings in churnguard.toml": build_model(model_settings),
    }


def compare_models(data: pd.DataFrame, model_settings: ModelSettings, folds: int = 5) -> pd.DataFrame:
    """
    Cross-validated metrics of each candidate on cleaned data.

    Each model predicts at its own threshold: 0.5 for v1, the tuned one for
    the others.

    Returns:
        One row per model, with accuracy, precision, recall, F1, ROC-AUC,
        PR-AUC and Brier score.
    """
    X, y = split_features_target(data)
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=0).split(X, y))
    rows = {}
    for name, model in candidates(model_settings).items():
        predictions, probabilities = np.empty(len(y)), np.empty(len(y))
        for train_index, test_index in splits:
            fitted = clone(model).fit(X.iloc[train_index], y.iloc[train_index])
            predictions[test_index] = fitted.predict(X.iloc[test_index])
            probabilities[test_index] = fitted.predict_proba(X.iloc[test_index])[:, 1]
        rows[name] = classification_metrics(y, predictions, probabilities)
        logger.info("%s: %s", name, rows[name])
    return pd.DataFrame(rows).T


def tune(data: pd.DataFrame, trials: int = 40, folds: int = 5, seed: int = 0) -> dict:
    """
    Search gradient-boosting hyperparameters with Optuna.

    The objective is the cross-validated PR-AUC (average precision): it
    measures the ranking of customers by risk without depending on a
    threshold, and suits data where few customers leave. The threshold is
    chosen afterwards, when the model is trained.

    Returns:
        The best parameters, their PR-AUC, and the PR-AUC of the defaults.
    """
    import optuna  # in the "experiments" dependency group

    X, y = split_features_target(data)
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)

    def pr_auc(settings: ModelSettings) -> float:
        return cross_val_score(build_estimator(settings), X, y, cv=cv, scoring="average_precision").mean()

    def objective(trial: optuna.Trial) -> float:
        return pr_auc(
            ModelSettings(
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                max_iter=trial.suggest_int("max_iter", 50, 500),
                max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 8, 64, log=True),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 10, 200, log=True),
                l2_regularization=trial.suggest_float("l2_regularization", 1e-3, 10, log=True),
            )
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return {
        "best_params": study.best_params,
        "best_pr_auc": study.best_value,
        "default_pr_auc": pr_auc(ModelSettings()),
        "trials": trials,
        "folds": folds,
        "seed": seed,
    }


def as_toml(params: dict) -> str:
    """Format tuned parameters as a [model] table for churnguard.toml."""
    lines = ["[model]", 'kind = "gradient_boosting"']
    for name, value in params.items():
        lines.append(f"{name} = {round(value, 4) if isinstance(value, float) else value}")
    return "\n".join(lines)
