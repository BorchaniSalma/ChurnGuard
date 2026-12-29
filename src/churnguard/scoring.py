"""
Scoring: measure a model on labelled data.
"""

import logging
from pathlib import Path

import pandas as pd
from sklearn import metrics

from churnguard.preprocessing import TARGET_COLUMN, clean_dataset, split_features_target

logger = logging.getLogger(__name__)


def classification_metrics(y_true: pd.Series, y_pred, y_proba=None) -> dict[str, float]:
    """
    Accuracy, precision, recall and F1 of the predictions, rounded.

    With predicted probabilities, also the threshold-free measures: ROC-AUC,
    PR-AUC (average precision, more telling when few customers leave) and the
    Brier score (how good the probabilities are; lower is better).
    """
    result = {
        "accuracy": metrics.accuracy_score(y_true, y_pred),
        "precision": metrics.precision_score(y_true, y_pred, zero_division=0),
        "recall": metrics.recall_score(y_true, y_pred),
        "f1": metrics.f1_score(y_true, y_pred),
    }
    if y_proba is not None:
        result |= {
            "roc_auc": metrics.roc_auc_score(y_true, y_proba),
            "pr_auc": metrics.average_precision_score(y_true, y_proba),
            "brier": metrics.brier_score_loss(y_true, y_proba),
        }
    return {name: round(float(value), 4) for name, value in result.items()}


def labelled(data: Path | pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features and target of labelled data (a CSV file or a DataFrame, raw or cleaned)."""
    df = data if isinstance(data, pd.DataFrame) else pd.read_csv(data)
    X, y = split_features_target(clean_dataset(df))
    if y is None:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found")
    return X, y


def score(model, data: Path | pd.DataFrame) -> float:
    """F1 score of a model on labelled data (a CSV file or a DataFrame, raw or cleaned)."""
    X, y = labelled(data)
    return float(metrics.f1_score(y, model.predict(X)))


def evaluate(model, data: Path | pd.DataFrame) -> dict[str, float]:
    """All classification metrics of a model on labelled data."""
    X, y = labelled(data)
    return classification_metrics(y, model.predict(X), model.predict_proba(X)[:, 1])
