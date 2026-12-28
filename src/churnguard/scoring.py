"""
Scoring: measure a saved model on labelled data.
"""

import logging
from pathlib import Path

import pandas as pd
from sklearn import metrics

from churnguard.artifacts import load_model, write_score
from churnguard.preprocessing import TARGET_COLUMN, clean_dataset, split_features_target

logger = logging.getLogger(__name__)


def classification_metrics(y_true: pd.Series, y_pred) -> dict[str, float]:
    """Accuracy, precision, recall and F1, rounded for logging."""
    return {
        "accuracy": round(metrics.accuracy_score(y_true, y_pred), 4),
        "precision": round(metrics.precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(metrics.recall_score(y_true, y_pred), 4),
        "f1": round(metrics.f1_score(y_true, y_pred), 4),
    }


def score(model_dir: Path, data: Path | pd.DataFrame, score_dir: Path | None = None) -> float:
    """
    Calculate the F1 score of the model in model_dir on data_file.

    Args:
        model_dir: Folder containing the model to score.
        data: CSV file, or DataFrame, with features and the 'Exited'
            target. Raw or already cleaned data both work.
        score_dir: If given, the score is written there as latestscore.txt.

    Returns:
        The F1 score.
    """
    label = "the new data" if isinstance(data, pd.DataFrame) else data
    df = data if isinstance(data, pd.DataFrame) else pd.read_csv(data)
    X, y = split_features_target(clean_dataset(df))
    if y is None:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in {label}")

    f1 = metrics.f1_score(y, load_model(model_dir).predict(X))
    logger.info("F1 of the model in %s on %s: %.4f", model_dir, label, f1)

    if score_dir is not None:
        path = write_score(f1, score_dir)
        logger.info("Score written to %s", path)
    return f1
