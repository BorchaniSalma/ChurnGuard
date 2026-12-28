"""
Training: fit the churn model on the ingested data.
"""

import logging
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from churnguard.artifacts import save_model
from churnguard.preprocessing import split_features_target
from churnguard.scoring import classification_metrics

logger = logging.getLogger(__name__)


def build_model() -> LogisticRegression:
    """The model to train. Same settings as the original project."""
    return LogisticRegression(C=1.0, max_iter=100, random_state=0, solver="liblinear")


def train(data_file: Path, model_dir: Path) -> Path:
    """
    Train the model on data_file and save it in model_dir.

    20% of the data is held out to log validation metrics; the model is
    scored on the separate test data by scoring.score.

    Args:
        data_file: Cleaned training data (finaldata.csv).
        model_dir: Folder where the model is saved.

    Returns:
        Path of the saved model.
    """
    X, y = split_features_target(pd.read_csv(data_file))
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=0)

    model = build_model().fit(X_train, y_train)
    logger.info("Training metrics: %s", classification_metrics(y_train, model.predict(X_train)))
    logger.info("Validation metrics: %s", classification_metrics(y_val, model.predict(X_val)))

    path = save_model(model, model_dir)
    logger.info("Model saved to %s", path)
    return path
