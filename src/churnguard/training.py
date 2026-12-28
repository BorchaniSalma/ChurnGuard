"""
Training: fit the churn model on the ingested data.

The model is a scikit-learn estimator wrapped in TunedThresholdClassifierCV:
cross-validation chooses the probability above which a customer is predicted
to leave, maximising F1, instead of the default 0.5.
"""

import logging
from pathlib import Path

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churnguard.artifacts import save_model, save_profile
from churnguard.config import ModelSettings
from churnguard.drift import build_profile, monitored_columns
from churnguard.preprocessing import split_features_target

logger = logging.getLogger(__name__)

CATEGORICAL_FEATURES = ["Geography", "Gender"]


def build_estimator(m: ModelSettings) -> ClassifierMixin:
    """The classifier itself, before threshold tuning."""
    if m.kind == "gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=m.learning_rate,
            max_iter=m.max_iter,
            max_leaf_nodes=m.max_leaf_nodes,
            min_samples_leaf=m.min_samples_leaf,
            l2_regularization=m.l2_regularization,
            categorical_features=CATEGORICAL_FEATURES,  # handled natively, no one-hot needed
            random_state=m.random_state,
        )
    # A linear model needs one-hot categories and features on the same scale
    preprocess = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)],
        remainder=StandardScaler(),
    )
    return make_pipeline(preprocess, LogisticRegression(C=m.C, max_iter=1000))


def build_model(m: ModelSettings | None = None) -> TunedThresholdClassifierCV:
    """The estimator with a decision threshold chosen by cross-validation to maximise F1."""
    m = m or ModelSettings()
    return TunedThresholdClassifierCV(
        build_estimator(m),
        scoring="f1",
        cv=StratifiedKFold(m.threshold_folds, shuffle=True, random_state=m.random_state),
    )


def train(data_file: Path, model_dir: Path, model_settings: ModelSettings | None = None) -> Path:
    """
    Train the model on all of data_file and save it in model_dir, with the
    profile of its training data (used to detect data drift, see drift.py).

    The cross-validated F1 at the chosen threshold is logged; the model is
    scored on the separate test data by scoring.score.

    Args:
        data_file: Cleaned training data (finaldata.csv).
        model_dir: Folder where the model is saved.
        model_settings: Model and hyperparameters; scikit-learn defaults if omitted.

    Returns:
        Path of the saved model.
    """
    data = pd.read_csv(data_file)
    X, y = split_features_target(data)

    model = build_model(model_settings).fit(X, y)
    logger.info(
        "Trained on %d customers; threshold %.2f, cross-validated F1 %.4f",
        len(X),
        model.best_threshold_,
        model.best_score_,
    )

    path = save_model(model, model_dir)
    save_profile(build_profile(monitored_columns(data)), model_dir)
    logger.info("Model saved to %s", path)
    return path
