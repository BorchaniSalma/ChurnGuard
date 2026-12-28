"""
Training: fit the churn model, and register it as a challenger.

The model is a scikit-learn estimator wrapped in TunedThresholdClassifierCV:
cross-validation chooses the probability above which a customer is predicted
to leave, maximising F1, instead of the default 0.5.
"""

import hashlib
import logging

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churnguard.artifacts import INGESTED_RECORD, MERGED_DATA, read_record
from churnguard.config import ModelSettings, Settings
from churnguard.drift import build_profile, monitored_columns
from churnguard.preprocessing import split_features_target
from churnguard.registry import Registry
from churnguard.reporting import confusion_matrix_figure
from churnguard.scoring import evaluate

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


def train(data: pd.DataFrame, model_settings: ModelSettings | None = None) -> TunedThresholdClassifierCV:
    """Fit the model on all of the cleaned data."""
    X, y = split_features_target(data)
    model = build_model(model_settings).fit(X, y)
    logger.info(
        "Trained on %d customers; threshold %.2f, cross-validated F1 %.4f",
        len(X),
        model.best_threshold_,
        model.best_score_,
    )
    return model


def train_candidate(settings: Settings, registry: Registry) -> int:
    """
    Train on the ingested data, score on the test data, and register the
    result as the challenger, with everything needed to judge and trace it:
    hyperparameters, cross-validated and test metrics, the training-data
    profile (for drift), the source files, a hash of the data, and the
    confusion matrix.

    Returns:
        The new version number. It is not promoted: see promotion.py.
    """
    s = settings
    data_file = s.ingested_dir / MERGED_DATA
    data = pd.read_csv(data_file)
    model = train(data, s.model)
    test_metrics = evaluate(model, s.test_data)
    logger.info("Test metrics: %s", test_metrics)

    X, _ = split_features_target(data)
    return registry.register(
        model,
        params=s.model.model_dump() | {"training_rows": len(data)},
        metrics={
            "cv_f1": model.best_score_,
            "threshold": model.best_threshold_,
            **{f"test_{name}": value for name, value in test_metrics.items()},
        },
        profile=build_profile(monitored_columns(data)),
        trained_on=read_record(s.ingested_dir / INGESTED_RECORD),
        input_example=X.head(5),
        figures={"confusion_matrix.png": confusion_matrix_figure(model, s.test_data)},
        tags={"data_sha256": hashlib.sha256(data_file.read_bytes()).hexdigest()},
    )
