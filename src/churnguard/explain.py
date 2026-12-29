"""
Why the model predicts what it predicts: SHAP values.

For one customer, the SHAP value of a feature is how much it moves the
model's score away from the score of an average customer. Scores are in
log-odds, where contributions add up exactly: the average customer's score
plus every feature's value gives the customer's score, and the probability
follows from it. A positive value raises the risk of leaving.

The values come from shap's TreeExplainer, which is exact and fast (under a
millisecond per customer) for tree models with numeric splits. It gives wrong
values, without any warning, for scikit-learn's native categorical splits,
which is why the model encodes categories as numbers (decision 0022). Every
call therefore checks that the values add up to the model's own score, and
fails rather than return a wrong explanation.
"""

import threading

import numpy as np
import pandas as pd
import shap
from matplotlib.figure import Figure

# Contributions and scores are float64; a correct explanation adds up to
# about 1e-14, a wrong one is off by tenths
ADDITIVITY_TOLERANCE = 1e-6


class ExplanationError(RuntimeError):
    """The SHAP values do not add up to the model's score."""


class Explainer:
    """SHAP values of a fitted model (TunedThresholdClassifierCV around gradient boosting)."""

    def __init__(self, model) -> None:
        self.model = model
        self.trees = model.estimator_
        categorical = getattr(self.trees, "is_categorical_", None)
        if categorical is not None and categorical.any():
            raise ExplanationError(
                "This model splits categories natively, which SHAP cannot explain exactly; "
                "models trained since decision 0022 can be explained"
            )
        self._explainer = shap.TreeExplainer(self.trees)

    @property
    def base_value(self) -> float:
        """Score of an average customer, in log-odds."""
        return float(np.ravel(self._explainer.expected_value)[0])

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """One row per customer, one column per feature: SHAP values in log-odds."""
        X = X[list(self.model.feature_names_in_)]
        values = self._explainer.shap_values(X, check_additivity=False)
        error = np.abs(self.base_value + values.sum(axis=1) - self.trees.decision_function(X)).max()
        if error > ADDITIVITY_TOLERANCE:
            raise ExplanationError(f"SHAP values are off the model's score by up to {error:.3g}")
        return pd.DataFrame(values, index=X.index, columns=X.columns)

    def importance(self, X: pd.DataFrame) -> dict[str, float]:
        """Mean absolute SHAP value of each feature, largest first."""
        mean = self.contributions(X).abs().mean().sort_values(ascending=False)
        return {name: round(float(value), 4) for name, value in mean.items()}


class ExplainerCache:
    """The champion's explainer, rebuilt only when the champion changes."""

    def __init__(self) -> None:
        self._version: int | None = None
        self._explainer: Explainer | None = None
        self._lock = threading.Lock()

    def get(self, current) -> Explainer:
        """The explainer of a ModelVersion from the registry."""
        with self._lock:
            if self._version != current.version:
                self._explainer, self._version = Explainer(current.model), current.version
            return self._explainer


def importance_figure(importance: dict[str, float]) -> Figure:
    """Horizontal bars of the mean absolute SHAP values, largest at the top."""
    names, values = list(importance)[::-1], list(importance.values())[::-1]
    figure = Figure(figsize=(6, 0.35 * len(names) + 1), layout="constrained")
    axes = figure.subplots()
    bars = axes.barh(names, values, color="#2a78d8", height=0.6)
    axes.bar_label(bars, fmt="%.3f", padding=3, fontsize=8, color="#444444")
    axes.set_xlabel("Mean |SHAP value| on the test data (log-odds)")
    axes.set_title("What drives the model's predictions", loc="left", fontsize=10)
    axes.spines[["top", "right"]].set_visible(False)
    axes.margins(x=0.15)
    return figure
