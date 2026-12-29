"""
Fairness: does the model find the customers who leave equally well in every group?

A customer the model misses gets no retention offer, so the measure is recall
(the share of leavers found) in each group, for gender and for country, and
the gap between the best and the worst group: fairlearn's equal opportunity
difference. Rates of predicted leavers are not compared: they should differ,
because the groups leave at different rates (a third of German customers,
a sixth of French ones).

The gate does not require a gap of zero: the first model already finds German
leavers better than French ones (recall 0.76 vs 0.56). It requires that a
challenger does not widen a gap by more than a tolerance, measured like the
F1 tolerances: two standard deviations of the change in gap between equally
good models (0.06, see decision 0021). It is checked on the test data only:
held-out new customers count about 30 German leavers, too few for a recall.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from fairlearn.metrics import MetricFrame
from sklearn.metrics import recall_score

from churnguard.preprocessing import CATEGORY_ORDER
from churnguard.scoring import labelled

SENSITIVE_COLUMNS = ("Gender", "Geography")


def _recall(y_true, y_pred) -> float:
    return recall_score(y_true, y_pred, zero_division=0)


def recall_by_group(model, data: Path | pd.DataFrame) -> dict[str, dict[str, float]]:
    """Recall of the model in each group of each sensitive column, by group name."""
    X, y = labelled(data)
    predicted = model.predict(X)
    result = {}
    for column in SENSITIVE_COLUMNS:
        names = dict(enumerate(CATEGORY_ORDER[column]))
        groups = X[column].map(names).fillna("unknown")
        by_group = MetricFrame(metrics=_recall, y_true=y, y_pred=predicted, sensitive_features=groups).by_group
        result[column] = {str(group): round(float(value), 4) for group, value in by_group.items()}
    return result


def gap(recalls: dict[str, float]) -> float:
    """The difference between the best and the worst group's recall."""
    return round(max(recalls.values()) - min(recalls.values()), 4)


@dataclass(frozen=True)
class FairnessCheck:
    """The recall gap of the challenger and of the champion for one sensitive column."""

    column: str
    challenger_recall: dict[str, float]
    champion_recall: dict[str, float] | None
    tolerance: float

    @property
    def challenger_gap(self) -> float:
        return gap(self.challenger_recall)

    @property
    def champion_gap(self) -> float | None:
        return gap(self.champion_recall) if self.champion_recall else None

    @property
    def worse(self) -> bool:
        return self.champion_gap is not None and self.challenger_gap > self.champion_gap + self.tolerance

    def __str__(self) -> str:
        groups = ", ".join(f"{name} {value:.2f}" for name, value in self.challenger_recall.items())
        text = f"recall gap by {self.column} {self.challenger_gap:.3f} ({groups})"
        if self.champion_gap is None:
            return text
        return f"{text} vs champion {self.champion_gap:.3f}, tolerance {self.tolerance}"


def check(column: str, challenger: dict, champion: dict | None, tolerance: float) -> FairnessCheck:
    """Compare the recall by group of both models for one column."""
    return FairnessCheck(column, challenger[column], champion[column] if champion else None, tolerance)
