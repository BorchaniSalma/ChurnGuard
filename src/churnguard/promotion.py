"""
The promotion gate: a challenger becomes champion only if it is not worse.

The challenger and the champion are scored on the same customers, and the
challenger is promoted unless its F1 is more than a tolerance below the
champion's on any of them:

- the fixed test data, so that a new model never forgets the customers the
  first one was judged on;
- when the loop retrained on new data, the new customers held out from
  training (see holdout.py), so that the gate sees the population as it is
  now, not only as it was.

Each tolerance is two standard deviations of the F1 difference between two
equally good models on that data: 0.03 on the 2000 test customers (they differ
by up to 0.03 from the random seed alone), 0.045 on 300 new customers (sd
0.022), where F1 is noisier. It absorbs that noise while blocking real
regressions (in step 1, a retrained model with F1 0.083 replaced one with
0.119).

It is also rejected if it is less fair: if, on the test data, the gap between
the best and the worst group's recall, by gender or by country, is wider than
the champion's by more than a tolerance (see fairness.py).

The decision and its reason, and the recall of each group, are recorded on the
version in the registry.
"""

import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd

from churnguard.fairness import SENSITIVE_COLUMNS, FairnessCheck, check, recall_by_group
from churnguard.registry import CHAMPION, Registry
from churnguard.scoring import score

logger = logging.getLogger(__name__)

TEST_DATA = "test data"
NEW_CUSTOMERS = "new customers"


@dataclass(frozen=True)
class Comparison:
    """Both models scored on the same customers."""

    data: str
    rows: int
    challenger_f1: float
    champion_f1: float | None
    tolerance: float
    measure: str = "F1"  # the continuous-integration gate also compares PR-AUC (quality.py)

    @property
    def label(self) -> str:
        return self.data if self.measure == "F1" else f"{self.data} ({self.measure})"

    @property
    def worse(self) -> bool:
        return self.champion_f1 is not None and self.challenger_f1 < self.champion_f1 - self.tolerance

    def __str__(self) -> str:
        if self.champion_f1 is None:
            return f"on {self.data} ({self.rows}), challenger {self.measure} {self.challenger_f1:.3f}, no champion"
        return (
            f"on {self.data} ({self.rows}), challenger {self.measure} {self.challenger_f1:.3f} "
            f"vs champion {self.champion_f1:.3f}, tolerance {self.tolerance}"
        )


@dataclass(frozen=True)
class GateDecision:
    promote: bool
    reason: str
    comparisons: list[Comparison] = field(default_factory=list)
    fairness: list[FairnessCheck] = field(default_factory=list)

    def f1(self, data: str = TEST_DATA, model: str = "challenger") -> float | None:
        """F1 of the challenger or the champion on one of the compared data sets."""
        found = next((c for c in self.comparisons if c.data == data), None)
        return getattr(found, f"{model}_f1") if found else None


def gate(comparisons: list[Comparison], fairness: list[FairnessCheck] | None = None) -> GateDecision:
    """
    Promote unless the challenger is worse, beyond the tolerance, on any data
    set, or less fair, beyond the tolerance, by any sensitive column.
    """
    fairness = fairness or []
    if all(c.champion_f1 is None for c in comparisons):
        return GateDecision(True, "no champion yet", comparisons, fairness)
    detail = "; ".join(map(str, [*comparisons, *fairness]))
    problems = []
    if worse := [c.label for c in comparisons if c.worse]:
        problems.append(f"worse on {' and '.join(worse)}")
    if less_fair := [f.column for f in fairness if f.worse]:
        problems.append(f"less fair by {' and '.join(less_fair)}")
    if problems:
        return GateDecision(False, f"rejected, {', '.join(problems)}: {detail}", comparisons, fairness)
    return GateDecision(True, f"promoted: {detail}", comparisons, fairness)


def _compare(data: str, frame_or_file, challenger, champion, tolerance: float) -> Comparison:
    rows = len(frame_or_file) if isinstance(frame_or_file, pd.DataFrame) else len(pd.read_csv(frame_or_file))
    champion_f1 = score(champion, frame_or_file) if champion else None
    return Comparison(data, rows, score(challenger, frame_or_file), champion_f1, tolerance)


def evaluate_and_promote(
    registry: Registry,
    version: int,
    test_data: Path,
    tolerance: float,
    force: bool = False,
    new_customers: pd.DataFrame | None = None,
    new_customers_tolerance: float = 0.045,
    fairness_tolerance: float = 0.06,
) -> GateDecision:
    """
    Score a challenger and the champion on test_data (and on new_customers,
    if given), compare their recall by group on test_data, and promote the
    challenger if the gate allows it (or if force is set).

    Returns:
        The decision, which is also recorded as the version's "gate" tag.
    """
    champion_version = registry.version_of(CHAMPION)
    challenger = registry.load(version).model
    if champion_version == version:
        f1 = score(challenger, test_data)
        return GateDecision(False, "already the champion", [Comparison(TEST_DATA, 0, f1, f1, tolerance)])

    champion = registry.load(champion_version).model if champion_version else None
    comparisons = [_compare(TEST_DATA, test_data, challenger, champion, tolerance)]
    if new_customers is not None:
        comparisons.insert(0, _compare(NEW_CUSTOMERS, new_customers, challenger, champion, new_customers_tolerance))
    challenger_recall = recall_by_group(challenger, test_data)
    champion_recall = recall_by_group(champion, test_data) if champion else None
    fairness = [check(c, challenger_recall, champion_recall, fairness_tolerance) for c in SENSITIVE_COLUMNS]
    decision = gate(comparisons, fairness)
    if force and not decision.promote:
        decision = replace(decision, promote=True, reason=f"forced, {decision.reason}")

    if decision.promote:
        registry.promote(version)
    registry.tag(version, "gate", decision.reason)
    registry.tag(version, "recall_by_group", json.dumps(challenger_recall))
    logger.info("Version %d %s", version, decision.reason)
    return decision
