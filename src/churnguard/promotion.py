"""
The promotion gate: a challenger becomes champion only if it is not worse.

Both models are scored on the same test data. The challenger is promoted
unless its F1 is more than `tolerance` below the champion's. The tolerance
absorbs the noise between two equally good models (their F1 differs by up to
0.03 from the random seed alone), while blocking real regressions (in step 1, a retrained model with F1 0.083 replaced
one with 0.119). The decision and its reason are recorded on the version in
the registry.
"""

import logging
from dataclasses import dataclass, replace
from pathlib import Path

from churnguard.registry import CHAMPION, Registry
from churnguard.scoring import score

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GateDecision:
    promote: bool
    reason: str
    challenger_f1: float
    champion_f1: float | None = None


def gate(challenger_f1: float, champion_f1: float | None, tolerance: float) -> GateDecision:
    """Decide from the two test F1 scores."""
    if champion_f1 is None:
        return GateDecision(True, "no champion yet", challenger_f1)
    comparison = f"challenger F1 {challenger_f1:.3f}, champion F1 {champion_f1:.3f}, tolerance {tolerance}"
    if challenger_f1 < champion_f1 - tolerance:
        return GateDecision(False, f"rejected: {comparison}", challenger_f1, champion_f1)
    return GateDecision(True, f"promoted: {comparison}", challenger_f1, champion_f1)


def evaluate_and_promote(
    registry: Registry, version: int, test_data: Path, tolerance: float, force: bool = False
) -> GateDecision:
    """
    Score a challenger and the champion on test_data, and promote the
    challenger if the gate allows it (or if force is set).

    Returns:
        The decision, which is also recorded as the version's "gate" tag.
    """
    champion_version = registry.version_of(CHAMPION)
    challenger_f1 = score(registry.load(version).model, test_data)
    if champion_version == version:
        return GateDecision(False, "already the champion", challenger_f1, challenger_f1)

    champion_f1 = score(registry.load(champion_version).model, test_data) if champion_version else None
    decision = gate(challenger_f1, champion_f1, tolerance)
    if force and not decision.promote:
        decision = replace(decision, promote=True, reason=f"forced, {decision.reason}")

    if decision.promote:
        registry.promote(version)
    registry.tag(version, "gate", decision.reason)
    logger.info("Version %d %s", version, decision.reason)
    return decision
