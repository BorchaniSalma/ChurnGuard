"""
The quality gate of continuous integration: a change must not make the model worse.

The model is trained from the code and settings of the change, on the
reference data, and measured on the test data. The result is judged against
quality-baseline.json, the measures of the model trained from the main
branch, with the promotion gate's own rules and tolerances: the change's model
is the challenger, the baseline the champion. F1 may not drop by more than
promotion_tolerance, and the recall gap between groups, by gender or by
country, may not widen by more than fairness_tolerance.

PR-AUC is judged too (quality_pr_auc_tolerance), which the promotion gate
does not do: the threshold is tuned for F1, so a weaker model can keep most
of its F1 by choosing another threshold (trained for 2 rounds instead of
117 on part of the data, F1 fell by 0.009 and PR-AUC by 0.055). PR-AUC does
not depend on the threshold. The other measures are reported, not judged.

Training is deterministic (fixed seeds), so on the same code and libraries
the measures repeat exactly; the tolerances absorb what any change of code
or library can move, like a new seed would.

A change that improves the model on purpose updates the baseline
(`churnguard quality --update`), so that the new measures show in its diff.
"""

import json
from pathlib import Path

import pandas as pd
import sklearn

from churnguard.config import Settings
from churnguard.fairness import SENSITIVE_COLUMNS, check, recall_by_group
from churnguard.preprocessing import clean_dataset
from churnguard.promotion import TEST_DATA, Comparison, GateDecision, gate
from churnguard.scoring import evaluate
from churnguard.training import train

BASELINE_FILE = Path("quality-baseline.json")
REPORTED = ("f1", "pr_auc", "roc_auc", "brier", "precision", "recall")
JUDGED = ("f1", "pr_auc")


def measure(settings: Settings, reference: list[Path]) -> dict:
    """Train on the reference data with the current settings and measure on the test data."""
    model = train(clean_dataset([pd.read_csv(path) for path in reference]), settings.model)
    metrics = evaluate(model, settings.test_data)
    return {
        "metrics": {name: metrics[name] for name in REPORTED},
        "threshold": round(float(model.best_threshold_), 4),
        "recall_by_group": recall_by_group(model, settings.test_data),
        "trained_on": [path.as_posix() for path in reference],
        "scikit_learn": sklearn.__version__,
    }


def judge(current: dict, baseline: dict, settings: Settings) -> GateDecision:
    """The promotion gate, with the change's model as challenger and the baseline as champion."""
    rows = len(pd.read_csv(settings.test_data))
    f1 = Comparison(TEST_DATA, rows, current["metrics"]["f1"], baseline["metrics"]["f1"], settings.promotion_tolerance)
    pr_auc = Comparison(
        TEST_DATA,
        rows,
        current["metrics"]["pr_auc"],
        baseline["metrics"]["pr_auc"],
        settings.quality_pr_auc_tolerance,
        measure="PR-AUC",
    )
    fairness = [
        check(column, current["recall_by_group"], baseline["recall_by_group"], settings.fairness_tolerance)
        for column in SENSITIVE_COLUMNS
    ]
    return gate([f1, pr_auc], fairness)


def as_markdown(current: dict, baseline: dict, decision: GateDecision) -> str:
    """A table of the measures, for the CI job summary."""
    verdict = "passes" if decision.promote else "**fails**"
    lines = [
        "## Model quality",
        "",
        f"The model trained from this change {verdict} the promotion gate against `{BASELINE_FILE}`.",
        "",
        "| Measure | Baseline | This change | Difference | Judged |",
        "|---|---|---|---|---|",
    ]
    for name in REPORTED:
        before, after = baseline["metrics"][name], current["metrics"][name]
        judged = "yes" if name in JUDGED else ""
        lines.append(f"| {name} | {before:.4f} | {after:.4f} | {after - before:+.4f} | {judged} |")
    for check_ in decision.fairness:
        lines.append(
            f"| recall gap by {check_.column} | {check_.champion_gap:.4f} | {check_.challenger_gap:.4f} "
            f"| {check_.challenger_gap - check_.champion_gap:+.4f} | yes |"
        )
    lines += ["", f"Gate: {decision.reason}"]
    if decision.promote and current["metrics"] != baseline["metrics"]:
        lines += ["", "The measures changed: if this is intended, `churnguard quality --update` records them."]
    return "\n".join(lines) + "\n"


def load_baseline(path: Path = BASELINE_FILE) -> dict:
    return json.loads(Path(path).read_text())


def save_baseline(measures: dict, path: Path = BASELINE_FILE) -> None:
    Path(path).write_text(json.dumps(measures, indent=2) + "\n")
