import copy
import json

from typer.testing import CliRunner

from churnguard.cli import app
from churnguard.config import Settings, get_settings
from churnguard.quality import as_markdown, judge
from tests.conftest import FAST_MODEL, REFERENCE_DATA

runner = CliRunner()

BASELINE = {
    "metrics": {"f1": 0.65, "pr_auc": 0.71, "roc_auc": 0.87, "brier": 0.10, "precision": 0.62, "recall": 0.68},
    "recall_by_group": {
        "Gender": {"Female": 0.72, "Male": 0.63},
        "Geography": {"France": 0.60, "Germany": 0.77, "Spain": 0.65},
    },
}


def changed(f1=None, pr_auc=None, **recalls):
    """The baseline with some measures changed, as a change of code could."""
    current = copy.deepcopy(BASELINE)
    if f1 is not None:
        current["metrics"]["f1"] = f1
    if pr_auc is not None:
        current["metrics"]["pr_auc"] = pr_auc
    for group, value in recalls.items():
        column = "Gender" if group in ("Female", "Male") else "Geography"
        current["recall_by_group"][column][group] = value
    return current


def test_the_quality_gate_uses_the_promotion_rules():
    settings = Settings()
    assert judge(BASELINE, BASELINE, settings).promote
    assert judge(changed(f1=0.63), BASELINE, settings).promote  # within the tolerance of 0.03
    assert judge(changed(f1=0.70), BASELINE, settings).promote  # better

    worse = judge(changed(f1=0.60), BASELINE, settings)
    assert not worse.promote and "worse on test data" in worse.reason

    # Under-trained: the tuned threshold saves the F1, not the PR-AUC
    weaker = judge(changed(f1=0.64, pr_auc=0.66), BASELINE, settings)
    assert not weaker.promote and "worse on test data (PR-AUC)" in weaker.reason
    assert judge(changed(pr_auc=0.695), BASELINE, settings).promote  # within 0.02

    unfair = judge(changed(Spain=0.40), BASELINE, settings)  # the gap by country 0.17 becomes 0.37
    assert not unfair.promote and "less fair by Geography" in unfair.reason


def test_the_summary_shows_every_measure_and_the_verdict():
    current = changed(f1=0.60)
    table = as_markdown(current, BASELINE, judge(current, BASELINE, Settings()))

    assert "**fails**" in table
    assert "| f1 | 0.6500 | 0.6000 | -0.0500 | yes |" in table
    assert "| pr_auc | 0.7100 | 0.7100 | +0.0000 | yes |" in table
    assert "| roc_auc | 0.8700 | 0.8700 | +0.0000 |  |" in table
    assert "| recall gap by Geography | 0.1700 | 0.1700 | +0.0000 | yes |" in table


def test_cli_records_a_baseline_then_judges_against_it(workspace, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # the baseline file is written in the current folder
    monkeypatch.setenv("CHURNGUARD_TEST_DATA", str(workspace.test_data))
    monkeypatch.setenv("CHURNGUARD_MODEL__MAX_ITER", str(FAST_MODEL.max_iter))
    monkeypatch.setenv("CHURNGUARD_MODEL__THRESHOLD_FOLDS", str(FAST_MODEL.threshold_folds))
    reference = ["--reference", str(REFERENCE_DATA / "train2.csv")]
    get_settings.cache_clear()

    recorded = runner.invoke(app, ["quality", "--update", *reference])
    same = runner.invoke(app, ["quality", "--summary", str(tmp_path / "summary.md"), *reference])
    monkeypatch.setenv("CHURNGUARD_MODEL__MAX_ITER", "2")  # a change that leaves the model under-trained
    get_settings.cache_clear()
    worse = runner.invoke(app, ["quality", *reference])
    get_settings.cache_clear()

    assert recorded.exit_code == 0, recorded.output
    baseline = json.loads((tmp_path / "quality-baseline.json").read_text())
    assert set(baseline["recall_by_group"]) == {"Gender", "Geography"}
    assert same.exit_code == 0, same.output
    assert "passes the promotion gate" in (tmp_path / "summary.md").read_text()
    assert worse.exit_code == 1, worse.output
    assert "**fails**" in worse.output
