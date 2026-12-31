import json

import pandas as pd
import pytest

from churnguard.artifacts import read_record
from churnguard.incidents import INCIDENT_FILE
from churnguard.monitor import Outcome, drift_detected, run_once
from churnguard.registry import CHAMPION
from churnguard.scoring import score
from churnguard.simulation import simulate_batches
from tests.conftest import REFERENCE_DATA


def test_drift_detected():
    assert drift_detected(deployed_score=0.6, new_score=0.5)
    assert not drift_detected(deployed_score=0.6, new_score=0.6)
    assert not drift_detected(deployed_score=0.6, new_score=0.7)
    assert not drift_detected(deployed_score=0.6, new_score=0.56, tolerance=0.05)
    assert drift_detected(deployed_score=0.6, new_score=0.54, tolerance=0.05)


def test_no_new_data(deployed, registry):
    result = run_once(deployed, registry)
    assert result.outcome is Outcome.NO_NEW_DATA
    assert result.champion_version == 1


def test_a_normal_batch_is_checked_once_and_kept(deployed, registry):
    s = deployed
    # Customers the model has not seen, from the same population
    pd.read_csv(REFERENCE_DATA / "train2.csv").head(1500).to_csv(s.source_dir / "batch_2.csv", index=False)

    result = run_once(s, registry)

    assert result.outcome is Outcome.NO_DRIFT, result
    assert result.drifted_columns == []
    assert max(result.psi.values()) < s.psi_threshold
    assert registry.version_of(CHAMPION) == 1
    assert read_record(s.ingested_dir / "checkedfiles.txt") == {"batch_2.csv"}
    assert run_once(s, registry).outcome is Outcome.NO_NEW_DATA


def test_drift_with_bad_labels_trains_a_challenger_that_the_gate_rejects(deployed, registry):
    s = deployed
    # A batch whose labels are all inverted, as if a broken feed had swapped
    # "left" and "stayed". The retrained model is worse, so it must not replace
    # the champion (in step 1, it would have been deployed).
    batch = pd.read_csv(REFERENCE_DATA / "train2.csv").head(2000)
    batch["Exited"] = 1 - batch["Exited"]
    batch.to_csv(s.source_dir / "batch_2.csv", index=False)

    result = run_once(s, registry)

    assert "Exited" in result.drifted_columns
    assert result.outcome is Outcome.REJECTED, result.gate_reason
    assert result.challenger_version == 2
    assert result.new_model_f1 < result.deployed_f1 - s.promotion_tolerance
    # On the held-out customers, whose labels are inverted too, the challenger
    # looks better: the test data is what catches it.
    assert "worse on test data" in result.gate_reason
    assert registry.version_of(CHAMPION) == 1
    # Recorded as checked, so the loop does not retrain on it every run
    assert run_once(s, registry).outcome is Outcome.NO_NEW_DATA


def test_drift_promotes_a_challenger_that_passes_the_gate(deployed, registry):
    s = deployed.model_copy(update={"promotion_tolerance": 1.0})  # any challenger passes
    simulate_batches(pd.read_csv(REFERENCE_DATA / "train2.csv"), s.source_dir, months=1, shock_month=1)

    result = run_once(s, registry)

    assert result.outcome is Outcome.PROMOTED
    assert "Balance" in result.drifted_columns
    incident = json.loads((result.report / INCIDENT_FILE).read_text())  # a note for the team, by rules here
    assert incident["severity"] in {"info", "warning"} and incident["source"] == "rules"
    champion = registry.load(CHAMPION)
    assert champion.version == result.challenger_version == 2
    assert champion.trained_on == {"train1.csv", "batch_2025_01.csv"}
    # Half of the new month was held out from training to judge both models
    params = registry.client.get_run(champion.run_id).data.params
    assert params["held_out_rows"] == "300"
    reference_rows = len(pd.read_csv(REFERENCE_DATA / "train1.csv").drop_duplicates())
    assert params["training_rows"] == str(reference_rows + 300)
    challenger_f1, champion_f1 = result.new_customers_f1
    assert champion.metrics["new_customers_f1"] == pytest.approx(challenger_f1, abs=1e-4)
    assert "on new customers (300)" in result.gate_reason
    # The champion's recorded score is its own (the step 1 bug, still covered)
    assert champion.metrics["test_f1"] == pytest.approx(score(champion.model, s.test_data), abs=1e-4)
