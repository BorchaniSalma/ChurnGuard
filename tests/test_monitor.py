import pandas as pd
import pytest

from churnguard.artifacts import read_ingested_record, read_score
from churnguard.monitor import Outcome, drift_detected, run_once
from churnguard.scoring import score
from tests.conftest import REFERENCE_DATA


def test_drift_detected():
    assert drift_detected(deployed_score=0.6, new_score=0.5)
    assert not drift_detected(deployed_score=0.6, new_score=0.6)
    assert not drift_detected(deployed_score=0.6, new_score=0.7)
    assert not drift_detected(deployed_score=0.6, new_score=0.56, tolerance=0.05)
    assert drift_detected(deployed_score=0.6, new_score=0.54, tolerance=0.05)


def test_no_new_data(deployed):
    assert run_once(deployed).outcome is Outcome.NO_NEW_DATA


def test_a_normal_batch_is_checked_once_and_kept(deployed):
    s = deployed
    # Customers the model has not seen, from the same population
    pd.read_csv(REFERENCE_DATA / "train2.csv").head(1500).to_csv(s.source_dir / "batch_2.csv", index=False)
    model = (s.production_dir / "bettertrainedmodel.pkl").read_bytes()

    result = run_once(s)

    assert result.outcome is Outcome.NO_DRIFT, result
    assert result.drifted_columns == []
    assert max(result.psi.values()) < s.psi_threshold
    assert (s.production_dir / "bettertrainedmodel.pkl").read_bytes() == model
    # Recorded as checked: the next run does not look at it again
    assert read_ingested_record(s.production_dir / "checkedfiles.txt") == {"batch_2.csv"}
    assert run_once(s).outcome is Outcome.NO_NEW_DATA


def test_drift_retrains_and_deploys_the_new_model_with_its_own_score(deployed):
    s = deployed
    old_model = (s.production_dir / "bettertrainedmodel.pkl").read_bytes()

    # A batch where the labels of half the customers flipped: many more of
    # them leave, which is drift in the target (label drift).
    batch = pd.read_csv(s.test_data).sample(1000, random_state=1)
    flipped = batch.index[:500]
    batch.loc[flipped, "Exited"] = 1 - batch.loc[flipped, "Exited"]
    batch.to_csv(s.source_dir / "batch_2.csv", index=False)

    result = run_once(s)

    assert result.outcome is Outcome.REDEPLOYED
    assert result.new_files == ["batch_2.csv"]
    assert "Exited" in result.drifted_columns
    assert (s.production_dir / "bettertrainedmodel.pkl").read_bytes() != old_model
    assert read_ingested_record(s.production_dir / "ingestedfiles.txt") == {"train1.csv", "batch_2.csv"}
    # Regression test: the recorded score is the score of the deployed model,
    # not of the model it replaced.
    assert read_score(s.production_dir) == pytest.approx(score(s.production_dir, s.test_data))
    assert result.new_model_f1 == pytest.approx(read_score(s.production_dir))
    assert (s.model_dir / "confusionmatrix.png").exists()
    assert (s.production_dir / "reference_profile.json").exists()
