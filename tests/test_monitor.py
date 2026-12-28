import pandas as pd
import pytest

from churnguard.artifacts import read_ingested_record, read_score
from churnguard.monitor import Outcome, drift_detected, run_once
from churnguard.scoring import score


def test_drift_detected():
    assert drift_detected(deployed_score=0.6, new_score=0.5)
    assert not drift_detected(deployed_score=0.6, new_score=0.6)
    assert not drift_detected(deployed_score=0.6, new_score=0.7)


def test_no_new_data(deployed):
    assert run_once(deployed) is Outcome.NO_NEW_DATA


def test_drift_retrains_and_deploys_the_new_model_with_its_own_score(deployed):
    s = deployed
    old_model = (s.production_dir / "bettertrainedmodel.pkl").read_bytes()

    # A batch where the labels of half the customers flipped: the deployed
    # model gets worse on it, which is model drift.
    batch = pd.read_csv(s.test_data).sample(1000, random_state=1)
    flipped = batch.index[:500]
    batch.loc[flipped, "Exited"] = 1 - batch.loc[flipped, "Exited"]
    batch.to_csv(s.source_dir / "batch_2.csv", index=False)

    assert run_once(s) is Outcome.REDEPLOYED

    assert (s.production_dir / "bettertrainedmodel.pkl").read_bytes() != old_model
    assert read_ingested_record(s.production_dir / "ingestedfiles.txt") == {"train1.csv", "batch_2.csv"}
    # Regression test: the recorded score is the score of the deployed model,
    # not of the model it replaced.
    assert read_score(s.production_dir) == pytest.approx(score(s.production_dir, s.test_data))
    assert (s.model_dir / "confusionmatrix.png").exists()
