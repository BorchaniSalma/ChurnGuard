import json

import numpy as np
import pandas as pd

from churnguard.drift import build_profile, monitored_columns
from churnguard.fairness import FairnessCheck, gap, recall_by_group
from churnguard.preprocessing import clean_dataset, split_features_target
from churnguard.promotion import TEST_DATA, Comparison, evaluate_and_promote, gate
from churnguard.registry import CHAMPION, MODEL_NAME
from churnguard.training import train
from tests.conftest import FAST_MODEL, REFERENCE_DATA

FAIR = {"France": 0.60, "Germany": 0.75, "Spain": 0.62}


def by_country(challenger, champion=FAIR):
    return FairnessCheck("Geography", challenger, champion, tolerance=0.06)


def same_f1():
    return [Comparison(TEST_DATA, 2000, 0.65, 0.65, tolerance=0.03)]


class Oracle:
    """Predicts the truth, except that it misses every leaver of one country."""

    def __init__(self, truth: pd.Series, blind_to: int):
        self.truth, self.blind_to = truth, blind_to

    def predict(self, X):
        return np.where(X["Geography"] == self.blind_to, 0, self.truth.loc[X.index])


def test_recall_by_group_names_each_group():
    data = clean_dataset(pd.read_csv(REFERENCE_DATA / "train2.csv"))
    _, y = split_features_target(data)

    recalls = recall_by_group(Oracle(y, blind_to=2), data)  # 2 is Spain

    assert recalls["Geography"] == {"France": 1.0, "Germany": 1.0, "Spain": 0.0}
    assert recalls["Gender"].keys() == {"Female", "Male"}
    assert gap(recalls["Geography"]) == 1.0


def test_fairness_rules():
    # Within the tolerance: the gap 0.15 becomes 0.19
    assert not by_country({"France": 0.58, "Germany": 0.77, "Spain": 0.62}).worse
    # Narrower: fine
    assert not by_country({"France": 0.70, "Germany": 0.75, "Spain": 0.70}).worse
    # Spain falls behind: the gap 0.15 becomes 0.42
    assert by_country({"France": 0.60, "Germany": 0.75, "Spain": 0.33}).worse
    # Without a champion, nothing to compare with
    assert not by_country({"France": 0.0, "Germany": 1.0, "Spain": 0.5}, champion=None).worse


def test_the_gate_rejects_a_less_fair_model_with_the_same_f1():
    less_fair = by_country({"France": 0.60, "Germany": 0.75, "Spain": 0.33})

    decision = gate(same_f1(), [less_fair])

    assert not decision.promote
    assert decision.reason.startswith("rejected, less fair by Geography: ")
    assert "recall gap by Geography 0.420 (France 0.60, Germany 0.75, Spain 0.33) vs champion 0.150" in decision.reason
    assert gate(same_f1(), [by_country(FAIR)]).promote


def test_a_model_trained_on_biased_labels_is_rejected(deployed, registry):
    # Most Spanish leavers recorded as staying: the model learns to miss them
    data = clean_dataset(pd.read_csv(REFERENCE_DATA / "train2.csv"))
    spanish_leavers = data.index[(data["Geography"] == 2) & (data["Exited"] == 1)]
    data.loc[spanish_leavers[: int(0.9 * len(spanish_leavers))], "Exited"] = 0
    X, _ = split_features_target(data)
    biased = registry.register(
        train(data, FAST_MODEL),
        params={},
        metrics={},
        profile=build_profile(monitored_columns(data)),
        trained_on={"biased.csv"},
        input_example=X.head(5),
    )

    decision = evaluate_and_promote(registry, biased, deployed.test_data, tolerance=0.03, fairness_tolerance=0.06)

    assert not decision.promote
    assert "less fair by Geography" in decision.reason
    assert registry.version_of(CHAMPION) == 1
    tags = registry.client.get_model_version(MODEL_NAME, str(biased)).tags
    recorded = json.loads(tags["recall_by_group"])
    assert recorded["Geography"]["Spain"] < recorded["Geography"]["France"] - 0.3
