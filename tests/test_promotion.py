import pandas as pd

from churnguard.drift import build_profile, monitored_columns
from churnguard.preprocessing import clean_dataset, split_features_target
from churnguard.promotion import evaluate_and_promote, gate
from churnguard.registry import CHAMPION
from churnguard.training import train
from tests.conftest import FAST_MODEL, REFERENCE_DATA


def test_gate_rules():
    assert gate(0.60, None, 0.03).promote  # first model
    assert gate(0.60, 0.62, 0.03).promote  # within the tolerance
    assert gate(0.70, 0.62, 0.03).promote  # better
    rejected = gate(0.58, 0.62, 0.03)
    assert not rejected.promote
    assert rejected.reason == "rejected: challenger F1 0.580, champion F1 0.620, tolerance 0.03"


def register_a_bad_model(registry):
    """A model trained on shuffled labels: it has learnt nothing."""
    data = clean_dataset(pd.read_csv(REFERENCE_DATA / "train2.csv"))
    data["Exited"] = data["Exited"].sample(frac=1, random_state=0).to_numpy()
    model = train(data, FAST_MODEL)
    X, _ = split_features_target(data)
    return registry.register(
        model,
        params={},
        metrics={"test_f1": 0.0},
        profile=build_profile(monitored_columns(data)),
        trained_on={"shuffled.csv"},
        input_example=X.head(5),
    )


def test_a_worse_model_is_never_promoted(deployed, registry):
    bad = register_a_bad_model(registry)

    decision = evaluate_and_promote(registry, bad, deployed.test_data, tolerance=0.03)

    assert not decision.promote
    assert decision.challenger_f1 < decision.champion_f1 - 0.03
    assert registry.version_of(CHAMPION) == 1
    assert registry.versions()[0]["gate"].startswith("rejected")


def test_force_promotes_and_says_so(deployed, registry):
    bad = register_a_bad_model(registry)

    decision = evaluate_and_promote(registry, bad, deployed.test_data, tolerance=0.03, force=True)

    assert decision.promote
    assert decision.reason.startswith("forced, rejected")
    assert registry.version_of(CHAMPION) == bad


def test_the_champion_is_not_promoted_again(deployed, registry):
    decision = evaluate_and_promote(registry, 1, deployed.test_data, tolerance=0.03)
    assert not decision.promote
    assert decision.reason == "already the champion"
