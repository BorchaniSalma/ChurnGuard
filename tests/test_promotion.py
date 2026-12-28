import pandas as pd

from churnguard.drift import build_profile, monitored_columns
from churnguard.preprocessing import clean_dataset, split_features_target
from churnguard.promotion import NEW_CUSTOMERS, TEST_DATA, Comparison, evaluate_and_promote, gate
from churnguard.registry import CHAMPION
from churnguard.training import train
from tests.conftest import FAST_MODEL, REFERENCE_DATA


def on_test(challenger, champion):
    return Comparison(TEST_DATA, 2000, challenger, champion, tolerance=0.03)


def on_new(challenger, champion):
    return Comparison(NEW_CUSTOMERS, 300, challenger, champion, tolerance=0.045)


def test_gate_rules():
    assert gate([on_test(0.60, None)]).promote  # first model
    assert gate([on_test(0.60, 0.62)]).promote  # within the tolerance
    assert gate([on_test(0.70, 0.62)]).promote  # better
    rejected = gate([on_test(0.58, 0.62)])
    assert not rejected.promote
    assert rejected.reason == (
        "rejected, worse on test data: on test data (2000), challenger F1 0.580 vs champion 0.620, tolerance 0.03"
    )


def test_the_gate_judges_on_new_customers_and_on_the_test_data():
    # After a shock: the same on the old customers, better on the new ones
    assert gate([on_new(0.70, 0.65), on_test(0.627, 0.627)]).promote
    # Within the wider tolerance of the smaller, noisier sample
    assert gate([on_new(0.71, 0.75), on_test(0.62, 0.62)]).promote
    # Better on the old customers is not enough if worse on today's
    worse_now = gate([on_new(0.60, 0.65), on_test(0.70, 0.62)])
    assert not worse_now.promote
    assert worse_now.reason.startswith("rejected, worse on new customers:")
    # Better on today's customers, but it forgot the old ones
    forgot = gate([on_new(0.75, 0.65), on_test(0.50, 0.62)])
    assert not forgot.promote
    assert forgot.reason.startswith("rejected, worse on test data:")
    assert forgot.f1(NEW_CUSTOMERS) == 0.75
    assert forgot.f1(NEW_CUSTOMERS, "champion") == 0.65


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
    assert decision.f1() < decision.f1(model="champion") - 0.03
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
