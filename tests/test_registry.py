import pandas as pd
import pytest
from skops.io import dumps, get_untrusted_types

from churnguard.config import ModelSettings
from churnguard.preprocessing import clean_dataset, split_features_target
from churnguard.promotion import evaluate_and_promote
from churnguard.registry import CHALLENGER, CHAMPION, TRUSTED_TYPES, ChampionCache, NoChampionError
from churnguard.training import build_model, train_candidate
from tests.conftest import REFERENCE_DATA


@pytest.mark.parametrize("kind", ["gradient_boosting", "logistic_regression"])
def test_every_type_the_model_needs_has_been_reviewed(kind):
    """If a scikit-learn update adds a type, this fails until someone reviews it."""
    X, y = split_features_target(clean_dataset(pd.read_csv(REFERENCE_DATA / "train1.csv").head(800)))
    model = build_model(ModelSettings(kind=kind, max_iter=10, threshold_folds=2)).fit(X, y)
    assert set(get_untrusted_types(data=dumps(model))) <= set(TRUSTED_TYPES)


def test_training_registers_a_challenger_with_its_lineage(deployed, registry):
    assert registry.version_of(CHAMPION) == 1
    version = train_candidate(deployed, registry)

    assert version == 2
    assert registry.version_of(CHALLENGER) == 2
    assert registry.version_of(CHAMPION) == 1  # training never promotes

    registered = registry.load(version)
    assert registered.trained_on == {"train1.csv"}
    assert "Balance" in registered.profile
    assert 0 < registered.metrics["test_f1"] < 1
    assert {"cv_f1", "threshold", "test_roc_auc"} <= set(registered.metrics)
    assert registry.client.get_run(registered.run_id).data.tags["data_sha256"]


def test_loading_the_champion_without_one_says_what_to_do(registry):
    with pytest.raises(NoChampionError, match="churnguard train"):
        registry.load(CHAMPION)


def test_champion_cache_reloads_only_when_the_champion_changes(deployed, registry):
    cache = ChampionCache(registry)
    first = cache.get()
    assert cache.get() is first  # not reloaded

    version = train_candidate(deployed, registry)
    evaluate_and_promote(registry, version, deployed.test_data, tolerance=1.0)

    assert cache.get().version == version


def test_versions_lists_aliases_and_gate_decisions(deployed, registry):
    train_candidate(deployed, registry)
    rows = registry.versions()

    assert [row["version"] for row in rows] == [2, 1]
    assert rows[0]["aliases"] == CHALLENGER
    assert rows[1]["aliases"] == CHAMPION
    assert rows[1]["gate"] == "no champion yet"
