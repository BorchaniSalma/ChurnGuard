import tomllib

import pandas as pd
import pytest

from churnguard.config import ModelSettings
from churnguard.experiments import as_toml, compare_models, tune
from churnguard.preprocessing import clean_dataset
from tests.conftest import FAST_MODEL, REFERENCE_DATA


@pytest.fixture(scope="module")
def data():
    return clean_dataset(pd.read_csv(REFERENCE_DATA / "train1.csv").head(1500))


def test_compare_models_gives_every_metric_for_every_candidate(data):
    table = compare_models(data, FAST_MODEL, folds=2)

    assert len(table) == 4
    assert table.index[0].startswith("v1")
    assert set(table.columns) == {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"}
    assert table.loc[table.index[2:], "roc_auc"].gt(table.loc[table.index[0], "roc_auc"]).all()


def test_tune_returns_valid_model_settings(data):
    pytest.importorskip("optuna", reason="Optuna is in the optional experiments group")
    result = tune(data, trials=2, folds=2)

    assert set(result) >= {"best_params", "best_pr_auc", "default_pr_auc"}
    assert 0 < result["best_pr_auc"] <= 1
    ModelSettings(**result["best_params"])  # the suggested values pass validation


def test_as_toml_is_a_valid_model_table():
    text = as_toml({"learning_rate": 0.0420137, "max_iter": 117})
    parsed = tomllib.loads(text)["model"]
    assert parsed == {"kind": "gradient_boosting", "learning_rate": 0.042, "max_iter": 117}
    ModelSettings(**parsed)
