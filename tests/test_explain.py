import mlflow
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TunedThresholdClassifierCV

from churnguard.api import create_app
from churnguard.explain import Explainer, ExplanationError
from churnguard.preprocessing import clean_dataset, split_features_target
from churnguard.registry import CHAMPION
from churnguard.schemas import EXAMPLE_CUSTOMER
from churnguard.training import IMPORTANCE_ARTIFACT, train
from tests.conftest import FAST_MODEL, REFERENCE_DATA

AT_RISK = EXAMPLE_CUSTOMER | {"Geography": "Germany", "Age": 58, "NumOfProducts": 3, "IsActiveMember": 0}


@pytest.fixture(scope="module")
def data():
    return split_features_target(clean_dataset(pd.read_csv(REFERENCE_DATA / "train2.csv")))


@pytest.fixture(scope="module")
def model(data):
    X, y = data
    return train(pd.concat([X, y], axis=1), FAST_MODEL)


def test_contributions_add_up_to_the_model_score(model, data):
    X, _ = data
    explainer = Explainer(model)

    contributions = explainer.contributions(X)

    assert contributions.shape == X.shape
    scores = model.estimator_.decision_function(X)
    np.testing.assert_allclose(explainer.base_value + contributions.sum(axis=1), scores, atol=1e-9)
    # A higher score is a higher probability: the sign of a contribution is its effect on the risk
    assert np.all(np.diff(model.predict_proba(X)[:, 1][np.argsort(scores)]) >= 0)


def test_importance_ranks_the_features(model, data):
    importance = Explainer(model).importance(data[0])

    assert list(importance.values()) == sorted(importance.values(), reverse=True)
    assert set(list(importance)[:2]) <= {"Age", "NumOfProducts", "IsActiveMember"}


def test_a_model_with_native_categorical_splits_is_refused(data):
    X, y = data
    native = TunedThresholdClassifierCV(
        HistGradientBoostingClassifier(max_iter=20, categorical_features=["Geography", "Gender"]), cv=2
    ).fit(X, y)

    with pytest.raises(ExplanationError, match="natively"):
        Explainer(native)


def test_explanations_that_do_not_add_up_are_refused(model, data, monkeypatch):
    explainer = Explainer(model)
    wrong = explainer._explainer.shap_values(data[0]) + 0.1
    monkeypatch.setattr(explainer._explainer, "shap_values", lambda X, **kwargs: wrong)

    with pytest.raises(ExplanationError, match="off the model's score"):
        explainer.contributions(data[0])


def test_each_version_records_its_feature_importance(deployed, registry):
    run_id = registry.load(CHAMPION).run_id

    importance = mlflow.artifacts.load_dict(f"runs:/{run_id}/{IMPORTANCE_ARTIFACT}")

    assert len(importance) == 10
    assert "feature_importance.png" in {a.path for a in mlflow.MlflowClient().list_artifacts(run_id)}


def test_the_api_explains_each_prediction(deployed, registry):
    with TestClient(create_app(deployed, registry)) as client:
        explained = client.post("/explain?top=10", json={"customers": [AT_RISK, EXAMPLE_CUSTOMER]})
        predicted = client.post("/predict", json={"customers": [AT_RISK, EXAMPLE_CUSTOMER]})

    assert explained.status_code == 200
    body = explained.json()
    for explanation, prediction in zip(body["explanations"], predicted.json()["predictions"], strict=True):
        assert explanation["churn_probability"] == prediction["churn_probability"]
        assert explanation["will_churn"] == prediction["will_churn"]
        reasons = explanation["reasons"]
        assert len(reasons) == 10  # every feature
        sizes = [abs(r["contribution"]) for r in reasons]
        assert sizes == sorted(sizes, reverse=True)
        assert all((r["contribution"] > 0) == (r["effect"] == "raises") for r in reasons)
    values = {r["feature"]: r["value"] for r in body["explanations"][0]["reasons"]}
    assert values["Geography"] == "Germany"  # the value as sent, not its code
    assert values["Age"] == 58 and isinstance(values["Age"], int)


def test_the_api_says_when_the_champion_cannot_be_explained(deployed, registry, monkeypatch):
    def refuse(self, model):
        raise ExplanationError("This model splits categories natively")

    monkeypatch.setattr(Explainer, "__init__", refuse)
    with TestClient(create_app(deployed, registry)) as client:
        response = client.post("/explain", json={"customers": [EXAMPLE_CUSTOMER]})

    assert response.status_code == 409
    assert "natively" in response.json()["detail"]
