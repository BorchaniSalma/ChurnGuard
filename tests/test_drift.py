import numpy as np
import pandas as pd
import pytest

from churnguard.drift import build_profile, column_psi, data_drift, psi


def test_psi_of_identical_distributions_is_zero():
    assert psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0)


def test_psi_matches_the_formula():
    # (0.4 - 0.5) ln(0.4/0.5) + (0.6 - 0.5) ln(0.6/0.5)
    expected = -0.1 * np.log(0.8) + 0.1 * np.log(1.2)
    assert psi([0.5, 0.5], [0.4, 0.6]) == pytest.approx(expected)


def test_profile_bins_numeric_columns_and_counts_categories():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"Balance": rng.normal(100, 10, 1000), "Gender": rng.integers(0, 2, 1000)})
    profile = build_profile(df)

    assert len(profile["Balance"]["edges"]) == 9  # 10 bins
    assert sum(profile["Balance"]["shares"]) == pytest.approx(1)
    assert profile["Gender"]["values"] == [0, 1]
    # A sample from the same population is stable
    assert column_psi(profile["Balance"], df["Balance"]) == pytest.approx(0)


def test_a_shifted_column_has_a_high_psi_and_others_do_not():
    rng = np.random.default_rng(0)
    reference = pd.DataFrame({"Balance": rng.normal(100, 10, 5000), "Age": rng.normal(40, 8, 5000)})
    new = pd.DataFrame({"Balance": rng.normal(85, 10, 600), "Age": rng.normal(40, 8, 600)})

    scores = data_drift(build_profile(reference), new)

    assert list(scores) == ["Balance", "Age"]  # highest first
    assert scores["Balance"] > 0.25
    assert scores["Age"] < 0.1


def test_a_value_never_seen_in_training_counts_as_drift():
    profile = build_profile(pd.DataFrame({"Geography": [0] * 50 + [1] * 50}))
    assert column_psi(profile["Geography"], pd.Series([0, 1, 2, 2])) > 1
