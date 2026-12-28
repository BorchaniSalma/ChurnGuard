import pandas as pd
import pytest

from churnguard.holdout import fingerprint, split_recent, without
from churnguard.preprocessing import TARGET_COLUMN, clean_dataset
from tests.conftest import REFERENCE_DATA


@pytest.fixture(scope="module")
def new_data():
    return clean_dataset(pd.read_csv(REFERENCE_DATA / "train2.csv").head(600))


def test_split_recent_holds_out_a_stratified_share(new_data):
    held_out = split_recent(new_data, fraction=0.5, min_rows=200)

    assert len(held_out) == 300
    assert held_out[TARGET_COLUMN].mean() == pytest.approx(new_data[TARGET_COLUMN].mean(), abs=0.01)
    assert held_out.equals(split_recent(new_data, fraction=0.5, min_rows=200))  # reproducible


def test_too_few_new_customers_are_not_held_out(new_data):
    assert split_recent(new_data, fraction=0.5, min_rows=301) is None
    stayed = new_data[new_data[TARGET_COLUMN] == 0]
    assert split_recent(stayed, fraction=0.5, min_rows=10) is None  # one class: F1 means nothing


def test_without_removes_exactly_the_held_out_rows(new_data):
    held_out = split_recent(new_data, fraction=0.5, min_rows=200)

    rest = without(new_data, held_out)

    assert len(rest) == len(new_data) - len(held_out)
    assert rest.merge(held_out).empty
    assert without(new_data, None) is new_data


def test_without_finds_the_rows_once_merged_with_other_files(new_data):
    # As in training: the new file is cleaned together with the reference data,
    # which changes the codes of the surnames.
    raw_new = pd.read_csv(REFERENCE_DATA / "train2.csv").head(600)
    merged = clean_dataset([pd.read_csv(REFERENCE_DATA / "train1.csv"), raw_new])
    held_out = split_recent(new_data, fraction=0.5, min_rows=200)

    assert len(without(merged, held_out)) == len(merged) - 300


def test_fingerprint_changes_with_the_rows(new_data):
    assert fingerprint(new_data) == fingerprint(new_data.copy())
    assert fingerprint(new_data) != fingerprint(new_data.iloc[1:])
