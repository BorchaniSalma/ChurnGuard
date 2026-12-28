import pandas as pd
import pytest

from churnguard.contract import DataContractError, validate_batch
from churnguard.ingestion import ingest
from tests.conftest import REFERENCE_DATA, TEST_DATA


@pytest.mark.parametrize("path", [REFERENCE_DATA / "train1.csv", REFERENCE_DATA / "train2.csv", TEST_DATA])
def test_the_real_data_respects_the_contract(path):
    validate_batch(pd.read_csv(path), path.name)


def test_every_broken_rule_is_reported(sample_csv):
    df = pd.read_csv(sample_csv)
    df.loc[0, "Age"] = 7
    df.loc[1, "Age"] = 130
    df.loc[2, "Geography"] = "Italy"
    df.loc[3, "Exited"] = 2

    with pytest.raises(DataContractError) as error:
        validate_batch(df, "bad.csv")

    message = str(error.value)
    assert message.startswith("bad.csv breaks the data contract")
    assert "column Age: in_range(18, 100) (2 rows; e.g. 7, 130)" in message
    assert "column Geography" in message and "Italy" in message
    assert "column Exited" in message


def test_missing_and_unexpected_columns_are_rejected(sample_csv):
    df = pd.read_csv(sample_csv).drop(columns=["Balance"]).assign(Score=1)
    with pytest.raises(DataContractError) as error:
        validate_batch(df, "bad.csv")
    assert "missing column: Balance" in str(error.value)
    assert "unexpected column: Score" in str(error.value)


def test_duplicate_customers_are_rejected(sample_csv):
    df = pd.read_csv(sample_csv)
    df.loc[1, "CustomerId"] = df.loc[0, "CustomerId"]
    with pytest.raises(DataContractError, match="CustomerId"):
        validate_batch(df, "bad.csv")


def test_ingestion_stops_on_a_bad_file(tmp_path, sample_csv):
    source = tmp_path / "source"
    source.mkdir()
    pd.read_csv(sample_csv).assign(Age=200).to_csv(source / "bad.csv", index=False)
    with pytest.raises(DataContractError, match="bad.csv"):
        ingest(source, tmp_path / "out")
    assert not (tmp_path / "out" / "finaldata.csv").exists()
