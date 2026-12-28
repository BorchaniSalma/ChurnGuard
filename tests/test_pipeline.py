import pandas as pd
import pytest

from churnguard.artifacts import read_record
from churnguard.ingestion import find_new_files, ingest
from churnguard.scoring import evaluate, score
from churnguard.training import train
from tests.conftest import FAST_MODEL


def test_ingestion_merges_files_and_records_them(tmp_path, sample_csv):
    source = tmp_path / "source"
    source.mkdir()
    df = pd.read_csv(sample_csv)
    df.head(120).to_csv(source / "b.csv", index=False)
    df.tail(120).to_csv(source / "a.csv", index=False)  # overlaps by 40 rows
    (source / "empty.csv").write_text("")

    output = tmp_path / "ingested"
    ingested = ingest(source, output)

    assert ingested == ["a.csv", "b.csv"]
    assert read_record(output / "ingestedfiles.txt") == set(ingested)
    merged = pd.read_csv(output / "finaldata.csv")
    assert len(merged) == 200  # duplicates removed
    assert pd.api.types.is_integer_dtype(merged["Geography"])


def test_ingestion_fails_without_data(tmp_path):
    with pytest.raises(ValueError, match="No data"):
        ingest(tmp_path, tmp_path / "out")


def test_train_then_score(tmp_path, sample_csv):
    source = tmp_path / "source"
    source.mkdir()
    sample_csv.rename(source / "sample.csv")
    ingest(source, tmp_path)

    model = train(pd.read_csv(tmp_path / "finaldata.csv"), FAST_MODEL)

    # Scoring cleans raw data itself
    f1 = score(model, source / "sample.csv")
    assert 0.0 <= f1 <= 1.0
    metrics = evaluate(model, source / "sample.csv")
    assert metrics["f1"] == pytest.approx(f1, abs=1e-4)
    assert {"roc_auc", "pr_auc", "brier"} <= set(metrics)


def test_find_new_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name in ["train1.csv", "train2.csv", "new.csv", "notes.txt"]:
        (source / name).write_text("x")

    assert find_new_files(source, {"train1.csv", "train2.csv"}) == ["new.csv"]
    assert find_new_files(tmp_path / "missing", set()) == []
