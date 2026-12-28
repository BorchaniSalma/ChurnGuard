import pandas as pd
import pytest

from churnguard.artifacts import read_ingested_record, read_score
from churnguard.deployment import deploy
from churnguard.ingestion import find_new_files, ingest
from churnguard.scoring import score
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
    assert read_ingested_record(output / "ingestedfiles.txt") == set(ingested)
    merged = pd.read_csv(output / "finaldata.csv")
    assert len(merged) == 200  # duplicates removed
    assert pd.api.types.is_integer_dtype(merged["Geography"])


def test_ingestion_fails_without_data(tmp_path):
    with pytest.raises(ValueError, match="No data"):
        ingest(tmp_path, tmp_path / "out")


def test_train_then_score(tmp_path, sample_csv):
    # Training reads ingested (cleaned) data, as in the real pipeline
    source = tmp_path / "source"
    source.mkdir()
    sample_csv.rename(source / "sample.csv")
    ingest(source, tmp_path)
    model_file = train(tmp_path / "finaldata.csv", tmp_path, FAST_MODEL)
    assert model_file.exists()

    # Scoring cleans raw data itself
    f1 = score(tmp_path, source / "sample.csv", score_dir=tmp_path)
    assert 0.0 <= f1 <= 1.0
    assert read_score(tmp_path) == pytest.approx(f1)


def test_deploy_copies_nothing_if_a_file_is_missing(workspace):
    s = workspace
    ingest(s.source_dir, s.ingested_dir)
    train(s.ingested_dir / "finaldata.csv", s.model_dir, s.model)
    # Not scored: latestscore.txt is missing
    with pytest.raises(FileNotFoundError, match="latestscore.txt"):
        deploy(s.model_dir, s.ingested_dir, s.production_dir)
    assert not s.production_dir.exists()


def test_find_new_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name in ["train1.csv", "train2.csv", "new.csv", "notes.txt"]:
        (source / name).write_text("x")
    record = tmp_path / "ingestedfiles.txt"
    record.write_text("train1.csv\ntrain2.csv\n")

    assert find_new_files(source, record) == ["new.csv"]
    assert find_new_files(tmp_path / "missing", record) == []
