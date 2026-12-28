import shutil
from pathlib import Path

import pandas as pd
import pytest

from churnguard.config import ModelSettings, Settings
from churnguard.deployment import deploy
from churnguard.ingestion import ingest
from churnguard.scoring import score
from churnguard.training import train

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DATA = ROOT / "data" / "reference"
TEST_DATA = ROOT / "data" / "test" / "testdata.csv"

# A small model so that tests which train many times stay fast
FAST_MODEL = ModelSettings(max_iter=30, threshold_folds=2)


@pytest.fixture
def sample_csv(tmp_path):
    """200 real rows from the reference data, written to a temporary CSV."""
    path = tmp_path / "sample.csv"
    pd.read_csv(REFERENCE_DATA / "train1.csv").head(200).to_csv(path, index=False)
    return path


@pytest.fixture
def workspace(tmp_path) -> Settings:
    """Settings pointing at a throwaway copy of the project folders.

    The source folder holds train1.csv; nothing is trained or deployed yet.
    """
    settings = Settings(
        source_dir=tmp_path / "source",
        ingested_dir=tmp_path / "ingested",
        test_data=tmp_path / "testdata.csv",
        model_dir=tmp_path / "models",
        production_dir=tmp_path / "production",
        model=FAST_MODEL,
    )
    settings.source_dir.mkdir()
    shutil.copy(REFERENCE_DATA / "train1.csv", settings.source_dir)
    shutil.copy(TEST_DATA, settings.test_data)
    return settings


@pytest.fixture
def deployed(workspace) -> Settings:
    """The workspace after a first full run: ingested, trained, scored and deployed."""
    s = workspace
    ingest(s.source_dir, s.ingested_dir)
    train(s.ingested_dir / "finaldata.csv", s.model_dir, s.model)
    score(s.model_dir, s.test_data, score_dir=s.model_dir)
    deploy(s.model_dir, s.ingested_dir, s.production_dir)
    return s
