import os
import shutil
from pathlib import Path

if "PYTEST_XDIST_WORKER" in os.environ:
    # Tests run in parallel (pytest -n auto), one process per CPU. Gradient
    # boosting would also use every CPU in each process, and the threads then
    # fight over the CPUs and the suite slows to a crawl. Must be set before
    # scikit-learn is imported.
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd
import pytest

from churnguard.config import ModelSettings, Settings, get_settings
from churnguard.ingestion import ingest
from churnguard.promotion import evaluate_and_promote
from churnguard.registry import Registry
from churnguard.training import train_candidate

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DATA = ROOT / "data" / "reference"
TEST_DATA = ROOT / "data" / "test" / "testdata.csv"


@pytest.fixture(autouse=True)
def no_anthropic_key(monkeypatch):
    """Tests never call the Claude API, even on a machine with a key: they use fake clients."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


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

    The source folder holds train1.csv; nothing is trained or registered yet.
    """
    settings = Settings(
        source_dir=tmp_path / "source",
        ingested_dir=tmp_path / "ingested",
        test_data=tmp_path / "testdata.csv",
        mlflow_dir=tmp_path / "mlruns",
        reports_dir=tmp_path / "reports",
        model=FAST_MODEL,
    )
    settings.source_dir.mkdir()
    shutil.copy(REFERENCE_DATA / "train1.csv", settings.source_dir)
    shutil.copy(TEST_DATA, settings.test_data)
    return settings


@pytest.fixture
def registry(workspace) -> Registry:
    """The workspace's own, empty MLflow registry."""
    return Registry.local(workspace.mlflow_dir)


@pytest.fixture
def deployed(workspace, registry) -> Settings:
    """The workspace after a first full run: version 1 trained on train1.csv and promoted to champion."""
    ingest(workspace.source_dir, workspace.ingested_dir)
    version = train_candidate(workspace, registry)
    assert evaluate_and_promote(registry, version, workspace.test_data, workspace.promotion_tolerance).promote
    return workspace


@pytest.fixture
def env_settings(deployed, monkeypatch) -> Settings:
    """The deployed workspace, as get_settings() sees it: through environment
    variables, as the command line and the Prefect flows read their settings."""
    for field in ["source_dir", "ingested_dir", "test_data", "mlflow_dir", "reports_dir"]:
        monkeypatch.setenv(f"CHURNGUARD_{field.upper()}", str(getattr(deployed, field)))
    monkeypatch.setenv("CHURNGUARD_MODEL__MAX_ITER", str(FAST_MODEL.max_iter))
    monkeypatch.setenv("CHURNGUARD_MODEL__THRESHOLD_FOLDS", str(FAST_MODEL.threshold_folds))
    get_settings.cache_clear()
    yield deployed
    get_settings.cache_clear()
