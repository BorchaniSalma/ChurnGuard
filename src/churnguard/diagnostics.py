"""
Diagnostics: health checks on the data, the pipeline and its dependencies.
"""

import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import timeit
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from churnguard.artifacts import load_model
from churnguard.config import ModelSettings
from churnguard.ingestion import ingest
from churnguard.preprocessing import TARGET_COLUMN
from churnguard.training import train

logger = logging.getLogger(__name__)


def predict(model_dir: Path, features: pd.DataFrame) -> np.ndarray:
    """Predictions of the model in model_dir for cleaned features."""
    return load_model(model_dir).predict(features)


def summary_statistics(data_file: Path) -> dict[str, dict[str, float]]:
    """Mean, median and standard deviation of each numeric feature."""
    df = pd.read_csv(data_file).drop(columns=[TARGET_COLUMN], errors="ignore").select_dtypes("number")
    return {col: {"mean": df[col].mean(), "median": df[col].median(), "std": df[col].std()} for col in df.columns}


def missing_percentage(data_file: Path) -> dict[str, float]:
    """Percentage of missing values in each column."""
    df = pd.read_csv(data_file)
    return (df.isna().mean() * 100).to_dict()


def execution_time(source_dir: Path, model_settings: ModelSettings | None = None) -> dict[str, float]:
    """
    Time ingestion and training, in seconds.

    Both run in a temporary folder, so measuring them never replaces the
    ingested data or the trained model.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        start = timeit.default_timer()
        ingest(source_dir, tmp)
        ingestion_time = timeit.default_timer() - start

        start = timeit.default_timer()
        train(tmp / "finaldata.csv", tmp, model_settings)
        training_time = timeit.default_timer() - start
    return {"ingestion_time": ingestion_time, "training_time": training_time}


def _direct_dependencies() -> set[str]:
    """Normalised names of the packages churnguard depends on directly."""
    requirements = metadata.requires("churnguard") or []
    return {re.split(r"[\s<>=!~;\[]", req, maxsplit=1)[0].lower().replace("_", "-") for req in requirements}


def outdated_packages() -> list[dict[str, str]]:
    """
    Direct dependencies that have a newer release on PyPI.

    Uses `uv pip list --outdated` when uv is installed, otherwise pip. Needs
    network access; returns an empty list if neither tool can tell.
    """
    commands = []
    if shutil.which("uv"):
        commands.append(["uv", "pip", "list", "--outdated", "--format", "json", "--python", sys.executable])
    commands.append([sys.executable, "-m", "pip", "list", "--outdated", "--format=json"])

    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode == 0:
            break
    else:
        logger.warning("Could not check for outdated packages")
        return []

    direct = _direct_dependencies()
    return [
        {"name": p["name"], "installed": p["version"], "latest": p["latest_version"]}
        for p in json.loads(result.stdout or "[]")
        if p["name"].lower().replace("_", "-") in direct
    ]
