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
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import pandas as pd

from churnguard.artifacts import MERGED_DATA
from churnguard.config import ModelSettings, Settings
from churnguard.ingestion import ingest
from churnguard.preprocessing import TARGET_COLUMN
from churnguard.training import train

logger = logging.getLogger(__name__)

REPORT_FILE = "diagnostics.json"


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

    Ingestion writes to a temporary folder and the model is not registered,
    so measuring never changes the ingested data or the registry.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        start = timeit.default_timer()
        ingest(source_dir, tmp)
        ingestion_time = timeit.default_timer() - start

        start = timeit.default_timer()
        train(pd.read_csv(tmp / "finaldata.csv"), model_settings)
        training_time = timeit.default_timer() - start
    return {"ingestion_time": ingestion_time, "training_time": training_time}


def _direct_dependencies() -> set[str]:
    """Normalised names of the packages churnguard depends on directly."""
    requirements = metadata.requires("churnguard") or []
    return {re.split(r"[\s<>=!~;\[]", req, maxsplit=1)[0].lower().replace("_", "-") for req in requirements}


def outdated_packages() -> list[dict[str, str]] | None:
    """
    Direct dependencies that have a newer release on PyPI.

    Uses `uv pip list --outdated` when uv is installed, otherwise pip. Needs
    network access. Returns None if neither tool can tell (as in the Docker
    image, which has neither): unknown, not "nothing is outdated".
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
        logger.warning("Could not check for outdated packages: no uv or pip, or no network")
        return None

    direct = _direct_dependencies()
    return [
        {"name": p["name"], "installed": p["version"], "latest": p["latest_version"]}
        for p in json.loads(result.stdout or "[]")
        if p["name"].lower().replace("_", "-") in direct
    ]


def run_report(settings: Settings, outdated: bool = True) -> dict:
    """
    Run every diagnostic and save the report as reports_dir/diagnostics.json,
    where the API's /diagnostics reads it. Timing a training run takes a few
    seconds, so it runs here (on a schedule, or on demand) and never inside a
    request.
    """
    s = settings
    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "missing_percentage": missing_percentage(s.ingested_dir / MERGED_DATA),
        "execution_time": execution_time(s.source_dir, s.model),
        "outdated_packages": _outdated_or_reason(outdated),
    }
    path = Path(s.reports_dir) / REPORT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    logger.info("Diagnostics saved to %s", path)
    return report


def _outdated_or_reason(check: bool) -> list[dict[str, str]] | str:
    if not check:
        return "skipped"
    found = outdated_packages()
    return "unknown: no uv or pip to check with, or no network" if found is None else found


def latest_report(reports_dir: Path) -> dict | None:
    """The last saved diagnostics report, or None."""
    path = Path(reports_dir) / REPORT_FILE
    return json.loads(path.read_text()) if path.exists() else None
