"""
The monitoring loop, meant to run on a schedule (see cronjob.txt):

1. Look for CSV files in the source folder that have not been checked yet.
   Stop if there are none.
2. Ingest all source data (every file is checked against the data contract).
3. Compare the new files with what the deployed model knows:
   - performance drift: its F1 on the new files is more than f1_tolerance
     below its F1 on the test data;
   - data drift: a column's PSI against the training data reaches
     psi_threshold (see drift.py).
   If neither, record the files as checked and stop.
4. Otherwise retrain, score the new model on the test data, deploy it and
   save its confusion matrix.
"""

import logging
from dataclasses import dataclass, field
from enum import StrEnum

import pandas as pd

from churnguard.artifacts import (
    CHECKED_RECORD,
    INGESTED_RECORD,
    MERGED_DATA,
    add_to_record,
    load_profile,
    read_score,
)
from churnguard.config import Settings
from churnguard.deployment import deploy
from churnguard.drift import data_drift, monitored_columns
from churnguard.ingestion import find_new_files, ingest
from churnguard.preprocessing import clean_dataset
from churnguard.reporting import save_confusion_matrix
from churnguard.scoring import score
from churnguard.training import train

logger = logging.getLogger(__name__)


class Outcome(StrEnum):
    """What one run of the loop did."""

    NO_NEW_DATA = "no new data"
    NO_DRIFT = "no drift: kept the deployed model"
    REDEPLOYED = "drift: retrained and re-deployed"


@dataclass(frozen=True)
class MonitorResult:
    """What one run of the loop did, and the numbers behind the decision."""

    outcome: Outcome
    new_files: list[str] = field(default_factory=list)
    deployed_f1: float | None = None
    """F1 of the deployed model on the test data."""
    batch_f1: float | None = None
    """F1 of the deployed model on the new files."""
    psi: dict[str, float] = field(default_factory=dict)
    """PSI of each column of the new files against the training data."""
    drifted_columns: list[str] = field(default_factory=list)
    performance_drop: bool = False
    new_model_f1: float | None = None
    """F1 on the test data of the model trained after drift."""


def drift_detected(deployed_score: float, new_score: float, tolerance: float = 0.0) -> bool:
    """Return True if the deployed model scores more than tolerance worse on new data."""
    return new_score < deployed_score - tolerance


def run_once(settings: Settings) -> MonitorResult:
    """Run one iteration of the monitoring loop."""
    s = settings
    new_files = find_new_files(s.source_dir, s.production_dir / INGESTED_RECORD, s.production_dir / CHECKED_RECORD)
    if not new_files:
        logger.info("No new data in %s", s.source_dir)
        return MonitorResult(Outcome.NO_NEW_DATA)
    logger.info("New data found: %s", new_files)

    ingest(s.source_dir, s.ingested_dir)
    batch = clean_dataset([pd.read_csv(s.source_dir / name) for name in new_files])

    deployed_f1 = read_score(s.production_dir)
    batch_f1 = score(s.production_dir, batch)
    performance_drop = drift_detected(deployed_f1, batch_f1, s.f1_tolerance)
    psi = data_drift(load_profile(s.production_dir), monitored_columns(batch))
    drifted = [column for column, value in psi.items() if value >= s.psi_threshold]
    logger.info("Deployed F1: %.4f, F1 on new data: %.4f", deployed_f1, batch_f1)
    logger.info("Highest PSI: %s", {c: round(v, 3) for c, v in list(psi.items())[:3]})

    details = dict(
        new_files=new_files,
        deployed_f1=deployed_f1,
        batch_f1=batch_f1,
        psi=psi,
        drifted_columns=drifted,
        performance_drop=performance_drop,
    )
    if not (performance_drop or drifted):
        add_to_record(new_files, s.production_dir / CHECKED_RECORD)
        return MonitorResult(Outcome.NO_DRIFT, **details)

    logger.info("Drift detected (performance drop: %s, drifted columns: %s): retraining", performance_drop, drifted)
    train(s.ingested_dir / MERGED_DATA, s.model_dir, s.model)
    # Score the model that was just trained, not the deployed one, and keep
    # its score next to it so that deployment copies the matching score.
    new_model_f1 = score(s.model_dir, s.test_data, score_dir=s.model_dir)
    deploy(s.model_dir, s.ingested_dir, s.production_dir)
    save_confusion_matrix(s.production_dir, s.test_data, s.model_dir)
    return MonitorResult(Outcome.REDEPLOYED, new_model_f1=new_model_f1, **details)
