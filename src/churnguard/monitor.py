"""
The monitoring loop, meant to run on a schedule (see cronjob.txt):

1. Look for CSV files in the source folder that the champion was not trained
   on and that have not been checked yet. Stop if there are none.
2. Ingest all source data (every file is checked against the data contract).
3. Compare the new files with what the champion knows:
   - performance drift: its F1 on the new files is more than f1_tolerance
     below its F1 on the test data;
   - data drift: a column's PSI against its training data reaches
     psi_threshold (see drift.py).
   If neither, record the files as checked and stop.
4. Otherwise train a challenger and put it through the promotion gate
   (see promotion.py): it becomes champion only if it is not worse.
"""

import logging
from dataclasses import dataclass, field
from enum import StrEnum

import pandas as pd

from churnguard.artifacts import CHECKED_RECORD, add_to_record, read_record
from churnguard.config import Settings
from churnguard.drift import data_drift, monitored_columns
from churnguard.ingestion import find_new_files, ingest
from churnguard.preprocessing import clean_dataset
from churnguard.promotion import evaluate_and_promote
from churnguard.registry import CHAMPION, Registry
from churnguard.scoring import score
from churnguard.training import train_candidate

logger = logging.getLogger(__name__)


class Outcome(StrEnum):
    """What one run of the loop did."""

    NO_NEW_DATA = "no new data"
    NO_DRIFT = "no drift: kept the champion"
    PROMOTED = "drift: retrained, the challenger is the new champion"
    REJECTED = "drift: retrained, the gate rejected the challenger"


@dataclass(frozen=True)
class MonitorResult:
    """What one run of the loop did, and the numbers behind the decision."""

    outcome: Outcome
    champion_version: int | None = None
    new_files: list[str] = field(default_factory=list)
    deployed_f1: float | None = None
    """F1 of the champion on the test data."""
    batch_f1: float | None = None
    """F1 of the champion on the new files."""
    psi: dict[str, float] = field(default_factory=dict)
    """PSI of each column of the new files against the champion's training data."""
    drifted_columns: list[str] = field(default_factory=list)
    performance_drop: bool = False
    challenger_version: int | None = None
    new_model_f1: float | None = None
    """F1 of the challenger on the test data."""
    gate_reason: str | None = None


def drift_detected(deployed_score: float, new_score: float, tolerance: float = 0.0) -> bool:
    """Return True if the champion scores more than tolerance worse on new data."""
    return new_score < deployed_score - tolerance


def run_once(settings: Settings, registry: Registry | None = None) -> MonitorResult:
    """Run one iteration of the monitoring loop."""
    s = settings
    registry = registry or Registry(s.mlflow_dir)
    champion = registry.load(CHAMPION)
    checked = s.ingested_dir / CHECKED_RECORD
    new_files = find_new_files(s.source_dir, champion.trained_on | read_record(checked))
    if not new_files:
        logger.info("No new data in %s", s.source_dir)
        return MonitorResult(Outcome.NO_NEW_DATA, champion.version)
    logger.info("New data found: %s", new_files)

    ingest(s.source_dir, s.ingested_dir)
    batch = clean_dataset([pd.read_csv(s.source_dir / name) for name in new_files])

    deployed_f1 = champion.metrics["test_f1"]
    batch_f1 = score(champion.model, batch)
    performance_drop = drift_detected(deployed_f1, batch_f1, s.f1_tolerance)
    psi = data_drift(champion.profile, monitored_columns(batch))
    drifted = [column for column, value in psi.items() if value >= s.psi_threshold]
    logger.info("Champion F1: %.4f on test data, %.4f on new data", deployed_f1, batch_f1)
    logger.info("Highest PSI: %s", {c: round(v, 3) for c, v in list(psi.items())[:3]})

    details = dict(
        champion_version=champion.version,
        new_files=new_files,
        deployed_f1=deployed_f1,
        batch_f1=batch_f1,
        psi=psi,
        drifted_columns=drifted,
        performance_drop=performance_drop,
    )
    if not (performance_drop or drifted):
        add_to_record(new_files, checked)
        return MonitorResult(Outcome.NO_DRIFT, **details)

    logger.info("Drift detected (performance drop: %s, drifted columns: %s): retraining", performance_drop, drifted)
    version = train_candidate(s, registry)
    decision = evaluate_and_promote(registry, version, s.test_data, s.promotion_tolerance)
    if not decision.promote:
        # The challenger has seen these files; do not retrain on them every run
        add_to_record(new_files, checked)
    return MonitorResult(
        Outcome.PROMOTED if decision.promote else Outcome.REJECTED,
        challenger_version=version,
        new_model_f1=decision.challenger_f1,
        gate_reason=decision.reason,
        **details,
    )
