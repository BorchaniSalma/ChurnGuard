"""
The monitoring loop, run on a schedule by flows.py or once by `churnguard monitor`:

1. Look for CSV files in the source folder that the champion was not trained
   on and that have not been checked yet. Stop if there are none.
2. Ingest all source data (every file is checked against the data contract).
3. Compare the new files with what the champion knows:
   - performance drift: its F1 on the new files is more than f1_tolerance
     below its F1 on the test data;
   - data drift: a column's PSI against its training data reaches
     psi_threshold (see drift.py).
   If neither, record the files as checked and stop.
4. Otherwise hold out part of the new customers (see holdout.py), train a
   challenger on the rest of the data and put it through the promotion gate
   (see promotion.py): it becomes champion only if it is not worse, on the
   test data and on the held-out new customers.
5. Whenever there were new files, write the monitoring reports (see reports.py).
"""

import logging
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

import pandas as pd

from churnguard.artifacts import CHECKED_RECORD, add_to_record, read_record
from churnguard.config import Settings
from churnguard.drift import data_drift, monitored_columns
from churnguard.holdout import split_recent
from churnguard.incidents import IncidentWriter, write_for
from churnguard.ingestion import find_new_files, ingest
from churnguard.preprocessing import clean_dataset
from churnguard.promotion import NEW_CUSTOMERS, TEST_DATA, GateDecision, evaluate_and_promote
from churnguard.registry import CHAMPION, ModelVersion, Registry
from churnguard.reports import write_reports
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
    new_customers_f1: tuple[float, float] | None = None
    """F1 of the challenger and of the champion on the held-out new customers."""
    gate_reason: str | None = None
    report: Path | None = None
    """Folder of the monitoring reports of this run."""


def drift_detected(deployed_score: float, new_score: float, tolerance: float = 0.0) -> bool:
    """Return True if the champion scores more than tolerance worse on new data."""
    return new_score < deployed_score - tolerance


@dataclass(frozen=True)
class DriftCheck:
    """The champion compared with the new files."""

    deployed_f1: float
    batch_f1: float
    psi: dict[str, float]
    drifted_columns: list[str]
    performance_drop: bool

    @property
    def detected(self) -> bool:
        return self.performance_drop or bool(self.drifted_columns)


# The steps of the loop. run_once below chains them; flows.py runs the same
# steps as Prefect tasks. Each step makes its own decisions, so the two cannot
# disagree.


def find_new_data(settings: Settings, champion: ModelVersion) -> list[str]:
    """Source files the champion was not trained on and that were not checked yet."""
    checked = read_record(settings.ingested_dir / CHECKED_RECORD)
    new_files = find_new_files(settings.source_dir, champion.trained_on | checked)
    logger.info("New data: %s", new_files or "none")
    return new_files


def check_drift(settings: Settings, champion: ModelVersion, new_files: list[str]) -> DriftCheck:
    """
    Compare the champion with the new files (F1 and PSI). Without drift, the
    files are recorded as checked, so the next run does not check them again.
    """
    s = settings
    batch = clean_dataset([pd.read_csv(s.source_dir / name) for name in new_files])
    deployed_f1 = champion.metrics["test_f1"]
    batch_f1 = score(champion.model, batch)
    psi = data_drift(champion.profile, monitored_columns(batch))
    result = DriftCheck(
        deployed_f1=deployed_f1,
        batch_f1=batch_f1,
        psi=psi,
        drifted_columns=[column for column, value in psi.items() if value >= s.psi_threshold],
        performance_drop=drift_detected(deployed_f1, batch_f1, s.f1_tolerance),
    )
    logger.info("Champion F1: %.4f on test data, %.4f on new data", deployed_f1, batch_f1)
    logger.info("Highest PSI: %s", {c: round(v, 3) for c, v in list(psi.items())[:3]})
    if not result.detected:
        add_to_record(new_files, s.ingested_dir / CHECKED_RECORD)
    return result


def retrain(settings: Settings, registry: Registry, new_files: list[str]) -> tuple[int, GateDecision]:
    """
    Hold out part of the new customers, train a challenger on the rest of the
    ingested data and put it through the promotion gate. If the gate rejects
    it, the new files are recorded as checked: the data is kept, but the loop
    does not retrain on it every run.
    """
    s = settings
    new_data = clean_dataset([pd.read_csv(s.source_dir / name) for name in new_files])
    held_out = split_recent(new_data, s.holdout_fraction, s.holdout_min_rows, seed=s.model.random_state)
    version = train_candidate(s, registry, held_out)
    decision = evaluate_and_promote(
        registry,
        version,
        s.test_data,
        s.promotion_tolerance,
        new_customers=held_out,
        new_customers_tolerance=s.new_customers_tolerance,
        fairness_tolerance=s.fairness_tolerance,
    )
    if not decision.promote:
        add_to_record(new_files, s.ingested_dir / CHECKED_RECORD)
    return version, decision


def summarize(
    champion: ModelVersion,
    new_files: list[str] | None = None,
    drift: DriftCheck | None = None,
    retrained: tuple[int, GateDecision] | None = None,
) -> MonitorResult:
    """What a run did, from what each step returned."""
    if not new_files:
        return MonitorResult(Outcome.NO_NEW_DATA, champion.version)
    details = dict(
        champion_version=champion.version,
        new_files=new_files,
        deployed_f1=drift.deployed_f1,
        batch_f1=drift.batch_f1,
        psi=drift.psi,
        drifted_columns=drift.drifted_columns,
        performance_drop=drift.performance_drop,
    )
    if retrained is None:
        return MonitorResult(Outcome.NO_DRIFT, **details)
    version, decision = retrained
    return MonitorResult(
        Outcome.PROMOTED if decision.promote else Outcome.REJECTED,
        challenger_version=version,
        new_model_f1=decision.f1(TEST_DATA),
        new_customers_f1=(
            (decision.f1(NEW_CUSTOMERS), decision.f1(NEW_CUSTOMERS, "champion"))
            if decision.f1(NEW_CUSTOMERS) is not None
            else None
        ),
        gate_reason=decision.reason,
        **details,
    )


def report(settings: Settings, champion: ModelVersion, new_files: list[str], result: MonitorResult) -> MonitorResult:
    """
    Write the monitoring reports of a run that found new files; the result then names their folder.

    If the run retrained, an incident note is written with them (incidents.py).
    A note that cannot be written is logged, never a reason for the loop to fail.
    """
    folder = write_reports(settings, champion, new_files, result)
    try:
        write_for(folder, IncidentWriter(settings.analyst.model, settings.analyst.effort))
    except Exception:
        logger.exception("The incident note of %s could not be written", folder)
    return replace(result, report=folder)


def run_once(settings: Settings, registry: Registry | None = None) -> MonitorResult:
    """Run one iteration of the monitoring loop."""
    s = settings
    registry = registry or Registry.from_settings(s)
    champion = registry.load(CHAMPION)
    new_files = find_new_data(s, champion)
    if not new_files:
        return summarize(champion)
    ingest(s.source_dir, s.ingested_dir)
    drift = check_drift(s, champion, new_files)
    if not drift.detected:
        result = summarize(champion, new_files, drift)
    else:
        logger.info("Drift detected: retraining")
        result = summarize(champion, new_files, drift, retrain(s, registry, new_files))
    return report(s, champion, new_files, result)
