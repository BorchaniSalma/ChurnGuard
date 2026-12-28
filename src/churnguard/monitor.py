"""
The monitoring loop, meant to run on a schedule (see cronjob.txt):

1. Look for CSV files in the source folder that the deployed model has not
   been trained on. Stop if there are none.
2. Ingest all source data.
3. Score the deployed model on the ingested data. If it is not lower than
   the deployed score, there is no drift: stop.
4. Otherwise retrain, score the new model on the test data, deploy it and
   save its confusion matrix.
"""

import logging
from enum import StrEnum

from churnguard.artifacts import INGESTED_RECORD, MERGED_DATA, read_score
from churnguard.config import Settings
from churnguard.deployment import deploy
from churnguard.ingestion import find_new_files, ingest
from churnguard.reporting import save_confusion_matrix
from churnguard.scoring import score
from churnguard.training import train

logger = logging.getLogger(__name__)


class Outcome(StrEnum):
    """What one run of the loop did."""

    NO_NEW_DATA = "no new data"
    NO_DRIFT = "no drift: kept the deployed model"
    REDEPLOYED = "drift: retrained and re-deployed"


def drift_detected(deployed_score: float, new_score: float) -> bool:
    """Return True if the deployed model scores worse on the new data."""
    return new_score < deployed_score


def run_once(settings: Settings) -> Outcome:
    """Run one iteration of the monitoring loop."""
    s = settings
    new_files = find_new_files(s.source_dir, s.production_dir / INGESTED_RECORD)
    if not new_files:
        logger.info("No new data in %s", s.source_dir)
        return Outcome.NO_NEW_DATA
    logger.info("New data found: %s", new_files)

    ingest(s.source_dir, s.ingested_dir)

    # Model drift: score the deployed model on the newly ingested data
    deployed_score = read_score(s.production_dir)
    new_score = score(s.production_dir, s.ingested_dir / MERGED_DATA)
    logger.info("Deployed F1: %.4f, F1 on new data: %.4f", deployed_score, new_score)
    if not drift_detected(deployed_score, new_score):
        return Outcome.NO_DRIFT

    logger.info("Model drift detected: retraining and re-deploying")
    train(s.ingested_dir / MERGED_DATA, s.model_dir)
    # Score the model that was just trained, not the deployed one, and keep
    # its score next to it so that deployment copies the matching score.
    score(s.model_dir, s.test_data, score_dir=s.model_dir)
    deploy(s.model_dir, s.ingested_dir, s.production_dir)
    save_confusion_matrix(s.production_dir, s.test_data, s.model_dir)
    return Outcome.REDEPLOYED
