"""
Deployment: copy a trained model, its score and its data lineage to production.
"""

import logging
import shutil
from pathlib import Path

from churnguard.artifacts import INGESTED_RECORD, MODEL_FILE, PROFILE_FILE, SCORE_FILE

logger = logging.getLogger(__name__)


def deploy(model_dir: Path, ingested_dir: Path, production_dir: Path) -> None:
    """
    Copy the model, its score and its training-data profile from model_dir,
    and the list of files it was trained on from ingested_dir, into
    production_dir.

    Every file is checked before anything is copied: a half-copied deployment
    (new model, old score) is worse than no deployment at all.

    Raises:
        FileNotFoundError: If any file is missing. Nothing is copied then.
    """
    files = {
        MODEL_FILE: Path(model_dir) / MODEL_FILE,
        SCORE_FILE: Path(model_dir) / SCORE_FILE,
        PROFILE_FILE: Path(model_dir) / PROFILE_FILE,
        INGESTED_RECORD: Path(ingested_dir) / INGESTED_RECORD,
    }
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Cannot deploy, missing: {', '.join(missing)}")

    production_dir = Path(production_dir)
    production_dir.mkdir(parents=True, exist_ok=True)
    for name, source in files.items():
        shutil.copy(source, production_dir / name)
    logger.info("Deployed the model in %s to %s", model_dir, production_dir)
