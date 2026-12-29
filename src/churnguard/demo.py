"""
The public demo: a platform with a history, and the page that shows it.

`prepare` runs once, when the demo's image is built (deploy/huggingface/):
it trains the first champion on the reference data, replays a simulated
year of the monitoring loop for the page's timeline, then lets the real
loop check the shock month, so the deployed API has a monitoring report,
an analyst with drift to talk about, and possibly a second champion. Every
step is the platform's own code; only the data is simulated, and the page
says so.
"""

import logging
import shutil
from pathlib import Path

import pandas as pd

from churnguard.config import Settings

logger = logging.getLogger(__name__)

PAGE = Path(__file__).parent / "static" / "demo.html"
REPLAY_DIR = Path("runs/replay")
SIMULATED_DIR = Path("data/simulated")
REFERENCE_FILES = (Path("data/reference/train1.csv"), Path("data/reference/train2.csv"))
SHOCK_MONTH = 7


def prepare(settings: Settings, *, seed: int = 42) -> None:
    """Train the first champion, replay a simulated year, and monitor its shock month."""
    from churnguard.ingestion import ingest
    from churnguard.monitor import run_once
    from churnguard.promotion import evaluate_and_promote
    from churnguard.registry import CHAMPION, Registry
    from churnguard.simulation import REPLAY_FILE, replay, simulate_batches
    from churnguard.training import train_candidate

    s = settings
    registry = Registry.from_settings(s)
    if registry.version_of(CHAMPION) is not None:
        logger.info("The demo is already prepared")
        return

    s.source_dir.mkdir(parents=True, exist_ok=True)
    for path in REFERENCE_FILES:
        shutil.copy(path, s.source_dir / path.name)
    ingest(s.source_dir, s.ingested_dir)
    version = train_candidate(s, registry)
    decision = evaluate_and_promote(
        registry, version, s.test_data, s.promotion_tolerance, fairness_tolerance=s.fairness_tolerance
    )
    logger.info("First model, version %d: %s", version, decision.reason)

    batches = simulate_batches(pd.read_csv(REFERENCE_FILES[1]), SIMULATED_DIR, shock_month=SHOCK_MONTH, seed=seed)
    replay(SIMULATED_DIR, REPLAY_DIR, reference_file=REFERENCE_FILES[0], settings=s)
    logger.info("Replayed a simulated year into %s", REPLAY_DIR / REPLAY_FILE)

    shutil.copy(batches[SHOCK_MONTH - 1], s.source_dir)
    result = run_once(s, registry)
    logger.info("The loop checked %s: %s", batches[SHOCK_MONTH - 1].name, result.outcome.value)


def timeline() -> list[dict] | None:
    """The replayed year, month by month, or None if it was not prepared."""
    from churnguard.simulation import REPLAY_FILE

    path = REPLAY_DIR / REPLAY_FILE
    if not path.exists():
        return None
    frame = pd.read_csv(path).astype(object)
    return frame.where(frame.notna(), None).to_dict(orient="records")
