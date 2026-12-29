"""
Simulated months of new customers, with drift you control, and a replay of
the monitoring loop over them.

THE DATA IS SIMULATED. Each month is a random sample, with replacement, of
real customers from a pool the first model never saw, given new ids. From
shock_month on, the scenario changes the customers:

- none: every month comes from the same population.
- economic-shock: a made-up economic shock in Germany. For German customers,
  balances fall by 40%, half of the active members become inactive, and 40%
  of those who would have stayed leave. The numbers are chosen to make a
  visible change, not taken from a real event.
"""

import json
import logging
import shutil
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd

from churnguard.config import Settings
from churnguard.ingestion import ingest
from churnguard.monitor import MonitorResult, run_once
from churnguard.promotion import evaluate_and_promote
from churnguard.registry import Registry
from churnguard.training import train_candidate

logger = logging.getLogger(__name__)

MANIFEST_FILE = "simulation.json"
REPLAY_MARKER = ".churnguard-replay"
REPLAY_FILE = "replay.csv"


class Scenario(StrEnum):
    NONE = "none"
    ECONOMIC_SHOCK = "economic-shock"


def economic_shock(batch: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Apply the made-up German economic shock to a batch (see module docstring)."""
    batch = batch.copy()
    german = batch["Geography"] == "Germany"
    batch.loc[german, "Balance"] = (batch.loc[german, "Balance"] * 0.6).round(2)

    active = batch.index[german & (batch["IsActiveMember"] == 1)]
    batch.loc[rng.choice(active, len(active) // 2, replace=False), "IsActiveMember"] = 0

    stayed = batch.index[german & (batch["Exited"] == 0)]
    batch.loc[rng.choice(stayed, int(len(stayed) * 0.4), replace=False), "Exited"] = 1
    return batch


def simulate_batches(
    pool: pd.DataFrame,
    output_dir: Path,
    *,
    months: int = 12,
    rows_per_month: int = 600,
    scenario: Scenario = Scenario.ECONOMIC_SHOCK,
    shock_month: int = 7,
    start: str = "2025-01",
    seed: int = 42,
) -> list[Path]:
    """
    Write one CSV per month (batch_YYYY_MM.csv) and a manifest (simulation.json)
    saying how they were made. Earlier batches in output_dir are removed.

    Returns:
        Paths of the batch files, in month order.
    """
    scenario = Scenario(scenario)
    if scenario is Scenario.ECONOMIC_SHOCK and not 1 <= shock_month <= months:
        raise ValueError(f"shock_month must be between 1 and {months}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("batch_*.csv"):
        old.unlink()

    rng = np.random.default_rng(seed)
    first = pd.Period(start, freq="M")
    paths, entries = [], []
    for index in range(months):
        month = first + index
        batch = pool.sample(rows_per_month, replace=True, random_state=rng).reset_index(drop=True)
        ids = np.arange(rows_per_month) + index * rows_per_month
        batch["RowNumber"] = 100_000 + ids
        batch["CustomerId"] = 50_000_000 + ids
        shocked = scenario is Scenario.ECONOMIC_SHOCK and index + 1 >= shock_month
        if shocked:
            batch = economic_shock(batch, rng)

        path = output_dir / f"batch_{month.strftime('%Y_%m')}.csv"
        batch.to_csv(path, index=False)
        paths.append(path)
        entries.append({"file": path.name, "month": str(month), "shocked": shocked})

    manifest = {
        "simulated": True,
        "note": "Sampled from real customers; the shock is made up. Not real data about any month.",
        "scenario": scenario.value,
        "shock_month": shock_month if scenario is Scenario.ECONOMIC_SHOCK else None,
        "rows_per_month": rows_per_month,
        "seed": seed,
        "files": entries,
    }
    (output_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2))
    logger.info("Simulated %d months in %s", months, output_dir)
    return paths


def _replay_row(month: dict, result: MonitorResult) -> dict:
    top_column, top_psi = next(iter(result.psi.items()), (None, None))
    reasons = (["F1 drop"] if result.performance_drop else []) + [f"PSI {c}" for c in result.drifted_columns]
    gate = ""
    if result.challenger_version is not None:
        # "promoted", or "rejected, worse on ..." / "rejected, less fair by ...": the gate's reason without its numbers
        verdict = result.gate_reason.split(":", 1)[0]
        if result.new_customers_f1:
            new, old = result.new_customers_f1
            gate = f"v{result.challenger_version} {verdict} (F1 on new customers {new:.3f} vs {old:.3f})"
        else:
            gate = f"v{result.challenger_version} {verdict} (F1 {result.new_model_f1:.3f} vs {result.deployed_f1:.3f})"
    return {
        "month": month["month"],
        "shocked": month["shocked"],
        "outcome": result.outcome.name,
        "champion": result.champion_version,
        "deployed_f1": result.deployed_f1,
        "batch_f1": result.batch_f1,
        "top_psi_column": top_column,
        "top_psi": top_psi,
        "reasons": "; ".join(reasons),
        "challenger": result.challenger_version,
        "new_model_f1": result.new_model_f1,
        "new_customers_f1": result.new_customers_f1[0] if result.new_customers_f1 else None,
        "champion_new_customers_f1": result.new_customers_f1[1] if result.new_customers_f1 else None,
        "gate": gate,
    }


def replay(
    batches_dir: Path,
    workspace: Path,
    *,
    reference_file: Path,
    settings: Settings,
) -> pd.DataFrame:
    """
    Replay the monitoring loop over simulated months, in a separate workspace.

    A first model is trained on reference_file and promoted in the workspace's
    own registry; then each month's batch arrives in turn and the loop runs
    once, with the given settings (thresholds, gate, model) but the
    workspace's folders. The real registry is never touched.

    Returns:
        One row per month (also saved as replay.csv in the workspace).
    """
    batches_dir, workspace = Path(batches_dir), Path(workspace)
    manifest = json.loads((batches_dir / MANIFEST_FILE).read_text())
    if workspace.exists():
        if not (workspace / REPLAY_MARKER).exists():
            raise FileExistsError(f"{workspace} exists and is not a replay workspace: choose another folder")
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    (workspace / REPLAY_MARKER).touch()

    s = settings.model_copy(
        update={
            "source_dir": workspace / "source",
            "ingested_dir": workspace / "ingested",
            "mlflow_dir": workspace / "mlruns",
            "reports_dir": workspace / "reports",
            "tracking_uri": None,
        }
    )
    s.source_dir.mkdir()
    shutil.copy(reference_file, s.source_dir)
    registry = Registry.local(s.mlflow_dir)
    ingest(s.source_dir, s.ingested_dir)
    evaluate_and_promote(
        registry,
        train_candidate(s, registry),
        s.test_data,
        s.promotion_tolerance,
        fairness_tolerance=s.fairness_tolerance,
    )

    rows = []
    for month in manifest["files"]:
        shutil.copy(batches_dir / month["file"], s.source_dir)
        rows.append(_replay_row(month, run_once(s, registry)))
    timeline = pd.DataFrame(rows)
    timeline.to_csv(workspace / REPLAY_FILE, index=False)
    return timeline
