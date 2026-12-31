"""
Monitoring reports: what a person reads after a run of the loop found new data.

Each report is a folder in reports_dir/monitoring/, named after the time of
the run (UTC), with:

- data_drift.html: Evidently's data drift report, the new files against the
  files the champion was trained on, column by column;
- quality.html: Evidently's classification report, the champion on the new
  files against the champion on the test data;
- summary.json: the numbers of both, the PSI of each column and the loop's
  decision, for programs (the API serves the latest one).

Evidently's drift tests are reported, not acted on: the loop retrains on F1
and PSI (see drift.py). On 40 simulated months without a shock, Evidently's
default tests flagged a column in 6, PSI in none (decision 0019).
"""

import json
import logging
import warnings
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from churnguard.config import Settings
from churnguard.preprocessing import TARGET_COLUMN, clean_dataset, split_features_target
from churnguard.registry import ModelVersion
from churnguard.scoring import evaluate

logger = logging.getLogger(__name__)

MONITORING_DIR = "monitoring"
SUMMARY_FILE = "summary.json"
DRIFT_REPORT = "data_drift.html"
QUALITY_REPORT = "quality.html"

NUMERICAL = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]
CATEGORICAL = ["Geography", "Gender", "HasCrCard", "IsActiveMember"]
PREDICTION, PROBABILITY = "prediction", "probability"


def _read(source_dir: Path, names) -> pd.DataFrame:
    missing = sorted(name for name in names if not (source_dir / name).exists())
    if missing:
        raise FileNotFoundError(f"Files the report needs are no longer in {source_dir}: {', '.join(missing)}")
    return pd.concat([pd.read_csv(source_dir / name) for name in sorted(names)], ignore_index=True)


def _with_predictions(model, raw: pd.DataFrame) -> pd.DataFrame:
    """The raw columns Evidently shows, with the model's predictions on them."""
    cleaned = clean_dataset(raw)
    X, y = split_features_target(cleaned)
    result = raw.loc[cleaned.index, NUMERICAL + CATEGORICAL].assign(**{TARGET_COLUMN: y})
    return result.assign(**{PREDICTION: model.predict(X), PROBABILITY: model.predict_proba(X)[:, 1]})


def _evidently_reports(model, training: pd.DataFrame, new: pd.DataFrame, test: pd.DataFrame):
    # Imported here: Evidently takes a few seconds to import, and only the
    # loop needs it, not the API or the other commands.
    from evidently import BinaryClassification, DataDefinition, Dataset, Report
    from evidently.presets import ClassificationPreset, DataDriftPreset

    # Drift: the target is one more category (how many customers leave);
    # quality: it is what the predictions are compared with.
    columns = NUMERICAL + CATEGORICAL + [TARGET_COLUMN]
    drift_definition = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL + [TARGET_COLUMN])
    quality_definition = DataDefinition(
        numerical_columns=NUMERICAL,
        categorical_columns=CATEGORICAL,
        classification=[
            BinaryClassification(
                target=TARGET_COLUMN, prediction_labels=PREDICTION, prediction_probas=PROBABILITY, pos_label=1
            )
        ],
    )

    new, training, test = (_with_predictions(model, df) for df in (new, training, test))
    with warnings.catch_warnings():  # numerical warnings from scipy on small or constant columns
        warnings.simplefilter("ignore", RuntimeWarning)
        drift = Report([DataDriftPreset(columns=columns)]).run(
            Dataset.from_pandas(new[columns], data_definition=drift_definition),
            Dataset.from_pandas(training[columns], data_definition=drift_definition),
        )
        quality = Report([ClassificationPreset()]).run(
            Dataset.from_pandas(new, data_definition=quality_definition),
            Dataset.from_pandas(test, data_definition=quality_definition),
        )
    return drift, quality


def _column_drift(drift_snapshot) -> dict[str, dict]:
    """Evidently's test of each column: method, score, threshold, and whether it flags drift."""
    result = {}
    for metric in drift_snapshot.dict()["metrics"]:
        config = metric.get("config", {})
        if config.get("type", "").endswith("ValueDrift"):
            score = round(float(metric["value"]), 4)
            result[config["column"]] = {
                "method": config["method"],
                "score": score,
                "threshold": config["threshold"],
                "drifted": score >= config["threshold"],
            }
    return result


def write_reports(settings: Settings, champion: ModelVersion, new_files: list[str], result) -> Path:
    """
    Write the reports of one run of the loop.

    Args:
        champion: The model in production when the files arrived.
        result: The run's MonitorResult (see monitor.py).

    Returns:
        The report's folder.
    """
    s = settings
    new = _read(s.source_dir, new_files)
    training = _read(s.source_dir, champion.trained_on)
    test = pd.read_csv(s.test_data)
    drift, quality = _evidently_reports(champion.model, training, new, test)

    folder = Path(s.reports_dir) / MONITORING_DIR / datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%S.%fZ")
    folder.mkdir(parents=True)
    drift.save_html(str(folder / DRIFT_REPORT))
    quality.save_html(str(folder / QUALITY_REPORT))

    summary = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "champion_version": champion.version,
        "new_files": new_files,
        "rows": len(new),
        "decision": result.outcome.value,
        "gate": result.gate_reason,
        "challenger_version": result.challenger_version,
        "data_drift": {
            "psi": {column: round(value, 4) for column, value in result.psi.items()},
            "psi_threshold": s.psi_threshold,
            "retrain_on": (["F1 drop"] if result.performance_drop else [])
            + [f"PSI {column}" for column in result.drifted_columns],
            "evidently": _column_drift(drift),
        },
        "quality": {"test_data": evaluate(champion.model, test), "new_files": evaluate(champion.model, new)},
        # The drift measures miss a rise of churn (decision 0019): the share
        # of leavers, for the alert on it (decision 0020)
        "leaver_share": {
            "training": round(float(training[TARGET_COLUMN].mean()), 4),
            "new_files": round(float(new[TARGET_COLUMN].mean()), 4),
        },
        "reports": {"data_drift": DRIFT_REPORT, "quality": QUALITY_REPORT},
    }
    (folder / SUMMARY_FILE).write_text(json.dumps(summary, indent=2))
    logger.info("Monitoring report: %s", folder)
    return folder


def as_markdown(folder: Path) -> str:
    """The summary of a report as a short Markdown page (shown in the Prefect UI)."""
    summary = json.loads((Path(folder) / SUMMARY_FILE).read_text())
    drift = summary["data_drift"]
    lines = [
        f"**{summary['decision']}** ({summary['rows']} new customers: {', '.join(summary['new_files'])})",
        "",
        f"Champion: version {summary['champion_version']}. F1 on the new files "
        f"{summary['quality']['new_files']['f1']:.3f}, on the test data {summary['quality']['test_data']['f1']:.3f}.",
    ]
    if summary["gate"]:
        lines += ["", f"Gate, version {summary['challenger_version']}: {summary['gate']}"]
    lines += [
        "",
        f"| Column | PSI (retrain at {drift['psi_threshold']}) | Evidently test | Evidently score | Evidently flags |",
        "|---|---|---|---|---|",
    ]
    for column, psi in drift["psi"].items():
        test = drift["evidently"].get(column, {})
        flagged = "yes" if test.get("drifted") else ""
        lines.append(f"| {column} | {psi:.3f} | {test.get('method', '')} | {test.get('score', '')} | {flagged} |")
    lines += ["", f"Full reports: `{folder}/{DRIFT_REPORT}` and `{QUALITY_REPORT}`"]
    from churnguard.incidents import INCIDENT_FILE
    from churnguard.incidents import as_markdown as incident_markdown

    if (Path(folder) / INCIDENT_FILE).exists():
        lines += ["", incident_markdown(json.loads((Path(folder) / INCIDENT_FILE).read_text()))]
    return "\n".join(lines)


def latest_folder(reports_dir: Path) -> Path | None:
    """The folder of the most recent report, or None if there is none."""
    summaries = sorted((Path(reports_dir) / MONITORING_DIR).glob(f"*/{SUMMARY_FILE}"))
    return summaries[-1].parent if summaries else None


def latest_summary(reports_dir: Path) -> dict | None:
    """The summary of the most recent report, or None if there is none."""
    folder = latest_folder(reports_dir)
    return json.loads((folder / SUMMARY_FILE).read_text()) if folder else None
