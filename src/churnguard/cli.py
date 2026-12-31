"""
The `churnguard` command.

Each step of the lifecycle is a sub-command, so it can be run on its own
(`churnguard train`) or as the whole loop (`churnguard monitor`).
Run `churnguard --help` to list them.
"""

import json
import logging
from pathlib import Path
from typing import Annotated

import typer

from churnguard import __version__
from churnguard.config import get_settings
from churnguard.simulation import Scenario

app = typer.Typer(help="ChurnGuard: monitor, retrain and re-deploy a churn model.", no_args_is_help=True)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"churnguard {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show debug logs.")] = False,
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    """Set up logging once for every command."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Prefect's client logs every HTTP request at INFO: keep only problems
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.DEBUG if verbose else logging.WARNING)


@app.command()
def ingest() -> None:
    """Merge the CSV files of the source folder into one clean dataset."""
    from churnguard.ingestion import ingest as run

    s = get_settings()
    files = run(s.source_dir, s.ingested_dir)
    typer.echo(f"Ingested {len(files)} files into {s.ingested_dir}")


@app.command()
def train() -> None:
    """Train a model on the ingested data and register it as the challenger."""
    from churnguard.registry import Registry
    from churnguard.training import train_candidate

    s = get_settings()
    registry = Registry.from_settings(s)
    version = train_candidate(s, registry)
    metrics = registry.load(version).metrics
    typer.echo(f"Registered version {version} as the challenger")
    typer.echo(", ".join(f"{name} {metrics[f'test_{name}']:.3f}" for name in ["f1", "recall", "precision", "roc_auc"]))
    typer.echo("Next: `churnguard promote` to put it through the promotion gate")


@app.command()
def bootstrap() -> None:
    """If there is no champion yet, ingest, train and promote a first model; otherwise do nothing."""
    from churnguard.ingestion import ingest
    from churnguard.promotion import evaluate_and_promote
    from churnguard.registry import CHAMPION, Registry
    from churnguard.training import train_candidate

    s = get_settings()
    registry = Registry.from_settings(s)
    champion = registry.version_of(CHAMPION)
    if champion is not None:
        typer.echo(f"Version {champion} is the champion: nothing to do")
        return
    ingest(s.source_dir, s.ingested_dir)
    version = train_candidate(s, registry)
    decision = evaluate_and_promote(
        registry, version, s.test_data, s.promotion_tolerance, fairness_tolerance=s.fairness_tolerance
    )
    typer.echo(f"Version {version}: {decision.reason}")


@app.command()
def incident() -> None:
    """Write (again) the incident note of the latest monitoring report, and print it."""
    from churnguard import incidents
    from churnguard.reports import latest_folder

    s = get_settings()
    folder = latest_folder(s.reports_dir)
    if folder is None:
        typer.echo("No monitoring report yet")
        raise typer.Exit(1)
    note = incidents.write_for(folder, incidents.IncidentWriter(s.analyst.model, s.analyst.effort))
    if note is None:
        typer.echo(f"{folder.name}: the loop did not retrain, so there is no incident")
        return
    typer.echo(incidents.as_markdown(note))


@app.command("demo-prepare")
def demo_prepare() -> None:
    """Prepare the public demo: a first champion, a replayed simulated year and one monitored month."""
    from churnguard.demo import prepare

    prepare(get_settings())
    typer.echo("The demo is ready: `churnguard serve` and open http://localhost:8000")


@app.command()
def promote(
    version: Annotated[int | None, typer.Option(help="Version to promote (default: the challenger).")] = None,
    force: Annotated[bool, typer.Option(help="Promote even if the gate rejects it.")] = False,
) -> None:
    """Make a model version the champion, if the promotion gate allows it."""
    from churnguard.promotion import evaluate_and_promote
    from churnguard.registry import CHALLENGER, Registry

    s = get_settings()
    registry = Registry.from_settings(s)
    if version is None:
        version = registry.version_of(CHALLENGER)
    if version is None:
        raise typer.BadParameter("No challenger: run `churnguard train` first")
    decision = evaluate_and_promote(
        registry, version, s.test_data, s.promotion_tolerance, force=force, fairness_tolerance=s.fairness_tolerance
    )
    typer.echo(f"Version {version}: {decision.reason}")
    if not decision.promote:
        raise typer.Exit(1)


@app.command()
def ui(port: Annotated[int, typer.Option(help="Port of the web interface.")] = 5001) -> None:
    """Browse runs, metrics and model versions in MLflow's web interface."""
    import os
    import subprocess
    import sys

    from churnguard.registry import Registry

    s = get_settings()
    if s.tracking_uri:
        typer.echo(f"The registry is the MLflow server at {s.tracking_uri}: its web interface is there")
        return
    registry = Registry.local(s.mlflow_dir)
    typer.echo(f"MLflow UI on http://127.0.0.1:{port} (Ctrl+C to stop)")
    command = [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", registry.tracking_uri, "--port", str(port)]
    # The UI is a separate program: pass on the settings that keep it local and quiet
    subprocess.run(command, env=os.environ | {"MLFLOW_DISABLE_TELEMETRY": "true", "MLFLOW_DISABLE_AGENT_HINT": "1"})


@app.command()
def models() -> None:
    """List the registered model versions, newest first."""
    from churnguard.registry import Registry

    rows = Registry.from_settings(get_settings()).versions()
    if not rows:
        typer.echo("No model registered yet: run `churnguard train`")
        return
    typer.echo(f"{'version':>7}  {'aliases':<20} {'test F1':>7}  gate")
    for row in rows:
        f1 = f"{row['test_f1']:.3f}" if row["test_f1"] is not None else "-"
        typer.echo(f"{row['version']:>7}  {row['aliases']:<20} {f1:>7}  {row['gate']}")


@app.command()
def monitor() -> None:
    """Run the monitoring loop once: check for new data and drift, retrain if needed."""
    from churnguard.monitor import Outcome, run_once

    result = run_once(get_settings())
    typer.echo(f"{result.outcome.value} (champion: version {result.champion_version})")
    if result.outcome is not Outcome.NO_NEW_DATA:
        typer.echo(f"  new files: {', '.join(result.new_files)}")
        typer.echo(f"  champion F1: {result.deployed_f1:.3f} on test data, {result.batch_f1:.3f} on new data")
        top = ", ".join(f"{column} {value:.3f}" for column, value in list(result.psi.items())[:3])
        typer.echo(f"  highest PSI: {top}")
    if result.challenger_version is not None:
        typer.echo(f"  challenger: version {result.challenger_version}, {result.gate_reason}")


@app.command()
def report() -> None:
    """Save the confusion matrix of the champion on the test data."""
    from churnguard.registry import CHAMPION, Registry
    from churnguard.reporting import save_confusion_matrix

    s = get_settings()
    champion = Registry.from_settings(s).load(CHAMPION)
    typer.echo(f"Saved {save_confusion_matrix(champion.model, s.test_data, s.reports_dir)}")


@app.command()
def diagnose(
    outdated: Annotated[bool, typer.Option(help="Check PyPI for outdated dependencies (needs network).")] = True,
) -> None:
    """Run the data, timing and dependency diagnostics; print and save them (the API serves them)."""
    from churnguard import diagnostics

    typer.echo(json.dumps(diagnostics.run_report(get_settings(), outdated=outdated), indent=2))


@app.command()
def schedule() -> None:
    """Run the monitoring and diagnostics flows on their schedules, with Prefect (replaces cron)."""
    from churnguard.flows import serve_flows

    s = get_settings()
    typer.echo(
        f"Monitoring every {s.monitor_every_minutes} min, diagnostics every {s.diagnostics_every_minutes} min"
        " (Ctrl+C to stop)"
    )
    serve_flows()


@app.command()
def serve(
    host: Annotated[
        str, typer.Option(help="Address to listen on; 0.0.0.0 for every interface (in Docker).")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
) -> None:
    """Run the API (documentation at /docs)."""
    import uvicorn

    from churnguard.api import create_app

    uvicorn.run(create_app(), host=host, port=port)


@app.command("api-report")
def api_report() -> None:
    """Call every endpoint of the running API and save the answers."""
    import httpx2

    from churnguard.api_client import collect_api_report

    s = get_settings()
    # /diagnostics times a training run, so allow it more than the default 5 seconds
    with httpx2.Client(base_url=s.api_url, timeout=120) as client:
        typer.echo(f"Saved {collect_api_report(client, s.test_data, s.reports_dir)}")


@app.command()
def simulate(
    months: Annotated[int, typer.Option(min=1, help="Number of monthly batches.")] = 12,
    rows: Annotated[int, typer.Option(min=50, help="Customers per month.")] = 600,
    scenario: Annotated[Scenario, typer.Option(help="What changes from the shock month on.")] = Scenario.ECONOMIC_SHOCK,
    shock_month: Annotated[int, typer.Option(min=1, help="First month of the shock (1 = the first month).")] = 7,
    seed: Annotated[int, typer.Option(help="Random seed: the same seed gives the same batches.")] = 42,
    pool: Annotated[Path, typer.Option(help="Real customers to sample from.")] = Path("data/reference/train2.csv"),
    output: Annotated[Path, typer.Option(help="Where to write the batches.")] = Path("data/simulated"),
) -> None:
    """Simulate monthly batches of customers, with an optional made-up shock."""
    import pandas as pd

    from churnguard.simulation import simulate_batches

    paths = simulate_batches(
        pd.read_csv(pool),
        output,
        months=months,
        rows_per_month=rows,
        scenario=scenario,
        shock_month=shock_month,
        seed=seed,
    )
    typer.echo(f"Wrote {len(paths)} simulated months to {output} (scenario: {scenario.value})")


@app.command()
def replay(
    batches: Annotated[Path, typer.Option(help="Batches written by `churnguard simulate`.")] = Path("data/simulated"),
    workspace: Annotated[Path, typer.Option(help="Folder for the replay (recreated each time).")] = Path("runs/replay"),
    reference: Annotated[Path, typer.Option(help="Data the first model is trained on.")] = Path(
        "data/reference/train1.csv"
    ),
) -> None:
    """Replay the monitoring loop month by month over simulated batches."""
    from churnguard.simulation import REPLAY_FILE
    from churnguard.simulation import replay as run

    s = get_settings()
    timeline = run(
        batches,
        workspace,
        reference_file=reference,
        settings=s,
    )
    typer.echo(f"\n{'month':<8} {'shock':<6} {'F1 new data':>11} {'top PSI':>18}  decision")
    for row in timeline.itertuples():
        psi = f"{row.top_psi_column} {row.top_psi:.3f}"
        decision = "kept" if not row.reasons else f"{row.reasons}: {row.gate}"
        shock = "yes" if row.shocked else ""
        typer.echo(f"{row.month:<8} {shock:<6} {row.batch_f1:>11.3f} {psi:>18}  {decision}")
    typer.echo(f"\nSaved to {workspace / REPLAY_FILE}")


def _reference_data(reference: list[Path]):
    import pandas as pd

    from churnguard.preprocessing import clean_dataset

    return clean_dataset([pd.read_csv(path) for path in reference])


REFERENCE_FILES = [Path("data/reference/train1.csv"), Path("data/reference/train2.csv")]


@app.command()
def quality(
    update: Annotated[bool, typer.Option(help="Record the measures as the new baseline instead of judging.")] = False,
    summary: Annotated[Path | None, typer.Option(help="Append a Markdown table to this file (CI job summary).")] = None,
    reference: Annotated[list[Path], typer.Option(help="Training data.")] = REFERENCE_FILES,
) -> None:
    """Train from the current code and settings, and fail if the model is worse than the baseline."""
    from churnguard.quality import BASELINE_FILE, as_markdown, judge, load_baseline, measure, save_baseline

    s = get_settings()
    current = measure(s, reference)
    if update:
        save_baseline(current)
        typer.echo(f"Baseline recorded in {BASELINE_FILE}: F1 {current['metrics']['f1']}")
        return
    baseline = load_baseline()
    decision = judge(current, baseline, s)
    table = as_markdown(current, baseline, decision)
    typer.echo(table)
    if summary:
        with summary.open("a") as file:
            file.write(table)
    if not decision.promote:
        raise typer.Exit(1)


@app.command()
def compare(
    folds: Annotated[int, typer.Option(min=2, help="Cross-validation folds.")] = 5,
    reference: Annotated[list[Path], typer.Option(help="Training data to compare on.")] = REFERENCE_FILES,
    output: Annotated[Path, typer.Option(help="Where to save the table (CSV).")] = Path("reports/model_comparison.csv"),
) -> None:
    """Compare the candidate models with cross-validation on the training data."""
    from churnguard.experiments import compare_models

    table = compare_models(_reference_data(reference), get_settings().model, folds)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output)
    typer.echo(table.to_string())
    typer.echo(f"\nSaved to {output}")


@app.command()
def tune(
    trials: Annotated[int, typer.Option(min=1, help="Number of Optuna trials.")] = 40,
    folds: Annotated[int, typer.Option(min=2, help="Cross-validation folds.")] = 5,
    seed: Annotated[int, typer.Option(help="Random seed of the search.")] = 0,
    reference: Annotated[list[Path], typer.Option(help="Training data to tune on.")] = REFERENCE_FILES,
    output: Annotated[Path, typer.Option(help="Where to save the result (JSON).")] = Path("reports/tuning.json"),
) -> None:
    """Search gradient-boosting hyperparameters with Optuna (cross-validated PR-AUC)."""
    try:
        from churnguard.experiments import as_toml
        from churnguard.experiments import tune as run
    except ImportError as e:  # pragma: no cover
        raise typer.BadParameter("Optuna is missing: run `uv sync` (it is in the experiments group)") from e

    result = run(_reference_data(reference), trials=trials, folds=folds, seed=seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    gain = result["best_pr_auc"] - result["default_pr_auc"]
    typer.echo(f"PR-AUC: {result['default_pr_auc']:.4f} with defaults, {result['best_pr_auc']:.4f} tuned ({gain:+.4f})")
    typer.echo(
        f"\nTo use these values, review them and put this in churnguard.toml:\n\n{as_toml(result['best_params'])}"
    )
    typer.echo(f"\nSaved to {output}")
