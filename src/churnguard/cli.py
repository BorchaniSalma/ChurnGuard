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


@app.command()
def ingest() -> None:
    """Merge the CSV files of the source folder into one clean dataset."""
    from churnguard.ingestion import ingest as run

    s = get_settings()
    files = run(s.source_dir, s.ingested_dir)
    typer.echo(f"Ingested {len(files)} files into {s.ingested_dir}")


@app.command()
def train() -> None:
    """Train a new model on the ingested data."""
    from churnguard.artifacts import MERGED_DATA
    from churnguard.training import train as run

    s = get_settings()
    typer.echo(f"Model saved to {run(s.ingested_dir / MERGED_DATA, s.model_dir, s.model)}")


@app.command()
def score() -> None:
    """Score the newly trained model on the test data and save its F1."""
    from churnguard.scoring import evaluate
    from churnguard.scoring import score as run

    s = get_settings()
    typer.echo(f"F1 = {run(s.model_dir, s.test_data, score_dir=s.model_dir):.4f}")
    typer.echo(f"All metrics: {evaluate(s.model_dir, s.test_data)}")


@app.command()
def deploy() -> None:
    """Copy the newly trained model and its score to production."""
    from churnguard.deployment import deploy as run

    s = get_settings()
    run(s.model_dir, s.ingested_dir, s.production_dir)
    typer.echo(f"Deployed to {s.production_dir}")


@app.command()
def monitor() -> None:
    """Run the monitoring loop once: check for new data and drift, retrain if needed."""
    from churnguard.monitor import Outcome, run_once

    result = run_once(get_settings())
    typer.echo(result.outcome.value)
    if result.outcome is not Outcome.NO_NEW_DATA:
        typer.echo(f"  new files: {', '.join(result.new_files)}")
        typer.echo(
            f"  F1 of the deployed model: {result.deployed_f1:.3f} on test data, {result.batch_f1:.3f} on new data"
        )
        top = ", ".join(f"{column} {value:.3f}" for column, value in list(result.psi.items())[:3])
        typer.echo(f"  highest PSI: {top}")
    if result.new_model_f1 is not None:
        typer.echo(f"  F1 of the new model on test data: {result.new_model_f1:.3f}")


@app.command()
def report() -> None:
    """Save the confusion matrix of the deployed model on the test data."""
    from churnguard.reporting import save_confusion_matrix

    s = get_settings()
    typer.echo(f"Saved {save_confusion_matrix(s.production_dir, s.test_data, s.model_dir)}")


@app.command()
def diagnose(
    outdated: Annotated[bool, typer.Option(help="Check PyPI for outdated dependencies (needs network).")] = True,
) -> None:
    """Print data, timing and dependency diagnostics as JSON."""
    from churnguard import diagnostics
    from churnguard.artifacts import MERGED_DATA

    s = get_settings()
    result = {
        "summary_statistics": diagnostics.summary_statistics(s.ingested_dir / MERGED_DATA),
        "missing_percentage": diagnostics.missing_percentage(s.ingested_dir / MERGED_DATA),
        "execution_time": diagnostics.execution_time(s.source_dir, s.model),
        "outdated_packages": diagnostics.outdated_packages() if outdated else "skipped",
    }
    typer.echo(json.dumps(result, indent=2))


@app.command()
def serve(host: str = "127.0.0.1", port: int = 5000) -> None:
    """Run the API with Flask's development server."""
    from churnguard.api import create_app

    create_app().run(host=host, port=port)


@app.command("api-report")
def api_report() -> None:
    """Call every endpoint of the running API and save the answers."""
    from churnguard.api_client import collect_api_report

    s = get_settings()
    typer.echo(f"Saved {collect_api_report(s.api_url, s.test_data, s.model_dir)}")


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
        test_data=s.test_data,
        f1_tolerance=s.f1_tolerance,
        psi_threshold=s.psi_threshold,
        model_settings=s.model,
    )
    typer.echo(f"\n{'month':<8} {'shock':<6} {'F1 new data':>11} {'top PSI':>18}  decision")
    for row in timeline.itertuples():
        psi = f"{row.top_psi_column} {row.top_psi:.3f}"
        decision = f"retrained ({row.reasons})" if row.outcome == "REDEPLOYED" else "kept"
        shock = "yes" if row.shocked else ""
        typer.echo(f"{row.month:<8} {shock:<6} {row.batch_f1:>11.3f} {psi:>18}  {decision}")
    typer.echo(f"\nSaved to {workspace / REPLAY_FILE}")


def _reference_data(reference: list[Path]):
    import pandas as pd

    from churnguard.preprocessing import clean_dataset

    return clean_dataset([pd.read_csv(path) for path in reference])


REFERENCE_FILES = [Path("data/reference/train1.csv"), Path("data/reference/train2.csv")]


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
