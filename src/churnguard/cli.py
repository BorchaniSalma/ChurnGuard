"""
The `churnguard` command.

Each step of the lifecycle is a sub-command, so it can be run on its own
(`churnguard train`) or as the whole loop (`churnguard monitor`).
Run `churnguard --help` to list them.
"""

import json
import logging

import typer

from churnguard import __version__
from churnguard.config import get_settings

app = typer.Typer(help="ChurnGuard: monitor, retrain and re-deploy a churn model.", no_args_is_help=True)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"churnguard {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show debug logs."),
    version: bool = typer.Option(False, "--version", callback=_version, is_eager=True, help="Show the version."),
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
    typer.echo(f"Model saved to {run(s.ingested_dir / MERGED_DATA, s.model_dir)}")


@app.command()
def score() -> None:
    """Score the newly trained model on the test data and save its F1."""
    from churnguard.scoring import score as run

    s = get_settings()
    typer.echo(f"F1 = {run(s.model_dir, s.test_data, score_dir=s.model_dir):.4f}")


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
    outdated: bool = typer.Option(True, help="Check PyPI for outdated dependencies (needs network)."),
) -> None:
    """Print data, timing and dependency diagnostics as JSON."""
    from churnguard import diagnostics
    from churnguard.artifacts import MERGED_DATA

    s = get_settings()
    result = {
        "summary_statistics": diagnostics.summary_statistics(s.ingested_dir / MERGED_DATA),
        "missing_percentage": diagnostics.missing_percentage(s.ingested_dir / MERGED_DATA),
        "execution_time": diagnostics.execution_time(s.source_dir),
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
