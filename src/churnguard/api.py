"""
HTTP API: predictions of the champion model, its score and diagnostics.

Run it with `churnguard serve` (development) or gunicorn:
    gunicorn "churnguard.api:create_app()"

The champion is looked up on every request (a few milliseconds) and reloaded
only when it changes, so a newly promoted model is served without a restart.
"""

import logging

import pandas as pd
from flask import Flask, jsonify, request

from churnguard import diagnostics
from churnguard.artifacts import MERGED_DATA
from churnguard.config import Settings, get_settings
from churnguard.preprocessing import clean_dataset, split_features_target
from churnguard.registry import ChampionCache, NoChampionError, Registry

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, registry: Registry | None = None) -> Flask:
    """
    Build the Flask app.

    A factory rather than a module-level app, so that tests (and later,
    other deployments) can give it their own settings.
    """
    s = settings or get_settings()
    champion = ChampionCache(registry or Registry(s.mlflow_dir))
    app = Flask(__name__)

    @app.errorhandler(NoChampionError)
    def no_champion(error):
        return jsonify({"error": str(error)}), 503

    @app.post("/prediction")
    def prediction():
        """Predict churn for every row of a CSV file on the server.

        Body: {"file_name": "path/to/file.csv"}
        """
        try:
            data = clean_dataset(pd.read_csv(request.get_json()["file_name"]))
        except (KeyError, TypeError, FileNotFoundError, pd.errors.ParserError) as e:
            return jsonify({"error": f"Expected a JSON body with a readable 'file_name': {e}"}), 400
        features, _ = split_features_target(data)
        return jsonify(champion.get().model.predict(features).tolist())

    @app.get("/scoring")
    def scoring():
        """F1 score of the champion on the test data, and its version."""
        current = champion.get()
        return jsonify({"score": current.metrics["test_f1"], "version": current.version})

    @app.get("/summarystats")
    def summary_stats():
        """Mean, median and standard deviation of each feature."""
        return jsonify(diagnostics.summary_statistics(s.ingested_dir / MERGED_DATA))

    @app.get("/diagnostics")
    def diagnostics_report():
        """Missing data, pipeline timing and outdated dependencies."""
        return jsonify(
            {
                "missing_percentage": diagnostics.missing_percentage(s.ingested_dir / MERGED_DATA),
                "execution_time": diagnostics.execution_time(s.source_dir, s.model),
                "outdated_packages": diagnostics.outdated_packages(),
            }
        )

    return app
