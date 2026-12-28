"""
HTTP API: predictions, the deployed score and diagnostics.

Run it with `churnguard serve` (development) or gunicorn:
    gunicorn "churnguard.api:create_app()"
"""

import logging

import pandas as pd
from flask import Flask, jsonify, request

from churnguard import diagnostics
from churnguard.artifacts import MERGED_DATA, read_score
from churnguard.config import Settings, get_settings
from churnguard.preprocessing import clean_dataset, split_features_target

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> Flask:
    """
    Build the Flask app.

    A factory rather than a module-level app, so that tests (and later,
    other deployments) can give it their own settings.
    """
    s = settings or get_settings()
    app = Flask(__name__)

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
        return jsonify(diagnostics.predict(s.production_dir, features).tolist())

    @app.get("/scoring")
    def scoring():
        """F1 score of the deployed model on the test data."""
        return jsonify({"score": read_score(s.production_dir)})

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
