"""ChurnGuard: monitoring, retraining and re-deployment for a customer churn model."""

import os

__version__ = "2.0.0.dev0"

# MLflow, Prefect and Evidently send anonymous usage data by default.
# ChurnGuard never sends data unasked: turned off here, before any of them is
# imported. setdefault, so a person can still opt in.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
# Evidently checks DO_NOT_TRACK; the library it uses to send, ITERATIVE_DO_NOT_TRACK
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("ITERATIVE_DO_NOT_TRACK", "1")
