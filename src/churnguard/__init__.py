"""ChurnGuard: monitoring, retraining and re-deployment for a customer churn model."""

import os

__version__ = "2.0.0.dev0"

# MLflow and Prefect send anonymous usage data by default. ChurnGuard never
# sends data unasked: turned off here, before either is imported. setdefault,
# so a person can still opt in.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
