"""
The model registry: every trained model, with its metrics and lineage, in MLflow.

Each training run records its parameters, metrics, the profile of its training
data, the files it was trained on and its confusion matrix, and registers the
model as a new version of the "churnguard" model. Two aliases say what a
version is for:

- challenger: the latest model trained, waiting for the promotion gate;
- champion: the model in production, used by the API and the monitoring loop.

The registry is either a folder on this machine (a SQLite database and an
artifact folder in mlflow_dir; `churnguard ui` browses it), or an MLflow
server when the tracking_uri setting is set, as in docker compose. With a
server, models are uploaded to it over HTTP, so any machine or container that
can reach it shares the same registry.
"""

import os

# Set before importing mlflow: keep its output quiet. (Telemetry is turned
# off in churnguard/__init__.py.)
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import logging
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
import skops
from matplotlib.figure import Figure
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

logger = logging.getLogger(__name__)
# MLflow warns on every model it logs that it cannot find pip: this project
# uses uv, and the model's requirements are stated explicitly in register().
logging.getLogger("mlflow.utils.environment").setLevel(logging.ERROR)

MODEL_NAME = "churnguard"
EXPERIMENT_NAME = "churnguard"
CHAMPION = "champion"
CHALLENGER = "challenger"
PROFILE_ARTIFACT = "reference_profile.json"
TRAINED_ON_ARTIFACT = "trained_on.txt"

# Models are saved with skops, which refuses to load any type that is not
# listed here (plain pickle would run any code a tampered file contains).
# Reviewed: scikit-learn's own classes for gradient-boosting trees, threshold
# tuning and F1 scoring. The tree predictor does not bound-check its node
# indices, so it is only safe for files we wrote: every model here comes from
# our own training runs, never from a file someone sends us.
TRUSTED_TYPES = [
    "functools.partial",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.metrics._classification.f1_score",
    "sklearn.metrics._scorer._CurveScorer",
    "sklearn.metrics._scorer._Scorer",
    "sklearn.model_selection._split.StratifiedKFold",
    "sklearn.utils._metadata_requests.MetadataRequest",
    "sklearn.utils._metadata_requests.MethodMetadataRequest",
    "sklearn.utils.validation.check_array",
]


class NoChampionError(LookupError):
    """No model has been promoted to champion yet."""

    def __init__(self) -> None:
        super().__init__(
            "No champion model yet: run `churnguard ingest`, `churnguard train`, then `churnguard promote`"
        )


@dataclass(frozen=True)
class ModelVersion:
    """A registered model and what was recorded with it."""

    version: int
    model: Any
    metrics: dict[str, float]
    profile: dict
    trained_on: set[str]
    run_id: str


class Registry:
    """The MLflow tracking store and model registry."""

    def __init__(self, tracking_uri: str, artifact_location: str | None = None) -> None:
        """
        Args:
            tracking_uri: Where MLflow keeps runs and the registry: a database
                (sqlite:///...) or a server (http://...).
            artifact_location: Where a new experiment stores its files. None
                lets the server decide (it then stores them itself).
        """
        self.tracking_uri = tracking_uri
        self._activate()
        self.client = MlflowClient(self.tracking_uri)
        experiment = self.client.get_experiment_by_name(EXPERIMENT_NAME)
        self.experiment_id = (
            experiment.experiment_id
            if experiment
            else self.client.create_experiment(EXPERIMENT_NAME, artifact_location=artifact_location)
        )

    @classmethod
    def local(cls, mlflow_dir: Path) -> "Registry":
        """A registry in a folder: mlflow_dir/mlflow.db and mlflow_dir/artifacts/."""
        folder = Path(mlflow_dir).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        return cls(f"sqlite:///{folder / 'mlflow.db'}", artifact_location=(folder / "artifacts").as_uri())

    @classmethod
    def from_settings(cls, settings) -> "Registry":
        """The MLflow server of tracking_uri if it is set, otherwise the folder mlflow_dir."""
        if settings.tracking_uri:
            return cls(settings.tracking_uri)
        return cls.local(settings.mlflow_dir)

    def _activate(self) -> None:
        # MLflow's fluent API (runs, artifacts, loading) uses a global URI
        mlflow.set_tracking_uri(self.tracking_uri)

    def register(
        self,
        model: Any,
        *,
        params: dict,
        metrics: dict[str, float],
        profile: dict,
        trained_on: set[str],
        input_example: pd.DataFrame,
        figures: dict[str, Figure] | None = None,
        documents: dict[str, dict] | None = None,
        tags: dict[str, str] | None = None,
    ) -> int:
        """Record a training run, register its model and make it the challenger.

        Returns:
            The new version number.
        """
        self._activate()
        with mlflow.start_run(experiment_id=self.experiment_id):
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.set_tags(tags or {})
            mlflow.log_dict(profile, PROFILE_ARTIFACT)
            mlflow.log_text("".join(f"{name}\n" for name in sorted(trained_on)), TRAINED_ON_ARTIFACT)
            for name, figure in (figures or {}).items():
                mlflow.log_figure(figure, name)
            for name, document in (documents or {}).items():
                mlflow.log_dict(document, name)
            # MLflow warns that integer columns cannot hold missing values; the
            # data contract already guarantees there are none.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer column")
                info = mlflow.sklearn.log_model(
                    model,
                    name="model",
                    registered_model_name=MODEL_NAME,
                    input_example=input_example,
                    skops_trusted_types=TRUSTED_TYPES,
                    # Stated, not inferred: faster, and exactly what loading needs
                    pip_requirements=[f"scikit-learn=={sklearn.__version__}", f"skops=={skops.__version__}"],
                )
        version = int(info.registered_model_version)
        self.client.set_registered_model_alias(MODEL_NAME, CHALLENGER, str(version))
        logger.info("Registered %s version %d as %s", MODEL_NAME, version, CHALLENGER)
        return version

    def version_of(self, alias: str) -> int | None:
        """The version an alias points to, or None."""
        try:
            return int(self.client.get_model_version_by_alias(MODEL_NAME, alias).version)
        except MlflowException:
            return None

    def load(self, version: int | str) -> ModelVersion:
        """Load a version by number, or by alias ("champion", "challenger")."""
        self._activate()
        if isinstance(version, str):
            number = self.version_of(version)
            if number is None:
                if version == CHAMPION:
                    raise NoChampionError()
                raise LookupError(f"No model version has the alias {version!r}")
            version = number
        details = self.client.get_model_version(MODEL_NAME, str(version))
        run = self.client.get_run(details.run_id)
        return ModelVersion(
            version=int(version),
            model=mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}"),
            metrics=run.data.metrics,
            profile=mlflow.artifacts.load_dict(f"runs:/{details.run_id}/{PROFILE_ARTIFACT}"),
            trained_on=set(mlflow.artifacts.load_text(f"runs:/{details.run_id}/{TRAINED_ON_ARTIFACT}").split()),
            run_id=details.run_id,
        )

    def promote(self, version: int) -> None:
        """Make a version the champion. One database update: never half-done."""
        self.client.set_registered_model_alias(MODEL_NAME, CHAMPION, str(version))
        logger.info("%s version %d is now the %s", MODEL_NAME, version, CHAMPION)

    def tag(self, version: int, key: str, value: str) -> None:
        """Attach a note to a version, such as the promotion gate's decision."""
        self.client.set_model_version_tag(MODEL_NAME, str(version), key, value)

    def versions(self) -> list[dict]:
        """Every version, newest first, with its aliases, main metrics and gate decision."""
        rows = []
        for found in self.client.search_model_versions(f"name='{MODEL_NAME}'"):
            # Search results leave out the aliases; fetching the version includes them
            details = self.client.get_model_version(MODEL_NAME, found.version)
            metrics = self.client.get_run(details.run_id).data.metrics
            rows.append(
                {
                    "version": int(details.version),
                    "aliases": ", ".join(details.aliases),
                    "test_f1": metrics.get("test_f1"),
                    "cv_f1": metrics.get("cv_f1"),
                    "gate": details.tags.get("gate", ""),
                }
            )
        return sorted(rows, key=lambda row: row["version"], reverse=True)


class ChampionCache:
    """The champion model, reloaded only when the champion alias moves.

    Looking up the alias takes a few milliseconds, so the API checks on every
    request and serves a newly promoted model without a restart.
    """

    def __init__(self, registry: Registry) -> None:
        self._registry = registry
        self._current: ModelVersion | None = None
        # The API answers requests in several threads: load a new model once
        self._lock = threading.Lock()

    def get(self) -> ModelVersion:
        version = self._registry.version_of(CHAMPION)
        if version is None:
            raise NoChampionError()
        with self._lock:
            if self._current is None or self._current.version != version:
                self._current = self._registry.load(version)
            return self._current
