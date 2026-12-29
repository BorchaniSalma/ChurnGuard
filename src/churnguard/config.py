"""
Typed settings for ChurnGuard.

Each value comes from the first of these that sets it:

1. arguments passed to ``Settings(...)`` (the tests use this),
2. environment variables prefixed ``CHURNGUARD_``, e.g. ``CHURNGUARD_MODEL_DIR``
   (how Docker and CI will configure it),
3. ``churnguard.toml`` in the folder you run from,
4. the defaults below.

Relative paths are relative to the folder you run from (the repository root).
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)


class ModelSettings(BaseModel):
    """
    Which model to train, and its hyperparameters.

    The defaults are scikit-learn's; churnguard.toml holds the values chosen
    with `churnguard tune`. Retraining always uses these fixed values, so it
    is fast and repeatable.
    """

    kind: Literal["gradient_boosting", "logistic_regression"] = "gradient_boosting"

    # Gradient boosting (HistGradientBoostingClassifier)
    learning_rate: float = Field(0.1, gt=0, le=1)
    max_iter: int = Field(100, ge=1)
    max_leaf_nodes: int = Field(31, ge=2)
    min_samples_leaf: int = Field(20, ge=1)
    l2_regularization: float = Field(0.0, ge=0)

    # Logistic regression
    C: float = Field(1.0, gt=0)

    threshold_folds: int = Field(5, ge=2)
    """Cross-validation folds used to choose the decision threshold."""

    random_state: int = 0


class AnalystSettings(BaseModel):
    """The LLM risk analyst of /analyze (analyst.py, decision 0024)."""

    model: str = "claude-haiku-5-5"
    # About 2,000 tokens in and 500 out per analysis: 200 a day cost about
    # $0.10 with Claude Haiku 5.5
    daily_limit: int = Field(200, ge=0)
    effort: Literal["low", "medium", "high"] = "low"


class Settings(BaseSettings):
    """Where the pipeline reads and writes its files."""

    model_config = SettingsConfigDict(
        env_prefix="CHURNGUARD_",
        env_nested_delimiter="__",  # CHURNGUARD_MODEL__LEARNING_RATE=0.05
        toml_file="churnguard.toml",
        extra="forbid",  # a typo in churnguard.toml is an error, not a silent default
        protected_namespaces=(),  # allow field names that start with "model_"
    )

    source_dir: Path = Path("data/source")
    """Folder where new batches of customer data (CSV) arrive."""

    ingested_dir: Path = Path("data/ingested")
    """Merged, cleaned data and the list of files it came from."""

    test_data: Path = Path("data/test/testdata.csv")
    """Held-out data used to score models."""

    mlflow_dir: Path = Path("mlruns")
    """MLflow tracking database and artifacts: every trained model and its
    metrics, with the champion and challenger aliases (see registry.py)."""

    tracking_uri: str | None = None
    """An MLflow server (http://host:port) to use instead of mlflow_dir, as in
    docker compose. Unset: the registry is the folder mlflow_dir."""

    reports_dir: Path = Path("reports")
    """Reports written on demand: confusion matrix, API answers, comparisons."""

    f1_tolerance: float = Field(0.05, ge=0, le=1)
    """Retrain when the deployed model's F1 on a new batch is more than this
    below its F1 on the test data."""

    psi_threshold: float = Field(0.1, gt=0)
    """Retrain when any column of a new batch has a PSI (see drift.py) of at
    least this against the training data. 0.1 means the population shifted."""

    model: ModelSettings = ModelSettings()
    analyst: AnalystSettings = AnalystSettings()
    """The model and its hyperparameters ([model] in churnguard.toml)."""

    promotion_tolerance: float = Field(0.03, ge=0, le=1)
    """Promote a challenger unless its F1 on the test data is more than this
    below the champion's (see promotion.py)."""

    new_customers_tolerance: float = Field(0.045, ge=0, le=1)
    # A challenger is also rejected if its recall gap between groups, by
    # gender or by country, is this much wider than the champion's
    # (decision 0021)
    fairness_tolerance: float = Field(0.06, ge=0, le=1)
    # Continuous integration also fails if PR-AUC drops by more than this
    # (two standard deviations between models trained on resampled data,
    # decision 0023)
    quality_pr_auc_tolerance: float = Field(0.02, ge=0, le=1)
    """Nor more than this below on the new customers held out from its
    training: F1 on a few hundred customers is noisier."""

    holdout_fraction: float = Field(0.5, gt=0, lt=1)
    """When the loop retrains, the share of the new customers held out from
    training to judge the challenger (see holdout.py)."""

    holdout_min_rows: int = Field(200, ge=1)
    """Hold out new customers only if there would be at least this many;
    otherwise the gate uses the test data alone."""

    monitor_every_minutes: int = Field(10, ge=1)
    """How often the monitoring flow runs, with `churnguard schedule`."""

    diagnostics_every_minutes: int = Field(60, ge=1)
    """How often the diagnostics flow runs, with `churnguard schedule`."""

    api_url: str = "http://127.0.0.1:8000"
    """Base URL of the running API, used by `churnguard api-report`."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings, env_settings, TomlConfigSettingsSource(settings_cls))


@lru_cache
def get_settings() -> Settings:
    """Load the settings once and reuse them."""
    return Settings()
