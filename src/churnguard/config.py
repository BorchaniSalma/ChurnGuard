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

from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)


class Settings(BaseSettings):
    """Where the pipeline reads and writes its files."""

    model_config = SettingsConfigDict(
        env_prefix="CHURNGUARD_",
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

    model_dir: Path = Path("models/latest")
    """Where a newly trained model and its score are written."""

    production_dir: Path = Path("models/production")
    """The deployed model, its score and the files it was trained on."""

    f1_tolerance: float = Field(0.05, ge=0, le=1)
    """Retrain when the deployed model's F1 on a new batch is more than this
    below its F1 on the test data."""

    psi_threshold: float = Field(0.1, gt=0)
    """Retrain when any column of a new batch has a PSI (see drift.py) of at
    least this against the training data. 0.1 means the population shifted."""

    api_url: str = "http://127.0.0.1:5000"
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
