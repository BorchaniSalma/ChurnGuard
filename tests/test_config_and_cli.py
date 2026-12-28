from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from churnguard import __version__
from churnguard.cli import app
from churnguard.config import Settings, get_settings

runner = CliRunner()


def test_settings_come_from_the_toml_file_then_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "churnguard.toml").write_text('model_dir = "from_toml"\nsource_dir = "from_toml"\n')
    monkeypatch.setenv("CHURNGUARD_SOURCE_DIR", "from_env")

    s = Settings()

    assert s.model_dir == Path("from_toml")
    assert s.source_dir == Path("from_env")  # environment wins over the file
    assert s.production_dir == Path("production_deployment")  # default


def test_a_typo_in_the_settings_file_is_an_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "churnguard.toml").write_text('modle_dir = "oops"\n')
    with pytest.raises(ValidationError, match="modle_dir"):
        Settings()


@pytest.fixture
def cli_settings(deployed, monkeypatch):
    """Point the CLI at the test workspace through environment variables."""
    for field in ["source_dir", "ingested_dir", "test_data", "model_dir", "production_dir"]:
        monkeypatch.setenv(f"CHURNGUARD_{field.upper()}", str(getattr(deployed, field)))
    get_settings.cache_clear()
    yield deployed
    get_settings.cache_clear()


def test_cli_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_cli_monitor_without_new_data(cli_settings):
    result = runner.invoke(app, ["monitor"])
    assert result.exit_code == 0, result.output
    assert "no new data" in result.output


def test_cli_manual_lifecycle(cli_settings):
    for command in ["ingest", "train", "score", "deploy", "report"]:
        result = runner.invoke(app, [command])
        assert result.exit_code == 0, (command, result.output)
    assert (cli_settings.model_dir / "confusionmatrix.png").exists()

    result = runner.invoke(app, ["diagnose", "--no-outdated"])
    assert result.exit_code == 0, result.output
    assert '"execution_time"' in result.output
