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
    (tmp_path / "churnguard.toml").write_text('reports_dir = "from_toml"\nsource_dir = "from_toml"\n')
    monkeypatch.setenv("CHURNGUARD_SOURCE_DIR", "from_env")

    s = Settings()

    assert s.reports_dir == Path("from_toml")
    assert s.source_dir == Path("from_env")  # environment wins over the file
    assert s.mlflow_dir == Path("mlruns")  # default


def test_a_typo_in_the_settings_file_is_an_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "churnguard.toml").write_text('mlflow_dri = "oops"\n')
    with pytest.raises(ValidationError, match="mlflow_dri"):
        Settings()


def fast_model(monkeypatch):
    """The small test model, through nested environment variables."""
    monkeypatch.setenv("CHURNGUARD_MODEL__MAX_ITER", "30")
    monkeypatch.setenv("CHURNGUARD_MODEL__THRESHOLD_FOLDS", "2")


def test_cli_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_cli_monitor_without_new_data(env_settings):
    result = runner.invoke(app, ["monitor"])
    assert result.exit_code == 0, result.output
    assert "no new data (champion: version 1)" in result.output


def test_cli_manual_lifecycle(env_settings):
    def run(*args):
        result = runner.invoke(app, list(args))
        assert result.exit_code == 0, (args, result.output)
        return result.output

    assert "Ingested 1 files" in run("ingest")
    assert "Registered version 2 as the challenger" in run("train")
    # Same data and settings as version 1, so the gate lets it through
    assert "Version 2: promoted: on test data (2000), challenger F1" in run("promote")
    assert "Version 2: already the champion" in runner.invoke(app, ["promote"]).output
    assert "Saved" in run("report")
    assert (env_settings.reports_dir / "confusion_matrix.png").exists()

    table = run("models").splitlines()
    assert table[1].split()[:3] == ["2", "challenger,", "champion"]
    assert table[2].split()[0] == "1"

    result = runner.invoke(app, ["diagnose", "--no-outdated"])
    assert result.exit_code == 0, result.output
    assert '"execution_time"' in result.output


def test_cli_simulate_and_replay(tmp_path, monkeypatch):
    fast_model(monkeypatch)
    get_settings.cache_clear()
    batches, workspace = tmp_path / "batches", tmp_path / "replay"
    result = runner.invoke(app, ["simulate", "--months", "2", "--shock-month", "2", "--output", str(batches)])
    assert result.exit_code == 0, result.output
    assert "2 simulated months" in result.output

    result = runner.invoke(app, ["replay", "--batches", str(batches), "--workspace", str(workspace)])
    assert result.exit_code == 0, result.output
    assert "2025-02  yes" in result.output
    assert "PSI Balance" in result.output


def test_model_settings_from_the_toml_table_and_nested_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "churnguard.toml").write_text("[model]\nkind = 'logistic_regression'\nC = 0.5\n")
    monkeypatch.setenv("CHURNGUARD_MODEL__C", "2.0")

    s = Settings()

    assert s.model.kind == "logistic_regression"
    assert s.model.C == 2.0
    assert s.model.max_iter == 100  # default


def test_an_unknown_model_kind_is_an_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "churnguard.toml").write_text("[model]\nkind = 'xgboost'\n")
    with pytest.raises(ValidationError, match="kind"):
        Settings()


def test_cli_ui_starts_mlflow_on_the_registry_without_telemetry(env_settings, monkeypatch):
    import subprocess

    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, env: calls.append((command, env)))

    result = runner.invoke(app, ["ui", "--port", "5050"])

    assert result.exit_code == 0, result.output
    [(command, env)] = calls
    assert command[-4:] == ["--backend-store-uri", f"sqlite:///{env_settings.mlflow_dir}/mlflow.db", "--port", "5050"]
    assert env["MLFLOW_DISABLE_TELEMETRY"] == "true"


def test_cli_bootstrap_trains_a_first_model_once(workspace, monkeypatch):
    for field in ["source_dir", "ingested_dir", "test_data", "mlflow_dir", "reports_dir"]:
        monkeypatch.setenv(f"CHURNGUARD_{field.upper()}", str(getattr(workspace, field)))
    fast_model(monkeypatch)
    get_settings.cache_clear()

    first = runner.invoke(app, ["bootstrap"])
    again = runner.invoke(app, ["bootstrap"])
    get_settings.cache_clear()

    assert first.exit_code == 0, first.output
    assert "Version 1: no champion yet" in first.output
    assert "Version 1 is the champion: nothing to do" in again.output


def test_cli_schedule_serves_the_flows(monkeypatch):
    import churnguard.flows

    served = []
    monkeypatch.setattr(churnguard.flows, "serve_flows", lambda: served.append(True))

    result = runner.invoke(app, ["schedule"])

    assert result.exit_code == 0, result.output
    assert served == [True]
    assert "Monitoring every 10 min, diagnostics every 60 min" in result.output
