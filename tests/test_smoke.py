"""Smoke tests for package metadata and CLI entrypoints."""

from typer.testing import CliRunner

from edgebench import __version__
from edgebench.cli import app

runner = CliRunner()


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"edgebench {__version__}"


def test_probe_unreachable_backend_reports_error_in_json() -> None:
    result = runner.invoke(app, ["probe", "--ollama-url", "http://127.0.0.1:9", "--json"])
    assert result.exit_code == 0
    assert '"reachable": false' in result.stdout
