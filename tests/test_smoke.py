"""Smoke tests for package metadata and CLI entrypoint."""

from typer.testing import CliRunner

from edgebench import __version__
from edgebench.cli import app

runner = CliRunner()


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == f"edgebench {__version__}"
