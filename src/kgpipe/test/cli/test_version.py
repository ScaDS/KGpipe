"""kgpipe --version reports the installed distribution version."""

from importlib.metadata import version

from click.testing import CliRunner

from kgpipe.cli.main import cli


def test_cli_version_matches_installed_package() -> None:
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"kgpipe, version {version('KGpipe')}"
