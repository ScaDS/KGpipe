"""Every command loads, usage errors exit 2, and discovery stays free of ML imports."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from kgpipe.cli.main import cli
from kgpipe.test.util import get_test_data_path

SUPPORTED_COMMANDS = {
    "clean", "config", "discover", "eval", "eval-new", "exec", "list", "plan",
    "registry", "report", "run", "search", "show", "task", "validate",
}


def _kgpipe(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "kgpipe.cli.main", *args],
        check=False, capture_output=True, text=True, cwd=cwd,
    )


def test_the_command_set_is_the_supported_one():
    assert set(cli.commands) == SUPPORTED_COMMANDS


def test_help_lists_every_command():
    result = _kgpipe("--help")

    assert result.returncode == 0, result.stderr
    for command in SUPPORTED_COMMANDS:
        assert f"\n  {command} " in result.stdout


@pytest.mark.parametrize("command", sorted(SUPPORTED_COMMANDS))
def test_command_help(command):
    result = CliRunner().invoke(cli, [command, "--help"])

    assert result.exit_code == 0, result.output
    assert "Usage:" in result.stdout


@pytest.mark.parametrize(
    "args, message",
    [
        (["no-such-command"], "No such command"),
        (["validate"], "Missing argument"),
        (["plan", "no-such-catalog.conf"], "does not exist"),
        (["exec", "--no-such-option"], "No such option"),
        (["list", "--type", "nothing"], "Invalid value"),
    ],
)
def test_usage_errors_exit_2_and_keep_stdout_empty(args, message):
    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 2, result.output
    assert message in result.stderr
    assert result.stdout == ""


def test_discovery_lists_tasks_without_importing_ml_packages():
    """Runs in a new interpreter, so it also holds where the ml extra is installed."""
    script = """
import json, sys
import kgpipe_tasks.tasks, kgpipe_llm.tasks
from kgpipe.common.catalog import task_catalog
names = [record["name"] for record in task_catalog()]
loaded = [m for m in ("torch", "transformers", "sentence_transformers") if m in sys.modules]
print("RESULT " + json.dumps({"names": names, "loaded": loaded}))
"""
    result = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    line = next(line for line in result.stdout.splitlines() if line.startswith("RESULT "))
    payload = json.loads(line.removeprefix("RESULT "))
    assert payload["loaded"] == []
    assert {"paris_entity_matching", "fusion_first_value", "llm_task_map_and_construct"} <= set(payload["names"])


def test_discover_command_registers_a_module(tmp_path: Path):
    module = tmp_path / "discovered_tasks.py"
    module.write_text(
        "from kgpipe.common import Registry, DataFormat\n"
        "@Registry.task(input_spec={'source': DataFormat.RDF_NTRIPLES},\n"
        "               output_spec={'result': DataFormat.RDF_NTRIPLES},\n"
        "               description='copy')\n"
        "def discovered_copy_task(inputs, outputs):\n"
        "    pass\n"
    )

    result = _kgpipe("discover", "--module-path", str(module), "--show-results")

    assert result.returncode == 0, result.stderr
    assert "discovered_copy_task" in result.stdout


def test_legacy_eval_reports_statistics_without_a_metric_config(tmp_path: Path, monkeypatch):
    """``kgpipe eval`` is deprecated (#42) and still ships in 0.x."""
    ontology = tmp_path / "ontology.ttl"
    ontology.write_text("<http://kg.org/products/Smartphone> a <http://www.w3.org/2002/07/owl#Class> .\n")
    monkeypatch.setenv("ONTOLOGY_PATH", str(ontology))
    report = tmp_path / "report.json"
    target = get_test_data_path("product_kg.ttl")

    result = CliRunner().invoke(cli, ["eval", str(target), "-a", "statistical", "-o", str(report)])

    assert result.exit_code == 0, result.output
    metrics = {
        metric["name"]: metric["value"]
        for aspect in json.loads(report.read_text())["aspect_results"]
        for metric in aspect["metrics"]
    }
    assert metrics["entity_count"] == 6
    assert metrics["triple_count"] == 16

    # Markdown is the other supported output format of the same report.
    markdown = tmp_path / "report.md"
    result = CliRunner().invoke(cli, ["eval", str(target), "-a", "statistical", "-o", str(markdown)])

    assert result.exit_code == 0, result.output
    assert "| entity_count | 6.0000 |" in markdown.read_text()
