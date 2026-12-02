"""CLI for a parameter domain on one catalog entry."""

from __future__ import annotations

import inspect
import json
import sys
import textwrap
from pathlib import Path
from uuid import uuid4

from click.testing import CliRunner

from kgpipe.cli.main import cli
from kgpipe.cli.search import search_cmd


def _invoke(args: list[str]):
    return CliRunner().invoke(cli, args)


def _workspace(tmp_path: Path) -> tuple[Path, str, str]:
    token = uuid4().hex[:8]
    task = f"search_probe_{token}"
    score_mod = f"search_score_{token}"
    task_path = tmp_path / f"{task}.py"
    task_path.write_text(
        textwrap.dedent(
            f"""
            from kgpipe.common.model.configuration import ConfigurationDefinition, Parameter, ParameterType
            from kgpipe.common.models import DataFormat, KgTask
            from kgpipe.common.registry import Registry

            SPEC = ConfigurationDefinition(
                name="search-probe",
                parameters=[
                    Parameter(
                        name="entity matching threshold",
                        datatype=ParameterType.number,
                        default_value=0.9,
                    )
                ],
            )

            def probe(inputs, outputs):
                for data in outputs.values():
                    data.path.parent.mkdir(parents=True, exist_ok=True)
                    data.path.write_text("ok\\n", encoding="utf-8")

            Registry.add_task(
                "{task}",
                KgTask(
                    name="{task}",
                    input_spec={{"source": DataFormat.RDF_NTRIPLES}},
                    output_spec={{"result": DataFormat.RDF_NTRIPLES}},
                    function=probe,
                    config_spec=SPEC,
                ),
            )
            """
        ),
        encoding="utf-8",
    )
    (tmp_path / f"{score_mod}.py").write_text(
        textwrap.dedent(
            """
            def score_plan(candidate, outcome):
                for step in outcome.plan.steps:
                    if "entity_matching_threshold" in step.parameters:
                        return float(step.parameters["entity_matching_threshold"])
                return 0.0
            """
        ),
        encoding="utf-8",
    )
    catalog = tmp_path / "sweep.yaml"
    catalog.write_text(
        textwrap.dedent(
            f"""
            schema: kgpipe.pipeline/v1
            sweep:
              description: entity threshold domain
              connect: auto
              tasks:
                - {task}
            """
        ),
        encoding="utf-8",
    )
    (tmp_path / "source.nt").write_text("<s> <p> <o> .\n", encoding="utf-8")
    (tmp_path / "seed.nt").write_text("<a> <p> <b> .\n", encoding="utf-8")
    return catalog, task, score_mod


def test_search_options_match_the_callback():
    callback = inspect.unwrap(search_cmd.callback)
    names = set(inspect.signature(callback).parameters) - {"ctx"}
    assert {param.name for param in search_cmd.params} == names


def test_help_documents_the_domain_and_leaves_out_the_llm_strategy():
    result = CliRunner().invoke(cli, ["search", "--help"])
    assert result.exit_code == 0, result.output
    assert "--parameter" in result.stdout
    assert "--rng-seed" in result.stdout
    assert "--strategy" in result.stdout
    assert "qgns" in result.stdout
    assert "not included" in result.stdout


def test_search_runs_one_catalog_across_the_threshold_domain(tmp_path: Path):
    catalog, _task, score_mod = _workspace(tmp_path)
    sys.path.insert(0, str(tmp_path))
    try:
        result = _invoke(
            [
                "search",
                str(catalog),
                "--module-path",
                str(tmp_path / f"{_task}.py"),
                "--parameter",
                "entity_matching_threshold=0.5,0.9,0.99",
                "--objective",
                f"{score_mod}:score_plan",
                "--rank",
                "custom",
                "--input",
                str(tmp_path / "source.nt"),
                "--seed",
                str(tmp_path / "seed.nt"),
                "--result",
                str(tmp_path / "result.nt"),
                "--data-dir",
                str(tmp_path / "work"),
                "--format",
                "json",
            ]
        )
    finally:
        sys.path.remove(str(tmp_path))
    assert result.exit_code == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["command"] == "search"
    assert payload["status"] == "success"
    assert payload["strategy"] == "exhaustive"
    assert payload["rank"] == "custom"
    assert [trial["parameters"]["entity_matching_threshold"] for trial in payload["history"]] == [
        0.5,
        0.9,
        0.99,
    ]
    assert payload["best"]["parameters"]["entity_matching_threshold"] == 0.99
    assert payload["best"]["score"] == 0.99
    assert Path(payload["report"]).is_file()
    assert "search:" in result.stderr


def test_invalid_domain_exits_with_validation_status(tmp_path: Path):
    catalog, task, _score = _workspace(tmp_path)
    result = _invoke(
        [
            "search",
            str(catalog),
            "--module-path",
            str(tmp_path / f"{task}.py"),
            "--parameter",
            "not_a_parameter=0.5",
            "--input",
            str(tmp_path / "source.nt"),
            "--seed",
            str(tmp_path / "seed.nt"),
            "--data-dir",
            str(tmp_path / "work"),
            "--format",
            "json",
        ]
    )
    assert result.exit_code == 2, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == "invalid"
    assert "not_a_parameter" in payload["error"]


def test_dry_run_does_not_execute(tmp_path: Path):
    catalog, task, _score = _workspace(tmp_path)
    result = _invoke(
        [
            "search",
            str(catalog),
            "--module-path",
            str(tmp_path / f"{task}.py"),
            "--parameter",
            "entity_matching_threshold=0.5,0.9",
            "--dry-run",
            "--input",
            str(tmp_path / "source.nt"),
            "--seed",
            str(tmp_path / "seed.nt"),
            "--data-dir",
            str(tmp_path / "work"),
            "--format",
            "json",
        ]
    )
    assert result.exit_code == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "planned"
    assert payload["dry_run"] is True
    assert len(payload["history"]) == 2
    assert not list((tmp_path / "work").rglob("result.nt"))
