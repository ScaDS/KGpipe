"""End to end: one catalog entry, real tasks, the Python API and the CLI.

The definition is ``experiments/examples/smoke.yaml``. Nothing here needs
Docker, services or ML models.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef
from rdflib.namespace import XSD

from kgpipe import Pipeline, discover_artifacts, discover_reports, load_report
from kgpipe.common.discovery import discover_local_modules

EXAMPLES = Path(__file__).resolve().parents[4] / "experiments" / "examples"
CATALOG = EXAMPLES / "smoke.yaml"
TASKS = EXAMPLES / "src" / "kgpipe_examples" / "smoke_tasks.py"
ONTOLOGY = EXAMPLES / "data" / "smoke" / "ontology.ttl"
STEPS = ["smoke_label_match", "fusion_first_value"]

KGR = Namespace("http://kg.org/resource/")
KGO = Namespace("http://kg.org/ontology/")
BABBAGE = URIRef("http://example.org/person/babbage")


@pytest.fixture(autouse=True)
def smoke_environment(monkeypatch):
    discover_local_modules(TASKS)
    # The catalog declares no ontology, so these runs use the ONTOLOGY_PATH fallback.
    monkeypatch.setenv("ONTOLOGY_PATH", str(ONTOLOGY))


def _paths(tmp_path: Path) -> dict[str, Path]:
    return {"result": tmp_path / "work" / "result.nt", "data_dir": tmp_path / "work"}


def _cli(*args: str) -> subprocess.CompletedProcess:
    """A fresh interpreter, so only ``--module-path`` registers the tasks."""
    return subprocess.run(
        [sys.executable, "-m", "kgpipe.cli.main", *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _exec_args(tmp_path: Path, *extra: str) -> list[str]:
    paths = _paths(tmp_path)
    return [
        "exec",
        str(CATALOG),
        "--module-path",
        str(TASKS),
        "--result",
        str(paths["result"]),
        "--data-dir",
        str(paths["data_dir"]),
        "--format",
        "json",
        *extra,
    ]


def _assert_fused(result: Path) -> None:
    graph = Graph().parse(result, format="nt")

    # "ada lovelace" matched the seed entity: the seed's values win.
    assert list(graph.objects(KGR.ada, KGO.birthYear)) == [Literal("1815", datatype=XSD.gYear)]
    assert list(graph.objects(KGR.ada, RDFS.label)) == [Literal("Ada Lovelace")]
    # The unmatched entity is added, and its link points at the seed entity.
    assert set(graph.predicate_objects(BABBAGE)) == {
        (RDF.type, KGO.Person),
        (RDFS.label, Literal("Charles Babbage")),
        (KGO.collaboratedWith, KGR.ada),
    }
    # The matched source URI is gone; the predicate outside the ontology is too.
    assert len(graph) == 6


def test_validate_and_plan_do_not_execute(tmp_path: Path):
    pipeline = Pipeline.from_yaml(CATALOG, **_paths(tmp_path))

    plan = pipeline.validate()

    assert [step.task for step in plan.steps] == STEPS
    assert plan.steps[1].inputs["matches1"] == "smoke_label_match.output"
    assert plan.fingerprint == pipeline.plan().fingerprint
    assert not _paths(tmp_path)["data_dir"].exists()


def test_python_api_runs_and_reports(tmp_path: Path):
    paths = _paths(tmp_path)

    run = Pipeline.from_yaml(CATALOG, **paths).run()

    assert run.status == "success", run.error
    assert run.result.path == paths["result"]
    _assert_fused(paths["result"])

    report = load_report(run.report_path)
    assert report.schema_version == "kgpipe.execution/v1"
    assert (report.status, report.error) == ("success", None)
    assert report.fingerprint == run.plan.fingerprint
    assert report.attempt_id == run.attempt_id
    assert [(task.task, task.status) for task in report.tasks] == [(name, "success") for name in STEPS]
    assert Path(run.summary_path).is_file()
    for name in STEPS:
        assert (Path(run.report_path).parent / "logs" / f"{name}.log").is_file()

    artifacts = discover_artifacts(paths["data_dir"])
    result = next(item for item in artifacts if item.role == "result" and item.sha256)
    assert result.path == str(paths["result"].resolve())
    assert [item.attempt_id for item in discover_reports(paths["data_dir"])] == [run.attempt_id]


def test_cli_validate_plan_and_exec_agree_with_the_python_api(tmp_path: Path):
    expected = Pipeline.from_yaml(CATALOG, **_paths(tmp_path)).plan().fingerprint
    for command in ("validate", "plan"):
        process = _cli(command, *_exec_args(tmp_path)[1:])
        assert process.returncode == 0, process.stderr
        assert json.loads(process.stdout)["fingerprint"] == expected
    assert not _paths(tmp_path)["data_dir"].exists()

    process = _cli(*_exec_args(tmp_path))

    assert process.returncode == 0, process.stderr
    payload = json.loads(process.stdout)
    assert payload["status"] == "success"
    assert payload["fingerprint"] == expected
    _assert_fused(_paths(tmp_path)["result"])
    assert [item.status for item in discover_reports(_paths(tmp_path)["data_dir"])] == ["success"]


def test_python_api_reports_a_failing_task(tmp_path: Path):
    broken = tmp_path / "broken.nt"
    broken.write_text("this is not N-Triples\n")

    run = Pipeline.from_yaml(CATALOG, source=broken, **_paths(tmp_path)).run()

    assert run.status == "failed"
    assert run.error
    assert not _paths(tmp_path)["result"].exists()
    report = load_report(run.report_path)
    assert report.status == "failed"
    assert report.error
    assert [(task.task, task.status) for task in report.tasks][0] == (STEPS[0], "failed")
    assert "success" not in [task.status for task in report.tasks]


def test_cli_exec_fails_with_exit_code_1_and_a_report(tmp_path: Path, monkeypatch):
    # The first step succeeds; fusion then has no ontology to read.
    monkeypatch.delenv("ONTOLOGY_PATH")

    process = _cli(*_exec_args(tmp_path))

    assert process.returncode == 1, process.stderr
    payload = json.loads(process.stdout)
    assert payload["status"] == "failed"
    assert "ONTOLOGY_PATH is not set" in process.stdout
    report = discover_reports(_paths(tmp_path)["data_dir"])[0]
    assert report.status == "failed"
    assert [(task.task, task.status) for task in report.tasks] == [
        (STEPS[0], "success"),
        (STEPS[1], "failed"),
    ]


def test_cli_exec_takes_the_ontology_from_the_option(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ONTOLOGY_PATH")

    process = _cli(*_exec_args(tmp_path, "--ontology", str(ONTOLOGY)))

    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout)["status"] == "success"
    _assert_fused(_paths(tmp_path)["result"])
