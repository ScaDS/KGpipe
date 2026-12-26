"""The ontology named by a pipeline reaches its tasks.

Precedence: argument or ``--ontology``, then catalog ``defaults``, then the
``ONTOLOGY_PATH`` environment variable.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kgpipe import Pipeline
from kgpipe.common.model.data import Data, DataFormat
from kgpipe.common.model.pipeline import KgPipe
from kgpipe.common.model.task import KgTask
from kgpipe.execution.base import JobSpec
from kgpipe.execution.local import ProcessExecutor

# Writes the ONTOLOGY_PATH it sees to its output.
PROBE_MODULE = """\
import os

from kgpipe.common import Data, DataFormat, Registry


@Registry.task(
    input_spec={"source": DataFormat.RDF_NTRIPLES},
    output_spec={"output": DataFormat.RDF_NTRIPLES},
)
def ontology_probe(inputs, outputs):
    outputs["output"].path.write_text(os.environ.get("ONTOLOGY_PATH", "unset"))
"""


def _probe(inputs, outputs):
    outputs["output"].path.write_text(os.environ.get("ONTOLOGY_PATH", "unset"))


def _failing_probe(inputs, outputs):
    raise RuntimeError(f"saw {os.environ.get('ONTOLOGY_PATH', 'unset')}")


def _task(function) -> KgTask:
    return KgTask(
        name="ontology_probe",
        input_spec={"source": DataFormat.RDF_NTRIPLES},
        output_spec={"output": DataFormat.RDF_NTRIPLES},
        function=function,
    )


@pytest.fixture
def work(tmp_path: Path) -> Path:
    (tmp_path / "source.nt").write_text("")
    (tmp_path / "probe.py").write_text(PROBE_MODULE)
    for name in ("argument", "pipeline", "catalog", "environment"):
        (tmp_path / f"{name}.ttl").write_text("")
    return tmp_path


def _catalog(work: Path, *, catalog_default: bool, pipeline_default: bool) -> Path:
    lines = ["schema: kgpipe.pipeline/v1", "defaults:", "  source: ./source.nt"]
    if catalog_default:
        lines.append("  ontology: ./catalog.ttl")
    lines += ["probe:", "  description: report the ontology"]
    if pipeline_default:
        lines += ["  defaults:", "    ontology: ./pipeline.ttl"]
    lines += ["  tasks: [ontology_probe]"]
    path = work / "pipelines.yaml"
    path.write_text("\n".join(lines) + "\n")
    return path


def _exec(work: Path, catalog: Path, *extra: str, environment: str | None = None) -> str:
    env = dict(os.environ)
    env.pop("ONTOLOGY_PATH", None)
    if environment is not None:
        env["ONTOLOGY_PATH"] = environment
    process = subprocess.run(
        [
            sys.executable, "-m", "kgpipe.cli.main", "exec", str(catalog),
            "--module-path", str(work / "probe.py"),
            "--data-dir", str(work / "out"),
            "--result", str(work / "result.nt"),
            "--force", "--format", "json", *extra,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout)["status"] == "success"
    return (work / "result.nt").read_text()


def test_cli_precedence(work: Path):
    both = _catalog(work, catalog_default=True, pipeline_default=True)
    env = str(work / "environment.ttl")

    # A relative --ontology resolves against the catalog, like the other paths.
    assert _exec(work, both, "--ontology", "argument.ttl", environment=env) == str(work / "argument.ttl")
    assert _exec(work, both, environment=env) == str(work / "pipeline.ttl")

    catalog_only = _catalog(work, catalog_default=True, pipeline_default=False)
    assert _exec(work, catalog_only, environment=env) == str(work / "catalog.ttl")

    neither = _catalog(work, catalog_default=False, pipeline_default=False)
    assert _exec(work, neither, environment=env) == env
    assert _exec(work, neither) == "unset"


@pytest.mark.parametrize("previous", [None, "/from/environment.ttl"])
def test_python_api_sets_and_restores_the_variable(work: Path, monkeypatch, previous):
    if previous is not None:
        monkeypatch.setenv("ONTOLOGY_PATH", previous)
    ontology = work / "argument.ttl"

    run = Pipeline(
        [_task(_probe)],
        source=work / "source.nt",
        data_dir=work / "out",
        result=work / "result.nt",
        ontology=ontology,
    ).run()

    assert run.status == "success", run.error
    assert (work / "result.nt").read_text() == str(ontology)
    assert os.environ.get("ONTOLOGY_PATH") == previous


def test_variable_is_restored_after_a_failing_task(work: Path):
    ontology = work / "argument.ttl"

    run = Pipeline(
        [_task(_failing_probe)],
        source=work / "source.nt",
        data_dir=work / "out",
        ontology=ontology,
    ).run()

    assert run.status == "failed"
    assert str(ontology) in run.error
    assert "ONTOLOGY_PATH" not in os.environ


def test_kgpipe_objects_accept_an_ontology(work: Path):
    pipe = KgPipe(
        tasks=[_task(_probe)],
        seed=Data(path=work / "source.nt", format=DataFormat.RDF_NTRIPLES),
        data_dir=str(work / "out"),
        ontology_path=str(work / "argument.ttl"),
    )
    pipe.build(
        source=Data(path=work / "source.nt", format=DataFormat.RDF_NTRIPLES),
        result=Data(path=work / "result.nt", format=DataFormat.RDF_NTRIPLES),
        stable_files=True,
    )

    assert [report.status for report in pipe.run()] == ["success"]
    assert (work / "result.nt").read_text() == str(work / "argument.ttl")
    assert "ONTOLOGY_PATH" not in os.environ


def test_the_ontology_does_not_change_the_fingerprint(work: Path):
    def fingerprint(ontology):
        return Pipeline(
            [_task(_probe)], source=work / "source.nt", data_dir=work / "out", ontology=ontology
        ).plan().fingerprint

    assert fingerprint(None) == fingerprint(work / "argument.ttl")


def test_spawned_job_receives_the_ontology(work: Path):
    job = JobSpec(
        name="probe",
        conf={"description": "report the ontology", "tasks": ["ontology_probe"]},
        data_dir=str(work / "job"),
        source=str(work / "source.nt"),
        result=str(work / "result.nt"),
        ontology=str(work / "argument.ttl"),
        module_paths=[str(work / "probe.py")],
    )

    [run] = ProcessExecutor(max_workers=2).execute([job])

    assert run.status == "success", run.error
    assert (work / "result.nt").read_text() == str(work / "argument.ttl")


def test_llm_ontology_cache_follows_the_variable(tmp_path: Path, monkeypatch):
    json_mapping = pytest.importorskip("kgpipe_llm.json_mapping")
    loaded = []
    monkeypatch.setattr(
        json_mapping.OntologyUtil,
        "load_ontology_from_file",
        lambda path: loaded.append(path) or str(path),
    )
    json_mapping._load_ontology.cache_clear()

    for name in ("one", "two", "two"):
        monkeypatch.setenv("ONTOLOGY_PATH", str(tmp_path / f"{name}.ttl"))
        assert json_mapping.get_ontology() == str(tmp_path / f"{name}.ttl")

    assert loaded == [tmp_path / "one.ttl", tmp_path / "two.ttl"]
    json_mapping._load_ontology.cache_clear()
