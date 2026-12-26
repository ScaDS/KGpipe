"""The pipeline ontology reaches tasks; ``ONTOLOGY_PATH`` stays the fallback."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from kgpipe import Pipeline
from kgpipe.common.models import DataFormat, KgTask
from kgpipe.common.registry import Registry
from kgpipe.execution.base import JobSpec
from kgpipe.execution.local import execute_spec


def _probe(_inputs, outputs):
    for data in outputs.values():
        data.path.parent.mkdir(parents=True, exist_ok=True)
        data.path.write_text(os.environ.get("ONTOLOGY_PATH", "unset"))


def _probe_then_fail(_inputs, _outputs):
    raise RuntimeError(f"saw {os.environ.get('ONTOLOGY_PATH', 'unset')}")


def _register(name: str, function) -> None:
    Registry.add_task(
        name,
        KgTask(
            name=name,
            input_spec={"source": DataFormat.RDF_NTRIPLES},
            output_spec={"result": DataFormat.RDF_NTRIPLES},
            function=function,
        ),
    )


_register("onto_probe", _probe)
_register("onto_probe_fail", _probe_then_fail)

CATALOG = """\
schema: kgpipe.pipeline/v1
defaults:
  data_dir: ./work
  source: ./source.nt
  seed: ./seed.nt
  {ontology}
probe:
    description: "Record the ontology a task sees"
    tasks: [onto_probe]
"""


def _write_catalog(tmp_path: Path, ontology: str = "") -> Path:
    for name in ("source.nt", "seed.nt", "catalog.ttl", "explicit.ttl"):
        (tmp_path / name).write_text("")
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(CATALOG.format(ontology=f"ontology: {ontology}" if ontology else ""))
    return catalog


def _seen(run) -> str:
    assert run.status == "success", run.error
    return run.result.path.read_text()


@pytest.fixture
def no_env(monkeypatch):
    monkeypatch.delenv("ONTOLOGY_PATH", raising=False)


def test_explicit_ontology_reaches_the_task(tmp_path: Path, no_env):
    catalog = _write_catalog(tmp_path)

    run = Pipeline.from_yaml(catalog, ontology=tmp_path / "explicit.ttl").run()

    assert _seen(run) == str(tmp_path / "explicit.ttl")
    assert "ONTOLOGY_PATH" not in os.environ


def test_catalog_ontology_reaches_the_task(tmp_path: Path, no_env):
    catalog = _write_catalog(tmp_path, "./catalog.ttl")

    assert _seen(Pipeline.from_yaml(catalog).run()) == str(tmp_path / "catalog.ttl")


def test_python_pipeline_ontology_reaches_the_task(tmp_path: Path, no_env):
    _write_catalog(tmp_path)

    pipeline = Pipeline(
        ["onto_probe"],
        source="source.nt",
        seed="seed.nt",
        ontology="explicit.ttl",
        data_dir="work",
        base_dir=tmp_path,
    )

    assert _seen(pipeline.run()) == str(tmp_path / "explicit.ttl")


@pytest.mark.parametrize(
    ("in_catalog", "explicit", "expected"),
    [
        ("", None, "env.ttl"),
        ("./catalog.ttl", None, "catalog.ttl"),
        ("./catalog.ttl", "explicit.ttl", "explicit.ttl"),
    ],
)
def test_precedence_over_the_environment(tmp_path: Path, monkeypatch, in_catalog, explicit, expected):
    catalog = _write_catalog(tmp_path, in_catalog)
    env_value = str(tmp_path / "env.ttl")
    monkeypatch.setenv("ONTOLOGY_PATH", env_value)

    run = Pipeline.from_yaml(
        catalog, ontology=None if explicit is None else tmp_path / explicit
    ).run()

    assert _seen(run) == str(tmp_path / expected)
    assert os.environ["ONTOLOGY_PATH"] == env_value


def test_environment_is_restored_after_a_failing_task(tmp_path: Path, monkeypatch):
    _write_catalog(tmp_path)
    monkeypatch.setenv("ONTOLOGY_PATH", "from-env")

    run = Pipeline(
        ["onto_probe_fail"],
        source="source.nt",
        seed="seed.nt",
        ontology="explicit.ttl",
        data_dir="work",
        base_dir=tmp_path,
    ).run()

    assert run.status == "failed"
    assert f"saw {tmp_path / 'explicit.ttl'}" in run.error
    assert os.environ["ONTOLOGY_PATH"] == "from-env"


def test_executor_job_passes_the_ontology(tmp_path: Path, no_env):
    catalog = _write_catalog(tmp_path)
    conf = Pipeline.from_yaml(catalog).conf

    execute_spec(
        JobSpec(
            name="probe",
            conf=conf,
            source=str(tmp_path / "source.nt"),
            seed=str(tmp_path / "seed.nt"),
            result=str(tmp_path / "job" / "result.nt"),
            data_dir=str(tmp_path / "job"),
            ontology=str(tmp_path / "explicit.ttl"),
        )
    )

    assert (tmp_path / "job" / "result.nt").read_text() == str(tmp_path / "explicit.ttl")


def test_ontology_does_not_change_the_fingerprint(tmp_path: Path, no_env):
    catalog = _write_catalog(tmp_path)

    plain = Pipeline.from_yaml(catalog).plan()
    with_ontology = Pipeline.from_yaml(catalog, ontology=tmp_path / "explicit.ttl").plan()

    assert plain.fingerprint == with_ontology.fingerprint


def test_llm_mapping_reloads_for_another_ontology(tmp_path: Path, monkeypatch):
    json_mapping = pytest.importorskip("kgpipe_llm.json_mapping")
    loaded = []
    monkeypatch.setattr(
        json_mapping.OntologyUtil,
        "load_ontology_from_file",
        lambda path: loaded.append(path.name) or path.name,
    )
    monkeypatch.setattr(json_mapping, "_ONTOLOGIES", {})

    seen = []
    for name in ("first.ttl", "second.ttl", "first.ttl"):
        monkeypatch.setenv("ONTOLOGY_PATH", str(tmp_path / name))
        seen.append(json_mapping.get_ontology())

    assert seen == ["first.ttl", "second.ttl", "first.ttl"]
    assert loaded == ["first.ttl", "second.ttl"]
