"""A parameter domain runs as one catalog, with history and a best assignment."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from kgpipe import Pipeline, Search, load_report
from kgpipe.common.model.configuration import ConfigurationDefinition, Parameter, ParameterType
from kgpipe.common.models import DataFormat, KgTask
from kgpipe.common.registry import Registry
from kgpipe.generation.spec import CatalogValidationError


SPEC = ConfigurationDefinition(
    name="search-threshold",
    parameters=[
        Parameter(
            name="entity matching threshold",
            datatype=ParameterType.number,
            default_value=0.9,
            allowed_values=[0.5, 0.9, 0.99],
        )
    ],
)


def _touch(_inputs, outputs):
    for data in outputs.values():
        data.path.parent.mkdir(parents=True, exist_ok=True)
        data.path.write_text("ok\n", encoding="utf-8")


def _task(name: str, inputs: dict, outputs: dict) -> KgTask:
    task = KgTask(
        name=name,
        input_spec=inputs,
        output_spec=outputs,
        function=_touch,
        config_spec=SPEC,
    )
    return Registry.add_task(task.name, task)


def _pipeline(tmp_path: Path) -> Pipeline:
    token = uuid4().hex[:8]
    root = tmp_path / token
    root.mkdir()
    (root / "source.nt").write_text("<s> <p> <o> .\n", encoding="utf-8")
    (root / "seed.nt").write_text("<a> <p> <b> .\n", encoding="utf-8")
    nt = DataFormat.RDF_NTRIPLES
    extract = _task(f"extract_{token}", {"source": nt}, {"triples": nt})
    link = _task(f"link_{token}", {"triples": nt}, {"result": nt})
    return Pipeline(
        name=f"sweep_{token}",
        tasks=[extract, link],
        parameters={"entity_matching_threshold": 0.99},
        source=root / "source.nt",
        seed=root / "seed.nt",
        result=root / "result.nt",
        data_dir=root / "work",
    )


def _score(_candidate, outcome) -> float:
    values = [
        step.parameters["entity_matching_threshold"]
        for step in outcome.plan.steps
        if "entity_matching_threshold" in step.parameters
    ]
    assert len(values) == 2
    assert len(set(values)) == 1
    return float(values[0])


def test_entity_threshold_domain_records_history_and_best(tmp_path: Path):
    pipeline = _pipeline(tmp_path)
    result = Search(
        pipeline,
        parameters={"entity_matching_threshold": [0.5, 0.9, 0.99]},
        objective=_score,
        rank="custom",
    ).run()

    assert result.status == "success"
    assert result.strategy == "exhaustive"
    assert [trial.parameters["entity_matching_threshold"] for trial in result.history] == [0.5, 0.9, 0.99]
    assert [trial.score for trial in result.history] == [0.5, 0.9, 0.99]
    assert [trial.best_score for trial in result.history] == [0.5, 0.9, 0.99]
    assert result.best is not None
    assert result.best.parameters["entity_matching_threshold"] == 0.99
    assert result.best.score == 0.99
    assert len({trial.fingerprint for trial in result.history}) == 3
    assert all(trial.decision == "enumerate" for trial in result.history)
    assert all(not trial.cached for trial in result.history)

    report = load_report(result.report_path or "")
    assert report.kind == "optimization"
    assert report.fingerprint == result.fingerprint
    assert report.attempt_id == result.attempt_id
    assert report.attempt_id != report.fingerprint
    assert report.effective["rank"] == "custom"
    assert report.effective["best"]["fingerprint"] == result.best.fingerprint
    assert report.effective["best"]["parameters"]["entity_matching_threshold"] == 0.99
    assert report.effective["cache_hits"] == 0
    assert len(report.plan["attempts"]) == 3
    assert any(item.role == "result" and item.sha256 for item in report.artifacts)

    child = load_report(result.history[0].report_path or "")
    assert child.kind == "pipeline"
    assert child.provenance.parent_run_id == result.run_id
    assert {step["parameters"]["entity_matching_threshold"] for step in child.plan["steps"]} == {0.5}

    summary = Path(result.summary_path or "").read_text(encoding="utf-8")
    assert "best: 0.99" in summary
    assert "trials: 3" in summary


def test_random_search_repeats_and_reuses_cached_assignments(tmp_path: Path):
    pipeline = _pipeline(tmp_path)
    domain = {"entity_matching_threshold": [0.5, 0.9, 0.99]}
    first = Search(
        pipeline,
        parameters=domain,
        strategy="random",
        budget=2,
        seed=0,
        objective=_score,
    ).run()
    second = Search(
        pipeline,
        parameters=domain,
        strategy="random",
        budget=2,
        seed=0,
        objective=_score,
    ).run()

    assert [trial.config_hash for trial in first.history] == [trial.config_hash for trial in second.history]
    assert len({trial.fingerprint for trial in first.history}) == 2
    assert all(trial.cached for trial in second.history)
    assert second.best is not None and first.best is not None
    assert second.best.fingerprint == first.best.fingerprint
    assert load_report(second.report_path or "").effective["cache_hits"] == 2
    assert first.fingerprint == second.fingerprint
    assert first.attempt_id != second.attempt_id


def test_dry_run_lists_the_domain_without_running(tmp_path: Path):
    pipeline = _pipeline(tmp_path)
    planned = Search(
        pipeline,
        parameters={"entity_matching_threshold": [0.5, 0.9]},
        objective=_score,
    ).plan()
    assert planned.status == "planned"
    assert planned.dry_run
    assert [trial.parameters["entity_matching_threshold"] for trial in planned.history] == [0.5, 0.9]
    assert planned.best is None
    assert not list((tmp_path).rglob("result.nt"))


def test_unknown_or_illegal_domain_fails_before_a_run(tmp_path: Path):
    pipeline = _pipeline(tmp_path)
    with pytest.raises(CatalogValidationError, match="not declared"):
        Search(pipeline, parameters={"missing": [0.5]}).run()
    with pytest.raises(CatalogValidationError, match="allowed values"):
        Search(pipeline, parameters={"entity_matching_threshold": [0.2]}).run()
    work = Path(pipeline.to_kgpipe().data_dir)
    assert not (work / "candidates").exists()
