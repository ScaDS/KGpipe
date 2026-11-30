"""Execution reports are read from the attempt directory, not from stdout."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from kgpipe import (
    EXECUTION_REPORT_SCHEMA,
    Pipeline,
    build_execution_report,
    discover_artifacts,
    discover_reports,
    load_report,
)
from kgpipe.common.model.configuration import ConfigurationDefinition, Parameter, ParameterType
from kgpipe.common.models import DataFormat, KgTask
from kgpipe.common.registry import Registry
from kgpipe.common.model.task import TaskInterrupted
from kgpipe.execution.report import artifact_for_file, new_run_id, write_report


SPEC = ConfigurationDefinition(
    name="report-threshold",
    parameters=[
        Parameter(
            name="entity matching threshold",
            datatype=ParameterType.number,
            default_value=0.9,
        ),
        Parameter(
            name="note",
            datatype=ParameterType.string,
            default_value="from-default",
        ),
    ],
)


def _write(_inputs, outputs):
    for data in outputs.values():
        data.path.parent.mkdir(parents=True, exist_ok=True)
        data.path.write_text("ok\n")


def _boom(_inputs, _outputs):
    raise RuntimeError("nope")


def _task(name: str, function, *, output_name: str = "result") -> KgTask:
    task = KgTask(
        name=name,
        input_spec={"source": DataFormat.RDF_NTRIPLES},
        output_spec={output_name: DataFormat.RDF_NTRIPLES},
        function=function,
        config_spec=SPEC,
    )
    return Registry.add_task(task.name, task)


def _pipeline(tmp_path: Path, name: str, function, *, parameters=None, output_name: str = "result") -> Pipeline:
    source = tmp_path / name / "source.nt"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("<s> <p> <o> .\n")
    (tmp_path / name / "seed.nt").write_text("<a> <p> <b> .\n")
    return Pipeline(
        name=name,
        tasks=[_task(f"{name}_task", function, output_name=output_name)],
        parameters=parameters or {"entity_matching_threshold": 0.4},
        source=source,
        seed=tmp_path / name / "seed.nt",
        result=tmp_path / name / "result.nt",
        data_dir=tmp_path / name / "work",
    )


def test_success_writes_schema_summary_and_distinct_ids(tmp_path: Path):
    pipeline = _pipeline(tmp_path, "copy", _write)
    outcome = pipeline.run()
    assert outcome.status == "success"
    assert outcome.fingerprint == outcome.plan.fingerprint
    assert outcome.attempt_id != outcome.fingerprint
    assert outcome.run_id != outcome.fingerprint
    assert outcome.execution is not None
    assert outcome.execution.schema_version == EXECUTION_REPORT_SCHEMA

    report_path = Path(outcome.report_path or "")
    summary_path = Path(outcome.summary_path or "")
    directory = report_path.parent
    loaded = load_report(report_path)
    assert loaded == outcome.execution
    assert loaded.schema_version == EXECUTION_REPORT_SCHEMA
    assert json.loads(report_path.read_text())["schema"] == EXECUTION_REPORT_SCHEMA
    summary = summary_path.read_text()
    assert summary.startswith("success  copy")
    assert outcome.fingerprint in summary
    assert outcome.attempt_id in summary
    assert f"report: {report_path}" in summary

    again = pipeline.run(run_id=outcome.run_id)
    assert again.status == "skipped"
    assert again.fingerprint == outcome.fingerprint
    assert again.run_id == outcome.run_id
    assert again.attempt_id != outcome.attempt_id
    assert Path(again.report_path or "").parent != directory
    assert not (tmp_path / "copy" / "work" / "logs").exists()
    assert (directory / "logs").is_dir()


def test_original_config_differs_from_effective_config(tmp_path: Path):
    task = _task("report_configured", _write)
    pipeline = _pipeline(
        tmp_path,
        "configured",
        _write,
        parameters={"entity_matching_threshold": 0.4},
    )
    pipeline._task_items = [task]
    pipeline._live = [task]
    outcome = pipeline.run()
    report = load_report(outcome.report_path or "")
    assert report.original["parameters"] == {"entity_matching_threshold": 0.4}
    assert "from-default" not in json.dumps(report.original)
    assert str(tmp_path / "configured" / "result.nt") not in json.dumps(report.original)
    effective = report.effective["parameters"]["report_configured"]
    assert effective["entity_matching_threshold"] == 0.4
    assert effective["note"] == "from-default"
    assert Path(report.effective["paths"]["result"]) == (tmp_path / "configured" / "result.nt").resolve()
    assert report.effective["fingerprint"] == report.fingerprint

    other = _pipeline(tmp_path, "other", _write, parameters={"entity_matching_threshold": 0.5})
    other._task_items = [task]
    other._live = [task]
    other_report = load_report(other.run().report_path or "")
    assert other_report.fingerprint != report.fingerprint
    assert other_report.attempt_id != report.attempt_id
    assert other_report.effective["parameters"]["report_configured"]["entity_matching_threshold"] == 0.5


def test_running_report_is_replaced_when_the_attempt_finishes(tmp_path: Path):
    seen: dict[str, str] = {}

    def _spy(_inputs, outputs):
        found = list((tmp_path / "spy" / "work").rglob("report.json"))
        assert len(found) == 1
        seen["status"] = json.loads(found[0].read_text())["status"]
        _write(_inputs, outputs)

    outcome = _pipeline(tmp_path, "spy", _spy).run()
    assert seen["status"] == "running"
    assert load_report(outcome.report_path or "").status == "success"


def test_failed_and_missing_input_reports_stay_on_disk(tmp_path: Path):
    failed = _pipeline(tmp_path, "boom", _boom).run()
    assert failed.status == "failed"
    report = load_report(failed.report_path or "")
    assert report.status == "failed"
    assert report.tasks[0].status == "failed"
    assert report.tasks[0].error_type == "RuntimeError"
    assert report.error is not None and "nope" in report.error
    assert "failed  boom" in Path(failed.summary_path or "").read_text()
    assert report.tasks[0].duration >= 0

    missing = _pipeline(tmp_path, "missing", _write)
    missing._source = tmp_path / "missing" / "absent.nt"
    missing._pipe = None
    outcome = missing.run()
    assert outcome.status == "failed"
    assert outcome.reports == []
    stored = load_report(outcome.report_path or "")
    assert stored.status == "failed"
    assert stored.tasks == []
    assert stored.error is not None and "absent.nt" in stored.error
    assert stored.error_type == "FileNotFoundError"
    assert Path(outcome.report_path or "").parent != Path(failed.report_path or "").parent


def test_interrupt_writes_partial_attempt_and_reraises(tmp_path: Path):
    source = tmp_path / "halt" / "source.nt"
    source.parent.mkdir(parents=True)
    source.write_text("<s> <p> <o> .\n")
    (tmp_path / "halt" / "seed.nt").write_text("<a> <p> <b> .\n")
    def _stop_after_first(_inputs, _outputs):
        found = list((tmp_path / "halt" / "work").rglob("report.json"))
        assert len(found) == 1
        payload = json.loads(found[0].read_text())
        assert payload["status"] == "running"
        assert [item["status"] for item in payload["tasks"]] == ["success"]
        raise KeyboardInterrupt()

    _task("halt_first", _write, output_name="output")
    _task("halt_second", _stop_after_first)
    pipeline = Pipeline(
        name="halt",
        tasks=["halt_first", "halt_second"],
        source=source,
        seed=tmp_path / "halt" / "seed.nt",
        result=tmp_path / "halt" / "result.nt",
        data_dir=tmp_path / "halt" / "work",
    )
    with pytest.raises(TaskInterrupted):
        pipeline.run()

    found = discover_reports(tmp_path / "halt" / "work")
    assert len(found) == 1
    report = found[0]
    assert report.status == "interrupted"
    assert report.error_type == "KeyboardInterrupt"
    assert [task.status for task in report.tasks] == ["success", "interrupted"]
    assert report.tasks[1].error == "interrupted"
    summary = next((tmp_path / "halt" / "work").rglob("summary.txt"))
    assert "interrupted  halt" in summary.read_text()
    assert report.attempt_id != report.fingerprint


def test_discovery_uses_checksums_and_ignores_other_json(tmp_path: Path):
    outcome = _pipeline(tmp_path, "discover", _write).run()
    directory = Path(outcome.report_path or "").parent
    manifest = json.loads((directory / "artifacts.json").read_text())
    assert manifest["schema"] == EXECUTION_REPORT_SCHEMA
    assert manifest["fingerprint"] == outcome.fingerprint
    assert manifest["attempt_id"] == outcome.attempt_id
    report_artifact = next(item for item in manifest["artifacts"] if item["role"] == "report")
    digest = hashlib.sha256((directory / "report.json").read_bytes()).hexdigest()
    assert report_artifact["sha256"] == digest
    assert report_artifact["uri"].startswith("file:")

    result = next(item for item in manifest["artifacts"] if item["role"] == "result")
    assert result["sha256"] == hashlib.sha256((tmp_path / "discover" / "result.nt").read_bytes()).hexdigest()
    assert result["format"] == "nt"

    (directory / "exec-report.json").write_text('{"stage_name": "legacy"}\n')
    (tmp_path / "discover" / "work" / "notes.json").write_text('{"schema": "other"}\n')
    artifacts = discover_artifacts(tmp_path / "discover" / "work")
    assert any(item.role == "result" and item.sha256 == result["sha256"] for item in artifacts)
    assert all(item.role != "legacy" for item in artifacts)
    assert discover_reports(directory)[0].attempt_id == outcome.attempt_id

    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "report.json").write_text('{"schema": "kgpipe.execution/v0", "name": "nope"}\n')
    with pytest.raises(ValueError, match="schema"):
        load_report(foreign / "report.json")
    assert discover_reports(foreign) == []


def test_custom_run_dir_isolates_logs(tmp_path: Path):
    pipeline = _pipeline(tmp_path, "isolated", _write)
    custom = tmp_path / "isolated" / "attempt-a"
    outcome = pipeline.run(run_dir=custom, attempt_id="attempt-a")
    assert Path(outcome.report_path or "") == custom / "report.json"
    logs = list((custom / "logs").glob("*.log"))
    assert len(logs) == 1
    assert not (tmp_path / "isolated" / "work" / "logs").exists()
    assert (tmp_path / "isolated" / "result.nt").is_file()
    assert custom != (tmp_path / "isolated" / "result.nt").parent


def test_optimization_and_orchestration_share_the_schema(tmp_path: Path):
    child = _pipeline(tmp_path, "candidate", _write).run(parent_run_id="run-search")
    child_report = load_report(child.report_path or "")
    assert child_report.kind == "pipeline"
    assert child_report.provenance.parent_run_id == "run-search"
    assert child_report.provenance.kgpipe_version
    assert child_report.provenance.python

    search = build_execution_report(
        name="search",
        kind="optimization",
        fingerprint="search-space",
        status="success",
        run_id="run-search",
        original={"strategy": "random", "budget": 1},
        effective={"strategy": "random", "budget": 1, "best": child.fingerprint},
        plan={"attempts": [child.attempt_id]},
        artifacts=[
            artifact_for_file(Path(child.report_path or "").parent, role="attempt", compute_hash=False)
        ],
    )
    batch_id = new_run_id()
    batch = build_execution_report(
        name="batch",
        kind="orchestration",
        fingerprint="batch-space",
        status="success",
        run_id=batch_id,
        original={"workers": 1},
        effective={"workers": 1, "runs": [child.run_id]},
        plan={"runs": [child.attempt_id]},
        artifacts=[
            artifact_for_file(Path(child.report_path or "").parent, role="run", compute_hash=False)
        ],
    )
    write_report(search, tmp_path / "search")
    write_report(batch, tmp_path / "batch")

    found = {report.kind: report for report in discover_reports(tmp_path)}
    assert set(found) == {"pipeline", "optimization", "orchestration"}
    assert found["optimization"].fingerprint == "search-space"
    assert found["optimization"].attempt_id != found["optimization"].fingerprint
    assert found["optimization"].run_id == "run-search"
    assert found["orchestration"].run_id == batch_id
    assert found["orchestration"].fingerprint != found["optimization"].fingerprint

    uris = {item.uri for item in discover_artifacts(tmp_path / "search")}
    assert Path(child.report_path or "").parent.resolve().as_uri() in uris
    assert any(item.role == "report" and item.sha256 for item in discover_artifacts(tmp_path / "search"))
