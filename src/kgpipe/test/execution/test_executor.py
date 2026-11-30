"""Independent jobs stay isolated and come back in submission order."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import threading
import time
from pathlib import Path

import pytest

from kgpipe import EXECUTION_REPORT_SCHEMA, Pipeline, load_report
from kgpipe.common.registry import Registry
from kgpipe.execution import (
    CancelToken,
    JobSpec,
    ResourceLimits,
    WorkspaceCollisionError,
    execute_jobs,
)
from kgpipe.generation.spec import PipelineConf, pipeline_conf_from_candidate

TASKS = Path(__file__).with_name("executor_tasks.py")


def _load_tasks() -> None:
    name = "kgpipe_executor_tasks"
    if name in sys.modules:
        return
    loaded = importlib.util.spec_from_file_location(name, TASKS)
    assert loaded is not None and loaded.loader is not None
    module = importlib.util.module_from_spec(loaded)
    sys.modules[name] = module
    loaded.loader.exec_module(module)


def _root(tmp_path: Path, name: str, *, text: str = "<s> <p> <o> .\n") -> Path:
    root = tmp_path / name
    root.mkdir(parents=True)
    (root / "source.nt").write_text(text, encoding="utf-8")
    (root / "seed.nt").write_text("<a> <p> <b> .\n", encoding="utf-8")
    return root


def _job(root: Path, task: str = "executor_copy", **kwargs) -> JobSpec:
    limits = kwargs.pop("limits", None)
    return JobSpec(
        name=root.name,
        conf=PipelineConf(description=root.name, tasks=[task]),
        source=str(root / "source.nt"),
        seed=str(root / "seed.nt"),
        result=str(root / "result.nt"),
        data_dir=str(root / "work"),
        module_paths=[str(TASKS)],
        limits=limits or ResourceLimits(),
        **kwargs,
    )


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sequential_batch_matches_a_direct_run(tmp_path: Path):
    _load_tasks()
    root = _root(tmp_path, "seq")
    twin = _root(tmp_path, "direct")
    job = _job(root)
    batch = execute_jobs([job], max_workers=1, batch_dir=tmp_path / "batch")
    direct = Pipeline.from_conf(
        "direct",
        job.conf,
        source=twin / "source.nt",
        seed=twin / "seed.nt",
        result=twin / "result.nt",
        data_dir=twin / "work",
    ).run()

    outcome = batch.runs[0]
    assert batch.report is None
    assert outcome.status == "success"
    assert outcome.fingerprint == direct.fingerprint
    assert outcome.execution is not None
    assert outcome.execution.schema_version == EXECUTION_REPORT_SCHEMA
    assert outcome.execution.kind == "pipeline"
    assert outcome.execution.provenance.backend == "local"
    assert outcome.execution.limits is not None
    assert outcome.execution.limits.max_workers == 1
    assert outcome.execution.tasks[0].status == "success"
    assert outcome.execution.tasks[0].task == "executor_copy"
    assert _digest(root / "result.nt") == _digest(twin / "result.nt")
    stored = load_report(outcome.report_path or "")
    assert stored == outcome.execution
    assert "limits: workers=1" in Path(outcome.summary_path or "").read_text(encoding="utf-8")


def test_parallel_runs_match_sequential_results_in_submission_order(tmp_path: Path):
    _load_tasks()
    sequential_roots = [_root(tmp_path, "seq-a", text="<s> <p> <a> .\n"), _root(tmp_path, "seq-b")]
    parallel_roots = [_root(tmp_path, "par-a", text="<s> <p> <a> .\n"), _root(tmp_path, "par-b")]
    sequential = execute_jobs(
        [_job(sequential_roots[0]), _job(sequential_roots[1], task="executor_pause")],
        max_workers=1,
        batch_dir=tmp_path / "seq-batch",
    )
    parallel = execute_jobs(
        [_job(parallel_roots[0], task="executor_pause"), _job(parallel_roots[1])],
        max_workers=2,
        batch_dir=tmp_path / "par-batch",
    )

    assert [run.name for run in parallel.runs] == ["par-a", "par-b"]
    assert [run.status for run in parallel.runs] == ["success", "success"]
    assert _digest(parallel_roots[0] / "result.nt") == _digest(sequential_roots[0] / "result.nt")
    assert _digest(parallel_roots[1] / "result.nt") == _digest(sequential_roots[1] / "result.nt")
    assert parallel.runs[0].fingerprint == sequential.runs[1].fingerprint
    assert parallel.runs[1].fingerprint == sequential.runs[0].fingerprint
    left = Path(parallel.runs[0].report_path or "").parent
    right = Path(parallel.runs[1].report_path or "").parent
    assert left != right
    assert left.parent != right.parent
    assert parallel.report is not None
    assert parallel.report.kind == "orchestration"
    assert parallel.report.status == "success"
    for run in parallel.runs:
        assert run.execution is not None
        assert run.execution.provenance.backend == "local-process"
        assert run.execution.provenance.parent_run_id == parallel.report.run_id
        assert run.execution.limits is not None
        assert run.execution.limits.max_workers == 2


def test_a_failed_job_leaves_its_sibling_successful(tmp_path: Path):
    _load_tasks()
    good = _root(tmp_path, "good")
    bad = _root(tmp_path, "bad")
    batch = execute_jobs(
        [_job(bad, task="executor_fail"), _job(good)],
        max_workers=2,
        batch_dir=tmp_path / "batch",
    )
    assert [run.status for run in batch.runs] == ["failed", "success"]
    assert batch.runs[0].execution is not None
    assert batch.runs[0].execution.error_type == "RuntimeError"
    assert batch.runs[0].error is not None and "nope" in batch.runs[0].error
    assert (good / "result.nt").is_file()
    assert not (bad / "result.nt").exists()
    assert Path(batch.runs[0].report_path or "").parent != Path(batch.runs[1].report_path or "").parent
    assert batch.report is not None
    assert batch.report.status == "failed"


def test_shared_data_dir_is_rejected_before_any_task_runs(tmp_path: Path):
    _load_tasks()
    root = _root(tmp_path, "shared")
    first = _job(root)
    second = _job(root).model_copy(update={"name": "other"})
    with pytest.raises(WorkspaceCollisionError, match="data_dir"):
        execute_jobs([first, second], max_workers=2)
    assert not (root / "result.nt").exists()
    assert not (root / "work" / "runs").exists()


def test_timeout_fails_one_job_and_lets_the_sibling_finish(tmp_path: Path):
    _load_tasks()
    slow = _root(tmp_path, "slow")
    fast = _root(tmp_path, "fast")
    batch = execute_jobs(
        [
            _job(slow, task="executor_sleep", limits=ResourceLimits(timeout_s=1)),
            _job(fast),
        ],
        max_workers=2,
        batch_dir=tmp_path / "batch",
    )
    assert batch.runs[0].status == "failed"
    assert batch.runs[0].execution is not None
    assert batch.runs[0].execution.error_type == "TimeoutError"
    assert batch.runs[0].execution.limits is not None
    assert batch.runs[0].execution.limits.timeout_s == 1
    assert batch.runs[1].status == "success"
    assert (fast / "result.nt").is_file()
    assert load_report(batch.runs[0].report_path or "").status == "failed"


def test_cancel_interrupts_the_running_job_and_keeps_a_finished_one(tmp_path: Path):
    _load_tasks()
    done = _root(tmp_path, "done")
    waiting = _root(tmp_path, "waiting")
    token = CancelToken()
    holder: dict[str, object] = {}

    def _run() -> None:
        holder["batch"] = execute_jobs(
            [_job(done), _job(waiting, task="executor_sleep")],
            max_workers=2,
            batch_dir=tmp_path / "batch",
            cancel=token,
        )

    worker = threading.Thread(target=_run)
    worker.start()
    deadline = time.monotonic() + 30
    report_path = None
    while time.monotonic() < deadline:
        found = list((done / "work").rglob("report.json"))
        if found and load_report(found[0]).status == "success":
            report_path = found[0]
            break
        if not worker.is_alive():
            break
        time.sleep(0.05)
    assert report_path is not None
    token.cancel()
    worker.join(20)
    assert not worker.is_alive()
    batch = holder["batch"]
    assert [run.status for run in batch.runs] == ["success", "interrupted"]
    assert batch.runs[1].execution is not None
    assert batch.runs[1].execution.error_type == "Cancelled"
    assert load_report(report_path).status == "success"
    assert load_report(batch.runs[1].report_path or "").status == "interrupted"


def test_cpu_time_limit_is_recorded_as_a_failure(tmp_path: Path):
    _load_tasks()
    root = _root(tmp_path, "burn")
    batch = execute_jobs(
        [_job(root, task="executor_burn", limits=ResourceLimits(cpu_time_s=1))],
        max_workers=1,
    )
    assert batch.runs[0].status == "failed"
    assert batch.runs[0].execution is not None
    assert batch.runs[0].execution.error_type == "CPUTimeLimitExceeded"
    assert batch.runs[0].execution.limits is not None
    assert batch.runs[0].execution.limits.cpu_time_s == 1
    assert batch.runs[0].execution.provenance.backend == "local-process"


def test_search_candidate_uses_the_same_executor(tmp_path: Path):
    _load_tasks()
    root = _root(tmp_path, "candidate")
    task = Registry.get_task("executor_copy")
    conf = pipeline_conf_from_candidate([task], {})
    job = JobSpec(
        name="candidate",
        conf=conf,
        source=str(root / "source.nt"),
        seed=str(root / "seed.nt"),
        result=str(root / "result.nt"),
        data_dir=str(root / "work"),
        module_paths=[str(TASKS)],
    )
    batch = execute_jobs([job], max_workers=1)
    assert batch.runs[0].status == "success"
    assert batch.runs[0].execution is not None
    assert batch.runs[0].execution.tasks[0].task == "executor_copy"
    assert (root / "result.nt").read_text(encoding="utf-8") == "<s> <p> <o> .\n"
