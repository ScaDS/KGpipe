"""Local sequential and bounded process execution for independent jobs."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import multiprocessing
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from pydantic import ValidationError

from kgpipe.api import Pipeline
from kgpipe.execution.attempt import PipelineRun
from kgpipe.common.model.pipeline import KgPipePlan
from kgpipe.common.model.task import TaskInterrupted
from kgpipe.execution.base import (
    BatchResult,
    CancelToken,
    JobSpec,
    WorkspaceCollisionError,
)
from kgpipe.execution.report import (
    EXECUTION_REPORT_SCHEMA,
    REPORT_FILENAME,
    ResourceLimits,
    artifact_for_file,
    build_execution_report,
    load_report,
    new_attempt_id,
    new_run_id,
    write_report,
)
from kgpipe.generation.spec import PipelineConf

_TERMINAL = {"success", "failed", "skipped"}


def default_max_workers() -> int:
    """Worker cap from the KGpipe config. Missing or invalid values mean one job."""
    try:
        from kgpipe.cli.config import load_config

        loaded = load_config() or {}
        if not isinstance(loaded, dict):
            return 1
        workers = int(loaded.get("parallel_jobs", 1))
    except Exception:
        return 1
    if workers < 1:
        return 1
    return workers


def execute_jobs(
    jobs: Sequence[JobSpec],
    *,
    max_workers: Optional[int] = None,
    timeout_s: Optional[float] = None,
    cpu_time_s: Optional[float] = None,
    batch_dir: Optional[os.PathLike[str] | str] = None,
    cancel: Optional[CancelToken] = None,
    run_id: Optional[str] = None,
) -> BatchResult:
    """Run independent pipeline jobs on the local machine.

    ``max_workers`` defaults to ``parallel_jobs`` in the KGpipe config. One
    worker runs each job in this process. More than one worker, a wall-clock
    timeout, a CPU-time limit, or a :class:`CancelToken` runs each job in its
    own spawned process. A parallel batch that reuses a data directory raises
    :class:`WorkspaceCollisionError` before any task runs.

    Two or more jobs write an orchestration report and store its ``run_id`` as
    ``parent_run_id`` on every child. One job does not add that wrapper.
    Results stay in submission order.
    """
    job_list = list(jobs)
    if not job_list:
        return BatchResult(runs=[])
    workers = default_max_workers() if max_workers is None else max_workers
    if workers < 1:
        raise ValueError("max_workers must be at least 1.")
    if workers > 1:
        _reject_shared_directories(job_list)

    drafted = [_with_limits(job, workers, timeout_s, cpu_time_s) for job in job_list]
    use_process = workers > 1 or cancel is not None or any(
        item.limits.timeout_s is not None or item.limits.cpu_time_s is not None
        for item in drafted
    )
    backend = "local-process" if use_process else "local"
    parent_run_id = new_run_id() if run_id is None else run_id
    parent_attempt_id = new_attempt_id()
    if len(drafted) > 1:
        prepared = [
            _freeze(job, backend=backend, parent_run_id=parent_run_id) for job in drafted
        ]
    else:
        prepared = [_freeze(job, backend=backend, parent_run_id=job.parent_run_id) for job in drafted]
        parent_run_id = None

    executor: SequentialExecutor | ProcessExecutor
    if use_process:
        executor = ProcessExecutor(workers, cancel)
    else:
        executor = SequentialExecutor(cancel)

    runs: list[PipelineRun] = []
    try:
        runs = executor.execute(prepared)
    except KeyboardInterrupt:
        runs = list(executor.partial_runs)
        raise
    finally:
        if (
            parent_run_id is not None
            and len(prepared) > 1
            and len(runs) == len(prepared)
        ):
            directory = (
                Path(batch_dir)
                if batch_dir is not None
                else Path(prepared[0].data_dir).resolve().parent / "batches" / parent_attempt_id
            )
            written = _write_orchestration(
                prepared,
                runs,
                directory=directory,
                run_id=parent_run_id,
                attempt_id=parent_attempt_id,
                limits=prepared[0].limits,
                backend=backend,
            )
            executor.batch_report = written.report
            executor.batch_report_path = written.report_path
    return BatchResult(
        runs=runs,
        report=getattr(executor, "batch_report", None),
        report_path=getattr(executor, "batch_report_path", None),
    )


class SequentialExecutor:
    """One job at a time in the current process."""

    def __init__(self, cancel: Optional[CancelToken] = None) -> None:
        self._cancel = cancel
        self.partial_runs: list[PipelineRun] = []
        self.batch_report = None
        self.batch_report_path = None

    def execute(self, jobs: Sequence[JobSpec]) -> list[PipelineRun]:
        runs: list[PipelineRun] = []
        self.partial_runs = runs
        try:
            for index, job in enumerate(jobs):
                if self._cancel is not None and self._cancel.is_set():
                    runs.append(_finalize(job, status="interrupted", error="cancelled", error_type="Cancelled"))
                    continue
                try:
                    runs.append(run_prepared(job))
                except TaskInterrupted:
                    runs.append(_interrupted_job(job))
                    for remaining in list(jobs)[index + 1 :]:
                        runs.append(
                            _finalize(
                                remaining,
                                status="interrupted",
                                error="cancelled",
                                error_type="Cancelled",
                            )
                        )
                    raise
        except KeyboardInterrupt:
            while len(runs) < len(jobs):
                runs.append(
                    _finalize(
                        list(jobs)[len(runs)],
                        status="interrupted",
                        error="cancelled",
                        error_type="Cancelled",
                    )
                )
            self.partial_runs = runs
            raise
        return runs


class ProcessExecutor:
    """At most ``max_workers`` spawned processes, one job each."""

    def __init__(self, max_workers: int, cancel: Optional[CancelToken] = None) -> None:
        self.max_workers = max_workers
        self._cancel = cancel
        self.partial_runs: list[PipelineRun] = []
        self.batch_report = None
        self.batch_report_path = None

    def execute(self, jobs: Sequence[JobSpec]) -> list[PipelineRun]:
        ctx = multiprocessing.get_context("spawn")
        pending = list(enumerate(jobs))
        running: dict[int, _Slot] = {}
        results: list[Optional[PipelineRun]] = [None] * len(jobs)
        try:
            while pending or running:
                if self._cancel is not None and self._cancel.is_set():
                    _stop_outstanding(pending, running, results)
                    break
                _start_available(ctx, pending, running, self.max_workers)
                _reap(running, results)
                if pending or running:
                    time.sleep(0.05)
        except KeyboardInterrupt:
            _stop_outstanding(pending, running, results)
            self.partial_runs = _runs_from(jobs, results)
            raise
        finally:
            for slot in list(running.values()):
                if slot.process.is_alive():
                    _kill_process_group(slot.process)
                _close_slot(slot)
        runs = _runs_from(jobs, results)
        self.partial_runs = runs
        return runs


def run_isolated_job(payload: dict, connection) -> None:
    """Process entry point. Starts a new session, runs one job, and sends the report path."""
    try:
        os.setsid()
    except OSError:
        pass
    spec = JobSpec.model_validate(payload)
    if spec.limits.cpu_time_s is not None:
        _apply_cpu_limit(spec.limits.cpu_time_s)
    try:
        connection.send({"report_path": execute_spec(spec)})
    except TaskInterrupted:
        connection.send({"report_path": str(Path(spec.run_dir or "") / REPORT_FILENAME)})
    except Exception as exc:
        connection.send({"error": f"{type(exc).__name__}: {exc}", "error_type": type(exc).__name__})
    finally:
        connection.close()


def execute_spec(spec: JobSpec) -> str:
    """Import the job's tasks, run the pipeline, and return ``report.json``."""
    _load_task_modules(spec)
    pipeline = Pipeline.from_conf(
        spec.name,
        spec.conf,
        source=spec.source,
        seed=spec.seed,
        result=spec.result,
        data_dir=spec.data_dir,
        ontology=spec.ontology,
        base_dir=spec.base_dir,
        stable_files=spec.stable_files,
    )
    outcome = pipeline.run(
        stable_files_override=spec.stable_files_override,
        run_dir=spec.run_dir,
        run_id=spec.run_id,
        attempt_id=spec.attempt_id,
        parent_run_id=spec.parent_run_id,
        execution_backend=spec.executor_backend,
        limits=spec.limits,
    )
    if outcome.report_path is None:
        raise RuntimeError(f"Pipeline '{spec.name}' did not write a report.")
    return outcome.report_path


def run_prepared(spec: JobSpec) -> PipelineRun:
    """Run one prepared job in this process and reload its report."""
    try:
        path = Path(execute_spec(spec))
    except TaskInterrupted:
        raise
    except Exception as exc:
        return _finalize(
            spec,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            error_type=type(exc).__name__,
        )
    return _pipeline_run(load_report(path), path)


class _Slot:
    def __init__(self, spec: JobSpec, process, connection, started: float) -> None:
        self.spec = spec
        self.process = process
        self.connection = connection
        self.started = started


def _with_limits(
    job: JobSpec,
    max_workers: int,
    timeout_s: Optional[float],
    cpu_time_s: Optional[float],
) -> JobSpec:
    limits = ResourceLimits(
        max_workers=max_workers,
        timeout_s=job.limits.timeout_s if job.limits.timeout_s is not None else timeout_s,
        cpu_time_s=job.limits.cpu_time_s if job.limits.cpu_time_s is not None else cpu_time_s,
    )
    return job.model_copy(update={"limits": limits})


def _freeze(job: JobSpec, *, backend: str, parent_run_id: Optional[str]) -> JobSpec:
    run_id = job.run_id or new_run_id()
    attempt_id = job.attempt_id or new_attempt_id()
    data_dir = str(Path(job.data_dir).resolve())
    run_dir = (
        str(Path(job.run_dir).resolve())
        if job.run_dir
        else str(Path(data_dir) / "runs" / attempt_id)
    )
    return job.model_copy(
        update={
            "run_id": run_id,
            "attempt_id": attempt_id,
            "data_dir": data_dir,
            "run_dir": run_dir,
            "source": _absolute(job.source),
            "seed": _absolute(job.seed),
            "result": _absolute(job.result),
            "ontology": _absolute(job.ontology),
            "base_dir": _absolute(job.base_dir),
            "module_paths": [str(Path(path).resolve()) for path in job.module_paths],
            "parent_run_id": parent_run_id,
            "executor_backend": backend,
        }
    )


def _reject_shared_directories(jobs: Sequence[JobSpec]) -> None:
    seen: dict[Path, str] = {}
    for job in jobs:
        key = Path(job.data_dir).resolve()
        previous = seen.get(key)
        if previous is not None:
            raise WorkspaceCollisionError(
                f"Jobs {previous!r} and {job.name!r} share data_dir {key}. "
                "Parallel runs need one workspace each."
            )
        seen[key] = job.name


def _load_task_modules(spec: JobSpec) -> None:
    for name in spec.modules:
        importlib.import_module(name)
    for raw in spec.module_paths:
        path = Path(raw).resolve()
        module_name = "kgpipe_job_" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
        if module_name in sys.modules:
            continue
        loaded = importlib.util.spec_from_file_location(module_name, path)
        if loaded is None or loaded.loader is None:
            raise ImportError(f"Cannot load task module {path}.")
        module = importlib.util.module_from_spec(loaded)
        sys.modules[module_name] = module
        loaded.loader.exec_module(module)


def _apply_cpu_limit(seconds: float) -> None:
    limit = max(1, math.ceil(seconds))
    resource_module = __import__("resource")
    resource_module.setrlimit(resource_module.RLIMIT_CPU, (limit, limit))


def _start_available(ctx, pending: list, running: dict[int, _Slot], max_workers: int) -> None:
    while pending and len(running) < max_workers:
        index, spec = pending.pop(0)
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        process = ctx.Process(
            target=run_isolated_job,
            name=f"kgpipe-{spec.attempt_id}",
            args=(spec.model_dump(mode="json"), child_conn),
        )
        process.start()
        child_conn.close()
        running[index] = _Slot(spec, process, parent_conn, time.monotonic())


def _reap(running: dict[int, _Slot], results: list[Optional[PipelineRun]]) -> None:
    for index, slot in list(running.items()):
        timed_out = (
            slot.spec.limits.timeout_s is not None
            and (time.monotonic() - slot.started) >= slot.spec.limits.timeout_s
        )
        if slot.process.is_alive() and timed_out:
            _kill_process_group(slot.process)
            slot.process.join(2)
            results[index] = _finalize(
                slot.spec,
                status="failed",
                error="Job exceeded the wall-clock timeout.",
                error_type="TimeoutError",
                keep_terminal=True,
            )
            _close_slot(slot)
            del running[index]
            continue
        if slot.process.is_alive():
            continue
        results[index] = _collect(slot)
        _close_slot(slot)
        del running[index]


def _stop_outstanding(pending: list, running: dict[int, _Slot], results: list[Optional[PipelineRun]]) -> None:
    for index, slot in list(running.items()):
        if slot.process.is_alive():
            _kill_process_group(slot.process)
            slot.process.join(2)
            results[index] = _finalize(
                slot.spec,
                status="interrupted",
                error="cancelled",
                error_type="Cancelled",
                keep_terminal=True,
            )
        else:
            results[index] = _collect(slot)
        _close_slot(slot)
        running.pop(index, None)
    while pending:
        index, spec = pending.pop(0)
        results[index] = _finalize(spec, status="interrupted", error="cancelled", error_type="Cancelled")


def _collect(slot: _Slot) -> PipelineRun:
    message = None
    try:
        if slot.connection.poll():
            message = slot.connection.recv()
    except (EOFError, OSError):
        message = None
    if isinstance(message, dict) and message.get("report_path"):
        path = Path(str(message["report_path"]))
        if path.is_file():
            try:
                report = load_report(path)
            except (OSError, ValueError):
                report = None
            if report is not None and report.status != "running":
                return _pipeline_run(report, path)
    exitcode = slot.process.exitcode
    cpu_signals = {signal.SIGXCPU, signal.SIGKILL}
    if (
        slot.spec.limits.cpu_time_s is not None
        and exitcode is not None
        and exitcode < 0
        and -exitcode in cpu_signals
    ):
        return _finalize(
            slot.spec,
            status="failed",
            error="CPU time limit exceeded.",
            error_type="CPUTimeLimitExceeded",
            keep_terminal=True,
        )
    if isinstance(message, dict) and message.get("error"):
        error = str(message["error"])
        error_type = str(message.get("error_type") or "RuntimeError")
    else:
        error, error_type = _exit_failure(exitcode)
    return _finalize(
        slot.spec,
        status="failed",
        error=error,
        error_type=error_type,
        keep_terminal=True,
    )


def _kill_process_group(process) -> None:
    pid = process.pid
    if pid is None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not process.is_alive():
            return
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                process.kill()
            except OSError:
                return
        process.join(0.3)


def _close_slot(slot: _Slot) -> None:
    try:
        slot.connection.close()
    except OSError:
        pass


def _exit_failure(exitcode: Optional[int]) -> tuple[str, str]:
    if exitcode is None:
        return "Job process did not finish.", "RuntimeError"
    if exitcode < 0:
        number = -exitcode
        if number == signal.SIGXCPU:
            return "CPU time limit exceeded.", "CPUTimeLimitExceeded"
        try:
            name = signal.Signals(number).name
        except ValueError:
            name = str(number)
        return f"Job process exited with {name}.", "ProcessSignal"
    return f"Job process exited with status {exitcode}.", "SystemExit"


def _runs_from(jobs: Sequence[JobSpec], results: list[Optional[PipelineRun]]) -> list[PipelineRun]:
    runs: list[PipelineRun] = []
    for index, job in enumerate(jobs):
        item = results[index] if index < len(results) else None
        if item is None:
            item = _finalize(job, status="failed", error="Job produced no result.", error_type="RuntimeError")
        runs.append(item)
    return runs


def _interrupted_job(spec: JobSpec) -> PipelineRun:
    path = Path(spec.run_dir or "") / REPORT_FILENAME
    if path.is_file():
        try:
            return _pipeline_run(load_report(path), path)
        except (OSError, ValueError):
            pass
    return _finalize(spec, status="interrupted", error="interrupted", error_type="KeyboardInterrupt")


def _finalize(
    spec: JobSpec,
    *,
    status: str,
    error: str,
    error_type: str,
    keep_terminal: bool = False,
) -> PipelineRun:
    directory = Path(spec.run_dir or "")
    report_path = directory / REPORT_FILENAME
    existing = None
    if report_path.is_file():
        try:
            existing = load_report(report_path)
        except (OSError, ValueError):
            existing = None
    if existing is not None and keep_terminal and existing.status in _TERMINAL:
        return _pipeline_run(existing, report_path)
    if existing is not None and existing.status == "interrupted" and status == "interrupted":
        return _pipeline_run(existing, report_path)

    now = datetime.now(timezone.utc)
    if existing is None:
        report = build_execution_report(
            name=spec.name,
            fingerprint=_conf_fingerprint(spec.conf),
            status=status,  # type: ignore[arg-type]
            run_id=spec.run_id,
            attempt_id=spec.attempt_id,
            original=spec.conf.model_dump(mode="json"),
            error=error,
            error_type=error_type,
            parent_run_id=spec.parent_run_id,
            backend=spec.executor_backend,
            limits=spec.limits,
            started_at=now,
            ended_at=now,
            duration=0.0,
        )
    else:
        started = _parse_time(existing.started_at)
        provenance = existing.provenance.model_copy(
            update={
                "backend": spec.executor_backend or existing.provenance.backend,
                "parent_run_id": spec.parent_run_id or existing.provenance.parent_run_id,
            }
        )
        report = existing.model_copy(
            update={
                "status": status,
                "error": error,
                "error_type": error_type,
                "ended_at": _iso(now),
                "duration": round((now - started).total_seconds(), 6),
                "limits": spec.limits,
                "provenance": provenance,
            }
        )
    written = write_report(report, directory)
    return _pipeline_run(written.report, written.report_path)


def _pipeline_run(report, report_path: Path) -> PipelineRun:
    status = report.status if report.status in {"success", "failed", "skipped", "interrupted"} else "failed"
    plan_payload = report.plan or {}
    if "steps" not in plan_payload:
        plan = KgPipePlan(steps=[])
    else:
        try:
            plan = KgPipePlan.model_validate(plan_payload)
        except ValidationError:
            plan = KgPipePlan(steps=[])
    return PipelineRun(
        name=report.name,
        status=status,
        plan=plan,
        reports=[],
        result=plan.result,
        error=report.error,
        duration=report.duration,
        fingerprint=report.fingerprint or "",
        run_id=report.run_id,
        attempt_id=report.attempt_id,
        report_path=str(report_path),
        summary_path=str(report_path.parent / "summary.txt"),
        execution=report,
    )


def _write_orchestration(
    jobs: Sequence[JobSpec],
    runs: Sequence[PipelineRun],
    *,
    directory: Path,
    run_id: str,
    attempt_id: str,
    limits: ResourceLimits,
    backend: str,
):
    statuses = [run.status for run in runs]
    if any(status == "failed" for status in statuses):
        status = "failed"
    elif any(status == "interrupted" for status in statuses):
        status = "interrupted"
    elif statuses and all(status == "skipped" for status in statuses):
        status = "skipped"
    else:
        status = "success"
    failed = next((run for run in runs if run.status == "failed" and run.error), None)
    fingerprints = [
        {"name": job.name, "fingerprint": run.fingerprint} for job, run in zip(jobs, runs)
    ]
    payload = {"schema": EXECUTION_REPORT_SCHEMA, "kind": "orchestration", "jobs": fingerprints}
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    artifacts = []
    for run in runs:
        if run.report_path:
            artifacts.append(artifact_for_file(Path(run.report_path), role="run", format="json"))
    error = None
    error_type = None
    if failed is not None:
        error = failed.error
        error_type = None if failed.execution is None else failed.execution.error_type
    elif status == "interrupted":
        error = "cancelled"
        error_type = "Cancelled"
    report = build_execution_report(
        name="batch",
        kind="orchestration",
        fingerprint=fingerprint,
        status=status,  # type: ignore[arg-type]
        run_id=run_id,
        attempt_id=attempt_id,
        original={"jobs": [job.name for job in jobs]},
        effective={"jobs": fingerprints, "max_workers": limits.max_workers},
        plan={"runs": [run.attempt_id for run in runs]},
        artifacts=artifacts,
        error=error,
        error_type=error_type,
        backend=backend,
        limits=limits,
    )
    return write_report(report, directory)


def _conf_fingerprint(conf: PipelineConf) -> str:
    return hashlib.sha256(conf.model_dump_json().encode("utf-8")).hexdigest()


def _absolute(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    return str(Path(value).resolve())


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds")
