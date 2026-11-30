"""One in-process pipeline attempt and its result."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, Union

from pydantic import BaseModel, ConfigDict

from kgpipe.common.model.data import Data
from kgpipe.common.model.pipeline import KgPipe, KgPipePlan
from kgpipe.common.model.task import KgTaskReport, TaskInterrupted
from kgpipe.execution.report import (
    ExecutionReport,
    ResourceLimits,
    new_attempt_id,
    new_run_id,
    pipeline_execution_report,
    write_report,
)

__all__ = ["PipelineRun", "run_attempt"]


class PipelineRun(BaseModel):
    """Structured result of :meth:`kgpipe.Pipeline.run`.

    ``status`` is ``success`` when at least one task succeeded and none failed,
    ``skipped`` when every task was skipped, and ``failed`` when a task failed
    or execution stopped. A cancelled batch job can also be ``interrupted``.
    Task failures stay on ``reports``. ``duration`` is
    the wall time of the execution call. ``plan`` is the plan that was executed.

    ``fingerprint`` is the resolved configuration. ``run_id`` identifies the
    execution and ``attempt_id`` identifies this try. Neither is the
    fingerprint. ``execution`` is the ``kgpipe.execution/v1`` report written to
    ``report_path``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    status: Literal["success", "failed", "skipped", "interrupted"]
    plan: KgPipePlan
    reports: list[KgTaskReport]
    result: Optional[Data] = None
    error: Optional[str] = None
    duration: float = 0.0
    fingerprint: str = ""
    run_id: str = ""
    attempt_id: str = ""
    report_path: Optional[str] = None
    summary_path: Optional[str] = None
    execution: Optional[ExecutionReport] = None


def run_attempt(
    pipe: KgPipe,
    *,
    name: str,
    original: dict[str, Any],
    backend: Optional[str] = None,
    stable_files_override: bool = False,
    run_dir: Optional[Union[str, Path]] = None,
    run_id: Optional[str] = None,
    attempt_id: Optional[str] = None,
    parent_run_id: Optional[str] = None,
    execution_backend: Optional[str] = None,
    limits: Optional[ResourceLimits] = None,
) -> PipelineRun:
    """Execute a planned pipeline and write the attempt report.

    An interrupt writes ``status='interrupted'`` and is re-raised. A report
    with ``status='running'`` is written first, so a hard stop still leaves a
    directory to discover.
    """
    resolved_run_id = run_id or new_run_id()
    resolved_attempt_id = attempt_id or new_attempt_id()
    directory = (
        Path(run_dir)
        if run_dir is not None
        else Path(pipe.data_dir) / "runs" / resolved_attempt_id
    )
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    reports: list[KgTaskReport] = []
    status: Literal["success", "failed", "skipped", "interrupted", "running"] = "running"
    error: Optional[str] = None
    error_type: Optional[str] = None
    written_report: Optional[ExecutionReport] = None
    report_path: Optional[Path] = None
    summary_path: Optional[Path] = None

    def _persist() -> None:
        nonlocal written_report, report_path, summary_path
        execution = pipeline_execution_report(
            name=name,
            status=status,
            plan=pipe.plan,
            reports=reports,
            original=original,
            data_dir=str(pipe.data_dir),
            run_id=resolved_run_id,
            attempt_id=resolved_attempt_id,
            started_at=started_at,
            duration=time.perf_counter() - started,
            error=error,
            error_type=error_type,
            parent_run_id=parent_run_id,
            backend=backend if execution_backend is None else execution_backend,
            limits=limits,
        )
        written = write_report(execution, directory)
        written_report = written.report
        report_path = written.report_path
        summary_path = written.summary_path

    def _on_report(report: KgTaskReport) -> None:
        reports.append(report)
        _persist()

    try:
        _persist()
        try:
            reports = list(
                pipe.run(
                    stable_files_override=stable_files_override,
                    log_dir=directory / "logs",
                    on_report=_on_report,
                )
            )
        except TaskInterrupted as exc:
            reports = list(exc.reports)
            status = "interrupted"
            error = "interrupted"
            error_type = "KeyboardInterrupt"
            raise
        except Exception as exc:
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
            error_type = type(exc).__name__
        else:
            status = _run_status(reports)
            if status == "failed":
                failed = next(
                    (
                        report
                        for report in reports
                        if report.status == "failed" and report.error
                    ),
                    None,
                )
                if failed is not None:
                    error = failed.error
                    error_type = failed.error_type
                elif error is None:
                    error = "Pipeline produced no task reports."
    finally:
        if status == "running":
            status = "interrupted"
            error = error or "interrupted"
            error_type = error_type or "KeyboardInterrupt"
        _persist()

    if status not in {"success", "failed", "skipped"}:
        raise RuntimeError(f"Pipeline '{name}' ended as {status}.")
    return PipelineRun(
        name=name,
        status=status,
        plan=pipe.plan,
        reports=reports,
        result=pipe.plan.result,
        error=error,
        duration=time.perf_counter() - started,
        fingerprint=pipe.plan.fingerprint,
        run_id=resolved_run_id,
        attempt_id=resolved_attempt_id,
        report_path=None if report_path is None else str(report_path),
        summary_path=None if summary_path is None else str(summary_path),
        execution=written_report,
    )


def _run_status(reports: Sequence[KgTaskReport]) -> Literal["success", "failed", "skipped"]:
    if not reports or any(report.status == "failed" for report in reports):
        return "failed"
    if all(report.status == "skipped" for report in reports):
        return "skipped"
    return "success"
