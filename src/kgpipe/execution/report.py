"""Versioned execution reports for pipelines, optimization, and orchestration.

A run writes ``report.json`` (``kgpipe.execution/v1``), ``summary.txt``,
``plan.json``, and ``artifacts.json`` into its own directory. The config
fingerprint identifies the resolved candidate. ``run_id`` and ``attempt_id``
identify this execution and are not that fingerprint. Artifact entries carry
file URIs and sha256 checksums so a catalog can point at them without reading
stdout.
"""

from __future__ import annotations

import hashlib
import json
import platform
import socket
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Optional, Sequence
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from kgpipe.common.model.pipeline import KgPipePlan
from kgpipe.common.model.task import KgTaskReport

EXECUTION_REPORT_SCHEMA = "kgpipe.execution/v1"
REPORT_FILENAME = "report.json"
SUMMARY_FILENAME = "summary.txt"
PLAN_FILENAME = "plan.json"
ARTIFACTS_FILENAME = "artifacts.json"

ReportKind = Literal["pipeline", "optimization", "orchestration"]
ReportStatus = Literal["success", "failed", "skipped", "interrupted", "running"]
TaskStatus = Literal["success", "failed", "skipped", "interrupted"]


class ArtifactRef(BaseModel):
    """One file or directory a run consumed or produced."""

    model_config = ConfigDict(extra="forbid")

    role: str
    path: str
    uri: str
    format: Optional[str] = None
    sha256: Optional[str] = None
    size: Optional[int] = None
    step_id: Optional[str] = None
    port: Optional[str] = None


class TaskAttempt(BaseModel):
    """Timing and outcome of one step in an attempt."""

    model_config = ConfigDict(extra="forbid")

    step_id: str
    task: str
    status: TaskStatus
    started_at: str
    ended_at: str
    duration: float
    error: Optional[str] = None
    error_type: Optional[str] = None
    reason: Optional[str] = None
    log: Optional[str] = None
    inputs: list[ArtifactRef] = Field(default_factory=list)
    outputs: list[ArtifactRef] = Field(default_factory=list)


class ResourceLimits(BaseModel):
    """Caps applied to one attempt or to the batch that started it."""

    model_config = ConfigDict(extra="forbid")

    max_workers: int = 1
    timeout_s: Optional[float] = None
    cpu_time_s: Optional[float] = None

    @field_validator("max_workers")
    @classmethod
    def _at_least_one(cls, value: int) -> int:
        if value < 1:
            raise ValueError("max_workers must be at least 1.")
        return value

    @field_validator("timeout_s", "cpu_time_s")
    @classmethod
    def _positive(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and value <= 0:
            raise ValueError("A resource limit must be greater than zero.")
        return value


class Provenance(BaseModel):
    """Where and with which code an attempt ran."""

    model_config = ConfigDict(extra="forbid")

    kgpipe_version: str
    python: str
    platform: str
    hostname: str
    cwd: str
    command: Optional[str] = None
    git_revision: Optional[str] = None
    parent_run_id: Optional[str] = None
    backend: Optional[str] = None


class ExecutionReport(BaseModel):
    """Machine-readable result of one pipeline, optimization, or orchestration attempt."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_version: str = Field(default=EXECUTION_REPORT_SCHEMA, alias="schema")
    kind: ReportKind = "pipeline"
    name: str
    run_id: str
    attempt_id: str
    fingerprint: str
    status: ReportStatus
    started_at: str
    ended_at: Optional[str] = None
    duration: float = 0.0
    error: Optional[str] = None
    error_type: Optional[str] = None
    original: dict[str, Any] = Field(default_factory=dict)
    effective: dict[str, Any] = Field(default_factory=dict)
    plan: dict[str, Any] = Field(default_factory=dict)
    tasks: list[TaskAttempt] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    limits: Optional[ResourceLimits] = None
    provenance: Provenance


class ArtifactManifest(BaseModel):
    """Checksum list for one attempt, including the report file itself."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_version: str = Field(default=EXECUTION_REPORT_SCHEMA, alias="schema")
    kind: ReportKind
    name: str
    run_id: str
    attempt_id: str
    fingerprint: str
    status: ReportStatus
    artifacts: list[ArtifactRef]


@dataclass(frozen=True)
class WrittenRun:
    """Paths written for one attempt."""

    directory: Path
    report_path: Path
    summary_path: Path
    plan_path: Path
    artifacts_path: Path
    report: ExecutionReport


def new_run_id() -> str:
    """Identifier for one execution. Stable across retries of that execution."""
    return f"run-{uuid4().hex}"


def new_attempt_id() -> str:
    """Identifier for one try. A new attempt does not change the config fingerprint."""
    return f"attempt-{uuid4().hex}"


def file_sha256(path: Path) -> Optional[str]:
    """sha256 of a regular file. Missing files and directories have no checksum."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_for_file(
    path: Path,
    *,
    role: str,
    format: Optional[str] = None,
    step_id: Optional[str] = None,
    port: Optional[str] = None,
    sha256: Optional[str] = None,
    compute_hash: bool = True,
) -> ArtifactRef:
    """Describe ``path`` with a file URI. ``sha256`` overrides hashing."""
    resolved = Path(path).resolve()
    checksum = sha256
    if checksum is None and compute_hash:
        checksum = file_sha256(resolved)
    size = resolved.stat().st_size if resolved.is_file() else None
    return ArtifactRef(
        role=role,
        path=str(resolved),
        uri=resolved.as_uri(),
        format=format,
        sha256=checksum,
        size=size,
        step_id=step_id,
        port=port,
    )


def collect_provenance(
    *,
    parent_run_id: Optional[str] = None,
    command: Optional[str] = None,
    backend: Optional[str] = None,
) -> Provenance:
    """Record the interpreter, host, and, when this checkout is a git repo, the revision."""
    return Provenance(
        kgpipe_version=_kgpipe_version(),
        python=sys.version.split()[0],
        platform=platform.platform(),
        hostname=socket.gethostname(),
        cwd=str(Path.cwd()),
        command=command if command is not None else " ".join(sys.argv),
        git_revision=_git_revision(),
        parent_run_id=parent_run_id,
        backend=backend,
    )


def build_execution_report(
    *,
    name: str,
    fingerprint: str,
    status: ReportStatus,
    kind: ReportKind = "pipeline",
    run_id: Optional[str] = None,
    attempt_id: Optional[str] = None,
    original: Optional[dict[str, Any]] = None,
    effective: Optional[dict[str, Any]] = None,
    plan: Optional[dict[str, Any]] = None,
    tasks: Optional[Sequence[TaskAttempt]] = None,
    artifacts: Optional[Sequence[ArtifactRef]] = None,
    error: Optional[str] = None,
    error_type: Optional[str] = None,
    started_at: Optional[datetime] = None,
    ended_at: Optional[datetime] = None,
    duration: float = 0.0,
    provenance: Optional[Provenance] = None,
    parent_run_id: Optional[str] = None,
    command: Optional[str] = None,
    backend: Optional[str] = None,
    limits: Optional[ResourceLimits] = None,
) -> ExecutionReport:
    """Build a report for a pipeline attempt or for an optimization or orchestration parent."""
    started = started_at or datetime.now(timezone.utc)
    ended = ended_at or datetime.now(timezone.utc)
    return ExecutionReport(
        schema_version=EXECUTION_REPORT_SCHEMA,
        kind=kind,
        name=name,
        run_id=_check_id(run_id or new_run_id(), "run_id"),
        attempt_id=_check_id(attempt_id or new_attempt_id(), "attempt_id"),
        fingerprint=fingerprint,
        status=status,
        started_at=_iso(started),
        ended_at=_iso(ended),
        duration=round(duration, 6),
        error=error,
        error_type=error_type,
        original=dict(original or {}),
        effective=dict(effective or {}),
        plan=dict(plan or {}),
        tasks=list(tasks or []),
        artifacts=list(artifacts or []),
        limits=limits,
        provenance=provenance
        or collect_provenance(parent_run_id=parent_run_id, command=command, backend=backend),
    )


def pipeline_execution_report(
    *,
    name: str,
    status: ReportStatus,
    plan: KgPipePlan,
    reports: Sequence[KgTaskReport],
    original: dict[str, Any],
    data_dir: str,
    run_id: str,
    attempt_id: str,
    started_at: datetime,
    duration: float,
    error: Optional[str] = None,
    error_type: Optional[str] = None,
    ended_at: Optional[datetime] = None,
    parent_run_id: Optional[str] = None,
    command: Optional[str] = None,
    backend: Optional[str] = None,
    limits: Optional[ResourceLimits] = None,
) -> ExecutionReport:
    """Report for one fixed-pipeline attempt, including the resolved plan and task timings."""
    tasks = _task_attempts(plan, reports)
    artifacts = _pipeline_artifacts(plan, tasks)
    return build_execution_report(
        name=name,
        kind="pipeline",
        fingerprint=plan.fingerprint,
        status=status,
        run_id=run_id,
        attempt_id=attempt_id,
        original=original,
        effective=_effective_config(plan, data_dir),
        plan=plan.model_dump(mode="json"),
        tasks=tasks,
        artifacts=artifacts,
        error=error,
        error_type=error_type,
        started_at=started_at,
        ended_at=ended_at,
        duration=duration,
        parent_run_id=parent_run_id,
        command=command,
        backend=backend,
        limits=limits,
    )


def render_summary(report: ExecutionReport, *, report_path: Optional[Path] = None) -> str:
    """Human-readable summary. The machine-readable result is ``report.json``."""
    headline = f"{report.status}  {report.name}".rstrip()
    if report.status == "skipped":
        headline = f"{headline}  cached"
    lines = [
        headline,
        f"schema: {report.schema_version}",
        f"kind: {report.kind}",
        f"fingerprint: {report.fingerprint}",
        f"run: {report.run_id}",
        f"attempt: {report.attempt_id}",
        f"duration: {report.duration:.3f}s",
    ]
    if report.limits is not None:
        parts = [f"workers={report.limits.max_workers}"]
        if report.limits.timeout_s is not None:
            parts.append(f"timeout={report.limits.timeout_s:g}s")
        if report.limits.cpu_time_s is not None:
            parts.append(f"cpu={report.limits.cpu_time_s:g}s")
        lines.append("limits: " + " ".join(parts))
    if report.error:
        lines.append(f"error: {report.error}")
    if report.kind == "optimization":
        best = report.effective.get("best")
        if isinstance(best, dict) and best.get("score") is not None:
            lines.append(f"best: {best['score']}")
        elif best:
            lines.append(f"best: {best}")
        history = report.effective.get("history")
        if isinstance(history, list):
            lines.append(f"trials: {len(history)}")
    result = _result_path(report)
    if result:
        lines.append(f"result: {result}")
    for task in report.tasks:
        suffix = f"  {task.error}" if task.error else ""
        reason = f"  {task.reason}" if task.reason else ""
        lines.append(f"{task.step_id}  {task.task}  {task.status}  {task.duration:.3f}s{suffix}{reason}")
        if task.log:
            lines.append(f"  log  {task.log}")
    if report_path is not None:
        lines.append(f"report: {report_path}")
    return "\n".join(lines)


def write_report(report: ExecutionReport, directory: Path) -> WrittenRun:
    """Write the report, summary, plan, and artifact manifest into ``directory``.

    The manifest checksums ``report.json``. The report does not checksum itself.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    plan_path = directory / PLAN_FILENAME
    summary_path = directory / SUMMARY_FILENAME
    report_path = directory / REPORT_FILENAME
    artifacts_path = directory / ARTIFACTS_FILENAME

    _atomic_write(plan_path, json.dumps(report.plan, indent=2, sort_keys=True) + "\n")
    summary = render_summary(report, report_path=report_path)
    _atomic_write(summary_path, summary + "\n")

    artifacts = [
        item
        for item in report.artifacts
        if item.role not in {"plan", "summary", "report", "manifest"}
    ]
    artifacts.append(artifact_for_file(plan_path, role="plan", format="json"))
    artifacts.append(artifact_for_file(summary_path, role="summary", format="text"))
    artifacts.append(artifact_for_file(report_path, role="report", format="json", compute_hash=False))
    stored = report.model_copy(update={"artifacts": artifacts})
    _atomic_write(report_path, stored.model_dump_json(indent=2, by_alias=True) + "\n")

    manifest_artifacts = []
    report_uri = report_path.resolve().as_uri()
    for item in artifacts:
        if item.role == "report" and item.uri == report_uri:
            manifest_artifacts.append(
                artifact_for_file(report_path, role="report", format="json")
            )
        else:
            manifest_artifacts.append(item)
    manifest_artifacts.append(
        artifact_for_file(artifacts_path, role="manifest", format="json", compute_hash=False)
    )
    manifest = ArtifactManifest(
        schema_version=EXECUTION_REPORT_SCHEMA,
        kind=stored.kind,
        name=stored.name,
        run_id=stored.run_id,
        attempt_id=stored.attempt_id,
        fingerprint=stored.fingerprint,
        status=stored.status,
        artifacts=manifest_artifacts,
    )
    _atomic_write(artifacts_path, manifest.model_dump_json(indent=2, by_alias=True) + "\n")
    return WrittenRun(
        directory=directory,
        report_path=report_path,
        summary_path=summary_path,
        plan_path=plan_path,
        artifacts_path=artifacts_path,
        report=stored,
    )


def load_report(path: Path) -> ExecutionReport:
    """Load ``report.json``. An unknown ``schema`` is an error."""
    return _load_model(Path(path), ExecutionReport)


def load_manifest(path: Path) -> ArtifactManifest:
    """Load ``artifacts.json``."""
    return _load_model(Path(path), ArtifactManifest)


def discover_reports(root: Path) -> list[ExecutionReport]:
    """Load every ``kgpipe.execution/v1`` report under ``root``.

    A directory that itself contains ``report.json`` is that one attempt.
    Other JSON files, including a legacy ``exec-report.json``, are ignored.
    """
    found: list[ExecutionReport] = []
    for path in _report_paths(root):
        try:
            found.append(load_report(path))
        except (OSError, ValueError, ValidationError, json.JSONDecodeError):
            continue
    return found


def discover_artifacts(root: Path) -> list[ArtifactRef]:
    """Artifact refs for every discovered attempt.

    Prefers ``artifacts.json``, which checksums the report file. Callers use
    the ``uri`` and ``sha256`` fields; they do not need the run's stdout.
    """
    found: list[ArtifactRef] = []
    seen: set[tuple[str, str, Optional[str], Optional[str]]] = set()
    for report_path in _report_paths(root):
        artifacts = _artifacts_for_report(report_path)
        for artifact in artifacts:
            key = (artifact.role, artifact.uri, artifact.step_id, artifact.port)
            if key in seen:
                continue
            seen.add(key)
            found.append(artifact)
    return found


def _artifacts_for_report(report_path: Path) -> list[ArtifactRef]:
    sidecar = report_path.parent / ARTIFACTS_FILENAME
    if sidecar.is_file():
        try:
            return list(load_manifest(sidecar).artifacts)
        except (OSError, ValueError, ValidationError, json.JSONDecodeError):
            pass
    try:
        return list(load_report(report_path).artifacts)
    except (OSError, ValueError, ValidationError, json.JSONDecodeError):
        return []


def _report_paths(root: Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root] if root.name == REPORT_FILENAME else []
    direct = root / REPORT_FILENAME
    if direct.is_file():
        return [direct]
    return sorted(path for path in root.rglob(REPORT_FILENAME) if path.is_file())


def _load_model(path: Path, model: type[ExecutionReport] | type[ArtifactManifest]):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    try:
        loaded = model.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Invalid execution report {path}: {exc}") from exc
    if loaded.schema_version != EXECUTION_REPORT_SCHEMA:
        raise ValueError(
            f"Unsupported execution report schema {loaded.schema_version!r}. "
            f"Supported: {EXECUTION_REPORT_SCHEMA}."
        )
    return loaded


def _pipeline_artifacts(plan: KgPipePlan, tasks: Sequence[TaskAttempt]) -> list[ArtifactRef]:
    artifacts: list[ArtifactRef] = []
    for role, data in (("source", plan.source), ("seed", plan.seed), ("result", plan.result)):
        if data is None:
            continue
        artifacts.append(
            artifact_for_file(
                Path(data.path),
                role=role,
                format=_format_name(data.format),
            )
        )
    for task in tasks:
        artifacts.extend(task.inputs)
        artifacts.extend(task.outputs)
        if task.log:
            artifacts.append(
                artifact_for_file(
                    Path(task.log),
                    role="log",
                    format="text",
                    step_id=task.step_id,
                )
            )
    return artifacts


def _task_attempts(plan: KgPipePlan, reports: Sequence[KgTaskReport]) -> list[TaskAttempt]:
    attempts: list[TaskAttempt] = []
    for index, report in enumerate(reports):
        step = plan.steps[index] if index < len(plan.steps) else None
        step_id = step.id if step is not None and step.id else report.task_name
        task_name = step.task if step is not None else report.task_name
        started = datetime.fromtimestamp(report.start_ts, timezone.utc)
        ended = started + timedelta(seconds=report.duration)
        status = report.status if report.status in {"success", "failed", "skipped", "interrupted"} else "failed"
        attempts.append(
            TaskAttempt(
                step_id=step_id,
                task=task_name,
                status=status,  # type: ignore[arg-type]
                started_at=_iso(started),
                ended_at=_iso(ended),
                duration=round(report.duration, 6),
                error=report.error,
                error_type=report.error_type,
                reason=report.reason,
                log=report.log_path,
                inputs=_step_files(step, "input", step_id) if step is not None else _data_files(report.inputs, "input", step_id),
                outputs=_step_files(step, "output", step_id) if step is not None else _data_files(report.outputs, "output", step_id),
            )
        )
    return attempts


def _step_files(step: Any, direction: str, step_id: str) -> list[ArtifactRef]:
    ports = dict(step.inputs if direction == "input" else step.outputs)
    items = list(step.input if direction == "input" else step.output)
    if len(ports) != len(items):
        return _data_files(items, direction, step_id)
    artifacts: list[ArtifactRef] = []
    for port, data in zip(ports, items):
        artifacts.append(
            artifact_for_file(
                Path(data.path),
                role=direction,
                format=_format_name(data.format),
                step_id=step_id,
                port=port,
            )
        )
    return artifacts


def _data_files(items: Sequence[Any], role: str, step_id: str) -> list[ArtifactRef]:
    return [
        artifact_for_file(
            Path(data.path),
            role=role,
            format=_format_name(data.format),
            step_id=step_id,
        )
        for data in items
    ]


def _effective_config(plan: KgPipePlan, data_dir: str) -> dict[str, Any]:
    return {
        "fingerprint": plan.fingerprint,
        "connect": plan.connect,
        "parameters": {
            (step.id or step.task): dict(step.parameters)
            for step in plan.steps
        },
        "paths": {
            "data_dir": str(data_dir),
            "source": _data_path(plan.source),
            "seed": _data_path(plan.seed),
            "result": _data_path(plan.result),
        },
        "steps": [
            {
                "id": step.id,
                "task": step.task,
                "inputs": dict(step.inputs),
                "outputs": dict(step.outputs),
                "parameters": dict(step.parameters),
            }
            for step in plan.steps
        ],
    }


def _result_path(report: ExecutionReport) -> Optional[str]:
    for artifact in report.artifacts:
        if artifact.role == "result":
            return artifact.path
    paths = report.effective.get("paths")
    if isinstance(paths, dict) and paths.get("result"):
        return str(paths["result"])
    return None


def _data_path(data: Any) -> Optional[str]:
    if data is None:
        return None
    return str(Path(data.path).resolve())


def _format_name(fmt: Any) -> str:
    return str(getattr(fmt, "value", fmt))


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def _check_id(value: str, label: str) -> str:
    if not value or value in {".", ".."} or "/" in value or "\\" in value or "\x00" in value:
        raise ValueError(f"{label} must be a single path segment.")
    return value


def _atomic_write(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _kgpipe_version() -> str:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover
        return "unknown"
    try:
        return version("KGpipe")
    except PackageNotFoundError:
        return "unknown"


def _git_revision() -> Optional[str]:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    revision = completed.stdout.strip()
    return revision or None
