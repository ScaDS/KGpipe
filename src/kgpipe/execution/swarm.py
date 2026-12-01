"""Swarm execution for independent pipeline jobs.

One job is one Swarm service pinned to one node. That service and every Docker
task it starts share a named volume mounted at the same path, so files between
tasks stay on that node. The execution report copied out of the volume is the
result. Container logs are diagnostics.

This client can stage and collect the volume on its own Swarm node. A job is
not sent to another node until the workspace can be staged there.
"""

from __future__ import annotations

import os
import shlex
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

from kgpipe.execution.base import JobSpec
from kgpipe.execution.report import (
    REPORT_FILENAME,
    ExecutionReport,
    new_attempt_id,
    new_run_id,
)

WORKSPACE_PATH = "/data"
VOLUME_ENV = "KGPIPE_VOLUME"
WORKSPACE_ENV = "KGPIPE_WORKSPACE"
JOB_LABEL = "kgpipe.job"
ATTEMPT_LABEL = "kgpipe.attempt_id"
HELPER_IMAGE = "alpine:3.20"
_BUSY_TASK_STATES = {"new", "pending", "assigned", "accepted", "preparing", "starting", "running"}
_TERMINAL_REPORTS = {"success", "failed", "skipped", "interrupted"}
JobState = Literal["complete", "failed", "shutdown", "rejected", "orphaned", "timeout"]


class SwarmError(RuntimeError):
    """The Swarm client could not run a job."""


class SwarmWorkspaceError(SwarmError):
    """The job workspace cannot be staged onto the selected node."""


_VOLUME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")


def job_volume_name(attempt_id: str) -> str:
    """Docker volume name for one pipeline attempt."""
    token = attempt_id.strip()
    if not token or any(char not in _VOLUME_CHARS for char in token):
        raise ValueError(
            f"attempt_id {attempt_id!r} cannot be used in a Docker volume name."
        )
    return f"kgpipe-{token}"


def pipeline_workspace() -> Optional[tuple[str, Path]]:
    """Named volume and mount path for the job running in this process."""
    volume = os.environ.get(VOLUME_ENV, "").strip()
    if not volume:
        return None
    root = Path(os.environ.get(WORKSPACE_ENV, WORKSPACE_PATH))
    return volume, root


def job_environment(
    volume: str,
    workspace: str,
    extra: Optional[dict[str, str]] = None,
) -> list[str]:
    """Environment for a job service. The volume name and mount path stay fixed."""
    environment = {VOLUME_ENV: volume, WORKSPACE_ENV: workspace}
    if extra:
        environment.update(extra)
        environment[VOLUME_ENV] = volume
        environment[WORKSPACE_ENV] = workspace
    return [f"{key}={value}" for key, value in environment.items()]


def node_is_ready(node: dict) -> bool:
    """True for a Swarm node that can accept a task."""
    state = ((node.get("Status") or {}).get("State") or "").lower()
    availability = ((node.get("Spec") or {}).get("Availability") or "").lower()
    return state == "ready" and (not availability or availability == "active")


def busy_task_counts(tasks: Sequence[dict]) -> dict[str, int]:
    """Count tasks that still occupy a slot, grouped by node id."""
    counts: dict[str, int] = {}
    for task in tasks:
        node_id = task.get("NodeID")
        state = ((task.get("Status") or {}).get("State") or "").lower()
        if node_id and state in _BUSY_TASK_STATES:
            counts[node_id] = counts.get(node_id, 0) + 1
    return counts


def choose_node(
    nodes: Sequence[dict],
    counts: dict[str, int],
    *,
    max_per_node: int,
    prefer: Optional[str] = None,
    only: Optional[str] = None,
) -> Optional[str]:
    """Pick a ready node under ``max_per_node``.

    ``prefer`` is chosen first when it has a free slot. ``only`` restricts the
    choice to that node.
    """
    if max_per_node < 1:
        raise ValueError("max_per_node must be at least 1.")
    eligible: list[tuple[int, int, str]] = []
    for node in nodes:
        node_id = node.get("ID")
        if not node_id or not node_is_ready(node):
            continue
        if only is not None and node_id != only:
            continue
        used = counts.get(node_id, 0)
        if used >= max_per_node:
            continue
        eligible.append((0 if node_id == prefer else 1, used, node_id))
    if not eligible:
        return None
    eligible.sort()
    return eligible[0][2]


@dataclass(frozen=True)
class StagedJob:
    """A job spec whose paths point into the named volume."""

    spec: JobSpec
    root: Path
    outputs: list[tuple[str, str]]


@dataclass(frozen=True)
class SwarmJobResult:
    """How a one-shot service finished. ``logs`` are not the job result."""

    service_id: str
    service_name: str
    attempt_id: str
    volume: str
    node_id: Optional[str]
    state: JobState
    exit_code: Optional[int]
    logs: str = ""


def prepare_swarm_job(spec: JobSpec) -> JobSpec:
    """Assign attempt ids and host paths for one Swarm job."""
    attempt_id = spec.attempt_id or new_attempt_id()
    run_id = spec.run_id or new_run_id()
    data_dir = str(Path(spec.data_dir).resolve())
    run_dir = (
        str(Path(spec.run_dir).resolve())
        if spec.run_dir
        else str(Path(data_dir) / "runs" / attempt_id)
    )
    return spec.model_copy(
        update={
            "attempt_id": attempt_id,
            "run_id": run_id,
            "data_dir": data_dir,
            "run_dir": run_dir,
            "source": _absolute(spec.source),
            "seed": _absolute(spec.seed),
            "result": _absolute(spec.result),
            "ontology": _absolute(spec.ontology),
            "base_dir": _absolute(spec.base_dir),
            "module_paths": [str(Path(path).resolve()) for path in spec.module_paths],
            "executor_backend": "swarm",
        }
    )


def stage_job(spec: JobSpec, root: Path, *, workspace: str = WORKSPACE_PATH) -> StagedJob:
    """Copy inputs into ``root`` and rewrite the spec for the container workspace."""
    if not spec.attempt_id:
        raise ValueError("Job needs an attempt_id before it is staged.")
    workspace_path = workspace.rstrip("/") or "/"
    root.mkdir(parents=True, exist_ok=True)
    for name in ("inputs", "outputs", "modules", "work"):
        (root / name).mkdir()
    outputs: list[tuple[str, str]] = []

    def stage_input(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        source = Path(value)
        if not source.is_file():
            raise FileNotFoundError(f"Job input {source} does not exist.")
        filename = _unique_name(root / "inputs", source.name)
        shutil.copy2(source, root / "inputs" / filename)
        return f"{workspace_path}/inputs/{filename}"

    def stage_output(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        filename = _unique_name(root / "outputs", Path(value).name)
        relative = f"outputs/{filename}"
        outputs.append((relative, value))
        return f"{workspace_path}/{relative}"

    module_paths: list[str] = []
    for raw in spec.module_paths:
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"Task module {path} does not exist.")
        filename = _unique_name(root / "modules", path.name)
        shutil.copy2(path, root / "modules" / filename)
        module_paths.append(f"{workspace_path}/modules/{filename}")

    staged = spec.model_copy(
        update={
            "data_dir": f"{workspace_path}/work",
            "run_dir": f"{workspace_path}/work/runs/{spec.attempt_id}",
            "source": stage_input(spec.source),
            "seed": stage_input(spec.seed),
            "ontology": stage_input(spec.ontology),
            "result": stage_output(spec.result),
            "base_dir": workspace_path,
            "module_paths": module_paths,
            "executor_backend": "swarm",
        }
    )
    (root / "job.json").write_text(staged.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return StagedJob(spec=staged, root=root, outputs=outputs)


def relocate_report(
    report: ExecutionReport,
    *,
    workspace_dir: str,
    host_dir: Path,
) -> ExecutionReport:
    """Point artifact paths that live in the job workspace at ``host_dir``."""
    prefix = workspace_dir.rstrip("/")
    host = host_dir.resolve()
    artifacts = []
    for item in report.artifacts:
        path = item.path
        if path == prefix or path.startswith(prefix + "/"):
            suffix = path[len(prefix) :].lstrip("/")
            moved = (host / suffix).resolve()
            artifacts.append(item.model_copy(update={"path": str(moved), "uri": moved.as_uri()}))
        else:
            artifacts.append(item)
    return report.model_copy(update={"artifacts": artifacts})


class SwarmManager:
    """Create a per-job volume and run one service on one node."""

    def __init__(
        self,
        client: Any = None,
        *,
        max_per_node: int = 1,
        workspace: str = WORKSPACE_PATH,
        poll_interval_s: float = 0.5,
        helper_image: str = HELPER_IMAGE,
    ) -> None:
        if max_per_node < 1:
            raise ValueError("max_per_node must be at least 1.")
        self.client = client
        self.max_per_node = max_per_node
        self.workspace = workspace
        self.poll_interval_s = poll_interval_s
        self.helper_image = helper_image
        self._schedule_lock = threading.Lock()

    def local_node_id(self) -> Optional[str]:
        """Node id of this Docker daemon when it is in an active swarm."""
        info = self._client().info()
        swarm = info.get("Swarm") or {}
        if (swarm.get("LocalNodeState") or "").lower() != "active":
            return None
        node_id = swarm.get("NodeID")
        return str(node_id) if node_id else None

    def choose_node(self, *, only: Optional[str] = None) -> Optional[str]:
        """Pick a node with a free slot, preferring this daemon's node."""
        client = self._client()
        counts = busy_task_counts(
            client.api.tasks(
                filters={
                    "label": [f"{JOB_LABEL}=1"],
                    "desired-state": ["running"],
                }
            )
        )
        return choose_node(
            client.api.nodes(),
            counts,
            max_per_node=self.max_per_node,
            prefer=self.local_node_id(),
            only=only,
        )

    def ensure_volume(self, name: str, *, attempt_id: str) -> None:
        """Create ``name`` on this daemon if it is missing."""
        from docker.errors import NotFound

        client = self._client()
        try:
            client.volumes.get(name)
        except NotFound:
            client.volumes.create(
                name=name,
                labels={JOB_LABEL: "1", ATTEMPT_LABEL: attempt_id},
            )

    def place(self, volume: str, node_id: str, source: Path) -> None:
        """Copy ``source`` into the named volume on ``node_id``."""
        self._require_local(node_id)
        workspace = shlex.quote(self.workspace)
        self._copy(
            volume,
            node_id,
            ["sh", "-c", f"cp -a /src/. {workspace}/"],
            binds={str(source.resolve()): {"bind": "/src", "mode": "ro"}},
        )

    def collect(self, volume: str, node_id: str, dest: Path) -> None:
        """Copy the named volume onto ``dest``."""
        self._require_local(node_id)
        dest.mkdir(parents=True, exist_ok=True)
        workspace = shlex.quote(self.workspace)
        self._copy(
            volume,
            node_id,
            ["sh", "-c", f"cp -a {workspace}/. /out/"],
            binds={str(dest.resolve()): {"bind": "/out", "mode": "rw"}},
            read_only_volume=True,
        )

    def discard(self, volume: str, node_id: str) -> None:
        """Remove a volume that lives on this daemon."""
        from docker.errors import NotFound

        if node_id != self.local_node_id():
            return
        try:
            self._client().volumes.get(volume).remove(force=True)
        except NotFound:
            return

    def run(
        self,
        *,
        image: str,
        command: Sequence[str],
        volume: str,
        node_id: str,
        attempt_id: str,
        env: Optional[dict[str, str]] = None,
        timeout_s: float = 3600,
    ) -> SwarmJobResult:
        """Start a one-shot service pinned to ``node_id`` and wait for it."""
        from docker.errors import APIError
        from docker.types import Mount, RestartPolicy, ServiceMode

        if node_id != self.local_node_id():
            raise SwarmWorkspaceError(
                "Job volume "
                f"{volume} was created on this daemon and cannot be mounted on node {node_id}."
            )
        service_name = f"kgpipe-{attempt_id}"
        labels = {JOB_LABEL: "1", ATTEMPT_LABEL: attempt_id}
        env_list = job_environment(volume, self.workspace, env)
        mount = Mount(target=self.workspace, source=volume, type="volume")
        deadline = time.monotonic() + timeout_s
        client = self._client()
        service = None
        last_error: Optional[BaseException] = None

        while service is None and time.monotonic() < deadline:
            with self._schedule_lock:
                counts = busy_task_counts(
                    client.api.tasks(
                        filters={
                            "label": [f"{JOB_LABEL}=1"],
                            "desired-state": ["running"],
                        }
                    )
                )
                used = counts.get(node_id, 0)
                if used < self.max_per_node:
                    try:
                        service = client.services.create(
                            image,
                            command=list(command),
                            name=service_name,
                            env=env_list,
                            mounts=[mount],
                            mode=ServiceMode("replicated", replicas=1),
                            labels=labels,
                            container_labels=labels,
                            restart_policy=RestartPolicy(condition="none"),
                            constraints=[f"node.id=={node_id}"],
                        )
                    except APIError as exc:
                        last_error = exc
                        service = None
            if service is None:
                time.sleep(self.poll_interval_s)

        if service is None:
            raise SwarmError(
                f"Unable to schedule {service_name} on node {node_id} before timeout."
            ) from last_error

        try:
            remaining = max(1.0, deadline - time.monotonic())
            finished = self._wait(service, timeout_s=remaining)
        finally:
            try:
                service.remove()
            except Exception:
                pass

        return SwarmJobResult(
            service_id=getattr(service, "id", "") or "",
            service_name=service_name,
            attempt_id=attempt_id,
            volume=volume,
            node_id=node_id,
            state=finished["state"],
            exit_code=finished.get("exit_code"),
            logs=finished.get("logs", ""),
        )

    def _copy(
        self,
        volume: str,
        node_id: str,
        command: list[str],
        *,
        binds: dict[str, dict[str, str]],
        read_only_volume: bool = False,
    ) -> None:
        self._require_local(node_id)
        volumes = {
            volume: {"bind": self.workspace, "mode": "ro" if read_only_volume else "rw"},
        }
        volumes.update(binds)
        self._client().containers.run(
            self.helper_image,
            command,
            volumes=volumes,
            remove=True,
        )

    def _require_local(self, node_id: str) -> None:
        local = self.local_node_id()
        if local is None:
            raise SwarmError("Docker Swarm is not active on this daemon.")
        if node_id != local:
            raise SwarmWorkspaceError(
                f"This client can stage a workspace only onto its own node {local}, not {node_id}."
            )

    def _wait(self, service: Any, *, timeout_s: float) -> dict[str, Any]:
        from docker.errors import APIError, NotFound

        deadline = time.monotonic() + timeout_s

        def logs() -> str:
            try:
                raw = service.logs(stdout=True, stderr=True)
            except Exception:
                return ""
            if raw is None:
                return ""
            if isinstance(raw, (bytes, bytearray)):
                return bytes(raw).decode("utf-8", errors="replace")
            chunks: list[bytes] = []
            for chunk in raw:
                if isinstance(chunk, (bytes, bytearray)):
                    chunks.append(bytes(chunk))
                else:
                    chunks.append(str(chunk).encode("utf-8", errors="replace"))
            return b"".join(chunks).decode("utf-8", errors="replace")

        while time.monotonic() < deadline:
            try:
                tasks = service.tasks()
            except (APIError, NotFound):
                return {"state": "orphaned", "exit_code": None, "logs": ""}
            if not tasks:
                time.sleep(self.poll_interval_s)
                continue
            status = (tasks[0].get("Status") or {})
            state = (status.get("State") or "").lower()
            if state in {"complete", "failed", "shutdown", "rejected"}:
                container_status = status.get("ContainerStatus") or {}
                exit_code = container_status.get("ExitCode")
                if not isinstance(exit_code, int):
                    exit_code = None
                return {"state": state, "exit_code": exit_code, "logs": logs()}
            time.sleep(self.poll_interval_s)
        return {"state": "timeout", "exit_code": None, "logs": logs()}

    def _client(self) -> Any:
        if self.client is None:
            import docker

            self.client = docker.from_env()
        return self.client


class SwarmExecutor:
    """Run each pipeline job as one Swarm service on this daemon's node.

    Jobs stay in submission order. Each job gets its own named volume, mounted
    at :data:`WORKSPACE_PATH` for the worker and for Docker tasks started while
    ``KGPIPE_VOLUME`` is set. The report written inside the volume is copied
    back to the job's host ``run_dir``.
    """

    def __init__(
        self,
        *,
        image: str,
        max_per_node: int = 1,
        timeout_s: float = 3600,
        workspace: str = WORKSPACE_PATH,
        command: Optional[Sequence[str]] = None,
        manager: Optional[SwarmManager] = None,
    ) -> None:
        self.image = image
        self.timeout_s = timeout_s
        self.workspace = workspace
        self.command = list(command) if command is not None else ["python", "-m", "kgpipe.execution.worker"]
        self.manager = manager or SwarmManager(max_per_node=max_per_node, workspace=workspace)

    def execute(self, jobs: Sequence[JobSpec]) -> list:
        """Run ``jobs`` and return one :class:`~kgpipe.execution.attempt.PipelineRun` each."""
        from kgpipe.execution.local import _finalize

        job_list = list(jobs)
        if not job_list:
            return []
        if self.manager.local_node_id() is None:
            raise SwarmError("Docker Swarm is not active on this daemon.")
        runs = []
        for spec in job_list:
            prepared = prepare_swarm_job(spec)
            try:
                runs.append(self._execute_one(prepared))
            except Exception as exc:
                runs.append(
                    _finalize(
                        prepared,
                        status="failed",
                        error=f"{type(exc).__name__}: {exc}",
                        error_type=type(exc).__name__,
                    )
                )
        return runs

    def _execute_one(self, spec: JobSpec):
        from kgpipe.execution.local import _finalize, _pipeline_run
        from kgpipe.execution.report import load_report, write_report

        manager = self.manager
        local = manager.local_node_id()
        if local is None:
            raise SwarmError("Docker Swarm is not active on this daemon.")
        node_id = manager.choose_node(only=local)
        if node_id is None:
            raise SwarmError("The local Swarm node has no free job slot.")
        volume = job_volume_name(spec.attempt_id or "")
        stage_dir: Optional[Path] = None
        collected: Optional[Path] = None
        try:
            stage_dir = Path(tempfile.mkdtemp(prefix="kgpipe-stage-"))
            collected = Path(tempfile.mkdtemp(prefix="kgpipe-collect-"))
            staged = stage_job(spec, stage_dir, workspace=self.workspace)
            manager.ensure_volume(volume, attempt_id=spec.attempt_id or "")
            manager.place(volume, node_id, stage_dir)
            result = manager.run(
                image=self.image,
                command=self.command,
                volume=volume,
                node_id=node_id,
                attempt_id=spec.attempt_id or "",
                timeout_s=self.timeout_s,
            )
            manager.collect(volume, node_id, collected)
            report_path = self._restore(collected, spec, staged.outputs)
            if report_path is None:
                return _finalize(
                    spec,
                    status="failed",
                    error=_failure_message(result),
                    error_type="RuntimeError",
                )
            report = load_report(report_path)
            if report.status not in _TERMINAL_REPORTS:
                return _finalize(
                    spec,
                    status="failed",
                    error=_failure_message(result),
                    error_type="RuntimeError",
                )
            relocated = relocate_report(
                report,
                workspace_dir=f"{self.workspace.rstrip('/')}/work",
                host_dir=Path(spec.data_dir),
            )
            written = write_report(relocated, Path(spec.run_dir or report_path.parent))
            return _pipeline_run(written.report, written.report_path)
        finally:
            try:
                manager.discard(volume, node_id)
            except Exception:
                pass
            if stage_dir is not None:
                shutil.rmtree(stage_dir, ignore_errors=True)
            if collected is not None:
                shutil.rmtree(collected, ignore_errors=True)

    def _restore(
        self,
        collected: Path,
        spec: JobSpec,
        outputs: Sequence[tuple[str, str]],
    ) -> Optional[Path]:
        work = collected / "work"
        if work.is_dir():
            _merge_tree(work, Path(spec.data_dir))
        for relative, host in outputs:
            source = collected / relative
            if source.is_file():
                dest = Path(host)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest)
        report_path = Path(spec.run_dir or "") / REPORT_FILENAME
        if report_path.is_file():
            return report_path
        return None


def _merge_tree(source: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, dest, dirs_exist_ok=True)


def _failure_message(result: SwarmJobResult) -> str:
    message = f"Swarm job ended {result.state} with exit code {result.exit_code}."
    excerpt = result.logs.strip()
    if excerpt:
        if len(excerpt) > 400:
            excerpt = excerpt[-400:]
        message = f"{message}\n{excerpt}"
    return message


def _absolute(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    return str(Path(value).resolve())


def _unique_name(directory: Path, name: str) -> str:
    candidate = name or "file"
    stem = Path(candidate).stem
    suffix = Path(candidate).suffix
    index = 2
    while (directory / candidate).exists():
        candidate = f"{stem}-{index}{suffix}"
        index += 1
    return candidate
