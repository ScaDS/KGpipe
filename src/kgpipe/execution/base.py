"""Shared contract for independent pipeline jobs.

A job is a serializable catalog plus the files and workspace it uses. A
spawned process can rebuild it with :meth:`kgpipe.Pipeline.from_conf`. Live
task callables stay on the in-process path used by :meth:`kgpipe.Pipeline.run`.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field

from kgpipe.execution.attempt import PipelineRun
from kgpipe.execution.report import ExecutionReport, ResourceLimits
from kgpipe.generation.spec import PipelineConf

ExecutorBackend = Literal["local", "local-process", "swarm"]


class WorkspaceCollisionError(ValueError):
    """Two parallel jobs were given the same data directory."""


class CancelToken:
    """Cooperative cancel flag for a batch.

    Set it from another thread while :func:`kgpipe.execution.execute_jobs` is
    running. Finished jobs stay as they are. Jobs that have not finished are
    recorded as ``interrupted``.
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        """Ask the batch to stop starting jobs and to kill jobs still running."""
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()


class JobSpec(BaseModel):
    """One independent pipeline run.

    ``conf`` is a ``kgpipe.pipeline/v1`` pipeline. ``modules`` and
    ``module_paths`` are imported before the tasks are resolved, in this
    process or in the spawned worker. ``data_dir`` is the workspace for
    intermediate files and for ``runs/<attempt-id>/``.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    conf: PipelineConf
    data_dir: str
    source: Optional[str] = None
    seed: Optional[str] = None
    result: Optional[str] = None
    ontology: Optional[str] = None
    base_dir: Optional[str] = None
    run_dir: Optional[str] = None
    run_id: Optional[str] = None
    attempt_id: Optional[str] = None
    parent_run_id: Optional[str] = None
    stable_files: bool = True
    stable_files_override: bool = False
    modules: list[str] = Field(default_factory=list)
    module_paths: list[str] = Field(default_factory=list)
    limits: ResourceLimits = Field(default_factory=ResourceLimits)
    executor_backend: ExecutorBackend = "local"


class Executor(Protocol):
    """Runs a batch of independent jobs and returns them in submission order."""

    def execute(self, jobs: Sequence[JobSpec]) -> list[PipelineRun]:
        """Execute ``jobs`` without reordering the results."""


@dataclass
class BatchResult:
    """Independent runs, plus the orchestration report when the batch has several."""

    runs: list[PipelineRun]
    report: Optional[ExecutionReport] = None
    report_path: Optional[Path] = None
