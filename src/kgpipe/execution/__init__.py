"""Execution backends and the shared execution report.

Docker helpers stay lazy so importing ``kgpipe.execution.report`` does not
open a client or cycle through ``kgpipe.common``.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "BatchResult",
    "CancelToken",
    "Executor",
    "JobSpec",
    "PipelineRun",
    "ResourceLimits",
    "WorkspaceCollisionError",
    "SwarmExecutor",
    "SwarmManager",
    "docker_client",
    "execute_jobs",
    "run_docker_task",
]


def __getattr__(name: str) -> Any:
    if name == "docker_client":
        from .docker import docker_client

        return docker_client
    if name == "run_docker_task":
        from .docker import run_docker_task

        return run_docker_task
    if name == "ResourceLimits":
        from .report import ResourceLimits

        return ResourceLimits
    if name == "PipelineRun":
        from .attempt import PipelineRun

        return PipelineRun
    if name in {"BatchResult", "CancelToken", "Executor", "JobSpec", "WorkspaceCollisionError"}:
        from . import base as execution_base

        return getattr(execution_base, name)
    if name == "execute_jobs":
        from .local import execute_jobs

        return execute_jobs
    if name in {"SwarmExecutor", "SwarmManager"}:
        from . import swarm as swarm_execution

        return getattr(swarm_execution, name)
    raise AttributeError(f"module 'kgpipe.execution' has no attribute {name!r}")
