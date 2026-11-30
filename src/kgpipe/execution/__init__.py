"""Execution backends and the shared execution report.

Docker helpers stay lazy so importing ``kgpipe.execution.report`` does not
open a client or cycle through ``kgpipe.common``.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "docker_client",
    "run_docker_task",
]


def __getattr__(name: str) -> Any:
    if name == "docker_client":
        from .docker import docker_client

        return docker_client
    if name == "run_docker_task":
        from .docker import run_docker_task

        return run_docker_task
    raise AttributeError(f"module 'kgpipe.execution' has no attribute {name!r}")
