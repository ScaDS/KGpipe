"""Smoke-test docker_client against a public image.

These tests need a reachable Docker daemon. They skip otherwise. They do not
pull the tool images documented in docs/containers.md.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import kgpipe.common  # noqa: F401  -- initialize kgpipe.common before execution.docker

IMAGE = "alpine:3.20"


def _daemon_or_skip():
    docker = pytest.importorskip("docker")
    from docker.errors import DockerException

    try:
        client = docker.from_env()
        client.ping()
    except DockerException as exc:
        pytest.skip(f"Docker daemon unavailable: {exc}")
    return client


@pytest.mark.docker
def test_docker_client_runs_public_image() -> None:
    _daemon_or_skip()
    from kgpipe.execution import docker_client

    output = docker_client(image=IMAGE, command=["echo", "ok"])()
    assert output.strip() == "ok"


@pytest.mark.docker
def test_docker_client_reads_bound_volume(tmp_path: Path) -> None:
    _daemon_or_skip()
    from kgpipe.execution import docker_client

    source = tmp_path / "hello.txt"
    source.write_text("hello\n", encoding="utf-8")
    output = docker_client(
        image=IMAGE,
        command=["cat", "/mnt/hello.txt"],
        volumes={str(tmp_path): {"bind": "/mnt", "mode": "ro"}},
    )()
    assert output.strip() == "hello"
