"""Test setup. See docs/testing.md.

Core tests (under ``CORE_DIRS``, without an integration marker) run without
network access, a Docker daemon, credentials or developer settings, so they
behave the same on a laptop and in CI. Research runners elsewhere under
``experiments/`` read ``.env`` files and real endpoints and are left alone.
"""

from __future__ import annotations

import functools
import importlib.util
import os
import socket
from pathlib import Path

import pytest

INTEGRATION_MARKERS = ("docker", "ml", "services", "llm")

ROOT = Path(__file__).resolve().parent
CORE_DIRS = (ROOT / "src", ROOT / "experiments" / "examples")

# Settings that change behaviour and may be exported on a developer machine.
DEVELOPER_VARIABLES = (
    "DBPEDIA_ANNOTATE_URL",
    "DEFAULT_LLM_MODEL_NAME",
    "DOCKER_HOST_BIND_MAP",
    "EMBEDDER",
    "EMBED_CACHE",
    "KGPIPE_VOLUME",
    "KGPIPE_WORKSPACE",
    "LLM_ENDPOINT_URL",
    "LLM_MODEL_NAME",
    "OLLAMA_TOKEN",
    "ONTOLOGY_PATH",
    "OPENAI_API_KEY",
    "OPENAI_TOKEN",
    "OPENWEBUI_API_KEY",
)


def _is_core(path: Path) -> bool:
    return any(path.is_relative_to(directory) for directory in CORE_DIRS)


def pytest_configure(config: pytest.Config) -> None:
    targets = [(config.invocation_params.dir / arg.split("::")[0]).resolve() for arg in config.args]
    if targets and all(map(_is_core, targets)):
        # kgcore reads these when KGpipe is first imported, so set them before collection.
        # Tests never write to a configured system-graph server, and `.env` files
        # (which override the environment) are not loaded.
        os.environ["KGPIPE_SYS_KG_URL"] = "memory://"
        os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")


def _is_loopback(host: str) -> bool:
    return host in ("localhost", "::1") or host.startswith("127.")


def _guard_network(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("connect", "connect_ex"):
        real = getattr(socket.socket, name)

        def guarded(sock, address, _real=real):
            if sock.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(str(address[0])):
                raise RuntimeError(
                    f"core tests must not use the network (tried {address}); "
                    "mark the test 'services' if it has to"
                )
            return _real(sock, address)

        monkeypatch.setattr(socket.socket, name, guarded)


@pytest.fixture(autouse=True)
def _core_test_isolation(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if not _is_core(request.node.path):
        return
    if any(request.node.get_closest_marker(marker) for marker in INTEGRATION_MARKERS):
        return
    for name in DEVELOPER_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    # A core test that reaches for Docker fails here, not only on machines without it.
    monkeypatch.setenv("DOCKER_HOST", "unix:///nonexistent/kgpipe-tests.sock")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _guard_network(monkeypatch)


@functools.lru_cache(maxsize=None)
def _docker_problem() -> str | None:
    try:
        import docker

        docker.from_env(timeout=5).ping()
    except Exception as error:
        return f"Docker daemon unavailable: {error}"
    return None


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip selected integration tests whose requirement is missing."""
    if item.get_closest_marker("docker") and (problem := _docker_problem()):
        pytest.skip(problem)
    if item.get_closest_marker("ml") and importlib.util.find_spec("sentence_transformers") is None:
        pytest.skip("ML stack not installed (--extra ml --extra cpu)")
    if item.get_closest_marker("llm") and not any(
        os.environ.get(name)
        for name in ("LLM_ENDPOINT_URL", "OPENAI_TOKEN", "OPENAI_API_KEY", "OLLAMA_TOKEN")
    ):
        pytest.skip("no LLM endpoint or token configured")
