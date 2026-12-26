"""The system graph backend chosen from ``SYS_KG_URL`` at import time."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


def _import_system_graph(url: str) -> tuple[str, str]:
    """Backend class name and stderr of a fresh interpreter using ``url``."""
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "from kgpipe.common.graph import systemgraph; print(type(systemgraph.backend).__name__)",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "KGPIPE_SYS_KG_URL": url},
    )
    assert process.returncode == 0, process.stderr
    return process.stdout.split()[-1], process.stderr


def test_memory_is_used_without_a_message():
    backend, stderr = _import_system_graph("memory://")

    assert backend == "RDFLibBackend"
    assert "system graph" not in stderr.lower()


@pytest.mark.parametrize("url", ["sqlite:///graph.db", "graph.db"])
def test_an_unsupported_url_warns_and_uses_memory(url: str):
    backend, stderr = _import_system_graph(url)

    assert backend == "RDFLibBackend"
    assert "Unsupported system graph scheme" in stderr
    assert "sparql://" in stderr


@pytest.fixture
def sparql_endpoint():
    """A local endpoint that answers every query with no results."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"head": {"vars": ["s", "p", "o"]}, "results": {"bindings": []}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/sparql-results+json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"sparql://127.0.0.1:{server.server_port}/sparql"
    server.shutdown()
    server.server_close()


def test_sparql_selects_the_endpoint_backend(sparql_endpoint: str):
    backend, stderr = _import_system_graph(sparql_endpoint)

    assert backend == "RDFSparqlBackend"
    assert "system graph" not in stderr.lower()
