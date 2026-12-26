"""Choosing the system graph backend from ``SYS_KG_URL``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from kgcore.backend.rdf.rdf_rdflib import RDFLibBackend
from kgcore.backend.rdf.rdf_sparql import RDFSparqlBackend

from kgpipe.common.graph.systemgraph import _system_graph_backend


def test_memory_url_is_silent(capsys):
    assert isinstance(_system_graph_backend("memory://"), RDFLibBackend)
    assert capsys.readouterr() == ("", "")


def test_sparql_url_uses_the_endpoint(capsys):
    backend = _system_graph_backend("sparql://localhost:1/sparql")

    assert isinstance(backend, RDFSparqlBackend)
    assert backend.endpoint == "http://localhost:1/sparql"
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    ("url", "named"),
    [
        ("sqlite://graph.db", "scheme 'sqlite'"),
        ("http://user:secret@host/sparql", "scheme 'http'"),
        ("graph.db", "value without a scheme"),
        ("memory", "value without a scheme"),
    ],
)
def test_other_urls_are_named_and_fall_back_to_memory(capsys, url, named):
    assert isinstance(_system_graph_backend(url), RDFLibBackend)

    err = capsys.readouterr().err
    assert named in err
    assert "memory:// or sparql://" in err
    assert "secret" not in err


def test_importing_with_the_memory_graph_prints_nothing(tmp_path: Path):
    env = {**os.environ, "KGPIPE_SYS_KG_URL": "memory://", "PYTHON_DOTENV_DISABLED": "1"}

    process = subprocess.run(
        [sys.executable, "-c", "import kgpipe.common.graph.systemgraph"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert process.returncode == 0, process.stderr
    assert "system graph" not in process.stderr
