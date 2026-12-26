"""Imports under src/ match the dependencies declared in pyproject.toml."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
PROJECT = tomllib.loads((SRC.parent / "pyproject.toml").read_text(encoding="utf-8"))["project"]

# Distributions whose import name is not the lowercased name with underscores.
IMPORT_NAMES = {
    "pyyaml": "yaml",
    "python_dotenv": "dotenv",
    "scikit_learn": "sklearn",
    "sparqlwrapper": "SPARQLWrapper",
}

# Modules that may import an extra at top level. Everything else must import
# with the base dependencies only.
OPTIONAL_MODULES = {
    "kgpipe/evaluation/plot.py": "analysis",
    "kgpipe/generation/plot.py": "analysis",
    "kgpipe_parameters/visualization/": "analysis",
    "kgpipe_view/": "view",
    "kgpipe/evaluation/aspects/func/validator_shacl.py": "shacl",
    # Placeholder for unimplemented metrics; only skipped pytest stubs.
    "kgpipe/evaluation/aspects/stability.py": "dev",
}


def _imports_of(requirements: list[str]) -> set[str]:
    names = set()
    for requirement in requirements:
        distribution = re.split(r"[\s;<>=!~\[@]", requirement, maxsplit=1)[0]
        key = distribution.lower().replace("-", "_")
        if key != "kgpipe":  # an extra that includes another extra
            names.add(IMPORT_NAMES.get(key, key))
    return names


BASE = _imports_of(PROJECT["dependencies"]) | {"pydantic_core"}  # ships with pydantic
EXTRAS = {name: _imports_of(items) for name, items in PROJECT["optional-dependencies"].items()}


def _modules(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name.split(".")[0] for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
        return [node.module.split(".")[0]]
    return []


def _third_party(names: list[str], path: Path) -> list[str]:
    return [
        name
        for name in names
        if name not in sys.stdlib_module_names
        and not name.startswith("kgpipe")
        and not (path.parent / f"{name}.py").exists()
    ]


def _sources():
    for path in SRC.rglob("*.py"):
        relative = path.relative_to(SRC)
        if {"test", "tests"} & set(relative.parts) or path.name.startswith("test_"):
            continue
        yield path, relative.as_posix(), ast.parse(path.read_text(encoding="utf-8"))


def test_top_level_imports_are_declared():
    undeclared = []
    for path, relative, tree in _sources():
        extra = next((e for prefix, e in OPTIONAL_MODULES.items() if relative.startswith(prefix)), None)
        allowed = BASE | EXTRAS.get(extra, set())
        for node in tree.body:
            undeclared += [
                f"{relative}: {name}" for name in _third_party(_modules(node), path) if name not in allowed
            ]

    assert undeclared == []


def test_every_import_is_declared_somewhere():
    declared = BASE.union(*EXTRAS.values())
    undeclared = sorted(
        {
            f"{relative}: {name}"
            for path, relative, tree in _sources()
            for node in ast.walk(tree)
            for name in _third_party(_modules(node), path)
            if name not in declared
        }
    )

    assert undeclared == []


def test_cli_and_task_discovery_need_no_extras():
    blocked = sorted(set().union(*EXTRAS.values()) - BASE) + ["fastapi", "uvicorn"]
    code = f"""
import sys
for name in {blocked!r}:
    sys.modules[name] = None
from click.testing import CliRunner
from kgpipe.cli.main import cli
from kgpipe.common.discovery import discover_entry_points, optional_packages

assert CliRunner().invoke(cli, ["--help"]).exit_code == 0
discover_entry_points()
failed = {{p["name"]: p["error"] for p in optional_packages()
          if not p["available"] and p["name"] != "kgpipe_examples"}}
assert not failed, failed
"""
    process = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )

    assert process.returncode == 0, process.stderr
