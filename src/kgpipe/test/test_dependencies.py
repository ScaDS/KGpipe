"""The dependencies declared in pyproject.toml match what the code imports."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"

# Import names that differ from the distribution name.
DISTRIBUTIONS = {
    "dotenv": "python-dotenv",
    "jsonpath_ng": "jsonpath-ng",
    "pydantic_core": "pydantic",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
}

# Modules that need an extra. Nothing in the default install path imports them.
OPTIONAL_MODULES = {
    "kgpipe/evaluation/plot.py": "analysis",
    "kgpipe/generation/plot.py": "analysis",
    "kgpipe/util/embeddings/chache_redis.py": "redis",
    "kgpipe_parameters/visualization/": "analysis",
    "kgpipe_view/": "view",
}


def _name(requirement: str) -> str:
    return re.split(r"[\s\[<>=!~;@]", requirement, maxsplit=1)[0].lower().replace("_", "-")


def _declared() -> tuple[set[str], dict[str, set[str]]]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    extras = {
        extra: {_name(item) for item in items}
        for extra, items in project["optional-dependencies"].items()
    }
    return {_name(item) for item in project["dependencies"]}, extras


def _is_guard(node: ast.If) -> bool:
    test = ast.dump(node.test)
    return "TYPE_CHECKING" in test or "__main__" in test


def _imports(node: ast.AST, at_import_time: bool = True):
    """(top-level module name, runs on import) for every import below ``node``."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.If) and _is_guard(child):
            continue
        if isinstance(child, ast.Import):
            for alias in child.names:
                yield alias.name.split(".")[0], at_import_time
        elif isinstance(child, ast.ImportFrom) and child.level == 0 and child.module:
            yield child.module.split(".")[0], at_import_time
        deferred = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Try))
        yield from _imports(child, at_import_time and not deferred)


def _third_party_imports():
    local = {path.name for path in SRC.iterdir()} | {path.stem for path in SRC.rglob("*.py")}
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        if {"test", "tests"} & set(path.parts) or path.name.startswith("test_"):
            continue
        for module, at_import_time in _imports(ast.parse(path.read_text(encoding="utf-8"))):
            if module not in sys.stdlib_module_names and module not in local:
                yield relative, module, at_import_time


def test_every_import_is_declared():
    base, extras = _declared()
    everything = base.union(*extras.values())

    undeclared = sorted(
        {
            f"{path}: {module}"
            for path, module, _ in _third_party_imports()
            if DISTRIBUTIONS.get(module, module.lower().replace("_", "-")) not in everything
        }
    )

    assert not undeclared


def test_imports_that_run_on_load_are_base_dependencies_or_marked_optional():
    base, extras = _declared()

    wrong = []
    for path, module, at_import_time in _third_party_imports():
        if not at_import_time:
            continue
        distribution = DISTRIBUTIONS.get(module, module.lower().replace("_", "-"))
        extra = next((name for prefix, name in OPTIONAL_MODULES.items() if path.startswith(prefix)), None)
        allowed = base | (extras[extra] if extra else set())
        if distribution not in allowed:
            wrong.append(f"{path}: {module}")

    assert not wrong


# Imported in a fresh interpreter in which the optional packages do not exist.
WITHOUT_EXTRAS = """
import sys

BLOCKED = {
    "SPARQLWrapper", "matplotlib", "networkx", "pulp", "redis", "seaborn", "sklearn",
    "streamlit", "sentence_transformers", "torch", "transformers",
}


class Missing:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


sys.meta_path.insert(0, Missing())

import kgpipe.cli.main
import kgpipe_eval
import kgpipe_parameters
from kgpipe.common import Registry
from kgpipe.common.discovery import discover_entry_points, optional_packages

discover_entry_points()
status = {item["name"]: item["error"] for item in optional_packages()}
assert status["kgpipe_tasks"] is None, status
assert status["kgpipe_llm"] is None, status
for name in ("paris_entity_matching", "fusion_first_value", "llm_task_rdf_ontology_matching_v1"):
    Registry.get_task(name)

from kgpipe_parameters import ParameterClusterer, ParameterMiner
assert "matplotlib" not in sys.modules
"""


def test_default_discovery_needs_no_extra():
    process = subprocess.run(
        [sys.executable, "-c", WITHOUT_EXTRAS],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert process.returncode == 0, process.stderr
