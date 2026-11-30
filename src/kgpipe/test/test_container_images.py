"""The container inventory in docs/containers.md matches image literals in src/."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
DOC_PATH = REPO_ROOT / "docs" / "containers.md"
INVENTORY_START = "<!-- container-inventory:start -->"
INVENTORY_END = "<!-- container-inventory:end -->"
IMAGE_CALLS = {"docker_client", "run_docker_container_task"}


def _callee(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _skip(path: Path) -> bool:
    return "test" in path.parts or "tests" in path.parts


class _ImageVisitor(ast.NodeVisitor):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.classes: list[str] = []
        self.functions: list[tuple[str, set[str]]] = []
        self.calls: list[tuple[str, str, str]] = []
        self.unresolved: list[str] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.classes.append(node.name)
        self.generic_visit(node)
        self.classes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        params = {arg.arg for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
        self.functions.append((node.name, params))
        self.generic_visit(node)
        self.functions.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call) -> None:
        if _callee(node.func) in IMAGE_CALLS:
            self._record(node)
        self.generic_visit(node)

    def _record(self, node: ast.Call) -> None:
        image_arg = next((kw.value for kw in node.keywords if kw.arg == "image"), None)
        location = f"{self.path.relative_to(SRC_ROOT)}:{node.lineno}"
        if isinstance(image_arg, ast.Constant) and isinstance(image_arg.value, str):
            qualname = ".".join([*self.classes, self.functions[-1][0]] if self.functions else self.classes)
            rel = self.path.relative_to(SRC_ROOT).as_posix()
            self.calls.append((image_arg.value, qualname or "<module>", rel))
            return
        if (
            isinstance(image_arg, ast.Name)
            and self.functions
            and image_arg.id in self.functions[-1][1]
        ):
            return
        self.unresolved.append(location)


def image_calls() -> tuple[list[tuple[str, str, str]], list[str]]:
    calls: list[tuple[str, str, str]] = []
    unresolved: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        if _skip(path):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        visitor = _ImageVisitor(path)
        visitor.visit(tree)
        calls.extend(visitor.calls)
        unresolved.extend(visitor.unresolved)
    return calls, unresolved


def inventory_rows(text: str) -> list[tuple[str, str]]:
    start = text.find(INVENTORY_START)
    end = text.find(INVENTORY_END)
    assert start != -1 and end != -1 and start < end, "container inventory markers missing"
    rows: list[tuple[str, str]] = []
    for line in text[start:end].splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        image = cells[0].strip("`").strip()
        if not image or image == "Image" or set(image) <= set("-:"):
            continue
        rows.append((image, " ".join(cells[1:])))
    return rows


def test_container_inventory_matches_source() -> None:
    calls, unresolved = image_calls()
    assert unresolved == [], "docker image arguments must be string literals:\n" + "\n".join(unresolved)

    rows = inventory_rows(DOC_PATH.read_text(encoding="utf-8"))
    documented = [image for image, _rest in rows]
    assert documented == sorted(set(documented)), "inventory images must be unique and sorted"
    by_image: dict[str, list[tuple[str, str]]] = {}
    for image, qualname, rel in calls:
        by_image.setdefault(image, []).append((qualname, rel))

    assert documented == sorted(by_image), (
        "inventory images drifted from src/.\n"
        f"documented={documented}\n"
        f"source={sorted(by_image)}"
    )

    missing: list[str] = []
    for image, rest in rows:
        for qualname, rel in by_image[image]:
            if qualname not in rest or rel not in rest:
                missing.append(f"{image}: {qualname} in {rel}")
    assert missing == [], "inventory call sites drifted:\n" + "\n".join(missing)
