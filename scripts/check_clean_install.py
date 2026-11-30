#!/usr/bin/env python3
"""Check a KGpipe install for the core, CPU, or CUDA dependency set.

Run inside the environment under test:

    uv run --locked --no-dev python scripts/check_clean_install.py core
    uv run --locked --no-dev --extra ml --extra cpu python scripts/check_clean_install.py ml-cpu
    uv run --locked --no-dev --extra ml --extra cuda python scripts/check_clean_install.py ml-cuda
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import sys

ML_PACKAGES = ("torch", "transformers", "sentence_transformers")


def _fail(message: str) -> None:
    raise SystemExit(message)


def _loaded_ml() -> list[str]:
    return [name for name in ML_PACKAGES if name in sys.modules]


def _nvidia_packages() -> list[str]:
    names: list[str] = []
    for dist in importlib.metadata.distributions():
        name = dist.metadata["Name"]
        if name.lower().startswith("nvidia-"):
            names.append(name)
    return sorted(names)


def _import_kgpipe() -> None:
    already = _loaded_ml()
    if already:
        _fail(f"ML packages were imported before KGpipe: {already}")
    importlib.import_module("kgpipe.cli.main")
    loaded = _loaded_ml()
    if loaded:
        _fail(f"importing KGpipe loaded {loaded}")
    importlib.import_module("docker")


def _check_ml(*, cuda: bool) -> None:
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    sentence_transformers = importlib.import_module("sentence_transformers")
    if not transformers.__name__ or not sentence_transformers.__name__:
        _fail("ML packages imported under an unexpected module name")

    version = torch.__version__
    cuda_build = getattr(torch.version, "cuda", None)
    nvidia = _nvidia_packages()
    if cuda:
        if cuda_build is None or "+cu" not in version:
            _fail(f"expected a CUDA torch build, found {version} (cuda={cuda_build})")
        if not nvidia:
            _fail("CUDA extra did not install nvidia-* packages")
        return
    if cuda_build is not None or "+cu" in version:
        _fail(f"expected a CPU torch build, found {version} (cuda={cuda_build})")
    if nvidia:
        _fail(f"CPU extra installed CUDA packages: {nvidia}")


def main(argv: list[str]) -> None:
    if len(argv) != 2 or argv[1] not in {"core", "ml-cpu", "ml-cuda"}:
        _fail("usage: check_clean_install.py {core|ml-cpu|ml-cuda}")
    mode = argv[1]
    _import_kgpipe()
    if mode == "core":
        installed = [name for name in ML_PACKAGES if importlib.util.find_spec(name) is not None]
        if installed:
            _fail(f"core environment includes {installed}")
        return
    _check_ml(cuda=mode == "ml-cuda")


if __name__ == "__main__":
    main(sys.argv)
