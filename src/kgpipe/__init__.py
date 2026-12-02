"""Public package surface.

``Pipeline`` and the types around it load on first use.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CatalogValidationError",
    "EXECUTION_REPORT_SCHEMA",
    "ExecutionReport",
    "KgPipePlan",
    "Pipeline",
    "PipelineConf",
    "PipelineRun",
    "PipelineTaskConf",
    "Search",
    "build_execution_report",
    "discover_artifacts",
    "discover_reports",
    "load_report",
]

_REPORT_EXPORTS = {
    "EXECUTION_REPORT_SCHEMA",
    "ExecutionReport",
    "build_execution_report",
    "discover_artifacts",
    "discover_reports",
    "load_report",
}


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module 'kgpipe' has no attribute {name!r}")
    if name == "Search":
        from kgpipe.search import Search

        return Search
    if name in _REPORT_EXPORTS:
        from kgpipe.execution import report as execution_report

        return getattr(execution_report, name)
    from kgpipe import api

    return getattr(api, name)
