"""Search parameter assignments of one catalog entry.

``search`` calls :class:`kgpipe.Search`. Each value in a ``--parameter``
domain is one run of the same catalog. stdout is the history and the best
assignment. The optimization report is ``kind: optimization`` under
``<data-dir>/runs/<attempt-id>/``. Each assignment writes its own attempt
under ``<data-dir>/candidates/<config-hash>/``.

The LLM proposer is not a strategy here. It stays in ``experiments/param-opti``
and needs ``KGPipe_SEARCH_LLM_*``.

Exit codes match ``exec``: 0 when a trial succeeded or this was a dry run,
1 when every trial failed, 2 when the catalog or the domain is invalid.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, Optional

import click

from kgpipe.generation.spec import CatalogValidationError
from kgpipe.search import Search

from .exec import (
    EXIT_EXECUTION,
    EXIT_OK,
    EXIT_VALIDATION,
    _ctx_flag,
    _error_payload,
    _import_user_code,
    _isolate_stdout,
    _note,
)


def _coerce(text: str) -> Any:
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        if any(mark in text for mark in (".", "e", "E")):
            return float(text)
        return int(text)
    except ValueError:
        return text


def _split_setting(text: str) -> tuple[str, list[Any]]:
    if "=" not in text:
        raise CatalogValidationError(
            f"Expected name=value, got {text!r}. "
            "Example: entity_matching_threshold=0.5,0.9,0.99"
        )
    name, raw = text.split("=", 1)
    name = name.strip()
    values = [_coerce(part.strip()) for part in raw.split(",") if part.strip()]
    if not name or not values:
        raise CatalogValidationError(f"Expected name=value, got {text!r}.")
    return name, values


def _parameters(items: tuple[str, ...]) -> dict[str, list[Any]]:
    found: dict[str, list[Any]] = {}
    for item in items:
        name, values = _split_setting(item)
        if name in found:
            raise CatalogValidationError(f"Parameter {name!r} was given twice.")
        found[name] = values
    return found


def _domains(items: tuple[str, ...]) -> dict[str, dict[str, list[Any]]]:
    found: dict[str, dict[str, list[Any]]] = {}
    for item in items:
        name, values = _split_setting(item)
        if "." not in name:
            raise CatalogValidationError(
                f"Expected task.parameter=values, got {item!r}."
            )
        task, param = name.split(".", 1)
        task = task.strip()
        param = param.strip()
        if not task or not param:
            raise CatalogValidationError(f"Expected task.parameter=values, got {item!r}.")
        slot = found.setdefault(task, {})
        if param in slot:
            raise CatalogValidationError(f"Domain {task}.{param} was given twice.")
        slot[param] = values
    return found


def _load_objective(spec: str):
    if ":" not in spec:
        raise CatalogValidationError(f"Expected module:function, got {spec!r}.")
    module_name, func_name = spec.rsplit(":", 1)
    if not module_name or not func_name:
        raise CatalogValidationError(f"Expected module:function, got {spec!r}.")
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise CatalogValidationError(f"Could not import {module_name}: {exc}") from exc
    try:
        function = getattr(module, func_name)
    except AttributeError as exc:
        raise CatalogValidationError(f"{module_name} has no {func_name}.") from exc
    if not callable(function):
        raise CatalogValidationError(f"{spec} is not callable.")
    return function


def _format_text(payload: dict[str, Any]) -> str:
    name = payload.get("name") or ""
    lines = [f"{payload['status']}  {name}".rstrip()]
    if payload.get("strategy"):
        lines.append(f"strategy: {payload['strategy']}")
    if payload.get("fingerprint"):
        lines.append(f"fingerprint: {payload['fingerprint']}")
    if payload.get("attempt_id"):
        lines.append(f"attempt: {payload['attempt_id']}")
    if payload.get("report"):
        lines.append(f"report: {payload['report']}")
    if payload.get("error"):
        lines.append(f"error: {payload['error']}")
    best = payload.get("best")
    if isinstance(best, dict):
        params = " ".join(f"{key}={value}" for key, value in (best.get("parameters") or {}).items())
        lines.append(f"best: {best.get('score')}  {params}".rstrip())
    if payload.get("adaptive"):
        lines.append("assignments: search space (trajectory is chosen while trials run)")
    history = payload.get("history") or []
    lines.append(f"trials: {len(history)}")
    for trial in history:
        params = " ".join(
            f"{key}={value}" for key, value in (trial.get("parameters") or {}).items()
        )
        score = trial.get("score")
        score_text = "" if score is None else f"  {score}"
        cached = "  cached" if trial.get("cached") else ""
        lines.append(
            f"{trial.get('step')}  {trial.get('status')}{score_text}{cached}  {params}".rstrip()
        )
    return "\n".join(lines)


def _emit(payload: dict[str, Any], output_format: str) -> None:
    if output_format == "json":
        click.echo(json.dumps(payload, indent=2, sort_keys=True))
        return
    if output_format == "yaml":
        import yaml

        click.echo(yaml.safe_dump(payload, sort_keys=False).rstrip())
        return
    click.echo(_format_text(payload))


def _search_options(command: click.Command | Any) -> Any:
    command = click.option("--force", is_flag=True, help="Run tasks even when outputs already exist.")(command)
    command = click.option(
        "--dry-run",
        is_flag=True,
        help="List assignments without running tasks. Adaptive strategies list the whole space.",
    )(command)
    command = click.option("--domain", "domain", multiple=True, help="Per-task domain, task.parameter=v1,v2. Repeatable.")(command)
    command = click.option(
        "--parameter",
        "parameter",
        multiple=True,
        help="Pipeline parameter domain, name=v1,v2. The value applies to every task that declares it. Repeatable.",
    )(command)
    command = click.option("--rank", default=None, help="Ranking name recorded on the report. The objective computes the score.")(command)
    command = click.option(
        "--objective",
        default=None,
        help="module:function(candidate, outcome) -> float. Higher is better. The default scores a successful run as 1.",
    )(command)
    command = click.option("--min-iterations-wo-improvement", "min_iterations_wo_improvement", type=int, default=2, show_default=True, help="HNR-2 iterations below min-quality-delta before the next task.")(command)
    command = click.option("--min-quality-delta", "min_quality_delta", type=float, default=0.05, show_default=True, help="HNR-2 treats a smaller gain as no improvement.")(command)
    command = click.option("--beta", type=float, default=0.5, show_default=True, help="Bayesian acquisition weight on uncertainty.")(command)
    command = click.option("--pool-size", "pool_size", type=int, default=32, show_default=True, help="Bayesian candidate pool size.")(command)
    command = click.option("--rho", type=float, default=0.2, show_default=True, help="QGNS exploration probability. HNR and HNR-2 keep this at 0.")(command)
    command = click.option("--k", type=int, default=3, show_default=True, help="QGNS top-k anchors.")(command)
    command = click.option("--y", type=int, default=1, show_default=True, help="Parameter samples per task combination during implementation-aware initialization.")(command)
    command = click.option(
        "--init-strategy",
        "init_strategy",
        type=click.Choice(["random", "implementation_aware"]),
        default="implementation_aware",
        show_default=True,
        help="How qgns, hnr, hnr_2, and bayesian pick their initial assignments.",
    )(command)
    command = click.option(
        "--init-budget",
        "init_budget",
        type=int,
        default=None,
        help="Initial assignments. Default is 1 for hnr and hnr_2, 3 for bayesian, and 0 otherwise.",
    )(command)
    command = click.option("--rng-seed", "rng_seed", type=int, default=0, show_default=True, help="Random seed. Exhaustive enumeration ignores it.")(command)
    command = click.option("--budget", type=int, default=None, help="Assignments to run. The default is every assignment in the domain.")(command)
    command = click.option(
        "--strategy",
        type=click.Choice(["exhaustive", "random", "implementation_aware", "qgns", "hnr", "hnr_2", "bayesian"]),
        default="exhaustive",
        show_default=True,
        help="exhaustive walks the domain. qgns is restricted neighborhood search. The LLM proposer is not included.",
    )(command)
    command = click.option(
        "--format",
        "output_format",
        type=click.Choice(["text", "json", "yaml"]),
        default="text",
        show_default=True,
        help="Result format on stdout. json and yaml are the document only.",
    )(command)
    command = click.option("--discover", is_flag=True, help="Import installed KGpipe task packages before loading the catalog.")(command)
    command = click.option(
        "--module-path",
        "module_paths",
        multiple=True,
        type=click.Path(exists=True, path_type=Path),
        help="Import tasks from this file or directory. Repeatable.",
    )(command)
    command = click.option("--package", "packages", multiple=True, help="Import this module so its tasks register. Repeatable.")(command)
    command = click.option("--ontology", type=click.Path(path_type=Path), default=None, help="Ontology file. Overrides the catalog ontology.")(command)
    command = click.option(
        "--output",
        "--data-dir",
        "data_dir",
        type=click.Path(path_type=Path),
        default=None,
        help="Directory for candidate workspaces and the search report.",
    )(command)
    command = click.option("--result", "result_file", type=click.Path(path_type=Path), default=None, help="Result file name. Each assignment writes it under its own workspace.")(command)
    command = click.option("--seed", "--target", "seed", type=click.Path(path_type=Path), default=None, help="Seed knowledge graph. --target is the same file.")(command)
    command = click.option("--input", "--source", "source", type=click.Path(path_type=Path), default=None, help="Source file. Overrides the catalog source.")(command)
    command = click.argument("name", required=False)(command)
    command = click.argument("pipeline_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))(command)
    return command


@click.command("search")
@_search_options
@click.pass_context
def search_cmd(
    ctx: click.Context,
    pipeline_file: Path,
    name: Optional[str],
    source: Optional[Path],
    seed: Optional[Path],
    result_file: Optional[Path],
    data_dir: Optional[Path],
    ontology: Optional[Path],
    packages: tuple[str, ...],
    module_paths: tuple[Path, ...],
    discover: bool,
    output_format: str,
    strategy: str,
    budget: Optional[int],
    rng_seed: int,
    init_budget: Optional[int],
    init_strategy: str,
    y: int,
    k: int,
    rho: float,
    pool_size: int,
    beta: float,
    min_quality_delta: float,
    min_iterations_wo_improvement: int,
    objective: Optional[str],
    rank: Optional[str],
    parameter: tuple[str, ...],
    domain: tuple[str, ...],
    dry_run: bool,
    force: bool,
) -> None:
    """Run a parameter domain for one catalog entry.

    ``--parameter entity_matching_threshold=0.5,0.9,0.99`` runs that catalog
    once per value and records the history and the best assignment. Repeat
    ``--parameter`` for another pipeline-level parameter. ``--domain
    task.parameter=v1,v2`` varies one task on its own.

    PIPELINE_FILE is a kgpipe.pipeline/v1 catalog. NAME is required when the
    file defines more than one pipeline. ``--rng-seed`` is the search seed.
    ``--seed`` is the knowledge graph. Relative paths resolve against the
    catalog file.

    Exit status is 0 when a trial succeeded or this is a dry run, 1 when
    every trial failed, and 2 when the catalog or the domain is invalid.
    """
    shown = name or pipeline_file.stem
    try:
        with _isolate_stdout(_ctx_flag(ctx, "quiet")):
            _import_user_code(packages, module_paths, discover)
            from kgpipe import Pipeline

            pipeline = Pipeline.from_yaml(
                pipeline_file,
                name,
                source=source,
                seed=seed,
                result=result_file,
                data_dir=data_dir,
                ontology=ontology,
            )
            search = Search(
                pipeline,
                parameters=_parameters(parameter),
                domains=_domains(domain),
                strategy=strategy,  # type: ignore[arg-type]
                budget=budget,
                seed=rng_seed,
                init_budget=init_budget,
                init_strategy=init_strategy,  # type: ignore[arg-type]
                objective=None if objective is None else _load_objective(objective),
                rank=rank,
                y=y,
                k=k,
                rho=rho,
                pool_size=pool_size,
                beta=beta,
                min_quality_delta=min_quality_delta,
                min_iterations_wo_improvement=min_iterations_wo_improvement,
            )
            if dry_run:
                result = search.plan()
            else:
                def _progress(trial) -> None:
                    if _ctx_flag(ctx, "quiet"):
                        return
                    score = "" if trial.score is None else f"  {trial.score}"
                    click.echo(f"trial {trial.step}  {trial.config_hash[:12]}{score}", err=True)

                result = search.run(force=force, on_trial=_progress)
            payload = {"command": "search", **result.as_dict()}
            code = EXIT_OK if result.status in {"success", "planned"} else EXIT_EXECUTION
    except CatalogValidationError as exc:
        payload = _error_payload("search", name, "invalid", str(exc))
        code = EXIT_VALIDATION
    except Exception as exc:
        if _ctx_flag(ctx, "verbose"):
            import traceback

            traceback.print_exc()
        payload = _error_payload("search", name, "failed", f"{type(exc).__name__}: {exc}")
        code = EXIT_EXECUTION

    label = payload.get("name") or shown
    _note(ctx, f"search: {label} {payload.get('error') or payload['status']}", error=code != EXIT_OK)
    if output_format == "text" and code != EXIT_OK:
        ctx.exit(code)
    _emit(payload, output_format)
    if code != EXIT_OK:
        ctx.exit(code)
