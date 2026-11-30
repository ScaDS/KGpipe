"""YAML pipeline loaders and the shared compile step."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from pydantic import BaseModel

from kgpipe.common import Data, KgPipe, Registry
from kgpipe.common.model.task import KgTask
from kgpipe.common.models import DataFormat
from kgpipe.generation.spec import (
    CatalogValidationError,
    PipelineConf,
    PipelineConfs,
    PipelineDefaults,
    PipelineTaskConf,
    bind_config_catalog,
    load_pipeline_catalog,
    normalize_steps,
    pipeline_conf_from_candidate,
    pipeline_conf_from_kgpipe,
    pipeline_task_name,
    pipeline_task_names,
)

__all__ = [
    "CatalogValidationError",
    "PipelineCatalog",
    "PipelineConf",
    "PipelineConfs",
    "PipelineDefinition",
    "bind_config_catalog",
    "build_candidate",
    "build_data",
    "build_from_conf",
    "build_from_yaml",
    "compile_pipeline",
    "execution_tasks",
    "get_test_data",
    "load_pipeline_catalog",
    "normalize_steps",
    "pipeline_conf_from_candidate",
    "pipeline_task_name",
    "pipeline_task_names",
    "resolve_pipeline_locations",
    "select_pipeline_conf",
    "ssp_pipeline",
    "validate_pipeline",
]

FileRef = Union[str, Path, Data]

class PipelineDefinition(BaseModel):
    name: str
    description: str
    pipeline: str
    source: str
    target: str
    source_format: str
    target_format: str
    source_schema: str
    target_schema: str

class PipelineCatalog(BaseModel):
    name: str
    description: str
    pipelines: list[PipelineDefinition]


catalog = PipelineCatalog(
    name="rdf_pipelines",
    description="RDF pipelines",
    pipelines=[]
)

def get_test_data(file_name: str) -> Path:
    return Path(__file__).parent / "test_data" / file_name


def ssp_pipeline(name: str, tasks: list, target_data: Data, data_dir: str) -> KgPipe:
    pipe = KgPipe(tasks, target_data, data_dir, name=name)
    return pipe


def build_from_conf(name: str, conf: PipelineConf, target_data: Data, data_dir: str, tasks=None) -> KgPipe:
    """Build a pipeline from a catalog entry.

    ``tasks`` is the ordered list of live task objects. Search candidates pass
    the tasks they already hold. Without them, each step name is resolved
    through the registry.
    """
    resolved, steps = resolve_pipeline_tasks(name, conf, tasks=tasks)
    try:
        config_catalog = bind_config_catalog(conf, resolved, steps)
    except (CatalogValidationError, ValueError, TypeError) as exc:
        raise CatalogValidationError(f"Pipeline '{name}': {exc}") from exc
    pipe = ssp_pipeline(name, resolved, target_data, data_dir)
    pipe.connect = conf.connect
    pipe.step_specs = steps
    pipe.config_catalog = config_catalog
    pipe.input_decls = dict(conf.inputs)
    pipe.output_decls = dict(conf.output)
    return pipe


def resolve_pipeline_tasks(
    name: str,
    conf: PipelineConf,
    tasks: Optional[Sequence[Any]] = None,
) -> tuple[list, list[PipelineTaskConf]]:
    """Resolve registry tasks and reject unknown names or backend mismatches."""
    try:
        steps = normalize_steps(conf)
    except ValueError as exc:
        raise CatalogValidationError(f"Pipeline '{name}': {exc}") from exc
    if not steps:
        raise CatalogValidationError(
            f"Pipeline '{name}' has no tasks. Add at least one task name or step."
        )
    if tasks is None:
        resolved = []
        for step in steps:
            try:
                resolved.append(Registry.get_task(step.task_name))
            except KeyError as exc:
                raise CatalogValidationError(
                    f"Unknown task '{step.task_name}' in pipeline '{name}'. "
                    "Import the task package or run `kgpipe discover` first."
                ) from exc
    else:
        resolved = list(tasks)
        if len(resolved) != len(steps):
            raise CatalogValidationError(
                f"Pipeline '{name}' has {len(steps)} steps and {len(resolved)} tasks."
            )
        for task, step in zip(resolved, steps):
            if task.name != step.task_name:
                raise CatalogValidationError(
                    f"Task '{task.name}' does not match spec step '{step.task_name}'."
                )
    _validate_backends(name, conf, resolved, steps)
    return resolved, steps


def _validate_backends(
    name: str,
    conf: PipelineConf,
    tasks: Sequence[Any],
    steps: Sequence[PipelineTaskConf],
) -> None:
    pipeline_backend = conf.backend
    for task, step in zip(tasks, steps):
        requested = step.backend or pipeline_backend
        if requested is None:
            continue
        declared = getattr(task, "backend", None) or "python"
        if str(declared).strip().lower() != requested:
            raise CatalogValidationError(
                f"Pipeline '{name}' step '{step.id or step.task_name}' requests "
                f"backend {requested!r} but task '{task.name}' is registered "
                f"with backend {declared!r}."
            )


def build_candidate(
    name: str,
    tasks,
    profiles,
    target_data: Data,
    data_dir: str,
    *,
    description: str = "search candidate",
):
    """Turn a search candidate into a pipeline built from the shared spec."""
    conf = pipeline_conf_from_candidate(tasks, profiles, description=description)
    pipe = build_from_conf(name, conf, target_data, data_dir, tasks=tasks)
    return pipe, conf


def select_pipeline_conf(
    catalog: PipelineConfs,
    name: Optional[str] = None,
) -> tuple[str, PipelineConf]:
    """Pick one catalog entry. A single-pipeline file does not need a name."""
    if name is not None:
        if name not in catalog.root:
            available = ", ".join(sorted(catalog.root)) or "(none)"
            raise CatalogValidationError(
                f"Unknown pipeline {name!r}. Available: {available}."
            )
        return name, catalog.root[name]
    if len(catalog.root) == 1:
        only = next(iter(catalog.root))
        return only, catalog.root[only]
    available = ", ".join(sorted(catalog.root)) or "(none)"
    location = catalog.source_path or "catalog"
    raise CatalogValidationError(
        f"{location} defines multiple pipelines ({available}). Pass name= to select one."
    )


def execution_tasks(
    name: str,
    conf: PipelineConf,
    items: Sequence[Any],
    live: Optional[Sequence[Any]],
) -> Optional[list]:
    """Live tasks for one pipeline.

    ``live`` is the list already in hand. A constructor that passed ``KgTask``
    objects is resolved here. Names and step mappings return ``None`` so the
    registry resolves them.
    """
    if live is not None:
        return list(live)
    if not any(isinstance(item, KgTask) for item in items):
        return None
    try:
        steps = normalize_steps(conf)
    except ValueError as exc:
        raise CatalogValidationError(f"Pipeline '{name}': {exc}") from exc
    if len(steps) != len(items):
        raise CatalogValidationError(
            f"Pipeline '{name}' has {len(steps)} steps and {len(items)} tasks."
        )
    resolved: list = []
    for item, step in zip(items, steps):
        if isinstance(item, KgTask):
            if item.name != step.task_name:
                raise CatalogValidationError(
                    f"Task '{item.name}' does not match spec step '{step.task_name}'."
                )
            resolved.append(item)
            continue
        try:
            resolved.append(Registry.get_task(step.task_name))
        except KeyError as exc:
            raise CatalogValidationError(
                f"Unknown task '{step.task_name}' in pipeline '{name}'. "
                "Import the task package or run `kgpipe discover` first."
            ) from exc
    return resolved


def resolve_pipeline_locations(
    name: str,
    *,
    base: Path,
    defaults: PipelineDefaults,
    source: Optional[FileRef] = None,
    seed: Optional[FileRef] = None,
    target: Optional[FileRef] = None,
    result: Optional[FileRef] = None,
    data_dir: Optional[Union[str, Path, Data]] = None,
    ontology: Optional[FileRef] = None,
) -> dict[str, Any]:
    """Resolve source, seed, result, ontology, and the workspace directory.

    Precedence is the argument, then ``defaults``, then ``base/.kgpipe/<name>``.
    ``seed`` and ``target`` are the same input.
    """
    if seed is not None and target is not None and not _same_file(seed, target):
        raise CatalogValidationError(
            f"Pipeline '{name}': seed and target point at different files. "
            "They are the same input; pass one of them."
        )
    if isinstance(data_dir, Data):
        raise CatalogValidationError(f"Pipeline '{name}': data_dir must be a directory path.")
    seed_arg = seed if seed is not None else target
    work = _pick_path(data_dir, defaults.data_dir, base / ".kgpipe" / name, base)
    return {
        "data_dir": work,
        "source": _pick_file(source, defaults.source, work / "source", base),
        "seed": _pick_file(seed_arg, defaults.seed, work / "seed", base),
        "result": _pick_file(result, defaults.result, work / "result.nt", base),
        "ontology": _pick_ontology(ontology, defaults.ontology, base),
    }


def compile_pipeline(
    name: str,
    conf: PipelineConf,
    *,
    tasks: Optional[Sequence[Any]] = None,
    source: FileRef,
    seed: FileRef,
    result: FileRef,
    data_dir: Union[str, Path],
    ontology: Optional[Path] = None,
    stable_files: bool = True,
) -> KgPipe:
    """Bind files, build a ``KgPipe``, and plan it."""
    resolved, _steps = resolve_pipeline_tasks(name, conf, tasks=tasks)
    source_data = _as_data("source", source, conf, resolved)
    seed_data = _as_data("seed", seed, conf, resolved)
    result_data = _as_data("result", result, conf, resolved)
    try:
        pipe = build_from_conf(name, conf, seed_data, str(data_dir), tasks=resolved)
        if ontology is not None:
            pipe.ontology_path = str(ontology)
        pipe.build(source=source_data, result=result_data, stable_files=stable_files)
    except CatalogValidationError:
        raise
    except ValueError as exc:
        raise CatalogValidationError(f"Pipeline '{name}': {exc}") from exc
    return pipe


def build_data(value: FileRef, pipe: Any, *, role: str) -> Data:
    """File argument for ``KgPipe.build``, with the format taken from the pipe."""
    if isinstance(value, Data):
        return value
    path = _as_path(value, base_dir=Path.cwd())
    conf = pipeline_conf_from_kgpipe(pipe)
    return Data(path=path, format=_format_for_role(conf, role, list(pipe.tasks), path))


def build_from_yaml(
    yaml_path: Path,
    name: Optional[str] = None,
    *,
    source: Optional[Union[str, Path]] = None,
    seed: Optional[Union[str, Path]] = None,
    target: Optional[Union[str, Path]] = None,
    result: Optional[Union[str, Path]] = None,
    data_dir: Optional[Union[str, Path]] = None,
    ontology: Optional[Union[str, Path]] = None,
    tasks=None,
    environ: Optional[Mapping[str, str]] = None,
    stable_files: bool = True,
) -> KgPipe:
    """Load a catalog entry, bind files, and build a plan.

    Path precedence, highest first: function arguments, pipeline ``defaults``,
    catalog ``defaults``. Relative paths are resolved against the YAML file
    directory. ``Pipeline.from_yaml`` is the public wrapper around this loader.
    """
    loaded = load_pipeline_catalog(Path(yaml_path), environ=environ)
    pipeline_name, conf = select_pipeline_conf(loaded, name)
    resolved, _steps = resolve_pipeline_tasks(pipeline_name, conf, tasks=tasks)
    paths = _resolve_run_paths(
        loaded,
        pipeline_name,
        source=source,
        seed=seed,
        target=target,
        result=result,
        data_dir=data_dir,
        ontology=ontology,
    )
    return compile_pipeline(
        pipeline_name,
        conf,
        tasks=resolved,
        source=paths["source"],
        seed=paths["seed"],
        result=paths["result"],
        data_dir=paths["data_dir"],
        ontology=paths["ontology"],
        stable_files=stable_files,
    )


def validate_pipeline(
    yaml_path: Path,
    name: Optional[str] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
    tasks=None,
) -> KgPipe:
    """Load, bind, and plan a catalog entry without executing it.

    Invalid task combinations, parameter types, backends, and port wiring fail
    here rather than during ``run()``.
    """
    return build_from_yaml(yaml_path, name, environ=environ, tasks=tasks)


def _resolve_run_paths(
    loaded: PipelineConfs,
    name: str,
    *,
    source: Optional[Union[str, Path]],
    seed: Optional[Union[str, Path]],
    target: Optional[Union[str, Path]],
    result: Optional[Union[str, Path]],
    data_dir: Optional[Union[str, Path]],
    ontology: Optional[Union[str, Path]],
) -> dict[str, Any]:
    base_dir = loaded.source_path.parent if loaded.source_path is not None else Path.cwd()
    defaults = loaded.resolved_defaults(name, base_dir=base_dir)
    return resolve_pipeline_locations(
        name,
        base=base_dir,
        defaults=defaults,
        source=source,
        seed=seed,
        target=target,
        result=result,
        data_dir=data_dir,
        ontology=ontology,
    )


def _same_file(left: FileRef, right: FileRef) -> bool:
    left_path = left.path if isinstance(left, Data) else Path(left)
    right_path = right.path if isinstance(right, Data) else Path(right)
    return left_path == right_path


def _pick_path(
    explicit: Optional[Union[str, Path]],
    default: Optional[str],
    fallback: Path,
    base: Path,
) -> Path:
    if explicit is not None:
        return _as_path(explicit, base_dir=base)
    if default:
        return Path(default)
    return fallback


def _pick_file(
    explicit: Optional[FileRef],
    default: Optional[str],
    fallback: Path,
    base: Path,
) -> FileRef:
    if isinstance(explicit, Data):
        return explicit
    if explicit is not None:
        return _as_path(explicit, base_dir=base)
    if default:
        return Path(default)
    return fallback


def _pick_ontology(
    explicit: Optional[FileRef],
    default: Optional[str],
    base: Path,
) -> Optional[Path]:
    if isinstance(explicit, Data):
        return explicit.path
    if explicit is not None:
        return _as_path(explicit, base_dir=base)
    if default:
        return Path(default)
    return None


def _as_data(role: str, chosen: FileRef, conf: PipelineConf, tasks: Sequence[Any]) -> Data:
    if isinstance(chosen, Data):
        return chosen
    path = Path(chosen)
    return Data(path=path, format=_format_for_role(conf, role, tasks, path))


def _as_path(value: Union[str, Path], *, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _format_for_role(
    conf: PipelineConf,
    role: str,
    tasks: Sequence[Any],
    path: Path,
) -> DataFormat:
    if role == "result":
        for decl in conf.output.values():
            return DataFormat(decl.format)
        if tasks:
            outputs = list(tasks[-1].output_spec.values())
            if outputs:
                return outputs[0]
    else:
        if role in conf.inputs:
            return DataFormat(conf.inputs[role].format)
        for decl in conf.inputs.values():
            if decl.role == role:
                return DataFormat(decl.format)
        if tasks:
            if role == "seed" and "kg" in tasks[0].input_spec:
                return tasks[0].input_spec["kg"]
            for port, fmt in tasks[0].input_spec.items():
                if port != "kg":
                    return fmt
    suffix = path.suffix.lower().lstrip(".")
    if suffix:
        try:
            return DataFormat.from_extension(suffix)
        except ValueError:
            pass
    return DataFormat.RDF_NTRIPLES
