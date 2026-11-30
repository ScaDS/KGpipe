"""Public Python API for fixed pipelines.

A :class:`Pipeline` is a typed ``kgpipe.pipeline/v1`` specification plus the
files it reads and writes. ``plan()`` resolves that specification into a
``KgPipePlan``. ``run()`` executes the plan and returns a :class:`PipelineRun`.

YAML catalogs, ``Pipeline(...)``, and ``Pipeline.from_conf`` all go through
``PipelineConf`` and ``KgPipe.build``, so equivalent definitions share one
fingerprint. ``KgPipe`` remains the execution object.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence, Union

from kgpipe.common.model.data import Data
from kgpipe.common.model.pipeline import KgPipe, KgPipePlan
from kgpipe.common.model.task import KgTask
from kgpipe.execution.attempt import PipelineRun, run_attempt
from kgpipe.execution.report import ResourceLimits
from kgpipe.generation.loaders import (
    build_data,
    build_from_yaml,
    compile_pipeline,
    execution_tasks,
    resolve_pipeline_locations,
    select_pipeline_conf,
)
from kgpipe.generation.spec import (
    CatalogValidationError,
    PipelineConf,
    PipelineDefaults,
    PipelineTaskConf,
    load_pipeline_catalog,
    pipeline_conf_from_kgpipe,
    pipeline_conf_from_python,
    task_items,
)

FileRef = Union[str, Path, Data]
TaskRef = Union[str, PipelineTaskConf, KgTask, Mapping[str, Any]]

__all__ = [
    "CatalogValidationError",
    "KgPipePlan",
    "Pipeline",
    "PipelineConf",
    "PipelineRun",
    "PipelineTaskConf",
]


class Pipeline:
    """A fixed pipeline defined in Python or loaded from a catalog.

    ``tasks`` entries are registry names, step mappings, :class:`PipelineTaskConf`
    objects, or live :class:`KgTask` objects. Paths are strings, :class:`Path`
    objects, or :class:`Data`. Relative paths resolve against ``base_dir``,
    which defaults to the current directory. ``seed`` and ``target`` are the
    same input.
    """

    def __init__(
        self,
        tasks: Union[TaskRef, Sequence[TaskRef]],
        *,
        name: str = "pipeline",
        description: str = "",
        parameters: Optional[Mapping[str, Any]] = None,
        connect: Literal["auto", "explicit"] = "auto",
        inputs: Optional[Mapping[str, Any]] = None,
        output: Optional[Mapping[str, Any]] = None,
        backend: Optional[str] = None,
        backend_options: Optional[Mapping[str, Any]] = None,
        config: Optional[Mapping[str, Any]] = None,
        defaults: Optional[Union[PipelineDefaults, Mapping[str, Any]]] = None,
        source: Optional[FileRef] = None,
        seed: Optional[FileRef] = None,
        target: Optional[FileRef] = None,
        result: Optional[FileRef] = None,
        data_dir: Optional[Union[str, Path]] = None,
        ontology: Optional[FileRef] = None,
        base_dir: Optional[Union[str, Path]] = None,
        stable_files: bool = True,
    ) -> None:
        self.name = name
        self.description = description
        self._task_items = task_items(name, tasks)
        self._parameters = dict(parameters or {})
        self._connect = connect
        self._inputs = dict(inputs or {})
        self._output = dict(output or {})
        self._backend = backend
        self._backend_options = dict(backend_options or {})
        self._config = None if config is None else dict(config)
        self._defaults = defaults
        self._source = source
        self._seed = seed
        self._target = target
        self._result = result
        self._data_dir = data_dir
        self._ontology = ontology
        self._base_dir = Path(base_dir) if base_dir is not None else None
        self.stable_files = stable_files
        self._conf: Optional[PipelineConf] = None
        self._live: Optional[list[KgTask]] = None
        self._pipe: Optional[KgPipe] = None

    @classmethod
    def from_conf(
        cls,
        name: str,
        conf: PipelineConf,
        *,
        tasks: Optional[Sequence[KgTask]] = None,
        source: Optional[FileRef] = None,
        seed: Optional[FileRef] = None,
        target: Optional[FileRef] = None,
        result: Optional[FileRef] = None,
        data_dir: Optional[Union[str, Path]] = None,
        ontology: Optional[FileRef] = None,
        base_dir: Optional[Union[str, Path]] = None,
        stable_files: bool = True,
    ) -> "Pipeline":
        """Build from a :class:`PipelineConf`.

        ``tasks`` is the live task list when those objects are already in
        hand. Without it, each step name is resolved through the registry.
        """
        pipeline = cls(
            list(conf.tasks) if tasks is None else list(tasks),
            name=name,
            description=conf.description,
            source=source,
            seed=seed,
            target=target,
            result=result,
            data_dir=data_dir,
            ontology=ontology,
            base_dir=base_dir,
            stable_files=stable_files,
        )
        pipeline._conf = conf
        if tasks is not None:
            pipeline._live = list(tasks)
        return pipeline

    @classmethod
    def from_yaml(
        cls,
        path: Union[str, Path],
        name: Optional[str] = None,
        *,
        source: Optional[Union[str, Path]] = None,
        seed: Optional[Union[str, Path]] = None,
        target: Optional[Union[str, Path]] = None,
        result: Optional[Union[str, Path]] = None,
        data_dir: Optional[Union[str, Path]] = None,
        ontology: Optional[Union[str, Path]] = None,
        tasks: Optional[Sequence[KgTask]] = None,
        environ: Optional[Mapping[str, str]] = None,
        stable_files: bool = True,
    ) -> "Pipeline":
        """Load one catalog entry, plan it, and wrap the result.

        Path precedence matches ``build_from_yaml``: arguments, then the
        pipeline ``defaults``, then the catalog ``defaults``. A file with one
        pipeline does not need ``name``.
        """
        catalog_path = Path(path)
        loaded = load_pipeline_catalog(catalog_path, environ=environ)
        pipeline_name, conf = select_pipeline_conf(loaded, name)
        pipe = build_from_yaml(
            catalog_path,
            pipeline_name,
            source=source,
            seed=seed,
            target=target,
            result=result,
            data_dir=data_dir,
            ontology=ontology,
            tasks=tasks,
            environ=environ,
            stable_files=stable_files,
        )
        pipeline = cls(list(conf.tasks), name=pipeline_name, description=conf.description)
        pipeline._conf = conf
        pipeline._pipe = pipe
        if tasks is not None:
            pipeline._live = list(tasks)
        return pipeline

    @classmethod
    def from_kgpipe(
        cls,
        pipe: KgPipe,
        *,
        source: Optional[FileRef] = None,
        result: Optional[FileRef] = None,
        stable_files: bool = True,
    ) -> "Pipeline":
        """Wrap a ``KgPipe``.

        An existing plan is kept, including its fingerprint. ``source`` and
        ``result`` are the ``KgPipe.build`` arguments and are used only when
        that plan is still empty. The call builds on ``pipe`` itself.
        """
        if pipe.plan.steps:
            if source is not None or result is not None:
                raise CatalogValidationError(
                    f"Pipeline '{pipe.name}' already has a plan. "
                    "source and result apply only before KgPipe.build()."
                )
        else:
            if source is None:
                raise CatalogValidationError(
                    f"Pipeline '{pipe.name}' has no plan. Pass source= "
                    "or call KgPipe.build() before Pipeline.from_kgpipe()."
                )
            source_data = build_data(source, pipe, role="source")
            result_data = None if result is None else build_data(result, pipe, role="result")
            try:
                pipe.build(source=source_data, result=result_data, stable_files=stable_files)
            except CatalogValidationError:
                raise
            except ValueError as exc:
                raise CatalogValidationError(f"Pipeline '{pipe.name}': {exc}") from exc
        pipeline = cls(
            list(pipe.tasks),
            name=pipe.name or "pipeline",
            description=pipe.name or "pipeline",
        )
        pipeline._conf = pipeline_conf_from_kgpipe(pipe)
        pipeline._live = list(pipe.tasks)
        pipeline._pipe = pipe
        return pipeline

    @property
    def conf(self) -> PipelineConf:
        """Typed specification. Paths and file names are not part of it."""
        if self._conf is None:
            self._conf = self._build_conf()
        return self._conf

    def validate(self) -> KgPipePlan:
        """Resolve ports and parameters. Does not execute tasks."""
        return self._ensure().plan

    def plan(self) -> KgPipePlan:
        """Resolved execution plan. Same object as ``validate()``."""
        return self.validate()

    def run(
        self,
        *,
        stable_files_override: bool = False,
        run_dir: Optional[Union[str, Path]] = None,
        run_id: Optional[str] = None,
        attempt_id: Optional[str] = None,
        parent_run_id: Optional[str] = None,
        execution_backend: Optional[str] = None,
        limits: Optional[ResourceLimits] = None,
    ) -> PipelineRun:
        """Plan the pipeline, execute it, and return a :class:`PipelineRun`.

        An invalid specification raises :class:`CatalogValidationError` before
        any task runs. A task that returns ``failed``, or an execution error
        such as a missing input file, is ``status='failed'`` on the result.

        Each attempt writes ``report.json`` and ``summary.txt`` under
        ``run_dir``, or ``data_dir/runs/<attempt_id>`` when ``run_dir`` is
        omitted. Task logs for that attempt go in ``logs/`` beside the report.
        The same configuration keeps one fingerprint and gets a new
        ``attempt_id`` on every call. Pass ``run_id`` to group retries.
        ``parent_run_id`` links this attempt to an optimization or
        orchestration run. ``execution_backend`` and ``limits`` are stored on
        the attempt when a batch executor supplies them. An interrupt writes
        ``status='interrupted'`` and is re-raised. A report with
        ``status='running'`` is written first, so a hard stop still leaves a
        directory to discover.
        """
        pipe = self._ensure()
        return run_attempt(
            pipe,
            name=self.name,
            original=self.conf.model_dump(mode="json"),
            backend=self._backend,
            stable_files_override=stable_files_override,
            run_dir=run_dir,
            run_id=run_id,
            attempt_id=attempt_id,
            parent_run_id=parent_run_id,
            execution_backend=execution_backend,
            limits=limits,
        )

    def to_kgpipe(self) -> KgPipe:
        """Execution object compiled from this specification."""
        return self._ensure()

    def _build_conf(self) -> PipelineConf:
        return pipeline_conf_from_python(
            self.name,
            self._task_items,
            description=self.description,
            parameters=self._parameters,
            connect=self._connect,
            inputs=self._inputs,
            output=self._output,
            backend=self._backend,
            backend_options=self._backend_options,
            config=self._config,
            defaults=self._defaults,
        )

    def _ensure(self) -> KgPipe:
        if self._pipe is not None:
            return self._pipe
        conf = self.conf
        base = self._base_dir or Path.cwd()
        try:
            defaults = conf.defaults.resolve(base_dir=base) if conf.defaults is not None else PipelineDefaults()
            locations = resolve_pipeline_locations(
                self.name,
                base=base,
                defaults=defaults,
                source=self._source,
                seed=self._seed,
                target=self._target,
                result=self._result,
                data_dir=self._data_dir,
                ontology=self._ontology,
            )
            pipe = compile_pipeline(
                self.name,
                conf,
                tasks=execution_tasks(self.name, conf, self._task_items, self._live),
                source=locations["source"],
                seed=locations["seed"],
                result=locations["result"],
                data_dir=locations["data_dir"],
                ontology=locations["ontology"],
                stable_files=self.stable_files,
            )
        except CatalogValidationError:
            raise
        except ValueError as exc:
            raise CatalogValidationError(f"Pipeline '{self.name}': {exc}") from exc
        self._pipe = pipe
        return pipe
