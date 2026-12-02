"""Run a configuration search and keep the history.

A :class:`Search` takes one pipeline and a parameter domain. Each assignment
is the same catalog with those values filled in, executed through
:meth:`kgpipe.Pipeline.run`, and recorded on an optimization report
(``kind`` is ``optimization``). Pipeline attempts point back at that report
with ``parent_run_id``.

The objective is a callback. Higher is better. Ranking names from the
parameter-search experiments (``default``, ``flat_hmean``, ``custom``) are
recorded when ``rank`` is set; the score itself is whatever ``objective``
returns. The LLM proposer is not part of this interface.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

from kgpipe.api import Pipeline
from kgpipe.common.model.configuration import Parameter
from kgpipe.common.model.pipeline import KgPipe
from kgpipe.execution.attempt import PipelineRun
from kgpipe.execution.report import (
    artifact_for_file,
    build_execution_report,
    new_attempt_id,
    new_run_id,
    write_report,
)
from kgpipe.generation.space import (
    Candidate,
    ConfigurationSpace,
    candidate_snapshot,
    enumerate_candidates,
    legacy_config_hash,
)
from kgpipe.generation.spec import (
    CatalogValidationError,
    PipelineConf,
    PipelineTaskConf,
    normalize_parameter_key,
    normalize_steps,
    pipeline_conf_from_candidate,
)
from kgpipe.generation.strategies import (
    STRATEGIES,
    InitStrategy,
    StrategyName,
    run_strategy,
)

Objective = Callable[[Candidate, PipelineRun], float]
FilePath = Union[str, Path]


def _success_objective(_candidate: Candidate, outcome: PipelineRun) -> float:
    if outcome.status in {"success", "skipped"}:
        return 1.0
    return 0.0


def _objective_name(objective: Callable[..., Any]) -> str:
    module = getattr(objective, "__module__", "") or ""
    qualname = getattr(objective, "__qualname__", "") or getattr(objective, "__name__", "")
    if module and qualname:
        return f"{module}.{qualname}"
    return qualname or "objective"


def _find_parameter(task: Any, key: str) -> Optional[Parameter]:
    spec = getattr(task, "config_spec", None)
    if spec is None:
        return None
    wanted = normalize_parameter_key(key)
    for param in spec.parameters:
        names = [param.name, *list(param.native_keys or [])]
        folded = {normalize_parameter_key(name) for name in names}
        if key in names or wanted in folded:
            return param
    return None


def parameter_map(candidate: Candidate) -> dict[str, Any]:
    """Normalized parameter values for one candidate.

    A value shared by every binding of that name is stored once. Differing
    values are stored as ``task.parameter``.
    """
    found: dict[str, list[tuple[str, Any]]] = {}
    for task in candidate.tasks:
        profile = candidate.profiles.get(task.name)
        if profile is None:
            continue
        for binding in profile.bindings:
            key = normalize_parameter_key(binding.parameter.name)
            found.setdefault(key, []).append((task.name, binding.value))
    flat: dict[str, Any] = {}
    for key, pairs in found.items():
        values = {value for _, value in pairs}
        if len(values) == 1:
            flat[key] = pairs[0][1]
        else:
            for task_name, value in pairs:
                flat[f"{task_name}.{key}"] = value
    return flat


def _space_spec(space: ConfigurationSpace) -> dict[str, Any]:
    return {
        "layout": list(space.layout),
        "tasks": [
            {
                "key": entry.key,
                "task": entry.task.name,
                "categories": list(entry.categories),
                "domain": {name: list(values) for name, values in entry.domain.items()},
            }
            for entry in space.tasks
        ],
    }


def search_fingerprint(spec: Mapping[str, Any]) -> str:
    """Identity of a search configuration. It is not a candidate fingerprint."""
    canonical = json.dumps(spec, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class Trial:
    """One evaluated assignment."""

    step: int
    decision: str
    score: Optional[float]
    best_score: Optional[float]
    status: str
    cached: bool
    config_hash: str
    fingerprint: str
    snapshot: dict[str, Any]
    parameters: dict[str, Any]
    report_path: Optional[str] = None
    result_path: Optional[str] = None
    error: Optional[str] = None
    attempt_id: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "decision": self.decision,
            "score": self.score,
            "best_score": self.best_score,
            "status": self.status,
            "cached": self.cached,
            "config_hash": self.config_hash,
            "fingerprint": self.fingerprint,
            "snapshot": self.snapshot,
            "parameters": self.parameters,
            "report": self.report_path,
            "result": self.result_path,
            "error": self.error,
            "attempt_id": self.attempt_id,
        }


@dataclass
class SearchResult:
    """History of one search, including the best assignment."""

    name: str
    strategy: str
    budget: int
    seed: int
    rank: Optional[str]
    status: str
    fingerprint: str
    run_id: str
    attempt_id: str
    history: list[Trial] = field(default_factory=list)
    best: Optional[Trial] = None
    report_path: Optional[str] = None
    summary_path: Optional[str] = None
    duration: float = 0.0
    error: Optional[str] = None
    dry_run: bool = False
    adaptive: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "strategy": self.strategy,
            "budget": self.budget,
            "seed": self.seed,
            "rank": self.rank,
            "status": self.status,
            "fingerprint": self.fingerprint,
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "duration": round(self.duration, 6),
            "error": self.error,
            "best": None if self.best is None else self.best.as_dict(),
            "history": [trial.as_dict() for trial in self.history],
        }
        if self.report_path is not None:
            payload["report"] = self.report_path
        if self.summary_path is not None:
            payload["summary"] = self.summary_path
        if self.dry_run:
            payload["dry_run"] = True
        if self.adaptive:
            payload["adaptive"] = True
        return payload


@dataclass
class _Prepared:
    pipe: KgPipe
    space: ConfigurationSpace
    shared_names: set[str]
    source: Path
    seed: Path
    result_name: str
    data_dir: Path
    ontology: Optional[Path]
    base_dir: Optional[Path]
    budget: int
    init_budget: int
    fingerprint: str
    spec: dict[str, Any]


class Search:
    """Search parameter assignments of one pipeline.

    ``parameters`` is a pipeline-level domain. Each value is applied to every
    task that declares that parameter, which is the entity-threshold case:
    one catalog, one domain, one run per value. ``domains`` is per task and
    the values vary independently. ``space`` is a ready
    :class:`ConfigurationSpace` when the search also changes which task runs.

    ``strategy`` is ``exhaustive`` by default, so a domain runs in full.
    ``budget`` caps the number of assignments. ``seed`` is the random seed
    for every strategy except exhaustive enumeration.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        *,
        space: Optional[ConfigurationSpace] = None,
        parameters: Optional[Mapping[str, Sequence[Any]]] = None,
        domains: Optional[Mapping[str, Mapping[str, Sequence[Any]]]] = None,
        strategy: StrategyName = "exhaustive",
        budget: Optional[int] = None,
        seed: int = 0,
        init_budget: Optional[int] = None,
        init_strategy: InitStrategy = "implementation_aware",
        objective: Optional[Objective] = None,
        rank: Optional[str] = None,
        y: int = 1,
        k: int = 3,
        rho: float = 0.2,
        pool_size: int = 32,
        beta: float = 0.5,
        min_quality_delta: float = 0.05,
        min_iterations_wo_improvement: int = 2,
    ) -> None:
        self.pipeline = pipeline
        self.space = space
        self.parameters = dict(parameters or {})
        self.domains = {name: dict(values) for name, values in dict(domains or {}).items()}
        self.strategy = strategy
        self.budget = budget
        self.seed = seed
        self.init_budget = init_budget
        self.init_strategy = init_strategy
        self.objective = objective or _success_objective
        self.rank = rank
        self.y = y
        self.k = k
        self.rho = rho
        self.pool_size = pool_size
        self.beta = beta
        self.min_quality_delta = min_quality_delta
        self.min_iterations_wo_improvement = min_iterations_wo_improvement

    def plan(self) -> SearchResult:
        """List assignments without running tasks.

        Exhaustive and random report the assignments the budget would run.
        Adaptive strategies list the whole space. Their trajectory depends on
        scores, so it is chosen by :meth:`run`.
        """
        prepared = self._prepare()
        configs = enumerate_candidates(prepared.space)
        adaptive = self.strategy not in {"exhaustive", "random"}
        if self.strategy == "random":
            chosen = random.Random(self.seed).sample(configs, k=prepared.budget)
            decisions = ["sample"] * len(chosen)
        elif self.strategy == "exhaustive":
            chosen = configs[: prepared.budget]
            decisions = ["enumerate"] * len(chosen)
        else:
            chosen = configs
            decisions = ["space"] * len(chosen)
        history = [
            self._planned_trial(index, candidate, decision)
            for index, (candidate, decision) in enumerate(zip(chosen, decisions), start=1)
        ]
        return SearchResult(
            name=self.pipeline.name,
            strategy=self.strategy,
            budget=prepared.budget,
            seed=self.seed,
            rank=self.rank,
            status="planned",
            fingerprint=prepared.fingerprint,
            run_id="",
            attempt_id="",
            history=history,
            dry_run=True,
            adaptive=adaptive,
        )

    def run(
        self,
        *,
        force: bool = False,
        on_trial: Optional[Callable[[Trial], None]] = None,
    ) -> SearchResult:
        """Execute the budget and write the optimization report."""
        prepared = self._prepare()
        run_id = new_run_id()
        attempt_id = new_attempt_id()
        pending: list[Trial] = []
        started = datetime.now(timezone.utc)
        clock = time.perf_counter()
        error: Optional[str] = None
        error_type: Optional[str] = None
        status = "success"

        def evaluate(candidate: Candidate) -> float:
            trial = self._execute(
                prepared,
                candidate,
                step=len(pending) + 1,
                run_id=run_id,
                force=force,
            )
            pending.append(trial)
            if on_trial is not None:
                on_trial(trial)
            return 0.0 if trial.score is None else trial.score

        try:
            proposal = run_strategy(
                self.strategy,
                budget=prepared.budget,
                evaluate_fn=evaluate,
                space=prepared.space,
                rng=random.Random(self.seed),
                init_budget=prepared.init_budget,
                init_strategy=self.init_strategy,
                y=self.y,
                k=self.k,
                rho=self.rho,
                pool_size=self.pool_size,
                beta=self.beta,
                min_quality_delta=self.min_quality_delta,
                min_iterations_wo_improvement=self.min_iterations_wo_improvement,
            )
            if len(proposal.decisions) != len(pending):
                raise RuntimeError(
                    f"Strategy {self.strategy} recorded {len(proposal.decisions)} decisions "
                    f"for {len(pending)} trials."
                )
            for trial, decision in zip(pending, proposal.decisions):
                trial.decision = decision
            _running_best(pending)
        except ValueError as exc:
            if not pending:
                raise CatalogValidationError(str(exc)) from exc
            status = "failed"
            error = str(exc)
            error_type = type(exc).__name__
        except RuntimeError as exc:
            status = "failed"
            error = str(exc)
            error_type = type(exc).__name__
        except KeyboardInterrupt:
            _running_best(pending)
            self._write(
                prepared,
                pending,
                run_id=run_id,
                attempt_id=attempt_id,
                status="interrupted",
                error="interrupted",
                error_type="KeyboardInterrupt",
                started=started,
                duration=time.perf_counter() - clock,
            )
            raise
        else:
            if not any(trial.status in {"success", "skipped"} for trial in pending):
                status = "failed"
                error = error or "Every assignment failed."

        return self._write(
            prepared,
            pending,
            run_id=run_id,
            attempt_id=attempt_id,
            status=status,
            error=error,
            error_type=error_type,
            started=started,
            duration=time.perf_counter() - clock,
        )

    def _prepare(self) -> _Prepared:
        self._check_settings()
        pipe = self.pipeline.to_kgpipe()
        plan = pipe.plan
        if plan.source is None or plan.seed is None or plan.result is None:
            raise CatalogValidationError(
                f"Pipeline '{self.pipeline.name}' needs a source, a seed, and a result."
            )
        space, shared_names = self._space_for(pipe)
        configs = enumerate_candidates(space)
        if not configs:
            raise CatalogValidationError(
                f"Pipeline '{self.pipeline.name}' has no assignments to search."
            )
        budget = len(configs) if self.budget is None else self.budget
        if budget < 1:
            raise CatalogValidationError("budget must be at least 1.")
        if budget > len(configs):
            raise CatalogValidationError(
                f"budget {budget} exceeds the {len(configs)} assignments in the search space."
            )
        init_budget = self._resolve_init_budget(budget)
        spec = self._spec(space, shared_names, budget, init_budget)
        ontology = getattr(pipe, "ontology_path", None)
        return _Prepared(
            pipe=pipe,
            space=space,
            shared_names=shared_names,
            source=Path(plan.source.path),
            seed=Path(plan.seed.path),
            result_name=Path(plan.result.path).name,
            data_dir=Path(pipe.data_dir),
            ontology=None if ontology is None else Path(ontology),
            base_dir=self.pipeline._base_dir,
            budget=budget,
            init_budget=init_budget,
            fingerprint=search_fingerprint(spec),
            spec=spec,
        )

    def _check_settings(self) -> None:
        if self.strategy not in STRATEGIES:
            known = ", ".join(STRATEGIES)
            raise CatalogValidationError(
                f"Unknown search strategy {self.strategy!r}. Known: {known}."
            )
        if self.init_strategy not in {"random", "implementation_aware"}:
            raise CatalogValidationError(
                f"Unknown init_strategy {self.init_strategy!r}. "
                "Known: random, implementation_aware."
            )
        if self.y < 1:
            raise CatalogValidationError("y must be at least 1.")
        if self.k < 1:
            raise CatalogValidationError("k must be at least 1.")
        if self.pool_size < 1:
            raise CatalogValidationError("pool_size must be at least 1.")
        if not 0.0 <= self.rho <= 1.0:
            raise CatalogValidationError("rho must be between 0 and 1.")
        if self.min_quality_delta < 0:
            raise CatalogValidationError("min_quality_delta must be at least 0.")
        if self.min_iterations_wo_improvement < 1:
            raise CatalogValidationError("min_iterations_wo_improvement must be at least 1.")
        if self.space is not None and (self.parameters or self.domains):
            raise CatalogValidationError(
                "Pass either a configuration space or parameter domains, not both."
            )

    def _resolve_init_budget(self, budget: int) -> int:
        if self.init_budget is not None:
            if self.init_budget < 0:
                raise CatalogValidationError("init_budget must be at least 0.")
            if self.strategy in {"hnr", "hnr_2"} and self.init_budget < 1:
                raise CatalogValidationError("hnr and hnr_2 require init_budget of at least 1.")
            return self.init_budget
        if self.strategy in {"hnr", "hnr_2"}:
            return 1
        if self.strategy == "bayesian":
            return min(3, budget)
        return 0

    def _space_for(self, pipe: KgPipe) -> tuple[ConfigurationSpace, set[str]]:
        if self.space is not None:
            return self.space, set()
        tasks = list(pipe.tasks)
        names = [task.name for task in tasks]
        if len(names) != len(set(names)):
            raise CatalogValidationError(
                f"Pipeline '{self.pipeline.name}' repeats a task name. "
                "Search assigns parameters by task name, so each step needs its own task."
            )
        by_name = {task.name: task for task in tasks}
        domains: dict[str, dict[str, list[Any]]] = {task.name: {} for task in tasks}
        shared: set[str] = set()
        for key, values in self.parameters.items():
            owners = [(task, _find_parameter(task, key)) for task in tasks]
            owners = [(task, param) for task, param in owners if param is not None]
            if not owners:
                raise CatalogValidationError(
                    f"Parameter {key!r} is not declared on any task in "
                    f"pipeline '{self.pipeline.name}'."
                )
            if not values:
                raise CatalogValidationError(f"Parameter {key!r} has an empty domain.")
            task, param = owners[0]
            domains[task.name][param.name] = list(values)
            shared.add(normalize_parameter_key(param.name))
        for task_name, mapping in self.domains.items():
            if task_name not in by_name:
                raise CatalogValidationError(
                    f"Pipeline '{self.pipeline.name}' has no task {task_name!r}."
                )
            task = by_name[task_name]
            for key, values in mapping.items():
                param = _find_parameter(task, key)
                if param is None:
                    raise CatalogValidationError(
                        f"Parameter {key!r} is not declared on task {task_name!r}."
                    )
                folded = normalize_parameter_key(param.name)
                if folded in shared or param.name in domains[task.name]:
                    raise CatalogValidationError(
                        f"Parameter {key!r} is already part of the search domain."
                    )
                if not values:
                    raise CatalogValidationError(
                        f"Parameter {task_name}.{key} has an empty domain."
                    )
                domains[task.name][param.name] = list(values)
        categories = {task.name: [f"slot-{index}"] for index, task in enumerate(tasks)}
        layout = [f"slot-{index}" for index in range(len(tasks))]
        try:
            space = ConfigurationSpace.from_tasks(
                tasks,
                layout,
                domains=domains,
                categories=categories,
            )
        except (TypeError, ValueError) as exc:
            raise CatalogValidationError(str(exc)) from exc
        return space, shared

    def _spec(
        self,
        space: ConfigurationSpace,
        shared_names: set[str],
        budget: int,
        init_budget: int,
    ) -> dict[str, Any]:
        return {
            "name": self.pipeline.name,
            "strategy": self.strategy,
            "budget": budget,
            "seed": self.seed,
            "init_budget": init_budget,
            "init_strategy": self.init_strategy,
            "y": self.y,
            "k": self.k,
            "rho": self.rho,
            "pool_size": self.pool_size,
            "beta": self.beta,
            "min_quality_delta": self.min_quality_delta,
            "min_iterations_wo_improvement": self.min_iterations_wo_improvement,
            "rank": self.rank,
            "objective": _objective_name(self.objective),
            "shared": sorted(shared_names),
            "space": _space_spec(space),
        }

    def _candidate_conf(self, prepared: _Prepared, candidate: Candidate) -> PipelineConf:
        template = self.pipeline.conf
        steps_in = normalize_steps(template)
        same_order = (
            len(steps_in) == len(candidate.tasks)
            and all(step.task_name == task.name for step, task in zip(steps_in, candidate.tasks))
        )
        shared_values = _shared_values(candidate, prepared.shared_names)
        if not same_order:
            conf = pipeline_conf_from_candidate(
                candidate.tasks,
                candidate.profiles,
                description=template.description,
            )
            return conf.model_copy(update={
                "inputs": dict(template.inputs),
                "output": dict(template.output),
                "backend": template.backend,
                "backend_options": dict(template.backend_options),
                "config": None if template.config is None else dict(template.config),
                "parameters": shared_values,
            })
        steps: list[PipelineTaskConf] = []
        for step, task in zip(steps_in, candidate.tasks):
            params = dict(step.parameters)
            for key in prepared.shared_names:
                params.pop(key, None)
            profile = candidate.profiles.get(task.name)
            if profile is not None:
                for binding in profile.bindings:
                    key = normalize_parameter_key(binding.parameter.name)
                    if key in prepared.shared_names:
                        continue
                    params[key] = binding.value
            steps.append(PipelineTaskConf(
                id=step.id,
                name=step.task_name,
                parameters=params,
                inputs=step.inputs,
                outputs=step.outputs,
                backend=step.backend,
                backend_options=dict(step.backend_options),
            ))
        parameters = dict(template.parameters)
        for key in prepared.shared_names:
            parameters.pop(key, None)
        parameters.update(shared_values)
        return template.model_copy(update={"tasks": steps, "parameters": parameters})

    def _execute(
        self,
        prepared: _Prepared,
        candidate: Candidate,
        *,
        step: int,
        run_id: str,
        force: bool,
    ) -> Trial:
        snapshot = candidate_snapshot(candidate)
        config_hash = legacy_config_hash(snapshot)
        parameters = parameter_map(candidate)
        workspace = prepared.data_dir / "candidates" / config_hash
        result_path = workspace / prepared.result_name
        try:
            pipeline = Pipeline.from_conf(
                self.pipeline.name,
                self._candidate_conf(prepared, candidate),
                tasks=list(candidate.tasks),
                source=prepared.source,
                seed=prepared.seed,
                result=result_path,
                data_dir=workspace,
                ontology=prepared.ontology,
                base_dir=prepared.base_dir,
            )
            outcome = pipeline.run(parent_run_id=run_id, stable_files_override=force)
        except CatalogValidationError as exc:
            return _failed_trial(step, config_hash, snapshot, parameters, str(exc))
        except Exception as exc:
            return _failed_trial(
                step,
                config_hash,
                snapshot,
                parameters,
                f"{type(exc).__name__}: {exc}",
            )
        report_path = outcome.report_path
        result = None if outcome.result is None else str(outcome.result.path)
        try:
            score = float(self.objective(candidate, outcome))
        except Exception as exc:
            return Trial(
                step=step,
                decision="",
                score=0.0,
                best_score=None,
                status="failed",
                cached=False,
                config_hash=config_hash,
                fingerprint=outcome.fingerprint,
                snapshot=snapshot,
                parameters=parameters,
                report_path=report_path,
                result_path=result,
                error=f"objective: {type(exc).__name__}: {exc}",
                attempt_id=outcome.attempt_id,
            )
        return Trial(
            step=step,
            decision="",
            score=score,
            best_score=None,
            status=outcome.status,
            cached=outcome.status == "skipped",
            config_hash=config_hash,
            fingerprint=outcome.fingerprint,
            snapshot=snapshot,
            parameters=parameters,
            report_path=report_path,
            result_path=result,
            error=outcome.error,
            attempt_id=outcome.attempt_id,
        )

    def _planned_trial(self, step: int, candidate: Candidate, decision: str) -> Trial:
        snapshot = candidate_snapshot(candidate)
        return Trial(
            step=step,
            decision=decision,
            score=None,
            best_score=None,
            status="planned",
            cached=False,
            config_hash=legacy_config_hash(snapshot),
            fingerprint="",
            snapshot=snapshot,
            parameters=parameter_map(candidate),
        )

    def _write(
        self,
        prepared: _Prepared,
        history: list[Trial],
        *,
        run_id: str,
        attempt_id: str,
        status: str,
        error: Optional[str],
        error_type: Optional[str],
        started: datetime,
        duration: float,
    ) -> SearchResult:
        best = _best_trial(history)
        history_payload = [trial.as_dict() for trial in history]
        best_payload = None if best is None else best.as_dict()
        effective = dict(prepared.spec)
        effective.update({
            "status": status,
            "best": best_payload,
            "history": history_payload,
            "cache_hits": sum(1 for trial in history if trial.cached),
        })
        artifacts = []
        for trial in history:
            if trial.report_path:
                artifacts.append(artifact_for_file(Path(trial.report_path), role="attempt"))
            if trial.result_path and Path(trial.result_path).is_file():
                artifacts.append(artifact_for_file(
                    Path(trial.result_path),
                    role="result",
                    format=Path(trial.result_path).suffix.lstrip(".") or None,
                ))
        report = build_execution_report(
            name=self.pipeline.name,
            kind="optimization",
            fingerprint=prepared.fingerprint,
            status=status,  # type: ignore[arg-type]
            run_id=run_id,
            attempt_id=attempt_id,
            original=dict(prepared.spec),
            effective=effective,
            plan={
                "strategy": self.strategy,
                "budget": prepared.budget,
                "attempts": [trial.attempt_id for trial in history if trial.attempt_id],
            },
            artifacts=artifacts,
            error=error,
            error_type=error_type,
            started_at=started,
            duration=duration,
        )
        written = write_report(report, prepared.data_dir / "runs" / attempt_id)
        return SearchResult(
            name=self.pipeline.name,
            strategy=self.strategy,
            budget=prepared.budget,
            seed=self.seed,
            rank=self.rank,
            status=status,  # type: ignore[arg-type]
            fingerprint=prepared.fingerprint,
            run_id=run_id,
            attempt_id=attempt_id,
            history=history,
            best=best,
            report_path=str(written.report_path),
            summary_path=str(written.summary_path),
            duration=duration,
            error=error,
        )


def _shared_values(candidate: Candidate, shared_names: set[str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for task in candidate.tasks:
        profile = candidate.profiles.get(task.name)
        if profile is None:
            continue
        for binding in profile.bindings:
            key = normalize_parameter_key(binding.parameter.name)
            if key in shared_names:
                values[key] = binding.value
    return values


def _failed_trial(
    step: int,
    config_hash: str,
    snapshot: dict[str, Any],
    parameters: dict[str, Any],
    error: str,
) -> Trial:
    return Trial(
        step=step,
        decision="",
        score=0.0,
        best_score=None,
        status="failed",
        cached=False,
        config_hash=config_hash,
        fingerprint="",
        snapshot=snapshot,
        parameters=parameters,
        error=error,
    )


def _running_best(history: list[Trial]) -> None:
    best: Optional[float] = None
    for trial in history:
        if trial.score is None:
            continue
        best = trial.score if best is None else max(best, trial.score)
        trial.best_score = best


def _best_trial(history: list[Trial]) -> Optional[Trial]:
    scored = [trial for trial in history if trial.score is not None]
    if not scored:
        return None
    return max(scored, key=lambda trial: trial.score or 0.0)
