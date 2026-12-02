"""Search strategies stay deterministic on a fixed configuration space."""

from __future__ import annotations

import random

import pytest

from kgpipe.common.model.configuration import ConfigurationDefinition, Parameter, ParameterType
from kgpipe.common.models import DataFormat, KgTask
from kgpipe.generation.space import ConfigurationSpace, enumerate_candidates
from kgpipe.generation.strategies import (
    candidate_key,
    run_bayesian,
    run_exhaustive,
    run_hnr,
    run_hnr_2,
    run_implementation_aware,
    run_qgns,
    run_random,
    run_strategy,
)


def _task(name: str, categories: list[str], allowed: list[float] | None) -> KgTask:
    spec = None
    if allowed is not None:
        spec = ConfigurationDefinition(
            name=name,
            parameters=[
                Parameter(
                    name="threshold",
                    datatype=ParameterType.number,
                    default_value=allowed[0],
                    allowed_values=allowed,
                )
            ],
        )
    return KgTask(
        name=name,
        category=categories,
        input_spec={"source": DataFormat.RDF_NTRIPLES},
        output_spec={"output": DataFormat.RDF_NTRIPLES},
        function=lambda _inputs, _outputs: None,
        config_spec=spec,
    )


def _space() -> ConfigurationSpace:
    return ConfigurationSpace.from_tasks(
        [
            _task("a", ["match"], [0.1, 0.9]),
            _task("b", ["match"], [0.1, 0.9]),
            _task("fuse", ["fuse"], None),
        ],
        ["match", "fuse"],
    )


def _score(candidate) -> float:
    total = 0.0
    for task in candidate.tasks:
        profile = candidate.profiles.get(task.name)
        if profile is None:
            continue
        for binding in profile.bindings:
            total += float(binding.value)
    if candidate.task_keys[0] == "b":
        total += 0.01
    return total


def _keys(run) -> list[str]:
    return [candidate_key(candidate) for _score, candidate in run.history]


def test_exhaustive_walks_the_domain_in_enumeration_order():
    space = _space()
    expected = enumerate_candidates(space)
    run = run_exhaustive(budget=len(expected), evaluate_fn=_score, space=space, rng=random.Random(0))
    assert _keys(run) == [candidate_key(candidate) for candidate in expected]
    assert run.decisions == ["enumerate"] * len(expected)
    assert [score for score, _candidate in run.history] == [_score(candidate) for candidate in expected]


def test_random_samples_without_replacement_and_repeats_for_a_seed():
    space = _space()
    universe = {candidate_key(candidate) for candidate in enumerate_candidates(space)}
    first = run_random(budget=3, evaluate_fn=_score, space=space, rng=random.Random(0))
    second = run_random(budget=3, evaluate_fn=_score, space=space, rng=random.Random(0))
    assert _keys(first) == _keys(second)
    assert len(set(_keys(first))) == 3
    assert set(_keys(first)) <= universe
    assert first.decisions == ["sample"] * 3
    with pytest.raises(ValueError, match="exceeds"):
        run_random(budget=len(universe) + 1, evaluate_fn=_score, space=space, rng=random.Random(0))


def test_implementation_aware_covers_task_combinations_first():
    space = _space()
    run = run_implementation_aware(
        budget=2,
        evaluate_fn=_score,
        space=space,
        y=1,
        rng=random.Random(1),
    )
    assert {candidate.task_keys[0] for _score, candidate in run.history} == {"a", "b"}
    assert all(decision.startswith("init(implementation_aware)") for decision in run.decisions)


def test_qgns_hnr_and_bayesian_are_reproducible():
    space = _space()
    common = {"budget": 3, "evaluate_fn": _score, "space": space, "init_budget": 1, "y": 1}

    qgns = run_qgns(**common, init_strategy="implementation_aware", k=2, rho=0.0, rng=random.Random(2))
    assert _keys(qgns) == _keys(run_qgns(
        **common, init_strategy="implementation_aware", k=2, rho=0.0, rng=random.Random(2)
    ))
    assert len(set(_keys(qgns))) == 3
    assert qgns.decisions[0].startswith("init(")
    assert any(decision.startswith("neighborhood") or decision.startswith("explore") for decision in qgns.decisions)

    hnr = run_hnr(**common, init_strategy="random", rng=random.Random(3))
    assert _keys(hnr) == _keys(run_hnr(**common, init_strategy="random", rng=random.Random(3)))
    assert hnr.decisions[0].startswith("init(random)")
    assert any("neighbor" in decision for decision in hnr.decisions[1:])

    hnr_2 = run_hnr_2(
        **common,
        init_strategy="implementation_aware",
        min_quality_delta=0.05,
        min_iterations_wo_improvement=2,
        rng=random.Random(4),
    )
    assert hnr_2.strategy == "hnr_2"
    assert _keys(hnr_2) == _keys(run_hnr_2(
        **common,
        init_strategy="implementation_aware",
        min_quality_delta=0.05,
        min_iterations_wo_improvement=2,
        rng=random.Random(4),
    ))

    bayesian = run_bayesian(
        **common,
        init_strategy="random",
        pool_size=2,
        beta=0.5,
        rng=random.Random(5),
    )
    assert _keys(bayesian) == _keys(run_bayesian(
        **common, init_strategy="random", pool_size=2, beta=0.5, rng=random.Random(5)
    ))
    assert any(decision.startswith("acquisition") for decision in bayesian.decisions)


def test_hnr_requires_an_initial_assignment():
    with pytest.raises(ValueError, match="init_budget"):
        run_hnr(
            budget=2,
            evaluate_fn=_score,
            space=_space(),
            init_budget=0,
            rng=random.Random(0),
        )


def test_strategy_names_dispatch():
    space = _space()
    run = run_strategy(
        "exhaustive",
        budget=1,
        evaluate_fn=_score,
        space=space,
        rng=random.Random(0),
    )
    assert run.strategy == "exhaustive"
    assert len(run.history) == 1
    with pytest.raises(ValueError, match="Unknown search strategy"):
        run_strategy("llm", budget=1, evaluate_fn=_score, space=space, rng=random.Random(0))
