"""Search strategies over a configuration space.

The control flow matches the parameter-search experiments: random draws
without replacement, implementation-aware initialization, restricted
neighborhood search (QGNS), hierarchical neighborhood refinement (HNR and
HNR-2), and a distance-weighted Bayesian step. ``evaluate_fn`` scores one
candidate and returns a float. Higher is better.

HNR and HNR-2 ignore ``rho`` and keep exploration at 0. The LLM proposer
stays in ``experiments/param-opti`` and is not one of these strategies.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, List, Literal, Optional, Sequence, Set, Tuple

from kgpipe.common.model.configuration import ConfigurationProfile, ParameterBinding
from kgpipe.generation.space import (
    Candidate,
    ConfigurationSpace,
    candidate_snapshot,
    enumerate_candidates,
    enumerate_task_combinations,
    legacy_snapshot_key,
    sample_candidate,
    sample_for_combo,
)

EvaluateFn = Callable[[Candidate], float]
StrategyName = Literal[
    "exhaustive",
    "random",
    "implementation_aware",
    "qgns",
    "hnr",
    "hnr_2",
    "bayesian",
]
InitStrategy = Literal["random", "implementation_aware"]

STRATEGIES: Tuple[StrategyName, ...] = (
    "exhaustive",
    "random",
    "implementation_aware",
    "qgns",
    "hnr",
    "hnr_2",
    "bayesian",
)


@dataclass
class SearchRun:
    """Scores in the order the strategy evaluated them."""

    strategy: str
    history: List[Tuple[float, Candidate]]
    budget: int
    decisions: List[str]


def candidate_key(candidate: Candidate) -> str:
    """In-memory identity of a candidate. Equal assignments share one key."""
    return legacy_snapshot_key(candidate_snapshot(candidate))


def _empty(strategy: str, budget: int) -> SearchRun:
    return SearchRun(strategy=strategy, history=[], budget=budget, decisions=[])


def _top_k(history: Sequence[Tuple[float, Candidate]], k: int) -> List[Tuple[float, Candidate]]:
    ranked = sorted(history, key=lambda item: item[0], reverse=True)
    return ranked[: max(1, min(k, len(ranked)))]


def _replace_binding(anchor: Candidate, task_name: str, param_name: str, value: Any) -> Candidate:
    profiles = dict(anchor.profiles)
    profile = profiles[task_name]
    bindings: List[ParameterBinding] = []
    parts: List[str] = []
    for current in profile.bindings:
        chosen = value if current.parameter.name == param_name else current.value
        bindings.append(ParameterBinding(parameter=current.parameter, value=chosen))
        parts.append(f"{current.parameter.name}={chosen}")
    profiles[task_name] = ConfigurationProfile(
        name=f"{task_name}_" + ",".join(parts),
        definition=profile.definition,
        bindings=bindings,
    )
    return Candidate(list(anchor.task_keys), list(anchor.tasks), profiles)


def _parameter_neighbors(space: ConfigurationSpace, anchor: Candidate) -> List[Candidate]:
    neighbors: List[Candidate] = []
    for key, task in zip(anchor.task_keys, anchor.tasks):
        profile = anchor.profiles.get(task.name)
        if profile is None:
            continue
        entry = space.by_key[key]
        for binding in profile.bindings:
            domain = entry.domain.get(binding.parameter.name)
            if not isinstance(domain, list):
                continue
            for value in domain:
                if value == binding.value:
                    continue
                neighbors.append(_replace_binding(anchor, task.name, binding.parameter.name, value))
    return neighbors


def _implementation_neighbors(
    space: ConfigurationSpace,
    anchor: Candidate,
    rng: random.Random,
) -> List[Candidate]:
    neighbors: List[Candidate] = []
    for combo in enumerate_task_combinations(space):
        if len(combo) != len(anchor.task_keys):
            continue
        if sum(left != right for left, right in zip(anchor.task_keys, combo)) != 1:
            continue
        neighbors.append(sample_for_combo(
            space,
            combo,
            rng,
            template_keys=anchor.task_keys,
            template_profiles=anchor.profiles,
        ))
    return neighbors


def neighbors_at_distance_one(
    space: ConfigurationSpace,
    anchor: Candidate,
    rng: random.Random,
) -> List[Candidate]:
    """Parameter edits and single-task swaps, in that order, without duplicates."""
    seen: Set[str] = set()
    neighbors: List[Candidate] = []
    for candidate in (
        _parameter_neighbors(space, anchor) + _implementation_neighbors(space, anchor, rng)
    ):
        key = candidate_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        neighbors.append(candidate)
    return neighbors


def _restricted_implementation_neighbors(
    space: ConfigurationSpace,
    anchor: Candidate,
    rng: random.Random,
    *,
    index: int,
) -> List[Candidate]:
    if index < 0 or index >= len(anchor.task_keys):
        return []
    neighbors: List[Candidate] = []
    for combo in enumerate_task_combinations(space):
        if len(combo) != len(anchor.task_keys):
            continue
        if any(i != index and combo[i] != anchor.task_keys[i] for i in range(len(anchor.task_keys))):
            continue
        if combo[index] == anchor.task_keys[index]:
            continue
        neighbors.append(sample_for_combo(
            space,
            combo,
            rng,
            template_keys=anchor.task_keys,
            template_profiles=anchor.profiles,
        ))
    return neighbors


def _restricted_parameter_neighbors(
    space: ConfigurationSpace,
    anchor: Candidate,
    *,
    index: int,
) -> List[Candidate]:
    if index < 0 or index >= len(anchor.tasks) or index >= len(anchor.task_keys):
        return []
    task = anchor.tasks[index]
    entry = space.by_key[anchor.task_keys[index]]
    profile = anchor.profiles.get(task.name)
    if profile is None:
        return []
    neighbors: List[Candidate] = []
    for binding in profile.bindings:
        domain = entry.domain.get(binding.parameter.name)
        if not isinstance(domain, list):
            continue
        for value in domain:
            if value == binding.value:
                continue
            neighbors.append(_replace_binding(anchor, task.name, binding.parameter.name, value))
    return neighbors


def sample_unevaluated(
    space: ConfigurationSpace,
    rng: random.Random,
    evaluated: Set[str],
    *,
    max_attempts: int = 500,
) -> Candidate:
    for _ in range(max_attempts):
        candidate = sample_candidate(space, rng)
        if candidate_key(candidate) not in evaluated:
            return candidate
    raise RuntimeError("Failed to sample an unevaluated configuration")


def _remember(candidate: Candidate, seen: Set[str]) -> bool:
    key = candidate_key(candidate)
    if key in seen:
        return False
    seen.add(key)
    return True


def random_initialization(
    space: ConfigurationSpace,
    *,
    budget: int,
    rng: random.Random,
) -> List[Candidate]:
    """Sample ``budget`` distinct candidates."""
    if budget <= 0:
        return []
    chosen: List[Candidate] = []
    seen: Set[str] = set()
    attempts = 0
    max_attempts = max(1000, budget * 200)
    while len(chosen) < budget and attempts < max_attempts:
        attempts += 1
        candidate = sample_candidate(space, rng)
        if _remember(candidate, seen):
            chosen.append(candidate)
    if len(chosen) < budget:
        raise RuntimeError(
            f"Failed to sample {budget} unique initial configs (got {len(chosen)})."
        )
    return chosen


def implementation_aware_initialization(
    space: ConfigurationSpace,
    *,
    budget: int,
    y: int,
    rng: random.Random,
) -> List[Candidate]:
    """Cover task combinations first, with ``y`` parameter samples each."""
    if budget <= 0:
        return []
    if y <= 0:
        raise ValueError("y must be >= 1")
    combos = enumerate_task_combinations(space)
    if not combos:
        raise ValueError("No valid implementation assignments found.")
    max_combos = max(1, budget // y)
    selected: Sequence[Sequence[str]] = combos
    if len(combos) > max_combos:
        selected = rng.sample(list(combos), k=max_combos)

    chosen: List[Candidate] = []
    seen: Set[str] = set()
    for combo in selected:
        added = 0
        attempts = 0
        max_attempts = max(100, y * 50)
        while added < y and len(chosen) < budget and attempts < max_attempts:
            attempts += 1
            candidate = sample_for_combo(space, combo, rng)
            if _remember(candidate, seen):
                chosen.append(candidate)
                added += 1
        if len(chosen) >= budget:
            break

    attempts = 0
    max_attempts = max(1000, max(1, budget - len(chosen)) * 200)
    while len(chosen) < budget and attempts < max_attempts:
        attempts += 1
        candidate = sample_candidate(space, rng)
        if _remember(candidate, seen):
            chosen.append(candidate)
    if len(chosen) < budget:
        raise RuntimeError(
            f"Failed to generate {budget} unique initial configs (got {len(chosen)}). "
            f"The search space has {len(combos)} implementation assignment(s)."
        )
    return chosen


def _distance(left: Candidate, right: Candidate) -> float:
    if candidate_key(left) == candidate_key(right):
        return 0.0
    distance = float(sum(a != b for a, b in zip(left.task_keys, right.task_keys)))
    if len(left.task_keys) != len(right.task_keys):
        distance += abs(len(left.task_keys) - len(right.task_keys))

    def values(candidate: Candidate) -> dict[tuple[str, str], Any]:
        found: dict[tuple[str, str], Any] = {}
        for task in candidate.tasks:
            profile = candidate.profiles.get(task.name)
            if profile is None:
                continue
            for binding in profile.bindings:
                found[(task.name, binding.parameter.name)] = binding.value
        return found

    left_values = values(left)
    right_values = values(right)
    for key in set(left_values) | set(right_values):
        if left_values.get(key) != right_values.get(key):
            distance += 1.0
    return distance


def _predict(candidate: Candidate, history: Sequence[Tuple[float, Candidate]]) -> Tuple[float, float]:
    weights: List[float] = []
    scores: List[float] = []
    for score, observed in history:
        distance = _distance(candidate, observed)
        if distance == 0.0:
            return score, 0.0
        weights.append(math.exp(-distance))
        scores.append(score)
    if not weights:
        return 0.75, 1.0
    total = sum(weights)
    mean = sum(score * weight for score, weight in zip(scores, weights)) / total
    return mean, 1.0 / (1.0 + total)


def _evaluate_new(
    candidate: Candidate,
    evaluate_fn: EvaluateFn,
    history: List[Tuple[float, Candidate]],
    decisions: List[str],
    evaluated: Set[str],
    decision: str,
) -> None:
    key = candidate_key(candidate)
    score = evaluate_fn(candidate)
    history.append((score, candidate))
    evaluated.add(key)
    decisions.append(decision)


def run_exhaustive(
    *,
    budget: int,
    evaluate_fn: EvaluateFn,
    space: ConfigurationSpace,
    rng: Optional[random.Random] = None,
) -> SearchRun:
    """Walk assignments in enumeration order. ``rng`` is unused."""
    del rng
    if budget <= 0:
        return _empty("exhaustive", budget)
    configs = enumerate_candidates(space)
    if not configs:
        raise ValueError("Search space has no assignments.")
    if budget > len(configs):
        raise ValueError(
            f"budget={budget} exceeds exhaustive search space size ({len(configs)})"
        )
    history: List[Tuple[float, Candidate]] = []
    decisions: List[str] = []
    for candidate in configs[:budget]:
        history.append((evaluate_fn(candidate), candidate))
        decisions.append("enumerate")
    return SearchRun("exhaustive", history, budget, decisions)


def run_random(
    *,
    budget: int,
    evaluate_fn: EvaluateFn,
    space: ConfigurationSpace,
    rng: Optional[random.Random] = None,
) -> SearchRun:
    """Uniform sample of the exhaustive assignment list, without replacement."""
    draw = rng or random.Random()
    if budget <= 0:
        return _empty("random", budget)
    configs = enumerate_candidates(space)
    if not configs:
        raise ValueError("Search space has no assignments.")
    if budget > len(configs):
        raise ValueError(
            f"budget={budget} exceeds exhaustive search space size ({len(configs)})"
        )
    history: List[Tuple[float, Candidate]] = []
    decisions: List[str] = []
    for candidate in draw.sample(configs, k=budget):
        history.append((evaluate_fn(candidate), candidate))
        decisions.append("sample")
    return SearchRun("random", history, budget, decisions)


def run_implementation_aware(
    *,
    budget: int,
    evaluate_fn: EvaluateFn,
    space: ConfigurationSpace,
    y: int = 1,
    rng: Optional[random.Random] = None,
) -> SearchRun:
    """Evaluate an implementation-aware initial set, then fill from the space."""
    if budget <= 0:
        return _empty("implementation_aware", budget)
    draw = rng or random.Random()
    history: List[Tuple[float, Candidate]] = []
    decisions: List[str] = []
    evaluated: Set[str] = set()
    initial = implementation_aware_initialization(space, budget=budget, y=y, rng=draw)
    for candidate in initial:
        if len(history) >= budget:
            break
        key = candidate_key(candidate)
        if key in evaluated:
            continue
        _evaluate_new(
            candidate, evaluate_fn, history, decisions, evaluated, "init(implementation_aware)"
        )
    while len(history) < budget:
        candidate = sample_unevaluated(space, draw, evaluated)
        _evaluate_new(candidate, evaluate_fn, history, decisions, evaluated, "sample")
    return SearchRun("implementation_aware", history, budget, decisions)


def _initialize(
    space: ConfigurationSpace,
    *,
    budget: int,
    init_budget: int,
    init_strategy: str,
    y: int,
    rng: random.Random,
    evaluate_fn: EvaluateFn,
    history: List[Tuple[float, Candidate]],
    decisions: List[str],
    evaluated: Set[str],
) -> None:
    if init_budget <= 0 or budget <= 0:
        return
    count = min(init_budget, budget)
    if init_strategy == "implementation_aware":
        initial = implementation_aware_initialization(space, budget=count, y=y, rng=rng)
        label = "implementation_aware"
    else:
        initial = random_initialization(space, budget=count, rng=rng)
        label = "random"
    for candidate in initial:
        key = candidate_key(candidate)
        if key in evaluated:
            continue
        _evaluate_new(candidate, evaluate_fn, history, decisions, evaluated, f"init({label})")
        if len(history) >= budget:
            return


def run_qgns(
    *,
    budget: int,
    evaluate_fn: EvaluateFn,
    space: ConfigurationSpace,
    init_budget: int = 0,
    init_strategy: InitStrategy = "random",
    y: int = 1,
    k: int = 3,
    rho: float = 0.2,
    rng: Optional[random.Random] = None,
) -> SearchRun:
    """Restricted neighborhood search around the current top-k."""
    if budget <= 0:
        return _empty("qgns", budget)
    draw = rng or random.Random()
    history: List[Tuple[float, Candidate]] = []
    decisions: List[str] = []
    evaluated: Set[str] = set()
    label: InitStrategy = "implementation_aware" if init_strategy == "implementation_aware" else "random"
    _initialize(
        space,
        budget=budget,
        init_budget=init_budget,
        init_strategy=label,
        y=y,
        rng=draw,
        evaluate_fn=evaluate_fn,
        history=history,
        decisions=decisions,
        evaluated=evaluated,
    )
    while len(history) < budget:
        if not history or draw.random() < rho:
            candidate = sample_unevaluated(space, draw, evaluated)
            decision = "explore"
        else:
            anchors = _top_k(history, k)
            draw.shuffle(anchors)
            candidate = None
            decision = "explore(fallback)"
            for anchor_score, anchor in anchors:
                neighborhood = neighbors_at_distance_one(space, anchor, draw)
                unevaluated = [
                    item for item in neighborhood if candidate_key(item) not in evaluated
                ]
                if not unevaluated:
                    continue
                candidate = draw.choice(unevaluated)
                decision = f"neighborhood(anchor_score={anchor_score:.4f})"
                break
            if candidate is None:
                candidate = sample_unevaluated(space, draw, evaluated)
        _evaluate_new(candidate, evaluate_fn, history, decisions, evaluated, decision)
    return SearchRun("qgns", history, budget, decisions)


def _pick_hnr_neighbor(
    space: ConfigurationSpace,
    anchor: Candidate,
    rng: random.Random,
    evaluated: Set[str],
    *,
    index: int,
) -> Tuple[Candidate, str]:
    task_neighbors = _restricted_implementation_neighbors(space, anchor, rng, index=index)
    task_candidates = [item for item in task_neighbors if candidate_key(item) not in evaluated]
    if task_candidates:
        return rng.choice(task_candidates), f"task_neighbor(idx={index})"
    param_neighbors = _restricted_parameter_neighbors(space, anchor, index=index)
    param_candidates = [item for item in param_neighbors if candidate_key(item) not in evaluated]
    if param_candidates:
        return rng.choice(param_candidates), f"param_neighbor(idx={index})"
    return (
        sample_unevaluated(space, rng, evaluated),
        f"explore(fallback,idx={index})",
    )


def run_hnr(
    *,
    budget: int,
    evaluate_fn: EvaluateFn,
    space: ConfigurationSpace,
    init_budget: int,
    init_strategy: InitStrategy = "implementation_aware",
    y: int = 1,
    rho: float = 0.0,
    rng: Optional[random.Random] = None,
) -> SearchRun:
    """Sweep one task index at a time, starting from the current best.

    ``rho`` is forced to 0. The argument is accepted so callers can pass the
    same settings they pass to QGNS.
    """
    del rho
    if budget <= 0:
        return _empty("hnr", budget)
    if init_budget <= 0:
        raise ValueError("HNR requires init_budget > 0")
    draw = rng or random.Random()
    history: List[Tuple[float, Candidate]] = []
    decisions: List[str] = []
    evaluated: Set[str] = set()
    label: InitStrategy = "random" if init_strategy == "random" else "implementation_aware"
    _initialize(
        space,
        budget=budget,
        init_budget=init_budget,
        init_strategy=label,
        y=y,
        rng=draw,
        evaluate_fn=evaluate_fn,
        history=history,
        decisions=decisions,
        evaluated=evaluated,
    )
    if len(history) >= budget:
        return SearchRun("hnr", history, budget, decisions)
    best_score, best = max(history, key=lambda item: item[0])
    while len(history) < budget:
        improved = False
        for index in range(len(best.tasks)):
            if len(history) >= budget:
                break
            # The experiment forces rho to 0 and still draws random() < rho.
            # The draw never explores, but it advances the generator.
            draw.random()
            candidate, decision = _pick_hnr_neighbor(
                space, best, draw, evaluated, index=index
            )
            _evaluate_new(candidate, evaluate_fn, history, decisions, evaluated, decision)
            score = history[-1][0]
            if score > best_score:
                best_score, best = score, candidate
                improved = True
        if not improved and len(history) < budget:
            draw.random()
    return SearchRun("hnr", history, budget, decisions)


def run_hnr_2(
    *,
    budget: int,
    evaluate_fn: EvaluateFn,
    space: ConfigurationSpace,
    init_budget: int,
    init_strategy: InitStrategy = "implementation_aware",
    y: int = 1,
    rho: float = 0.0,
    min_quality_delta: float = 0.05,
    min_iterations_wo_improvement: int = 2,
    rng: Optional[random.Random] = None,
) -> SearchRun:
    """HNR that stays on a task until improvements fall under ``min_quality_delta``.

    ``rho`` is forced to 0.
    """
    del rho
    if budget <= 0:
        return _empty("hnr_2", budget)
    if init_budget <= 0:
        raise ValueError("HNR requires init_budget > 0")
    draw = rng or random.Random()
    history: List[Tuple[float, Candidate]] = []
    decisions: List[str] = []
    evaluated: Set[str] = set()
    label: InitStrategy = "random" if init_strategy == "random" else "implementation_aware"
    _initialize(
        space,
        budget=budget,
        init_budget=init_budget,
        init_strategy=label,
        y=y,
        rng=draw,
        evaluate_fn=evaluate_fn,
        history=history,
        decisions=decisions,
        evaluated=evaluated,
    )
    if len(history) >= budget:
        return SearchRun("hnr_2", history, budget, decisions)

    best_score, best = max(history, key=lambda item: item[0])
    current_task_index = 0
    iterations_wo_improvement = 0
    while len(history) < budget:
        candidate, decision = _pick_hnr_neighbor(
            space, best, draw, evaluated, index=current_task_index
        )
        _evaluate_new(candidate, evaluate_fn, history, decisions, evaluated, decision)
        score = history[-1][0]
        quality_delta = score - best_score
        improved = score > best_score
        if improved:
            best_score, best = score, candidate
        if quality_delta < min_quality_delta:
            iterations_wo_improvement += 1
        else:
            iterations_wo_improvement = 0
        if iterations_wo_improvement >= min_iterations_wo_improvement:
            if current_task_index < len(best.tasks):
                current_task_index += 1
                iterations_wo_improvement = 0
        if not improved and len(history) < budget:
            # Same unused draw as the experiment's random() < rho after rho is forced to 0.
            draw.random()
    return SearchRun("hnr_2", history, budget, decisions)


def run_bayesian(
    *,
    budget: int,
    evaluate_fn: EvaluateFn,
    space: ConfigurationSpace,
    init_budget: int = 3,
    init_strategy: InitStrategy = "random",
    y: int = 1,
    pool_size: int = 32,
    beta: float = 0.5,
    rng: Optional[random.Random] = None,
) -> SearchRun:
    """Pick the next candidate by a distance-weighted acquisition score."""
    if budget <= 0:
        return _empty("bayesian", budget)
    draw = rng or random.Random()
    history: List[Tuple[float, Candidate]] = []
    decisions: List[str] = []
    evaluated: Set[str] = set()
    label: InitStrategy = "implementation_aware" if init_strategy == "implementation_aware" else "random"
    _initialize(
        space,
        budget=budget,
        init_budget=init_budget,
        init_strategy=label,
        y=y,
        rng=draw,
        evaluate_fn=evaluate_fn,
        history=history,
        decisions=decisions,
        evaluated=evaluated,
    )
    while len(history) < budget:
        pool = [
            sample_unevaluated(space, draw, evaluated)
            for _ in range(pool_size)
        ]
        best_candidate = pool[0]
        best_acq = float("-inf")
        best_pred = 0.0
        best_unc = 0.0
        for candidate in pool:
            mean, uncertainty = _predict(candidate, history)
            acquisition = mean + beta * uncertainty
            if acquisition > best_acq:
                best_acq = acquisition
                best_candidate = candidate
                best_pred = mean
                best_unc = uncertainty
        _evaluate_new(
            best_candidate,
            evaluate_fn,
            history,
            decisions,
            evaluated,
            f"acquisition(pred={best_pred:.4f},unc={best_unc:.4f},a={best_acq:.4f})",
        )
    return SearchRun("bayesian", history, budget, decisions)


def run_strategy(
    strategy: str,
    *,
    budget: int,
    evaluate_fn: EvaluateFn,
    space: ConfigurationSpace,
    rng: random.Random,
    init_budget: int = 0,
    init_strategy: InitStrategy = "implementation_aware",
    y: int = 1,
    k: int = 3,
    rho: float = 0.2,
    pool_size: int = 32,
    beta: float = 0.5,
    min_quality_delta: float = 0.05,
    min_iterations_wo_improvement: int = 2,
) -> SearchRun:
    """Run one named strategy. ``evaluate_fn`` is called once per trial."""
    if strategy == "exhaustive":
        return run_exhaustive(budget=budget, evaluate_fn=evaluate_fn, space=space, rng=rng)
    if strategy == "random":
        return run_random(budget=budget, evaluate_fn=evaluate_fn, space=space, rng=rng)
    if strategy == "implementation_aware":
        return run_implementation_aware(
            budget=budget, evaluate_fn=evaluate_fn, space=space, y=y, rng=rng
        )
    if strategy == "qgns":
        return run_qgns(
            budget=budget,
            evaluate_fn=evaluate_fn,
            space=space,
            init_budget=init_budget,
            init_strategy=init_strategy,
            y=y,
            k=k,
            rho=rho,
            rng=rng,
        )
    if strategy == "hnr":
        return run_hnr(
            budget=budget,
            evaluate_fn=evaluate_fn,
            space=space,
            init_budget=init_budget,
            init_strategy=init_strategy,
            y=y,
            rho=rho,
            rng=rng,
        )
    if strategy == "hnr_2":
        return run_hnr_2(
            budget=budget,
            evaluate_fn=evaluate_fn,
            space=space,
            init_budget=init_budget,
            init_strategy=init_strategy,
            y=y,
            rho=rho,
            min_quality_delta=min_quality_delta,
            min_iterations_wo_improvement=min_iterations_wo_improvement,
            rng=rng,
        )
    if strategy == "bayesian":
        return run_bayesian(
            budget=budget,
            evaluate_fn=evaluate_fn,
            space=space,
            init_budget=init_budget,
            init_strategy=init_strategy,
            y=y,
            pool_size=pool_size,
            beta=beta,
            rng=rng,
        )
    known = ", ".join(STRATEGIES)
    raise ValueError(f"Unknown search strategy {strategy!r}. Known: {known}.")
