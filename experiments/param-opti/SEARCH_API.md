# Reproducing this experiment with the KGpipe search API

This package is still the paper reproduction. `src/experiment.py` proposes a config, runs the pipeline, scores it, and writes the result JSON. The supported search interface is now `kgpipe.generation.strategies.run_strategy` and `kgpipe.Search`. This note is the starting point for moving the experiment onto that interface. That move is separate work.

The general `Search` contract is in [docs/parameters.md](../../docs/parameters.md). The paper settings, dataset, and results commit are in [PAPER_BASELINE.md](PAPER_BASELINE.md).

## Which call to use

`run_strategy` scores one candidate and returns. It does not execute tasks. Use it to replay a published run from the eval cache.

`Search.run` builds each candidate, executes it with `Pipeline.run`, then calls `objective(candidate, outcome)`. Use it when the search should write an optimization report and the tasks should actually run. An objective that only reads the cache still runs the pipeline first. A cache replay that must not start Paris, matchers, or text extractors belongs on `run_strategy`.

`kgpipe search` is the command-line form of `Search` for one catalog. It accepts `--parameter` and `--domain`. It has no argument for `RDF_SEARCH_SPACE` or `TEXT_SEARCH_SPACE`, because those spaces also change which task runs. The paper sweep is a `ConfigurationSpace`, so it is a Python call.

The LLM proposer stays in this package (`--strategy llm`, `KGPipe_SEARCH_LLM_*`). It is not a `run_strategy` name and it is not a `kgpipe search` strategy.

## Paper settings

These are the values recorded for `rdf-search-results_rank_custom` and `text-search-results_rank_custom`. Pass them explicitly. `Search` and `kgpipe search` default HNR-2 to `min_quality_delta=0.05` and `min_iterations_wo_improvement=2`. `experiment.py` defaults those two flags to `0.01` and `3`, and that is what the published sweep used.

| Setting | Value |
|---------|--------|
| Strategies | `random`, `implementation_aware`, `qgns`, `hnr`, `hnr_2`, `bayesian` |
| Rank | `custom` |
| Budget / init budget | `20` / `1` |
| Init strategy | `implementation_aware` |
| `y` / `k` / `rho` | `1` / `3` / `0.2` |
| Bayesian `pool_size` / `beta` | `32` / `0.5` |
| HNR-2 `min_quality_delta` | `0.01` |
| HNR-2 `min_iterations_wo_improvement` | `3` |
| Seeds | `0, 1, 2, 3, 4, 5, 6, 7, 42, 1337` |

`rho` is the QGNS exploration probability. HNR and HNR-2 force exploration to 0 and still draw `random()` where the experiment compared that draw with `rho`. The draw never explores. It keeps the generator on the same path as `src/kgpipe_search/strategies/strategies.py`. Leave those draws in place.

A finished HNR-2 run in this package is labeled `hnr`. `run_strategy` and `Search` label it `hnr_2`. Compare decisions, config hashes, and scores.

## Score from the eval cache

Published pipeline outputs for this machine are the JSON cache, not the `.nt` graphs:

```text
data/kgpipe-experiment-results/parameter_search/rdf/*.eval.json
data/kgpipe-experiment-results/parameter_search/text/*.eval.json
```

The file name, without `.eval.json`, is the SHA-256 of `json.dumps(snapshot, sort_keys=True)` for the snapshot `{"task_keys": [...], "profiles": {...}}`. `legacy_config_hash(candidate_snapshot(candidate))` is that digest. `plan.fingerprint` is a different identity.

`experiment.py` does not optimize the stored `final_score`. It re-ranks the measurements with `aggregate_from_cached_evaluation` and `get_aggregation_config("custom")`. Use that score. A missing eval is `0.0` in the experiment, which is also the score of a failed run. For a replay, return `0.0` and do not execute the pipeline.

Run the snippet from the repo root so the cache path resolves. `uv run` is the Python entry point. `PYTHONPATH` has to include this package because the search space and the ranking still live here.

```bash
cd <repo>
PYTHONPATH=experiments/param-opti/src uv run python replay.py
```

```python
import json
import random
from pathlib import Path

from kgpipe.generation.space import (
    ConfigurationSpace,
    candidate_snapshot,
    legacy_config_hash,
)
from kgpipe.generation.strategies import run_strategy
from kgpipe_search.definitions import (
    RDF_PIPELINE_LAYOUT,
    RDF_SEARCH_SPACE,
    task_dict,
)
from kgpipe_search.evaluation import aggregate_from_cached_evaluation
from kgpipe_search.ranking_conf import get_aggregation_config

CACHE = Path("data/kgpipe-experiment-results/parameter_search/rdf")
AGGREGATION = get_aggregation_config("custom")


def load_scores(cache: Path) -> dict[str, float]:
    scores = {}
    for path in cache.glob("*.eval.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        digest = path.name[: -len(".eval.json")]
        scores[digest] = float(
            aggregate_from_cached_evaluation(payload, AGGREGATION).final_score
        )
    return scores


SCORES = load_scores(CACHE)


def evaluate(candidate) -> float:
    digest = legacy_config_hash(candidate_snapshot(candidate))
    return SCORES.get(digest, 0.0)


space = ConfigurationSpace.from_legacy(
    RDF_SEARCH_SPACE,
    RDF_PIPELINE_LAYOUT,
    task_dict,
)
run = run_strategy(
    "hnr_2",
    budget=20,
    evaluate_fn=evaluate,
    space=space,
    rng=random.Random(0),
    init_budget=1,
    init_strategy="implementation_aware",
    y=1,
    k=3,
    rho=0.2,
    pool_size=32,
    beta=0.5,
    min_quality_delta=0.01,
    min_iterations_wo_improvement=3,
)

best_score, best = max(run.history, key=lambda item: item[0])
print(run.strategy, best_score, legacy_config_hash(candidate_snapshot(best)))
for decision, (score, candidate) in zip(run.decisions, run.history):
    print(decision, f"{score:.6f}", legacy_config_hash(candidate_snapshot(candidate))[:12])
```

The text sweep is the same call with `TEXT_SEARCH_SPACE`, `TEXT_PIPELINE_LAYOUT`, and `parameter_search/text`. Regenerating a missing text eval is the expensive path. The RDF cache is the one to check first.

Seed 0, HNR-2, custom rank, from that RDF cache, has best score `0.7712140467593951`. The same recipe matched the published histories for all six strategies and all ten seeds: the same decisions, config hashes, and scores as `parameter_search/rdf-search-results_rank_custom/init_1_budget_20_seed_<seed>/`. Read those JSON files from disk. Do not write a new results file into that tree.

## Run the tasks with Search

`Search` takes the same space and the same settings. `rank` is stored on the report. The number comes from `objective(candidate, outcome)`.

`run` plans the template pipeline before the first trial, so that pipeline needs a source, a seed, and a result, and its own tasks have to connect. The RDF tasks declare extra ports (`kg`, match files), so a one-task template built from `task_dict` does not plan from a source and a seed alone. Each trial then replaces that template with the candidate's tasks. Those are the live objects on the `ConfigurationSpace`. Wiring them, the ontology environment, and the task temp directory is what `src/experiment.py` and `src/execute.py` already do. Leave that there until the migration.

```python
from kgpipe import Search
from kgpipe.generation.space import candidate_snapshot, legacy_config_hash


def objective(candidate, outcome) -> float:
    digest = legacy_config_hash(candidate_snapshot(candidate))
    if digest in SCORES:
        return SCORES[digest]
    if outcome.status not in {"success", "skipped"}:
        return 0.0
    # A successful uncached run is scored like experiment.py:
    # aggregate_from_cached_evaluation on the new measurements.
    raise NotImplementedError(digest)


result = Search(
    pipeline,  # a pipeline that already plans: source, seed, result, data_dir
    space=space,
    strategy="hnr_2",
    budget=20,
    seed=0,
    init_budget=1,
    init_strategy="implementation_aware",
    objective=objective,
    rank="custom",
    y=1,
    k=3,
    rho=0.2,
    pool_size=32,
    beta=0.5,
    min_quality_delta=0.01,
    min_iterations_wo_improvement=3,
).run()
print(result.best.score, result.best.config_hash, result.report_path)
```

A candidate workspace is `<data-dir>/candidates/<config-hash>/`. The search report is `kind: optimization` under `<data-dir>/runs/<attempt-id>/`.

`experiment.py` still owns the dataset paths and the results JSON schema (`search_history`, `cache_hits`, `best_score`). Point a live run at a new output directory. The published cache under `data/kgpipe-experiment-results/` is a read-only input to the replay above.

## What a later migration would replace

`src/experiment.py` calls `kgpipe_search.search`, which calls `src/kgpipe_search/strategies/strategies.py`. Those strategies already sample through `kgpipe.generation.space`. The decision loop now also lives in `kgpipe.generation.strategies`, and it matches this package on the RDF cache.

A migration can keep the space tables in `src/kgpipe_search/definitions.py`, build `ConfigurationSpace.from_legacy(...)`, and call `run_strategy` or `Search` with the settings in the table above. The objective stays `aggregate_from_cached_evaluation` with the selected rank. Execution, evaluation, and the results JSON can stay in this package until that work is done. The LLM proposer stays here either way.
