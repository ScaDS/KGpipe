# MovieKG (KGpipe pipelines)

This directory contains **MovieKG pipeline definitions and execution helpers** for running incremental KG construction
pipelines with KGpipe.

Evaluation of the produced KGs is now handled in the **KGI-Bench** repository (Movie benchmark). See:
- [KGI-Bench](https://github.com/ScaDS/KGI-Bench)
- [KGI-Bench-Movie](https://github.com/ScaDS/KGI-Bench/tree/main/benchmarks/kgi-bench-movie)
- [KGI-Bench/docs/cli.md](https://scads.github.io/KGI-Bench/#cli) (includes `kgibench evaluate --benchmark movie ...`)

## What’s in here

- **Pipeline catalog**: `pipeline.conf` (`kgpipe.pipeline/v1`). Reference entries declare source, seed, and result ports.
- **Baseline**: `baseline.sh` plans `rdf_base`, `json_base`, and `text_base` with `kgpipe plan`.
- **Historical runners**: `src/moviekg/pipelines/` still drives the full three-split runs through pytest.
- **Environment templates**: `env`, `docker_env` (copy to `.env` / `docker.env` for local configuration)

Versions for this catalog: KGpipe 0.7.0, schema `kgpipe.pipeline/v1`, execution reports `kgpipe.execution/v1`, dataset [10.5281/zenodo.17246357](https://doi.org/10.5281/zenodo.17246357).

## Baseline (no dataset, no task execution)

From the repository root:

```bash
bash experiments/moviekg/baseline.sh
```

The same target from this directory is `make baseline`. Each command is `kgpipe plan` on one reference pipeline. A planned run prints the task order, port refs, parameter values, and fingerprint. The three fingerprints are:

| Pipeline | Fingerprint |
|---|---|
| `rdf_base` | `c2fea218d6a2fa997c0a7f5701a24cc80379d79ebd697de801b471bf9f943427` |
| `json_base` | `a7f611fc801f607691e680feab87952e97a7dbc65a3fb9fad4eb2183bbd7d6bc` |
| `text_base` | `6c78a7eac8a22773335ee6cdb89ffa56c0c569096461157ff56d83ac075de517` |

`rdf_base` sets `entity_matching_threshold` to 0.99. `json_base` and `text_base` leave the task defaults in place: Paris 0.9, fusion 0.5. `rdf_alt` keeps the historical cutoffs 0.5 and 0.1.

## One stage against the dataset

Run the commands from the repository root. `--input`, `--seed`, `--result`, `--output`, and `--ontology` resolve against `experiments/moviekg/pipeline.conf`, so those paths are relative to `experiments/moviekg`. `ONTOLOGY_PATH` is opened as written. Download the dataset with `make download-datasets` from `experiments/moviekg` first. `fusion_first_value` and `type_inference_ontology_simple` read `ONTOLOGY_PATH`; `--ontology`, when given, takes precedence over it.

Stage 1 reads the split 0 seed and the split 1 source, which is the same pairing the historical runner uses. JSON and text sources are directories. The seed is N-Triples for every format.

```bash
export ONTOLOGY_PATH="$PWD/experiments/moviekg/data/datasets/film_100/ontology.ttl"

uv run kgpipe exec experiments/moviekg/pipeline.conf rdf_base \
  --package kgpipe_tasks \
  --input data/datasets/film_100/split_1/sources/rdf/data.nt \
  --seed data/datasets/film_100/split_0/kg/seed/data.nt \
  --ontology data/datasets/film_100/ontology.ttl \
  --result data/results/small/rdf_base/stage_1/result.nt \
  --output data/results/small/rdf_base/stage_1
```

JSON and text use the same seed and result layout. Swap the pipeline name and the source:

```bash
# json_base
--input data/datasets/film_100/split_1/sources/json/data

# text_base
--input data/datasets/film_100/split_1/sources/text/data
```

Stage 2 uses the stage 1 result as the seed and `split_2` as the source. Stage 3 uses the stage 2 result and `split_3`. `--dry-run` prints the plan and does not run tasks.

LLM entries still record `LLM_MODEL: gpt-5-mini` in the catalog. Those tasks read `DEFAULT_LLM_MODEL_NAME`, so set it for the process:

```bash
DEFAULT_LLM_MODEL_NAME=gpt-5-mini uv run kgpipe exec experiments/moviekg/pipeline.conf text_llm \
  --package kgpipe_tasks --package kgpipe_llm.tasks \
  --input data/datasets/film_100/split_1/sources/text/data \
  --seed data/datasets/film_100/split_0/kg/seed/data.nt \
  --result data/results/small/text_llm/stage_1/result.nt \
  --output data/results/small/text_llm/stage_1
```

## Historical full runs

`make pipelines` still runs every non-LLM variant for three splits through pytest. `make pipelines-llm` runs the LLM variants. Per-pipeline pytest targets remain in the `Makefile` (`make test-rdf-base`, `make test-json-base`, `make test-msp-all`).

## KGI-Bench handoff

`kgpipe exec` writes the KG where `--result` points. With the paths above, that file is `experiments/moviekg/data/results/small/<pipeline>/stage_<n>/result.nt`. KGI-Bench's movie preset loads `stage_*/result.nt` when `result_eval.nt` is absent:

```bash
kgibench evaluate experiments/moviekg/data/results/small/rdf_base \
  --benchmark movie \
  --bench-data experiments/moviekg/data/datasets/film_100
```

The attempt directory next to that file is the difference from the pytest runner:

| | `kgpipe exec` | historical pytest runner |
|---|---|---|
| KG | `stage_<n>/result.nt` | `stage_<n>/result.nt` |
| Plan | `stage_<n>/runs/<attempt-id>/plan.json` | `stage_<n>/exec-plan.json` |
| Report | `stage_<n>/runs/<attempt-id>/report.json` (`kgpipe.execution/v1`), plus `summary.txt` and `artifacts.json` | `stage_<n>/exec-report.json` |
| Intermediates | files in `stage_<n>/` | `stage_<n>/tmp/` |

`kgibench evaluate` reads the KG and the dataset. It does not read `exec-report.json`. Pointing `--result` at `stage_<n>/result.nt` keeps that handoff. This pipeline run does not write `result_eval.nt`.

## Running pipelines (Docker workflow)

This uses the `Makefile` targets to build images + start services and run pipelines inside Docker.

```bash
cp docker_env docker.env
make setup_docker
make run_docker_small
```

> Note: LLM pipelines are typically disabled by default in Docker orchestration; enable them by adding the
> `pipelines-llm` step to the orchestration script used in your setup.

## Dataset overview (high level)

The on-disk layout is `kgpipe.datasets.multipart_multisource`. ODIBEL writes it and KGI-Bench reads it through `load_dataset`. See [Datasets](../../docs/datasets.md).

- Dataset release: `https://doi.org/10.5281/zenodo.17246357`
- Sizes: `small` (100 films), `medium` (1k), `large` (10k)
- Formats per split: RDF, JSON, TEXT (incremental splits with seed/reference/source)

## Directory structure

### Input structure (example)

```
├── film_100
│   ├── entities
│   │   └── master_entities.csv
│   ├── ontology.ttl -> ../movie-ontology.ttl
│   ├── split_0
│   │   ├── index
│   │   │   └── entities.csv
│   │   ├── kg
│   │   │   ├── reference
│   │   │   │   ├── data/
│   │   │   │   ├── data_agg.nt
│   │   │   │   ├── data.nt
│   │   │   │   └── meta/
│   │   │   └── seed
│   │   │       ├── data/
│   │   │       ├── data.nt
│   │   │       └── meta/
│   │   └── sources
│   │       ├── json
│   │       │   ├── data/
│   │       │   └── meta/
│   │       ├── rdf
│   │       │   ├── data/
│   │       │   ├── data.nt
│   │       │   └── meta/
│   │       └── text
│   │           ├── data/
│   │           └── meta/
│   ├── split_1[... trunc]
├── film_1k[... trunc]
```

### Output structure (example)

`kgpipe exec` writes one stage under `data/results/<size>/<pipeline>/stage_<n>/`:

```
├── small
│   ├── rdf_base
│   │   ├── stage_1
│   │   │   ├── result.nt
│   │   │   ├── runs/<attempt-id>/
│   │   │   │   ├── plan.json
│   │   │   │   ├── report.json
│   │   │   │   ├── summary.txt
│   │   │   │   └── artifacts.json
│   │   │   └── <task files>
│   │   └── stage_2
│   ├── json_base
│   └── text_base
```

The historical pytest runner still writes `exec-plan.json`, `exec-report.json`, and `tmp/` in the same stage directory. Both leave `result.nt` where KGI-Bench looks for it.
