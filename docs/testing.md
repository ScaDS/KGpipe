# Testing

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync --locked --extra dev
```

## Core regression suite

```bash
uv run --locked --extra dev pytest
```

This is what CI runs on every pull request and every push to `main`
([`test.yml`](https://github.com/ScaDS/KGpipe/blob/main/.github/workflows/test.yml)).
It needs no Docker daemon, external service, API credential, dataset, model
download or GPU, and takes about half a minute.

It collects the tests under `src/` and `experiments/examples/src/` and leaves
out those with an integration marker. CI adds a coverage summary:

```bash
uv run --locked --extra dev pytest --cov --cov-report=term:skip-covered -rs
```

`-rs` lists the skipped tests with their reasons. Most are placeholders for
metrics or tasks that are not implemented yet.

### What the core suite does to your environment

[`conftest.py`](https://github.com/ScaDS/KGpipe/blob/main/conftest.py) makes a
core test behave the same on a laptop and in CI:

- the system graph is `memory://`, so nothing is written to a configured server;
- `.env` files are not loaded;
- variables such as `ONTOLOGY_PATH`, `EMBEDDER`, `OPENAI_API_KEY` and
  `LLM_ENDPOINT_URL` are unset (set what a test needs with `monkeypatch`);
- `DOCKER_HOST` points nowhere, and connections to non-local addresses fail.

A file `~/.kgconf/kgpipe.yaml` is still read for settings that no environment
variable overrides.

## Selecting tests

```bash
uv run pytest src/kgpipe/test/generation                       # a directory
uv run pytest src/kgpipe/test/e2e/test_smoke_pipeline.py       # a module
uv run pytest src/kgpipe/test/cli/test_run.py -k dry_run       # by name
uv run pytest -m "" path/to/test_file.py::test_name            # including marked tests
```

A marked test is deselected even when you name it. `-m ""` turns that off.

## Integration tests

| Marker | Needs | Command |
| --- | --- | --- |
| `docker` | Docker daemon | `uv run --locked --extra dev pytest -m docker src/kgpipe/test/execution` |
| `ml` | `ml` extra; downloads models on first use | `uv run --locked --extra dev --extra ml --extra cpu pytest -m ml` |
| `services` | network or a running service | `uv run --locked --extra dev pytest -m services` |
| `llm` | LLM endpoint or token; may cost money | `uv run --locked --extra dev pytest -m llm` |

A selected test is skipped when Docker, the ML stack or an LLM setting is missing.

**Docker.** `src/kgpipe/test/execution` pulls only `alpine:3.20`. The Swarm test
also needs `docker swarm init`. The other `docker` tests (`pytest -m docker`)
run tool images that are not published with KGpipe and fail without them; see
[Dependencies and containers](containers.md).

**Services.** The DBpedia Spotlight test reads `DBPEDIA_ANNOTATE_URL`, the
Falcon test expects a server on `localhost:5000`, and one tokenizer test lets
`tiktoken` download its encoding.

**LLM.** Export the variables (`LLM_ENDPOINT_URL`, `OPENAI_API_KEY`, ...). To
load them from `.env` instead, set `PYTHON_DOTENV_DISABLED=0`.

The `docker` and `ml` jobs of `test.yml` can be started by hand from the Actions
tab (*Run workflow*, `integration`).

## Research and experiment validation

Code under `experiments/`, apart from the examples, reproduces or explores
published results. It is not part of the regression suite, and the isolation
above does not apply to it.

**Parameter search** (`experiments/param-opti`):

```bash
uv run --locked --extra dev --extra ml --extra cpu pytest experiments/param-opti/src
```

Tests of the published configuration snapshots are skipped unless
[kgpipe-experiment-results](https://github.com/Vehnem/kgpipe-experiment-results)
is cloned to `data/kgpipe-experiment-results`. `-m docker` runs the tests that
execute sampled pipelines with the PARIS images.

**MovieKG** (`experiments/moviekg`): the historical runners are pytest modules
started through the `Makefile`; they need the datasets, tool images and `.env`
described in [Reproduce MovieKG](reproduce.md). The core suite only checks that
the reference pipelines in `pipeline.conf` load and plan with unchanged
fingerprints (`src/kgpipe/test/cli/test_moviekg_baseline.py`). It does not
execute them or check benchmark results.

## Smoke pipeline

`experiments/examples/smoke.yaml` is the smallest pipeline that runs real tasks:
a label matcher followed by `fusion_first_value`.

```bash
uv run kgpipe exec experiments/examples/smoke.yaml \
  --module-path experiments/examples/src/kgpipe_examples/smoke_tasks.py \
  --ontology data/smoke/ontology.ttl
```

`--ontology` is relative to the catalog directory, as other paths are. An
exported `ONTOLOGY_PATH` works too and is opened as written.

Output goes to `experiments/examples/output/smoke/`. Running it again reuses
existing files; add `--force` to execute the tasks again.
`src/kgpipe/test/e2e/test_smoke_pipeline.py` runs the same definition through
the Python API and the CLI, including failing runs.

## Adding tests

- Put the test in the `test/` directory of the package it covers, with a file
  name that describes the subject.
- Write files to `tmp_path`. Build small fixtures in the test, or add them to a
  `test_data/` directory. No absolute or home-directory paths.
- Mark a test `docker`, `ml`, `services` or `llm` only if it cannot run without
  that. Unknown markers are errors.
- Assert on content (triples, values, report fields) rather than file sizes.
- `src/kgpipe/test/test_data/legacy_snapshots/` pins the hashes of published
  results. Do not regenerate those files to make a test pass.

## Known limitations

- MovieKG execution, the tool images and benchmark scores are not tested in CI.
- LLM and external-service tests run only when you select them.
- `experiments/moviekg/src/moviekg/datasets/test_evaluate_film_data.py` imports
  a module that moved to KGI-Bench and does not run.
- `experiments/param-opti/.../test_execution_docker.py` is skipped because
  `kgpipe_search/mounts.py` was never committed.
- Importing KGpipe with the `memory://` system graph prints
  `Error creating system graph: Unsupported schema: memory` to stderr before
  falling back to the in-memory backend. It is harmless.
- `range` and `domain` metrics report violations only for classes declared
  disjoint; the tests reflect that behaviour.
