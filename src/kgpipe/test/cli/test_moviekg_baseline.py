"""Plan the MovieKG reference baselines through the public CLI.

The commands match ``experiments/moviekg/baseline.sh``. They resolve the
catalog and do not execute tasks.
"""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from kgpipe.cli.main import cli

REPO = Path(__file__).resolve().parents[4]
CATALOG = REPO / "experiments" / "moviekg" / "pipeline.conf"

# Fingerprints of the resolved plans. Paths are not part of the digest, so
# these stay put when the same candidate is planned in another directory.
FINGERPRINTS = {
    "rdf_base": "c2fea218d6a2fa997c0a7f5701a24cc80379d79ebd697de801b471bf9f943427",
    "json_base": "a7f611fc801f607691e680feab87952e97a7dbc65a3fb9fad4eb2183bbd7d6bc",
    "text_base": "6c78a7eac8a22773335ee6cdb89ffa56c0c569096461157ff56d83ac075de517",
}

TASKS = {
    "rdf_base": [
        "paris_entity_matching",
        "paris_exchange",
        "fusion_first_value",
        "type_inference_ontology_simple",
    ],
    "json_base": [
        "construct_rdf_from_json3",
        "paris_entity_matching",
        "paris_exchange",
        "fusion_first_value",
        "type_inference_ontology_simple",
    ],
    "text_base": [
        "corenlp_openie_extraction",
        "corenlp_exchange",
        "label_alias_embedding_rl",
        "dbpedia_spotlight_ner_nel",
        "dbpedia_spotlight_exchange",
        "aggregate3_te_json",
        "construct_rdf_from_te_json_mappings_only",
        "paris_entity_matching",
        "paris_exchange",
        "fusion_first_value",
        "type_inference_ontology_simple",
    ],
}

SOURCE_FILES = {
    "rdf_base": "source.nt",
    "json_base": "source.json",
    "text_base": "source.txt",
    "rdf_alt": "source.nt",
}

SOURCE_FORMAT = {
    "rdf_base": "nt",
    "json_base": "json",
    "text_base": "txt",
    "rdf_alt": "nt",
}


def _plan(name: str):
    source_name = SOURCE_FILES[name]
    return CliRunner().invoke(
        cli,
        [
            "plan",
            str(CATALOG),
            name,
            "--package",
            "kgpipe_tasks",
            "--format",
            "json",
            "--input",
            f"/tmp/kgpipe-moviekg-{source_name}",
            "--seed",
            "/tmp/kgpipe-moviekg-seed.nt",
            "--result",
            f"/tmp/kgpipe-moviekg-{name}/result.nt",
            "--output",
            f"/tmp/kgpipe-moviekg-{name}",
        ],
    )


def _payload(name: str) -> dict:
    result = _plan(name)
    assert result.exit_code == 0, result.stderr or result.stdout
    assert result.stdout.strip().startswith("{"), result.stdout
    return json.loads(result.stdout)


def test_reference_baselines_keep_an_ntriples_seed_and_historical_tasks():
    for name, tasks in TASKS.items():
        payload = _payload(name)
        assert payload["command"] == "plan"
        assert payload["status"] == "planned"
        assert payload["name"] == name
        assert payload["source"]["format"] == SOURCE_FORMAT[name]
        assert payload["seed"]["format"] == "nt"
        assert payload["result"]["format"] == "nt"
        assert payload["fingerprint"] == FINGERPRINTS[name]
        assert [step["task"] for step in payload["steps"]] == tasks


def test_plan_status_goes_to_stderr():
    result = _plan("rdf_base")
    assert result.exit_code == 0, result.output
    assert "plan: rdf_base planned" in result.stderr


def test_json_and_text_keep_task_default_thresholds():
    for name in ("json_base", "text_base"):
        by_id = {step["id"]: step for step in _payload(name)["steps"]}
        assert by_id["paris_entity_matching"]["parameters"]["entity_matching_threshold"] == 0.9
        assert by_id["fusion_first_value"]["parameters"]["entity_matching_threshold"] == 0.5


def test_rdf_alt_keeps_historical_thresholds():
    payload = _payload("rdf_alt")
    fusion = next(step for step in payload["steps"] if step["task"] == "fusion_first_value")
    assert fusion["parameters"]["entity_matching_threshold"] == 0.5
    assert fusion["parameters"]["relation_matching_threshold"] == 0.1
    assert payload["seed"]["format"] == "nt"
