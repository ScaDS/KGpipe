"""Reference metrics of the legacy evaluator (deprecated, see ScaDS/KGpipe#42).

Each test writes its own inputs in the current formats: tab-separated reference
files with headers, and a plan whose step outputs are absolute paths.
"""

import json
from pathlib import Path

import pytest

from kgpipe.common import KG, DataFormat
from kgpipe.common.model.pipeline import KgPipePlan
from kgpipe.datasets.multipart_multisource import SourceMeta, VerifiedLinks
from kgpipe.evaluation.aspects.reference import ReferenceConfig
from kgpipe.evaluation.writer import render_metric_as_table
from kgpipe.test.util import get_test_data_path, get_test_kg

SHOW_DETAILS = True

config = ReferenceConfig(name="test reference config")

RESOURCE = "http://kg.org/resource/"
SOURCE = "http://kg.org/rdf_1/"
LABEL = "<http://www.w3.org/2000/01/rdf-schema#label>"


def _stage_kg(tmp_path: Path, output_format: DataFormat, output: Path) -> KG:
    """A result KG whose plan has one step writing ``output``."""
    result = tmp_path / "result.nt"
    result.write_text(f'<{RESOURCE}a> {LABEL} "Alpha" .\n<{RESOURCE}b> {LABEL} "Beta" .\n')
    kg = KG(id="stage", name="stage", path=result, format=DataFormat.RDF_NTRIPLES)
    kg.plan = KgPipePlan(steps=[{
        "task": "step",
        "input": [],
        "output": [{"path": output, "format": output_format.value}],
    }])
    return kg


def _er_kg(tmp_path: Path, matches: list) -> KG:
    er_json = tmp_path / "matches.er.json"
    er_json.write_text(json.dumps({"matches": [
        {"id_1": left, "id_2": right, "score": score, "id_type": kind}
        for left, right, score, kind in matches
    ]}))
    return _stage_kg(tmp_path, DataFormat.ER_JSON, er_json)


# =============================================================================
# Test Integration
# =============================================================================

@pytest.mark.skip(reason="Not implemented yet")
def test_reference_kg_entity_alignment():
    """
    uses paris on both and then replaces the ids of target with the ids of reference
    then checks if the entities are the same
    TODO: case tp, fp, tn, fn for entities and relations
    """
    from kgpipe.evaluation.aspects.reference import ER_EntityMatchMetric
    metric = ER_EntityMatchMetric()
    report = metric.compute(get_test_kg("inc/reference_1.nt"), config=config)
    render_metric_as_table(report, show_details=SHOW_DETAILS)
    pass

@pytest.mark.skip(reason="Not implemented yet")
def test_reference_kg_entity_alignment_with_paris():
    """
    uses paris on both and then replaces the ids of target with the ids of reference
    then checks if the entities are the same
    TODO: case tp, fp, tn, fn for entities and relations
    """
    pass

@pytest.mark.skip(reason="Not implemented yet")
def test_reference_kg_entity_alignment_with_text_embedding():
    # EntityOverlapMetric
    # TODO: check llm4rml code
    pass

# @pytest.mark.skip(reason="Not implemented yet")
# def test_reference_kg_entity_alignment_with_llm():
#     """
#     LLM
#     Prompt
#     """
#     pass

# @pytest.mark.skip(reason="Not implemented yet")
# def test_reference_triple_alignment():
#     """
#     TODO: move to kgpipe.evaluation.aspects.reference
#     TODO: case tp, fp, tn, fn for entities and relations
#     """
#     # 1 load reference kg
#     reference_kg = get_test_kg("inc/reference_1.nt")
#     # 2 load target kg
#     target_kg = get_test_kg("inc/rdf_0.nt")
#     # 3 align triples (exact match)
#     reference_set = get_triples(reference_kg.get_graph())
#     target_set = get_triples(target_kg.get_graph())
#     # 4 evaluate
#     print("reference set", len(reference_set))
#     print("target set", len(target_set))
#     print("intersection", len(reference_set & target_set))

@pytest.mark.skip(reason="Not implemented yet")
def test_reference_triple_alignment_with_paris():
    pass

@pytest.mark.skip(reason="Not implemented yet")
def test_reference_triple_alignment_with_text_embedding():
    # TODO: check llm4rml code
    pass

@pytest.mark.skip(reason="Not implemented yet")
def test_entity_type_derivation():
    pass

# =============================================================================
# Task Entity/Relation Matches
# =============================================================================

def test_entity_match_task_quality(tmp_path: Path):
    """One right match, one wrong match, one expected entity without a match."""
    from kgpipe.evaluation.aspects.reference import ER_EntityMatchMetric

    truth = tmp_path / "verified_matches.tsv"
    truth.write_text("".join(
        f"rdf_1\tseed\t{SOURCE}{name}\t{RESOURCE}{name}\tFilm\n" for name in ("a", "b", "c")
    ))
    kg = _er_kg(tmp_path, [
        (f"{SOURCE}a", f"{RESOURCE}a", 0.9, "entity"),
        (f"{SOURCE}x", f"{RESOURCE}b", 0.9, "entity"),
    ])

    report = ER_EntityMatchMetric().compute(kg, config=config.model_copy(
        update={"GT_MATCHES": truth, "GT_MATCHES_TARGET_DATASET": "rdf_1"}))
    render_metric_as_table(report, show_details=SHOW_DETAILS)

    assert report.details == {
        "true_seed_match_cnt": 1, "false_seed_match_cnt": 1, "false_missing_seed_match_cnt": 1}
    assert report.value == pytest.approx(0.5)


def test_relation_match_task_quality(tmp_path: Path):
    """Relations match on their local name. Matches below the threshold do not count."""
    from kgpipe.evaluation.aspects.reference import ER_RelationMatchMetric

    kg = _er_kg(tmp_path, [
        (f"{SOURCE}name", "http://kg.org/ontology/name", 0.9, "relation"),
        (f"{SOURCE}title", "http://kg.org/ontology/runtime", 0.9, "relation"),
        (f"{SOURCE}low", "http://kg.org/ontology/other", 0.1, "relation"),
    ])

    report = ER_RelationMatchMetric().compute(kg, config=config)

    assert report.details["true_relation_match_cnt"] == 1
    assert report.details["false_relation_match_cnt"] == 1


# =============================================================================
# Task Entity and Relation Linking
# =============================================================================

def test_entity_link_task_quality(tmp_path: Path):
    from kgpipe.evaluation.aspects.reference import TE_ExpectedEntityLinkMetric

    links = tmp_path / "verified_links.csv"
    links.write_text(
        "doc_id\tentity_id\tentity_type\tdataset\n"
        f"d1\t{RESOURCE}a\tFilm\tx\n"
        f"d2\t{RESOURCE}b\tFilm\tx\n"
    )
    te_dir = tmp_path / "links.te.json"
    te_dir.mkdir()
    for doc, mapping in (("d1", f"{RESOURCE}a"), ("d2", f"{RESOURCE}wrong")):
        (te_dir / f"{doc}.json").write_text(json.dumps(
            {"links": [{"span": doc, "mapping": mapping, "link_type": "entity", "score": 0.9}]}))
    meta = SourceMeta(root=tmp_path, links=VerifiedLinks(file=links))

    report = TE_ExpectedEntityLinkMetric().compute(
        _stage_kg(tmp_path, DataFormat.TE_JSON, te_dir),
        config=config.model_copy(update={"source_meta": meta}))

    assert report.value == 1
    assert report.details["false_missing_link_cnt"] == 1
    assert report.normalized_score == pytest.approx(0.5)


@pytest.mark.skip(reason="Not implemented")
def test_relation_link_task_quality():
    from kgpipe.evaluation.aspects.reference import TE_ExpectedRelationLinkMetric
    TE_ExpectedRelationLinkMetric()


# =============================================================================
# Source Integration (depends on source metadata, requires traceability)
# =============================================================================

def test_source_entity_coverage(tmp_path: Path):
    from kgpipe.evaluation.aspects.reference import SourceEntityCoverageMetric

    verified = tmp_path / "verified_entities.csv"
    verified.write_text(
        "dataset\tentity_id\tentity_label\tentity_type\n"
        f"x\t{RESOURCE}a\tAlpha\tFilm\n"
        f"x\t{RESOURCE}z\tZeta\tFilm\n"
    )

    report = SourceEntityCoverageMetric().compute(
        _er_kg(tmp_path, []),
        config=config.model_copy(update={"VERIFIED_SOURCE_ENTITIES": verified}))

    assert report.details["overlapping_entities_count"] == 1
    assert report.value == pytest.approx(0.5)
