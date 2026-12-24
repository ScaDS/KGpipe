"""Semantic metrics of the legacy evaluator (deprecated, see ScaDS/KGpipe#42).

The fixtures carry their schema inline, so the KG graph is also its ontology.
Metrics catch some errors and report them in ``details``; the tests assert the
counts so that such a failure does not pass as a zero.
"""

from pathlib import Path

import pytest

from kgpipe.common import KG, DataFormat
from kgpipe.evaluation.aspects.semantic import (
    DisjointDomainMetric,
    IncorrectDatatypeFormatMetric,
    IncorrectDatatypeMetric,
    IncorrectRelationCardinalityMetric,
    IncorrectRelationDirectionMetric,
    IncorrectRelationDomainMetric,
    IncorrectRelationRangeMetric,
    OntologyClassCoverageMetric,
    OntologyNamespaceCoverageMetric,
    OntologyPropertyCoverageMetric,
    OntologyRelationCoverageMetric,
    ReasoningMetric,
    SemanticConfig,
)
from kgpipe.test.util import get_test_kg

CONFIG = SemanticConfig(name="test")


def _with_inline_ontology(kg: KG) -> KG:
    kg.set_ontology_graph(kg.get_graph())
    return kg


def _compute(metric, fixture: str):
    return metric.compute(_with_inline_ontology(get_test_kg(f"consistency/{fixture}")), config=CONFIG)


@pytest.mark.parametrize(
    "metric_type, fixture, value, normalized_score",
    [
        (DisjointDomainMetric, "inconsistent.ttl", 1, 2 / 3),
        (IncorrectDatatypeMetric, "incorrect_datatype.ttl", 1, 0.0),
        (IncorrectRelationCardinalityMetric, "incorrect_cardinality.ttl", 1, 0.9),
        (IncorrectRelationDirectionMetric, "incorrect_relation_direction.ttl", 1, 0.0),
        (OntologyClassCoverageMetric, "ontology_coverage.ttl", 1, 0.5),
        (OntologyRelationCoverageMetric, "ontology_coverage.ttl", 1, 0.5),
    ],
)
def test_metric_on_fixture(metric_type, fixture, value, normalized_score):
    result = _compute(metric_type(), fixture)

    assert result.value == value
    assert result.normalized_score == pytest.approx(normalized_score)
    assert "error" not in result.details
    assert result.metric.name == result.name
    assert result.kg.path.name == fixture


def test_datatype_format_counts_an_invalid_date():
    result = _compute(IncorrectDatatypeFormatMetric(), "incorrect_datatype_format.ttl")

    assert result.details == {"incorrect_datatype": 1, "correct_datatype": 0}
    assert result.value == 1
    assert result.normalized_score == 0.0


# Range and domain checks add the declared type to each node before testing it,
# so they report a violation only when the node's class is disjoint with it.
DISJOINT_SCHEMA = """
@prefix ex: <http://example.org#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:Person a owl:Class ; owl:disjointWith ex:Building .
ex:Building a owl:Class ; owl:disjointWith ex:Person, ex:Animal .
ex:Animal a owl:Class ; owl:disjointWith ex:Building .

ex:hasPet a owl:ObjectProperty ; rdfs:domain ex:Person ; rdfs:range ex:Animal .

ex:Alice a ex:Person .
ex:Fido a ex:Animal .
ex:House a ex:Building .
"""


@pytest.mark.parametrize(
    "metric_type, triple",
    [
        (IncorrectRelationRangeMetric, "ex:Alice ex:hasPet ex:House ."),
        (IncorrectRelationDomainMetric, "ex:House ex:hasPet ex:Fido ."),
    ],
)
def test_range_and_domain_count_a_disjoint_class(metric_type, triple, tmp_path: Path):
    path = tmp_path / "kg.ttl"
    path.write_text(f"{DISJOINT_SCHEMA}ex:Alice ex:hasPet ex:Fido .\n{triple}\n", encoding="utf-8")
    kg = _with_inline_ontology(KG(id="t", name="t", path=path, format=DataFormat.RDF_TTL))

    result = metric_type().compute(kg, config=CONFIG)

    assert result.value == 1
    assert result.normalized_score == pytest.approx(0.5)


@pytest.mark.docker
def test_reasoning():
    """Needs the ``kgt/pellet`` image."""
    report = ReasoningMetric().compute(get_test_kg("consistency/inconsistent.rdf"), config=CONFIG)

    assert report.value == 0.0


@pytest.mark.skip(reason="Not implemented yet")
def test_property_coverage():
    _compute(OntologyPropertyCoverageMetric(), "ontology_coverage.ttl")


@pytest.mark.skip(reason="Not implemented yet")
def test_namespace_coverage():
    _compute(OntologyNamespaceCoverageMetric(), "ontology_coverage.ttl")
