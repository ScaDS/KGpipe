import pytest

@pytest.mark.skip(reason="Not implemented yet")
def test_remove_empty_rdf_literals():
    pass

@pytest.mark.skip(reason="Not implemented yet")
def test_remove_inconsistent_rdf_triples():
    pass

# -- literal_datatype_repair ---------------------------------------------------

from rdflib import XSD, Graph, Literal, URIRef  # noqa: E402

from kgpipe_tasks.cleaning.datatype_repair import repair_graph, repair_literal  # noqa: E402

DATE, NAME, COUNT = "http://ex.org/birthDate", "http://ex.org/birthPlace", "http://ex.org/employees"
RANGES = {DATE: str(XSD.date), NAME: str(XSD.string), COUNT: str(XSD.nonNegativeInteger)}
S = URIRef("http://ex.org/s")


@pytest.mark.parametrize("literal, expected", [
    (Literal("1893-08-17", datatype=XSD.string), Literal("1893-08-17", datatype=XSD.date)),
    (Literal("1893-08-17"), Literal("1893-08-17", datatype=XSD.date)),
    (Literal("17.08.1893", datatype=XSD.date), Literal("1893-08-17", datatype=XSD.date)),
    (Literal("17 August 1893"), Literal("1893-08-17", datatype=XSD.date)),
    (Literal("August 17, 1893"), Literal("1893-08-17", datatype=XSD.date)),
    (Literal("someday", datatype=XSD.date), None),
])
def test_repair_literal_dates(literal, expected):
    assert repair_literal(literal, str(XSD.date)) == expected


def test_repair_literal_numbers_and_strings():
    assert repair_literal(Literal("1,200"), str(XSD.nonNegativeInteger)) == Literal("1200", datatype=XSD.nonNegativeInteger)
    assert repair_literal(Literal("-3"), str(XSD.nonNegativeInteger)) is None
    assert repair_literal(Literal("1.6E7"), str(XSD.double)) == Literal("16000000.0", datatype=XSD.double)
    assert repair_literal(Literal("Leipzig", datatype=XSD.date), str(XSD.string)) == Literal("Leipzig")


def test_repair_graph_leaves_well_formed_literals_alone():
    g = Graph()
    g.add((S, URIRef(DATE), Literal("1893-08-17", datatype=XSD.date)))
    g.add((S, URIRef(NAME), Literal("Leipzig")))
    g.add((S, URIRef(NAME), Literal("Leipzig", lang="de")))
    g.add((S, URIRef("http://ex.org/other"), Literal("x", datatype=XSD.date)))  # no range: untouched
    out, changes = repair_graph(g, RANGES)
    assert set(out) == set(g) and changes == []


def test_repair_graph_policies_for_unparsable_literals():
    g = Graph()
    g.add((S, URIRef(DATE), Literal("17.08.1893", datatype=XSD.date)))
    g.add((S, URIRef(DATE), Literal("someday")))
    kept, changes = repair_graph(g, RANGES)
    assert (S, URIRef(DATE), Literal("1893-08-17", datatype=XSD.date)) in kept
    assert (S, URIRef(DATE), Literal("someday")) in kept
    assert sorted(c["action"] for c in changes) == ["kept_unparsable", "repaired"]
    dropped, changes = repair_graph(g, RANGES, unparsable="drop")
    assert len(dropped) == 1 and sorted(c["action"] for c in changes) == ["dropped", "repaired"]
