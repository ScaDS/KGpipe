import json
import os
import tempfile
from pathlib import Path

import pytest
from rdflib import OWL, RDF, RDFS, Graph, Literal, URIRef

from kgpipe.common import Data, DataFormat
from kgpipe_tasks.entity_resolution.entity_match import label_based_entity_linker
from kgpipe_tasks.entity_resolution.fusion.preference import fusion_first_value, select_first_value
from kgpipe_tasks.entity_resolution.fusion.union import (
    fusion_union_rdf,
    union_matched_rdf,
    union_matched_rdf_combined,
)
from kgpipe_tasks.entity_resolution.matcher.jedai_tab_matcher import pyjedai_entity_matching
from kgpipe_tasks.entity_resolution.matcher.paris_rdf_matcher import paris_entity_matching

from . import get_test_data_path

# === PARIS ===
@pytest.mark.docker
def test_paris_entity_matching():
    source_rdf_path = get_test_data_path("rdf/source.nt")
    target_rdf_path = get_test_data_path("rdf/target.nt")

    output_dir = tempfile.mkdtemp()

    data_source_rdf = Data(source_rdf_path, DataFormat.RDF_NTRIPLES)
    data_target_rdf = Data(target_rdf_path, DataFormat.RDF_NTRIPLES)
    data_output = Data(output_dir, DataFormat.PARIS_CSV)

    report = paris_entity_matching.run(
        [data_source_rdf, data_target_rdf], 
        [data_output], 
        stable_files_override=True
    )

    assert report.status == "success"

    files = [os.path.join(output_dir, f) for f in os.listdir(output_dir)]

    empty_files = [f for f in files if os.path.getsize(f) == 0]
    assert len(empty_files) == 67
    assert len(files) == 84
    print(json.dumps(report.__dict__, indent=4, default=str))

    # TODO delete output file/dir (requires correct permissions)
    #   we can use another docker call to delete the file/dir

# === PYJEDAI ===
@pytest.mark.docker
def test_pyjedai_entity_matching():
    source_csv_path = get_test_data_path("csv/source.csv")
    target_csv_path = get_test_data_path("csv/target.csv")
    output_file = tempfile.NamedTemporaryFile(delete=False, suffix=".er.json")

    data_source_csv = Data(source_csv_path, DataFormat.CSV)
    data_target_csv = Data(target_csv_path, DataFormat.CSV)
    data_output = Data(output_file.name, DataFormat.ER_JSON)

    report = pyjedai_entity_matching.run(
        [data_source_csv, data_target_csv],
        [data_output],
        stable_files_override=True
    )

    assert report.status == "success"

    # TODO
    expected_content = {
    "matches": [
        {
            "id_1": "itemA",
            "id_2": "book1",
            "score": 0.468671603211667,
            "id_type": "entity"
        },
        {
            "id_1": "itemB",
            "id_2": "book2",
            "score": 0.868770796713726,
            "id_type": "entity"
        },
        {
            "id_1": "itemC",
            "id_2": "book3",
            "score": 0.45403544832634846,
            "id_type": "entity"
        }
    ],
    "blocks": [],
    "clusters": []
    }

    actual_content = ""
    with open(output_file.name, 'r', encoding='utf-8') as f:
        actual_content = json.load(f)

    assert actual_content == expected_content

    with open(output_file.name, 'r') as f:
        print(f.read())
    print(json.dumps(report.__dict__, indent=4, default=str))

    # TODO delete output file/dir (requires correct permissions)
    #   we can use another docker call to delete the file/dir


# === FUSION ===
# A seed KG and one source in the namespaces the fusion tasks expect.
SEED = "http://kg.org/resource/"
SRC = "http://kg.org/rdf/"
ONTO = "http://kg.org/ontology/"

ONTOLOGY = f"""
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix : <{ONTO}> .

:Film a owl:Class ; rdfs:label "Film" .
:runtime a owl:DatatypeProperty, owl:FunctionalProperty ;
    rdfs:domain :Film ; rdfs:range xsd:integer ; rdfs:label "runtime" .
:genre a owl:DatatypeProperty ; rdfs:domain :Film ; rdfs:range xsd:string ; rdfs:label "genre" .
"""


def _nt(path: Path, triples) -> Data:
    graph = Graph()
    for triple in triples:
        graph.add(triple)
    graph.serialize(path, format="nt", encoding="utf-8")
    return Data(path, DataFormat.RDF_NTRIPLES)


def _matches(path: Path, *matches) -> Data:
    path.write_text(json.dumps({"matches": [
        {"id_1": left, "id_2": right, "score": score, "id_type": "entity"}
        for left, right, score in matches
    ]}))
    return Data(path, DataFormat.ER_JSON)


def _run(task, inputs, tmp_path: Path) -> Graph:
    out = tmp_path / "out.nt"
    report = task.run(inputs, [Data(out, DataFormat.RDF_NTRIPLES)], stable_files_override=True)
    assert report.status == "success", report.error
    return Graph().parse(out, format="nt")


def _term(base: str, name: str) -> URIRef:
    return URIRef(base + name)


@pytest.fixture
def films(tmp_path: Path):
    runtime, genre = _term(ONTO, "runtime"), _term(ONTO, "genre")
    seed = _nt(tmp_path / "seed.nt", [
        (_term(SEED, "f1"), RDF.type, _term(ONTO, "Film")),
        (_term(SEED, "f1"), RDFS.label, Literal("Alpha")),
        (_term(SEED, "f1"), runtime, Literal(90)),
        (_term(SEED, "f1"), genre, Literal("drama")),
    ])
    source = _nt(tmp_path / "source.nt", [
        (_term(SRC, "a"), RDF.type, _term(ONTO, "Film")),
        (_term(SRC, "a"), RDFS.label, Literal("Alpha (film)")),
        (_term(SRC, "a"), runtime, Literal(95)),
        (_term(SRC, "a"), genre, Literal("crime")),
        (_term(SRC, "a"), _term(ONTO, "notInOntology"), Literal("x")),
        (_term(SRC, "b"), RDF.type, _term(ONTO, "Film")),
        (_term(SRC, "b"), RDFS.label, Literal("Beta")),
        (_term(SRC, "b"), runtime, Literal(100)),
    ])
    return seed, source


@pytest.fixture
def ontology(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "ontology.ttl"
    path.write_text(ONTOLOGY)
    monkeypatch.setenv("ONTOLOGY_PATH", str(path))


def test_fusion_union_rdf_keeps_every_triple(films, tmp_path: Path):
    seed, source = films

    merged = _run(fusion_union_rdf, [source, seed], tmp_path)

    expected = Graph().parse(source.path, format="nt") + Graph().parse(seed.path, format="nt")
    assert set(merged) == set(expected)


def test_union_matched_rdf_rewrites_matched_subjects(films, tmp_path: Path):
    seed, source = films
    matches = _matches(tmp_path / "m.er.json", (SRC + "a", SEED + "f1", 0.9))

    merged = _run(union_matched_rdf, [source, seed, matches], tmp_path)

    subjects = set(merged.subjects())
    assert subjects == {_term(SEED, "f1"), _term(SRC, "b")}
    assert set(merged.objects(_term(SEED, "f1"), _term(ONTO, "genre"))) == {Literal("drama"), Literal("crime")}


def test_union_matched_rdf_combined_uses_both_match_files(films, tmp_path: Path):
    seed, source = films
    first = _matches(tmp_path / "m1.er.json", (SRC + "a", SEED + "f1", 0.9))
    second = _matches(tmp_path / "m2.er.json", (SRC + "b", SEED + "f2", 0.9))

    merged = _run(union_matched_rdf_combined, [source, seed, first, second], tmp_path)

    assert set(merged.subjects()) == {_term(SEED, "f1"), _term(SEED, "f2")}


def test_fusion_first_value_keeps_seed_values_and_adds_new_entities(films, ontology, tmp_path: Path):
    seed, source = films
    matches = _matches(
        tmp_path / "m.er.json",
        (SRC + "a", SEED + "f1", 0.9),
        (SRC + "b", SEED + "f1", 0.2),  # below the 0.5 default, ignored
    )

    fused = _run(fusion_first_value, [source, seed, matches], tmp_path)

    f1, new = _term(SEED, "f1"), _term(SRC, "b")
    assert set(fused.subjects()) == {f1, new}
    # functional properties: the seed value wins
    assert list(fused.objects(f1, _term(ONTO, "runtime"))) == [Literal(90)]
    assert list(fused.objects(f1, RDFS.label)) == [Literal("Alpha")]
    # other properties accumulate, and unknown predicates are dropped
    assert set(fused.objects(f1, _term(ONTO, "genre"))) == {Literal("drama"), Literal("crime")}
    assert (None, _term(ONTO, "notInOntology"), None) not in fused
    assert fused.value(new, _term(ONTO, "runtime")) == Literal(100)

    provenance = Graph().parse(str(tmp_path / "out.nt") + ".prov", format="nt")
    assert set(provenance) == {(f1, OWL.sameAs, _term(SRC, "a"))}


def test_select_first_value_without_matches(films, ontology, tmp_path: Path):
    seed, source = films

    fused = _run(select_first_value, [source, seed], tmp_path)

    assert set(fused.subjects()) == {_term(SEED, "f1"), _term(SRC, "a"), _term(SRC, "b")}
    assert fused.value(_term(SRC, "a"), _term(ONTO, "runtime")) == Literal(95)


@pytest.mark.ml
def test_label_based_entity_linker(tmp_path: Path):
    """Downloads ``sentence-transformers/all-MiniLM-L6-v2`` on first use."""
    kg_path = get_test_data_path("rdf/source.nt")
    te_json_path = get_test_data_path("json/te.json")
    output = tmp_path / "linked.te.json"

    report = label_based_entity_linker.run(
        [Data(kg_path, DataFormat.RDF_NTRIPLES), Data(te_json_path, DataFormat.TE_JSON)],
        [Data(output, DataFormat.TE_JSON)],
        stable_files_override=True,
    )

    assert report.status == "success", report.error
    links = json.loads(output.read_text())["links"]
    assert links
    assert all(link["mapping"].startswith("http://example.org/bookstore/") for link in links)
