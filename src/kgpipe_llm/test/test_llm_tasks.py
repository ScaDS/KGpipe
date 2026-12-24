"""LLM-backed tasks.

The default tests replace the model call. ``-m llm`` sends requests to the
configured endpoint (``LLM_ENDPOINT_URL``, ``DEFAULT_LLM_MODEL_NAME`` and
``OPENAI_TOKEN`` or ``OLLAMA_TOKEN``).
"""

from pathlib import Path

import pytest

from kgpipe_llm import text_triple_extract
from kgpipe_llm.text_triple_extract import TripleExtract_v1, Triple, Triples

TEXT = "John Smith is a software engineer at Google."


class _FakeClient:
    def send_prompt(self, prompt, output_model, system_prompt=None):
        assert TEXT in prompt
        assert output_model is Triples
        return {"triples": [
            {"head": "John Smith", "relation": "works at", "tail": "Google"},
            {"head": "John Smith", "relation": "is a", "tail": "astronaut"},
        ]}


def test_text_triples_become_a_te_document(monkeypatch):
    monkeypatch.setattr(text_triple_extract, "get_client_from_env", _FakeClient)

    document = TripleExtract_v1.extract_te_document(TEXT)

    first, second = document.triples
    assert first.subject.surface_form == "John Smith"
    assert TEXT[first.subject.start:first.subject.end] == "John Smith"
    assert TEXT[first.object.start:first.object.end] == "Google"
    # a surface form that is not in the text is marked by a start of -1
    assert second.object.start == -1


def test_importing_the_task_module_registers_the_llm_tasks():
    import kgpipe_llm.tasks  # noqa: F401
    from kgpipe.common.registry import Registry

    for task in (
        kgpipe_llm.tasks.llm_task_text_triple_extract_v1,
        kgpipe_llm.tasks.llm_task_rdf_ontology_matching_v1,
        kgpipe_llm.tasks.llm_task_map_and_construct,
    ):
        assert Registry.get_task(task.name) is task


@pytest.mark.llm
def test_llm_text_triple_extract_v1():
    document = TripleExtract_v1.extract_te_document(TEXT)

    assert document.triples


@pytest.mark.llm
def test_llm_rdf_ontology_matching_v1(tmp_path: Path):
    from kgpipe_llm.rdf_om import RDF_OM_v1
    from kgpipe_tasks.test import get_test_data_path

    output = tmp_path / "om.er.json"
    RDF_OM_v1.rdf_om_from_files_to_er_json_file(
        get_test_data_path("rdf/source.nt"), get_test_data_path("rdf/target.nt"), output
    )

    assert output.stat().st_size > 0
