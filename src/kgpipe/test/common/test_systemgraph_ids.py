"""Task categories and implementations with the same name stay separate nodes."""

from __future__ import annotations

from uuid import uuid4

import pytest

from kgpipe.common.graph.definitions import KGPIPE_NS
from kgpipe.common.graph.mapper import sync_task_to_systemgraph, task_to_entity
from kgpipe.common.graph.systemgraph import SYS_KG, PipeKG, config
from kgpipe.common.model.default_catalog import TaskCategory
from kgpipe.common.model.task import KgTask
from kgpipe.common.models import BasicTaskCategoryCatalog, DataFormat

PREFIX = config.PIPEKG_PREFIX


def _task(name: str, category=None) -> KgTask:
    return KgTask(
        name=name,
        input_spec={"source": DataFormat.RDF_NTRIPLES},
        output_spec={"output": DataFormat.RDF_NTRIPLES},
        function=lambda inputs, outputs: None,
        category=category,
    )


def _types(entity_id: str) -> set[str]:
    return {str(label) for label in SYS_KG.read_entity(entity_id).labels}


def _assert_separate(implementation_id: str, category_id: str, name: str) -> None:
    assert implementation_id != category_id
    assert _types(implementation_id) == {str(KGPIPE_NS.Implementation)}
    assert _types(category_id) == {str(KGPIPE_NS.Task)}
    [found] = PipeKG.find_implementation(name)
    assert found.uri == implementation_id
    assert found.realizesTask == [category_id]


@pytest.mark.parametrize("name", ["exchange", "Matching"])
def test_a_task_named_like_a_catalog_category(name: str):
    category = BasicTaskCategoryCatalog.exchange if name == "exchange" else BasicTaskCategoryCatalog.matching
    task = _task(name, category)

    implementation_id = sync_task_to_systemgraph(task)
    category_id = task_to_entity(category)

    assert category_id == PREFIX + name.lower(), "category ids do not change"
    assert implementation_id == PREFIX + "implementation/" + name.lower()
    _assert_separate(implementation_id, category_id, name)


def test_custom_category_registered_before_the_task():
    name = f"custom{uuid4().hex[:8]}"
    category = TaskCategory(name=name.title())

    category_id = task_to_entity(category)
    implementation_id = sync_task_to_systemgraph(_task(name, category))

    assert category_id == PREFIX + name
    _assert_separate(implementation_id, category_id, name)


def test_custom_category_registered_after_the_task():
    name = f"custom{uuid4().hex[:8]}"
    implementation_id = sync_task_to_systemgraph(_task(name))

    category = TaskCategory(name=name.title())
    category_id = task_to_entity(category)

    assert implementation_id == PREFIX + name
    assert category_id == PREFIX + "task/" + name
    assert _types(implementation_id) == {str(KGPIPE_NS.Implementation)}
    assert _types(category_id) == {str(KGPIPE_NS.Task)}


def test_other_ids_are_unchanged():
    name = f"plain{uuid4().hex[:8]}"

    assert sync_task_to_systemgraph(_task(name, BasicTaskCategoryCatalog.fusion)) == PREFIX + name
    assert task_to_entity(BasicTaskCategoryCatalog.fusion) == PREFIX + "fusion"
