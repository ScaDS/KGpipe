from kgpipe.common.model.default_catalog import TaskCategory
from kgpipe.common.models import BasicTaskCategoryCatalog as Catalog


def test_entity_resolution_subcategories_point_at_their_parent():
    for category in (Catalog.entity_matching, Catalog.fusion, Catalog.blocking, Catalog.clustering):
        assert category.parent is Catalog.entity_resolution


def test_nested_categories_and_roots():
    assert Catalog.entity_linking.parent is Catalog.information_extraction
    assert Catalog.ontology_matching.parent is Catalog.schema_alignment
    assert Catalog.entity_resolution.parent is None


def test_category_names_are_unique_and_values_are_hashable():
    categories = [value for value in vars(Catalog).values() if isinstance(value, TaskCategory)]

    assert len({category.name for category in categories}) == len(categories)
    assert len(set(categories)) == len(categories)
