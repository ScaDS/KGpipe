"""Statistical metrics of the legacy evaluator (deprecated, see ScaDS/KGpipe#42)."""

import pytest

from kgpipe.evaluation.aspects.statistical import (
    ClassCountMetric,
    ClassOccurrenceMetric,
    EntityCountMetric,
    NamespaceUsageMetric,
    PropertyOccurrenceMetric,
    RelationCountMetric,
    RelationOccurrenceMetric,
    StatisticalConfig,
    StatisticalEvaluator,
    TripleCountMetric,
)
from kgpipe.test.util import get_test_kg

CONFIG = StatisticalConfig(name="test")


@pytest.mark.parametrize(
    "metric_type, value",
    [
        (EntityCountMetric, 6),
        (RelationCountMetric, 3),
        (TripleCountMetric, 16),
        (ClassCountMetric, 2),
        (ClassOccurrenceMetric, 2),
        (RelationOccurrenceMetric, 1),
        (PropertyOccurrenceMetric, 2),
        (NamespaceUsageMetric, 9),
    ],
)
def test_metric_on_product_kg(metric_type, value):
    result = metric_type().compute(get_test_kg("product_kg.ttl"), config=CONFIG)

    # Some metrics catch errors and report them as a zero value.
    assert "error" not in result.details
    assert result.value == value
    assert 0.0 <= result.normalized_score <= 1.0
    assert result.metric.name == result.name


def test_evaluator_runs_the_requested_metrics():
    names = [EntityCountMetric().name, TripleCountMetric().name]

    result = StatisticalEvaluator().evaluate(
        get_test_kg("product_kg.ttl"), metrics=names, config=CONFIG
    )

    assert [(metric.name, metric.value) for metric in result.metrics] == [(names[0], 6), (names[1], 16)]
    assert 0.0 <= result.overall_score <= 1.0
