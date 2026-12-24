"""Tasks for ``experiments/examples/smoke.yaml``.

A pipeline that needs nothing beyond the core install. The matcher is
deliberately trivial; the fusion step is the built-in ``fusion_first_value``.
"""

from rdflib import RDFS, Graph

from kgpipe.common.models import DataFormat, TaskInput, TaskOutput
from kgpipe.common.registry import Registry
from kgpipe_tasks.entity_resolution.fusion import preference  # noqa: F401  registers fusion_first_value
from kgpipe_tasks.transform_interop.exchange.entity_matching import ER_Document, ER_Match


def _labels(path) -> list[tuple[str, str]]:
    graph = Graph()
    graph.parse(path, format="nt")
    return sorted(
        (str(subject), str(label).strip().casefold())
        for subject, label in graph.subject_objects(RDFS.label)
    )


@Registry.task(
    input_spec={"source": DataFormat.RDF_NTRIPLES, "kg": DataFormat.RDF_NTRIPLES},
    output_spec={"output": DataFormat.ER_JSON},
    description="Match source and seed entities that share an rdfs:label, ignoring case",
)
def smoke_label_match(inputs: TaskInput, outputs: TaskOutput):
    seed_by_label = {label: subject for subject, label in _labels(inputs["kg"].path)}
    matches = ER_Document(
        matches=[
            ER_Match(id_1=subject, id_2=seed_by_label[label], score=1.0, id_type="entity")
            for subject, label in _labels(inputs["source"].path)
            if label in seed_by_label
        ]
    )
    outputs["output"].path.write_text(matches.model_dump_json(), encoding="utf-8")
