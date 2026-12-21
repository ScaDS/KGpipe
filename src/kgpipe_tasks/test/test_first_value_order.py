"""The value kept by select_first_value / fusion_first_value must not depend on hash order."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

ONTOLOGY = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
<http://kg.org/ontology/Film> a owl:Class .
<http://kg.org/ontology/runtime> a owl:DatatypeProperty ; rdfs:domain <http://kg.org/ontology/Film> .
"""

SCRIPT = textwrap.dedent("""
    import sys
    from kgpipe.common.models import Data, DataFormat
    from kgpipe_tasks.entity_resolution.fusion.preference import select_first_value
    src, seed, out = sys.argv[1:4]
    select_first_value.function(
        {"source": Data(src, DataFormat.RDF_NTRIPLES), "target": Data(seed, DataFormat.RDF_NTRIPLES)},
        {"output": Data(out, DataFormat.RDF_NTRIPLES)},
    )
""")


def _run(tmp: Path, seed_value: str) -> str:
    out = tmp / f"out_{seed_value}.nt"
    env = dict(os.environ, PYTHONHASHSEED=seed_value, ONTOLOGY_PATH=str(tmp / "onto.ttl"))
    subprocess.run([sys.executable, "-c", SCRIPT, str(tmp / "source.nt"), str(tmp / "seed.nt"), str(out)],
                   env=env, check=True, capture_output=True)
    return "".join(sorted(out.read_text().splitlines(keepends=True)))


def test_select_first_value_is_independent_of_the_hash_seed(tmp_path: Path) -> None:
    (tmp_path / "onto.ttl").write_text(ONTOLOGY)
    (tmp_path / "seed.nt").write_text("")
    labels = [f"title {i}" for i in range(12)]
    (tmp_path / "source.nt").write_text("".join(
        f'<http://x/e{e}> <http://www.w3.org/2000/01/rdf-schema#label> "{label}" .\n'
        for e in range(5) for label in labels))

    results = {_run(tmp_path, str(seed)) for seed in (1, 2, 3, 4)}

    assert len(results) == 1
    kept = results.pop()
    assert kept.count("rdf-schema#label") == 5
    assert '"title 0"' in kept and '"title 5"' not in kept
