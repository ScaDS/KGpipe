"""Repair literal datatypes against the ontology's datatype-property ranges.

``literal_datatype_repair`` reads an RDF graph and, for every literal object of a
property whose ``rdfs:range`` is an XSD datatype, makes the literal a well-formed
value of that datatype:

- already well-formed and of the range datatype: kept unchanged;
- other datatype or ill-typed lexical form: re-parsed from its lexical form
  (ISO and common day-first/month-name date formats; numbers with thousands
  separators) and rewritten in canonical form with the range datatype;
- string ranges: a typed non-string literal becomes a plain literal with the
  same lexical form; plain and language-tagged literals are left alone;
- not parsable: kept (default) or dropped (``unparsable: drop``).

Every change is listed in ``<output stem>.repairs.json`` next to the output.
The ontology comes from ``ONTOLOGY_PATH``, as for the fusion and type tasks.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Dict, Optional

from kgcore.api.ontology import OntologyUtil
from rdflib import XSD, Graph, Literal, URIRef

from kgpipe.common import Data, DataFormat, Registry
from kgpipe.common.model.configuration import (
    ConfigurationDefinition,
    ConfigurationProfile,
    Parameter,
    ParameterType,
)

DATATYPE_REPAIR_CONFIG = ConfigurationDefinition(
    name="literal-datatype-repair",
    description="What to do with literals that cannot be parsed as their range datatype",
    parameters=[
        Parameter(
            name="unparsable",
            datatype=ParameterType.string,
            default_value="keep",
            allowed_values=["keep", "drop"],
            native_keys=["DATATYPE_REPAIR_UNPARSABLE"],
        ),
    ],
)

STRING_TYPES = {str(XSD.string), str(XSD.normalizedString), str(XSD.token)}
DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%d.%m.%Y", "%d %B %Y", "%B %d, %Y", "%d %b %Y", "%b %d, %Y")
INTEGER_TYPES = {
    str(XSD.integer): lambda n: True,
    str(XSD.nonNegativeInteger): lambda n: n >= 0,
    str(XSD.positiveInteger): lambda n: n > 0,
    str(XSD.int): lambda n: -(2**31) <= n < 2**31,
    str(XSD.long): lambda n: -(2**63) <= n < 2**63,
}
FLOAT_TYPES = {str(XSD.double), str(XSD.float), str(XSD.decimal)}
NUMBER = re.compile(r"^[+-]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?([eE][+-]?\d+)?$")


def _parse_date(text: str) -> Optional[str]:
    text = text.strip()
    for fmt in DATE_FORMATS:
        try:
            return dt.datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _parse_number(text: str) -> Optional[float]:
    text = text.strip()
    if not NUMBER.match(text):
        return None
    return float(text.replace(",", ""))


def repair_literal(literal: Literal, range_uri: str) -> Optional[Literal]:
    """The well-formed literal of ``range_uri`` for ``literal``, or None if it cannot be parsed."""
    lexical = str(literal)
    if range_uri in STRING_TYPES:
        return Literal(lexical) if literal.datatype is not None else literal
    if range_uri == str(XSD.date):
        iso = _parse_date(lexical)
        return Literal(iso, datatype=XSD.date) if iso else None
    if range_uri in INTEGER_TYPES:
        number = _parse_number(lexical)
        if number is None or not number.is_integer() or not INTEGER_TYPES[range_uri](int(number)):
            return None
        return Literal(str(int(number)), datatype=URIRef(range_uri))
    if range_uri in FLOAT_TYPES:
        number = _parse_number(lexical)
        if number is None:
            return None
        return Literal(repr(number) if range_uri != str(XSD.decimal) else str(number), datatype=URIRef(range_uri))
    return None  # a datatype this task does not know: leave the literal to the caller's policy


def _is_well_formed(literal: Literal, range_uri: str) -> bool:
    if range_uri in STRING_TYPES:
        return literal.datatype is None or str(literal.datatype) in STRING_TYPES
    return str(literal.datatype) == range_uri and not literal.ill_typed


def xsd_ranges(ontology_path: Path) -> Dict[str, str]:
    ontology = OntologyUtil.load_ontology_from_file(ontology_path)
    ranges = {}
    for prop in ontology.properties:
        if prop.range is not None and str(prop.range.uri).startswith(str(XSD)):
            ranges[str(prop.uri)] = str(prop.range.uri)
    return ranges


def repair_graph(graph: Graph, ranges: Dict[str, str], unparsable: str = "keep") -> tuple[Graph, list[dict]]:
    out, changes = Graph(), []
    for s, p, o in graph:
        range_uri = ranges.get(str(p))
        if range_uri is None or not isinstance(o, Literal) or _is_well_formed(o, range_uri):
            out.add((s, p, o))
            continue
        fixed = repair_literal(o, range_uri)
        record = {"subject": str(s), "predicate": str(p), "object": o.n3(), "range": range_uri}
        if fixed is not None:
            out.add((s, p, fixed))
            changes.append({**record, "action": "repaired", "repaired": fixed.n3()})
        elif unparsable == "drop":
            changes.append({**record, "action": "dropped"})
        else:
            out.add((s, p, o))
            changes.append({**record, "action": "kept_unparsable"})
    return out, changes


@Registry.task(
    input_spec={"source": DataFormat.RDF_NTRIPLES},
    output_spec={"output": DataFormat.RDF_NTRIPLES},
    description="Repair literal datatypes against the ontology's datatype-property ranges",
    category=["Cleaning", "Datatype Repair"],
    config_spec=DATATYPE_REPAIR_CONFIG,
)
def literal_datatype_repair(
    inputs: Dict[str, Data],
    outputs: Dict[str, Data],
    config: Optional[ConfigurationProfile] = None,
):
    ontology_path = os.getenv("ONTOLOGY_PATH")
    if not ontology_path:
        raise ValueError("ONTOLOGY_PATH is not set")
    unparsable = "keep"
    if config is not None:
        try:
            unparsable = str(config.get_parameter_value("unparsable"))
        except ValueError:  # no binding for this parameter: keep the default
            pass
    if unparsable not in ("keep", "drop"):
        raise ValueError(f"unparsable must be 'keep' or 'drop', not {unparsable!r}")

    graph = Graph().parse(inputs["source"].path, format="nt")
    repaired, changes = repair_graph(graph, xsd_ranges(Path(ontology_path)), unparsable)
    out_path = Path(outputs["output"].path)
    repaired.serialize(destination=out_path, format="nt")
    (out_path.parent / f"{out_path.stem}.repairs.json").write_text(json.dumps(changes, indent=1))
