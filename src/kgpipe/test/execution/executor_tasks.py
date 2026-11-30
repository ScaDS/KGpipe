"""Registry tasks used by the local executor tests.

Loaded by path in the parent and again in each spawned worker.
"""

from __future__ import annotations

import time

from kgpipe.common.model.configuration import ConfigurationDefinition, Parameter, ParameterType
from kgpipe.common.models import DataFormat, KgTask
from kgpipe.common.registry import Registry

THRESHOLD = ConfigurationDefinition(
    name="executor-threshold",
    parameters=[
        Parameter(
            name="entity matching threshold",
            datatype=ParameterType.number,
            default_value=0.5,
        ),
    ],
)


def _write(inputs, outputs) -> None:
    text = ""
    for data in inputs.values():
        if data.path.is_file():
            text += data.path.read_text(encoding="utf-8")
    if not text:
        text = "ok\n"
    for data in outputs.values():
        data.path.parent.mkdir(parents=True, exist_ok=True)
        data.path.write_text(text, encoding="utf-8")


def _fail(_inputs, _outputs) -> None:
    raise RuntimeError("nope")


def _sleep(inputs, outputs) -> None:
    time.sleep(4)
    _write(inputs, outputs)


def _pause(inputs, outputs) -> None:
    time.sleep(1)
    _write(inputs, outputs)


def _burn(inputs, outputs) -> None:
    deadline = time.process_time() + 3
    while time.process_time() < deadline:
        pass
    _write(inputs, outputs)


def _text(inputs, port: str) -> str:
    return inputs[port].path.read_text(encoding="utf-8")


def _store(data, text: str) -> None:
    data.path.parent.mkdir(parents=True, exist_ok=True)
    data.path.write_text(text, encoding="utf-8")


@Registry.task(
    input_spec={"source": DataFormat.RDF_NTRIPLES},
    output_spec={"triples": DataFormat.RDF_NTRIPLES},
    description="Read the source triples",
)
def integrate_extract(inputs, outputs):
    _store(outputs["triples"], _text(inputs, "source"))


@Registry.task(
    input_spec={"triples": DataFormat.RDF_NTRIPLES},
    output_spec={"links": DataFormat.RDF_NTRIPLES},
    description="Stamp this candidate's threshold onto the triples",
    config_spec=THRESHOLD,
)
def integrate_link(inputs, outputs, config):
    value = config.bindings[0].value
    body = _text(inputs, "triples").rstrip("\n")
    _store(outputs["links"], f"{body}\n# threshold {float(value):.1f}\n")


@Registry.task(
    input_spec={"links": DataFormat.RDF_NTRIPLES},
    output_spec={"result": DataFormat.RDF_NTRIPLES},
    description="Write the labeled triples",
)
def integrate_write(inputs, outputs):
    _store(outputs["result"], _text(inputs, "links"))


def _register(name: str, function) -> None:
    task = KgTask(
        name=name,
        input_spec={"source": DataFormat.RDF_NTRIPLES},
        output_spec={"result": DataFormat.RDF_NTRIPLES},
        function=function,
    )
    Registry.add_task(task.name, task)


_register("executor_copy", _write)
_register("executor_fail", _fail)
_register("executor_sleep", _sleep)
_register("executor_pause", _pause)
_register("executor_burn", _burn)
