"""Logging stays off until the CLI asks, and task logs keep failure context."""

import csv
import io
import json
import logging
import subprocess
import sys
from pathlib import Path

from docker.errors import ContainerError

from kgpipe.common.logging import configure_logging
from kgpipe.common.models import Data, DataFormat, KgTask


def _reset_logging() -> None:
    configure_logging()
    logger = logging.getLogger("kgpipe")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.propagate = True
    logger.setLevel(logging.NOTSET)


def _task(name: str, function, tmp_path: Path) -> tuple[KgTask, list[Data], list[Data]]:
    source = tmp_path / "source.nt"
    result = tmp_path / "result.nt"
    source.write_text("seed\n")
    task = KgTask(
        name=name,
        input_spec={"source": DataFormat.RDF_NTRIPLES},
        output_spec={"result": DataFormat.RDF_NTRIPLES},
        function=function,
    )
    inputs = [Data(path=source, format=DataFormat.RDF_NTRIPLES)]
    outputs = [Data(path=result, format=DataFormat.RDF_NTRIPLES)]
    return task, inputs, outputs


def test_import_does_not_configure_root_logging_or_create_a_file(tmp_path: Path):
    script = """
import logging
from pathlib import Path
import kgpipe.common
root = logging.getLogger()
assert not any(isinstance(handler, logging.FileHandler) for handler in root.handlers), root.handlers
assert logging.getLogger("kgpipe").handlers == []
assert not Path("app.log").exists()
assert list(Path(".").glob("*.log")) == []
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "app.log").exists()


def test_configure_logging_writes_stderr_and_leaves_the_root_logger(capsys):
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        configure_logging(verbose=True)
        logging.getLogger("kgpipe.task").debug("hello-progress")
        configure_logging(quiet=True)
        logging.getLogger("kgpipe.task").info("hidden-progress")
        logging.getLogger("kgpipe.task").error("visible-error")
        captured = capsys.readouterr()
    finally:
        _reset_logging()
    assert "hello-progress" in captured.err
    assert "hidden-progress" not in captured.err
    assert "visible-error" in captured.err
    assert captured.out == ""
    assert list(root.handlers) == before
    assert not any(isinstance(handler, logging.FileHandler) for handler in logging.getLogger("kgpipe").handlers)


def test_list_json_and_csv_keep_stdout_clean(tmp_path: Path):
    for output_format in ("json", "csv"):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "kgpipe.cli.main",
                "list",
                "--type",
                "tasks",
                "--format",
                output_format,
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert not (tmp_path / "app.log").exists()
        assert "Starting entry-point" not in result.stdout
        assert "Adding task" not in result.stdout
        if output_format == "json":
            payload = json.loads(result.stdout)
            assert payload["tasks"]
            assert "name" in payload["tasks"][0]
        else:
            rows = list(csv.DictReader(io.StringIO(result.stdout)))
            assert rows
            assert rows[0]["name"]
            assert "Number of tasks" not in result.stdout


def test_success_log_captures_task_stdout(tmp_path: Path):
    def _write(inputs, outputs):
        print("task-says-hello")
        outputs["result"].path.write_text("ok\n")

    task, inputs, outputs = _task("copy_like", _write, tmp_path)
    report = task.run(inputs, outputs)
    assert report.status == "success"
    assert report.log_path
    text = Path(report.log_path).read_text()
    assert "task-says-hello" in text
    assert Path(report.log_path).parent == tmp_path / "logs"


def test_failure_log_keeps_traceback_off_stdout(tmp_path: Path, capsys):
    def _fail(inputs, outputs):
        print("partial-work")
        raise RuntimeError("boom-marker")

    task, inputs, outputs = _task("fails", _fail, tmp_path)
    try:
        configure_logging(verbose=True)
        report = task.run(inputs, outputs)
        captured = capsys.readouterr()
    finally:
        _reset_logging()

    assert report.status == "failed"
    assert "boom-marker" in (report.error or "")
    assert report.log_path
    assert report.log_path in (report.error or "")
    text = Path(report.log_path).read_text()
    assert "partial-work" in text
    assert "boom-marker" in text
    assert "Traceback" in text
    assert "boom-marker" not in captured.out
    assert "Traceback" in captured.err


def test_docker_stdout_is_captured_and_stays_off_the_result_stream(tmp_path: Path, monkeypatch, capsys):
    import kgpipe.execution.docker as docker_mod

    class _Containers:
        def run(self, **kwargs):
            return b"aligned rows: 4\n"

    class _Client:
        containers = _Containers()

    monkeypatch.setattr(docker_mod.docker, "from_env", lambda: _Client())

    def _run(inputs, outputs):
        client = docker_mod.docker_client(image="kgt/paris:latest", command=["bash", "paris.sh"])
        client()
        outputs["result"].path.write_text("ok\n")

    task, inputs, outputs = _task("match", _run, tmp_path)
    report = task.run(inputs, outputs, log_dir=tmp_path / "logs", log_name="match")
    captured = capsys.readouterr()

    assert report.status == "success"
    text = Path(report.log_path).read_text()
    assert "aligned rows: 4" in text
    assert "kgt/paris:latest" in text
    assert "aligned rows: 4" not in captured.out


def test_docker_failure_keeps_stderr_excerpt_and_full_log(tmp_path: Path, monkeypatch):
    import kgpipe.execution.docker as docker_mod

    stderr = "\n".join(f"line-{index}" for index in range(30)) + "\n"

    class _Containers:
        def run(self, **kwargs):
            raise ContainerError(None, 1, "paris.sh", "kgt/paris:latest", stderr.encode())

    class _Client:
        containers = _Containers()

    monkeypatch.setattr(docker_mod.docker, "from_env", lambda: _Client())

    def _run(inputs, outputs):
        client = docker_mod.docker_client(image="kgt/paris:latest", command=["bash", "paris.sh"])
        client()

    task, inputs, outputs = _task("match", _run, tmp_path)
    report = task.run(inputs, outputs, log_dir=tmp_path / "logs", log_name="match")

    assert report.status == "failed"
    assert "Container execution failed" in (report.error or "")
    assert "line-29" in (report.error or "")
    assert "line-0" not in (report.error or "")
    text = Path(report.log_path).read_text()
    assert "line-0" in text
    assert "line-29" in text
    assert "[stderr]" in text
    assert "Traceback" in text
