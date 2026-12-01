"""Swarm jobs share one named volume on one node."""

from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

import pytest

from kgpipe.common.model.data import Data, DataFormat
from kgpipe.common.io import get_docker_volume_bindings
from kgpipe.execution.base import JobSpec
from kgpipe.execution.report import (
    ArtifactRef,
    build_execution_report,
    write_report,
)
from kgpipe.execution.swarm import (
    HELPER_IMAGE,
    VOLUME_ENV,
    WORKSPACE_ENV,
    SwarmError,
    SwarmExecutor,
    SwarmJobResult,
    SwarmManager,
    busy_task_counts,
    choose_node,
    job_environment,
    job_volume_name,
    prepare_swarm_job,
    relocate_report,
    stage_job,
)
from kgpipe.generation.spec import PipelineConf


def _node(node_id: str, *, state: str = "ready", availability: str = "active") -> dict:
    return {
        "ID": node_id,
        "Status": {"State": state},
        "Spec": {"Availability": availability},
    }


def _task(node_id: str, state: str = "running") -> dict:
    return {"NodeID": node_id, "Status": {"State": state}}


def _job(tmp_path: Path, name: str = "demo") -> JobSpec:
    root = tmp_path / name
    root.mkdir()
    (root / "source.nt").write_text("<s> <p> <o> .\n", encoding="utf-8")
    return JobSpec(
        name=name,
        conf=PipelineConf(description=name, tasks=["copy"]),
        source=str(root / "source.nt"),
        result=str(root / "result.nt"),
        data_dir=str(root / "work"),
    )


class _RecordingManager(SwarmManager):
    def __init__(self) -> None:
        super().__init__(client=object(), max_per_node=1)
        self.calls: list[tuple] = []
        self.staged: Path | None = None
        self.write_report = True

    def local_node_id(self) -> str | None:
        return "node-local"

    def choose_node(self, *, only: str | None = None) -> str | None:
        self.calls.append(("choose", only))
        return "node-local"

    def ensure_volume(self, name: str, *, attempt_id: str) -> None:
        self.calls.append(("volume", name, attempt_id))

    def place(self, volume: str, node_id: str, source: Path) -> None:
        self.staged = Path(source)
        self.calls.append(("place", volume, node_id))

    def run(self, **kwargs) -> SwarmJobResult:
        self.calls.append(("run", kwargs))
        assert self.staged is not None
        spec = JobSpec.model_validate_json((self.staged / "job.json").read_text(encoding="utf-8"))
        if self.write_report:
            report = build_execution_report(
                name=spec.name,
                fingerprint="fp",
                status="success",
                attempt_id=spec.attempt_id,
                run_id=spec.run_id,
                backend="swarm",
                artifacts=[
                    ArtifactRef(
                        role="output",
                        path=f"/data/work/runs/{spec.attempt_id}/note.txt",
                        uri=f"file:///data/work/runs/{spec.attempt_id}/note.txt",
                    )
                ],
            )
            directory = self.staged / "work" / "runs" / (spec.attempt_id or "")
            write_report(report, directory)
            (directory / "note.txt").write_text("note\n", encoding="utf-8")
        output = self.staged / "outputs" / "result.nt"
        output.write_text("done\n", encoding="utf-8")
        return SwarmJobResult(
            service_id="svc",
            service_name=f"kgpipe-{kwargs['attempt_id']}",
            attempt_id=kwargs["attempt_id"],
            volume=kwargs["volume"],
            node_id=kwargs["node_id"],
            state="complete",
            exit_code=0,
        )

    def collect(self, volume: str, node_id: str, dest: Path) -> None:
        assert self.staged is not None
        shutil.copytree(self.staged, dest, dirs_exist_ok=True)

    def discard(self, volume: str, node_id: str) -> None:
        self.calls.append(("discard", volume, node_id))


def test_choose_node_prefers_the_local_node_with_a_free_slot():
    nodes = [_node("other"), _node("local"), _node("down", state="down")]
    counts = busy_task_counts([_task("other"), _task("other", "complete"), _task("local")])
    assert counts == {"other": 1, "local": 1}
    assert choose_node(nodes, counts, max_per_node=2, prefer="local") == "local"
    assert choose_node(nodes, {"local": 1}, max_per_node=1, prefer="local") == "other"
    assert choose_node(nodes, {"other": 1, "local": 1}, max_per_node=1, only="local") is None
    assert choose_node([_node("down", state="down")], {}, max_per_node=1) is None


def test_job_volume_name_and_environment_keep_the_workspace_fixed():
    assert job_volume_name("attempt-abc") == "kgpipe-attempt-abc"
    with pytest.raises(ValueError):
        job_volume_name("attempt/abc")
    env = job_environment("kgpipe-attempt-abc", "/data", {VOLUME_ENV: "other", "MODE": "1"})
    assert f"{VOLUME_ENV}=kgpipe-attempt-abc" in env
    assert f"{WORKSPACE_ENV}=/data" in env
    assert "MODE=1" in env
    assert f"{VOLUME_ENV}=other" not in env


def test_stage_job_rewrites_paths_into_the_volume(tmp_path: Path):
    staged = stage_job(prepare_swarm_job(_job(tmp_path)), tmp_path / "stage")
    spec = JobSpec.model_validate_json((staged.root / "job.json").read_text(encoding="utf-8"))
    assert spec.data_dir == "/data/work"
    assert spec.run_dir == f"/data/work/runs/{spec.attempt_id}"
    assert spec.source == "/data/inputs/source.nt"
    assert spec.result == "/data/outputs/result.nt"
    assert spec.executor_backend == "swarm"
    assert (staged.root / "inputs" / "source.nt").read_text(encoding="utf-8").startswith("<s>")
    assert staged.outputs == [("outputs/result.nt", str((tmp_path / "demo" / "result.nt").resolve()))]


def test_named_volume_binding_keeps_workspace_paths(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(VOLUME_ENV, "kgpipe-attempt-abc")
    monkeypatch.setenv(WORKSPACE_ENV, "/data")
    inside = Data("/data/work/source.nt", DataFormat.RDF_NTRIPLES)
    volumes, mapping = get_docker_volume_bindings([inside])
    assert volumes == {"kgpipe-attempt-abc": {"bind": "/data", "mode": "rw"}}
    assert mapping[Path("/data/work/source.nt").resolve()] == Path("/data/work/source.nt")
    outside = Data("/tmp/other.nt", DataFormat.RDF_NTRIPLES)
    with pytest.raises(ValueError, match="outside the Swarm workspace"):
        get_docker_volume_bindings([outside])


def test_relocate_report_points_artifacts_at_the_host_workspace(tmp_path: Path):
    report = build_execution_report(
        name="demo",
        fingerprint="fp",
        status="success",
        artifacts=[
            ArtifactRef(
                role="output",
                path="/data/work/runs/attempt-abc/note.txt",
                uri="file:///data/work/runs/attempt-abc/note.txt",
            )
        ],
    )
    moved = relocate_report(report, workspace_dir="/data/work", host_dir=tmp_path / "work")
    artifact = moved.artifacts[0]
    assert artifact.path == str((tmp_path / "work" / "runs" / "attempt-abc" / "note.txt").resolve())
    assert artifact.uri.startswith("file://")


def test_executor_collects_the_report_and_discards_the_volume(tmp_path: Path):
    manager = _RecordingManager()
    executor = SwarmExecutor(image="kgpipe:latest", manager=manager)
    job = _job(tmp_path)
    runs = executor.execute([job])

    outcome = runs[0]
    assert outcome.status == "success"
    assert outcome.execution is not None
    assert outcome.execution.provenance.backend == "swarm"
    assert outcome.report_path is not None
    assert Path(outcome.report_path).is_file()
    assert Path(job.result or "").read_text(encoding="utf-8") == "done\n"
    note = next(item for item in outcome.execution.artifacts if item.role == "output")
    assert note.path.endswith(f"/runs/{outcome.attempt_id}/note.txt")
    assert Path(note.path).read_text(encoding="utf-8") == "note\n"
    volume = next(call for call in manager.calls if call[0] == "volume")
    assert volume[1] == job_volume_name(outcome.attempt_id)
    run = next(call for call in manager.calls if call[0] == "run")
    assert run[1]["command"] == ["python", "-m", "kgpipe.execution.worker"]
    assert run[1]["node_id"] == "node-local"
    assert manager.calls[-1][0] == "discard"


def test_executor_fails_a_job_that_writes_no_report(tmp_path: Path):
    manager = _RecordingManager()
    manager.write_report = False
    runs = SwarmExecutor(image="kgpipe:latest", manager=manager).execute([_job(tmp_path)])
    assert runs[0].status == "failed"
    assert runs[0].error is not None
    assert "complete" in runs[0].error
    assert manager.calls[-1][0] == "discard"


def test_wait_uses_the_task_exit_code() -> None:
    class _Service:
        def tasks(self) -> list[dict]:
            return [{"Status": {"State": "complete", "ContainerStatus": {"ExitCode": 0}}}]

        def logs(self, stdout: bool, stderr: bool) -> bytes:
            return b"diagnostic only"

    finished = SwarmManager(client=object(), poll_interval_s=0.01)._wait(_Service(), timeout_s=1)
    assert finished == {"state": "complete", "exit_code": 0, "logs": "diagnostic only"}


def test_executor_requires_an_active_swarm(tmp_path: Path):
    manager = _RecordingManager()
    manager.local_node_id = lambda: None  # type: ignore[method-assign]
    with pytest.raises(SwarmError, match="not active"):
        SwarmExecutor(image="kgpipe:latest", manager=manager).execute([_job(tmp_path)])


def _docker_or_skip():
    docker = pytest.importorskip("docker")
    from docker.errors import DockerException

    try:
        client = docker.from_env()
        client.ping()
    except DockerException as exc:
        pytest.skip(f"Docker daemon unavailable: {exc}")
    return client


@pytest.mark.docker
def test_two_containers_share_one_named_volume() -> None:
    client = _docker_or_skip()
    volume = job_volume_name(f"attempt-{uuid4().hex}")
    try:
        client.volumes.create(name=volume, labels={"kgpipe.job": "1"})
        client.containers.run(
            HELPER_IMAGE,
            ["sh", "-c", "echo one > /data/step.txt"],
            volumes={volume: {"bind": "/data", "mode": "rw"}},
            remove=True,
        )
        output = client.containers.run(
            HELPER_IMAGE,
            ["cat", "/data/step.txt"],
            volumes={volume: {"bind": "/data", "mode": "ro"}},
            remove=True,
        )
    finally:
        client.volumes.get(volume).remove(force=True)
    text = output.decode("utf-8") if isinstance(output, bytes) else str(output)
    assert text.strip() == "one"


@pytest.mark.docker
def test_swarm_service_roundtrip_uses_the_named_volume(tmp_path: Path) -> None:
    client = _docker_or_skip()
    state = ((client.info().get("Swarm") or {}).get("LocalNodeState") or "").lower()
    if state != "active":
        pytest.skip(f"Docker Swarm is not active (LocalNodeState={state!r})")
    manager = SwarmManager(client, poll_interval_s=0.2)
    attempt_id = f"attempt-{uuid4().hex}"
    volume = job_volume_name(attempt_id)
    node_id = manager.local_node_id()
    assert node_id
    source = tmp_path / "stage"
    source.mkdir()
    (source / "hello.txt").write_text("hello\n", encoding="utf-8")
    try:
        manager.ensure_volume(volume, attempt_id=attempt_id)
        manager.place(volume, node_id, source)
        result = manager.run(
            image=HELPER_IMAGE,
            command=["sh", "-c", "cat /data/hello.txt > /data/out.txt"],
            volume=volume,
            node_id=node_id,
            attempt_id=attempt_id,
            timeout_s=120,
        )
        assert result.state == "complete"
        assert result.exit_code == 0
        dest = tmp_path / "collected"
        manager.collect(volume, node_id, dest)
        assert (dest / "out.txt").read_text(encoding="utf-8") == "hello\n"
        assert (dest / "hello.txt").read_text(encoding="utf-8") == "hello\n"
    finally:
        manager.discard(volume, node_id)
