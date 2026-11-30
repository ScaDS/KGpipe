"""Two independent catalog pipelines, run together.

This is the batch a caller actually submits: the pipelines are already chosen,
each has its own files, and nothing inside one pipeline waits on the other.
Steps in a single pipeline still run in order.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from kgpipe import Pipeline, discover_reports, load_report
from kgpipe.execution import JobSpec, execute_jobs
from kgpipe.generation.spec import load_pipeline_catalog

TASKS = Path(__file__).with_name("executor_tasks.py")
CATALOG = """\
schema: kgpipe.pipeline/v1

align:
  description: Extract triples, stamp a threshold, and write the result
  parameters:
    entity_matching_threshold: 0.5
  tasks:
    - integrate_extract
    - integrate_link
    - integrate_write
"""


def _load_tasks() -> None:
    name = "kgpipe_executor_tasks"
    if name in sys.modules:
        return
    loaded = importlib.util.spec_from_file_location(name, TASKS)
    assert loaded is not None and loaded.loader is not None
    module = importlib.util.module_from_spec(loaded)
    sys.modules[name] = module
    loaded.loader.exec_module(module)


def _workspace(tmp_path: Path, name: str, triple: str) -> Path:
    root = tmp_path / name
    root.mkdir()
    (root / "source.nt").write_text(triple, encoding="utf-8")
    (root / "seed.nt").write_text("<seed> <p> <o> .\n", encoding="utf-8")
    return root


def _job(root: Path, conf, threshold: float) -> JobSpec:
    tuned = conf.model_copy(update={"parameters": {"entity_matching_threshold": threshold}})
    return JobSpec(
        name=root.name,
        conf=tuned,
        source=str(root / "source.nt"),
        seed=str(root / "seed.nt"),
        result=str(root / "result.nt"),
        data_dir=str(root / "work"),
        module_paths=[str(TASKS)],
    )


def test_two_catalog_pipelines_run_side_by_side(tmp_path: Path, capfd):
    _load_tasks()
    catalog_path = tmp_path / "align.yaml"
    catalog_path.write_text(CATALOG, encoding="utf-8")
    conf = load_pipeline_catalog(catalog_path).root["align"]

    alpha = _workspace(tmp_path, "alpha", "<alpha> <p> <o> .\n")
    beta = _workspace(tmp_path, "beta", "<beta> <p> <o> .\n")
    batch = execute_jobs(
        [_job(alpha, conf, 0.2), _job(beta, conf, 0.8)],
        max_workers=2,
        batch_dir=tmp_path / "batch",
    )
    # readouterr() takes the lines out of the report. Print them again so the
    # run shows both jobs, not only whatever runs afterwards.
    progress = capfd.readouterr().err
    running = [line for line in progress.splitlines() if line.startswith("Running ")]
    assert running
    assert all(line.startswith("Running alpha  ") or line.startswith("Running beta  ") for line in running)
    assert "Running alpha  integrate_extract" in running
    assert "Running beta  integrate_extract" in running
    assert "Running alpha  integrate_link" in running
    assert "Running beta  integrate_write" in running
    print(progress, file=sys.stderr, end="")

    assert [run.name for run in batch.runs] == ["alpha", "beta"]
    assert [run.status for run in batch.runs] == ["success", "success"]
    assert (alpha / "result.nt").read_text(encoding="utf-8") == "<alpha> <p> <o> .\n# threshold 0.2\n"
    assert (beta / "result.nt").read_text(encoding="utf-8") == "<beta> <p> <o> .\n# threshold 0.8\n"
    assert batch.runs[0].fingerprint != batch.runs[1].fingerprint
    assert batch.report is not None

    for run, root in zip(batch.runs, (alpha, beta)):
        report = load_report(run.report_path or "")
        assert [task.task for task in report.tasks] == [
            "integrate_extract",
            "integrate_link",
            "integrate_write",
        ]
        assert [task.status for task in report.tasks] == ["success", "success", "success"]
        attempt = Path(run.report_path or "").parent
        assert attempt.parent == (root / "work" / "runs").resolve()
        assert sorted(path.stem for path in (attempt / "logs").glob("*.log")) == [
            "integrate_extract",
            "integrate_link",
            "integrate_write",
        ]
        intermediates = list((root / "work").glob("*.nt"))
        assert intermediates
        workspace_text = "\n".join(path.read_text(encoding="utf-8") for path in intermediates)
        other = "beta" if root.name == "alpha" else "alpha"
        assert other not in workspace_text
        assert report.provenance.backend == "local-process"
        assert report.provenance.parent_run_id == batch.report.run_id
        assert report.limits is not None and report.limits.max_workers == 2

    alone = _workspace(tmp_path, "alpha-alone", "<alpha> <p> <o> .\n")
    direct = Pipeline.from_conf(
        "alpha-alone",
        _job(alone, conf, 0.2).conf,
        source=alone / "source.nt",
        seed=alone / "seed.nt",
        result=alone / "result.nt",
        data_dir=alone / "work",
    ).run()
    assert direct.fingerprint == batch.runs[0].fingerprint
    assert (alone / "result.nt").read_bytes() == (alpha / "result.nt").read_bytes()

    found = {report.kind: report for report in discover_reports(tmp_path / "batch")}
    assert found["orchestration"].run_id == batch.report.run_id
    assert found["orchestration"].plan["runs"] == [run.attempt_id for run in batch.runs]
