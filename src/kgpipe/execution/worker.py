"""Run one staged pipeline job inside a Swarm service.

The service mounts the job volume at ``KGPIPE_WORKSPACE`` and passes the same
volume name in ``KGPIPE_VOLUME``. ``job.json`` in that workspace is a
:class:`~kgpipe.execution.base.JobSpec` whose paths point into the volume.
"""

from __future__ import annotations

import os
import traceback
from pathlib import Path

from kgpipe.execution.base import JobSpec
from kgpipe.execution.swarm import WORKSPACE_ENV, WORKSPACE_PATH


def main() -> int:
    """Load ``job.json`` from the workspace and execute that pipeline."""
    workspace = Path(os.environ.get(WORKSPACE_ENV, WORKSPACE_PATH))
    spec_path = workspace / "job.json"
    spec = JobSpec.model_validate_json(spec_path.read_text(encoding="utf-8"))
    from kgpipe.execution.local import execute_spec

    execute_spec(spec)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1) from None
