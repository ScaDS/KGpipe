"""Hand the ontology of a pipeline run to its tasks.

Tasks read the ontology file named by ``ONTOLOGY_PATH``. A pipeline that names
an ontology (``--ontology``, ``Pipeline(ontology=...)`` or ``defaults.ontology``
in the catalog) sets that variable while it runs. Without one, the caller's
``ONTOLOGY_PATH`` applies, as before.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional, Union

ONTOLOGY_VARIABLE = "ONTOLOGY_PATH"

# The environment belongs to the whole process. Threads that each name an
# ontology take turns, so no run reads another run's file.
_lock = threading.RLock()


@contextmanager
def ontology_environment(path: Optional[Union[str, Path]]) -> Iterator[None]:
    """Set ``ONTOLOGY_PATH`` to ``path`` and restore the previous value."""
    if not path:
        yield
        return
    with _lock:
        previous = os.environ.get(ONTOLOGY_VARIABLE)
        os.environ[ONTOLOGY_VARIABLE] = str(path)
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop(ONTOLOGY_VARIABLE, None)
            else:
                os.environ[ONTOLOGY_VARIABLE] = previous
