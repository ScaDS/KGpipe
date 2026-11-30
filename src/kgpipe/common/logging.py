"""Console logging and per-task log files.

Importing KGpipe does not configure the root logger and does not create a log
file. The CLI calls :func:`configure_logging`. Progress goes to stderr.
Requested results stay on stdout.
"""

from __future__ import annotations

import logging
import sys
import traceback
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterator, Optional, TextIO

LOGGER_NAME = "kgpipe"

_verbose: ContextVar[bool] = ContextVar("kgpipe_verbose", default=False)
_current_log: ContextVar[Optional[Path]] = ContextVar("kgpipe_task_log", default=None)


def configure_logging(*, quiet: bool = False, verbose: bool = False) -> None:
    """Send KGpipe logs to stderr.

    ``quiet`` keeps errors only. ``verbose`` includes debug records. The root
    logger is left alone, and no log file is created.
    """
    _verbose.set(verbose)
    logger = logging.getLogger(LOGGER_NAME)
    if quiet:
        level = logging.ERROR
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)


def verbose_enabled() -> bool:
    return _verbose.get()


def current_task_log() -> Optional[Path]:
    return _current_log.get()


def task_log_file(directory: Path, name: str) -> Path:
    """Path of the log artifact for one task attempt."""
    safe = "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in name).strip("._")
    return Path(directory) / f"{safe or 'task'}.log"


def progress(message: str) -> None:
    """Progress for an interactive run. Hidden when logging is set to errors only."""
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        logger.info(message)
        return
    print(message, file=sys.stderr)


def error(message: str) -> None:
    """An error that should stay visible in quiet mode."""
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        logger.error(message)
        return
    print(message, file=sys.stderr)


def debug(message: str) -> None:
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        logger.debug(message)
        return
    if _verbose.get():
        print(message, file=sys.stderr)


class _Tee:
    """Copy writes to a second stream. Other attributes come from the primary."""

    def __init__(self, primary: TextIO, secondary: TextIO) -> None:
        self._primary = primary
        self._secondary = secondary

    def write(self, data: str) -> int:
        self._primary.write(data)
        self._secondary.write(data)
        return len(data)

    def flush(self) -> None:
        self._primary.flush()
        self._secondary.flush()

    def __getattr__(self, name: str):
        return getattr(self._primary, name)


@contextmanager
def task_output_log(path: Path) -> Iterator[Path]:
    """Copy the current stdout and stderr into ``path`` for one task attempt.

    External commands append to the same file through :func:`current_task_log`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    token = _current_log.set(path)
    log = path.open("a", encoding="utf-8")
    saved_out, saved_err = sys.stdout, sys.stderr
    sys.stdout = _Tee(saved_out, log)
    sys.stderr = _Tee(saved_err, log)
    try:
        yield path
    finally:
        sys.stdout = saved_out
        sys.stderr = saved_err
        log.flush()
        log.close()
        _current_log.reset(token)


def append_task_log(path: Optional[Path], text: str) -> None:
    if path is None or not text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text if text.endswith("\n") else text + "\n")


def record_external_output(
    stdout: str,
    stderr: str,
    *,
    label: str,
    log_path: Optional[Path] = None,
) -> Optional[Path]:
    """Append an external process's stdout and stderr to the current task log."""
    path = log_path or current_task_log()
    if path is None:
        return None
    sys.stdout.flush()
    sys.stderr.flush()
    parts = [f"--- {label} ---"]
    if stdout:
        parts.extend(["[stdout]", stdout.rstrip("\n")])
    if stderr:
        parts.extend(["[stderr]", stderr.rstrip("\n")])
    append_task_log(path, "\n".join(parts))
    return path


def failure_excerpt(text: str, *, lines: int = 20, chars: int = 2000) -> str:
    """Tail of a captured stream, short enough to keep on a failed report."""
    stripped = text.strip()
    if not stripped:
        return ""
    excerpt = "\n".join(stripped.splitlines()[-lines:])
    if len(excerpt) > chars:
        excerpt = excerpt[-chars:]
    return excerpt


def write_failure(path: Optional[Path], exc: BaseException) -> None:
    """Keep the traceback in the task log when the console only shows the error."""
    if path is None:
        return
    formatted = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    append_task_log(path, formatted)
