"""Logging setup shared across the manager process."""

from __future__ import annotations

import logging
import traceback

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

# Loggers whose INFO output is "server output" the user may want to see or hide.
_APP_LOGGERS = ("oumigo", "uvicorn", "uvicorn.error", "httpx")


# Loggers outside OumiGo's code that log an exception raised while a request was being
# handled, with its message and traceback: uvicorn ("Exception in ASGI application",
# logged because Starlette re-raises after the app's 500 response) and asyncio ("Task
# exception was never retrieved", whose message holds the exception's repr). An
# exception's message can quote the request (a prompt, an input text), and the manager
# must never write request or response content to its log. So for these loggers a
# record keeps only its first line, the exception's type and where it was raised.
SCRUBBED_LOGGERS = ("uvicorn.error", "asyncio")


class ExceptionTextFilter(logging.Filter):
    """Reduce a record that carries an exception to its first line, the exception's type
    and the place it was raised: no exception message, no traceback, no chained
    exceptions. An OSError keeps its errno and the system's text for it."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not record.exc_info:
            return True
        _, exc, tb = record.exc_info if isinstance(record.exc_info, tuple) else (None,) * 3
        try:
            lines = str(record.getMessage()).strip().splitlines()
        except Exception:  # noqa: BLE001 - a bad format string must not lose the record
            lines = str(record.msg).strip().splitlines()[:1]
        first = lines[0] if lines else ""
        frames = traceback.extract_tb(tb) if tb is not None else []
        where = f" at {frames[-1].filename}:{frames[-1].lineno}" if frames else ""
        kind = type(exc).__name__ if exc is not None else "exception"
        # The errno and its text ("Too many open files") come from the OS, never from a
        # request; the filename and any other arguments are left out.
        if isinstance(exc, OSError) and exc.errno is not None and exc.strerror:
            kind += f" [Errno {exc.errno}] {exc.strerror}"
        record.msg = f"{first} ({kind}{where}; message withheld)"
        record.args = None
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        return True


def configure_logging(verbose: bool) -> None:
    """Install a root handler, set per-library verbosity, and keep exception messages
    out of the server loggers (ExceptionTextFilter)."""
    logging.basicConfig(level=logging.INFO, format=_FORMAT)
    logging.getLogger("zeroconf").setLevel(logging.WARNING)  # always quiet (multicast noise)
    set_verbosity(verbose)
    for name in SCRUBBED_LOGGERS:
        logger = logging.getLogger(name)
        if not any(isinstance(f, ExceptionTextFilter) for f in logger.filters):
            logger.addFilter(ExceptionTextFilter())


def set_verbosity(verbose: bool) -> None:
    """Show (verbose) or suppress (quiet) server/library INFO logs — safe to call at runtime."""
    level = logging.INFO if verbose else logging.WARNING
    for name in _APP_LOGGERS:
        logging.getLogger(name).setLevel(level)
