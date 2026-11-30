"""The manager never writes request content to its log, not even inside an exception's
message logged by uvicorn or asyncio (oumigo.common.logging.ExceptionTextFilter)."""

import asyncio
import gc
import logging

import pytest

from oumigo.common import logging as olog

SECRET = "a private prompt 非公開の入力"


def _raise_with_secret():
    raise ValueError(f"bad input: {SECRET}")


@pytest.fixture
def scrubbed(caplog):
    olog.configure_logging(verbose=True)
    caplog.set_level(logging.INFO)
    yield caplog
    for name in olog.SCRUBBED_LOGGERS:
        logger = logging.getLogger(name)
        for f in [f for f in logger.filters if isinstance(f, olog.ExceptionTextFilter)]:
            logger.removeFilter(f)


def _text(caplog) -> str:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    return "\n".join(handler.format(r) for r in caplog.records)


def test_uvicorn_exception_log_holds_no_exception_message(scrubbed):
    try:
        try:
            _raise_with_secret()
        except ValueError as exc:
            raise RuntimeError(f"wrapped {SECRET}") from exc
    except RuntimeError:
        logging.getLogger("uvicorn.error").exception("Exception in ASGI application\n")
    text = _text(scrubbed)
    assert SECRET not in text
    assert "Exception in ASGI application (RuntimeError at " in text
    assert "message withheld" in text


def test_unretrieved_task_exception_holds_no_exception_message(scrubbed):
    async def main():
        async def handle():
            _raise_with_secret()

        task = asyncio.get_running_loop().create_task(handle())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert task.done()
        del task

    asyncio.run(main())
    gc.collect()
    text = _text(scrubbed)
    assert "Task exception was never retrieved (ValueError at " in text
    assert SECRET not in text


def test_os_error_keeps_only_errno_and_system_text(scrubbed):
    try:
        raise OSError(24, "Too many open files", f"/tmp/{SECRET}")
    except OSError:
        logging.getLogger("asyncio").exception("accept failed")
    text = _text(scrubbed)
    assert "accept failed (OSError [Errno 24] Too many open files at " in text
    assert SECRET not in text


def test_plain_records_and_other_loggers_are_untouched(scrubbed):
    logging.getLogger("uvicorn.error").info("Started server process [%d]", 42)
    try:
        _raise_with_secret()
    except ValueError:
        logging.getLogger("oumigo.example").exception("kept as it is")
    records = {r.name: r for r in scrubbed.records}
    assert records["uvicorn.error"].getMessage() == "Started server process [42]"
    assert records["oumigo.example"].exc_info is not None


def test_configure_logging_adds_the_filter_once(scrubbed):
    olog.configure_logging(verbose=False)
    for name in olog.SCRUBBED_LOGGERS:
        filters = logging.getLogger(name).filters
        assert sum(isinstance(f, olog.ExceptionTextFilter) for f in filters) == 1
