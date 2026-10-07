"""Only the infrastructure's failures leave the denominator.

``is_infra_fault`` is the one classifier the compiler and the runner share.
It reads an exception's explicit cause chain and never its implicit context:
a ``KeyError`` raised while handling a ``ReadTimeout`` is the method's bug,
and calling it infra would drop a real failure from SR and re-queue the
episode forever.
"""

from __future__ import annotations

import errno

import httpx
import pytest

from worlds.search.reasoning.errors import (
    RETRIABLE_LLM_ERRORS,
    CompileInfraError,
    is_infra_fault,
    is_transient_infra,
)


def _status(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://serve.invalid/v1/chat/completions")
    return httpx.HTTPStatusError(f"{code}", request=request, response=httpx.Response(code, request=request))


def _raised(fn) -> BaseException:
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001 - the test inspects it
        return exc
    raise AssertionError("did not raise")


def test_a_bug_raised_while_handling_a_timeout_is_the_methods():
    def handler_bug():
        try:
            raise httpx.ReadTimeout("read timed out")
        except httpx.ReadTimeout:
            {}["buildings_9"]

    exc = _raised(handler_bug)
    assert isinstance(exc, KeyError) and isinstance(exc.__context__, httpx.ReadTimeout)
    assert not is_transient_infra(exc) and not is_infra_fault(exc)


def test_a_failure_raised_from_a_transport_fault_is_infra():
    def chained():
        try:
            raise httpx.ConnectError("Connection refused")
        except httpx.ConnectError as e:
            raise RuntimeError("reasoner dropped") from e

    assert is_infra_fault(_raised(chained))


@pytest.mark.parametrize("code, infra", [(408, True), (429, True), (500, True), (503, True),
                                         (400, False), (404, False), (413, False)])
def test_a_status_is_infra_only_when_it_is_the_serves_weather(code, infra):
    assert is_infra_fault(_status(code)) is infra


def test_an_outage_type_and_a_compile_infra_error_are_infra():
    outage = type("SamServerOutage", (RuntimeError,), {})("no replica answered")
    assert is_infra_fault(outage)
    assert is_infra_fault(CompileInfraError("serve down", cause_tag="serve_unreachable"))
    assert not is_infra_fault(RuntimeError("bad plan"))
    assert not is_infra_fault(TimeoutError("a builtin timeout is not a transport"))


def test_an_oom_counts_through_its_cause_not_its_context():
    def oom_in_handler():
        try:
            raise MemoryError()
        except MemoryError:
            raise ValueError("bad mask")

    def oom_cause():
        try:
            raise MemoryError()
        except MemoryError as e:
            raise ValueError("pose resolution failed") from e

    assert not is_infra_fault(_raised(oom_in_handler))
    assert is_infra_fault(_raised(oom_cause))


def test_the_predicates_answer_a_bool_and_read_only_what_they_name():
    """Each predicate is ``True`` or ``False``, never a falsy stand-in a caller
    could store; a marker phrase counts on any type, a module counts only for
    the HTTP clients, and a 4xx from one of them is the request's own."""
    import requests

    assert is_transient_infra(RuntimeError("bad plan")) is False
    assert is_infra_fault(RuntimeError("bad plan")) is False
    assert is_transient_infra(RuntimeError("upstream said: Connection refused")) is True
    assert is_transient_infra(requests.exceptions.ConnectionError("pool closed")) is True
    assert is_transient_infra(httpx.ReadTimeout("slow")) is True
    assert is_transient_infra(_status(404)) is False
    assert is_transient_infra(_status(504)) is True


def test_a_cause_chain_that_loops_is_walked_once():
    a, b = RuntimeError("a"), ValueError("b")
    a.__cause__, b.__cause__ = b, a
    assert is_infra_fault(a) is False
    b.__cause__ = httpx.ConnectError("Connection refused")
    assert is_infra_fault(a) is True


def test_a_compile_infra_error_says_what_failed_and_why():
    exc = CompileInfraError("every reasoner lost the serve", cause_tag="serve_unreachable")
    assert str(exc) == "every reasoner lost the serve" and exc.cause_tag == "serve_unreachable"


@pytest.mark.parametrize("exc", [
    MemoryError(),
    OSError(errno.ENOSPC, "No space left on device"),
    OSError(errno.ESTALE, "Stale file handle"),
    OSError(errno.EIO, "Input/output error"),
    OSError(errno.EDQUOT, "Disk quota exceeded"),
], ids=["memory", "enospc", "estale", "eio", "edquot"])
def test_a_host_fault_on_the_method_path_is_infra(exc):
    """The host failing under the episode (memory, a full or stale disk) is
    no verdict on the method: the attempt is re-queued, through its cause
    chain as everywhere else."""

    def chained():
        try:
            raise exc
        except BaseException as e:
            raise RuntimeError("tour.json write failed") from e

    assert is_infra_fault(exc) is True
    assert is_infra_fault(_raised(chained)) is True


@pytest.mark.parametrize("exc", [
    FileNotFoundError(errno.ENOENT, "no such file"),
    PermissionError(errno.EACCES, "permission denied"),
    OSError("an OSError with no errno"),
], ids=["enoent", "eacces", "no_errno"])
def test_an_os_error_the_code_can_cause_is_the_methods(exc):
    assert is_infra_fault(exc) is False


def test_a_host_fault_counts_through_its_cause_not_its_context():
    def enospc_in_handler():
        try:
            raise OSError(errno.ENOSPC, "No space left on device")
        except OSError:
            {}["buildings_9"]

    assert is_infra_fault(_raised(enospc_in_handler)) is False


@pytest.mark.parametrize("cls", [
    httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError, httpx.ReadTimeout,
    httpx.WriteError, httpx.WriteTimeout, httpx.PoolTimeout, httpx.RemoteProtocolError,
])
def test_every_transport_error_the_client_retries_a_stage_retries(cls):
    """``chat_completions_raw`` retries every transport error; a Reasoner
    stage gives a call that still failed another round for the same set, so
    a connect or write timeout is a retry round, never an escaped bug."""
    exc = cls("the serve did not answer")
    assert isinstance(exc, RETRIABLE_LLM_ERRORS)
    assert is_transient_infra(exc) is True


def test_model_text_naming_an_oom_is_the_methods():
    """A serve's out-of-memory reaches the episode as its HTTP status, so a
    phrase in model output is never read as one: a ``ValueError`` quoting
    it drops a Reasoner like any unparseable reply."""
    from worlds.search.reasoning.errors import drops_a_reasoner

    quoted = ValueError("no JSON object in reply: 'OutOfMemoryError: CUDA out of memory'")
    assert is_infra_fault(quoted) is False and drops_a_reasoner(quoted) is True
